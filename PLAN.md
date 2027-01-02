# Plan: feat(openai-vector-stores): implement the Embedder (#2530) — revised against PR #2512

## 0. Dependency state (verified)

- #2524 is implemented by **PR #2512** ("docs: add VectorStores service layer and
  domain model design", head `0df4a09`, branch `vector-stores-domain-model`).
  Status: **OPEN, mergeable, not merged**. One `conformance` CI job failed while a
  second passed — confirm that is cache/infra flake before stacking on it.
- The trait already exists there; this issue implements it, it does not define it:
  - `Embedder::embed(&self, profile: &EmbeddingProfile, texts: &[&str]) -> EmbeddingResult<Vec<EmbeddingVector>>`
    (`apis/src/openai/vector_stores/ingestion.rs:112` in PR #2512)
  - `EmbeddingProfile { id, model: ModelId, dimensions: u32, tokenizer }`
    (`store/src/vector_stores/search.rs:24`); `EmbeddingVector = Vec<f32>`
    (`store/src/vector_stores/index.rs:26`)
  - `EmbeddingError::{ InvalidResponse, Transient(DependencyError), Backend(DependencyError) }`
    (`ingestion.rs:98`), where `DependencyError = Box<dyn Error + Send + Sync>`
    (`store/src/vector_stores/error.rs`).
  - Consumers already exist in the PR: `IngestionWorker.embedder: Arc<dyn Embedder>`
    and the search path. PR #2512 ships no `Embedder` implementation (its body:
    "default implementations are follow-up work" — this issue is that follow-up).
- **Branching consequence:** this worktree's branch is based on `main`
  (`a4bd37de`) and has none of PR #2512's types, so the implementation cannot
  compile here. Phase 2 must either (a) stack on PR #2512's head via
  `gh pr checkout 2512`, then branch from it (PR base = that branch until #2512
  merges, then retarget to `main`), or (b) wait for #2512 to merge. **Decision
  needed before Phase 2** (see §6).

## 1. Scope & affected files

| File | Change |
|---|---|
| `apis/src/openai/vector_stores/embedder/mod.rs` (new) | `EmbedderClient` implementing the PR #2512 `Embedder` trait; request builder, strict response parser, `FilteredSubrequestExecutor` callout, internal sub-batching |
| `apis/src/openai/vector_stores/embedder/config.rs` (new) | YAML config + validated config (profile supplies model/dimensions, so config does not) |
| `apis/src/openai/vector_stores/embedder/tests.rs` (new) | Pure parser/batching tests + executor-backed tests against a vLLM-shaped mock server |
| `apis/src/openai/vector_stores/mod.rs` | `#[cfg(feature = "openai-vector-stores")] pub(crate) mod embedder;` + re-export `EmbedderClient` |
| `docs/architecture/outbound-callouts.md` | Inventory row for the new cluster callout |
| (nothing else) | No change to `store/` (types land in #2512), no filter registration, no example config, no generated docs — the embedder is a library client, not an `HttpFilter` |

## 2. Architectural design

### Config (bound once, via `ChainBindingContext`)

| Field | Default | Validation |
|---|---|---|
| `cluster` | required | non-empty; resolved via `binding.cluster()` |
| `path` | `/v1/embeddings` | origin-form only: starts with `/`, no `?`/`#` (compact's `validate_path`) |
| `batch_size` | 32 | `>= 1` — max inputs per HTTP request; `embed()` sub-batches larger slices internally |
| `timeout_ms` | 30_000 | via `crate::callout_policy::validate_timeout_ms` (rejects 0) |
| `max_response_bytes` | 1_048_576 | `>= 1`; passed to `FilteredSubrequestExecutor::for_callout` so the transport enforces the bound before buffering |
| `outbound_chain` | inline empty chain | via `binding.bind_chain()`, as `CompactFilter` does |

Deliberately **absent**: `model` and `dimensions`. Both come from the
`EmbeddingProfile` passed to every `embed()` call (that is what the profile type
is for), so a static config value would be a second source of truth.

### Client surface

- `EmbedderClient::from_config(config, binding, client: SubRequestClient, runtime: SubrequestRuntime)`
  — binds cluster + outbound chain once. **The trait method has no runtime
  parameter**, so the downstream `SubrequestRuntime` (client addr / TLS / peer /
  request-start instant only — see `SubrequestRuntime::new`) is captured at
  construction by the caller, which builds the embedder per ingestion job /
  search request from `SubrequestRuntime::from_context(ctx)`. Each `embed()`
  clones that runtime into a fresh `FilteredSubrequestExecutor::for_callout`.
  (Alternative — a per-call runtime setter — rejected: it would smuggle a
  filter-context concern through a domain trait.)
- `impl Embedder for EmbedderClient`:
  - Empty `texts` → `InvalidResponse` (no callout).
  - Sub-batches `texts` by `batch_size`, one HTTP POST per sub-batch,
    concatenated **sequentially in input order**.
  - Request: `{"model": profile.model.0, "input": [...], "encoding_format": "float"}`.
    `dimensions` is **not sent** (recommendation, §6): the profile dimension is
    the expectation to validate against, and not sending it avoids rejecting on
    servers that do not accept the field. `Content-Type: application/json`.
    No credentials are set by the client — cluster `credential_injection` /
    outbound chain own them.
  - Internal `embed_batch` returns `(Vec<EmbeddingVector>, EmbeddingUsage)`
    for testability. The trait discards usage (the trait has no usage channel);
    only token counts are logged as metadata, never request/response text.
- No `embed_stream` / `embed_query` public API: the trait takes a slice, so
  batching lives inside `embed()`. A query is a one-element slice through the
  trait. (The issue's "stream of chunks" AC is satisfied at the
  `IngestionWorker` level — it collects chunks, then calls `embed`; the HTTP
  batch bound is enforced here. If reviewers want a streaming helper, that is
  a #2524-worker concern, not this client's.)

### Error mapping onto `EmbeddingError`

| Condition | Mapping |
|---|---|
| Executor error, `ResponseTooLarge`, streaming response, timeout/deadline | `Transient(DependencyError)` — safe category message only |
| Non-2xx, status 429 or 5xx | `Transient(DependencyError)` (status code only) |
| Non-2xx, other 4xx | `Backend(DependencyError)` (status code only; provider body never copied) |
| Malformed JSON, `object != "list"`, `data` count ≠ input count, missing/duplicate/out-of-range `index`, non-numeric or non-finite component, inconsistent lengths within a batch, length ≠ `profile.dimensions` | `InvalidResponse` |

`DependencyError` boxes carry only static category text (e.g. "embedding
callout returned status 429", "embedding callout timed out") — never provider
bodies or credentials, matching AGENTS.md's log/metadata rule. Response `data`
is sorted by `index` and the index set must be exactly `0..inputs.len()`, so
order is preserved against unordered responses and drops/duplicates are caught.

## 3. Implementation steps

1. Stack or wait per §6 decision; confirm the current branch is based on PR #2512's
   head (or merged `main`) before writing code.
2. `embedder/config.rs`: raw YAML (`deny_unknown_fields`), defaults, validation,
   unit tests for each rejection.
3. `embedder/mod.rs`: `EmbedderClient`, pure request builder, pure strict
   response parser, `execute_batch` via `FilteredSubrequestExecutor::for_callout`
   + `StagedCluster` + `run_classified` (mirroring compact's
   `execute_summarization_callout`), internal `embed_batch`, trait impl with
   sub-batching. Write parser/batching tests first against a stub and confirm
   they fail for the right reason (skill Step 2.2).
4. Wire the module into `vector_stores/mod.rs` (`pub(crate)`).
5. Docs: inventory row in `docs/architecture/outbound-callouts.md`.
6. Verify §5; commit with `-s`, push, open PR (base per §6), watch CI.

## 4. Test matrix

Pure unit tests (no network):
- Request builder: model from profile, input order, `encoding_format: "float"`,
  `dimensions` absent.
- Response parser: unordered `data` re-sorted by `index`; count mismatch;
  duplicate/missing/out-of-range index; dimension mismatch vs `profile.dimensions`;
  inconsistent lengths; non-finite component; wrong `object`; missing/malformed
  `usage`; malformed JSON.
- Sub-batching: 0 → error, 1, `batch_size`, `batch_size + 1` (two requests,
  order preserved), empty slice makes no callout.

Executor-backed tests (real `FilteredSubrequestExecutor` + empty outbound
chain against a local `TcpListener` mock returning vLLM-shaped bodies; small
capture-cluster harness adapted locally — `api_client::private_outbound` is
gated on `openai-file-resolve-filter`, not `openai-vector-stores`):
- Happy path: two inputs → vectors in order, request body/path/content-type
  asserted from the captured request.
- 429 and 500 → `Transient`; 400 → `Backend`; oversized response → `Transient`;
  wrong-length vector → `InvalidResponse`; error `Display` contains no provider
  body text.

Integration / functional: still no HTTP surface until a worker/searcher wiring
lands, so the executor-backed Rust tests against a vLLM-shaped endpoint are the
functional test. Live-vLLM qualification stays deferred until a caller exists;
called out in the PR body, not papered over.

## 5. Local verification targets

```bash
cargo fmt --check
cargo clippy -p praxis-ai-apis --all-targets --features full,openai-all,store-all -- -D warnings
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- embedder
```

## 6. Open questions for approval

1. **Branching (blocks Phase 2):** stack on PR #2512's head now, or wait for it
   to merge? (Recommendation: stack — the trait is stable-looking, the PR is
   mergeable, and the failed `conformance` job needs a quick infra-vs-real
   check first.)
2. Send `dimensions` from the profile in the request, or validate-only?
   (Recommendation: validate-only.)
3. Require provider `usage` in the response and discard it after parsing
   (keeps the issue's "with token usage" wording), or tolerate its absence?
   (Recommendation: require it in the internal parser, discard in the trait.)
