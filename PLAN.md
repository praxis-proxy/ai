# PLAN — AI-side delivery of the Gemini finite error envelope (fixes #2185)

## Scope decision (user, 2026-12-11)

Changes in the **AI repo only** for now. No core PR; the core-side mechanism fix
(body-phase `pending_rejection` so `rejection.status` flows) and the associated
400/`content_policy_violation` upgrade are **deferred and tracked** (follow-up issue).

## Problem

A Gemini `promptFeedback`-only HTTP 200 (`blockReason: OTHER|SAFETY|…`, no candidates)
reaches the client as a generic RFC 9457 document instead of the adapter's OpenAI
error envelope. Verified causes, pinned core `89d8002`:

1. Core discards body-phase rejections: `run_response_body`'s `Reject` arm
   (`crates/protocol/src/http/pingora/handler/response_body_filter.rs:146-156`)
   converts the `Rejection` into `Err(String)`; `fail_to_proxy` writes the default 500
   problem document. (Core-side; deferred.)
2. AI-side delivery is possible without core: `fail_to_proxy::format_error_response`
   consults a per-request `ErrorResponseFormatterHandle` from
   `ctx.extensions` (`fail_to_proxy.rs:78, 305-321`), and extensions inserted during
   `on_response_body` flow back to the request context
   (`response_body_filter.rs:114-122` → `BodyFilterOutput::take_from/write_back`,
   `body_util.rs:174-203`). The hyper backend consults the same handle
   (`hyper/reply.rs:272`). The adapter never installs one, and the example pipeline
   has no `ai_operation` filter, so nothing OpenAI-shapes proxy errors on this route.
3. The adapter's message for a prompt block is generic
   (`apis/src/vertex/gemini/mod.rs:528-556`): "upstream response could not be
   translated…" even though `response::transform_response` detected the block
   (`apis/src/vertex/gemini/response.rs:894-902`); the specific reason is lost in the
   `Err(String)`.

### Known AI-only limitations (verified, not speculative)

- **Status stays 500.** The response status is fixed in the header phase; at body
  phase the header is a read-only snapshot (`execute_http_response_body_with_response_header`
  takes `Option<&Response>`, `pipeline/http.rs:919-925`), and core classifies a
  body-phase rejection as 500. **A 4xx cannot be delivered from the body phase without
  the core fix.**
- The formatter controls body + content-type only; status comes from core
  classification (`write_error_response`, `fail_to_proxy.rs:303`).
- Repro-script note: the issue's verify script compares the message against the
  truncated string `"upstream response could not be translated"` (adapter's real
  message carries an advisory suffix), so its exit-1 "absence" branch is unreachable;
  a correctly delivered envelope reads as exit 2 (inconclusive). PR evidence must rely
  on the integration tests (exact client-visible response asserted), not the script's
  exit code.

## Architectural design (AI repo only)

Branch `feature/issue-2185-gemini-prompt-block-delivery` from upstream/main.
(The current `feature/issue-1892-…` checkout, PR #2408, stays untouched.)

### 1. Typed prompt-block error — `apis/src/vertex/gemini/response.rs`

`transform_response` (line 196) returns a typed error for the finite path:

```rust
pub(crate) enum TransformResponseError {
    /// promptFeedback carried a blockReason and no candidates were generated.
    PromptBlocked { reason: String, message: String },
    /// Any other untranslatable success body (malformed JSON, bad part shape, …).
    Untranslatable(String),
}
```

The `promptFeedback` detection at lines 894-902 constructs `PromptBlocked`
(`reason` = blockReason, `message` = blockReasonMessage or
"prompt blocked by content filter"); all other error sites map to `Untranslatable`.
SSE/stream helpers keep today's `Result<_, String>` (their error frames are out of
scope).

### 2. Delivery via request-scoped error formatter — `apis/src/vertex/gemini/mod.rs`

- `translate_success_body` maps `PromptBlocked` to an envelope whose `message`
  carries the block detail and an actionable remedy:
  `"Gemini blocked the prompt (blockReason: {reason}): {message}. Modify the prompt so it passes the provider's safety filters, or ask your platform administrator to route to a compatible backend."`
  `type`/`code` stay `server_error`, `param` null (status stays 500 ⇒ type must match).
  Untranslatable keeps today's generic message verbatim.
- New private formatter, near `build_server_error_rejection`:

```rust
/// Delivers one pre-built envelope at the core error boundary.
struct RejectionEnvelopeFormatter { body: Bytes, content_type: HeaderValue }
impl ErrorResponseFormatter for RejectionEnvelopeFormatter { … returns both verbatim … }
```

- In `on_response_body`, before returning `Reject(rejection)`
  (mod.rs:313): `ctx.extensions.insert(ErrorResponseFormatterHandle::new(…))`
  built from the rejection's body + content-type header. The body bytes are cloned
  once into the formatter (bounded error-path size, documented per data-ownership
  rules) or restructured so builder output feeds both.
- Request-phase rejections (`build_request_rejection`, mod.rs:341) are **unchanged** —
  core already delivers request/response-header-phase rejections via
  `pending_rejection`.
- SSE path unchanged: a streaming head is committed; only terminal error frames apply.

### 3. Example config — `examples/configs/vertex/chat-completions-to-gemini.yaml`

Add `ai_operation` as the first filter so *any* fatal proxy failure on this
OpenAI-protocol route (e.g. upstream connect refusal) is OpenAI-shaped via
`OpenAiErrorFormatter` (`apis/src/operation_classifier/mod.rs:252-266` installs it on
`openai_*` classification) instead of RFC 9457. The body-phase canned formatter
inserted by the Gemini filter overwrites it (same extension key) for rejections the
adapter itself builds.

### 4. Follow-up tracking

Open a follow-up issue (or comment on #2185) recording the deferred work: core-side
`pending_rejection` for the response-body phase (mirror `response_filter.rs:418-432`,
reuse `fail_to_proxy::handle_pending_rejection`), then upgrade the prompt-block
mapping to `400 / invalid_request_error / content_policy_violation` and delete the
canned-formatter workaround (migration debt per AGENTS.md).

## Implementation Steps

1. **Reproduce first** (Step 2.2): build `praxis-ai-proxy` at HEAD, run the issue's
   repro `/tmp/verify-late-rejection.py` — expect exit 0 (bug present; fixture uses
   `blockReason: OTHER`).
2. **Failing test before fix**: hook-level
   `prompt_block_envelope_reaches_error_boundary`: after `on_response_body` returns
   `Reject` for the prompt-block body, assert `ctx.extensions` contains an
   `ErrorResponseFormatterHandle` whose `format(..)` returns the OpenAI envelope +
   `application/json`. Confirm it fails on HEAD; implement; confirm pass (sabotage:
   revert the `extensions.insert` line → test must fail).
3. `response.rs` typed error + `mod.rs` rejection/formatter/message changes.
4. Extend `tests/integration/tests/suite/examples/vertex_gemini.rs`:
   - prompt-block turn (exact issue fixture: `{"promptFeedback":{"blockReason":"OTHER"}}`,
     no `blockReasonMessage`): assert client gets 500 + parsed OpenAI envelope
     (`error.type == "server_error"`, `error.code == "server_error"`,
     `error.param == null`, message contains `"blockReason: OTHER"`), with healthy
     control turns before/after (mirrors the repro script).
   - assert the body is NOT RFC 9457 (`type == "about:blank"` absent).
   - SAFETY + blockReasonMessage variant asserting the provider text surfaces.
   - if `ai_operation` added: connect-refusal lane → 502 + OpenAI envelope
     (`error.type == "server_error"`… wait, 502 maps to `api_error` per
     `map_error_type` — assert `error.type == "api_error"`).
   - malformed upstream 200 turn: generic 500 + generic message (today's contract).
5. **Inference fixture maintenance** (translation behavior changed):
   - new scenario `tests/integration/fixtures/inference/scenarios/vertex/prompt-block.yaml`
     (finite prompt-feedback-only turn; `client_status: 500`, `client_body_kind: json`);
   - synthetic recording
     `tests/integration/fixtures/inference/recordings/synthetic/vertex/prompt-block.json`
     (provenance synthetic/controlled, truthful model/protocol metadata);
   - `coverage.yaml`: feature `vertex.gemini.response.prompt_block`, scope
     `openai_chat_completions_to_vertexai_gemini`, status `synthetic_only`;
   - `cargo xtask sync-inference-readme --fix`; `cargo xtask check-inference`;
     `make test-inference-fixtures`.
6. Docs: regenerate filter docs if output describes error behavior
   (`cargo xtask generate-filter-docs`); update the example's header comment only if
   behavior described there changed (it does not — new filter row aside).
7. Commit `fix(apis): deliver Gemini prompt-block envelope at the error boundary (fixes #2185)`
   with DCO sign-off; push to fork; PR with the split-finding section below.

## Test Matrix

| Layer | Test | Asserts |
|---|---|---|
| Unit (response.rs) | `prompt_block_error_is_typed` | `PromptBlocked { reason: "SAFETY", message }` from detection site; generic errors → `Untranslatable` |
| Hook (mod.rs) | `prompt_block_envelope_reaches_error_boundary` | Reject + `ctx.extensions` formatter yields the exact envelope body/content-type |
| Hook (mod.rs) | `malformed_success_body_returns_500_rejection` (existing, line ~923) | generic failures keep 500 `server_error` and the unchanged generic message |
| Hook (mod.rs) | `untranslatable_rejection_installs_formatter` | generic-path rejection also installs the canned formatter |
| Integration | `vertex_gemini.rs` prompt-block (OTHER, no message) | 500 + OpenAI envelope, message names `blockReason: OTHER`; not RFC 9457; controls pass |
| Integration | `vertex_gemini.rs` SAFETY + blockReasonMessage | provider message surfaces in `error.message` |
| Integration | `vertex_gemini.rs` malformed 200 | 500 + generic envelope unchanged |
| Integration | `vertex_gemini.rs` connect refusal (with `ai_operation`) | 502 + OpenAI envelope (`api_error`) |
| Fixture | `vertex/prompt-block` | replay + coverage green |
| Repro | issue script vs fixed HEAD | exit 2 (script's exit-1 message match is truncated/broken); attach printed client error body as evidence |

## Local Verification Targets

```sh
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- prompt_block
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- vertex_gemini
make lint
make test            # or the Makefile's local test aggregate
cargo xtask check-inference
make test-inference-fixtures
```

## Notes

- Prior untracked `PLAN.md` (issue #2056 planning) backed up at `/tmp/opencode/PLAN-2056-backup.md`.
- Earlier checkpoint chose 400/`content_policy_violation`; that mapping requires the
  core mechanism (body-phase status control) and is deferred as recorded in §4. The
  interim AI-only contract is 500 + `server_error` with a block-specific, actionable message.
