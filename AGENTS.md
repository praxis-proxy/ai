# AGENTS.md

This file provides guidance to coding agents when working
with code in this repository.

AI tools may assist with implementation, but do not add Claude or another AI
tool as a commit collaborator, co-author, or signatory. Commit sign-off belongs
to the human contributor responsible for the change.

## Requirements

- Rust 1.100.1 for development (pinned in `rust-toolchain.toml`). MSRV is 1.96.
- Rust nightly (for `rustfmt`)
- CMake 3.31+ (for Pingora build via praxis dep)
- Docker 29.3.0+ or Podman (for container builds and RustFS S3 integration tests)
- AWS CLI v2 (for `make test-integration` and `make test-s3-file-store-e2e`)
- Optional Praxis core checkout at `../praxis` for testing local core
  changes through `make patch-praxis`

## Rust Data Ownership

Avoid cloning request, response, header, body, or SSE data
unless the copy is necessary for correctness. This is a
high-performance proxy, so prefer borrowing, moving, or
sharing data through existing ownership boundaries before
adding `.clone()`, `to_vec()`, `to_string()`, or full-body
buffering.

When a clone is necessary, keep it close to the boundary
that requires ownership and make the reason clear in the
surrounding code or test. Do not clone streaming chunks or
provider payloads just to satisfy local control flow; instead
reshape the code to move completed buffers, borrow parsed
fields, or process data incrementally.

## Quick Reference

```console
make setup-hooks    # install git pre-commit hook
make build          # workspace build
make test           # workspace unit tests
make fmt            # format with nightly rustfmt
make lint           # clippy, fmt, dependency, docs, and example checks
make doc            # rustdoc with -D warnings
make audit          # cargo audit + cargo deny check
make container      # build praxis-ai container image
make container-fips # FIPS runtime image on UBI 9 (see docs/operations/fips.md)
```

Run a single test:

```console
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- test_name
cargo test -p praxis-ai-filters --features full,openai-all,store-all -- test_name
cargo test -p praxis-ai-proxy --features full,openai-all,store-all -- test_name
```

The `praxis-ai-proxy` production binary defaults to `full` (currently `standard`).
Responses and its stores are experimental and off by default. The independent
`openai-agentic-loop` feature enables the ephemeral agent and requires Responses;
both select the passive `experimental` marker. Use `openai-all` to explicitly
opt in to all OpenAI groups, plus `store-sqlite` or `store-postgres` as needed.
A test name filter that matches only compiled-out tests reports "0 passed" and
exits successfully. Developer `cargo xtask` commands opt in through the alias;
plain workspace builds do not.

Keep local and release test aggregate targets complete when CI splits their
recipes into parallel subtargets; the Makefile help lists the individual CI
targets.

## Architecture

**Crate dependency flow:**

```text
server (praxis-ai-proxy)
  -> filters (praxis-ai-filters)
  -> apis (praxis-ai-apis)
  -> praxis-filter (pinned Praxis Core dependency)
```

- **server** (`praxis-ai-proxy`): binary entry point,
  registers AI filters on top of core builtins,
  injects `ResponseStoreRegistry` as pipeline extension
- **apis** (`praxis-ai-apis`): provider-specific API
  types (OpenAI, Anthropic), request classification,
  response storage backends (SQLite, PostgreSQL),
  token usage extraction, SSE parsing
- **filters** (`praxis-ai-filters`): cross-cutting AI
  filter implementations (A2A, MCP, guardrails,
  inference routing, prompt enrichment, token usage
  header injection)

**Dependencies on Praxis core** track core main in the root `Cargo.toml` and share a commit pinned
in `Cargo.lock`: `praxis-filter` for `HttpFilter`, pipeline, and registry;
`praxis-core` for config types; `praxis-protocol` for HTTP/TCP adapters;
and `praxis-tls` for TLS. Use `make patch-praxis` only when testing a
local sibling checkout at `../praxis`.

## Core or AI

Praxis core owns proxy mechanisms; this repository owns the AI meaning
layered on them. Decide where a change lands before writing it, and state
the decision in the PR description.

Apply the **AI-removal test**: describe the mechanism without naming a
model, provider, prompt, token count, or AI protocol (OpenAI, Anthropic,
MCP, A2A). If the description still makes sense to a non-AI Praxis user,
the mechanism belongs in core. Typical core mechanisms: outbound
transport and URL resolution, address classification and SSRF policy,
HTTP header hygiene, DNS, TLS, retries, generic limiters, credential
injection, cluster and listener config, and filter lifecycle hooks.
Typical AI responsibilities: provider API types, request classification,
token usage, provider SSE event semantics, response and conversation
state.

When a feature spans both, split it. Land the generic mechanism in core
first, develop against it with `make patch-praxis`, then bump the core
version here and add a **thin surface**: the AI filter that derives AI
facts and hands them to the core mechanism. When core lacks a hook the AI
filter needs, add the hook in core rather than wrapping or shadowing
core types here. Precedent: #1665 deleted roughly 900 lines of bespoke
subrequest transport in favor of core `UrlResolutionPolicy`, and #1527
replaced duplicated IP range tables with core's classifier.

When release timing forces an interim copy here, keep it minimal, link the
core issue in a module comment, and treat it as migration debt rather than
precedent.

## Behavior shared across application protocols

When a change starts in one protocol, identify the underlying operation and trace where else Praxis performs it. Follow execution paths as well as field names. OpenAI Responses and Anthropic Messages, for example, can both trigger a proxy-executed web search through different tool declarations.

- Compare the contracts of the affected protocols. Put common behavior in the module that owns the operation, and keep request parsing, validation, and error responses in each protocol adapter.
- Apply the shared behavior to every existing path whose contract requires it. Check that each path can use the implementation with its own feature flags. If a related path is outside the change, explain why in the PR.
- Test the common behavior once at its owner, then test each affected protocol through its normal entry point. For web-search domain restrictions, verify which results reach the model through each adapter.

## Lossy translation

Reject requests with unsupported translation semantics by default. Add a
named entry to the filter's `allow_lossy_features` configuration so an
administrator can explicitly opt into the loss. Use
`apis/src/lossy_translation.rs` for typed request-time opt-in checks.
Document which semantics are lost and test default rejection and opt-in behavior.

## Filter ordering and dependencies

When implementing or reviewing behavior that spans filters, trace each
supported pipeline from the input through the decision that depends on it.
Use the documented filter contracts, example configurations, and hook
implementations to establish which filter sees the input first, what it
guarantees, and which later filters rely on that guarantee. Account for
branches and operations where an earlier filter skips processing or hands
the body to another filter.

Give each check one owner per execution path. A downstream filter may rely
on a required predecessor while its guarantee still holds. For example, if
a request filter validates the body model and publishes it for routing,
the router can consume that fact directly. A supported pipeline that
selects a provider directly from the body needs an owner for the same
check on that path.

Make required ordering explicit in the filter contract. An example shows
one supported order; establishing a new prerequisite for a filter that
already supports standalone use is a compatibility change. Cover edge
cases at the owning filter and verify the client-visible outcome through
the supported pipeline.

## Conventions

Follows the same conventions as
[praxis core](https://github.com/praxis-proxy/praxis).
See the shared [development conventions] for the full coding style guide
and [CONTRIBUTING.md] for contribution requirements.

[development conventions]: https://github.com/praxis-proxy/conventions/blob/main/docs/conventions.md
[CONTRIBUTING.md]: CONTRIBUTING.md

## Documentation

Write docs people read to the end: short, plain, and exact.

- Name the page's reader and the task they finish with it. Keep only what
  serves that task.
- Every sentence carries a fact the reader acts on. Leave background the
  reader already has, change history, restated summaries, and notes about
  how the page was written to commit messages and PR descriptions.
- Give each concept one owner page; elsewhere, write one sentence and link
  to it. Generated filter pages (`cargo xtask generate-filter-docs`) own
  filter config fields, so link to them instead of restating fields.
- Keep commands, config blocks, and identifiers exact. Some doc blocks are
  compared against fixtures by tests.
- Edit a generated page or region through its generator's source.
- When updating a page, remove what the change made stale or redundant, so
  the page stays as short as the last edit left it.

## Git Workflow

- **Never amend commits** — when addressing PR
  review feedback, add new fixup commits on top
  of the branch.
- PRs are merged with **squash and merge**, so the
  final commit on the target branch is always clean
  regardless of intermediate fixup commits.

## Test Requirements

New capabilities require:

1. Unit tests
2. Integration tests
3. Example config in `examples/configs/`
4. Functional integration test for the example config
5. Generated example and filter documentation kept in sync

Bug fixes require a regression test that fails without the fix:

- Test at the lowest level that reproduces the bug. When clients could see
  the bug, also cover it through the client-facing entry point.
- Before submitting, revert the fix locally and confirm the test fails.
- When the bug is in a test harness, CI workflow, or build input such as a
  fixture or dependency pin, guard the whole class, not only the instance
  that broke: route the cases through one shared helper, or add a lint or
  check. Prefer guards that run on pull requests; a scheduled job finds the
  next regression only after it merges.
- If no test can reproduce the bug, explain why in the PR description.

When you add, rename, or remove a test lane, a `test-*` Make target, or a
workflow under `.github/workflows/` that runs tests, update
`docs/developing/testing.md` in the same PR so its lane tables keep matching
the Makefile and workflow triggers.

When changing anything under `apis/src/openai/`, always add or extend
integration tests exercised through the OpenAI client where possible, in
`tests/integration/sdk/openai/test_openai_conversations.py` or
`tests/integration/sdk/openai/test_openai_responses_vllm.py`.

When changing anything under `apis/src/anthropic/`, always add or extend
integration tests exercised through the Anthropic client where possible, in
`tests/integration/sdk/anthropic/` (e.g.
`tests/integration/sdk/anthropic/test_anthropic_error_formatter.py`).

When a change affects behavior, configuration, CLI flags, or filter
contracts, update the documentation that describes the affected surface
in the same PR. Check example configs in `examples/configs/`, generated
filter docs, architecture docs in `docs/`, and the AGENTS.md conventions
themselves. Do not leave documentation that contradicts the new behavior.

## Inference Fixture Maintenance

When an inference transformation behavior changes, update its tests and
fixture coverage in the same change:

1. Add or update the scenario and its focused unit/integration tests.
2. Add truthful provider recordings or controlled synthetic evidence.
3. Update `tests/integration/fixtures/inference/coverage.yaml`, including its
   feature, scope, scenario, provider, and status links.
4. Run `cargo xtask sync-inference-readme --fix`; do not hand-edit the
   generated coverage block in the inference fixture README.
5. Run `cargo xtask check-inference` and `make test-inference-fixtures`.

Do not enumerate Rust test function names in the README. The manifest is the
stable coverage inventory; test names may change without changing behavior.
Credentialed live recordings require explicit authorization and must retain
truthful provider, model, and provenance metadata.

## Adding a Filter

Before creating a filter, settle the [Core or AI](#core-or-ai) split, then
inspect existing filters in `apis/src/` and
`filters/src/` for overlapping responsibilities, including filters that
already parse the same protocol or derive related routing facts. Prefer
extending the filter that owns that behavior and reusing its parsed data.
For example, derive modality in existing API protocol filters rather than
adding a separate filter that buffers and parses the same request body.
Create a new filter only when it has a distinct responsibility; explain
which existing filters were considered and why extending them is unsuitable.

1. Create module under `filters/src/` or `apis/src/`
2. Implement `HttpFilter` from `praxis-filter`
3. Register in `praxis_ai_filters::register_ai_filters`
   (`filters/src/register.rs`) via `register_filters!`
4. Add unit tests and doctests
5. Add example config in `examples/configs/`

## Key Patterns

- **Protocol compliance**: Follow the specs Praxis speaks (SSE, MCP, OpenAI, Anthropic, etc.). Let upstream violations fail.
  Do not add lenient parsing, synthetic terminators, or retries solely to accommodate a violation.
  Fix or track gaps for permitted behavior, including SHOULD-level choices such as an MCP server keeping an SSE stream open after its response.
  Decline review findings that only help a spec-violating upstream and cite the relevant spec section.
- **Filter callouts**: use `FilteredSubrequestExecutor` for every outbound call made by a filter. It runs the configured outbound filter chain around the HTTP exchange, including credential injection and other outbound policies. `SubRequestClient::execute_url()` performs the HTTP exchange without running a configured filter pipeline.
- **Callout targets**: an operator-configured target is a `cluster` name from top-level `clusters:`, so endpoints, TLS, client certificates, private-address policy, and `credential_injection` come from the cluster. URL fields are for request-derived and protocol-owned targets only. Existing operator URL fields (`server_url`, `endpoint`, `*_url`) are migration debt, not precedent. Classification and checklist: `docs/architecture/outbound-callouts.md`.
- **Classify → route → branch**: classifier filters
  promote facts to internal headers
  (`x-praxis-ai-*`) and the router matches those
  headers to select clusters.
- **Do not buffer full streaming responses**:
  streaming and SSE filters should use
  `BodyMode::Stream` and process chunks
  incrementally.
- **Per-response working state**: keep private parser
  buffers, counters, indices, and progress in a typed
  struct in `filter_state`, isolated per filter instance.
  Reserve `filter_metadata` for intentional consumers
  outside the filter; inspect readers before moving keys.
  Retain bytes directly rather than encoding private
  buffers as strings or hex. Release retained buffers
  on completion or abandonment.
- **Incremental parsing**: before adding a streaming
  parser, inspect existing helpers and reuse them when
  their boundary, UTF-8, limit, and EOF behavior matches.
  Explain behavior or crate-dependency constraints that
  prevent reuse. Carry owned buffers and scanning progress
  across chunks so unfinished prefixes are not repeatedly
  copied or rescanned. For buffering changes, measure
  allocated bytes across increasing event sizes at a fixed
  chunk size to detect quadratic growth.
- **Streaming regressions**: test delivery before EOF,
  split delimiters and UTF-8, configured limits, terminal
  cleanup, and two instances sharing one request context.
  Assert output after intermediate chunks as well as the
  final combined output.
- **Validate only proxy-needed fields**: let the
  backend handle parameter ranges, model
  availability, and role ordering.
- **Actionable client errors**: Explain what the end user can change
  in the request. When the remedy requires administrator access, tell
  the user what behavior to ask their administrator to enable or change.
  Keep configuration keys and exact flag settings in operator documentation.
- **Log metadata, never content**: tracing fields
  carry sizes, counts, JSON types, IDs, and bounded
  classification fields (`type`, `code`). Request,
  response, tool-argument, and provider error
  `message` text stays out of logs, since providers
  echo user input in errors. Prove it with
  `test_utils::capture_log_output` and a marker string.

## Filter Organization

- `apis/src/anthropic/` — Anthropic Messages API
- `apis/src/openai/` — OpenAI Responses, Conversations,
  SSE, model rewrite, store, rehydrate, validate, proxy
- `apis/src/classifier/` — AI request format detection
- `apis/src/json_body.rs` — Shared JSON body mutation
  helper (serialize, replace, tracing events)
- `apis/src/store/` — ResponseStore trait, SQLite/Postgres
- `filters/src/agentic/` — A2A, MCP protocol filters
- `filters/src/guardrails/` — AI content safety (NeMo)
- `filters/src/inference/` — Model-to-header routing
- `filters/src/prompt_enrich/` — Prompt enrichment
- `filters/src/token_usage/` — Token counting and headers

## Dynamic Config Reload

Praxis swaps filter pipelines at runtime without
restarting. The AI server inherits this from
praxis-protocol. The `ResponseStoreRegistry` is
injected as a `PipelineExtension` and created fresh
per pipeline build.

## Pingora Boundary

See praxis core documentation. Pingora handles:
request smuggling prevention, H2 backpressure,
connection pool safety, HTTP/1.1 upgrade detection.

## CI Workflows

CI workflows that post PR comments must use the
`praxis-bot-app` GitHub App token (via
`actions/create-github-app-token`), not the default
`github.token`.
