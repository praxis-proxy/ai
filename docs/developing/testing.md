# Testing

This page lists every test lane in this repository: what each one checks,
the Make target that runs it locally, and the CI workflow that runs it.
Use it to choose which lanes to run before you open a pull request and to
find the workflow behind a failing check. When you add, rename, or remove
a test lane, Make test target, or test workflow, update this page in the
same pull request. Toolchain setup and the local
aggregate targets are in [development setup](getting-started.md#test).

"(scoped)" means the workflow runs only when the change touches the paths in
its `paths:` filter or its `changes` job.

## Every pull request

| Lane | Checks | Make target | Workflow | Runs on |
| --- | --- | --- | --- | --- |
| Unit | Each crate's tests under its feature permutations | `make test-unit` (CI: `test-unit-apis`, `test-unit-filters`, `test-unit-proxy`) | `tests.yaml` | PR, push, merge queue |
| Embedded classifier | Tracked-only container configuration/schema fixtures, clean native build without `protoc`, classifier and feature-off dependency graphs, build revision lookup, opt-in producer, executor, ModelCar startup and readiness, policy integration, native body-contract inventory, reload, pinned real-model and fresh-process Rayon startup rejection/retry regressions, OTLP traces with controlled evidence and the pinned ModelCar, and real-model classifier metrics | `bash scripts/check-container-test-fixtures.sh`, `make test-embedded-classifier` plus the build, graph, OTLP, and real-model checks in CI | `tests.yaml` | PR, push, merge queue |
| Store feature graph | Store backend dependency graphs, per-group Clippy, and store API tests | `make test-store-features` | `tests.yaml` | PR, push, merge queue |
| Lint | Clippy, rustfmt, dependency budget, Python and xtask FIPS-tooling regressions (feature reports, fixture failures and image-binary comparison), docs and registry sync checks | `make lint` (CI: `lint-clippy`, `lint-xtask`) | `tests.yaml` | PR, push, merge queue |
| Microbenchmarks | Routing lookup latency | `make bench-model-to-provider`, `make bench-model-to-header` | `tests.yaml` | PR, push, merge queue |
| Coverage | 95% workspace line-coverage floor | `make coverage-check` | `coverage.yaml` | PR, push, merge queue |
| Schema | Configuration schema validation | `make test-schema` (CI: runs in `coverage-check`) | `coverage.yaml` | PR, push, merge queue |
| MSRV | The workspace compiles on the `rust-version` in `Cargo.toml` | none (`cargo check --workspace`) | `msrv.yaml` | PR, push, merge queue |
| Unicode safety | No hidden or bidirectional Unicode in the diff | none | `unicode-safety.yaml` | PR, merge queue |
| Rustdoc | Docs build with `-D warnings` | `make doc` | `documentation.yaml` | PR, push, merge queue |
| Supply chain | `cargo audit` and `cargo deny` | `make audit` | `supply-chain.yaml` | PR, push, merge queue |
| FIPS image | The FIPS image builds and passes its compliance report and scan; manual qualification also binds the report/runtime binary digests | `make fips-check`, `make container-fips`, `make fips-scan`; manual `make fips-image-compare` | `fips.yaml` | PR, push, merge queue, weekly |
| FIPS host | The unit, integration and schema suites preserve the selected `FIPS_FEATURES` inside the RHEL 9 FIPS host container; runtime probes use the same feature selection and locked dependencies | `make test-fips-host`, `make fips-runtime-probe` | `fips.yaml` | PR when the `run-fips-host` label is added, release tags, weekly, manual |

### Workflow replacement

`ci-status` opts the `Tests` workflow file, `.github/workflows/tests.yaml`,
into `replaceableWorkflows` in `ci-status.yaml`. The path, rather than the
workflow display name, remains stable when the workflow configures `run-name`.
For the same SHA, workflow ID and event, the newest execution replaces older
cancelled checks regardless of job names. `ci-status` uses `run_started_at`
(falling back to `created_at`) and the run ID to order executions. Its workflow
result also gates CI: a pending
replacement keeps CI pending, and a failed or cancelled replacement blocks it.
Other checks retain the existing exact-name handling.

Adding or renaming a matrix job within `Tests` needs no registration. Add another
workflow only when its newer runs replace the whole earlier run, and extend
`tests/qualification/test_ci_status.py`. Revisit that policy when triggers or
concurrency groups change. Do not opt in workflows with independent runs for
the same SHA/event, such as FIPS label runs, or a workflow that waits on
`ci-status` itself: gating on its completion would deadlock.

A dynamic matrix alone is not enough to opt in a workflow. For example, a
manually dispatched vLLM workflow can select only some images, so it does not
necessarily replace every check from an earlier run.

## Scoped pull request lanes

| Lane | Checks | Make target | Workflow | Runs on |
| --- | --- | --- | --- | --- |
| Integration | Proxy binary end to end against mock backends, including every example config | `make test-integration` (CI: `test-integration-core`, `test-integration-experimental`) | `integration.yaml` | PR (scoped), push, merge queue |
| Inference fixtures | Recorded provider traffic replayed through the translation filters | `make test-inference-fixtures` (CI: `test-inference-fixtures-core`, `test-inference-xtask`) | `integration.yaml` | PR (scoped), push, merge queue |
| Responses features | Experimental Responses and agentic loop gates stay off by default | `make test-responses-features` | `integration.yaml` | PR (scoped), push, merge queue |
| SDK clients | OpenAI, Anthropic, Agents SDK, and provider SDKs through the proxy | `make test-anthropic-sdk`; other SDK jobs call `uv run` directly | `integration.yaml` | PR (scoped), push, merge queue |
| CLI harnesses on CPU | Codex, OpenCode, and Pi through the proxy | none | `integration.yaml` | PR (scoped), push, merge queue |
| llm-d environment | ext-proc and environment crates, and the llmd-ext-proc suite | `make test-environment`, `make test-environment-suite` | `integration.yaml` | PR (scoped), push, merge queue |
| Real EPP | Packaged Praxis against a real llm-d endpoint picker over mutual TLS | `make test-environment-real-epp` | `real-epp.yaml` | PR (scoped) |
| OpenAI conformance | Proxy against the OpenAI conformance suite and its reference report | `make openai-conformance` | `openai-conformance.yaml` | PR (scoped), push, merge queue |
| OpenResponses conformance | Responses translation and acceptance | `make test-responses-conformance` | `openresponses-conformance.yaml` | PR (scoped), push, merge queue |
| PostgreSQL store | Response and Conversations stores against PostgreSQL containers, including mTLS | `make test-postgres-unit`, `make test-postgres-integration` | `postgres.yaml` | PR (scoped), push, merge queue |
| RustFS S3 | Files API store against a RustFS S3 container | `make test-s3-file-store` | `rustfs.yaml` | PR (scoped), push, merge queue |
| NeMo Guardrails | `ai_guardrails` screening through a real NeMo Guardrails server at the pinned release | `make test-nemo` | `nemo-guardrails.yaml` | PR (scoped), push, merge queue |
| Valkey | Token rate limit budgets shared across gateway replicas through Valkey | `make test-token-rate-limit-valkey-unit`, `make test-token-rate-limit-valkey-integration` | `valkey.yaml` | PR (scoped), push, merge queue |
| Sentinel | Token rate limit failover through a Valkey or Redis Sentinel topology | `make test-token-rate-limit-sentinel-integration` | `token-rate-limit-sentinel.yaml` | PR (scoped), push |
| Kuadrant | Per-user MCP authorization through the Kuadrant MCP Gateway | `make test-kuadrant-acceptance` | `kuadrant.yaml` | PR (scoped), push, merge queue |
| vLLM containers | Proxy against vLLM CPU and GPU containers | none | `vllm-cpu-container.yaml`, `vllm-gpu-container.yaml` | PR (scoped), push, merge queue |

## Scheduled lanes

| Lane | Checks | Workflow | Schedule | Owner page |
| --- | --- | --- | --- | --- |
| Nightly | `make lint`, `make test-unit` (as parallel apis, filters, and proxy jobs), and `make doc` on main | `nightly.yaml` | Daily | none |
| GPU suite | SDK and CLI client paths against vLLM on GPU | `vllm-integration.yaml`, `anthropic-vllm-vision.yaml` | Daily; on PRs, see below | [GPU testing](gpu-nightly-suite.md) |
| vLLM embeddings | Embeddings qualification on CPU | `vllm-embeddings.yaml` | Daily, and on scoped PRs | [vLLM qualification](vllm-qualification.md#cpu-embeddings) |
| Hosted passthrough | Native forwarding to hosted OpenAI, Bedrock Runtime, and Anthropic | `hosted-passthrough-nightly.yaml` | Daily and weekly | [Hosted passthrough nightly](hosted-passthrough-nightly.md) |
| Hosted translation | Translation to hosted providers | `hosted-translation-nightly.yaml` | Daily and weekly | [Hosted translation nightly](hosted-translation-nightly.md) |
| Claude Code latest | The latest stable Claude Code release, outside the pinned lanes | `claude-code-latest.yaml` | Weekly | none |
| NeMo Guardrails latest | `make test-nemo` against the latest NeMo Guardrails release, outside the pinned lane | `nemo-guardrails.yaml` | Weekly | none |
| Codex candidate | A Codex candidate checkpoint on GPU | `codex-candidate-qualification.yaml` | Weekly | [GPU testing](gpu-nightly-suite.md#qualifying-a-codex-candidate-checkpoint) |

On a pull request, `vllm-integration.yaml` runs its GPU jobs only when the
`vllm-full-suite` label is added. Commits pushed later do not rerun them, so
remove and re-add the label to test a new commit. `anthropic-vllm-vision.yaml`
also reruns on each push while the label is present.

Run `bedrock-runtime-smoke.yaml`, `oidc-smoke.yaml`, and
`vllm-dev-endpoint.yaml` manually; they have no schedule or pull request
trigger.

The `test-embedded-classifier` CI job runs both variants of the
[semantic routing OTLP test](../architecture/semantic-pipeline.md#verification).
Use the same commands locally to validate exported events against the gateway's
access log.

## Related pages

- [FIPS tooling](fips.md#the-fips-host-run): the FIPS host run.
- [llm-d integration testing](llmd-integration-testing.md#running-the-tests):
  environment and real EPP suites.
- [Conformance](../conformance/README.md): OpenAI and OpenResponses scope
  and reports.
