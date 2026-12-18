# llm-d Integration Testing

## Overview

Praxis AI includes an AI-owned `ext_proc` compatibility layer for
[`llm-d`](https://github.com/llm-d/llm-d). It replaces the abandoned
Praxis-side crate publication approach (Praxis PR #780).

## Crate location and feature

- **Crate path:** `integrations/llmd/ext-proc/`
- **Package name:** `praxis-ai-llmd-ext-proc`
- **Feature name:** `llmd-ext-proc`
- **`publish = false`**: not available on crates.io.

Default `praxis-ai-proxy` builds do not link, register, or expose the
`ext_proc` filter. It is registered only when `praxis-ai-proxy` is built with
the `llmd-ext-proc` feature.

## Architecture

The integration test request path is:

```text
OpenAI-compatible request
    -> Praxis AI runtime
    -> ext_proc filter (gRPC full-duplex)
    -> deterministic mock ExternalProcessor
    -> trusted x-gateway-destination-endpoint mutation
    -> endpoint_selector
    -> llm-d-inference-sim container
    -> Chat Completions response
```

The mock processor is **not** the real `llm-d` Go EPP. The tests prove the
transport and routing integration, not `llm-d` scheduling policy.

## Body-based routing and request policies

Set `defer_request_processing: true` on the `ext_proc` filter when EPP
needs headers or request data produced by gateway policies. The option
requires `processing_mode.request_body_mode: full_duplex_streamed`.
Place `model_to_header`, authorization, quota, guardrails, and header
policies before `ext_proc`. Place `endpoint_selector` after it. If the pipeline
includes `model_selection`, configure each deferred EPP's `required_pool` to
match its routed cluster. The picker checks Core's route result before opening
the gRPC stream. Standalone EPP configurations can omit this field.
The [llm-d routing example](../../examples/configs/llmd-ext-proc-routing.yaml)
strips client-supplied base-model, objective, fairness, priority-class, and
model-rewrite headers, then sets trusted contract values with a request-header
policy. Replace that policy with the authorization or quota policy that owns
the values in a real deployment.
The deferred projection independently omits untouched fairness and
priority-class client values.

Praxis reads the request body under its configured body limits. The normal
request phase sends the effective headers and the buffered body to EPP
before selecting a worker. The picker receives only the inference headers in
the table, HTTP request metadata (`Host`, `Content-Type`, `Content-Length`),
and correlation headers already present after policy (`X-Request-ID`,
`traceparent`, `tracestate`). When present, `Content-Length` is calculated
from the body sent to EPP. Pending upstream header injections, including
credentials and IDs injected by `trace_context`, stay on the worker request.
Praxis clears any existing `x-gateway-destination-endpoint` before asking
EPP to supply the destination for `endpoint_selector`. EPP body replacements
are applied after endpoint selection, before forwarding. Chat response
bodies can still stream.

| Inference header | Who sets it and what reaches EPP |
|------------------|-----------------------------------|
| `X-Gateway-Model-Name` | Gateway-owned. Configure `model_to_header` to derive it from the request body and replace any incoming value before policy checks. |
| `X-Gateway-Base-Model-Name` | Optional for adapters. The model or adapter policy supplies the trusted base model when that capability is enabled. EPP receives the effective value when set. |
| `x-llm-d-inference-objective` (`x-gateway-inference-objective` on older routers) | Gateway policy can name an `InferenceObjective` for the request. |
| `x-llm-d-inference-fairness-id` (`x-gateway-inference-fairness-id` on older routers) | Trusted policy explicitly sets the fairness identity used by flow control. |
| `x-llm-d-inference-priority-class` | Trusted policy explicitly sets the request admission class; Praxis forwards the value unchanged. |
| `x-llm-d-model-name-rewrite` (`x-gateway-model-name-rewrite` on older routers) | Gateway policy can supply the model name the authorized route uses on the worker. |
| `x-gateway-destination-endpoint` | Reserved for the gateway and EPP. The outbound picker request omits it. Praxis uses the endpoint returned by EPP. |

Use the `x-llm-d-*` spellings with llm-d Router v0.9.0 or later. Praxis
forwards both spellings when set, and the router prefers the canonical spelling
if both are present. See the [llm-d header reference](https://llm-d.ai/docs/0.10/api-reference/epp-http-headers#deprecated-aliases).

The deferred request projects the fairness spellings and priority class only when
trusted policy explicitly sets that exact header during body pre-read or the
request phase. An untouched client value is omitted, including either fairness
spelling when policy sets only the other spelling. A later remove or add also
omits the value unless it resolves to one surviving Set. A filter that sets a
contract header only in `on_request_head` must repeat that `Set` in
`on_request`, after cleanup and before `ext_proc`; deferred mode does not
project head-only values.
Append-only policy edits and worker-only extra headers are not projected; use an
explicit `Set` when EPP must receive the value.

The option defaults to `false`, which keeps the incremental request-body
exchange for existing configurations. Use deferred mode when the first EPP
message needs the inference headers listed above. Deferred mode still omits
credentials, arbitrary request headers, the reserved destination header, and
the per-request latency SLO headers and their legacy aliases. For ordinary
request headers, deferred mode applies an EPP reply action of
`AppendIfExistsOrAdd` as a header set in the request phase. The reserved
destination header follows the selector handoff described above.

## Support boundary

- AI-owned, `publish = false`, `llm-d`-only. It is not general-purpose Envoy
  `ext_proc` support, and nothing is promised for non-`llm-d` uses.
- Prefer native Praxis filters for general extension work. Other use cases
  need a maintainer discussion on GitHub.
- The Grid demo should consume AI with `llmd-ext-proc` enabled for
  provider-gateway/`llm-d` testing, not depend on `praxis-proxy-ext-proc` or
  Praxis PR #780.

## Running the tests

Requires Docker or Podman for the `llm-d-inference-sim` container (pinned to
`v0.10.0`).

```console
cargo test -p praxis-tests-environment \
    --features llmd-ext-proc \
    -- --test-threads=1
```

The eight environment tests:

| Test | Proves |
|------|--------|
| `simulator_chat_completion_routes_through_praxis` | Full request path through `ext_proc` + `endpoint_selector` to simulator |
| `simulator_spoofed_destination_header_ignored` | Client-supplied routing header cannot override processor decision |
| `simulator_repeated_requests_no_crosstalk` | Independent `ext_proc` streams per request |
| `simulator_health_endpoint_reachable` | Simulator `/health` returns 200 |
| `simulator_metrics_endpoint_reachable` | Simulator `/metrics` returns 200 with content |
| `simulator_processor_failure_returns_status_on_error` | Unreachable processor returns 503, no bypass |
| `epp_prefiller_header_reaches_selected_decode_backend` | EPP replaces a client Prefill target before the selected Decode backend receives the request |
| `epp_encoder_header_reaches_selected_decode_backend` | EPP replaces a client Encode target before the selected Decode backend receives the request |

Run the routing example's Rust integration suite with
`make test-environment-suite`. It covers a stalled pick and slow worker headers
and first text. The target builds an `llmd-ext-proc`-enabled Praxis binary so
the disconnect test can check the worker read error in its logs and verify
that the next request succeeds. The tests distinguish the 500 ms picker
message timeout, the 2-second picker lifecycle deadline, and the 4-second
worker read timeout. In the slow-response test, the worker waits for the
client to see the first text before it sends `[DONE]`, so buffering the
full response fails the test.

## Running the real EPP suite

The [Real EPP integration workflow] runs all eight cases on pull requests
that change the llm-d ext_proc crate, the model-to-header filter, the routing
example, the gateway server or build inputs, the real-EPP tests, or the
workflow itself.
Use **Run workflow** in GitHub Actions to run it manually, or run it locally.

```console
make test-environment-real-epp
```

Requires Linux amd64 with AVX2, Podman, kubectl, curl 7.84 or later, and
Python 3.10 or later. Use [kind v0.33.0] or later; CI runs the suite with the
runner's preinstalled kind and records its version. Network access is
required for the build dependencies, CRDs, images and model.
Use a host with at least 4 CPUs. The two workers together request 2.5 CPUs
and 10 GiB of memory. Allow additional memory for Kubernetes, the gateway
and EPP. The suite builds the Praxis AI image with `llmd-ext-proc`.

The runner creates and deletes a disposable kind cluster with its own
kubeconfig and a digest-pinned Kubernetes v1.37.0 node image. It uses
llm-d-router EPP v1.1.0 and two vLLM CPU v0.34.0 workers
serving Qwen3-0.6B in BF16. The workers use the [image and Triton setting from
the live CPU workflow], with 256 MiB of KV cache per worker and deterministic
generation. The [workload manifest] pins both images by digest and the model
by revision. Startup output records the actual pod image IDs.

The ordinary-worker chat requests use the same Praxis route, configured with
`status_on_error: 503` and `status_on_required_failure: 503` from the routing
example. The suite checks real worker selection and prefix-cache reuse on
both workers. During scale-down, a stale pick may produce a bounded 502.
The suite follows worker logs before scaling down so it can check them after
pod deletion. It accepts a 500 only when the response echoes the request ID
and carries vLLM's engine-dead error, and the terminating worker logs a 500
for that request after engine shutdown starts.
Once Kubernetes and EPP both see an empty pool, the suite requires EPP's
503 with the no-endpoints reason. It checks worker ingress during an EPP
outage and for both EPP queue rejections, then verifies routing after each
restore. It allows up to 15 seconds for failure responses and up to 120
seconds for generation on CPU.

The kind streaming case verifies that EPP picked the worker that served the
request and that the stream contains text, a finish reason, and `[DONE]`.
It reports time to first text for diagnostics.

After those seven cases, the runner reuses the same kind cluster, Praxis image,
Praxis deployment, EPP deployment, CRDs, diagnostics, and port-forwarding
helpers for one P/D contract case. It scales down the CPU vLLM workers and
replaces the `InferencePool` and switches the EPP configuration to small
[Prefill and Decode simulators][P/D simulator manifest]. The case proves that EPP
selects the Prefill target, Praxis preserves that EPP-owned header, the Decode
simulator calls Prefill, and Decode rejects a direct client-supplied target.
This is a header and route-contract test; it does not claim NIXL or
external-KV transfer.

Rollouts have separate deadlines and report their elapsed time. Failures
print pod state, image IDs, restart details, events and a bounded tail of
current and previous container logs before cleanup. Scale-down and
empty-pool failures also print up to 16 KiB of captured logs per worker,
including workers whose pods have already been deleted, and report any
log follower exit status observed before cleanup.

[workload manifest]: ../../tests/environment/real_epp/workloads.yaml
[P/D simulator manifest]: ../../tests/environment/real_epp/pd_workers.yaml
[kind v0.33.0]: https://github.com/kubernetes-sigs/kind/releases/tag/v0.33.0
[image and Triton setting from the live CPU workflow]: ../../.github/workflows/vllm-integration.yaml
[Real EPP integration workflow]: ../../.github/workflows/real-epp.yaml

## Dependency and build notes

The AI workspace tracks Praxis core `main` (pinned in `Cargo.lock`), which
provides the support APIs the `llm-d` `ext_proc` layer needs.
