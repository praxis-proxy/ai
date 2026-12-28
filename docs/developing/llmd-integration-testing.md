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

## Connecting to the picker

Set `ext_proc.cluster` to a declared HTTP/2 cluster. Each request uses one
bidirectional gRPC call to one picker instance. EPP chooses the worker.
For example, the following native Praxis cluster verifies a private service
certificate and presents a client identity when the picker requests one.

```yaml
clusters:
  - name: picker
    endpoints: ["picker.models.svc:9002"]
    trusted_private_endpoints: ["picker.models.svc"]
    http: {version: h2}
    tls:
      sni: picker.models.svc
      ca: {ca_path: /etc/praxis/picker/ca.pem}
      client_cert:
        cert_path: /etc/praxis/picker/client.pem
        key_path: /etc/praxis/picker/client-key.pem
```

For a private Service hostname, list the hostname without its port in
`trusted_private_endpoints`. This allows that hostname to resolve to private
network addresses. `insecure_options.allow_private_upstreams` does not grant
picker access. For local testing with a literal loopback address, the
[routing example](../../examples/configs/llmd-ext-proc-routing.yaml) uses
`insecure_options.allow_private_endpoints: true`.

Omit `client_cert` for server-only TLS. TLS verification defaults to enabled.
Set `tls.ca.ca_path` on the picker cluster to trust a private CA. Praxis
uses the system roots when the cluster omits `tls.ca`. Rebuild the pipeline to
reload cluster certificate files.
Set `ext_proc.status_on_error` and `endpoint_selector.status_on_required_failure`
to 503 on the governed route. A failed handshake ends the request before
forwarding to a worker.

Use the deployment's readiness probe to check whether the picker can serve.
Praxis rejects `health_check.type: grpc` on TLS clusters because that probe
uses plaintext HTTP/2.

To also track picker transport failures in Praxis, configure `health_check`
with a `passive_unhealthy_threshold`. For example, add these settings to the
picker cluster above:

```yaml
health_check:
  type: tcp
  passive_unhealthy_threshold: 3
```

The TCP probe checks port reachability. Passive tracking observes failures
on actual picker connections, including TLS handshake errors.
A successful TCP probe resets the shared failure count. Enough successful
probes can mark the picker healthy again while TLS handshakes still fail.
Praxis continues to verify TLS on picker connections.

Use the [capacity planning guide](../operations/capacity-planning.md#llm-d-picker)
when migrating from the shared picker channel to the cluster transport.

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
strips client-supplied base-model, objective, and model-rewrite headers.
Configure a trusted request-header policy after that cleanup to supply the
values permitted for the authorized route.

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
| `x-llm-d-model-name-rewrite` (`x-gateway-model-name-rewrite` on older routers) | Gateway policy can supply the model name the authorized route uses on the worker. |
| `x-gateway-destination-endpoint` | Reserved for the gateway and EPP. The outbound picker request omits it. Praxis uses the endpoint returned by EPP. |

Use the `x-llm-d-*` spellings with llm-d Router v0.9.0 or later. Praxis
forwards both spellings when set, and the router prefers the canonical spelling
if both are present. See the [llm-d header reference](https://llm-d.ai/docs/0.10/api-reference/epp-http-headers#deprecated-aliases).

The option defaults to `false`, which keeps the incremental request-body
exchange for existing configurations. Use deferred mode when the first EPP
message needs the inference headers listed above.

In deferred mode, the EPP allowlist omits the optional fairness header
(`x-llm-d-inference-fairness-id`), the per-request latency SLO headers
(`x-llm-d-slo-ttft-ms` and `x-llm-d-slo-tpot-ms`), and their legacy aliases.
For ordinary request headers, deferred mode applies an EPP reply action of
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
the worker-disconnect test can check the read error in its logs and verify
that the next request succeeds. The suite exercises each connection limit
on its own to verify that a client disconnect frees capacity. It also
verifies that a config reload picks up a replacement picker client
certificate at the same path. The timeout tests
distinguish the 500 ms picker message timeout, the 2-second picker lifecycle
deadline, and the 4-second worker read timeout. In the slow-response test,
the worker waits for the client to see the first text before it sends
`[DONE]`, so buffering the full response fails the test.

## Running the real EPP suite

The [Real EPP integration workflow] runs all nine cases on pull requests
that change the llm-d ext_proc crate, the model-to-header filter, the routing
example, the gateway server or build inputs, the real-EPP tests, or the
workflow itself.
Use **Run workflow** in GitHub Actions to run it manually, or run it locally.

```console
make test-environment-real-epp
```

Requires Linux amd64 with AVX2, Podman, kubectl, curl 7.84 or later, OpenSSL 3,
and Python 3.10 or later. Use [kind v0.33.0] or later; CI runs the suite with the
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
example. The runner gives EPP a certificate for its Service DNS name and
requires a client certificate on the picker listener. Praxis loads the test CA
from the picker's cluster TLS settings. A request without a client certificate returns
503. The runner checks for a fresh missing-certificate rejection in the EPP
logs and verifies there was no pick or worker traffic. The replacement Praxis
pod mounts a separate ConfigMap that enables its client certificate. The suite
verifies that the authenticated connection reaches the picked worker. All
subsequent cases use mutual TLS. The suite checks prefix-cache reuse on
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

The final case reuses the same kind cluster, Praxis image,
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

## Qualifying embedded semantic routing

Use the existing real-EPP target with the semantic profile for [#2621].
Run from the AI checkout on a Linux host with Podman, kind, kubectl, curl,
OpenSSL and Python with PyYAML for local fixture rendering. Allow capacity
for four vLLM workers. The target runs the existing Python runner tests before
creating the cluster.

```console
make test-environment-real-epp REAL_EPP_PROFILE=semantic
make test-environment-real-epp REAL_EPP_PROFILE=semantic REAL_EPP_CASE=all
```

The default semantic case set exercises the Portugal and induction prompts,
explicit model choice, an installation without classification, trusted routing
metadata and warmup before readiness. The disposable kind fixture builds the
gateway with the embedded classifier and EPP, stages the verified model
fixture and starts two InferencePools and two pickers. The two pools use
different public names and Pods with the same lightweight pinned vLLM model
for local development. Their model downloads share a volume on the disposable
kind node. The lab run uses the demo build and the two model pools declared
in the deployed manifests.

Run against the deployed lab resources with the same entry point.

```console
make test-environment-real-epp REAL_EPP_PROFILE=semantic REAL_EPP_CASE=all \
  KUBECONFIG=/path/to/qe-kubeconfig REAL_EPP_RELEASE_DIR=/path/to/release
```

Use a dedicated namespace and a kubeconfig scoped to reading Pods, Services,
InferencePools, EndpointSlices and logs, and forwarding ports. The runner
observes the installed resources. For the lab's mounted-files deployment,
verify the pinned files with `scripts/fetch-classifier-model.py` and mount
them read-only at `/models/complexity`. Record the gateway image digest and
capture the rollout. For managed ModelCar OCI delivery, follow the
[ModelCar runbook]. Set `PRAXIS_LOG_FORMAT=json` and enable projected access
logs with the fields in [semantic_fixture.py]. Use EPP JSON logging with
the per-request pick at verbosity 3, and the [worker ingress middleware] in
both pools. Complete the live rejection cases on controlled QE listeners
with the policy variants in the fixture. These variants belong on a QE
deployment.

Put a `release.json` file in the release directory with:

- `namespace`, `listeners` and `pools`. Set each listener's Pod `selector`
  and `port` and optionally `container` and `admin_port`. Use the names
  `auto`, `respect`, `ordinary`, `disabled`, `low_margin`, `fallback`,
  `overload` and `timeout` for the corresponding cases. The `disabled`
  selector points to a separate installation. Describe pools under `small`
  and `reasoning` with `model`, `inference_pool` and `picker_service`.
- `release` with a digest-pinned `gateway_image`, the gateway `service`,
  and `gateway_revision`, `deployment_revision`, `classifier_revision`,
  `policy_revision`, `overlay_revision` and `workload_revisions`.
  Set `model_delivery: mounted_files` for the lab and supply the pinned
  `model_revision` and qualified BLAKE3 `model_artifact_digest`. The runner
  checks the read-only mount and the identity in the warmup event. For
  `model_delivery: modelcar_oci`, supply the separate digest-pinned
  `modelcar_image` and `manifest_sha256`. Set `modelcar_container` if the
  init container name differs from `modelcar`.
- `load` with `requests_per_pool`, `paired_runs`, `requests_per_second`,
  `concurrency`, optional `max_tokens`, the documented `classifier_p95_ms`
  and its `slo_source`. The runner primes each arm and reports warm-cache
  TTFT. It fails a comparison if client concurrency prevents a scheduled
  arrival. Keep the rollout receipts and the load and cache conditions with
  the results.

Evidence goes to `target/semantic-epp/<run-id>/` or `REAL_EPP_OUTPUT_DIR`.
Each case records its result, sanitized per-request gateway/EPP/worker
receipts, Pod identities and images. The affinity and latency cases also
write cache deltas and timing samples. The lab latency case records a paired
measurement and marks the SLO check blocked when the documented threshold
or its source is missing.

Run the deterministic unavailable and trusted caller-budget variants in the
HTTP/gRPC pipeline suite:

```console
cargo test --locked -p praxis-tests-integration --features full,complexity-policy,llmd-ext-proc \
  --test suite semantic_pipeline_applies_degradation_before_opening_either_picker
```

Attach those results alongside the lab evidence. For joined acceptance,
induce a controlled runtime classification error on a valid request while
the gateway remains healthy. Record the permitted fallback or the rejection
before dispatch. Record a manual QE disposition if the build exposes no
supported control for the case.

[#2621]: https://github.com/praxis-proxy/ai/issues/2621
[ModelCar runbook]: ../operations/modelcar-readiness.md
[semantic_fixture.py]: ../../tests/environment/real_epp/semantic_fixture.py
[worker ingress middleware]: ../../tests/environment/real_epp/request_log.py

## Dependency and build notes

The AI workspace tracks Praxis core `main` (pinned in `Cargo.lock`), which
provides the support APIs the `llm-d` `ext_proc` layer needs.
