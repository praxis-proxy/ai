# Semantic routing acceptance test plan

For QE qualifying the embedded RHAIGW-733 gateway for issue #2621. Run on
the agreed OpenShift Developer Preview installation using native manifests.
Use distinct `small` and `reasoning` InferencePools, the agreed models, a
dedicated llm-d EPP for each pool, and at least two ready vLLM workers per pool
for affinity. Verify from the rendered configuration and running workloads
that requests go through Praxis, llm-d EPP and the selected worker, with
vLLM Semantic Router outside the path. Use kind for local regression evidence.
See [#2621], [RHAIGW-733], the [deployment scope] and the [semantic pipeline].

## Deployment evidence

- Record the deployed gateway image digest, gateway and deployment revisions,
  classifier and workload revisions, policy and overlay revisions, and
  rendered configuration with secrets removed. Record each pool's public
  model, served model, picker Service and worker selectors.
- For mounted files, retain verification of the pinned model revision and
  content digest, and match both to the gateway's warmup event. Confirm this
  evidence satisfies the DP digest requirement with the QE owner or
  maintainer. For managed ModelCar delivery, record the ModelCar OCI digest,
  runtime init-container image identity and independent manifest digest.
  See the [digest requirement] and [deployment scope].
- For each successful routing probe, join the same `X-Request-ID` across the
  gateway access log, EPP ingress and pick events, and worker ingress. Match
  the picked IP and port to the serving Pod and its pool in the captured Pod
  inventory. The gateway record must show the classifier outcome, effective
  model and selected pool. Use the [runbook] to configure the logs. Retain
  the relevant entries from both pools without prompts or credentials.

## Acceptance matrix

Follow the [runbook] for `release.json`, listeners and rollout watches. From
the repository root, run all automated cases with the command below or pass
an individual case name from the matrix.

```sh
J() {
  make test-environment-real-epp REAL_EPP_PROFILE=semantic REAL_EPP_CASE="$1" \
    KUBECONFIG="${KUBECONFIG:?Set the QE kubeconfig path}" \
    REAL_EPP_RELEASE_DIR="${REAL_EPP_RELEASE_DIR:?Set the QE release directory}"
}
J all
```

For every fail-closed request, bracket the fault with successful controls
through both pools. After logs have drained, require zero EPP ingress,
zero picks and zero worker ingress for the rejected ID across both pools.
For bypass cases, compare classifier counters on an isolated gateway with
a positive auto-route control.

| Case | Run | Pass evidence |
| --- | --- | --- |
| Auto SIMPLE | `J simple` | The Portugal capital prompt overrides the requested reasoning model. Record `SIMPLE`, policy outcome `ok`, the small model, and the `small` picker and worker. |
| Auto REASONING | `J reasoning` | The induction proof prompt overrides the requested small model. Record `REASONING`, policy outcome `ok`, the reasoning model, and the `reasoning` picker and worker. The two auto-route probes must reach different pools and Pod UIDs. |
| Respect client | `J respect-client` | The same proof with the small model explicitly requested uses the `small` pool with zero classifier calls. |
| Classification disabled | `J disabled` | The ordinary listener and a separate installation with classification disabled both serve requests with zero classifier calls. The disabled installation becomes Ready without a ModelCar init container, model mount, managed pins or warmup event. |
| Classifier unavailable | Manual DP case, owned by Noa Limoy | Induce a supported runtime classification error on a valid request while the gateway remains healthy. Exercise `on_failure.unavailable` rejection (`503`), an authorized small fallback, and the same fallback denied by model authorization (`403`). Attach request IDs, gateway health and both pools' logs. If fault injection is unavailable, record `blocked` and the owner's disposition. |
| Admission exhausted | `J overload` | Use one classifier worker, a queue bound of one and concurrent distinct inputs. Rejected requests return `503` with cause `local_admission` despite an unavailable fallback. Verify recovery in both pools. |
| Low margin | `J low-margin` | Raise `min_margin` on the mapped label. Require `503` on the rejecting listener and an authorized small fallback on the fallback listener, both with reason `low_margin`. |
| Classifier timeout | `J timeout` | Exercise the classifier's local deadline on a novel input. Require `503`, cause `local_deadline`, no caller-deadline expiry marker, and recovery. Trusted caller-budget variants are covered by the deterministic pipeline test. |
| Routing header spoof | `J header` | Submit the other pool's model in `X-Gateway-Model-Name` for each auto-route probe. Require one effective stamp and a matching model, pick and worker in the classifier-selected pool. |
| EPP affinity and KV cache | `J affinity` | In each pool, establish fresh prefixes on two workers. For auto-route and respect-client, repeated prefixes return to the warmed worker and increment its `vllm:prefix_cache_hits_total`. |
| Initial readiness | `J readiness` | Start the Pod and EndpointSlice watches before rollout. For the same Pod UID, match the artifact identity and verify warmup preceded the first Pod Ready transition and ready Service endpoint. Save `startup.json`, both watches and the successful `/ready` probe result. |
| Classifier p95 and TTFT | `J latency` | Run matched auto-route and respect-client trials. Require classifier p95 within the documented SLO and report TTFT p50/p95 deltas in milliseconds and percent against respect-client. Retain `samples.csv`, `latency.json` and the SLO source. |

Run the [deterministic HTTP/gRPC case] from the [runbook] alongside the live
matrix. It verifies unavailable and low-margin rejection and fallback,
authorization of fallback, and local timeout with a future or explicitly
unbounded caller budget. Expired or missing budgets and usable evidence
arriving after expiry must stop before either picker opens a stream.
The [native classifier tests] cover the prompt fixtures and bypass controls.
The [gateway readiness tests] cover invalid or incompatible ModelCar setup.

## Report the result

For latency, use the documented SLO cohort and the same request bodies,
offered rate, concurrency, models and generation parameters in both arms.
Prime vLLM through respect-client and alternate the arm order. Use TTFT
comparisons only when each pool's queried and cached token counts match
within each pair. Compare the measured classifier p95 to the approved
threshold. A missing threshold, source or workload records `blocked`.

Retain `release.json`, rendered configuration, command, exit status and
output. Attach each case's `result.json` and applicable artifacts from the
[runbook], including separate SIMPLE and REASONING request records, bypass
counters and both pools' rejection receipts. Add the manual unavailable
case's owner, expected and observed outcomes, and artifact links. Link the
local regression evidence from the PR and the joined DP evidence from [#2621].

[#2621]: https://github.com/praxis-proxy/ai/issues/2621
[RHAIGW-733]: https://redhat.atlassian.net/browse/RHAIGW-733
[deployment scope]: https://redhat.atlassian.net/browse/RHAIGW-517?focusedCommentId=20390125
[digest requirement]: https://redhat.atlassian.net/browse/RHAIGW-519?focusedCommentId=20369512
[semantic pipeline]: ../architecture/semantic-pipeline.md
[runbook]: llmd-integration-testing.md#qualifying-embedded-semantic-routing
[deterministic HTTP/gRPC case]: ../../tests/integration/tests/suite/examples/complexity_policy/pipeline.rs
[native classifier tests]: ../../tests/integration/tests/suite/examples/embedded_classifier.rs
[gateway readiness tests]: ../../server/tests/gateway_readiness.rs
