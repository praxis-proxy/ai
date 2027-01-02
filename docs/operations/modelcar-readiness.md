# Install and verify the ModelCar for Developer Preview

Use this runbook to prepare and verify the embedded complexity classifier for
the RHOAI 3.7 Developer Preview demo. It uses a Deployment and a ClusterIP
Service rendered from the Grid chart for a non-FIPS OpenShift demo namespace.
Confirm the install method with the demo owners. Track supported installation,
FIPS qualification, and conditional Konflux/RHOAI payload integration in the
[Technical Preview issue](https://github.com/praxis-proxy/ai/issues/2567).

## Prepare the demo inputs

- Select a Grid chart revision that sets
  [Rayon to 8 for ModelCar](https://github.com/praxis-proxy/grid/pull/711). Set `CHART`
  to the `charts/praxis-gateway` directory at that revision.
- Build the demo Gateway from the compatible Praxis AI revision. For the
  repository Containerfile, use
  `podman build --build-arg PRAXIS_AI_FEATURES=full,llmd-semantic-classifier -f Containerfile -t "$GATEWAY_TAG" .`.
  The managed deployment requires the gateway's `llmd-semantic-classifier`
  feature. Supply a writable registry tag as `GATEWAY_TAG`, publish the image and record
  its registry digest.
- Use the model files from the
  [embedded classifier guide](../guides/embedded-classifier.md). From the AI
  checkout, set `MODEL_DIR="$PWD/target/classifier-model"` and run
  `python3 scripts/fetch-classifier-model.py "$MODEL_DIR"` to fetch and verify
  the pinned model. Package those files under `/models` in a separate demo OCI
  image. The Grid init container runs `/bin/sh` and uses `stat`, `rm`, `mkdir`,
  `cp`, `chmod` and `mv`. The image must contain those commands and allow the
  UID assigned by OpenShift to read the files and traverse the directories.
  Publish it to a registry the demo cluster can pull from and record its
  independent digest.
- Keep `praxis.yaml`, `delivery.json`, `routing-overlay.json` and `values.yaml`
  in a versioned `RELEASE_DIR`. Record the Gateway and ModelCar pullspecs,
  the Grid chart revision, model source and revision, and the SHA-256 of the
  exact `delivery.json` bytes. Attach this record to the demo results.

The model payload has exactly five files. Keep `delivery.json` in the ConfigMap
alongside `praxis.yaml`.

- `model.safetensors`
- `config.json`
- `tokenizer.json`
- `modules.json`
- `1_Pooling/config.json`

Set `schema_version` to `1` in `delivery.json`. Set `implementation_revision`
to the classifier library Git commit pinned in the Gateway build's
`Cargo.lock`. The gateway checks this commit before warming the model at startup
and during `--validate`. A build without a resolved classifier Git commit emits a
warning. It can run without managed ModelCar verification, and rejects startup
and `--validate` when managed verification is enabled.

Set `classifier` to the five-field tuple used by the policy,
`expected_digest` to the qualified `blake3:…` pin, and `max_payload_bytes` to
the release's byte ceiling, at most 768 MiB. List each payload file in `files`
with its relative `path`, byte count `bytes`, and prefixed `sha256`.
Use the exact policy `classifier` object saved as a JSON file for
`POLICY_CLASSIFIER_JSON`. Set `IMPLEMENTATION_REVISION` to the independently
recorded library pin before running the verifier.

```sh
MANIFEST_SHA256="sha256:$(sha256sum "$RELEASE_DIR/delivery.json" | cut -d ' ' -f 1)"
cargo run --locked -p praxis-ai-proxy --features complexity-policy --example verify_modelcar -- \
  --directory "$MODEL_DIR" \
  --manifest "$RELEASE_DIR/delivery.json" \
  --manifest-sha256 "$MANIFEST_SHA256" \
  --policy-classifier "$POLICY_CLASSIFIER_JSON" \
  --implementation-revision "$IMPLEMENTATION_REVISION"
```

The verifier exits successfully when the payload matches the supplied pins.
Check the Gateway image, ModelCar image and manifest digests against the demo
release record before installing.

## Render and deploy

Use the chart's `tests/fixtures/modelcar-values.yaml` as the values layout.
Replace the sample entries with your release inputs. Set `image.repository`
and `image.digest` for the Gateway, and `semanticClassifier.modelCar.repository`,
`digest` and `manifestSha256` for the ModelCar and manifest. Set
`semanticClassifier.enabled: true`, `service.type: ClusterIP` and the versioned
ConfigMap names. Set the `praxis-proxy.io/semantic-release` Pod annotation to
the release record's `sha256:…` hash and its matching Pod label to the first
32 hex digits. Set `imagePullSecrets` if the registry requires them and keep
the fixture's loopback probes.

To reproduce the [measured Developer Preview profile](https://github.com/praxis-proxy/ai/issues/2660#issuecomment-8152287414),
set both `resources.requests` and `resources.limits` to `{cpu: "8", memory: 8Gi}`
for the gateway. The chart sets `RAYON_NUM_THREADS=8` when ModelCar is enabled.
Use `nodeSelector` to place the gateway on a reserved worker. For performance
runs, place the load generator and synthetic upstream on a different worker.

The chart passes both pins to the gateway when `semanticClassifier.enabled` is true.

| Environment variable | Chart value | Expected value |
| --- | --- | --- |
| `PRAXIS_MODELCAR_DIGEST` | `semanticClassifier.modelCar.digest` | `sha256:<64 lowercase hex digits>` for the ModelCar OCI image, pinned in the init container's image reference |
| `PRAXIS_MODELCAR_MANIFEST_SHA256` | `semanticClassifier.modelCar.manifestSha256` | `sha256:<64 lowercase hex digits>` of the exact `delivery.json` bytes |

Set both variables to enable managed ModelCar verification at gateway startup
and during `--validate`. If either variable is set on its own, both commands
fail. If neither is set, the gateway skips managed ModelCar verification. A
configured classifier still checks its `expected_digest` against the mounted
model files.

Start with the [embedded classifier example](../../examples/configs/embedded-classifier.yaml).
Keep `workers: 4`, `queue_bound: 4` (four running and queued requests combined),
and `timeout_ms: 100` on the `semantic_classifier` filter in `praxis.yaml`.
Bind the inference listener to the Gateway container port, and set
`admin.metrics_address: 127.0.0.1:9901`. Use `/models/complexity` as
`model_dir`, the qualified BLAKE3 digest as `expected_digest`, and the same
classifier tuple as `delivery.json`. Point the routing filters to the mounted
overlay and the demo backends. Run `semantic_classifier` before `model_selection`
with matching conditions on auto-route paths. Keep the classifier out of the
respect-client and disabled paths.

Set `NS` to the demo namespace, and `CONFIG_MAP` and `OVERLAY_MAP` to the names
in `values.yaml`. Render with OpenShift API capabilities so the chart lets the
SCC assign the Pod UID.

```sh
helm lint "$CHART" -f "$RELEASE_DIR/values.yaml"
helm template praxis-gateway "$CHART" -n "$NS" -f "$RELEASE_DIR/values.yaml" \
  --api-versions security.openshift.io/v1 \
  --show-only templates/deployment.yaml --show-only templates/service.yaml \
  > "$RELEASE_DIR/demo.yaml"

oc -n "$NS" create configmap "$CONFIG_MAP" \
  --from-file=praxis.yaml="$RELEASE_DIR/praxis.yaml" \
  --from-file=delivery.json="$RELEASE_DIR/delivery.json" \
  --dry-run=client -o json | jq '.immutable = true' | oc -n "$NS" apply -f -
oc -n "$NS" create configmap "$OVERLAY_MAP" \
  --from-file=routing-overlay.json="$RELEASE_DIR/routing-overlay.json" \
  --dry-run=client -o json | jq '.immutable = true' | oc -n "$NS" apply -f -

oc -n "$NS" apply --dry-run=server -f "$RELEASE_DIR/demo.yaml"
```

Start the following watch in a separate terminal before applying the deployment.

```sh
oc -n "$NS" get endpointslices -l kubernetes.io/service-name=praxis-gateway -w -o yaml
```

```sh
oc -n "$NS" apply -f "$RELEASE_DIR/demo.yaml"
oc -n "$NS" rollout status deployment/praxis-gateway --timeout=10m
oc -n "$NS" get pods -l app.kubernetes.io/instance=praxis-gateway
```

## Verify and restore the demo

Set `POD` to the new Pod from the rollout. Confirm the EndpointSlice for this
Pod stays absent or `ready: false` during startup and becomes `ready: true`
after warmup. The init container should have completed with exit code 0.

```sh
oc -n "$NS" get pod "$POD" -o jsonpath='{.spec.initContainers[?(@.name=="modelcar")].image}{"\n"}{.spec.containers[?(@.name=="praxis")].image}{"\n"}{.status.initContainerStatuses[?(@.name=="modelcar")].state.terminated.exitCode}{"\n"}'
oc -n "$NS" logs "$POD" -c praxis --timestamps | grep 'semantic_classifier_model_warmed'
oc -n "$NS" exec "$POD" -c praxis -- wget -qO- http://127.0.0.1:9901/ready
oc -n "$NS" exec "$POD" -c praxis -- wget -qO- http://127.0.0.1:9901/metrics \
  | grep -E '^praxis_ai_(modelcar_info|classifier_outcomes_total|complexity_policy_decisions_total)\{'
```

Collect the deployment evidence from that Ready Pod. Use `jq` and `yq` v4
(mikefarah/yq) on the workstation to print only the fields below.

```sh
oc -n "$NS" exec "$POD" -c praxis -- sh -ec '
  printf "RAYON_NUM_THREADS=%s\n" "${RAYON_NUM_THREADS:?}"
  test "$RAYON_NUM_THREADS" = 8'
oc -n "$NS" get pod "$POD" -o json | jq -e '{
  pod: .metadata.name, uid: .metadata.uid, node: .spec.nodeName,
  release: .metadata.annotations["praxis-proxy.io/semantic-release"],
  resources: (.spec.containers[] | select(.name == "praxis") | .resources)
}'
oc -n "$NS" exec "$POD" -c praxis -- cat /etc/praxis/praxis.yaml |
  yq -e -o=json '.filter_chains[] | {"chain": .name, "classifier": (
    .filters[] | select(.filter == "semantic_classifier") |
    {"workers": .workers, "queue_bound": .queue_bound, "timeout_ms": .timeout_ms})}' -
```

Match `release` to the release-record hash and `node` to the reserved worker.
Expect Rayon 8, 8 CPU and 8 GiB in both resource maps, and four workers, four
total admission slots and a 100 ms budget on each classifier entry. Correct
any mismatch and repeat the checks before applying the benchmark results.
Attach these outputs and the Grid chart revision to the
[deployment issue](https://github.com/praxis-proxy/ai/issues/2567).

For the fixture's HTTP listener on port 8080, forward the demo Service in a
separate terminal. Use one replica for this check so the request and the Pod
metrics refer to the same process.

```sh
oc -n "$NS" port-forward service/praxis-gateway 18080:8080
```

```sh
curl --fail-with-body -sS http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data '{"messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

Compare metrics before and after the request. Expect the classifier counter
with `outcome="classified"` and the policy counter with `outcome="ok"` to
increase. Observe the expected model and taxonomy in `praxis_ai_modelcar_info`.
Repeat on the configured respect-client and disabled routes and verify the
classifier counters do not change. Also test a disabled installation in a
fresh namespace with `semanticClassifier.enabled: false` and a config without
the producer. The Pod should reach Ready and have no `modelcar` init container.

To roll forward, prepare a new release directory and new named ConfigMaps,
then render and apply its `demo.yaml`. To roll back, keep the previous
ConfigMaps and reapply the saved `demo.yaml` from that release. Verify both
OCI pullspecs, ConfigMap names, revisions and the request outcome again.
Record actual startup time, CPU and memory, classifier worker and admission
bounds, placement, and the image/dependency/FIPS disposition for the demo.
