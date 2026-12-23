# Install and verify a pinned complexity ModelCar

Use this procedure to validate the release inputs and prepare a gateway
deployment. The Gateway image must include `llmd-semantic-classifier` and
`complexity-policy`. For local testing, use the producer's
[embedded classifier example from PR #2583](https://github.com/praxis-proxy/ai/pull/2583).

The ModelCar image supplies these files under `/models`.

- `model.safetensors`
- `config.json`
- `tokenizer.json`
- `modules.json`
- `1_Pooling/config.json`

Keep `delivery.json` with the operator's release configuration outside the
model directory. The ModelCar contains only the five files above. The manifest records
these fields.

- `schema_version` is `1`.
- `classifier` records the supported five-field revision tuple from the
  producer release. `implementation_revision` is its exact library Git commit.
- `expected_digest` is the producer's `blake3:…` pin for these model files.
- `max_payload_bytes` is the release's byte ceiling, at most 768 MiB.
- `files` lists each relative `path`, byte count `bytes`, and prefixed `sha256`.

Verify the Gateway and ModelCar OCI subjects and provenance using the
publisher's approved procedure. Record both independent OCI digests and the
SHA-256 of the exact `delivery.json` bytes with the compatible immutable
`praxis.yaml` and overlay. The Gateway checks the manifest and policy tuple
against the producer's qualified artifact identity, and the producer checks
that same identity against the loaded model before warmup.
Use the configured policy's `classifier` object as `POLICY_CLASSIFIER_JSON`.

```sh
cargo run --locked -p praxis-ai-proxy --features complexity-policy --example verify_modelcar -- \
  --directory "$MODEL_DIR" \
  --manifest "$RELEASE_DIR/delivery.json" \
  --manifest-sha256 "$MANIFEST_SHA256" \
  --policy-classifier "$POLICY_CLASSIFIER_JSON" \
  --implementation-revision "$IMPLEMENTATION_REVISION"
```

## Render and install

Set `CHART` to a checkout of the Grid `praxis-gateway` chart that includes
ModelCar delivery. Use the chart's `tests/fixtures/modelcar-values.yaml` as the
values layout. Replace the sample digests, config and overlay names, and
release identity. Keep the approved chart version with each release.

The enabled config includes a `semantic_classifier` before
`model_selection` in the serving auto-route listener, with matching conditions.
Set `model_dir` to `/models/complexity`, use the release's `expected_digest`,
and configure the policy's classifier tuple. Use the cluster-facing HTTP
listener address for API traffic and `admin.metrics_address: 127.0.0.1:9901`
for the probes. Configure the catalog overlay at the path where the chart
mounts it. Leave the producer out of respect-client and disabled chains.

Set `NS` to the target namespace. Set `RELEASE_DIR` to a directory with
`values.yaml`, `praxis.yaml`, `delivery.json` and `routing-overlay.json`.
Set `CONFIG_MAP` and `OVERLAY_MAP` to the new versioned names referenced by
the values file. Use the same Helm release name throughout the drill.

```sh
# Render locally before creating any cluster resources.
helm lint "$CHART" -f "$RELEASE_DIR/values.yaml"
helm template praxis-gateway "$CHART" -n "$NS" -f "$RELEASE_DIR/values.yaml"

# Create the versioned inputs in the target namespace.
oc -n "$NS" create configmap "$CONFIG_MAP" \
  --from-file=praxis.yaml="$RELEASE_DIR/praxis.yaml" \
  --from-file=delivery.json="$RELEASE_DIR/delivery.json" \
  --dry-run=client -o json | jq '.immutable = true' | oc -n "$NS" apply -f -
oc -n "$NS" create configmap "$OVERLAY_MAP" \
  --from-file=routing-overlay.json="$RELEASE_DIR/routing-overlay.json" \
  --dry-run=client -o json | jq '.immutable = true' | oc -n "$NS" apply -f -

# Install the release or roll out the next complete set of inputs.
helm upgrade --install praxis-gateway "$CHART" -n "$NS" \
  -f "$RELEASE_DIR/values.yaml" --wait --timeout 10m
oc -n "$NS" rollout status deployment/praxis-gateway
```

For the Developer Preview Deployment route, render only the Deployment and
Service and apply them after creating the same versioned ConfigMaps.

```sh
helm template praxis-gateway "$CHART" -n "$NS" -f "$RELEASE_DIR/values.yaml" \
  --show-only templates/deployment.yaml --show-only templates/service.yaml \
  > "$RELEASE_DIR/demo.yaml"
oc -n "$NS" apply -f "$RELEASE_DIR/demo.yaml"
oc -n "$NS" rollout status deployment/praxis-gateway
```

## Verify readiness and rollback

Watch the Service EndpointSlices from before rollout. Verify that the new pod
gets a Ready endpoint after its pipeline warms. Inspect the installed image
references, the warmed model log and the bounded `praxis_ai_modelcar_info` gauge.
Send an eligible request and check that the classifier and policy report
`classified` and `ok`, respectively. Compare the request counters before and after
a request on each bypass path. The gauge reports one validated release tuple
per process after model initialization. Policy changes that conflict with that
tuple are rejected before reload publication.

```sh
oc -n "$NS" get endpointslices -l kubernetes.io/service-name=praxis-gateway -w -o yaml
oc -n "$NS" get deployment praxis-gateway -o yaml
oc -n "$NS" logs deploy/praxis-gateway -c praxis --timestamps
oc -n "$NS" exec deploy/praxis-gateway -c praxis -- wget -qO- http://127.0.0.1:9901/metrics
helm history praxis-gateway -n "$NS"

# Select the Helm revision for A and keep its immutable ConfigMaps available.
helm rollback praxis-gateway "$REVISION_A" -n "$NS" --wait --timeout 10m
oc -n "$NS" rollout status deployment/praxis-gateway
```

Repeat the checks after B and after rollback to A. Compare both OCI references,
the config and overlay names, the observed revisions, and the policy decision.
For the plain Deployment, restore the retained `demo.yaml` from A with `oc apply`.
Run the disabled case in a fresh namespace with the same Gateway image, a
config without the producer, and `semanticClassifier.enabled: false`.

Use the demo's measured startup time to qualify probe budgets. Start
qualification with a dedicated CPU worker, 8 vCPU and 8 GiB, 4 classifier
workers, total admission 4, and `RAYON_NUM_THREADS=1`, as measured in the
producer PR. Record ordinary-route p99, usable classification throughput, CPU,
RSS, overload, and image/dependency/FIPS dispositions for the exact release.
[Producer measurements](https://github.com/praxis-proxy/ai/pull/2583) ·
[Qualification requirements](https://github.com/praxis-proxy/ai/issues/2567)
