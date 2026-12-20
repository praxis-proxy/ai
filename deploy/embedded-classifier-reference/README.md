# Embedded classifier: lab deployment reference

For the engineer implementing [#2567](https://github.com/praxis-proxy/ai/issues/2567).
This is a sanitized reconstruction of the #2437 lab topology, not a supported
OpenShift/RHOAI installer. It depends on [runtime PR #2583](https://github.com/praxis-proxy/ai/pull/2583).
It neither duplicates the adapter nor starts a separate classifier server.

The runtime and builder use the pinned Debian Rust image used by the lab. The
binary and complexity model are staged onto a PVC. This intentionally retains
the experiment's mounted-artifact pattern; publishing a gateway runtime image
and a separate ModelCar OCI image remains deployment/release work.

## What runs

| Component | Behavior | Requests / limits |
|---|---|---|
| `embedded-gateway` | One Praxis process with real embedded CPU classification | 8 CPU / 8 GiB |
| `reference-upstream` | Synthetic HTTP 200 response, no LLM or GPU generation | 1 CPU / 256 MiB |
| Artifact staging pod | Temporary PVC upload/checksum helper; delete before starting gateway | 100m / 128 MiB; limits 1 CPU / 512 MiB |

The gateway has ordinary traffic on port 8080 and eligible traffic on 8081.
Only the eligible chain contains `semantic_classifier`: workers four, total
running-plus-queued admission four, cutoff 100 ms, and `RAYON_NUM_THREADS=1`.
Both chains forward to the synthetic upstream. The eligible chain logs bounded
classifier evidence to `/receipts/access.jsonl`; no prompt body is logged.
HTTP 200 is not proof of usable classification: overloads and deadlines also
reach this evidence-only upstream. Use the receipt checks below.

The synthetic server here uses Python's standard HTTP server for functional
checks. It is not the original high-rate load generator/upstream implementation
and must not be used to claim reproduction of the saturation measurements.

## Prepare the binary and test model

Commands below use Bash, Podman (Docker can be substituted), Git, Python 3 and
`oc`. Run the container build on Linux/x86-64. No cluster credentials are read
by the build script. An administrator must already have authenticated `oc`.

From this repository's root:

```bash
reference_dir="$PWD/deploy/embedded-classifier-reference"
git clone --single-branch --branch feat/embedded-semantic-classifier https://github.com/abdallahsamabd/ai.git runtime-source
mkdir reference-artifacts
podman run --rm \
  -v "$PWD/runtime-source:/src:ro,Z" \
  -v "$PWD/reference-artifacts:/out:Z" \
  -v "$reference_dir:/reference:ro,Z" \
  docker.io/library/rust@sha256:0571742fdbe2bffe2064dbbcad9475471b77777589ea7d45f06a54670c96faa0 \
  bash /reference/prepare-artifacts.sh /src /out
```

The script archives exactly runtime revision
`288a7b9c6c533b9842de62a6312fac49b3c3a83f`, builds its native feature, downloads
its pinned public complexity fixture, and writes binary/model checksums and
source/lock records. The model is `cnuland/llm-d-sc-complexity`, revision
`c5f55ef419d268ba843c544dc00988d1e9878044`. Its content digest is pinned in
`gateway-embedded.yaml`. The script refuses to overwrite an existing binary;
use a fresh output directory for another build.

`protoc` is still required by this upstream runtime. The disposable builder
installs it; server-free packaging and dependency/image/FIPS dispositions remain
open. Build tools installed from OS repositories are not a qualified release
build environment. This Rust image is a reference runtime, not the shipping image.

Changing the model means qualifying a compatible complexity artifact, updating
its verified digest and policy revision tuple where policy is used, and following
the runtime's restart/ownership rules. This does not select downstream LLM models.

## Stage, deploy, and place workloads

Use an isolated non-production project with a default storage class. The PVC
requests 2 GiB and ReadWriteOnce access. These manifests rely on OpenShift's
restricted SCC to assign the UID and filesystem group; plain Kubernetes needs
an administrator-approved non-root UID/group and writable volume ownership.
No privileged SCC, service-account token, host mount, or GPU is required.

Before first staging, choose placement appropriate to the storage topology.
For a two-worker repeat, set matching generic node selectors on the staging pod
and gateway pod template, and put the synthetic upstream on the other worker.
An administrator supplies those labels/selectors. No node identities are bundled.
Do not bind a zonal PVC on a support node and then demand a gateway in another zone.
The base manifests leave placement to the scheduler and can share one node.

```bash
oc new-project embedded-classifier-reference
oc apply -f "$reference_dir/storage.yaml"
oc apply -f "$reference_dir/staging.yaml"
oc wait --for=condition=Ready pod/reference-artifact-staging --timeout=180s
oc cp reference-artifacts/. reference-artifact-staging:/artifacts/
oc exec reference-artifact-staging -- sh -ec 'cd /artifacts && sha256sum -c SHA256SUMS'
oc delete pod/reference-artifact-staging --wait=true
oc apply -k "$reference_dir"
oc rollout status deployment/reference-upstream --timeout=300s
oc rollout status deployment/embedded-gateway --timeout=300s
```

The artifact mount is read-only in the gateway; receipts use a separate emptyDir.
The single-replica gateway uses Recreate because the artifact volume is RWO.
The process verifies and warms the model during pipeline construction. Invalid
initial configuration/model causes process exit and no Ready endpoint. The TCP
startup probe allows up to five minutes; tune it using measured load/warmup time
on the intended artifact/platform. It is not a continuous inference-quality probe.
Pipeline reload failure retains a previously serving pipeline; this template's
ConfigMap rollout uses a pod restart and is not a new live-reload controller.

## Check actual evidence

In another terminal:

```bash
oc port-forward service/embedded-gateway 8080:8080 8081:8081
```

Then send ordinary and eligible requests and collect the correlated receipts:

```bash
python3 "$reference_dir/smoke.py" send --output reference-requests.json
oc exec deployment/embedded-gateway -- cat /receipts/access.jsonl > reference-access.jsonl
python3 "$reference_dir/smoke.py" verify --requests reference-requests.json --receipts reference-access.jsonl
```

The checker requires factual SIMPLE and induction REASONING evidence with
`outcome=classified` and `usable=true` for the exact request IDs. It rejects an
HTTP-success-only/overload receipt. Ordinary HTTP forwarding is checked; this
smoke test does not replace the runtime PR's automated zero-classifier-call,
degradation, body/SSE preservation, cancellation, or reload regression tests.

For a classifier-off functional baseline at identical gateway limits:

```bash
oc set env deployment/embedded-gateway GATEWAY_CONFIG=gateway-off.yaml
oc rollout status deployment/embedded-gateway --timeout=300s
```

Restart the port-forward after the pod changes, then:

```bash
python3 "$reference_dir/smoke.py" send --output reference-off-requests.json
oc exec deployment/embedded-gateway -- cat /receipts/access.jsonl > reference-off-access.jsonl
python3 "$reference_dir/smoke.py" verify --off --requests reference-off-requests.json --receipts reference-off-access.jsonl
oc set env deployment/embedded-gateway GATEWAY_CONFIG=gateway-embedded.yaml
oc rollout status deployment/embedded-gateway --timeout=300s
```

Receipts are per-pod and disappear on replacement; collect them before switching.
Three functional requests do not establish throughput or a p95/p99 acceptance pass.
For performance, keep placement/resources/body/cache state/load identical across
arms, warm client connections continuously, and retain request/resource receipts.
The historical campaign used an earlier prototype; its results do not qualify a
fresh rollout of this review-fixed source or this adapted synthetic server.

## Handoff to #2567

Reuse the initialization, validated evidence, reload and worker/budget behavior
from #2574/#2583. Do not write a second adapter. Decide and qualify:

- Published gateway and ModelCar OCI digests and provenance, registry and payload ownership.
- Model delivery/mount method, storage/placement, installer/controller integration.
- Supported OpenShift/RHOAI versions, UID/volume permissions and probes.
- Disabled installation without artifact initialization, upgrade and rollback of the compatible image/model/config tuple.
- Demo dependency/FIPS dispositions and performance against the intended shipping build.
- Joined model/pool/authorization/EPP validation with #2428 and the QE owner.

This configuration is producer-only; use the runtime PR's published embedded
policy example for producer-to-policy handoff. Installing this template does not
establish a two-pool product deployment or implement a ModelCar publication path.
No namespace, node or storage is deleted automatically. To stop the reference,
delete the two Deployments and Services by name; retain the artifact PVC until
its contents are no longer needed.
