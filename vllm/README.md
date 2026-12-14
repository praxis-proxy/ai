# vLLM Containers

Pre-built [vLLM](https://docs.vllm.ai/) container images with an inference
model baked in at build time, eliminating runtime download latency. Two
registries, one flow:

- **GPU** — published to `ghcr.io/praxis-proxy/vllm-gpu` from
  [`Containerfile`](Containerfile), described by [`images.json`](images.json),
  built and published by `.github/workflows/vllm-gpu-container.yaml`.
- **CPU** — published to `ghcr.io/praxis-proxy/vllm-cpu` from
  [`Containerfile.cpu`](Containerfile.cpu), described by
  [`images-cpu.json`](images-cpu.json), built and published by
  `.github/workflows/vllm-cpu-container.yaml`. See [CPU images](#cpu-images).

Every image this repository publishes is described by the manifest next to its
Containerfile, which is the single source of truth for each one's tag, model,
and pinned model revision. The container workflow expands that manifest into
its build matrix, and the consuming workflows read their entry from it rather
than keeping their own copy of the pins.

| Key | Tag | Model | Consumed by |
| --- | --- | --- | --- |
| `text` | `:Qwen3-8B` | `Qwen/Qwen3-8B` | `vllm-integration.yaml` full GPU Responses suite |
| `vision` | `:Qwen3-VL-4B-Instruct` | `Qwen/Qwen3-VL-4B-Instruct` (revision-pinned) | `anthropic-vllm-vision.yaml` nightly: Anthropic SDK images and OpenResponses/OpenAI SDK image acceptance |

## Requirements

- Docker with [BuildKit](https://docs.docker.com/build/buildkit/) enabled
  (default in Docker 23+), or Podman 4+; required for the `# syntax=`
  directive and `--secret` mounts used below.
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  on the host, so `docker run --gpus all` (or
  `podman run --device nvidia.com/gpu=all`) can expose the GPU to the
  container.

## Default model

CI defaults to [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B), the same
model the full GPU suite in `vllm-integration.yaml` serves (`VLLM_GPU_MODEL`).
The suite reuses the published build of that image when it matches its
checkout, and builds from source when it does not.

The 8.19 B bf16 checkpoint is ~15.3 GiB of weights. It needs a card with enough
VRAM left over for a KV cache; the CI runner is a `g5.xlarge` (A10G, 24 GiB,
compute capability 8.6), which also gives it bfloat16 and FlashAttention-2.
`INFERENCE_MODEL` builds any other HuggingFace ID — on a smaller card, a
quantized variant such as
[`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ) (~5.7 GiB int4)
fits where the bf16 checkpoint does not.

## Building

```console
docker build \
  --build-arg INFERENCE_MODEL=Qwen/Qwen3-8B \
  --tag vllm-gpu:Qwen3-8B \
  --file vllm/Containerfile \
  .
```

For gated models that require a HuggingFace token:

```console
docker build \
  --build-arg INFERENCE_MODEL=meta-llama/Llama-3.1-8B \
  --secret id=hf_token,env=HF_TOKEN \
  --tag vllm-gpu:Llama-3.1-8B \
  --file vllm/Containerfile \
  .
```

To bake a specific model revision, pass `INFERENCE_REVISION` with the full
Hugging Face commit hash. The `vision` entry in [`images.json`](images.json)
pins `Qwen/Qwen3-VL-4B-Instruct` this way, so the nightly Anthropic SDK image
tests compare against fixed weights.

```console
docker build \
  --build-arg INFERENCE_MODEL=Qwen/Qwen3-VL-4B-Instruct \
  --build-arg INFERENCE_REVISION=ebb281ec70b05090aa6165b016eac8ec08e71b17 \
  --tag vllm-gpu:Qwen3-VL-4B-Instruct \
  --file vllm/Containerfile \
  .
```

## Running

```console
docker run --gpus all -p 8000:8000 vllm-gpu:Qwen3-8B \
  --model /opt/vllm/models/Qwen/Qwen3-8B \
  --max-model-len 4096 \
  --served-model-name Qwen/Qwen3-8B \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser deepseek_r1 \
  --gpu-memory-utilization 0.9
```

Note the asymmetry between the two model names: the **image tag** uses the
short form (`Qwen3-8B`, the HuggingFace ID with its org prefix stripped),
while `--served-model-name` uses the **full** ID (`Qwen/Qwen3-8B`). The
integration suite defaults `VLLM_MODEL` to the full ID, so serving under the
short name would make every test request 404.

The flags above match what CI serves, and come from the shared
[`start-vllm`](../.github/actions/start-vllm/action.yml) action —
`--enable-auto-tool-choice`/`--tool-call-parser` are required by the tool-loop
tests, and `--reasoning-parser` by the reasoning-content tests.

These are test-suite flags, not a template for interactive use. The
reasoning-content tests need a model that thinks out loud, which makes agentic
clients misbehave; for driving Codex, Claude Code, or OpenCode through Praxis,
use the reasoning flags in
[Run your Code Harness through Praxis and vLLM](../docs/developing/cli-vllm-through-praxis.md)
instead.

Additional flags for larger GPUs:

```console
--max-model-len 32768
--enable-chunked-prefill
--enable-prefix-caching
```

## Health check

```console
curl http://localhost:8000/health
```

## Verifying the image on a GPU node

A `/health` probe only proves the server booted. To prove the image actually
serves Praxis traffic, run the repository's live-vLLM coverage against it —
the same `critical_vllm` subset CI gates on:

```console
# 1. Start the image on the GPU (see "Running" above), then:
cargo build -p praxis-ai-proxy --no-default-features \
  --features standard,openai-all,store-sqlite

# 2. OGX backs the file_search / file_resolve tests in the critical set.
uv run --with-requirements tests/integration/ogx-constraints.txt \
  ogx run starter --insecure &

# 3. Drive real Responses API traffic through Praxis into the GPU image.
VLLM_TEST_BACKEND=live VLLM_MODEL=Qwen/Qwen3-8B \
  uv run tests/integration/sdk/openai/test_openai_responses_vllm.py \
  -s -m "critical_vllm"
```

Drop `-m "critical_vllm"` to run the complete live Responses suite. The
nightly GPU job runs that full suite with a PostgreSQL response store, against
the published image when it matches the checkout.

## CI

The `.github/workflows/vllm-gpu-container.yaml` workflow is the **sole
publisher** of `ghcr.io/praxis-proxy/vllm-gpu`. It builds, tests, and publishes
every image in [`images.json`](images.json) on a GPU runner, in that order — a
failing test skips the push, so an image is never published untested. The two
images build as separate matrix legs, one at a time (a single self-hosted agent
runs one job at a time, and each leg wants the whole GPU and most of the disk).
`fail-fast` is off, so one model's failure does not withhold the other's build.

The test stage is not a bespoke smoke check, and it is matched to the model:

- **text** — starts the freshly built image on the GPU, builds Praxis, starts
  OGX, and runs
  `tests/integration/sdk/openai/test_openai_responses_vllm.py -m critical_vllm`
  with `VLLM_TEST_BACKEND=live`. That is the same suite, same marker, and same
  [`start-vllm`](../.github/actions/start-vllm/action.yml) /
  [`wait-vllm`](../.github/actions/wait-vllm/action.yml) actions the
  `vllm-live-cpu` job in `vllm-integration.yaml` uses against the CPU image, so
  GPU and CPU images are held to one standard.
- **vision** — serves the image behind a bearer token and runs the official
  Anthropic SDK image requests in
  `tests/integration/sdk/anthropic/test_anthropic_messages_vllm.py -k image`,
  the only tests that exercise a vision model at all.

Triggers:

- **Push to `main`** (when `Containerfile`, `images.json`, the GPU build or
  image-resolution actions, the vLLM start/wait actions, the EC2 runner
  actions, or the workflow changes) — builds, tests, and pushes.
- **Same-repository pull request** / **merge queue** — builds and tests only;
  nothing is pushed. Fork and Dependabot PRs skip the secret-backed GPU runner.
- **Manual (`workflow_dispatch`)** — an `images` input selects `both` (default),
  `text`, or `vision`, so a single image can be republished without paying for
  the other; `gpu_instance_type` overrides the EC2 instance type. Pushes the
  moving and commit-pinned tags but not `:latest`.

### Published tags

Each image publishes the same three coordinates:

| Tag | Mutability | Purpose |
| --- | --- | --- |
| `:<tag>` (e.g. `:Qwen3-8B`) | moves | Newest validated build. What the consuming workflows resolve. |
| `:<tag>-<commit sha>` | immutable | Keeps one exact build addressable after `:<tag>` moves — qualification evidence and bisects need to name a specific image. Write-once: a rerun of the same commit republishes the moving `:<tag>` but never replaces it. |
| `:latest` | moves | Push to `main` only, and only for the manifest's default (`text`) image, so two models cannot race to clobber it. |

The tag is derived from the model ID with the org prefix stripped
(`Qwen/Qwen3-8B` → `Qwen3-8B`). Gated models are supported via the
`HUGGING_FACE_HUB_TOKEN` repository secret.

### How consumers reuse a published image

`vllm-integration.yaml` (full GPU suite) and `anthropic-vllm-vision.yaml` both
consume rather than rebuild. Each calls
[`resolve-vllm-gpu-image`](../.github/actions/resolve-vllm-gpu-image/action.yml),
which pulls `:<tag>` and keeps it **only** when the image's provenance labels
match that checkout:

| Label | Compared against |
| --- | --- |
| `praxis.vllm.containerfile-sha256` | `sha256sum vllm/Containerfile` in the checkout |
| `praxis.vllm.inference-model` | the manifest entry's `model` |
| `praxis.vllm.inference-revision` | the manifest entry's `revision` |

Anything else — no published tag, an unreachable registry, or differing
provenance — falls back to building from source, so a PR that edits the
`Containerfile` or repins a model is still validated against the image it
actually describes, and a lagging or broken publish never breaks a consumer.
[`build-vllm-gpu`](../.github/actions/build-vllm-gpu/action.yml) stamps those
labels, along with `org.opencontainers.image.revision` and
`praxis.vllm.base-image` (read out of the `FROM` line rather than repeated, so
a base bump cannot leave the recorded value behind).

### GPU runner

No GPU runner is permanently registered for this repository, so the workflow
provisions one for the run, exactly as the nightly GPU jobs in
`vllm-integration.yaml` do:

1. `gpu-start-runner` launches an ephemeral EC2 instance via AWS OIDC using the
   shared [`start-ec2-runner`](../.github/actions/start-ec2-runner/action.yml)
   action, and exports the dynamically generated runner label.
2. `build-test` sets `runs-on` to that label.
3. `gpu-stop-runner` runs with `if: always()` and terminates the instance via
   [`stop-ec2-runner`](../.github/actions/stop-ec2-runner/action.yml), so a
   failed or cancelled build never leaks an instance.

The default instance type is `g5.xlarge` (A10G, 24 GiB), matching
`GPU_INSTANCE_TYPE` in `vllm-integration.yaml`; `gpu_instance_type` overrides it
for transient capacity shortages. The build job still checks `nvidia-smi` before
the multi-gigabyte build starts, and detects Docker or Podman to select
`--gpus all` or `--device nvidia.com/gpu=all` accordingly.

## Base image updates

The `FROM` directive in `Containerfile` is one of the five sites that record the
vLLM base image pin. `cargo xtask bump-pins` rewrites all five — this file, the
`base_image` of the Claude Code, OpenCode 1.x, and Codex pin manifests under
`tests/integration/fixtures/`, and `VLLM_GPU_IMAGE` in `vllm-dev-endpoint.yaml`
— and `cargo xtask check-pins` (part of `make lint`) fails if any of them
disagree, so a bump has to land as one change. The weekly `Bump Pins` workflow
opens that change as a draft PR. The Qwen3-8B acceptance lanes serve the baked image
built from this file. A Codex candidate dispatch uses the same pinned
`base_image` directly to serve the selected checkpoint.

Dependabot deliberately does not manage this file. It understands only the
`FROM` line, so the PR it opens leaves the pin manifests and workflows stale and
cannot pass `check-pins`.

A base bump changes the Containerfile hash, so every consumer's provenance check
stops matching the published images until `vllm-gpu-container.yaml` republishes
them — consumers build from source in the meantime rather than serving a stale
base.

## CPU images

The CPU lanes serve model-baked images built `FROM` the official CPU wheel
image, `docker.io/vllm/vllm-openai-cpu`, pinned to the same upstream vLLM
release as the GPU `FROM` — `cargo xtask bump-pins` moves both in one change,
and `check-pins` fails if the two Containerfiles stop agreeing on the release
tag. `vllm/images-cpu.json` is the single source of truth for the CPU baked
images (tag, model, revision) and carries the upstream `base_image` pin, which
is why the manifest is one of the pin sites.

Published to `ghcr.io/praxis-proxy/vllm-cpu`. Gated models are not needed, so
no token is required beyond the public `hf download` the build performs.

| Key | Tag | Model | Consumed by |
| --- | --- | --- | --- |
| `chat` | `:Qwen3-0.6B` | `Qwen/Qwen3-0.6B` (revision-pinned) | `vllm-integration.yaml` (`vllm-live-cpu`, `vllm-decisions-cpu`), `openresponses-conformance.yaml` |
| `embeddings` | `:granite-embedding-125m-english` | `ibm-granite/granite-embedding-125m-english` (revision-pinned) | `vllm-embeddings.yaml` |

Building mirrors the GPU flow:

```console
docker build \
  --build-arg INFERENCE_MODEL=Qwen/Qwen3-0.6B \
  --build-arg INFERENCE_REVISION=c1899de289a04d12100db370d81485cdf75e47ca \
  --tag vllm-cpu:Qwen3-0.6B \
  --file vllm/Containerfile.cpu \
  .
```

No NVIDIA toolchain is involved; the publisher and the consumers all run on
hosted `ubuntu-24.04` runners. The official CPU image's worker needs
`--shm-size=4g --cap-add=SYS_NICE` and a ~0.4 RAM reservation
(`--gpu-memory-utilization` is a RAM fraction on CPU); the consuming
workflows pass those, along with `--dtype float32` for the Decisions. The
manifest's `chat` entry also carries eager-boot flags (`--enforce-eager`
with a bounded KV cache) as `extra_serve_args`, because the CPU inductor
compile can outlast any readiness window on a contended hosted runner; the
consuming lanes read them from the manifest rather than repeating them. A
failing worker boot is otherwise indistinguishable from a crash — keep
`-e PYTHONFAULTHANDLER=1` in place when debugging it.

### CI

The `.github/workflows/vllm-cpu-container.yaml` workflow is the **sole
publisher** of `ghcr.io/praxis-proxy/vllm-cpu`, mirroring
`vllm-gpu-container.yaml`: expand `images-cpu.json` into a matrix, build,
validate live, publish — in that order, so an image is never published
untested. Triggers:

- **Push to `main`** (when `Containerfile.cpu`, `images-cpu.json`, the shared
  vLLM actions, or the workflow changes) — builds, tests, and pushes.
- **Pull request** (forks included; Dependabot excluded) / **merge queue** —
  builds and tests only; nothing is pushed. A fork PR carries no publish
  credentials and the models are public, so fork contributions exercise the
  build path here too; the GPU publisher keeps its same-repository gate
  because it needs AWS credentials and the runner PAT.
- **Manual (`workflow_dispatch`)** — an `images` input selects `both`
  (default), `chat`, or `embeddings`.

The validation gate is the repository's own live coverage, run against the
freshly built image:

- **chat** — starts the image, builds Praxis, starts OGX, and runs
  `tests/integration/sdk/openai/test_openai_responses_vllm.py -m critical_vllm`
  with `VLLM_TEST_BACKEND=live`, exactly as `vllm-live-cpu` runs it.
- **embeddings** — serves the image with `--runner pooling` behind a Praxis
  gateway and runs `tests/integration/sdk/openai/test_vllm_embeddings_live.py`,
  exactly as `vllm-embeddings.yaml` serves it.

Published tags follow the GPU scheme: `:<tag>` moves, `:<tag>-<commit sha>` is
immutable, and `:latest` is claimed only by `chat` on pushes to `main`.

### How consumers reuse a published image

Same contract as the GPU images, through the same actions with their
`manifest` and `containerfile` inputs (defaults are unchanged, so the GPU
call sites behave exactly as before): pull `:<tag>`, keep it only when the
`praxis.vllm.*` provenance labels match the checkout's `Containerfile.cpu`
sha256, model, and pinned revision, else build from source. A base bump
changes that sha256, so a vLLM bump republishes `vllm-cpu` on the merge to
`main`; until then, consumers build from source rather than serve a stale
base.

### Base image updates

A base bump changes two files in one change: `FROM` in `Containerfile.cpu`
and `base_image` in `images-cpu.json`, rewritten by `cargo xtask bump-pins`
(`--pin vllm` or `--pin vllm-cpu` — either selector moves both images as one
pair, because `check-pins` fails if the two Containerfiles carry different
release tags; a release missing either Docker Hub image skips the pair), and
`check-pins` fails if either site drifts. The weekly run's report lists the
CPU revalidation checklist alongside the GPU one.
