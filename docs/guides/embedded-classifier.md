# Try embedded complexity classification

This guide is for operators evaluating the experimental native classifier.
It does not select the project's first backend or qualify a release image.
For build/image evidence and the deployment handoff, follow
[gateway qualification](../developing/embedded-classifier-qualification.md).

Install the [native build prerequisites](../developing/getting-started.md#requirements).
You also need a native C/C++ toolchain, the system OpenSSL development headers,
and `pkg-config`.
Build the gateway with the classifier feature enabled.

```console
cargo build --locked -p praxis-ai-proxy --bin praxis-ai \
  --no-default-features --features llmd-semantic-classifier
```

Praxis pins [the upstream 0.3 merge][classifier-pin] from
[llm-d-sc #61][classifier-release] with `default-features = false`. This
selects native Candle inference without the classifier's gRPC server,
protobuf generation, or ONNX Runtime. The build requires no system `protoc`.

For an experimental image using `Containerfile`, pass
`--build-arg PRAXIS_AI_FEATURES=full,llmd-semantic-classifier` to the container
build. This recipe trims the workspace and runs Cargo without `--locked`, so it
can re-resolve dependencies. For image qualification, record the effective
`Cargo.lock` or dependency inventory and the digests of both the builder and
runtime base images. Standard and FIPS profiles leave the classifier off by default.
[Praxis AI #2622][classifier-fips] tracks classifier-enabled FIPS qualification.

The workspace pins temporary `gemm` 0.19.0, `pulp` 0.22.3 and `tokenizers` 0.23.2
patches replacing archived `paste` macros with maintained `pastey`. Their matrix,
SIMD and tokenization implementations are unchanged. The dependency aliases
follow [gemm #36](https://github.com/sarah-quinones/gemm/pull/36) and
[tokenizers #1834](https://github.com/huggingface/tokenizers/pull/1834). Remove
these pins after compatible maintained releases are available.

Run `python3 scripts/fetch-classifier-model.py target/classifier-model` to
fetch and verify the pinned fixture. For a local smoke test, mount it read-only at
`/models/complexity`, set `RAYON_NUM_THREADS=1`, and start Praxis with
[the example](../../examples/configs/embedded-classifier.yaml). The example
reuses the existing published-model policy/catalog; it is a controlled fixture.
Replace its upstreams and policy with an administrator-approved catalog.
For the OpenShift demo, use the [Developer Preview deployment profile](../operations/modelcar-readiness.md#render-and-deploy).

The producer runs before `model_selection` and only publishes evidence.
The existing policy owns mapping and degradation. Keep respect-client and
ordinary traffic on chains without the producer. Apply method/path conditions
before body pre-read. Classifier failures never select a fallback implicitly.
Pipelines and in-flight requests own the resident runtime. Compatible reloads
reuse it; a rejected first-enable candidate releases its ownership. After the
last owner drops, the executor closes and running forwards finish before their
resources are released. Re-enablement while an old native service is draining
rejects the candidate; retry after its forwards finish. This prevents a second
worker/admission pool overlapping old running work. Restart to change actively
owned worker settings.

Praxis owns the small fallible worker pool. The upstream classifier library
owns model inference, caching and single-flight behavior. If a worker
cannot start, construction closes the unpublished queue, joins any workers
already started, releases the candidate model and returns an error. The last
healthy pipeline remains usable and enabling classification can be retried.

Before touching the tokenizer or model, Praxis constructs a private Rayon pool
fallibly. Loading, warmup, tokenization and inference enter that same pool; the
classifier does not initialize Rayon's process-global pool. `RAYON_NUM_THREADS`
sets this pool's width. Budget its threads in addition to the native workers.
This shared width also limits model work executing across those workers; changing
the execution layout requires fresh performance evidence for the chosen load.
Failure to create the pool rejects the candidate, leaving the old pipeline
serving; restoring thread capacity allows a later enable to retry.

The 128-KiB raw-body cap is checked before admission. JSON extraction then runs
on the same bounded workers as inference, retaining the 16-KiB extracted-text
limit. One absolute deadline covers queue wait, extraction and inference.
If a caller stops waiting during a started parse, admission stays held until
that parse finishes; a subsequent native forward is skipped. A request rejected
at admission receives overload evidence before its JSON is inspected. Request
bytes are shared immutably with the worker and forwarded unchanged.

The same request deadline and receiver-closure signal cross Rayon's scheduling
wait. Embedding and ranking recheck both when their Rayon closure starts;
embedding checks again after tokenization before starting the model forward.
A forward already running keeps admission until completion.
If single-flight shares an expired leader result, a still-live follower retries
within its own original deadline and admission slot. Other runtime errors do
not retry; expired or disconnected followers stop.

See the [filter reference](../filters/routing/semantic_classifier.md) for
configuration and the supported `chat-text-v1` input profile.

Start with four native workers, total admission four, and enough pod CPU for
both the gateway and those workers. Admission includes parsing and running inference.
Increasing a queue does not create CPU capacity. A canceled or expired queued
job never starts; already-running inference finishes and retains admission.

The example explicitly uses a 100 ms classification budget. Historical spike
runs used 50 ms; long inputs took about 52 ms and often expired. The proposed
10% spike limit compares ordinary-route p99 with classification off/on at
matched limits and load. It is not a 10% limit on eligible-request latency.
A longer classifier deadline must be qualified under matched saturation load.

`ComplexityEvidence` is the existing transport-neutral consumer contract.
The producer validates revisions, complete rankings, known labels and finite
scores. Scores use the same f32 representation as the upstream protobuf. The pinned
spike artifact uses `llmd-anchor-cosine-f32-v1`, not probabilities. Artifacts
with a trained head use `llmd-trained-head-softmax-f32-v1`. Policy margins must
be qualified separately for each decision rule. The example's zero margin
only demonstrates integration; model-quality qualification remains open.
No client header is accepted as evidence. Policy application remains separate
from receiving usable evidence.

Use `semantic_classifier.outcome`, `.usable`, `.label`, and `.elapsed_us` in
Core's `access_log`. Native cache/admission/cancellation counters and queue-p99
microseconds are available under the same metadata prefix. Prometheus exports
`praxis_ai_classifier_outcomes_total` and `praxis_ai_classifier_seconds`, with
bounded outcome labels. No prompt, request ID, or session ID is a metric label.
Do not enable prompt-body logging when collecting benchmark receipts.
`.admitted` and `.queued` are point-in-time observations, not an atomic joint
snapshot. Queued depth includes canceled jobs awaiting worker discard;
`.max_admitted` is the high-water bound across queued and started work.

With OpenTelemetry enabled, the request trace includes `semantic_classify`.
The span records the verified `classifier_id`, `model_revision`,
`taxonomy_revision`, and `artifact_digest`.
Ranked results include the top label and raw margin. `classify_ms` measures the
classifier attempt, including queue time. The downstream complexity policy
records `degrade_reason` on the same span when it evaluates the result. The
span stays open until that policy decision, so its duration can exceed
`classify_ms`. Use `classify_ms` for classifier latency.
The telemetry contains no prompt content. Run the
[collector test](../architecture/semantic-pipeline.md#verification) to check
the trace and access log against the pinned model.

Import the [semantic routing dashboard](../../examples/dashboards/semantic-routing.json)
into Grafana and select the Prometheus datasource that scrapes the gateway.
It shows p95 classification latency, the fraction of policy decisions with a
degradation reason (fallbacks and rejections), and the complexity-label distribution.

Run `make test-embedded-classifier` for the named producer and native scheduler
suites. For real-model filter checks, set `EMBEDDED_CLASSIFIER_MODEL_DIR` to
an absolute path to the verified fixture, for example
`"$PWD/target/classifier-model"` from the repository root. Cargo runs unit tests
from the package directory, so a repository-relative value would not resolve.
Run the ignored `real_model_` tests
with `RAYON_NUM_THREADS=1`. Fresh performance receipts must identify the exact
source, lockfile, binary, model digest, cutoff, cache state and offered load.
The Linux startup regression needs Python 3 and an unprivileged user so that
`RLIMIT_NPROC` actually denies thread creation. It pauses a fresh child before
first model load, denies new threads, checks rejection and the old response,
then restores capacity and checks retry plus real classification.

## Qualified artifact identity

This first implementation accepts only the artifact below. `expected_digest`
is a verification pin, not permission to load arbitrary replacement weights or
tokenizers. Changing it to an unqualified content digest fails construction even
if the replacement is loadable. A new artifact needs an explicitly qualified
identity mapping and compatible policy pins; changing configuration alone is
insufficient. The upstream definition reports fixed revision strings, so those
strings alone cannot establish the identity of arbitrary mounted bytes.

| Identity | Qualified value |
|---|---|
| ModelCar digest | `blake3:d6a7f9582d3af81a88673f53c9512427c6d13c35f9fc93ec574840d4841cf995` |
| Classifier | `complexity` |
| Model and tokenizer revision | `c5f55ef419d268ba843c544dc00988d1e9878044` |
| Taxonomy revision | `scr-default-anchors-v1` |
| Score semantics | `llmd-anchor-cosine-f32-v1` |

Enable the normal metrics endpoint and send a qualification request before
checking `praxis_ai_classifier_model_info`. It is set to 1 when the producer
handles a request, and to 0 when the last resident pipeline/request owner drops.
Labels are `artifact_digest`, `model_revision`, `tokenizer_revision`, and
`taxonomy_revision`; the single qualified tuple bounds the series count. This
is not a readiness probe: old native work can still be draining after the metric
becomes 0. Use deployment readiness and correlated request evidence as well.
For deployment upgrade verification, keep a scrape after a qualification
request before the rollout and another after readiness and a qualification
request on the new deployment. Record the active `model_revision` and
`artifact_digest` from each scrape. This check requires two qualified ModelCars.

[classifier-fips]: https://github.com/praxis-proxy/ai/issues/2622
[classifier-pin]: https://github.com/llm-d-incubation/llm-d-semantic-classifier/commit/27f58f699f99b47875be07165ea2324feec50b60
[classifier-release]: https://github.com/llm-d-incubation/llm-d-semantic-classifier/pull/61
