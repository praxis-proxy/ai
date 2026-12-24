# Semantic inference pipeline

Use this order on a Chat Completions listener that combines model selection,
model-aware admission, request guardrails and llm-d endpoint picking.

```mermaid
flowchart TD
  parse[Identify inference operation and pre-read body] --> mode{Listener routing mode}
  mode -->|Respect client| explicit[Validate client model]
  mode -->|Auto route| classify[Classify extracted conversation]
  classify --> map[Policy selects a public model or rejects]
  explicit --> stamp[Commit public body model and trusted model header]
  map --> stamp
  stamp --> admit[Authorize public model and admit against quota]
  admit --> screen[Screen inference payload and apply redactions]
  screen --> route[Resolve the model to a permitted pool]
  route --> epp[Run that pool's EPP]
  epp --> worker[Select endpoint and forward]
```

During bounded body pre-read, run the classifier before `model_selection` and
give them the same method/path scope. Omit the classifier on respect-client or
disabled listeners. A missing client model does not enable auto-routing. The
classifier receives extracted conversation input. If it requires trusted
identity, that identity must exist before pre-read. Ordinary request hooks run
after pre-read and cannot provide it.

`model_selection` is the single writer of `X-Gateway-Model-Name` and replaces
client copies of the header. For Core policy, place a read-only policy with an
LLM route after selection and before other body writers. Core evaluates that
route on the public body model at end-of-stream. A streaming HTTP policy can
finish authorization on the first chunk, before selection commits.
Request-hook authorization and quota see the committed header.

Give each model-aware quota filter (or its enclosing chain) an exact
`when: {methods: [POST], path: /v1/chat/completions}` condition. Model
selection must cover that operation and fail closed. Use fixed reservations
for every rule when the key, rule match or filter condition reads the stamp.
A single body-based rule moves the whole limiter into pre-read. This requirement applies in both routing modes, including
respect-client pipelines without guardrails or EPP. Independent limiters, such
as a global limiter scoped to embeddings, can still estimate from the body.
For limiters that can run on Chat Completions, every model key dimension must read the configured stamp, including dimensions
in composite keys. The
unqualified `model` dimension reads `X-Model`. An allowed fallback follows
the same admission path as an ordinary selection.

Quota admission reserves tokens before screening. If NeMo blocks the request,
the fixed reservation stays charged even though the worker received no request.
Reservation accounting is tracked in [#2351](https://github.com/praxis-proxy/ai/issues/2351).

The validator recognizes a Core `policy` covering chat after selection and a
`token_rate_limit` that reads the selected model as admission. For custom admission,
such as an `http_callout` that authorizes the stamped header, place it after
selection and explicitly defer request guardrails until after that callout.
Deferred request guardrails can be chained. Each screens the previous guardrail's
output, and the worker receives the final screened body. For example, one NeMo
provider can mask a customer name before a second provider screens ticket numbers.
Place independent selected-upstream body writers after the last deferred guardrail.

Listeners without model-aware admission can retain pre-read guardrails, including combined request and response screening.
On listeners with model-aware admission, request guardrails screen the inference payload after admission. Use the
[deferred guardrail example](../../examples/configs/model-selection-guardrails.yaml)
to configure request-only screening in that phase. A redaction updates the
buffer visible to deferred EPP and is committed before forwarding. Keep
screened content intact in later hooks. Backend model-name translation may
change the provider-facing model name while keeping the authorized public
identity. A denial halts processing before the next stage.
An `iterative_request_router` can dispatch inference inside its request hook,
so place model-aware admission and request guardrails before it.

Use the existing router and EPP lifecycle. For a fixed deployment where each
public model resolves to exactly one pool, gate each deferred EPP on that
model's trusted stamp after routing. Set `required_pool` on each picker to
the name of its pool. The picker compares it with Core's selected cluster and
rejects before opening a gRPC stream if a conditional router was skipped or
routing selected a different pool. For deployments where a model can resolve
to multiple pools, bind EPP from the resolved pool in the serving integration.
After all pickers, use an unconditional `endpoint_selector` with
`required: true` and `source_header: x-gateway-destination-endpoint`.
If no picker matches, the selector rejects the request before fallback balancing.
Keep this sequence on the main chain and retain worker response reporting.

For example, with auto-routing enabled, a request for `small` may be classified
as reasoning and mapped to `reasoning`. Authorize and charge quota to
`reasoning`, screen the request and invoke the reasoning pool's EPP. If model
authorization denies it, neither the guardrail provider nor EPP receives the
request. In respect-client mode the same request keeps `small`, with no
classifier call.

## Verification

The local HTTP/gRPC tests use controlled classifier evidence and an authorization
witness, a Core LLM policy, the complexity policy, guardrails, quota, and
distinct EPP/worker test servers.

To verify exported traces locally, run the collector-backed test:

```console
cargo test --locked -p praxis-tests-integration --no-default-features --features complexity-policy,opentelemetry --test semantic_otel
```

For the native classifier, set `EMBEDDED_CLASSIFIER_MODEL_DIR` to the
[verified model directory](../guides/embedded-classifier.md) and run:

```console
cargo test --locked -p praxis-tests-integration --no-default-features --features llmd-semantic-classifier,opentelemetry --test semantic_otel -- --ignored
```

For deployment acceptance, build `praxis-ai-proxy` with `otlp-export` and
set `telemetry.otlp_endpoint` to the collector. See [OpenTelemetry routing
semantics](opentelemetry.md) for endpoint precedence and export scope. Enable DEBUG for
`praxis_filter::pipeline::http_utils` and `praxis_ai_filters::inference`
using `runtime.log_overrides`. Export a sampled request. The default INFO
level omits the detailed filter spans and routing events.
Forwarding a W3C `traceparent` works independently of export. The access-log
`trace_id` field comes from the active OpenTelemetry span.
Use `filter.name` and `filter.phase` to identify classification, selection,
admission, screening, routing and EPP within that trace. On the complexity
policy path, look for the `semantic model stamped` and `semantic pool selected`
events. They carry the effective public model. Use their shared `trace_id` to
join them to the gateway access log. The log's configured `request_id` field
can reflect a caller-supplied `X-Request-ID`. The second event also shows the selected
pool. Check the chosen worker against the authorized model and verify that the
disabled path has no classifier calls. The real classifier handoff and
Authorino policy still need joined verification with #2338 and the serving
integration.
