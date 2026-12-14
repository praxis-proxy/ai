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
client copies of the header. Authorization and model quota run on the committed
stamp in the request phase. Scope consumers to the same inference operation or
reject bypassed requests before they can use a client-supplied stamp. Use fixed
reservations with `token_rate_limit` to keep quota out of pre-read. The built-in
`key: model` reads `X-Model`. When keeping the default stamp, configure an
explicit header key instead. An allowed fallback follows the same admission
path as an ordinary selection.

Request guardrails screen the inference payload after admission. Use the
[deferred guardrail example](../../examples/configs/model-selection-guardrails.yaml)
to configure request-only screening in that phase. A redaction updates the
buffer visible to deferred EPP and is committed before forwarding. Keep
screened content intact in later hooks. Backend model-name translation may
change the provider-facing model name while keeping the authorized public
identity. A denial halts processing before the next stage.

Use the existing router and EPP lifecycle. For a fixed deployment where each
public model resolves to exactly one pool, gate each deferred EPP on that
model's trusted stamp after routing. For deployments where a model can resolve
to multiple pools, bind EPP from the resolved pool in the serving integration.
A model header alone cannot distinguish those pools. Require an EPP destination
in `endpoint_selector` and retain worker response reporting to EPP.

For example, with auto-routing enabled, a request for `small` may be classified
as reasoning and mapped to `reasoning`. Authorize and charge quota to
`reasoning`, screen the request and invoke the reasoning pool's EPP. If model
authorization denies it, neither the guardrail provider nor EPP receives the
request. In respect-client mode the same request keeps `small`, with no
classifier call.

## Verification

The local HTTP/gRPC tests use controlled classifier evidence and an authorization
witness, the actual complexity policy, guardrails and quota filters, and
distinct EPP/worker test servers. For deployment acceptance, capture the
classifier, selection, admission, guardrail, route and EPP spans under the same
request trace and check the chosen worker against the authorized model. Check
the disabled path has no classifier calls. The real classifier handoff and
Authorino policy still need joined verification with #2338 and the serving
integration.
