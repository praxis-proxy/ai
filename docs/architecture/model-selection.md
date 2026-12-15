# Client model intent

Owner: Praxis AI inference filters. Related issue:
[#2269](https://github.com/praxis-proxy/ai/issues/2269).

This design note describes the implemented model-intent boundary and the
remaining semantic-routing integration work. Administrators can opt into
semantic routing while preserving explicit client choices by default.

## Routing modes

`model_selection` has two administrative modes. Configure the incoming
inference Gateway's filter chain; separate listeners can use different
pipelines/modes. This implements a per-Gateway pipeline setting, not per-tenant
policy or a client toggle. Do not implement per-route variation using
body-skipping branch subchains.

- `respect_client`, the default: require a valid body `model`, stamp that
  trusted identity for routing, and never invoke semantic selection. Preserve
  body bytes. A difficult prompt does not override `model: small`.
- `auto_route`: allow an omitted model, disregard supplied model preferences,
  consume the producer's canonical classification outcome, and write the Policy
  Map's chosen public model into the body and routing header. Degraded outcomes
  use only an explicitly configured, Policy Map-permitted fallback.

See the [filter reference](../filters/routing/model_selection.md) for fields
and the [runnable example](../../examples/configs/model-selection.yaml).

Each request uses its pipeline's immutable mode. This filter does not implement
chat affinity: any session stickiness belongs to the semantic policy
integration. A chat started with an explicit small model can subsequently use
an admin-enabled auto-route endpoint. The selector then applies classification
and any configured session policy; switching models is possible, not
guaranteed. The client must supply its API's required history.
Provider-specific retained state is not migrated between models by this filter.

## Choosing a model filter

Use `model_to_header` for permissive body-field promotion in existing
pipelines. It continues when `model` is missing and does not provide an
effective-model response-header contract.

Use `model_selection` when the incoming Chat Completions pipeline needs an
explicit client-model requirement or an administrative switch to automatic
selection. Switching modes keeps the configured routing header, effective-model
metadata, and response reporting consistent. Validation of a supplied model is
shared across its modes; a missing model is rejected in `respect_client` and
passed to the selector in `auto_route`.

Both filters promote the body model on the valid respect-client path, but they
are not interchangeable: a request without `model` continues through
`model_to_header` and receives 400 from `model_selection` in respect mode.
Replace permissive promotion on the selection path rather than installing
competing writers of the same routing header. `openai_responses_model_rewrite` owns
static aliases/defaults; existing promotion and rewrite defaults are unchanged.

Both filters use `model_field` for duplicate-aware inspection: `scan` serves
promotion and respect-client inspection without building a JSON tree, while
`parse_object` gives auto-route the owned object needed for semantic input.
That selector boundary uses `serde_json::Value` and requires representable
numbers; respect-client forwards unrelated numbers such as `1e400` unchanged.
Auto-route uses the borrowed scanner
to locate the original model value for byte-preserving replacement. Both also use
`promotion::parse_dedicated_promotion_header` for header configuration validation.
Runtime publication currently has separate paths: promotion delegates to Core's
`JsonBodyFieldFilter`, while selection publishes the final effective model
through Core's mutation mechanism. A shared publication helper must preserve
the legacy promotion contract, remove client/earlier values consistently, and
respect pre-read mutation ordering. Strict model-intent policy and response
reporting remain selection responsibilities.

## Placement and ownership

```mermaid
flowchart TD
    A[JSON inference request] --> P[semantic classifier producer]
    P -->|typed canonical outcome| B[model_selection]
    B --> C{Admin mode}
    C -->|respect_client| D[Explicit client model; zero selector calls]
    C -->|auto_route| E[validate evidence contract and margin]
    E --> F[normal Policy Map mapping]
    E -->|degraded| G[configured Policy Map fallback or rejection]
    F --> H[effective body model and trusted stamp]
    G -->|fallback| H
    G -->|reject| X[Return error before model quota]
    D --> H
    H --> I[Model-aware authorization/quota and guardrails]
    I --> J[Fail-closed BBR pool router; unknown = 404]
    J --> K[Selected pool EPP chooses replica]
    K --> L[Response with effective identity header]
```

Place this filter before API validation requiring a model, aliases/defaults,
model-aware authorization/quota, guardrails, and pool routing. Identity
authentication may supply trusted facts separately. The pipeline integration
owns the assembled production order. Run body filters in the main incoming
chain: branch subchains skip required body hooks. Inspection inherits core's
configured body limits.

When a later `openai_responses_model_rewrite` maps an alias, selection's header
keeps the public effective identity (the client alias in respect mode). For
example, a `codex-*` rewrite can change the body model from `codex-mini` to
`llama-3.3-70b` while `X-Gateway-Model-Name` remains `codex-mini`. A router using
that selection header must match the allowed public aliases, such as
`codex-mini`, rather than the rewritten backend name. When adapting the
[model-rewrite example](../../examples/configs/openai/responses/model-rewrite.yaml),
change only the `POST /v1/chat/completions` routes to selection's header and
allowed public alias values. Keep `/v1/responses` routes on the rewriter's
`x-praxis-ai-effective-model` header: selection bypasses Responses and does not
stamp its header there. Selection's header name must differ from the rewriter's
promotion header so rewriting cannot overwrite the trusted selection stamp.
A wildcard rewrite does not create public alias routes; keep unknown chat
aliases unmatched, including by catch-all routes.

For model-aware `token_rate_limit` rules, align the quota header with selection's
routing header and use fixed reservations for **every** rule in that limiter
(`reserved_tokens` or `estimation.strategy: fixed`). Body-dependent estimation
moves the limiter into pre-read, before the selected header has been applied.
The `key: model` shorthand reads `X-Model`: set selection's `header: X-Model`
when using that key. To retain `X-Gateway-Model-Name`, configure the limiter's
explicit header matcher/key to read it instead. A separate client-supplied
`X-Model` must not determine quota for a model selected under another header.

The initial endpoint scope is `POST /v1/chat/completions` (query strings do not
change matching). Other methods, catalog/health requests, Responses, Anthropic,
MCP, and A2A bypass selection. The example rejects non-POST requests to the chat
path with 405 and `Allow: POST` before selection or routing, so client-supplied
model headers cannot route those requests to a pool. This method guard belongs
to the assembled chain; the selection filter itself still bypasses other
operations. Configure the filter's existing conditions as in
the example to also exclude its pre-read buffering requirement:

```yaml
conditions:
  - when:
      methods: [POST]
      path: /v1/chat/completions
```

The pinned Core adapters call `FilterPipeline::request_body_mode_for` before
reading the body, excluding requirements ruled out by these method/path
conditions. Without them, the filter's endpoint guard skips
selection but its static `StreamBuffer` requirement still applies. Other
applicable filters can require buffering. The condition planner was merged into
Core `main` in [Core PR #1733] and is included in the locked Core revision.
Additional protocols need an agreed extraction and policy contract; accepting
any JSON body is unsafe.

Matching chat requests still wait for the complete JSON: a late duplicate model
or malformed tail must be rejected before any request is sent to a pool.
Auto-route also needs the complete semantic input before selection and rewrite.
Early forwarding would require a separate streaming contract; this change does
not introduce one.

[Core PR #1733]: https://github.com/praxis-proxy/praxis/pull/1733

The routing header defaults to `X-Gateway-Model-Name`. On processed chat requests,
client copies and earlier pending values are removed before publishing the
effective value. Bypassed requests retain client-supplied values of this header.
On those requests, either remove or overwrite it in a separate step, or ensure
the router's routes do not match it; otherwise a client can choose a route by
sending the header. Do not install a later writer on the selection path; align
the router's model-header setting. An allowlisted router with **no catch-all backend**
owns catalog membership and the required unknown-model 404. This filter validates only JSON
and model identity, not prompts, roles, tools, or backend-specific parameter
ranges.

The same trust boundary applies to model-keyed quota. For example, with
`header: X-Model` and `key: model`, a bypassed `POST /v1/responses` can choose
its quota bucket by sending `X-Model`; rotating the value evades a per-model
limit. Scope the limiter to requests processed by selection using the same
filter-level `conditions`. Requests outside those conditions, including
`POST /v1/responses`, consume no quota from that limiter. If bypassed operations
still need quota, use a separate limiter for them, or keep the shared limiter
and remove or overwrite the configured model header in a separate step
**before the limiter runs**. Per-rule `match:` supports header values, not
method/path conditions. Preventing a route match alone does not protect quota
identity.

For KServe publisher IDs, [`llmisvc_model_provider_resolver`](../filters/routing/llmisvc_model_provider_resolver.md)
can follow selection with the same configured header. When its whole-body
`serde_json::Value` parse succeeds, it translates the backend body model and
preserves the public routing identity. An unrelated `1e400` value passes
respect-client inspection but prevents that resolver parse: the backend receives
`publishers/ns/models/small` unchanged rather than `small`. The routing header
still carries the public publisher ID. Pending trusted selection takes precedence
over the original client header, including when both body hooks share a context.

Proxy-owned `model_selection.mode`, `.original_model` (if supplied), and
`.effective_model` metadata retain the decision. LLM metrics prefer the
effective model over earlier API-parser metadata. Backend name translation can
follow selection while preserving the public routing identity.

## Semantic integration boundary

The producer publishes one `ClassificationOutcome` in `ctx.extensions` before
`model_selection` runs. The contract distinguishes validated `Classified`
evidence, `Abstained`, `NotAttempted`, unavailable/overload/timeout failures,
and invalid evidence. Producer adapters normalize their own transport or
executor errors. Degradation never imports or matches those producer types.

`ClassifiedEvidence::new` owns structural validation. It rejects empty or
single-entry rankings, duplicate or invalid labels, non-finite scores or
margins, and rankings that are not already in descending producer order. It
does not sort, normalize, or invent scores. `semantic_policy.margin` binds `T`
to exact score semantics and classifier, model, tokenizer, and taxonomy
revisions. `model_selection` owns the strict `top - second < T` check. Equality
is therefore not low margin; this describes the implemented predicate and is
not an accepted decision about a particular classifier threshold.

The host factory supplies `SemanticModelSelector` through
`ModelSelectionFilter::from_config_with_selector`. That integration is the
Policy Map boundary: valid sufficient-margin evidence uses normal mapping, and
degradation can resolve only the configured fallback reference. A denied or
unknown reference returns no fallback. Authorization, quota, guardrails,
routing, and metering remain later normal pipeline stages.

Selection runs during body pre-read, before ordinary `on_request` hooks. Only
identity established before pre-read is available to the Policy Map. It must
not recover a preference from the original client model or routing headers.
The parsed JSON object supplied to mapping has no top-level `model`.

This filter supplies no classifier producer, transport, scoring model, Policy
Map implementation, or EPP plugin. Stock registration has no Policy Map, so an
`auto_route` pipeline fails construction instead of treating build failure as
runtime unavailability. Integration tests use a typed producer double and a
deterministic Policy Map to verify the gateway decision, final stamp, and
distinguishable backend dispatch. They do not prove producer adapter,
cancellation, capacity-release, or live classifier interoperability.

The Policy Map integration has one final stamp writer: policy supplies its mapped
public model to this filter rather than separately stamping the header. Confirm
that boundary with policy and pipeline owners before wiring production; do not
install two competing writers. The epic's live auto-route acceptance test
remains dependent on production producer and Policy Map wiring.

`semantic_policy.fallbacks` contains Policy Map references, not model names.
`unavailable` also applies to timeout while the shared request budget remains;
an expired budget rejects. `abstain`, `invalid_evidence`, and `low_margin` are
independent explicit references. Overload always returns 503 and never falls
back. `not_attempted` must explicitly map unsupported/over-limit input to
`abstain` or `invalid_evidence`. Missing handoff evidence follows
`invalid_evidence`. No fallback field means reject.

Fallback and rejection publish bounded `model_selection.degrade_reason`
metadata: `unavailable`, `overload`, `timeout`, `abstain`, `low_margin`, or
`invalid_evidence`. `model_selection.classifier_cause` retains only the bounded
canonical cause. Raw errors and request content are not published. This reuses
the existing best-effort AI metadata facility pending the shared observation
integration.

The policy creates no timeout or retry. It checks an existing gRPC or iterative
router deadline when present. Caller cancellation drops the pending filter
future and cannot enter fallback; producer queue and in-flight capacity release
remain producer/runtime responsibilities.

## Validation and failures

The [filter reference](../filters/routing/model_selection.md) owns the model
validation rules and error statuses; rejected requests do not reach a serving
pool, and this filter reserves no quota.

Locally generated errors use the OpenAI JSON envelope even with `stream: true`;
no SSE response has been committed. Content never enters logs. Respect mode
borrows the model and preserves the body bytes, leaving other values to the
backend. Auto mode builds its selector's JSON tree once and locates the original
model token with the shared borrowed scanner and replaces only that value, or
appends the member when absent. Other bytes, including numeric tokens, remain
unchanged. Core repairs Content-Length.

## Playground, Studio, and catalog

Show the administrator's mode. Respect mode requires an explicit published
model. In auto mode label the picker automatic or disable it: a supplied model
does not choose the pool. Omitting `model`, adding `auto_route: true`, or
sending routing headers cannot enable auto-route.

On upstream responses to chat requests that published an effective model, this
filter replaces the configured model header with that identity, including for
streams, without changing or buffering the body. Other responses retain the
upstream header. Studio should treat the header as the effective selection only
for requests that published one, and may show the original choice separately.
Provider `response.model` can be a deployment
name; it must not be confused with public catalog identity. Browser deployments
must expose the header using their existing CORS policy. Catalog availability
does not predict which model the next automatic request will select.

No Studio/catalog UI repository is present here. This page describes its
consumer contract; UI changes belong in its owner repository.

## Release note

Existing rule-based accounts stay rule-based unless an administrator explicitly
enables auto-route. Adding `model_selection` without a mode uses respect-client
behavior. Existing promotion, alias, and default-model configurations are
unchanged.

## Integration follow-up

The modes, canonical contract, degradation decisions, per-Gateway scope, and
initial endpoint coverage above are implemented. Production producer adapter,
Policy Map registration, shared degradation telemetry, cancellation/capacity
verification, and session affinity remain integration work. Coordinate
effective-model display with the UI owners before wiring those consumers.
