# Client model intent

Status: proposed ADR for review. Owner: Praxis AI inference filters. Related
issue: [#2269](https://github.com/praxis-proxy/ai/issues/2269).

This decision lets administrators opt into semantic routing while preserving
explicit client choices by default.

## Decision

`model_selection` has two administrative modes. Configure the incoming
inference Gateway's filter chain; separate listeners can use different
pipelines/modes. This implements a per-Gateway pipeline setting, not per-tenant
policy or a client toggle. Do not implement per-route variation using
body-skipping branch subchains.

- `respect_client`, the default: require a valid body `model`, stamp that
  trusted identity for routing, and never invoke semantic selection. Preserve
  body bytes. A difficult prompt does not override `model: small`.
- `auto_route`: allow an omitted model, disregard supplied model preferences,
  invoke the platform selector, and write its chosen public model into the body
  and routing header. The selector can return an explicitly configured fallback
  or reject according to the degradation policy.

See the [filter reference](../filters/routing/model_selection.md) for fields
and the [runnable example](../../examples/configs/model-selection.yaml).

Each request uses its pipeline's immutable mode. This filter does not implement
chat affinity: any session stickiness belongs to the semantic policy
integration. A chat started with an explicit small model can subsequently use
an admin-enabled auto-route endpoint. The selector then applies classification
and any configured session policy; switching models is possible, not
guaranteed. The client must supply its API's required history.
Provider-specific retained state is not migrated between models by this filter.

## Placement and ownership

```mermaid
flowchart TD
    A[JSON inference request] --> B[model_selection]
    B --> C{Admin mode}
    C -->|respect_client| D[Explicit client model; zero selector calls]
    C -->|auto_route| E[classify request]
    E --> F[classification to published model]
    E -->|no classification| G[explicit fallback or rejection]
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

The initial endpoint scope is `POST /v1/chat/completions` (query strings do not
change matching). Other methods, catalog/health requests, Responses, Anthropic,
MCP, and A2A bypass selection. Configure the filter's existing conditions as in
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
applicable filters can require buffering. This behavior requires the condition
planning in [Core PR #1733]. Additional protocols need an agreed extraction and
policy contract; accepting any JSON body is unsafe.

Matching chat requests still wait for the complete JSON: a late duplicate model
or malformed tail must be rejected before any request is sent to a pool.
Auto-route also needs the complete semantic input before selection and rewrite.
Early forwarding would require a separate streaming contract; this change does
not introduce one.

[Core PR #1733]: https://github.com/praxis-proxy/praxis/pull/1733

`model_to_header` remains permissive field promotion; `model_rewrite` remains
static aliases/defaults. Changing their defaults would break existing
standalone pipelines. This new filter owns the distinct semantic opt-in
boundary and replaces permissive promotion on the semantic-routing path.

The routing header defaults to `X-Gateway-Model-Name`. Client copies and
earlier pending values are removed before publishing the effective value. Do
not install a later writer of that header; align the router's model-header
setting. An allowlisted router with **no catch-all backend** owns catalog
membership and the required unknown-model 404. This filter validates only JSON
and model identity, not prompts, roles, tools, or backend-specific parameter
ranges.

For KServe publisher IDs, `llmisvc_model_provider_resolver` can follow
selection with the same configured header: it translates only the backend body
model and preserves the public routing identity. Pending trusted selection
takes precedence over the original client header, including when both body
hooks share a context.

Proxy-owned `model_selection.mode`, `.original_model` (if supplied), and
`.effective_model` metadata retain the decision. LLM metrics prefer the
effective model over earlier API-parser metadata. Backend name translation can
follow selection while preserving the public routing identity.

## Semantic integration boundary

The host's filter factory supplies a shared async `SemanticModelSelector`
through `ModelSelectionFilter::from_config_with_selector`. It receives a parsed
JSON object **without top-level model** and request context for
correlation/trusted identity and publication of classification/degradation
metadata. It must not recover a model preference from the original request or
client headers. It returns a published model or client-safe `Rejection`
carrying the degrade policy's status, body, and headers. It owns transport
deadlines, cancellation, confidence rules, mappings, entitlement/residency, and
fallbacks.

This filter supplies no classifier client, scoring model, taxonomy,
label-to-pool map, or EPP plugin. Stock registration has no selector:
auto-route returns an OpenAI-shaped 503, never the client model or an implicit
largest/default model. The classifier/policy integration must wire its
implementation into production registration. HTTP tests wire a deterministic
selector to verify the handoff and real proxy routing; they do not prove live
classifier interoperability. The degradation matrix is passed through, not
reimplemented.

The proposed integration has one final stamp writer: policy supplies its mapped
public model to this filter rather than separately stamping the header. Confirm
that boundary with policy and pipeline owners before wiring production; do not
install two competing writers. The epic's live auto-route acceptance test
remains dependent on that wiring and the real classifier, mapping, and
degradation implementations.

## Validation and failures

- Repeated top-level model fields: 400, zero semantic calls in either mode.
- Missing model in respect mode: 400, zero semantic calls.
- Missing model in auto mode: invoke the selector.
- Supplied null, non-string, empty/whitespace-only, unsafe, or over-256-byte
  model in either mode: 400, zero semantic calls. Missing differs from null.
- Syntactically valid unknown model in respect mode: downstream BBR 404.
- Syntactically valid unknown model in auto mode: ignore it for selection.
- Missing selector or invalid selected identity: 503 without pool forwarding.
- Selector rejection, including overload 429/unavailable 503: pass through
  without rewriting the body or selecting a pool. This filter reserves no
  quota.

Locally generated errors use the OpenAI JSON envelope even with `stream: true`;
no SSE response has been committed. Content never enters logs. Requests are
parsed once; respect mode does not serialize. Auto mode serializes once; core
repairs Content-Length.

## Playground, Studio, and catalog

Show the administrator's mode. Respect mode requires an explicit published
model. In auto mode label the picker automatic or disable it: a supplied model
does not choose the pool. Omitting `model`, adding `auto_route: true`, or
sending routing headers cannot enable auto-route.

On upstream responses this filter replaces the configured model header with the
effective public identity, including for streams, without changing/buffering
the body. Studio should display that header as the effective model and may show
the original choice separately. Provider `response.model` can be a deployment
name; it must not be confused with public catalog identity. Browser deployments
must expose the header using their existing CORS policy. Catalog availability
does not predict which model the next automatic request will select.

No Studio/catalog UI repository is present here. This ADR specifies its
consumer contract; UI changes belong in its owner repository.

## Release note

Existing rule-based accounts stay rule-based unless an administrator explicitly
enables auto-route. Adding `model_selection` without a mode uses respect-client
behavior. Existing promotion, alias, and default-model configurations are
unchanged.

## Choices requiring agreement

The ticket leaves missing/invalid-model behavior, exact config scope, endpoint
coverage, selector API/stamp ownership, and UI identity carrier open. This
implementation chooses the 400 rules above, per-Gateway pipeline config, Chat
Completions scope, a typed shared selector with one final stamp writer, and an
effective-model response header. Review these with the semantic-routing and UI
owners before merging. This ADR is not marked accepted until reviewed.
