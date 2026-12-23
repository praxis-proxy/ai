# Route models and providers

For administrator-controlled semantic opt-in and explicit client-model intent,
see the [model-selection ADR](../architecture/model-selection.md).

Pick one filter to own routing: a static alias needs no provider registry, and
a dynamic provider catalog does. Routing selects an endpoint and may rewrite
the model string; neither translates the protocol.

## Start with a static alias

Follow the [guide prerequisites](README.md) and build the standard binary:

```console
cargo build -p praxis-ai-proxy
```

The [model-to-provider example](../../examples/configs/model-to-provider.yaml)
maps `claude-sonnet-4-5` on `/v1/messages` and `/v1/messages/count_tokens` to
cluster `vertex` and rewrites the body model to `claude-sonnet-4-5@20250929`.
Unmatched models and paths go to `fallback` unchanged. `vertex` is only a
cluster name: the example configures no Vertex authentication or endpoint
translation.

Start two backends on `127.0.0.1:9001` and `127.0.0.1:9002`. For real
inference they must speak the client protocol and serve the target models;
recording HTTP stubs are enough to show selection and rewriting. The example
uses no credentials. For real providers, add cluster-selected credential
injection after selection and configure Host, TLS/SNI, and the protocol adapter.

```console
./target/debug/praxis-ai --validate -c examples/configs/model-to-provider.yaml
./target/debug/praxis-ai -c examples/configs/model-to-provider.yaml
```

In another shell:

```console
curl --fail-with-body http://127.0.0.1:8080/v1/messages \
  -H 'content-type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"claude-sonnet-4-5","max_tokens":64,"messages":[{"role":"user","content":"Hello"}]}'
```

The first backend should receive the rewritten target model. Repeat with
`"model":"unmapped-model"` and the second backend receives that model
unchanged. Check backend recordings to tell a selection problem from a provider
error about an unavailable model. The response carries the target model unless
a provider response adapter restores the public ID.

Keep `model_to_provider` before `load_balancer`, with no competing router. The
load balancer owns endpoint health checks and retries. `fallback_upstream`
only handles unmatched requests; it does not retry a failed mapped inference on
another provider. See the [filter contract](../filters/routing/model_to_provider.md).

## Authorize models before routing

The [model authorization example](../../examples/configs/policy-model-authorization.yaml)
puts the core `policy` filter (Praxis Policy Engine) before
`model_to_provider`. Its [policy document](../../examples/configs/policy-model-authorization.ppe.yaml)
allows `gpt-4o-mini` on the Chat Completions and Responses paths and
`claude-sonnet-4-5` on the Messages paths, and denies every other model with
HTTP 403. Allowed requests go to placeholder backends on `127.0.0.1:3001`
(OpenAI) and `127.0.0.1:3002` (Anthropic).

```console
./target/debug/praxis-ai --validate -c examples/configs/policy-model-authorization.yaml
./target/debug/praxis-ai -c examples/configs/policy-model-authorization.yaml
```

In another shell, request a model the policy does not list:

```console
curl -i http://127.0.0.1:8080/v1/messages \
  -H 'content-type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"claude-opus-4-1","max_tokens":64,"messages":[{"role":"user","content":"Hello"}]}'
```

The response is `403` with `X-Policy-Violation: model_not_allowed`, and no
backend receives the request. The denial body is an Anthropic error envelope
whose `error` object also carries OpenAI's `code` and `param`, so the OpenAI
and Anthropic SDKs both raise their permission-denied error. A missing or
repeated `model` is refused before any route runs.

Keep this order:

- `policy` runs first and authorizes the model the client sent. A client that
  names a provider target model, such as `claude-sonnet-4-5-20250929`, is
  checked against the same list. Filters that change which model the client
  asked for belong before `policy`; filters that rewrite the body for a
  provider belong after it.
- `policy` decides before any byte goes upstream, so a denied streaming
  request receives a JSON 403, not an event stream.
- Keep `policy` unconditional. The server refuses a security filter with
  request conditions, so scope models to paths in the policy document with
  `http.path` rules instead.
- Allow each model only on the paths `model_to_provider` maps it on.
  Otherwise an admitted request has no cluster.

`llm:` route syntax, identity, and role-based rules are in the
[core `policy` reference](https://github.com/praxis-proxy/praxis/blob/main/docs/filters/http/security/policy.md).

## Dynamic selection, failover, and affinity

For a changing provider catalog, start from the
[intelligent routing example](../../examples/configs/intelligent-route-inference.yaml)
or the [overlay configuration](../../examples/configs/intelligent-route-overlay.yaml).
The order is `model_to_header`, then `intelligent_route`, then selected-provider
adapters where needed, then `policy` and endpoint selection.

### Provider credentials

A `policy` filter after the router sets the key of the chosen provider and
removes the caller's. Its policy document lists the Secrets a router may name,
the clusters each key may go to, and the routes and callers that may use it.
See the [example policy](../../examples/configs/provider-route.ppe.yaml) and the
[provider credentials guide](https://github.com/praxis-proxy/policy/blob/main/docs/content/guides/provider-credentials.md).

In an `iterative_request_router` chain, authenticate callers in a `policy` ahead
of the router filter. Steps after the first start without the caller's headers,
so the `policy` in a step only sets the provider's key, as in the
[fallback example](../../examples/configs/inference/fallback-with-provider-translation.yaml).

`credential_inject` is deprecated and logs a warning at startup. Three cases
still need it: FIPS builds, which have no `policy` filter; Secrets that appear
after startup, as in the
[projected-secret example](../../examples/configs/intelligent-route-projected-credentials.yaml);
and a pipeline that routes to keyed providers and also runs `aws_sigv4_sign`,
`azure_ad` or `gcp_adc`. A pipeline cannot use any of these filters together
with a `policy` that sets provider keys. Core
`credential_injection` is a different mechanism, for a key tied to one cluster.

### Eligibility and affinity

Before deploying, read the [routing reference](../filters/routing/intelligent_route.md):
capability matching, admission, serving snapshots, and selection policy all
limit which candidates are eligible. Session affinity is off by default and,
when enabled, requires `store: local` plus a header or cookie source. Bindings
live in one filter instance, so they are lost on restart and not shared across
replicas. If a bound candidate becomes ineligible, another eligible one can be
selected; with none left the request gets 404. This failover happens at
selection time only and does not replay a started generation or recover a
partly emitted stream.

For provider-local routing, the [provider-route example](../../examples/configs/provider-route.yaml)
requires downstream mTLS and `peer_identity_trust` before `provider_route`.
Never trust routing assertions from an unauthenticated client.

## Limits and cleanup

Backends on a shared route must speak compatible protocols, or you install a
supported adapter. Streaming needs backend support, plus the matching SSE
adapter on translated routes. A successful route says nothing about tool
support, credential validity, or whether two providers behave the same.

Stop the proxy and both test backends with Ctrl+C, remove your local recordings
and temporary configurations, and unset any provider keys in the proxy shell.

## Filter reference

- [`model_to_provider`](../filters/routing/model_to_provider.md)
- [`model_to_header`](../filters/routing/model_to_header.md)
- [`intelligent_route`](../filters/routing/intelligent_route.md)
- [`credential_inject`](../filters/providers/credential_inject.md) (deprecated)
- [`provider_route`](../filters/routing/provider_route.md)

Core filters such as `router`, `headers`, `credential_injection`, `policy`, and
`load_balancer` are documented in the [Praxis core filter reference](https://github.com/praxis-proxy/praxis/blob/main/docs/filters/reference.md).
