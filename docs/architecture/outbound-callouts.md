# Outbound callout security

Praxis AI treats an outbound target, its resolved socket addresses, and the
credentials attached to the request as one trust decision. Operator-configured
HTTP targets are public-only by default. Each request resolves its target once,
checks every returned address immediately before connecting, and hands those
same addresses to the transport. One private, loopback, link-local, or other
non-public result rejects the whole callout.

Private targets need an explicit opt-in on the filter. Direct callouts disable
HTTP proxies and redirect following. URL userinfo is rejected, and forwarded or
configured credentials stay bound to the validated target origin.

A private-target opt-in allows loopback, private, shared-address-space,
link-local, and other special-use destinations. It never allows recognized
cloud metadata endpoints, unspecified addresses, or multicast addresses.
IPv4-mapped IPv6 and well-known-prefix NAT64 forms get the same verdict as
their embedded IPv4 address. GCP ADC is the only exception: its dedicated,
non-configurable metadata policy accepts recognized metadata addresses (and
loopback test stubs) only after its authority has been independently restricted.

## Callout inventory

`No-follow` means a redirect response is returned to the caller and its
`Location` is never requested.

| Callout | Target source | Private opt-in | Redirect policy | Authentication mode |
| --- | --- | --- | --- | --- |
| llm-d EPP | Named HTTP/2 cluster | Cluster private endpoint rules | Single gRPC call, no replay | [Cluster TLS and optional mTLS](../developing/llmd-integration-testing.md#connecting-to-the-picker) |
| `openai_web_search_dispatch`, `anthropic_web_search` | Provider default or configured `base_url`, executed through the `outbound_chain` filtered-subrequest executor | `insecure_options.allow_private_upstreams` (executor-gated on the bound outbound chain) | No-follow | Configured provider API key; validated origin only |
| [`openai_files` S3 byte store](../filters/apis/openai_files.md) | Operator-configured `store.s3.cluster`, staged in the filtered-subrequest executor | Core cluster policy for literal endpoints and resolved hostnames | No-follow | SDK SigV4 with explicit store credentials |
| `openai_file_resolve` Files API | Top-level `cluster` and optional `path` via `outbound_chain` | Private literals require `allow_private_endpoints`. Private hostname resolutions require `allow_private_upstreams` or a matching `trusted_private_endpoints` entry. | No-follow | Caller-scoped `user_credential`, allowed `forward_headers`, and `outbound_chain` mutations |
| `openai_file_resolve` `file_url` fetch | Request-derived URL via `SubRequestClient` | Exact `allowed_file_url_origins` | No-follow | Anonymous; no downstream headers |
| `openai_file_search_dispatch` | Configured `vector_store_url` | `allow_private_url` | No-follow | Only headers named by `forward_headers` |
| `openai_responses_compact` | Top-level `cluster` and optional `path` | Literal private endpoints require `allow_private_endpoints`; private hostname resolutions require `allow_private_upstreams` or `trusted_private_endpoints` | No-follow | Anonymous by default; `outbound_chain` can inject operator credentials |
| `ai_guardrails` with NeMo | Configured `endpoint` | Global `allow_private_upstreams` | No-follow | Configured `outbound_chain`; no downstream headers by default |
| `http_callout` | Configured `target.cluster` and `target.path` | Private literals require `allow_private_endpoints`. For hostnames, `trusted_private_endpoints` permits RFC 1918 and ULA destinations. Loopback requires `allow_private_upstreams` | No-follow | Configured static headers, allowed `forward_headers`, and `outbound_chain` |
| `external_metering` balance check and usage report | Configured `cluster` and base `path` via `outbound_chain` | At config load, sensitive endpoints such as loopback IPs and `localhost` need `allow_private_endpoints`. At dial time, private hostname resolutions need `allow_private_upstreams` or a matching cluster `trusted_private_endpoints` entry. Trusted entries apply to RFC 1918 and IPv6 unique-local addresses. Loopback hostname resolutions require `allow_private_upstreams`. | No-follow | Optional `internal_auth_token` plus outbound chain filters |
| MCP client, URL-dialed | Request-derived server URL or a configured connector's `server_url`, run through the filter's `outbound_chain` | Global `insecure_options.allow_private_upstreams` | No-follow | Sanitized request-provided MCP authorization/headers plus `outbound_chain` mutations |
| MCP client, broker-selected (`openai_mcp_connector` or `anthropic_mcp_connector` connector with `broker_path`) | Operator-configured server `cluster`, chosen by the `mcp` broker in the filter's `outbound_chain` and dialed by its `load_balancer`. Responses selects the connector by `connector_id`, Messages by `mcp_servers[].name`; neither dials a request URL | Same as the `mcp` broker `backend_sessions` row | No-follow | The tool entry's `authorization` (Messages: `authorization_token`), forwarded by the broker to the selected server, plus `outbound_chain` mutations |
| `mcp` broker `backend_sessions` handshake (`initialize` and answers to server requests on its stream, `notifications/initialized`, session `DELETE`) and discovery `tools/list` | Operator-configured server `cluster`, declared in top-level `clusters:` and staged with `StagedCluster`; exchanges on a backend session are pinned to its endpoint | Literal private endpoints need global `allow_private_endpoints`; hostnames that resolve to private ranges need `allow_private_upstreams` or the cluster's `trusted_private_endpoints` | No-follow | Client headers named by `backend_sessions.forward_headers` (default `authorization`) plus `outbound_filters` mutations |
| `azure_ad` token fetch | Configured authority plus tenant via `SubRequestClient` | `allow_private_authority` | No-follow | Client secret in the token POST body |
| `gcp_adc` metadata fetch | Protocol-owned metadata endpoint via `SubRequestClient` | Intrinsic to metadata mode | No-follow | `Metadata-Flavor` protocol header; returned token is not forwarded back to metadata |
| `gcp_adc` key-file token exchange | Key file `token_uri`, which must be exactly `https://oauth2.googleapis.com/token`, via `SubRequestClient` | None (public-only) | No-follow | Signed `RS256` assertion in the token POST body |

The request-derived `file_url` and URL-dialed MCP transports keep stricter
policies: they resolve once per attempt and validate every address against
`AddressPolicy`. `file_url` allows private access only through its exact origin
allowlist, and MCP only under the global `allow_private_upstreams`.
GCP metadata allows only Google's two protocol-owned metadata addresses via
`AddressPolicy::AllowGoogleMetadata`.

`external_metering` calls out twice per request, so it resolves its configured
host through the upstream DNS cache instead of on every call. Every cached
address is still validated against `AddressPolicy` before connecting.

Upstream cluster connections are not direct callouts. They use the core Praxis
endpoint and TLS policy.

## Adding a callout

A new filter that opens an outbound HTTP connection must:

1. Classify the target as operator-configured, request-derived, or
   protocol-owned.
   An operator-configured target is a `cluster` name resolved against
   top-level `clusters:`, never a URL field: the cluster supplies endpoints,
   load balancing, TLS (pinned CA, client certificate, SNI), timeouts,
   private-address policy, and `credential_injection`. Resolve it at config
   load with `ChainBindingContext::cluster` and stage each filtered
   subrequest with `StagedCluster`, as the `mcp` broker does.
   Request-derived and protocol-owned targets stay URLs and follow the steps
   below. Operator URL fields in the inventory above
   predate this rule and are being migrated
   ([#2014](https://github.com/praxis-proxy/ai/issues/2014)).
2. Reuse the shared target/address policy, or document why a stricter dedicated
   policy is required.
3. Default to public addresses and expose a narrowly named private-address
   opt-in only when the use case requires it.
4. Resolve once per connection attempt, reject the complete result set if any
   address violates policy, and connect only to that validated set.
5. Disable ambient proxies and redirects unless their security behavior is
   explicitly designed and tested.
6. Reject URL userinfo and bind every credential or forwarded header to the
   validated origin.
7. Document the authentication mode and cover loopback/private/link-local,
   mixed DNS answers, redirects, userinfo, and credential non-disclosure in
   tests.

## TLS backend

Production callouts use `SubRequestClient`, which inherits TLS from the
process-wide Pingora/praxis-tls provider installed at startup
(`praxis_tls::provider::install`). Callouts and upstream cluster connections
share that TLS stack, so no filter selects its own TLS backend.

On RHEL/OpenShift FIPS builds, the system OpenSSL provider enforces approved
cipher suites and algorithms on every outbound connection. The default FIPS
feature set (`FIPS_FEATURES`) enables only `aws-sigv4-filter`;
`openai-file-resolve-filter` is an experimental opt-in build. The FIPS profile
excludes `openai-mcp-tools`, because its `store` dependency pulls sha2 through
sqlx, and excludes the response stores and policy engine for the same reason.

`reqwest` is a dev/test-only dependency. Test TLS infrastructure
(`tests/utils/src/net/tls.rs`) uses rustls for mock servers and certificate
generation, independent of the production TLS backend.
