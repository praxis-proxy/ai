# Changelog

## [Unreleased]

### Breaking Changes

- Replace the llm-d `ext_proc.target` URL with `ext_proc.cluster`. Declare the
  picker in top-level `clusters` with `http.version: h2`. Configure its CA,
  server name and optional client certificate on that cluster. See the
  [picker configuration guide](docs/developing/llmd-integration-testing.md#connecting-to-the-picker)
  for private addresses, active health checks, and connection sizing.

- `intelligent_route` and `provider_route` refuse a credential reference that
  Kubernetes could not resolve, such as a Secret named `OpenAI_Provider`. A bad
  reference stops the configuration from loading, whether it is inline or in
  the overlay read at startup, so check the current overlay before upgrading.
  In an overlay that arrives later, it keeps the previous overlay serving.
  Rename the Secret, then the reference in both the candidate and its
  `credential_inject` entry.
- `provider_route` reports its clusters to pipeline validation, so a
  configuration fails to load when no `load_balancer` serves one of them.
- `intelligent_route` and `provider_route` bind the logical upstream in a
  pipeline that reads one (`bound_upstream`). Such a pipeline fails to load when
  it also has a `router`, has both filters, or runs one of them in a branch.
- A request that reaches `provider_route` after a route decision was published
  now fails. That includes a branch that re-enters at the same `provider_route`.

### Added

- `intelligent_route` and `provider_route` publish a typed route decision: the
  cluster, the candidate, the credential it needs and the overlay revision. A
  `policy` filter after them can bind that provider's key. The
  `intelligent_route.*` and `provider_route.*` metadata keys are unchanged.
- Add opt-in complexity-to-model policy with revision-qualified margins, permitted
  fallback targets, residency validation and publication-bound routing (#2339).
  Classifier and authoritative publication integration remain separate dependencies.
- Enforce classifier degradation policy with configurable per-failure-reason
  actions, required `score_semantics` and `min_margin` on complexity mappings,
  and caller-budget-aware classifier timeouts (#2514). **Breaking:** existing
  `complexity_policy` configurations must provide `classifier.score_semantics`
  and `min_margin` for every mapping, and migrate to the supported
  `on_failure` keys.
- One shared OpenAI error envelope across translators, replacing per-translator
  error formatting (#2429).
- Stream file downloads from the Files API store instead of buffering the full
  content in memory (#2324).
- Experimental in-process `semantic_classifier` producer with verified ModelCar
  loading, bounded native inference, typed policy evidence, and reload reuse
  behind the off-by-default `llmd-semantic-classifier` feature (#2405, #2437).
- Translate requested Responses output-text logprobs from Chat Completions.
  Upgrade compaction readers before enabling `message.output_text.logprobs` on
  writers; older readers reject stored non-empty logprob arrays, and stored
  responses are not rewritten.

### Changed

- Refresh the shared FIPS checker to recognize the RHEL 9 provider covered by
  active certificate #5573 and reject the historical #4857 build in strict
  host/image attestation.

- **Breaking:** Route Files API callouts through operator-configured clusters
  instead of `files_api_url`. Existing configurations that set `files_api_url`
  must migrate to a named `cluster` and optional `path` (#2490).
- `openai_chat_completions_to_anthropic` reads the provider's credential
  reference from the route decision instead of
  `intelligent_route.credential.*` metadata. A custom router ahead of it must
  publish a decision.
- The provider routing and fallback examples set provider keys with a `policy`
  filter.
- `credential_inject`, `aws_sigv4_sign`, `azure_ad` and `gcp_adc` cannot share a
  pipeline with a `policy` filter that binds routed credentials.
- Support deferred request guardrails after model-aware admission and before
  endpoint picking (#2428). **Breaking:** startup and reload reject listeners
  that perform model-aware admission before selection, screen before admission,
  or route before screening. Place a buffered read-only Core LLM policy after
  selection and before backend model rewrites. Scope selected-model quota to
  `POST /v1/chat/completions` and use fixed reservations. Defer request screening
  after admission and place selected-upstream body writers after it. Configure
  each semantic EPP with its `required_pool` after routing, followed by an
  unconditional, fail-closed, required destination `endpoint_selector`.
  Use uppercase `POST` on the chat endpoint.

### Deprecated

- `credential_inject`. Set provider keys with a `policy` filter after the
  router; the
  [provider credentials guide](https://github.com/praxis-proxy/policy/blob/main/docs/content/guides/provider-credentials.md)
  shows how to move each entry. FIPS builds,
  `projected_credential_mount_base` and pipelines that also run
  `aws_sigv4_sign`, `azure_ad` or `gcp_adc` have no replacement yet.

### Fixed

- Preserve empty FIPS report profiles, reject edited qualification fixtures and
  fixture-discovery failures, and compare report/runtime executable digests.
- Keep the OpenAI schema in the FIPS test build context, forward Files features
  through schema test utilities, and restore the qualified source on FIPS hosts.
- Restrict container example fixtures to tracked files, with an exported-context
  check that excludes unrelated local configurations in every fixture directory.
- Preserve an explicitly empty FIPS feature profile in shared build arguments
  and all host-suite recipes without generating invalid Cargo options.
- Classify the embedded producer as a read-only observer in the body-contract
  inventory and run that inventory in the native classifier test target.
- Preserve the selected FIPS feature profile in host suites and runtime probes,
  with locked probe dependencies, classifier/files test passthroughs and the
  example fixtures required by opt-in image test builds (#2622).
- Reject Chat token logprobs with unrepresentable bytes when translating
  to Responses, including top alternatives and streaming deltas (#2485).
- Make experimental classifier worker startup fallible, cleaning up partial
  pools on failure; run JSON extraction and native inference under one bounded
  admission/deadline budget off Tokio network workers.
- Bound experimental classifier JSON parsing before extraction and replace its
  archived compile-time `paste` dependency with maintained `pastey`.
- Preserve the opening Chat Completions text fragment when an upstream SSE
  stream starts with a UTF-8 byte order mark on Messages routes (#2480).
- Allow multiple deferred request guardrails to screen a request in order (#2562).
- Omit null file-search filters from vector-store search requests (#2484).
- Omit null function-tool descriptions and parameters when translating OpenAI
  Responses requests to Chat Completions (#2482).
- Refuse classifier review on non-Anthropic routes to avoid misclassification
  when the request format does not match the classifier's expectations (#2449).
- Expose NeMo guardrail callout Prometheus metrics (#2378).
- Derive missing `total_tokens` on translated Responses usage by summing
  reported prompt and completion counts (#2518).
- Reload only when the config file changes, not on every write to another file
  in its directory.
- Redact `value` fields, `redis_password`, `sentinel_password` and URL
  userinfo in `--dump` output.
- Cache `gcp_adc` and `azure_ad` tokens for at most 24 hours, so a very large
  `expires_in` no longer aborts the process.

## [0.15.1] — 2026-12-14

### Added

- Add opt-in complexity-to-model policy with revision-qualified margins, permitted
  fallback targets, residency validation and publication-bound routing (#2454).

### Changed

- **Breaking:** Route HTTP callouts through operator-configured clusters instead
  of `target.url`. Existing `http_callout` configurations must migrate to
  `target.cluster` and `target.path` (#2451).

### Fixed

- Preserve resolved filenames and prompt-cache breakpoints when an OpenAI
  Responses function-result filename is null or when extracted files become
  text (#2467).
- Remove MD5 from the S3 byte store to avoid checksum mismatches on
  non-MD5-capable object stores (#2491).
- Preserve incomplete truncated Chat Completions tool calls in web-search
  responses (#2423).
- Reject unrepresentable per-message fields in Bedrock Converse
  translation (#2345).
- Harden llmd endpoint picker follow-up (#2417).

## [0.15.0] — 2026-12-11

### Added

- Files API store provisioning for OpenAI-compatible file management
  (#2421, #2290).
- Route compact Responses callouts through operator-configured clusters
  (#2440).
- Route external metering callouts through operator-configured clusters
  (#2439). **Breaking:** existing `external_metering` configurations using
  direct URLs must migrate to named clusters.
- Add explicit model-selection modes to the inference routing filter
  (#2272).
- Reject request-named MCP servers by default and require operator policy
  to accept them (#2422).
- Run the MCP broker in `anthropic_mcp_connector`'s outbound chain, and
  run the Responses full-flow MCP connector through the broker
  (#2353, #2356).
- Support EPP (Envoy Processing Protocol) response lifecycle (#2266).
- Principal-aware model catalog for the OpenAI and Anthropic Models
  APIs (#1839).
- Serve `POST /v1/responses/{id}/cancel` from the response store (#2005).
- Support NeMo guardrail screening of visible model reasoning (#2436).

### Fixed

- Preserve multiline SSE data fields in Azure OpenAI translation (#2358).
- Enforce initial web-search body limit in Anthropic translation (#2357).
- Report broker discovery failures to MCP connectors instead of silently
  dropping them (#2447).
- Surface upstream error objects sent mid-stream in Anthropic
  translation (#2346).
- Preserve function-result cache breakpoints in OpenAI Responses
  translation (#2425).
- Reply to server requests on the open MCP stream's connection slot
  (#2443).
- Report an MCP discovery outage instead of returning an empty
  catalog (#2426).
- Materialize default response text format in OpenAI Responses (#2407).
- Preserve You.com URLs and snippets in web-search results (#2402).
- Preserve sequential Chat Completions tool selection in Anthropic
  translation (#2377).
- Require opt-in for multiple Chat Completions choices in Anthropic
  translation (#2373).
- Apply image policy from the selected cluster in Anthropic
  translation (#2029).
- Pass runtime resources into MCP broker backend chains (#2352).
- Keep required ConversationItem fields on default projection (#2295).
