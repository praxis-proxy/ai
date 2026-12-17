# Changelog

## [Unreleased]

### Added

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

### Changed

- **Breaking:** Route Files API callouts through operator-configured clusters
  instead of `files_api_url`. Existing configurations that set `files_api_url`
  must migrate to a named `cluster` and optional `path` (#2490).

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

### Fixed

- Reject Chat token logprobs with unrepresentable bytes when translating
  to Responses, including top alternatives and streaming deltas (#2485).
- Preserve the opening Chat Completions text fragment when an upstream SSE
  stream starts with a UTF-8 byte order mark on Messages routes (#2480).
- Allow multiple deferred request guardrails to screen a request in order (#2562).
- Omit null file-search filters from vector-store search requests (#2484).
- Refuse classifier review on non-Anthropic routes to avoid misclassification
  when the request format does not match the classifier's expectations (#2449).
- Expose NeMo guardrail callout Prometheus metrics (#2378).
- Derive missing `total_tokens` on translated Responses usage by summing
  reported prompt and completion counts (#2518).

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
