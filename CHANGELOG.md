# Changelog

## [Unreleased]

### Breaking Changes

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

### Changed

- `openai_chat_completions_to_anthropic` reads the provider's credential
  reference from the route decision instead of
  `intelligent_route.credential.*` metadata. A custom router ahead of it must
  publish a decision.
- The provider routing and fallback examples set provider keys with a `policy`
  filter.
- `credential_inject`, `aws_sigv4_sign`, `azure_ad` and `gcp_adc` cannot share a
  pipeline with a `policy` filter that binds routed credentials.

### Deprecated

- `credential_inject`. Set provider keys with a `policy` filter after the
  router; the
  [provider credentials guide](https://github.com/praxis-proxy/policy/blob/main/docs/content/guides/provider-credentials.md)
  shows how to move each entry. FIPS builds and
  `projected_credential_mount_base` have no replacement yet.

### Fixed

- Use resolved file metadata when an OpenAI Responses function-result filename
  is null, so text files are extracted just as when the filename is omitted.
  Preserve prompt-cache breakpoints when extracted files become text (#2167).
- Preserve explicit prompt-cache breakpoints on function-result text when
  translating OpenAI Responses requests to Chat Completions, without redundant
  copies of large tool-result payloads (#2180).
