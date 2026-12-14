# Changelog

## [Unreleased]

### Breaking Changes

- `intelligent_route` and `provider_route` refuse a credential reference that
  Kubernetes could not resolve, such as a Secret named `OpenAI_Provider`. A bad
  inline reference stops the configuration from loading; one in an overlay
  keeps the previous overlay serving. Rename the Secret, then the reference in
  both the candidate and its `credential_inject` entry.
- `provider_route` reports its clusters to pipeline validation, so a
  configuration fails to load when no `load_balancer` serves one of them.
- `intelligent_route` and `provider_route` bind the logical upstream in a
  pipeline that reads one (`bound_upstream`). Such a pipeline fails to load when
  it also has a `router`, has both filters, or runs one of them in a branch.
- A request that reaches `provider_route` after another of these routers has
  chosen its upstream now fails.

### Added

- `intelligent_route` and `provider_route` publish a typed route decision: the
  cluster, the candidate, the credential it needs and the overlay revision. A
  `policy` filter after them can bind that provider's key. The
  `intelligent_route.*` and `provider_route.*` metadata keys are unchanged.
- `credential_inject`, `aws_sigv4_sign`, `azure_ad` and `gcp_adc` cannot share a
  pipeline with a `policy` filter that binds routed credentials.

### Fixed

- Preserve explicit prompt-cache breakpoints on function-result text when
  translating OpenAI Responses requests to Chat Completions, without redundant
  copies of large tool-result payloads (#2180).
