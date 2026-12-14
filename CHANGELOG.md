# Changelog

## [Unreleased]

### Added

- Add opt-in complexity-to-model policy with revision-qualified margins, permitted
  fallback targets, residency validation and publication-bound routing (#2339).
  Classifier and authoritative publication integration remain separate dependencies.
- Add the opt-in `responses_websocket` filter for per-turn limits, metering
  and optional PPE quotas through Limitador. The WebSocket feature builds
  without SQLx. Select the external usage ledger independently with
  `usage-accounting-postgres` and `accounting.policy.backend.type: postgres`.
- Add [durable usage accounting](docs/operations/usage-accounting.md) for
  text Responses turns across replicas with external PostgreSQL, recovery,
  and audited adjustments. Refund unused reservations after cancellation,
  signal policy conflicts separately from exhaustion and allow policy changes
  on rollover. Add idle recovery and a dedicated accounting readiness probe.
  Retry transient observation failures and expose unresolved receipts to
  reviewers. Settle validated usage even when the final text is withheld.
  Verify signed OIDC access tokens, bound text output
  and use named WSS clusters with credential injection. The existing tool
  classifier prepares for future Kuadrant MCP Gateway integration.

### Fixed

- Use resolved file metadata when an OpenAI Responses function-result filename
  is null, so text files are extracted just as when the filename is omitted.
  Preserve prompt-cache breakpoints when extracted files become text (#2167).
- Preserve explicit prompt-cache breakpoints on function-result text when
  translating OpenAI Responses requests to Chat Completions, without redundant
  copies of large tool-result payloads (#2180).
