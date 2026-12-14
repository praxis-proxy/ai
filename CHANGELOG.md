# Changelog

## [Unreleased]

### Added

- Add opt-in complexity-to-model policy with revision-qualified margins, permitted
  fallback targets, residency validation and publication-bound routing (#2339).
  Classifier and authoritative publication integration remain separate dependencies.

- Support deferred request guardrails after model-aware admission and before
  endpoint picking. Validate semantic pipeline ordering at startup (#2428).

### Fixed

- Preserve explicit prompt-cache breakpoints on function-result text when
  translating OpenAI Responses requests to Chat Completions, without redundant
  copies of large tool-result payloads (#2180).
