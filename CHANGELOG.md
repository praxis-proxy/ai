# Changelog

## [Unreleased]

### Added

- Add opt-in complexity-to-model policy with revision-qualified margins, permitted
  fallback targets, residency validation and publication-bound routing (#2339).
  Classifier and authoritative publication integration remain separate dependencies.

### Fixed

- Reject Chat token logprobs with null byte representations when translating
  to Responses, including top alternatives and streaming deltas (#2485).
- Use resolved file metadata when an OpenAI Responses function-result filename
  is null, so text files are extracted just as when the filename is omitted.
  Preserve prompt-cache breakpoints when extracted files become text (#2167).
- Preserve explicit prompt-cache breakpoints on function-result text when
  translating OpenAI Responses requests to Chat Completions, without redundant
  copies of large tool-result payloads (#2180).
