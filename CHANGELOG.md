# Changelog

## [Unreleased]

### Fixed

- Preserve explicit prompt-cache breakpoints on function-result text when
  translating OpenAI Responses requests to Chat Completions, without redundant
  copies of large tool-result payloads (#2180).
