# Translation Fixtures

`chat_completion_response.json` is a curated, non-streaming Chat Completions
recording reduced to the fields the Responses translation tests need. The
unit tests in [`../mod.rs`](../mod.rs) load it with `include_str!` through
the `chat_completion_response_fixture` helper and map
`response.choices[].message.content` to a Responses resource; the `request`
field records the translated request shape the recording answered and is
kept for provenance.

Recordings here stay minimal. For recorded provider traffic with scenario
and provenance tracking, use the inference fixture system under
[`tests/integration/fixtures/inference/`](../../../../../tests/integration/fixtures/inference/)
instead.
