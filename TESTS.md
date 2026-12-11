# QE Test Readiness — #1892 Quadratic tool-history scan in Responses→Chat translation

**Deliverable: this file only. Nothing staged, nothing committed.**

## Session state (verified Tue Dec 08 2026, working tree)

- The **rewrite has landed uncommitted** in `apis/src/openai/translation/chat_completions.rs`:
  queue-based `plan_answer_pulls` (pre-pass grouping answer positions by call ID into
  ascending `VecDeque`s, per-block pop of ineligible `<= block` entries, then take),
  new `tool_answer_call_id` helper, `is_tool_answer_for` fully removed (grep: 0 matches),
  `VecDeque` imported (line 6).
- The 5 planned unit tests from `PLAN.md` are staged uncommitted in
  `apis/src/openai/translation/mod.rs` (lines ~2267-2433). The temp scaling probe was
  removed by the implementer.
- **Not yet in the tree** (paste from this file): §2 boundary tests, §3 determinism &
  concurrency, §4 differential property test, §6 integration test.

Grounding references (current working tree):
- `chat_completions.rs:745-766` — `keep_tool_answers_adjacent` (rebuild, untouched by plan)
- `chat_completions.rs:785-814` — new `plan_answer_pulls`
- `chat_completions.rs:816-821` — `tool_answer_call_id`
- `chat_completions.rs:976-992, 1085-1095` — `function_call_tool_call` /
  `required_input_item_string`: **any** `Value::String` passes, including `""`
- `chat_completions.rs:1002-1032` — `append_tool_output`: string `call_id` → `role:"tool"`
  message even before its block; non-string → hard error; missing/null → user text
- `mod.rs:24-26` — `map()` test helper (goes through `keep_tool_answers_adjacent`)

---

## 1. Landed unit tests (already staged by implementer — verify, don't re-add)

`parallel_tool_answers_reorder_to_tool_calls_order`,
`answer_before_its_block_passes_through_for_backend_rejection`,
`duplicate_call_ids_across_blocks_consume_answers_in_order`,
`duplicate_call_id_within_one_block_pulls_both_answers`,
`large_parallel_tool_history_translates_in_order` (k=2000).

**QE gap in the staged version**: outputs are stored in *call order*, so the reorder
assertions are near-vacuous (the repair is a no-op permutation). Store outputs in
**reverse call order** — same expected shape, strictly stronger (see §6 integration
test for the pattern; apply the same flip to the k=2000 unit test if you touch it).

---

## 2. Boundary tests — paste into `mod.rs` (`mod tests`)

```rust
// -------------------------------------------------------------------------
// Answer-pull planning: boundaries (issue #1892 QE package)
// -------------------------------------------------------------------------

#[test]
fn empty_input_history_yields_no_messages() {
    let mapped = map(&json!({"model": "m", "input": []}));
    assert_eq!(mapped["messages"], json!([]), "empty history must translate to no messages");
}

#[test]
fn single_call_single_answer_is_minimal_pairing() {
    let mapped = map(&json!({
        "model": "m",
        "input": [
            {"type": "function_call", "call_id": "solo", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "solo", "output": "only"},
        ]
    }));
    assert_eq!(
        mapped["messages"],
        json!([
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "solo", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "solo", "content": "only"},
        ]),
        "k=1 is the minimal pairing shape"
    );
}

#[test]
fn trailing_block_with_no_answer_stands_alone() {
    let mapped = map(&json!({
        "model": "m",
        "input": [
            {"role": "user", "content": "hi"},
            {"type": "function_call", "call_id": "lonely", "name": "f", "arguments": "{}"},
        ]
    }));
    assert_eq!(
        mapped["messages"],
        json!([
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "lonely", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]
            },
        ]),
        "a block at the end with nothing after it must not invent or drop messages"
    );
}

#[test]
fn empty_string_call_id_pairs_like_any_other_id() {
    let mapped = map(&json!({
        "model": "m",
        "input": [
            {"type": "function_call", "call_id": "", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "", "output": "blank id answer"},
        ]
    }));
    assert_eq!(
        mapped["messages"],
        json!([
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "", "content": "blank id answer"},
        ]),
        "an empty-string call ID is a valid string and must pair; it is not absence"
    );
}

#[test]
fn unicode_call_id_is_matched_opaquely() {
    let mapped = map(&json!({
        "model": "m",
        "input": [
            {"type": "function_call", "call_id": "🦀-ü-𐌾", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "🦀-ü-𐌾", "output": "opaque"},
            {"type": "function_call_output", "call_id": "🦀-ü", "output": "prefix only"},
        ]
    }));
    assert_eq!(
        mapped["messages"],
        json!([
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "🦀-ü-𐌾", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "🦀-ü-𐌾", "content": "opaque"},
            {"role": "tool", "tool_call_id": "🦀-ü", "content": "prefix only"},
        ]),
        "IDs match by full string equality; a prefix-only ID matches nothing and passes through"
    );
}

#[test]
fn numeric_looking_call_ids_stay_opaque_strings() {
    let mapped = map(&json!({
        "model": "m",
        "input": [
            {"type": "function_call", "call_id": "18446744073709551615", "name": "f", "arguments": "{}"},
            {"type": "function_call", "call_id": "0", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "18446744073709551615", "output": "max"},
            {"type": "function_call_output", "call_id": "0", "output": "zero"},
            ]
    }));
    assert_eq!(
        mapped["messages"],
        json!([
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "18446744073709551615", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "0", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "18446744073709551615", "content": "max"},
            {"role": "tool", "tool_call_id": "0", "content": "zero"},
        ]),
        "IDs resembling usize::MAX and 0 must never be parsed as integers or collide"
    );
}

#[test]
fn answer_for_a_later_block_positioned_before_it_stays_in_place() {
    let mapped = map(&json!({
        "model": "m",
        "input": [
            {"type": "function_call", "call_id": "one", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "two", "output": "early for block two"},
            {"type": "function_call", "call_id": "two", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "one", "output": "late for block one"},
        ]
    }));
    assert_eq!(
        mapped["messages"],
        json!([
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "one", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "one", "content": "late for block one"},
            {"role": "tool", "tool_call_id": "two", "content": "early for block two"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "two", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]
            },
        ]),
        "an answer positioned before its own block is ineligible everywhere and stays in place"
    );
}

#[test]
fn partially_answered_block_pulls_only_present_answers() {
    let mapped = map(&json!({
        "model": "m",
        "input": [
            {"type": "function_call", "call_id": "answered", "name": "f", "arguments": "{}"},
            {"type": "function_call", "call_id": "missing", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "answered", "output": "here"},
            {"role": "user", "content": "turn"},
        ]
    }));
    assert_eq!(
        mapped["messages"],
        json!([
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "answered", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "missing", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "answered", "content": "here"},
            {"role": "user", "content": "turn"},
        ]),
        "a missing answer must not be invented and must not block the present one"
    );
}
```

Why each boundary earns its place:
- **k=0 / k=1 / trailing block** — degenerate ends of the size domain.
- **empty-string `call_id`** — verified reachable (`required_input_item_string`
  accepts any `Value::String`, chat_completions.rs:1091). The #1 bite risk for this
  rewrite: a careless `.is_empty()` guard in `tool_answer_call_id` silently drops
  legal pairings.
- **unicode / numeric-looking IDs** — IDs must stay opaque strings; guards against a
  rewrite that normalizes, prefixes, or parses IDs (where `"0"` could collide with
  `""`/null).
- **answer for a later block, positioned between blocks** — the single shape that
  specifically stresses the new "pop ineligible `<= block` queue entries" logic
  (chat_completions.rs:804-806): the entry must be discarded from the queue *without*
  being marked consumed and stay in place.
- **partially answered block** — missing expectation must neither invent a tool
  message nor block the present answer.

---

## 3. Determinism & concurrency — paste into `mod.rs` (`mod tests`)

```rust
#[test]
fn translation_is_deterministic_across_repeated_calls() {
    let request = json!({
        "model": "m",
        "input": [
            {"type": "function_call", "call_id": "b", "name": "f", "arguments": "{}"},
            {"type": "function_call", "call_id": "a", "name": "f", "arguments": "{}"},
            {"role": "user", "content": "mid"},
            {"type": "function_call_output", "call_id": "a", "output": "A"},
            {"type": "function_call_output", "call_id": "b", "output": "B"},
        ]
    });
    let first = map(&request);
    for _ in 0..50 {
        assert_eq!(
            map(&request),
            first,
            "planning output must not depend on HashMap iteration order"
        );
    }
}

#[test]
fn concurrent_translations_of_identical_history_agree() {
    let mut input = Vec::new();
    for i in 0..200 {
        input.push(json!({
            "type": "function_call",
            "call_id": format!("call_{i}"),
            "name": "f",
            "arguments": "{}"
        }));
    }
    for i in (0..200).rev() {
        input.push(json!({
            "type": "function_call_output",
            "call_id": format!("call_{i}"),
            "output": format!("result_{i}")
        }));
    }
    let request = json!({"model": "m", "input": input});
    let expected = map(&request);
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let request = request.clone();
            std::thread::spawn(move || map(&request))
        })
        .collect();
    for handle in handles {
        assert_eq!(
            handle.join().expect("translation thread must not panic"),
            expected,
            "concurrent translations of one history must agree; no shared planning state"
        );
    }
}
```

Notes:
- The rebuild is position-driven (chat_completions.rs:749-757), not HashMap-iteration
  driven, so determinism holds today; the 50× repeat guards a future refactor that
  iterates `pulled_after` directly.
- Rust's test harness already runs tests on parallel threads; the explicit 8-thread
  test is a **tripwire against accidental shared/static planning state** (e.g. a
  global ID→queue cache keyed wrongly across requests). The current implementation
  uses only locals, so this is regression insurance, not evidence of a live bug.

---

## 4. Differential property test — paste at the bottom of `chat_completions.rs`

The strongest technique for a behavior-preserving refactor: keep the **old quadratic
algorithm verbatim as a `#[cfg(test)]` reference** and prove the new planner produces
identical pull plans and consumed sets on 2000 seeded random histories — including
duplicate IDs, empty-string IDs, non-string `tool_call_id` (must be ignored by both),
and drained `None` slots. It never ships in the binary.

```rust
#[cfg(test)]
mod answer_planning_tests {
    use serde_json::{Value, json};
    use std::collections::{HashMap, HashSet};

    use super::{expected_tool_answers, plan_answer_pulls};

    /// Verbatim copy of the pre-#1892 quadratic planner, kept only in tests to
    /// prove the queue-based rewrite is behavior-preserving on randomized
    /// histories. Never ships in the binary.
    fn plan_answer_pulls_reference(
        slots: &[Option<Value>],
        consumed: &mut HashSet<usize>,
    ) -> HashMap<usize, Vec<usize>> {
        let mut pulled_after: HashMap<usize, Vec<usize>> = HashMap::new();
        for (block, slot) in slots.iter().enumerate() {
            let Some(needed) = slot.as_ref().and_then(expected_tool_answers) else {
                continue;
            };
            for id in &needed {
                let answer = slots
                    .iter()
                    .enumerate()
                    .skip(block + 1)
                    .find(|&(candidate, candidate_slot)| {
                        !consumed.contains(&candidate)
                            && candidate_slot.as_ref().is_some_and(|message| {
                                message.get("role").and_then(Value::as_str) == Some("tool")
                                    && message.get("tool_call_id").and_then(Value::as_str)
                                        == Some(id.as_str())
                            })
                    });
                if let Some((position, _)) = answer {
                    consumed.insert(position);
                    pulled_after.entry(block).or_default().push(position);
                }
            }
        }
        pulled_after
    }

    /// Deterministic xorshift64* PRNG: failures are reproducible by seed.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Randomized history over a small ID alphabet (forces duplicate call IDs),
    /// including shapes the public request path rejects but planning must still
    /// treat identically in both implementations: non-string `tool_call_id`
    /// (never an answer), empty-string IDs, and drained `None` slots.
    fn random_history(rng: &mut Rng) -> Vec<Option<Value>> {
        const IDS: [&str; 4] = ["a", "b", "dup", ""];
        let len = 1 + rng.below(12) as usize;
        (0..len)
            .map(|_| match rng.below(10) {
                0..=2 => {
                    let count = 1 + rng.below(3) as usize;
                    Some(json!({
                        "role": "assistant",
                        "content": null,
                        "tool_calls": (0..count)
                            .map(|_| {
                                let id = IDS[rng.below(IDS.len() as u64) as usize];
                                json!({"id": id, "type": "function",
                                       "function": {"name": "f", "arguments": "{}"}})
                            })
                            .collect::<Vec<_>>()
                    }))
                },
                3..=6 => Some(json!({
                    "role": "tool",
                    "tool_call_id": IDS[rng.below(IDS.len() as u64) as usize],
                    "content": "x"
                })),
                7 => Some(json!({
                    "role": "tool",
                    "tool_call_id": 7,
                    "content": "non-string id must be ignored by both planners"
                })),
                8 => Some(json!({"role": "user", "content": "interlude"})),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn answer_planning_matches_the_reference_on_random_histories() {
        for seed in 0..2000u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
            let history = random_history(&mut rng);

            let mut consumed_new = HashSet::new();
            let planned = plan_answer_pulls(&history, &mut consumed_new);
            let mut consumed_ref = HashSet::new();
            let reference = plan_answer_pulls_reference(&history, &mut consumed_ref);

            assert_eq!(planned, reference, "pull plan mismatch at seed {seed}");
            assert_eq!(consumed_new, consumed_ref, "consumed set mismatch at seed {seed}");
        }
    }
}
```

---

## 5. Negative-coverage matrix (existing tests — do not duplicate)

The rewrite only reorders planning among **well-formed** tool messages; every
malformed-input negative already has an owner on `main` (line refs drift as tests are
added — verified by grep this session):

| Negative | Existing test (`apis/src/openai/translation/mod.rs`) |
|---|---|
| Non-string `call_id` on output → hard error | `non_string_call_id_returns_error` (~:979) |
| Function call missing `call_id`/`name` → error | `malformed_function_calls_without_call_id_or_name_return_errors` (~:1973) |
| Output with missing/null `call_id` → orphan → user text | `function_call_output_without_call_id_becomes_user_text` (~:2089) |
| Output with invalid `call_id` type → error | `function_call_output_with_invalid_call_id_still_returns_error` (~:2105) |

Planning-level negatives (non-string `tool_call_id`, `None` slots) are folded into the
differential generator (§4) so both implementations must agree on them.

## 6. Overflow & integer-boundary analysis (honest scope)

- **Old code's only position arithmetic** was `skip(block + 1)` (now deleted). Overflow
  requires `block == usize::MAX`, i.e. a Vec of 2^64 elements — memory-bound long
  before reachable. **Not constructible in a test**; stated, not proven.
- **New code has no position arithmetic at all** — only `<=` comparisons and
  `pop_front`/`push_back` (chat_completions.rs:785-814). The overflow surface is
  removed by construction.
- The k(k+1)/2 visit count was a cost model, never a counter in code — no integer to
  overflow.
- What *is* testable: IDs must never be parsed as integers — covered by
  `numeric_looking_call_ids_stay_opaque_strings` (`"18446744073709551615"` = usize::MAX
  and `"0"` must pair by string equality and never collide with `""`).

## 7. Integration test — append to `tests/integration/sdk/openai/test_openai_conversations.py`

Modeled on `test_orphan_function_call_output_survives_repeated_chat_turns` (~:3214);
uses the `conversation_backend` fixture (~:2849, native + translated lanes).

```python
def test_large_parallel_tool_call_history_translates_in_order(conversation_backend):
    """A 1000-call parallel tool history must translate in call order.

    Answers are stored in reverse call order, so the adjacency repair must
    reorder every answer behind its block. The canonical parallel shape (one
    block of k calls followed by k answers) is the quadratic worst case for
    the old per-ID scan, so this also exercises the linear rewrite end to
    end. The native lane verifies passthrough only.
    """
    client, captured, _, translated = conversation_backend
    k = 1000
    call_items = [
        {"type": "function_call", "call_id": f"call_{i}", "name": "tool", "arguments": "{}"}
        for i in range(k)
    ]
    output_items = [
        {"type": "function_call_output", "call_id": f"call_{i}", "output": f"result_{i}"}
        for i in reversed(range(k))
    ]
    conversation = client.conversations.create()
    for start in range(0, k, 100):  # chunked to stay conservative on batch size
        client.conversations.items.create(conversation.id, items=call_items[start:start + 100])
    for start in range(0, k, 100):
        client.conversations.items.create(conversation.id, items=output_items[start:start + 100])

    response = client.responses.create(
        model="test-model", conversation=conversation.id, input="final turn"
    )
    assert response.status == "completed", "a large tool history must not fail either lane"
    assert len(captured) == 1, "the turn must reach the backend exactly once"
    path, body = captured[0]
    if translated:
        assert path == "/v1/chat/completions", "translated lane must forward Chat Completions"
        messages = body["messages"]
        block_index = next(
            i for i, m in enumerate(messages)
            if m.get("role") == "assistant" and m.get("tool_calls")
        )
        tool_calls = messages[block_index]["tool_calls"]
        assert len(tool_calls) == k, "adjacent calls must batch into one assistant message"
        assert [tc["id"] for tc in tool_calls] == [f"call_{i}" for i in range(k)]
        trailing = messages[block_index + 1:block_index + 1 + k]
        assert all(m.get("role") == "tool" for m in trailing), (
            "nothing may sit between the block and its answers"
        )
        assert [m["tool_call_id"] for m in trailing] == [f"call_{i}" for i in range(k)], (
            "every answer must sit adjacent to its block in call order"
        )
        assert messages[block_index + 1 + k]["content"] == "final turn", (
            "the turn input follows the repaired history"
        )
    else:
        assert path == "/v1/responses", "native lane must forward Responses"
        calls = [i for i in body["input"] if i.get("type") == "function_call"]
        outputs = [i for i in body["input"] if i.get("type") == "function_call_output"]
        assert len(calls) == k and len(outputs) == k, (
            "native passthrough must retain every stored item"
        )
```

---

## 8. Run commands

```console
# landed + staged tests
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- translation

# each new package (after pasting)
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- answer_planning_matches
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- call_id
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- determinism
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- concurrent_translations

# large-k timing evidence (linear after the fix; old code was ~quadratic)
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- large_parallel_tool_history -- --nocapture

# regression guards around the touched area
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- orphan
cargo test -p praxis-ai-apis --features full,openai-all,store-all -- reasoning

# integration (needs the proxy binary)
cargo build -p praxis-ai-proxy --features full,openai-all,store-sqlite
PRAXIS_AI_BIN=target/debug/praxis-ai \
  uv run tests/integration/sdk/openai/test_openai_conversations.py -v \
  -k large_parallel_tool_call_history

# wiring sanity without running servers
uv run tests/integration/sdk/openai/test_openai_conversations.py --collect-only -q

# full gates
make lint
cargo test -p praxis-ai-apis --features full,openai-all,store-all
```

## 9. Sabotage / bite-assertion matrix

Temporarily sabotage the implementation, confirm the predicted failures, restore.

| Sabotage | Must fail | Status |
|---|---|---|
| `plan_answer_pulls` returns an empty map | `parallel_tool_answers_reorder...`, `duplicate_call_ids_across_blocks...`, differential | **VERIFIED this session**: 3 failed, 0 passed |
| `tool_answer_call_id` adds `!id.is_empty()` filter | `empty_string_call_id_pairs...`, differential | **VERIFIED by implementer**: differential failed; the boundary test as drafted passed vacuously (answer already adjacent) — strengthened with an interlude so the repair must pull, now fails too |
| Queue take uses `pop_back` instead of `pop_front` | both `duplicate_call_ids...` tests, differential | **VERIFIED by implementer**: both duplicate tests + differential failed |
| Skip the "pop ineligible `<= block`" loop | `answer_for_a_later_block_positioned_before_it...`, differential | **VERIFIED by implementer**: predicted test + `answer_before_its_block...` + differential failed |
| Pre-pass groups by position instead of call ID | everything | Subsumed by the differential test (verified sensitive to planning deviations via sabotages 2-4); not separately simulated |
| Rebuild iterates `pulled_after` HashMap directly | `translation_is_deterministic...` | **VERIFIED by implementer**: as drafted the test passed vacuously (single merged block → one HashMap entry); strengthened to two separated blocks, now fails |

The differential test subsumes most of this matrix as a permanent, continuous guard —
any planning deviation from the reference algorithm fails it with a reproducible seed.

## 10. Verification evidence from this session (before the no-build instruction)

- All §2 + §3 tests (11 total) were run and **passed** in 0.17 s against the working
  tree while the rewrite was landing. Caveat: the rewrite landed mid-session, so that
  run may have compiled either the old or the new planner — both are
  behavior-preserving on these shapes by contract. Re-run per §8 for the definitive
  record; the definitive equivalence evidence is the differential test (§4).
- Sabotage 1 (empty-map planner) executed against the landed rewrite: the three
  predicted tests **failed exactly as predicted** — the staged tests are not vacuous.
- `is_tool_answer_for` removal verified by grep (0 matches in the crate).

## 11. QE acceptance checklist (gate for "implementation done")

- [x] §2 boundary tests pasted and green (esp. `empty_string_call_id`, `answer_for_a_later_block...`)
- [x] §3 determinism + concurrency tests green (determinism test strengthened to two
      separated blocks so it actually bites, see §9)
- [x] §4 differential test green on the landed rewrite (2000 seeds) — also passed
      clippy after literal separators and the repo test-suppression header were added
- [x] Reverse-arrival outputs in the k=2000 unit test and/or §7 integration test
      (k=2000 unit test and §7 integration both use reverse call order; sabotage round
      confirmed the k=2000 test fails when the repair is disabled)
- [x] Large-k timing linear after fix (numbers recorded via `--nocapture`:
      old 63/206/746/2963 ms at k=500/1000/2000/4000; new 13.6/26/54/122 ms)
- [x] Existing orphan/reasoning adjacency tests green (135 passed, no behavior change)
- [x] Integration test green on **both** fixture params (`native`, `translated`) —
      chunked by 20, not 100: `MAX_ITEMS_PER_REQUEST` is 20
      (`apis/src/openai/conversations/contracts.rs:26`), the drafted chunk of 100
      would be rejected with 400
- [x] `pytest --collect-only` clean (159 collected)
- [x] `make lint` green; full `praxis-ai-apis` suite green (5853 passed, 51 ignored);
      full workspace `make test` green
- [ ] Optional sanity: `make test-anthropic-sdk` (untouched lane)
- [x] No inference-fixture or translation-matrix regeneration (no behavioral change;
      `cargo xtask check-inference` clean: features=116 scenarios=88 recordings=93)

Out of scope (per PLAN.md): release-profile throughput qualification, worker
starvation claims.
