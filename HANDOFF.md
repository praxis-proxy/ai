# Handoff — PRAXIS/ai

Updated: 2026-12-08
Branch: feature/issue-1892-quadratic-tool-answer-scan (head: a0c041f8)
Status: PR #2408 open, **mergeable, all CI green on a0c041f8** (including coverage on the retriggered run — first run's coverage failure was the intermittent SQLite allocation-budget flake, see Next). Awaiting review/merge.

## Done
- Rewrote `plan_answer_pulls` (apis/src/openai/translation/chat_completions.rs) from per-call-ID quadratic rescans to a single O(n) pre-pass: answer positions grouped by call ID into ascending `VecDeque` queues, per-block pop of ineligible `<= block` entries, then take front. `is_tool_answer_for` replaced by `tool_answer_call_id` helper. Behavior-preserving; `keep_tool_answers_adjacent` rebuild untouched.
- Timing evidence (debug build, k=500/1000/2000/4000): 63/206/746/2963 ms before → 13.6/26/54/122 ms after.
- Tests: 5 plan unit tests (large-k uses reverse-arrival answers so it bites), QE package from TESTS.md fully implemented: 8 boundary tests, determinism (strengthened to two separated blocks) + concurrency tests, 2000-seed differential test (old planner kept verbatim as `#[cfg(test)]` reference), k=1000 integration test on both `conversation_backend` lanes (chunk=20 — NOT 100; `MAX_ITEMS_PER_REQUEST`=20 in apis/src/openai/conversations/contracts.rs:26).
- Sabotage matrix executed (§9 of TESTS.md): empty-map, empty-ID filter, pop_back, skipped ineligible-pop, HashMap-driven rebuild — each failed the predicted tests, then restored (grep SABOTAGE = 0). Two QE-package defects found and fixed: vacuous `empty_string_call_id`/determinism tests (strengthened), wrong chunk size, clippy violations in the differential module.
- Local gates green: `make lint`, full apis suite (5853 passed), full workspace `make test`, `cargo xtask check-inference` clean, conversations SDK file (156 passed), collect-only (159).
- Commit 6bd54324 (perf(apis), DCO-signed) + a0c041f8 (empty CI retrigger, documents the flake) pushed to fork Artemon-line/ai.

## Next
- PR #2408 is mergeable with all checks green — get review approval and squash-merge (empty retrigger commit a0c041f8 disappears on squash).
- If the coverage flake (store-backends/tests/history_allocations.rs:203, 693-byte budget overshoot under llvm-cov, SQLx background-thread noise, #1776 precedent) recurs on other PRs: consider a standalone stabilization PR widening the count=4096 restore budget the way #1776 did for the sibling test.
- If the QE agent revisits: TESTS.md §9/§11 were updated with the verification record; QE must not edit code directly (user instruction this session).
- Optional unchecked item from TESTS.md §11: `make test-anthropic-sdk` sanity (untouched lane; anthropic-sdk CI lane was green).

## Active PRs
- https://github.com/praxis-proxy/ai/pull/2408 (open, head a0c041f8, closes #1892)
