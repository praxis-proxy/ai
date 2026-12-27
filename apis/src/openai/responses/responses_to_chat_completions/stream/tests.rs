// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Behavioral tests for the streaming Chat Completions to Responses converter.

use serde_json::{Value, json};

use super::*;
use crate::openai::translation::chat_completions::{ResponseContext, chat_response_to_response_resource};

/// Stable response id used across tests.
const RESPONSE_ID: &str = "resp_test";
/// Resource creation timestamp.
const CREATED_AT: u64 = 1_700_000_000;
/// Wall-clock time supplied to each callback.
const NOW: u64 = 1_700_000_005;

/// Generous limits that never trip in the happy-path tests.
pub(crate) fn wide_limits() -> StreamLimits {
    StreamLimits {
        max_sse_buffer_bytes: 1 << 20,
        max_stream_events: 100_000,
        max_tool_call_argument_bytes: 1 << 20,
        max_tool_calls: 128,
        stream_timeout_secs: 0,
        max_body_bytes: 1 << 24,
        max_stream_frames: 1_000_000,
        max_emitted_sse_frame_bytes: 1 << 24,
    }
}

/// Canonical Responses request body borrowed by snapshots.
fn request_body() -> Value {
    json!({"model": "gpt-4.1-mini", "input": "hi", "stream": true})
}

/// Build a converter with the given limits.
fn converter(limits: StreamLimits) -> StreamConverter {
    StreamConverter::new(RESPONSE_ID.to_owned(), CREATED_AT, limits, ReasoningOptions::default())
}

/// Borrow the request body's tool declarations for a snapshot, mirroring how
/// production threads `state.tools` into [`SnapshotInputs`].
fn tools_of(body: &Value) -> &[Value] {
    body.get("tools").and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

/// Feed one chunk and append any emitted bytes to `raw`.
fn push(conv: &mut StreamConverter, body: &Value, chunk: &[u8], raw: &mut Vec<u8>) {
    let inputs = SnapshotInputs {
        request_body: body,
        tools: tools_of(body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    if let Some(bytes) = conv.push(chunk, &inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }
}

/// Finalize the stream and append any emitted bytes to `raw`.
fn finish(conv: &mut StreamConverter, body: &Value, raw: &mut Vec<u8>) {
    let inputs = SnapshotInputs {
        request_body: body,
        tools: tools_of(body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    if let Some(bytes) = conv.finish(&inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }
}

/// Wrap Chat chunk JSON bodies as an SSE provider stream ending with `[DONE]`.
fn provider_stream(chunks: &[&str]) -> Vec<u8> {
    let mut raw = String::new();
    for chunk in chunks {
        raw.push_str("data: ");
        raw.push_str(chunk);
        raw.push_str("\n\n");
    }
    raw.push_str("data: [DONE]\n\n");
    raw.into_bytes()
}

/// Parse emitted Responses SSE bytes into `(event_type, payload)` pairs.
fn parse_events(raw: &[u8]) -> Vec<(String, Value)> {
    let text = std::str::from_utf8(raw).unwrap();
    text.split("\n\n")
        .filter(|frame| !frame.trim().is_empty())
        .map(|frame| {
            let mut event_type = String::new();
            let mut data = String::new();
            for line in frame.lines() {
                if let Some(rest) = line.strip_prefix("event: ") {
                    event_type = rest.to_owned();
                } else if let Some(rest) = line.strip_prefix("data: ") {
                    data = rest.to_owned();
                }
            }
            (event_type, serde_json::from_str::<Value>(&data).unwrap())
        })
        .collect()
}

/// Run a full provider stream at once and return parsed events.
pub(crate) fn run_stream(chunks: &[&str], limits: StreamLimits) -> Vec<(String, Value)> {
    let body = request_body();
    run_stream_with_body(chunks, &body, limits)
}

/// Run a complete provider stream against an explicit Responses request body.
fn run_stream_with_body(chunks: &[&str], body: &Value, limits: StreamLimits) -> Vec<(String, Value)> {
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    push(&mut conv, body, &provider_stream(chunks), &mut raw);
    finish(&mut conv, body, &mut raw);
    parse_events(&raw)
}

/// Return the event-type sequence for compact ordering assertions.
fn types(events: &[(String, Value)]) -> Vec<&str> {
    events.iter().map(|(name, _)| name.as_str()).collect()
}

/// Build the reference finite Responses resource for a full Chat completion.
fn finite_resource(full_completion: &Value) -> Value {
    let body = request_body();
    let context =
        ResponseContext::from_responses_request(&body, RESPONSE_ID.to_owned(), CREATED_AT).with_completed_at(NOW);
    chat_response_to_response_resource(full_completion, &context).unwrap()
}

#[test]
fn text_path_emits_canonical_sequence() {
    let events = run_stream(
        &[
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Hello"}}]}"#,
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":" world"}}]}"#,
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}"#,
        ],
        wide_limits(),
    );

    assert_eq!(
        types(&events),
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ],
    );

    // Sequence numbers are monotonic from zero.
    for (index, (_, payload)) in events.iter().enumerate() {
        assert_eq!(payload["sequence_number"], index as u64, "sequence number at {index}");
    }

    // Stable message item id follows the finite convention (response + chat id).
    let added = &events[2].1;
    assert_eq!(added["item"]["id"], "msg_resp_test_chatcmpl_1");
    assert_eq!(added["output_index"], 0);

    // Accumulated text and logprobs.
    let text_done = &events[6].1;
    assert_eq!(text_done["text"], "Hello world");
    assert_eq!(text_done["logprobs"], json!([]));

    // Terminal resource matches the finite translation exactly.
    let full = json!({
        "id": "chatcmpl_1",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello world"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    });
    assert_eq!(events[9].1["response"], finite_resource(&full));
}

#[test]
fn streaming_chat_citations_appear_in_annotation_events_and_terminal_item() {
    let events = run_stream(
        &[
            r#"{"id":"chatcmpl_citation","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl_citation","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Source"}}]}"#,
            r#"{"id":"chatcmpl_citation","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"annotations":[{"type":"url_citation","url_citation":{"start_index":0,"end_index":5,"url":"https://example.com","title":"Example"}}]},"finish_reason":"stop"}]}"#,
        ],
        wide_limits(),
    );

    let annotation_events: Vec<_> = events
        .iter()
        .filter(|(name, _)| name == "response.output_text.annotation.added")
        .collect();
    assert_eq!(annotation_events.len(), 1);
    assert_eq!(annotation_events[0].1["annotation_index"], 0);
    assert_eq!(annotation_events[0].1["annotation"]["url"], "https://example.com");

    let expected = json!([{
        "type": "url_citation",
        "url": "https://example.com",
        "start_index": 0,
        "end_index": 5,
        "title": "Example"
    }]);
    let content_part_done = events
        .iter()
        .find(|(name, _)| name == "response.content_part.done")
        .expect("stream should complete the text content part");
    assert_eq!(content_part_done.1["part"]["annotations"], expected);

    let terminal = events
        .iter()
        .find(|(name, _)| name == "response.completed")
        .expect("stream should complete");
    assert_eq!(
        terminal.1["response"]["output"][0]["content"][0]["annotations"],
        expected
    );
}

#[test]
fn streaming_chat_citations_survive_split_annotation_frames_and_closeout() {
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    let content_frame = format!(
        "data: {}\n\n",
        r#"{"id":"chatcmpl_citation_split","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Source"}}]}"#
    );
    push(&mut conv, &body, content_frame.as_bytes(), &mut raw);
    let before_annotation = parse_events(&raw);
    assert!(
        before_annotation
            .iter()
            .any(|(name, _)| name == "response.output_text.delta"),
        "text must be delivered before the provider stream ends"
    );
    assert!(
        before_annotation
            .iter()
            .all(|(name, _)| name != "response.output_text.annotation.added")
    );

    let annotation_frame = format!(
        "data: {}\n\n",
        r#"{"id":"chatcmpl_citation_split","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"annotations":[{"type":"url_citation","url_citation":{"start_index":0,"end_index":6,"url":"https://example.com","title":"Example"}}]},"finish_reason":"stop"}]}"#
    );
    let split_at = annotation_frame.find("end_index").unwrap();
    push(&mut conv, &body, &annotation_frame.as_bytes()[..split_at], &mut raw);
    let after_partial_frame = parse_events(&raw);
    assert!(
        after_partial_frame
            .iter()
            .all(|(name, _)| name != "response.output_text.annotation.added"),
        "an incomplete provider frame must not emit a citation"
    );
    push(&mut conv, &body, &annotation_frame.as_bytes()[split_at..], &mut raw);
    let after_complete_frame = parse_events(&raw);
    assert!(
        after_complete_frame
            .iter()
            .all(|(name, _)| name != "response.output_text.annotation.added"),
        "closeout annotations stay deferred until clean provider termination"
    );

    push(&mut conv, &body, b"data: [DONE]\n\n", &mut raw);
    let events = parse_events(&raw);
    let closeout = &events[after_complete_frame.len()..];
    assert_eq!(
        types(closeout),
        [
            "response.output_text.annotation.added",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed"
        ]
    );
    assert_eq!(closeout[0].1["annotation"]["end_index"], 6);
    assert_eq!(
        closeout[0].1["annotation"],
        closeout[4].1["response"]["output"][0]["content"][0]["annotations"][0]
    );
    finish(&mut conv, &body, &mut raw);
    assert_eq!(parse_events(&raw).len(), events.len());
}

#[test]
fn streamed_url_citation_matches_cleaned_file_search_closeout() {
    let body = request_body();
    let files = std::collections::HashMap::from([("file-q4".to_owned(), "q4.txt".to_owned())]);
    let wire = provider_stream(&[
        r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"<|file-"}}]}"#,
        r#"{"choices":[{"index":0,"delta":{"content":"q4|>Source","annotations":[{"type":"url_citation","url_citation":{"start_index":11,"end_index":17,"url":"https://example.com","title":"Source"}}]},"finish_reason":"stop"}]}"#,
    ]);
    for (limit, expected_terminal) in [
        (None, "response.completed"),
        (Some(0), "response.failed"),
        (Some(65_536), "response.completed"),
    ] {
        let mut conv = converter(wide_limits());
        let inputs = SnapshotInputs {
            request_body: &body,
            tools: &[],
            original_tool_choice: None,
            citation_files: Some(&files),
            citation_staging_limit: limit,
            now: NOW,
        };
        let raw = conv.push(&wire, &inputs).unwrap().unwrap();
        let events = parse_events(&raw);
        let terminal = events.last().unwrap();
        assert_eq!(terminal.0, expected_terminal);
        if expected_terminal == "response.failed" {
            assert!(conv.take_file_citation_rewrite_id().is_none());
            assert!(!types(&events).contains(&"response.output_text.annotation.added"));
            continue;
        }
        let part = &terminal.1["response"]["output"][0]["content"][0];
        assert_eq!(part["text"], "Source");
        assert_eq!(part["annotations"][0]["start_index"], 0);
        assert_eq!(part["annotations"][0]["end_index"], 6);
        assert_eq!(part["annotations"][1]["type"], "file_citation");
        for (index, (_, event)) in events
            .iter()
            .filter(|(name, _)| name == "response.output_text.annotation.added")
            .enumerate()
        {
            assert_eq!(event["annotation_index"], index);
            assert_eq!(event["annotation"], part["annotations"][index]);
        }
        let matching = |kind: &str| events.iter().find(|(name, _)| name == kind).unwrap();
        assert_eq!(matching("response.output_text.done").1["text"], part["text"]);
        assert_eq!(matching("response.content_part.done").1["part"], *part);
        assert_eq!(
            matching("response.output_item.done").1["item"],
            terminal.1["response"]["output"][0]
        );
        assert_eq!(
            conv.take_file_citation_rewrite_id().as_deref(),
            Some("msg_resp_test_c1")
        );
    }
}

#[test]
fn discarded_annotations_do_not_open_empty_message_text() {
    let refusal = run_stream(
        &[
            r#"{"id":"chatcmpl_refusal_annotation","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"refusal":"No","annotations":[null]},"finish_reason":"stop"}]}"#,
        ],
        wide_limits(),
    );
    assert!(
        refusal
            .iter()
            .all(|(name, _)| name != "response.output_text.annotation.added")
    );
    let refusal_terminal = &refusal.last().unwrap().1["response"]["output"];
    assert_eq!(refusal_terminal.as_array().unwrap().len(), 1);
    assert_eq!(refusal_terminal[0]["content"].as_array().unwrap().len(), 1);
    assert_eq!(refusal_terminal[0]["content"][0]["type"], "refusal");
    let refusal_done = refusal
        .iter()
        .find(|(name, _)| name == "response.output_item.done")
        .unwrap();
    assert_eq!(refusal_done.1["item"], refusal_terminal[0]);

    let tool_only = run_stream(
        &[
            r#"{"id":"chatcmpl_tool_annotation","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"annotations":[null],"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
        ],
        wide_limits(),
    );
    assert!(
        tool_only
            .iter()
            .all(|(name, _)| name != "response.output_text.annotation.added")
    );
    let tool_terminal = &tool_only.last().unwrap().1["response"]["output"];
    assert_eq!(tool_terminal.as_array().unwrap().len(), 1);
    assert_eq!(tool_terminal[0]["type"], "function_call");
    assert!(
        tool_only
            .iter()
            .all(|(name, event)| name != "response.output_item.added" || event["item"]["type"] != "message")
    );
    let tool_done = tool_only
        .iter()
        .find(|(name, _)| name == "response.output_item.done")
        .unwrap();
    assert_eq!(tool_done.1["item"], tool_terminal[0]);
}

#[test]
fn annotations_before_text_are_retained_until_output_text_arrives() {
    let citation = json!({
        "type": "url_citation",
        "url_citation": {
            "start_index": 0,
            "end_index": 0,
            "url": "https://example.com",
            "title": "Example"
        }
    });
    let citation_chunk = json!({
        "id": "chatcmpl_annotation_before_text",
        "object": "chat.completion.chunk",
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "delta": {"annotations": [citation]}}]
    })
    .to_string();
    let before_text = run_stream(
        &[
            citation_chunk.as_str(),
            r#"{"id":"chatcmpl_annotation_before_text","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"x"}}]}"#,
            r#"{"id":"chatcmpl_annotation_before_text","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ],
        wide_limits(),
    );
    assert_eq!(
        before_text.last().unwrap().1["response"]["output"][0]["content"][0]["annotations"][0]["url"],
        "https://example.com"
    );
}

#[test]
fn citation_events_are_budgeted_before_stream_closeout() {
    let body = request_body();
    let citation = json!({
        "type": "url_citation",
        "url_citation": {
            "start_index": 0, "end_index": 2, "title": "Source", "url": "https://example.com"
        }
    });
    let text = json!({
        "id": format!("chatcmpl_{}", "é".repeat(512)),
        "object": "chat.completion.chunk",
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "delta": {"content": "Hi"}}]
    });
    let citations = json!({
        "choices": [{
            "index": 0,
            "delta": {"annotations": vec![citation; 8]},
            "finish_reason": "stop"
        }]
    });
    let text = format!("data: {text}\n\n");
    let citations = format!("data: {citations}\n\n");

    for split_closeout in [false, true] {
        for (remaining, expected_terminal, expected_citations) in
            [(8_192, "response.failed", 0), (65_536, "response.completed", 8)]
        {
            let mut conv = converter(wide_limits());
            let mut raw = Vec::new();
            push(&mut conv, &body, text.as_bytes(), &mut raw);
            let inputs = SnapshotInputs {
                request_body: &body,
                tools: tools_of(&body),
                original_tool_choice: None,
                citation_files: None,
                citation_staging_limit: Some(remaining),
                now: NOW,
            };
            let mut final_chunk = String::new();
            if split_closeout {
                assert!(conv.push(citations.as_bytes(), &inputs).unwrap().is_none());
                assert!(conv.budget_closeout_growth_charge().unwrap() > 24 * "Hi".len());
            } else {
                final_chunk.push_str(&citations);
            }
            final_chunk.push_str("data: [DONE]\n\n");
            let closeout = conv.push(final_chunk.as_bytes(), &inputs).unwrap().unwrap();
            let events = parse_events(&closeout);
            assert_eq!(events.last().unwrap().0, expected_terminal);
            assert_eq!(
                types(&events)
                    .iter()
                    .filter(|&&event| event == "response.output_text.annotation.added")
                    .count(),
                expected_citations
            );
            if expected_citations == 0 {
                assert_eq!(types(&events), ["response.failed"]);
            }
        }
    }
}

#[test]
fn malformed_annotations_are_discarded_before_retained_body_budget() {
    let body = request_body();
    let mut conv = converter(StreamLimits {
        max_body_bytes: 4096,
        ..wide_limits()
    });
    let mut raw = Vec::new();
    let large_invalid = json!({
        "id": "chatcmpl_invalid_annotations",
        "object": "chat.completion.chunk",
        "model": "gpt-4.1-mini",
        "choices": [{
            "index": 0,
            "delta": {"annotations": [{"type": "unsupported", "metadata": "x".repeat(16_384)}]}
        }]
    })
    .to_string();
    push(
        &mut conv,
        &body,
        format!("data: {large_invalid}\n\n").as_bytes(),
        &mut raw,
    );
    assert!(raw.is_empty());

    assert_eq!(conv.accumulated_bytes, 0);
    assert!(conv.annotations.is_empty());
    assert!(conv.message.is_none());
    push(
        &mut conv,
        &body,
        &provider_stream(&[r#"{"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}]}"#]),
        &mut raw,
    );
    assert_eq!(parse_events(&raw).last().unwrap().0, "response.completed");
}

#[test]
fn streaming_translation_follows_six_case_usage_contract() {
    let cases = [
        ("absent usage", None, 0, 0, 0),
        ("input only", Some(json!({"prompt_tokens": 10})), 10, 0, 10),
        ("output only", Some(json!({"completion_tokens": 8})), 0, 8, 8),
        (
            "components without total",
            Some(json!({"prompt_tokens": 10, "completion_tokens": 8})),
            10,
            8,
            18,
        ),
        (
            "explicit conflicting total",
            Some(json!({"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 99})),
            10,
            8,
            99,
        ),
        (
            "cache and reasoning breakdowns",
            Some(json!({
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 70, "cache_write_tokens": 10},
                "completion_tokens_details": {"reasoning_tokens": 6}
            })),
            100,
            20,
            120,
        ),
    ];

    for (label, usage, input, output, total) in cases {
        let content_chunk = json!({
            "id": "chatcmpl_usage_matrix",
            "object": "chat.completion.chunk",
            "model": "gpt-4.1-mini",
            "choices": [{"index": 0, "delta": {"content": "ok"}}]
        })
        .to_string();
        let finish_chunk = json!({
            "id": "chatcmpl_usage_matrix",
            "object": "chat.completion.chunk",
            "model": "gpt-4.1-mini",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        })
        .to_string();
        let usage_chunk = usage.map(|usage| {
            json!({
                "id": "chatcmpl_usage_matrix",
                "object": "chat.completion.chunk",
                "model": "gpt-4.1-mini",
                "choices": [],
                "usage": usage
            })
            .to_string()
        });
        let mut chunks = vec![content_chunk.as_str(), finish_chunk.as_str()];
        if let Some(usage_chunk) = usage_chunk.as_deref() {
            chunks.push(usage_chunk);
        }

        let events = run_stream(&chunks, wide_limits());
        let resource = &events.last().expect("stream should emit a terminal event").1["response"];
        assert_eq!(resource["usage"]["input_tokens"], input, "{label}");
        assert_eq!(resource["usage"]["output_tokens"], output, "{label}");
        assert_eq!(resource["usage"]["total_tokens"], total, "{label}");
        if label == "cache and reasoning breakdowns" {
            assert_eq!(resource["usage"]["input_tokens_details"]["cached_tokens"], 70);
            assert_eq!(resource["usage"]["input_tokens_details"]["cache_write_tokens"], 10);
            assert_eq!(resource["usage"]["output_tokens_details"]["reasoning_tokens"], 6);
        }
    }
}

#[test]
fn streaming_translation_handles_nonzero_zero_and_absent_cache_write_counts() {
    // 1. Nonzero cache_write_tokens
    let events_nonzero = run_stream(
        &[
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Hi"}}]}"#,
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_tokens_details":{"cached_tokens":8,"cache_write_tokens":2}}}"#,
        ],
        wide_limits(),
    );
    let completed_nonzero = &events_nonzero.last().unwrap().1["response"];
    assert_eq!(completed_nonzero["usage"]["input_tokens_details"]["cached_tokens"], 8);
    assert_eq!(
        completed_nonzero["usage"]["input_tokens_details"]["cache_write_tokens"],
        2
    );

    // 2. Explicit zero cache_write_tokens
    let events_zero = run_stream(
        &[
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Hi"}}]}"#,
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_tokens_details":{"cached_tokens":8,"cache_write_tokens":0}}}"#,
        ],
        wide_limits(),
    );
    let completed_zero = &events_zero.last().unwrap().1["response"];
    assert_eq!(completed_zero["usage"]["input_tokens_details"]["cached_tokens"], 8);
    assert_eq!(completed_zero["usage"]["input_tokens_details"]["cache_write_tokens"], 0);

    // 3. Absent cache_write_tokens
    let events_absent = run_stream(
        &[
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Hi"}}]}"#,
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_tokens_details":{"cached_tokens":8}}}"#,
        ],
        wide_limits(),
    );
    let completed_absent = &events_absent.last().unwrap().1["response"];
    assert_eq!(completed_absent["usage"]["input_tokens_details"]["cached_tokens"], 8);
    assert_eq!(
        completed_absent["usage"]["input_tokens_details"]["cache_write_tokens"],
        0
    );
}

#[test]
fn arbitrary_byte_splits_produce_identical_events() {
    let chunks = [
        r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#,
        r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Hi"}}]}"#,
        r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
    ];
    let stream = provider_stream(&chunks);

    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    for byte in &stream {
        push(&mut conv, &body, std::slice::from_ref(byte), &mut raw);
    }
    finish(&mut conv, &body, &mut raw);

    let mut split = parse_events(&raw);
    let mut whole = run_stream(&chunks, wide_limits());
    for (_, payload) in split.iter_mut().chain(&mut whole) {
        if let Some(padding) = payload.get_mut("obfuscation") {
            *padding = json!(padding.as_str().unwrap().len());
        }
    }
    assert_eq!(split, whole);
}

#[test]
fn refusal_path_emits_refusal_events() {
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"refusal":"I cannot"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"refusal":" help"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ],
        wide_limits(),
    );

    assert_eq!(
        types(&events),
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.refusal.delta",
            "response.refusal.delta",
            "response.refusal.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ],
    );
    let refusal_done = events.iter().find(|(name, _)| name == "response.refusal.done").unwrap();
    assert_eq!(refusal_done.1["refusal"], "I cannot help");
}

#[test]
fn terminal_content_order_matches_streamed_content_index() {
    // Content parts claim their content_index in arrival order, so a refusal that
    // streams before text is announced at content_index 0 and text at 1. The
    // terminal snapshot must honor that streamed order instead of the finite
    // builder's fixed text-then-refusal layout, or the client sees the parts in a
    // different order than the incremental events reported.
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"refusal":"no"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"yes"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ],
        wide_limits(),
    );

    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.completed");
    let content = &payload["response"]["output"][0]["content"];
    assert_eq!(
        content[0]["type"], "refusal",
        "refusal streamed first must remain first in the terminal snapshot: {content}",
    );
    assert_eq!(
        content[1]["type"], "output_text",
        "text streamed second must remain second: {content}"
    );
}

#[test]
fn length_finish_emits_incomplete_terminal() {
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"partial"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}"#,
        ],
        wide_limits(),
    );

    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.incomplete");
    assert_eq!(payload["response"]["status"], "incomplete");
    assert_eq!(payload["response"]["incomplete_details"]["reason"], "max_output_tokens");
    // An incomplete response never completed, so it carries no completion time.
    assert_eq!(
        payload["response"]["completed_at"],
        Value::Null,
        "an incomplete response has no completion moment, so completed_at must be null: {payload}",
    );
    // The closed message item carries the incomplete status.
    let item_done = events
        .iter()
        .find(|(name, _)| name == "response.output_item.done")
        .unwrap();
    assert_eq!(item_done.1["item"]["status"], "incomplete");
}

#[test]
fn single_tool_call_emits_function_events() {
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        ],
        wide_limits(),
    );

    assert_eq!(
        types(&events),
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ],
    );
    let added = &events[2].1;
    assert_eq!(added["item"]["type"], "function_call");
    assert_eq!(added["item"]["id"], "fc_call_1");
    assert_eq!(added["item"]["name"], "get_weather");
    let args_done = &events[5].1;
    assert_eq!(args_done["arguments"], "{\"city\":\"Paris\"}");
    // The Responses schema requires `name` on function_call_arguments.done.
    assert_eq!(args_done["name"], "get_weather");

    let full = json!({
        "id": "c1",
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]
            },
            "finish_reason": "tool_calls"
        }]
    });
    assert_eq!(events.last().unwrap().1["response"], finite_resource(&full));
}

#[test]
fn non_assistant_role_fails_closed() {
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"role":"user","content":"not assistant output"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ],
        wide_limits(),
    );

    assert_eq!(
        events.last().expect("stream should terminate after an invalid role").0,
        "response.failed",
        "a non-assistant provider delta must fail closed",
    );
}

#[test]
fn missing_choice_index_fails_closed() {
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"delta":{"content":"missing index"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ],
        wide_limits(),
    );

    assert_eq!(
        events
            .last()
            .expect("stream should terminate after a missing choice index")
            .0,
        "response.failed",
        "a provider choice without its required index must fail closed",
    );
}

#[test]
fn missing_or_unsupported_tool_call_type_fails_closed() {
    for tool_type in [None, Some("custom")] {
        let type_field = tool_type.map_or(String::new(), |value| format!(r#",\"type\":\"{value}\""#));
        let tool_chunk = format!(
            r#"{{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{{"index":0,"delta":{{"tool_calls":[{{"index":0,"id":"call_1"{type_field},"function":{{"name":"get_weather","arguments":"{{}}"}}}}]}}}}]}}"#,
        );
        let events = run_stream(
            &[
                tool_chunk.as_str(),
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
            ],
            wide_limits(),
        );

        assert_eq!(
            events
                .last()
                .expect("invalid tool-call type should terminate the stream")
                .0,
            "response.failed",
            "a missing or unsupported tool-call type must fail closed: {tool_type:?}",
        );
    }
}

#[test]
fn hosted_web_search_stream_emits_only_canonical_items() {
    let body = json!({
        "model": "gpt-4.1-mini",
        "input": "search for Praxis Proxy",
        "stream": true,
        "tools": [{"type": "web_search", "search_context_size": "high"}]
    });
    let events = run_stream_with_body(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_search_1","type":"function","function":{"name":"web_search"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"query\":"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Praxis Proxy\"}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        ],
        &body,
        wide_limits(),
    );

    assert_eq!(
        types(&events),
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.output_item.done",
            "response.completed",
        ],
        "the private compatibility function must not leak function-call argument events",
    );
    let added = &events[2].1;
    assert_eq!(added["output_index"], 0);
    assert_eq!(added["item"]["id"], "call_search_1");
    assert_eq!(added["item"]["type"], "web_search_call");
    assert_eq!(added["item"]["status"], "in_progress");
    assert_eq!(
        added["item"]["action"],
        json!({"type": "search", "queries": ["Praxis Proxy"]})
    );

    let done = &events[3].1;
    assert_eq!(done["output_index"], 0);
    assert_eq!(done["item"]["id"], "call_search_1");
    assert_eq!(done["item"]["type"], "web_search_call");
    assert_eq!(done["item"]["status"], "completed");
    assert_eq!(
        events.last().unwrap().1["response"]["output"][0],
        done["item"],
        "the terminal item must match the canonical item announced incrementally",
    );
}

#[test]
fn hosted_web_search_stream_emits_one_multi_query_call() {
    let body = json!({
        "model": "gpt-4o",
        "input": "search for two Praxis Proxy releases",
        "stream": true,
        "tools": [{"type": "web_search"}]
    });
    let events = run_stream_with_body(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_search_multi","type":"function","function":{"name":"web_search","arguments":"{\"queries\":[\"first release\",\"second release\"]}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        ],
        &body,
        wide_limits(),
    );

    let search_items = events
        .iter()
        .filter(|(name, _)| name == "response.output_item.done")
        .map(|(_, payload)| &payload["item"])
        .filter(|item| item["type"] == "web_search_call")
        .collect::<Vec<_>>();
    assert_eq!(search_items.len(), 1, "{events:?}");
    assert_eq!(
        search_items[0]["action"],
        json!({"type": "search", "queries": ["first release", "second release"]})
    );
}

#[test]
fn streaming_file_search_echo_uses_hosted_tools_after_backend_lowering() {
    // The streamed response object echoes tools/tool_choice on response.created
    // and response.completed. openai_file_search_dispatch lowers request_body to a
    // private `function` for the backend, while state.tools/state.tool_choice
    // retain the client's hosted declaration; the client-visible stream must echo
    // the hosted form, never the private shim.
    let lowered_request_body = json!({
        "model": "chat-only-model",
        "input": "find revenue",
        "stream": true,
        "tools": [{
            "type": "function",
            "name": "file_search",
            "description": "Search the configured vector stores for relevant files.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            },
            "strict": true
        }],
        "tool_choice": {"type": "function", "name": "file_search"}
    });
    let hosted_tools = vec![json!({"type": "file_search", "vector_store_ids": ["vs_q4"]})];
    let hosted_tool_choice = json!({"type": "file_search"});
    let inputs = SnapshotInputs {
        request_body: &lowered_request_body,
        tools: &hosted_tools,
        original_tool_choice: Some(&hosted_tool_choice),
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };

    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    let stream = provider_stream(&[
        r#"{"id":"c1","object":"chat.completion.chunk","model":"chat-only-model","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#,
        r#"{"id":"c1","object":"chat.completion.chunk","model":"chat-only-model","choices":[{"index":0,"delta":{"content":"Revenue was strong."}}]}"#,
        r#"{"id":"c1","object":"chat.completion.chunk","model":"chat-only-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
    ]);
    if let Some(bytes) = conv.push(&stream, &inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }
    if let Some(bytes) = conv.finish(&inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }
    let events = parse_events(&raw);

    let created = events
        .iter()
        .find(|(name, _)| name == "response.created")
        .expect("stream must emit a response.created frame");
    assert_eq!(
        created.1["response"]["tools"][0]["type"], "file_search",
        "response.created must echo the hosted file_search tool, not the private function"
    );
    assert_eq!(
        created.1["response"]["tools"][0]["vector_store_ids"],
        json!(["vs_q4"]),
        "hosted vector_store_ids must survive into the streamed echo"
    );
    assert_eq!(
        created.1["response"]["tool_choice"],
        json!({"type": "file_search"}),
        "response.created must echo the hosted forced tool_choice"
    );

    let terminal = events.last().expect("stream must emit a terminal frame");
    assert_eq!(terminal.0, "response.completed");
    assert_eq!(
        terminal.1["response"]["tools"][0]["type"], "file_search",
        "response.completed must echo the hosted file_search tool, not the private function"
    );
    assert_eq!(
        terminal.1["response"]["tool_choice"],
        json!({"type": "file_search"}),
        "response.completed must echo the hosted forced tool_choice"
    );
}

#[test]
fn incomplete_hosted_web_search_uses_a_valid_item_status() {
    let body = json!({
        "model": "gpt-4.1-mini",
        "input": "search for Praxis Proxy",
        "stream": true,
        "tools": [{"type": "web_search"}]
    });
    let events = run_stream_with_body(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_search_1","type":"function","function":{"name":"web_search","arguments":"{\"query\":\"Praxis Proxy\"}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}"#,
        ],
        &body,
        wide_limits(),
    );

    let item_done = events
        .iter()
        .find(|(name, _)| name == "response.output_item.done")
        .expect("hosted search should emit a completed output-item event");
    assert_eq!(
        item_done.1["item"]["status"], "failed",
        "an interrupted hosted search must use a status allowed by WebSearchToolCall",
    );
    let terminal = events.last().expect("stream should emit a terminal event");
    assert_eq!(terminal.0, "response.incomplete");
    assert_eq!(terminal.1["response"]["status"], "incomplete");
    assert_eq!(terminal.1["response"]["output"][0]["status"], "failed");
}

#[test]
fn interrupted_hosted_web_search_closes_without_parsing_partial_arguments() {
    for tool_type in ["web_search", "web_search_preview"] {
        let body = json!({"model": "m", "input": "Search", "stream": true, "tools": [{"type": tool_type}]});
        for (reason, detail) in [("length", "max_output_tokens"), ("content_filter", "content_filter")] {
            for arguments in ["", "{\"queries\":[\"par", "{\"queries\":[\"complete\"]}"] {
                let mut conv = converter(wide_limits());
                let mut raw = Vec::new();
                let start = json!({"id": "c1", "object": "chat.completion.chunk", "model": "m", "choices": [{"index": 0, "delta": {
                    "role": "assistant", "content": "Before search",
                    "tool_calls": [{"index": 0, "id": "call_search", "type": "function",
                        "function": {"name": "web_search", "arguments": arguments}}]
                }}]})
                .to_string();
                let wire = format!("data: {start}\n\n");
                for chunk in wire.as_bytes().chunks(7) {
                    push(&mut conv, &body, chunk, &mut raw);
                }
                let before = parse_events(&raw);
                assert!(before.iter().any(|(name, _)| name == "response.output_text.delta"));
                assert!(!before.iter().any(|(name, _)| name == "response.output_item.done"));
                let terminal = json!({"id": "c1", "object": "chat.completion.chunk", "model": "m", "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}).to_string();
                push(&mut conv, &body, &provider_stream(&[&terminal]), &mut raw);
                finish(&mut conv, &body, &mut raw);
                let events = parse_events(&raw);
                assert_eq!(events.last().unwrap().0, "response.incomplete");
                let response = &events.last().unwrap().1["response"];
                assert_eq!(response["incomplete_details"], json!({"reason": detail}));
                let done: Vec<&Value> = events
                    .iter()
                    .filter(|(name, _)| name == "response.output_item.done")
                    .map(|(_, data)| &data["item"])
                    .collect();
                assert_eq!(done, response["output"].as_array().unwrap().iter().collect::<Vec<_>>());
                assert_eq!(
                    done[1],
                    &json!({"id": "call_search", "type": "web_search_call", "status": "failed"})
                );
                let added = events
                    .iter()
                    .find(|(name, data)| name == "response.output_item.added" && data["output_index"] == 1)
                    .unwrap();
                assert_eq!(
                    added.1["item"],
                    json!({"id": "call_search", "type": "web_search_call", "status": "in_progress"})
                );
                assert_eq!(
                    events.iter().filter(|(name, _)| name == "response.incomplete").count(),
                    1
                );
            }
        }
    }
}

#[test]
fn fragmented_function_name_can_outgrow_hosted_search_name() {
    let body = json!({"model": "m", "input": "hi", "stream": true, "tools": [
        {"type": "web_search"},
        {"type": "function", "name": "web_search_custom", "parameters": {"type": "object"}}
    ]});
    let events = run_stream_with_body(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_custom","type":"function","function":{"name":"web_search"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"_custom"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        ],
        &body,
        wide_limits(),
    );
    let item = &events.last().unwrap().1["response"]["output"][0];
    assert_eq!(item["type"], "function_call");
    assert_eq!(item["name"], "web_search_custom");
    assert_eq!(item["arguments"], "{}");
    assert!(
        events
            .iter()
            .any(|(name, data)| { name == "response.function_call_arguments.delta" && data["delta"] == "{}" })
    );
}

#[test]
fn multiple_tool_calls_preserve_output_order() {
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"first","arguments":"{}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"second","arguments":"{}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        ],
        wide_limits(),
    );

    let output = &events.last().unwrap().1["response"]["output"];
    let names: Vec<&str> = output
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["first", "second"]);
    let added: Vec<&Value> = events
        .iter()
        .filter(|(name, _)| name == "response.output_item.added")
        .map(|(_, p)| p)
        .collect();
    assert_eq!(added[0]["output_index"], 0);
    assert_eq!(added[1]["output_index"], 1);
}

#[test]
fn staggered_tool_calls_use_emit_order() {
    // Two tool calls whose identity and argument fragments interleave: call 0's
    // id and name arrive first, but call 1's arguments begin before call 0's.
    // Under dense allocation the output index is claimed when each item's
    // `output_item.added` is emitted (at the first argument fragment), so call 1
    // — whose arguments begin first — takes index 0, and call 0 takes index 1.
    // Canonical OpenResponses defines `output_index` as the index of the item
    // actually added, so allocating at emit keeps the streamed indices dense.
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"first"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"second","arguments":"{}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        ],
        wide_limits(),
    );

    let output = &events.last().unwrap().1["response"]["output"];
    let names: Vec<&str> = output
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        vec!["second", "first"],
        "tool order follows the order items are emitted (arguments begin), not first appearance",
    );
    // Each item's streamed output_index follows emit order: call 1's arguments
    // begin first, so its item is announced first and claims index 0.
    let mut announced: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    for (name, payload) in &events {
        if name == "response.output_item.added" {
            let id = payload["item"]["id"].as_str().unwrap().to_owned();
            announced.insert(id, payload["output_index"].as_u64().unwrap());
        }
    }
    assert_eq!(
        announced.get("fc_call_b"),
        Some(&0),
        "the call whose arguments begin first takes output index 0"
    );
    assert_eq!(
        announced.get("fc_call_a"),
        Some(&1),
        "the call whose arguments begin later takes output index 1"
    );
}

#[test]
fn split_identity_tool_calls_use_emit_order() {
    // Call 0 appears first carrying only its id; call 1 then arrives fully
    // identified (id and name) and emits its item before call 0's name arrives.
    // Under dense allocation the output index is claimed when each item's
    // `output_item.added` is emitted, so call 1 takes index 0 and call 0 takes
    // index 1. An id-only fragment that is only named later is ordered by when its
    // item is emitted, not by when it first appeared — the trade-off dense
    // allocation makes to keep the streamed indices hole-free. Realistic providers
    // send id and name together, so emit order equals appearance order for them.
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function"}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"second","arguments":"{}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"first","arguments":"{}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        ],
        wide_limits(),
    );

    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.completed", "both calls are fully identified: {payload}");
    let names: Vec<&str> = payload["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        vec!["second", "first"],
        "tool order follows the order items are emitted; the fully-identified call emits first: {payload}",
    );

    let mut announced: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    for (name, payload) in &events {
        if name == "response.output_item.added" {
            let id = payload["item"]["id"].as_str().unwrap().to_owned();
            announced.insert(id, payload["output_index"].as_u64().unwrap());
        }
    }
    assert_eq!(
        announced.get("fc_call_b"),
        Some(&0),
        "the call whose item is emitted first takes output index 0",
    );
    assert_eq!(
        announced.get("fc_call_a"),
        Some(&1),
        "the id-only-first call takes output index 1 because its item is emitted later",
    );
}

#[test]
fn malformed_tool_after_partial_output_fails_with_empty_snapshot() {
    // An id-only tool call never gains a name, so it never emits an item and
    // never claims an output index: the later text message claims index 0 with no
    // hole (dense allocation at emit). Closing then fails closed with
    // ToolCallMissingIdentity during prevalidation, before the message item
    // streams any done event. The failed terminal must not manufacture completed
    // output: its snapshot carries an empty output array and a null completed_at,
    // since a failed response has no completion moment.
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_x"}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"partial answer"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        ],
        wide_limits(),
    );

    let (name, payload) = events.last().unwrap();
    assert_eq!(
        name, "response.failed",
        "an id-only tool call must fail closed at close"
    );

    // The unidentified tool call never emits an item, so it claims no index; the
    // message claims index 0 with no hole.
    let mut announced: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    for (name, payload) in &events {
        if name == "response.output_item.added" {
            let id = payload["item"]["id"].as_str().unwrap().to_owned();
            announced.insert(id, payload["output_index"].as_u64().unwrap());
        }
    }
    assert_eq!(
        announced.get("msg_resp_test_c1"),
        Some(&0),
        "the message claims output index 0 because the unidentified tool call never emits an item",
    );
    assert!(
        !announced.contains_key("fc_call_x"),
        "an unidentified tool call is never announced",
    );

    // The failed snapshot manufactures no output and carries no completion time.
    assert_eq!(
        payload["response"]["status"], "failed",
        "the terminal resource status must be failed: {payload}",
    );
    assert_eq!(
        payload["response"]["output"],
        json!([]),
        "a failed terminal must not manufacture completed output: {payload}",
    );
    assert_eq!(
        payload["response"]["completed_at"],
        Value::Null,
        "a failed response has no completion moment, so completed_at must be null: {payload}",
    );
}

#[test]
fn partial_frame_after_terminal_fails_at_eof() {
    // A partial `data:` frame buffered after the successful terminal is
    // post-terminal data. It never completes, so `push` tolerates it, but EOF
    // must detect the buffered frame and fail closed rather than silently accept.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        &provider_stream(&[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}"#,
        ]),
        &mut raw,
    );
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    // A partial trailing frame (no blank line) buffers but yields no complete
    // frame, so the terminal-phase push tolerates it.
    conv.push(b"data: {\"id\":\"c1\"", &inputs)
        .expect("a partial post-terminal chunk yields no complete frame yet");
    let result = conv.finish(&inputs);
    assert!(
        result.is_err(),
        "a partial frame buffered after the terminal must fail closed at EOF",
    );
}

#[test]
fn unrepresentable_logprob_bytes_fail_before_the_offending_delta() -> Result<(), Box<dyn std::error::Error>> {
    let body = request_body();
    for (token_bytes, alternative_bytes) in [
        (Value::Null, json!([72, 105])),
        (json!([72, 105]), Value::Null),
        (Value::Null, Value::Null),
        (json!([72, "x"]), json!([72, 105])),
        (json!([72, 105]), json!([72, 1.5])),
    ] {
        let bad = json!({"id": "c1", "object": "chat.completion.chunk", "model": "gpt-4.1-mini",
            "choices": [{"index": 0, "delta": {"content": "private-token-marker"},
                "logprobs": {"content": [{"token": "private-token-marker", "logprob": -0.1,
                    "bytes": token_bytes,
                    "top_logprobs": [{"token": "Hi", "logprob": -0.2, "bytes": alternative_bytes}]}]}}]});
        let frame = format!("data: {bad}\n\n");
        for chunk_size in [1, 7, 64] {
            for emit_prefix in [false, true] {
                let mut conv = converter(wide_limits());
                let mut raw = Vec::new();
                if emit_prefix {
                    let prefix = b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"safe\"}}]}\n\n";
                    push(&mut conv, &body, prefix, &mut raw);
                    assert!(
                        parse_events(&raw)
                            .iter()
                            .any(|(name, value)| { name == "response.output_text.delta" && value["delta"] == "safe" }),
                        "valid text must be delivered before the next provider chunk"
                    );
                }
                for chunk in frame.as_bytes().chunks(chunk_size) {
                    push(&mut conv, &body, chunk, &mut raw);
                }
                finish(&mut conv, &body, &mut raw);
                push(&mut conv, &body, b"data: [DONE]\n\n", &mut raw);
                let events = parse_events(&raw);
                assert_eq!(events.iter().filter(|(name, _)| name == "response.failed").count(), 1);
                assert!(!events.iter().any(|(name, _)| name == "response.completed"));
                let failed = &events.last().ok_or("missing failed event")?.1["response"];
                assert_eq!(failed["status"], "failed");
                assert_eq!(failed["output"], json!([]));
                assert_eq!(failed["error"]["message"], LOGPROB_BYTES_ERROR);
                assert!(
                    !std::str::from_utf8(&raw)?.contains("private-token-marker"),
                    "unsupported token data must never reach a delta or terminal event"
                );
                assert_eq!(conv.phase, Phase::Failed);
            }
        }
    }
    Ok(())
}

#[test]
fn detached_unrepresentable_logprob_bytes_fail_before_any_text_event() -> Result<(), Box<dyn std::error::Error>> {
    let body = request_body();
    for (token_bytes, alternative_bytes) in [(Value::Null, json!([72, 105])), (json!([72, 105]), Value::Null)] {
        let logprobs = json!([{
            "token": "private-token-marker",
            "logprob": -0.1,
            "bytes": token_bytes,
            "top_logprobs": [{"token": "Hi", "logprob": -0.2, "bytes": alternative_bytes}]
        }]);
        let detached = json!({
            "id": "c1",
            "object": "chat.completion.chunk",
            "model": "gpt-4.1-mini",
            "choices": [{"index": 0, "delta": {}, "logprobs": {"content": logprobs}}]
        });
        let frame = format!("data: {detached}\n\n");
        for chunk_size in [1, 7, 64] {
            let mut conv = converter(wide_limits());
            let mut raw = Vec::new();
            for chunk in frame.as_bytes().chunks(chunk_size) {
                push(&mut conv, &body, chunk, &mut raw);
            }

            assert!(raw.is_empty(), "detached logprobs must wait for text before failing");
            push(
                &mut conv,
                &body,
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\n",
                &mut raw,
            );

            let events = parse_events(&raw);
            assert_eq!(events.last().map(|(name, _)| name.as_str()), Some("response.failed"));
            assert_eq!(
                events
                    .last()
                    .map(|(_, event)| event["response"]["error"]["message"].as_str()),
                Some(Some(LOGPROB_BYTES_ERROR)),
                "detached token and alternative bytes fail with the actionable error"
            );
            assert!(
                !types(&events).iter().any(|name| matches!(
                    *name,
                    "response.output_item.added"
                        | "response.content_part.added"
                        | "response.output_text.delta"
                        | "response.output_text.done"
                )),
                "invalid detached logprobs must fail before opening a text item"
            );
            assert!(
                !std::str::from_utf8(&raw)?.contains("private-token-marker"),
                "invalid detached token data must not reach client events"
            );
        }
    }
    Ok(())
}

#[test]
fn integer_logprob_bytes_survive_delta_done_and_terminal_events() -> Result<(), Box<dyn std::error::Error>> {
    let logprobs = json!([{"token": "Hi", "logprob": -0.1, "bytes": [72, 105],
        "top_logprobs": [{"token": "Hi", "logprob": -0.2, "bytes": []}]}]);
    let logprobs_chunk = json!({"id": "c1", "object": "chat.completion.chunk", "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "delta": {}, "logprobs": {"content": logprobs}}]});
    let text_chunk = r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Hi"}}]}"#;
    let mut conv = converter(wide_limits());
    let body = request_body();
    let mut raw = Vec::new();
    let logprobs_frame = format!("data: {logprobs_chunk}\n\n");
    push(&mut conv, &body, logprobs_frame.as_bytes(), &mut raw);
    let before_text = parse_events(&raw);
    assert!(
        types(&before_text).iter().all(|name| !matches!(
            *name,
            "response.output_item.added" | "response.content_part.added" | "response.output_text.delta"
        )),
        "detached logprobs must wait for text before opening a message or content part"
    );

    push(&mut conv, &body, format!("data: {text_chunk}\n\n").as_bytes(), &mut raw);
    let after_text = parse_events(&raw);
    let text_delta = after_text
        .iter()
        .find(|(name, _)| name == "response.output_text.delta")
        .ok_or("missing text delta")?;
    assert_eq!(
        text_delta.1["logprobs"], logprobs,
        "deferred probabilities accompany the text they describe"
    );
    push(
        &mut conv,
        &body,
        &provider_stream(&[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ]),
        &mut raw,
    );
    finish(&mut conv, &body, &mut raw);
    let events = parse_events(&raw);
    for name in ["response.output_text.delta", "response.output_text.done"] {
        let event = &events
            .iter()
            .find(|(kind, _)| kind == name)
            .ok_or("missing text event")?
            .1;
        assert_eq!(event["logprobs"], logprobs, "{name}");
    }
    let terminal = &events.last().ok_or("missing terminal event")?.1["response"];
    assert_eq!(terminal["status"], "completed");
    assert_eq!(terminal["output"][0]["content"][0]["logprobs"], logprobs);
    Ok(())
}

#[test]
fn trailing_detached_logprobs_reach_done_and_terminal_events() {
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Hi"},"logprobs":{"content":[{"token":"H","bytes":[72],"logprob":-0.1,"top_logprobs":[]}]}}]}"#,
            r#"{"choices":[{"index":0,"delta":{},"logprobs":{"content":[{"token":"i","bytes":[105],"logprob":-0.2,"top_logprobs":[]}]},"finish_reason":"stop"}]}"#,
        ],
        wide_limits(),
    );

    let expected = json!([
        {"token":"H","bytes":[72],"logprob":-0.1,"top_logprobs":[]},
        {"token":"i","bytes":[105],"logprob":-0.2,"top_logprobs":[]},
    ]);
    let done = events
        .iter()
        .find(|(name, _)| name == "response.output_text.done")
        .unwrap();
    let terminal = events.last().unwrap();
    assert_eq!(done.1["logprobs"], expected);
    assert_eq!(terminal.0, "response.completed");
    assert_eq!(terminal.1["response"]["output"][0]["content"][0]["logprobs"], expected);
}

#[test]
fn non_text_logprobs_after_text_are_neither_validated_nor_appended() {
    let text = r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Hi","reasoning":"","reasoning_content":null,"refusal":"","tool_calls":[]},"logprobs":{"content":[{"token":"Hi","bytes":[72,105],"logprob":-0.1,"top_logprobs":[]}]}}]}"#;
    for (delta, finish) in [
        (json!({"reasoning": "think"}), "stop"),
        (json!({"refusal": "No"}), "stop"),
        (json!({"audio": {"data": "YQ=="}}), "stop"),
        (
            json!({"tool_calls":[{"index":0,"id":"call_1","type":"function",
                "function":{"name":"lookup","arguments":"{}"}}]}),
            "tool_calls",
        ),
    ] {
        let non_text = json!({"choices":[{"index":0,"delta":delta,
            "logprobs":{"content":[{"token":"unrelated","bytes":null,"logprob":-0.2,"top_logprobs":[]}]}}]});
        let trailing = json!({"choices":[{"index":0,"delta":{},"finish_reason":finish,
            "logprobs":{"content":[{"token":"<eos>","bytes":[],"logprob":-0.2,"top_logprobs":[]}]}}]});
        let events = run_stream(&[text, &non_text.to_string(), &trailing.to_string()], wide_limits());
        let expected = json!([{"token":"Hi","bytes":[72,105],"logprob":-0.1,"top_logprobs":[]}]);
        let (_, done) = events
            .iter()
            .find(|(name, _)| name == "response.output_text.done")
            .unwrap();
        let (terminal, event) = events.last().unwrap();
        assert_eq!(terminal, "response.completed", "{delta}");
        assert_eq!(done["logprobs"], expected, "{delta}");
        assert_eq!(
            event["response"]["output"][0]["content"][0]["logprobs"], expected,
            "{delta}"
        );
    }
}

#[test]
fn tool_only_stream_ignores_detached_unrepresentable_logprobs() {
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"logprobs":{"content":[{"token":"unused","bytes":null,"logprob":-0.1,"top_logprobs":[]}]},"finish_reason":"tool_calls"}]}"#,
        ],
        wide_limits(),
    );
    let terminal = events.last().unwrap();
    assert_eq!(terminal.0, "response.completed");
    let output = terminal.1["response"]["output"].as_array().unwrap();
    assert_eq!(output.len(), 1);
    assert_eq!(output[0]["type"], "function_call");
    assert!(
        events
            .iter()
            .all(|(name, _)| !name.starts_with("response.output_text."))
    );
}

#[test]
fn detached_logprobs_without_text_do_not_open_a_text_part() {
    let logprobs = json!([{"token": "Hi", "logprob": -0.1, "bytes": [72, 105], "top_logprobs": []}]);
    let detached = json!({"id": "c1", "object": "chat.completion.chunk", "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "delta": {}, "logprobs": {"content": logprobs}}]});
    let events = run_stream(
        &[
            &detached.to_string(),
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}"#,
        ],
        wide_limits(),
    );

    assert!(
        types(&events).iter().all(|name| !matches!(
            *name,
            "response.output_item.added"
                | "response.content_part.added"
                | "response.output_text.delta"
                | "response.output_text.done"
                | "response.content_part.done"
                | "response.output_item.done"
        )),
        "logprobs without text must not announce an item absent from the terminal resource"
    );
    let terminal = events.last().expect("incomplete response terminal event");
    assert_eq!(terminal.0, "response.incomplete");
    assert_eq!(terminal.1["response"]["output"], json!([]));
}

#[test]
fn large_retained_logprobs_trip_the_body_byte_limit() {
    // Each frame carries a single-byte text delta but a large logprobs payload
    // that is cloned into retained message state. Charging only the text delta
    // would let retained logprobs grow without bound past `max_body_bytes`.
    let limits = StreamLimits {
        max_body_bytes: 64,
        ..wide_limits()
    };
    let big_token = "a".repeat(120);
    let chunk = format!(
        r#"{{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{{"index":0,"delta":{{"content":"a"}},"logprobs":{{"content":[{{"token":"a","logprob":-0.1,"bytes":[97],"top_logprobs":[{{"token":"{big_token}","logprob":-1.0,"bytes":[]}}]}}]}}}}]}}"#,
    );
    // A trailing finish makes the only difference the logprobs accounting: the
    // one-byte text delta alone (charged) never trips the ceiling, so without
    // charging the retained logprobs this stream would complete successfully.
    let events = run_stream(
        &[
            chunk.as_str(),
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ],
        limits,
    );

    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "retained logprobs exceeding max_body_bytes must fail closed"
    );
}

#[test]
fn tool_first_then_text_keeps_output_index_consistent() {
    // A tool call arrives before any assistant text, so it claims output index
    // 0 and the later message claims index 1. The terminal `output` array must
    // present each item at the position its streamed output_index announced.
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"get_weather","arguments":"{}"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Here you go"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        ],
        wide_limits(),
    );

    let mut announced: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    for (name, payload) in &events {
        if name == "response.output_item.added" {
            let id = payload["item"]["id"].as_str().unwrap().to_owned();
            announced.insert(id, payload["output_index"].as_u64().unwrap());
        }
    }
    assert_eq!(announced.get("fc_call_1"), Some(&0), "tool call streamed at index 0");
    assert_eq!(
        announced.get("msg_resp_test_c1"),
        Some(&1),
        "message streamed at index 1"
    );

    let output = events.last().unwrap().1["response"]["output"]
        .as_array()
        .unwrap()
        .clone();
    for (position, item) in output.iter().enumerate() {
        let id = item["id"].as_str().unwrap();
        assert_eq!(
            announced.get(id).copied(),
            Some(position as u64),
            "terminal output item {id} at position {position} contradicts its streamed output_index",
        );
    }
}

#[test]
fn clean_eof_without_done_emits_terminal() {
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n",
        &mut raw,
    );
    finish(&mut conv, &body, &mut raw);
    let events = parse_events(&raw);
    assert_eq!(events.last().unwrap().0, "response.completed");
}

#[test]
fn incomplete_frame_at_eof_fails() {
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"partial\"",
        &mut raw,
    );
    finish(&mut conv, &body, &mut raw);
    let events = parse_events(&raw);
    assert_eq!(events.last().unwrap().0, "response.failed");
}

#[test]
fn malformed_json_emits_failed_without_leaking_bytes() {
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(&mut conv, &body, b"data: {not valid json}\n\n", &mut raw);
    let events = parse_events(&raw);
    assert_eq!(events.last().unwrap().0, "response.failed");
    // The raw provider bytes never appear in the emitted stream.
    assert!(
        !std::str::from_utf8(&raw).unwrap().contains("not valid json"),
        "the malformed provider bytes must never appear in the emitted stream",
    );
}

#[test]
fn parse_failure_after_partial_output_emits_empty_failed_snapshot() {
    // A message item streams (announced but never completed), then a malformed
    // chunk fails the stream mid-flight. The failed snapshot must not manufacture
    // the partially accumulated message as completed output — no output_item.done
    // was ever emitted for it — so its output array is empty and completed_at null.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial answer\"}}]}\n\n",
        &mut raw,
    );
    push(&mut conv, &body, b"data: {not valid json}\n\n", &mut raw);
    let events = parse_events(&raw);

    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.failed", "a mid-stream parse failure must fail closed");
    // The partial message was announced but never completed.
    assert!(
        events
            .iter()
            .any(|(name, p)| name == "response.output_item.added" && p["item"]["type"] == "message"),
        "the partial message item was announced mid-stream: {events:?}",
    );
    assert_eq!(
        payload["response"]["output"],
        json!([]),
        "a failed terminal must not manufacture the partial message as completed output: {payload}",
    );
    assert_eq!(
        payload["response"]["completed_at"],
        Value::Null,
        "a failed response has no completion moment, so completed_at must be null: {payload}",
    );
}

#[test]
fn multiple_choices_emit_failed() {
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{}},{\"index\":1,\"delta\":{}}]}\n\n",
        &mut raw,
    );
    let events = parse_events(&raw);
    assert_eq!(events.last().unwrap().0, "response.failed");
}

#[test]
fn missing_finish_reason_emits_failed() {
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n",
        &mut raw,
    );
    finish(&mut conv, &body, &mut raw);
    let events = parse_events(&raw);
    assert_eq!(events.last().unwrap().0, "response.failed");
}

#[test]
fn name_after_arguments_emits_failed() {
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"foo\",\"arguments\":\"{}\"}}]}}]}\n\n",
        &mut raw,
    );
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"bar\"}}]}}]}\n\n",
        &mut raw,
    );
    let events = parse_events(&raw);
    assert_eq!(events.last().unwrap().0, "response.failed");
}

#[test]
fn late_call_id_fragment_after_arguments_emits_failed() {
    // The item id is frozen as `fc_{call_id}` when arguments begin and the item
    // is announced. A later id fragment would change the terminal id after the
    // stream already announced a different one, so it must fail closed rather
    // than emit inconsistent ids across the added/done/terminal events.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_\",\"function\":{\"name\":\"foo\",\"arguments\":\"{}\"}}]}}]}\n\n",
        &mut raw,
    );
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"123\"}]}}]}\n\n",
        &mut raw,
    );
    finish(&mut conv, &body, &mut raw);
    let events = parse_events(&raw);
    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "an id fragment after the item was announced must fail closed",
    );
}

#[test]
fn tool_call_without_identity_fails_closed() {
    // A tool call that streamed a fragment but never received both an id and a
    // name is incomplete. Dropping it would silently turn an intended tool call
    // into an empty success, so it must fail closed instead.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\"}]}}]}\n\n",
        &mut raw,
    );
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
        &mut raw,
    );
    finish(&mut conv, &body, &mut raw);
    let events = parse_events(&raw);
    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "a tool call missing id or name must fail closed, not be silently dropped",
    );
}

#[test]
fn invalid_terminal_resource_fails_closed() {
    for (finish_reason, label) in [
        ("stop", "empty completed response"),
        ("tool_calls", "missing tool call"),
    ] {
        let chunk = format!(
            r#"{{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{{"index":0,"delta":{{}},"finish_reason":"{finish_reason}"}}]}}"#,
        );
        let events = run_stream(&[&chunk], wide_limits());

        assert!(
            !events
                .iter()
                .any(|(event_type, _)| matches!(event_type.as_str(), "response.completed" | "response.incomplete")),
            "{label} must not emit a successful terminal: {events:?}",
        );
        let (event_type, payload) = events.last().expect("a malformed terminal must emit response.failed");
        assert_eq!(event_type, "response.failed", "{label} must fail closed");
        assert_eq!(
            payload["response"]["status"], "failed",
            "{label} must carry a failed resource"
        );
        assert!(
            payload["response"]["output"].as_array().is_some_and(Vec::is_empty),
            "{label} must not manufacture output: {payload}",
        );
    }
}

#[test]
fn tool_call_fragment_without_index_fails_closed() {
    // The Chat Completions streaming format correlates tool-call fragments by
    // their `index`. Two distinct calls that both omit `index` would otherwise
    // default to index 0 and be silently merged into one corrupted call, so a
    // fragment missing `index` must fail closed instead.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"id\":\"call_a\",\"function\":{\"name\":\"first\"}}]}}]}\n\n",
        &mut raw,
    );
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"id\":\"call_b\",\"function\":{\"name\":\"second\"}}]}}]}\n\n",
        &mut raw,
    );
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
        &mut raw,
    );
    finish(&mut conv, &body, &mut raw);
    let events = parse_events(&raw);
    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "a tool-call fragment without an index must fail closed, not merge distinct calls",
    );
}

#[test]
fn legacy_function_call_delta_fails_closed() {
    // The deprecated Chat Completions `delta.function_call` carries a real tool
    // call that this converter does not translate. Silently ignoring it would
    // complete the stream with empty output and drop the call, so a delta that
    // carries `function_call` must fail closed instead.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"function_call\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}}]}\n\n",
        &mut raw,
    );
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"function_call\"}]}\n\n",
        &mut raw,
    );
    finish(&mut conv, &body, &mut raw);
    let events = parse_events(&raw);
    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "a legacy function_call delta must fail closed, not complete with empty output",
    );
}

#[test]
fn finish_only_function_call_fails_closed() {
    // A `function_call` finish reason signals legacy function calling even when no
    // `delta.function_call` payload was streamed. Accepting it completes the
    // stream with empty output and drops the call, so it must fail closed.
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"function_call"}]}"#,
        ],
        wide_limits(),
    );
    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "a finish-only function_call stream must fail closed, not complete with empty output",
    );
}

#[test]
fn fragmented_first_frame_waits_for_provider_metadata() {
    // Opening snapshots borrow provider metadata, so a fragmented first frame
    // must not emit lifecycle events until that frame is complete and parsed.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    // No terminating blank line yet, so no frame parses and no event is emitted.
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"service_tier\":\"scale\",\"choices\":[{\"index\":0,",
        &mut raw,
    );
    assert!(
        raw.is_empty(),
        "lifecycle must wait for the first complete provider frame"
    );
    push(&mut conv, &body, b"\"delta\":{\"role\":\"assistant\"}}]}\n\n", &mut raw);
    assert_eq!(
        types(&parse_events(&raw)),
        vec!["response.created", "response.in_progress"],
        "lifecycle must be emitted after the first complete provider frame",
    );
}

#[test]
fn late_provider_service_tier_updates_opening_snapshot() {
    let body = json!({
        "model": "gpt-4.1-mini",
        "input": "hi",
        "service_tier": "auto",
        "stream": true,
    });
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
        &mut raw,
    );
    assert!(
        raw.is_empty(),
        "a metadata-only chunk without service_tier must not lock in the request fallback"
    );
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"service_tier\":\"scale\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n",
        &mut raw,
    );
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"service_tier\":\"scale\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        &mut raw,
    );
    push(&mut conv, &body, b"data: [DONE]\n\n", &mut raw);
    finish(&mut conv, &body, &mut raw);

    let events = parse_events(&raw);
    let snapshots = events
        .iter()
        .filter(|(name, _)| name == "response.created" || name == "response.in_progress")
        .map(|(_, payload)| payload["response"]["service_tier"].clone())
        .collect::<Vec<_>>();
    assert_eq!(snapshots, vec![json!("scale"), json!("scale")]);
    assert_eq!(events.last().unwrap().1["response"]["service_tier"], "scale");
    assert_eq!(
        types(&events)[..3],
        ["response.created", "response.in_progress", "response.output_item.added"],
        "lifecycle must remain before output events"
    );
}

#[test]
fn trailing_frame_after_terminal_in_later_callback_fails() {
    // A provider frame delivered in a callback after the completed terminal is a
    // protocol violation. Silently dropping it could mask a misbehaving upstream
    // or response splitting, so the converter must fail the transport instead.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        &provider_stream(&[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}"#,
        ]),
        &mut raw,
    );
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    let result = conv.push(
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"more\"}}]}\n\n",
        &inputs,
    );
    assert!(
        result.is_err(),
        "a provider frame after the completed terminal must fail the stream"
    );
}

#[test]
fn trailing_frame_after_terminal_in_same_callback_fails() {
    // A trailing content frame packed into the same callback as `[DONE]` must not
    // be silently dropped after the terminal is emitted; it must fail the stream.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    let mut chunk = provider_stream(&[
        r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}"#,
    ]);
    chunk.extend_from_slice(
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"more\"}}]}\n\n",
    );
    let result = conv.push(&chunk, &inputs);
    assert!(
        result.is_err(),
        "a trailing frame after [DONE] in the same callback must fail the stream"
    );
}

#[test]
fn empty_callback_after_terminal_is_tolerated() {
    // A benign empty trailing callback (e.g. a connection drain read) carries no
    // provider frame, so it must be tolerated rather than failing the stream.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        &provider_stream(&[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}"#,
        ]),
        &mut raw,
    );
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    let result = conv
        .push(b"", &inputs)
        .expect("an empty trailing callback must be tolerated");
    assert!(result.is_none(), "an empty trailing callback must emit nothing");
}

#[test]
fn delta_padding_counts_toward_the_emitted_frame_limit() {
    let event = || events::function_call_arguments_delta("call_1", 0, "{}");
    let mut emit = converter(wide_limits()).emit;
    let mut unpadded = Vec::new();
    events::encode(event(), 0, false, &mut unpadded).unwrap();
    let limits = StreamLimits {
        max_emitted_sse_frame_bytes: unpadded.len(),
        ..wide_limits()
    };
    let mut out = Vec::new();
    assert!(matches!(
        emit_event(&mut emit, &limits, true, event(), &mut out),
        Err(ConvertError::FrameSizeLimit)
    ));
    assert!(out.is_empty());
    assert_eq!(emit.sequence_number, 0);
    emit.include_obfuscation = false;
    emit_event(&mut emit, &limits, true, event(), &mut out).unwrap();
    assert_eq!(out, unpadded);
}

#[test]
fn frame_limit_emits_failed() {
    // Frames with an empty `choices` array decode cleanly but emit no events and
    // charge no semantic bytes, so they slip past the event and byte ceilings.
    // Only a decoded-frame cap bounds an upstream that streams unbounded no-op
    // frames; exceeding it must fail closed.
    let limits = StreamLimits {
        max_stream_frames: 3,
        ..wide_limits()
    };
    let body = request_body();
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    let mut stream = String::new();
    for _ in 0..6 {
        stream.push_str("data: ");
        stream.push_str(r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[]}"#);
        stream.push_str("\n\n");
    }
    push(&mut conv, &body, stream.as_bytes(), &mut raw);
    let events = parse_events(&raw);
    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "an unbounded run of no-op frames must trip the frame limit and fail closed",
    );
    assert!(
        events.last().unwrap().1["response"]["error"]["message"]
            .as_str()
            .unwrap()
            .contains("ask your platform administrator to increase the streaming frame limit")
    );
}

#[test]
fn event_limit_emits_failed() {
    let limits = StreamLimits {
        max_stream_events: 1,
        ..wide_limits()
    };
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ],
        limits,
    );
    assert_eq!(events.last().unwrap().0, "response.failed");
}

#[test]
fn empty_stream_with_tiny_event_budget_still_emits_failed() {
    let body = request_body();
    for max_stream_events in [1, 2] {
        let limits = StreamLimits {
            max_stream_events,
            ..wide_limits()
        };
        let mut conv = converter(limits);
        let inputs = SnapshotInputs {
            request_body: &body,
            tools: tools_of(&body),
            original_tool_choice: None,
            citation_files: None,
            citation_staging_limit: None,
            now: NOW,
        };
        let raw = conv
            .finish(&inputs)
            .expect("empty stream failure should remain serializable")
            .expect("empty stream must emit a failure terminal even under a tiny event budget");
        let events = parse_events(&raw);
        assert_eq!(
            types(&events),
            vec!["response.failed"],
            "the reserved terminal must survive when the lifecycle pair cannot fit at budget {max_stream_events}",
        );
        assert_eq!(events[0].1["sequence_number"], 0);
    }
}

#[test]
fn tool_call_limit_emits_failed() {
    let limits = StreamLimits {
        max_tool_calls: 1,
        ..wide_limits()
    };
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"x"}}]}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"b","function":{"name":"y"}}]}}]}"#,
        ],
        limits,
    );
    assert_eq!(events.last().unwrap().0, "response.failed");
}

#[test]
fn tool_argument_limit_emits_failed() {
    let limits = StreamLimits {
        max_tool_call_argument_bytes: 4,
        ..wide_limits()
    };
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"x","arguments":"{\"big\":\"value\"}"}}]}}]}"#,
        ],
        limits,
    );
    assert_eq!(events.last().unwrap().0, "response.failed");
}

#[test]
fn body_byte_limit_emits_failed() {
    const MIN_BODY_BYTES: usize = 1024;
    let chunk = serde_json::to_string(&json!({
        "id": "c1",
        "object": "chat.completion.chunk",
        "model": "gpt-4.1-mini",
        "choices": [{
            "index": 0,
            "delta": {"content": "x".repeat(MIN_BODY_BYTES + 1)}
        }]
    }))
    .expect("test chunk should serialize");
    let limits = StreamLimits {
        max_body_bytes: MIN_BODY_BYTES,
        ..wide_limits()
    };
    let events = run_stream(&[&chunk], limits);
    assert_eq!(events.last().unwrap().0, "response.failed");
    let resource = &events.last().unwrap().1["response"];
    assert!(
        serde_json::to_vec(resource).unwrap().len() <= MIN_BODY_BYTES,
        "the minimal failed resource must fit the minimum configured body ceiling",
    );
}

#[test]
fn inconsistent_metadata_emits_failed() {
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n",
        &mut raw,
    );
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c2\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"b\"}}]}\n\n",
        &mut raw,
    );
    let events = parse_events(&raw);
    assert_eq!(events.last().unwrap().0, "response.failed");
}

#[test]
fn timeout_emits_failed() {
    let limits = StreamLimits {
        stream_timeout_secs: 10,
        ..wide_limits()
    };
    let body = request_body();
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    // First push establishes the start time.
    let first = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: 100,
    };
    if let Some(bytes) = conv
        .push(
            b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n",
            &first,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    // A later push beyond the timeout window fails.
    let late = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: 200,
    };
    if let Some(bytes) = conv
        .push(
            b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"b\"}}]}\n\n",
            &late,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    let events = parse_events(&raw);
    assert_eq!(events.last().unwrap().0, "response.failed");
}

#[test]
fn unknown_finish_reason_emits_failed() {
    // The finite translation only recognizes the documented finish reasons. A
    // reason the converter does not understand must fail closed rather than be
    // silently mapped to a completed terminal.
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"banana"}]}"#,
        ],
        wide_limits(),
    );
    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "an unrecognized finish reason must fail closed",
    );
}

#[test]
fn oversized_terminal_resource_fails_closed() {
    // Each text delta is tiny and passes the incremental byte charge, but the
    // fully serialized terminal resource (envelope plus request echo) exceeds
    // the small body ceiling. The finite path enforces this same limit on the
    // serialized response, so the streaming terminal must too.
    let limits = StreamLimits {
        max_body_bytes: 150,
        ..wide_limits()
    };
    let events = run_stream(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ],
        limits,
    );
    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "a serialized terminal exceeding max_body_bytes must fail closed",
    );
}

#[test]
fn oversized_terminal_failed_snapshot_is_bounded() {
    // The accumulated text passes the incremental charge but makes the serialized
    // terminal exceed the ceiling, so `emit_terminal` trips `ByteLimit` and the
    // failure path runs. The emitted `response.failed` must NOT re-serialize the
    // oversized accumulated snapshot: it has to stay within `max_body_bytes` by
    // dropping the unbounded output rather than merely swapping the event type.
    let max_body_bytes = 2048;
    let limits = StreamLimits {
        max_body_bytes,
        ..wide_limits()
    };
    let big_text = "a".repeat(2000);
    let content_chunk = format!(
        r#"{{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{{"index":0,"delta":{{"content":"{big_text}"}}}}]}}"#,
    );
    let events = run_stream(
        &[
            content_chunk.as_str(),
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ],
        limits,
    );

    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.failed", "an oversized terminal must fail closed");
    let serialized = serde_json::to_vec(&payload["response"]).unwrap();
    assert!(
        serialized.len() <= max_body_bytes,
        "the response.failed terminal must respect max_body_bytes (was {} bytes)",
        serialized.len(),
    );
    let output = payload["response"]["output"].as_array();
    assert!(
        output.is_none_or(Vec::is_empty),
        "the failed terminal must not embed the oversized accumulated output",
    );
}

#[test]
fn failed_terminal_does_not_echo_unbounded_request_fields() {
    // The failure fallback must be constant-bounded: a large request-controlled
    // field (here `metadata`) must not be copied into the `response.failed`
    // terminal, or the terminal would exceed `max_body_bytes` and leak the very
    // request data the ceiling exists to bound.
    let max_body_bytes = 1000;
    let limits = StreamLimits {
        max_body_bytes,
        ..wide_limits()
    };
    let big_metadata = "m".repeat(4000);
    let body = json!({
        "model": "gpt-4.1-mini",
        "input": "hi",
        "stream": true,
        "metadata": {"note": big_metadata},
    });
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    // Tiny output passes the incremental charge, but echoing the large request
    // metadata into the terminal resource trips the byte limit.
    if let Some(bytes) = conv
        .push(
            &provider_stream(&[
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            ]),
            &inputs,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    if let Some(bytes) = conv.finish(&inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }

    let events = parse_events(&raw);
    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.failed", "an oversized terminal must fail closed");
    let serialized = serde_json::to_vec(&payload["response"]).unwrap();
    assert!(
        serialized.len() <= max_body_bytes,
        "the failed terminal must not echo unbounded request fields (was {} bytes)",
        serialized.len(),
    );
    assert!(
        !std::str::from_utf8(&serialized).unwrap().contains(&big_metadata),
        "the failed terminal leaked the large request metadata",
    );
}

#[test]
fn bad_first_frame_still_emits_failed_after_oversized_lifecycle() {
    // A malformed first frame reaches failure handling before the deferred
    // lifecycle has been emitted. The request-controlled lifecycle snapshot can
    // exceed the body ceiling, but that rollback must still leave room for the
    // bounded `response.failed` terminal rather than silently dropping it.
    let limits = StreamLimits {
        max_body_bytes: 1000,
        ..wide_limits()
    };
    let body = json!({
        "model": "gpt-4.1-mini",
        "input": "hi",
        "stream": true,
        "metadata": {"note": "m".repeat(4000)},
    });
    let events = run_stream_with_body(&[r#"{"malformed""#], &body, limits);

    assert_eq!(
        types(&events),
        ["response.failed"],
        "an early malformed frame must still terminate with a bounded failure event",
    );
}

#[test]
fn failed_terminal_fallback_is_schema_complete() {
    // The constant-bounded failure fallback must still be a valid Response
    // object: it has to carry every schema-required field, not just id/status/
    // error/output. A large request-controlled `metadata` forces the fallback.
    let max_body_bytes = 1000;
    let limits = StreamLimits {
        max_body_bytes,
        ..wide_limits()
    };
    let body = json!({
        "model": "gpt-4.1-mini",
        "input": "hi",
        "stream": true,
        "metadata": {"note": "m".repeat(4000)},
    });
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    if let Some(bytes) = conv
        .push(
            &provider_stream(&[
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            ]),
            &inputs,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    if let Some(bytes) = conv.finish(&inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }

    let events = parse_events(&raw);
    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.failed");
    let resource = &payload["response"];
    assert_eq!(resource["status"], "failed");
    // Every field the Responses `Response` schema marks required must be present.
    for field in [
        "id",
        "object",
        "created_at",
        "error",
        "incomplete_details",
        "instructions",
        "model",
        "tools",
        "output",
        "parallel_tool_calls",
        "metadata",
        "tool_choice",
        "temperature",
        "top_p",
    ] {
        assert!(
            resource.get(field).is_some(),
            "the failed fallback must include required field `{field}`: {resource}",
        );
    }
}

#[test]
fn failed_terminal_fallback_is_bounded_by_request_fields() {
    // The constant-bounded fallback exists to cap the failed terminal's size when
    // the full snapshot echoes unbounded request-controlled fields. It must not
    // itself echo any of them: a huge `model` and `previous_response_id` force the
    // fallback, and the emitted terminal must stay within the response ceiling
    // rather than re-serializing those request values.
    let max_body_bytes = 1000;
    let limits = StreamLimits {
        max_body_bytes,
        ..wide_limits()
    };
    let body = json!({
        "model": "m".repeat(8000),
        "input": "hi",
        "stream": true,
        "previous_response_id": "r".repeat(8000),
    });
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    if let Some(bytes) = conv
        .push(
            &provider_stream(&[
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            ]),
            &inputs,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    if let Some(bytes) = conv.finish(&inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }

    let events = parse_events(&raw);
    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.failed");
    let resource = &payload["response"];
    let serialized = serde_json::to_vec(resource).expect("resource should serialize");
    assert!(
        serialized.len() <= max_body_bytes,
        "the failed fallback must stay within the response ceiling; got {} bytes",
        serialized.len(),
    );
    // The unbounded request-controlled values must not be echoed at all.
    assert_ne!(resource["model"].as_str(), Some("m".repeat(8000).as_str()));
    assert!(
        resource["previous_response_id"].is_null(),
        "previous_response_id must be neutralized: {resource}",
    );
}

#[test]
fn bounded_failure_has_null_completed_at() {
    // A failed response never completed, so the bounded fallback must carry a null
    // completed_at, matching the schema where only a completed response is stamped
    // with a completion time.
    let max_body_bytes = 1000;
    let limits = StreamLimits {
        max_body_bytes,
        ..wide_limits()
    };
    let body = json!({
        "model": "m".repeat(8000),
        "input": "hi",
        "stream": true,
    });
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    if let Some(bytes) = conv
        .push(
            &provider_stream(&[
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            ]),
            &inputs,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    if let Some(bytes) = conv.finish(&inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }

    let events = parse_events(&raw);
    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.failed");
    let resource = &payload["response"];
    assert_eq!(resource["created_at"], CREATED_AT);
    assert_eq!(
        resource["completed_at"],
        Value::Null,
        "a failed response has no completion moment, so completed_at must be null: {resource}",
    );
}

#[test]
fn finish_after_timeout_emits_failed() {
    // A provider-done stream whose terminal is only emitted at EOF must still
    // honor the wall-clock limit: an EOF callback arriving past the timeout has
    // to fail closed rather than bypass the check on the empty-finish path.
    let limits = StreamLimits {
        stream_timeout_secs: 2,
        ..wide_limits()
    };
    let body = request_body();
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    // Establish the start time and reach provider-done without emitting a
    // terminal (no `[DONE]`), so the terminal is deferred to `finish`.
    let started = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: 100,
    };
    if let Some(bytes) = conv
        .push(
            b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n",
            &started,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    // The EOF callback arrives well past the timeout window.
    let elapsed = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: 200,
    };
    if let Some(bytes) = conv.finish(&elapsed).unwrap() {
        raw.extend_from_slice(&bytes);
    }
    let events = parse_events(&raw);
    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "an EOF past the timeout must fail closed",
    );
    // The message item completed (finish_reason arrived) before the timeout, but
    // its `response.output_item.done` must not be on the wire: closeout is
    // deferred to the terminal, so a post-finish timeout fails closed with a
    // coherent empty snapshot rather than a `response.failed` contradicting an
    // already-completed item.
    assert!(
        !types(&events).iter().any(|name| name.ends_with(".done")),
        "no `*.done` event may precede a post-finish failure: {:?}",
        types(&events),
    );
    let failed = &events.last().unwrap().1;
    assert!(
        failed["response"]["output"].as_array().is_none_or(Vec::is_empty),
        "a failed terminal must report empty output: {failed}",
    );
}

#[test]
fn changed_service_tier_emits_failed() {
    // `service_tier` is part of the consistency invariant: like a changed id or
    // model, a conflicting value across chunks means the upstream stream is not
    // describing a single completion and must fail closed.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"service_tier\":\"default\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n",
        &mut raw,
    );
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"service_tier\":\"scale\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        &mut raw,
    );
    let events = parse_events(&raw);
    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "a changed service_tier must fail closed like a changed id or model",
    );
}

#[test]
fn opening_snapshot_uses_provider_service_tier() {
    let body = json!({
        "model": "gpt-4.1-mini",
        "input": "hi",
        "service_tier": "auto",
        "stream": true,
    });
    let events = run_stream_with_body(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","service_tier":"scale","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","service_tier":"scale","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ],
        &body,
        wide_limits(),
    );

    let snapshots = events
        .iter()
        .filter(|(name, _)| name == "response.created" || name == "response.in_progress")
        .map(|(_, payload)| payload["response"]["service_tier"].clone())
        .collect::<Vec<_>>();
    assert_eq!(snapshots, vec![json!("scale"), json!("scale")]);
    assert_eq!(events.last().unwrap().1["response"]["service_tier"], "scale");
}

#[test]
fn closeout_budget_is_atomic_across_items() {
    // A message and a tool call are both open when the finish reason arrives, so
    // the closeout emits several `*.done` events plus the terminal. Without a
    // preflight, the message's `output_item.done` could reach the client and then
    // the tool close could trip the event cap, leaving a completed item behind a
    // failed terminal that reports empty output. `close_open_items` preflights the
    // whole closeout against the budget, so a budget too small to hold it fails
    // *before* emitting any closeout event.
    let chunks = [
        r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
        r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}}]}"#,
        r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
    ];

    // Seven streaming events precede closeout: created, in_progress, the message's
    // item.added/content_part.added/output_text.delta, and the tool call's
    // item.added/arguments.delta. Closeout needs five more `*.done` events, and
    // the uncapped terminal reserves one slot, so twelve is one short of the
    // thirteen a full closeout-plus-terminal requires.
    let too_small = StreamLimits {
        max_stream_events: 12,
        ..wide_limits()
    };
    let events = run_stream(&chunks, too_small);
    assert_eq!(
        events.last().unwrap().0,
        "response.failed",
        "a budget too small for the full closeout must fail closed",
    );
    assert!(
        !types(&events).iter().any(|name| name.ends_with(".done")),
        "no closeout `*.done` event may be emitted when the closeout cannot complete atomically: {:?}",
        types(&events),
    );

    // One more slot lets the entire closeout and the terminal fit.
    let exact = StreamLimits {
        max_stream_events: 13,
        ..wide_limits()
    };
    let events = run_stream(&chunks, exact);
    assert_eq!(
        events.last().unwrap().0,
        "response.completed",
        "a budget that holds the whole closeout plus terminal must complete",
    );
    let completed_items = types(&events)
        .iter()
        .filter(|name| **name == "response.output_item.done")
        .count();
    assert_eq!(
        completed_items,
        2,
        "both the message and tool-call items must be completed: {:?}",
        types(&events),
    );
}

#[test]
fn first_chunk_missing_metadata_fails_closed() {
    // The Chat Completions schema requires `id`, `model`, and `object` on every
    // `chat.completion.chunk`. A first chunk missing any of them signals a
    // malformed or non-Chat stream; translating it would produce a successful
    // Responses stream with a null model, so the converter fails closed with an
    // empty-output terminal instead.
    for (label, chunk) in [
        (
            "missing id",
            r#"{"object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
        ),
        (
            "missing model",
            r#"{"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
        ),
        (
            "missing object",
            r#"{"id":"c1","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
        ),
    ] {
        let events = run_stream(&[chunk], wide_limits());
        let (name, payload) = events.last().unwrap();
        assert_eq!(name, "response.failed", "a first chunk {label} must fail closed");
        let output = payload["response"]["output"].as_array();
        assert!(
            output.is_none_or(Vec::is_empty),
            "the failed terminal for a first chunk {label} must carry empty output: {payload}",
        );
    }
}

#[test]
fn large_lifecycle_frame_needs_accumulator_headroom() {
    use crate::openai::sse::{SseFrameParser, SseParseError, SseParserConfig};

    // A lifecycle event echoes request-controlled fields (here `instructions`), so
    // the single `response.created` frame the converter emits can dwarf the
    // downstream accumulator's *default* reassembly buffer. At the converter's own
    // *default* per-frame ceiling this frame fails closed and never reaches the
    // client; this test raises `max_emitted_sse_frame_bytes` to permit it, matching
    // the example config's wide ceiling. The client then receives that frame, but
    // `openai_stream_events` would reject it and silently skip persistence unless
    // its `max_buffer_bytes` is raised in lockstep — exactly what the example does.
    let big_instructions = "a".repeat(12 * 1024 * 1024);
    let body = json!({
        "model": "gpt-4.1-mini",
        "instructions": big_instructions,
        "input": "hi",
        "stream": true,
    });
    let limits = StreamLimits {
        max_body_bytes: 64 * 1024 * 1024,
        max_emitted_sse_frame_bytes: 64 * 1024 * 1024,
        ..wide_limits()
    };
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    if let Some(bytes) = conv
        .push(
            &provider_stream(&[
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            ]),
            &inputs,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    if let Some(bytes) = conv.finish(&inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }

    // Isolate the largest emitted SSE frame, restoring its blank-line terminator.
    // The lifecycle data line is a single JSON object, so it never contains an
    // internal blank line to split on.
    let text = std::str::from_utf8(&raw).unwrap();
    let created_frame = text
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.created"))
        .map(|frame| format!("{frame}\n\n"))
        .expect("stream should contain a response.created frame");

    let default_buffer = SseParserConfig::default().max_buffer_bytes;
    assert!(
        created_frame.len() > default_buffer,
        "the lifecycle frame ({} bytes) should exceed the accumulator's default buffer ({} bytes)",
        created_frame.len(),
        default_buffer,
    );

    // At the default buffer the accumulator rejects the frame — the persistence
    // gap the finding describes.
    let mut tight = SseFrameParser::new(default_buffer);
    assert!(
        matches!(
            tight.parse_chunk(created_frame.as_bytes()),
            Err(SseParseError::BufferOverflow { .. })
        ),
        "the default accumulator buffer must reject a frame larger than itself",
    );

    // With headroom matching the example's max_buffer_bytes the frame parses.
    let mut roomy = SseFrameParser::new(64 * 1024 * 1024);
    let frames = roomy
        .parse_chunk(created_frame.as_bytes())
        .expect("a buffer sized above the frame must accept it");
    assert_eq!(
        frames.len(),
        1,
        "the headroom buffer must reassemble exactly the one lifecycle frame",
    );
}

#[test]
fn lifecycle_resource_over_body_limit_fails_before_lifecycle_emission() {
    let marker = "request-controlled-metadata".repeat(100);
    let body = json!({
        "model": "gpt-4.1-mini",
        "input": "hi",
        "metadata": {"marker": marker},
        "stream": true,
    });
    let limits = StreamLimits {
        max_body_bytes: 1000,
        max_emitted_sse_frame_bytes: 16 * 1024,
        ..wide_limits()
    };

    let events = run_stream_with_body(
        &[
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
        ],
        &body,
        limits,
    );

    assert_eq!(
        events.len(),
        1,
        "an oversized lifecycle must emit only the failure terminal"
    );
    assert_eq!(events[0].0, "response.failed");
    assert_eq!(events[0].1["sequence_number"], 0);
    assert!(
        !events[0].1.to_string().contains("request-controlled-metadata"),
        "the bounded failure must not echo request-controlled lifecycle fields",
    );
}

#[test]
fn lifecycle_frame_overflow_rolls_back_the_pair() {
    let body = json!({
        "model": "gpt-4.1-mini",
        "input": "hi",
        "instructions": "x".repeat(4096),
        "stream": true,
    });
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    let first_frame = b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"service_tier\":\"scale\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n";
    let mut probe = converter(wide_limits());
    let probe_raw = probe
        .push(first_frame, &inputs)
        .unwrap()
        .expect("the first complete frame must emit the lifecycle pair");
    let frame_lengths: Vec<usize> = std::str::from_utf8(&probe_raw)
        .unwrap()
        .split("\n\n")
        .filter(|frame| !frame.is_empty())
        .map(|frame| frame.len() + 2)
        .collect();
    assert_eq!(
        frame_lengths.len(),
        2,
        "the probe must contain exactly the lifecycle pair"
    );
    assert!(
        frame_lengths[1] > frame_lengths[0],
        "response.in_progress framing must be larger than response.created for this boundary test",
    );

    let limits = StreamLimits {
        max_emitted_sse_frame_bytes: frame_lengths[0],
        ..wide_limits()
    };
    let mut conv = converter(limits);
    let raw = conv
        .push(first_frame, &inputs)
        .unwrap()
        .expect("the oversized lifecycle must be replaced by response.failed");
    let events = parse_events(&raw);

    assert_eq!(types(&events), ["response.failed"]);
    assert_eq!(events[0].1["sequence_number"], 0);
}

#[test]
fn data_after_finish_before_terminal_fails_with_empty_snapshot() {
    // The finish reason arrives (opening and completing nothing on the wire),
    // then the provider sends another content chunk before `[DONE]`. That is data
    // after finish and must fail closed. Because closeout is deferred to the
    // terminal, the message item the first chunk opened was never committed, so
    // the failure carries a coherent empty snapshot with no `*.done` preceding it.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n",
        &mut raw,
    );
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"more\"}}]}\n\n",
        &mut raw,
    );
    let events = parse_events(&raw);
    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.failed", "data after the finish reason must fail closed");
    assert!(
        !types(&events).iter().any(|event| event.ends_with(".done")),
        "no `*.done` event may precede a post-finish failure: {:?}",
        types(&events),
    );
    assert!(
        payload["response"]["output"].as_array().is_none_or(Vec::is_empty),
        "the failed terminal must report empty output: {payload}",
    );
    assert_eq!(
        payload["response"]["completed_at"],
        Value::Null,
        "a failed response has no completion moment: {payload}",
    );
}

#[test]
fn malformed_chunk_after_finish_fails_with_empty_snapshot() {
    // The finish reason arrives, then a malformed (non-JSON) chunk follows before
    // `[DONE]`. The converter fails closed with an empty snapshot, and the raw
    // provider bytes of the malformed chunk never leak into the emitted stream.
    let body = request_body();
    let mut conv = converter(wide_limits());
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n",
        &mut raw,
    );
    push(
        &mut conv,
        &body,
        b"data: {\"leaked_marker\": not-valid-json}\n\n",
        &mut raw,
    );
    assert!(
        !raw.windows(b"leaked_marker".len())
            .any(|window| window == b"leaked_marker"),
        "raw provider bytes of a malformed chunk must never leak into the emitted stream",
    );
    let events = parse_events(&raw);
    let (name, payload) = events.last().unwrap();
    assert_eq!(
        name, "response.failed",
        "a malformed chunk after finish must fail closed"
    );
    assert!(
        !types(&events).iter().any(|event| event.ends_with(".done")),
        "no `*.done` event may precede a post-finish failure: {:?}",
        types(&events),
    );
    assert!(
        payload["response"]["output"].as_array().is_none_or(Vec::is_empty),
        "the failed terminal must report empty output: {payload}",
    );
}

#[test]
fn terminal_over_byte_limit_fails_without_committed_items() {
    // The terminal resource echoes request-controlled `instructions`, so a large
    // request can push the terminal past `max_body_bytes` even though the streamed
    // content is tiny. The byte-limit check runs *before* closeout, so the trip
    // fails closed with no `response.output_item.done` already on the wire — this
    // guards the ordering: were closeout emitted first, a completed item would
    // precede the `response.failed`.
    let big_instructions = "a".repeat(2 * 1024 * 1024);
    let body = json!({
        "model": "gpt-4.1-mini",
        "instructions": big_instructions,
        "input": "hi",
        "stream": true,
    });
    // The 1 MiB ceiling holds the tiny streamed content ("hi") but not the ~2 MiB
    // terminal resource that re-echoes the instructions.
    let limits = StreamLimits {
        max_body_bytes: 1024 * 1024,
        ..wide_limits()
    };
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    if let Some(bytes) = conv
        .push(
            &provider_stream(&[
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            ]),
            &inputs,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    if let Some(bytes) = conv.finish(&inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }
    let events = parse_events(&raw);
    let (name, payload) = events.last().unwrap();
    assert_eq!(
        name, "response.failed",
        "a terminal exceeding max_body_bytes must fail closed",
    );
    assert!(
        !types(&events).iter().any(|event| event.ends_with(".done")),
        "a byte-limit trip at the terminal must emit no `*.done` before the failure: {:?}",
        types(&events),
    );
    assert!(
        payload["response"]["output"].as_array().is_none_or(Vec::is_empty),
        "the failed terminal must report empty output: {payload}",
    );
}

#[test]
fn oversized_lifecycle_frame_fails_closed_with_minimal_snapshot() {
    // The in-progress lifecycle snapshot echoes request-controlled `instructions`,
    // so a 12 MiB request makes the `response.created` frame exceed the default
    // 8 MiB per-frame ceiling. Nothing partial is emitted; the converter fails
    // closed. The `response.failed` snapshot would *also* re-echo the 12 MiB
    // instructions (its own frame exceeding the ceiling), so the converter falls
    // back to the constant-bounded minimal resource that echoes no request data.
    let big_instructions = "a".repeat(12 * 1024 * 1024);
    let body = json!({
        "model": "gpt-4.1-mini",
        "instructions": big_instructions,
        "input": "hi",
        "stream": true,
    });
    // Default 8 MiB per-frame ceiling; a generous body ceiling (from wide_limits)
    // so the *frame-size* path (not the byte-size fallback) minimizes the failure.
    let limits = StreamLimits {
        max_emitted_sse_frame_bytes: 8 * 1024 * 1024,
        ..wide_limits()
    };
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    if let Some(bytes) = conv
        .push(
            &provider_stream(&[
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            ]),
            &inputs,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    if let Some(bytes) = conv.finish(&inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }

    let events = parse_events(&raw);
    // The oversized lifecycle frames are rolled back: neither reaches the client.
    assert!(
        !types(&events)
            .iter()
            .any(|event| *event == "response.created" || *event == "response.in_progress"),
        "an oversized lifecycle frame must not reach the client: {:?}",
        types(&events),
    );
    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.failed", "an oversized lifecycle must fail closed");
    assert!(
        !types(&events).iter().any(|event| event.ends_with(".done")),
        "no `*.done` event may precede the failure: {:?}",
        types(&events),
    );
    // The minimal fallback neutralizes every request-controlled field, so the
    // 12 MiB instructions are never re-echoed in the failure snapshot.
    assert_eq!(
        payload["response"]["instructions"],
        Value::Null,
        "the minimal failed snapshot must not echo the request instructions",
    );
    assert_eq!(
        payload["response"]["model"], "",
        "the minimal failed snapshot must neutralize the model",
    );
    assert!(
        payload["response"]["output"].as_array().is_none_or(Vec::is_empty),
        "the failed terminal must report empty output",
    );
    assert_eq!(
        payload["response"]["error"]["code"], "server_error",
        "the failed snapshot must carry a schema-complete error object",
    );
    // Both the rolled-back lifecycle frame and the rolled-back full-size failure
    // frame consumed no sequence number, so the surviving minimal terminal is the
    // stream's first and only event: sequence_number 0. This locks in the
    // rollback contract that a per-frame size trip never advances the counter.
    assert_eq!(
        payload["sequence_number"], 0,
        "the surviving minimal response.failed must carry sequence_number 0",
    );
}

#[test]
fn minimal_failed_frame_persists_under_default_accumulator() {
    use crate::openai::sse::{SseFrameParser, SseParseError, SseParserConfig};

    // The failure frame the converter emits when a lifecycle frame overflows must
    // itself fit the downstream accumulator's *default* reassembly buffer, so the
    // stream the client received is also persisted rather than dropped. Reproduce
    // the oversized-lifecycle failure at the default per-frame ceiling, then feed
    // the emitted bytes through a frame parser sized at the accumulator default.
    let big_instructions = "a".repeat(12 * 1024 * 1024);
    let body = json!({
        "model": "gpt-4.1-mini",
        "instructions": big_instructions,
        "input": "hi",
        "stream": true,
    });
    let limits = StreamLimits {
        max_emitted_sse_frame_bytes: 8 * 1024 * 1024,
        ..wide_limits()
    };
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    if let Some(bytes) = conv
        .push(
            &provider_stream(&[
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            ]),
            &inputs,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    if let Some(bytes) = conv.finish(&inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }

    let default_buffer = SseParserConfig::default().max_buffer_bytes;
    assert!(
        raw.len() < default_buffer,
        "the whole emitted failure stream ({} bytes) must fit the accumulator default buffer ({} bytes)",
        raw.len(),
        default_buffer,
    );

    // The default accumulator buffer reassembles the failure frame without
    // overflowing — the persistence guarantee the per-frame ceiling exists for.
    let mut parser = SseFrameParser::new(default_buffer);
    let frames = match parser.parse_chunk(&raw) {
        Ok(frames) => frames,
        Err(SseParseError::BufferOverflow { .. }) => {
            panic!("the minimal failure frame must not overflow the accumulator default buffer")
        },
        Err(other) => panic!("unexpected parse error: {other:?}"),
    };
    assert!(
        frames.iter().any(|frame| {
            std::str::from_utf8(frame.data.as_slice())
                .ok()
                .and_then(|data| serde_json::from_str::<Value>(data).ok())
                .is_some_and(|value| value["type"] == "response.failed")
        }),
        "the accumulator must reassemble the response.failed frame",
    );

    // The surviving terminal is the stream's only event, so it must carry
    // sequence_number 0 — every rolled-back frame consumed no number.
    let events = parse_events(&raw);
    let (name, payload) = events.last().expect("the stream must emit a terminal event");
    assert_eq!(name, "response.failed", "the terminal event must be response.failed");
    assert_eq!(
        payload["sequence_number"], 0,
        "the surviving minimal response.failed must carry sequence_number 0",
    );
}

#[test]
fn mid_closeout_frame_overflow_rolls_back_committed_closeout() {
    // A small message closes cleanly — its `output_text.done`, `content_part.done`,
    // and `output_item.done` frames each fit the per-frame ceiling — but the
    // terminal `response.completed` frame, which additionally echoes the request
    // `instructions` alongside the accumulated output, exceeds it. The overflow
    // trips *after* `close_open_items` has already written those `*.done` frames,
    // exercising the emit_terminal rollback that truncates the committed closeout
    // bytes and restores the sequence counter. Without it, the `*.done` frames and
    // an advanced sequence number would leak ahead of the `response.failed`
    // `handle_failure` then emits, violating F1.
    //
    // Sizing (ceiling 250 KiB): the 200 KiB `instructions` inflate the lifecycle
    // and terminal frames but not the message-item closeout frames; the 150 KiB
    // message text inflates the closeout frames yet each stays under the ceiling.
    // Only the terminal (instructions + output text ≈ 350 KiB) overflows, and only
    // once the closeout frames are already on the buffer. The generous body
    // ceiling from `wide_limits` keeps the *frame*-size path — not the byte-size
    // fallback — the trigger.
    let instructions = "a".repeat(200 * 1024);
    let text = "b".repeat(150 * 1024);
    let body = json!({
        "model": "gpt-4.1-mini",
        "instructions": instructions,
        "input": "hi",
        "stream": true,
    });
    let ceiling = 250 * 1024;
    let limits = StreamLimits {
        max_emitted_sse_frame_bytes: ceiling,
        ..wide_limits()
    };
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    let content_chunk = format!(
        r#"{{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{{"index":0,"delta":{{"content":"{text}"}}}}]}}"#,
    );
    push(
        &mut conv,
        &body,
        &provider_stream(&[
            &content_chunk,
            r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        ]),
        &mut raw,
    );
    finish(&mut conv, &body, &mut raw);

    let events = parse_events(&raw);

    // The lifecycle succeeded and was not rolled back: the client saw the stream
    // open normally before the closeout overflow.
    assert!(
        types(&events).contains(&"response.created") && types(&events).contains(&"response.in_progress"),
        "the lifecycle must precede the mid-closeout failure: {:?}",
        types(&events),
    );
    // Content actually streamed, so `close_open_items` had committed `*.done`
    // frames to roll back — this is the mid-closeout case, not an early failure.
    assert!(
        types(&events).contains(&"response.output_text.delta"),
        "the message text must stream before the closeout: {:?}",
        types(&events),
    );
    // The committed closeout frames were truncated off the buffer: no `*.done`
    // event reaches the client ahead of the terminal.
    assert!(
        !types(&events).iter().any(|event| event.ends_with(".done")),
        "a mid-closeout size trip must roll every `*.done` frame back: {:?}",
        types(&events),
    );
    // The stream still terminates with a fail-closed `response.failed`.
    let (name, payload) = events.last().unwrap();
    assert_eq!(name, "response.failed", "a mid-closeout overflow must fail closed");
    assert!(
        payload["response"]["output"].as_array().is_none_or(Vec::is_empty),
        "the failed terminal must report empty output",
    );
    // Sequence numbers stay contiguous from zero: the rolled-back closeout frames
    // consumed no numbers, so the surviving `response.failed` follows the last
    // delta without a gap. A dropped `self.emit` restore would leave one here.
    for (index, (_, event)) in events.iter().enumerate() {
        assert_eq!(
            event["sequence_number"], index as u64,
            "sequence number at {index} must be contiguous across the rollback",
        );
    }
}

#[test]
fn minimal_terminal_fits_at_floor_ceiling() {
    // build_config floors `max_emitted_sse_frame_bytes` at 4096 so the fail-closed
    // minimal `response.failed` frame always fits. Prove that value is sufficient:
    // at a 4096-byte ceiling, an oversized-lifecycle failure whose full snapshot
    // (echoing 12 MiB of instructions) overflows both the lifecycle *and* the
    // full failure frame still terminates — the constant-bounded minimal resource
    // is emitted and the whole emitted stream fits within the floor. The generous
    // body ceiling from `wide_limits` keeps the frame-size retry — not the
    // byte-size fallback — the path under test.
    const FLOOR: usize = 4096;
    let big_instructions = "a".repeat(12 * 1024 * 1024);
    let body = json!({
        "model": "gpt-4.1-mini",
        "instructions": big_instructions,
        "input": "hi",
        "stream": true,
    });
    let limits = StreamLimits {
        max_emitted_sse_frame_bytes: FLOOR,
        ..wide_limits()
    };
    let mut conv = converter(limits);
    let mut raw = Vec::new();
    let inputs = SnapshotInputs {
        request_body: &body,
        tools: tools_of(&body),
        original_tool_choice: None,
        citation_files: None,
        citation_staging_limit: None,
        now: NOW,
    };
    if let Some(bytes) = conv
        .push(
            &provider_stream(&[
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"hi"}}]}"#,
                r#"{"id":"c1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            ]),
            &inputs,
        )
        .unwrap()
    {
        raw.extend_from_slice(&bytes);
    }
    if let Some(bytes) = conv.finish(&inputs).unwrap() {
        raw.extend_from_slice(&bytes);
    }

    // The entire emitted stream is just the minimal terminal, and it fits the
    // configured floor — the guarantee the build_config floor exists to hold.
    assert!(
        !raw.is_empty() && raw.len() <= FLOOR,
        "the fail-closed minimal terminal ({} bytes) must fit the floor ceiling ({FLOOR} bytes)",
        raw.len(),
    );
    let events = parse_events(&raw);
    let (name, payload) = events.last().expect("the stream must emit a terminal event");
    assert_eq!(
        name, "response.failed",
        "the floor ceiling must still terminate the stream"
    );
    assert_eq!(
        payload["response"]["instructions"],
        Value::Null,
        "the minimal terminal must not echo the request instructions",
    );
    assert_eq!(
        payload["sequence_number"], 0,
        "the minimal terminal is the stream's only event",
    );
}

/// vLLM stream with a configurable per-response reasoning ceiling.
fn reasoning_converter(limits: StreamLimits, max_reasoning_bytes: usize) -> StreamConverter {
    StreamConverter::new(
        RESPONSE_ID.to_owned(),
        CREATED_AT,
        limits,
        ReasoningOptions {
            dialect: crate::openai::translation::reasoning::ReasoningDialect::Vllm,
            max_reasoning_bytes,
        },
    )
}

/// Build a provider fragment with stable metadata.
fn reasoning_chunk(delta: &Value, finish: Option<&str>) -> String {
    json!({"id": "chatcmpl_1", "object": "chat.completion.chunk", "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    .to_string()
}

/// Deliver reasoning fragments as separate callbacks followed by a terminal.
fn run_reasoning(
    deltas: &[Value],
    finish_reason: &str,
    limits: StreamLimits,
    max_bytes: usize,
) -> Vec<(String, Value)> {
    let mut conv = reasoning_converter(limits, max_bytes);
    let body = request_body();
    let mut raw = Vec::new();
    for delta in deltas {
        let chunk = reasoning_chunk(delta, None);
        push(&mut conv, &body, format!("data: {chunk}\n\n").as_bytes(), &mut raw);
    }
    push(
        &mut conv,
        &body,
        &provider_stream(&[&reasoning_chunk(&json!({}), Some(finish_reason))]),
        &mut raw,
    );
    finish(&mut conv, &body, &mut raw);
    parse_events(&raw)
}

#[test]
fn reasoning_stream_emits_incrementally_and_matches_finite_terminal() {
    let mut conv = reasoning_converter(wide_limits(), 65536);
    let body = request_body();
    let mut raw = Vec::new();
    let chunk = format!("data: {}\n\n", reasoning_chunk(&json!({"reasoning": "考え\n"}), None));
    for byte in chunk.as_bytes() {
        push(&mut conv, &body, std::slice::from_ref(byte), &mut raw);
    }
    let partial = parse_events(&raw);
    assert_eq!(
        types(&partial),
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.reasoning_text.delta"
        ]
    );
    assert_eq!(partial.last().unwrap().1["delta"], "考え\n");
    assert!(
        !raw.is_empty(),
        "reasoning must reach the client before provider completion"
    );
    push(
        &mut conv,
        &body,
        &provider_stream(&[
            &reasoning_chunk(&json!({"reasoning_content": "42", "content": "Answer"}), Some("stop")),
            r#"{"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":8,"total_tokens":12,"completion_tokens_details":{"reasoning_tokens":6}}}"#,
        ]),
        &mut raw,
    );
    finish(&mut conv, &body, &mut raw);
    let events = parse_events(&raw);
    let terminal = &events.last().unwrap().1["response"];
    let full = json!({"id":"chatcmpl_1","object":"chat.completion","model":"gpt-4.1-mini",
        "choices":[{"index":0,"message":{"role":"assistant","content":"Answer","reasoning":"考え\n42"},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":4,"completion_tokens":8,"total_tokens":12,"completion_tokens_details":{"reasoning_tokens":6}}});
    let context = ResponseContext::from_responses_request(&body, RESPONSE_ID.to_owned(), CREATED_AT)
        .with_completed_at(NOW)
        .with_reasoning_options(conv.reasoning_options);
    assert_eq!(terminal, &chat_response_to_response_resource(&full, &context).unwrap());
    assert_eq!(terminal["output"][0]["summary"], json!([]));
    assert_eq!(terminal["output"][0]["content"][0]["text"], "考え\n42");
    for (index, (_, event)) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], index);
        if event["type"] == "response.output_item.done" {
            assert_eq!(
                event["item"],
                terminal["output"][usize::try_from(event["output_index"].as_u64().unwrap()).unwrap()]
            );
        }
    }
    assert!(!events.iter().any(|(name, _)| name.contains("summary")));
    assert!(
        conv.reasoning.as_ref().unwrap().text.is_empty(),
        "terminal construction moves the buffer"
    );
}

#[test]
fn reasoning_stream_field_precedence_and_empty_values_match_finite_contract() {
    let events = run_reasoning(
        &[
            json!({"reasoning": null, "reasoning_content": null}),
            json!({"reasoning": "", "reasoning_content": ""}),
            json!({"reasoning": "new", "reasoning_content": {"ignored": true}}),
            json!({"reasoning": null, "reasoning_content": " alias"}),
            json!({"reasoning": "", "reasoning_content": " fallback"}),
        ],
        "stop",
        wide_limits(),
        65536,
    );
    let terminal = &events.last().unwrap().1["response"];
    assert_eq!(terminal["status"], "completed");
    assert_eq!(terminal["output"].as_array().unwrap().len(), 1);
    assert_eq!(terminal["output"][0]["content"][0]["text"], "new alias fallback");
    assert_eq!(
        events
            .iter()
            .filter(|(name, _)| name == "response.reasoning_text.delta")
            .count(),
        3
    );
}

#[test]
fn reasoning_stream_ignores_provider_fields_when_disabled() {
    let chunk = reasoning_chunk(
        &json!({"reasoning": {"ignored": true}, "reasoning_content": 42, "content":"ok"}),
        Some("stop"),
    );
    let events = run_stream(&[&chunk], wide_limits());
    assert_eq!(events.last().unwrap().0, "response.completed");
    assert!(!events.iter().any(|(name, _)| name.contains("reasoning")));
}

#[test]
fn reasoning_stream_malformed_values_fail_without_committing_items() {
    for malformed in [json!(true), json!(12), json!([]), json!({"secret":"provider-payload"})] {
        for delta in [
            json!({"reasoning": malformed, "reasoning_content":"fallback"}),
            json!({"reasoning":"", "reasoning_content": malformed}),
        ] {
            let events = run_reasoning(&[json!({"reasoning":"valid"}), delta], "stop", wide_limits(), 65536);
            assert_eq!(events.last().unwrap().0, "response.failed");
            assert_eq!(events.last().unwrap().1["response"]["output"], json!([]));
            assert!(!types(&events).contains(&"response.output_item.done"));
            assert!(!events.last().unwrap().1.to_string().contains("provider-payload"));
        }
    }
}

#[test]
fn reasoning_stream_byte_limits_count_utf8_and_fail_before_offending_delta() {
    let deltas = [json!({"reasoning":"é"}), json!({"reasoning":"é"})];
    let success = run_reasoning(&deltas, "stop", wide_limits(), 4);
    assert_eq!(success.last().unwrap().0, "response.completed");
    let failure = run_reasoning(&deltas, "stop", wide_limits(), 3);
    assert_eq!(failure.last().unwrap().0, "response.failed");
    assert_eq!(
        failure
            .iter()
            .filter(|(name, _)| name == "response.reasoning_text.delta")
            .count(),
        1
    );
    assert!(!types(&failure).contains(&"response.output_item.done"));
    let mut conv = reasoning_converter(wide_limits(), 65536);
    conv.limits.max_body_bytes = 3;
    let body = request_body();
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        &provider_stream(&[&reasoning_chunk(&json!({"reasoning":"éé"}), Some("stop"))]),
        &mut raw,
    );
    assert_eq!(parse_events(&raw).last().unwrap().0, "response.failed");
    assert!(
        conv.reasoning.is_none(),
        "global byte guard applies before allocating a reasoning item"
    );
}

#[test]
fn reasoning_stream_late_reasoning_preserves_announced_message_first_positions() {
    // vLLM can stream the answer text before any reasoning delta. The message
    // then claims output_index 0 and reasoning claims 1. The terminal snapshot
    // must preserve those announced positions ([message, reasoning]) so clients
    // correlating streamed events to the terminal output by index stay correct;
    // reattaching the late reasoning to its assistant turn is handled on the
    // continuation path, not by reordering the client-facing terminal.
    let events = run_reasoning(
        &[json!({"content":"ans"}), json!({"reasoning":"late"})],
        "stop",
        wide_limits(),
        65536,
    );
    let terminal = &events.last().unwrap().1["response"];
    let output = terminal["output"].as_array().unwrap();
    assert_eq!(
        output
            .iter()
            .map(|item| item["type"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["message", "reasoning"]
    );
    let reasoning_id = output[1]["id"].as_str().unwrap();
    // The reasoning item sits at terminal position 1, exactly where its emitted
    // events announced it.
    let added = events
        .iter()
        .find(|(name, event)| name == "response.output_item.added" && event["item"]["type"] == "reasoning")
        .unwrap();
    assert_eq!(added.1["output_index"], 1);
    assert_eq!(added.1["item"]["id"].as_str().unwrap(), reasoning_id);
    for name in [
        "response.reasoning_text.done",
        "response.content_part.done",
        "response.output_item.done",
    ] {
        let event = events
            .iter()
            .find(|(event_name, event)| {
                event_name == name
                    && (event["item_id"] == json!(reasoning_id) || event["item"]["id"] == json!(reasoning_id))
            })
            .unwrap_or_else(|| panic!("missing {name} for reasoning item"));
        assert_eq!(event.1["output_index"], 1);
    }
    let reasoning_done = events
        .iter()
        .find(|(name, _)| name == "response.reasoning_text.done")
        .unwrap();
    assert_eq!(reasoning_done.1["text"], "late");
    assert_eq!(output[1]["content"][0]["text"], "late");
}

#[test]
fn reasoning_stream_preserves_interleaved_output_indexes_and_incomplete_status() {
    for finish_reason in ["stop", "tool_calls", "length", "content_filter"] {
        let events = run_reasoning(
            &[
                json!({"content":"first", "tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}),
                json!({"reasoning":"late"}),
                json!({"reasoning":" thought", "content":" answer"}),
            ],
            finish_reason,
            wide_limits(),
            65536,
        );
        let terminal = &events.last().unwrap().1["response"];
        let output = terminal["output"].as_array().unwrap();
        // The terminal snapshot preserves the announced arrival-order positions:
        // the message and tool call streamed before any reasoning delta arrived,
        // so reasoning keeps the trailing index it announced.
        assert_eq!(
            output
                .iter()
                .map(|item| item["type"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["message", "function_call", "reasoning"]
        );
        assert_eq!(output[2]["content"][0]["text"], "late thought");
        assert_eq!(
            output[2]["status"],
            if matches!(finish_reason, "stop" | "tool_calls") {
                "completed"
            } else {
                "incomplete"
            }
        );
        // Each done event's item sits at the terminal position its output_index
        // announced, so clients correlating events to the terminal by index are
        // always correct.
        for (_, event) in &events {
            if event["type"] == "response.output_item.done" {
                assert_eq!(
                    event["item"],
                    output[usize::try_from(event["output_index"].as_u64().unwrap()).unwrap()]
                );
            }
        }
    }
}

#[test]
fn reasoning_stream_closeout_reserves_all_events_atomically() {
    for budget in 3..=9 {
        let mut limits = wide_limits();
        limits.max_stream_events = budget;
        let events = run_reasoning(&[json!({"reasoning":"think"})], "stop", limits, 65536);
        assert!(events.len() <= budget);
        if budget < 9 {
            assert_eq!(events.last().unwrap().0, "response.failed");
            assert!(!types(&events).contains(&"response.reasoning_text.done"));
            assert!(!types(&events).contains(&"response.output_item.done"));
        } else {
            assert_eq!(events.last().unwrap().0, "response.completed");
        }
    }
}

#[test]
fn reasoning_stream_trailing_failure_never_commits_reasoning() {
    let body = request_body();
    for suffix in ["data: {\n\n", "data: {", ""] {
        let mut conv = reasoning_converter(wide_limits(), 65536);
        let mut raw = Vec::new();
        let first = reasoning_chunk(
            &json!({"reasoning":"think"}),
            if suffix.is_empty() { None } else { Some("stop") },
        );
        push(
            &mut conv,
            &body,
            format!("data: {first}\n\n{suffix}").as_bytes(),
            &mut raw,
        );
        finish(&mut conv, &body, &mut raw);
        let events = parse_events(&raw);
        assert_eq!(events.last().unwrap().0, "response.failed");
        assert!(!types(&events).contains(&"response.output_item.done"));
    }
}

#[test]
fn reasoning_stream_oversized_closeout_frame_rolls_back_done_events() {
    let mut limits = wide_limits();
    limits.max_emitted_sse_frame_bytes = 2048;
    let events = run_reasoning(
        &[
            json!({"reasoning":"a".repeat(1000)}),
            json!({"reasoning":"b".repeat(1000)}),
        ],
        "stop",
        limits,
        65536,
    );
    assert_eq!(events.last().unwrap().0, "response.failed");
    assert!(!types(&events).contains(&"response.reasoning_text.done"));
    assert!(!types(&events).contains(&"response.output_item.done"));
    for (index, (_, event)) in events.iter().enumerate() {
        assert_eq!(event["sequence_number"], index);
    }
}

#[test]
fn reasoning_stream_mixed_delta_announces_reasoning_before_other_items() {
    let events = run_reasoning(
        &[json!({
            "reasoning":"think", "refusal":"cannot answer",
            "tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}],
        })],
        "tool_calls",
        wide_limits(),
        65536,
    );
    let terminal = &events.last().unwrap().1["response"];
    assert_eq!(terminal["status"], "completed");
    assert_eq!(terminal["output"][0]["type"], "reasoning");
    assert_eq!(terminal["output"][1]["content"][0]["type"], "refusal");
    assert_eq!(terminal["output"][2]["type"], "function_call");
    let done = events
        .iter()
        .find(|(name, _)| name == "response.reasoning_text.done")
        .unwrap();
    assert_eq!(done.1["text"], "think");
}

#[test]
fn reasoning_stream_with_no_raw_reasoning_only_emits_the_answer() {
    let events = run_reasoning(
        &[json!({"reasoning":null}), json!({"reasoning":"", "content":"answer"})],
        "stop",
        wide_limits(),
        65536,
    );
    assert_eq!(events.last().unwrap().0, "response.completed");
    let output = events.last().unwrap().1["response"]["output"].as_array().unwrap();
    assert_eq!(output.len(), 1);
    assert_eq!(output[0]["type"], "message");
    assert!(!events.iter().any(|(name, _)| name.contains("reasoning")));
}

#[test]
fn late_reasoning_replay_position_is_published_once_only_after_success() {
    for finish_reason in ["stop", "tool_calls", "length", "content_filter"] {
        let mut conv = reasoning_converter(wide_limits(), 65536);
        let body = request_body();
        let mut raw = Vec::new();
        for delta in [
            json!({"content": "answer"}),
            json!({"reasoning": "thought"}),
            json!({"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}),
        ] {
            push(
                &mut conv,
                &body,
                format!("data: {}\n\n", reasoning_chunk(&delta, None)).as_bytes(),
                &mut raw,
            );
            assert_eq!(conv.take_replay_reasoning_index(), None);
        }
        push(
            &mut conv,
            &body,
            &provider_stream(&[&reasoning_chunk(&json!({}), Some(finish_reason))]),
            &mut raw,
        );
        finish(&mut conv, &body, &mut raw);
        assert_eq!(conv.take_replay_reasoning_index(), Some(1));
        assert_eq!(conv.take_replay_reasoning_index(), None);
        let events = parse_events(&raw);
        assert_eq!(
            events.last().unwrap().1["response"]["output"][2]["type"],
            "function_call"
        );
    }
    let mut conv = reasoning_converter(wide_limits(), 65536);
    let body = request_body();
    let mut raw = Vec::new();
    push(
        &mut conv,
        &body,
        &provider_stream(&[
            &reasoning_chunk(&json!({"content": "answer"}), None),
            &reasoning_chunk(&json!({"reasoning": {"invalid": true}}), None),
        ]),
        &mut raw,
    );
    assert_eq!(parse_events(&raw).last().unwrap().0, "response.failed");
    assert_eq!(conv.take_replay_reasoning_index(), None);
}

#[test]
fn streaming_heartbeats_do_not_rebuild_input_echo() {
    // #1618: `input` moved out of `request_body`; the converter reconstructs the
    // echo once (`ensure_echoed_input`) rather than on every SSE callback. Many
    // heartbeat comments must therefore not reallocate the large input echo.
    let big_input: Vec<_> = (0..400)
        .map(|i| json!({"role": "user", "content": format!("message {i} with some filler text to add bytes")}))
        .collect();
    let state = ResponsesState::from_request_body(json!({"model": "m", "input": big_input}));
    let input_bytes = serde_json::to_vec(&state.input).unwrap().len();
    assert!(input_bytes > 20_000, "test needs a large input to be meaningful");

    let mut conv = converter(wide_limits());
    conv.ensure_echoed_input(&state); // one-time reconstruction, outside the measured region
    let params_body = state.request_body.clone(); // input-stripped params, as production sees

    let info = allocation_counter::measure(|| {
        let mut raw = Vec::new();
        for _ in 0..200 {
            push(&mut conv, &params_body, b": ping\n\n", &mut raw);
        }
        std::hint::black_box(&raw);
    });

    assert!(
        info.bytes_total < input_bytes as u64,
        "200 heartbeat callbacks must not rebuild the {input_bytes}-byte input echo (allocated {} bytes)",
        info.bytes_total
    );
}

#[test]
fn streaming_echoes_input_reconstructed_from_state() {
    // #1618: input moved out of request_body; streaming lifecycle resources echo it
    // from the converter's state-reconstructed copy, not from request_body.
    let input = json!([{"role": "user", "content": [{"type": "input_text", "text": "hi there"}]}]);
    let state = ResponsesState::from_request_body(json!({"model": "m", "input": input, "stream": true}));
    assert!(
        state.request_body.get("input").is_none(),
        "precondition: #1618 strips input from request_body"
    );
    let params_body = state.request_body.clone();

    let mut conv = converter(wide_limits());
    conv.ensure_echoed_input(&state);
    let mut raw = Vec::new();
    push(
        &mut conv,
        &params_body,
        &provider_stream(&[
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}"#,
            r#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"m","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
        ]),
        &mut raw,
    );
    finish(&mut conv, &params_body, &mut raw);

    let events = parse_events(&raw);
    let mut checked = 0;
    for (name, payload) in &events {
        if name == "response.created" || name == "response.completed" {
            assert_eq!(
                payload["response"]["input"], input,
                "{name} must echo the input reconstructed from state"
            );
            checked += 1;
        }
    }
    assert_eq!(
        checked, 2,
        "both response.created and response.completed must be present and checked"
    );
}

#[test]
fn logprobs_accounting_counts_escaped_unicode_without_allocating_output() {
    let value = json!([{"token": "é 東京\n\t\"\\\u{0000}".repeat(65_536), "logprob": -0.1}]);
    let expected = serde_json::to_vec(&value).unwrap().len();
    let allocations = allocation_counter::measure(|| {
        assert_eq!(logprobs_byte_cost(&value), expected);
    });
    assert_eq!(allocations.bytes_total, 0, "{allocations:?}");
    assert_eq!(logprobs_byte_cost(&json!([])), 0);
    assert_eq!(logprobs_byte_cost(&Value::Null), 0);
}
