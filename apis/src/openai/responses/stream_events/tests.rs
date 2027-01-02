// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

#![allow(
    clippy::expect_used,
    clippy::field_reassign_with_default,
    clippy::indexing_slicing,
    clippy::string_slice,
    clippy::too_many_lines,
    clippy::unwrap_used,
    clippy::unused_async,
    unused_must_use,
    reason = "tests"
)]

use bytes::Bytes;
use praxis_filter::{FilterAction, HttpFilter, SubRequestResponseMode};
use serde_json::json;

use super::{
    ArmDecision, CompletionState, StreamEventsFilter, StreamEventsState, accumulate_response_object, arm_decision,
    canonicalize_logical_response, collect_pending_local_items, encode_local_completion, encode_local_error,
};
use crate::{
    RecordAiMetadata as _,
    openai::{
        responses::{
            agentic_loop::budget::SimpleBudget,
            openai_client_tool_compat::custom_input::CustomInputFormat,
            record_local_tool_guardrail_failure,
            state::{ClientToolEcho, ClientToolRestore, LoweredClientTool, ResponsesState, SynthesisKind},
        },
        sse::{SseFrameParser, SseParseError},
    },
    test_utils::{make_filter_context, make_request},
};

#[test]
fn guardrail_rejected_results_are_not_flushed_to_a_committed_stream() {
    let mut state = ResponsesState::default();
    state.accumulated_output.push(json!({
        "type": "mcp_call",
        "id": "call_rejected_1",
        "status": "completed",
        "output": "rejected tool result"
    }));
    state.locally_executed_output_items.insert("call_rejected_1".to_owned());
    assert_eq!(
        collect_pending_local_items(&state).len(),
        1,
        "an executed local item normally owes the client its lifecycle"
    );

    state.suppress_local_tool_output = true;
    assert!(
        collect_pending_local_items(&state).is_empty(),
        "a guardrail-rejected result must not be flushed to a committed stream"
    );
}

#[test]
fn interrupted_search_without_an_action_does_not_wait_for_execution_phases() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let ctx = make_filter_context(&req);
    let item = json!({"id": "call_search", "type": "web_search_call", "status": "failed"});
    let event = crate::openai::sse::responses::ResponsesEvent::OutputItemDone(json!({
        "type": "response.output_item.done", "output_index": 0, "item": item
    }));
    assert!(super::expected_phase_events(&item).is_empty());
    assert!(!super::is_premature_local_tool_done(&ctx, &event));
    let dispatched = json!({"id": "call_search", "type": "web_search_call", "status": "failed",
        "action": {"type": "search", "queries": ["complete"]}});
    assert_eq!(
        super::expected_phase_events(&dispatched),
        vec![
            "response.web_search_call.in_progress",
            "response.web_search_call.searching"
        ]
    );
}

#[test]
fn terminal_event_moves_response_payload_without_a_full_tree_clone() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    let filter = make_filter_from("");
    let mut parser = filter.new_round_state(0, 0);
    let mut event = crate::openai::sse::responses::ResponsesEvent::ResponseCompleted(json!({
        "type": "response.completed",
        "response": {
            "id": "resp_1",
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "x".repeat(256 * 1024)}]}]
        }
    }));
    let original_text = event.payload()["response"]["output"][0]["content"][0]["text"]
        .as_str()
        .unwrap()
        .as_ptr();
    let allocations = allocation_counter::measure(|| {
        super::accumulate_event(&mut ctx, &mut parser, &mut event);
    });
    let response = &ctx.extensions.get::<ResponsesState>().unwrap().response_object;
    assert_eq!(
        response["output"][0]["content"][0]["text"].as_str().unwrap().as_ptr(),
        original_text
    );
    assert_eq!(event.payload()["response"], serde_json::Value::Null);
    assert!(
        allocations.bytes_max < 128 * 1024,
        "terminal accumulation retained another full payload: {allocations:?}"
    );
}

#[test]
#[expect(
    clippy::print_stderr,
    reason = "record count and peak evidence against the cloned baseline"
)]
fn borrowed_terminal_wire_avoids_full_response_clone() {
    let response = json!({
        "id": "resp_1",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "x".repeat(256 * 1024)}]}]
    });
    let metadata = json!({"type": "response.completed", "response": null, "sequence_number": 7});
    let capacity = serde_json::to_vec(&response).unwrap().len() + 128;
    let mut borrowed_wire = Vec::with_capacity(capacity);
    let mut cloned_wire = Vec::with_capacity(capacity);
    let borrowed = allocation_counter::measure(|| {
        serde_json::to_writer(
            &mut borrowed_wire,
            &super::BorrowedTerminalPayload {
                metadata: &metadata,
                response: &response,
            },
        )
        .unwrap();
    });
    let cloned = allocation_counter::measure(|| {
        let mut payload = metadata.clone();
        payload["response"] = response.clone();
        serde_json::to_writer(&mut cloned_wire, &payload).unwrap();
    });
    eprintln!("terminal wire allocations: borrowed={borrowed:?}, cloned={cloned:?}");
    assert_eq!(borrowed_wire, cloned_wire);
    assert!(
        borrowed.count_total < cloned.count_total,
        "borrowed={borrowed:?}, cloned={cloned:?}"
    );
    assert!(
        borrowed.bytes_max < cloned.bytes_max,
        "borrowed={borrowed:?}, cloned={cloned:?}"
    );
}

#[test]
fn suppressed_local_synthesis_reserves_nothing() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    let mut state = ResponsesState {
        // Small enough that reserving the rejected item would exhaust it.
        simple_budget: Some(SimpleBudget::new(1_024, 0).unwrap()),
        suppress_local_tool_output: true,
        ..ResponsesState::default()
    };
    state.locally_executed_output_items.insert("call_blocked".to_owned());
    state.accumulated_output.push(json!({
        "type": "mcp_call",
        "id": "call_blocked",
        "status": "completed",
        "output": "rejected tool result".repeat(256)
    }));
    let before = state.simple_budget.unwrap().remaining_bytes();
    ctx.extensions.insert(state);

    assert!(
        super::reserve_local_synthesis(&mut ctx),
        "a rejected round must not fail the synthesis reservation"
    );
    assert_eq!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .simple_budget
            .unwrap()
            .remaining_bytes(),
        before,
        "a rejected round must not reserve budget for output it never emits"
    );
}

#[test]
fn budgeted_local_synthesis_reserves_file_mcp_and_web_events() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    let mut state = ResponsesState {
        simple_budget: Some(SimpleBudget::new(262_144, 0).unwrap()),
        ..ResponsesState::default()
    };
    for kind in ["file_search_call", "mcp_call", "web_search_call"] {
        let id = format!("tool_{kind}");
        state.locally_executed_output_items.insert(id.clone());
        state.accumulated_output.push(json!({
            "type": kind, "id": id, "status": "completed", "results": "x".repeat(1_000)
        }));
    }
    state.pending_local_tool_synthesis.push((0, SynthesisKind::Native));
    let before = state.simple_budget.unwrap().remaining_bytes();
    ctx.extensions.insert(state);
    assert!(super::reserve_local_synthesis(&mut ctx));
    let after = ctx
        .extensions
        .get::<ResponsesState>()
        .unwrap()
        .simple_budget
        .unwrap()
        .remaining_bytes();
    assert!(after < before, "local lifecycle owners must consume the shared budget");
    assert!(super::reserve_local_synthesis(&mut ctx));
    assert_eq!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .simple_budget
            .unwrap()
            .remaining_bytes(),
        after,
        "rechecking the same pending items must not charge them twice"
    );

    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.accumulated_output[0]["results"] = json!("y".repeat(1_000));
    assert!(super::reserve_local_synthesis(&mut ctx));
    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .simple_budget
            .unwrap()
            .remaining_bytes()
            < after,
        "a changed local item needs a new wire and Store reservation"
    );

    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.simple_budget = Some(SimpleBudget::new(65_536, 0).unwrap());
    state.stream_synthesis_reserved.clear();
    let before = state.simple_budget.unwrap().remaining_bytes();
    assert!(!super::reserve_local_synthesis(&mut ctx));
    assert_eq!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .simple_budget
            .unwrap()
            .remaining_bytes(),
        before,
        "rejected local synthesis must leave the charge unchanged"
    );
}

#[test]
fn repeated_lowered_done_retains_one_completion_snapshot_per_item() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    let private_name = "agentic_ns__fs__read";
    let mut state = ResponsesState {
        response_object: json!({"output": [{
            "type": "function_call",
            "id": "fc_1",
            "name": private_name,
            "arguments": "{}",
            "extra": "x".repeat(32 * 1024)
        }]}),
        ..ResponsesState::default()
    };
    state.client_tool_lowering.insert(
        private_name.to_owned(),
        LoweredClientTool {
            original_name: "read".to_owned(),
            namespace: Some("fs".to_owned()),
            restore: ClientToolRestore::NamespaceCustom,
            format: CustomInputFormat::Text,
        },
    );
    ctx.extensions.insert(state);
    let done = crate::openai::sse::responses::ResponsesEvent::FunctionCallArgumentsDone(
        json!({"item_id": "fc_1", "output_index": 0}),
    );
    let mut completions = Vec::new();
    let allocations = allocation_counter::measure(|| {
        for _ in 0..200 {
            super::capture_client_tool_completion(&ctx, &mut completions, &done);
        }
    });
    assert_eq!(completions.len(), 1);
    assert!(
        allocations.bytes_max < 128 * 1024,
        "repeated done frames retained a full item per event: {allocations:?}"
    );

    ctx.extensions
        .get_mut::<ResponsesState>()
        .unwrap()
        .client_tool_lowering
        .get_mut(private_name)
        .unwrap()
        .restore = ClientToolRestore::Namespace;
    completions.clear();
    super::capture_client_tool_completion(&ctx, &mut completions, &done);
    assert!(
        completions.is_empty(),
        "namespace restore needs no owned completion snapshot"
    );

    let unknown = crate::openai::sse::responses::ResponsesEvent::FunctionCallArgumentsDone(
        json!({"item_id": "fc_unknown", "output_index": 0}),
    );
    super::capture_client_tool_completion(&ctx, &mut completions, &unknown);
    assert!(
        completions.is_empty(),
        "an unknown ID cannot alias the output at the supplied index"
    );
}

#[tokio::test]
async fn retained_budget_overflow_poisoned_stream_emits_one_error_without_success() {
    let (filter, mut ctx) = make_armed_context();
    let mut response = ctx.extensions.remove::<ResponsesState>().unwrap_or_default();
    response.simple_budget = Some(SimpleBudget::new(262_144, 0).unwrap());
    ctx.extensions.insert(response);

    let mut first = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_1", "object": "response", "status": "in_progress", "output": []}
        }),
    ));
    filter.on_response_body(&mut ctx, &mut first, false).await.unwrap();
    assert!(first.as_ref().is_some_and(|bytes| !bytes.is_empty()));
    let accepted_count = ctx.get_filter_state::<StreamEventsState>().unwrap().event_count;

    let mut overflow = Some(make_sse_chunk(
        "response.completed",
        &json!({
            "response": {"id": "resp_1", "object": "response", "status": "completed", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "x".repeat(10_000)}]}
            ]}
        }),
    ));
    filter.on_response_body(&mut ctx, &mut overflow, false).await.unwrap();
    assert!(overflow.is_none(), "the oversized success terminal must be suppressed");
    assert_eq!(
        ctx.get_filter_state::<StreamEventsState>().unwrap().event_count,
        accepted_count
    );
    assert_eq!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));

    let mut repeated = Some(make_sse_chunk(
        "response.completed",
        &json!({
            "response": {"id": "resp_1", "object": "response", "status": "completed", "output": []}
        }),
    ));
    filter.on_response_body(&mut ctx, &mut repeated, false).await.unwrap();
    assert!(repeated.is_none(), "a failed charge must keep later events poisoned");
    assert_eq!(
        ctx.get_filter_state::<StreamEventsState>().unwrap().event_count,
        accepted_count
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_error_message"),
        Some("The request exceeds a processing limit set by the platform administrator.")
    );

    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    let wire = String::from_utf8(eos.unwrap().to_vec()).unwrap();
    assert_eq!(wire.matches("event: error").count(), 1, "{wire}");
    assert!(!wire.contains("response.completed"), "{wire}");
    assert!(!wire.contains("[DONE]"), "{wire}");
    assert_eq!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));
}

#[tokio::test]
async fn budgeted_argument_deltas_stop_before_growing_the_argument_buffer() {
    let (filter, mut ctx) = make_armed_context();
    let mut response = ctx.extensions.remove::<ResponsesState>().unwrap_or_default();
    response.simple_budget = Some(SimpleBudget::new(65_536, 0).unwrap());
    response.request_body = json!({"stream":true,"tools":[{"type":"function","name":"run"}]});
    ctx.extensions.insert(response);

    let mut first = Some(make_sse_chunk(
        "response.function_call_arguments.delta",
        &json!({"item_id":"fc_1","output_index":0,"delta":"x".repeat(500)}),
    ));
    filter.on_response_body(&mut ctx, &mut first, false).await.unwrap();
    assert!(first.is_some());
    assert_eq!(
        ctx.get_filter_state::<StreamEventsState>().unwrap().tool_call_args["item:fc_1"].len(),
        500
    );

    let mut overflow = Some(make_sse_chunk(
        "response.function_call_arguments.delta",
        &json!({"item_id":"fc_1","output_index":0,"delta":"x".repeat(4_096)}),
    ));
    filter.on_response_body(&mut ctx, &mut overflow, false).await.unwrap();
    assert!(overflow.is_none());
    assert_eq!(
        ctx.get_filter_state::<StreamEventsState>().unwrap().tool_call_args["item:fc_1"].len(),
        500
    );
    assert_eq!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));
}

#[tokio::test]
async fn budgeted_stream_preserves_typed_output_item() {
    let (filter, mut ctx) = make_armed_context();
    let mut response = ctx.extensions.remove::<ResponsesState>().unwrap_or_default();
    response.simple_budget = Some(SimpleBudget::new(1_048_576, 0).unwrap());
    ctx.extensions.insert(response);

    let mut item = Some(make_sse_chunk(
        "response.output_item.done",
        &json!({
            "item": {"type":"message","id":"msg_audio","content":[{"type":"output_audio","audio":"YQ=="}]},
            "output_index": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut item, false).await.unwrap();
    let wire = String::from_utf8(item.unwrap().to_vec()).unwrap();
    assert!(wire.contains("event: response.output_item.done"), "{wire}");
    assert!(wire.contains("output_audio"), "{wire}");
    assert!(ctx.filter_metadata.get("responses.stream_error_code").is_none());
}

#[tokio::test]
async fn retained_budget_allows_split_sse_frame_without_buffering_full_stream() {
    let (filter, mut ctx) = make_armed_context();
    let mut response = ctx.extensions.remove::<ResponsesState>().unwrap_or_default();
    response.simple_budget = Some(SimpleBudget::new(1_048_576, 0).unwrap());
    ctx.extensions.insert(response);

    let frame = make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_split", "object": "response", "status": "in_progress", "output": []}
        }),
    );
    let split = frame.len() / 2;
    let mut head = Some(frame.slice(..split));
    filter.on_response_body(&mut ctx, &mut head, false).await.unwrap();
    assert!(head.is_none());
    assert_eq!(ctx.get_filter_state::<StreamEventsState>().unwrap().event_count, 0);

    let mut tail = Some(frame.slice(split..));
    filter.on_response_body(&mut ctx, &mut tail, false).await.unwrap();
    assert!(
        tail.as_ref()
            .is_some_and(|bytes| bytes.starts_with(b"event: response.created\n"))
    );
    assert_eq!(ctx.get_filter_state::<StreamEventsState>().unwrap().event_count, 1);
    assert!(ctx.filter_metadata.get("responses.stream_error_code").is_none());
}

#[tokio::test]
async fn fragmented_compact_terminal_is_rejected_before_json_tree_allocation() {
    let (filter, mut ctx) = make_armed_context();
    let mut response = ctx.extensions.remove::<ResponsesState>().unwrap_or_default();
    response.simple_budget = Some(SimpleBudget::new(67_108_864, 2_272).unwrap());
    ctx.extensions.insert(response);

    let item = format!("{}0{}", "[".repeat(20), "]".repeat(20));
    let nested = std::iter::repeat_n(item.as_str(), 12_000).collect::<Vec<_>>().join(",");
    let wire = format!(
        "event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp_1\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{{\"type\":\"message\",\"content\":[{{\"type\":\"output_text\",\"text\":\"hello\"}}],\"extra\":[{nested}]}}]}}}}\n\n"
    );
    for chunk in wire.as_bytes().chunks(4_096) {
        let mut body = Some(Bytes::copy_from_slice(chunk));
        filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();
        assert!(body.is_none(), "no partial or rejected terminal may be emitted");
    }
    assert_eq!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));
    assert_eq!(ctx.get_filter_state::<StreamEventsState>().unwrap().event_count, 0);

    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    let terminal = String::from_utf8(eos.unwrap().to_vec()).unwrap();
    assert_eq!(terminal.matches("event: error").count(), 1);
    assert!(!terminal.contains("response.completed"));
}

#[test]
fn budgeted_terminal_moves_accumulated_output_before_store_copy() {
    let item = json!({
        "type": "message", "id": "msg_1", "content": [{"type": "output_text", "text": "hello"}]
    });
    let mut state = ResponsesState {
        simple_budget: Some(SimpleBudget::new(1_048_576, 0).unwrap()),
        accumulated_output: vec![item.clone()],
        response_object: json!({"id": "resp_1", "status": "completed", "output": [item]}),
        ..ResponsesState::default()
    };
    let prior_allocation = state.accumulated_output.as_ptr();
    canonicalize_logical_response(&mut state, false).unwrap();
    let output = state.response_object["output"].as_array().unwrap();
    assert_eq!(
        output.as_ptr(),
        prior_allocation,
        "the logical output should move into the canonical response"
    );
    assert!(state.accumulated_output.is_empty());
    assert_eq!(output.len(), 1);
}

#[test]
fn budgeted_terminal_rejects_copy_before_growing_response_object() {
    let mut state = ResponsesState {
        simple_budget: Some(SimpleBudget::new(65_536, 35_000).unwrap()),
        accumulated_output: vec![json!({
            "type": "message", "id": "msg_1", "content": [{"type": "output_text", "text": "x".repeat(2_000)}]
        })],
        response_object: json!({"id": "resp_1", "status": "completed", "output": []}),
        ..ResponsesState::default()
    };
    let failure = canonicalize_logical_response(&mut state, false).unwrap_err();
    assert!(matches!(failure, SseParseError::RetainedPayloadLimitExceeded));
    assert_eq!(state.response_object["output"], json!([]));
}

#[test]
fn streamed_citation_staging_obeys_exact_retained_budget_boundary() {
    let output = vec![json!({
        "type": "message", "role": "assistant",
        "content": [{"type": "output_text", "text": "source <|file-known|>"}]
    })];
    let files = std::collections::HashMap::from([("file-known".to_owned(), "known.txt".to_owned())]);
    let staging =
        crate::openai::responses::file_search_dispatch::citations::annotation_staging_bytes(&output, &files).unwrap();
    let terminal = serde_json::to_vec(&output).unwrap().len() * 4;
    assert!(staging > 0);
    for (extra, succeeds) in [(0, true), (1, false)] {
        let mut budget = SimpleBudget::new(1_048_576, 0).unwrap();
        let remaining = budget.remaining_bytes().unwrap();
        assert!(budget.reserve_additional_input(remaining - terminal - staging + extra));
        let mut state = ResponsesState {
            simple_budget: Some(budget),
            accumulated_output: output.clone(),
            response_object: json!({"id": "resp_1", "output": []}),
            citation_files: files.clone(),
            ..ResponsesState::default()
        };
        let result = canonicalize_logical_response(&mut state, false);
        assert_eq!(result.is_ok(), succeeds);
        if succeeds {
            assert_eq!(state.response_object["output"][0]["content"][0]["text"], "source");
        } else {
            assert_eq!(state.response_object["output"], json!([]));
        }
    }
}

#[test]
fn finalizer_only_rewrites_messages_without_canonical_citation_closeout() {
    let item = |id: &str| {
        json!({
            "id": id, "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": "source <|file-known|>", "annotations": []}]
        })
    };
    let mut state = ResponsesState {
        response_object: json!({"id": "resp_1", "output": [item("msg_cleaned"), item("msg_raw")]}),
        citation_files: [("file-known".to_owned(), "known.txt".to_owned())].into(),
        streamed_file_citation_rewrites: ["msg_cleaned".to_owned()].into(),
        ..ResponsesState::default()
    };
    canonicalize_logical_response(&mut state, false).unwrap();
    assert_eq!(state.response_object["output"][0], item("msg_cleaned"));
    let raw = &state.response_object["output"][1]["content"][0];
    assert_eq!(raw["text"], "source");
    assert_eq!(raw["annotations"][0]["file_id"], "file-known");
}

#[tokio::test]
async fn done_after_terminal_at_max_events_is_allowed() {
    let (filter, mut ctx) = make_armed_context_with_filter(make_filter_from("max_events: 1"));
    let completed =
        json!({"id": "resp_1", "status": "completed", "model": "m", "created_at": 0, "output": [], "usage": {}});

    let mut terminal = Some(make_sse_chunk("response.completed", &completed));
    filter.on_response_body(&mut ctx, &mut terminal, false).await.unwrap();
    assert_eq!(ctx.get_filter_state::<StreamEventsState>().unwrap().event_count, 1);

    let mut done = Some(make_done_chunk());
    filter.on_response_body(&mut ctx, &mut done, false).await.unwrap();
    let state = ctx.get_filter_state::<StreamEventsState>().unwrap();
    assert_eq!(state.event_count, 1, "[DONE] must not consume an event slot");
    assert_eq!(state.completion_state, CompletionState::TerminalLifecycle);
    assert!(state.deferred_done, "the downstream sentinel must be retained");
    assert!(ctx.filter_metadata.get("responses.stream_parse_error").is_none());

    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    assert!(ctx.filter_metadata.get("responses.stream_error_code").is_none());
    assert!(ctx.filter_metadata.get("responses.stream_incomplete").is_none());
    assert!(
        eos.as_deref().is_some_and(|bytes| bytes.ends_with(b"data: [DONE]\n\n")),
        "a valid terminal stream must forward its [DONE] sentinel"
    );
}

#[tokio::test]
async fn counted_event_beyond_max_events_is_rejected() {
    let (filter, mut ctx) = make_armed_context_with_filter(make_filter_from("max_events: 1"));
    let mut first = Some(make_sse_chunk("response.output_text.delta", &json!({"delta": "first"})));
    filter.on_response_body(&mut ctx, &mut first, false).await.unwrap();
    assert!(ctx.filter_metadata.get("responses.stream_parse_error").is_none());

    let mut second = Some(make_sse_chunk(
        "response.output_text.delta",
        &json!({"delta": "second"}),
    ));
    filter.on_response_body(&mut ctx, &mut second, false).await.unwrap();
    assert_eq!(ctx.filter_metadata.get("responses.stream_parse_error"), Some("true"));
    assert_eq!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));
}

fn make_filter() -> StreamEventsFilter {
    let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
    StreamEventsFilter::build(&yaml).unwrap()
}

fn make_filter_from(yaml: &str) -> StreamEventsFilter {
    let yaml: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
    StreamEventsFilter::build(&yaml).unwrap()
}

/// Build a context and arm the filter as the IRR runner plus `on_request`
/// would inside a step.
///
/// `on_request` fails closed unless an `IterationState` is present, and unit
/// tests cannot construct one (its fields are private to praxis-filter). So
/// tests arm directly through `arm`, which mirrors what `on_request` does once
/// the IRR-placement guard has admitted the request. The guard's decision table
/// (arm inside IRR, reject outside, ignore otherwise) is unit tested directly
/// through `arm_decision`; the end-to-end arming effect with a real IRR-inserted
/// `IterationState` is covered by the functional integration tests.
fn make_armed_context() -> (StreamEventsFilter, praxis_filter::HttpFilterContext<'static>) {
    make_armed_context_with_filter(make_filter())
}

#[test]
fn arm_decision_arms_streaming_responses_inside_irr() {
    assert_eq!(arm_decision(true, true), ArmDecision::Arm);
}

#[test]
fn arm_decision_rejects_streaming_responses_outside_irr() {
    assert_eq!(arm_decision(true, false), ArmDecision::RejectOutsideIrr);
}

#[test]
fn arm_decision_ignores_non_streaming_or_non_responses_requests() {
    assert_eq!(arm_decision(false, true), ArmDecision::Ignore);
    assert_eq!(arm_decision(false, false), ArmDecision::Ignore);
}

#[test]
fn default_config_parses() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
    let filter = StreamEventsFilter::from_config(&yaml).unwrap();
    assert_eq!(filter.name(), "openai_stream_events");
}

#[test]
fn custom_config_overrides_apply() {
    let yaml: serde_yaml::Value =
        serde_yaml::from_str("max_buffer_bytes: 1048576\nmax_events: 500\ntimeout_secs: 60").unwrap();
    let filter = StreamEventsFilter::from_config(&yaml);
    assert!(filter.is_ok(), "custom config should parse");
}

#[test]
fn local_completion_encodes_canonical_logical_sse_terminal() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    ctx.extensions.insert(ResponsesState {
        logical_stream_response_id: Some("resp_logical".to_owned()),
        logical_stream_sequence: 4,
        accumulated_output: vec![json!({"type":"mcp_approval_request", "id":"call_1"})],
        response_object: json!({
            "id": "resp_upstream",
            "object": "response",
            "status": "completed",
            "output": []
        }),
        usage: json!({"total_tokens": 3}),
        ..ResponsesState::default()
    });

    let encoded = encode_local_completion(&mut ctx).expect("response object should encode");
    let encoded = String::from_utf8(encoded.to_vec()).unwrap();
    let state = ctx.extensions.get::<ResponsesState>().unwrap();

    assert!(encoded.starts_with("event: response.completed\ndata: "));
    assert!(encoded.ends_with("\n\n"));
    let payload: serde_json::Value = serde_json::from_str(
        encoded
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .expect("SSE data line should exist"),
    )
    .unwrap();
    assert_eq!(payload["type"], "response.completed");
    assert_eq!(payload["sequence_number"], 4);
    assert_eq!(payload["response"]["id"], "resp_logical");
    assert_eq!(
        payload["response"]["output"].as_array().map(Vec::as_slice),
        Some([json!({"type":"mcp_approval_request", "id":"call_1"})].as_slice())
    );
    assert!(
        state.accumulated_output.is_empty(),
        "terminal output moved to the response object"
    );
    assert_eq!(payload["response"]["usage"], state.usage);
    assert_eq!(state.logical_stream_sequence, 5);
}

#[test]
fn reentry_arm_preserves_response_template_for_local_completion() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    ctx.extensions.insert(ResponsesState {
        logical_stream_response_id: Some("resp_logical".to_owned()),
        accumulated_output: vec![json!({"type":"mcp_approval_request", "id":"approval_1"})],
        response_object: json!({
            "id":"resp_upstream", "object":"response", "status":"completed", "output":[]
        }),
        ..ResponsesState::default()
    });

    filter.arm(&mut ctx);

    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .response_object
            .is_null(),
        "re-entry must invalidate the prior upstream terminal"
    );
    let encoded = encode_local_completion(&mut ctx).expect("the preserved response template should encode");
    let encoded = std::str::from_utf8(&encoded).unwrap();
    assert!(
        encoded.contains("event: response.completed"),
        "local completion must restore a terminal response after re-entry: {encoded}"
    );
    assert!(
        encoded.contains("\"id\":\"approval_1\""),
        "the restored terminal must contain accumulated output: {encoded}"
    );
}

#[test]
fn local_completion_preserves_deferred_done_sentinel() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    ctx.extensions.insert(ResponsesState {
        response_object: json!({"id":"resp_1", "object":"response", "status":"completed", "output":[]}),
        deferred_stream_done: true,
        ..ResponsesState::default()
    });

    let encoded = encode_local_completion(&mut ctx).expect("response object should encode");
    assert!(
        encoded.ends_with(b"data: [DONE]\n\n"),
        "request-side completion must preserve the upstream sentinel"
    );
}

#[test]
fn local_completion_does_not_arm_deferred_store_persistence() {
    // #937 review regression: a request-phase local completion is returned to the
    // store as a buffered `TerminalResponse` at end-of-stream, where the store
    // already persists before the body is written. It must NOT set
    // `logical_stream_terminal_emitted` — that flag means the terminal is a
    // deferred non-end-of-stream chunk, and setting it here would make the store
    // skip its end-of-stream persist and lose the record.
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    ctx.extensions.insert(ResponsesState {
        response_object: json!({"id":"resp_1", "object":"response", "status":"completed", "output":[]}),
        ..ResponsesState::default()
    });

    let encoded = encode_local_completion(&mut ctx).expect("response object should encode");
    assert!(
        std::str::from_utf8(&encoded)
            .unwrap()
            .contains("event: response.completed"),
        "local completion must emit a terminal response.completed frame"
    );
    assert!(
        !ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .logical_stream_terminal_emitted,
        "a buffered local completion must not arm the deferred non-EOS persist path"
    );
}

#[test]
fn local_completion_flushes_file_search_lifecycle_before_terminal() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    ctx.extensions.insert(ResponsesState {
        accumulated_output: vec![json!({
            "type":"file_search_call",
            "id":"fs_local",
            "status":"completed",
            "results":[]
        })],
        pending_local_tool_synthesis: vec![(0, SynthesisKind::Private)],
        response_object: json!({
            "id":"resp_local",
            "object":"response",
            "status":"completed",
            "output":[]
        }),
        ..ResponsesState::default()
    });

    let encoded = encode_local_completion(&mut ctx).expect("local completion should encode");
    let encoded = String::from_utf8(encoded.to_vec()).unwrap();

    let done = encoded
        .find("event: response.output_item.done")
        .expect("the local file-search lifecycle should be flushed");
    let terminal = encoded
        .find("event: response.completed")
        .expect("the response terminal should be emitted");
    assert!(
        done < terminal,
        "the local tool lifecycle must precede response.completed"
    );
    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .pending_local_tool_synthesis
            .is_empty(),
        "local completion must drain the synthesis queue exactly once"
    );
}

#[test]
fn local_error_flushes_file_search_lifecycle_before_terminal() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    ctx.extensions.insert(ResponsesState {
        accumulated_output: vec![json!({
            "type":"file_search_call",
            "id":"fs_local",
            "status":"completed",
            "results":[]
        })],
        pending_local_tool_synthesis: vec![(0, SynthesisKind::Private)],
        ..ResponsesState::default()
    });

    let encoded = encode_local_error(&mut ctx, "server_error", "dispatch failed").expect("local error should encode");
    let encoded = String::from_utf8(encoded.to_vec()).unwrap();

    let done = encoded
        .find("event: response.output_item.done")
        .expect("the local file-search lifecycle should be flushed");
    let terminal = encoded
        .find("event: error")
        .expect("the error terminal should be emitted");
    assert!(done < terminal, "the local tool lifecycle must precede the SSE error");
    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .pending_local_tool_synthesis
            .is_empty(),
        "local error must drain the synthesis queue exactly once"
    );
}

#[test]
fn local_tool_guardrail_failure_discards_queued_file_search_without_a_sequence_gap() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    ctx.extensions.insert(ResponsesState {
        logical_stream_sequence: 7,
        accumulated_output: vec![json!({
            "type": "file_search_call",
            "id": "fs_rejected",
            "status": "completed",
            "results": [{"text": "rejected result"}]
        })],
        pending_local_tool_synthesis: vec![(0, SynthesisKind::Private)],
        ..ResponsesState::default()
    });
    assert!(record_local_tool_guardrail_failure(
        &mut ctx.extensions,
        403,
        "content_blocked",
        "blocked".to_owned(),
    ));

    let encoded = encode_local_error(&mut ctx, "content_blocked", "blocked").expect("local error should encode");
    assert_eq!(
        encoded,
        make_sse_chunk(
            "error",
            &json!({
                "type": "error",
                "sequence_number": 7,
                "code": "content_blocked",
                "message": "blocked",
                "param": null
            })
        )
    );
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(state.pending_local_tool_synthesis.is_empty());
    assert_eq!(state.logical_stream_sequence, 8);
}

#[test]
fn canonicalize_restores_previous_response_id_into_store_source() {
    // #1150: a rehydrated streaming turn strips `previous_response_id` from the
    // upstream request, so the backend echoes `null` in its terminal lifecycle
    // response. The rehydrate filter repairs the client-visible SSE bytes, but
    // the persistence source is this independent `response_object`. The
    // canonicalization boundary must restore the caller's id here too, or a
    // later GET returns different continuation metadata than the terminal frame.
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    ctx.extensions.insert(ResponsesState {
        history_rehydrated: true,
        previous_response_id: Some("resp_prev".to_owned()),
        response_object: json!({
            "id": "resp_upstream",
            "object": "response",
            "status": "completed",
            "previous_response_id": serde_json::Value::Null,
            "output": []
        }),
        ..ResponsesState::default()
    });

    let encoded = encode_local_completion(&mut ctx).expect("response object should encode");
    let encoded = String::from_utf8(encoded.to_vec()).unwrap();
    let payload: serde_json::Value = serde_json::from_str(
        encoded
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .expect("SSE data line should exist"),
    )
    .unwrap();

    // The store source (`response_object`) is the record a later GET serves.
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.response_object["previous_response_id"], "resp_prev",
        "the persisted store source must carry the caller's previous_response_id, \
         not the backend's null"
    );
    assert_eq!(
        payload["response"]["previous_response_id"], "resp_prev",
        "the canonical logical terminal must agree with the wire terminal"
    );
}

#[test]
fn canonicalize_preserves_backend_previous_response_id_without_rehydration() {
    // Without rehydration the proxy leaves `previous_response_id` on the upstream
    // request, so the backend echoes the real value. The canonicalization
    // boundary must not overwrite it with request state (which is `None` here),
    // and it must never fabricate one when history was not rehydrated.
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    ctx.extensions.insert(ResponsesState {
        history_rehydrated: false,
        previous_response_id: None,
        response_object: json!({
            "id": "resp_upstream",
            "object": "response",
            "status": "completed",
            "previous_response_id": "resp_backend",
            "output": []
        }),
        ..ResponsesState::default()
    });

    encode_local_completion(&mut ctx).expect("response object should encode");

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.response_object["previous_response_id"], "resp_backend",
        "a non-rehydrated turn must keep the backend-echoed previous_response_id"
    );
}

#[test]
fn canonicalize_skips_previous_response_id_when_wire_rewrite_declined() {
    // #1150 review: for a validator-bearing or non-200 event stream,
    // `openai_responses_rehydrate` declines the wire rewrite and leaves the
    // streamed terminal's `previous_response_id` as the backend-echoed `null`.
    // Canonicalization is the persistence source and MUST make the same decision,
    // or a later GET returns a `previous_response_id` the streamed response never
    // carried. The upstream-streaming caller passes the filter's declined
    // eligibility (`restore = false`) even on a rehydrated turn.
    let mut state = ResponsesState {
        history_rehydrated: true,
        previous_response_id: Some("resp_prev".to_owned()),
        response_object: json!({
            "id": "resp_upstream",
            "object": "response",
            "status": "completed",
            "previous_response_id": serde_json::Value::Null,
            "output": []
        }),
        ..ResponsesState::default()
    };

    canonicalize_logical_response(&mut state, false).expect("canonicalize");

    assert_eq!(
        state.response_object["previous_response_id"],
        serde_json::Value::Null,
        "a wire-ineligible stream must leave the stored previous_response_id untouched \
         so the persisted record matches the un-rewritten terminal frame"
    );
}

#[test]
fn canonicalize_restores_previous_response_id_when_wire_rewrite_armed() {
    // The counterpart to the declined case: when the wire rewrite is armed
    // (`restore = true`), the persistence source restores the caller's id so a
    // later GET agrees with the rewritten terminal frame.
    let mut state = ResponsesState {
        history_rehydrated: true,
        previous_response_id: Some("resp_prev".to_owned()),
        response_object: json!({
            "id": "resp_upstream",
            "object": "response",
            "status": "completed",
            "previous_response_id": serde_json::Value::Null,
            "output": []
        }),
        ..ResponsesState::default()
    };

    canonicalize_logical_response(&mut state, true).expect("canonicalize");

    assert_eq!(
        state.response_object["previous_response_id"], "resp_prev",
        "an armed wire rewrite must restore the caller's previous_response_id into \
         the persisted store source"
    );
}

#[test]
fn canonicalize_restores_lowered_client_tool_terminal_snapshot() {
    // #1159: the terminal response.completed carries the lowered private
    // function_call plus the backend-echoed LOWERED tools/tool_choice.
    // canonicalize is the last-chance restore: re-type the call to a
    // custom_tool_call and restore the client's own tools declaration, leaking
    // no private lowered name.
    let mut state = ResponsesState {
        client_tool_lowering: std::collections::HashMap::from([(
            "run_python".to_owned(),
            LoweredClientTool {
                original_name: "run_python".to_owned(),
                namespace: None,
                restore: ClientToolRestore::Custom,
                format: CustomInputFormat::Text,
            },
        )]),
        client_tool_echo: Some(ClientToolEcho {
            tools: vec![json!({"type": "custom", "name": "run_python"})],
            tool_choice: serde_json::Value::Null,
        }),
        response_object: json!({
            "id": "resp_upstream",
            "object": "response",
            "status": "completed",
            "tools": [{"type": "function", "name": "run_python"}],
            "tool_choice": "auto",
            "output": [{
                "type": "function_call",
                "name": "run_python",
                "call_id": "call_1",
                "arguments": r#"{"input":"print(1)"}"#
            }]
        }),
        ..ResponsesState::default()
    };

    canonicalize_logical_response(&mut state, false).expect("terminal restore");
    let output = state.response_object["output"].as_array().unwrap();

    assert_eq!(output[0]["type"], "custom_tool_call", "lowered function_call retyped");
    assert_eq!(
        output[0]["input"], "print(1)",
        "single string parameter unwrapped to plain input"
    );
    assert_eq!(
        state.response_object["tools"],
        json!([{"type": "custom", "name": "run_python"}]),
        "tools restored to the client's custom declaration"
    );
    assert_eq!(
        state.response_object["tool_choice"], "auto",
        "a Null tool_choice echo normalizes to auto"
    );
    assert!(
        !state.response_object.to_string().contains("agentic_ns__"),
        "no private lowered name leaks into the terminal response object"
    );
}

#[test]
fn canonicalize_fails_closed_on_lossy_terminal_client_tool_restore() {
    // #1159: a lossy terminal restore (here a lowered custom call missing its
    // call_id) fails the whole logical stream closed rather than emitting a
    // private lowered shape. The error must not echo the offending tool name.
    let mut state = ResponsesState {
        client_tool_lowering: std::collections::HashMap::from([(
            "run_python".to_owned(),
            LoweredClientTool {
                original_name: "run_python".to_owned(),
                namespace: None,
                restore: ClientToolRestore::Custom,
                format: CustomInputFormat::Text,
            },
        )]),
        response_object: json!({
            "id": "resp_upstream",
            "object": "response",
            "status": "completed",
            "output": [{
                "type": "function_call",
                "name": "run_python",
                "arguments": r#"{"input":"print(1)"}"#
            }]
        }),
        ..ResponsesState::default()
    };

    let err =
        canonicalize_logical_response(&mut state, false).expect_err("a lossy client-tool restore must fail closed");
    assert!(
        matches!(err, SseParseError::ClientToolRestore { .. }),
        "fail-closed uses the dedicated client-tool restore variant: {err:?}"
    );
    assert!(
        !err.to_string().contains("run_python"),
        "the error must not echo the lowered tool name: {err}"
    );
}

#[test]
fn response_body_access_is_always_read_write() {
    let filter = make_filter();
    assert_eq!(
        filter.response_body_access(),
        praxis_filter::BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional),
        "logical lifecycle normalization always rewrites emitted SSE frames"
    );
}

#[test]
fn unknown_config_field_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("bogus_field: true").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_err(), "unknown fields should be rejected");
}

#[test]
fn zero_max_buffer_bytes_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_buffer_bytes: 0").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_err(), "zero max_buffer_bytes should be rejected");
}

#[test]
fn zero_max_events_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_events: 0").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_err(), "zero max_events should be rejected");
}

#[test]
fn zero_timeout_secs_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("timeout_secs: 0").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_err(), "zero timeout_secs should be rejected");
}

#[test]
fn zero_max_tool_call_argument_bytes_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_tool_call_argument_bytes: 0").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_err(), "zero max_tool_call_argument_bytes should be rejected");
}

#[test]
fn oversized_max_buffer_bytes_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_buffer_bytes: 100000000").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_err(), "max_buffer_bytes above 64 MiB should be rejected");
}

#[test]
fn oversized_max_tool_call_argument_bytes_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_tool_call_argument_bytes: 100000000").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(
        result.is_err(),
        "max_tool_call_argument_bytes above 64 MiB should be rejected"
    );
}

#[test]
fn oversized_max_events_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_events: 100000000").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_err(), "max_events above the ceiling should be rejected");
}

#[test]
fn zero_max_accumulated_bytes_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_accumulated_bytes: 0").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_err(), "zero max_accumulated_bytes should be rejected");
}

#[test]
fn oversized_max_accumulated_bytes_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_accumulated_bytes: 100000000").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_err(), "max_accumulated_bytes above 64 MiB should be rejected");
}

#[test]
fn zero_max_output_items_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_output_items: 0").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_err(), "zero max_output_items should be rejected");
}

#[test]
fn oversized_max_output_items_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_output_items: 100000000").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_err(), "max_output_items above the ceiling should be rejected");
}

#[test]
fn accumulation_budget_fields_accepted() {
    let yaml: serde_yaml::Value =
        serde_yaml::from_str("max_accumulated_bytes: 1048576\nmax_output_items: 500").unwrap();
    let result = StreamEventsFilter::from_config(&yaml);
    assert!(result.is_ok(), "in-range accumulation budget fields should be accepted");
}

#[tokio::test]
async fn on_request_rejects_streaming_responses_outside_irr() {
    // Without an `IterationState` in extensions the filter is placed outside an
    // `iterative_request_router` step. It cannot compose a logical stream there,
    // so it must fail closed rather than arm.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.record_ai_metadata("openai_responses_request.format", "openai_responses".to_owned());
    ctx.record_ai_metadata("openai_responses_request.stream", "true".to_owned());
    ctx.current_filter_id = Some(0);

    let action = filter.on_request(&mut ctx).await.unwrap();

    assert!(
        matches!(&action, FilterAction::Reject(rejection) if rejection.status == 500),
        "out-of-IRR placement must fail closed with a 500"
    );
    assert!(
        ctx.get_filter_state::<StreamEventsState>().is_none(),
        "a rejected request must not arm the SSE parser"
    );
}

#[tokio::test]
async fn on_request_rejects_typed_streaming_outside_irr() {
    // The typed terminal-streaming selection path must also fail closed when the
    // filter is not inside an `iterative_request_router` step.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);

    let action = filter.on_request(&mut ctx).await.unwrap();

    assert!(
        matches!(&action, FilterAction::Reject(rejection) if rejection.status == 500),
        "out-of-IRR typed streaming must fail closed with a 500"
    );
    assert!(
        ctx.get_filter_state::<StreamEventsState>().is_none(),
        "a rejected typed-streaming request must not arm the SSE parser"
    );
}

#[test]
fn arm_publishes_logical_stream_marker() {
    // openai_agentic_loop reads and consumes this marker to fail closed on the
    // unsafe terminal_streaming + agentic_loop combination when stream_events is
    // absent. Arming always publishes it because the filter is always logical.
    let (_filter, ctx) = make_armed_context();

    assert_eq!(
        ctx.filter_metadata.get("responses.logical_stream"),
        Some("true"),
        "arming must publish the per-round marker openai_agentic_loop consumes"
    );
}

#[tokio::test]
async fn does_not_arm_for_non_streaming() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.record_ai_metadata("openai_responses_request.format", "openai_responses".to_owned());
    ctx.record_ai_metadata("openai_responses_request.stream", "false".to_owned());
    ctx.current_filter_id = Some(0);

    let _action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        ctx.get_filter_state::<StreamEventsState>().is_none(),
        "filter should not arm for non-streaming"
    );
}

#[tokio::test]
async fn does_not_arm_for_non_responses_format() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.record_ai_metadata("openai_responses_request.format", "openai_chat_completions".to_owned());
    ctx.record_ai_metadata("openai_responses_request.stream", "true".to_owned());
    ctx.current_filter_id = Some(0);

    let _action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        ctx.get_filter_state::<StreamEventsState>().is_none(),
        "filter should not arm for non-responses format"
    );
}

#[tokio::test]
async fn does_not_arm_for_other_responses_routes() {
    for (method, path) in [
        (http::Method::GET, "/v1/responses"),
        (http::Method::POST, "/v1/responses/input_tokens"),
    ] {
        let filter = make_filter();
        let req = make_request(method, path);
        let mut ctx = make_filter_context(Box::leak(Box::new(req)));
        ctx.record_ai_metadata("openai_responses_request.format", "openai_responses".to_owned());
        ctx.record_ai_metadata("openai_responses_request.stream", "true".to_owned());
        ctx.current_filter_id = Some(0);

        let action = filter.on_request(&mut ctx).await.unwrap();

        assert!(
            matches!(action, FilterAction::Continue),
            "non-create Responses route should continue"
        );
        assert!(
            ctx.get_filter_state::<StreamEventsState>().is_none(),
            "filter should not arm for {path}"
        );
    }
}

#[tokio::test]
async fn unarmed_filter_passes_through_body() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.current_filter_id = Some(0);

    let mut body = Some(Bytes::from("data: {}\n\n"));
    let action = filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "unarmed response body should continue"
    );
    assert!(body.is_some(), "body should not be consumed");
}

fn make_sse_chunk(event_type: &str, data: &serde_json::Value) -> Bytes {
    let mut obj = data.clone();
    obj.as_object_mut()
        .unwrap()
        .entry("type")
        .or_insert_with(|| serde_json::Value::String(event_type.to_owned()));
    let data_str = serde_json::to_string(&obj).unwrap();
    Bytes::from(format!("event: {event_type}\ndata: {data_str}\n\n"))
}

#[tokio::test]
async fn logical_stream_suppresses_intermediate_terminal_and_normalizes_resumed_turn() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));

    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_first", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();
    assert!(
        String::from_utf8_lossy(created.as_ref().unwrap()).contains("resp_first"),
        "the first response lifecycle should be emitted"
    );

    let function_call = json!({
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "weather__get",
        "arguments": "{}",
        "status": "completed"
    });
    let mut terminal = Some(make_sse_chunk(
        "response.completed",
        &json!({
            "response": {"id": "resp_first", "status": "completed", "output": [function_call.clone()]},
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(&mut ctx, &mut terminal, false).await.unwrap();
    assert!(terminal.is_none(), "the per-turn terminal must be withheld");
    // After the #1046 unification the loop owner (`openai_agentic_loop`) is the
    // single continuation authority: it records `action="loop"` for the
    // MCP-classified call before the intermediate terminal is suppressed.
    ctx.filter_results
        .entry("openai_agentic_loop")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();
    assert!(
        first_eos.is_none(),
        "an agentic transition must suppress the intermediate terminal"
    );

    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![function_call, json!({"type": "mcp_call", "id": "mcp_1"})];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_agentic_loop");
    filter.arm(&mut ctx);

    let mut resumed_created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_second", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut resumed_created, false)
        .await
        .unwrap();
    assert!(
        resumed_created.is_none(),
        "resumed lifecycle creation must be suppressed"
    );

    let mut delta = Some(make_sse_chunk(
        "response.output_text.delta",
        &json!({
            "response_id": "resp_second",
            "output_index": 0,
            "content_index": 0,
            "delta": "done",
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(&mut ctx, &mut delta, false).await.unwrap();
    let delta = String::from_utf8(delta.unwrap().to_vec()).unwrap();
    assert!(
        delta.contains(r#""response_id":"resp_first""#),
        "logical response ID should remain stable: {delta}"
    );
    assert!(
        delta.contains(r#""output_index":2"#),
        "resumed output index should include prior tool items: {delta}"
    );
    // #276: the locally executed MCP call must be synthesized as an incremental
    // output item, at its reserved index, before the resumed model output.
    assert!(
        delta.contains("event: response.output_item.added") && delta.contains("event: response.output_item.done"),
        "the locally executed MCP call should surface as incremental output-item events: {delta}"
    );
    assert!(
        delta.contains(r#""output_index":1"#),
        "the synthesized MCP call should occupy its reserved output index: {delta}"
    );
    // #276: the synthesized MCP call must carry tool-specific progress and
    // outcome events between the generic output-item events. A successful call
    // (no `error` key) emits `in_progress` then `completed`.
    assert!(
        delta.contains("event: response.mcp_call.in_progress"),
        "the synthesized MCP call must emit an in_progress progress event: {delta}"
    );
    assert!(
        delta.contains("event: response.mcp_call.completed"),
        "a successful MCP call must emit a completed outcome event: {delta}"
    );
    assert!(
        !delta.contains("event: response.mcp_call.failed"),
        "a successful MCP call must not emit a failed outcome event: {delta}"
    );
    let added = delta.find("event: response.output_item.added").unwrap();
    let in_progress = delta.find("event: response.mcp_call.in_progress").unwrap();
    let completed = delta.find("event: response.mcp_call.completed").unwrap();
    let done = delta.find("event: response.output_item.done").unwrap();
    assert!(
        added < in_progress && in_progress < completed && completed < done,
        "progress and outcome events must be ordered added -> in_progress -> completed -> done: {delta}"
    );
    let synthesized_mcp = delta.find("mcp_1").unwrap();
    let resumed_text = delta.find("response.output_text.delta").unwrap();
    assert!(
        synthesized_mcp < resumed_text,
        "synthesized tool activity must precede resumed model output: {delta}"
    );

    let final_message = json!({
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "done"}]
    });
    let mut final_terminal = Some(make_sse_chunk(
        "response.completed",
        &json!({
            "response": {
                "id": "resp_second",
                "status": "completed",
                "output": [final_message.clone()],
                "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}
            },
            "sequence_number": 2
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut final_terminal, false)
        .await
        .unwrap();
    assert!(final_terminal.is_none(), "final terminal should be held until EOS");
    ctx.extensions
        .get_mut::<ResponsesState>()
        .unwrap()
        .accumulated_output
        .push(final_message);
    let mut final_eos = None;
    filter.on_response_body(&mut ctx, &mut final_eos, true).await.unwrap();
    let final_eos = String::from_utf8(final_eos.unwrap().to_vec()).unwrap();
    assert!(
        final_eos.contains("event: response.completed"),
        "final terminal should be emitted: {final_eos}"
    );
    assert!(
        final_eos.contains(r#""id":"resp_first""#),
        "terminal response ID should remain stable: {final_eos}"
    );
    assert!(
        final_eos.contains("mcp_1"),
        "terminal output should contain the accumulated tool result: {final_eos}"
    );
    assert!(
        final_eos.contains("msg_1"),
        "terminal output should contain the final message: {final_eos}"
    );
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.response_object["id"], "resp_first",
        "the persisted response object must use the client-visible logical ID"
    );
    assert_eq!(
        state.response_object["output"].as_array().map(Vec::len),
        Some(3),
        "the persisted response object must contain every logical-stream output item"
    );
}

#[tokio::test]
async fn logical_stream_synthesizes_missing_progress_for_local_and_model_declared_items() {
    // A resumed round carries three prior output items: a web_search_call the
    // model announced with `output_item.added` (but never a progress event), plus
    // an mcp_call and an isolated web_search_call the dispatch filters executed
    // locally. #276 must synthesize the missing tool-specific progress lifecycle
    // for every one of them, while never duplicating the `output_item.added` the
    // model already streamed for the model-declared search.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));

    filter.arm(&mut ctx);

    // Round 0: the model streams a web_search_call as an incremental item.
    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    let web_search_call = json!({
        "type": "web_search_call",
        "id": "ws_model_1",
        "status": "completed",
        "action": {"type": "search", "query": "rust"}
    });
    let mut model_item = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": web_search_call.clone(),
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(&mut ctx, &mut model_item, false).await.unwrap();
    ctx.filter_results
        .entry("openai_web_search_dispatch")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();

    // Resume: the model's web_search_call was upserted in place; a locally
    // executed mcp_call and a web_search_call absent from any upstream stream
    // were appended after it.
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![
        web_search_call,
        json!({"type": "mcp_call", "id": "mcp_local_1"}),
        json!({"type": "web_search_call", "id": "ws_local_2", "status": "completed"}),
    ];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_web_search_dispatch");
    filter.arm(&mut ctx);

    let mut resumed_created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_b", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut resumed_created, false)
        .await
        .unwrap();
    assert!(
        resumed_created.is_none(),
        "resumed lifecycle creation must be suppressed"
    );

    let mut delta = Some(make_sse_chunk(
        "response.output_text.delta",
        &json!({
            "response_id": "resp_b",
            "output_index": 0,
            "content_index": 0,
            "delta": "done",
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(&mut ctx, &mut delta, false).await.unwrap();
    let delta = String::from_utf8(delta.unwrap().to_vec()).unwrap();
    assert!(
        delta.contains("mcp_local_1"),
        "the locally executed MCP call must be synthesized: {delta}"
    );
    assert!(
        delta.contains("ws_local_2"),
        "a web_search_call absent from the upstream stream must be synthesized: {delta}"
    );
    // Only the two fully-local items get a fresh `output_item.added`; the
    // model-declared search reuses the announcement the model already streamed.
    assert_eq!(
        delta.matches("event: response.output_item.added").count(),
        2,
        "only the two fully-local items should get a fresh output_item.added: {delta}"
    );
    // #276 (Finding 1): the model streamed `output_item.added` for ws_model_1 but
    // never its progress events, so the proxy must now fill in that missing
    // progress lifecycle (and a fresh done) rather than dropping it entirely.
    assert!(
        delta.contains("ws_model_1"),
        "a model-declared web_search_call must receive its missing progress lifecycle: {delta}"
    );
    // Both web searches (model-declared + isolated) emit the full leading
    // progress events and a completed outcome; every local item gets a done.
    assert_eq!(
        delta.matches("event: response.web_search_call.in_progress").count(),
        2,
        "both web searches must emit a leading in_progress event: {delta}"
    );
    assert_eq!(
        delta.matches("event: response.web_search_call.searching").count(),
        2,
        "both web searches must emit a searching event: {delta}"
    );
    assert_eq!(
        delta.matches("event: response.web_search_call.completed").count(),
        2,
        "both completed web searches must emit a completed outcome: {delta}"
    );
    assert!(
        delta.contains("event: response.mcp_call.in_progress") && delta.contains("event: response.mcp_call.completed"),
        "the synthesized MCP call must emit its progress and outcome events: {delta}"
    );
    assert_eq!(
        delta.matches("event: response.output_item.done").count(),
        3,
        "every local tool item must receive a fresh output_item.done: {delta}"
    );

    // A second output-bearing event in the same round must not re-flush.
    let mut delta2 = Some(make_sse_chunk(
        "response.output_text.delta",
        &json!({
            "response_id": "resp_b",
            "output_index": 0,
            "content_index": 0,
            "delta": "!",
            "sequence_number": 2
        }),
    ));
    filter.on_response_body(&mut ctx, &mut delta2, false).await.unwrap();
    let delta2 = String::from_utf8(delta2.unwrap().to_vec()).unwrap();
    assert!(
        !delta2.contains("mcp_local_1") && !delta2.contains("ws_local_2") && !delta2.contains("ws_model_1"),
        "local items must be synthesized only once per resumed round: {delta2}"
    );
}

#[tokio::test]
async fn logical_stream_suppresses_malformed_chunk_and_emits_terminal_error() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_first", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    let mut malformed = Some(Bytes::from(
        "event: response.output_text.delta\ndata: {\"response_id\":\"resp_second\",bad}\n\n",
    ));
    filter.on_response_body(&mut ctx, &mut malformed, false).await.unwrap();
    assert!(
        malformed.is_none(),
        "a malformed logical-stream chunk must never bypass normalization"
    );

    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    let eos = String::from_utf8(eos.unwrap().to_vec()).unwrap();
    assert!(
        eos.contains("event: error"),
        "the logical stream should terminate with an SSE error: {eos}"
    );
    assert!(
        !eos.contains("resp_second"),
        "the malformed resumed response identity must not leak downstream: {eos}"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "parse-error streams must not be persisted"
    );
}

#[tokio::test]
async fn logical_stream_rejects_event_type_line_injection() {
    for delimiter in ["\r", "\n", "\r\n"] {
        let filter = make_filter();
        let mut ctx = arm_plain_stream(&filter).await;
        let payload = json!({"type": format!("future{delimiter}data: {{}}{delimiter}{delimiter}event: injected")});
        let mut chunk = Some(Bytes::from(format!("data: {payload}\n\n")));
        filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
        assert!(chunk.is_none(), "unsafe event must not be forwarded");
        let mut eos = None;
        filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
        let output = String::from_utf8(eos.unwrap().to_vec()).unwrap();
        assert!(output.contains("event: error"));
        assert!(!output.contains("injected"));
        assert_eq!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));
    }
}

/// Arm a plain streaming logical-stream context (no hosted tools) for the given
/// filter, then feed a `response.created` opener. Returns the armed context.
async fn arm_plain_stream(filter: &StreamEventsFilter) -> praxis_filter::HttpFilterContext<'static> {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_budget", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();
    ctx
}

fn output_item_added_chunk(index: usize) -> Bytes {
    make_sse_chunk(
        "response.output_item.added",
        &json!({
            "item": {"type": "message", "id": format!("item_{index}"), "content": []},
            "output_index": index,
        }),
    )
}

#[tokio::test]
async fn accumulation_byte_budget_fails_closed_across_chunks() {
    // Each output_item.added frame is individually valid (well under
    // max_buffer_bytes), but their aggregate crosses the byte ceiling: the
    // stream must fail closed once the running total exceeds it (#556).
    let filter = make_filter_from("max_accumulated_bytes: 400");
    let mut ctx = arm_plain_stream(&filter).await;

    let mut failed = false;
    for i in 0..50 {
        let mut chunk = Some(output_item_added_chunk(i));
        filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
        if chunk.is_none() {
            failed = true;
            break;
        }
    }

    assert!(
        failed,
        "aggregate output-item bytes must eventually fail the stream closed"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_parse_error"),
        Some("true"),
        "budget overflow must be recorded as a stream parse error"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "budget-overflow streams must not be persisted"
    );
}

#[test]
fn projected_staged_bytes_sums_only_events_held_behind_a_deferred_opening() {
    // #1767: the pre-loop preflight sizes exactly the events a deferred shell opening
    // would hold, so an overflow fails the chunk closed before any event renders (and
    // commits a delivery milestone).
    use std::collections::BTreeSet;

    use super::client_tools::ClientToolDisposition;
    use crate::openai::sse::responses::ResponsesEvent;

    let shell_added = ResponsesEvent::OutputItemAdded(json!({
        "output_index": 0,
        "item": {"type": "function_call", "id": "fc_sh", "name": "shell", "arguments": ""}
    }));
    let func_added = ResponsesEvent::OutputItemAdded(json!({
        "output_index": 1,
        "item": {"type": "function_call", "id": "fc_l", "name": "lookup", "arguments": ""}
    }));
    let func_delta = ResponsesEvent::FunctionCallArgumentsDelta(json!({
        "output_index": 1, "item_id": "fc_l", "delta": "{}"
    }));
    let events = vec![shell_added, func_added, func_delta];

    // Shell `added` is suppressed (records the deferred opening at index 0); the two
    // index-1 events are held behind it, so their serialized sizes are summed.
    let deferred = vec![
        ClientToolDisposition::Suppress,
        ClientToolDisposition::Passthrough,
        ClientToolDisposition::Passthrough,
    ];
    let expected = events[1].payload().to_string().len() + events[2].payload().to_string().len();
    assert_eq!(
        super::projected_staged_bytes(&BTreeSet::new(), &events, &deferred),
        expected,
        "preflight must size exactly the events held behind the deferred opening"
    );

    // With no opening deferred, nothing is staged and the preflight projects zero.
    let none_deferred = vec![ClientToolDisposition::Passthrough; 3];
    assert_eq!(
        super::projected_staged_bytes(&BTreeSet::new(), &events, &none_deferred),
        0,
        "no deferred opening means no staging and no projected bytes"
    );

    // A synthesized opening carries an owned restored item far larger than its small raw
    // `arguments.done` frame; the retained size must include that payload, not just the
    // raw event, so the ceiling bounds the real memory a deferred opening can retain.
    let big_item = json!({
        "type": "shell_call", "id": "sh_big", "call_id": "x".repeat(4096),
        "action": {"type": "exec", "command": ["pwd"]}, "status": "completed"
    });
    let args_done = ResponsesEvent::FunctionCallArgumentsDone(json!({
        "output_index": 1, "item_id": "fc_big", "name": "shell", "arguments": "{}"
    }));
    let big_disposition = ClientToolDisposition::EmitTypedAdded { item: big_item.clone() };
    let charged = super::staged_event_bytes(&args_done, &big_disposition);
    assert!(
        charged > 4096,
        "staged size must include the owned restored item ({charged} bytes), not just the raw frame"
    );

    // Retype/custom-input dispositions carry owned name/identifier strings the raw frame
    // does not bound (original names are hashed to shorter backend forms); each must be
    // charged so repeated small frames cannot retain far more than the ceiling admits.
    let small_event = ResponsesEvent::FunctionCallArgumentsDone(json!({"output_index": 1, "item_id": "fc"}));
    let retype = ClientToolDisposition::RetypeInPlace {
        item_type: "function_call",
        name: "n".repeat(2048),
        namespace: Some("s".repeat(1024)),
    };
    assert!(
        super::staged_event_bytes(&small_event, &retype) > 3072,
        "RetypeInPlace must charge its owned name and namespace strings"
    );
    let retype_args = ClientToolDisposition::RetypeArgumentsName { name: "n".repeat(2048) };
    assert!(
        super::staged_event_bytes(&small_event, &retype_args) > 2048,
        "RetypeArgumentsName must charge its owned name string"
    );
    let custom_input = ClientToolDisposition::EmitCustomInput {
        key: "k".repeat(512),
        item_id: "i".repeat(512),
        output_index: 1,
        input: "p".repeat(1024),
    };
    assert!(
        super::staged_event_bytes(&small_event, &custom_input) > 2048,
        "EmitCustomInput must charge its owned key, item_id, and input strings"
    );
}

#[tokio::test]
async fn staged_byte_budget_fails_closed_without_committing_delivery() {
    // #1767: events held behind a deferred shell opening are retained, and
    // `output_text` deltas are not accumulation-charged, so only the staging budget
    // bounds them. An overflow must reject the chunk (emit nothing), poison the stream,
    // and stay poisoned — never leaving a delivery milestone for undelivered bytes. The
    // pre-render preflight guarantees the rejection happens before any event renders.
    let filter = make_filter_from("max_accumulated_bytes: 2048");
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    let mut responses = ResponsesState::from_request_body(json!({
        "model": "test-model", "input": "hi", "stream": true
    }));
    responses.client_tool_lowering.insert(
        "shell".to_owned(),
        LoweredClientTool {
            original_name: "shell".to_owned(),
            namespace: None,
            restore: ClientToolRestore::Shell,
            format: CustomInputFormat::Text,
        },
    );
    ctx.extensions.insert(responses);
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({"response": {"id": "resp_staged", "status": "in_progress", "output": []}, "sequence_number": 0}),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    // The shell opening at index 0 is deferred (suppressed → pending opening).
    let mut shell_added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "id": "fc_sh", "call_id": "call_sh", "name": "shell", "arguments": ""}
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut shell_added, false)
        .await
        .unwrap();

    // A later message opens and is held behind the deferred shell (staged, not rejected).
    let mut msg_added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({"output_index": 1, "item": {"type": "message", "id": "msg_1", "role": "assistant", "content": []}}),
    ));
    filter.on_response_body(&mut ctx, &mut msg_added, false).await.unwrap();
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_parse_error"),
        None,
        "a staged (held) event must not poison the stream"
    );

    // The emission sequence before the overflow chunk; rendering any event advances it.
    let seq_before = ctx
        .extensions
        .get::<ResponsesState>()
        .expect("responses state")
        .logical_stream_sequence;

    // Co-batch a renderable snapshot event (which, if rendered, would advance the
    // sequence counter and flush any pending local-tool milestones) *ahead of* a large
    // text delta that overflows the staging budget, in ONE chunk. The pre-render
    // preflight must reject the whole chunk before the snapshot renders, so a rejected
    // chunk commits no delivery milestone — the sequence counter stays put.
    let mut combined = Vec::new();
    combined.extend_from_slice(&make_sse_chunk(
        "response.in_progress",
        &json!({"response": {"id": "resp_staged", "status": "in_progress", "output": []}, "sequence_number": 9}),
    ));
    combined.extend_from_slice(&make_sse_chunk(
        "response.output_text.delta",
        &json!({"output_index": 1, "item_id": "msg_1", "content_index": 0, "delta": "x".repeat(4096)}),
    ));
    let mut overflow = Some(Bytes::from(combined));
    filter.on_response_body(&mut ctx, &mut overflow, false).await.unwrap();
    assert!(overflow.is_none(), "the staged-overflow chunk must emit nothing");
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_parse_error"),
        Some("true"),
        "staged-byte overflow must poison the stream"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "overflowed streams must not be persisted"
    );
    assert_eq!(
        ctx.extensions
            .get::<ResponsesState>()
            .expect("responses state")
            .logical_stream_sequence,
        seq_before,
        "a rejected chunk must render nothing (and commit no milestone) before the overflow is detected"
    );

    // The poison is sticky: a later chunk is dropped too.
    let mut later = Some(make_sse_chunk(
        "response.output_item.done",
        &json!({
            "output_index": 1,
            "item": {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": []}
        }),
    ));
    filter.on_response_body(&mut ctx, &mut later, false).await.unwrap();
    assert!(later.is_none(), "a poisoned stream must drop subsequent chunks");
}

#[tokio::test]
async fn accumulation_item_count_budget_fails_closed() {
    // The item-count dimension trips independently of the byte ceiling: with a
    // generous byte cap, the third output item exceeds max_output_items: 2.
    let filter = make_filter_from("max_output_items: 2\nmax_accumulated_bytes: 67108864");
    let mut ctx = arm_plain_stream(&filter).await;

    for i in 0..2 {
        let mut chunk = Some(output_item_added_chunk(i));
        filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
        assert!(chunk.is_some(), "items within the count cap must pass through");
    }

    let mut overflow = Some(output_item_added_chunk(2));
    filter.on_response_body(&mut ctx, &mut overflow, false).await.unwrap();
    assert!(overflow.is_none(), "the item past the count cap must fail closed");
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "count-overflow streams must not be persisted"
    );
}

#[tokio::test]
async fn accumulation_budget_poisons_subsequent_terminal() {
    // Once tripped, the budget stays tripped: a later terminal event (which is
    // itself not charged) must not resurrect the stream and commit a success,
    // so the store never persists a poisoned response.
    let filter = make_filter_from("max_output_items: 1\nmax_accumulated_bytes: 67108864");
    let mut ctx = arm_plain_stream(&filter).await;

    let mut first = Some(output_item_added_chunk(0));
    filter.on_response_body(&mut ctx, &mut first, false).await.unwrap();
    assert!(first.is_some(), "the first item is within the count cap");

    let mut second = Some(output_item_added_chunk(1));
    filter.on_response_body(&mut ctx, &mut second, false).await.unwrap();
    assert!(second.is_none(), "the second item overflows the count cap");

    let mut completed = Some(make_sse_chunk(
        "response.completed",
        &json!({
            "response": {"id": "resp_budget", "status": "completed", "output": []},
            "sequence_number": 5
        }),
    ));
    filter.on_response_body(&mut ctx, &mut completed, false).await.unwrap();
    assert!(
        completed.is_none(),
        "a terminal event after budget overflow must stay suppressed"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "a poisoned stream must not be persisted even after a terminal event"
    );
}

/// A `response.web_search_call.in_progress` local-tool progress frame carrying a
/// distinct `item_id`. Each grows `emitted_output_items` via
/// `record_model_output_item`, so each must be charged against the byte budget.
fn web_search_progress_chunk(index: usize) -> Bytes {
    make_sse_chunk(
        "response.web_search_call.in_progress",
        &json!({"item_id": format!("ws_{index:06}"), "output_index": index}),
    )
}

/// A `response.function_call_arguments.delta` frame for a distinct tool call. The
/// per-call argument buffer is capped individually, but the number of distinct
/// keys is bounded only by the aggregate byte budget.
fn function_call_delta_chunk(index: usize) -> Bytes {
    make_sse_chunk(
        "response.function_call_arguments.delta",
        &json!({"item_id": format!("fc_{index:06}"), "output_index": index, "delta": "{\"q\":\"x\"}"}),
    )
}

/// A `response.output_item.done` frame that finalizes a fresh item (no prior
/// `output_item.added`), exercising the append branch of `handle_output_item_done`.
fn output_item_done_chunk(index: usize) -> Bytes {
    make_sse_chunk(
        "response.output_item.done",
        &json!({
            "item": {"type": "message", "id": format!("done_{index}"), "content": []},
            "output_index": index,
        }),
    )
}

#[tokio::test]
async fn accumulation_charges_local_tool_progress_events() {
    // Local-tool progress events (`response.web_search_call.*` etc.) grow the
    // `emitted_output_items` map without pushing an output item, so before the
    // charge they escaped the aggregate ceiling entirely. Each must now count
    // against the byte budget so distinct `item_id`s cannot exhaust memory (#556).
    let filter = make_filter_from("max_accumulated_bytes: 400");
    let mut ctx = arm_plain_stream(&filter).await;

    let mut failed = false;
    for i in 0..50 {
        let mut chunk = Some(web_search_progress_chunk(i));
        filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
        if chunk.is_none() {
            failed = true;
            break;
        }
    }

    assert!(
        failed,
        "aggregate local-tool progress bytes must eventually fail the stream closed"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_parse_error"),
        Some("true"),
        "budget overflow must be recorded as a stream parse error"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "budget-overflow streams must not be persisted"
    );
}

#[tokio::test]
async fn accumulation_charges_tool_call_argument_bytes() {
    // The tool-call argument accumulator — the dimension #556 named as the core
    // vuln, whose key count was unbounded — is charged through the same byte
    // budget: many distinct function-call deltas must fail the stream closed.
    let filter = make_filter_from("max_accumulated_bytes: 400");
    let mut ctx = arm_plain_stream(&filter).await;

    let mut failed = false;
    for i in 0..50 {
        let mut chunk = Some(function_call_delta_chunk(i));
        filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
        if chunk.is_none() {
            failed = true;
            break;
        }
    }

    assert!(failed, "aggregate tool-call argument bytes must fail the stream closed");
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "tool-call budget overflow streams must not be persisted"
    );
}

#[tokio::test]
async fn accumulation_count_charges_output_item_done() {
    // `output_item.done` can append a brand-new item (no prior `added`), so it
    // must bump the item counter too; a done-only stream cannot bypass the count
    // cap. With a generous byte cap, the third done item trips max_output_items: 2.
    let filter = make_filter_from("max_output_items: 2\nmax_accumulated_bytes: 67108864");
    let mut ctx = arm_plain_stream(&filter).await;

    for i in 0..2 {
        let mut chunk = Some(output_item_done_chunk(i));
        filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
        assert!(chunk.is_some(), "done items within the count cap must pass through");
    }

    let mut overflow = Some(output_item_done_chunk(2));
    filter.on_response_body(&mut ctx, &mut overflow, false).await.unwrap();
    assert!(overflow.is_none(), "the done item past the count cap must fail closed");
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "count-overflow streams must not be persisted"
    );
}

#[test]
fn default_budget_is_mandatory() {
    // #556 requires the aggregate budget to apply even when unconfigured. A filter
    // built from empty config must carry the default 64 MiB / 100,000 caps, not an
    // unbounded (opt-in) ceiling.
    let filter = make_filter();
    assert_eq!(
        filter.max_accumulated_bytes,
        64 * 1024 * 1024,
        "omitted max_accumulated_bytes must default to the mandatory 64 MiB ceiling"
    );
    assert_eq!(
        filter.max_output_items, 100_000,
        "omitted max_output_items must default to the mandatory 100,000 cap"
    );
}

#[tokio::test]
async fn accumulation_count_dedups_added_done_pair() {
    // A canonical `output_item.added` -> `output_item.done` pair for the SAME item
    // is one retained output item, not two. The count derives from the retained
    // output (which `done` replaces in place), so a matched pair must not trip
    // `max_output_items: 1`. Regression for the per-envelope double count, where
    // `added` and `done` each bumped a separate counter (#556 review finding 3).
    let filter = make_filter_from("max_output_items: 1\nmax_accumulated_bytes: 67108864");
    let mut ctx = arm_plain_stream(&filter).await;

    let mut added = Some(output_item_added_chunk(0));
    filter.on_response_body(&mut ctx, &mut added, false).await.unwrap();
    assert!(added.is_some(), "the added envelope is the single retained item");

    // Same id and output_index: `done` replaces the item in place, so the retained
    // count stays at one.
    let mut done = Some(make_sse_chunk(
        "response.output_item.done",
        &json!({
            "item": {"type": "message", "id": "item_0", "content": []},
            "output_index": 0,
        }),
    ));
    filter.on_response_body(&mut ctx, &mut done, false).await.unwrap();
    assert!(
        done.is_some(),
        "a matched added/done pair is one item and must not trip the count cap"
    );
    assert_ne!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "a canonical added/done pair must not fail the stream closed"
    );
}

#[tokio::test]
async fn unknown_function_call_id_does_not_mutate_item_at_supplied_index() {
    let filter = make_filter_from("max_accumulated_bytes: 65536");
    let mut ctx = arm_plain_stream(&filter).await;
    let mut added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "item": {"type": "function_call", "id": "fc_known", "name": "lookup", "arguments": "", "status": "in_progress"},
            "output_index": 0,
        }),
    ));
    filter.on_response_body(&mut ctx, &mut added, false).await.unwrap();

    let mut done = Some(make_sse_chunk(
        "response.function_call_arguments.done",
        &json!({"item_id": "fc_unknown", "output_index": 0, "arguments": "wrong"}),
    ));
    filter.on_response_body(&mut ctx, &mut done, false).await.unwrap();
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.output_items()[0]["arguments"], "");
    assert_eq!(state.output_items()[0]["status"], "in_progress");
}

#[tokio::test]
async fn repeated_function_call_done_reuses_one_output_item() {
    let filter = make_filter_from("max_accumulated_bytes: 65536");
    let mut ctx = arm_plain_stream(&filter).await;
    let mut added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "item": {"type": "function_call", "name": "n".repeat(5000), "arguments": "", "status": "in_progress"},
            "output_index": 0,
        }),
    ));
    filter.on_response_body(&mut ctx, &mut added, false).await.unwrap();
    assert!(added.is_some());

    for _ in 0..50 {
        let mut done = Some(make_sse_chunk(
            "response.function_call_arguments.done",
            &json!({"output_index": 0, "arguments": "{}"}),
        ));
        filter.on_response_body(&mut ctx, &mut done, false).await.unwrap();
        assert!(
            done.is_some(),
            "repeated completion must not clone the full output item"
        );
    }
    assert_ne!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.output_items().len(), 1);
    assert!(
        state.tool_calls.is_empty(),
        "dispatch is selected after the round moves to accumulated output"
    );
}

#[tokio::test]
async fn coalesced_function_call_done_reuses_one_output_item() {
    let filter = make_filter_from("max_accumulated_bytes: 65536");
    let mut ctx = arm_plain_stream(&filter).await;
    let mut coalesced = Vec::new();
    coalesced.extend_from_slice(&make_sse_chunk(
        "response.output_item.added",
        &json!({
            "item": {"type": "function_call", "name": "n".repeat(5000), "arguments": "", "status": "in_progress"},
            "output_index": 0,
        }),
    ));
    for _ in 0..50 {
        coalesced.extend_from_slice(&make_sse_chunk(
            "response.function_call_arguments.done",
            &json!({"output_index": 0, "arguments": "{}"}),
        ));
    }
    let mut chunk = Some(Bytes::from(coalesced));
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
    assert!(chunk.is_some(), "a coalesced batch must retain one completed item");
    assert_ne!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.output_items().len(), 1);
}

#[tokio::test]
async fn mismatched_announced_index_still_updates_the_real_output_item() {
    let filter = make_filter_from("max_accumulated_bytes: 65536");
    let mut ctx = arm_plain_stream(&filter).await;
    let mut coalesced = Vec::new();
    coalesced.extend_from_slice(&make_sse_chunk(
        "response.output_item.added",
        &json!({
            "item": {"type": "function_call", "name": "n".repeat(5000), "arguments": "", "status": "in_progress"},
            "output_index": 7,
        }),
    ));
    for _ in 0..50 {
        coalesced.extend_from_slice(&make_sse_chunk(
            "response.function_call_arguments.done",
            &json!({"output_index": 0, "arguments": "{}"}),
        ));
    }
    let mut chunk = Some(Bytes::from(coalesced));
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
    assert!(chunk.is_some());
    assert_ne!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.output_items().len(), 1);
    assert_eq!(state.output_items()[0]["arguments"], "{}");
}

#[tokio::test]
async fn accumulation_argument_done_without_item_is_incremental() {
    // Finding 2 (#556 re-review): the clone charge must not rescan the parsed-event
    // history for every completion. A coalesced chunk of many
    // `function_call_arguments.done` events with NO matching output item was the
    // O(N^2) worst case the old rescan hit (~1.9s for 60k events). Charging the clone
    // at commit makes each done O(1): it finds no item, clones nothing, and charges
    // nothing. A large such chunk must be processed without spurious overflow and
    // without retaining any tool call.
    let filter = make_filter_from("max_accumulated_bytes: 67108864\nmax_events: 100000");
    let mut ctx = arm_plain_stream(&filter).await;

    let mut coalesced = Vec::new();
    for _ in 0..20_000 {
        coalesced.extend_from_slice(&make_sse_chunk(
            "response.function_call_arguments.done",
            &json!({"output_index": 0, "arguments": "{}"}),
        ));
    }

    let mut chunk = Some(Bytes::from(coalesced));
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();

    // No matching output item ever existed, so nothing was cloned or charged as a
    // clone and the stream is not failed closed.
    assert_ne!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "dones without a matching output item must not spuriously overflow the byte budget"
    );
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.tool_calls.is_empty(),
        "a done with no matching output item must retain no tool call"
    );
}

#[tokio::test]
async fn count_overflow_rejects_before_recording_local_tool_milestone() {
    // A chunk that overflows the item cap must fail closed *before* recording any
    // delivery milestone: otherwise a local tool whose progress streamed earlier in
    // the same chunk leaves a committed milestone that EOS recovery trusts, dropping
    // the executed tool from the client-visible stream. The count guard now runs
    // between accumulation and milestone recording (#556 review finding).
    let filter = make_filter_from("max_output_items: 1\nmax_accumulated_bytes: 67108864");
    let mut ctx = arm_plain_stream(&filter).await;

    // Round-0 item fills the single-item cap.
    let mut first = Some(output_item_added_chunk(0));
    filter.on_response_body(&mut ctx, &mut first, false).await.unwrap();
    assert!(first.is_some(), "the first item is within the count cap");

    // One chunk: a local-tool progress frame (which would record a milestone for
    // its `item_id`) followed by an `output_item.added` that overflows the count
    // cap. The whole chunk must be rejected atomically.
    let mut combined = Vec::new();
    combined.extend_from_slice(&web_search_progress_chunk(1));
    combined.extend_from_slice(&output_item_added_chunk(1));
    let mut chunk = Some(Bytes::from(combined));
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
    assert!(chunk.is_none(), "the overflowing chunk must fail closed");
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "a count-overflow chunk must not be persisted"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        !state.emitted_output_items.contains_key("ws_000001"),
        "no local-tool milestone may be recorded for a chunk rejected on count overflow"
    );
}

#[tokio::test]
async fn accumulation_byte_budget_spans_irr_rounds() {
    // The aggregate byte budget is request-wide: bytes charged in an earlier IRR
    // round persist across the per-round re-arm, so a later round cannot reset the
    // counter and accumulate unbounded state while no single round trips the cap.
    // Regression for the per-round reset (#556 review finding 1).

    // Measure what one output item charges so the cap can admit two items but
    // reject the third, independent of the exact wire size.
    let probe = make_filter_from("max_accumulated_bytes: 67108864");
    let mut probe_ctx = arm_plain_stream(&probe).await;
    let mut probe_chunk = Some(output_item_added_chunk(0));
    probe
        .on_response_body(&mut probe_ctx, &mut probe_chunk, false)
        .await
        .unwrap();
    let per_item = probe_ctx
        .extensions
        .get::<ResponsesState>()
        .unwrap()
        .stream_accumulated_bytes;
    assert!(per_item > 1, "streaming an output item must charge the byte budget");

    // Two items fit; the third does not (2*per_item <= cap < 3*per_item).
    let cap = per_item * 2 + 1;
    let filter = make_filter_from(&format!("max_accumulated_bytes: {cap}"));
    let mut ctx = arm_plain_stream(&filter).await;

    for i in 0..2 {
        let mut chunk = Some(output_item_added_chunk(i));
        filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
        assert!(chunk.is_some(), "round-0 items stay under the aggregate cap");
    }

    // Re-arm as the IRR runner would before the next round's request phase. A
    // per-round counter would reset to zero here; the request-wide one must not.
    filter.arm(&mut ctx);
    assert_eq!(
        ctx.extensions.get::<ResponsesState>().unwrap().stream_accumulated_bytes,
        per_item * 2,
        "the request-wide byte budget must survive the per-round re-arm"
    );

    // Round 1: one more item crosses the cap because round-0 bytes still count.
    let mut overflow = Some(output_item_added_chunk(2));
    filter.on_response_body(&mut ctx, &mut overflow, false).await.unwrap();
    assert!(
        overflow.is_none(),
        "bytes charged in round 0 must carry into round 1 and fail the stream closed"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "a stream that overflows the request-wide byte budget must not be persisted"
    );
}

#[tokio::test]
async fn accumulation_terminal_snapshot_charged_against_byte_budget() {
    // A terminal `response.completed` snapshots the full accumulated output plus
    // usage into `response_object` and is retained again as the deferred terminal,
    // so a terminal frame that alone exceeds the byte ceiling must fail closed
    // rather than slip through just because it fits `max_buffer_bytes`. Regression
    // for the uncharged terminal snapshot (#556 review finding 2).
    let filter = make_filter_from("max_accumulated_bytes: 500\nmax_output_items: 100000");
    let mut ctx = arm_plain_stream(&filter).await;

    let big_text = "x".repeat(2000);
    let mut completed = Some(make_sse_chunk(
        "response.completed",
        &json!({
            "response": {
                "id": "resp_big_terminal",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "id": "m1",
                    "content": [{"type": "output_text", "text": big_text}]
                }]
            },
            "sequence_number": 9
        }),
    ));
    filter.on_response_body(&mut ctx, &mut completed, false).await.unwrap();
    assert!(
        completed.is_none(),
        "a terminal snapshot larger than the byte ceiling must fail the stream closed"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_parse_error"),
        Some("true"),
        "an over-cap terminal snapshot must be recorded as a stream parse error"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "an over-cap terminal snapshot must not be persisted"
    );
}

/// Record execution provenance for every item currently in `accumulated_output`,
/// mirroring what a dispatch filter (`openai_mcp_connector`, `openai_web_search_dispatch`)
/// records when it actually executes a tool. Tests that seed `accumulated_output`
/// with genuinely executed items call this so synthesis is not suppressed by the
/// provenance gate; the fabricated-lifecycle regression test deliberately does
/// not, leaving its ghost placeholder unrecorded.
fn mark_accumulated_output_executed(state: &mut ResponsesState) {
    let executed: Vec<String> = state
        .accumulated_output
        .iter()
        .filter_map(|item| item.get("id").and_then(serde_json::Value::as_str))
        .map(str::to_owned)
        .collect();
    state.locally_executed_output_items.extend(executed);
}

/// Arm a logical-stream filter, run a bare round 0 that hands off to a dispatch
/// loop, then stage `accumulated` for a resumed round 1. Returns the armed
/// filter and context positioned to process round 1 response events.
async fn arm_resumed_round_with_accumulated(
    loop_filter: &'static str,
    accumulated: Vec<serde_json::Value>,
) -> (StreamEventsFilter, praxis_filter::HttpFilterContext<'static>) {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();
    ctx.filter_results
        .entry(loop_filter)
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();

    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = accumulated;
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove(loop_filter);
    filter.arm(&mut ctx);

    (filter, ctx)
}

/// Drive one resumed model text delta and return the normalized SSE it produced.
async fn resumed_text_delta(filter: &dyn HttpFilter, ctx: &mut praxis_filter::HttpFilterContext<'_>) -> String {
    let mut resumed_created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_b", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(ctx, &mut resumed_created, false).await.unwrap();
    let mut delta = Some(make_sse_chunk(
        "response.output_text.delta",
        &json!({
            "response_id": "resp_b",
            "output_index": 0,
            "content_index": 0,
            "delta": "x",
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(ctx, &mut delta, false).await.unwrap();
    String::from_utf8(delta.unwrap().to_vec()).unwrap()
}

#[tokio::test]
async fn logical_stream_failed_mcp_call_emits_failed_outcome_event() {
    // #276: a locally executed MCP call that carries an `error` must surface a
    // `response.mcp_call.failed` outcome event, never a `completed` one.
    let (filter, mut ctx) = arm_resumed_round_with_accumulated(
        "openai_mcp_connector",
        vec![json!({
            "type": "mcp_call",
            "id": "mcp_fail_1",
            "error": "connection refused",
        })],
    )
    .await;

    let delta = resumed_text_delta(&filter, &mut ctx).await;
    assert!(
        delta.contains("event: response.mcp_call.in_progress"),
        "a failed MCP call still emits an in_progress event first: {delta}"
    );
    assert!(
        delta.contains("event: response.mcp_call.failed"),
        "an MCP call carrying an error must emit a failed outcome event: {delta}"
    );
    assert!(
        !delta.contains("event: response.mcp_call.completed"),
        "a failed MCP call must not emit a completed outcome event: {delta}"
    );
    let added = delta.find("event: response.output_item.added").unwrap();
    let failed = delta.find("event: response.mcp_call.failed").unwrap();
    let done = delta.find("event: response.output_item.done").unwrap();
    assert!(
        added < failed && failed < done,
        "outcome must be ordered added -> failed -> done: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_successful_mcp_list_tools_emits_lifecycle_events() {
    // Locally generated deferred listings must surface as incremental
    // added / in_progress / completed / done events, not only the final
    // response snapshot.
    let (filter, mut ctx) = arm_resumed_round_with_accumulated(
        "openai_mcp_connector",
        vec![json!({
            "type": "mcp_list_tools",
            "id": "mcpl_1",
            "server_label": "weather",
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        })],
    )
    .await;

    let delta = resumed_text_delta(&filter, &mut ctx).await;
    assert!(
        delta.contains("event: response.output_item.added") && delta.contains("event: response.output_item.done"),
        "a locally generated listing must surface as incremental output-item events: {delta}"
    );
    assert!(
        delta.contains("event: response.mcp_list_tools.in_progress"),
        "a successful listing must emit an in_progress progress event: {delta}"
    );
    assert!(
        delta.contains("event: response.mcp_list_tools.completed"),
        "a successful listing must emit a completed outcome event: {delta}"
    );
    assert!(
        !delta.contains("event: response.mcp_list_tools.failed"),
        "a successful listing must not emit a failed outcome event: {delta}"
    );
    let added = delta.find("event: response.output_item.added").unwrap();
    let in_progress = delta.find("event: response.mcp_list_tools.in_progress").unwrap();
    let completed = delta.find("event: response.mcp_list_tools.completed").unwrap();
    let done = delta.find("event: response.output_item.done").unwrap();
    assert!(
        added < in_progress && in_progress < completed && completed < done,
        "listing lifecycle must be ordered added -> in_progress -> completed -> done: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_flushes_index_zero_local_item_on_iteration_zero_resume() {
    // Regression (PR #1029, Finding #2): an MCP approval resume executes the
    // approved tool during `on_request_body`, before any inference round, leaving
    // the local `mcp_call` at `accumulated_output[0]` with `iteration` still 0. The
    // resumed model stream must announce that index-0 item ahead of the model's own
    // output (shifted to index 1); the earlier flush gate only fired at
    // `iteration > 0`, so index 0 was never announced and a client stream
    // accumulator saw index 1 with no index 0 and panicked.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));

    // The approved MCP call the dispatch filter executed at request time, before
    // the first inference round: index 0 in accumulated_output, iteration still 0.
    {
        let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
        state.accumulated_output = vec![json!({"type": "mcp_call", "id": "mcp_resumed_0"})];
        mark_accumulated_output_executed(state);
        assert_eq!(
            state.iteration, 0,
            "an approval resume runs its first model round at iteration 0"
        );
    }

    // arm() captures output_index_offset = 1 from the pre-seeded accumulated_output.
    // Unit tests cannot construct the IRR-owned `IterationState`; arm directly
    // after setting up the state that would enter the step.
    filter.arm(&mut ctx);

    // The first (and only) logical response.created must be forwarded — unlike a
    // resumed round at iteration > 0, iteration 0 has no earlier lifecycle to dedup.
    // The local item must NOT be flushed ahead of it.
    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_resume", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();
    let created = String::from_utf8(created.unwrap().to_vec()).unwrap();
    assert!(
        created.contains("event: response.created"),
        "the first lifecycle creation must reach the client at iteration 0: {created}"
    );
    assert!(
        !created.contains("mcp_resumed_0"),
        "the local item must be announced after response.created, not before it: {created}"
    );

    // The model's first content event carries output_index 0 in its own stream; it
    // must be shifted to index 1, with the index-0 mcp_call announced ahead of it.
    let mut delta = Some(make_sse_chunk(
        "response.output_text.delta",
        &json!({
            "response_id": "resp_resume",
            "output_index": 0,
            "content_index": 0,
            "delta": "x",
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(&mut ctx, &mut delta, false).await.unwrap();
    let delta = String::from_utf8(delta.unwrap().to_vec()).unwrap();

    assert!(
        delta.contains("event: response.output_item.added") && delta.contains("mcp_resumed_0"),
        "the index-0 local mcp_call must be synthesized on the resumed stream: {delta}"
    );
    assert!(
        delta.contains("event: response.mcp_call.in_progress") && delta.contains("event: response.mcp_call.completed"),
        "the synthesized MCP call must carry its progress lifecycle: {delta}"
    );
    let local_item = delta.find(r#""output_index":0"#).unwrap();
    let model_output = delta.find(r#""output_index":1"#).unwrap();
    assert!(
        local_item < model_output,
        "the index-0 local item must precede the model output shifted to index 1: {delta}"
    );
}

#[test]
fn is_local_tool_item_recognizes_mcp_list_tools() {
    // #1022: a successful discovery listing seeded by `openai_mcp_connector` is a
    // locally generated item the model backend never streams, so the logical stream
    // must own its lifecycle synthesis.
    assert!(
        super::is_local_tool_item(&json!({"type": "mcp_list_tools", "id": "mcpl_1"})),
        "mcp_list_tools must be treated as a locally generated tool item"
    );
    assert!(
        !super::is_local_tool_item(&json!({"type": "message", "id": "msg_1"})),
        "model message output is not a local tool item"
    );
}

#[test]
fn expected_phase_events_covers_mcp_list_tools() {
    // #1022: a successful discovery item owes exactly in_progress then completed;
    // failure takes the separate `mcp_list_tools.failed` path in
    // `openai_mcp_connector` (#320) and never reaches synthesis here.
    let item = json!({"type": "mcp_list_tools", "id": "mcpl_1", "error": null});
    assert_eq!(
        super::expected_phase_events(&item),
        vec![
            "response.mcp_list_tools.in_progress",
            "response.mcp_list_tools.completed",
        ],
        "mcp_list_tools progresses in_progress -> completed"
    );
}

#[tokio::test]
async fn logical_stream_synthesizes_mcp_list_tools_discovery_lifecycle_at_iteration_zero() {
    // #1022: `openai_mcp_connector` resolves the MCP `tools/list` during
    // `on_request_body`, before any inference round, seeding one `mcp_list_tools`
    // item at `accumulated_output[0]` with `iteration` still 0. The logical stream
    // must synthesize its full lifecycle — output_item.added ->
    // mcp_list_tools.in_progress -> mcp_list_tools.completed -> output_item.done —
    // ahead of the model output (shifted to index 1).
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));

    // The discovery listing the resolve filter seeded at request time: index 0 in
    // accumulated_output, iteration still 0, recorded as locally executed.
    {
        let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
        state.accumulated_output = vec![json!({
            "type": "mcp_list_tools",
            "id": "mcpl_0",
            "server_label": "weather",
            "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
            "error": null,
        })];
        mark_accumulated_output_executed(state);
        assert_eq!(state.iteration, 0, "discovery resolves before the first model round");
    }

    // arm() captures output_index_offset = 1 from the pre-seeded accumulated_output.
    filter.arm(&mut ctx);

    // The discovery item must be announced after response.created, not before it.
    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_discovery", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();
    let created = String::from_utf8(created.unwrap().to_vec()).unwrap();
    assert!(
        created.contains("event: response.created") && !created.contains("mcpl_0"),
        "the discovery item must be announced after response.created, not before it: {created}"
    );

    // The model's first content event carries output_index 0 in its own stream and
    // must be shifted to index 1, with the index-0 discovery item ahead of it.
    let mut delta = Some(make_sse_chunk(
        "response.output_text.delta",
        &json!({
            "response_id": "resp_discovery",
            "output_index": 0,
            "content_index": 0,
            "delta": "x",
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(&mut ctx, &mut delta, false).await.unwrap();
    let delta = String::from_utf8(delta.unwrap().to_vec()).unwrap();

    // The full canonical discovery lifecycle must be synthesized, in order.
    let added = delta
        .find("event: response.output_item.added")
        .expect("output_item.added synthesized");
    let in_progress = delta
        .find("event: response.mcp_list_tools.in_progress")
        .expect("mcp_list_tools.in_progress synthesized");
    let completed = delta
        .find("event: response.mcp_list_tools.completed")
        .expect("mcp_list_tools.completed synthesized");
    let done = delta
        .find("event: response.output_item.done")
        .expect("output_item.done synthesized");
    assert!(
        added < in_progress && in_progress < completed && completed < done,
        "events must be ordered added -> in_progress -> completed -> done: {delta}"
    );
    assert!(
        delta.contains("mcpl_0") && delta.contains(r#""server_label":"weather""#),
        "the synthesized item must carry the discovery listing: {delta}"
    );
    assert!(
        !delta.contains("event: response.mcp_list_tools.failed"),
        "a successful discovery must not emit a failed event: {delta}"
    );

    // The discovery item occupies index 0; the model output is shifted to index 1.
    let local_item = delta.find(r#""output_index":0"#).unwrap();
    let model_output = delta.find(r#""output_index":1"#).unwrap();
    assert!(
        local_item < model_output,
        "the index-0 discovery item must precede the model output at index 1: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_forwards_backend_native_mcp_list_tools_lifecycle() {
    // #1022 regression: a *deferred* MCP entry (`defer_loading: true`, or one lacking a
    // `server_url`) is passed through unresolved by `openai_mcp_connector`, so the
    // model backend performs `tools/list` itself and natively streams the discovery
    // lifecycle for an `mcp_list_tools` item that was NEVER seeded locally (its id is
    // absent from `locally_executed_output_items`). The logical stream must forward the
    // backend's real lifecycle untouched — its terminal `response.output_item.done` in
    // particular must not be suppressed as premature — and must not synthesize a
    // duplicate lifecycle. Before recognizing `response.mcp_list_tools.*` as an in-band
    // progress event, the completed phase went unrecorded, so `is_premature_local_tool_done`
    // dropped the native `done` and left the client with an unterminated output item.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));

    // Deferred passthrough: the backend resolves the listing, so nothing is seeded
    // locally — accumulated_output is empty and no id is recorded as locally executed.
    {
        let state = ctx.extensions.get::<ResponsesState>().unwrap();
        assert!(state.accumulated_output.is_empty(), "no locally seeded listing");
        assert!(
            state.locally_executed_output_items.is_empty(),
            "the native listing id is not recorded as locally executed"
        );
    }

    // arm() captures output_index_offset = 0 (nothing pre-seeded).
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_native", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    let listing = json!({
        "id": "mcpl_native",
        "type": "mcp_list_tools",
        "server_label": "weather",
        "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        "error": null,
    });

    // The backend natively streams the full discovery lifecycle in canonical order.
    let native_events = [
        (
            "response.output_item.added",
            json!({"output_index": 0, "item": listing.clone(), "sequence_number": 1}),
        ),
        (
            "response.mcp_list_tools.in_progress",
            json!({"output_index": 0, "item_id": "mcpl_native", "sequence_number": 2}),
        ),
        (
            "response.mcp_list_tools.completed",
            json!({"output_index": 0, "item_id": "mcpl_native", "sequence_number": 3}),
        ),
        (
            "response.output_item.done",
            json!({"output_index": 0, "item": listing, "sequence_number": 4}),
        ),
    ];
    let mut forwarded = String::new();
    for (event_type, payload) in native_events {
        let mut chunk = Some(make_sse_chunk(event_type, &payload));
        filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
        if let Some(bytes) = chunk {
            forwarded.push_str(core::str::from_utf8(&bytes).unwrap());
        }
    }

    // The backend's real terminal done must be forwarded, not suppressed as premature.
    assert_eq!(
        forwarded.matches("event: response.output_item.done").count(),
        1,
        "the backend-native output_item.done must be forwarded exactly once, not suppressed: {forwarded}"
    );
    // No synthesized duplicate: the item is not locally executed, so the flush skips it.
    assert_eq!(
        forwarded.matches("event: response.output_item.added").count(),
        1,
        "no duplicate output_item.added synthesized for a backend-native listing: {forwarded}"
    );
    assert!(
        forwarded.contains("event: response.mcp_list_tools.in_progress")
            && forwarded.contains("event: response.mcp_list_tools.completed"),
        "the backend's native progress events must pass through: {forwarded}"
    );
}

#[tokio::test]
async fn logical_stream_forwards_backend_native_mcp_list_tools_failed_lifecycle() {
    // #1022 regression (failure counterpart): a deferred MCP entry the backend
    // resolves natively can also *fail* its `tools/list`, streaming
    // `response.mcp_list_tools.failed` on an item carrying a non-null `error`. The
    // listing lacks local provenance (its id is absent from
    // `locally_executed_output_items`), so no synthesized finalizer can replace a
    // dropped `done`. `expected_phase_events` must select the `failed` terminal
    // phase from the item's error — mirroring `mcp_call` — so the backend's real
    // `output_item.done` is forwarded, not suppressed as premature. Before this,
    // the expected terminal was always `completed`, which a failed stream never
    // reaches, so the real `done` was dropped and the item left unterminated.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));

    // Deferred passthrough: the backend resolves the listing, so nothing is seeded
    // locally — accumulated_output is empty and no id is recorded as locally executed.
    {
        let state = ctx.extensions.get::<ResponsesState>().unwrap();
        assert!(state.accumulated_output.is_empty(), "no locally seeded listing");
        assert!(
            state.locally_executed_output_items.is_empty(),
            "the native listing id is not recorded as locally executed"
        );
    }

    // arm() captures output_index_offset = 0 (nothing pre-seeded).
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_native_fail", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    // The failed listing surfaces a non-null `error` on the item, as the backend does.
    let listing = json!({
        "id": "mcpl_native_fail",
        "type": "mcp_list_tools",
        "server_label": "weather",
        "tools": [],
        "error": {"type": "mcp_error", "message": "tools/list failed"},
    });

    // The backend natively streams the full discovery lifecycle, terminating in failed.
    let native_events = [
        (
            "response.output_item.added",
            json!({"output_index": 0, "item": listing.clone(), "sequence_number": 1}),
        ),
        (
            "response.mcp_list_tools.in_progress",
            json!({"output_index": 0, "item_id": "mcpl_native_fail", "sequence_number": 2}),
        ),
        (
            "response.mcp_list_tools.failed",
            json!({"output_index": 0, "item_id": "mcpl_native_fail", "sequence_number": 3}),
        ),
        (
            "response.output_item.done",
            json!({"output_index": 0, "item": listing, "sequence_number": 4}),
        ),
    ];
    let mut forwarded = String::new();
    for (event_type, payload) in native_events {
        let mut chunk = Some(make_sse_chunk(event_type, &payload));
        filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
        if let Some(bytes) = chunk {
            forwarded.push_str(core::str::from_utf8(&bytes).unwrap());
        }
    }

    // The backend's real terminal done must be forwarded, not suppressed as premature.
    assert_eq!(
        forwarded.matches("event: response.output_item.done").count(),
        1,
        "the backend-native output_item.done must be forwarded exactly once for a failed listing: {forwarded}"
    );
    // No synthesized duplicate: the item is not locally executed, so the flush skips it.
    assert_eq!(
        forwarded.matches("event: response.output_item.added").count(),
        1,
        "no duplicate output_item.added synthesized for a backend-native failed listing: {forwarded}"
    );
    // Exactly one of each native progress event — no synthesized duplicate.
    assert_eq!(
        forwarded.matches("event: response.mcp_list_tools.in_progress").count(),
        1,
        "the backend's native in_progress event must pass through exactly once: {forwarded}"
    );
    assert_eq!(
        forwarded.matches("event: response.mcp_list_tools.failed").count(),
        1,
        "the backend's native failed event must pass through exactly once: {forwarded}"
    );
    assert!(
        !forwarded.contains("event: response.mcp_list_tools.completed"),
        "a failed listing must not surface a synthesized completed event: {forwarded}"
    );
}

#[tokio::test]
async fn logical_stream_synthesizes_progress_for_model_declared_item_without_repeating_added() {
    // #276 (Finding 1): the model announces a `web_search_call` placeholder with
    // `output_item.added` (status `in_progress`) but never streams the
    // tool-specific progress events; the proxy completes the search locally under
    // the same id. The proxy must synthesize the full progress lifecycle
    // (in_progress -> searching -> completed) and a fresh `output_item.done`,
    // without repeating the `output_item.added` the model already streamed.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    // Round 0: the model streams the placeholder search as `in_progress`.
    let mut model_item = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(&mut ctx, &mut model_item, false).await.unwrap();
    ctx.filter_results
        .entry("openai_web_search_dispatch")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();

    // Resume: the same id is now completed locally under the same output index.
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![json!({"type": "web_search_call", "id": "ws_1", "status": "completed"})];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_web_search_dispatch");
    filter.arm(&mut ctx);

    let delta = resumed_text_delta(&filter, &mut ctx).await;
    assert!(
        delta.contains("event: response.web_search_call.completed"),
        "a locally completed web search must emit a completed outcome event: {delta}"
    );
    assert!(
        delta.contains("event: response.output_item.done"),
        "the synthesized lifecycle must emit a fresh output_item.done: {delta}"
    );
    assert!(
        !delta.contains("event: response.output_item.added"),
        "the model already streamed output_item.added; synthesis must not repeat it: {delta}"
    );
    // The model streamed only `output_item.added` (item status), never the
    // `web_search_call.in_progress`/`searching` progress events, so the first
    // lifecycle synthesis must emit them.
    assert!(
        delta.contains("event: response.web_search_call.in_progress")
            && delta.contains("event: response.web_search_call.searching"),
        "the missing leading progress events must be synthesized once: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_synthesizes_progress_when_model_streams_added_then_done_without_progress() {
    // #276 (Finding 1): the model announces a web_search_call with
    // `output_item.added` AND finalizes it with `output_item.done` in round 0, but
    // never streams the tool-specific progress events; the proxy completes the
    // search locally under the same id with byte-identical content. `output_item.done`
    // means only that the item completed, not that its progress lifecycle reached
    // the client, and the tool has not even executed yet in round 0 — so the
    // premature round-0 `done` must be suppressed, and the resumed round must fill
    // in the missing in_progress/searching/completed events and emit exactly one
    // ordered `output_item.done` (without repeating the announcement the model sent).
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    // Round 0: the model streams both `output_item.added` and `output_item.done`
    // for the placeholder search, but no `response.web_search_call.*` events.
    let completed_item = json!({"type": "web_search_call", "id": "ws_1", "status": "completed"});
    let mut model_added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
            "sequence_number": 1
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut model_added, false)
        .await
        .unwrap();
    let mut model_done = Some(make_sse_chunk(
        "response.output_item.done",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": completed_item.clone(),
            "sequence_number": 2
        }),
    ));
    filter.on_response_body(&mut ctx, &mut model_done, false).await.unwrap();
    assert!(
        model_done.is_none(),
        "the premature round-0 output_item.done for a locally executed tool must be suppressed"
    );
    ctx.filter_results
        .entry("openai_web_search_dispatch")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();

    // Resume: the same id is completed locally with content identical to the item
    // the model already finalized via `output_item.done`.
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![completed_item];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_web_search_dispatch");
    filter.arm(&mut ctx);

    let delta = resumed_text_delta(&filter, &mut ctx).await;
    assert!(
        delta.contains("event: response.web_search_call.in_progress")
            && delta.contains("event: response.web_search_call.searching")
            && delta.contains("event: response.web_search_call.completed"),
        "output_item.done must not suppress the still-missing progress lifecycle: {delta}"
    );
    // The round-0 `done` was suppressed, so the only `output_item.done` the client
    // sees is the single ordered one the resumed synthesis emits after progress.
    assert_eq!(
        delta.matches("event: response.output_item.done").count(),
        1,
        "the resumed round must emit exactly one output_item.done: {delta}"
    );
    assert!(
        !delta.contains("event: response.output_item.added"),
        "the model already streamed output_item.added; synthesis must not repeat it: {delta}"
    );
    let in_progress = delta.find("event: response.web_search_call.in_progress").unwrap();
    let searching = delta.find("event: response.web_search_call.searching").unwrap();
    let completed = delta.find("event: response.web_search_call.completed").unwrap();
    let done = delta.find("event: response.output_item.done").unwrap();
    assert!(
        in_progress < searching && searching < completed && completed < done,
        "the single done must be ordered after the progress lifecycle: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_does_not_resynthesize_progress_streamed_in_band_by_model() {
    // #276 (3rd review, Finding 1, converse): when the model DOES stream the
    // tool-specific progress events in-band (a fully hosted web_search_call:
    // added -> in_progress -> searching -> completed -> done), those events reach
    // the client and pass through untouched. The item still lands in
    // `accumulated_output`, so a resumed round must recognize that its progress
    // lifecycle was already delivered and neither re-announce nor re-synthesize
    // it. Observing the `response.web_search_call.*` events (never `done`) is what
    // records that the lifecycle streamed.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    let hosted_item = json!({
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "rust"}
    });
    // Round 0: the model streams the full hosted lifecycle in-band.
    let mut model_added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
            "sequence_number": 1
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut model_added, false)
        .await
        .unwrap();
    for (seq, event_type) in [
        (2, "response.web_search_call.in_progress"),
        (3, "response.web_search_call.searching"),
        (4, "response.web_search_call.completed"),
    ] {
        let mut progress = Some(make_sse_chunk(
            event_type,
            &json!({"item_id": "ws_1", "output_index": 0, "sequence_number": seq}),
        ));
        filter.on_response_body(&mut ctx, &mut progress, false).await.unwrap();
        assert!(
            progress.is_some(),
            "the model's in-band progress event must pass through: {event_type}"
        );
    }
    let mut model_done = Some(make_sse_chunk(
        "response.output_item.done",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": hosted_item.clone(),
            "sequence_number": 5
        }),
    ));
    filter.on_response_body(&mut ctx, &mut model_done, false).await.unwrap();
    ctx.filter_results
        .entry("openai_web_search_dispatch")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();

    // Resume: the hosted item is carried in accumulated_output unchanged.
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![hosted_item];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_web_search_dispatch");
    filter.arm(&mut ctx);

    let delta = resumed_text_delta(&filter, &mut ctx).await;
    assert!(
        !delta.contains("ws_1"),
        "an item whose lifecycle streamed in-band must not be re-synthesized: {delta}"
    );
    assert!(
        !delta.contains("event: response.web_search_call.in_progress")
            && !delta.contains("event: response.web_search_call.searching")
            && !delta.contains("event: response.web_search_call.completed"),
        "the in-band progress lifecycle must not be duplicated: {delta}"
    );
    assert!(
        !delta.contains("event: response.output_item.added") && !delta.contains("event: response.output_item.done"),
        "a fully delivered hosted item must not be re-announced or re-finalized: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_synthesizes_missing_phases_after_partial_in_band_lifecycle() {
    // #276 (partial lifecycle): the model announces a web_search_call, streams ONLY
    // the `in_progress` progress event in-band, then finalizes with
    // `output_item.done` — never `searching` or `completed`. Each phase is a
    // distinct API lifecycle event, so recording one must not mark the whole
    // lifecycle delivered. The premature round-0 `done` is suppressed, and the
    // resumed round must synthesize exactly the still-missing `searching` and
    // `completed` events plus one ordered `done`, without repeating the
    // `output_item.added` or the `in_progress` the client already saw in-band.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    // Round 0: added, then ONLY the `in_progress` progress event, then a done.
    let completed_item = json!({"type": "web_search_call", "id": "ws_1", "status": "completed"});
    let mut model_added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
            "sequence_number": 1
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut model_added, false)
        .await
        .unwrap();
    let mut in_progress = Some(make_sse_chunk(
        "response.web_search_call.in_progress",
        &json!({"item_id": "ws_1", "output_index": 0, "sequence_number": 2}),
    ));
    filter
        .on_response_body(&mut ctx, &mut in_progress, false)
        .await
        .unwrap();
    assert!(
        in_progress.is_some(),
        "the model's in-band in_progress event must pass through to the client"
    );
    let mut model_done = Some(make_sse_chunk(
        "response.output_item.done",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": completed_item.clone(),
            "sequence_number": 3
        }),
    ));
    filter.on_response_body(&mut ctx, &mut model_done, false).await.unwrap();
    assert!(
        model_done.is_none(),
        "a done that finalizes a still-partial local-tool lifecycle must be suppressed"
    );
    ctx.filter_results
        .entry("openai_web_search_dispatch")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();

    // Resume: the same id is completed locally with content identical to the item
    // the model already finalized via the suppressed `output_item.done`.
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![completed_item];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_web_search_dispatch");
    filter.arm(&mut ctx);

    let delta = resumed_text_delta(&filter, &mut ctx).await;
    // The missing middle/terminal phases must be filled even though `in_progress`
    // already streamed and the item's content is byte-identical to round 0.
    assert!(
        delta.contains("event: response.web_search_call.searching"),
        "a phase missing from the in-band lifecycle must be synthesized: {delta}"
    );
    assert!(
        delta.contains("event: response.web_search_call.completed"),
        "the terminal outcome missing from the in-band lifecycle must be synthesized: {delta}"
    );
    assert!(
        !delta.contains("event: response.web_search_call.in_progress"),
        "the in_progress phase already streamed in-band must not be repeated: {delta}"
    );
    assert!(
        !delta.contains("event: response.output_item.added"),
        "the model already streamed output_item.added; synthesis must not repeat it: {delta}"
    );
    assert_eq!(
        delta.matches("event: response.output_item.done").count(),
        1,
        "the resumed round must emit exactly one output_item.done: {delta}"
    );
    let searching = delta.find("event: response.web_search_call.searching").unwrap();
    let completed = delta.find("event: response.web_search_call.completed").unwrap();
    let done = delta.find("event: response.output_item.done").unwrap();
    assert!(
        searching < completed && completed < done,
        "the synthesized phases must be ordered searching -> completed -> done: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_fills_middle_phase_after_leading_in_band_progress() {
    // #276 (partial lifecycle, no round-0 done): the model announces a
    // web_search_call and streams ONLY the `in_progress` progress event, then the
    // round ends (IRR loop) with the tool still unfinished — no `searching`,
    // `completed`, or `done`. The proxy completes the search locally, changing the
    // item's content (status in_progress -> completed). The resumed round must
    // supply the missing `searching` AND `completed` phases, not just the terminal
    // outcome: a single-bool "lifecycle streamed" flag would drop `searching`.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    let mut model_added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
            "sequence_number": 1
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut model_added, false)
        .await
        .unwrap();
    let mut in_progress = Some(make_sse_chunk(
        "response.web_search_call.in_progress",
        &json!({"item_id": "ws_1", "output_index": 0, "sequence_number": 2}),
    ));
    filter
        .on_response_body(&mut ctx, &mut in_progress, false)
        .await
        .unwrap();
    assert!(
        in_progress.is_some(),
        "the model's in-band in_progress event must pass through to the client"
    );
    ctx.filter_results
        .entry("openai_web_search_dispatch")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();

    // Resume: local execution completes the search (content changes to completed).
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![json!({"type": "web_search_call", "id": "ws_1", "status": "completed"})];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_web_search_dispatch");
    filter.arm(&mut ctx);

    let delta = resumed_text_delta(&filter, &mut ctx).await;
    assert!(
        delta.contains("event: response.web_search_call.searching"),
        "the middle `searching` phase missing in-band must be synthesized, not dropped: {delta}"
    );
    assert!(
        delta.contains("event: response.web_search_call.completed"),
        "the terminal outcome must be synthesized: {delta}"
    );
    assert!(
        !delta.contains("event: response.web_search_call.in_progress"),
        "the in_progress phase already streamed in-band must not be repeated: {delta}"
    );
    assert!(
        !delta.contains("event: response.output_item.added"),
        "the model already streamed output_item.added; synthesis must not repeat it: {delta}"
    );
    let searching = delta.find("event: response.web_search_call.searching").unwrap();
    let completed = delta.find("event: response.web_search_call.completed").unwrap();
    let done = delta.find("event: response.output_item.done").unwrap();
    assert!(
        searching < completed && completed < done,
        "the synthesized phases must be ordered searching -> completed -> done: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_keeps_in_band_done_when_outcome_streams_without_searching() {
    // #276 (non-prefix partial lifecycle): the model announces a web_search_call
    // and streams `in_progress` then `completed` in-band, deliberately SKIPPING the
    // optional `searching` phase, then finalizes with `output_item.done`. Because
    // the terminal phase reached the client, that `done` is authoritative and must
    // pass through unchanged. The resumed round must NOT resurrect the skipped
    // `searching` (it would land after `completed`, out of canonical order) nor
    // replace the backend's real `done` with a synthesized duplicate.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    let completed_item = json!({"type": "web_search_call", "id": "ws_1", "status": "completed"});
    let mut model_added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
            "sequence_number": 1
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut model_added, false)
        .await
        .unwrap();

    let mut in_progress = Some(make_sse_chunk(
        "response.web_search_call.in_progress",
        &json!({"item_id": "ws_1", "output_index": 0, "sequence_number": 2}),
    ));
    filter
        .on_response_body(&mut ctx, &mut in_progress, false)
        .await
        .unwrap();
    assert!(in_progress.is_some(), "the in-band in_progress event must pass through");

    // The backend jumps straight to `completed`, skipping the optional `searching`.
    let mut completed = Some(make_sse_chunk(
        "response.web_search_call.completed",
        &json!({"item_id": "ws_1", "output_index": 0, "sequence_number": 3}),
    ));
    filter.on_response_body(&mut ctx, &mut completed, false).await.unwrap();
    assert!(completed.is_some(), "the in-band completed event must pass through");

    let mut model_done = Some(make_sse_chunk(
        "response.output_item.done",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": completed_item.clone(),
            "sequence_number": 4
        }),
    ));
    filter.on_response_body(&mut ctx, &mut model_done, false).await.unwrap();
    assert!(
        model_done.is_some(),
        "a done whose terminal phase already streamed in-band is authoritative and must pass through"
    );

    ctx.filter_results
        .entry("openai_web_search_dispatch")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();

    // Resume: the same id is completed locally with content identical to round 0.
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![completed_item];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_web_search_dispatch");
    filter.arm(&mut ctx);

    let delta = resumed_text_delta(&filter, &mut ctx).await;
    assert!(
        !delta.contains("event: response.web_search_call.searching"),
        "a phase the backend skipped must not be back-filled after the outcome: {delta}"
    );
    assert!(
        !delta.contains("event: response.web_search_call.completed"),
        "the terminal outcome already streamed in-band must not be duplicated: {delta}"
    );
    assert!(
        !delta.contains("event: response.output_item.done"),
        "the backend's authoritative done was already delivered; none must be synthesized: {delta}"
    );
    assert!(
        !delta.contains("ws_1"),
        "a fully delivered hosted item must not be re-synthesized in the resumed round: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_honors_skipped_leading_phase_when_only_searching_streamed() {
    // #276 (non-prefix partial lifecycle): the model streams ONLY `searching`
    // in-band — skipping the earlier `in_progress` — then the round ends (IRR loop)
    // before any outcome. Local execution completes the search. The resumed round
    // must synthesize only the still-owed `completed` and a single `done`; it must
    // NOT back-fill the skipped `in_progress`, which would land after the already
    // streamed `searching`, out of canonical order.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    let mut model_added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
            "sequence_number": 1
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut model_added, false)
        .await
        .unwrap();

    // The backend streams `searching` without first streaming `in_progress`.
    let mut searching = Some(make_sse_chunk(
        "response.web_search_call.searching",
        &json!({"item_id": "ws_1", "output_index": 0, "sequence_number": 2}),
    ));
    filter.on_response_body(&mut ctx, &mut searching, false).await.unwrap();
    assert!(searching.is_some(), "the in-band searching event must pass through");

    ctx.filter_results
        .entry("openai_web_search_dispatch")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();

    // Resume: local execution completes the search (content changes to completed).
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![json!({"type": "web_search_call", "id": "ws_1", "status": "completed"})];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_web_search_dispatch");
    filter.arm(&mut ctx);

    let delta = resumed_text_delta(&filter, &mut ctx).await;
    assert!(
        delta.contains("event: response.web_search_call.completed"),
        "the still-owed terminal outcome must be synthesized: {delta}"
    );
    assert!(
        !delta.contains("event: response.web_search_call.in_progress"),
        "the skipped leading in_progress must not be back-filled after searching: {delta}"
    );
    assert!(
        !delta.contains("event: response.web_search_call.searching"),
        "the searching phase already streamed in-band must not be repeated: {delta}"
    );
    assert!(
        !delta.contains("event: response.output_item.added"),
        "the model already streamed output_item.added; synthesis must not repeat it: {delta}"
    );
    assert_eq!(
        delta.matches("event: response.output_item.done").count(),
        1,
        "the resumed round must emit exactly one output_item.done: {delta}"
    );
    let completed = delta.find("event: response.web_search_call.completed").unwrap();
    let done = delta.find("event: response.output_item.done").unwrap();
    assert!(
        completed < done,
        "the synthesized outcome must precede the fresh done: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_reemits_outcome_when_local_item_gains_sources() {
    // #276 (Finding 2): a web_search_call whose progress lifecycle already
    // reached the client gains `action.sources` after further local execution.
    // A content change (not just type/status) must re-emit a fresh
    // `output_item.done` carrying the sources, without repeating the
    // `output_item.added`, the leading progress events, or the terminal phase
    // event the client already saw. Only the `done` envelope carries the item
    // payload — the terminal phase event is payloadless, so re-emitting it would
    // be a pure duplicate that conveys nothing about the change.
    let (filter, mut ctx) = arm_resumed_round_with_accumulated(
        "openai_web_search_dispatch",
        vec![json!({
            "type": "web_search_call",
            "id": "ws_sources_1",
            "status": "completed",
            "action": {"type": "search", "query": "rust"}
        })],
    )
    .await;

    // Round 1: the isolated web search is synthesized with its full lifecycle.
    let first = resumed_text_delta(&filter, &mut ctx).await;
    assert!(
        first.contains("event: response.output_item.added")
            && first.contains("event: response.web_search_call.in_progress")
            && first.contains("event: response.web_search_call.searching")
            && first.contains("event: response.web_search_call.completed")
            && first.contains("event: response.output_item.done"),
        "the first synthesis must emit the full search lifecycle: {first}"
    );

    // Round 2: local execution adds `action.sources` to the same completed item.
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 2;
    state.accumulated_output = vec![json!({
        "type": "web_search_call",
        "id": "ws_sources_1",
        "status": "completed",
        "action": {
            "type": "search",
            "query": "rust",
            "sources": [{"type": "url", "url": "https://blog.rust-lang.org"}]
        }
    })];
    mark_accumulated_output_executed(state);
    filter.arm(&mut ctx);

    let second = resumed_text_delta(&filter, &mut ctx).await;
    assert!(
        second.contains("blog.rust-lang.org"),
        "the re-emitted output_item.done must carry the newly added sources: {second}"
    );
    assert_eq!(
        second.matches("event: response.output_item.done").count(),
        1,
        "a content change must re-emit exactly one fresh output_item.done: {second}"
    );
    assert!(
        !second.contains("event: response.web_search_call.completed"),
        "the payloadless terminal phase must not be re-emitted on a content change; \
         only the output_item.done envelope carries the changed item: {second}"
    );
    assert!(
        !second.contains("event: response.output_item.added"),
        "content re-emission must not repeat output_item.added: {second}"
    );
    assert!(
        !second.contains("event: response.web_search_call.in_progress")
            && !second.contains("event: response.web_search_call.searching"),
        "content re-emission must not repeat the leading progress events: {second}"
    );
}

#[test]
fn item_digest_ignores_key_order_but_tracks_value_changes() {
    // #276 (Finding 3): the content digest must depend only on content, not object
    // key order. The two sides of a cross-round change comparison come from
    // different backend serializations whose key order is not stable
    // (`preserve_order` makes serde_json retain insertion order), so a pure reorder
    // — top-level and nested — must produce an identical digest, while a genuine
    // nested value change must produce a different one.
    let base = json!({
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "rust", "sources": [{"url": "https://a", "type": "url"}]}
    });
    let reordered = json!({
        "action": {"sources": [{"type": "url", "url": "https://a"}], "query": "rust", "type": "search"},
        "status": "completed",
        "id": "ws_1",
        "type": "web_search_call"
    });
    assert_eq!(
        super::item_digest(&base),
        super::item_digest(&reordered),
        "a pure key reorder (top-level and nested) must not change the digest"
    );

    let changed = json!({
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "rust", "sources": [{"url": "https://b", "type": "url"}]}
    });
    assert_ne!(
        super::item_digest(&base),
        super::item_digest(&changed),
        "a nested value change must change the digest"
    );
}

#[test]
fn item_digest_hashes_numbers_without_conflating_shapes() {
    // #276 (Finding 2): numbers are hashed from their primitive representation
    // without allocating a string, yet must retain the previous string-form
    // semantics — an integer and a float of equal magnitude are distinct JSON
    // values and must not collide, and a genuine numeric change must be detected.
    let integer = json!({"type": "mcp_call", "id": "c", "n": 5});
    let float = json!({"type": "mcp_call", "id": "c", "n": 5.0});
    assert_ne!(
        super::item_digest(&integer),
        super::item_digest(&float),
        "integer 5 and float 5.0 are distinct values and must not share a digest"
    );

    let same_integer = json!({"type": "mcp_call", "id": "c", "n": 5});
    assert_eq!(
        super::item_digest(&integer),
        super::item_digest(&same_integer),
        "the same integer must hash identically across serializations"
    );

    let changed = json!({"type": "mcp_call", "id": "c", "n": 6});
    assert_ne!(
        super::item_digest(&integer),
        super::item_digest(&changed),
        "a numeric value change must change the digest"
    );

    let negative = json!({"type": "mcp_call", "id": "c", "n": -5});
    assert_ne!(
        super::item_digest(&integer),
        super::item_digest(&negative),
        "sign is part of a number's value and must change the digest"
    );
}

#[tokio::test]
async fn logical_stream_finalizes_local_item_when_done_envelope_missing_and_content_unchanged() {
    // #276 (Finding 1): a backend streams a web_search_call's full phase lifecycle
    // in-band but the round is cut off (IRR loop) before the finalizing
    // `output_item.done` envelope, and local execution yields content identical to
    // what already streamed. The `done` envelope is tracked apart from the phase set
    // and the content digest, so the resumed round must still finalize the item with
    // exactly one `output_item.done` — otherwise the client is left with an item
    // that never received its terminal envelope. No phase may be re-emitted (all
    // already streamed) and no second `output_item.added`.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    // The backend announces the item already in its terminal (completed) form, then
    // streams every phase, so the content the client last saw matches the eventual
    // accumulated item and only the `done` envelope is ever missing.
    let completed_item = json!({"type": "web_search_call", "id": "ws_1", "status": "completed"});
    let mut model_added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": completed_item.clone(),
            "sequence_number": 1
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut model_added, false)
        .await
        .unwrap();

    for (seq, phase) in [
        (2, "response.web_search_call.in_progress"),
        (3, "response.web_search_call.searching"),
        (4, "response.web_search_call.completed"),
    ] {
        let mut chunk = Some(make_sse_chunk(
            phase,
            &json!({"item_id": "ws_1", "output_index": 0, "sequence_number": seq}),
        ));
        filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
        assert!(chunk.is_some(), "the in-band {phase} event must pass through");
    }

    // The round ends (IRR loop) before the backend sends `output_item.done`.
    ctx.filter_results
        .entry("openai_web_search_dispatch")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();

    // Resume: local execution yields the identical completed item.
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![completed_item];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_web_search_dispatch");
    filter.arm(&mut ctx);

    let delta = resumed_text_delta(&filter, &mut ctx).await;
    assert_eq!(
        delta.matches("event: response.output_item.done").count(),
        1,
        "the missing done envelope must be finalized with exactly one output_item.done: {delta}"
    );
    assert!(
        !delta.contains("event: response.web_search_call.completed"),
        "no phase may be re-emitted; every phase already streamed in-band: {delta}"
    );
    assert!(
        !delta.contains("event: response.web_search_call.in_progress")
            && !delta.contains("event: response.web_search_call.searching"),
        "no leading phase may be re-emitted; all already streamed in-band: {delta}"
    );
    assert!(
        !delta.contains("event: response.output_item.added"),
        "the item was already announced; output_item.added must not repeat: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_finalizes_without_duplicating_terminal_phase_when_content_changed() {
    // #276 (Finding 1): a backend streams the full phase lifecycle in-band (added
    // with the in_progress placeholder, then in_progress/searching/completed) but
    // the round is cut off before `output_item.done`; local execution then completes
    // the item, changing its content. The resumed round must finalize it with
    // exactly one `output_item.done` carrying the updated item, and must NOT re-emit
    // the payloadless terminal phase already streamed in-band — that phase event
    // carries no item data, so re-emitting it would be a pure duplicate.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    let mut model_added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_1", "status": "in_progress"},
            "sequence_number": 1
        }),
    ));
    filter
        .on_response_body(&mut ctx, &mut model_added, false)
        .await
        .unwrap();

    for (seq, phase) in [
        (2, "response.web_search_call.in_progress"),
        (3, "response.web_search_call.searching"),
        (4, "response.web_search_call.completed"),
    ] {
        let mut chunk = Some(make_sse_chunk(
            phase,
            &json!({"item_id": "ws_1", "output_index": 0, "sequence_number": seq}),
        ));
        filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
        assert!(chunk.is_some(), "the in-band {phase} event must pass through");
    }

    // The round ends (IRR loop) before the backend sends `output_item.done`.
    ctx.filter_results
        .entry("openai_web_search_dispatch")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();

    // Resume: local execution completes the search, changing the item's content.
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![json!({
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "rust", "sources": [{"type": "url", "url": "https://a"}]}
    })];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_web_search_dispatch");
    filter.arm(&mut ctx);

    let delta = resumed_text_delta(&filter, &mut ctx).await;
    assert_eq!(
        delta.matches("event: response.output_item.done").count(),
        1,
        "a content change with a missing done envelope must yield exactly one output_item.done: {delta}"
    );
    assert!(
        delta.contains("https://a"),
        "the finalizing output_item.done must carry the updated item content: {delta}"
    );
    assert!(
        !delta.contains("event: response.web_search_call.completed"),
        "the payloadless terminal phase already streamed in-band must not be re-emitted: {delta}"
    );
    assert!(
        !delta.contains("event: response.output_item.added"),
        "the item was already announced; output_item.added must not repeat: {delta}"
    );
}

#[tokio::test]
async fn logical_stream_error_still_flushes_pending_local_items() {
    // #276 (Finding 3): a resumed-round parse error must still stream the tool
    // items the dispatch filter already executed before terminating with an
    // error, so already-committed tool activity is never silently dropped.
    let (filter, mut ctx) = arm_resumed_round_with_accumulated(
        "openai_mcp_connector",
        vec![json!({"type": "mcp_call", "id": "mcp_pending_1"})],
    )
    .await;

    let mut malformed = Some(Bytes::from(
        "event: response.output_text.delta\ndata: {\"response_id\":\"resp_b\",bad}\n\n",
    ));
    filter.on_response_body(&mut ctx, &mut malformed, false).await.unwrap();
    assert!(malformed.is_none(), "a malformed resumed chunk must be suppressed");

    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    let eos = String::from_utf8(eos.unwrap().to_vec()).unwrap();
    assert!(
        eos.contains("mcp_pending_1"),
        "an already-executed local tool item must be streamed before the terminal error: {eos}"
    );
    assert!(
        eos.contains("event: response.output_item.added") && eos.contains("event: response.mcp_call.completed"),
        "the pending local item must carry its synthesized lifecycle: {eos}"
    );
    assert!(
        eos.contains("event: error"),
        "the stream must still terminate with an error: {eos}"
    );
    let flushed = eos.find("mcp_pending_1").unwrap();
    let error = eos.find("event: error").unwrap();
    assert!(
        flushed < error,
        "pending local items must precede the terminal error: {eos}"
    );
}

#[tokio::test]
async fn logical_stream_multi_frame_parse_error_still_flushes_pending_local_items() {
    // #276 (Finding 3): a resumed-round chunk that carries a VALID event followed
    // by a malformed frame must be handled atomically. The valid frame alone would
    // trigger the local-item flush and record the pending mcp_call as delivered —
    // but the malformed frame then aborts the chunk, so `handle_parse_error`
    // discards ALL of its bytes. If the milestone had been committed, EOS recovery
    // would treat the executed tool as already delivered and drop it, leaving the
    // client only the terminal error. The chunk must not commit any milestone
    // until it fully parses, so the executed local item still reaches the client.
    let (filter, mut ctx) = arm_resumed_round_with_accumulated(
        "openai_mcp_connector",
        vec![json!({"type": "mcp_call", "id": "mcp_pending_multi"})],
    )
    .await;

    // One chunk, two frames: a valid resumed text delta, then a malformed frame.
    let mut chunk = Some(Bytes::from(concat!(
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"response_id\":\"resp_b\",",
        "\"output_index\":0,\"content_index\":0,\"delta\":\"hi\",\"sequence_number\":1}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"response_id\":\"resp_b\",bad}\n\n",
    )));
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();
    assert!(
        chunk.is_none(),
        "a chunk whose later frame is malformed must be discarded wholesale"
    );

    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    let eos = String::from_utf8(eos.unwrap().to_vec()).unwrap();
    assert!(
        eos.contains("mcp_pending_multi"),
        "the executed local tool item must survive the mid-chunk parse error: {eos}"
    );
    assert!(
        eos.contains("event: response.output_item.added") && eos.contains("event: response.mcp_call.completed"),
        "the recovered local item must carry its synthesized lifecycle: {eos}"
    );
    assert!(
        eos.contains("event: error"),
        "the stream must still terminate with an error: {eos}"
    );
    let flushed = eos.find("mcp_pending_multi").unwrap();
    let error = eos.find("event: error").unwrap();
    assert!(
        flushed < error,
        "the recovered local item must precede the terminal error: {eos}"
    );
}

#[tokio::test]
async fn logical_stream_error_does_not_fabricate_lifecycle_for_unexecuted_placeholder() {
    // #276 (provenance): a model-streamed `web_search_call` placeholder that a
    // non-dispatchable round copies into `accumulated_output` (via
    // `agentic_loop::collect_streaming_output_items`, which runs even when a parse
    // error blocks dispatch) was never executed by the web-search dispatch. The
    // terminal error flush keys synthesis on execution provenance, not item type,
    // so it must NOT fabricate an in_progress/searching lifecycle and a `done`
    // envelope for a search that never ran; only executed local tool items may be
    // synthesized. Without the provenance gate the flush invents a full lifecycle
    // for `ws_ghost`.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hi",
        "stream": true
    })));
    filter.arm(&mut ctx);

    // The round announces a `web_search_call` placeholder, then hits a parse error
    // before the tool lifecycle streams or the dispatch filter executes it.
    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_a", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();
    let mut added = Some(make_sse_chunk(
        "response.output_item.added",
        &json!({
            "response_id": "resp_a",
            "output_index": 0,
            "item": {"type": "web_search_call", "id": "ws_ghost", "status": "in_progress"},
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(&mut ctx, &mut added, false).await.unwrap();

    // Simulate `collect_streaming_output_items` copying the model placeholder into
    // `accumulated_output` on the failed round, with NO dispatch execution having
    // recorded provenance for it.
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.accumulated_output = vec![json!({
        "type": "web_search_call",
        "id": "ws_ghost",
        "status": "in_progress"
    })];

    let mut malformed = Some(Bytes::from(
        "event: response.output_text.delta\ndata: {\"response_id\":\"resp_a\",bad}\n\n",
    ));
    filter.on_response_body(&mut ctx, &mut malformed, false).await.unwrap();

    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    let eos = String::from_utf8(eos.unwrap().to_vec()).unwrap();
    assert!(
        eos.contains("event: error"),
        "the stream must terminate with an error: {eos}"
    );
    assert!(
        !eos.contains("event: response.web_search_call.in_progress")
            && !eos.contains("event: response.web_search_call.searching"),
        "an unexecuted web_search_call placeholder must not gain a fabricated lifecycle: {eos}"
    );
    assert!(
        !eos.contains("event: response.output_item.done"),
        "an unexecuted placeholder must not be finalized with a synthesized done: {eos}"
    );
}

fn make_done_chunk() -> Bytes {
    Bytes::from("data: [DONE]\n\n")
}

#[tokio::test]
async fn terminal_event_writes_response_object() {
    let (filter, mut ctx) = make_armed_context();

    let response_payload = json!({
        "id": "resp_123",
        "object": "response",
        "status": "completed",
        "model": "gpt-4o",
        "created_at": 1_700_000_000,
        "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Hello"}]}
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    });

    let mut body = Some(make_sse_chunk("response.completed", &response_payload));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.response_object["id"], "resp_123");
    assert_eq!(state.output_items().len(), 1);
    assert_eq!(state.usage["total_tokens"], 15);
    assert_eq!(ctx.filter_metadata.get("responses.status"), Some("completed"),);
}

#[tokio::test]
async fn logical_terminal_only_output_survives_canonicalization() {
    // A plain one-round logical stream: the model's output arrives solely in the
    // terminal `response.completed` event, with no incremental `output_item.*`
    // events and no dispatch/loop filter to fill `accumulated_output`. The
    // finalized logical terminal — and the response-store source it mirrors —
    // must preserve that output rather than replace it with an empty accumulator.
    let (filter, mut ctx) = make_armed_context();

    let message = json!({
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Hello from stream"}]
    });
    let completed = json!({
        "response": {
            "id": "resp_terminal_only",
            "object": "response",
            "status": "completed",
            "model": "gpt-4o",
            "created_at": 1_700_000_000,
            "output": [message.clone()]
        },
        "sequence_number": 0
    });

    let mut terminal = Some(make_sse_chunk("response.completed", &completed));
    filter.on_response_body(&mut ctx, &mut terminal, false).await.unwrap();
    assert!(terminal.is_none(), "the terminal event must be deferred until finalize");

    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    // `unwrap` (not `expect`) matches this module's test conventions; a `None`
    // here means finalize failed to emit the deferred terminal.
    let emitted = String::from_utf8(eos.unwrap().to_vec()).unwrap();
    assert!(
        emitted.contains("Hello from stream"),
        "the finalized terminal must carry the terminal event's own output: {emitted}"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.accumulated_output.is_empty(),
        "no dispatch/loop filter ran, so the cross-round accumulator stays empty"
    );
    assert_eq!(
        state.output_items().len(),
        1,
        "the store source must retain the terminal output"
    );
    assert_eq!(
        state.output_items()[0],
        message,
        "the store source output must equal the terminal event output"
    );
}

#[tokio::test]
async fn deferred_terminal_arms_store_persistence_at_terminal_frame() {
    // #937: the deferred terminal frame reaches the pre-IRR store as a
    // non-end-of-stream chunk. `emit_deferred_terminal` must mark
    // `logical_stream_terminal_emitted` exactly when it appends that frame so the
    // store persists before releasing it. The flag must stay unset while the
    // terminal is still deferred (held, not yet emitted).
    let (filter, mut ctx) = make_armed_context();

    let completed = json!({
        "response": {
            "id": "resp_937_defer",
            "object": "response",
            "status": "completed",
            "model": "gpt-4o",
            "created_at": 1_700_000_000,
            "output": [{"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": "hi"}]}]
        },
        "sequence_number": 0
    });

    let mut terminal = Some(make_sse_chunk("response.completed", &completed));
    filter.on_response_body(&mut ctx, &mut terminal, false).await.unwrap();
    assert!(terminal.is_none(), "the terminal event must be deferred until finalize");
    assert!(
        !ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .logical_stream_terminal_emitted,
        "persistence must not be armed while the terminal is still deferred"
    );

    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    assert!(eos.is_some(), "finalize must emit the deferred terminal frame");
    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .logical_stream_terminal_emitted,
        "emit_deferred_terminal must arm store persistence when it appends the terminal frame"
    );
}

#[tokio::test]
async fn terminal_event_authoritatively_populates_completed_function_calls() {
    let (filter, mut ctx) = make_armed_context();
    ctx.extensions.insert(ResponsesState::default());
    ctx.extensions.get_mut::<ResponsesState>().unwrap().select_test_output(
        "function_call",
        vec![json!({
            "type": "function_call",
            "id": "fc_stale",
            "call_id": "call_stale",
            "name": "stale",
            "arguments": "{}",
            "status": "completed"
        })],
    );

    let completed = json!({
        "id": "resp_123",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_final",
            "call_id": "call_final",
            "name": "lookup",
            "arguments": r#"{"query":"Praxis"}"#,
            "status": "completed"
        }]
    });
    let mut body = Some(make_sse_chunk("response.completed", &completed));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.output_items().len(),
        1,
        "the authoritative terminal response owns the completed call"
    );
    assert_eq!(
        state.output_items()[0]["call_id"],
        "call_final",
        "a terminal-only completed function call must be dispatchable"
    );
}

#[test]
fn response_accumulation_sums_usage_across_iterations() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.extensions.insert(ResponsesState::default());
    let first = json!({
        "status":"completed",
        "output":[],
        "usage":{
            "input_tokens":10,
            "output_tokens":4,
            "total_tokens":14,
            "input_tokens_details":{"cached_tokens":3}
        }
    });
    let second = json!({
        "status":"completed",
        "output":[],
        "usage":{
            "input_tokens":7,
            "output_tokens":2,
            "total_tokens":9,
            "input_tokens_details":{"cached_tokens":1}
        }
    });

    assert!(
        !accumulate_response_object(&mut ctx, first, None),
        "in-progress response must not report terminal completion"
    );
    assert!(
        accumulate_response_object(&mut ctx, second, None),
        "completed response must report terminal completion"
    );
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.usage["input_tokens"], 17);
    assert_eq!(state.usage["output_tokens"], 6);
    assert_eq!(state.usage["total_tokens"], 23);
    assert_eq!(state.usage["input_tokens_details"]["cached_tokens"], 4);
    assert_eq!(state.response_object["usage"], state.usage);

    let final_without_usage = json!({"status":"completed","output":[]});
    assert!(
        accumulate_response_object(&mut ctx, final_without_usage, None),
        "completed response without usage must remain terminal"
    );
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.response_object["usage"], state.usage);
    assert_eq!(state.usage["total_tokens"], 23);
}

#[tokio::test]
async fn output_item_added_accumulates_incrementally() {
    let (filter, mut ctx) = make_armed_context();

    let item = json!({"type": "message", "role": "assistant", "id": "item_1"});
    let payload = json!({"item": item});

    let mut body = Some(make_sse_chunk("response.output_item.added", &payload));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.output_items().len(), 1);
    assert_eq!(state.output_items()[0]["id"], "item_1");
}

#[tokio::test]
async fn terminal_event_overwrites_incremental_output() {
    let (filter, mut ctx) = make_armed_context();

    let item = json!({"item": {"type": "message", "id": "item_1"}});
    let mut body1 = Some(make_sse_chunk("response.output_item.added", &item));
    filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap();
    assert_eq!(ctx.extensions.get::<ResponsesState>().unwrap().output_items().len(), 1);

    let completed = json!({
        "id": "resp_123",
        "status": "completed",
        "model": "gpt-4o",
        "created_at": 1_700_000_000,
        "output": [
            {"type": "message", "id": "item_final_1"},
            {"type": "message", "id": "item_final_2"}
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    });
    let mut body2 = Some(make_sse_chunk("response.completed", &completed));
    filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.output_items().len(),
        2,
        "terminal event should overwrite incremental output"
    );
    assert_eq!(state.output_items()[0]["id"], "item_final_1");
}

#[tokio::test]
async fn function_call_accumulation() {
    let (filter, mut ctx) = make_armed_context();

    let item = json!({
        "item": {
            "type": "function_call",
            "id": "fc_item_1",
            "call_id": "call_1",
            "name": "get_weather",
            "arguments": "",
            "status": "in_progress"
        },
        "output_index": 0
    });
    let mut item_body = Some(make_sse_chunk("response.output_item.added", &item));
    filter.on_response_body(&mut ctx, &mut item_body, false).await.unwrap();

    let delta1 = json!({"item_id": "fc_item_1", "output_index": 0, "delta": "{\"city\":"});
    let mut b1 = Some(make_sse_chunk("response.function_call_arguments.delta", &delta1));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let delta2 = json!({"item_id": "fc_item_1", "output_index": 0, "delta": "\"NYC\"}"});
    let mut b2 = Some(make_sse_chunk("response.function_call_arguments.delta", &delta2));
    filter.on_response_body(&mut ctx, &mut b2, false).await.unwrap();

    let done = json!({
        "item_id": "fc_item_1",
        "output_index": 0,
        "arguments": "{\"city\":\"NYC\"}"
    });
    let mut b3 = Some(make_sse_chunk("response.function_call_arguments.done", &done));
    filter.on_response_body(&mut ctx, &mut b3, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.output_items().len(), 1);
    assert_eq!(state.output_items()[0]["id"], "fc_item_1");
    assert_eq!(state.output_items()[0]["call_id"], "call_1");
    assert_eq!(state.output_items()[0]["name"], "get_weather");
    assert_eq!(state.output_items()[0]["arguments"], "{\"city\":\"NYC\"}");
    assert_eq!(state.output_items()[0]["status"], "completed");
    assert_eq!(state.output_items()[0]["arguments"], "{\"city\":\"NYC\"}");
}

#[tokio::test]
async fn missing_state_does_not_panic() {
    let (filter, mut ctx) = make_armed_context();

    let completed = json!({
        "id": "resp_123",
        "status": "completed",
        "model": "gpt-4o",
        "created_at": 1_700_000_000,
        "output": [],
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    });
    let mut body = Some(make_sse_chunk("response.completed", &completed));
    let result = filter.on_response_body(&mut ctx, &mut body, false).await;
    assert!(result.is_ok(), "should not panic with missing ResponsesState");
    assert!(
        ctx.extensions.get::<ResponsesState>().is_some(),
        "should have created ResponsesState"
    );
}

#[tokio::test]
async fn eos_validates_stream_completeness() {
    let (filter, mut ctx) = make_armed_context();

    let completed =
        json!({"id": "resp_1", "status": "completed", "model": "m", "created_at": 0, "output": [], "usage": {}});
    let mut b1 = Some(make_sse_chunk("response.completed", &completed));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let mut b2 = Some(make_done_chunk());
    filter.on_response_body(&mut ctx, &mut b2, false).await.unwrap();

    let mut empty = None;
    filter.on_response_body(&mut ctx, &mut empty, true).await.unwrap();
    assert!(
        ctx.filter_metadata.get("responses.stream_parse_error").is_none(),
        "DONE sentinel should not set parse-error metadata"
    );
    assert!(
        ctx.filter_metadata.get("responses.stream_incomplete").is_none(),
        "complete stream should not set incomplete flag"
    );
}

#[tokio::test]
async fn eos_without_terminal_sets_incomplete() {
    let (filter, mut ctx) = make_armed_context();

    let delta = json!({"text": "hi"});
    let mut b1 = Some(make_sse_chunk("response.output_text.delta", &delta));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let mut empty = None;
    filter.on_response_body(&mut ctx, &mut empty, true).await.unwrap();
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_incomplete"),
        Some("true"),
        "missing terminal should set incomplete flag"
    );
}

#[tokio::test]
async fn logical_eos_without_terminal_emits_error() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    filter.arm(&mut ctx);

    let mut delta = Some(make_sse_chunk(
        "response.output_text.delta",
        &json!({
            "response_id": "resp_partial",
            "output_index": 0,
            "content_index": 0,
            "delta": "partial",
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut delta, false).await.unwrap();

    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    let eos = String::from_utf8(eos.unwrap().to_vec()).unwrap();
    assert!(
        eos.contains("event: error"),
        "a logical stream must explicitly terminate when upstream omits its terminal event: {eos}"
    );

    let data = eos
        .split("event: error\n")
        .nth(1)
        .and_then(|rest| rest.strip_prefix("data: "))
        .and_then(|rest| rest.split('\n').next())
        .unwrap();
    let payload: serde_json::Value = serde_json::from_str(data).unwrap();
    assert_eq!(payload["type"], "error", "event type is always \"error\"");
    assert_eq!(
        payload["code"], "server_error",
        "the caller-selected machine-readable code is preserved at the top level"
    );
    assert_eq!(
        payload["message"], "upstream Responses stream did not terminate cleanly",
        "message is a top-level field"
    );
    assert!(payload["param"].is_null(), "param is a top-level field");
    assert!(
        payload["sequence_number"].is_number(),
        "sequence_number is a top-level field normalized to the stream position"
    );
    assert!(
        payload.get("error").is_none(),
        "a committed-stream SSE error event must not nest fields under an \"error\" object: {payload}"
    );

    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "a stream missing its terminal event must not be persisted"
    );
}

#[tokio::test]
async fn armed_first_round_emits_created_lifecycle() {
    // A single inference round is a one-round logical stream: the first round's
    // created lifecycle is emitted (normalized) rather than suppressed.
    let (filter, mut ctx) = make_armed_context();

    let mut body = Some(make_sse_chunk(
        "response.created",
        &json!({"response": {"id": "r1", "status": "in_progress", "output": []}}),
    ));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    let emitted = String::from_utf8(body.unwrap().to_vec()).unwrap();
    assert!(
        emitted.contains("event: response.created"),
        "the first round's created lifecycle should be emitted: {emitted}"
    );
    assert!(
        emitted.contains(r#""id":"r1""#),
        "the first round keeps its own response identity: {emitted}"
    );
}

#[test]
fn encode_sse_event_writes_compact_json_directly_into_output() {
    let payload = json!({
        "type": "response.output_text.delta",
        "delta": "α".repeat(2048),
        "sequence_number": 12,
        "response_id": "resp_logical",
        "output_index": 3
    });
    let json_bytes = serde_json::to_vec(&payload).unwrap();
    let mut output = Vec::new();
    super::encode_sse_event("response.output_text.delta", &payload, &mut output);

    let prefix = b"event: response.output_text.delta\ndata: ";
    let suffix = b"\n\n";
    assert_eq!(
        output.len(),
        prefix.len() + json_bytes.len() + suffix.len(),
        "logical-stream SSE must be framing plus compact JSON with no intermediate String"
    );
    assert_eq!(
        &output[..prefix.len()],
        prefix.as_slice(),
        "SSE event name and data delimiter must be unchanged"
    );
    assert_eq!(
        &output[prefix.len()..prefix.len() + json_bytes.len()],
        json_bytes.as_slice(),
        "payload JSON must be written with to_writer compact encoding"
    );
    assert_eq!(
        &output[output.len() - suffix.len()..],
        suffix.as_slice(),
        "SSE event delimiter must remain a trailing blank line"
    );
}

#[test]
fn write_json_or_rollback_discards_partial_bytes_on_failure() {
    let mut output = b"event: response.failed\ndata: ".to_vec();
    let prefix = output.clone();
    let result = super::write_json_or_rollback(&mut output, |out| {
        out.extend_from_slice(br#"{"type":"response.failed""#);
        Err(std::io::Error::other("injected write failure"))
    });
    assert!(
        result.is_err(),
        "injected failure must surface so encode_sse_event can skip the SSE delimiter"
    );
    let err = result.unwrap_err();

    assert_eq!(
        err.kind(),
        std::io::ErrorKind::Other,
        "rollback must preserve the original write error"
    );
    assert_eq!(
        output, prefix,
        "a failed payload write must not leave partial JSON in the SSE buffer"
    );
    assert!(
        !output.windows(2).any(|window| window == b"\n\n"),
        "encode_sse_event must return before appending the SSE delimiter"
    );
}

/// Previous logical-stream encoder: compact JSON through an intermediate `String`.
fn encode_sse_event_with_intermediate_string(event_type: &str, payload: &serde_json::Value, output: &mut Vec<u8>) {
    output.extend_from_slice(b"event: ");
    output.extend_from_slice(event_type.as_bytes());
    output.extend_from_slice(b"\ndata: ");
    let json = serde_json::to_string(payload).unwrap();
    output.extend_from_slice(json.as_bytes());
    output.extend_from_slice(b"\n\n");
}

fn large_delta_payload() -> serde_json::Value {
    json!({
        "type": "response.output_text.delta",
        "delta": "α".repeat(4096),
        "sequence_number": 12,
        "response_id": "resp_logical",
        "output_index": 3
    })
}

fn large_completed_payload() -> serde_json::Value {
    json!({
        "type": "response.completed",
        "sequence_number": 99,
        "response": {
            "id": "resp_logical",
            "status": "completed",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "α".repeat(4096)}]
            }]
        }
    })
}

fn assert_writer_allocates_less_than_string(event_type: &str, payload: &serde_json::Value) {
    let capacity = serde_json::to_vec(payload).unwrap().len() + 64;
    let mut via_writer = Vec::with_capacity(capacity);
    let mut via_string = Vec::with_capacity(capacity);
    let writer = allocation_counter::measure(|| {
        super::encode_sse_event(event_type, payload, &mut via_writer);
    });
    let string = allocation_counter::measure(|| {
        encode_sse_event_with_intermediate_string(event_type, payload, &mut via_string);
    });
    assert_eq!(
        via_writer, via_string,
        "{event_type} SSE bytes must stay equivalent while measuring allocations"
    );
    assert!(
        writer.bytes_total < string.bytes_total,
        "{event_type} to_writer must allocate fewer bytes than to_string: writer={} string={}",
        writer.bytes_total,
        string.bytes_total
    );
    assert!(
        writer.count_total < string.count_total,
        "{event_type} to_writer must allocate fewer times than to_string: writer={} string={}",
        writer.count_total,
        string.count_total
    );
}

#[test]
fn encode_sse_event_allocates_less_than_intermediate_string_for_ordinary_and_deferred_terminal() {
    assert_writer_allocates_less_than_string("response.output_text.delta", &large_delta_payload());
    assert_writer_allocates_less_than_string("response.completed", &large_completed_payload());
}

#[test]
fn deferred_terminal_stores_moved_payload_without_deep_clone() {
    let cloned = large_completed_payload();
    let moved = large_completed_payload();
    let clone_info = allocation_counter::measure(|| {
        std::hint::black_box(super::DeferredTerminalEvent {
            event_type: "response.completed".to_owned(),
            payload: cloned.clone(),
        });
    });
    let move_info = allocation_counter::measure(|| {
        std::hint::black_box(super::DeferredTerminalEvent {
            event_type: "response.completed".to_owned(),
            payload: moved,
        });
    });
    assert!(
        clone_info.bytes_total >= 4096,
        "deferred-terminal clone must copy the completed output text, allocated {}",
        clone_info.bytes_total
    );
    assert!(
        move_info.bytes_total < clone_info.bytes_total,
        "deferred-terminal store must move the payload: clone={} move={}",
        clone_info.bytes_total,
        move_info.bytes_total
    );
}

#[tokio::test]
async fn parse_error_sets_metadata() {
    let (filter, mut ctx) = make_armed_context();
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    state.frame_parser = SseFrameParser::new(10);
    ctx.insert_filter_state(state);

    let large_chunk =
        Bytes::from("event: response.created\ndata: {\"id\": \"resp_overflow_test_with_a_very_long_payload\"}\n\n");
    let mut body = Some(large_chunk);
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    assert_eq!(
        ctx.filter_metadata.get("responses.stream_parse_error"),
        Some("true"),
        "parse error should set metadata flag"
    );
}

#[test]
fn incomplete_client_tool_lifecycle_fails_closed() {
    use super::{
        CompletionState, StreamEventsState,
        client_tools::{ClientToolPhase, ClientToolStreamItem},
        validate_stream_end,
    };
    use crate::openai::responses::state::ClientToolRestore;

    let (_filter, mut ctx) = make_armed_context();
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    // Terminal so the only incomplete trigger is the stuck client-tool item.
    state.completion_state = CompletionState::TerminalLifecycle;
    state.client_tool_items.push(ClientToolStreamItem {
        key: "item:call_1".to_owned(),
        private_name: "custom_run_python".to_owned(),
        restore: ClientToolRestore::Custom,
        format: CustomInputFormat::Text,
        phase: ClientToolPhase::Opened,
        output_index: 0,
        item_id: Some("call_1".to_owned()),
    });
    ctx.insert_filter_state(state);

    validate_stream_end(&mut ctx);

    assert_eq!(
        ctx.filter_metadata.get("responses.stream_incomplete"),
        Some("true"),
        "incomplete client-tool lifecycle must flag the stream incomplete"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_error_code"),
        Some("server_error"),
        "incomplete client-tool lifecycle must fail closed"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_error_message"),
        Some("upstream Responses stream did not terminate cleanly"),
        "fail-closed metadata must carry the unclean-termination message"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "must skip persisting a truncated client-tool restore"
    );
}

#[tokio::test]
async fn output_item_done_replaces_by_index() {
    let (filter, mut ctx) = make_armed_context();

    let added = json!({"item": {"type": "message", "id": "item_1", "content": []}});
    let mut b1 = Some(make_sse_chunk("response.output_item.added", &added));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let done = json!({
        "output_index": 0,
        "item": {"type": "message", "id": "item_1", "content": [{"type": "output_text", "text": "final"}]}
    });
    let mut b2 = Some(make_sse_chunk("response.output_item.done", &done));
    filter.on_response_body(&mut ctx, &mut b2, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.output_items().len(), 1, "should replace, not append");
    assert!(
        state.output_items()[0]["content"][0]["text"] == "final",
        "should have updated content"
    );
}

#[tokio::test]
async fn terminal_incomplete_sets_status() {
    let (filter, mut ctx) = make_armed_context();

    let payload = json!({
        "id": "resp_inc",
        "status": "incomplete",
        "model": "gpt-4o",
        "created_at": 1_700_000_000,
        "output": [{"type": "message", "id": "item_1"}],
        "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
        "incomplete_details": {"reason": "max_output_tokens"}
    });
    let mut body = Some(make_sse_chunk("response.incomplete", &payload));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.response_object["id"], "resp_inc");
    assert_eq!(state.output_items().len(), 1);
    assert_eq!(ctx.filter_metadata.get("responses.status"), Some("incomplete"));
}

#[tokio::test]
async fn terminal_failed_sets_status() {
    let (filter, mut ctx) = make_armed_context();

    let payload = json!({
        "id": "resp_fail",
        "status": "failed",
        "model": "gpt-4o",
        "created_at": 1_700_000_000,
        "output": [],
        "usage": {"input_tokens": 5, "output_tokens": 0, "total_tokens": 5},
        "error": {"code": "server_error", "message": "internal failure"}
    });
    let mut body = Some(make_sse_chunk("response.failed", &payload));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.response_object["id"], "resp_fail");
    assert_eq!(state.output_items().len(), 0);
    assert_eq!(ctx.filter_metadata.get("responses.status"), Some("failed"));
}

#[tokio::test]
async fn output_item_done_replaces_by_id() {
    let (filter, mut ctx) = make_armed_context();

    let added = json!({"item": {"type": "message", "id": "item_A", "content": []}});
    let mut b1 = Some(make_sse_chunk("response.output_item.added", &added));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let done = json!({
        "item": {"type": "message", "id": "item_A", "content": [{"type": "output_text", "text": "replaced"}]}
    });
    let mut b2 = Some(make_sse_chunk("response.output_item.done", &done));
    filter.on_response_body(&mut ctx, &mut b2, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.output_items().len(), 1, "should replace by id, not append");
    assert_eq!(state.output_items()[0]["content"][0]["text"], "replaced");
}

#[tokio::test]
async fn upsert_tool_call_dedup() {
    let (filter, mut ctx) = make_armed_context();

    let item = json!({
        "item": {
            "type": "function_call",
            "id": "fc_dup",
            "call_id": "call_dup",
            "name": "search",
            "arguments": "",
            "status": "in_progress"
        },
        "output_index": 0
    });
    let mut b1 = Some(make_sse_chunk("response.output_item.added", &item));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let done1 = json!({"item_id": "fc_dup", "output_index": 0, "arguments": "{\"q\":\"v1\"}"});
    let mut b2 = Some(make_sse_chunk("response.function_call_arguments.done", &done1));
    filter.on_response_body(&mut ctx, &mut b2, false).await.unwrap();

    assert_eq!(ctx.extensions.get::<ResponsesState>().unwrap().output_items().len(), 1);

    let done2 = json!({"item_id": "fc_dup", "output_index": 0, "arguments": "{\"q\":\"v2\"}"});
    let mut b3 = Some(make_sse_chunk("response.function_call_arguments.done", &done2));
    filter.on_response_body(&mut ctx, &mut b3, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.output_items().len(), 1, "should replace, not append duplicate");
    assert_eq!(state.output_items()[0]["arguments"], "{\"q\":\"v2\"}");
}

#[tokio::test]
async fn function_call_done_without_prior_deltas() {
    let (filter, mut ctx) = make_armed_context();

    let item = json!({
        "item": {
            "type": "function_call",
            "id": "fc_no_delta",
            "call_id": "call_nd",
            "name": "get_time",
            "arguments": "",
            "status": "in_progress"
        },
        "output_index": 0
    });
    let mut b1 = Some(make_sse_chunk("response.output_item.added", &item));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let done = json!({
        "item_id": "fc_no_delta",
        "output_index": 0,
        "arguments": "{\"tz\":\"UTC\"}"
    });
    let mut b2 = Some(make_sse_chunk("response.function_call_arguments.done", &done));
    filter.on_response_body(&mut ctx, &mut b2, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.output_items().len(), 1);
    assert_eq!(
        state.output_items()[0]["arguments"],
        "{\"tz\":\"UTC\"}",
        "should use payload arguments when no deltas were accumulated"
    );
}

#[tokio::test]
async fn done_payload_wins_over_accumulated_deltas() {
    let (filter, mut ctx) = make_armed_context();

    let item = json!({
        "item": {
            "type": "function_call",
            "id": "fc_diff",
            "call_id": "call_diff",
            "name": "lookup",
            "arguments": "",
            "status": "in_progress"
        },
        "output_index": 0
    });
    let mut b1 = Some(make_sse_chunk("response.output_item.added", &item));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let delta = json!({"item_id": "fc_diff", "output_index": 0, "delta": "{\"from\":\"delta\"}"});
    let mut b2 = Some(make_sse_chunk("response.function_call_arguments.delta", &delta));
    filter.on_response_body(&mut ctx, &mut b2, false).await.unwrap();

    let done = json!({
        "item_id": "fc_diff",
        "output_index": 0,
        "arguments": "{\"from\":\"done_payload\"}"
    });
    let mut b3 = Some(make_sse_chunk("response.function_call_arguments.done", &done));
    filter.on_response_body(&mut ctx, &mut b3, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.output_items()[0]["arguments"],
        "{\"from\":\"done_payload\"}",
        "done-event arguments should take precedence over accumulated deltas"
    );
}

#[tokio::test]
async fn unknown_event_type_ignored() {
    let (filter, mut ctx) = make_armed_context();

    let payload = json!({"some_field": "some_value"});
    let mut body = Some(make_sse_chunk("response.future_event_type", &payload));
    let result = filter.on_response_body(&mut ctx, &mut body, false).await;

    assert!(result.is_ok(), "unknown event type should not error");
    assert!(body.is_some(), "body should pass through unchanged");
}

#[tokio::test]
async fn error_event_does_not_mutate_state() {
    let (filter, mut ctx) = make_armed_context();

    let payload = json!({"code": "server_error", "message": "something broke"});
    let mut body = Some(make_sse_chunk("error", &payload));
    let result = filter.on_response_body(&mut ctx, &mut body, false).await;

    assert!(result.is_ok(), "error event should not fail the filter");
    assert!(
        ctx.extensions.get::<ResponsesState>().is_none(),
        "error event should not create ResponsesState"
    );
}

#[tokio::test]
async fn error_after_terminal_lifecycle_is_accepted() {
    let (filter, mut ctx) = make_armed_context();

    let completed =
        json!({"id": "resp_1", "status": "completed", "model": "m", "created_at": 0, "output": [], "usage": {}});
    let mut b1 = Some(make_sse_chunk("response.completed", &completed));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let error = json!({"code": "server_error", "message": "late error"});
    let mut b2 = Some(make_sse_chunk("error", &error));
    let result = filter.on_response_body(&mut ctx, &mut b2, false).await;

    assert!(
        result.is_ok(),
        "first error after terminal lifecycle should be accepted"
    );
    assert!(
        ctx.filter_metadata.get("responses.stream_parse_error").is_none(),
        "accepted error should not set parse error"
    );
}

#[tokio::test]
async fn second_error_after_terminal_is_rejected() {
    let (filter, mut ctx) = make_armed_context();

    let completed =
        json!({"id": "resp_1", "status": "completed", "model": "m", "created_at": 0, "output": [], "usage": {}});
    let mut b1 = Some(make_sse_chunk("response.completed", &completed));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let error1 = json!({"code": "server_error", "message": "first error"});
    let mut b2 = Some(make_sse_chunk("error", &error1));
    filter.on_response_body(&mut ctx, &mut b2, false).await.unwrap();

    let error2 = json!({"code": "server_error", "message": "second error"});
    let mut b3 = Some(make_sse_chunk("error", &error2));
    filter.on_response_body(&mut ctx, &mut b3, false).await.unwrap();

    assert_eq!(
        ctx.filter_metadata.get("responses.stream_parse_error"),
        Some("true"),
        "second error event should be rejected as EventAfterTerminal"
    );
}

#[tokio::test]
async fn resumed_round_error_does_not_persist_prior_round_success() {
    // A successful round followed by a resumed round that only emits a provider
    // `error` must not persist the previous round's completed response as the
    // logical result. Re-arming invalidates the prior `response_object`, and the
    // error round never repopulates it, so `build_record` skips persistence.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));

    // Round 1: a completed response carrying a tool call, transitioning the loop.
    filter.arm(&mut ctx);
    let function_call = json!({
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "weather__get",
        "arguments": "{}",
        "status": "completed"
    });
    let mut terminal = Some(make_sse_chunk(
        "response.completed",
        &json!({
            "response": {"id": "resp_first", "status": "completed", "output": [function_call.clone()]},
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(&mut ctx, &mut terminal, false).await.unwrap();
    ctx.filter_results
        .entry("openai_mcp_connector")
        .or_default()
        .set("action", "loop")
        .unwrap();
    let mut first_eos = None;
    filter.on_response_body(&mut ctx, &mut first_eos, true).await.unwrap();
    assert_eq!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .response_object
            .get("id")
            .and_then(serde_json::Value::as_str),
        Some("resp_first"),
        "round 1 completion should populate the response object"
    );

    // Resume round 2.
    let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    state.iteration = 1;
    state.accumulated_output = vec![function_call, json!({"type": "mcp_call", "id": "mcp_1"})];
    mark_accumulated_output_executed(state);
    ctx.filter_results.remove("openai_mcp_connector");
    filter.arm(&mut ctx);

    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .response_object
            .is_null(),
        "re-arming must invalidate the prior round's response object"
    );

    // Round 2 emits only a provider error, with no terminal lifecycle event.
    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_second", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();
    let mut error = Some(make_sse_chunk(
        "error",
        &json!({"code": "server_error", "message": "backend exploded"}),
    ));
    filter.on_response_body(&mut ctx, &mut error, false).await.unwrap();

    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .response_object
            .is_null(),
        "a resumed provider error must not resurrect the prior round's success for persistence"
    );
}

#[tokio::test]
async fn tool_call_argument_bytes_cap_enforced() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_tool_call_argument_bytes: 20").unwrap();
    let filter = StreamEventsFilter::build(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.record_ai_metadata("openai_responses_request.format", "openai_responses".to_owned());
    ctx.record_ai_metadata("openai_responses_request.stream", "true".to_owned());
    ctx.current_filter_id = Some(0);

    filter.arm(&mut ctx);

    let item = json!({
        "item": {
            "type": "function_call",
            "id": "fc_big",
            "call_id": "call_big",
            "name": "big_fn",
            "arguments": "",
            "status": "in_progress"
        },
        "output_index": 0
    });
    let mut b1 = Some(make_sse_chunk("response.output_item.added", &item));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let delta1 = json!({"item_id": "fc_big", "output_index": 0, "delta": "0123456789"});
    let mut b2 = Some(make_sse_chunk("response.function_call_arguments.delta", &delta1));
    filter.on_response_body(&mut ctx, &mut b2, false).await.unwrap();

    let delta2 = json!({"item_id": "fc_big", "output_index": 0, "delta": "0123456789X"});
    let mut b3 = Some(make_sse_chunk("response.function_call_arguments.delta", &delta2));
    filter.on_response_body(&mut ctx, &mut b3, false).await.unwrap();

    let state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    assert!(
        !state.tool_call_args.contains_key("item:fc_big"),
        "exceeding max_tool_call_argument_bytes should drop the accumulator entry"
    );
    assert!(
        state.rejected_tool_call_args.contains("item:fc_big"),
        "an overflowing tool call should remain rejected"
    );
}

#[tokio::test]
async fn tool_call_argument_bytes_cap_rejects_restart_after_overflow() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_tool_call_argument_bytes: 20").unwrap();
    let filter = StreamEventsFilter::build(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.record_ai_metadata("openai_responses_request.format", "openai_responses".to_owned());
    ctx.record_ai_metadata("openai_responses_request.stream", "true".to_owned());
    ctx.current_filter_id = Some(0);
    filter.arm(&mut ctx);

    let item = json!({
        "item": {
            "type": "function_call",
            "id": "fc_restart",
            "call_id": "call_restart",
            "name": "restart_fn",
            "arguments": "",
            "status": "in_progress"
        },
        "output_index": 0
    });
    let mut added = Some(make_sse_chunk("response.output_item.added", &item));
    filter.on_response_body(&mut ctx, &mut added, false).await.unwrap();

    let oversized = json!({"item_id": "fc_restart", "output_index": 0, "delta": "012345678901234567890"});
    let mut delta = Some(make_sse_chunk("response.function_call_arguments.delta", &oversized));
    filter.on_response_body(&mut ctx, &mut delta, false).await.unwrap();

    let restart = json!({"item_id": "fc_restart", "output_index": 0, "delta": "{\"x\":1}"});
    let mut delta = Some(make_sse_chunk("response.function_call_arguments.delta", &restart));
    filter.on_response_body(&mut ctx, &mut delta, false).await.unwrap();

    let done = json!({"item_id": "fc_restart", "output_index": 0});
    let mut done_body = Some(make_sse_chunk("response.function_call_arguments.done", &done));
    filter.on_response_body(&mut ctx, &mut done_body, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.tool_calls.is_empty(),
        "a rejected tool call should not be finalized"
    );
    assert_eq!(state.output_items()[0]["arguments"], "");
    assert_eq!(state.output_items()[0]["status"], "in_progress");
}

#[tokio::test]
async fn tool_call_argument_bytes_cap_rejects_oversized_done_payload() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_tool_call_argument_bytes: 20").unwrap();
    let filter = StreamEventsFilter::build(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.record_ai_metadata("openai_responses_request.format", "openai_responses".to_owned());
    ctx.record_ai_metadata("openai_responses_request.stream", "true".to_owned());
    ctx.current_filter_id = Some(0);
    filter.arm(&mut ctx);

    let item = json!({
        "item": {
            "type": "function_call",
            "id": "fc_done_big",
            "call_id": "call_done_big",
            "name": "done_fn",
            "arguments": "",
            "status": "in_progress"
        },
        "output_index": 0
    });
    let mut added = Some(make_sse_chunk("response.output_item.added", &item));
    filter.on_response_body(&mut ctx, &mut added, false).await.unwrap();

    let done = json!({
        "item_id": "fc_done_big",
        "output_index": 0,
        "arguments": "012345678901234567890"
    });
    let mut done_body = Some(make_sse_chunk("response.function_call_arguments.done", &done));
    filter.on_response_body(&mut ctx, &mut done_body, false).await.unwrap();

    let retry = json!({
        "item_id": "fc_done_big",
        "output_index": 0,
        "arguments": "{\"x\":1}"
    });
    let mut retry_body = Some(make_sse_chunk("response.function_call_arguments.done", &retry));
    filter.on_response_body(&mut ctx, &mut retry_body, false).await.unwrap();

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.tool_calls.is_empty(),
        "an oversized done payload should keep the tool call rejected"
    );
    assert_eq!(state.output_items()[0]["arguments"], "");
    assert_eq!(state.output_items()[0]["status"], "in_progress");
}

#[tokio::test]
async fn tool_call_argument_bytes_within_limit() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("max_tool_call_argument_bytes: 50").unwrap();
    let filter = StreamEventsFilter::build(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.record_ai_metadata("openai_responses_request.format", "openai_responses".to_owned());
    ctx.record_ai_metadata("openai_responses_request.stream", "true".to_owned());
    ctx.current_filter_id = Some(0);

    filter.arm(&mut ctx);

    let item = json!({
        "item": {
            "type": "function_call",
            "id": "fc_ok",
            "call_id": "call_ok",
            "name": "small_fn",
            "arguments": "",
            "status": "in_progress"
        },
        "output_index": 0
    });
    let mut b1 = Some(make_sse_chunk("response.output_item.added", &item));
    filter.on_response_body(&mut ctx, &mut b1, false).await.unwrap();

    let delta = json!({"item_id": "fc_ok", "output_index": 0, "delta": "{\"k\":\"v\"}"});
    let mut b2 = Some(make_sse_chunk("response.function_call_arguments.delta", &delta));
    filter.on_response_body(&mut ctx, &mut b2, false).await.unwrap();

    let state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    assert_eq!(
        state.tool_call_args.get("item:fc_ok").unwrap(),
        "{\"k\":\"v\"}",
        "within-limit deltas should accumulate normally"
    );
}

#[tokio::test]
async fn on_response_disarms_for_non_2xx_status() {
    let (filter, mut ctx) = make_armed_context();
    assert!(
        ctx.get_filter_state::<StreamEventsState>().is_some(),
        "test setup should arm the SSE parser"
    );

    let resp = Box::leak(Box::new(crate::test_utils::make_response()));
    resp.status = http::StatusCode::BAD_REQUEST;
    resp.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    ctx.response_header = Some(resp);

    filter.on_response(&mut ctx).await.unwrap();

    assert!(
        ctx.get_filter_state::<StreamEventsState>().is_none(),
        "filter should be disarmed for non-2xx response"
    );
}

#[tokio::test]
async fn on_response_disarms_for_non_sse_content_type() {
    let (filter, mut ctx) = make_armed_context();

    let resp = Box::leak(Box::new(crate::test_utils::make_response()));
    resp.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    ctx.response_header = Some(resp);

    filter.on_response(&mut ctx).await.unwrap();

    assert!(
        ctx.get_filter_state::<StreamEventsState>().is_none(),
        "filter should be disarmed for non-SSE content type"
    );
}

#[tokio::test]
async fn on_response_stays_armed_for_sse_with_charset() {
    let (filter, mut ctx) = make_armed_context();
    ctx.extensions.insert(ResponsesState {
        local_completion_response_template: json!({
            "id":"resp_prior", "object":"response", "status":"completed", "output":[]
        }),
        ..ResponsesState::default()
    });

    let resp = Box::leak(Box::new(crate::test_utils::make_response()));
    resp.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    ctx.response_header = Some(resp);

    filter.on_response(&mut ctx).await.unwrap();

    assert!(
        ctx.get_filter_state::<StreamEventsState>().is_some(),
        "filter should stay armed for text/event-stream with charset parameter"
    );
    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .local_completion_response_template
            .is_null(),
        "upstream response headers make the request-side fallback unreachable"
    );
}

#[tokio::test]
async fn on_request_keeps_accept_encoding_when_not_arming() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.record_ai_metadata("openai_responses_request.format", "openai_responses".to_owned());
    ctx.record_ai_metadata("openai_responses_request.stream", "false".to_owned());
    ctx.current_filter_id = Some(0);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "non-streaming request should continue without arming"
    );
    assert!(
        ctx.get_filter_state::<StreamEventsState>().is_none(),
        "non-streaming request must not arm"
    );
    assert!(
        !ctx.request_headers_to_remove.contains(&http::header::ACCEPT_ENCODING),
        "Accept-Encoding must only be stripped when logical parsing is armed"
    );
}

#[tokio::test]
async fn on_response_disarms_for_content_encoded_sse() {
    let (filter, mut ctx) = make_armed_context();

    // A non-compliant backend returns a gzip-encoded event stream despite the
    // stripped Accept-Encoding. The raw SSE parser cannot decode it, so the
    // filter must decline rather than parse opaque bytes into a spurious error.
    let resp = Box::leak(Box::new(crate::test_utils::make_response()));
    resp.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    resp.headers
        .insert(http::header::CONTENT_ENCODING, http::HeaderValue::from_static("gzip"));
    ctx.response_header = Some(resp);

    filter.on_response(&mut ctx).await.unwrap();

    assert!(
        ctx.get_filter_state::<StreamEventsState>().is_none(),
        "filter should disarm for a Content-Encoding SSE response it cannot parse"
    );
}

#[tokio::test]
async fn disarmed_filter_passes_error_body_through() {
    let (filter, mut ctx) = make_armed_context();

    let resp = Box::leak(Box::new(crate::test_utils::make_response()));
    resp.status = http::StatusCode::BAD_REQUEST;
    resp.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    ctx.response_header = Some(resp);
    filter.on_response(&mut ctx).await.unwrap();

    let error_json = r#"{"error":{"message":"bad request","type":"invalid_request_error"}}"#;
    let mut body = Some(Bytes::from(error_json));
    filter.on_response_body(&mut ctx, &mut body, true).await.unwrap();

    assert_eq!(
        body.as_ref().unwrap().as_ref(),
        error_json.as_bytes(),
        "error body should pass through unchanged after disarming"
    );
}

#[tokio::test]
async fn on_response_preserves_content_length_when_not_armed() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.current_filter_id = Some(0);

    let resp = Box::leak(Box::new(crate::test_utils::make_response()));
    resp.headers
        .insert(http::header::CONTENT_LENGTH, http::HeaderValue::from_static("1234"));
    ctx.response_header = Some(resp);

    filter.on_response(&mut ctx).await.unwrap();

    assert!(
        ctx.response_header
            .as_ref()
            .unwrap()
            .headers
            .get(http::header::CONTENT_LENGTH)
            .is_some(),
        "Content-Length should be preserved when filter is not armed"
    );
}

#[tokio::test]
async fn apply_arm_does_not_cap_timeout_before_first_chunk() {
    use std::sync::Arc;

    use praxis_core::connectivity::{ConnectionOptions, Upstream};

    let yaml: serde_yaml::Value = serde_yaml::from_str("timeout_secs: 1").unwrap();
    let filter = StreamEventsFilter::build(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.record_ai_metadata("openai_responses_request.format", "openai_responses".to_owned());
    ctx.record_ai_metadata("openai_responses_request.stream", "true".to_owned());
    ctx.current_filter_id = Some(0);
    ctx.upstream = Some(Upstream {
        address: Arc::from("127.0.0.1:9"),
        authority: None,
        base_path: None,
        tls: None,
        connection: Arc::new(ConnectionOptions::default()),
    });

    filter.apply_arm_decision(&mut ctx, ArmDecision::Arm);

    assert!(
        ctx.upstream.as_ref().and_then(|u| u.connection.read_timeout).is_none(),
        "timeout_secs must not cap upstream reads before the first SSE chunk"
    );
}

#[tokio::test]
async fn apply_arm_does_not_cap_before_load_balancing() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("timeout_secs: 1").unwrap();
    let filter = StreamEventsFilter::build(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.current_filter_id = Some(0);
    ctx.upstream = None;

    filter.apply_arm_decision(&mut ctx, ArmDecision::Arm);

    assert!(
        StreamEventsFilter::is_armed(&ctx),
        "arming must still install parser state when ctx.upstream is unset"
    );
    assert!(
        ctx.upstream.is_none(),
        "timeout_secs cannot invent a peer before load balancing"
    );
}

#[tokio::test]
async fn apply_arm_keeps_a_tighter_cluster_read_timeout() {
    use std::{sync::Arc, time::Duration};

    use praxis_core::connectivity::{ConnectionOptions, Upstream};

    let yaml: serde_yaml::Value = serde_yaml::from_str("timeout_secs: 300").unwrap();
    let filter = StreamEventsFilter::build(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.current_filter_id = Some(0);
    ctx.upstream = Some(Upstream {
        address: Arc::from("127.0.0.1:9"),
        authority: None,
        base_path: None,
        tls: None,
        connection: Arc::new(ConnectionOptions {
            read_timeout: Some(Duration::from_millis(250)),
            ..ConnectionOptions::default()
        }),
    });

    filter.apply_arm_decision(&mut ctx, ArmDecision::Arm);

    assert_eq!(
        ctx.upstream.as_ref().and_then(|u| u.connection.read_timeout),
        Some(Duration::from_millis(250)),
        "arming must not relax a tighter cluster read timeout before the first chunk"
    );
}

#[test]
fn stream_deadline_is_none_before_first_chunk() {
    let (_filter, ctx) = make_armed_context();
    let state = ctx.get_filter_state::<StreamEventsState>().unwrap();
    assert!(
        super::stream_deadline_at(state).is_none(),
        "timeout_secs must not start before the first SSE chunk"
    );
}

#[tokio::test]
async fn stream_deadline_is_absolute_from_first_chunk() {
    use std::time::Duration;

    let (filter, mut ctx) = make_armed_context();
    let mut body = Some(make_sse_chunk("response.output_text.delta", &json!({"text": "hi"})));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    let state = ctx.get_filter_state::<StreamEventsState>().unwrap();
    let started = state.started_at.expect("first chunk must start the deadline");
    assert_eq!(
        super::stream_deadline_at(state),
        Some(started + state.timeout),
        "the cutoff must stay anchored at first-chunk + timeout_secs, not restart on each poll"
    );
    assert_eq!(state.timeout, Duration::from_secs(300));
}

#[tokio::test]
async fn first_chunk_recaps_absolute_deadline_onto_live_body() {
    use std::time::Duration;

    let (filter, mut ctx) = make_armed_context();
    let mut body = Some(make_sse_chunk("response.output_text.delta", &json!({"text": "hi"})));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    let state = ctx
        .get_filter_state::<StreamEventsState>()
        .expect("parser state must remain installed");
    let started = state.started_at.expect("first chunk must start the deadline");
    let expected = started + state.timeout;
    let applied = ctx
        .stream_deadline_cap()
        .expect("the first chunk must publish an absolute deadline");
    assert_eq!(applied, expected);
    assert!(
        state.timeout <= Duration::from_secs(300),
        "unexpected test timeout budget: {:?}",
        state.timeout
    );
}

#[tokio::test]
async fn stream_deadline_cap_shrinks_after_first_chunk() {
    use std::time::Duration;

    let (filter, mut ctx) = make_armed_context();
    let mut body = Some(make_sse_chunk("response.output_text.delta", &json!({"text": "hi"})));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    state.started_at.expect("first chunk must start the deadline");
    state.timeout = Duration::from_secs(1);
    let adjusted_started = std::time::Instant::now() - Duration::from_millis(750);
    state.started_at = Some(adjusted_started);
    let expected = adjusted_started + state.timeout;
    ctx.insert_filter_state(state);

    let mut body = Some(make_sse_chunk("response.output_text.delta", &json!({"text": "again"})));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    assert_eq!(
        ctx.stream_deadline_cap(),
        Some(expected),
        "each chunk must republish the same absolute cutoff, not a fresh relative timer"
    );
}

#[tokio::test]
async fn stream_deadline_caps_live_body_after_first_chunk() {
    use std::time::Duration;

    let (filter, mut ctx) = make_armed_context();
    let mut body = Some(make_sse_chunk("response.output_text.delta", &json!({"text": "hi"})));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    let started = state.started_at.expect("first chunk must start the deadline");
    state.timeout = Duration::from_secs(1);
    let expected = started + state.timeout;
    ctx.insert_filter_state(state);
    super::recap_stream_deadline(&mut ctx, expected);

    assert_eq!(
        ctx.stream_deadline_cap(),
        Some(expected),
        "absolute cutoff must be published on the live body"
    );
}

#[tokio::test]
async fn stream_deadline_recaps_live_body_on_irr_body_context() {
    use std::{sync::Arc, time::Duration};

    use praxis_core::connectivity::{ConnectionOptions, Upstream};

    let yaml: serde_yaml::Value = serde_yaml::from_str("timeout_secs: 1").unwrap();
    let filter = StreamEventsFilter::build(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.record_ai_metadata("openai_responses_request.format", "openai_responses".to_owned());
    ctx.record_ai_metadata("openai_responses_request.stream", "true".to_owned());
    ctx.current_filter_id = Some(0);
    ctx.upstream = Some(Upstream {
        address: Arc::from("127.0.0.1:9"),
        authority: None,
        base_path: None,
        tls: None,
        connection: Arc::new(ConnectionOptions {
            read_timeout: Some(Duration::from_secs(30)),
            ..ConnectionOptions::default()
        }),
    });

    filter.apply_arm_decision(&mut ctx, ArmDecision::Arm);

    // IRR reconstructs response-body contexts with upstream: None.
    ctx.upstream = None;
    let mut body = Some(make_sse_chunk("response.output_text.delta", &json!({"text": "hi"})));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    let started = state.started_at.expect("first chunk must start the deadline");
    state.timeout = Duration::from_secs(1);
    state.started_at = Some(started.checked_sub(Duration::from_millis(750)).unwrap_or(started));
    let expected = state.started_at.unwrap() + state.timeout;
    ctx.insert_filter_state(state);

    let mut body = Some(make_sse_chunk("response.output_text.delta", &json!({"text": "hi"})));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    assert_eq!(
        ctx.stream_deadline_cap(),
        Some(expected),
        "absolute cutoff must be published for the live body even when ctx.upstream is None"
    );
}

#[test]
fn io_before_first_chunk_is_not_a_stream_timeout() {
    use std::time::Instant;

    let (_filter, ctx) = make_armed_context();
    let state = ctx.get_filter_state::<StreamEventsState>().unwrap();
    assert!(
        !super::io_exceeded_stream_deadline(state, Instant::now()),
        "a transport reset before any SSE chunk is not the stream deadline"
    );
}

#[tokio::test]
async fn io_before_deadline_is_not_a_stream_timeout() {
    use std::time::{Duration, Instant};

    let (filter, mut ctx) = make_armed_context();
    let mut body = Some(make_sse_chunk("response.output_text.delta", &json!({"text": "hi"})));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    state.timeout = Duration::from_secs(300);
    assert!(
        !super::io_exceeded_stream_deadline(&state, Instant::now()),
        "a truncated chunk must not be labelled a timeout"
    );
}

#[tokio::test]
async fn io_after_deadline_is_a_stream_timeout() {
    use std::time::Duration;

    let (filter, mut ctx) = make_armed_context();
    let mut body = Some(make_sse_chunk("response.output_text.delta", &json!({"text": "hi"})));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    let started = state.started_at.expect("first chunk must start the deadline");
    state.timeout = Duration::from_secs(1);
    assert!(
        super::io_exceeded_stream_deadline(&state, started + Duration::from_secs(1)),
        "an Io abort after timeout_secs from the first chunk is the stream deadline"
    );
}

#[tokio::test]
async fn idle_timeout_does_not_fail_a_completed_sse_stream() {
    let (filter, mut ctx) = make_armed_context();

    let completed =
        json!({"id": "resp_1", "status": "completed", "model": "m", "created_at": 0, "output": [], "usage": {}});
    let mut body = Some(make_sse_chunk("response.completed", &completed));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    // Transport-level IdleTimeout cannot be injected here (`StreamTermination`
    // is crate-private). The completeness guard is the same function that
    // `record_idle_transport_timeout` calls before mark_stream_termination_handled.
    super::publish_idle_timeout_if_incomplete(&mut ctx);
    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();

    assert_eq!(
        ctx.get_filter_state::<StreamEventsState>()
            .map(|state| state.completion_state),
        Some(CompletionState::TerminalLifecycle),
        "response.completed must leave the parser in a terminal lifecycle"
    );
    assert!(
        ctx.filter_metadata.get("responses.stream_error_code").is_none(),
        "a terminal lifecycle event must not be rewritten as a transport timeout"
    );
    assert!(
        ctx.filter_metadata.get("responses.skip_persist").is_none(),
        "a completed SSE stream must remain persistable when the HTTP body closes slowly"
    );
}

#[tokio::test]
async fn idle_timeout_fails_an_open_sse_stream() {
    let (filter, mut ctx) = make_armed_context();

    let mut body = Some(make_sse_chunk("response.output_text.delta", &json!({"text": "hi"})));
    filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    super::publish_idle_timeout_if_incomplete(&mut ctx);

    assert_eq!(
        ctx.filter_metadata.get("responses.stream_error_code"),
        Some("server_error"),
        "an idle abort before a terminal event is a stream timeout"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.skip_persist"),
        Some("true"),
        "an incomplete idle abort must not be persisted"
    );
}

// Test helpers for Task 4 file_search classification/suppression tests
fn test_ctx_with_hosted_file_search_tool() -> praxis_filter::HttpFilterContext<'static> {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.current_filter_id = Some(0);
    let mut state = ResponsesState::default();
    state.tools = vec![json!({"type": "file_search", "vector_store_ids": ["vs_1"]})];
    ctx.extensions.insert(state);
    ctx
}

fn test_ctx_without_file_search_tool() -> praxis_filter::HttpFilterContext<'static> {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.current_filter_id = Some(0);
    let state = ResponsesState::default();
    ctx.extensions.insert(state);
    ctx
}

fn responses_event(event_type: &str, mut payload: serde_json::Value) -> crate::openai::sse::responses::ResponsesEvent {
    use crate::openai::sse::{SseFrame, responses::ResponsesEvent};
    // Ensure the payload has the required "type" field matching the event_type
    if let serde_json::Value::Object(ref mut obj) = payload {
        obj.insert("type".to_owned(), serde_json::Value::String(event_type.to_owned()));
    }
    let data = serde_json::to_vec(&payload).unwrap();
    let frame = SseFrame {
        event_type: Some(event_type.to_owned()),
        data,
    };
    ResponsesEvent::from_frame(&frame).unwrap()
}

impl StreamEventsFilter {
    fn test_filter() -> Self {
        Self {
            parser_config: crate::openai::sse::SseParserConfig {
                max_buffer_bytes: 10_485_760,
                max_events: 100_000,
                timeout: std::time::Duration::from_secs(300),
            },
            max_tool_call_argument_bytes: 1024 * 1024,
            max_accumulated_bytes: 64 * 1024 * 1024,
            max_output_items: 100_000,
        }
    }
}

#[test]
fn suppress_mode_drops_private_function_call_lifecycle() {
    use super::{StreamEventsState, append_logical_event, local_tools::LocalToolMode};

    // A private function_call(name=file_search) opened while a hosted file_search
    // tool is declared: its added/delta/done all suppressed (nothing emitted).
    let mut ctx = test_ctx_with_hosted_file_search_tool();
    let filter = StreamEventsFilter::test_filter();
    filter.arm(&mut ctx);
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();

    let added = responses_event(
        "response.output_item.added",
        json!({"output_index": 0, "item": {"id": "fc_1", "type": "function_call", "name": "file_search", "arguments": "{\"query\":\"x\"}"}}),
    );
    let delta = responses_event(
        "response.function_call_arguments.delta",
        json!({"item_id": "fc_1", "delta": "..."}),
    );
    let args_done = responses_event(
        "response.function_call_arguments.done",
        json!({"item_id": "fc_1", "arguments": "{\"query\":\"x\"}"}),
    );
    let item_done = responses_event(
        "response.output_item.done",
        json!({"output_index": 0, "item": {"id": "fc_1", "type": "function_call", "name": "file_search"}}),
    );
    let mut out = Vec::new();
    for event in [added, delta, args_done, item_done] {
        append_logical_event(&mut state, &mut ctx, event, &mut out);
    }
    assert!(
        out.is_empty(),
        "every event for a Suppress item (added/delta/arguments.done/output_item.done) must be dropped"
    );
    assert_eq!(state.local_tool_items.get("item:fc_1"), Some(&LocalToolMode::Suppress));
}

#[test]
fn native_file_search_closes_text_and_part_with_canonical_citations() {
    use super::{StreamEventsState, commit_chunk_events};

    let mut ctx = test_ctx_with_hosted_file_search_tool();
    let responses = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    responses.citation_files.insert("file-a".to_owned(), "a.txt".to_owned());
    let filter = StreamEventsFilter::test_filter();
    filter.arm(&mut ctx);
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    state.output_index_offset = 2;

    let out = commit_chunk_events(
        &mut state,
        &mut ctx,
        vec![
            responses_event(
                "response.output_text.done",
                json!({"item_id":"msg_1","output_index":0,"content_index":1,"text":"Résumé <|file-a|>."}),
            )
            .into(),
        ],
    )
    .unwrap();
    let frames = std::str::from_utf8(&out).unwrap();
    assert!(frames.contains(r#""text":"Résumé.""#), "{frames}");
    assert!(!frames.contains("<|file-a|>"), "{frames}");

    let out = commit_chunk_events(
        &mut state,
        &mut ctx,
        vec![
            responses_event(
                "response.content_part.done",
                json!({
                    "item_id":"msg_1", "output_index":0, "content_index":1,
                    "part": {"type":"output_text","text":"Résumé <|file-a|>.","annotations":[]},
                }),
            )
            .into(),
        ],
    )
    .unwrap();
    let events = citation_wire_events(&out);
    assert_eq!(events.len(), 2, "{events:?}");
    let annotation_added = &events[0];
    let part_done = &events[1];
    assert_eq!(annotation_added["type"], "response.output_text.annotation.added");
    assert_eq!(annotation_added["item_id"], "msg_1");
    assert_eq!(annotation_added["output_index"], 2);
    assert_eq!(annotation_added["content_index"], 1);
    assert_eq!(annotation_added["annotation_index"], 0);
    assert_eq!(annotation_added["sequence_number"], 1);
    assert_eq!(
        annotation_added["annotation"],
        json!({"type":"file_citation","file_id":"file-a","filename":"a.txt","index":6}),
    );
    assert_eq!(part_done["type"], "response.content_part.done");
    assert_eq!(part_done["part"]["text"], "Résumé.");
    assert_eq!(part_done["part"]["annotations"][0], annotation_added["annotation"]);
    assert_eq!(part_done["sequence_number"], 2);
}

/// Build one SSE chunk containing the three projections of a native text closeout.
fn native_citation_chunk(round: usize, text: &str, annotations: &serde_json::Value) -> Bytes {
    let item_id = format!("msg_{round}");
    let part = json!({"type":"output_text", "text":text, "annotations":annotations});
    let item = json!({"type":"message", "id":item_id, "role":"assistant", "content":[part.clone()]});
    let text_done = json!({"item_id":item_id, "output_index":0, "content_index":0, "text":text});
    let part_done = json!({"item_id":item_id, "output_index":0, "content_index":0, "part":part});
    let item_done = json!({"output_index":0, "item":item});
    let terminal = json!({"response":{"id":format!("resp_{round}"), "output":[item]}});
    let mut chunk = Vec::new();
    for (name, data) in [
        ("response.output_text.done", text_done),
        ("response.content_part.done", part_done),
        ("response.output_item.done", item_done),
        ("response.completed", terminal),
    ] {
        chunk.extend_from_slice(&make_sse_chunk(name, &data));
    }
    Bytes::from(chunk)
}

#[tokio::test]
async fn terminal_item_with_new_id_keeps_the_streamed_citations() {
    let (filter, mut ctx) = citation_stream_context(make_filter());
    let text = "A <|file-a|>";
    let part = json!({"type":"output_text","text":text,"annotations":[]});
    let item = json!({"type":"message","id":"msg_streamed","role":"assistant","content":[part]});
    let mut live = Some(citation_input(&[
        make_sse_chunk(
            "response.output_item.added",
            &json!({"output_index":0,"item":{"type":"message","id":"msg_streamed","role":"assistant","content":[]}}),
        ),
        make_sse_chunk(
            "response.output_text.done",
            &json!({"output_index":0,"content_index":0,"item_id":"msg_streamed","text":text}),
        ),
        make_sse_chunk(
            "response.content_part.done",
            &json!({"output_index":0,"content_index":0,"item_id":"msg_streamed","part":part}),
        ),
        make_sse_chunk("response.output_item.done", &json!({"output_index":0,"item":item})),
    ]));
    filter.on_response_body(&mut ctx, &mut live, false).await.unwrap();
    let events = citation_wire_events(live.as_ref().unwrap());
    let live_item = &events.last().unwrap()["item"];
    assert_eq!(live_item["content"][0]["text"], "A");
    assert_eq!(live_item["content"][0]["annotations"][0]["file_id"], "file-a");
    assert_eq!(
        events
            .iter()
            .filter(|event| event["type"] == "response.output_text.annotation.added")
            .count(),
        1
    );

    let mut terminal_item = item;
    terminal_item["id"] = json!("msg_terminal");
    let mut terminal = Some(make_sse_chunk(
        "response.completed",
        &json!({"response":{"id":"resp_1","status":"completed","output":[terminal_item]}}),
    ));
    filter.on_response_body(&mut ctx, &mut terminal, true).await.unwrap();
    let events = citation_wire_events(terminal.as_ref().unwrap());
    assert_eq!(events.len(), 1, "{events:?}");
    let completed = &events[0];
    assert_eq!(completed["type"], "response.completed", "{completed:?}");
    let terminal_item = &completed["response"]["output"][0];
    assert_eq!(terminal_item["id"], "msg_terminal");
    assert_eq!(terminal_item["content"], live_item["content"]);
    assert_eq!(ctx.filter_metadata.get("responses.skip_persist"), None);
}

#[tokio::test]
async fn terminal_reconciles_moved_and_merged_citation_messages() {
    for merged in [false, true] {
        let (filter, mut ctx) = citation_stream_context(make_filter());
        let message = |id, text| {
            json!({"type":"message","id":id,"role":"assistant","content":[
                {"type":"output_text","text":text,"annotations":[]}
            ]})
        };
        let first = message("msg_first", "One <|file-a|>.");
        let tool = json!({"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{}"});
        let last = message("msg_last", " Two.");
        let mut frames = Vec::new();
        for (index, item) in [&first, &tool, &last].into_iter().enumerate() {
            let payload = json!({"output_index":index,"item":item});
            frames.push(make_sse_chunk("response.output_item.added", &payload));
            frames.push(make_sse_chunk("response.output_item.done", &payload));
        }
        let mut live = Some(citation_input(&frames));
        filter.on_response_body(&mut ctx, &mut live, false).await.unwrap();
        let events = citation_wire_events(live.as_ref().unwrap());
        let annotations: Vec<_> = events
            .iter()
            .filter(|event| event["type"] == "response.output_text.annotation.added")
            .collect();
        assert_eq!(annotations.len(), 1, "{events:?}");
        assert_eq!(annotations[0]["item_id"], "msg_first");

        let (output, expected_index, expected_text) = if merged {
            (
                vec![message("msg_merged", "One <|file-a|>. Two."), tool],
                0,
                "One. Two.",
            )
        } else {
            (vec![tool, last, first], 2, "One.")
        };
        let mut terminal = Some(make_sse_chunk(
            "response.completed",
            &json!({"response":{"id":"resp_1","status":"completed","output":output}}),
        ));
        filter.on_response_body(&mut ctx, &mut terminal, true).await.unwrap();
        let events = citation_wire_events(terminal.as_ref().unwrap());
        assert_eq!(
            events.len(),
            1,
            "the terminal must not repeat the live citation event: {events:?}"
        );
        assert_eq!(events[0]["type"], "response.completed", "{events:?}");
        let part = &events[0]["response"]["output"][expected_index]["content"][0];
        assert_eq!(part["text"], expected_text);
        assert_eq!(part["annotations"], json!([annotations[0]["annotation"]]));
    }
}

#[tokio::test]
async fn renamed_terminal_does_not_spend_the_live_citation_allowance_again() {
    for (count, terminal_id) in [(1025, "msg_live"), (1025, "msg_terminal"), (2048, "msg_terminal")] {
        let (filter, mut ctx) = citation_stream_context(make_filter());
        let text = "A <|file-a|>".repeat(count);
        let part = json!({"type":"output_text","text":text,"annotations":[]});
        let item = json!({"type":"message","role":"assistant","id":"msg_live","content":[part]});
        let mut live = Some(citation_input(&[
            make_sse_chunk(
                "response.output_text.done",
                &json!({"output_index":0,"content_index":0,"item_id":"msg_live","text":text}),
            ),
            make_sse_chunk(
                "response.content_part.done",
                &json!({"output_index":0,"content_index":0,"item_id":"msg_live","part":part}),
            ),
            make_sse_chunk("response.output_item.done", &json!({"output_index":0,"item":item})),
        ]));
        filter.on_response_body(&mut ctx, &mut live, false).await.unwrap();
        let live_events = citation_wire_events(live.as_ref().unwrap());
        assert_eq!(
            live_events
                .iter()
                .filter(|event| event["type"] == "response.output_text.annotation.added")
                .count(),
            count
        );
        let live_part = &live_events.last().unwrap()["item"]["content"][0];

        let mut terminal_item = item;
        terminal_item["id"] = json!(terminal_id);
        let mut terminal = Some(make_sse_chunk(
            "response.completed",
            &json!({"response":{"id":"resp_1","status":"completed","output":[terminal_item]}}),
        ));
        filter.on_response_body(&mut ctx, &mut terminal, true).await.unwrap();
        let events = citation_wire_events(terminal.as_ref().unwrap());
        assert_eq!(events.len(), 1, "the terminal must not emit the citations again");
        assert_eq!(
            events[0]["type"], "response.completed",
            "{count} citations, {terminal_id}"
        );
        let terminal_item = &events[0]["response"]["output"][0];
        assert_eq!(terminal_item["id"], terminal_id);
        assert_eq!(&terminal_item["content"][0], live_part);
    }
}

#[tokio::test]
async fn regenerated_terminal_reconciles_a_citation_from_the_later_message() {
    for merged in [true, false] {
        let (filter, mut ctx) = citation_stream_context(make_filter());
        let message = |id, text| {
            json!({"type":"message","id":id,"role":"assistant","content":[
                {"type":"output_text","text":text,"annotations":[]}
            ]})
        };
        let tool = json!({"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{}"});
        let mut frames = Vec::new();
        for (index, id, text) in [(0, "msg_first", "Looking."), (2, "msg_later", " Two <|file-a|>.")] {
            if index == 2 {
                frames.push(make_sse_chunk(
                    "response.output_item.done",
                    &json!({"output_index":1,"item":tool}),
                ));
            }
            let item = message(id, text);
            frames.extend([
                make_sse_chunk(
                    "response.output_text.done",
                    &json!({"output_index":index,"content_index":0,"item_id":id,"text":text}),
                ),
                make_sse_chunk(
                    "response.content_part.done",
                    &json!({"output_index":index,"content_index":0,"item_id":id,"part":item["content"][0]}),
                ),
                make_sse_chunk("response.output_item.done", &json!({"output_index":index,"item":item})),
            ]);
        }
        let mut live = Some(citation_input(&frames));
        filter.on_response_body(&mut ctx, &mut live, false).await.unwrap();
        let live_events = citation_wire_events(live.as_ref().unwrap());
        let citations: Vec<_> = live_events
            .iter()
            .filter(|event| event["type"] == "response.output_text.annotation.added")
            .collect();
        assert_eq!(citations.len(), 1);
        assert_eq!(citations[0]["item_id"], "msg_later");

        let (text, expected) = if merged {
            ("Looking. Two <|file-a|>.", "Looking. Two.")
        } else {
            (" Two <|file-a|>.", " Two.")
        };
        let mut terminal = Some(make_sse_chunk(
            "response.completed",
            &json!({"response":{"id":"resp_1","status":"completed","output":[message("msg_terminal", text),tool]}}),
        ));
        filter.on_response_body(&mut ctx, &mut terminal, true).await.unwrap();
        let events = citation_wire_events(terminal.as_ref().unwrap());
        assert_eq!(events.len(), 1, "{events:?}");
        assert_eq!(events[0]["type"], "response.completed", "{events:?}");
        let part = &events[0]["response"]["output"][0]["content"][0];
        assert_eq!(part["text"], expected);
        assert_eq!(part["annotations"].as_array().unwrap().len(), 1);
        assert_eq!(part["annotations"][0]["file_id"], "file-a");
        assert_eq!(part["annotations"][0]["index"], expected.len() - 1);
    }
}

#[test]
fn native_citation_overflow_discards_all_projections_in_the_chunk() {
    use crate::openai::responses::file_search_dispatch::citations::MAX_CITATION_ANNOTATIONS;
    let (_, mut ctx) = make_armed_context();
    let state = ctx.extensions.get_or_insert_with(ResponsesState::default);
    state.citation_files.insert("file-a".into(), "a.txt".into());
    let annotation = json!({"type":"url_citation","start_index":0,"end_index":0,"url":"https://example.test"});
    let mut chunk = Some(native_citation_chunk(
        1,
        "A <|file-a|>",
        &json!(vec![annotation; MAX_CITATION_ANNOTATIONS]),
    ));
    super::process_chunk(&mut ctx, &mut chunk);
    assert!(
        chunk.is_none(),
        "a text-only projection must not escape a rejected part"
    );
    assert_eq!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));
    assert_eq!(
        ctx.extensions.get::<ResponsesState>().unwrap().logical_stream_sequence,
        0
    );

    let mut terminal = Some(make_sse_chunk("response.completed", &json!({"response":{"output":[]}})));
    super::process_chunk(&mut ctx, &mut terminal);
    assert!(terminal.is_none());
    assert!(ctx.get_filter_state::<StreamEventsState>().unwrap().stream_failed);
}

#[test]
fn native_citation_projection_shares_a_logical_budget_across_rearms() {
    use crate::openai::responses::file_search_dispatch::citations::MAX_CITATION_ANNOTATIONS;
    for extra in [0, 1] {
        let (filter, mut ctx) = make_armed_context();
        let state = ctx.extensions.get_or_insert_with(ResponsesState::default);
        state.citation_files.insert("file-a".into(), "a.txt".into());
        let half = MAX_CITATION_ANNOTATIONS / 2;
        let mut first = Some(native_citation_chunk(1, &"A <|file-a|>".repeat(half), &json!([])));
        super::process_chunk(&mut ctx, &mut first);
        let first_wire = std::str::from_utf8(first.as_ref().unwrap()).unwrap();
        assert!(!first_wire.contains("<|file-a|>"));
        assert!(!first_wire.contains("response.completed"));
        let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
        let round = std::mem::take(state.output_items_mut());
        assert_eq!(round[0]["content"][0]["text"], "A".repeat(half));
        state.accumulated_output.extend(round);
        state.iteration += 1;
        filter.arm(&mut ctx);

        let mut second = Some(native_citation_chunk(
            2,
            &"B <|file-a|>".repeat(half + extra),
            &json!([]),
        ));
        super::process_chunk(&mut ctx, &mut second);
        if extra == 0 {
            let second_wire = std::str::from_utf8(second.as_ref().unwrap()).unwrap();
            assert!(!second_wire.contains("<|file-a|>"));
            let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
            let round = std::mem::take(state.output_items_mut());
            state.accumulated_output.extend(round);
            super::finalize_logical_stream(&mut ctx, &mut second);
            let state = ctx.extensions.get::<ResponsesState>().unwrap();
            assert!(state.logical_stream_terminal_emitted);
            let output = state.output_items();
            assert_eq!(output[0]["content"][0]["text"], "A".repeat(half));
            assert_eq!(output[1]["content"][0]["text"], "B".repeat(half));
            assert_eq!(output[1]["content"][0]["annotations"].as_array().unwrap().len(), half);
        } else {
            assert!(
                second.is_none(),
                "round two must not publish closeout beyond the aggregate cap"
            );
            super::finalize_logical_stream(&mut ctx, &mut second);
            let error = std::str::from_utf8(second.as_ref().unwrap()).unwrap();
            assert!(error.contains("event: error"));
            assert!(!error.contains("response.completed"));
        }
    }
}

#[test]
fn native_citation_events_preserve_marker_free_provider_annotations_past_the_rewrite_cap() {
    use crate::openai::responses::file_search_dispatch::citations::MAX_CITATION_ANNOTATIONS;
    let (_, mut ctx) = make_armed_context();
    let state = ctx.extensions.get_or_insert_with(ResponsesState::default);
    state.citation_files.insert("file-a".into(), "a.txt".into());
    let annotation = json!({"type":"url_citation","start_index":0,"end_index":0,"url":"https://example.test"});
    let mut first = Vec::new();
    for content_index in 0..2 {
        first.extend_from_slice(&make_sse_chunk(
            "response.output_text.done",
            &json!({
                "item_id":"msg_a","output_index":0,"content_index":content_index,"text":"A",
            }),
        ));
        let count = MAX_CITATION_ANNOTATIONS / 2 + 1;
        for index in 0..count {
            first.extend_from_slice(&make_sse_chunk(
                "response.output_text.annotation.added",
                &json!({
                    "item_id":"msg_a","output_index":0,"content_index":content_index,
                    "annotation_index":index,"annotation":annotation,
                }),
            ));
        }
        first.extend_from_slice(&make_sse_chunk(
            "response.content_part.done",
            &json!({
                "item_id":"msg_a","output_index":0,"content_index":content_index,
                "part":{"type":"output_text","text":"A","annotations":vec![annotation.clone();count]},
            }),
        ));
    }
    let mut first = Some(Bytes::from(first));
    super::process_chunk(&mut ctx, &mut first);
    let wire = std::str::from_utf8(first.as_ref().unwrap()).unwrap();
    assert_eq!(
        wire.matches("event: response.output_text.annotation.added").count(),
        MAX_CITATION_ANNOTATIONS + 2
    );
    assert_eq!(wire.matches("event: response.content_part.done").count(), 2);
}

#[test]
fn native_citation_event_expansion_obeys_retained_byte_boundary() {
    let (_, mut ctx) = make_armed_context();
    let name = "n".repeat(1024);
    let item_id = "\"".repeat(256);
    let files = [(String::from("file-a"), name.clone())].into();
    let part = json!({"type":"output_text","text":"A <|file-a|>","annotations":[]});
    let annotation = json!({"type":"file_citation","file_id":"file-a","filename":name,"index":1});
    let staging =
        crate::openai::responses::file_search_dispatch::citations::text_staging_bytes(&part, &files, true).unwrap();
    let annotation_bytes = serde_json::to_vec(&[annotation]).unwrap().len();
    let event = (serde_json::to_vec(&item_id).unwrap().len() + 320 + annotation_bytes) * 4;
    let retained_part = (serde_json::to_vec(&"A").unwrap().len() + annotation_bytes) * 4 + 11 * 512 + item_id.len();
    for extra in [0, 1] {
        let mut budget = SimpleBudget::new(1_048_576, 0).unwrap();
        let remaining = budget.remaining_bytes().unwrap();
        assert!(budget.reserve_additional_input(remaining - staging - event - retained_part + extra));
        ctx.extensions.insert(ResponsesState {
            simple_budget: Some(budget),
            citation_files: files.clone(),
            ..ResponsesState::default()
        });
        let mut citation = super::citation_closeout::CitationCloseout::new(1_048_576);
        let result = citation.prepare_chunk(
            &mut ctx,
            vec![
                responses_event(
                    "response.content_part.done",
                    json!({"item_id":item_id,"output_index":0,"content_index":0,"part":part}),
                )
                .into(),
            ],
        );
        if extra == 0 {
            assert_eq!(result.unwrap().len(), 2);
        } else {
            assert!(matches!(result, Err(SseParseError::RetainedPayloadLimitExceeded)));
        }
    }
}

#[test]
fn citation_staging_charges_only_events_still_queued() {
    let headroom = |with_staging| {
        let (_, mut ctx) = citation_stream_context(make_filter());
        let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
        let response = ctx.extensions.get_mut::<ResponsesState>().unwrap();
        response.simple_budget = SimpleBudget::new(1_048_576, 0);
        if with_staging {
            response.client_tool_lowering.insert(
                "shell".into(),
                LoweredClientTool {
                    original_name: "shell".into(),
                    namespace: None,
                    restore: ClientToolRestore::Shell,
                    format: CustomInputFormat::Text,
                },
            );
        }

        let shell_added = |index, id, call| {
            responses_event(
                "response.output_item.added",
                json!({"output_index":index,"item":{
                    "type":"function_call","id":id,"call_id":call,"name":"shell","arguments":""
                }}),
            )
            .into()
        };
        let part_done = |index, id| {
            responses_event(
                "response.content_part.done",
                json!({"item_id":id,"output_index":index,"content_index":0,
                       "part":{"type":"output_text","text":"A <|file-a|>","annotations":[]}}),
            )
            .into()
        };
        let remaining = |ctx: &praxis_filter::HttpFilterContext<'_>| {
            ctx.extensions
                .get::<ResponsesState>()
                .unwrap()
                .simple_budget
                .unwrap()
                .remaining_bytes()
                .unwrap()
        };

        let wire = super::commit_chunk_events(
            &mut state,
            &mut ctx,
            vec![
                shell_added(1, "fc_first", "call_first"),
                shell_added(3, "fc_later", "call_later"),
                responses_event(
                    "response.output_text.delta",
                    json!({"item_id":"msg_later","output_index":4,"content_index":0,"delta":"later"}),
                )
                .into(),
                part_done(0, "msg_first"),
            ],
        )
        .unwrap();
        assert_eq!(state.client_tool_staged.len(), usize::from(with_staging));
        assert!(citation_wire_events(&wire).iter().any(|event| {
            event["type"] == "response.output_text.annotation.added" && event["item_id"] == "msg_first"
        }));
        let published = remaining(&ctx);
        let wire = super::commit_chunk_events(&mut state, &mut ctx, vec![part_done(2, "msg_middle")]).unwrap();
        assert_eq!(wire.is_empty(), with_staging);
        let waiting = remaining(&ctx);

        super::commit_chunk_events(
            &mut state,
            &mut ctx,
            vec![
                responses_event(
                    "response.function_call_arguments.done",
                    json!({"output_index":1,"item_id":"fc_first","arguments":"{\"commands\":[\"pwd\"]}"}),
                )
                .into(),
            ],
        )
        .unwrap();
        assert_eq!(state.client_tool_staged.len(), usize::from(with_staging));
        (published, waiting, remaining(&ctx))
    };

    let (published, waiting, released) = headroom(true);
    let (baseline_published, baseline_waiting, baseline_released) = headroom(false);
    assert_eq!(published, baseline_published);
    assert!(waiting < baseline_waiting);
    assert_eq!(released, baseline_released);
}

#[test]
fn citation_chunk_settles_scratch_on_publication_and_rejection() {
    let (_, mut ctx) = citation_stream_context(make_filter());
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    let response = ctx.extensions.get_mut::<ResponsesState>().unwrap();
    let mut budget = SimpleBudget::new(1_048_576, 0).unwrap();
    let remaining = budget.remaining_bytes().unwrap();
    assert!(budget.reserve_additional_input(remaining - 50_000));
    response.simple_budget = Some(budget);
    let text = format!("{} <|file-a|>", "A".repeat(32_768));

    for content_index in 0..2 {
        assert!(
            super::commit_chunk_events(
                &mut state,
                &mut ctx,
                vec![
                    responses_event(
                        "response.output_text.done",
                        json!({
                            "item_id":"msg_1","output_index":0,"content_index":content_index,"text":text,
                        })
                    )
                    .into(),
                ]
            )
            .is_ok()
        );
    }
    let remaining = |ctx: &praxis_filter::HttpFilterContext<'_>| {
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .simple_budget
            .unwrap()
            .remaining_bytes()
            .unwrap()
    };
    let before = remaining(&ctx);
    assert!(before > 49_000, "only the retained offset ranges should remain charged");
    let result = super::commit_chunk_events(
        &mut state,
        &mut ctx,
        vec![
            responses_event(
                "response.output_text.done",
                json!({
                    "item_id":"msg_1","output_index":0,"content_index":2,"text":text,
                }),
            )
            .into(),
            responses_event(
                "response.content_part.done",
                json!({
                    "item_id":"msg_1","output_index":0,"content_index":2,
                    "part":{"type":"output_text","text":"A","annotations":[]}
                }),
            )
            .into(),
        ],
    );
    assert!(matches!(result, Err(SseParseError::InconsistentCitationCloseout)));
    assert_eq!(remaining(&ctx), before);
}

#[test]
fn repeating_a_part_with_malformed_markers_does_not_spend_its_scan_budget_again() {
    let (_, mut ctx) = citation_stream_context(make_filter());
    let text = "<|file-bad.dot|>".repeat(2049);
    let mut input = Some(native_citation_chunk(1, &text, &json!([])));
    super::process_chunk(&mut ctx, &mut input);
    let wire = std::str::from_utf8(input.as_ref().unwrap()).unwrap();
    assert!(wire.contains("event: response.output_item.done"));
    assert!(wire.contains(&text));
}

#[test]
fn cached_citation_parts_obey_the_accumulation_limit_without_simple_budget() {
    for (prefix, filename, frame_fits) in [(2048, 5, false), (0, 1024, true)] {
        let (_, mut ctx) = citation_stream_context(make_filter_from("max_accumulated_bytes: 1024"));
        let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
        assert!(state.simple_budget.is_none());
        state.citation_files.insert("file-a".into(), "a".repeat(filename));
        let frame = make_sse_chunk(
            "response.content_part.done",
            &json!({
                "item_id":"msg_1","output_index":0,"content_index":0,
                "part":{"type":"output_text","text":format!("{} <|file-a|>", "x".repeat(prefix)),"annotations":[]}
            }),
        );
        assert_eq!(frame.len() < 1024, frame_fits);
        let mut input = Some(frame);
        super::process_chunk(&mut ctx, &mut input);
        assert!(input.is_none(), "the oversized closeout must publish no bytes");
        assert_eq!(ctx.filter_metadata.get("responses.stream_parse_error"), Some("true"));
    }
}

#[tokio::test]
async fn text_closeout_offsets_obey_the_accumulation_limit_without_simple_budget() {
    use std::collections::HashMap;

    use crate::openai::responses::file_search_dispatch::citations::{CitationBudget, annotate_text_done};

    // One range per marker, without also consuming the generated-annotation budget.
    let text = "A<|file-x|>".repeat(2049);
    let payload = json!({
        "type":"response.output_text.done","output_index":0,"content_index":0,"item_id":"msg_1","text":text,
    });
    let frame = make_sse_chunk("response.output_text.done", &payload);
    let raw_bytes = serde_json::to_vec(&payload).unwrap().len();
    let offsets = annotate_text_done(&mut payload.clone(), &HashMap::new(), &mut CitationBudget::default())
        .unwrap()
        .unwrap();
    let expansion = offsets
        .retained_bytes()
        .checked_sub(text.len())
        .expect("the offset buffer must expand");
    let exact_limit = raw_bytes + expansion;
    assert!(frame.len() < exact_limit - 1, "the incoming frame fits both limits");

    for limit in [exact_limit - 1, exact_limit] {
        let (filter, mut ctx) = citation_stream_context(make_filter_from(&format!("max_accumulated_bytes: {limit}")));
        assert!(ctx.extensions.get::<ResponsesState>().unwrap().simple_budget.is_none());
        let mut input = Some(frame.clone());
        filter.on_response_body(&mut ctx, &mut input, false).await.unwrap();
        if limit == exact_limit {
            let events = citation_wire_events(input.as_ref().unwrap());
            assert_eq!(events[0]["text"], "A".repeat(2049));
        } else {
            assert!(input.is_none(), "over-limit offsets must prevent publication");
            assert_eq!(ctx.filter_metadata.get("responses.stream_parse_error"), Some("true"));
        }
    }
}

/// Create a stream with an active native file-search citation context.
fn citation_stream_context(
    filter: StreamEventsFilter,
) -> (StreamEventsFilter, praxis_filter::HttpFilterContext<'static>) {
    let (filter, mut ctx) = make_armed_context_with_filter(filter);
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    let state = ctx.extensions.get_or_insert_with(ResponsesState::default);
    state.citation_files.insert("file-a".into(), "a.txt".into());
    (filter, ctx)
}

/// An annotation received before the corresponding part closes.
fn provider_annotation(content_index: usize, title: &str) -> Bytes {
    make_sse_chunk(
        "response.output_text.annotation.added",
        &json!({
            "item_id":"msg_1", "output_index":0, "content_index":content_index, "annotation_index":0,
            "annotation":{"type":"url_citation","start_index":0,"end_index":0,
                          "url":"https://example.test","title":title}
        }),
    )
}

/// Concatenate complete SSE frames into one input chunk.
fn citation_input(frames: &[Bytes]) -> Bytes {
    Bytes::from(frames.concat())
}

/// Parse the JSON payloads from the public stream in their wire order.
fn citation_wire_events(wire: &[u8]) -> Vec<serde_json::Value> {
    std::str::from_utf8(wire)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|payload| serde_json::from_str(payload).unwrap())
        .collect()
}

#[tokio::test]
async fn pending_provider_annotations_arrive_in_order_before_terminal() {
    for terminal in [
        None,
        Some("error"),
        Some("response.incomplete"),
        Some("response.failed"),
        Some("response.completed"),
    ] {
        let (filter, mut ctx) = citation_stream_context(make_filter());
        let mut annotations = Some(citation_input(&[
            provider_annotation(1, "first-citation"),
            provider_annotation(0, "second-citation"),
        ]));
        filter
            .on_response_body(&mut ctx, &mut annotations, false)
            .await
            .unwrap();
        assert!(annotations.is_none(), "annotations wait for finalized text");
        let mut last = terminal.map(|kind| make_sse_chunk(kind, &json!({"response":{"id":"resp","output":[]}})));
        filter.on_response_body(&mut ctx, &mut last, true).await.unwrap();
        let wire = std::str::from_utf8(last.as_ref().unwrap()).unwrap();
        let first = wire.find("first-citation").unwrap();
        let second = wire.find("second-citation").unwrap();
        let terminal = wire.find(&format!("event: {}", terminal.unwrap_or("error"))).unwrap();
        assert!(first < second && second < terminal, "{wire}");
        assert_eq!(wire.matches("event: response.output_text.annotation.added").count(), 2);
    }
}

#[test]
fn continuing_round_flushes_pending_provider_annotations_before_rearm() {
    let (filter, mut ctx) = citation_stream_context(make_filter());
    let mut before = Some(provider_annotation(0, "previous-round"));
    super::process_chunk(&mut ctx, &mut before);
    assert!(before.is_none());
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    let mut wire = Vec::new();
    super::finalize_emit_terminal(&mut ctx, &mut state, &mut wire, true);
    assert!(std::str::from_utf8(&wire).unwrap().contains("previous-round"));
    ctx.insert_filter_state(state);
    filter.arm(&mut ctx);
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    assert!(state.citation_closeout.take_pending().is_empty());
}

#[tokio::test]
async fn later_closeout_publishes_canonical_annotations_for_unfinished_parts() {
    for (closeout, early_annotation) in [
        ("response.output_item.done", true),
        ("response.incomplete", true),
        ("response.output_item.done", false),
        ("response.incomplete", false),
    ] {
        let (filter, mut ctx) = citation_stream_context(make_filter());
        let stale = json!({
            "type":"url_citation","start_index":0,"end_index":0,"url":"https://example.test","title":"stale-citation"
        });
        let unchanged = json!({
            "type":"url_citation","start_index":0,"end_index":0,"url":"https://example.test","title":"unchanged-citation"
        });
        let item = json!({"type":"message","role":"assistant","id":"msg_1","content":[
            {"type":"output_text","text":"<|file-a|>A","annotations":[stale]},
            {"type":"output_text","text":"B","annotations":[unchanged]}
        ]});
        let terminal = closeout == "response.incomplete";
        let payload = if terminal {
            json!({"response":{"id":"resp","status":"incomplete","output":[item]}})
        } else {
            json!({"output_index":0,"item":item})
        };
        let mut frames = Vec::new();
        if early_annotation {
            frames.push(provider_annotation(0, "stale-citation"));
        }
        frames.push(provider_annotation(1, "unchanged-citation"));
        frames.push(make_sse_chunk(closeout, &payload));
        let mut input = Some(citation_input(&frames));
        filter.on_response_body(&mut ctx, &mut input, terminal).await.unwrap();
        let events = citation_wire_events(input.as_ref().unwrap());
        let (closing, annotations) = events.split_last().unwrap();
        assert_eq!(closing["type"], closeout, "{events:?}");
        let item = if terminal {
            &closing["response"]["output"][0]
        } else {
            &closing["item"]
        };
        let canonical = json!({"type":"file_citation","file_id":"file-a","filename":"a.txt","index":0});
        assert_eq!(item["content"][0]["text"], "A");
        assert_eq!(item["content"][0]["annotations"], json!([canonical]));
        assert_eq!(item["content"][1]["annotations"], json!([unchanged]));
        assert_eq!(annotations.len(), 2, "{events:?}");
        for event in annotations {
            assert_eq!(event["type"], "response.output_text.annotation.added");
            let expected = match event["content_index"].as_u64() {
                Some(0) => Some(&canonical),
                Some(1) => Some(&unchanged),
                _ => None,
            };
            assert_eq!(Some(&event["annotation"]), expected);
        }
        assert_ne!(annotations[0]["content_index"], annotations[1]["content_index"]);
    }
}

#[test]
fn later_search_cannot_add_citations_to_a_closed_round() {
    for initially_active in [true, false] {
        let (filter, mut ctx) = citation_stream_context(make_filter());
        let first_text = "A <|file-late|>";
        if !initially_active {
            ctx.extensions
                .get_mut::<ResponsesState>()
                .unwrap()
                .citation_files
                .clear();
        }
        let mut first = Some(native_citation_chunk(1, first_text, &json!([])));
        super::process_chunk(&mut ctx, &mut first);
        let events = citation_wire_events(first.as_ref().unwrap());
        assert_eq!(events.last().unwrap()["type"], "response.output_item.done");
        let first_part = &events.last().unwrap()["item"]["content"][0];
        assert_eq!(first_part["text"], if initially_active { "A" } else { first_text });
        assert_eq!(first_part["annotations"], json!([]));

        ctx.filter_results
            .entry("openai_agentic_loop")
            .or_default()
            .set("action", "loop")
            .unwrap();
        super::finalize_logical_stream(&mut ctx, &mut first);
        let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
        let round = std::mem::take(state.output_items_mut());
        state.accumulated_output.extend(round);
        state.iteration += 1;
        state.citation_files.insert("file-late".into(), "late.txt".into());
        ctx.filter_results
            .entry("openai_agentic_loop")
            .or_default()
            .set("action", "done")
            .unwrap();
        filter.arm(&mut ctx);

        let mut second = Some(native_citation_chunk(2, "B <|file-late|>", &json!([])));
        super::process_chunk(&mut ctx, &mut second);
        let state = ctx.extensions.get_mut::<ResponsesState>().unwrap();
        let round = std::mem::take(state.output_items_mut());
        state.accumulated_output.extend(round);
        super::finalize_logical_stream(&mut ctx, &mut second);
        let events = citation_wire_events(second.as_ref().unwrap());
        let terminal = events.last().unwrap();
        assert_eq!(terminal["type"], "response.completed");
        let output = &terminal["response"]["output"];
        assert_eq!(&output[0]["content"][0], first_part);
        assert_eq!(output[1]["content"][0]["text"], "B");
        assert_eq!(
            output[1]["content"][0]["annotations"],
            json!([{"type":"file_citation","file_id":"file-late","filename":"late.txt","index":1}])
        );
    }
}

#[tokio::test]
async fn rejected_chunk_neither_leaks_nor_loses_pending_provider_annotations() {
    let (filter, mut ctx) = citation_stream_context(make_filter_from("max_output_items: 1"));
    let first_item = make_sse_chunk(
        "response.output_item.added",
        &json!({
            "output_index":0, "item":{"type":"message","id":"msg_1","role":"assistant","content":[]}
        }),
    );
    let mut admitted = Some(citation_input(&[
        first_item,
        provider_annotation(0, "committed-citation"),
    ]));
    filter.on_response_body(&mut ctx, &mut admitted, false).await.unwrap();
    assert!(
        !std::str::from_utf8(admitted.as_ref().unwrap())
            .unwrap()
            .contains("committed-citation")
    );

    let mut rejected = Some(citation_input(&[
        make_sse_chunk(
            "response.output_text.done",
            &json!({
                "item_id":"msg_1","output_index":0,"content_index":0,"text":"A"
            }),
        ),
        provider_annotation(1, "uncommitted-citation"),
        make_sse_chunk(
            "response.output_item.added",
            &json!({
                "output_index":1, "item":{"type":"message","id":"msg_2","role":"assistant","content":[]}
            }),
        ),
    ]));
    filter.on_response_body(&mut ctx, &mut rejected, false).await.unwrap();
    assert!(rejected.is_none());
    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    let wire = std::str::from_utf8(eos.as_ref().unwrap()).unwrap();
    assert!(!wire.contains("uncommitted-citation"));
    assert!(
        wire.find("committed-citation").unwrap() < wire.find("event: error").unwrap(),
        "{wire}"
    );
}

#[test]
fn mismatched_citation_closeout_is_a_parse_error() {
    let (_, mut ctx) = citation_stream_context(make_filter());
    let mut input = Some(citation_input(&[
        make_sse_chunk(
            "response.output_text.done",
            &json!({
                "item_id":"msg_1","output_index":0,"content_index":0,"text":"A"
            }),
        ),
        make_sse_chunk(
            "response.content_part.done",
            &json!({
                "item_id":"msg_1","output_index":0,"content_index":0,
                "part":{"type":"output_text","text":"A <|file-a|>","annotations":[]}
            }),
        ),
    ]));
    super::process_chunk(&mut ctx, &mut input);
    assert!(input.is_none());
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_error_message"),
        Some("upstream Responses text and content-part closeouts disagree")
    );
    assert!(
        !ctx.get_filter_state::<StreamEventsState>()
            .unwrap()
            .retained_budget_failed
    );
}

#[test]
fn client_function_call_without_hosted_tool_passes_through() {
    use super::{StreamEventsState, append_logical_event};

    // has_file_search_tool == false: not suppressed, reaches the wire (P1 round-11).
    let mut ctx = test_ctx_without_file_search_tool();
    let filter = StreamEventsFilter::test_filter();
    filter.arm(&mut ctx);
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    let added = responses_event(
        "response.output_item.added",
        json!({"output_index": 0, "item": {"id": "fc_1", "type": "function_call", "name": "file_search"}}),
    );
    let mut out = Vec::new();
    append_logical_event(&mut state, &mut ctx, added, &mut out);
    assert!(
        !out.is_empty(),
        "client function_call must pass through when no hosted tool is declared"
    );
    assert!(
        state.local_tool_items.is_empty(),
        "nothing classified without a hosted tool"
    );
}

#[test]
fn native_hybrid_drops_pending_done_and_passes_opening() {
    use super::{StreamEventsState, append_logical_event};

    let mut ctx = test_ctx_with_hosted_file_search_tool();
    let filter = StreamEventsFilter::test_filter();
    filter.arm(&mut ctx);
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    let added = responses_event(
        "response.output_item.added",
        json!({"output_index": 0, "item": {"id": "fs_1", "type": "file_search_call", "status": "searching"}}),
    );
    let pending_done = responses_event(
        "response.output_item.done",
        json!({"output_index": 0, "item": {"id": "fs_1", "type": "file_search_call", "status": "searching"}}),
    );
    let mut out = Vec::new();
    append_logical_event(&mut state, &mut ctx, added, &mut out);
    assert!(!out.is_empty(), "native opening passes through");
    out.clear();
    append_logical_event(&mut state, &mut ctx, pending_done, &mut out);
    assert!(
        out.is_empty(),
        "a still-pending output_item.done is dropped (no double-done)"
    );
    assert!(
        state.local_tool_items.contains_key("item:fs_1"),
        "item stays registered for EOS synthesis"
    );
}

#[test]
fn native_terminal_done_passes_and_cancels_synthesis() {
    use super::{StreamEventsState, append_logical_event};

    let mut ctx = test_ctx_with_hosted_file_search_tool();
    let filter = StreamEventsFilter::test_filter();
    filter.arm(&mut ctx);
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    let added = responses_event(
        "response.output_item.added",
        json!({"output_index": 0, "item": {"id": "fs_1", "type": "file_search_call", "status": "searching"}}),
    );
    let terminal_done = responses_event(
        "response.output_item.done",
        json!({"output_index": 0, "item": {"id": "fs_1", "type": "file_search_call", "status": "completed", "results": []}}),
    );
    let mut out = Vec::new();
    append_logical_event(&mut state, &mut ctx, added, &mut out);
    out.clear();
    append_logical_event(&mut state, &mut ctx, terminal_done, &mut out);
    assert!(!out.is_empty(), "a terminal (completed) done passes through");
    assert!(
        !state.local_tool_items.contains_key("item:fs_1"),
        "keys removed → EOS synthesis cancelled"
    );
    assert!(!state.local_tool_items.contains_key("index:0"));
    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .provider_streamed_terminal_ids
            .contains("fs_1"),
        "provider-streamed terminal id recorded so the EOS reconcile skips re-queuing it (P1)"
    );
}

#[test]
fn native_failed_done_records_observation_for_reconcile_skip() {
    use super::{StreamEventsState, append_logical_event};

    // #313 P1: a provider-streamed FAILED (or incomplete) native done also passes through
    // and must be recorded — the reconcile skips by observed membership, not status, so a
    // synthesized tail cannot duplicate this live terminal done.
    let mut ctx = test_ctx_with_hosted_file_search_tool();
    let filter = StreamEventsFilter::test_filter();
    filter.arm(&mut ctx);
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    let added = responses_event(
        "response.output_item.added",
        json!({"output_index": 0, "item": {"id": "fs_9", "type": "file_search_call", "status": "searching"}}),
    );
    let failed_done = responses_event(
        "response.output_item.done",
        json!({"output_index": 0, "item": {"id": "fs_9", "type": "file_search_call", "status": "failed"}}),
    );
    let mut out = Vec::new();
    append_logical_event(&mut state, &mut ctx, added, &mut out);
    out.clear();
    append_logical_event(&mut state, &mut ctx, failed_done, &mut out);
    assert!(!out.is_empty(), "a terminal (failed) done passes through");
    assert!(
        !state.local_tool_items.contains_key("item:fs_9"),
        "keys removed → EOS synthesis cancelled"
    );
    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .provider_streamed_terminal_ids
            .contains("fs_9"),
        "a provider-streamed FAILED native is recorded so reconcile skips it (P1)"
    );
}

#[tokio::test]
async fn logical_stream_finalize_clears_provider_streamed_terminal_ids() {
    // #313 P1 (DoS bound): file_search's EOS reconcile (a prior response-phase filter) consumes
    // this round's observation set; finalize must clear it so it cannot accumulate across IRR
    // continuation rounds and bypass max_state_bytes. Seeding it stands in for a round in which
    // stream_events observed a provider-streamed native terminal done.
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    // Unit tests cannot construct the IRR-owned `IterationState`; arm directly.
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_first", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    let mut terminal = Some(make_sse_chunk(
        "response.completed",
        &json!({
            "response": {"id": "resp_first", "status": "completed", "output": []},
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(&mut ctx, &mut terminal, false).await.unwrap();

    ctx.extensions
        .get_mut::<ResponsesState>()
        .unwrap()
        .provider_streamed_terminal_ids
        .insert("fs_round_n".to_owned());

    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();

    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .provider_streamed_terminal_ids
            .is_empty(),
        "finalize must clear the per-round observation set so it cannot grow across IRR rounds (P1 DoS bound)"
    );
}

#[test]
fn logical_stream_continues_recognizes_owner_loop() {
    use super::logical_stream_continues;

    // After the #1046 unification the loop owner (`openai_agentic_loop`) is the
    // single continuation authority: its `action="loop"` — covering pending
    // file_search assignments, web_search calls, and MCP-classified tool calls
    // alike — is what keeps the logical stream open.
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.filter_results
        .entry("openai_agentic_loop")
        .or_default()
        .set("action", "loop")
        .unwrap();
    assert!(
        logical_stream_continues(&ctx),
        "owner action=loop must continue the logical stream"
    );
}

#[test]
fn drain_emits_absolute_output_index() {
    // accumulated len 6; the reconciled call sits at absolute index 5. The queue
    // stores absolute indices and drain normalizes with a zero offset, so the wire
    // `output_index` is the absolute 5 (no per-round offset arithmetic).
    let mut ctx = test_ctx_without_file_search_tool();
    let mut state = ResponsesState::default();
    state.accumulated_output = (0..6)
        .map(|_| json!({"type":"file_search_call","status":"completed","results":[]}))
        .collect();
    state.pending_local_tool_synthesis = vec![(5, SynthesisKind::Native)];
    ctx.extensions.insert(state);
    let mut out = Vec::new();
    super::local_tools::drain_local_tool_synthesis(&mut ctx, &mut out);
    let emitted = String::from_utf8(out).unwrap();
    assert!(
        emitted.contains("\"output_index\":5"),
        "absolute index 5 is emitted verbatim as the wire output_index; got: {emitted}"
    );
}

#[test]
fn drain_defers_still_pending_item() {
    // A queued item whose owner placeholder is not yet reconciled (the dispatcher
    // runs next round) is re-queued for a later finalize, not synthesized now.
    let mut ctx = test_ctx_without_file_search_tool();
    let mut state = ResponsesState::default();
    state.accumulated_output = vec![json!({"type":"file_search_call","status":"in_progress"})];
    state.pending_local_tool_synthesis = vec![(0, SynthesisKind::Private)];
    ctx.extensions.insert(state);
    let mut out = Vec::new();
    super::local_tools::drain_local_tool_synthesis(&mut ctx, &mut out);
    assert!(out.is_empty(), "a still-pending item emits no lifecycle yet");
    assert_eq!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .pending_local_tool_synthesis,
        vec![(0, SynthesisKind::Private)],
        "the pending item is re-queued for the finalize that follows its reconciliation"
    );
}

#[test]
fn drain_pre_existing_error_suppresses_synthesis() {
    let mut ctx = test_ctx_without_file_search_tool();
    ctx.record_ai_metadata("responses.stream_error_code", "server_error"); // set before drain
    let mut state = ResponsesState::default();
    state.accumulated_output = vec![json!({"type":"file_search_call","status":"completed","results":[]})];
    state.pending_local_tool_synthesis = vec![(0, SynthesisKind::Native)]; // a VALID queued item
    ctx.extensions.insert(state);
    let mut out = Vec::new();
    super::local_tools::drain_local_tool_synthesis(&mut ctx, &mut out);
    assert!(
        out.is_empty(),
        "a valid queued item is discarded when an error is already committed"
    );
    assert!(
        ctx.extensions
            .get::<ResponsesState>()
            .unwrap()
            .pending_local_tool_synthesis
            .is_empty(),
        "queue drained once regardless of the error short-circuit"
    );
}

#[test]
fn drain_invalid_index_sets_error_and_no_gap() {
    let mut ctx = test_ctx_without_file_search_tool();
    let mut state = ResponsesState::default();
    state.accumulated_output = vec![json!({"type":"file_search_call","status":"completed","results":[]})];
    // Absolute index 5 is out of range for a one-item output → invariant failure.
    state.pending_local_tool_synthesis = vec![(5, SynthesisKind::Native)];
    ctx.extensions.insert(state);
    let mut out = Vec::new();
    super::local_tools::drain_local_tool_synthesis(&mut ctx, &mut out);
    assert!(out.is_empty(), "no guessed frame on invariant failure");
    assert!(
        ctx.filter_metadata.get("responses.stream_error_code").is_some(),
        "five-write set"
    );
}

// §10 P0: native-progress-precedes-closed-error ordering (no gap, no rewind).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_progress_precedes_closed_error_ordering() {
    let filter = StreamEventsFilter::test_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    let mut state = ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    }));
    state.tools = vec![json!({"type": "file_search", "vector_store_ids": ["vs_1"]})];
    ctx.extensions.insert(state);

    // Unit tests cannot construct the IRR-owned `IterationState`; arm directly.
    filter.arm(&mut ctx);

    // Drive one native file_search progress frame through to get a sequence_number
    let mut progress = Some(make_sse_chunk(
        "response.file_search_call.in_progress",
        &json!({
            "response_id": "resp_fail",
            "output_index": 0,
            "item": {"type": "file_search_call", "id": "fs_1", "status": "searching"},
            "sequence_number": 1
        }),
    ));
    filter.on_response_body(&mut ctx, &mut progress, false).await.unwrap();
    let progress_out = String::from_utf8(progress.unwrap().to_vec()).unwrap();
    // Extract the normalized sequence_number from the emitted frame
    let last_live_sequence: u64 = progress_out
        .lines()
        .find(|line| line.starts_with("data:"))
        .and_then(|line| serde_json::from_str::<serde_json::Value>(&line[5..]).ok())
        .and_then(|v| v.get("sequence_number").and_then(serde_json::Value::as_u64))
        .expect("native progress frame must have sequence_number");

    // Set up closed-failure state: file_search publishes action=done + logical_stream_error
    ctx.filter_results
        .entry("openai_file_search_dispatch")
        .or_default()
        .set("action", "done")
        .unwrap();
    ctx.record_ai_metadata("responses.stream_error_code", "server_error");
    ctx.record_ai_metadata("responses.stream_error_message", "file_search failed");

    // Call finalizer → should emit error frame
    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    let eos = String::from_utf8(eos.unwrap().to_vec()).unwrap();

    // Assert (a) error frame's sequence_number == last_live_sequence + 1
    assert!(eos.contains("event: error"), "EOS must contain error frame");
    let error_sequence: u64 = eos
        .lines()
        .find(|line| line.starts_with("data:"))
        .and_then(|line| serde_json::from_str::<serde_json::Value>(&line[5..]).ok())
        .and_then(|v| v.get("sequence_number").and_then(serde_json::Value::as_u64))
        .expect("error frame must have sequence_number");
    assert_eq!(
        error_sequence,
        last_live_sequence + 1,
        "error frame sequence_number == last_live + 1 (no gap, no rewind)"
    );

    // Assert (b) error frame is the last frame (no frames after it)
    let event_count = eos.matches("event:").count();
    assert_eq!(
        event_count, 1,
        "error frame is the last frame (no retraction of earlier frames)"
    );

    // Assert (c) earlier native progress frame was emitted (verified by progress_out above)
    assert!(
        progress_out.contains("file_search_call.in_progress"),
        "native progress frame was emitted and not retracted"
    );
}

// §10 P1: synthesis atomicity validate-all-before-emit (valid item before invalid → both suppressed).
#[test]
fn drain_atomicity_valid_item_before_invalid_both_suppressed() {
    let mut ctx = test_ctx_without_file_search_tool();
    // accumulated len 6; queue [(5,Native)=valid, (99,Native)=out of range]. The
    // resolution pass validates every index before emitting any frame, so the
    // out-of-range item suppresses the valid one too.
    let mut state = ResponsesState::default();
    state.accumulated_output = (0..6)
        .map(|_| json!({"type":"file_search_call","status":"completed","results":[]}))
        .collect();
    state.pending_local_tool_synthesis = vec![(5, SynthesisKind::Native), (99, SynthesisKind::Native)];
    ctx.extensions.insert(state);
    let mut out = Vec::new();
    super::local_tools::drain_local_tool_synthesis(&mut ctx, &mut out);
    assert!(
        out.is_empty(),
        "atomicity: the VALID item is not emitted when a later queued item is invalid"
    );
    assert!(
        ctx.filter_metadata.get("responses.stream_error_code").is_some(),
        "validation failure sets the five-write"
    );
}

// #1159 Task 4: end-to-end proof that a lowered `Namespace` member is retyped in
// place through the real commit path (`commit_chunk_events` ->
// `restore_and_append_chunk` -> `apply_client_tool_disposition`), asserting the
// EMITTED SSE bytes carry the restored member name + namespace and never leak the
// private lowered name. This is the one client-visible, security-relevant behavior
// the task ships, and it exercises the payload-mutating apply code the unit tests
// in `client_tools.rs` cannot reach.
#[tokio::test]
async fn namespace_lowered_call_retyped_in_place_through_commit_never_leaks_private_name() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);

    // Arm a Namespace lowering on the shared `ResponsesState`, inserted the same
    // way `restore_and_append_chunk` reads it (`ctx.extensions.get::<ResponsesState>()`).
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    ctx.extensions
        .get_mut::<ResponsesState>()
        .unwrap()
        .client_tool_lowering
        .insert(
            "agentic_ns__fs__read".to_owned(),
            LoweredClientTool {
                original_name: "read".to_owned(),
                namespace: Some("fs".to_owned()),
                restore: ClientToolRestore::Namespace,
                format: CustomInputFormat::Text,
            },
        );

    filter.arm(&mut ctx);

    // Open the logical response so the incremental item events are delivered.
    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_1", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    // One chunk carrying the lowered `function_call`'s whole lifecycle: added ->
    // arguments.done -> item.done for the same item.
    let added = make_sse_chunk(
        "response.output_item.added",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "agentic_ns__fs__read", "call_id": "c1", "id": "fc_1"},
            "sequence_number": 1
        }),
    );
    let args_done = make_sse_chunk(
        "response.function_call_arguments.done",
        &json!({
            "output_index": 0,
            "item_id": "fc_1",
            "arguments": "{\"path\":\"/etc\"}",
            "sequence_number": 2
        }),
    );
    let item_done = make_sse_chunk(
        "response.output_item.done",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "agentic_ns__fs__read", "call_id": "c1", "id": "fc_1",
                     "arguments": "{\"path\":\"/etc\"}", "status": "completed"},
            "sequence_number": 3
        }),
    );
    let mut chunk = Some({
        let mut buf = added.to_vec();
        buf.extend_from_slice(&args_done);
        buf.extend_from_slice(&item_done);
        Bytes::from(buf)
    });
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();

    let emitted = String::from_utf8(chunk.unwrap().to_vec()).unwrap();
    assert!(
        emitted.contains(r#""name":"read""#),
        "the restored member name must reach the client: {emitted}"
    );
    assert!(
        emitted.contains(r#""namespace":"fs""#),
        "the namespace must be re-added on the restored item: {emitted}"
    );
    assert!(
        !emitted.contains("agentic_ns__fs__read"),
        "the private lowered name must never leak to the client: {emitted}"
    );
}

// #1159 Task 5: end-to-end proof that a lowered `custom` tool is restored to the
// canonical `custom_tool_call` lifecycle through the real commit path
// (`commit_chunk_events` phase-2a artifact capture -> `restore_and_append_chunk` ->
// `apply_client_tool_disposition`). This exercises the whole synthesis the unit
// tests in `client_tools.rs` cannot reach: the phase-2a `find_output_item` capture
// of the completed private `function_call` item, the retyped `output_item.added`,
// the suppressed backend args frame replaced by synthesized `custom_tool_call_input`
// delta+done, and the restored `output_item.done`. Asserts the EMITTED SSE bytes
// carry the public `custom_tool_call` shape and never leak the private `fc_` id.
#[tokio::test]
async fn custom_lowered_call_restored_to_custom_tool_call_lifecycle_through_commit() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);

    // Arm a Custom lowering on the shared `ResponsesState`, read the same way
    // `restore_and_append_chunk` / phase-2a capture read it.
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    ctx.extensions
        .get_mut::<ResponsesState>()
        .unwrap()
        .client_tool_lowering
        .insert(
            "run_python".to_owned(),
            LoweredClientTool {
                original_name: "run_python".to_owned(),
                namespace: None,
                restore: ClientToolRestore::Custom,
                format: CustomInputFormat::Text,
            },
        );

    filter.arm(&mut ctx);

    // Open the logical response so the incremental item events are delivered.
    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_1", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    // One chunk carrying the lowered `function_call`'s whole lifecycle: added ->
    // arguments.done -> item.done for the same item. The lowered arguments are the
    // `{"input":...}` envelope `openai_client_tool_compat` produced on the way out.
    let added = make_sse_chunk(
        "response.output_item.added",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "run_python", "call_id": "c1", "id": "fc_1"},
            "sequence_number": 1
        }),
    );
    let args_done = make_sse_chunk(
        "response.function_call_arguments.done",
        &json!({
            "output_index": 0,
            "item_id": "fc_1",
            "arguments": "{\"input\":\"print(1)\"}",
            "sequence_number": 2
        }),
    );
    let item_done = make_sse_chunk(
        "response.output_item.done",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "run_python", "call_id": "c1", "id": "fc_1",
                     "arguments": "{\"input\":\"print(1)\"}", "status": "completed"},
            "sequence_number": 3
        }),
    );
    let mut chunk = Some({
        let mut buf = added.to_vec();
        buf.extend_from_slice(&args_done);
        buf.extend_from_slice(&item_done);
        Bytes::from(buf)
    });
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();

    let emitted = String::from_utf8(chunk.unwrap().to_vec()).unwrap();
    // The retyped added and restored done both carry the public custom_tool_call type.
    assert!(
        emitted.contains(r#""type":"custom_tool_call""#),
        "the restored item type must reach the client: {emitted}"
    );
    // The backend function-args frame is replaced by the synthesized input pair.
    assert!(
        emitted.contains("response.custom_tool_call_input.delta"),
        "the synthesized custom input delta must be emitted: {emitted}"
    );
    assert!(
        emitted.contains("response.custom_tool_call_input.done"),
        "the synthesized custom input done must be emitted: {emitted}"
    );
    assert!(
        emitted.contains(r#""input":"print(1)""#),
        "the unwrapped plain-string input must reach the client: {emitted}"
    );
    // Every client-visible id is the public `ctc_` form, never the private `fc_` id.
    assert!(
        emitted.contains(r#""id":"ctc_1""#),
        "the public custom item id must reach the client: {emitted}"
    );
    assert!(
        emitted.contains(r#""call_id":"c1""#),
        "the client's own call id must be preserved on the restored call: {emitted}"
    );
    assert!(
        !emitted.contains("fc_1"),
        "the private lowered item id must never leak to the client: {emitted}"
    );
    assert!(
        !emitted.contains("function_call_arguments"),
        "the backend function-args frames must be replaced, not forwarded: {emitted}"
    );
    assert!(
        !emitted.contains(r#""type":"function_call""#),
        "the private lowered item type must never surface to the client: {emitted}"
    );
}

// #1159 Task 5: end-to-end proof for the *obfuscated* `NamespaceCustom` path — the
// case #1159 exists to protect. A namespaced custom member is lowered to the private
// `agentic_ns__{ns}__{member}` wire name, so its restoration must recover the member
// name AND re-add its namespace while never leaking the private lowered name or its
// `fc_` id. Mirrors `custom_lowered_call_restored_to_custom_tool_call_lifecycle_through_commit`
// (the plain-Custom commit-path e2e) so the whole synthesis runs through the real
// commit path (`commit_chunk_events` phase-2a artifact capture ->
// `restore_and_append_chunk` -> `apply_client_tool_disposition`).
#[tokio::test]
async fn namespace_custom_lowered_call_restored_through_commit_never_leaks_private_name() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);

    // Arm a NamespaceCustom lowering on the shared `ResponsesState`, read the same
    // way `restore_and_append_chunk` / phase-2a capture read it. The wire name is the
    // obfuscated `agentic_ns__{ns}__{member}` form; the restore must recover the bare
    // member name and re-add the namespace.
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    ctx.extensions
        .get_mut::<ResponsesState>()
        .unwrap()
        .client_tool_lowering
        .insert(
            "agentic_ns__code__run".to_owned(),
            LoweredClientTool {
                original_name: "run".to_owned(),
                namespace: Some("code".to_owned()),
                restore: ClientToolRestore::NamespaceCustom,
                format: CustomInputFormat::Text,
            },
        );

    filter.arm(&mut ctx);

    // Open the logical response so the incremental item events are delivered.
    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_1", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    // One chunk carrying the lowered `function_call`'s whole lifecycle: added ->
    // arguments.done -> item.done for the same item, keyed by the private `fc_ns1`
    // id. The phase-2a accumulate must store the completed `function_call` item
    // before the done event is planned, exactly as the plain-Custom e2e relies on.
    let added = make_sse_chunk(
        "response.output_item.added",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "agentic_ns__code__run", "call_id": "c_ns1", "id": "fc_ns1"},
            "sequence_number": 1
        }),
    );
    let args_done = make_sse_chunk(
        "response.function_call_arguments.done",
        &json!({
            "output_index": 0,
            "item_id": "fc_ns1",
            "arguments": "{\"input\":\"print(1)\"}",
            "sequence_number": 2
        }),
    );
    let item_done = make_sse_chunk(
        "response.output_item.done",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "agentic_ns__code__run", "call_id": "c_ns1", "id": "fc_ns1",
                     "arguments": "{\"input\":\"print(1)\"}", "status": "completed"},
            "sequence_number": 3
        }),
    );
    let mut chunk = Some({
        let mut buf = added.to_vec();
        buf.extend_from_slice(&args_done);
        buf.extend_from_slice(&item_done);
        Bytes::from(buf)
    });
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();

    let emitted = String::from_utf8(chunk.unwrap().to_vec()).unwrap();
    // The restored item is a namespaced custom_tool_call carrying the bare member
    // name, its namespace, the unwrapped input, and the public `ctc_` id.
    assert!(
        emitted.contains(r#""type":"custom_tool_call""#),
        "the restored item type must reach the client: {emitted}"
    );
    assert!(
        emitted.contains(r#""name":"run""#),
        "the restored member name must reach the client: {emitted}"
    );
    assert!(
        emitted.contains(r#""namespace":"code""#),
        "the namespace must be re-added on the restored item: {emitted}"
    );
    assert!(
        emitted.contains(r#""input":"print(1)""#),
        "the unwrapped plain-string input must reach the client: {emitted}"
    );
    assert!(
        emitted.contains(r#""id":"ctc_ns1""#),
        "the public custom item id must reach the client: {emitted}"
    );
    // The load-bearing no-leak assertions: the obfuscated wire name, its private
    // `fc_` id, and the raw lowered `function_call` type must never surface.
    assert!(
        !emitted.contains("agentic_ns__"),
        "the private lowered namespace name must never leak to the client: {emitted}"
    );
    assert!(
        !emitted.contains("fc_ns1"),
        "the private lowered item id must never leak to the client: {emitted}"
    );
    assert!(
        !emitted.contains(r#""type":"function_call""#),
        "the private lowered item type must never surface to the client: {emitted}"
    );
}

// #1159 Task 6: end-to-end proof for the local `shell` path through the real commit
// path (`commit_chunk_events` phase-2a artifact capture -> `restore_and_append_chunk`
// -> `apply_client_tool_disposition`). A lowered `shell` `function_call` has its raw
// added/args-delta/args-done lifecycle SUPPRESSED and a schema-complete `shell_call`
// synthesized at args.done, followed by the restored `output_item.done`. Asserts the
// EMITTED SSE bytes carry the public `shell_call` shape (`environment.type=="local"`,
// public `sh_` id, parsed `commands`) and never leak the private `fc_` id, the raw
// `function_call` type, or a `function_call_arguments` frame.
#[tokio::test]
async fn shell_lowered_call_restored_to_shell_call_lifecycle_through_commit() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);

    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    ctx.extensions
        .get_mut::<ResponsesState>()
        .unwrap()
        .client_tool_lowering
        .insert(
            "shell".to_owned(),
            LoweredClientTool {
                original_name: "shell".to_owned(),
                namespace: None,
                restore: ClientToolRestore::Shell,
                format: CustomInputFormat::Text,
            },
        );

    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_1", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    // The lowered arguments are the shell action envelope openai_client_tool_compat
    // produced on the way out: a `{"commands":[...]}` object.
    let added = make_sse_chunk(
        "response.output_item.added",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "shell", "call_id": "c1", "id": "fc_1"},
            "sequence_number": 1
        }),
    );
    let args_delta = make_sse_chunk(
        "response.function_call_arguments.delta",
        &json!({
            "output_index": 0,
            "item_id": "fc_1",
            "delta": "{\"commands\":",
            "sequence_number": 2
        }),
    );
    let args_done = make_sse_chunk(
        "response.function_call_arguments.done",
        &json!({
            "output_index": 0,
            "item_id": "fc_1",
            "arguments": "{\"commands\":[\"ls\"]}",
            "sequence_number": 3
        }),
    );
    let item_done = make_sse_chunk(
        "response.output_item.done",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "shell", "call_id": "c1", "id": "fc_1",
                     "arguments": "{\"commands\":[\"ls\"]}", "status": "completed"},
            "sequence_number": 4
        }),
    );
    let mut chunk = Some({
        let mut buf = added.to_vec();
        buf.extend_from_slice(&args_delta);
        buf.extend_from_slice(&args_done);
        buf.extend_from_slice(&item_done);
        Bytes::from(buf)
    });
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();

    let emitted = String::from_utf8(chunk.unwrap().to_vec()).unwrap();
    assert!(
        emitted.contains(r#""type":"shell_call""#),
        "the restored shell_call type must reach the client: {emitted}"
    );
    assert!(
        emitted.contains(r#""environment":{"type":"local"}"#),
        "the restored shell_call must carry a local environment: {emitted}"
    );
    assert!(
        emitted.contains(r#""id":"sh_1""#),
        "the public shell item id must reach the client: {emitted}"
    );
    assert!(
        emitted.contains(r#""commands":["ls"]"#),
        "the parsed shell commands must reach the client: {emitted}"
    );
    assert!(
        emitted.contains(r#""call_id":"c1""#),
        "the client's own call id must be preserved on the restored call: {emitted}"
    );
    assert!(
        !emitted.contains("fc_1"),
        "the private lowered item id must never leak to the client: {emitted}"
    );
    assert!(
        !emitted.contains(r#""type":"function_call""#),
        "the private lowered item type must never surface to the client: {emitted}"
    );
    assert!(
        !emitted.contains("function_call_arguments"),
        "the backend function-args frames must be suppressed, not forwarded: {emitted}"
    );
}

// #1159 Task 6: end-to-end proof for the client-executed `tool_search` path through
// the real commit path. Mirrors the `shell` e2e: the raw lowered lifecycle is
// suppressed and a schema-complete `tool_search_call` (`execution=="client"`, public
// `tsc_` id, parsed `arguments`) is synthesized at args.done, followed by the restored
// `output_item.done`. The private `fc_` id, raw `function_call` type, and
// `function_call_arguments` frame must never surface.
#[tokio::test]
async fn tool_search_lowered_call_restored_to_tool_search_call_lifecycle_through_commit() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);

    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    ctx.extensions
        .get_mut::<ResponsesState>()
        .unwrap()
        .client_tool_lowering
        .insert(
            "tool_search".to_owned(),
            LoweredClientTool {
                original_name: "tool_search".to_owned(),
                namespace: None,
                restore: ClientToolRestore::ToolSearch,
                format: CustomInputFormat::Text,
            },
        );

    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_1", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    let added = make_sse_chunk(
        "response.output_item.added",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "tool_search", "call_id": "c1", "id": "fc_1"},
            "sequence_number": 1
        }),
    );
    let args_delta = make_sse_chunk(
        "response.function_call_arguments.delta",
        &json!({
            "output_index": 0,
            "item_id": "fc_1",
            "delta": "{\"query\":",
            "sequence_number": 2
        }),
    );
    let args_done = make_sse_chunk(
        "response.function_call_arguments.done",
        &json!({
            "output_index": 0,
            "item_id": "fc_1",
            "arguments": "{\"query\":\"rust\"}",
            "sequence_number": 3
        }),
    );
    let item_done = make_sse_chunk(
        "response.output_item.done",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "tool_search", "call_id": "c1", "id": "fc_1",
                     "arguments": "{\"query\":\"rust\"}", "status": "completed"},
            "sequence_number": 4
        }),
    );
    let mut chunk = Some({
        let mut buf = added.to_vec();
        buf.extend_from_slice(&args_delta);
        buf.extend_from_slice(&args_done);
        buf.extend_from_slice(&item_done);
        Bytes::from(buf)
    });
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();

    let emitted = String::from_utf8(chunk.unwrap().to_vec()).unwrap();
    assert!(
        emitted.contains(r#""type":"tool_search_call""#),
        "the restored tool_search_call type must reach the client: {emitted}"
    );
    assert!(
        emitted.contains(r#""execution":"client""#),
        "the restored tool_search_call must be client-executed: {emitted}"
    );
    assert!(
        emitted.contains(r#""id":"tsc_1""#),
        "the public tool_search item id must reach the client: {emitted}"
    );
    assert!(
        emitted.contains(r#""query":"rust""#),
        "the parsed tool_search arguments must reach the client: {emitted}"
    );
    assert!(
        emitted.contains(r#""call_id":"c1""#),
        "the client's own call id must be preserved on the restored call: {emitted}"
    );
    assert!(
        !emitted.contains("fc_1"),
        "the private lowered item id must never leak to the client: {emitted}"
    );
    assert!(
        !emitted.contains(r#""type":"function_call""#),
        "the private lowered item type must never surface to the client: {emitted}"
    );
    assert!(
        !emitted.contains("function_call_arguments"),
        "the backend function-args frames must be suppressed, not forwarded: {emitted}"
    );
}

// #1159 C1 (fail-closed security regression): a fatal mid-stream error must poison
// the whole logical stream so a co-batched lowered item whose `output_item.added`
// was rolled back by the failed chunk cannot later leak its raw private name on a
// subsequent `output_item.done`. Backends batch several SSE frames per network
// chunk, so this drives the real commit path through `on_response_body`:
//   * Chunk N: the lowered item's `output_item.added` FOLLOWED by a lossy snapshot (a `response.in_progress` whose
//     output holds a lowered custom `function_call` with no `call_id`). The plan pass fails closed AFTER tracking the
//     added item, so `state.client_tool_items` is rolled back and the chunk emits nothing.
//   * Chunk N+1: that same item's `output_item.done` carrying the private name.
// Without the sticky poison flag + defense-in-depth, chunk N+1 would find the item
// untracked and pass the RAW `function_call` (private `agentic_ns__...` name)
// straight to the client. Asserts no frame ever carries the private name and the
// stream terminates as an error, not a successful completion.
#[tokio::test]
async fn poisoned_stream_never_leaks_rolled_back_lowered_name_on_later_done() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);

    // Arm a Custom lowering keyed by a private lowered name, read the same way
    // `restore_and_append_chunk` reads it.
    ctx.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "test-model",
        "input": "hello",
        "stream": true
    })));
    ctx.extensions
        .get_mut::<ResponsesState>()
        .unwrap()
        .client_tool_lowering
        .insert(
            "agentic_ns__demo__apply_patch".to_owned(),
            LoweredClientTool {
                original_name: "apply_patch".to_owned(),
                namespace: None,
                restore: ClientToolRestore::Custom,
                format: CustomInputFormat::Text,
            },
        );

    filter.arm(&mut ctx);

    // Open the logical response.
    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({
            "response": {"id": "resp_1", "status": "in_progress", "output": []},
            "sequence_number": 0
        }),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();
    let created_out = created.map_or_else(String::new, |b| String::from_utf8(b.to_vec()).unwrap());

    // Chunk N: the lowered item's `output_item.added` (tracked) followed by a lossy
    // snapshot that fails the plan pass closed — rolling back the just-added item.
    let added = make_sse_chunk(
        "response.output_item.added",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "agentic_ns__demo__apply_patch", "call_id": "c1", "id": "fc_1"},
            "sequence_number": 1
        }),
    );
    let lossy_in_progress = make_sse_chunk(
        "response.in_progress",
        &json!({
            "response": {
                "object": "response",
                "output": [
                    {"type": "function_call", "name": "agentic_ns__demo__apply_patch", "id": "fc_2"}
                ]
            },
            "sequence_number": 2
        }),
    );
    let mut chunk_n = Some({
        let mut buf = added.to_vec();
        buf.extend_from_slice(&lossy_in_progress);
        Bytes::from(buf)
    });
    filter.on_response_body(&mut ctx, &mut chunk_n, false).await.unwrap();
    let chunk_n_out = chunk_n.map_or_else(String::new, |b| String::from_utf8(b.to_vec()).unwrap());
    assert!(
        chunk_n_out.is_empty(),
        "the failed chunk must emit nothing (plan pass fails before any append): {chunk_n_out}"
    );

    // Chunk N+1: the rolled-back item's `output_item.done` carrying the private name.
    let mut chunk_n1 = Some(make_sse_chunk(
        "response.output_item.done",
        &json!({
            "output_index": 0,
            "item": {"type": "function_call", "name": "agentic_ns__demo__apply_patch", "call_id": "c1", "id": "fc_1",
                     "arguments": "{\"input\":\"x\"}", "status": "completed"},
            "sequence_number": 3
        }),
    ));
    filter.on_response_body(&mut ctx, &mut chunk_n1, false).await.unwrap();
    let chunk_n1_out = chunk_n1.map_or_else(String::new, |b| String::from_utf8(b.to_vec()).unwrap());
    assert!(
        chunk_n1_out.is_empty(),
        "a post-failure chunk must be dropped closed on the poisoned stream: {chunk_n1_out}"
    );

    // End of stream: the logical terminal must be an error, not a completion.
    let mut eos = None;
    filter.on_response_body(&mut ctx, &mut eos, true).await.unwrap();
    let eos_out = eos.map_or_else(String::new, |b| String::from_utf8(b.to_vec()).unwrap());

    let combined = format!("{created_out}{chunk_n_out}{chunk_n1_out}{eos_out}");
    assert!(
        !combined.contains("agentic_ns__demo__apply_patch"),
        "the private lowered name must never reach the client on a poisoned stream: {combined}"
    );
    assert!(
        !combined.contains("fc_1") && !combined.contains("fc_2"),
        "the private lowered `fc_` ids must never reach the client: {combined}"
    );
    assert!(
        !combined.contains(r#""type":"function_call""#),
        "the raw lowered function_call item must never surface to the client: {combined}"
    );
    assert!(
        !combined.contains("response.completed"),
        "a poisoned stream must not emit a successful completion terminal: {combined}"
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_error_code"),
        Some("server_error"),
        "the poisoned stream must fail closed"
    );
    assert!(
        eos_out.contains("event: error"),
        "the logical stream must terminate with an error event: {eos_out}"
    );
}

#[tokio::test]
async fn logical_stream_preserves_reasoning_wire_discriminators() {
    for event_type in [
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        "response.reasoning.delta",
        "response.reasoning.done",
    ] {
        let (filter, mut ctx) = make_armed_context();
        let mut body = Some(make_sse_chunk(
            event_type,
            &json!({
                "item_id":"rs_test", "output_index":0, "content_index":0,
                "delta":"thought", "text":"thought", "sequence_number":0,
            }),
        ));
        filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();
        let bytes = body.unwrap();
        let wire = std::str::from_utf8(&bytes).unwrap();
        assert!(
            wire.starts_with(&format!("event: {event_type}\n")),
            "wire alias must survive logical composition: {wire}"
        );
        let data = wire.lines().find_map(|line| line.strip_prefix("data: ")).unwrap();
        let payload: serde_json::Value = serde_json::from_str(data).unwrap();
        assert_eq!(payload["type"], event_type);
    }
}

// Test Utilities

fn make_armed_context_with_filter(
    filter: StreamEventsFilter,
) -> (StreamEventsFilter, praxis_filter::HttpFilterContext<'static>) {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.record_ai_metadata("openai_responses_request.format", "openai_responses".to_owned());
    ctx.record_ai_metadata("openai_responses_request.stream", "true".to_owned());
    ctx.current_filter_id = Some(0);
    filter.arm(&mut ctx);
    (filter, ctx)
}

// #1834: end-to-end streaming proof for a lowered `apply_patch` grammar `custom`
// tool. A valid decoded patch is restored to the canonical `custom_tool_call`
// input lifecycle; a malformed patch fails the stream closed at `arguments.done`
// (the live `plan_custom_arguments_done` validation) so no successful terminal
// response is produced.
#[tokio::test]
async fn apply_patch_stream_restores_valid_patch() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(
        json!({"model": "m", "input": "hi", "stream": true}),
    ));
    ctx.extensions
        .get_mut::<ResponsesState>()
        .unwrap()
        .client_tool_lowering
        .insert(
            "apply_patch".to_owned(),
            LoweredClientTool {
                original_name: "apply_patch".to_owned(),
                namespace: None,
                restore: ClientToolRestore::Custom,
                format: CustomInputFormat::ApplyPatch,
            },
        );
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({"response": {"id": "resp_1", "status": "in_progress", "output": []}, "sequence_number": 0}),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    let patch = "*** Begin Patch\n*** Add File: a.txt\n+hello\n*** End Patch\n";
    let args = json!({ "input": patch }).to_string();
    let added = make_sse_chunk(
        "response.output_item.added",
        &json!({"output_index": 0, "item": {"type": "function_call", "name": "apply_patch", "call_id": "c1", "id": "fc_1"}, "sequence_number": 1}),
    );
    let args_done = make_sse_chunk(
        "response.function_call_arguments.done",
        &json!({"output_index": 0, "item_id": "fc_1", "arguments": args, "sequence_number": 2}),
    );
    let item_done = make_sse_chunk(
        "response.output_item.done",
        &json!({"output_index": 0, "item": {"type": "function_call", "name": "apply_patch", "call_id": "c1", "id": "fc_1", "arguments": args, "status": "completed"}, "sequence_number": 3}),
    );
    let mut chunk = Some({
        let mut buf = added.to_vec();
        buf.extend_from_slice(&args_done);
        buf.extend_from_slice(&item_done);
        Bytes::from(buf)
    });
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();

    let emitted = String::from_utf8(chunk.unwrap().to_vec()).unwrap();
    assert!(
        emitted.contains(r#""type":"custom_tool_call""#),
        "restored type reaches the client: {emitted}"
    );
    assert!(
        emitted.contains("response.custom_tool_call_input.done"),
        "synthesized input done emitted: {emitted}"
    );
    assert!(
        emitted.contains("*** Begin Patch"),
        "the decoded patch reaches the client: {emitted}"
    );
    assert!(
        !emitted.contains("fc_1"),
        "the private lowered id never leaks: {emitted}"
    );
}

#[tokio::test]
async fn apply_patch_stream_fails_closed_on_malformed_patch() {
    let filter = make_filter();
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(Box::leak(Box::new(req)));
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
    ctx.current_filter_id = Some(0);
    ctx.extensions.insert(ResponsesState::from_request_body(
        json!({"model": "m", "input": "hi", "stream": true}),
    ));
    ctx.extensions
        .get_mut::<ResponsesState>()
        .unwrap()
        .client_tool_lowering
        .insert(
            "apply_patch".to_owned(),
            LoweredClientTool {
                original_name: "apply_patch".to_owned(),
                namespace: None,
                restore: ClientToolRestore::Custom,
                format: CustomInputFormat::ApplyPatch,
            },
        );
    filter.arm(&mut ctx);

    let mut created = Some(make_sse_chunk(
        "response.created",
        &json!({"response": {"id": "resp_1", "status": "in_progress", "output": []}, "sequence_number": 0}),
    ));
    filter.on_response_body(&mut ctx, &mut created, false).await.unwrap();

    // The backend emitted a syntactically invalid patch inside the envelope.
    let args = json!({ "input": "this is not a patch" }).to_string();
    let added = make_sse_chunk(
        "response.output_item.added",
        &json!({"output_index": 0, "item": {"type": "function_call", "name": "apply_patch", "call_id": "c1", "id": "fc_1"}, "sequence_number": 1}),
    );
    let args_done = make_sse_chunk(
        "response.function_call_arguments.done",
        &json!({"output_index": 0, "item_id": "fc_1", "arguments": args, "sequence_number": 2}),
    );
    let mut chunk = Some({
        let mut buf = added.to_vec();
        buf.extend_from_slice(&args_done);
        Bytes::from(buf)
    });
    filter.on_response_body(&mut ctx, &mut chunk, false).await.unwrap();

    // Fail-closed in the live stream poisons the logical stream (metadata), surfaces a
    // client-safe restore cause, and suppresses the successful custom-input events —
    // it does not return an error from on_response_body.
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_parse_error"),
        Some("true"),
        "a malformed streamed patch poisons the stream",
    );
    assert_eq!(
        ctx.filter_metadata.get("responses.stream_error_code"),
        Some("server_error")
    );
    assert!(
        ctx.filter_metadata
            .get("responses.stream_error_message")
            .unwrap_or_default()
            .contains("client tool restoration failed"),
        "the fail-closed cause is the client-tool restore error",
    );
    let emitted = String::from_utf8(chunk.map(|c| c.to_vec()).unwrap_or_default()).unwrap();
    assert!(
        !emitted.contains("response.custom_tool_call_input.done"),
        "no successful custom input is emitted for a malformed patch: {emitted}",
    );
}

/// Marker standing in for user content that a provider echoes in an error.
const ECHOED_SECRET: &str = "PRAXIS-SECRET-7f3a91";

#[test]
fn streaming_error_event_logs_classification_without_message() {
    let req = make_request(http::Method::POST, "/v1/responses");
    let mut ctx = make_filter_context(&req);
    let filter = make_filter_from("");
    let mut state = filter.new_round_state(0, 0);
    let mut event = crate::openai::sse::responses::ResponsesEvent::Error(json!({
        "type": "error",
        "code": "invalid_prompt",
        "param": "input",
        "message": format!("Invalid prompt: '{ECHOED_SECRET}' was flagged"),
        "sequence_number": 3,
    }));

    let logs = crate::test_utils::capture_log_output(|| {
        super::accumulate_event(&mut ctx, &mut state, &mut event);
    });

    assert!(
        logs.contains("streaming error event received"),
        "error event should still be logged: {logs}"
    );
    assert!(logs.contains("invalid_prompt"), "error code should be logged: {logs}");
    assert!(logs.contains("param=\"input\""), "param should be logged: {logs}");
    assert!(
        !logs.contains(ECHOED_SECRET),
        "provider error message must not reach logs: {logs}"
    );
}

#[test]
fn streaming_error_event_reads_nested_error_and_bounds_fields() {
    let long_code = format!("{}{ECHOED_SECRET}", "é".repeat(64));
    let payload = json!({
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "code": long_code,
            "message": ECHOED_SECRET,
        },
    });

    let logs = crate::test_utils::capture_log_output(|| super::accumulator::log_error_event(&payload));

    assert!(
        logs.contains("error_type=\"invalid_request_error\""),
        "nested error type should be logged: {logs}"
    );
    assert!(
        logs.contains(&format!("code=\"{}\"", "é".repeat(64))),
        "code should be cut to 64 chars on a char boundary: {logs}"
    );
    assert!(
        !logs.contains(ECHOED_SECRET),
        "content beyond the field bound or in message must not reach logs: {logs}"
    );
}

#[test]
fn native_web_search_private_events_are_suppressed_before_terminal_output() {
    let mut ctx = test_ctx_without_file_search_tool();
    ctx.extensions.get_mut::<ResponsesState>().unwrap().tools = vec![json!({"type":"web_search"})];
    StreamEventsFilter::test_filter().arm(&mut ctx);
    let mut state = ctx.remove_filter_state::<StreamEventsState>().unwrap();
    let mut output = Vec::new();
    for (kind, payload) in [
        (
            "response.output_item.added",
            json!({"output_index":0,"item":{"id":"s1","type":"function_call","name":"web_search","arguments":""}}),
        ),
        (
            "response.function_call_arguments.delta",
            json!({"item_id":"s1","delta":"{\"queries\":[\"Rust\"]}"}),
        ),
        (
            "response.function_call_arguments.done",
            json!({"item_id":"s1","arguments":"{\"queries\":[\"Rust\"]}"}),
        ),
        (
            "response.output_item.done",
            json!({"output_index":0,"item":{"id":"s1","type":"function_call","name":"web_search"}}),
        ),
    ] {
        super::append_logical_event(&mut state, &mut ctx, responses_event(kind, payload), &mut output);
        assert!(
            output.is_empty(),
            "private search function event escaped before dispatch"
        );
    }
}
