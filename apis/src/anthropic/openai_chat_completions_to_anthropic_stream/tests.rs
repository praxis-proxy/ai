// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

use bytes::Bytes;
use http::{HeaderValue, StatusCode};
use praxis_filter::{FilterAction, HttpFilter, Response};

use super::{ARMED, OpenaiChatCompletionsToAnthropicStreamFilter};
use crate::RecordAiMetadata as _;

const EVENTS: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":3}}}\n\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n\n"
);

#[tokio::test]
async fn converts_anthropic_sse_incrementally_and_emits_openai_termination_and_usage() {
    let filter = filter("max_partial_event_bytes: 4096\nmax_tool_blocks: 10");
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = sse_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    arm(&mut ctx, true);
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(ctx.filter_metadata.get(ARMED), Some("true"));
    ctx.record_ai_metadata("intelligent_route.api_format", "openai-chat");

    let split = EVENTS.find("event: content_block_delta").unwrap();
    let mut first = Some(Bytes::copy_from_slice(&EVENTS.as_bytes()[..split]));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut first, false).await.unwrap(),
        FilterAction::Continue
    ));
    let first_output = std::str::from_utf8(first.as_ref().unwrap()).unwrap();
    assert!(first_output.contains("chat.completion.chunk"));
    assert!(!first_output.contains("hello"));
    assert!(
        !first_output.contains("data: [DONE]"),
        "the first chunk must be observable before stream completion"
    );
    let mut second = Some(Bytes::copy_from_slice(&EVENTS.as_bytes()[split..]));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut second, true).await.unwrap(),
        FilterAction::Continue
    ));
    let output = std::str::from_utf8(second.as_ref().unwrap()).unwrap();
    assert!(output.contains("hello"));
    assert!(output.contains("\"model\":\"client-model\""));
    assert!(output.contains("\"prompt_tokens\":3"));
    assert!(output.contains("\"completion_tokens\":2"));
    assert!(output.contains("data: [DONE]"));
}

#[tokio::test]
async fn terminal_sse_usage_includes_cached_input() {
    let filter = filter("{}");
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = sse_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    arm(&mut ctx, true);
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let events = EVENTS.replace(
        "\"input_tokens\":3",
        "\"input_tokens\":10,\"cache_read_input_tokens\":1000,\"cache_creation_input_tokens\":50",
    );
    let mut body = Some(Bytes::from(events));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    let output = std::str::from_utf8(body.as_ref().unwrap()).unwrap();
    assert!(output.contains("\"prompt_tokens\":1060"));
    assert!(output.contains("\"total_tokens\":1062"));
    assert!(output.contains("data: [DONE]"));
}

#[tokio::test]
async fn maps_refusal_stop_reason_to_content_filter_finish_reason() {
    let filter = filter("{}");
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = sse_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    arm(&mut ctx, true);
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let events = EVENTS.replace("end_turn", "refusal");
    let mut body = Some(Bytes::from(events));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    let output = std::str::from_utf8(body.as_ref().unwrap()).unwrap();
    assert!(output.contains("\"finish_reason\":\"content_filter\""));
    assert!(output.contains("data: [DONE]"));
}

#[tokio::test]
async fn maps_context_window_exhaustion_to_length_finish_reason() {
    let filter = filter("{}");
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = sse_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    arm(&mut ctx, true);
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let events = EVENTS.replace("end_turn", "model_context_window_exceeded");
    let mut body = Some(Bytes::from(events));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    let output = std::str::from_utf8(body.as_ref().unwrap()).unwrap();
    assert!(output.contains("\"finish_reason\":\"length\""));
    assert!(output.contains("data: [DONE]"));
}

#[tokio::test]
async fn converts_tool_deltas_and_stops_after_message_stop() {
    let filter = filter("{}");
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = sse_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    arm(&mut ctx, false);
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));

    let events = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_tool\",\"usage\":{\"input_tokens\":1}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":4,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"weather\",\"input\":{}}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":4,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\\\"Oslo\\\"}\"}}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":4}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
    );
    let mut body = Some(Bytes::from_static(events.as_bytes()));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    let output = std::str::from_utf8(body.as_ref().unwrap()).unwrap();
    assert!(output.contains("\"name\":\"weather\""));
    assert!(output.contains("\\\"city\\\":\\\"Oslo\\\""));
    assert!(output.contains("\"finish_reason\":\"tool_calls\""));
    assert!(output.contains("data: [DONE]"));
}

#[tokio::test]
async fn leaves_openai_candidate_response_unmodified() {
    let filter = filter("{}");
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = sse_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    arm(&mut ctx, false);
    ctx.response_header = Some(&mut response);
    ctx.record_ai_metadata("openai_chat_completions_to_anthropic.bound.api_format", "openai-chat");
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(ctx.filter_metadata.get(ARMED), None);
    for (chunk, eos) in [
        (b"data: {\"choices\":".as_slice(), false),
        (b"[]}\n\n".as_slice(), true),
    ] {
        let original = Bytes::copy_from_slice(chunk);
        let mut body = Some(original.clone());
        assert!(matches!(
            filter.on_response_body(&mut ctx, &mut body, eos).await.unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(
            body,
            Some(original),
            "OpenAI SSE chunks remain unchanged and progressive"
        );
    }
}

#[tokio::test]
async fn provider_error_event_is_mapped_to_openai_sse_error_and_done() {
    let filter = filter("{}");
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = sse_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    arm(&mut ctx, false);
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let event = b"event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"overloaded\"}}\n\n";
    let mut body = Some(Bytes::from_static(event));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    let output = std::str::from_utf8(body.as_ref().unwrap()).unwrap();
    assert!(output.contains("overloaded"));
    assert!(output.contains("data: [DONE]"));

    // The terminal error frame carries the shared envelope member set.
    let payload = output
        .strip_prefix("data: ")
        .and_then(|data| data.split("\n\n").next())
        .unwrap_or_default();
    let error: serde_json::Value = serde_json::from_str(payload).unwrap();
    let members = error["error"].as_object().unwrap();
    let mut keys: Vec<_> = members.keys().collect();
    keys.sort();
    assert_eq!(keys, ["code", "message", "param", "type"]);
    assert!(error["error"]["param"].is_null());
    assert_eq!(error["error"]["type"], "server_error");
    assert_eq!(error["error"]["code"], "internal_error");
}

#[tokio::test]
async fn partial_record_limit_fails_closed_with_terminal_error() {
    let filter = filter("max_partial_event_bytes: 32\nmax_tool_blocks: 10");
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = sse_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    arm(&mut ctx, false);
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let mut body = Some(Bytes::from_static(
        b"event: x\ndata: 123456789012345\ndata: 123456789012345\ndata: 123456789012345\n",
    ));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut body, false).await.unwrap(),
        FilterAction::Continue
    ));
    let output = std::str::from_utf8(body.as_ref().unwrap()).unwrap();
    assert!(output.contains("adjust the streaming event size limit if needed"));
    assert!(output.contains("data: [DONE]"));

    let mut trailing = Some(Bytes::from_static(EVENTS.as_bytes()));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut trailing, true).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(trailing, Some(Bytes::new()));
}

#[tokio::test]
async fn tool_block_limit_describes_the_upstream_response() {
    let filter = filter("max_tool_blocks: 1");
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = sse_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    arm(&mut ctx, false);
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));

    let mut body = Some(Bytes::from_static(
        concat!(
            "event: message_start\n",
            r#"data: {"message":{"id":"msg_1","usage":{"input_tokens":3}}}"#,
            "\n\n",
            "event: content_block_start\n",
            r#"data: {"index":0,"content_block":{"type":"tool_use","id":"first","name":"lookup"}}"#,
            "\n\n",
            "event: content_block_start\n",
            r#"data: {"index":1,"content_block":{"type":"tool_use","id":"second","name":"lookup"}}"#,
            "\n\n",
        )
        .as_bytes(),
    ));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    let output = std::str::from_utf8(body.as_ref().unwrap()).unwrap();
    assert!(output.contains("upstream Anthropic response exceeded the streaming tool-block limit"));
    assert!(output.contains("Ask your platform administrator to increase the streaming tool-call limit"));
    assert!(output.contains("data: [DONE]"));
}

#[tokio::test]
async fn sse_empty_body_response_rejected_502() {
    let filter = filter("max_partial_event_bytes: 4096\nmax_tool_blocks: 10");
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = sse_response();
    response
        .headers
        .insert(http::header::CONTENT_LENGTH, HeaderValue::from_static("0"));
    let mut ctx = crate::test_utils::make_filter_context(&request);
    arm(&mut ctx, false);
    ctx.response_header = Some(&mut response);

    let action = filter.on_response(&mut ctx).await.unwrap();
    let FilterAction::Reject(rejection) = action else {
        unreachable!("expected Reject, got Continue");
    };
    assert_eq!(rejection.status, 502);
    assert!(
        rejection
            .headers
            .iter()
            .any(|(name, value)| name.eq_ignore_ascii_case("content-type") && value == "application/json")
    );
    let body: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(
        body,
        serde_json::json!({
            "error": {
                "message": "Anthropic provider stream ended before delivering any content. Ask your platform administrator to verify that the upstream is configured for Anthropic Messages-format streaming.",
                "type": "server_error",
                "code": "internal_error",
                "param": null,
            }
        })
    );
}

fn filter(yaml: &str) -> Box<dyn HttpFilter> {
    let config: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
    OpenaiChatCompletionsToAnthropicStreamFilter::from_config(&config).unwrap()
}

fn arm(ctx: &mut praxis_filter::HttpFilterContext<'_>, include_usage: bool) {
    // Pipeline execution sets this before each filter callback; the test
    // context helper intentionally leaves it unset.
    ctx.current_filter_id = Some(1);
    ctx.record_ai_metadata("openai_chat_completions_to_anthropic.bound.api_format", "messages");
    ctx.record_ai_metadata("openai_chat_completions_to_anthropic.request_stream", "true");
    ctx.record_ai_metadata("openai_chat_completions_to_anthropic.client_model", "client-model");
    ctx.record_ai_metadata(
        "openai_chat_completions_to_anthropic_stream.include_usage",
        include_usage.to_string(),
    );
}

fn sse_response() -> Response {
    Response {
        status: StatusCode::OK,
        headers: [(
            http::header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        )]
        .into_iter()
        .collect(),
    }
}
