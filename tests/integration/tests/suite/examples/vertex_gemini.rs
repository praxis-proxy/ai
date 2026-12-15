// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the Vertex AI Gemini example config.

use std::{collections::HashMap, sync::LazyLock};

use jsonschema::{Draft, Validator};
use praxis_test_utils::{
    Backend, Recording, assert_error_is_openai_shaped, free_port, http_send, json_post,
    openapi::{component_schema_closure, parse_document},
    parse_body, parse_status, start_capturing_backend, start_proxy, start_stateful_backend,
};

use super::load_example_config;

/// Validator built from the repository's pinned OpenAI OpenAPI contract.
static CHAT_COMPLETION_RESPONSE_VALIDATOR: LazyLock<Validator> = LazyLock::new(|| {
    let spec_source = include_str!("../../../../../docs/conformance/specs/openai-openapi.yaml");
    let document = parse_document(spec_source).expect("pinned OpenAI OpenAPI document should parse");
    let selected = component_schema_closure(&document, &["CreateChatCompletionResponse"])
        .expect("response schema references should resolve");
    let mut schema = serde_json::to_value(
        selected
            .get("CreateChatCompletionResponse")
            .expect("CreateChatCompletionResponse should exist"),
    )
    .expect("response schema should convert to JSON");
    let schemas = selected
        .into_iter()
        .map(|(name, schema)| {
            serde_json::to_value(schema)
                .map(|schema| (name, schema))
                .expect("referenced response schema should convert to JSON")
        })
        .collect::<serde_json::Map<_, _>>();
    let schema_object = schema
        .as_object_mut()
        .expect("CreateChatCompletionResponse should be an object schema");
    schema_object.insert("components".to_owned(), serde_json::json!({ "schemas": schemas }));

    jsonschema::options()
        .with_draft(Draft::Draft7)
        .build(&schema)
        .expect("CreateChatCompletionResponse should compile")
});

fn assert_chat_completion_response_schema(response: &serde_json::Value) {
    CHAT_COMPLETION_RESPONSE_VALIDATOR
        .validate(response)
        .unwrap_or_else(|error| panic!("translated response violates the pinned OpenAI schema: {error}"));
}

fn translate_non_streaming(response_body: &str) -> serde_json::Value {
    let backend = Backend::fixed(response_body).start_with_shutdown();
    let proxy_port = free_port();
    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let request = serde_json::json!({
        "model": "gemini-2.0-flash",
        "messages": [{"role": "user", "content": "Hi"}],
    });
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", &request.to_string()));

    assert_eq!(parse_status(&raw), 200, "non-streaming translation should return 200");
    serde_json::from_str(&parse_body(&raw)).expect("response should be valid JSON")
}

fn forward_request_and_capture(request: &serde_json::Value) -> serde_json::Value {
    let backend =
        start_capturing_backend(r#"{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}"#);
    let proxy_port = free_port();
    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", &request.to_string()));

    assert_eq!(parse_status(&raw), 200, "request should reach the capturing backend");
    let forwarded = serde_json::from_str(&backend.body()).expect("captured backend body should be JSON");
    drop(proxy);
    forwarded
}

// -----------------------------------------------------------------------------
// Non-streaming
// -----------------------------------------------------------------------------

#[test]
fn vertex_gemini_non_streaming_translates_response() {
    let recording = Recording::load("vertex/gemini/basic_non_streaming.json");
    let response_body = recording.response_body();
    let backend = start_capturing_backend(&response_body);
    let proxy_port = free_port();

    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/chat/completions", &recording.request_body()),
    );
    let status = parse_status(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("response should be valid JSON");

    assert_eq!(status, 200, "non-streaming translation should return 200");
    assert_chat_completion_response_schema(&parsed);
    assert_eq!(parsed["object"], "chat.completion");
    assert_eq!(parsed["model"], "gemini-2.0-flash");
    assert!(
        parsed["id"]
            .as_str()
            .is_some_and(|id| id.starts_with("chatcmpl-vertex-")),
        "a response without Vertex responseId must receive a generated completion id"
    );
    assert_eq!(
        parsed["choices"][0]["message"]["content"], "4",
        "Gemini text part should become OpenAI message content"
    );
    assert_eq!(parsed["choices"][0]["finish_reason"], "stop");
    assert!(parsed["choices"][0]["message"]["refusal"].is_null());
    assert!(parsed["choices"][0]["logprobs"].is_null());
    assert_eq!(parsed["usage"]["prompt_tokens"], 12);
    assert_eq!(parsed["usage"]["completion_tokens"], 1);
    assert_eq!(parsed["usage"]["total_tokens"], 13);

    let forwarded: serde_json::Value =
        serde_json::from_str(&backend.body()).expect("captured backend body should be JSON");
    assert!(
        forwarded.get("contents").is_some(),
        "request should be translated to Gemini format with 'contents'"
    );
    assert!(
        forwarded.get("messages").is_none(),
        "OpenAI 'messages' should not be forwarded to Vertex"
    );

    drop(proxy);
}

#[test]
fn vertex_gemini_structured_output_schema_uses_json_schema_wire_field() {
    let request = serde_json::json!({
        "model": "gemini-2.0-flash",
        "messages": [{"role": "user", "content": "Return a result."}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "label": {"type": ["string", "null"]},
                        "values": {"type": "array", "items": {"type": ["integer", "null"]}},
                        "choice": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
                    }
                }
            }
        }
    });
    let forwarded = forward_request_and_capture(&request);

    assert_eq!(forwarded["generationConfig"]["responseMimeType"], "application/json");
    assert_eq!(
        forwarded["generationConfig"]["responseJsonSchema"]["properties"]["label"]["type"],
        serde_json::json!(["string", "null"])
    );
    assert_eq!(
        forwarded["generationConfig"]["responseJsonSchema"]["properties"]["choice"]["anyOf"],
        serde_json::json!([{"type": "string"}, {"type": "integer"}])
    );
}

#[test]
fn vertex_gemini_tool_schema_uses_json_schema_wire_field() {
    let request = serde_json::json!({
        "model": "gemini-2.0-flash",
        "messages": [{"role": "user", "content": "Look up the value."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "value": {"type": ["string", "null"]},
                        "choice": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
                    }
                }
            }
        }]
    });
    let forwarded = forward_request_and_capture(&request);

    assert_eq!(
        forwarded["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["type"],
        "object"
    );
    assert_eq!(
        forwarded["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["properties"]["value"]["type"],
        serde_json::json!(["string", "null"])
    );
    assert_eq!(
        forwarded["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["properties"]["choice"]["anyOf"],
        serde_json::json!([{"type": "string"}, {"type": "integer"}])
    );
}

#[test]
fn vertex_gemini_non_streaming_without_usage_is_schema_valid() {
    let parsed =
        translate_non_streaming(r#"{"candidates":[{"content":{"parts":[{"text":"Hello"}]},"finishReason":"STOP"}]}"#);

    assert_chat_completion_response_schema(&parsed);
    assert!(parsed.get("usage").is_none());
}

#[test]
fn vertex_gemini_non_streaming_maps_cached_content_tokens() {
    let parsed = translate_non_streaming(
        r#"{"candidates":[{"content":{"parts":[{"text":"Hello"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":100,"cachedContentTokenCount":80,"candidatesTokenCount":2,"totalTokenCount":102}}"#,
    );

    assert_chat_completion_response_schema(&parsed);
    assert_eq!(
        parsed["usage"]["prompt_tokens"], 100,
        "cached tokens stay inside prompt_tokens"
    );
    assert_eq!(parsed["usage"]["total_tokens"], 102);
    assert_eq!(
        parsed["usage"]["prompt_tokens_details"]["cached_tokens"], 80,
        "cachedContentTokenCount should become prompt_tokens_details.cached_tokens"
    );
}

#[test]
fn vertex_gemini_non_streaming_counts_thought_tokens_in_completion() {
    let parsed = translate_non_streaming(
        r#"{"candidates":[{"content":{"parts":[{"text":"Hello"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":50,"candidatesTokenCount":80,"thoughtsTokenCount":200,"totalTokenCount":330}}"#,
    );

    assert_chat_completion_response_schema(&parsed);
    assert_eq!(parsed["usage"]["prompt_tokens"], 50);
    assert_eq!(
        parsed["usage"]["completion_tokens"], 280,
        "thoughtsTokenCount should count inside completion_tokens"
    );
    assert_eq!(parsed["usage"]["total_tokens"], 330);
    assert_eq!(
        parsed["usage"]["completion_tokens_details"]["reasoning_tokens"], 200,
        "thoughtsTokenCount should become completion_tokens_details.reasoning_tokens"
    );
}

#[test]
fn vertex_gemini_non_streaming_logprobs_are_schema_valid() {
    let parsed = translate_non_streaming(
        r#"{
            "candidates": [{
                "content": {"parts": [{"text": "Hi"}]},
                "finishReason": "STOP",
                "logprobsResult": {
                    "chosenCandidates": [{"token": "Hi", "logProbability": -0.05}],
                    "topCandidates": [{"candidates": [{"token": "Hi", "logProbability": -0.05}]}]
                }
            }]
        }"#,
    );

    assert_chat_completion_response_schema(&parsed);
    assert!(parsed["choices"][0]["logprobs"].is_object());
    assert!(parsed["choices"][0]["logprobs"]["refusal"].is_null());
}

// -----------------------------------------------------------------------------
// Prompt-block error delivery (#2185)
// -----------------------------------------------------------------------------

/// A healthy finite Gemini response body.
const HEALTHY_BODY: &str = r#"{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}"#;

/// The request shared by the finite prompt-block tests.
const CHAT_REQUEST: &str = r#"{"model":"gemini-2.0-flash","messages":[{"role":"user","content":"Hello"}]}"#;

#[test]
fn vertex_gemini_prompt_block_delivers_openai_envelope() {
    // Vertex reports a blocked prompt as a finite HTTP 200 whose only content
    // is promptFeedback with a blockReason. The adapter rejects it with its
    // OpenAI envelope; the proxy's error boundary must deliver that envelope —
    // not RFC 9457 §3 problem details (§1 permits API-specific formats, and
    // this adapter's contract is the OpenAI error envelope) — and healthy
    // exchanges must work before and after, proving no per-exchange state
    // leaks past the rejection.
    let blocked = r#"{"promptFeedback":{"blockReason":"OTHER"}}"#.to_owned();
    let backend = start_stateful_backend(vec![
        (200, HEALTHY_BODY.to_owned()),
        (200, blocked),
        (200, HEALTHY_BODY.to_owned()),
    ]);
    let proxy_port = free_port();
    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));
    assert_eq!(parse_status(&raw), 200, "control before: translation should succeed");

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));
    let body = parse_body(&raw);
    assert_eq!(
        parse_status(&raw),
        500,
        "prompt block must surface as the adapter's 500"
    );
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("error body should be valid JSON");
    let error = parsed
        .get("error")
        .and_then(serde_json::Value::as_object)
        .unwrap_or_else(|| panic!("error envelope expected, got: {body}"));
    assert_eq!(error.get("type"), Some(&serde_json::json!("server_error")));
    assert_eq!(error.get("code"), Some(&serde_json::json!("server_error")));
    assert!(
        error.get("param").map(serde_json::Value::is_null).unwrap_or(false),
        "error.param must be null, got: {body}"
    );
    let message = error.get("message").and_then(serde_json::Value::as_str).unwrap();
    assert!(
        message.contains("blockReason: OTHER"),
        "message must name the provider's block reason, got: {body}"
    );
    assert!(
        message.contains("Modify the prompt"),
        "message must tell the client what to change, got: {body}"
    );
    assert!(
        parsed.get("detail").is_none(),
        "RFC 9457 §3 problem details must not be served instead of the OpenAI envelope: {body}"
    );

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));
    assert_eq!(
        parse_status(&raw),
        200,
        "control after: translation should still succeed"
    );

    drop(proxy);
}

#[test]
fn vertex_gemini_prompt_block_carries_provider_message() {
    // The provider's blockReasonMessage must reach the client error text.
    let blocked =
        r#"{"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"prompt violates policy"}}"#.to_owned();
    let backend = start_stateful_backend(vec![(200, blocked)]);
    let proxy_port = free_port();
    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));
    let body = parse_body(&raw);
    assert_eq!(parse_status(&raw), 500);
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("error body should be valid JSON");
    let message = parsed["error"]["message"]
        .as_str()
        .unwrap_or_else(|| panic!("error message expected, got: {body}"));
    assert!(
        message.contains("prompt violates policy"),
        "provider blockReasonMessage must reach the client, got: {body}"
    );

    drop(proxy);
}

#[test]
fn vertex_gemini_prompt_block_with_empty_candidates_array_delivers_envelope() {
    // ProtoJSON presence: `"candidates": []` is the same absent value as an
    // omitted field, so the prompt-block classification must run for both
    // representations and the client must see the same 500 envelope.
    let blocked = r#"{"candidates":[],"promptFeedback":{"blockReason":"OTHER"}}"#.to_owned();
    let backend = start_stateful_backend(vec![(200, blocked)]);
    let proxy_port = free_port();
    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));
    let body = parse_body(&raw);
    assert_eq!(
        parse_status(&raw),
        500,
        "empty candidates array must surface as the adapter's 500, got: {body}"
    );
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("error body should be valid JSON");
    let error = parsed
        .get("error")
        .and_then(serde_json::Value::as_object)
        .unwrap_or_else(|| panic!("error envelope expected, got: {body}"));
    assert_eq!(error.get("type"), Some(&serde_json::json!("server_error")));
    assert!(
        error
            .get("message")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|m| m.contains("blockReason: OTHER")),
        "message must name the provider's block reason, got: {body}"
    );
    assert!(
        parsed.get("detail").is_none(),
        "RFC 9457 §3 problem details must not be served instead of the OpenAI envelope: {body}"
    );

    drop(proxy);
}

#[test]
fn vertex_gemini_unreachable_backend_keeps_the_openai_error_shape() {
    // `ai_operation` in the example installs the OpenAI formatter, so a
    // proxy-generated failure (nothing listens on the backend port) is
    // OpenAI-shaped instead of falling back to RFC 9457 problem details.
    let dead_port = free_port();
    let proxy_port = free_port();
    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", dead_port)]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));
    assert_error_is_openai_shaped(&raw);

    drop(proxy);
}

// -----------------------------------------------------------------------------
// Streaming
// -----------------------------------------------------------------------------

#[test]
fn vertex_gemini_streaming_translates_sse_frames() {
    let recording = Recording::load("vertex/gemini/basic_streaming.json");
    let response_body = recording.response_body();
    let backend = Backend::fixed(&response_body)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();

    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/chat/completions", &recording.request_body()),
    );
    let body = parse_body(&raw);

    assert_eq!(parse_status(&raw), 200, "streaming translation should return 200");
    assert!(
        body.contains("chat.completion.chunk"),
        "stream should contain OpenAI chunk objects"
    );
    assert!(
        body.contains("Hello"),
        "translated stream should preserve the content text"
    );
    assert!(body.contains("[DONE]"), "stream should end with [DONE]");
}

#[test]
fn vertex_gemini_streaming_finalizes_no_argument_tool_call() {
    let response_body = concat!(
        "data: {\"candidates\":[{\"index\":0,\"content\":{\"parts\":[{\"functionCall\":{\"id\":\"fc-time\"}}]}}]}\n\n",
        "data: {\"candidates\":[{\"index\":0,\"content\":{\"parts\":[{\"functionCall\":{\"id\":\"fc-time\",\"name\":\"get_time\"}}]},\"finishReason\":\"STOP\"}]}\n\n",
    );
    let backend = Backend::fixed(response_body)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let request = serde_json::json!({
        "model": "gemini-2.0-flash",
        "messages": [{"role": "user", "content": "What time is it?"}],
        "tools": [{"type": "function", "function": {"name": "get_time"}}],
        "stream": true,
    });
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", &request.to_string()));
    let body = parse_body(&raw);

    assert_eq!(parse_status(&raw), 200, "streaming translation should return 200");
    assert!(body.contains("[DONE]"), "stream should end with [DONE]");
    let chunks = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str::<serde_json::Value>(data).expect("chunk should be valid JSON"))
        .collect::<Vec<_>>();
    let first_call = &chunks[0]["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(first_call["id"], "fc-time");
    assert!(first_call.get("function").is_none());

    let terminal = chunks
        .iter()
        .find(|chunk| chunk["choices"][0]["finish_reason"] == "tool_calls")
        .expect("stream should finish with tool_calls");
    let final_call = &terminal["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(final_call["index"], 0);
    assert_eq!(final_call["function"]["name"], "get_time");
    assert!(
        final_call.get("id").is_none(),
        "continuation must not repeat the tool-call id"
    );
    assert_eq!(final_call["function"]["arguments"], "{}");
}

// -----------------------------------------------------------------------------
// Error handling
// -----------------------------------------------------------------------------

#[test]
fn vertex_gemini_rejects_empty_body() {
    let backend = Backend::fixed("unused").start_with_shutdown();
    let proxy_port = free_port();

    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", ""));
    let parsed: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error should be valid JSON");

    assert_eq!(parse_status(&raw), 400, "empty body should be rejected with 400");
    assert_eq!(parsed["error"]["type"], "invalid_request_error");
}

#[test]
fn vertex_gemini_rejects_missing_model() {
    let backend = Backend::fixed("unused").start_with_shutdown();
    let proxy_port = free_port();

    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let body = r#"{"messages":[{"role":"user","content":"Hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    let parsed: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error should be valid JSON");

    assert_eq!(parse_status(&raw), 400, "missing model should be rejected with 400");
    assert_eq!(parsed["error"]["type"], "invalid_request_error");
}

#[test]
fn vertex_gemini_streaming_rejects_candidate_index_exceeding_requested_n() {
    let sse_body = "data: {\"candidates\":[{\"index\":0,\"content\":{\"parts\":[{\"text\":\"first\"}]}}]}\n\n\
                    data: {\"candidates\":[{\"index\":1,\"content\":{\"parts\":[{\"text\":\"unexpected\"}]}}]}\n\n";
    let backend = Backend::fixed(sse_body)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();

    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let request = r#"{"model":"gemini-2.0-flash","messages":[{"role":"user","content":"Hi"}],"stream":true,"n":1}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", request));
    let body = parse_body(&raw);

    assert_eq!(parse_status(&raw), 200, "streaming response start status should be 200");
    assert!(
        body.contains("first"),
        "translated stream should contain first choice delta"
    );
    assert!(
        !body.contains("unexpected"),
        "out-of-bounds candidate frame must not be translated"
    );
    assert!(
        !body.contains("[DONE]"),
        "out-of-bounds candidate must prevent [DONE] sentinel"
    );
    assert!(
        body.contains("server_error"),
        "rejected stream must end with terminal error frame"
    );
    assert!(
        body.contains("Ask your platform administrator to check the Vertex Gemini streaming response"),
        "the terminal stream error must explain what the administrator should check"
    );

    drop(proxy);
}

#[test]
#[expect(clippy::too_many_lines, reason = "tests streaming tool call slot overflow")]
fn vertex_gemini_streaming_rejects_excess_tool_call_slots() {
    let mut sse_lines = Vec::new();
    for i in 0..129 {
        let frame_json = serde_json::json!({
            "candidates": [{
                "index": 0,
                "content": {
                    "parts": [{
                        "functionCall": {
                            "id": format!("id-{i}"),
                            "name": "f",
                            "args": {}
                        }
                    }]
                }
            }]
        });
        sse_lines.push(format!("data: {frame_json}\n\n"));
    }
    sse_lines.push(
        "data: {\"candidates\":[{\"index\":0,\"finishReason\":\"STOP\",\"content\":{\"parts\":[]}}]}\n\n".to_owned(),
    );
    let sse_body = sse_lines.join("");

    let backend = Backend::fixed(&sse_body)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();

    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let request = r#"{"model":"gemini-2.0-flash","messages":[{"role":"user","content":"Hi"}],"stream":true,"n":1}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", request));
    let body = parse_body(&raw);

    assert_eq!(parse_status(&raw), 200, "streaming response start status should be 200");
    assert!(body.contains("id-0"), "stream must contain first tool call slot delta");
    assert!(
        body.contains("id-127"),
        "stream must contain 128th tool call slot delta"
    );
    assert!(
        !body.contains("id-128"),
        "129th tool call slot must be rejected before translation"
    );
    assert!(
        !body.contains("[DONE]"),
        "tool slot overflow must prevent [DONE] sentinel"
    );
    assert!(
        body.contains("server_error"),
        "tool slot overflow must end with terminal error frame"
    );
    assert!(
        body.contains("upstream SSE stream ended with errors or was truncated"),
        "tool slot overflow terminal error must contain standard error message"
    );

    drop(proxy);
}
