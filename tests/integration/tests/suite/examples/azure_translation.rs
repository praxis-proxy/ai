// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for Azure OpenAI translation example config.

use std::{
    collections::HashMap,
    io::{ErrorKind, Read as _, Write as _},
    net::TcpStream,
    time::Duration,
};

use praxis_test_utils::{
    Backend, StatefulCapturingBackend, free_port, http_send, json_post, parse_body, parse_header, parse_status,
    start_proxy,
};

use super::load_example_config;

fn azure_proxy(backend_port: u16) -> praxis_test_utils::ProxyGuard {
    azure_example_proxy("azure/chat-completions-to-openai.yaml", backend_port)
}

fn azure_preserving_proxy(backend_port: u16) -> praxis_test_utils::ProxyGuard {
    azure_example_proxy("azure/chat-completions-preserve-content-filter.yaml", backend_port)
}

fn azure_example_proxy(example: &str, backend_port: u16) -> praxis_test_utils::ProxyGuard {
    let proxy_port = free_port();
    let config = load_example_config(
        example,
        proxy_port,
        HashMap::from([("my-resource.openai.azure.com:443", backend_port)]),
    );
    start_proxy(&config)
}

#[test]
fn azure_fixture_example_translates_chat_requests() {
    let response = serde_json::json!({
        "id": "chatcmpl-fixture",
        "object": "chat.completion",
        "choices": [{"message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}]
    });
    let backend = StatefulCapturingBackend::new(vec![(200, response.to_string()), (200, response.to_string())])
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = load_example_config(
        "azure/chat-completions-to-openai-fixture.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let body = r#"{"model":"gpt-4o","messages":[{"role":"user","content":"Hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    assert_eq!(parse_status(&raw), 200);
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(response["choices"][0]["message"]["content"], "Hello");

    let requests = backend.requests();
    let captured = requests.iter().find(|request| request.method == "POST").unwrap();
    assert!(captured.uri.contains("/openai/deployments/gpt-4o/chat/completions"));
    assert!(captured.uri.contains("api-version=2024-10-21"));
    let forwarded: serde_json::Value = serde_json::from_str(&captured.body).unwrap();
    assert!(forwarded.get("model").is_none());
}

#[test]
fn azure_translation_forwards_request_with_api_version() {
    let response_json = serde_json::json!({
        "id": "chatcmpl-abc",
        "object": "chat.completion",
        "choices": [{"message": {"role": "assistant", "content": "Paris"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
    });
    // Extra 200s cover Pingora's health-check probe without exhausting
    // the scripted responses before the real POST.
    let backend = StatefulCapturingBackend::new(vec![
        (200, response_json.to_string()),
        (200, response_json.to_string()),
        (200, response_json.to_string()),
    ])
    .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"model":"gpt-4o","messages":[{"role":"user","content":"What is the capital of France?"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));

    assert_eq!(parse_status(&raw), 200);
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("response should be JSON");
    assert_eq!(response["choices"][0]["message"]["content"], "Paris");

    // Find the POST request (skip the health-check probe).
    let requests = backend.requests();
    let captured = requests
        .iter()
        .find(|r| r.method == "POST")
        .expect("should have a POST request");
    let forwarded_uri = &captured.uri;
    assert!(
        forwarded_uri.contains("/openai/deployments/gpt-4o/chat/completions"),
        "forwarded URI should contain deployment path, got: {forwarded_uri}"
    );
    assert!(
        forwarded_uri.contains("api-version=2024-10-21"),
        "forwarded URI should contain api-version, got: {forwarded_uri}"
    );

    let forwarded: serde_json::Value = serde_json::from_str(&captured.body).expect("captured body should be JSON");
    assert!(
        forwarded.get("model").is_none(),
        "model field should be stripped from Azure request"
    );
}

#[test]
fn azure_translation_strips_content_filter_fields() {
    let azure_response = serde_json::json!({
        "id": "chatcmpl-abc",
        "object": "chat.completion",
        "choices": [{
            "message": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop",
            "content_filter_results": {"hate": {"filtered": false, "severity": "safe"}}
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        "prompt_filter_results": [{"prompt_index": 0, "content_filter_results": {}}]
    });
    let backend = Backend::fixed(&azure_response.to_string())
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("response should be JSON");

    assert_eq!(parse_status(&raw), 200);
    assert!(
        response.get("prompt_filter_results").is_none(),
        "prompt_filter_results should be stripped"
    );
    assert!(
        response["choices"][0].get("content_filter_results").is_none(),
        "content_filter_results should be stripped"
    );
    assert_eq!(response["choices"][0]["message"]["content"], "Hello");
}

#[test]
fn azure_translation_normalizes_error_with_null_type() {
    let azure_error = serde_json::json!({
        "error": {
            "message": "The API deployment for this resource does not exist.",
            "type": null,
            "code": "DeploymentNotFound",
            "innererror": {"code": "DeploymentNotFound"}
        }
    });
    let backend = Backend::status(404, &azure_error.to_string())
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    let body_str = parse_body(&raw);

    assert_eq!(parse_status(&raw), 404);
    let response: serde_json::Value =
        serde_json::from_str(&body_str).unwrap_or_else(|e| panic!("error should be JSON: {e}\nbody: {body_str}"));
    assert_eq!(
        response["error"]["type"], "invalid_request_error",
        "null type should be filled from status"
    );
    assert_eq!(
        response["error"]["message"],
        "The API deployment for this resource does not exist."
    );
    assert!(
        response["error"].get("innererror").is_none(),
        "innererror should be stripped from normalized errors"
    );
}

#[test]
fn azure_translation_normalizes_error_status_with_event_stream_content_type() {
    let azure_error = serde_json::json!({
        "error": {
            "message": "The API deployment for this resource does not exist.",
            "type": null,
            "code": "DeploymentNotFound"
        }
    });
    let backend = Backend::status(404, &azure_error.to_string())
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    let body_str = parse_body(&raw);

    assert_eq!(parse_status(&raw), 404);
    assert_eq!(
        parse_header(&raw, "content-type").as_deref(),
        Some("application/json"),
        "normalized error should use a JSON content type"
    );
    let response: serde_json::Value =
        serde_json::from_str(&body_str).unwrap_or_else(|e| panic!("error should be JSON: {e}\nbody: {body_str}"));
    assert_eq!(
        response["error"]["type"], "invalid_request_error",
        "error status should take precedence over the event-stream content type"
    );
}

#[test]
fn azure_translation_passes_through_valid_error() {
    let openai_error = serde_json::json!({
        "error": {
            "message": "Rate limit exceeded",
            "type": "rate_limit_error",
            "code": "rate_limit_exceeded"
        }
    });
    let backend = Backend::status(429, &openai_error.to_string())
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error should be JSON");

    assert_eq!(parse_status(&raw), 429);
    assert_eq!(
        response["error"]["type"], "rate_limit_error",
        "already-valid error type should pass through unchanged"
    );
}

#[test]
fn azure_translation_strips_content_filter_from_sse_events() {
    let sse_body = concat!(
        "data: {\"id\":\"chatcmpl-abc\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"content_filter_results\":{}}]}\n\n",
        "data: {\"id\":\"chatcmpl-abc\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"content_filter_results\":{\"hate\":{\"filtered\":false}}}]}\n\n",
        "data: [DONE]\n\n",
    );
    let backend = Backend::fixed(sse_body)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    let response_body = parse_body(&raw);

    assert_eq!(parse_status(&raw), 200);
    assert!(
        !response_body.contains("content_filter_results"),
        "content_filter_results should be stripped from SSE events"
    );
    assert!(
        response_body.contains("\"content\":\"Hi\""),
        "content should be preserved"
    );
    assert!(response_body.contains("[DONE]"), "DONE sentinel should be preserved");
}

#[test]
fn azure_preserve_example_forwards_content_filter_fields() {
    let azure_response = serde_json::json!({
        "id": "chatcmpl-abc",
        "object": "chat.completion",
        "choices": [{
            "message": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop",
            "content_filter_results": {"hate": {"filtered": false, "severity": "safe"}}
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        "prompt_filter_results": [{"prompt_index": 0, "content_filter_results": {}}]
    });
    let backend = Backend::fixed(&azure_response.to_string())
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy = azure_preserving_proxy(backend.port());

    let body = r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("response should be JSON");

    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(
        response, azure_response,
        "the Azure response must reach the client unchanged"
    );
}

#[test]
fn azure_preserve_example_forwards_annotation_only_sse_frames() {
    let sse_body = concat!(
        "data: {\"id\":\"chatcmpl-abc\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"content_filter_results\":{}}],\"prompt_filter_results\":[{\"prompt_index\":0,\"content_filter_results\":{}}]}\n\n",
        "data: {\"id\":\"\",\"choices\":[{\"index\":0,\"finish_reason\":null,\"content_filter_results\":{\"hate\":{\"filtered\":false}},\"content_filter_offsets\":{\"check_offset\":2,\"start_offset\":0,\"end_offset\":2}}]}\n\n",
        "data: [DONE]\n\n",
    );
    let backend = Backend::fixed(sse_body)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy = azure_preserving_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    assert_eq!(parse_status(&raw), 200, "{raw}");

    let response_body = parse_body(&raw);
    let frames: Vec<&str> = response_body
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .collect();
    assert_eq!(frames.len(), 3, "every Azure frame must be forwarded: {response_body}");

    let content: serde_json::Value = serde_json::from_str(frames[0]).unwrap();
    assert_eq!(content["choices"][0]["delta"]["content"], "Hi");
    assert_eq!(content["choices"][0]["content_filter_results"], serde_json::json!({}));
    assert_eq!(content["prompt_filter_results"][0]["prompt_index"], 0);

    let annotation: serde_json::Value = serde_json::from_str(frames[1]).unwrap();
    assert_eq!(annotation["choices"][0]["delta"], serde_json::json!({}));
    assert_eq!(
        annotation["choices"][0]["content_filter_results"]["hate"]["filtered"],
        false
    );
    assert_eq!(annotation["choices"][0]["content_filter_offsets"]["end_offset"], 2);

    assert_eq!(frames[2], "[DONE]");
}

#[test]
fn azure_translation_preserves_multiline_sse_data() {
    let payload = serde_json::json!({
        "id": "chatcmpl-multiline",
        "object": "chat.completion.chunk",
        "choices": [{
            "index": 0,
            "delta": {"content": "Hello"},
            "finish_reason": null
        }]
    });
    let payload = serde_json::to_string_pretty(&payload).unwrap();
    let upstream = format!(
        "{}\ndata: [DONE]\n\n",
        payload
            .lines()
            .map(|line| format!("data: {line}\n"))
            .collect::<String>()
    );
    let backend = Backend::fixed(&upstream)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));

    assert_eq!(parse_status(&raw), 200);
    assert_eq!(
        parse_body(&raw),
        upstream,
        "multiline SSE data must survive Azure re-serialization"
    );
}

#[test]
fn azure_translation_sse_failure_before_headers_uses_core_problem_response() {
    let backend = Backend::fixed("data: incomplete Azure event")
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    let problem: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();

    assert_eq!(parse_status(&raw), 500, "{raw}");
    assert_eq!(problem["status"], 500);
    assert_eq!(problem["detail"], "Internal proxy error");
}

#[test]
fn azure_translation_sse_failure_after_headers_aborts_the_stream() {
    let backend = Backend::chunked(vec![
        concat!(r#"data: {"choices":[{"delta":{"content":"partial"}}]}"#, "\n\n").to_owned(),
        format!("data: {}\n\n", "x".repeat(1_048_576)),
    ])
    .header("content-type", "text/event-stream")
    .chunk_delay(Duration::from_millis(100))
    .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let raw = read_until_disconnect(proxy.addr(), &json_post("/v1/chat/completions", body));

    assert_eq!(parse_status(&raw), 200, "{raw}");
    let response = parse_body(&raw);
    assert!(response.contains(r#""content":"partial""#), "{raw}");
    assert!(!response.contains("SSE parse error"), "{raw}");
    // RFC 9112 §8 treats a chunked body without its final zero-sized chunk as incomplete.
    assert_eq!(
        parse_header(&raw, "transfer-encoding").as_deref(),
        Some("chunked"),
        "{raw}"
    );
    assert!(!raw.ends_with("0\r\n\r\n"), "the chunked transfer must abort: {raw}");
}


/// Read an aborted response, failing on a timeout or unexpected transport error.
fn read_until_disconnect(addr: &str, request: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut raw = String::new();
    if let Err(error) = stream.read_to_string(&mut raw) {
        assert_eq!(error.kind(), ErrorKind::ConnectionReset, "{error}: {raw}");
    }
    raw
}
