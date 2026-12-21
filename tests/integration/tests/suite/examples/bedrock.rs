// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the Bedrock Converse translation example.

use std::{collections::HashMap, time::Duration};

use praxis_test_utils::{
    Backend, ProxyGuard, free_port, http_send, json_post, parse_body, parse_status, start_capturing_backend,
    start_proxy,
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

fn bedrock_converse_response(content: &[serde_json::Value]) -> String {
    serde_json::json!({
        "output": {
            "message": {
                "role": "assistant",
                "content": content
            }
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 12, "outputTokens": 7, "totalTokens": 19}
    })
    .to_string()
}

fn start_example_proxy(backend_port: u16) -> ProxyGuard {
    let proxy_port = free_port();

    let path = praxis_test_utils::example_config_path("bedrock/chat-completions-to-converse.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let patched = praxis_test_utils::patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3000", backend_port)]))
        .replace(
            "access_key_env_var: AWS_ACCESS_KEY_ID",
            "access_key_env_var: CARGO_PKG_NAME",
        )
        .replace(
            "secret_key_env_var: AWS_SECRET_ACCESS_KEY",
            "secret_key_env_var: CARGO_MANIFEST_DIR",
        );
    let config = praxis_core::config::Config::from_yaml(&patched)
        .unwrap_or_else(|e| panic!("parse bedrock/chat-completions-to-converse.yaml: {e}"));
    start_proxy(&config)
}

fn chat_request() -> String {
    serde_json::json!({
        "model": "anthropic.claude-3-haiku-20240307-v1:0",
        "messages": [{"role": "user", "content": "What is the capital of France?"}]
    })
    .to_string()
}

fn assert_bedrock_converse_response(content: &[serde_json::Value]) -> serde_json::Value {
    let backend = start_capturing_backend(&bedrock_converse_response(content));
    let proxy = start_example_proxy(backend.port());
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", &chat_request()));
    let response: serde_json::Value =
        serde_json::from_str(&parse_body(&raw)).expect("translated response should be JSON");
    let upstream: serde_json::Value =
        serde_json::from_str(&backend.body()).expect("translated upstream request should be JSON");

    assert_eq!(parse_status(&raw), 200, "translation should preserve success status");
    assert_eq!(
        response["choices"][0]["message"]["content"], "Paris is the capital of France.",
        "caller should receive OpenAI Chat Completions content"
    );
    assert_eq!(
        response["choices"][0]["finish_reason"], "stop",
        "Bedrock end_turn must map to the Chat Completions stop reason"
    );
    assert_eq!(
        response["usage"]["total_tokens"], 19,
        "Bedrock token usage must survive the response translation"
    );
    assert_eq!(
        upstream["messages"][0]["content"][0]["text"], "What is the capital of France?",
        "Bedrock should receive the translated Converse content block"
    );
    assert!(
        upstream.get("model").is_none(),
        "Bedrock Converse carries the model in the request path, not the body"
    );
    response
}

#[test]
fn bedrock_converse_translates_plain_text_end_to_end() {
    let response = assert_bedrock_converse_response(&[serde_json::json!({"text": "Paris is the capital of France."})]);
    assert!(
        response["choices"][0]["message"].get("reasoning").is_none(),
        "a response without reasoning must not gain a reasoning field"
    );
}

#[test]
fn bedrock_converse_surfaces_reasoning_beside_answer_end_to_end() {
    let response = assert_bedrock_converse_response(&[
        serde_json::json!({"reasoningContent": {"reasoningText": {"text": "Thinking", "signature": "opaque"}}}),
        serde_json::json!({"text": "Paris is the capital of France."}),
    ]);
    assert_eq!(
        response["choices"][0]["message"]["reasoning"], "Thinking",
        "Bedrock reasoning text should reach the caller in the vLLM reasoning field"
    );
}

#[test]
fn bedrock_converse_finite_rejection_never_completes_as_success() {
    let unrepresentable = [
        serde_json::json!({"citationsContent": {"citations": [], "content": [{"text": "cited"}]}}),
        serde_json::json!({"reasoningContent": {"futureVariant": {"text": "Thinking"}}}),
    ];
    for content in unrepresentable {
        // Delaying the body lets the upstream success headers reach the client
        // before the body hook rejects the translation.
        let backend = Backend::chunked(vec![bedrock_converse_response(std::slice::from_ref(&content))])
            .header("content-type", "application/json")
            .chunk_delay(Duration::from_millis(300))
            .start_with_shutdown();
        let proxy = start_example_proxy(backend.port());
        let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", &chat_request()));

        match parse_status(&raw) {
            500 => {},
            200 => {
                assert!(
                    !raw.ends_with("0\r\n\r\n"),
                    "a rejection after the headers must abort the body for {content}: {raw}"
                );
                assert!(
                    serde_json::from_str::<serde_json::Value>(&parse_body(&raw)).is_err(),
                    "a rejected translation must not reach the client as a completion for {content}: {raw}"
                );
            },
            status => panic!("unexpected status {status} for {content}: {raw}"),
        }
    }
}
