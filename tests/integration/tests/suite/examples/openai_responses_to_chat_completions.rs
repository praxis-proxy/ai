// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the Responses-to-Chat Completions example config.

use std::{collections::HashMap, time::Duration};

use praxis_test_utils::{
    Backend, StatefulCapturingBackend, TempSqlite, example_config_path, free_port, http_get, http_send, json_post,
    parse_body, parse_status, patch_yaml, start_capturing_backend, start_proxy,
};

const EXAMPLE: &str = "openai/responses/responses-to-chat-completions.yaml";

fn load_test_config(
    test_name: &str,
    listener_port: u16,
    port_map: &HashMap<&str, u16>,
) -> (praxis_core::config::Config, TempSqlite) {
    let db = TempSqlite::new(test_name);
    let yaml = std::fs::read_to_string(example_config_path(EXAMPLE)).expect("example config should exist");
    let patched = patch_yaml(
        &yaml.replace("sqlite://responses.db?mode=rwc", db.url()),
        listener_port,
        port_map,
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    (config, db)
}

fn load_budgeted_chat_config(
    test_name: &str,
    listener_port: u16,
    backend_port: u16,
    max_retained_bytes: usize,
) -> (praxis_core::config::Config, TempSqlite) {
    let db = TempSqlite::new(test_name);
    let yaml = std::fs::read_to_string(example_config_path(EXAMPLE)).expect("example config should exist");
    let with_db = yaml.replace("sqlite://responses.db?mode=rwc", db.url());
    let anchor = "              - filter: openai_responses_to_chat_completions";
    let budgeted = with_db.replace(
        anchor,
        &format!(
            "              - filter: openai_agentic_loop\n                max_retained_bytes: {max_retained_bytes}\n{anchor}"
        ),
    );
    assert_ne!(
        budgeted, with_db,
        "expected to insert the budgeted loop before Chat translation"
    );
    let patched = patch_yaml(
        &budgeted,
        listener_port,
        &HashMap::from([("127.0.0.1:3001", backend_port)]),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("budgeted Chat config should parse");
    (config, db)
}

#[test]
fn openai_responses_to_chat_completions_rejects_unrepresentable_logprob_bytes() -> Result<(), Box<dyn std::error::Error>>
{
    for (case, token_bytes, alternative_bytes, expected_status) in [
        ("valid", serde_json::json!([72, 105]), serde_json::json!([72, 105]), 200),
        ("main_null", serde_json::Value::Null, serde_json::json!([72, 105]), 500),
        (
            "alternative_null",
            serde_json::json!([72, 105]),
            serde_json::Value::Null,
            500,
        ),
        ("both_null", serde_json::Value::Null, serde_json::Value::Null, 500),
    ] {
        let chat = serde_json::json!({
            "id": "chatcmpl-logprob-bytes", "object": "chat.completion", "model": "m",
            "created": 0, "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hi"},
                "logprobs": {"content": [{"token": "Hi", "logprob": -0.1, "bytes": token_bytes,
                    "top_logprobs": [{"token": "Hi", "logprob": -0.2, "bytes": alternative_bytes}]}]}}]
        });
        let backend = StatefulCapturingBackend::new(vec![(200, chat.to_string())]).start_with_shutdown();
        let (config, _db) = load_test_config(case, free_port(), &HashMap::from([("127.0.0.1:3001", backend.port())]));
        let proxy = start_proxy(&config);
        let raw = http_send(
            proxy.addr(),
            &json_post(
                "/v1/responses",
                r#"{"model":"m","input":"hi","stream":false,"store":false,"top_logprobs":1,"include":["message.output_text.logprobs"]}"#,
            ),
        );
        assert_eq!(parse_status(&raw), expected_status, "{case}: {raw}");
        let body = parse_body(&raw);
        if expected_status == 200 {
            let response: serde_json::Value = serde_json::from_str(&body)?;
            assert_eq!(
                response["output"][0]["content"][0]["logprobs"],
                chat["choices"][0]["logprobs"]["content"]
            );
        } else {
            let error: serde_json::Value = serde_json::from_str(&body)?;
            assert_eq!(error["error"]["type"], "server_error");
            assert_eq!(error["error"]["code"], "server_error");
            assert!(error["error"]["param"].is_null());
            let message = error["error"]["message"].as_str().unwrap();
            assert!(
                message.contains("bytes must be integer arrays")
                    && message.contains("Retry without requesting logprobs"),
                "unsupported token records must produce actionable errors: {body}"
            );
        }
        let requests = backend.requests();
        assert_eq!(requests.len(), 1, "{case}");
        let upstream: serde_json::Value = serde_json::from_str(&requests[0].body)?;
        assert_eq!(upstream["logprobs"], true);
        assert_eq!(upstream["top_logprobs"], 1);
    }
    Ok(())
}

#[test]
fn retained_budget_preserves_buffered_chat_translation() {
    let chat_response = serde_json::json!({
        "id": "chatcmpl_budgeted",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello from Chat."}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
    });
    let backend = StatefulCapturingBackend::new(vec![(200, chat_response.to_string())]).start_with_shutdown();
    let (config, _db) = load_budgeted_chat_config("budgeted_chat_success", free_port(), backend.port(), 8_388_608);
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1-mini","input":"Hello","store":false}"#,
        ),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "in-budget Chat translation must succeed: {raw}"
    );
    let translated: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(translated["output"][0]["content"][0]["text"], "Hello from Chat.");
    assert_eq!(backend.requests().len(), 1);
}

#[test]
fn retained_budget_rejects_chat_request_before_dispatch() {
    let backend = StatefulCapturingBackend::new(vec![(200, "{}".to_owned())]).start_with_shutdown();
    let (config, _db) = load_budgeted_chat_config("budgeted_chat_reject", free_port(), backend.port(), 8_192);
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1-mini","input":"Hello","store":false}"#,
        ),
    );

    assert_eq!(parse_status(&raw), 413, "Chat translation budget must reject: {raw}");
    assert!(
        backend.requests().is_empty(),
        "over-budget Chat request must not dispatch"
    );
}

#[test]
fn openai_responses_to_chat_completions_translates_request_and_response() {
    let chat_response = serde_json::json!({
        "id": "chatcmpl_1",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Chat."},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
    });
    let backend = StatefulCapturingBackend::new(vec![(200, chat_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "translate_request_response",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let request = serde_json::json!({
        "model": "gpt-4.1-mini",
        "instructions": "Be concise.",
        "input": "Hello",
        "stream": false,
        "store": false
    });

    let raw = http_send(proxy.addr(), &json_post("/v1/responses/", &request.to_string()));
    let requests = backend.requests();
    let forwarded_request = requests.first().expect("backend should receive one request");
    let forwarded: serde_json::Value =
        serde_json::from_str(&forwarded_request.body).expect("backend request should be JSON");
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("client response should be JSON");

    assert_eq!(parse_status(&raw), 200);
    assert_eq!(forwarded_request.method, "POST");
    assert_eq!(forwarded_request.uri, "/v1/chat/completions");
    assert_eq!(forwarded["model"], "gpt-4.1-mini");
    assert_eq!(
        forwarded["messages"][0],
        serde_json::json!({"role": "system", "content": "Be concise."})
    );
    assert_eq!(forwarded["messages"][1]["role"], "user");
    assert_eq!(forwarded["messages"][1]["content"], "Hello");
    assert_eq!(forwarded["stream"], false);
    assert!(response["id"].as_str().is_some_and(|id| id.starts_with("resp_")));
    assert_eq!(response["object"], "response");
    assert_eq!(response["output"][0]["content"][0]["text"], "Hello from Chat.");
    assert_eq!(response["usage"]["input_tokens"], 4);
    assert_eq!(response["usage"]["output_tokens"], 3);
}

#[test]
fn openai_responses_to_chat_completions_preserves_finite_url_citations() {
    let chat_response = serde_json::json!({
        "id": "chatcmpl_search",
        "object": "chat.completion",
        "model": "gpt-5-search-api",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Source",
                "annotations": [{
                    "type": "url_citation",
                    "url_citation": {
                        "start_index": 0,
                        "end_index": 5,
                        "url": "https://example.com",
                        "title": "Example"
                    }
                }]
            },
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    });
    let backend = StatefulCapturingBackend::new(vec![(200, chat_response.to_string())]).start_with_shutdown();
    let (config, _db) = load_test_config(
        "finite_chat_url_citation",
        free_port(),
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-5-search-api","input":"Source","stream":false,"store":false}"#,
        ),
    );

    assert_eq!(parse_status(&raw), 200, "finite Chat translation should succeed: {raw}");
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("response should be JSON");
    assert_eq!(
        response["output"][0]["content"][0]["annotations"],
        serde_json::json!([{
            "type": "url_citation",
            "url": "https://example.com",
            "start_index": 0,
            "end_index": 5,
            "title": "Example"
        }])
    );
}

#[test]
fn openai_responses_to_chat_completions_drops_out_of_range_url_citations() {
    let chat_response = serde_json::json!({
        "id": "chatcmpl_bad_citation",
        "object": "chat.completion",
        "model": "gpt-5-search-api",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Source",
                "annotations": [{
                    "type": "url_citation",
                    "url_citation": {
                        "start_index": 0,
                        "end_index": 7,
                        "url": "https://example.com",
                        "title": "Example"
                    }
                }]
            },
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    });
    let backend = StatefulCapturingBackend::new(vec![(200, chat_response.to_string())]).start_with_shutdown();
    let (config, _db) = load_test_config(
        "finite_chat_bad_url_citation",
        free_port(),
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-5-search-api","input":"Hello","stream":false,"store":false}"#,
        ),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "an invalid citation must not fail the response: {raw}"
    );
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("response should be JSON");
    assert_eq!(response["output"][0]["content"][0]["text"], "Source");
    assert_eq!(
        response["output"][0]["content"][0]["annotations"],
        serde_json::json!([])
    );
    assert_eq!(backend.requests().len(), 1, "one Chat response should be translated");
}

#[test]
fn openai_responses_to_chat_completions_include_logprobs_enables_finite_chat_logprobs() {
    let logprobs = serde_json::json!([{
        "token": "Hi",
        "logprob": -0.1,
        "bytes": [72, 105],
        "top_logprobs": []
    }]);
    let chat_response = serde_json::json!({
        "id": "chatcmpl_include_logprobs",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hi"},
            "finish_reason": "stop",
            "logprobs": {"content": logprobs}
        }]
    });
    let backend = StatefulCapturingBackend::new(vec![(200, chat_response.to_string())]).start_with_shutdown();
    let (config, _db) = load_test_config(
        "include_logprobs_finite",
        free_port(),
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1-mini","input":"Hello","include":["message.output_text.logprobs"],"stream":false,"store":false}"#,
        ),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "finite include-logprobs request should succeed: {raw}"
    );
    let requests = backend.requests();
    let forwarded = requests
        .iter()
        .find(|request| request.method == "POST")
        .expect("Chat backend should receive the translated request");
    let forwarded: serde_json::Value = serde_json::from_str(&forwarded.body).expect("request should be JSON");
    assert_eq!(
        forwarded["logprobs"], true,
        "include requests chosen-token probabilities from Chat"
    );
    assert!(
        forwarded.get("top_logprobs").is_none(),
        "the request did not select an alternatives count"
    );

    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("response should be JSON");
    assert_eq!(
        response["output"][0]["content"][0]["logprobs"], logprobs,
        "finite Responses output preserves Chat token probabilities"
    );
}

#[test]
fn openai_responses_to_chat_completions_include_logprobs_enables_streaming_chat_logprobs() {
    let logprobs = serde_json::json!([{
        "token": "Hi",
        "logprob": -0.1,
        "bytes": [72, 105],
        "top_logprobs": []
    }]);
    let logprobs_only_chunk = serde_json::json!({
        "id": "chatcmpl_include_logprobs",
        "object": "chat.completion.chunk",
        "model": "gpt-4.1-mini",
        "choices": [{
            "index": 0,
            "delta": {},
            "logprobs": {"content": logprobs}
        }]
    });
    let text_chunk = serde_json::json!({
        "id": "chatcmpl_include_logprobs",
        "object": "chat.completion.chunk",
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "delta": {"content": "Hi"}}]
    });
    let terminal_chunk = serde_json::json!({
        "id": "chatcmpl_include_logprobs",
        "object": "chat.completion.chunk",
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    });
    let chunks =
        format!("data: {logprobs_only_chunk}\n\ndata: {text_chunk}\n\ndata: {terminal_chunk}\n\ndata: [DONE]\n\n");
    let backend = StatefulCapturingBackend::new(vec![(200, chunks)]).start_with_shutdown();
    let (config, _db) = load_test_config(
        "include_logprobs_streaming",
        free_port(),
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1-mini","input":"Hello","include":["message.output_text.logprobs"],"stream":true,"store":false}"#,
        ),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "streaming include-logprobs request should succeed: {raw}"
    );
    let requests = backend.requests();
    let forwarded = requests
        .iter()
        .find(|request| request.method == "POST")
        .expect("Chat backend should receive the translated request");
    let forwarded: serde_json::Value = serde_json::from_str(&forwarded.body).expect("request should be JSON");
    assert_eq!(
        forwarded["logprobs"], true,
        "include requests chosen-token probabilities from Chat"
    );
    assert!(
        forwarded.get("top_logprobs").is_none(),
        "the request did not select an alternatives count"
    );

    let body = parse_body(&raw);
    let text_deltas: Vec<_> = body
        .split("\n\n")
        .filter(|frame| frame.starts_with("event: response.output_text.delta\n"))
        .collect();
    assert_eq!(
        text_deltas.len(),
        1,
        "only the text-bearing Chat chunk emits a text delta"
    );
    let text_delta: serde_json::Value = serde_json::from_str(
        text_deltas[0]
            .lines()
            .nth(1)
            .and_then(|line| line.strip_prefix("data: "))
            .expect("text delta should contain JSON data"),
    )
    .expect("text delta should be JSON");
    assert_eq!(text_delta["delta"], "Hi", "text delta should contain provider text");
    assert_eq!(
        text_delta["logprobs"], logprobs,
        "deferred Chat probabilities should accompany their text delta"
    );
    let completed = body
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.completed\n"))
        .expect("stream should finish with response.completed");
    let data = completed
        .lines()
        .nth(1)
        .and_then(|line| line.strip_prefix("data: "))
        .expect("terminal event should contain JSON data");
    let response: serde_json::Value = serde_json::from_str(data).expect("terminal data should be JSON");
    assert_eq!(
        response["response"]["output"][0]["content"][0]["logprobs"], logprobs,
        "terminal Responses output preserves probabilities from a textless Chat chunk"
    );
}

#[test]
fn openai_responses_to_chat_completions_rejects_malformed_input_before_upstream() {
    let backend = StatefulCapturingBackend::new(vec![(200, r#"{}"#.to_owned())]).start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "malformed_input",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1-mini","input":42,"stream":false,"store":false}"#,
        ),
    );
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error response should be JSON");

    assert_eq!(parse_status(&raw), 400);
    assert_eq!(response["error"]["type"], "invalid_request_error");
    assert_eq!(
        response["error"]["message"],
        "unsupported Responses input type for Chat Completions translation: number. Send `input` as a string or array of input items."
    );
    assert!(
        backend.requests().is_empty(),
        "malformed input must not reach the backend"
    );
}

#[test]
fn responses_validator_rejects_prompt_template_before_chat_upstream() {
    let backend = StatefulCapturingBackend::new(vec![(200, r#"{}"#.to_owned())]).start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "prompt_template",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1-mini","input":"Say hello","prompt":{"id":"pmpt_123"},"stream":false,"store":false}"#,
        ),
    );
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error response should be JSON");

    assert_eq!(parse_status(&raw), 400, "managed prompt must return HTTP 400");
    assert_eq!(
        response["error"]["type"], "invalid_request_error",
        "managed prompt must use the invalid-request error type"
    );
    assert_eq!(
        response["error"]["message"],
        "prompt templates are supported only for OpenAI-owned upstreams; send prompt content via input (OpenAI deprecated reusable prompts)",
        "the canonical validator must own managed-provider prompt policy"
    );
    assert!(
        backend.requests().is_empty(),
        "prompt template must not be silently dropped or reach the Chat backend"
    );
}

#[test]
fn openai_responses_to_chat_completions_rejects_malformed_compaction_before_upstream() {
    let backend = StatefulCapturingBackend::new(vec![(200, r#"{}"#.to_owned())]).start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "malformed_compaction",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let request = serde_json::json!({
        "model": "gpt-4.1-mini",
        "input": [
            {"type": "compaction", "id": "compact_1", "encrypted_content": "%%%not-base64%%%"},
            {"role": "user", "content": "What did we decide?"}
        ],
        "stream": false,
        "store": false
    });

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request.to_string()));
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error response should be JSON");

    assert_eq!(parse_status(&raw), 400);
    assert_eq!(response["error"]["type"], "invalid_request_error");
    assert_eq!(
        response["error"]["message"],
        "Responses compaction input item field `encrypted_content` must be valid base64"
    );
    assert!(
        backend.requests().is_empty(),
        "malformed compaction must not reach the backend"
    );
}

#[test]
fn openai_responses_to_chat_completions_normalizes_finite_provider_error() {
    let backend = Backend::status(429, r#"{"error":{"code":"rate_limit_exceeded","message":"slow down"}}"#)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "finite_provider_error",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let request = r#"{"model":"gpt-4.1-mini","input":"Hello","stream":false,"store":false}"#;

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", request));
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error response should be JSON");

    assert_eq!(parse_status(&raw), 429);
    assert_eq!(response["error"]["code"], "rate_limit_exceeded");
    assert_eq!(response["error"]["type"], "rate_limit_exceeded");
    assert_eq!(response["error"]["message"], "slow down");
}

#[test]
fn openai_responses_to_chat_completions_rejects_malformed_finite_success() {
    let backend = Backend::fixed("{}")
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "malformed_finite_success",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let request = r#"{"model":"gpt-4.1-mini","input":"Hello","stream":false,"store":false}"#;

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", request));
    let body = parse_body(&raw);

    // A malformed finite success can only be detected after the body is
    // buffered, by which point the upstream `200 OK` headers may already be
    // committed. The converter therefore fails closed by aborting the transform
    // with a `FilterError` rather than a `Reject` (the unit tests
    // `malformed_success_aborts_after_headers_are_sent` and
    // `malformed_success_shape_aborts_after_headers_are_sent` pin this contract).
    // Inside the `iterative_request_router` step that abort surfaces as a
    // bodyless `500` gateway error end-to-end, so assert the fail-closed status
    // and that no upstream Chat Completions framing leaks to the client.
    assert_eq!(parse_status(&raw), 500);
    assert!(
        !body.contains("chat.completion"),
        "raw Chat framing must not leak on a finite abort: {body}"
    );
    assert!(
        !body.contains("event: response."),
        "no translated event stream may leak on a finite abort: {body}"
    );
}

#[test]
fn openai_responses_to_chat_completions_translates_streaming_sse() {
    let chunks = vec![
        "data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\n".to_owned(),
        "data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"annotations\":[{\"type\":\"url_citation\",\"url_citation\":{\"start_index\":0,\"end_index\":1,\"url\":\"https://example.com\",\"title\":\"Example\"}}]}}]}\n\n".to_owned(),
        "data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n".to_owned(),
        "data: [DONE]\n\n".to_owned(),
    ];
    let backend = Backend::chunked(chunks)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "sse_translation",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let request = r#"{"model":"gpt-4.1-mini","input":"Hello","stream":true,"store":false}"#;

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", request));
    let body = parse_body(&raw);

    assert_eq!(parse_status(&raw), 200);
    // The upstream Chat Completions framing never reaches the client.
    assert!(
        !body.contains("chat.completion.chunk"),
        "raw Chat framing leaked: {body}"
    );
    assert!(!body.contains("[DONE]"), "raw Chat sentinel leaked: {body}");
    // The client receives the canonical Responses SSE lifecycle instead.
    assert!(
        body.contains("event: response.created\n"),
        "missing response.created: {body}"
    );
    assert!(
        body.contains("event: response.output_text.delta\n"),
        "missing output_text.delta: {body}"
    );
    assert!(
        body.contains("event: response.output_text.annotation.added\n"),
        "missing citation annotation event: {body}"
    );
    assert!(
        body.contains("event: response.completed\n"),
        "missing response.completed: {body}"
    );

    let completed = body
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.completed\n"))
        .expect("stream should contain a terminal response.completed event");
    let data = completed
        .lines()
        .nth(1)
        .and_then(|line| line.strip_prefix("data: "))
        .expect("terminal event should carry a data line");
    let parsed: serde_json::Value = serde_json::from_str(data).expect("terminal event data should be JSON");
    assert_eq!(parsed["response"]["status"], "completed");
    assert_eq!(parsed["response"]["output"][0]["content"][0]["text"], "Hi");
    assert_eq!(
        parsed["response"]["output"][0]["content"][0]["annotations"],
        serde_json::json!([{
            "type": "url_citation",
            "url": "https://example.com",
            "start_index": 0,
            "end_index": 1,
            "title": "Example"
        }])
    );
}

#[test]
fn retained_budget_ends_chat_stream_once_after_partial_frame_overflow() {
    let chunks = vec![
        "data: {\"id\":\"chatcmpl_budget\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n".to_owned(),
        format!("data: {}", "x".repeat(256 * 1024)),
        "data: [DONE]\n\n".to_owned(),
    ];
    let backend = Backend::chunked(chunks)
        .header("content-type", "text/event-stream")
        .stall_after_first_chunk(Duration::from_millis(50))
        .start_with_shutdown();
    let (config, _db) =
        load_budgeted_chat_config("budgeted_chat_stream_overflow", free_port(), backend.port(), 8_388_608);
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1-mini","input":"Hello","stream":true,"store":true}"#,
        ),
    );

    assert_eq!(parse_status(&raw), 200, "the first event commits SSE headers: {raw}");
    let body = parse_body(&raw);
    assert!(body.contains("event: response.created\n"), "{body}");
    assert_eq!(body.matches("event: error\n").count(), 1, "{body}");
    assert!(!body.contains("event: response.completed\n"), "{body}");
    assert!(!body.contains("data: [DONE]"), "{body}");
    assert!(!body.contains("chat.completion.chunk"), "{body}");
    let created = body
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.created\n"))
        .unwrap();
    let payload: serde_json::Value =
        serde_json::from_str(created.lines().nth(1).unwrap().strip_prefix("data: ").unwrap()).unwrap();
    let response_id = payload["response"]["id"].as_str().unwrap();
    let (status, _) = http_get(proxy.addr(), &format!("/v1/responses/{response_id}"), None);
    assert_eq!(status, 404, "failed stream must not be stored as success");
}

#[test]
fn openai_responses_to_chat_completions_persists_streaming_terminal_when_stored() {
    let chunks = vec![
        "data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Stored\"}}]}\n\n".to_owned(),
        "data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n".to_owned(),
        "data: [DONE]\n\n".to_owned(),
    ];
    let backend = Backend::chunked(chunks)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "sse_store",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let request = r#"{"model":"gpt-4.1-mini","input":"Hello","stream":true,"store":true}"#;

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", request));
    assert_eq!(parse_status(&raw), 200);
    let body = parse_body(&raw);

    // Recover the streamed resource id from the lifecycle event.
    let created = body
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.created\n"))
        .expect("stream should contain a response.created event");
    let data = created
        .lines()
        .nth(1)
        .and_then(|line| line.strip_prefix("data: "))
        .expect("response.created should carry a data line");
    let parsed: serde_json::Value = serde_json::from_str(data).expect("created event data should be JSON");
    let response_id = parsed["response"]["id"]
        .as_str()
        .expect("created event should carry a response id")
        .to_owned();

    // The translated terminal resource must be persisted and retrievable.
    let (status, stored_body) = http_get(proxy.addr(), &format!("/v1/responses/{response_id}"), None);
    assert_eq!(status, 200, "store=true streaming response must be retrievable");
    let stored: serde_json::Value = serde_json::from_str(&stored_body).expect("stored response should be JSON");
    assert_eq!(stored["id"], response_id);
    assert_eq!(stored["status"], "completed");
    assert_eq!(stored["output"][0]["content"][0]["text"], "Stored");
}

#[test]
fn openai_responses_to_chat_completions_rejects_non_ok_sse_error_stream() {
    // A non-`200` SSE body is a provider-side error stream in Chat Completions
    // framing. Forwarding it verbatim would leak that framing to a Responses
    // client, so the proxy must fail closed rather than pass the stream through.
    let chunks = vec![
        "data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"boom\"}}]}\n\n".to_owned(),
        "data: [DONE]\n\n".to_owned(),
    ];
    let backend = Backend::chunked(chunks)
        .status(500)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "non_ok_sse_error_stream",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let request = r#"{"model":"gpt-4.1-mini","input":"Hello","stream":true,"store":false}"#;

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", request));
    let body = parse_body(&raw);

    assert!(
        parse_status(&raw) >= 500,
        "a non-200 SSE error stream must fail closed: status {}",
        parse_status(&raw)
    );
    // None of the upstream Chat Completions framing leaks to the client.
    assert!(
        !body.contains("chat.completion.chunk"),
        "raw Chat framing leaked to a Responses client: {body}"
    );
    assert!(!body.contains("[DONE]"), "raw Chat sentinel leaked: {body}");
}

#[test]
fn openai_responses_to_chat_completions_rejects_sse_for_non_streaming_request() {
    // The client asked for a finite (`stream:false`) response, so a backend that
    // replies with an SSE body violates the contract. The proxy must not install
    // streaming conversion and emit a Responses event stream the client never
    // requested; it must fail closed with a finite JSON error instead.
    let chunks = vec![
        "data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\n".to_owned(),
        "data: [DONE]\n\n".to_owned(),
    ];
    let backend = Backend::chunked(chunks)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "sse_for_non_streaming",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let request = r#"{"model":"gpt-4.1-mini","input":"Hello","stream":false,"store":false}"#;

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", request));
    let body = parse_body(&raw);

    assert_eq!(
        parse_status(&raw),
        502,
        "an SSE body for a non-streaming request must fail closed"
    );
    // No translated event stream reaches the client, and none of the upstream
    // Chat Completions framing leaks either. (The filter emits a finite JSON
    // error `Rejection`; asserting its exact body belongs at the unit level,
    // because a response-phase reject after upstream 200 headers is delivered
    // as a generic gateway error end-to-end.)
    assert!(
        !body.contains("event: response."),
        "streaming events leaked to a non-streaming client: {body}"
    );
    assert!(
        !body.contains("chat.completion.chunk"),
        "raw Chat framing leaked to a non-streaming client: {body}"
    );
    assert!(!body.contains("[DONE]"), "raw Chat sentinel leaked: {body}");
}

#[test]
fn openai_responses_to_chat_completions_translates_streaming_request_body() {
    let chat_response = serde_json::json!({
        "id": "chatcmpl_stream_fallback",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "finite fallback"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}
    });
    let backend = start_capturing_backend(&chat_response.to_string());
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "streaming_request",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let request = r#"{"model":"gpt-4.1-mini","input":"Hello","stream":true,"store":false}"#;

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", request));
    let forwarded: serde_json::Value = serde_json::from_str(&backend.body()).expect("backend request should be JSON");

    assert_eq!(
        parse_status(&raw),
        502,
        "a finite success response cannot satisfy the streaming client representation",
    );
    assert_eq!(forwarded["stream"], true);
    assert!(forwarded["messages"].is_array());
    assert_eq!(forwarded["messages"][0]["content"], "Hello");
    assert!(
        forwarded.get("input").is_none(),
        "Responses-only field `input` must not reach the Chat Completions backend"
    );
}

#[test]
fn openai_responses_to_chat_completions_rehydrates_finite_continuation() {
    let first_chat_response = serde_json::json!({
        "id": "chatcmpl_first",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "First answer"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    });
    let second_chat_response = serde_json::json!({
        "id": "chatcmpl_second",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Second answer"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}
    });
    let backend = StatefulCapturingBackend::new(vec![
        (200, first_chat_response.to_string()),
        (200, second_chat_response.to_string()),
    ])
    .start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "finite_continuation",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let first_raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1-mini","input":"First question","stream":false,"store":true}"#,
        ),
    );
    assert_eq!(parse_status(&first_raw), 200);
    let first_response: serde_json::Value =
        serde_json::from_str(&parse_body(&first_raw)).expect("first response should be JSON");
    let first_response_id = first_response["id"]
        .as_str()
        .expect("first response should have an id")
        .to_owned();

    let second_request = serde_json::json!({
        "model": "gpt-4.1-mini",
        "input": "Follow up",
        "previous_response_id": first_response_id,
        "stream": false,
        "store": false
    });
    let second_raw = http_send(proxy.addr(), &json_post("/v1/responses", &second_request.to_string()));
    assert_eq!(parse_status(&second_raw), 200);
    let second_response: serde_json::Value =
        serde_json::from_str(&parse_body(&second_raw)).expect("second response should be JSON");
    assert_eq!(second_response["previous_response_id"], first_response_id);

    let requests = backend.requests();
    assert_eq!(requests.len(), 2, "both turns should reach the Chat backend");
    let forwarded: serde_json::Value =
        serde_json::from_str(&requests[1].body).expect("second backend request should be JSON");
    assert_eq!(requests[1].uri, "/v1/chat/completions");
    assert_eq!(
        forwarded["messages"],
        serde_json::json!([
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Follow up"}
        ])
    );
    assert!(
        forwarded.get("input").is_none(),
        "Responses-only field `input` must not reach the Chat Completions backend"
    );
    assert!(
        forwarded.get("previous_response_id").is_none(),
        "Responses-only field `previous_response_id` must not reach the Chat Completions backend"
    );

    let (first_get_status, _) = http_get(proxy.addr(), &format!("/v1/responses/{first_response_id}"), None);
    assert_eq!(first_get_status, 200, "store=true response should remain retrievable");
    let second_response_id = second_response["id"]
        .as_str()
        .expect("second response should have an id");
    let (second_get_status, _) = http_get(proxy.addr(), &format!("/v1/responses/{second_response_id}"), None);
    assert_eq!(second_get_status, 404, "store=false response should not be persisted");
}

#[test]
fn openai_responses_to_chat_completions_rejects_unknown_previous_response() {
    let backend = StatefulCapturingBackend::new(vec![(
        200,
        serde_json::json!({
            "id": "chatcmpl_unused",
            "object": "chat.completion",
            "model": "gpt-4.1-mini",
            "choices": [],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        })
        .to_string(),
    )])
    .start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "unknown_previous_response",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1-mini","input":"Follow up","previous_response_id":"resp_missing","stream":false,"store":false}"#,
        ),
    );
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error response should be JSON");

    assert_eq!(parse_status(&raw), 400);
    assert_eq!(response["error"]["type"], "invalid_request_error");
    assert!(
        backend.requests().is_empty(),
        "unknown predecessor must not reach backend"
    );
}

#[test]
fn openai_responses_to_chat_completions_preserves_nonzero_zero_and_absent_cache_write_counts() {
    let chat_response_nonzero = serde_json::json!({
        "id": "chatcmpl_nonzero",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
            "prompt_tokens_details": {"cached_tokens": 80, "cache_write_tokens": 20}
        }
    });
    let chat_response_zero = serde_json::json!({
        "id": "chatcmpl_zero",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
            "prompt_tokens_details": {"cached_tokens": 80, "cache_write_tokens": 0}
        }
    });
    let chat_response_absent = serde_json::json!({
        "id": "chatcmpl_absent",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
            "prompt_tokens_details": {"cached_tokens": 80}
        }
    });

    let backend = StatefulCapturingBackend::new(vec![
        (200, chat_response_nonzero.to_string()),
        (200, chat_response_zero.to_string()),
        (200, chat_response_absent.to_string()),
    ])
    .start_with_shutdown();

    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "cache_write_counts",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);
    let req = r#"{"model":"gpt-4.1-mini","input":"Hi","stream":false,"store":false}"#;

    // 1. Nonzero
    let raw1 = http_send(proxy.addr(), &json_post("/v1/responses", req));
    let resp1: serde_json::Value = serde_json::from_str(&parse_body(&raw1)).unwrap();
    assert_eq!(resp1["usage"]["input_tokens_details"]["cached_tokens"], 80);
    assert_eq!(resp1["usage"]["input_tokens_details"]["cache_write_tokens"], 20);

    // 2. Zero
    let raw2 = http_send(proxy.addr(), &json_post("/v1/responses", req));
    let resp2: serde_json::Value = serde_json::from_str(&parse_body(&raw2)).unwrap();
    assert_eq!(resp2["usage"]["input_tokens_details"]["cached_tokens"], 80);
    assert_eq!(resp2["usage"]["input_tokens_details"]["cache_write_tokens"], 0);

    // 3. Absent
    let raw3 = http_send(proxy.addr(), &json_post("/v1/responses", req));
    let resp3: serde_json::Value = serde_json::from_str(&parse_body(&raw3)).unwrap();
    assert_eq!(resp3["usage"]["input_tokens_details"]["cached_tokens"], 80);
    assert_eq!(resp3["usage"]["input_tokens_details"]["cache_write_tokens"], 0);
}

#[test]
fn compact_rejected_on_translated_route() {
    let chat_response = serde_json::json!({
        "id": "chatcmpl_compact",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
    });
    let backend = StatefulCapturingBackend::new(vec![(200, chat_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "compact_rejected",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let create_raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1-mini","input":"Hello","stream":false,"store":true}"#,
        ),
    );
    assert_eq!(parse_status(&create_raw), 200);
    let created: serde_json::Value = serde_json::from_str(&parse_body(&create_raw)).unwrap();
    let response_id = created["id"].as_str().unwrap();

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses/compact",
            &format!(r#"{{"previous_response_id":"{response_id}"}}"#),
        ),
    );
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error response should be JSON");

    assert_eq!(parse_status(&raw), 400);
    assert_eq!(response["error"]["type"], "invalid_request_error");
    assert!(
        response["error"]["message"].as_str().unwrap().contains("compact"),
        "error must name the operation: {response}"
    );
    assert_eq!(
        backend.requests().len(),
        1,
        "only the create request should reach the backend, not compact"
    );
}

#[test]
fn count_input_tokens_rejected_on_translated_route() {
    let backend = StatefulCapturingBackend::new(vec![(200, r#"{}"#.to_owned())]).start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_test_config(
        "count_tokens_rejected",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses/input_tokens", r#"{"model":"gpt-4.1","input":"hello"}"#),
    );
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error response should be JSON");

    assert_eq!(parse_status(&raw), 400);
    assert_eq!(response["error"]["type"], "invalid_request_error");
    assert!(
        response["error"]["message"]
            .as_str()
            .unwrap()
            .contains("count input tokens"),
        "error must name the operation: {response}"
    );
    assert!(
        backend.requests().is_empty(),
        "count input tokens must not reach the backend on a translated route"
    );
}
