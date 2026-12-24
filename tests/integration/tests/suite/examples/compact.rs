// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the `compact` example config.
//!
//! Verifies that the example pipeline builds, simple requests pass
//! through, and the multi-turn compaction flow works end-to-end.

use std::{
    collections::HashMap,
    io::{Read as _, Write as _},
    net::TcpStream,
    sync::{Arc, Mutex},
    time::Duration,
};

use praxis_test_utils::{
    Backend, StatefulCapturingBackend, StatefulCapturingGuard, TempSqlite, bind_unique_port, example_config_path,
    free_port, http_send, json_post, parse_body, parse_status, patch_yaml, start_proxy,
};
use sqlx::Row as _;

use super::openai_file_resolve::{start_file_url_stub, start_files_api_stub};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Backend response for the first turn - stored by response_store.
/// The output text is long enough to exceed a 1000 token compact_threshold.
const FIRST_RESPONSE_JSON: &str = r#"{"id":"resp_compact","created_at":1000,"model":"gpt-4.1","object":"response","status":"completed","input":"Explain TCP vs UDP","output":[{"type":"message","content":[{"type":"output_text","text":"TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability. TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability. TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability. TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability. TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability. TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability. TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability. TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability. TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability. TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability. TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability. TCP is a connection-oriented protocol that provides reliable, ordered delivery of data. It establishes a connection through a three-way handshake before transmitting data. UDP is a connectionless protocol that sends data without establishing a connection first. TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. TCP is used for applications requiring reliability like web browsing and email while UDP is used for real-time applications like video streaming and gaming where speed matters more than reliability."}]}]}"#;

/// Chat Completions response used for the summarization callout.
///
/// Carries the full `CompletionUsage` shape - including
/// `prompt_tokens_details.cached_tokens` and
/// `completion_tokens_details.reasoning_tokens` - so tests can verify those
/// counts are threaded into the compaction `ResponseUsage`.
const CHAT_COMPLETIONS_RESPONSE: &str = r#"{"id":"chatcmpl-1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"Summary of the conversation."},"finish_reason":"stop"}],"usage":{"prompt_tokens":50,"completion_tokens":10,"total_tokens":60,"prompt_tokens_details":{"cached_tokens":5},"completion_tokens_details":{"reasoning_tokens":3}}}"#;

/// Responses API response returned for the main inference call.
const INFERENCE_RESPONSE: &str = r#"{"id":"resp_inf","created_at":2000,"model":"gpt-4.1","object":"response","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"QUIC is faster."}]}]}"#;

/// Summarization callout response that omits the `usage` object, forcing the
/// compaction usage to fall back to a tiktoken estimate.
const CHAT_COMPLETIONS_NO_USAGE: &str = r#"{"id":"chatcmpl-2","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"Summary of the conversation."},"finish_reason":"stop"}]}"#;

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Load the compact example config, replacing the SQLite URL and
/// patching listener/backend addresses.
fn load_compact_config(yaml: &str, db_url: &str, proxy_port: u16, backend_port: u16) -> praxis_core::config::Config {
    load_compact_config_with_files(yaml, db_url, proxy_port, backend_port, None)
}

/// Load the compact example, optionally pointing the Files API cluster at a stub.
fn load_compact_config_with_files(
    yaml: &str,
    db_url: &str,
    proxy_port: u16,
    backend_port: u16,
    files_api_port: Option<u16>,
) -> praxis_core::config::Config {
    let mut replaced = yaml
        .replace("sqlite://responses.db?mode=rwc", db_url)
        .replace("localhost:11434", &format!("127.0.0.1:{backend_port}"));
    if let Some(files_port) = files_api_port {
        replaced = replaced.replace("127.0.0.1:9999", &format!("127.0.0.1:{files_port}"));
    }
    let patched = patch_yaml(
        &replaced,
        proxy_port,
        &HashMap::from([("127.0.0.1:11434", backend_port)]),
    );
    praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse")
}

/// Drop `openai_doc_extract` so a test can assert the resolve-only shape.
fn without_doc_extract(yaml: &str) -> String {
    yaml.replace(
        "      - filter: openai_doc_extract\n        allow_pre_security_callout: true\n        on_unsupported: continue\n\n",
        "",
    )
}

/// Allow the test file-url stub origin so loopback fetches are not SSRF-blocked.
fn with_allowed_file_url_origin(yaml: &str, origin: &str) -> String {
    yaml.replace(
        "        file_url: resolve\n",
        &format!("        file_url: resolve\n        allowed_file_url_origins:\n          - \"{origin}\"\n"),
    )
}

/// True when any object in `value` still carries `key`.
fn json_contains_key(value: &serde_json::Value, key: &str) -> bool {
    match value {
        serde_json::Value::Object(map) => map.contains_key(key) || map.values().any(|v| json_contains_key(v, key)),
        serde_json::Value::Array(items) => items.iter().any(|v| json_contains_key(v, key)),
        _ => false,
    }
}

/// Start a sequenced backend that:
/// - Returns `first_response` for the first request (summarization callout)
/// - Returns `second_response` for the second request (inference callout)
///
/// The body of the second request is captured and available via the returned
/// `Arc<Mutex<Option<String>>>`.
fn start_sequenced_backend(
    first_response: &'static str,
    second_response: &'static str,
) -> (u16, Arc<Mutex<Option<String>>>) {
    let (listener, port) = bind_unique_port();
    let captured = Arc::new(Mutex::new(None::<String>));
    let capture_slot = Arc::clone(&captured);

    std::thread::spawn(move || {
        let mut call = 0_u32;
        for stream in listener.incoming().flatten() {
            call += 1;
            let body = if call == 1 { first_response } else { second_response };
            let slot = Arc::clone(&capture_slot);
            let body = body.to_owned();
            std::thread::spawn(move || {
                handle_sequenced_request(stream, &body, call, &slot);
            });
        }
    });

    (port, captured)
}

fn handle_sequenced_request(
    mut stream: TcpStream,
    response_body: &str,
    call: u32,
    captured: &Arc<Mutex<Option<String>>>,
) {
    stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut data = Vec::new();
    let mut buf = [0_u8; 4096];
    loop {
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => data.extend_from_slice(&buf[..n]),
        }
        let raw = String::from_utf8_lossy(&data);
        if let Some(header_end) = raw.find("\r\n\r\n") {
            let content_length: usize = raw
                .get(..header_end)
                .unwrap_or("")
                .lines()
                .find(|l| l.to_lowercase().starts_with("content-length:"))
                .and_then(|l| l.split_once(':').map(|(_, v)| v.trim().parse().ok()))
                .flatten()
                .unwrap_or(0);
            if data.len() >= header_end + 4 + content_length {
                break;
            }
        }
    }
    let raw = String::from_utf8_lossy(&data);
    let request_body = raw.split("\r\n\r\n").nth(1).unwrap_or("").to_owned();
    if call == 2 && !request_body.is_empty() {
        *captured.lock().unwrap() = Some(request_body);
    }
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        response_body.len(),
        response_body
    );
    drop(stream.write_all(response.as_bytes()));
}

/// Assert a `usage` object carries every field the OpenAI `ResponseUsage`
/// schema marks as required (including the nested detail objects).
fn assert_response_usage_contract(usage: &serde_json::Value) {
    assert!(usage["input_tokens"].is_u64(), "usage.input_tokens required: {usage}");
    assert!(usage["output_tokens"].is_u64(), "usage.output_tokens required: {usage}");
    assert!(usage["total_tokens"].is_u64(), "usage.total_tokens required: {usage}");
    let input_details = &usage["input_tokens_details"];
    assert!(
        input_details["cached_tokens"].is_u64(),
        "input_tokens_details.cached_tokens required: {usage}"
    );
    assert!(
        input_details["cache_write_tokens"].is_u64(),
        "input_tokens_details.cache_write_tokens required: {usage}"
    );
    assert!(
        usage["output_tokens_details"]["reasoning_tokens"].is_u64(),
        "output_tokens_details.reasoning_tokens required: {usage}"
    );
}

/// Assert a compaction `output` item carries every field the OpenAI
/// `CompactionBody` schema marks as required.
fn assert_compaction_item_contract(item: &serde_json::Value) {
    assert_eq!(item["type"], "compaction", "compaction item type: {item}");
    assert!(
        item["id"].as_str().is_some_and(|id| !id.is_empty()),
        "compaction item requires a non-empty id: {item}"
    );
    assert!(
        item["encrypted_content"].as_str().is_some_and(|c| !c.is_empty()),
        "compaction item requires encrypted_content: {item}"
    );
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn compact_passthrough() {
    let backend_guard = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();

    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    let config = load_compact_config(&yaml, "sqlite::memory:", proxy_port, backend_guard.port());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello"}"#),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "request without context_management should pass through"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_multi_turn_compaction() {
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();

    let db = TempSqlite::new("compact");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");

    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);

    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Explain TCP vs UDP"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should succeed");

    drop(backend1);
    drop(proxy1);

    let backend2 = Backend::fixed(CHAT_COMPLETIONS_RESPONSE)
        .header("content-type", "application/json")
        .start_with_shutdown();

    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend2.port());
    let proxy2 = start_proxy(&config2);

    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"Compare with QUIC","previous_response_id":"resp_compact","context_management":[{"type":"compaction","compact_threshold":1000}]}"#,
        ),
    );
    let status2 = parse_status(&raw2);
    assert_eq!(
        status2, 200,
        "second request with compaction should succeed (callout + pipeline completed)"
    );

    drop(proxy2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_verifies_summarization_call_and_compacted_state() {
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();

    let db = TempSqlite::new("compact_verify");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");

    // First turn: store a response.
    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Explain TCP vs UDP"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should succeed");
    drop(backend1);
    drop(proxy1);

    // Second turn: sequenced backend - first call is summarization, second is inference.
    let (backend_port, captured_inference_body) =
        start_sequenced_backend(CHAT_COMPLETIONS_RESPONSE, INFERENCE_RESPONSE);

    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend_port);
    let proxy2 = start_proxy(&config2);

    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"Compare with QUIC","previous_response_id":"resp_compact","context_management":[{"type":"compaction","compact_threshold":1000}]}"#,
        ),
    );
    assert_eq!(parse_status(&raw2), 200, "second request should succeed");
    drop(proxy2);

    // The inference request body must contain the compacted state.
    let inference_body = captured_inference_body
        .lock()
        .unwrap()
        .clone()
        .expect("inference request body should have been captured");
    let inference_json: serde_json::Value =
        serde_json::from_str(&inference_body).expect("inference body should be valid JSON");

    // The input should have exactly 2 items: the compacted summary + the current input.
    let input = inference_json["input"].as_array().expect("input should be an array");
    assert_eq!(
        input.len(),
        2,
        "compacted input should have exactly 2 items: summary + current input"
    );

    // The first item should be the translated compaction summary (assistant message).
    assert_eq!(
        input[0]["role"], "assistant",
        "first item should be the compaction summary as an assistant message"
    );
    let content = input[0]["content"]
        .as_str()
        .expect("summary content should be a string");
    assert!(
        content.contains("Previous conversation summary"),
        "summary should be labeled"
    );

    // The second item should be the current user input.
    let second = input[1]["content"]
        .as_str()
        .unwrap_or_else(|| input[1]["content"][0]["text"].as_str().unwrap_or(""));
    assert!(
        second.contains("Compare with QUIC"),
        "second item should be the current user input"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_preserves_resolved_file_url_as_file_data() {
    let file_url_port = start_file_url_stub();
    let origin = format!("http://127.0.0.1:{file_url_port}");
    let yaml = without_doc_extract(&with_allowed_file_url_origin(
        &std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
            .expect("example config should exist"),
        &origin,
    ));
    let inference =
        compact_follow_up_and_capture(&yaml, "compact_file_url", None, &file_url_follow_up_body(file_url_port));

    assert_no_unresolved_file_fields(&inference);
    let current = &inference["input"][1];
    assert_eq!(
        current["content"][0]["type"], "input_file",
        "resolve-only pipeline should keep input_file after compaction"
    );
    assert!(
        current["content"][0]
            .get("file_data")
            .and_then(serde_json::Value::as_str)
            .is_some(),
        "resolved file_data must reach the inference backend: {current}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_preserves_extracted_file_id_as_input_text() {
    let files_api_port = start_files_api_stub();
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    let inference = compact_follow_up_and_capture(&yaml, "compact_file_id", Some(files_api_port), FILE_ID_FOLLOW_UP);

    assert_no_unresolved_file_fields(&inference);
    let current = &inference["input"][1];
    assert_eq!(
        current["content"][0]["type"], "input_text",
        "doc_extract rewrite must survive compaction: {current}"
    );
    let text = current["content"][0]["text"]
        .as_str()
        .expect("extracted input_text should have a text field");
    assert!(
        text.contains("Hello, world!"),
        "extracted text should include file content: {text}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_example_extracts_file_url_and_does_not_restore_it() {
    let file_url_port = start_file_url_stub();
    let origin = format!("http://127.0.0.1:{file_url_port}");
    let yaml = with_allowed_file_url_origin(
        &std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
            .expect("example config should exist"),
        &origin,
    );
    let inference = compact_follow_up_and_capture(
        &yaml,
        "compact_example_file_url",
        None,
        &file_url_follow_up_body(file_url_port),
    );

    assert_no_unresolved_file_fields(&inference);
    let current = &inference["input"][1];
    assert_eq!(
        current["content"][0]["type"], "input_text",
        "example pipeline should extract the fetched file_url: {current}"
    );
    let text = current["content"][0]["text"]
        .as_str()
        .expect("extracted input_text should have a text field");
    assert!(
        text.contains("Hello, world!"),
        "extracted text should include file content: {text}"
    );
}

const FILE_ID_FOLLOW_UP: &str = r#"{"model":"gpt-4.1","previous_response_id":"resp_compact","context_management":[{"type":"compaction","compact_threshold":1000}],"input":[{"type":"message","role":"user","content":[{"type":"input_file","file_id":"test-file-123"}]}]}"#;

fn file_url_follow_up_body(file_url_port: u16) -> String {
    format!(
        r#"{{"model":"gpt-4.1","previous_response_id":"resp_compact","context_management":[{{"type":"compaction","compact_threshold":1000}}],"input":[{{"type":"message","role":"user","content":[{{"type":"input_file","file_url":"http://127.0.0.1:{file_url_port}/document.txt"}}]}}]}}"#
    )
}

fn assert_no_unresolved_file_fields(inference: &serde_json::Value) {
    let input = inference["input"]
        .as_array()
        .expect("inference input should be an array");
    assert_eq!(
        input.len(),
        2,
        "compacted input should have exactly 2 items: summary + current input"
    );
    assert_eq!(
        input[0]["role"], "assistant",
        "first item should be the compaction summary as an assistant message"
    );
    assert!(
        !json_contains_key(inference, "file_url"),
        "compacted outbound body must not restore file_url: {inference}"
    );
    assert!(
        !json_contains_key(inference, "file_id"),
        "compacted outbound body must not restore file_id: {inference}"
    );
}

/// Store the first compact turn, then send `follow_up` against a sequenced
/// backend and return the captured inference request JSON.
fn compact_follow_up_and_capture(
    yaml: &str,
    db_name: &str,
    files_api_port: Option<u16>,
    follow_up: &str,
) -> serde_json::Value {
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new(db_name);

    let config1 = load_compact_config_with_files(yaml, db.url(), proxy_port, backend1.port(), files_api_port);
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Explain TCP vs UDP"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should succeed");
    drop(backend1);
    drop(proxy1);

    let (backend_port, captured_inference_body) =
        start_sequenced_backend(CHAT_COMPLETIONS_RESPONSE, INFERENCE_RESPONSE);
    let config2 = load_compact_config_with_files(yaml, db.url(), proxy_port, backend_port, files_api_port);
    let proxy2 = start_proxy(&config2);
    let raw2 = http_send(proxy2.addr(), &json_post("/v1/responses", follow_up));
    assert_eq!(
        parse_status(&raw2),
        200,
        "compaction follow-up should succeed, body: {raw2}"
    );
    drop(proxy2);

    let inference_body = captured_inference_body
        .lock()
        .unwrap()
        .clone()
        .expect("inference request body should have been captured");
    serde_json::from_str(&inference_body).expect("inference body should be valid JSON")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_rejects_invalid_compact_threshold() {
    // Phase 1: store a response so the second turn rehydrates history and
    // the compact filter actually evaluates the compaction config.
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_invalid_threshold");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");

    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Explain TCP vs UDP"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should store response");
    drop(backend1);
    drop(proxy1);

    // Phase 2: a rehydrated request with a below-minimum threshold must be
    // rejected before any summarization callout.
    let backend2 = Backend::fixed(CHAT_COMPLETIONS_RESPONSE)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend2.port());
    let proxy2 = start_proxy(&config2);

    let raw = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"Compare with QUIC","previous_response_id":"resp_compact","context_management":[{"type":"compaction","compact_threshold":50}]}"#,
        ),
    );

    assert_eq!(parse_status(&raw), 400, "threshold below 1000 should return 400");
    assert!(
        raw.contains("invalid_request_error"),
        "response should be invalid_request_error: {raw}"
    );
    assert!(
        raw.contains("at least 1000"),
        "response should explain threshold requirement: {raw}"
    );
    drop(proxy2);
}

#[test]
fn compact_direct_input_skips_reactive_compaction() {
    let backend = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();

    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    let config = load_compact_config(&yaml, "sqlite::memory:", proxy_port, backend.port());
    let proxy = start_proxy(&config);

    // Send a full conversation in `input` with a valid compaction config
    // whose token count exceeds the threshold, but no previous_response_id.
    // Reactive compaction is still skipped because state.input ==
    // state.messages - there is no separable "current turn" to preserve
    // after summarization - so the request passes through untouched.
    let padding = "context padding ".repeat(700);
    let body = format!(
        r#"{{"model":"gpt-4.1","input":[{{"role":"user","content":"Explain TCP vs UDP in detail"}},{{"role":"assistant","content":"TCP is a connection-oriented protocol. {padding}"}},{{"role":"user","content":"Compare with QUIC"}}],"context_management":[{{"type":"compaction","compact_threshold":1000}}]}}"#
    );
    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &body));
    assert_eq!(
        parse_status(&raw),
        200,
        "direct input without rehydration should pass through without compaction"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint() {
    // Phase 1: store a response via normal inference.
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_explicit");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");

    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Explain TCP vs UDP"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should store response");
    drop(backend1);
    drop(proxy1);

    // Phase 2: POST /v1/responses/compact with the stored response_id.
    // The summarization callout reuses the inference cluster.
    let backend2 = Backend::fixed(CHAT_COMPLETIONS_RESPONSE)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend2.port());
    let proxy2 = start_proxy(&config2);

    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","previous_response_id":"resp_compact"}"#,
        ),
    );
    assert_eq!(parse_status(&raw2), 200, "explicit compact should return 200");

    let body = parse_body(&raw2);
    let resp: serde_json::Value = serde_json::from_str(&body).expect("response should be valid JSON");
    assert_eq!(
        resp["object"], "response.compaction",
        "should be a response.compaction object per the OpenAI contract"
    );
    // CompactResource required fields: id, object, output, created_at, usage.
    assert!(resp["id"].is_string(), "compaction response must have an id");
    assert!(
        resp["created_at"].is_number(),
        "compaction response must have created_at"
    );
    let output = resp["output"].as_array().expect("output should be an array");
    assert_eq!(output.len(), 1, "output should have one compaction item");
    assert_compaction_item_contract(&output[0]);

    let usage = &resp["usage"];
    assert_response_usage_contract(usage);
    // Usage is threaded through from the summarization callout, not re-estimated.
    // CHAT_COMPLETIONS_RESPONSE reports prompt=50, completion=10, total=60 with
    // cached_tokens=5 and reasoning_tokens=3 in its detail objects.
    assert_eq!(usage["input_tokens"], 50, "input_tokens must reflect callout usage");
    assert_eq!(usage["output_tokens"], 10, "output_tokens must reflect callout usage");
    assert_eq!(usage["total_tokens"], 60, "total_tokens must reflect callout usage");
    assert_eq!(
        usage["input_tokens_details"]["cached_tokens"], 5,
        "cached_tokens must be threaded from the callout's prompt_tokens_details"
    );
    assert_eq!(
        usage["output_tokens_details"]["reasoning_tokens"], 3,
        "reasoning_tokens must be threaded from the callout's completion_tokens_details"
    );
    drop(proxy2);

    // The explicit endpoint persists the compaction record. Read it back and
    // confirm the stored row matches the returned response and is itself
    // contract-shaped.
    let returned_id = resp["id"].as_str().expect("response id should be a string");
    let pool = sqlx::SqlitePool::connect(db.url())
        .await
        .expect("should connect to test database");
    let row = sqlx::query("SELECT tenant_id, model, response_object, messages FROM openai_responses WHERE id = ?")
        .bind(returned_id)
        .fetch_one(&pool)
        .await
        .expect("compaction record should be persisted");
    pool.close().await;

    let tenant_id: String = row.get("tenant_id");
    let model: String = row.get("model");
    assert_eq!(tenant_id, "default", "compaction record should use the default tenant");
    assert_eq!(model, "gpt-4.1", "compaction record should persist the request model");

    let stored_object: serde_json::Value = serde_json::from_slice(&row.get::<Vec<u8>, _>("response_object"))
        .expect("response_object should be valid JSON");
    assert_eq!(
        stored_object["object"], "response.compaction",
        "stored response_object should be a response.compaction"
    );
    assert_eq!(
        stored_object["id"], returned_id,
        "stored id should match the returned id"
    );
    assert_response_usage_contract(&stored_object["usage"]);

    let stored_messages: serde_json::Value =
        serde_json::from_slice(&row.get::<Vec<u8>, _>("messages")).expect("messages should be valid JSON");
    let items = stored_messages.as_array().expect("messages should be an array");
    assert_eq!(
        items.len(),
        1,
        "persisted messages should hold the single compaction item"
    );
    assert_compaction_item_contract(&items[0]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_cluster_requires_client_certificate() {
    let certs = praxis_test_utils::TestCertificates::generate();
    let client = certs.generate_client_cert();
    let port = praxis_test_utils::start_mtls_backend(&certs, CHAT_COMPLETIONS_RESPONSE);
    let source = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml")).unwrap();
    let db = TempSqlite::new("compact_mtls");
    for (identity, expected) in [(false, 502), (true, 200)] {
        let mut tls = serde_json::json!({"sni": "localhost", "ca": {"ca_path": certs.ca_cert_path}});
        if identity {
            tls["client_cert"] = serde_json::json!({"cert_path": client.cert_path, "key_path": client.key_path});
        }
        let mut config = load_compact_config(&source, db.url(), free_port(), port);
        config.clusters[0].tls = Some(serde_json::from_value(tls).unwrap());
        let proxy = start_proxy(&config);
        let raw = http_send(
            proxy.addr(),
            &json_post(
                "/v1/responses/compact",
                r#"{"model":"test","input":[{"role":"user","content":"Summarize this."}]}"#,
            ),
        );
        assert_eq!(
            parse_status(&raw),
            expected,
            "client identity present={identity}: {raw}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_cluster_applies_private_hostname_policy() {
    let backend = Backend::fixed(CHAT_COMPLETIONS_RESPONSE).start_with_shutdown();
    let source = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml")).unwrap();
    let db = TempSqlite::new("compact_private");
    for (allow_private, expected) in [(false, 502), (true, 200)] {
        let mut config = load_compact_config(&source, db.url(), free_port(), backend.port());
        config.clusters[0].endpoints =
            serde_json::from_value(serde_json::json!([format!("localhost:{}", backend.port())])).unwrap();
        config.insecure_options.allow_private_upstreams = allow_private;
        let proxy = start_proxy(&config);
        let raw = http_send(
            proxy.addr(),
            &json_post(
                "/v1/responses/compact",
                r#"{"model":"test","input":[{"role":"user","content":"Summarize this."}]}"#,
            ),
        );
        assert_eq!(
            parse_status(&raw),
            expected,
            "allow_private_upstreams={allow_private}: {raw}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_outbound_chain_cannot_reroute_summarization() {
    let intended =
        StatefulCapturingBackend::new(vec![(200, CHAT_COMPLETIONS_RESPONSE.to_owned())]).start_with_shutdown();
    let other = StatefulCapturingBackend::new(vec![(200, CHAT_COMPLETIONS_RESPONSE.to_owned())]).start_with_shutdown();
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .unwrap()
        .replace(
            "        cluster: inference-backend\n",
            &format!(
                r#"        cluster: inference-backend
        outbound_chain:
          name: reroute
          filters:
            - filter: router
              routes: [{{path_prefix: /, cluster: other}}]
            - filter: load_balancer
              clusters: [{{name: other, endpoints: ["127.0.0.1:{}"]}}]
"#,
                other.port()
            ),
        );
    let db = TempSqlite::new("compact_reroute");
    let config = load_compact_config(&yaml, db.url(), free_port(), intended.port());
    let proxy = start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"test","input":[{"role":"user","content":"Summarize this."}]}"#,
        ),
    );
    assert_eq!(parse_status(&raw), 502, "{raw}");
    assert!(intended.requests().is_empty());
    assert!(other.requests().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_response_is_valid_follow_up_target() {
    Box::pin(assert_compaction_follow_up(false)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_compressed_response_is_valid_follow_up_target() {
    Box::pin(assert_compaction_follow_up(true)).await;
}

/// Verify persisted compaction can be rehydrated with either storage codec.
async fn assert_compaction_follow_up(compressed: bool) {
    // Regression: the compaction response must be usable as a
    // `previous_response_id`. `rehydrate::validate_response_status` rejects any
    // stored record whose `status` is not "completed" (missing status reads as
    // 'unknown'), so the compaction object must persist `status: "completed"`.
    // Otherwise the id we hand back cannot actually be continued from, breaking
    // the follow-up continuity the endpoint advertises.

    // Phase 1: store a response via normal inference.
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_follow_up");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    let yaml = if compressed {
        yaml.replace(
            "        conversations_table: openai_conversations\n",
            "        conversations_table: openai_conversations\n        compression:\n          algorithm: zstd\n          level: 3\n",
        )
    } else {
        yaml
    };

    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Explain TCP vs UDP"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should store response");
    drop(backend1);
    drop(proxy1);

    // Phase 2: explicitly compact the stored response and capture the returned id.
    let backend2 = Backend::fixed(CHAT_COMPLETIONS_RESPONSE)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend2.port());
    let proxy2 = start_proxy(&config2);
    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","previous_response_id":"resp_compact"}"#,
        ),
    );
    assert_eq!(parse_status(&raw2), 200, "explicit compact should return 200");
    let compaction: serde_json::Value =
        serde_json::from_str(&parse_body(&raw2)).expect("response should be valid JSON");
    assert_eq!(
        compaction["status"], "completed",
        "compaction response must carry status 'completed' to be a valid follow-up target"
    );
    let compaction_id = compaction["id"]
        .as_str()
        .expect("compaction response should have an id")
        .to_owned();
    drop(backend2);
    drop(proxy2);

    if compressed {
        let pool = sqlx::SqlitePool::connect(db.url()).await.expect("database should open");
        let row = sqlx::query("SELECT response_object, input, messages FROM openai_responses WHERE id = ?")
            .bind(&compaction_id)
            .fetch_one(&pool)
            .await
            .expect("compaction record should be persisted");
        pool.close().await;
        for column in ["response_object", "input", "messages"] {
            assert!(
                row.get::<Vec<u8>, _>(column).starts_with(&[0x28, 0xB5, 0x2F, 0xFD]),
                "explicit compaction must compress {column}"
            );
        }
    }

    // Phase 3: send a follow-up request referencing the compaction id. Rehydrate
    // must accept the record (status == "completed") and continue from it. Before
    // the status fix this failed with 400 "cannot continue from response with
    // status 'unknown'".
    let backend3 = Backend::fixed(INFERENCE_RESPONSE)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let config3 = load_compact_config(&yaml, db.url(), proxy_port, backend3.port());
    let proxy3 = start_proxy(&config3);
    let follow_up =
        format!(r#"{{"model":"gpt-4.1","input":"Compare with QUIC","previous_response_id":"{compaction_id}"}}"#);
    let raw3 = http_send(proxy3.addr(), &json_post("/v1/responses", &follow_up));
    assert_eq!(
        parse_status(&raw3),
        200,
        "follow-up referencing the compaction id should rehydrate and succeed, body: {raw3}"
    );
    drop(proxy3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_inline_input() {
    // A contract-conforming `{model, input}` request (no previous_response_id)
    // must be accepted and compact the inline conversation directly.
    let backend = Backend::fixed(CHAT_COMPLETIONS_RESPONSE)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    let config = load_compact_config(&yaml, "sqlite::memory:", proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","input":[{"role":"user","content":"Explain TCP vs UDP"},{"role":"assistant","content":"TCP is reliable, UDP is not."}]}"#,
        ),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "standard {{model, input}} compact request should be accepted"
    );

    let body = parse_body(&raw);
    let resp: serde_json::Value = serde_json::from_str(&body).expect("response should be valid JSON");
    assert_eq!(resp["object"], "response.compaction");
    let output = resp["output"].as_array().expect("output should be an array");
    assert_eq!(output.len(), 1, "output should have one compaction item");
    assert_compaction_item_contract(&output[0]);
    assert_response_usage_contract(&resp["usage"]);
    drop(proxy);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_unknown_previous_response_id() {
    // Referencing a response that was never stored must fail before any
    // summarization callout, with a 404 not-found error. In the recommended
    // pipeline `rehydrate` runs ahead of compact and rejects the unknown
    // `previous_response_id` with 404, so that is what the client sees
    // end-to-end.
    let backend = Backend::fixed(CHAT_COMPLETIONS_RESPONSE)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    let config = load_compact_config(&yaml, "sqlite::memory:", proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","previous_response_id":"resp_never_stored"}"#,
        ),
    );

    assert_eq!(
        parse_status(&raw),
        404,
        "unknown previous_response_id should return 404"
    );
    assert!(
        raw.contains("No response found"),
        "response should explain the id was not found: {raw}"
    );
    drop(proxy);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_rejects_pending_shell_call_then_accepts_its_result() {
    // Explicit compaction of a stored response whose `shell_call` is still
    // in progress would drop the call and orphan the `shell_call_output` a
    // later continuation submits, so the endpoint fails closed with an
    // actionable 400 before any summarization callout. The stored history is
    // unchanged, so submitting the matching output afterwards still succeeds.
    let pending_shell_response = r#"{"id":"resp_pending_shell","created_at":1000,"model":"gpt-4.1","object":"response","status":"completed","input":"Run a command","output":[{"type":"shell_call","call_id":"call_pending","action":{"commands":["ls"]},"environment":{"type":"local"},"id":"sh_pending","status":"in_progress"}]}"#;
    let continuation_response = r#"{"id":"resp_after_result","created_at":2000,"model":"gpt-4.1","object":"response","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"Listed the files."}]}]}"#;
    let model = StatefulCapturingBackend::new(vec![
        (200, pending_shell_response.to_owned()),
        (200, continuation_response.to_owned()),
    ])
    .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_pending_shell");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    let config = load_compact_config(&yaml, db.url(), proxy_port, model.port());
    let proxy = start_proxy(&config);

    let created = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"Run a command","store":true}"#,
        ),
    );
    assert_eq!(parse_status(&created), 200, "store the pending tool call: {created}");

    let compacted = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","previous_response_id":"resp_pending_shell"}"#,
        ),
    );
    assert_eq!(
        parse_status(&compacted),
        400,
        "explicit compaction over a pending shell_call must fail closed: {compacted}"
    );
    assert!(
        compacted.contains("call_pending"),
        "the rejection names the pending call: {compacted}"
    );
    assert!(
        compacted.contains("submit its matching output before compacting"),
        "the rejection tells the client what to do first: {compacted}"
    );
    assert_eq!(
        model.requests().len(),
        1,
        "the rejected compaction must not trigger a summarization callout"
    );

    let result = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":[{"type":"shell_call_output","call_id":"call_pending","id":"sho_pending","status":"completed","max_output_length":1024,"output":[{"stdout":"file.txt","stderr":"","outcome":{"type":"exit","exit_code":0}}]},{"type":"message","role":"user","content":"Continue with the result"}],"previous_response_id":"resp_pending_shell","store":false}"#,
        ),
    );
    assert_eq!(
        parse_status(&result),
        200,
        "submitting the matching output after the rejected compaction must succeed: {result}"
    );
    let requests = model.requests();
    assert_eq!(requests.len(), 2, "only the create and the continuation round-trip");
    let outbound: serde_json::Value =
        serde_json::from_str(&requests[1].body).expect("continuation body should be JSON");
    let items = outbound["input"].as_array().expect("input should be an array");
    let call_pos = items
        .iter()
        .position(|item| item["type"] == "shell_call" && item["call_id"] == "call_pending");
    let output_pos = items
        .iter()
        .position(|item| item["type"] == "shell_call_output" && item["call_id"] == "call_pending");
    assert!(
        call_pos.is_some_and(|call| output_pos.is_some_and(|output| call < output)),
        "the stored pending call must still pair with the submitted output: {outbound}"
    );
    drop(proxy);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_fail_closed_on_callout_error() {
    // Phase 1: store a response to reference.
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_fail_closed");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");

    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Explain TCP vs UDP"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should store response");
    drop(backend1);
    drop(proxy1);

    // Phase 2: the summarization callout fails. The example config uses the
    // default on_failure=closed, so the request must be rejected with 502.
    let backend2 = Backend::status(500, r#"{"error":{"message":"backend exploded"}}"#)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend2.port());
    let proxy2 = start_proxy(&config2);

    let raw = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","previous_response_id":"resp_compact"}"#,
        ),
    );
    assert_eq!(
        parse_status(&raw),
        502,
        "failed callout under fail-closed should return 502"
    );
    assert!(
        raw.contains("summarization callout rejected"),
        "response should explain the callout was rejected: {raw}"
    );
    drop(proxy2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_fail_open_returns_schema_valid_empty_output() {
    // Phase 1: store a response to reference.
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_fail_open");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    // Opt the compact filter into fail-open so a failed callout yields a no-op
    // compaction response rather than a 502.
    let yaml = yaml.replace(
        "        default_model: llama3.2:1b\n",
        "        default_model: llama3.2:1b\n        on_failure: open\n",
    );

    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Explain TCP vs UDP"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should store response");
    drop(backend1);
    drop(proxy1);

    // Phase 2: the summarization callout fails. Under on_failure=open the
    // endpoint must return a schema-valid response.compaction with an EMPTY
    // output array (no compaction item = the no-op signal), never the raw
    // `{role, content}` messages, which would lack the required output-item
    // fields and break typed OpenAI clients.
    let backend2 = Backend::status(500, r#"{"error":{"message":"backend exploded"}}"#)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend2.port());
    let proxy2 = start_proxy(&config2);

    let raw = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","previous_response_id":"resp_compact"}"#,
        ),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "failed callout under fail-open should return 200: {raw}"
    );

    let body = parse_body(&raw);
    let resp: serde_json::Value = serde_json::from_str(&body).expect("response should be valid JSON");
    assert_eq!(
        resp["object"], "response.compaction",
        "fail-open response should still be a response.compaction object"
    );
    let output = resp["output"].as_array().expect("output should be an array");
    assert!(
        output.is_empty(),
        "fail-open output must be empty (no compaction item), got: {output:?}"
    );
    // No summary was produced, so no output tokens were generated.
    assert_response_usage_contract(&resp["usage"]);
    assert_eq!(
        resp["usage"]["output_tokens"], 0,
        "fail-open usage.output_tokens must be 0 (no summary produced)"
    );
    drop(proxy2);

    // The intact conversation must still be persisted so a follow-up request
    // using this response id rehydrates the full history rather than nothing.
    let returned_id = resp["id"].as_str().expect("response id should be a string");
    let pool = sqlx::SqlitePool::connect(db.url())
        .await
        .expect("should connect to test database");
    let row = sqlx::query("SELECT messages FROM openai_responses WHERE id = ?")
        .bind(returned_id)
        .fetch_one(&pool)
        .await
        .expect("compaction record should be persisted");
    pool.close().await;

    let stored_messages: serde_json::Value =
        serde_json::from_slice(&row.get::<Vec<u8>, _>("messages")).expect("messages should be valid JSON");
    let items = stored_messages.as_array().expect("messages should be an array");
    assert!(
        !items.is_empty(),
        "fail-open must persist the intact conversation, not an empty history"
    );
    assert!(
        items.iter().all(|m| m["type"] != "compaction"),
        "fail-open persisted history must not contain a compaction item: {items:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_estimates_usage_when_callout_omits_it() {
    // Phase 1: store a response to reference.
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_usage_fallback");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");

    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Explain TCP vs UDP"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should store response");
    drop(backend1);
    drop(proxy1);

    // Phase 2: the callout succeeds but omits `usage`; compaction usage must
    // fall back to a tiktoken estimate of the conversation and summary.
    let backend2 = Backend::fixed(CHAT_COMPLETIONS_NO_USAGE)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend2.port());
    let proxy2 = start_proxy(&config2);

    let raw = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","previous_response_id":"resp_compact"}"#,
        ),
    );
    assert_eq!(parse_status(&raw), 200, "explicit compact should return 200");

    let resp: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("response should be valid JSON");
    let usage = &resp["usage"];
    // Even on the estimated path the emitted usage must satisfy the contract.
    assert_response_usage_contract(usage);
    let input_tokens = usage["input_tokens"].as_u64().expect("input_tokens should be a number");
    let output_tokens = usage["output_tokens"]
        .as_u64()
        .expect("output_tokens should be a number");
    // The stored conversation is large, so the estimate must be non-trivial and
    // must NOT be the callout values (there were none to thread through).
    assert!(
        input_tokens > 100,
        "estimated input_tokens should reflect the long conversation"
    );
    assert!(output_tokens > 0, "estimated output_tokens should reflect the summary");
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        input_tokens + output_tokens,
        "total should be the sum of estimated input and output tokens"
    );
    drop(proxy2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_reactive_with_store_false_does_not_persist() {
    // Phase 1: store the first turn.
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_store_false");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");

    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Explain TCP vs UDP"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should store response");
    drop(backend1);
    drop(proxy1);

    // Phase 2: a reactive compaction turn with store:false. The callout
    // summarizes, the compacted request is forwarded to inference, but nothing
    // from this turn - neither the inference response nor an orphan compaction
    // row - may be persisted.
    let (backend_port, _captured) = start_sequenced_backend(CHAT_COMPLETIONS_RESPONSE, INFERENCE_RESPONSE);
    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend_port);
    let proxy2 = start_proxy(&config2);

    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"Compare with QUIC","previous_response_id":"resp_compact","context_management":[{"type":"compaction","compact_threshold":1000}],"store":false}"#,
        ),
    );
    assert_eq!(parse_status(&raw2), 200, "compaction turn should succeed");
    drop(proxy2);

    // The database must still contain exactly the first turn's response.
    let pool = sqlx::SqlitePool::connect(db.url())
        .await
        .expect("should connect to test database");
    let total: i64 = sqlx::query("SELECT COUNT(*) AS n FROM openai_responses")
        .fetch_one(&pool)
        .await
        .expect("count query should run")
        .get("n");
    let inference_persisted: i64 = sqlx::query("SELECT COUNT(*) AS n FROM openai_responses WHERE id = ?")
        .bind("resp_inf")
        .fetch_one(&pool)
        .await
        .expect("lookup query should run")
        .get("n");
    pool.close().await;

    assert_eq!(
        total, 1,
        "store:false turn must not add rows (only the first turn persists)"
    );
    assert_eq!(
        inference_persisted, 0,
        "the store:false inference response must not be persisted"
    );
}

// -----------------------------------------------------------------------------
// Malformed-field rejection through the full compact graph (issue #1403)
// -----------------------------------------------------------------------------

/// Count the summarization/inference POSTs a capturing backend received,
/// ignoring GET/HEAD readiness probes so the count reflects real callouts.
fn callout_count(backend: &StatefulCapturingGuard) -> usize {
    backend.requests().iter().filter(|r| r.method == "POST").count()
}

/// Count persisted response rows in the test database.
async fn count_response_rows(db_url: &str) -> i64 {
    let pool = sqlx::SqlitePool::connect(db_url)
        .await
        .expect("should connect to test database");
    let n: i64 = sqlx::query("SELECT COUNT(*) AS n FROM openai_responses")
        .fetch_one(&pool)
        .await
        .expect("count query should run")
        .get("n");
    pool.close().await;
    n
}

/// Assert `raw` is an HTTP 400 `invalid_request_error` whose body mentions `needle`.
fn assert_rejected_400(raw: &str, needle: &str) {
    assert_eq!(
        parse_status(raw),
        400,
        "malformed compact request must return 400: {raw}"
    );
    assert!(
        raw.contains("invalid_request_error"),
        "response should be an invalid_request_error: {raw}"
    );
    assert!(
        raw.contains(needle),
        "response should explain the error ({needle}): {raw}"
    );
}

/// Send a single compact `body` (no stored history) against a capturing backend
/// and return `(raw_response, callout_count, persisted_row_count)`.
async fn run_inline_compact(db_name: &str, body: &str) -> (String, usize, i64) {
    let backend =
        StatefulCapturingBackend::new(vec![(200, CHAT_COMPLETIONS_RESPONSE.to_owned()); 4]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new(db_name);
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    let config = load_compact_config(&yaml, db.url(), proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/responses/compact", body));
    let callouts = callout_count(&backend);
    drop(proxy);
    let rows = count_response_rows(db.url()).await;
    (raw, callouts, rows)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_wrong_typed_instructions() {
    // Issue #1403 case 1: a numeric `instructions` must 400, not be silently
    // dropped and summarized with the caller's instructions treated as absent.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_instructions",
        r#"{"model":"gpt-4.1","input":"INLINE-CONTENT","instructions":123}"#,
    )
    .await;
    assert_rejected_400(&raw, "instructions must be a string");
    assert_eq!(
        callouts, 0,
        "wrong-typed instructions must not trigger a summarization callout"
    );
    assert_eq!(rows, 0, "wrong-typed instructions must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_non_object_input_item() {
    // Issue #1403 case 2: `[123]` must 400, not be accepted into the input list
    // where it would summarize empty content.
    let (raw, callouts, rows) =
        run_inline_compact("compact_reject_input_item", r#"{"model":"gpt-4.1","input":[123]}"#).await;
    assert_rejected_400(&raw, "input[0] must be an object");
    assert_eq!(
        callouts, 0,
        "a malformed input item must not trigger a summarization callout"
    );
    assert_eq!(rows, 0, "a malformed input item must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_malformed_message_content() {
    // Issue #1403 follow-up: an object item whose `content` is wrong-typed used
    // to pass the object check and then be silently formatted into empty text,
    // returning 200 with one empty-conversation callout and one persisted row.
    // It must now 400 before any callout or store write.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_message_content",
        r#"{"model":"gpt-4.1","input":[{"role":"user","content":123}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].content must be a string or an array");
    assert_eq!(
        callouts, 0,
        "a message with malformed content must not trigger a summarization callout"
    );
    assert_eq!(
        rows, 0,
        "a message with malformed content must not persist a compaction"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_non_text_content_before_callout() {
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_non_text_content",
        r#"{"model":"gpt-4.1","input":[{"role":"user","content":[{"type":"input_text","text":"look"},{"type":"input_image","image_url":"https://example.test/image.png"}]}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input_image");
    assert_eq!(
        callouts, 0,
        "non-text content must not trigger a lossy summarization callout"
    );
    assert_eq!(rows, 0, "rejected non-text content must not be persisted");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_output_text_annotations_before_callout() {
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_output_annotations",
        r#"{"model":"gpt-4.1","input":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"source","annotations":[{"type":"url_citation","url":"https://example.test"}]}]}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "annotations");
    assert_eq!(
        callouts, 0,
        "annotated text must not trigger a lossy summarization callout"
    );
    assert_eq!(rows, 0, "rejected annotated text must not be persisted");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_wrong_typed_input_scalar() {
    // A wrong-typed scalar input with no prior id must 400 with the type error
    // rather than the generic "input or previous_response_id" message.
    let (raw, callouts, rows) =
        run_inline_compact("compact_reject_input_scalar", r#"{"model":"gpt-4.1","input":123}"#).await;
    assert_rejected_400(&raw, "input must be a string or an array of items");
    assert_eq!(
        callouts, 0,
        "wrong-typed input must not trigger a summarization callout"
    );
    assert_eq!(rows, 0, "wrong-typed input must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_wrong_typed_previous_response_id() {
    // Existing prior-id rejection control: a non-string `previous_response_id`
    // is rejected (by rehydrate ahead of compact) with 400 and no callout.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_prev_id",
        r#"{"model":"gpt-4.1","input":"INLINE-CONTENT","previous_response_id":123}"#,
    )
    .await;
    assert_rejected_400(&raw, "previous_response_id must be a string");
    assert_eq!(
        callouts, 0,
        "wrong-typed previous_response_id must not trigger a callout"
    );
    assert_eq!(
        rows, 0,
        "wrong-typed previous_response_id must not persist a compaction"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_wrong_typed_input_with_valid_history() {
    // Issue #1403 case 3: wrong-typed input must 400 even when the referenced
    // previous_response_id points at valid stored history (it must never
    // silently collapse to an empty input and summarize history alone).

    // Phase 1: store a response so there is valid history to reference.
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_reject_input_history");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");

    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"HISTORY-CONTENT"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should store response");
    drop(backend1);
    drop(proxy1);
    assert_eq!(
        count_response_rows(db.url()).await,
        1,
        "precondition: exactly the stored history row exists"
    );

    // Phase 2: a wrong-typed input alongside the valid prior id must be rejected
    // before any summarization callout, leaving the stored history untouched.
    let backend2 =
        StatefulCapturingBackend::new(vec![(200, CHAT_COMPLETIONS_RESPONSE.to_owned()); 4]).start_with_shutdown();
    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend2.port());
    let proxy2 = start_proxy(&config2);
    let raw = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","input":123,"previous_response_id":"resp_compact"}"#,
        ),
    );
    assert_rejected_400(&raw, "input must be a string or an array of items");
    assert_eq!(
        callout_count(&backend2),
        0,
        "wrong-typed input must not trigger a callout even with valid history"
    );
    drop(proxy2);
    assert_eq!(
        count_response_rows(db.url()).await,
        1,
        "no new compaction may be persisted for the rejected request"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_valid_inline_input_makes_one_callout_and_persists() {
    // Positive control contrasting the #1403 rejection cases: a valid inline
    // input compacts with exactly one summarization callout and one stored row.
    let backend =
        StatefulCapturingBackend::new(vec![(200, CHAT_COMPLETIONS_RESPONSE.to_owned()); 4]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_valid_inline_counts");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    let config = load_compact_config(&yaml, db.url(), proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","input":[{"role":"user","content":"Explain TCP vs UDP"},{"role":"assistant","content":"TCP is reliable."}]}"#,
        ),
    );
    assert_eq!(parse_status(&raw), 200, "valid inline compact should succeed: {raw}");

    let requests = backend.requests();
    let callouts: Vec<_> = requests.iter().filter(|r| r.method == "POST").collect();
    assert_eq!(
        callouts.len(),
        1,
        "valid compact must make exactly one summarization callout"
    );
    assert!(
        callouts[0].body.contains("Explain TCP vs UDP"),
        "the summarization callout must carry the inline conversation: {}",
        callouts[0].body
    );
    drop(proxy);

    assert_eq!(
        count_response_rows(db.url()).await,
        1,
        "valid compact must persist exactly one compaction row"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_model_only_returns_noop_compaction() {
    // Issue #1139: `model` is the only required field, so a model-only body is
    // schema-valid and must not be rejected. With no conversation to summarize
    // there is no callout, and the empty conversation is persisted as a no-op
    // compaction (empty `output`, zero usage, empty stored history) — the same
    // convention as a fail-open no-op.
    let backend =
        StatefulCapturingBackend::new(vec![(200, CHAT_COMPLETIONS_RESPONSE.to_owned()); 4]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_model_only_noop");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    let config = load_compact_config(&yaml, db.url(), proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses/compact", r#"{"model":"gpt-4.1"}"#),
    );
    assert_eq!(parse_status(&raw), 200, "model-only compact should succeed: {raw}");

    let resp: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("response should be valid JSON");
    assert_eq!(
        resp["object"], "response.compaction",
        "model-only response should be a response.compaction object"
    );
    assert_eq!(resp["status"], "completed", "a no-op compaction is completed");
    let output = resp["output"].as_array().expect("output should be an array");
    assert!(
        output.is_empty(),
        "a no-op compaction emits no compaction item, got: {output:?}"
    );
    assert_response_usage_contract(&resp["usage"]);
    assert_eq!(
        resp["usage"]["input_tokens"], 0,
        "an empty conversation reports zero input tokens"
    );
    assert_eq!(
        resp["usage"]["output_tokens"], 0,
        "no summary was produced, so no output tokens"
    );

    let callouts = callout_count(&backend);
    drop(proxy);
    assert_eq!(
        callouts, 0,
        "an empty conversation must not trigger a summarization callout"
    );
    assert_eq!(
        count_response_rows(db.url()).await,
        1,
        "the no-op compaction must be persisted so its id is a valid follow-up target"
    );

    // The persisted history is empty, matching the compacted conversation.
    let returned_id = resp["id"].as_str().expect("response id should be a string");
    let pool = sqlx::SqlitePool::connect(db.url())
        .await
        .expect("should connect to test database");
    let row = sqlx::query("SELECT messages FROM openai_responses WHERE id = ?")
        .bind(returned_id)
        .fetch_one(&pool)
        .await
        .expect("no-op compaction record should be persisted");
    pool.close().await;
    let stored_messages: serde_json::Value =
        serde_json::from_slice(&row.get::<Vec<u8>, _>("messages")).expect("messages should be valid JSON");
    assert!(
        stored_messages.as_array().is_some_and(Vec::is_empty),
        "the persisted history of an empty conversation is empty: {stored_messages}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_empty_input_variants_return_noop_compaction() {
    // Issue #1139: `input: null`, `input: ""`, and `input: []` are all
    // schema-valid ways to carry no conversation; each compacts as a no-op
    // with no summarization callout and one persisted row.
    for (name, body) in [
        ("compact_null_input_noop", r#"{"model":"gpt-4.1","input":null}"#),
        ("compact_empty_string_input_noop", r#"{"model":"gpt-4.1","input":""}"#),
        ("compact_empty_array_input_noop", r#"{"model":"gpt-4.1","input":[]}"#),
    ] {
        let (raw, callouts, rows) = run_inline_compact(name, body).await;
        assert_eq!(parse_status(&raw), 200, "{body} should succeed: {raw}");
        let resp: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("response should be valid JSON");
        assert_eq!(resp["object"], "response.compaction", "{body}: {raw}");
        assert_eq!(resp["status"], "completed", "{body} is a completed no-op: {raw}");
        assert!(
            resp["output"].as_array().is_some_and(Vec::is_empty),
            "{body} must return an empty output array: {raw}"
        );
        assert_response_usage_contract(&resp["usage"]);
        assert_eq!(callouts, 0, "{body} must not trigger a summarization callout");
        assert_eq!(rows, 1, "{body} must persist the no-op compaction");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_empty_input_with_referenced_history_still_compacts() {
    // Companion to the empty-input no-op test above: an explicit empty inline
    // `input` must not mask non-empty history referenced through
    // `previous_response_id`. The referenced conversation is collected and
    // summarized — never silently dropped as a no-op compaction.
    //
    // Phase 1: store a response with non-empty history via normal inference.
    let backend1 = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_empty_input_referenced_history");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");

    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Explain TCP vs UDP"}"#),
    );
    assert_eq!(parse_status(&raw1), 200, "first request should store response");
    drop(backend1);
    drop(proxy1);

    // Phase 2: compact referencing the stored history with an explicit empty
    // inline input.
    let backend2 =
        StatefulCapturingBackend::new(vec![(200, CHAT_COMPLETIONS_RESPONSE.to_owned()); 4]).start_with_shutdown();
    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend2.port());
    let proxy2 = start_proxy(&config2);

    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","input":[],"previous_response_id":"resp_compact"}"#,
        ),
    );
    assert_eq!(
        parse_status(&raw2),
        200,
        "empty inline input with referenced history should compact: {raw2}"
    );

    // The referenced history must trigger exactly one summarization callout,
    // and that callout must carry the referenced conversation.
    let requests = backend2.requests();
    let callouts: Vec<_> = requests.iter().filter(|r| r.method == "POST").collect();
    assert_eq!(
        callouts.len(),
        1,
        "referenced history must trigger exactly one summarization callout"
    );
    assert!(
        callouts[0].body.contains("Explain TCP vs UDP"),
        "the summarization callout must carry the referenced history: {}",
        callouts[0].body
    );

    // The returned compaction carries a summary item with usage threaded from
    // the callout, not the empty output and zero usage of a no-op.
    let resp: serde_json::Value = serde_json::from_str(&parse_body(&raw2)).expect("response should be valid JSON");
    assert_eq!(resp["object"], "response.compaction", "compaction object: {raw2}");
    let output = resp["output"].as_array().expect("output should be an array");
    assert_eq!(
        output.len(),
        1,
        "referenced history must produce one compaction item, not a no-op: {output:?}"
    );
    assert_compaction_item_contract(&output[0]);
    assert_response_usage_contract(&resp["usage"]);
    assert_eq!(
        resp["usage"]["input_tokens"], 50,
        "usage must be threaded from the callout, proving a summary was made"
    );
    drop(proxy2);

    // The compaction is persisted with its summary item.
    assert_eq!(
        count_response_rows(db.url()).await,
        2,
        "the stored source response plus the new compaction row"
    );
    let returned_id = resp["id"].as_str().expect("response id should be a string");
    let pool = sqlx::SqlitePool::connect(db.url())
        .await
        .expect("should connect to test database");
    let row = sqlx::query("SELECT messages FROM openai_responses WHERE id = ?")
        .bind(returned_id)
        .fetch_one(&pool)
        .await
        .expect("compaction record should be persisted");
    pool.close().await;
    let stored_messages: serde_json::Value =
        serde_json::from_slice(&row.get::<Vec<u8>, _>("messages")).expect("messages should be valid JSON");
    let items = stored_messages.as_array().expect("messages should be an array");
    assert_eq!(
        items.len(),
        1,
        "persisted messages should hold the single compaction item"
    );
    assert_compaction_item_contract(&items[0]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_accepts_function_call_output_content_list() {
    // Regression for the #1403 follow-up fix: a `function_call_output` whose
    // `output` is a content-list (`string | content-list` in the Responses API)
    // must be accepted, not 400-rejected, and its text must reach the callout
    // rather than being dropped.
    let backend =
        StatefulCapturingBackend::new(vec![(200, CHAT_COMPLETIONS_RESPONSE.to_owned()); 4]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_function_output_content_list");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");
    let config = load_compact_config(&yaml, db.url(), proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses/compact",
            r#"{"model":"gpt-4.1","input":[{"type":"function_call","call_id":"c1","name":"get_weather","arguments":"{}"},{"type":"function_call_output","call_id":"c1","output":[{"type":"input_text","text":"pass"},{"type":"input_text","text":"word"}]}]}"#,
        ),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "a content-list function_call_output must be accepted: {raw}"
    );

    let requests = backend.requests();
    let callouts: Vec<_> = requests.iter().filter(|r| r.method == "POST").collect();
    assert_eq!(callouts.len(), 1, "a valid compact must make exactly one callout");
    // Parts are joined with no separator, matching the translation layer, so the
    // summarizer sees "password" (the fact the backend would see), not "pass word".
    assert!(
        callouts[0].body.contains("password"),
        "the callout must carry the joined content-list output text: {}",
        callouts[0].body
    );
    drop(proxy);

    assert_eq!(
        count_response_rows(db.url()).await,
        1,
        "a valid compact must persist exactly one compaction row"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_unrepresentable_additional_tools_item() {
    // The item remains schema-valid input, but the text renderer has no lossless
    // representation for it, so compaction must fail before replacement.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_additional_tools",
        r#"{"model":"gpt-4.1","input":[{"type":"additional_tools","role":"developer","tools":[]},{"role":"user","content":"Hello"}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "additional_tools");
    assert_eq!(callouts, 0, "unrepresentable tool metadata must not trigger a callout");
    assert_eq!(rows, 0, "unrepresentable tool metadata must not be persisted");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_unrepresentable_item_reference() {
    // ItemReferenceParam.type may be null, so syntax parsing accepts this shape.
    // Compaction still rejects it because the renderer omits the reference id.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_null_type_item_reference",
        r#"{"model":"gpt-4.1","input":[{"type":null,"id":"resp_123"},{"role":"user","content":"Hello"}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "item_reference");
    assert_eq!(callouts, 0, "an item reference must not trigger a lossy callout");
    assert_eq!(rows, 0, "an item reference must not be persisted after rejection");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_null_type_without_id() {
    // Issue #1403 follow-up: the null-`type` tolerance applies only to the
    // item_reference shape, which requires a string `id`. A null `type` with no `id`
    // is malformed and must 400 through the full graph before the summarizer is
    // called or a compaction is stored, not be formatted as an empty message.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_null_type_no_id",
        r#"{"model":"gpt-4.1","input":[{"type":null}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].type must be a string");
    assert_eq!(callouts, 0, "a null-typed item with no id must not trigger a callout");
    assert_eq!(rows, 0, "a null-typed item with no id must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_null_message_content() {
    // Issue #1403 follow-up: a message `content` is a required string or content
    // list, so an explicit null must 400 through the full graph before the
    // summarizer is called or a compaction is stored.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_null_content",
        r#"{"model":"gpt-4.1","input":[{"role":"user","content":null}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].content must be a string or an array");
    assert_eq!(
        callouts, 0,
        "null message content must not trigger a summarization callout"
    );
    assert_eq!(rows, 0, "null message content must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_untyped_item_with_wrong_typed_content() {
    // Issue #1403 follow-up: `append_item`'s catch-all reads `content` even from an
    // untyped, role-less item, so a wrong-typed `content` would otherwise be
    // silently dropped to empty text and summarized/stored with HTTP 200.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_untyped_content",
        r#"{"model":"gpt-4.1","input":[{"content":123}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].content must be a string or an array");
    assert_eq!(
        callouts, 0,
        "a malformed untyped item must not trigger a summarization callout"
    );
    assert_eq!(rows, 0, "a malformed untyped item must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_null_input_text_part() {
    // Issue #1403 follow-up: an `input_text` part requires a string `text`, so a
    // null value must 400 through the full graph rather than be summarized as empty.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_null_text_part",
        r#"{"model":"gpt-4.1","input":[{"role":"user","content":[{"type":"input_text","text":null}]}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].content[0].text must be a string");
    assert_eq!(callouts, 0, "a null text part must not trigger a summarization callout");
    assert_eq!(rows, 0, "a null text part must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_null_function_call_name() {
    // Issue #1403 follow-up: a function call `name` is a required string, so a null
    // value must 400 rather than be summarized as `function_call: unknown(...)`.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_null_call_name",
        r#"{"model":"gpt-4.1","input":[{"type":"function_call","call_id":"c1","name":null,"arguments":"{}"}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].name must be a string");
    assert_eq!(
        callouts, 0,
        "a null function name must not trigger a summarization callout"
    );
    assert_eq!(rows, 0, "a null function name must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_null_message_role() {
    // Issue #1403 follow-up: a message `role` is a required string, so a null value
    // must 400 through the full graph rather than reach the summarizer as `unknown`.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_null_role",
        r#"{"model":"gpt-4.1","input":[{"role":null,"content":"hello"}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].role must be a string");
    assert_eq!(callouts, 0, "a null role must not trigger a summarization callout");
    assert_eq!(rows, 0, "a null role must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_null_compaction_encrypted_content() {
    // Issue #1403 follow-up: a compaction item's `encrypted_content` is a required
    // string, so a null value must 400 rather than store an empty compaction.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_null_encrypted_content",
        r#"{"model":"gpt-4.1","input":[{"type":"compaction","encrypted_content":null}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].encrypted_content must be a string");
    assert_eq!(
        callouts, 0,
        "a null encrypted_content must not trigger a summarization callout"
    );
    assert_eq!(rows, 0, "a null encrypted_content must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_unrenderable_compaction_content() {
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_unrenderable_encrypted_content",
        r#"{"model":"gpt-4.1","input":[{"type":"compaction","encrypted_content":"provider-opaque-state"}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "item type `compaction` cannot be represented");
    assert_eq!(
        callouts, 0,
        "unrenderable compaction content must not trigger a summarization callout"
    );
    assert_eq!(
        rows, 0,
        "unrenderable compaction content must not persist a replacement"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_null_item_type() {
    // Issue #1403 follow-up: an explicit null item `type` must 400 rather than be
    // read as "omitted" and silently reinterpreted as a message through the graph.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_null_item_type",
        r#"{"model":"gpt-4.1","input":[{"type":null,"content":"hi"}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].type must be a string");
    assert_eq!(callouts, 0, "a null item type must not trigger a summarization callout");
    assert_eq!(rows, 0, "a null item type must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_null_content_part_type() {
    // Issue #1403 follow-up: a content part's null `type` must 400 rather than
    // escape the text-part check and send an empty conversation to the summarizer.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_null_part_type",
        r#"{"model":"gpt-4.1","input":[{"role":"user","content":[{"type":null,"text":null}]}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].content[0].type must be a string");
    assert_eq!(
        callouts, 0,
        "a null content part type must not trigger a summarization callout"
    );
    assert_eq!(rows, 0, "a null content part type must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_content_part_without_type() {
    // Issue #1403 follow-up: the content-part union requires a `type` discriminator,
    // so a part with no type and null text must 400 rather than omit the part and
    // summarize an empty conversation.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_part_no_type",
        r#"{"model":"gpt-4.1","input":[{"role":"user","content":[{"text":null}]}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].content[0].type must be a string");
    assert_eq!(
        callouts, 0,
        "a type-less content part must not trigger a summarization callout"
    );
    assert_eq!(rows, 0, "a type-less content part must not persist a compaction");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_explicit_endpoint_rejects_text_kind_part_with_null_text() {
    // Issue #1403 follow-up: the `text` kind requires a string `text` (the
    // translator collapses it), so a null value must 400 rather than be dropped.
    let (raw, callouts, rows) = run_inline_compact(
        "compact_reject_text_kind_null",
        r#"{"model":"gpt-4.1","input":[{"role":"user","content":[{"type":"text","text":null}]}]}"#,
    )
    .await;
    assert_rejected_400(&raw, "input[0].content[0].text must be a string");
    assert_eq!(
        callouts, 0,
        "a null text-kind part must not trigger a summarization callout"
    );
    assert_eq!(rows, 0, "a null text-kind part must not persist a compaction");
}

/// A stored response whose output includes typed tool items alongside a long
/// message, so the conversation exceeds the compaction threshold and triggers
/// reactive compaction over the tool history.
fn typed_tool_response_json() -> String {
    let padding = "TCP is a connection-oriented protocol that provides reliable ordered delivery. \
        UDP is connectionless and sends data without establishing a connection first. \
        TCP guarantees delivery through acknowledgments and retransmissions while UDP does not. \
        TCP is used for applications requiring reliability like web browsing and email. \
        UDP is used for real-time applications like video streaming and gaming. "
        .repeat(20);
    format!(
        concat!(
            r#"{{"id":"resp_tools","created_at":1000,"model":"gpt-4.1","object":"response","status":"completed","input":"Run a command","output":["#,
            r#"{{"type":"shell_call","call_id":"call_sh","action":{{"commands":["ls"]}},"environment":{{"type":"local"}},"id":"sh_1","status":"completed"}},"#,
            r#"{{"type":"shell_call_output","call_id":"call_sh","id":"sho_1","status":"completed","max_output_length":1024,"output":[{{"stdout":"file.txt","stderr":"","outcome":{{"type":"exit","exit_code":0}}}}]}},"#,
            r#"{{"type":"tool_search_call","call_id":"call_ts","arguments":{{"query":"weather"}},"execution":"client","id":"tsc_1","status":"completed"}},"#,
            r#"{{"type":"tool_search_output","call_id":"call_ts","execution":"client","id":"tso_1","status":"completed","tools":[{{"name":"get_weather","description":"Get weather"}}]}},"#,
            r#"{{"type":"message","content":[{{"type":"output_text","text":"{padding}"}}]}}]}}"#,
        ),
        padding = padding
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compact_reactive_compaction_over_typed_tool_history() {
    let response_json = typed_tool_response_json();
    let backend1 = Backend::fixed(&response_json)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("compact_typed_tools");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/compact.yaml"))
        .expect("example config should exist");

    let config1 = load_compact_config(&yaml, db.url(), proxy_port, backend1.port());
    let proxy1 = start_proxy(&config1);
    let raw1 = http_send(
        proxy1.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"Run a command","store":true}"#,
        ),
    );
    assert_eq!(
        parse_status(&raw1),
        200,
        "first request should store response with typed tool items"
    );
    drop(backend1);
    drop(proxy1);

    let (backend_port, captured_inference_body) =
        start_sequenced_backend(CHAT_COMPLETIONS_RESPONSE, INFERENCE_RESPONSE);

    let config2 = load_compact_config(&yaml, db.url(), proxy_port, backend_port);
    let proxy2 = start_proxy(&config2);

    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"Continue","previous_response_id":"resp_tools","context_management":[{"type":"compaction","compact_threshold":1000}]}"#,
        ),
    );
    assert_eq!(
        parse_status(&raw2),
        200,
        "reactive compaction over typed tool history must succeed: {raw2}"
    );

    let inference_body = captured_inference_body
        .lock()
        .unwrap()
        .clone()
        .expect("inference request body should have been captured");
    let inference_json: serde_json::Value =
        serde_json::from_str(&inference_body).expect("inference body should be valid JSON");
    let input = inference_json["input"]
        .as_array()
        .expect("inference input should be an array");
    assert!(
        input.len() >= 2,
        "compacted input should have at least summary + current input: {inference_json}"
    );

    // The stored typed tool history must actually be replaced by the summary:
    // the summary reaches the backend exactly once, and no raw typed tool item
    // survives (on this native Responses chain they would otherwise pass
    // through and the lenient assertions above would still hold). The proxy
    // renders a local compaction item as an assistant message carrying the
    // summary prefix, so accept either representation.
    let summary_count = input
        .iter()
        .filter(|item| {
            item["type"] == "compaction"
                || item["content"]
                    .as_str()
                    .is_some_and(|content| content.contains("[Previous conversation summary]"))
        })
        .count();
    assert_eq!(
        summary_count, 1,
        "the forwarded input must carry exactly one compaction summary: {inference_json}"
    );
    for item_type in [
        "shell_call",
        "shell_call_output",
        "tool_search_call",
        "tool_search_output",
    ] {
        assert!(
            !input.iter().any(|item| item["type"] == item_type),
            "reactive compaction must drop the stored {item_type} from the forwarded input: {inference_json}"
        );
    }
    drop(proxy2);
}
