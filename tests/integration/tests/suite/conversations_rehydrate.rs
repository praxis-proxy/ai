// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Integration tests for conversation-based rehydration in the
//! Responses API pipeline.
//!
//! Verifies that `POST /v1/responses` with a `conversation` field
//! loads stored conversation items, prepends them to the input,
//! and strips the `conversation` field before forwarding to the
//! backend.

use praxis_core::config::Config;
use praxis_test_utils::{
    Backend, StatefulCapturingBackend, free_port, http_send, json_post, parse_body, parse_status, start_echo_backend,
    start_proxy,
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rehydrates_from_conversation_string_id() {
    let (proxy, _backend, _db) = start_test_env();

    let conv_id = create_conversation(
        &proxy,
        r#"{"metadata":{},"items":[
            {"id":"item_1","type":"message","role":"user","content":"first turn"},
            {"id":"item_2","type":"message","role":"assistant","content":"first reply"}
        ]}"#,
    );

    let body = serde_json::json!({
        "model": "gpt-4.1",
        "input": "second turn",
        "conversation": conv_id,
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&body).unwrap()),
    );
    assert_eq!(parse_status(&raw), 200, "responses request should succeed");

    let echoed: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert!(
        echoed.get("conversation").is_none(),
        "conversation field should be stripped from forwarded body"
    );
    assert_eq!(echoed["model"], "gpt-4.1", "model should be preserved");

    let input = echoed["input"].as_array().expect("input should be an array");
    assert!(
        input.len() >= 3,
        "input should contain stored history + new message, got {input:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rehydrates_from_conversation_object_form() {
    let (proxy, _backend, _db) = start_test_env();

    let conv_id = create_conversation(
        &proxy,
        r#"{"metadata":{},"items":[
            {"id":"item_1","type":"message","role":"user","content":"hello"}
        ]}"#,
    );

    let body = serde_json::json!({
        "model": "gpt-4.1",
        "input": "follow-up",
        "conversation": {"id": conv_id},
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&body).unwrap()),
    );
    assert_eq!(parse_status(&raw), 200, "responses request should succeed");

    let echoed: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert!(echoed.get("conversation").is_none(), "conversation should be stripped");

    let input = echoed["input"].as_array().expect("input should be an array");
    assert!(
        input.len() >= 2,
        "input should contain stored item + new message, got {input:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rehydrates_across_case_variant_conversations_tables_in_private_memory() {
    let echo = start_echo_backend();
    // The first match is the Conversations filter; Responses keeps lowercase.
    let yaml = pipeline_yaml(free_port(), echo.port(), "sqlite::memory:").replacen(
        "conversations_table: test_conversations",
        "conversations_table: TEST_CONVERSATIONS",
        1,
    );
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());

    let conv_id = create_conversation(
        &proxy,
        r#"{"metadata":{},"items":[
            {"id":"item_1","type":"message","role":"user","content":"stored turn"}
        ]}"#,
    );
    let body = serde_json::json!({
        "model": "gpt-4.1",
        "input": "next turn",
        "conversation": conv_id,
    });
    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &body.to_string()));
    assert_eq!(parse_status(&raw), 200, "Responses should find the conversation: {raw}");

    let forwarded: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    let input = forwarded["input"].as_array().expect("input should be an array");
    assert_eq!(input.len(), 2, "stored item and new message should be forwarded");
    assert!(input[0].to_string().contains("stored turn"), "got {input:?}");
    assert!(input[1].to_string().contains("next turn"), "got {input:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rejects_conflicting_history_selectors() {
    let (proxy, _backend, _db) = start_test_env();

    let conv_id = create_conversation(
        &proxy,
        r#"{"metadata":{},"items":[
            {"id":"item_1","type":"message","role":"user","content":"conv turn"}
        ]}"#,
    );

    let body = serde_json::json!({
        "model": "gpt-4.1",
        "input": "test",
        "previous_response_id": "resp_nonexistent",
        "conversation": conv_id,
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&body).unwrap()),
    );

    assert_eq!(
        parse_status(&raw),
        400,
        "conflicting history selectors should be rejected"
    );
    let error: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(
        error["error"]["message"],
        "Mutually exclusive parameters. Ensure you are only providing one of: 'previous_response_id' or 'conversation'."
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nonexistent_conversation_returns_error() {
    let (proxy, _backend, _db) = start_test_env();

    let body = serde_json::json!({
        "model": "gpt-4.1",
        "input": "hello",
        "conversation": "conv_does_not_exist",
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&body).unwrap()),
    );

    let status = parse_status(&raw);
    assert!(
        status == 400 || status == 404,
        "nonexistent conversation should return error (got {status})"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_without_conversation_passes_through() {
    let (proxy, _backend, _db) = start_test_env();

    let body = r#"{"model":"gpt-4.1","input":"no conversation"}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/responses", body));
    assert_eq!(
        parse_status(&raw),
        200,
        "request without conversation should pass through"
    );

    let echoed: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(echoed["input"], "no conversation", "input should be unchanged");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preserves_provider_compaction_during_native_rehydration() {
    let provider_response = serde_json::json!({
        "id": "resp_provider_compaction",
        "object": "response",
        "created_at": 1,
        "model": "gpt-4.1",
        "status": "completed",
        "output": [{
            "type": "compaction",
            "id": "cmp_provider",
            "encrypted_content": "provider-opaque-state",
            "provider_field": {"opaque": true}
        }]
    })
    .to_string();
    let backend = StatefulCapturingBackend::new(vec![(200, provider_response.clone()), (200, provider_response)])
        .start_with_shutdown();
    let db = TempDb::new();
    let proxy_port = free_port();
    let config = Config::from_yaml(&pipeline_yaml(proxy_port, backend.port(), &db.url())).unwrap();
    let proxy = start_proxy(&config);

    let first = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"first turn"}"#),
    );
    assert_eq!(parse_status(&first), 200, "initial response should persist");

    let second = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"continue","previous_response_id":"resp_provider_compaction"}"#,
        ),
    );
    assert_eq!(parse_status(&second), 200, "rehydrated response should succeed");

    let requests = backend.requests();
    let response_requests: Vec<_> = requests
        .iter()
        .filter(|request| request.uri == "/v1/responses")
        .collect();
    assert!(
        response_requests.len() >= 2,
        "backend should receive both response requests, got {} captured requests",
        requests.len()
    );
    let forwarded: serde_json::Value = serde_json::from_str(&response_requests[1].body).unwrap();
    let input = forwarded["input"]
        .as_array()
        .expect("forwarded input should be an array");
    assert!(
        input.iter().any(|item| {
            item == &serde_json::json!({
                "type": "compaction",
                "id": "cmp_provider",
                "encrypted_content": "provider-opaque-state",
                "provider_field": {"opaque": true}
            })
        }),
        "native OpenAI Responses backends must receive provider compaction state unchanged; forwarded={forwarded}"
    );
    assert_eq!(
        input.last().and_then(|item| item.get("content")),
        Some(&serde_json::json!("continue"))
    );
    assert!(
        forwarded.get("previous_response_id").is_none(),
        "local rehydration should still consume previous_response_id"
    );
}

/// Script a provider compaction followed by a forced tool call, then prove the
/// conversation continuation rehydrates the compaction item through Praxis.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn conversation_compaction_continuation_reaches_scripted_provider_tool_call() {
    let compaction_response = serde_json::json!({
        "id": "resp_conversation_compaction",
        "object": "response",
        "created_at": 1,
        "model": "gpt-4.1",
        "status": "completed",
        "output": [{
            "type": "compaction",
            "id": "cmp_conversation",
            "encrypted_content": "provider-opaque-state"
        }]
    })
    .to_string();
    let tool_call_response = serde_json::json!({
        "id": "resp_after_compaction",
        "object": "response",
        "created_at": 2,
        "model": "gpt-4.1",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_after_compaction",
            "call_id": "call_after_compaction",
            "name": "read_next_step",
            "arguments": "{}",
            "status": "completed"
        }]
    })
    .to_string();
    let backend = StatefulCapturingBackend::new(vec![(200, compaction_response), (200, tool_call_response)])
        .start_with_shutdown();
    let db = TempDb::new();
    let proxy_port = free_port();
    let config = Config::from_yaml(&pipeline_yaml(proxy_port, backend.port(), &db.url())).unwrap();
    let proxy = start_proxy(&config);
    let conversation_id = create_conversation(&proxy, r#"{"metadata":{},"items":[]}"#);

    let first = serde_json::json!({
        "model": "gpt-4.1",
        "input": "first turn",
        "conversation": conversation_id
    });
    let first = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&first).unwrap()),
    );
    assert_eq!(parse_status(&first), 200, "initial compaction response should succeed");

    // Conversation append-back can finish just after the response is returned.
    let mut compaction_was_appended = false;
    for _ in 0..40 {
        std::thread::sleep(std::time::Duration::from_millis(50));
        let raw = http_send(
            proxy.addr(),
            &format!(
                "GET /v1/conversations/{conversation_id}/items?order=asc HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            ),
        );
        if parse_status(&raw) == 200 {
            let items: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            compaction_was_appended = items["data"].as_array().is_some_and(|items| {
                items.iter().any(|item| {
                    item["id"] == "cmp_conversation"
                        && item["type"] == "compaction"
                        && item["encrypted_content"] == "provider-opaque-state"
                })
            });
            if compaction_was_appended {
                break;
            }
        }
    }
    assert!(
        compaction_was_appended,
        "the provider compaction item should be appended to the conversation"
    );

    let continuation = serde_json::json!({
        "model": "gpt-4.1",
        "input": "continue after compaction",
        "conversation": conversation_id,
        "tools": [{
            "type": "function",
            "name": "read_next_step",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&continuation).unwrap()),
    );
    assert_eq!(parse_status(&raw), 200, "post-compaction request should succeed");

    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        response["output"][0]["type"], "function_call",
        "the scripted provider's post-compaction tool call should reach the client"
    );
    assert_eq!(response["output"][0]["call_id"], "call_after_compaction");

    let requests = backend.requests();
    let response_requests: Vec<_> = requests
        .iter()
        .filter(|request| request.uri == "/v1/responses")
        .collect();
    assert_eq!(
        response_requests.len(),
        2,
        "the scripted provider should receive the initial and continuation requests"
    );
    let forwarded: serde_json::Value = serde_json::from_str(&response_requests[1].body).unwrap();
    let input = forwarded["input"]
        .as_array()
        .expect("rehydrated input should be an array");
    assert!(
        input.iter().any(|item| {
            item["id"] == "cmp_conversation"
                && item["type"] == "compaction"
                && item["encrypted_content"] == "provider-opaque-state"
        }),
        "Praxis should rehydrate the stored compaction item before forwarding: {forwarded}"
    );
    assert_eq!(
        input.last().and_then(|item| item.get("content")),
        Some(&serde_json::json!("continue after compaction"))
    );
    assert!(forwarded.get("conversation").is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn append_back_persists_items_after_response() {
    let response_body = serde_json::json!({
        "id": "resp_test123",
        "object": "response",
        "status": "completed",
        "output": [
            {
                "id": "msg_out1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "backend reply", "annotations": [], "logprobs": []}]
            }
        ]
    });
    let backend = Backend::fixed(&serde_json::to_string(&response_body).unwrap())
        .header("content-type", "application/json")
        .start_with_shutdown();

    let db = TempDb::new();
    let proxy_port = free_port();
    let yaml = pipeline_yaml(proxy_port, backend.port(), &db.url());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let conv_id = create_conversation(
        &proxy,
        r#"{"metadata":{},"items":[
            {"id":"item_seed","type":"message","role":"user","content":"seed turn"}
        ]}"#,
    );

    let body = serde_json::json!({
        "model": "gpt-4.1",
        "input": [{
            "type": "function_call_output",
            "call_id": "call_image",
            "output": [{
                "type": "input_image",
                "image_url": "https://example.com/image.png",
                "prompt_cache_breakpoint": null
            }]
        }],
        "conversation": conv_id,
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&body).unwrap()),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "responses request should succeed for append-back"
    );

    let mut stored_items = serde_json::Value::Null;
    for _ in 0..40 {
        std::thread::sleep(std::time::Duration::from_millis(50));
        let raw = http_send(
            proxy.addr(),
            &format!(
                "GET /v1/conversations/{conv_id}/items?order=asc HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            ),
        );
        if parse_status(&raw) == 200 {
            let items: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            if let Some(arr) = items["data"].as_array()
                && arr.len() >= 3
            {
                stored_items = items;
                break;
            }
        }
    }

    let items = stored_items["data"]
        .as_array()
        .expect("append-back items should be stored");
    assert_eq!(
        items.len(),
        3,
        "seed, Responses input, and model output should be stored"
    );
    let image_output = items
        .iter()
        .find(|item| item["type"] == "function_call_output")
        .expect("the Responses input item should be stored");
    assert_eq!(image_output["output"][0]["detail"], "auto");
    assert!(image_output["output"][0].get("prompt_cache_breakpoint").is_none());
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

struct TempDb {
    path: std::path::PathBuf,
}

impl TempDb {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("praxis_test_{}.db", std::process::id()));
        let unique = path.with_extension(format!("{}.db", free_port()));
        Self { path: unique }
    }

    fn url(&self) -> String {
        format!("sqlite://{}?mode=rwc", self.path.display())
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        drop(std::fs::remove_file(&self.path));
        drop(std::fs::remove_file(self.path.with_extension("db-shm")));
        drop(std::fs::remove_file(self.path.with_extension("db-wal")));
    }
}

fn start_test_env() -> (
    praxis_test_utils::ProxyGuard,
    praxis_test_utils::net::backend::BackendGuard,
    TempDb,
) {
    let echo = start_echo_backend();
    let db = TempDb::new();
    let proxy_port = free_port();
    let yaml = pipeline_yaml(proxy_port, echo.port(), &db.url());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);
    (proxy, echo, db)
}

fn pipeline_yaml(proxy_port: u16, backend_port: u16, db_url: &str) -> String {
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: state_owner
        mode: single_tenant
        tenant_id: default

      - filter: ai_operation

      - filter: openai_conversations
        backend: sqlite
        database_url: "{db_url}"
        conversations_table: test_conversations
        items_table: test_conversation_items

      - filter: openai_responses_request
        initialize_state: false
      - filter: openai_responses_request
        on_invalid: reject
        headers:
          format: ~
          model: ~
          stream: ~
          mode: ~

      - filter: openai_responses_store
        backend: sqlite
        database_url: "{db_url}"
        responses_table: test_responses
        conversations_table: test_conversations

      - filter: openai_responses_rehydrate

      - filter: router
        routes:
          - path_prefix: "/"
            cluster: "backend"

      - filter: load_balancer
        clusters:
          - name: "backend"
            http:
              application_protocol: "openai_responses"
              application_provider: "openai"
            endpoints:
              - "127.0.0.1:{backend_port}"

      - filter: openai_responses_proxy
insecure_options:
  allow_private_endpoints: true
"#
    )
}

fn create_conversation(proxy: &praxis_test_utils::ProxyGuard, body: &str) -> String {
    let raw = http_send(proxy.addr(), &json_post("/v1/conversations", body));
    assert_eq!(parse_status(&raw), 200, "create conversation should succeed");
    let json: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    json["id"].as_str().unwrap().to_owned()
}
