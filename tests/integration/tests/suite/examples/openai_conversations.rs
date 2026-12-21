// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the `openai_conversations` example config.

use std::collections::HashMap;

use praxis_test_utils::{
    example_config_path, free_port, http_send, json_post, parse_body, parse_status, patch_yaml, start_proxy,
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn create_and_get_conversation() {
    let proxy = start_test_proxy();

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/conversations", r#"{"metadata":{"env":"test"}}"#),
    );
    assert_eq!(parse_status(&raw), 200, "create should return 200");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["object"], "conversation");
    let conv_id = body["id"].as_str().unwrap();
    assert!(conv_id.starts_with("conv_"), "ID should have conv_ prefix");

    let raw = http_send(
        proxy.addr(),
        &format!("GET /v1/conversations/{conv_id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(parse_status(&raw), 200, "GET should return 200");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["id"], conv_id);
    assert_eq!(body["metadata"]["env"], "test");
}

#[test]
fn get_nonexistent_conversation_returns_404() {
    let proxy = start_test_proxy();

    let raw = http_send(
        proxy.addr(),
        "GET /v1/conversations/conv_nonexistent HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(parse_status(&raw), 404);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn update_conversation_metadata() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(&proxy, r#"{"metadata":{"v":"1"}}"#);

    let raw = http_send(
        proxy.addr(),
        &json_post(&format!("/v1/conversations/{conv_id}"), r#"{"metadata":{"v":"2"}}"#),
    );
    assert_eq!(parse_status(&raw), 200, "update should return 200");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["metadata"]["v"], "2");

    let raw = http_send(
        proxy.addr(),
        &format!("GET /v1/conversations/{conv_id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(parse_status(&raw), 200, "GET after update should return 200");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["metadata"]["v"], "2");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn metadata_character_boundaries_round_trip() {
    let proxy = start_test_proxy();

    for (key_character, value_character, key_length, value_length) in [
        ("k", "v", 64, 512),
        ("é", "界", 64, 512),
        ("🦀", "😀", 64, 512),
        ("é", "界", 33, 171),
    ] {
        let metadata = serde_json::json!({key_character.repeat(key_length): value_character.repeat(value_length)});
        let request = serde_json::json!({"metadata": metadata}).to_string();
        let raw = http_send(proxy.addr(), &json_post("/v1/conversations", &request));
        assert_eq!(parse_status(&raw), 200, "create at character limits: {raw}");
        let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        assert_eq!(body["metadata"], metadata);
        let conv_id = body["id"].as_str().unwrap();

        let updated_metadata =
            serde_json::json!({value_character.repeat(key_length): key_character.repeat(value_length)});
        let request = serde_json::json!({"metadata": updated_metadata}).to_string();
        let raw = http_send(
            proxy.addr(),
            &json_post(&format!("/v1/conversations/{conv_id}"), &request),
        );
        assert_eq!(parse_status(&raw), 200, "update at character limits: {raw}");
        let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        assert_eq!(body["metadata"], updated_metadata);

        let raw = http_send(
            proxy.addr(),
            &format!("GET /v1/conversations/{conv_id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
        );
        assert_eq!(parse_status(&raw), 200);
        let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        assert_eq!(body["metadata"], updated_metadata);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn metadata_over_character_limits_is_rejected() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(&proxy, r#"{"metadata":{"topic":"unchanged"}}"#);

    for character in ["a", "é", "界", "🦀"] {
        for metadata in [
            serde_json::json!({character.repeat(65): "value"}),
            serde_json::json!({"key": character.repeat(513)}),
        ] {
            let request = serde_json::json!({"metadata": metadata}).to_string();
            for path in ["/v1/conversations".to_owned(), format!("/v1/conversations/{conv_id}")] {
                let raw = http_send(proxy.addr(), &json_post(&path, &request));
                assert_eq!(parse_status(&raw), 400, "over-limit metadata at {path}: {raw}");
                let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
                assert!(body["error"]["message"].as_str().unwrap().contains("characters"));
            }

            let raw = http_send(
                proxy.addr(),
                &format!("GET /v1/conversations/{conv_id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
            );
            assert_eq!(parse_status(&raw), 200);
            let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            assert_eq!(body["metadata"], serde_json::json!({"topic": "unchanged"}));
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn update_conversation_without_metadata_returns_400() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(&proxy, r#"{"metadata":{"v":"1"}}"#);

    let raw = http_send(
        proxy.addr(),
        &json_post(&format!("/v1/conversations/{conv_id}"), r#"{}"#),
    );
    assert_eq!(
        parse_status(&raw),
        400,
        "update without metadata should return 400 per OpenAI contract"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn delete_conversation() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(&proxy, r#"{"metadata":{}}"#);

    let raw = http_send(
        proxy.addr(),
        &format!("DELETE /v1/conversations/{conv_id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(parse_status(&raw), 200, "delete should return 200");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert!(body["deleted"].as_bool().unwrap());

    let raw = http_send(
        proxy.addr(),
        &format!("GET /v1/conversations/{conv_id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(parse_status(&raw), 404, "deleted conversation should 404");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deleted_conversation_hides_preserved_item_rows() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(
        &proxy,
        r#"{"metadata":{},"items":[{"id":"item_keep","type":"message","role":"user","content":"keep me"}]}"#,
    );

    let raw = http_send(
        proxy.addr(),
        &format!("DELETE /v1/conversations/{conv_id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(parse_status(&raw), 200, "delete should return 200");

    let raw = http_send(
        proxy.addr(),
        &format!(
            "GET /v1/conversations/{conv_id}/items/item_keep HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(
        parse_status(&raw),
        404,
        "items retained by the store must not remain addressable after their conversation is deleted"
    );
}

#[test]
fn delete_nonexistent_conversation_returns_404() {
    let proxy = start_test_proxy();

    let raw = http_send(
        proxy.addr(),
        "DELETE /v1/conversations/conv_nonexistent HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(parse_status(&raw), 404);
}

#[test]
fn create_conversation_with_invalid_metadata_returns_error() {
    let proxy = start_test_proxy();

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/conversations", r#"{"metadata":"not-an-object"}"#),
    );
    assert_eq!(parse_status(&raw), 400, "invalid metadata should return 400");
}

#[test]
fn create_conversation_with_invalid_json_returns_error() {
    let proxy = start_test_proxy();

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/conversations", r#"{"metadata":{"env":"test"}"#),
    );
    assert_eq!(parse_status(&raw), 400, "invalid JSON should return 400");
}

#[test]
fn create_conversation_with_non_object_json_returns_error() {
    let proxy = start_test_proxy();

    let raw = http_send(proxy.addr(), &json_post("/v1/conversations", r#"[]"#));
    assert_eq!(parse_status(&raw), 400, "non-object JSON should return 400");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn conversation_items_are_handled_locally() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(
        &proxy,
        r#"{"metadata":{},"items":[{"id":"item_initial","type":"message","role":"user","content":"hello"}]}"#,
    );

    let raw = http_send(
        proxy.addr(),
        &format!(
            "GET /v1/conversations/{conv_id}/items?order=asc HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(parse_status(&raw), 200, "list items should return 200");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["data"].as_array().unwrap().len(), 1);
    assert_eq!(body["data"][0]["id"], "item_initial");
    assert_eq!(body["data"][0]["status"], "completed");
    assert_eq!(body["data"][0]["content"][0]["type"], "input_text");
    assert_eq!(body["data"][0]["content"][0]["text"], "hello");

    let raw = http_send(
        proxy.addr(),
        &format!(
            "GET /v1/conversations/{conv_id}/items/item_initial HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(parse_status(&raw), 200, "get item should return 200");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["id"], "item_initial");
    assert_eq!(body["status"], "completed");
    assert_eq!(body["content"][0]["type"], "input_text");
    assert_eq!(body["content"][0]["text"], "hello");

    let raw = http_send(
        proxy.addr(),
        &json_post(
            &format!("/v1/conversations/{conv_id}/items"),
            r#"{"items":[{"id":"item_second","type":"message","role":"assistant","content":"hi"}]}"#,
        ),
    );
    assert_eq!(parse_status(&raw), 200, "create item should return 200");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["data"].as_array().unwrap().len(), 1);
    assert_eq!(body["data"][0]["id"], "item_second");
    assert_eq!(body["data"][0]["status"], "completed");
    assert_eq!(body["data"][0]["content"][0]["type"], "output_text");
    assert_eq!(body["data"][0]["content"][0]["text"], "hi");
    assert_eq!(body["data"][0]["content"][0]["annotations"], serde_json::json!([]));

    let raw = http_send(
        proxy.addr(),
        &format!(
            "DELETE /v1/conversations/{conv_id}/items/item_second HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(parse_status(&raw), 200, "delete item should return 200");

    let raw = http_send(
        proxy.addr(),
        &format!(
            "GET /v1/conversations/{conv_id}/items/item_second HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(parse_status(&raw), 404, "deleted item should return 404");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_search_items_without_call_ids_round_trip_on_create_and_append() {
    let proxy = start_test_proxy();
    let payload = serde_json::json!({"items": [
        {"type": "tool_search_call", "execution": "server", "arguments": {}},
        {"type": "tool_search_output", "execution": "server", "tools": []},
    ]})
    .to_string();

    for initial_items in [true, false] {
        let conv_id = if initial_items {
            create_conversation(&proxy, &payload)
        } else {
            let conv_id = create_conversation(&proxy, "{}");
            let raw = http_send(
                proxy.addr(),
                &json_post(&format!("/v1/conversations/{conv_id}/items"), &payload),
            );
            assert_eq!(
                parse_status(&raw),
                200,
                "appending tool-search items should succeed: {raw}"
            );
            let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            for item in body["data"].as_array().unwrap() {
                assert_eq!(
                    item.get("call_id"),
                    Some(&serde_json::Value::Null),
                    "the append response must include an explicit null call_id"
                );
            }
            conv_id
        };

        let raw = http_send(
            proxy.addr(),
            &format!(
                "GET /v1/conversations/{conv_id}/items?order=asc HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            ),
        );
        assert_eq!(
            parse_status(&raw),
            200,
            "listing stored tool-search items should succeed"
        );
        let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        let items = body["data"].as_array().unwrap();
        assert_eq!(items.len(), 2, "both tool-search item types must be stored");
        assert_eq!(
            items[0]["type"], "tool_search_call",
            "the first item must remain a tool-search call"
        );
        assert_eq!(
            items[1]["type"], "tool_search_output",
            "the second item must remain tool-search output"
        );

        for item in items {
            assert_eq!(
                item.get("call_id"),
                Some(&serde_json::Value::Null),
                "stored tool-search items must include an explicit null call_id"
            );
            assert_eq!(
                item["status"], "completed",
                "the existing status default must be preserved"
            );
            let item_id = item["id"].as_str().unwrap();
            let raw = http_send(
                proxy.addr(),
                &format!(
                    "GET /v1/conversations/{conv_id}/items/{item_id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
                ),
            );
            assert_eq!(
                parse_status(&raw),
                200,
                "retrieving a stored tool-search item should succeed"
            );
            let retrieved: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            assert_eq!(
                &retrieved, item,
                "list and retrieve must return the same normalized item"
            );
        }
    }
}

#[test]
fn unmatched_path_passes_through() {
    let backend_guard = praxis_test_utils::Backend::fixed("ok")
        .header("content-type", "text/plain")
        .start_with_shutdown();
    let proxy_port = free_port();

    let yaml = std::fs::read_to_string(example_config_path("openai/conversations/conversations.yaml"))
        .expect("example config should exist");
    let patched = patch_yaml(
        &yaml.replace("sqlite://conversations.db?mode=rwc", "sqlite::memory:"),
        proxy_port,
        &HashMap::from([("127.0.0.1:8000", backend_guard.port())]),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    for request in [
        "GET /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        "PATCH /v1/conversations/conv_unsupported HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
        "GET /v1/conversations//items HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        "GET /v1/conversations/conv_1/items/item_1/extra HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    ] {
        let raw = http_send(proxy.addr(), request);
        assert_eq!(parse_status(&raw), 200, "unmatched route should reach fallback");
        assert_eq!(parse_body(&raw), "ok");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bodyless_operation_does_not_parse_invalid_body_bytes() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(&proxy, r#"{"metadata":{"bodyless":"ok"}}"#);
    let invalid = "this is not json";
    let request = format!(
        "GET /v1/conversations/{conv_id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{invalid}",
        invalid.len()
    );

    let raw = http_send(proxy.addr(), &request);
    assert_eq!(parse_status(&raw), 200, "bodyless GET should ignore invalid body bytes");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["id"], conv_id);
}

#[test]
fn websocket_upgrade_on_conversations_route_fails_closed() {
    let proxy = start_test_proxy();

    let raw = http_send(
        proxy.addr(),
        "GET /v1/conversations/conv_upgrade HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
    );

    assert_eq!(
        parse_status(&raw),
        500,
        "an HTTP-only Conversations route must not bypass the local filter through upgrade headers"
    );
}

#[test]
fn conditionally_skipped_classifier_cannot_bypass_conversations() {
    let proxy_port = free_port();
    let yaml = std::fs::read_to_string(example_config_path("openai/conversations/conversations.yaml"))
        .expect("example config should exist");
    let yaml = yaml.replace(
        "      - filter: ai_operation\n",
        "      - filter: ai_operation\n        conditions:\n          - when:\n              path_prefix: /never-matches\n",
    );
    let patched = patch_yaml(
        &yaml.replace("sqlite://conversations.db?mode=rwc", "sqlite::memory:"),
        proxy_port,
        &HashMap::new(),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        "GET /v1/conversations/conv_conditionally_skipped HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );

    assert_eq!(
        parse_status(&raw),
        500,
        "a conditionally skipped classifier must not let the local route reach fallback"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn list_items_with_invalid_limit_returns_400() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(&proxy, r#"{"metadata":{},"items":[]}"#);

    let raw = http_send(
        proxy.addr(),
        &format!(
            "GET /v1/conversations/{conv_id}/items?limit=abc HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(parse_status(&raw), 400, "non-integer limit should return 400");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not a valid integer"),
        "error message should mention invalid integer"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn list_items_with_invalid_order_returns_400() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(&proxy, r#"{"metadata":{},"items":[]}"#);

    let raw = http_send(
        proxy.addr(),
        &format!(
            "GET /v1/conversations/{conv_id}/items?order=random HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(parse_status(&raw), 400, "invalid order should return 400");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("must be 'asc' or 'desc'"),
        "error message should mention valid order values"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn list_items_with_unknown_param_returns_400() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(&proxy, r#"{"metadata":{},"items":[]}"#);

    let raw = http_send(
        proxy.addr(),
        &format!(
            "GET /v1/conversations/{conv_id}/items?foo=bar HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(parse_status(&raw), 400, "unknown param should return 400");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Unknown query parameter"),
        "error message should mention unknown parameter"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn list_items_with_duplicate_limit_returns_400() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(&proxy, r#"{"metadata":{},"items":[]}"#);

    let raw = http_send(
        proxy.addr(),
        &format!(
            "GET /v1/conversations/{conv_id}/items?limit=5&limit=10 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(parse_status(&raw), 400, "duplicate limit should return 400");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Duplicate query parameter"),
        "error message should mention duplicate parameter"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn list_items_with_limit_zero_returns_empty_page() {
    let proxy = start_test_proxy();
    let conv_id = create_conversation(
        &proxy,
        r#"{"metadata":{},"items":[{"id":"item_one","type":"message","role":"user","content":"hello"}]}"#,
    );

    let raw = http_send(
        proxy.addr(),
        &format!(
            "GET /v1/conversations/{conv_id}/items?limit=0 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        ),
    );
    assert_eq!(parse_status(&raw), 200, "limit=0 should return 200");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body["data"].as_array().unwrap().len(),
        0,
        "limit=0 should return empty data array"
    );
    assert_eq!(
        body["has_more"], true,
        "limit=0 with existing items should report has_more=true"
    );
}

#[test]
fn list_items_with_invalid_query_on_nonexistent_conversation_returns_400() {
    let proxy = start_test_proxy();

    let raw = http_send(
        proxy.addr(),
        "GET /v1/conversations/conv_nonexistent/items?limit=abc HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(
        parse_status(&raw),
        400,
        "invalid query should return 400 even when conversation does not exist"
    );
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
}

#[test]
fn configured_rate_limit_returns_openai_error() {
    let proxy_port = free_port();
    let control_port = free_port();
    let directory = tempfile::tempdir().unwrap();
    let database_url = format!(
        "sqlite://{}?mode=rwc",
        directory.path().join("conversations.db").display()
    );
    let yaml = std::fs::read_to_string(example_config_path("openai/conversations/conversations.yaml")).unwrap();
    for expected in ["sqlite://conversations.db?mode=rwc", "rate: 100", "burst: 200"] {
        assert!(
            yaml.contains(expected),
            "example configuration changed: missing {expected}"
        );
    }
    let patched = patch_yaml(
        &yaml
            .replace("sqlite://conversations.db?mode=rwc", &database_url)
            .replace("rate: 100", "rate: 0.000001")
            .replace("burst: 200", "burst: 1"),
        proxy_port,
        &HashMap::new(),
    );
    let mut config = praxis_core::config::Config::from_yaml(&patched).unwrap();
    let mut control_chain = config.filter_chains[0].clone();
    control_chain.name = "control".to_owned();
    let conversations = control_chain
        .filters
        .iter_mut()
        .find(|entry| entry.filter_type == "openai_conversations")
        .unwrap();
    conversations.config.as_mapping_mut().unwrap().remove("rate_limit");
    let mut control_listener = config.listeners[0].clone();
    control_listener.name = "control".to_owned();
    control_listener.address = format!("127.0.0.1:{control_port}");
    control_listener.filter_chains = vec![control_chain.name.clone()];
    config.filter_chains.push(control_chain);
    config.listeners.push(control_listener);
    let proxy = start_proxy(&config);
    let id = create_conversation(&proxy, "{}");
    for (method, path) in [
        ("POST", "/v1/conversations".to_owned()),
        ("GET", format!("/v1/conversations/{id}")),
        ("POST", format!("/v1/conversations/{id}")),
        ("DELETE", format!("/v1/conversations/{id}")),
        ("POST", format!("/v1/conversations/{id}/items")),
        ("GET", format!("/v1/conversations/{id}/items")),
        ("GET", format!("/v1/conversations/{id}/items/item_absent")),
        ("DELETE", format!("/v1/conversations/{id}/items/item_absent")),
    ] {
        let request = if method == "POST" {
            json_post(&path, "{}")
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        };
        let raw = http_send(proxy.addr(), &request);
        assert_eq!(parse_status(&raw), 429, "{raw}");
        assert!(
            raw.to_ascii_lowercase().contains("content-type: application/json"),
            "{method}: denial must declare JSON"
        );
        assert!(
            raw.to_ascii_lowercase().contains("retry-after:"),
            "{method}: denial must provide a retry delay"
        );
        let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        assert_eq!(
            body["error"]["type"], "rate_limit_error",
            "{method}: admission error category"
        );
        assert_eq!(
            body["error"]["code"], "rate_limit_exceeded",
            "{method}: admission error code"
        );
        assert!(
            body["error"]["param"].is_null(),
            "{method}: admission is independent of request parameters"
        );
    }
    let raw = http_send(
        &format!("127.0.0.1:{control_port}"),
        &format!("GET /v1/conversations/{id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "denied DELETE must preserve the conversation: {raw}"
    );
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body["id"], id,
        "the control listener must observe the original conversation"
    );
}

#[test]
fn error_envelopes_cover_declared_client_errors() {
    let proxy = start_test_proxy();
    let id = create_conversation(&proxy, r#"{"metadata":{"keep":"original"}}"#);
    for (method, path, body, status) in [
        ("POST", "/v1/conversations".to_owned(), "{", 400),
        ("POST", format!("/v1/conversations/{id}"), "{", 400),
        ("POST", format!("/v1/conversations/{id}/items"), "{", 400),
        ("GET", format!("/v1/conversations/{id}/items?limit=-1"), "", 400),
        ("DELETE", format!("/v1/conversations/{id}/items/%FF"), "", 400),
        ("GET", "/v1/conversations/conv_absent".to_owned(), "", 404),
        (
            "POST",
            "/v1/conversations/conv_absent".to_owned(),
            r#"{"metadata":{}}"#,
            404,
        ),
        ("DELETE", "/v1/conversations/conv_absent".to_owned(), "", 404),
        (
            "POST",
            "/v1/conversations/conv_absent/items".to_owned(),
            r#"{"items":[]}"#,
            404,
        ),
        ("GET", "/v1/conversations/conv_absent/items".to_owned(), "", 404),
        ("GET", format!("/v1/conversations/{id}/items/item_absent"), "", 404),
        ("DELETE", format!("/v1/conversations/{id}/items/item_absent"), "", 404),
    ] {
        let request = if method == "POST" {
            json_post(&path, body)
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        };
        let raw = http_send(proxy.addr(), &request);
        assert_eq!(parse_status(&raw), status, "{path}: {raw}");
        let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        let error = &body["error"];
        assert_eq!(error["type"], "invalid_request_error");
        assert!(error["message"].is_string());
        assert!(error.get("code").is_some());
        assert!(error.get("param").is_some());
    }
    let raw = http_send(
        proxy.addr(),
        &format!("GET /v1/conversations/{id} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    );
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["metadata"], serde_json::json!({"keep":"original"}));
}

#[test]
fn function_call_output_image_detail_defaults_to_auto_on_create_and_append() {
    let proxy = start_test_proxy();
    for explicit in [true, false] {
        for initial in [true, false] {
            let (path, conversation_id) = if initial {
                ("/v1/conversations".to_owned(), None)
            } else {
                let id = create_conversation(&proxy, "{}");
                (format!("/v1/conversations/{id}/items"), Some(id))
            };
            let mut image = serde_json::json!({
                "type": "input_image",
                "image_url": "https://example.com/image.png",
                "prompt_cache_breakpoint": null
            });
            if explicit {
                image["detail"] = serde_json::json!("auto");
            }
            let request = serde_json::json!({
                "items": [{
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [image]
                }]
            });
            let raw = http_send(proxy.addr(), &json_post(&path, &request.to_string()));
            assert_eq!(parse_status(&raw), 200, "{raw}");
            if !initial {
                let appended: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
                assert_eq!(appended["data"][0]["output"][0]["detail"], "auto");
                assert!(
                    appended["data"][0]["output"][0]
                        .get("prompt_cache_breakpoint")
                        .is_none()
                );
            }
            let conversation_id = conversation_id.unwrap_or_else(|| {
                let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
                body["id"].as_str().unwrap().to_owned()
            });
            let raw = http_send(
                proxy.addr(),
                &format!(
                    "GET /v1/conversations/{conversation_id}/items?order=asc HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
                ),
            );
            assert_eq!(parse_status(&raw), 200, "{raw}");
            let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            assert_eq!(body["data"][0]["output"][0]["detail"], "auto");
        }
    }
}

#[test]
fn optional_shell_and_tool_search_fields_normalize_on_create_and_append() {
    let proxy = start_test_proxy();
    let payload = serde_json::json!({"items": [
        {
            "type": "shell_call", "call_id": "shell_1",
            "action": {"commands": ["echo hello"]}
        },
        {"type": "shell_call_output", "call_id": "shell_1", "output": []},
        {"type": "tool_search_call", "arguments": {}},
        {
            "type": "tool_search_output",
            "tools": [{
                "type": "namespace", "name": "weather", "description": "Weather tools",
                "tools": [{"type": "function", "name": "lookup.v2"}]
            }]
        },
        {
            "type": "computer_call_output", "call_id": "computer_1",
            "output": {"type": "computer_screenshot"}
        },
        {
            "type": "computer_call_output", "call_id": "computer_2",
            "output": {"type": "computer_screenshot"},
            "acknowledged_safety_checks": null
        }
    ]})
    .to_string();

    for initial in [true, false] {
        let (path, conversation_id) = if initial {
            ("/v1/conversations".to_owned(), None)
        } else {
            let id = create_conversation(&proxy, "{}");
            (format!("/v1/conversations/{id}/items"), Some(id))
        };
        let raw = http_send(proxy.addr(), &json_post(&path, &payload));
        assert_eq!(parse_status(&raw), 200, "{raw}");
        if !initial {
            let appended: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            let items = appended["data"].as_array().unwrap();
            assert_eq!(items.len(), 6);
            assert_eq!(items[0]["action"]["timeout_ms"], serde_json::Value::Null);
            assert_eq!(items[1]["max_output_length"], serde_json::Value::Null);
            assert_eq!(items[2]["execution"], "server");
            assert_eq!(items[3]["execution"], "server");
            assert_eq!(items[3]["tools"][0]["tools"][0]["name"], "lookup.v2");
            assert!(items[4].get("acknowledged_safety_checks").is_none());
            assert!(items[5].get("acknowledged_safety_checks").is_none());
        }
        let conversation_id = conversation_id.unwrap_or_else(|| {
            let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            body["id"].as_str().unwrap().to_owned()
        });
        let raw = http_send(
            proxy.addr(),
            &format!(
                "GET /v1/conversations/{conversation_id}/items?order=asc HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            ),
        );
        assert_eq!(parse_status(&raw), 200, "{raw}");
        let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        let items = body["data"].as_array().unwrap();
        assert_eq!(items.len(), 6);
        assert_eq!(items[0]["environment"], serde_json::Value::Null);
        assert_eq!(items[0]["action"]["timeout_ms"], serde_json::Value::Null);
        assert_eq!(items[0]["action"]["max_output_length"], serde_json::Value::Null);
        assert_eq!(items[0]["status"], "completed");
        assert_eq!(items[1]["max_output_length"], serde_json::Value::Null);
        assert_eq!(items[1]["status"], "completed");
        assert_eq!(items[2]["execution"], "server");
        assert_eq!(items[2]["status"], "completed");
        assert_eq!(items[3]["execution"], "server");
        assert_eq!(items[3]["status"], "completed");
        assert_eq!(items[3]["tools"][0]["tools"][0]["name"], "lookup.v2");
        assert!(items[4].get("acknowledged_safety_checks").is_none());
        assert!(items[5].get("acknowledged_safety_checks").is_none());
    }
}

// -----------------------------------------------------------------------------
// Test Helpers
// -----------------------------------------------------------------------------

fn start_test_proxy() -> praxis_test_utils::ProxyGuard {
    let proxy_port = free_port();

    let yaml = std::fs::read_to_string(example_config_path("openai/conversations/conversations.yaml"))
        .expect("example config should exist");
    let patched = patch_yaml(
        &yaml.replace("sqlite://conversations.db?mode=rwc", "sqlite::memory:"),
        proxy_port,
        &HashMap::new(),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    start_proxy(&config)
}

fn create_conversation(proxy: &praxis_test_utils::ProxyGuard, body: &str) -> String {
    let raw = http_send(proxy.addr(), &json_post("/v1/conversations", body));
    assert_eq!(parse_status(&raw), 200, "create conversation should succeed");
    let json: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    json["id"].as_str().unwrap().to_owned()
}
