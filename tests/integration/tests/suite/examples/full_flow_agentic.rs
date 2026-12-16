// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Integration tests for the unified full-flow-agentic example config.

use std::{collections::HashMap, time::Duration};

use futures::{SinkExt as _, StreamExt as _};
use praxis_test_utils::{
    Backend, CapturedWsMessage, McpMockConfig, McpMockServerGuard, McpToolFixture, StatefulCapturingBackend,
    TempSqlite, WsBackendEvent, WsServerAction, example_config_path, free_port, http_send, json_post as raw_json_post,
    parse_body, parse_header, parse_status, resolve_example_config_paths, start_backend_with_shutdown,
    start_echo_backend, start_mcp_mock_server_with_config, start_proxy, start_scripted_websocket_backend,
    start_stateful_backend,
};
use serde_json::{Value, json};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async,
    tungstenite::{
        Error, Message,
        client::IntoClientRequest as _,
        handshake::client::Response,
        protocol::{CloseFrame, frame::coding::CloseCode},
    },
};

use super::openai_file_resolve::start_files_api_stub;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Backend response for the first turn — stored by response_store.
const FIRST_RESPONSE_JSON: &str = r#"{"id":"resp_first","created_at":1000,"model":"gpt-4.1","object":"response","status":"completed","input":"Hello","output":[{"type":"message","content":[{"type":"output_text","text":"Hi there"}]}]}"#;

/// Backend response for the second turn. The proxy replays prior turns via the
/// rebuilt `input` array and strips `previous_response_id` from the upstream
/// request, so a real provider never sees the caller's ID and echoes
/// `previous_response_id: null` — exactly as modeled here.
const SECOND_RESPONSE_JSON: &str = r#"{"id":"resp_second","created_at":2000,"model":"gpt-4.1","object":"response","status":"completed","previous_response_id":null,"output":[{"type":"message","content":[{"type":"output_text","text":"Sure"}]}]}"#;

/// Streaming (SSE) second-turn backend response. Every response-lifecycle frame
/// echoes `previous_response_id: null` — exactly what a provider returns after
/// the proxy strips the ID from the rehydrated upstream request — so the
/// rehydrate filter must restore the caller's ID into each lifecycle frame.
const SECOND_RESPONSE_SSE: &str = concat!(
    "event: response.created\n",
    "data: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_second\",\"created_at\":2000,\"model\":\"gpt-4.1\",\"object\":\"response\",\"status\":\"in_progress\",\"previous_response_id\":null}}\n",
    "\n",
    "event: response.completed\n",
    "data: {\"type\":\"response.completed\",\"sequence_number\":1,\"response\":{\"id\":\"resp_second\",\"created_at\":2000,\"model\":\"gpt-4.1\",\"object\":\"response\",\"status\":\"completed\",\"previous_response_id\":null,\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"Sure\"}]}]}}\n",
    "\n",
);

/// Maximum time allowed for a test client to complete a WebSocket handshake.
const WEBSOCKET_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

/// Stable trusted identity used by this example's integration clients.
const TEST_TENANT: &str = "integration-tenant";
const TEST_SUBJECT: &str = "integration-user";
const TEST_OGX_CREDENTIAL: &str = "Bearer integration-ogx-key";

/// Per-user MCP credential the trusted boundary sets.
const MCP_CREDENTIAL: &str = "integration-mcp-key";

/// Verified assertion the trusted boundary sets.
const MCP_ASSERTION: &str = "Bearer integration-mcp-assertion";

/// Value a client supplies to impersonate trusted MCP context.
const SPOOFED: &str = "spoofed-by-client";

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// [`praxis_test_utils::patch_yaml`] with the example's repository-relative
/// `config_path` entries (the `policy` document) made absolute.
fn patch_yaml(yaml: &str, listener_port: u16, port_map: &HashMap<&str, u16>) -> String {
    praxis_test_utils::patch_yaml(&resolve_example_config_paths(yaml), listener_port, port_map)
}

/// Add the trusted identity headers expected by the shipped full-flow config.
fn authenticated_request(request: &str) -> String {
    request.replacen(
        "\r\n\r\n",
        &format!(
            "\r\nx-auth-tenant: {TEST_TENANT}\r\nx-auth-user: {TEST_SUBJECT}\r\nx-user-ogx-key: {TEST_OGX_CREDENTIAL}\r\n\r\n"
        ),
        1,
    )
}

/// Build an authenticated JSON request for the full-flow example.
fn json_post(path: &str, body: &str) -> String {
    authenticated_request(&raw_json_post(path, body))
}

/// Build an authenticated JSON request with the full per-user MCP context.
fn json_post_with_mcp_context(path: &str, body: &str, credential: &str, assertion: &str) -> String {
    json_post(path, body).replacen(
        "\r\n\r\n",
        &format!("\r\nx-user-mcp-key: {credential}\r\nx-mcp-authorized: {assertion}\r\n\r\n"),
        1,
    )
}

/// Send an authenticated GET and return `(status, body)`.
fn http_get(addr: &str, path: &str, host: Option<&str>) -> (u16, String) {
    let host = host.unwrap_or("localhost");
    let raw = http_send(
        addr,
        &format!(
            "GET {path} HTTP/1.1\r\nHost: {host}\r\nx-auth-tenant: {TEST_TENANT}\r\nx-auth-user: {TEST_SUBJECT}\r\nConnection: close\r\n\r\n"
        ),
    );
    (parse_status(&raw), parse_body(&raw))
}

/// Load the full-flow config with the sqlite store redirected to an isolated
/// temp database. Store-enabled requests now reach the backend and persist, so
/// they must not share the on-disk `responses.db` across parallel tests.
fn load_full_flow_config_with_db(
    proxy_port: u16,
    db: &TempSqlite,
    port_map: &HashMap<&str, u16>,
) -> praxis_core::config::Config {
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.yaml"))
        .expect("example config should exist");
    let patched = patch_yaml(
        &yaml
            .replace("sqlite://responses.db?mode=rwc", db.url())
            .replace("env_var: WEB_SEARCH_API_KEY", "value: test-key"),
        proxy_port,
        port_map,
    );
    praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse")
}

/// Load the full-flow-agentic config, returning an owned temp database. Tests
/// that do not need to reuse the database handle across proxy restarts take this
/// tuple form; store-backed multi-turn tests use `load_full_flow_config_with_db`.
fn load_full_flow_agentic_config(
    proxy_port: u16,
    port_map: &HashMap<&str, u16>,
) -> (praxis_core::config::Config, TempSqlite) {
    let db = TempSqlite::new("full_flow_agentic");
    let path = example_config_path("openai/responses/full-flow-agentic.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let yaml = yaml
        .replace("sqlite://responses.db?mode=rwc", db.url())
        .replace("env_var: WEB_SEARCH_API_KEY", "value: test-key");
    let patched = patch_yaml(&yaml, proxy_port, port_map);
    let config = praxis_core::config::Config::from_yaml(&patched)
        .unwrap_or_else(|e| panic!("parse full-flow-agentic.yaml: {e}"));
    (config, db)
}

/// Select OpenAI ownership for the model-less Conversations API route.
fn route_conversations_to_openai(yaml: &str) -> String {
    const MANAGED: &str = "          - path_prefix: \"/v1/conversations\"\n            cluster: \"inference-backend\"";
    const OPENAI: &str =
        "          - path_prefix: \"/v1/conversations\"\n            cluster: \"openai-responses-backend\"";
    assert!(
        yaml.contains(MANAGED),
        "full-flow config must declare the managed Conversations ownership route"
    );
    yaml.replacen(MANAGED, OPENAI, 1)
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn full_flow_validates_before_parsing_tools() {
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.yaml"))
        .expect("example config should exist");
    let validate = yaml
        .find("      - filter: openai_responses_request")
        .expect("full-flow config should process managed create requests");
    let tool_parse = yaml
        .find("      - filter: openai_tool_parse")
        .expect("full-flow config should parse tools for managed requests");

    assert!(
        validate < tool_parse,
        "managed requests must be validated before tool metadata is derived"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_resolves_rehydrated_files_before_proxy() {
    let files_api_port = start_files_api_stub();
    let backend_guard = start_echo_backend();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_file_resolve");

    let yaml = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.yaml"))
        .expect("example config should exist");
    let patched = patch_yaml(
        &yaml
            .replace("sqlite://responses.db?mode=rwc", db.url())
            .replace("env_var: WEB_SEARCH_API_KEY", "value: test-key"),
        proxy_port,
        &HashMap::from([
            ("127.0.0.1:9999", files_api_port),
            ("127.0.0.1:3001", backend_guard.port()),
        ]),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let create_raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/conversations",
            r#"{
                "metadata": {},
                "items": [{
                    "id": "item_file",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_file", "file_id": "test-file-123"}]
                }]
            }"#,
        ),
    );
    assert_eq!(parse_status(&create_raw), 200, "conversation creation should succeed");
    let created: Value =
        serde_json::from_str(&parse_body(&create_raw)).expect("conversation response should be valid JSON");
    let conversation_id = created["id"]
        .as_str()
        .expect("conversation response should contain an id");

    let request = json!({
        "model": "gpt-4.1",
        "input": "Summarize the file",
        "conversation": conversation_id,
    });
    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            &serde_json::to_string(&request).expect("request should serialize"),
        ),
    );
    assert_eq!(parse_status(&raw), 200, "response request should reach the backend");

    let echoed: Value = serde_json::from_str(&parse_body(&raw)).expect("echoed backend request should be valid JSON");
    assert!(
        echoed.get("conversation").is_none(),
        "conversation should be stripped after rehydration"
    );

    let input = echoed["input"]
        .as_array()
        .expect("proxy should rebuild input from rehydrated history");
    let text_part = input
        .iter()
        .filter_map(|item| item.get("content").and_then(Value::as_array))
        .flatten()
        .find(|part| part.get("type").and_then(Value::as_str) == Some("input_text"))
        .expect("rehydrated file should be extracted to input_text by doc_extract");

    let text = text_part["text"]
        .as_str()
        .expect("extracted input_text should have a text field");
    assert!(
        text.contains("[Source: test.txt]"),
        "extracted text should include filename prefix: {text}"
    );
    assert!(
        text.contains("Hello, world!"),
        "extracted text should include file content: {text}"
    );
}

#[test]
fn full_flow_openai_provider_passes_conversations_through() {
    let provider_response = json!({
        "id": "conv_provider_owned",
        "object": "conversation",
        "metadata": {"owner": "openai"}
    });
    let backend = StatefulCapturingBackend::new(vec![(200, provider_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_openai_conversations");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.yaml"))
        .expect("example config should exist");
    let yaml = route_conversations_to_openai(&yaml)
        .replace("sqlite://responses.db?mode=rwc", db.url())
        .replace("env_var: WEB_SEARCH_API_KEY", "value: test-key");
    let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);
    let request = json!({"metadata": {"source": "client"}});

    let raw = http_send(proxy.addr(), &json_post("/v1/conversations", &request.to_string()));

    assert_eq!(
        parse_status(&raw),
        200,
        "OpenAI Conversations request should pass through"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("provider response should remain JSON");
    assert_eq!(response, provider_response);
    let requests = backend.requests();
    assert_eq!(requests.len(), 1, "provider should receive exactly one request");
    assert_eq!(requests[0].uri, "/v1/conversations");
    let forwarded: Value = serde_json::from_str(&requests[0].body).expect("forwarded body should remain JSON");
    assert_eq!(forwarded, request, "provider-owned request must remain unchanged");
}

#[test]
fn full_flow_stateful_valid_request_reaches_backend() {
    // A classified Responses create request now flows through the IRR
    // (openai_responses_proxy + openai_stream_events), so the backend must
    // return a native Responses resource rather than an opaque marker string.
    let backend_guard = start_backend_with_shutdown(
        r#"{"id":"resp_stateful","created_at":1000,"model":"gpt-4.1","object":"response","status":"completed","output":[]}"#,
    );
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_stateful");

    let config = load_full_flow_config_with_db(
        proxy_port,
        &db,
        &HashMap::from([("127.0.0.1:3001", backend_guard.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello, world!"}"#),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "stateful request should pass validation and reach the backend"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("backend response should be valid JSON");
    assert_eq!(
        response["id"], "resp_stateful",
        "stateful request should route to the shared inference backend"
    );
    assert_eq!(
        response["object"], "response",
        "backend response should be a Responses resource"
    );
}

#[test]
fn full_flow_stateless_valid_request_reaches_same_backend() {
    let backend_guard = start_backend_with_shutdown(
        r#"{"id":"resp_stateless","created_at":1000,"model":"gpt-4.1","object":"response","status":"completed","output":[]}"#,
    );
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_stateless");

    let config = load_full_flow_config_with_db(
        proxy_port,
        &db,
        &HashMap::from([("127.0.0.1:3001", backend_guard.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello","store":false}"#),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "stateless request should pass validation and reach the backend"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("backend response should be valid JSON");
    assert_eq!(
        response["id"], "resp_stateless",
        "stateless request should route to the shared inference backend"
    );
    assert_eq!(
        response["object"], "response",
        "backend response should be a Responses resource"
    );
}

#[test]
fn full_flow_openai_provider_is_direct_passthrough() {
    let provider_response = json!({
        "id": "resp_openai_direct",
        "object": "response",
        "status": "queued",
        "background": true,
        "output": []
    });
    let backend = StatefulCapturingBackend::new(vec![(200, provider_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_openai_direct");
    let config = load_full_flow_config_with_db(proxy_port, &db, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_proxy(&config);

    // `background:true` and an unresolved provider-owned continuation would
    // both be rejected by the gateway-owned path. Reaching the backend proves
    // the OpenAI binding skipped validation, store/rehydrate, and IRR.
    let request = json!({
        "model": "gpt-5",
        "input": "continue at the provider",
        "background": true,
        "previous_response_id": "resp_provider_owned",
        "conversation": "conv_provider_owned"
    });
    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request.to_string()));

    assert_eq!(
        parse_status(&raw),
        200,
        "direct OpenAI request should reach the provider: {raw}"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("provider response should remain JSON");
    assert_eq!(
        response, provider_response,
        "direct response must bypass gateway composition"
    );

    let requests = backend.requests();
    assert_eq!(requests.len(), 1, "direct provider should receive exactly one request");
    assert_eq!(requests[0].uri, "/v1/responses");
    let forwarded: Value = serde_json::from_str(&requests[0].body).expect("forwarded body should remain JSON");
    assert_eq!(
        forwarded, request,
        "provider-owned request fields must pass through unchanged"
    );
}

#[test]
fn full_flow_managed_provider_rejects_background_before_forwarding() {
    let backend = StatefulCapturingBackend::new(vec![(200, "{}".to_owned())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_managed_background");
    let config = load_full_flow_config_with_db(proxy_port, &db, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"run locally","background":true}"#,
        ),
    );

    assert_eq!(
        parse_status(&raw),
        400,
        "managed background request must fail before forwarding"
    );
    assert!(
        backend.requests().is_empty(),
        "rejected request must not contact the managed backend"
    );
    let body: Value = serde_json::from_str(&parse_body(&raw)).expect("rejection should be JSON");
    assert_eq!(body["error"]["message"], "background mode is not supported");
}

#[test]
fn full_flow_managed_chat_backend_translates_after_binding() {
    let chat_response = json!({
        "id": "chatcmpl_bound",
        "object": "chat.completion",
        "created": 1000,
        "model": "vllm-chat",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "translated"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
    });
    let backend = StatefulCapturingBackend::new(vec![(200, chat_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_managed_chat");
    let config = load_full_flow_config_with_db(proxy_port, &db, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"vllm-chat","input":"hello","store":false}"#,
        ),
    );

    assert_eq!(parse_status(&raw), 200, "translated request should complete: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("client response should be JSON");
    assert_eq!(response["object"], "response");
    assert_eq!(response["output"][0]["content"][0]["text"], "translated");

    let requests = backend.requests();
    assert_eq!(requests.len(), 1, "single-pass IRR should make one inference request");
    assert_eq!(requests[0].uri, "/v1/chat/completions");
    let translated: Value = serde_json::from_str(&requests[0].body).expect("backend request should be JSON");
    assert!(
        translated.get("messages").is_some(),
        "Chat backend must receive messages"
    );
    assert!(
        translated.get("input").is_none(),
        "Responses input must not leak to the Chat backend"
    );
}

/// Native Chat Completions ingress reaches the direct Chat backend raw. A
/// `POST /v1/chat/completions` body is bound by the EXACT-path route to
/// `chat-ingress-backend` (application_provider direct) and dispatched through
/// the direct-services terminal branch — no Responses translation, no IRR. The
/// native model-rewrite instance (B) rewrites the body `model` via its
/// `codex-*` alias before the bind, so the backend receives the Chat-shaped body
/// verbatim with the rewritten target and the client gets the backend response
/// unchanged. This is the witness the shared gateway goal depends on: a Chat
/// request must land on the Chat backend, not fall through to the Responses path.
#[test]
fn full_flow_native_chat_ingress_reaches_chat_backend_raw() {
    let chat_response = json!({
        "id": "chatcmpl_native",
        "object": "chat.completion",
        "created": 1000,
        "model": "llama-3.3-70b",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "pong"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    });
    let backend = StatefulCapturingBackend::new(vec![(200, chat_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_native_chat_ingress");
    let config = load_full_flow_config_with_db(proxy_port, &db, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/chat/completions",
            r#"{"model":"codex-mini","messages":[{"role":"user","content":"ping"}]}"#,
        ),
    );

    assert_eq!(parse_status(&raw), 200, "native chat ingress should complete: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("client response should be JSON");
    assert_eq!(
        response, chat_response,
        "direct chat passthrough must return the backend response verbatim"
    );

    let requests = backend.requests();
    assert_eq!(
        requests.len(),
        1,
        "native chat ingress makes exactly one backend request"
    );
    assert_eq!(
        requests[0].uri, "/v1/chat/completions",
        "native chat ingress must reach the Chat backend path unchanged"
    );
    let forwarded: Value = serde_json::from_str(&requests[0].body).expect("backend request should be JSON");
    assert!(
        forwarded.get("messages").is_some(),
        "the raw Chat body must pass through without Responses translation"
    );
    assert!(
        forwarded.get("input").is_none(),
        "no Responses translation runs on the native Chat path"
    );
    assert_eq!(
        forwarded["model"], "llama-3.3-70b",
        "native model-rewrite (instance B) must retarget the codex-* alias before the bind"
    );
}

/// The identity model-rewrite (instance A) is semantically unchanged end to end.
/// A `vllm-chat` Responses create matches the identity alias `vllm-chat ->
/// vllm-chat`: the rewrite marks the body mutated and re-serializes it, but the
/// model VALUE is preserved. The witness confirms the backend still receives
/// `model: vllm-chat` after Responses->Chat translation — the identity rewrite
/// neither drops nor rewrites the model the deployment advertises.
#[test]
fn full_flow_identity_model_rewrite_preserves_model_value() {
    let chat_response = json!({
        "id": "chatcmpl_identity",
        "object": "chat.completion",
        "created": 1000,
        "model": "vllm-chat",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    });
    let backend = StatefulCapturingBackend::new(vec![(200, chat_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_identity_rewrite");
    let config = load_full_flow_config_with_db(proxy_port, &db, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"vllm-chat","input":"hello","store":false}"#,
        ),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "identity-aliased request should complete: {raw}"
    );

    let requests = backend.requests();
    assert_eq!(requests.len(), 1, "single-pass IRR should make one inference request");
    assert_eq!(requests[0].uri, "/v1/chat/completions");
    let translated: Value = serde_json::from_str(&requests[0].body).expect("backend request should be JSON");
    assert_eq!(
        translated["model"], "vllm-chat",
        "the identity alias must preserve the advertised model value end to end"
    );
}

#[test]
fn full_flow_chat_completions_body_on_responses_path_is_treated_as_responses() {
    // #1602: a matched `POST /v1/responses` keeps the application protocol and
    // operation ID published by `ai_operation`, regardless of body shape. A
    // Chat Completions-shaped body is therefore still classified
    // `openai_responses`, so it routes by model through the Responses catch-all
    // to the shared inference backend instead of missing the format-constrained
    // route (the pre-#1602 404).
    let backend = StatefulCapturingBackend::new(vec![(
        200,
        r#"{"id":"resp_chat_body","created_at":1000,"model":"gpt-4","object":"response","status":"completed","output":[]}"#
            .to_owned(),
    )])
    .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_chat_body_as_responses");

    let config = load_full_flow_config_with_db(proxy_port, &db, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4","messages":[{"role":"user","content":"Hi"}]}"#,
        ),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "a Chat Completions body on /v1/responses must be treated as Responses and reach the backend: {raw}"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("backend response should be valid JSON");
    assert_eq!(
        response["id"], "resp_chat_body",
        "the body must route by model to the shared inference backend, not miss the route"
    );
    let requests = backend.requests();
    assert_eq!(
        requests.len(),
        1,
        "the matched Responses operation must reach the backend once"
    );
}

#[test]
fn full_flow_anthropic_messages_body_on_responses_path_is_treated_as_responses() {
    // #1602: body shape does not override operation identity. An Anthropic
    // Messages-shaped body on `POST /v1/responses` is still the matched
    // Responses create, so it routes by model through the catch-all to the
    // shared inference backend rather than falling off the format-constrained
    // route.
    let backend = StatefulCapturingBackend::new(vec![(
        200,
        r#"{"id":"resp_anthropic_body","created_at":1000,"model":"claude-3-5-sonnet","object":"response","status":"completed","output":[]}"#
            .to_owned(),
    )])
    .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_anthropic_body_as_responses");

    let config = load_full_flow_config_with_db(proxy_port, &db, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"claude-3-5-sonnet","max_tokens":16,"messages":[{"role":"user","content":"Hi"}]}"#,
        ),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "an Anthropic Messages body on /v1/responses must be treated as Responses and reach the backend: {raw}"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("backend response should be valid JSON");
    assert_eq!(
        response["id"], "resp_anthropic_body",
        "the body must route by model to the shared inference backend, not miss the route"
    );
    let requests = backend.requests();
    assert_eq!(
        requests.len(),
        1,
        "the matched Responses operation must reach the backend once"
    );
}

/// Streaming persistence and retrieval, end to end. A `stream: true` create
/// request routes through the IRR, where openai_stream_events accumulates the
/// native Responses SSE lifecycle into `ResponsesState.response_object`. The
/// pre-IRR openai_responses_store then persists that accumulated object on the
/// response path, so the streamed resource is retrievable via
/// `GET /v1/responses/{id}`. Without the in-IRR accumulator the object stays
/// null and persistence is silently skipped (the store logs "response_object is
/// null" and returns), which is exactly the regression this test guards.
#[test]
fn full_flow_streaming_response_is_persisted_and_retrievable() {
    // A native Responses SSE lifecycle. The terminal event carries the full
    // response object (id, created_at, model are all required for streaming
    // persistence) so the accumulated resource is durable.
    let chunks = vec![
        concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_stream\",",
            "\"created_at\":1000,\"model\":\"gpt-4.1\",\"object\":\"response\",",
            "\"status\":\"in_progress\",\"output\":[]}}\n\n",
        )
        .to_owned(),
        concat!(
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Stored\"}\n\n",
        )
        .to_owned(),
        concat!(
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_stream\",",
            "\"created_at\":1000,\"model\":\"gpt-4.1\",\"object\":\"response\",\"status\":\"completed\",",
            "\"output\":[{\"type\":\"message\",\"role\":\"assistant\",",
            "\"content\":[{\"type\":\"output_text\",\"text\":\"Stored\"}]}]}}\n\n",
        )
        .to_owned(),
    ];
    let backend_guard = Backend::chunked(chunks)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_streaming_persist");

    let config = load_full_flow_config_with_db(
        proxy_port,
        &db,
        &HashMap::from([("127.0.0.1:3001", backend_guard.port())]),
    );
    let proxy = start_proxy(&config);

    // `stream: true` with the default store (true) — the streamed resource must persist.
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello","stream":true}"#),
    );
    assert_eq!(parse_status(&raw), 200, "streaming create should succeed: {raw}");
    let body = parse_body(&raw);
    assert!(
        body.contains("response.completed"),
        "terminal lifecycle event should reach the client: {body}"
    );

    // Recover the streamed resource id from the terminal lifecycle event.
    let completed = body
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.completed\n"))
        .expect("stream should contain a terminal response.completed event");
    let data = completed
        .lines()
        .nth(1)
        .and_then(|line| line.strip_prefix("data: "))
        .expect("terminal event should carry a data line");
    let parsed: Value = serde_json::from_str(data).expect("terminal event data should be JSON");
    let response_id = parsed["response"]["id"]
        .as_str()
        .expect("terminal event should carry a response id")
        .to_owned();
    assert_eq!(response_id, "resp_stream");

    // The accumulated streaming resource must be persisted and retrievable.
    let (status, stored_body) = http_get(proxy.addr(), &format!("/v1/responses/{response_id}"), None);
    assert_eq!(
        status, 200,
        "a stream:true store-default response must be persisted and retrievable: {stored_body}"
    );
    let stored: Value = serde_json::from_str(&stored_body).expect("stored response should be JSON");
    assert_eq!(stored["id"], response_id, "stored id should match the streamed id");
    assert_eq!(stored["status"], "completed", "stored resource should be completed");
    assert_eq!(
        stored["output"][0]["content"][0]["text"], "Stored",
        "accumulated streaming output text should be persisted"
    );

    drop(proxy);
}

/// A completed stream updates the local Conversation even with `store:false`.
/// A later turn must rehydrate those items from the same on-disk store.
#[test]
fn full_flow_streaming_conversation_updates_history() {
    let stream = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_conversation_stream\",",
        "\"created_at\":1000,\"model\":\"gpt-4.1\",\"object\":\"response\",",
        "\"status\":\"in_progress\",\"output\":[]}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_conversation_stream\",",
        "\"created_at\":1000,\"model\":\"gpt-4.1\",\"object\":\"response\",",
        "\"status\":\"completed\",\"output\":[{\"type\":\"message\",",
        "\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Sure\"}]}]}}\n\n",
    );
    let terminal_start = stream.find("event: response.completed").expect("terminal frame");
    let (created_chunk, terminal_chunk) = stream.split_at(terminal_start);
    let backend_guard = Backend::chunked(vec![created_chunk.to_owned(), terminal_chunk.to_owned()])
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_streaming_conversation");
    let proxy = start_proxy(&load_full_flow_config_with_db(
        proxy_port,
        &db,
        &HashMap::from([("127.0.0.1:3001", backend_guard.port())]),
    ));

    let created_raw = http_send(proxy.addr(), &json_post("/v1/conversations", r#"{}"#));
    assert_eq!(
        parse_status(&created_raw),
        200,
        "conversation creation failed: {created_raw}"
    );
    let created: Value = serde_json::from_str(&parse_body(&created_raw)).expect("conversation JSON");
    let conversation_id = created["id"].as_str().expect("conversation id");

    let first = json!({
        "model": "gpt-4.1",
        "input": [{"role": "user", "content": "streamed question"}],
        "conversation": conversation_id,
        "stream": true,
        "store": false,
    });
    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &first.to_string()));
    assert_eq!(parse_status(&raw), 200, "streamed turn failed: {raw}");
    assert!(parse_body(&raw).contains("event: response.completed"));

    let (status, items_body) = http_get(
        proxy.addr(),
        &format!("/v1/conversations/{conversation_id}/items?order=asc"),
        None,
    );
    assert_eq!(status, 200, "item list failed: {items_body}");
    let listed: Value = serde_json::from_str(&items_body).expect("item list JSON");
    let items = listed["data"].as_array().expect("item array");
    assert_eq!(items.len(), 2, "streamed input and output must be appended once");
    assert_eq!(items[0]["content"][0]["text"], "streamed question");
    assert_eq!(items[1]["content"][0]["text"], "Sure");

    drop(proxy);
    drop(backend_guard);
    let stored_sse = stream.replace("resp_conversation_stream", "resp_conversation_store");
    let terminal_start = stored_sse.find("event: response.completed").expect("terminal frame");
    let (created_chunk, terminal_chunk) = stored_sse.split_at(terminal_start);
    let stored_backend = Backend::chunked(vec![created_chunk.to_owned(), terminal_chunk.to_owned()])
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy = start_proxy(&load_full_flow_config_with_db(
        proxy_port,
        &db,
        &HashMap::from([("127.0.0.1:3001", stored_backend.port())]),
    ));

    let stored_turn = json!({
        "model": "gpt-4.1",
        "input": "stored question",
        "conversation": conversation_id,
        "stream": true,
        "store": true,
    });
    let stored_raw = http_send(proxy.addr(), &json_post("/v1/responses", &stored_turn.to_string()));
    assert_eq!(parse_status(&stored_raw), 200, "stored stream failed: {stored_raw}");
    let stored_stream = parse_body(&stored_raw);
    assert!(
        stored_stream.contains("event: response.completed"),
        "stored stream lacked completion: {stored_stream}"
    );
    let (status, stored_body) = http_get(proxy.addr(), "/v1/responses/resp_conversation_store", None);
    assert_eq!(status, 200, "stored stream should be retrievable: {stored_body}");
    let (status, replay_body) = http_get(proxy.addr(), "/v1/responses/resp_conversation_store?stream=true", None);
    assert_eq!(status, 200, "stored stream should be replayable: {replay_body}");
    assert!(replay_body.contains("event: response.completed"));

    let (status, items_body) = http_get(
        proxy.addr(),
        &format!("/v1/conversations/{conversation_id}/items?order=asc"),
        None,
    );
    assert_eq!(status, 200, "second item list failed: {items_body}");
    let listed: Value = serde_json::from_str(&items_body).expect("item list JSON");
    let items = listed["data"].as_array().expect("item array");
    assert_eq!(items.len(), 4, "both streamed turns must append once");
    assert_eq!(items[2]["content"][0]["text"], "stored question");
    assert_eq!(items[3]["content"][0]["text"], "Sure");

    drop(proxy);
    drop(stored_backend);
    let echo_backend = start_echo_backend();
    let proxy = start_proxy(&load_full_flow_config_with_db(
        proxy_port,
        &db,
        &HashMap::from([("127.0.0.1:3001", echo_backend.port())]),
    ));
    let second = json!({
        "model": "gpt-4.1",
        "input": "next question",
        "conversation": conversation_id,
        "store": false,
    });
    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &second.to_string()));
    assert_eq!(parse_status(&raw), 200, "next turn failed: {raw}");
    let outbound: Value = serde_json::from_str(&parse_body(&raw)).expect("echoed request JSON");
    assert!(
        outbound.get("conversation").is_none(),
        "local selector must be stripped"
    );
    let input = outbound["input"].as_array().expect("rehydrated input array");
    let input_text = serde_json::to_string(input).expect("input serialization");
    assert!(
        input_text.contains("streamed question"),
        "missing streamed input: {input_text}"
    );
    assert!(input_text.contains("Sure"), "missing streamed output: {input_text}");
    assert!(input_text.contains("next question"), "missing next input: {input_text}");
}

/// A tool-limit completion arrives as a local IRR chunk before the empty EOS.
/// Its terminal must still commit the streamed turn to the Conversation.
#[test]
fn full_flow_local_stream_completion_updates_conversation() {
    let search_call = json!({
        "type": "web_search_call",
        "id": "ws_conversation_local",
        "status": "completed",
        "action": {"type": "search", "query": "weather"},
    });
    let created = json!({
        "type": "response.created",
        "sequence_number": 0,
        "response": {
            "id": "resp_conversation_local",
            "created_at": 1000,
            "model": "gpt-4.1",
            "object": "response",
            "status": "in_progress",
            "output": [],
        },
    });
    let completed = json!({
        "type": "response.completed",
        "sequence_number": 1,
        "response": {
            "id": "resp_conversation_local",
            "created_at": 1000,
            "model": "gpt-4.1",
            "object": "response",
            "status": "completed",
            "output": [search_call],
        },
    });
    let backend = Backend::chunked(vec![
        format!("event: response.created\ndata: {created}\n\n"),
        format!("event: response.completed\ndata: {completed}\n\n"),
    ])
    .header("content-type", "text/event-stream")
    .start_with_shutdown();
    // The full-flow config screens new local tool results through NeMo before
    // model re-entry. With `max_tool_calls: 0` the web_search result resolves as
    // `failed`, which is still a model-facing output and is therefore checked, so
    // the guardrail phase needs a reachable endpoint that approves it.
    let nemo = StatefulCapturingBackend::new(vec![(200, r#"{"status":"passed","content":"ok"}"#.to_owned())])
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_local_stream_conversation");
    let proxy = start_proxy(&load_full_flow_config_with_db(
        proxy_port,
        &db,
        &HashMap::from([("127.0.0.1:3001", backend.port()), ("127.0.0.1:3003", nemo.port())]),
    ));

    let created_raw = http_send(proxy.addr(), &json_post("/v1/conversations", r#"{}"#));
    assert_eq!(
        parse_status(&created_raw),
        200,
        "conversation creation failed: {created_raw}"
    );
    let created: Value = serde_json::from_str(&parse_body(&created_raw)).expect("conversation JSON");
    let conversation_id = created["id"].as_str().expect("conversation id");
    let turn = json!({
        "model": "gpt-4.1",
        "input": "search the weather",
        "conversation": conversation_id,
        "stream": true,
        "store": false,
        "max_tool_calls": 0,
        "tools": [{"type": "web_search_preview"}],
    });
    let request =
        json_post("/v1/responses", &turn.to_string()).replacen("\r\n\r\n", "\r\nx-user-brave-key: test-key\r\n\r\n", 1);
    let raw = http_send(proxy.addr(), &request);
    assert_eq!(parse_status(&raw), 200, "local completion failed: {raw}");
    assert!(
        parse_body(&raw).contains("event: response.completed"),
        "missing local terminal: {raw}"
    );

    let (status, items_body) = http_get(
        proxy.addr(),
        &format!("/v1/conversations/{conversation_id}/items?order=asc"),
        None,
    );
    assert_eq!(status, 200, "item list failed: {items_body}");
    let listed: Value = serde_json::from_str(&items_body).expect("item list JSON");
    let items = listed["data"].as_array().expect("item array");
    assert_eq!(
        items.len(),
        2,
        "local terminal and EOS must append exactly once: {items_body}"
    );
    assert_eq!(items[0]["content"][0]["text"], "search the weather");
    assert_eq!(items[1]["type"], "web_search_call");

    // The guardrail phase must actually screen the failed web-search result
    // before it re-enters the model; a test that never asserts the NeMo call
    // would still pass if that phase were removed.
    let nemo_requests = nemo.requests();
    assert_eq!(
        nemo_requests.len(),
        1,
        "NeMo must screen the failed web-search result exactly once",
    );
    let screened = &nemo_requests[0];
    assert_eq!(screened.method, "POST", "guardrail callout must POST to NeMo");
    assert_eq!(screened.uri, "/v1/checks", "guardrail callout must target /v1/checks");
    assert!(
        screened.body.contains("max_tool_calls was exhausted"),
        "NeMo request must carry the failed web-search result: {}",
        screened.body,
    );
}

/// A chunked non-streaming Responses body must remain buffered until the
/// response store sees EOS. `openai_conversations` is composed in this example
/// but append-back is unarmed without a conversation request; it must not
/// release the shared buffer before persistence (#1265).
#[test]
fn full_flow_chunked_response_is_persisted_and_retrievable() {
    let response = FIRST_RESPONSE_JSON;
    let split_at = response.len() / 2;
    let (first_chunk, second_chunk) = response.split_at(split_at);
    let backend_guard = Backend::chunked(vec![first_chunk.to_owned(), second_chunk.to_owned()])
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_chunked_persist");

    let config = load_full_flow_config_with_db(
        proxy_port,
        &db,
        &HashMap::from([("127.0.0.1:3001", backend_guard.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello"}"#),
    );
    assert_eq!(parse_status(&raw), 200, "chunked create should succeed: {raw}");
    let created: Value = serde_json::from_str(&parse_body(&raw)).expect("chunked response should be JSON");
    let response_id = created["id"].as_str().expect("response should contain an id");

    let (status, stored_body) = http_get(proxy.addr(), &format!("/v1/responses/{response_id}"), None);
    assert_eq!(
        status, 200,
        "chunked response should be persisted and retrievable: {stored_body}"
    );
    let stored: Value = serde_json::from_str(&stored_body).expect("stored response should be JSON");
    assert_eq!(stored["id"], response_id);
    assert_eq!(stored["status"], "completed");

    drop(proxy);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_previous_response_id_rebuilds_body_with_history() {
    let backend_guard = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();

    let db = TempSqlite::new("full_flow_prev");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.yaml"))
        .expect("example config should exist");
    let yaml = yaml.replace("env_var: WEB_SEARCH_API_KEY", "value: test-key");
    let patched = patch_yaml(
        &yaml.replace("sqlite://responses.db?mode=rwc", db.url()),
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend_guard.port())]),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello"}"#),
    );
    assert_eq!(parse_status(&raw), 200, "first request should succeed");

    drop(backend_guard);

    let echo_backend = start_echo_backend();
    let patched2 = patch_yaml(
        &yaml.replace("sqlite://responses.db?mode=rwc", db.url()),
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", echo_backend.port())]),
    );
    let config2 = praxis_core::config::Config::from_yaml(&patched2).expect("second patched config should parse");
    drop(proxy);

    let proxy2 = start_proxy(&config2);

    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"What next?","previous_response_id":"resp_first"}"#,
        ),
    );
    let status2 = parse_status(&raw2);
    let body2 = parse_body(&raw2);
    assert_eq!(
        status2, 200,
        "second request with previous_response_id should succeed, body: {body2}"
    );

    let echoed: Value = serde_json::from_str(&body2).expect("echoed request body should be valid JSON");

    assert_eq!(echoed["model"], "gpt-4.1", "model should be preserved");

    let input = echoed["input"]
        .as_array()
        .expect("input should be an array after body rebuild");
    assert!(
        input.len() >= 2,
        "input should contain stored history + new message, got {input_len}",
        input_len = input.len()
    );

    let last = input.last().expect("input should not be empty");
    assert_eq!(last["content"], "What next?", "last message should be the new input");

    assert!(
        echoed.get("previous_response_id").is_none(),
        "previous_response_id should be stripped from outbound body"
    );

    drop(proxy2);
}

/// The proxy strips `previous_response_id` from the upstream request when
/// history was rehydrated, so the backend echoes `previous_response_id: null`.
/// The Responses API contract requires the caller's `previous_response_id` to
/// be echoed back, so the rehydrate filter must restore it into the
/// client-facing response (regression test for issue #932).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_previous_response_id_restored_in_client_response() {
    let backend_guard = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();

    let db = TempSqlite::new("full_flow_prev_restore");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.yaml"))
        .expect("example config should exist");
    let yaml = yaml.replace("env_var: WEB_SEARCH_API_KEY", "value: test-key");
    let patched = patch_yaml(
        &yaml.replace("sqlite://responses.db?mode=rwc", db.url()),
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend_guard.port())]),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello"}"#),
    );
    assert_eq!(parse_status(&raw), 200, "first request should succeed");

    drop(backend_guard);

    // Second turn: a fixed backend that echoes `previous_response_id: null`,
    // modeling a real provider that never saw the stripped ID.
    let backend_guard2 = Backend::fixed(SECOND_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let patched2 = patch_yaml(
        &yaml.replace("sqlite://responses.db?mode=rwc", db.url()),
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend_guard2.port())]),
    );
    let config2 = praxis_core::config::Config::from_yaml(&patched2).expect("second patched config should parse");
    drop(proxy);

    let proxy2 = start_proxy(&config2);

    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"What next?","previous_response_id":"resp_first"}"#,
        ),
    );
    let status2 = parse_status(&raw2);
    let body2 = parse_body(&raw2);
    assert_eq!(
        status2, 200,
        "second request with previous_response_id should succeed, body: {body2}"
    );

    let response: Value = serde_json::from_str(&body2).expect("client response should be valid JSON");
    assert_eq!(
        response["id"], "resp_second",
        "client should receive the backend's response resource"
    );
    assert_eq!(
        response["previous_response_id"], "resp_first",
        "client-supplied previous_response_id must be restored into the response (issue #932)"
    );

    drop(proxy2);
}

/// The streaming counterpart of the previous test: a rehydrated `stream: true`
/// turn whose backend emits an SSE stream echoing `previous_response_id: null`.
/// The rehydrate filter must restore the caller's `previous_response_id` into
/// each response-lifecycle frame as it streams, without buffering the stream
/// (regression test for issue #932, streaming half).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_previous_response_id_restored_in_streaming_response() {
    let backend_guard = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();

    let db = TempSqlite::new("full_flow_prev_restore_stream");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.yaml"))
        .expect("example config should exist");
    let yaml = yaml.replace("env_var: WEB_SEARCH_API_KEY", "value: test-key");
    let patched = patch_yaml(
        &yaml.replace("sqlite://responses.db?mode=rwc", db.url()),
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend_guard.port())]),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello"}"#),
    );
    assert_eq!(parse_status(&raw), 200, "first request should succeed");

    drop(backend_guard);

    // Second turn: a fixed backend that streams SSE lifecycle frames echoing
    // `previous_response_id: null`, modeling a real provider that never saw the
    // stripped ID.
    let backend_guard2 = Backend::fixed(SECOND_RESPONSE_SSE)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let patched2 = patch_yaml(
        &yaml.replace("sqlite://responses.db?mode=rwc", db.url()),
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend_guard2.port())]),
    );
    let config2 = praxis_core::config::Config::from_yaml(&patched2).expect("second patched config should parse");
    drop(proxy);

    let proxy2 = start_proxy(&config2);

    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"What next?","previous_response_id":"resp_first","stream":true}"#,
        ),
    );
    let status2 = parse_status(&raw2);
    let body2 = parse_body(&raw2);
    assert_eq!(
        status2, 200,
        "second streaming request with previous_response_id should succeed, raw: {raw2}"
    );

    assert!(
        body2.contains(r#""previous_response_id":"resp_first""#),
        "streamed lifecycle frames must carry the restored previous_response_id (issue #932), body: {body2}"
    );
    assert!(
        !body2.contains(r#""previous_response_id":null"#),
        "no streamed lifecycle frame should still echo previous_response_id: null, body: {body2}"
    );
    assert!(
        body2.contains(r#""id":"resp_second""#),
        "client should receive the backend's streamed response resource, body: {body2}"
    );

    drop(proxy2);
}

/// Opaque body standing in for a compressed payload: labeled `Content-Encoding`
/// but not valid JSON, so a naive restore attempt cannot parse it. The test
/// harness sends a UTF-8 string, so a real gzip byte stream cannot be modeled
/// directly; what matters for the regression is that the body is advertised as
/// encoded and is unparseable as JSON.
const ENCODED_RESPONSE_BODY: &str = "not-valid-json-opaque-compressed-payload";

/// A rehydrated turn whose backend returns a content-encoded body must pass
/// through byte-for-byte with its `Content-Encoding` intact. The rehydrate
/// filter cannot parse a compressed body to restore `previous_response_id`, so
/// it must decline the response entirely rather than strip the encoding header
/// and ship still-compressed bytes mislabeled as identity JSON (regression test
/// for the issue #932 encoded-response corruption).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_encoded_response_passes_through_untouched() {
    // Turn 1: store a first response so turn 2 rehydrates history.
    let backend_guard = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();

    let db = TempSqlite::new("full_flow_encoded_passthrough");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.yaml"))
        .expect("example config should exist");
    let yaml = yaml.replace("env_var: WEB_SEARCH_API_KEY", "value: test-key");
    let patched = patch_yaml(
        &yaml.replace("sqlite://responses.db?mode=rwc", db.url()),
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend_guard.port())]),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello"}"#),
    );
    assert_eq!(parse_status(&raw), 200, "first request should succeed");

    drop(backend_guard);

    // Turn 2: the backend advertises `Content-Encoding: gzip` over an opaque
    // body, modeling a provider that honored the client's `Accept-Encoding`.
    let backend_guard2 = Backend::fixed(ENCODED_RESPONSE_BODY)
        .header("content-type", "application/json")
        .header("content-encoding", "gzip")
        .start_with_shutdown();
    let patched2 = patch_yaml(
        &yaml.replace("sqlite://responses.db?mode=rwc", db.url()),
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend_guard2.port())]),
    );
    let config2 = praxis_core::config::Config::from_yaml(&patched2).expect("second patched config should parse");
    drop(proxy);

    let proxy2 = start_proxy(&config2);

    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"What next?","previous_response_id":"resp_first"}"#,
        ),
    );
    assert_eq!(
        parse_status(&raw2),
        200,
        "encoded second turn should still succeed, raw: {raw2}"
    );
    assert_eq!(
        parse_header(&raw2, "content-encoding").as_deref(),
        Some("gzip"),
        "Content-Encoding must be preserved: the filter must not strip the label while leaving the body encoded"
    );
    assert_eq!(
        parse_body(&raw2),
        ENCODED_RESPONSE_BODY,
        "an encoded body must pass through byte-for-byte with no rewrite attempt"
    );

    drop(proxy2);
}

/// A rehydrated turn whose backend response carries a body validator (`ETag`,
/// digest, `Last-Modified`, ...) must never ship that validator alongside a body
/// it no longer matches. Under the unified agentic gateway the IRR's
/// openai_agentic_loop is the sole finalizer: it re-serializes the buffered
/// `object: response` body to restore the cosmetic `previous_response_id` echo,
/// and in doing so it correctly DROPS the now-invalid `ETag` rather than leaving
/// a stale validator on rewritten bytes. Unrelated caching-policy headers that do
/// not describe the exact bytes (`Cache-Control`) survive. This is the same
/// stale-validator invariant the pre-IRR pipeline satisfied by declining the
/// rewrite entirely; the agentic loop satisfies it by removing the validator when
/// it takes ownership of the body (regression test for the issue #932
/// stale-validator finding: never ship a validator that no longer matches the
/// body).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_response_with_validators_drops_stale_validator_on_rewrite() {
    // Turn 1: store a first response so turn 2 rehydrates history.
    let backend_guard = Backend::fixed(FIRST_RESPONSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();

    let db = TempSqlite::new("full_flow_validators_passthrough");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.yaml"))
        .expect("example config should exist");
    let yaml = yaml.replace("env_var: WEB_SEARCH_API_KEY", "value: test-key");
    let patched = patch_yaml(
        &yaml.replace("sqlite://responses.db?mode=rwc", db.url()),
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend_guard.port())]),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello"}"#),
    );
    assert_eq!(parse_status(&raw), 200, "first request should succeed");

    drop(backend_guard);

    // Turn 2: the backend echoes `previous_response_id: null` and carries an
    // `ETag` validator plus an unrelated `Cache-Control` policy header. The
    // agentic loop finalizes the body (restoring the echo), so the ETag — which
    // described the pre-rewrite bytes — is dropped while Cache-Control survives.
    let backend_guard2 = Backend::fixed(SECOND_RESPONSE_JSON)
        .header("content-type", "application/json")
        .header("etag", "\"upstream-v1\"")
        .header("cache-control", "no-store")
        .start_with_shutdown();
    let patched2 = patch_yaml(
        &yaml.replace("sqlite://responses.db?mode=rwc", db.url()),
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend_guard2.port())]),
    );
    let config2 = praxis_core::config::Config::from_yaml(&patched2).expect("second patched config should parse");
    drop(proxy);

    let proxy2 = start_proxy(&config2);

    let raw2 = http_send(
        proxy2.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"gpt-4.1","input":"What next?","previous_response_id":"resp_first"}"#,
        ),
    );
    assert_eq!(parse_status(&raw2), 200, "second request should succeed, raw: {raw2}");

    let response: Value = serde_json::from_str(&parse_body(&raw2)).expect("client response should be JSON");
    assert_eq!(
        response["previous_response_id"],
        json!("resp_first"),
        "the agentic loop finalizes the body and restores the previous_response_id echo"
    );
    assert_eq!(
        parse_header(&raw2, "etag").as_deref(),
        None,
        "the ETag validator must be dropped when the loop re-serializes the body: a validator that no longer matches the shipped bytes must never survive the rewrite (issue #932)"
    );
    assert_eq!(
        parse_header(&raw2, "cache-control").as_deref(),
        Some("no-store"),
        "a caching-policy header does not describe the exact bytes and must survive the rewrite"
    );

    drop(proxy2);
}

/// Bound a stalled opening handshake so the integration suite cannot hang.
#[tokio::test]
async fn websocket_handshake_timeout_is_bounded() {
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let port = listener.local_addr().unwrap().port();
    let stalled_server = tokio::spawn(async move {
        let (_stream, _) = listener.accept().await.unwrap();
        tokio::time::sleep(Duration::from_secs(1)).await;
    });

    let error =
        connect_websocket_with_timeout(format!("ws://127.0.0.1:{port}/v1/responses"), Duration::from_millis(25))
            .await
            .expect_err("stalled WebSocket handshake should time out");

    assert!(
        matches!(&error, Error::Io(error) if error.kind() == std::io::ErrorKind::TimedOut),
        "expected timed-out I/O error, got {error:?}"
    );
    stalled_server.abort();
}

/// Preserve handshake metadata, ordered text frames, and the close frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_websocket_upgrade_preserves_handshake_and_ordered_text() {
    let first = r#"{"type":"response.created","sequence_number":0}"#;
    let second = r#"{"type":"response.output_text.delta","sequence_number":1,"delta":"PONG"}"#;
    let mut backend = start_scripted_websocket_backend(vec![
        WsServerAction::Text(first.to_owned()),
        WsServerAction::Text(second.to_owned()),
        WsServerAction::Close {
            code: 1000,
            reason: "complete".to_owned(),
        },
    ])
    .await;
    let proxy_port = free_port();
    let (config, _db) = ws_full_flow_config(
        "websocket_upgrade",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let _proxy = start_proxy(&config);

    let mut request = format!("ws://127.0.0.1:{proxy_port}/v1/responses")
        .into_client_request()
        .unwrap();
    request
        .headers_mut()
        .insert(http::header::AUTHORIZATION, "Bearer test-token".parse().unwrap());
    let (mut socket, response) = connect_websocket(request)
        .await
        .expect("WebSocket handshake should succeed");
    assert_eq!(
        response.status(),
        http::StatusCode::SWITCHING_PROTOCOLS,
        "the full-flow backend should accept the opening handshake"
    );

    let create = r#"{"type":"response.create","response":{"input":"PING"}}"#;
    socket.send(Message::Text(create.into())).await.unwrap();
    assert_eq!(
        next_ws_message(&mut socket).await.into_text().unwrap(),
        first,
        "the first server frame should preserve its payload and order"
    );
    assert_eq!(
        next_ws_message(&mut socket).await.into_text().unwrap(),
        second,
        "the second server frame should preserve its payload and order"
    );
    let close = next_ws_message(&mut socket).await;
    let Message::Close(Some(frame)) = close else {
        panic!("expected close frame, got {close:?}");
    };
    assert_eq!(
        u16::from(frame.code),
        1000,
        "the close status should pass through unchanged"
    );
    assert_eq!(
        frame.reason, "complete",
        "the close reason should pass through unchanged"
    );

    let handshake = next_backend_event(&mut backend).await;
    let WsBackendEvent::Handshake { headers, method, path } = handshake else {
        panic!("expected handshake event, got {handshake:?}");
    };
    assert_eq!(method, http::Method::GET, "the backend should receive the opening GET");
    assert_eq!(
        path, "/v1/responses",
        "the backend should receive the Responses endpoint"
    );
    assert_eq!(
        headers.get(http::header::AUTHORIZATION).unwrap(),
        "Bearer test-token",
        "the authorization header should reach the backend"
    );
    assert_eq!(
        next_backend_event(&mut backend).await,
        WsBackendEvent::ClientMessage(CapturedWsMessage::Text(create.to_owned())),
        "the client text frame should pass through unchanged"
    );
}

/// Preserve arbitrary binary payloads in both tunnel directions.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_websocket_preserves_binary_frames_bidirectionally() {
    let server_payload = bytes::Bytes::from_static(&[0x00, 0x7F, 0x80, 0xFF]);
    let mut backend = start_scripted_websocket_backend(vec![WsServerAction::Binary(server_payload.clone())]).await;
    let proxy_port = free_port();
    let (config, _db) = ws_full_flow_config(
        "websocket_binary",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let _proxy = start_proxy(&config);
    let url = format!("ws://127.0.0.1:{proxy_port}/v1/responses");
    let (mut socket, _) = connect_websocket(url)
        .await
        .expect("binary-frame WebSocket handshake should succeed");
    let client_payload = bytes::Bytes::from_static(&[0xFF, 0x80, 0x7F, 0x00]);

    socket
        .send(Message::Binary(client_payload.clone()))
        .await
        .expect("client binary frame should be sent");

    assert_eq!(
        next_ws_message(&mut socket).await,
        Message::Binary(server_payload),
        "server binary payload should pass through unchanged"
    );
    let handshake = next_backend_event(&mut backend).await;
    assert!(
        matches!(handshake, WsBackendEvent::Handshake { .. }),
        "backend should observe the WebSocket handshake before data frames"
    );
    assert_eq!(
        next_backend_event(&mut backend).await,
        WsBackendEvent::ClientMessage(CapturedWsMessage::Binary(client_payload)),
        "client binary payload should pass through unchanged"
    );
}

/// Keep an idle upgraded connection alive while relaying control frames.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_websocket_survives_idle_and_relays_ping_pong() {
    let mut backend = start_scripted_websocket_backend(vec![
        WsServerAction::Ping(vec![7, 8, 9].into()),
        WsServerAction::Delay(Duration::from_millis(750)),
        WsServerAction::Text("after-idle".to_owned()),
    ])
    .await;
    let proxy_port = free_port();
    let (config, _db) = ws_full_flow_config(
        "websocket_idle",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let _proxy = start_proxy(&config);
    let url = format!("ws://127.0.0.1:{proxy_port}/v1/responses");
    let (mut socket, _) = connect_websocket(url).await.unwrap();

    socket.send(Message::Text("start".into())).await.unwrap();
    assert_eq!(
        next_ws_message(&mut socket).await,
        Message::Ping(vec![7, 8, 9].into()),
        "the server ping should pass through unchanged"
    );
    socket.flush().await.unwrap();
    let after_idle = tokio::time::timeout(Duration::from_secs(5), socket.next())
        .await
        .expect("connection should remain alive during the idle window")
        .unwrap()
        .unwrap();
    assert_eq!(
        after_idle.into_text().unwrap(),
        "after-idle",
        "the connection should carry data after the idle interval"
    );

    let mut saw_pong = false;
    for _ in 0..3 {
        if let WsBackendEvent::ClientMessage(CapturedWsMessage::Pong(payload)) = next_backend_event(&mut backend).await
            && payload == bytes::Bytes::from_static(&[7, 8, 9])
        {
            saw_pong = true;
            break;
        }
    }
    assert!(saw_pong, "backend should receive the client's automatic pong");

    socket
        .send(Message::Close(Some(CloseFrame {
            code: CloseCode::Away,
            reason: "client done".into(),
        })))
        .await
        .unwrap();
    let close = next_backend_event(&mut backend).await;
    assert_eq!(
        close,
        WsBackendEvent::ClientMessage(CapturedWsMessage::Close {
            code: Some(1001),
            reason: Some("client done".to_owned()),
        }),
        "the client close frame should pass through unchanged"
    );
}

/// Propagate an abrupt upstream disconnect within the test timeout.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_websocket_early_backend_disconnect_is_bounded() {
    let backend = start_scripted_websocket_backend(vec![WsServerAction::Disconnect]).await;
    let proxy_port = free_port();
    let (config, _db) = ws_full_flow_config(
        "websocket_disconnect",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let _proxy = start_proxy(&config);
    let url = format!("ws://127.0.0.1:{proxy_port}/v1/responses");
    let (mut socket, _) = connect_websocket(&url).await.unwrap();

    socket.send(Message::Text("disconnect".into())).await.unwrap();
    let ended = tokio::time::timeout(Duration::from_secs(5), socket.next())
        .await
        .expect("early backend disconnect should propagate promptly");
    assert!(
        ended.is_none() || ended.is_some_and(|result| result.is_err()),
        "disconnect should end the stream without a successful data message"
    );

    let (second, response) = connect_websocket(&url)
        .await
        .expect("backend listener should remain healthy");
    assert_eq!(
        response.status(),
        http::StatusCode::SWITCHING_PROTOCOLS,
        "an abrupt connection must not terminate the backend listener"
    );
    drop(second);
}

/// Preserve an upstream HTTP rejection instead of entering tunnel mode.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_websocket_non_101_backend_response_remains_http() {
    let backend = Backend::status(426, "upgrade rejected").start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = ws_full_flow_config(
        "websocket_non_101",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", backend.port())]),
    );
    let _proxy = start_proxy(&config);
    let raw = http_send(
        &format!("127.0.0.1:{proxy_port}"),
        "GET /v1/responses HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         x-auth-tenant: integration-tenant\r\n\
         x-auth-user: integration-user\r\n\
         Connection: Upgrade\r\n\
         Upgrade: websocket\r\n\
         Sec-WebSocket-Version: 13\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
         \r\n",
    );
    assert_eq!(
        parse_status(&raw),
        http::StatusCode::UPGRADE_REQUIRED.as_u16(),
        "the upstream non-101 status should be forwarded unchanged"
    );
    assert_eq!(
        parse_body(&raw),
        "upgrade rejected",
        "the upstream body should be forwarded unchanged"
    );
}

/// WebSocket handshakes reach the inference backend through the
/// non-IRR pipeline variant (IRR buffers all responses and cannot
/// handle 101 upgrades).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn full_flow_websocket_handshake_reaches_inference_backend() {
    let ws_backend = start_scripted_websocket_backend(vec![WsServerAction::Text("hello".to_owned())]).await;
    let proxy_port = free_port();
    let (config, _db) = ws_full_flow_config(
        "websocket_routing",
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", ws_backend.port())]),
    );
    let _proxy = start_proxy(&config);

    let url = format!("ws://127.0.0.1:{proxy_port}/v1/responses");
    let (mut socket, response) = connect_websocket(url).await.expect("handshake should succeed");
    assert_eq!(
        response.status(),
        http::StatusCode::SWITCHING_PROTOCOLS,
        "the handshake should reach the inference backend"
    );
    socket.send(Message::Text("start".into())).await.unwrap();
    assert_eq!(
        next_ws_message(&mut socket).await.into_text().unwrap(),
        "hello",
        "the backend response should be relayed to the client"
    );
}

#[test]
fn full_flow_agentic_single_pass_completes() {
    let backend =
        start_backend_with_shutdown(r#"{"id":"resp_1","object":"response","status":"completed","output":[]}"#);
    let proxy_port = free_port();
    let (config, _db) = load_full_flow_agentic_config(proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello"}"#),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "single-pass request through IRR should succeed"
    );
}

#[test]
fn full_flow_agentic_web_search_result_passes_guardrail_before_reentry() {
    let first_model_response = json!({
        "id": "resp_web_search",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "web_search_call",
            "id": "ws_full_flow",
            "status": "completed",
            "action": {"type": "search", "query": "Praxis proxy"}
        }],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    });
    let final_model_response = json!({
        "id": "resp_web_search_final",
        "object": "response",
        "status": "completed",
        "output": [{
            "id": "msg_web_search_final",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Praxis is a proxy.", "annotations": []}]
        }],
        "usage": {"input_tokens": 20, "output_tokens": 7, "total_tokens": 27}
    });
    let model = StatefulCapturingBackend::new(vec![
        (200, first_model_response.to_string()),
        (200, final_model_response.to_string()),
    ])
    .start_with_shutdown();
    let search = StatefulCapturingBackend::new(vec![(
        200,
        json!({
            "web": {"results": [{
                "title": "Praxis proxy",
                "url": "https://praxis-proxy.github.io/",
                "description": "A secure programmable proxy."
            }]}
        })
        .to_string(),
    )])
    .start_with_shutdown();
    let nemo = StatefulCapturingBackend::new(vec![(200, r#"{"status":"passed","content":"safe"}"#.to_owned())])
        .start_with_shutdown();

    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_agentic_web_search_guardrail");
    let path = example_config_path("openai/responses/full-flow-agentic.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let yaml = yaml.replace("sqlite://responses.db?mode=rwc", db.url()).replace(
        "env_var: WEB_SEARCH_API_KEY",
        &format!(
            "value: test-key\n                base_url: http://127.0.0.1:{}",
            search.port()
        ),
    );
    let patched = patch_yaml(
        &yaml,
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", model.port()), ("127.0.0.1:3003", nemo.port())]),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let request = json!({
        "model": "gpt-4.1",
        "input": "Search for Praxis proxy",
        "tools": [{"type": "web_search_preview"}]
    });
    let request = json_post("/v1/responses", &request.to_string()).replacen(
        "Content-Type: application/json",
        "x-user-brave-key: test-key\r\nContent-Type: application/json",
        1,
    );
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "web-search round trip failed: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("response should be JSON");
    assert_eq!(response["id"], "resp_web_search_final");
    assert_eq!(
        model.requests().len(),
        2,
        "a passing web-search result should reach inference round two"
    );
    let second_input = serde_json::from_str::<Value>(&model.requests()[1].body).expect("second inference JSON");
    assert!(
        second_input["input"]
            .as_array()
            .is_some_and(|items| items.iter().any(|item| {
                item["type"] == "function_call_output"
                    && item["output"]
                        .as_str()
                        .is_some_and(|output| output.contains("praxis-proxy.github.io"))
            })),
        "the checked web-search result should reach inference round two: {second_input:#}"
    );

    let search_requests = search.requests();
    assert_eq!(search_requests.len(), 1, "the web-search dispatcher should run once");
    assert_eq!(
        nemo.requests().len(),
        1,
        "NeMo should check the new web-search result once"
    );
    let check: Value = serde_json::from_str(&nemo.requests()[0].body).expect("NeMo request JSON");
    assert!(
        check["messages"][0]["content"]
            .as_str()
            .is_some_and(|content| content.contains("praxis-proxy.github.io")),
        "NeMo should receive the newly produced web-search result: {check:#}"
    );
}

#[test]
fn full_flow_agentic_web_search_enforces_domain_filters() {
    // Regression for issue #1768: the provider returns one result outside the
    // client's `filters.allowed_domains` and one on a blocked subdomain. Neither
    // may reach the guardrail, the second inference round, or the public
    // `action.sources`.
    let first_model_response = json!({
        "id": "resp_web_search_domains",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "web_search_call",
            "id": "ws_full_flow_domains",
            "status": "completed",
            "action": {"type": "search", "query": "Praxis proxy"}
        }],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    });
    let final_model_response = json!({
        "id": "resp_web_search_domains_final",
        "object": "response",
        "status": "completed",
        "output": [{
            "id": "msg_web_search_domains_final",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Praxis is a proxy.", "annotations": []}]
        }],
        "usage": {"input_tokens": 20, "output_tokens": 7, "total_tokens": 27}
    });
    let model = StatefulCapturingBackend::new(vec![
        (200, first_model_response.to_string()),
        (200, final_model_response.to_string()),
    ])
    .start_with_shutdown();
    let search = StatefulCapturingBackend::new(vec![(
        200,
        json!({
            "web": {"results": [
                {"title": "Outside", "url": "https://outside.example/result", "description": "Disallowed."},
                {"title": "Blocked", "url": "https://docs.praxis-proxy.github.io/private", "description": "Blocked."},
                {"title": "Praxis proxy", "url": "https://praxis-proxy.github.io/", "description": "Allowed."}
            ]}
        })
        .to_string(),
    )])
    .start_with_shutdown();
    let nemo = StatefulCapturingBackend::new(vec![(200, r#"{"status":"passed","content":"safe"}"#.to_owned())])
        .start_with_shutdown();

    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_agentic_web_search_domains");
    let path = example_config_path("openai/responses/full-flow-agentic.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let yaml = yaml.replace("sqlite://responses.db?mode=rwc", db.url()).replace(
        "env_var: WEB_SEARCH_API_KEY",
        &format!(
            "value: test-key\n                base_url: http://127.0.0.1:{}",
            search.port()
        ),
    );
    let patched = patch_yaml(
        &yaml,
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", model.port()), ("127.0.0.1:3003", nemo.port())]),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let request = json!({
        "model": "gpt-4.1",
        "input": "Search for Praxis proxy",
        "include": ["web_search_call.action.sources"],
        "tools": [{"type": "web_search", "filters": {
            "allowed_domains": ["github.io"],
            "blocked_domains": ["docs.praxis-proxy.github.io"],
        }}]
    });
    let request = json_post("/v1/responses", &request.to_string()).replacen(
        "Content-Type: application/json",
        "x-user-brave-key: test-key\r\nContent-Type: application/json",
        1,
    );
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "web-search round trip failed: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("response should be JSON");
    let sources: Vec<&str> = response["output"]
        .as_array()
        .and_then(|output| output.iter().find(|item| item["type"] == "web_search_call"))
        .and_then(|call| call["action"]["sources"].as_array())
        .expect("web_search_call should carry included sources")
        .iter()
        .filter_map(|source| source["url"].as_str())
        .collect();
    assert_eq!(
        sources,
        ["https://praxis-proxy.github.io/"],
        "only permitted results may be public sources: {response:#}"
    );
    assert_eq!(search.requests().len(), 1, "the web-search dispatcher should run once");
    let model_requests = model.requests();
    assert_eq!(model_requests.len(), 2, "the filtered result should reach round two");
    // Assert on the tool output rather than the whole body: round two echoes the
    // client's `tools`, whose filters name the domains the results must not have.
    let second_input = serde_json::from_str::<Value>(&model_requests[1].body).expect("second inference JSON");
    let tool_outputs: Vec<&str> = second_input["input"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter(|item| item["type"] == "function_call_output")
                .filter_map(|item| item["output"].as_str())
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(
        tool_outputs.len(),
        1,
        "round two should carry one web-search tool output: {second_input:#}"
    );
    assert!(
        tool_outputs[0].contains("https://praxis-proxy.github.io/"),
        "the permitted result should reach inference round two: {second_input:#}"
    );
    let nemo_requests = nemo.requests();
    assert_eq!(nemo_requests.len(), 1, "NeMo should check the web-search result once");
    let check: Value = serde_json::from_str(&nemo_requests[0].body).expect("NeMo request JSON");
    let checked = check["messages"][0]["content"].as_str().unwrap_or_default();
    assert!(
        checked.contains("https://praxis-proxy.github.io/"),
        "NeMo should receive the permitted result: {check:#}"
    );
    for rejected in [
        "https://outside.example/result",
        "https://docs.praxis-proxy.github.io/private",
    ] {
        assert!(
            !tool_outputs[0].contains(rejected),
            "a filtered result ({rejected}) must not reach inference round two: {second_input:#}"
        );
        assert!(
            !checked.contains(rejected),
            "a filtered result ({rejected}) must not reach the guardrail: {check:#}"
        );
    }
}

#[test]
fn full_flow_agentic_file_search_round_trip() {
    let first_model_response = json!({
        "id": "resp_search",
        "object": "response",
        "status": "completed",
        "output": [{
            "id": "fs_1",
            "type": "file_search_call",
            "status": "searching",
            "queries": ["What were the Q4 results?"]
        }],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    });
    let final_model_response = json!({
        "id": "resp_final",
        "object": "response",
        "status": "completed",
        "output": [{
            "id": "msg_final",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{
                "type": "output_text",
                "text": "Q4 revenue was $42 million <|file-q4|>",
                "annotations": []
            }]
        }],
        "usage": {"input_tokens": 20, "output_tokens": 7, "total_tokens": 27}
    });
    let model = StatefulCapturingBackend::new(vec![
        (200, first_model_response.to_string()),
        (200, final_model_response.to_string()),
    ])
    .start_with_shutdown();
    let search_response = json!({
        "data": [{
            "file_id": "file-q4",
            "filename": "q4-results.txt",
            "score": 0.99,
            "content": [{"type": "text", "text": "Q4 revenue was $42 million."}],
            "attributes": null
        }]
    });
    let search = StatefulCapturingBackend::new(vec![(200, search_response.to_string())]).start_with_shutdown();
    let nemo = StatefulCapturingBackend::new(vec![(200, r#"{"status":"passed","content":"safe"}"#.to_owned())])
        .start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_full_flow_agentic_config(
        proxy_port,
        &HashMap::from([
            ("127.0.0.1:3001", model.port()),
            ("127.0.0.1:3002", search.port()),
            ("127.0.0.1:3003", nemo.port()),
        ]),
    );
    let proxy = start_proxy(&config);

    let request = json!({
        "model": "gpt-4.1",
        "input": "What do the documents say about Q4?",
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_q4"]}]
    });
    let request = json_post("/v1/responses", &request.to_string()).replacen(
        "Content-Type: application/json",
        "Authorization: Bearer search-key\r\nContent-Type: application/json",
        1,
    );
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "file search round trip failed: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("response should be JSON");
    assert_eq!(response["id"], "resp_final");
    assert_eq!(response["output"][0]["type"], "file_search_call");
    assert_eq!(response["output"][0]["status"], "completed");
    assert_eq!(response["output"][1]["type"], "message");
    assert_eq!(
        model.requests().len(),
        2,
        "a passing file-search result should reach inference round two"
    );

    let checks = nemo.requests();
    assert_eq!(checks.len(), 1, "the local file-search result should be checked once");
    assert_eq!(checks[0].uri, "/v1/checks");
    let check: Value = serde_json::from_str(&checks[0].body).expect("NeMo request should contain JSON");
    assert_eq!(check["messages"][0]["role"], "user");
    assert!(
        check["messages"][0]["content"]
            .as_str()
            .is_some_and(|content| content.contains("Q4 revenue was $42 million")),
        "NeMo should receive the newly produced file-search result: {check:#}"
    );

    for request in model.requests() {
        let headers = request.headers.to_lowercase();
        assert!(
            headers.contains("authorization: bearer search-key"),
            "every inference round should retain client authorization: {headers}"
        );
        assert!(
            !headers.contains("x-tenant-id:") && !headers.contains("x-user-id:"),
            "the projected identity is for hosted-tool callouts, not inference: {headers}"
        );
        assert!(
            !headers.contains("x-auth-tenant:") && !headers.contains("x-auth-user:"),
            "raw ingress identity must not cross the IRR boundary: {headers}"
        );
    }

    let search_requests = search.requests();
    let search_callouts: Vec<_> = search_requests.iter().filter(|r| r.method == "POST").collect();
    assert_eq!(search_callouts.len(), 1, "expected one vector store callout");
    assert!(
        search_callouts[0]
            .headers
            .to_lowercase()
            .contains("authorization: bearer integration-ogx-key"),
        "vector store callout should use the scoped OGX credential: {}",
        search_callouts[0].headers,
    );
    // The vector-store callout carries no forward_headers, so x-tenant-id /
    // x-user-id can only originate from the outbound chain's
    // project_state_owner_headers re-projecting the trusted StateOwner. Their
    // presence is therefore a positive witness that the outbound chain ran.
    let headers = search_callouts[0].headers.to_lowercase();
    assert!(
        headers.contains("x-tenant-id: integration-tenant"),
        "vector store callout should receive the projected tenant: {headers}"
    );
    assert!(
        headers.contains("x-user-id: integration-user"),
        "vector store callout should receive the projected subject: {headers}"
    );
    assert!(
        !headers.contains("x-auth-tenant:") && !headers.contains("x-auth-user:"),
        "raw ingress identity must not cross the callout boundary: {headers}"
    );
}

#[test]
fn full_flow_agentic_without_tools_passthrough() {
    let response = r#"{"id":"resp_456","object":"response","output":[{"id":"msg_456","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hello","annotations":[]}]}]}"#;
    let backend = start_backend_with_shutdown(response);
    let proxy_port = free_port();
    let (config, _db) = load_full_flow_agentic_config(proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", r#"{"model":"gpt-4.1","input":"Hello"}"#),
    );

    assert_eq!(parse_status(&raw), 200, "request failed: {raw}");
    assert_eq!(parse_body(&raw), response, "request without tools should pass through");
}

#[test]
fn full_flow_agentic_non_responses_path_bypasses_irr() {
    // A GET /v1/prompts request is not a classified `POST /v1/responses`
    // create, so the carrier's `unless` gate does not skip it: it runs the
    // bypass branch, whose router maps /v1/prompts to the prompts-api cluster
    // (127.0.0.1:9998) and rejoins at `terminal`, forwarding directly upstream.
    // Mapping that cluster to a live backend proves the B-shaped gateway routes
    // dedicated-service traffic around the IRR rather than into it.
    let backend = start_backend_with_shutdown(r#"{"object":"list","data":[]}"#);
    let proxy_port = free_port();
    let (config, _db) = load_full_flow_agentic_config(proxy_port, &HashMap::from([("127.0.0.1:9998", backend.port())]));
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &authenticated_request("GET /v1/prompts HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "the prompts-api path should bypass the IRR and reach the prompts backend: {raw}"
    );
    assert_eq!(
        parse_body(&raw),
        r#"{"object":"list","data":[]}"#,
        "the bypass branch should forward the prompts backend response verbatim"
    );
}

/// Flatten every filter the gateway listener composes, in the listener's
/// declared chain order, into one owned sequence. Tests that check filter order across
/// the binding boundary need the composed sequence.
fn flatten_listener_pipeline(config: &serde_yaml::Value) -> Vec<serde_yaml::Value> {
    let chains = config["filter_chains"]
        .as_sequence()
        .expect("config should declare filter_chains");
    config["listeners"][0]["filter_chains"]
        .as_sequence()
        .expect("listener should declare filter_chains")
        .iter()
        .flat_map(|name| {
            let name = name.as_str().expect("chain name should be a string");
            let chain = chains
                .iter()
                .find(|chain| chain["name"].as_str() == Some(name))
                .unwrap_or_else(|| panic!("listener references unknown chain '{name}'"));
            chain["filters"].as_sequence().cloned().unwrap_or_default()
        })
        .collect()
}

#[test]
fn full_flow_agentic_irr_step_contains_all_hosted_tool_dispatchers() {
    // The agentic IRR must execute every hosted tool the loop owner can
    // assign: file_search, web_search, and MCP. Guard the inference step's
    // filter set so a future edit cannot silently drop a dispatcher and leave
    // the loop owner assigning calls no filter will execute.
    let path = example_config_path("openai/responses/full-flow-agentic.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let config: serde_yaml::Value = serde_yaml::from_str(&yaml).expect("config should be valid YAML");
    let pipeline = flatten_listener_pipeline(&config);
    let irr = pipeline
        .iter()
        .find(|filter| filter["filter"].as_str() == Some("iterative_request_router"))
        .expect("config should contain an iterative_request_router");
    let step_filters: Vec<&str> = irr["steps"][0]["filters"]
        .as_sequence()
        .expect("IRR step should contain filters")
        .iter()
        .filter_map(|filter| filter["filter"].as_str())
        .collect();

    for dispatcher in [
        "openai_web_search_dispatch",
        "openai_mcp_connector",
        "openai_file_search_dispatch",
        "openai_agentic_loop",
    ] {
        assert!(
            step_filters.contains(&dispatcher),
            "IRR inference step must contain {dispatcher}, found: {step_filters:?}"
        );
    }
}

#[test]
fn full_flow_agentic_establishes_scoped_callout_credentials_before_irr() {
    let path = example_config_path("openai/responses/full-flow-agentic.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let config: serde_yaml::Value = serde_yaml::from_str(&yaml).expect("config should be valid YAML");
    let outer_filters = flatten_listener_pipeline(&config);
    let credentials_index = outer_filters
        .iter()
        .position(|filter| filter["filter"].as_str() == Some("callout_credentials"))
        .expect("full-flow must establish callout credentials");
    let irr_index = outer_filters
        .iter()
        .position(|filter| filter["filter"].as_str() == Some("iterative_request_router"))
        .expect("full-flow must contain an iterative request router");
    assert!(
        credentials_index < irr_index,
        "callout_credentials must capture and strip ingress secrets before IRR"
    );
    let credentials = outer_filters[credentials_index]["credentials"]
        .as_sequence()
        .expect("callout_credentials must declare slots");
    let assertions = outer_filters[credentials_index]["assertions"]
        .as_sequence()
        .expect("callout_credentials must declare typed assertion slots");
    let credential = credentials
        .iter()
        .find(|credential| credential["slot"].as_str() == Some("brave_search"))
        .expect("web-search slot must be declared");
    assert_eq!(
        credential["slot"].as_str(),
        Some("brave_search"),
        "the outer filter must establish the slot consumed by web search"
    );
    assert_eq!(
        credential["source_header"].as_str(),
        Some("x-user-brave-key"),
        "the example must name its trusted ingress source explicitly"
    );
    let mcp_credential = credentials
        .iter()
        .find(|credential| credential["slot"].as_str() == Some("mcp_gateway"))
        .expect("MCP gateway slot must be declared");
    assert_eq!(mcp_credential["slot"].as_str(), Some("mcp_gateway"));
    assert_eq!(mcp_credential["source_header"].as_str(), Some("x-user-mcp-key"));
    let mcp_assertion = assertions
        .iter()
        .find(|assertion| assertion["slot"].as_str() == Some("mcp_gateway"))
        .expect("MCP gateway assertion slot must be declared");
    assert_eq!(mcp_assertion["source_header"].as_str(), Some("x-mcp-authorized"));
    assert!(
        outer_filters
            .iter()
            .all(|filter| filter["filter"].as_str() != Some("callout_authorization")),
        "the centralized callout_credentials filter must own all secret establishment"
    );

    let web_search = outer_filters[irr_index]["steps"][0]["filters"]
        .as_sequence()
        .expect("IRR inference step should contain filters")
        .iter()
        .find(|filter| filter["filter"].as_str() == Some("openai_web_search_dispatch"))
        .expect("IRR inference step should contain openai_web_search_dispatch");
    assert_eq!(
        web_search["user_credential"].as_str(),
        Some("brave_search"),
        "web search must explicitly consume the established per-user slot"
    );

    let ogx = credentials
        .iter()
        .find(|credential| credential["slot"].as_str() == Some("ogx_files"))
        .expect("OGX slot must be declared");
    assert_eq!(ogx["source_header"].as_str(), Some("x-user-ogx-key"));
    let file_resolve = outer_filters
        .iter()
        .find(|filter| filter["filter"].as_str() == Some("openai_file_resolve"))
        .expect("full-flow must contain openai_file_resolve");
    assert_eq!(file_resolve["user_credential"].as_str(), Some("ogx_files"));
    let file_search = outer_filters[irr_index]["steps"][0]["filters"]
        .as_sequence()
        .expect("IRR inference step should contain filters")
        .iter()
        .find(|filter| filter["filter"].as_str() == Some("openai_file_search_dispatch"))
        .expect("IRR inference step should contain openai_file_search_dispatch");
    assert_eq!(file_search["user_credential"].as_str(), Some("ogx_files"));

    let mcp_dispatch = outer_filters[irr_index]["steps"][0]["filters"]
        .as_sequence()
        .expect("IRR inference step should contain filters")
        .iter()
        .find(|filter| filter["filter"].as_str() == Some("openai_mcp_connector"))
        .expect("IRR inference step should contain openai_mcp_connector");
    assert_eq!(mcp_dispatch["user_credential"].as_str(), Some("mcp_gateway"));
    assert_eq!(mcp_dispatch["authorization_assertion"].as_str(), Some("mcp_gateway"));
    assert_eq!(mcp_dispatch["require_connector"].as_bool(), Some(true));
}

/// Through the broker, each MCP server receives the caller's bearer, the
/// trusted assertion exactly once, and the projected tenant and subject on
/// every exchange it sees, and only the named tool's server gets the call; spoofed copies from the client never arrive,
/// and the inference backend receives no MCP credential.
#[test]
fn full_flow_mcp_broker_forwards_caller_context_to_the_server_only() {
    let model = StatefulCapturingBackend::new(vec![(200, mcp_function_call_round()), (200, mcp_final_round())])
        .start_with_shutdown();
    let mcp = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let clock = start_clock_mcp_server();
    let nemo = start_backend_with_shutdown(r#"{"status":"passed","content":"safe"}"#);
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_mcp_broker_context");
    let config = load_full_flow_config_with_db(
        proxy_port,
        &db,
        &HashMap::from([
            ("127.0.0.1:3001", model.port()),
            ("127.0.0.1:8001", mcp.port()),
            ("127.0.0.1:8002", clock.port()),
            ("127.0.0.1:3003", nemo.port()),
        ]),
    );
    let proxy = start_proxy(&config);

    // The client tries to supply its own assertion and identity on the MCP
    // tool entry and on the ingress request.
    let request = json!({
        "model": "gpt-4.1",
        "input": "What is the weather in SF?",
        "tools": [{
            "type": "mcp",
            "server_label": "weather",
            "connector_id": "trusted-mcp",
            "allowed_tools": ["weather_get_weather"],
            "require_approval": "never",
            "headers": {
                "x-mcp-authorized": SPOOFED,
                "x-tenant-id": SPOOFED,
                "x-user-id": SPOOFED
            }
        }]
    });
    let raw = json_post_with_mcp_context("/v1/responses", &request.to_string(), MCP_CREDENTIAL, MCP_ASSERTION)
        .replacen(
            "\r\n\r\n",
            &format!("\r\nx-tenant-id: {SPOOFED}\r\nx-user-id: {SPOOFED}\r\n\r\n"),
            1,
        );
    let raw = http_send(proxy.addr(), &raw);
    assert_eq!(parse_status(&raw), 200, "broker round trip should succeed: {raw}");
    assert!(
        parse_body(&raw).contains("mock result for get_weather"),
        "the server result reaches the response: {raw}"
    );

    let mut requests = mcp.received_requests();
    for method in ["initialize", "tools/list", "tools/call"] {
        assert!(
            requests
                .iter()
                .any(|request| request.json_rpc_method.as_deref() == Some(method)),
            "the weather server should receive {method}"
        );
    }
    let clock_requests = clock.received_requests();
    assert!(
        clock_requests
            .iter()
            .any(|request| request.json_rpc_method.as_deref() == Some("tools/list")),
        "the clock server is discovered too"
    );
    assert_eq!(clock.method_count("tools/call"), 0, "the call goes to one server");
    requests.extend(clock_requests);
    for request in requests.iter().filter(|request| request.json_rpc_method.is_some()) {
        let method = request.json_rpc_method.as_deref().unwrap_or_default();
        for (name, expected) in [
            ("authorization", format!("Bearer {MCP_CREDENTIAL}")),
            ("x-mcp-authorized", MCP_ASSERTION.to_owned()),
            ("x-tenant-id", TEST_TENANT.to_owned()),
            ("x-user-id", TEST_SUBJECT.to_owned()),
        ] {
            assert_eq!(
                header_values(&request.headers, name),
                [expected.as_str()],
                "{method} should carry exactly one trusted {name}"
            );
        }
    }
    assert_eq!(mcp.tool_call_count("get_weather"), 1);
    assert!(
        requests
            .iter()
            .all(|request| request.headers.iter().all(|(_, value)| !value.contains(SPOOFED))),
        "no spoofed value reaches the MCP server"
    );

    let model_requests = model.requests();
    assert_eq!(model_requests.len(), 2, "the tool result re-enters inference");
    for request in model_requests {
        let headers = request.headers.to_lowercase();
        // Name each value instead of printing it in the failure message.
        for (label, value) in [
            ("the MCP credential", MCP_CREDENTIAL),
            ("the MCP assertion", MCP_ASSERTION),
            ("a spoofed value", SPOOFED),
        ] {
            assert!(
                !headers.contains(&value.to_lowercase()) && !request.body.contains(value),
                "the inference backend must not receive {label}"
            );
        }
        // The client's own Authorization may reach inference; the MCP bearer
        // is covered by the value check above.
        for name in ["x-mcp-authorized", "x-tenant-id", "x-user-id"] {
            assert!(
                !headers.contains(&format!("\n{name}:")) && !headers.starts_with(&format!("{name}:")),
                "the inference backend must not receive {name}: {headers}"
            );
        }
    }
}

/// The shipped policy (`openai/responses/full-flow-agentic.ppe.yaml`) denies
/// `weather_delete_forecast`, a tool the broker discovers; the call fails before it
/// reaches the MCP server.
#[test]
fn full_flow_mcp_policy_denies_broker_tool() {
    let policy = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.ppe.yaml"))
        .expect("policy document should exist");
    assert!(
        policy.contains("tool: weather_delete_forecast"),
        "the test relies on the policy naming weather_delete_forecast"
    );
    let model = StatefulCapturingBackend::new(vec![
        (
            200,
            mcp_function_call_round().replace("weather__weather_get_weather", "weather__weather_delete_forecast"),
        ),
        (200, mcp_final_round()),
    ])
    .start_with_shutdown();
    let mcp = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        tools: vec![
            McpToolFixture::new("get_weather"),
            McpToolFixture::new("delete_forecast"),
        ],
        ..McpMockConfig::default()
    });
    let clock = start_clock_mcp_server();
    let nemo = start_backend_with_shutdown(r#"{"status":"passed","content":"safe"}"#);
    let db = TempSqlite::new("full_flow_mcp_policy_deny");
    let config = load_full_flow_config_with_db(
        free_port(),
        &db,
        &HashMap::from([
            ("127.0.0.1:3001", model.port()),
            ("127.0.0.1:8001", mcp.port()),
            ("127.0.0.1:8002", clock.port()),
            ("127.0.0.1:3003", nemo.port()),
        ]),
    );
    let proxy = start_proxy(&config);

    let request = json!({
        "model": "gpt-4.1",
        "input": "Delete the SF forecast.",
        "tools": [{
            "type": "mcp",
            "server_label": "weather",
            "connector_id": "trusted-mcp",
            "require_approval": "never"
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post_with_mcp_context("/v1/responses", &request.to_string(), MCP_CREDENTIAL, MCP_ASSERTION),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "a denied tool is a tool error, not a request error: {raw}"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("response should be JSON");
    let call = response["output"]
        .as_array()
        .and_then(|items| items.iter().find(|item| item["type"] == "mcp_call"))
        .unwrap_or_else(|| panic!("the denied call should be an mcp_call item: {response:#}"));
    assert!(
        call["error"].is_object() || call["error"].is_string(),
        "denied call carries an error: {call:#}"
    );
    assert_eq!(
        mcp.tool_call_count("delete_forecast"),
        0,
        "a denied call never reaches the server"
    );
}

/// Write a per-caller policy: an api-key identity resolved from the forwarded
/// `x-user-dept-key` header, and a tool route admitting only `alice`. A request
/// whose header view carries no credential fails closed at global
/// authentication.
fn write_caller_policy(dir: &std::path::Path) {
    use std::fmt::Write as _;

    use openssl::sha::sha256;

    const KEY_PREFIX: &str = "dept-test-";
    let mut keys = String::from("keys:\n");
    for caller in ["alice", "bob"] {
        keys.push_str("  - hash: sha256:");
        for byte in sha256(format!("{KEY_PREFIX}{caller}").as_bytes()) {
            let _infallible = write!(keys, "{byte:02x}");
        }
        let _infallible = writeln!(keys, "\n    user: {caller}");
    }
    let keys_path = dir.join("keys.yaml");
    std::fs::write(&keys_path, keys).expect("write keys.yaml");
    let policy = format!(
        r#"plugins:
  - name: dept-keys
    kind: identity/api-key
    hooks: [identity.resolve]
    on_error: fail
    config:
      credential:
        kind: header
        name: x-user-dept-key
      prefix: "Bearer {KEY_PREFIX}"
      provider:
        kind: file
        path: "{keys_path}"
        index: sha256
      record_map:
        subject:
          id: user
global:
  authentication: [dept-keys]
  authorization:
    pre_invocation:
      - "require(authenticated)"
routes:
  - tool: weather_get_weather
    authorization:
      pre_invocation:
        - "require(subject.id == 'alice')"
"#,
        keys_path = keys_path.display(),
    );
    std::fs::write(dir.join("policy.yaml"), policy).expect("write policy.yaml");
}

/// Per-caller allow and deny on a hosted MCP call in loop round two.
///
/// The model emits the tool call in round one; `openai_mcp_connector` executes
/// `tools/call` on the IRR re-entry round, whose request begins with empty
/// headers. The connector captures the trusted forwarded-credential view on the
/// initial round and re-projects it on every later round, so the outbound-chain
/// `policy` resolves each caller on the round-two call: `dept-test-alice` is
/// allowed and the server executes the call, `dept-test-bob` is denied and the
/// server never sees it. Neither identity can be supplied by the model or
/// re-injected by the client on the re-entry round.
#[test]
fn full_flow_mcp_policy_decides_per_caller_in_round_two() {
    let model = StatefulCapturingBackend::new(vec![
        (200, mcp_function_call_round()),
        (200, mcp_final_round()),
        (200, mcp_function_call_round()),
        (200, mcp_final_round()),
    ])
    .start_with_shutdown();
    let mcp = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let clock = start_clock_mcp_server();
    let nemo = start_backend_with_shutdown(r#"{"status":"passed","content":"safe"}"#);
    let dir = tempfile::tempdir().expect("policy tempdir");
    write_caller_policy(dir.path());
    let proxy_port = free_port();
    let db = TempSqlite::new("full_flow_mcp_caller_identity");
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.yaml"))
        .expect("example config should exist");
    let yaml = yaml
        .replace("sqlite://responses.db?mode=rwc", db.url())
        .replace("env_var: WEB_SEARCH_API_KEY", "value: test-key")
        .replace(
            "config_path: examples/configs/openai/responses/full-flow-agentic.ppe.yaml",
            &format!("config_path: {}", dir.path().join("policy.yaml").display()),
        )
        .replace(
            concat!(
                "                require_connector: true\n",
                "                forward_headers:\n",
                "                  - x-tenant-id\n",
                "                  - x-user-id\n",
            ),
            concat!(
                "                require_connector: true\n",
                "                forward_headers:\n",
                "                  - x-tenant-id\n",
                "                  - x-user-id\n",
                "                  - x-user-dept-key\n",
            ),
        );
    let patched = patch_yaml(
        &yaml,
        proxy_port,
        &HashMap::from([
            ("127.0.0.1:3001", model.port()),
            ("127.0.0.1:8001", mcp.port()),
            ("127.0.0.1:8002", clock.port()),
            ("127.0.0.1:3003", nemo.port()),
        ]),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let request = json!({
        "model": "gpt-4.1",
        "input": "What is the weather in SF?",
        "tools": [{
            "type": "mcp",
            "server_label": "weather",
            "connector_id": "trusted-mcp",
            "allowed_tools": ["weather_get_weather"],
            "require_approval": "never"
        }]
    });

    // Alice: the captured credential reaches the round-two dispatch, the
    // outbound-chain policy admits her subject, and the server executes the call.
    let alice = json_post_with_mcp_context("/v1/responses", &request.to_string(), MCP_CREDENTIAL, MCP_ASSERTION)
        .replacen("\r\n\r\n", "\r\nx-user-dept-key: Bearer dept-test-alice\r\n\r\n", 1);
    let raw = http_send(proxy.addr(), &alice);
    assert_eq!(parse_status(&raw), 200, "alice's round trip should succeed: {raw}");
    assert!(
        parse_body(&raw).contains("mock result for get_weather"),
        "alice's round-two call is allowed: {raw}"
    );
    assert_eq!(mcp.tool_call_count("get_weather"), 1);

    // Bob: authenticated, so discovery succeeds, but the round-two call is
    // denied by the per-caller rule and never reaches the server.
    let bob = json_post_with_mcp_context("/v1/responses", &request.to_string(), MCP_CREDENTIAL, MCP_ASSERTION)
        .replacen("\r\n\r\n", "\r\nx-user-dept-key: Bearer dept-test-bob\r\n\r\n", 1);
    let raw = http_send(proxy.addr(), &bob);
    assert_eq!(
        parse_status(&raw),
        200,
        "a denied tool is a tool error, not a request error: {raw}"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("response should be JSON");
    let call = response["output"]
        .as_array()
        .and_then(|items| items.iter().find(|item| item["type"] == "mcp_call"))
        .unwrap_or_else(|| panic!("bob's denied call should be an mcp_call item: {response:#}"));
    assert!(
        call["error"].is_object() || call["error"].is_string(),
        "denied call carries an error: {call:#}"
    );
    assert_eq!(
        mcp.tool_call_count("get_weather"),
        1,
        "bob's denied round-two call never reaches the server"
    );
    assert_eq!(
        model.requests().len(),
        4,
        "each caller's loop runs one dispatch round and one final round"
    );
}

/// `require_connector` rejects a client-selected MCP `server_url` before any
/// request reaches it.
#[test]
fn full_flow_mcp_rejects_client_server_url() {
    let model = start_backend_with_shutdown(r#"{"id":"resp_1","object":"response","status":"completed","output":[]}"#);
    let direct = start_mcp_mock_server_with_config(McpMockConfig {
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let proxy_port = free_port();
    let (config, _db) = load_full_flow_agentic_config(proxy_port, &HashMap::from([("127.0.0.1:3001", model.port())]));
    let proxy = start_proxy(&config);

    let direct_request = json!({
        "model": "gpt-4.1",
        "input": "What is the weather in SF?",
        "tools": [{
            "type": "mcp",
            "server_label": "weather",
            "server_url": format!("http://127.0.0.1:{}/mcp", direct.port()),
            "allowed_tools": ["get_weather"],
            "require_approval": "never"
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post_with_mcp_context(
            "/v1/responses",
            &direct_request.to_string(),
            MCP_CREDENTIAL,
            MCP_ASSERTION,
        ),
    );
    assert_eq!(parse_status(&raw), 400, "direct server_url must be rejected: {raw}");
    assert!(
        parse_body(&raw).contains("Use an administrator-configured connector_id instead."),
        "direct server_url rejection should be bounded and client-visible"
    );
    assert!(
        direct.received_requests().is_empty(),
        "a rejected direct destination must receive no HTTP request at all"
    );
}

#[test]
fn full_flow_agentic_rejects_responses_subpath() {
    let backend =
        start_backend_with_shutdown(r#"{"id":"resp_1","object":"response","status":"completed","output":[]}"#);
    let proxy_port = free_port();
    let (config, _db) = load_full_flow_agentic_config(proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses/resp_123/cancel", r#"{"model":"gpt-4.1"}"#),
    );

    let status = parse_status(&raw);
    assert_ne!(status, 200, "subpath should not reach inference backend: {raw}");
}

#[test]
fn full_flow_agentic_connection_nominated_header_not_forwarded() {
    let first_model_response = json!({
        "id": "resp_conn",
        "object": "response",
        "status": "completed",
        "output": [{
            "id": "fs_conn",
            "type": "file_search_call",
            "status": "searching",
            "queries": ["test query"]
        }],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    });
    let final_model_response = json!({
        "id": "resp_conn_final",
        "object": "response",
        "status": "completed",
        "output": [{
            "id": "msg_conn",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "done", "annotations": []}]
        }],
        "usage": {"input_tokens": 20, "output_tokens": 7, "total_tokens": 27}
    });
    let model = start_stateful_backend(vec![
        (200, first_model_response.to_string()),
        (200, final_model_response.to_string()),
    ]);
    let search_response = json!({
        "data": [{
            "file_id": "file-conn",
            "filename": "test.txt",
            "score": 0.9,
            "content": [{"type": "text", "text": "test content"}],
            "attributes": null
        }]
    });
    let search = StatefulCapturingBackend::new(vec![(200, search_response.to_string())]).start_with_shutdown();
    let nemo = StatefulCapturingBackend::new(vec![(200, r#"{"status":"passed","content":"safe"}"#.to_owned())])
        .start_with_shutdown();
    let proxy_port = free_port();
    let (config, _db) = load_full_flow_agentic_config(
        proxy_port,
        &HashMap::from([
            ("127.0.0.1:3001", model.port()),
            ("127.0.0.1:3002", search.port()),
            ("127.0.0.1:3003", nemo.port()),
        ]),
    );
    let proxy = start_proxy(&config);

    let request = json!({
        "model": "gpt-4.1",
        "input": "test",
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_test"]}]
    });
    let request = json_post("/v1/responses", &request.to_string()).replacen(
        "Content-Type: application/json",
        "Authorization: Bearer secret\r\nConnection: authorization\r\nContent-Type: application/json",
        1,
    );
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "round trip should succeed: {raw}");
    assert_eq!(
        model.requests().len(),
        2,
        "the checked result should re-enter inference"
    );
    assert_eq!(
        nemo.requests().len(),
        1,
        "NeMo should check the file-search result once"
    );
    let search_requests = search.requests();
    let search_callouts: Vec<_> = search_requests.iter().filter(|r| r.method == "POST").collect();
    assert_eq!(search_callouts.len(), 1, "expected one vector store callout");
    let headers = search_callouts[0].headers.to_lowercase();
    assert!(
        headers.contains("authorization: bearer integration-ogx-key"),
        "connection-nominated inference auth must be replaced by the scoped OGX credential: {headers}"
    );
    assert!(
        !headers.contains("authorization: bearer secret"),
        "connection-nominated inference credential must not reach the vector store: {headers}"
    );
}

/// The second MCP server behind the broker.
fn start_clock_mcp_server() -> McpMockServerGuard {
    start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        tools: vec![McpToolFixture::new("get_time")],
        ..McpMockConfig::default()
    })
}

/// A model round calling the broker's `weather_get_weather` through the `weather` tool.
fn mcp_function_call_round() -> String {
    json!({
        "id": "resp_mcp_call",
        "created_at": 1000,
        "model": "gpt-4.1",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_mcp_call",
            "call_id": "call_mcp_weather",
            "name": "weather__weather_get_weather",
            "arguments": r#"{"location":"SF"}"#,
            "status": "completed"
        }]
    })
    .to_string()
}

/// The model's final answer after the MCP result.
fn mcp_final_round() -> String {
    json!({
        "id": "resp_mcp_final",
        "created_at": 2000,
        "model": "gpt-4.1",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "The weather in SF is 72F."}]
        }]
    })
    .to_string()
}

/// Every value of `name` (case-insensitive) in `headers`.
fn header_values<'a>(headers: &'a [(String, String)], name: &str) -> Vec<&'a str> {
    headers
        .iter()
        .filter(|(header, _)| header.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
        .collect()
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// Successful WebSocket client connection and handshake response.
type WebSocketConnectResult = Result<(WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>, Response), Error>;

/// Receive one proxied `WebSocket` message with the plan's test bound.
async fn next_ws_message<S>(socket: &mut WebSocketStream<S>) -> Message
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    tokio::time::timeout(Duration::from_secs(5), socket.next())
        .await
        .expect("WebSocket receive should complete within five seconds")
        .expect("WebSocket stream should remain open")
        .expect("WebSocket message should be valid")
}

/// Connect a test client within the standard handshake timeout.
async fn connect_websocket<R>(request: R) -> WebSocketConnectResult
where
    R: tokio_tungstenite::tungstenite::client::IntoClientRequest + Unpin,
{
    connect_websocket_with_timeout(request, WEBSOCKET_HANDSHAKE_TIMEOUT).await
}

/// Connect a test client within an explicit handshake timeout.
async fn connect_websocket_with_timeout<R>(request: R, timeout: Duration) -> WebSocketConnectResult
where
    R: tokio_tungstenite::tungstenite::client::IntoClientRequest + Unpin,
{
    let mut request = request.into_client_request()?;
    request
        .headers_mut()
        .insert("x-auth-tenant", TEST_TENANT.parse().unwrap());
    request
        .headers_mut()
        .insert("x-auth-user", TEST_SUBJECT.parse().unwrap());
    tokio::time::timeout(timeout, Box::pin(connect_async(request)))
        .await
        .map_err(|_elapsed| {
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "WebSocket handshake exceeded test timeout",
            ))
        })?
}

/// Receive one backend observation with the plan's test bound.
async fn next_backend_event(backend: &mut praxis_test_utils::WsBackendGuard) -> WsBackendEvent {
    tokio::time::timeout(Duration::from_secs(5), backend.next_event())
        .await
        .expect("backend observation should arrive within five seconds")
        .expect("backend observation channel should remain open")
}

/// Load the full-flow example with a per-test temp database.
/// A WebSocket handshake (`GET /v1/responses` with an `Upgrade`
/// header) takes the bypass branch of the B-shaped gateway — the
/// carrier's `unless` condition skips it (method is not POST), so it
/// never enters the IRR — while classified `POST /v1/responses`
/// create requests fall through to the IRR. This helper works for
/// both without modification.
fn ws_full_flow_config(
    test_name: &str,
    proxy_port: u16,
    ports: &HashMap<&str, u16>,
) -> (praxis_core::config::Config, TempSqlite) {
    let db = TempSqlite::new(test_name);
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/full-flow-agentic.yaml"))
        .expect("example config should exist");
    let yaml = yaml
        .replace("sqlite://responses.db?mode=rwc", db.url())
        .replace("env_var: WEB_SEARCH_API_KEY", "value: test-key");
    let patched = patch_yaml(&yaml, proxy_port, ports);
    let config = praxis_core::config::Config::from_yaml(&patched).expect("full-flow config should parse");
    (config, db)
}
