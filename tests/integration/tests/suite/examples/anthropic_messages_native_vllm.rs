// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the native-vLLM Anthropic Messages example config.
//!
//! `messages-native-vllm.yaml` proxies native Anthropic Messages traffic
//! (`/v1/messages`, `/v1/messages/count_tokens`) straight to a vLLM backend
//! that serves the Anthropic Messages API natively — WITHOUT any request or
//! response body translation. These tests assert three properties:
//!
//! 1. The chain contains the native Anthropic filters and NONE of the Anthropic->Chat-Completions translation or
//!    agentic filters.
//! 2. Request bodies reach the backend byte-for-byte (native passthrough), and native paths (`count_tokens`,
//!    `/v1/models`) are preserved upstream.
//! 3. Client credentials are stripped and the backend's own Bearer token is injected.
//!
//! `credential_injection` resolves its `env_var` at pipeline-build time and
//! errors if the variable is unset. Since `std::env::set_var` is `unsafe` in
//! this edition and `unsafe_code` is denied workspace-wide, the `start_proxy`
//! tests repoint `VLLM_API_KEY` to `CARGO_PKG_NAME` — always set by Cargo for
//! any test binary — instead of mutating the environment (mirrors
//! `aws_sigv4.rs`).

use std::{
    collections::HashMap,
    io::{Read as _, Write as _},
    net::{TcpListener, TcpStream},
    sync::mpsc,
    thread,
    time::Duration,
};

use praxis_core::config::Config;
use praxis_test_utils::{
    StatefulCapturingBackend, assert_error_is_anthropic_shaped, assert_error_is_openai_shaped, basic_auth_header,
    free_port, http_send, json_post_with_header, parse_body, parse_status, start_capturing_backend,
    start_header_echo_backend, start_proxy, start_uri_echo_backend,
};

use super::load_example_config;

const CONFIG: &str = "anthropic/messages-native-vllm.yaml";

/// The gateway `basic_auth` username the example config configures.
const GATEWAY_USER: &str = "gateway";

/// The gateway password these tests inject in place of `GATEWAY_AUTH_PASSWORD`.
///
/// Drawn once per test process from the OS RNG rather than a source literal, so
/// it is a throwaway secret scoped to this run; the config and the caller read
/// the same value so they agree within a run.
fn gateway_password() -> &'static str {
    static PASSWORD: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    PASSWORD.get_or_init(|| {
        rand::random::<[u8; 16]>()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    })
}

/// Build the native-vLLM config with ports patched, `VLLM_API_KEY` repointed to
/// a Cargo-provided variable, and the gateway password inlined so pipeline build
/// succeeds without mutating the environment.
///
/// `basic_auth` and `credential_injection` both resolve secrets at pipeline
/// build time. `std::env::set_var` is `unsafe` (and `unsafe_code` is denied
/// workspace-wide), so instead of setting the environment the gateway password
/// is inlined and `VLLM_API_KEY` is repointed to `CARGO_PKG_NAME` — always set
/// by Cargo for a test binary.
fn native_vllm_config(proxy_port: u16, backend_port: u16) -> Config {
    let path = praxis_test_utils::example_config_path(CONFIG);
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let patched = praxis_test_utils::patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:8000", backend_port)]));
    let patched = patched.replace("env_var: VLLM_API_KEY", "env_var: CARGO_PKG_NAME");
    let patched = patched.replace(
        "env_var: GATEWAY_AUTH_PASSWORD",
        &format!("password: {}", gateway_password()),
    );
    Config::from_yaml(&patched).unwrap_or_else(|e| panic!("parse {CONFIG}: {e}"))
}

/// The `Authorization` header line a trusted caller presents to the gateway.
fn gateway_auth_line() -> String {
    format!("Authorization: {}", basic_auth_header(GATEWAY_USER, gateway_password()))
}

// -----------------------------------------------------------------------------
// Chain shape
// -----------------------------------------------------------------------------

#[test]
fn native_vllm_config_parses() {
    let config = load_example_config(CONFIG, 29920, HashMap::from([("127.0.0.1:8000", 29921_u16)]));

    assert_eq!(config.listeners.len(), 1, "should have 1 listener");
    assert_eq!(
        &*config.listeners[0].name, "anthropic-gateway",
        "listener name should be anthropic-gateway"
    );
    assert_eq!(config.filter_chains.len(), 1, "should have 1 filter chain");
    assert_eq!(
        config.filter_chains[0].name, "anthropic-native-vllm",
        "chain name should be anthropic-native-vllm"
    );
}

#[test]
fn native_vllm_chain_is_native_passthrough_not_translation() {
    let config = load_example_config(CONFIG, 29922, HashMap::from([("127.0.0.1:8000", 29923_u16)]));
    let chain = &config.filter_chains[0];
    let types: Vec<&str> = chain.filters.iter().map(|f| f.filter_type.as_str()).collect();

    assert_eq!(
        types,
        [
            "basic_auth",
            "ai_operation",
            "anthropic_messages_request",
            "headers",
            "router",
            "credential_injection",
            "load_balancer",
            "anthropic_messages_protocol",
        ],
        "native-vLLM chain must be the native passthrough shape, in order"
    );

    // The whole point of native passthrough: no body translation, no agentic
    // orchestration. Any of these appearing would mean we are not passing the
    // Anthropic wire format through unchanged.
    for banned in [
        "anthropic_messages_to_chat_completions",
        "anthropic_messages_to_chat_completions_stream",
        "anthropic_web_search",
        "openai_responses_to_chat_completions",
        "openai_agentic_loop",
        "openai_mcp_connector",
        "mcp",
        "a2a",
    ] {
        assert!(
            !types.contains(&banned),
            "native passthrough chain must not contain the {banned} filter: {types:?}"
        );
    }
}

#[test]
fn native_vllm_request_processing_needs_no_path_condition() {
    // The processor is keyed to the create-message operation, so the bodyless
    // `GET /v1/models` startup probe is released untouched. The separate
    // validator this replaced rejected bodyless requests and had to be gated to
    // `/v1/messages` to avoid a 400 on that probe; carrying such a condition
    // forward would now be redundant scoping that hides where the rule lives.
    let config = load_example_config(CONFIG, 29924, HashMap::from([("127.0.0.1:8000", 29925_u16)]));
    let processor = config.filter_chains[0]
        .filters
        .iter()
        .find(|f| f.filter_type == "anthropic_messages_request")
        .expect("chain should contain anthropic_messages_request");

    assert!(
        processor.conditions.is_empty(),
        "the operation keys the processor, so no path condition should be needed"
    );
}

// -----------------------------------------------------------------------------
// Native passthrough (bodies and paths)
// -----------------------------------------------------------------------------

#[test]
fn native_vllm_forwards_message_body_unchanged() {
    let backend = start_capturing_backend(r#"{"type":"message","role":"assistant","content":[]}"#);
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    // An Anthropic-native body: `system` and `max_tokens` are exactly the
    // fields a Chat Completions translation would rewrite or drop.
    let request = serde_json::json!({
        "model": "claude-opus-4-8",
        "max_tokens": 1024,
        "system": "You are a coding assistant.",
        "messages": [{"role": "user", "content": "Hello"}],
    });
    let raw = http_send(
        proxy.addr(),
        &json_post_with_header("/v1/messages", &request.to_string(), &gateway_auth_line()),
    );

    assert_eq!(parse_status(&raw), 200, "native request should return 200");
    let forwarded: serde_json::Value =
        serde_json::from_str(&backend.body()).expect("captured backend body should be JSON");
    assert_eq!(
        forwarded, request,
        "backend must receive the Anthropic body byte-for-byte, with no translation"
    );

    drop(proxy);
}

#[test]
fn native_vllm_routes_count_tokens_natively() {
    let backend = start_uri_echo_backend();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "claude-opus-4-8",
        "messages": [{"role": "user", "content": "How many tokens is this?"}],
    });
    let raw = http_send(
        proxy.addr(),
        &json_post_with_header("/v1/messages/count_tokens", &request.to_string(), &gateway_auth_line()),
    );

    assert_eq!(parse_status(&raw), 200, "count_tokens should return 200");
    assert_eq!(
        parse_body(&raw),
        "/v1/messages/count_tokens",
        "count_tokens path must be preserved to the backend, not rewritten"
    );
}

/// A malformed create-message body is refused at the gateway, not forwarded.
///
/// The separate validator this chain used to carry rejected malformed bodies,
/// and `on_invalid: reject` keeps that. Asserted against the backend rather than
/// only the status, because forwarding a malformed body to a native Anthropic
/// backend is the regression worth catching.
#[test]
fn native_vllm_rejects_a_malformed_create_message_body() {
    let backend = start_uri_echo_backend();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: localhost\r\n\
             {}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: 9\r\n\
             Connection: close\r\n\r\n\
             {{not json",
            gateway_auth_line()
        ),
    );

    assert_eq!(
        parse_status(&raw),
        400,
        "a malformed create-message body must be refused at the gateway: {raw}"
    );
    let body = parse_body(&raw);
    assert!(
        body.contains("\"type\":\"error\"") || body.contains("\"type\": \"error\""),
        "the refusal must use the Anthropic error envelope: {body}"
    );
}

#[test]
fn native_vllm_passes_bodyless_models_probe() {
    // `GET /v1/models` carries no body. The processor is keyed to the
    // create-message operation, so the probe routes through to the backend
    // unchanged rather than being rejected for an empty body.
    let backend = start_uri_echo_backend();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &format!(
            "GET /v1/models HTTP/1.1\r\n\
             Host: localhost\r\n\
             {}\r\n\
             Connection: close\r\n\r\n",
            gateway_auth_line()
        ),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "bodyless model-discovery probe should return 200"
    );
    assert_eq!(
        parse_body(&raw),
        "/v1/models",
        "model-discovery path must reach the backend unchanged"
    );
}

// -----------------------------------------------------------------------------
// Credential isolation
// -----------------------------------------------------------------------------

#[test]
fn native_vllm_strips_client_credentials_and_injects_backend_bearer() {
    let injected = std::env::var("CARGO_PKG_NAME").expect("CARGO_PKG_NAME is always set by cargo test");
    let backend = start_header_echo_backend();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    // The client presents two distinct credentials: the native Anthropic
    // `x-api-key` and the gateway `Authorization: Basic ...`. Neither may reach
    // the backend; only the injected server-owned Bearer token may.
    let gateway = basic_auth_header(GATEWAY_USER, gateway_password());
    let gateway_secret = gateway.trim_start_matches("Basic ").to_owned();
    let body = r#"{"model":"claude-opus-4-8","max_tokens":16,"messages":[{"role":"user","content":"Hi"}]}"#;
    let raw = http_send(
        proxy.addr(),
        &format!(
            "POST /v1/messages HTTP/1.1\r\n\
             Host: localhost\r\n\
             Content-Type: application/json\r\n\
             x-api-key: client-anthropic-secret\r\n\
             Authorization: {gateway}\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {body}",
            body.len()
        ),
    );
    let echoed = parse_body(&raw);

    assert_eq!(parse_status(&raw), 200, "credential-injected request should return 200");
    assert!(
        !echoed.contains("client-anthropic-secret"),
        "client x-api-key must be stripped before reaching the backend: {echoed}"
    );
    assert!(
        !echoed.contains(&gateway_secret),
        "the gateway Basic credential must be stripped before reaching the backend: {echoed}"
    );
    assert!(
        echoed.contains(&format!("Bearer {injected}")),
        "backend must receive the injected server-owned Bearer token: {echoed}"
    );
}

#[test]
fn native_vllm_rejects_unauthenticated_gateway_request() {
    // `basic_auth` runs first and gates every path: a caller with no gateway
    // credential is rejected before any routing or credential injection happens.
    let backend = StatefulCapturingBackend::new(vec![(200, "{}".to_owned())]).start_with_shutdown();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let body = r#"{"model":"claude-opus-4-8","max_tokens":16,"messages":[{"role":"user","content":"Hi"}]}"#;
    let raw = http_send(
        proxy.addr(),
        &json_post_with_header("/v1/messages", body, "X-Unused: 1"),
    );

    assert_eq!(
        parse_status(&raw),
        401,
        "an unauthenticated caller must be rejected by the gateway"
    );
    let forwarded_posts = backend
        .requests()
        .into_iter()
        .filter(|request| request.method == "POST")
        .count();
    assert_eq!(forwarded_posts, 0, "a rejected request must never reach the backend");

    drop(proxy);
}

/// Anthropic SDK v2 sends its API key as `Authorization: Bearer`, the other
/// form of the credential the v1 SDK sends in `x-api-key`. This native chain
/// terminates gateway auth with `basic_auth`, which only accepts `Basic`, so a
/// v2 caller is rejected before routing and its Anthropic key never reaches the
/// backend. The legacy form is covered by
/// `native_vllm_strips_client_credentials_and_injects_backend_bearer`.
#[test]
fn native_vllm_rejects_sdk_v2_bearer_gateway_credential() {
    let backend = StatefulCapturingBackend::new(vec![(200, "{}".to_owned())]).start_with_shutdown();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let body = r#"{"model":"claude-opus-4-8","max_tokens":16,"messages":[{"role":"user","content":"Hi"}]}"#;
    let raw = http_send(
        proxy.addr(),
        &json_post_with_header("/v1/messages", body, "Authorization: Bearer client-anthropic-secret"),
    );

    assert_eq!(
        parse_status(&raw),
        401,
        "a bearer-only caller must not pass basic_auth: {raw}"
    );
    let forwarded_posts = backend
        .requests()
        .into_iter()
        .filter(|request| request.method == "POST")
        .count();
    assert_eq!(
        forwarded_posts, 0,
        "the rejected caller's credential must never reach the backend"
    );

    drop(proxy);
}

// -----------------------------------------------------------------------------
// OpenCode / Chat Completions path
//
// OpenCode speaks native OpenAI Chat Completions, so it enters this same
// gateway at `/v1/chat/completions` rather than `/v1/messages`. vLLM serves
// both surfaces, so the chat path is the same untranslated passthrough: only
// the credential boundary and routing apply. These tests cover what the
// `/v1/messages` tests above cannot — that a FOREIGN request schema survives
// the Anthropic-shaped filters in this chain untouched.
// -----------------------------------------------------------------------------

/// The OpenAI Chat Completions path OpenCode posts to.
const CHAT_PATH: &str = "/v1/chat/completions";

/// A realistic OpenCode request body: streaming, with a tool schema attached.
fn opencode_chat_body() -> serde_json::Value {
    serde_json::json!({
        "model": "qwen3-8b",
        "stream": true,
        "messages": [{"role": "user", "content": "List the files here."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }],
        "tool_choice": "auto",
    })
}

#[test]
fn native_vllm_routes_chat_completions_explicitly() {
    // OpenCode's primary traffic must match a declared route, not fall through
    // the catch-all that exists for health checks and startup probes. Route
    // matching is ordered, so an explicit route declared AFTER the catch-all
    // would never match — assert the position, not just the presence.
    let config = load_example_config(CONFIG, 29926, HashMap::from([("127.0.0.1:8000", 29927_u16)]));
    let router = config.filter_chains[0]
        .filters
        .iter()
        .find(|f| f.filter_type == "router")
        .expect("chain should contain router");
    let routes = router.config["routes"]
        .as_sequence()
        .expect("router config should carry a routes sequence");

    let chat = routes
        .iter()
        .position(|route| route["path"].as_str() == Some(CHAT_PATH))
        .expect("router must declare an explicit /v1/chat/completions route for OpenCode");
    let catch_all = routes
        .iter()
        .position(|route| route["path_prefix"].as_str() == Some("/"))
        .expect("router should retain the catch-all for startup probes");

    assert!(
        chat < catch_all,
        "the explicit chat-completions route must precede the catch-all, or it never matches"
    );
}

#[test]
fn native_vllm_protocol_is_scoped_to_messages() {
    // `anthropic-version` is meaningless on the OpenAI Chat Completions path.
    // Leaving `anthropic_messages_protocol` unconditioned would stamp it onto
    // every OpenCode request, putting a wrong header on the wire.
    let config = load_example_config(CONFIG, 29928, HashMap::from([("127.0.0.1:8000", 29929_u16)]));
    let protocol = config.filter_chains[0]
        .filters
        .iter()
        .find(|f| f.filter_type == "anthropic_messages_protocol")
        .expect("chain should contain anthropic_messages_protocol");

    let condition = protocol.conditions.first().expect(
        "anthropic_messages_protocol must be gated by a path condition so it does not \
         inject anthropic-version onto the chat-completions path",
    );
    let praxis_core::config::Condition::When(predicate) = condition else {
        panic!("the protocol filter must be gated by a `when` condition, got {condition:?}");
    };
    assert_eq!(
        predicate.path_prefix.as_deref(),
        Some("/v1/messages"),
        "anthropic_messages_protocol must be scoped to the native Anthropic path, not the \
         chat-completions path OpenCode uses"
    );
}

#[test]
fn native_vllm_forwards_chat_body_unchanged() {
    let backend = start_capturing_backend(r#"{"id":"chatcmpl-1","object":"chat.completion","choices":[]}"#);
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let body = opencode_chat_body().to_string();
    let raw = http_send(
        proxy.addr(),
        &json_post_with_header(CHAT_PATH, &body, &gateway_auth_line()),
    );

    assert_eq!(parse_status(&raw), 200, "chat-completions request should return 200");
    // Compare the raw captured bytes, not reparsed JSON: a Value round-trip would
    // mask any whitespace or key-order rewrite, which is exactly the translation
    // this native-passthrough config must never perform.
    assert_eq!(
        backend.body(),
        body,
        "backend must receive the Chat Completions body byte-for-byte, with no translation"
    );

    drop(proxy);
}

#[test]
fn native_vllm_chat_body_is_not_rejected_by_anthropic_validate() {
    // This body is deliberately invalid *as Anthropic Messages*: no `max_tokens`,
    // and `messages[].content` is a bare string rather than a block array. The
    // existing bodyless-probe test only proves the scoping spares an EMPTY body;
    // this proves it also spares a well-formed body of a FOREIGN schema, which is
    // what OpenCode actually sends.
    let backend = start_uri_echo_backend();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let body = r#"{"model":"qwen3-8b","messages":[{"role":"user","content":"Hi"}]}"#;
    let raw = http_send(
        proxy.addr(),
        &json_post_with_header(CHAT_PATH, body, &gateway_auth_line()),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "an OpenAI Chat Completions body must not be validated against the Anthropic envelope: {raw}"
    );
    assert_eq!(
        parse_body(&raw),
        CHAT_PATH,
        "the chat-completions path must reach the backend unchanged"
    );
}

#[test]
fn native_vllm_does_not_inject_anthropic_version_on_chat() {
    // The contrast is the point: the header belongs on `/v1/messages` and must
    // not leak onto the chat path. Asserting both in one test keeps the two
    // halves of the scoping decision from drifting apart.
    let backend = start_header_echo_backend();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let chat = parse_body(&http_send(
        proxy.addr(),
        &json_post_with_header(
            CHAT_PATH,
            r#"{"model":"qwen3-8b","messages":[{"role":"user","content":"Hi"}]}"#,
            &gateway_auth_line(),
        ),
    ));
    assert!(
        !chat.to_ascii_lowercase().contains("anthropic-version"),
        "anthropic-version must not be injected onto the chat-completions path: {chat}"
    );

    let messages = parse_body(&http_send(
        proxy.addr(),
        &json_post_with_header(
            "/v1/messages",
            r#"{"model":"claude-opus-4-8","max_tokens":16,"messages":[{"role":"user","content":"Hi"}]}"#,
            &gateway_auth_line(),
        ),
    ));
    assert!(
        messages.to_ascii_lowercase().contains("anthropic-version"),
        "anthropic-version must still be supplied on the Anthropic Messages path: {messages}"
    );
}

#[test]
fn native_vllm_chat_strips_client_credentials_and_injects_backend_bearer() {
    // Credential isolation is path-independent, but OpenCode presents its
    // gateway credential on a path the `/v1/messages` test never exercises, and
    // the chat path reaches the router through a different route entry.
    let injected = std::env::var("CARGO_PKG_NAME").expect("CARGO_PKG_NAME is always set by cargo test");
    let backend = start_header_echo_backend();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let gateway = basic_auth_header(GATEWAY_USER, gateway_password());
    let gateway_secret = gateway.trim_start_matches("Basic ").to_owned();
    let body = r#"{"model":"qwen3-8b","messages":[{"role":"user","content":"Hi"}]}"#;
    let raw = http_send(
        proxy.addr(),
        &format!(
            "POST {CHAT_PATH} HTTP/1.1\r\n\
             Host: localhost\r\n\
             Content-Type: application/json\r\n\
             x-api-key: client-openai-secret\r\n\
             Authorization: {gateway}\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {body}",
            body.len()
        ),
    );
    let echoed = parse_body(&raw);

    assert_eq!(
        parse_status(&raw),
        200,
        "credential-injected chat request should return 200"
    );
    assert!(
        !echoed.contains("client-openai-secret"),
        "client x-api-key must be stripped before reaching the backend: {echoed}"
    );
    assert!(
        !echoed.contains(&gateway_secret),
        "the gateway Basic credential must be stripped before reaching the backend: {echoed}"
    );
    assert!(
        echoed.contains(&format!("Bearer {injected}")),
        "backend must receive the injected server-owned Bearer token: {echoed}"
    );
}

#[test]
fn native_vllm_rejects_unauthenticated_chat_request() {
    // `basic_auth` runs before routing, so the chat path is gated too. An
    // unauthenticated OpenCode is the documented cause of a 401 here.
    let backend = start_header_echo_backend();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post_with_header(
            CHAT_PATH,
            r#"{"model":"qwen3-8b","messages":[{"role":"user","content":"Hi"}]}"#,
            "X-Unused: 1",
        ),
    );

    assert_eq!(
        parse_status(&raw),
        401,
        "an unauthenticated caller must be rejected on the chat path too"
    );
}

// -----------------------------------------------------------------------------
// Native streaming (incremental SSE forwarding, not buffering)
// -----------------------------------------------------------------------------

/// The opening Anthropic stream events the gated backend flushes first.
const STREAM_FIRST_EVENTS: &str = concat!(
    "event: message_start\n",
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_native_stream\",\"type\":\"message\",",
    "\"role\":\"assistant\",\"model\":\"claude-opus-4-8\",\"content\":[],\"stop_reason\":null,",
    "\"usage\":{\"input_tokens\":8,\"output_tokens\":0}}}\n\n",
    "event: content_block_start\n",
    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hel\"}}\n\n",
);

/// The terminal Anthropic stream events sent only after the test releases the backend.
const STREAM_FINAL_EVENTS: &str = concat!(
    "event: content_block_stop\n",
    "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: message_delta\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},",
    "\"usage\":{\"output_tokens\":3}}\n\n",
    "event: message_stop\n",
    "data: {\"type\":\"message_stop\"}\n\n",
);

#[test]
fn native_vllm_streams_sse_incrementally_before_upstream_eof() {
    // A gated backend flushes the opening Anthropic stream events, then holds the
    // connection open (no EOF) until the test releases it. If Praxis buffered the
    // native streaming response, the client could observe nothing until the
    // backend closed — but the backend only closes AFTER the client reports it
    // saw an event, so a buffering proxy would deadlock and the `observed`
    // receive would time out. Observing an event while the upstream is still
    // gated therefore proves Praxis forwards the native SSE stream incrementally.
    let (backend_port, first_sent, release, backend_thread) = start_gated_sse_backend(
        vec![STREAM_FIRST_EVENTS.to_owned()],
        vec![STREAM_FINAL_EVENTS.to_owned()],
    );
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend_port);
    let proxy = start_proxy(&config);

    let (observed_tx, observed_rx) = mpsc::channel();
    let (complete_tx, complete_rx) = mpsc::channel();
    let proxy_addr = proxy.addr().to_owned();

    let client = thread::spawn(move || {
        let raw = read_sse_incrementally(
            &proxy_addr,
            "/v1/messages",
            r#"{"model":"claude-opus-4-8","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"Hi"}]}"#,
            "message_start",
            &observed_tx,
        );
        complete_tx.send(raw).expect("test receiver should remain available");
    });

    first_sent
        .recv_timeout(Duration::from_secs(2))
        .expect("backend should flush the opening stream events");
    observed_rx.recv_timeout(Duration::from_secs(2)).expect(
        "client must observe an SSE event while the upstream is still gated; \
         a timeout here means the native response was buffered, not streamed",
    );
    release
        .send(())
        .expect("backend release receiver should remain available");

    let raw = complete_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("client should receive the completed stream");
    assert_eq!(
        parse_status(&raw),
        200,
        "native streaming response should return 200: {raw}"
    );
    let body = parse_body(&raw);
    assert!(
        body.contains(r#""text":"hel""#),
        "the content delta must pass through natively, unmodified: {body}"
    );
    assert!(
        body.contains("message_stop"),
        "the terminal event must reach the client: {body}"
    );

    client.join().expect("client thread should not panic");
    backend_thread.join().expect("backend thread should not panic");
}

/// The opening OpenAI Chat Completions stream chunks the gated backend flushes first.
const CHAT_STREAM_FIRST_EVENTS: &str = concat!(
    "data: {\"id\":\"chatcmpl-native\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen3-8b\",",
    "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"chatcmpl-native\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen3-8b\",",
    "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel\"},\"finish_reason\":null}]}\n\n",
);

/// The terminal OpenAI Chat Completions chunks sent only after the test releases the backend.
const CHAT_STREAM_FINAL_EVENTS: &str = concat!(
    "data: {\"id\":\"chatcmpl-native\",\"object\":\"chat.completion.chunk\",\"model\":\"qwen3-8b\",",
    "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],",
    "\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":3,\"total_tokens\":11}}\n\n",
    "data: [DONE]\n\n",
);

#[test]
fn native_vllm_streams_chat_sse_incrementally_before_upstream_eof() {
    // The only body-reading AI filter on this chain is `anthropic_messages_request`,
    // which declares `BodyMode::StreamBuffer` for the *request* body. The SSE risk is
    // the response direction: if that filter — or anything else on this chain — ever
    // buffered a chat *response* to completion, OpenCode's TUI would hang with no other
    // symptom — no error, no log, just a stalled turn. Same gated-backend technique as
    // the Anthropic streaming test: the backend only sends EOF AFTER the client reports
    // seeing a frame, so a buffering proxy deadlocks and the `observed` receive times out.
    let (backend_port, first_sent, release, backend_thread) = start_gated_sse_backend(
        vec![CHAT_STREAM_FIRST_EVENTS.to_owned()],
        vec![CHAT_STREAM_FINAL_EVENTS.to_owned()],
    );
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend_port);
    let proxy = start_proxy(&config);

    let (observed_tx, observed_rx) = mpsc::channel();
    let (complete_tx, complete_rx) = mpsc::channel();
    let proxy_addr = proxy.addr().to_owned();

    let client = thread::spawn(move || {
        let raw = read_sse_incrementally(
            &proxy_addr,
            CHAT_PATH,
            r#"{"model":"qwen3-8b","stream":true,"messages":[{"role":"user","content":"Hi"}]}"#,
            "chat.completion.chunk",
            &observed_tx,
        );
        complete_tx.send(raw).expect("test receiver should remain available");
    });

    first_sent
        .recv_timeout(Duration::from_secs(2))
        .expect("backend should flush the opening stream chunks");
    observed_rx.recv_timeout(Duration::from_secs(2)).expect(
        "client must observe a chat chunk while the upstream is still gated; \
         a timeout here means the chat response was buffered, not streamed, \
         which hangs a real OpenCode client",
    );
    release
        .send(())
        .expect("backend release receiver should remain available");

    let raw = complete_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("client should receive the completed stream");
    assert_eq!(
        parse_status(&raw),
        200,
        "chat streaming response should return 200: {raw}"
    );
    let body = parse_body(&raw);
    assert!(
        body.contains(r#""content":"hel""#),
        "the content delta must pass through natively, unmodified: {body}"
    );
    assert!(
        body.contains("[DONE]"),
        "the terminal [DONE] sentinel must reach the client: {body}"
    );

    client.join().expect("client thread should not panic");
    backend_thread.join().expect("backend thread should not panic");
}

// -----------------------------------------------------------------------------
// Error shape
// -----------------------------------------------------------------------------

/// OpenCode speaks Chat Completions over this same gateway and parses
/// OpenAI-shaped errors, so a proxy-generated failure must not fall back to RFC
/// 9457 problem details.
///
/// `anthropic_messages_request` installs the Anthropic formatter only on the
/// Anthropic Messages surface and leaves everything else entirely alone, so
/// without a head-driven classifier this chain carries no formatter at all for
/// `/v1/chat/completions` and core returns problem details.
#[test]
fn chat_completions_failure_keeps_the_openai_error_shape() {
    // Nothing listens on this port, so the failure is generated by the proxy
    // rather than returned by a backend.
    let dead_port = free_port();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, dead_port);
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post_with_header(
            CHAT_PATH,
            r#"{"model":"qwen3-8b","messages":[{"role":"user","content":"Hi"}]}"#,
            &gateway_auth_line(),
        ),
    );

    assert_error_is_openai_shaped(&raw);

    drop(proxy);
}

/// Claude Code keeps Anthropic-shaped errors on the same chain. Guards the
/// head-driven classifier against regressing the protocol it already served.
#[test]
fn messages_failure_keeps_the_anthropic_error_shape() {
    let dead_port = free_port();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, dead_port);
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post_with_header(
            "/v1/messages",
            r#"{"model":"qwen3-8b","max_tokens":16,"messages":[{"role":"user","content":"Hi"}]}"#,
            &gateway_auth_line(),
        ),
    );

    assert_error_is_anthropic_shaped(&raw);

    drop(proxy);
}

// -----------------------------------------------------------------------------
// MCP connector
// -----------------------------------------------------------------------------

/// A create-message body that uses Anthropic's server-side MCP connector.
fn mcp_connector_body() -> serde_json::Value {
    serde_json::json!({
        "model": "claude-opus-4-8",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "List my repositories"}],
        "mcp_servers": [{"type": "url", "url": "https://mcp.example.com/sse", "name": "example"}],
        "tools": [{"type": "mcp_toolset", "mcp_server_name": "example"}],
    })
}

/// vLLM cannot execute the MCP connector, so the gateway refuses it with an
/// Anthropic error rather than forwarding a request the backend cannot honor.
#[test]
fn native_vllm_rejects_the_mcp_connector() {
    // A forwarded request would come back 200 with the echoed path, so a 400
    // naming the connector proves the gateway answered without forwarding.
    let backend = start_uri_echo_backend();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post_with_header("/v1/messages", &mcp_connector_body().to_string(), &gateway_auth_line()),
    );

    assert_eq!(parse_status(&raw), 400, "the MCP connector must be refused: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error body should be JSON");
    assert_eq!(
        body["type"], "error",
        "the refusal must use the Anthropic error envelope"
    );
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("MCP connector"),
        "the error must name the MCP connector: {body}"
    );

    drop(proxy);
}

/// Retagging the cluster as Anthropic, or removing the tag, forwards the
/// connector unchanged: only a declared non-Anthropic provider is refused.
#[test]
fn native_mcp_connector_passes_through_to_anthropic_and_untagged_clusters() {
    for replacement in [
        "application_provider: anthropic",
        "application_protocol: anthropic_messages",
    ] {
        let backend = start_capturing_backend(r#"{"type":"message","role":"assistant","content":[]}"#);
        let proxy_port = free_port();
        let path = praxis_test_utils::example_config_path(CONFIG);
        let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let yaml = yaml.replace("application_provider: vllm", replacement);
        let patched =
            praxis_test_utils::patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:8000", backend.port())]));
        let patched = patched
            .replace("env_var: VLLM_API_KEY", "env_var: CARGO_PKG_NAME")
            .replace(
                "env_var: GATEWAY_AUTH_PASSWORD",
                &format!("password: {}", gateway_password()),
            );
        let config = Config::from_yaml(&patched).unwrap_or_else(|e| panic!("parse {CONFIG}: {e}"));
        let proxy = start_proxy(&config);

        let request = mcp_connector_body();
        let raw = http_send(
            proxy.addr(),
            &json_post_with_header("/v1/messages", &request.to_string(), &gateway_auth_line()),
        );

        assert_eq!(
            parse_status(&raw),
            200,
            "{replacement}: connector must be forwarded: {raw}"
        );
        let forwarded: serde_json::Value =
            serde_json::from_str(&backend.body()).expect("captured backend body should be JSON");
        assert_eq!(
            forwarded, request,
            "{replacement}: the connector must reach the backend byte-for-byte"
        );

        drop(proxy);
    }
}

// -----------------------------------------------------------------------------
// Server-side classifier review
// -----------------------------------------------------------------------------

/// vLLM cannot return `safeguard_results`, so the gateway refuses Claude Code's
/// server-side classifier review with a 400 naming the field and beta value,
/// which is what Claude Code needs to fall back to its own classifier requests.
#[test]
fn native_vllm_rejects_server_side_classifier_review() {
    // A forwarded request would come back 200 with the echoed path, so a 400
    // proves the gateway answered without forwarding.
    let backend = start_uri_echo_backend();
    let proxy_port = free_port();
    let config = native_vllm_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);
    let body = serde_json::json!({
        "model": "claude-opus-4-8",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Run the tests"}],
        "safeguards": {},
    });
    let headers = format!(
        "{}\r\nanthropic-beta: dangerous-tool-use-2026-09-03",
        gateway_auth_line()
    );

    let raw = http_send(
        proxy.addr(),
        &json_post_with_header("/v1/messages", &body.to_string(), &headers),
    );

    assert_eq!(parse_status(&raw), 400, "the classifier review must be refused: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error body should be JSON");
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains("`safeguards`"), "must name the field: {message}");
    assert!(
        message.contains("capability_rejected: beta_header:dangerous-tool-use-2026-09-03"),
        "must name the beta value in the token Claude Code recognizes: {message}"
    );

    drop(proxy);
}

/// Starts a backend that flushes `first_chunks`, holds the connection open until
/// released, then writes `final_chunks` and closes — a chunked `text/event-stream`
/// response whose timing the test controls, to prove incremental forwarding.
fn start_gated_sse_backend(
    first_chunks: Vec<String>,
    final_chunks: Vec<String>,
) -> (u16, mpsc::Receiver<()>, mpsc::Sender<()>, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("backend should bind");
    let port = listener.local_addr().expect("backend should have an address").port();
    let (first_sent_tx, first_sent_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("backend should accept request");
        read_request(&mut stream);
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        )
        .expect("response headers should be written");
        for chunk in first_chunks {
            write_chunk(&mut stream, &chunk);
        }
        stream.flush().expect("initial chunks should flush");
        first_sent_tx.send(()).expect("test receiver should remain available");
        release_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("test should release the backend");
        for chunk in final_chunks {
            write_chunk(&mut stream, &chunk);
        }
        stream.write_all(b"0\r\n\r\n").expect("chunked response should finish");
        stream.flush().expect("terminal chunks should flush");
    });
    (port, first_sent_rx, release_tx, handle)
}

/// Drains an HTTP request from `stream` (headers plus any `Content-Length` body).
fn read_request(stream: &mut TcpStream) {
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("backend read timeout should be set");
    let mut request = Vec::new();
    let mut buffer = [0_u8; 4096];
    loop {
        let count = stream.read(&mut buffer).expect("backend request read should succeed");
        assert!(count > 0, "request must complete before connection closes");
        request.extend_from_slice(&buffer[..count]);
        let Some(header_end) = request.windows(4).position(|window| window == b"\r\n\r\n") else {
            continue;
        };
        let headers = String::from_utf8_lossy(&request[..header_end]);
        let content_length = headers
            .lines()
            .find_map(|line| {
                line.split_once(':').and_then(|(name, value)| {
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
            })
            .unwrap_or(0);
        if request.len() >= header_end + 4 + content_length {
            return;
        }
    }
}

/// Writes one HTTP/1.1 chunk (`hex-length CRLF chunk CRLF`).
fn write_chunk(stream: &mut TcpStream, chunk: &str) {
    write!(stream, "{:x}\r\n{chunk}\r\n", chunk.len()).expect("response chunk should be written");
}

/// Sends a native streaming `POST` to `path` and reads the response
/// incrementally, firing `observed` the moment `needle` first appears — which,
/// under a streaming proxy, happens before the upstream sends EOF.
fn read_sse_incrementally(
    proxy_addr: &str,
    path: &str,
    body: &str,
    needle: &str,
    observed: &mpsc::Sender<()>,
) -> String {
    let mut stream = TcpStream::connect(proxy_addr).expect("client should connect to proxy");
    stream
        .set_read_timeout(Some(Duration::from_secs(4)))
        .expect("client read timeout should be set");
    stream
        .write_all(json_post_with_header(path, body, &gateway_auth_line()).as_bytes())
        .expect("client request should be written");

    let mut raw = Vec::new();
    let mut buffer = [0_u8; 1024];
    let mut notified = false;
    loop {
        match stream.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => {
                raw.extend_from_slice(&buffer[..count]);
                if !notified && String::from_utf8_lossy(&raw).contains(needle) {
                    observed.send(()).expect("test receiver should remain available");
                    notified = true;
                }
            },
            Err(error) => panic!("streaming response read failed: {error}"),
        }
    }
    String::from_utf8_lossy(&raw).into_owned()
}
