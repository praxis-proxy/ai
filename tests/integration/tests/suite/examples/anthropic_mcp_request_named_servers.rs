// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the anthropic/mcp-request-named-servers example.
//!
//! A Messages request names its own MCP server in `mcp_servers[]`. Its calls
//! run `outbound_chain`, whose `policy` admits servers by host. The server
//! receives only the entry's `authorization_token`, none of the request's
//! headers.

use std::{collections::HashMap, sync::Arc};

use praxis_core::config::Config;
use praxis_test_utils::{
    McpMockConfig, McpMockServerGuard, McpToolFixture, StatefulCapturingBackend, example_config_path, free_port,
    http_send, json_post, parse_body, parse_status, patch_yaml, resolve_example_config_paths,
    start_mcp_mock_server_with_config, start_proxy,
};
use serde_json::{Value, json};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Example under test.
const EXAMPLE: &str = "anthropic/mcp-request-named-servers.yaml";

/// Model served by the native Messages backend.
const MODEL: &str = "openai/gpt-oss-20b";

/// Headers the client sends to Praxis, which a request-named server must not
/// receive.
const AMBIENT_HEADERS: [(&str, &str); 3] = [
    ("x-user-mcp-key", "ambient-user-key"),
    ("x-mcp-authorized", "ambient-assertion"),
    ("x-tenant-id", "acme"),
];

/// Credential the client gives its own MCP server.
const CLIENT_TOKEN: &str = "calendar-token";

/// Name of the request-named server's tool.
const CLIENT_TOOL: &str = "calendar__list_events";

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn request_named_server_receives_only_what_the_entry_gives_it() {
    let model = StatefulCapturingBackend::new(vec![
        (200, tool_round(&[("toolu_1", CLIENT_TOOL)])),
        (200, answer_round()),
    ])
    .start_with_shutdown();
    let calendar = start_server("list_events");
    let proxy = start_proxy(&example_config(model.port(), |yaml| yaml));

    let calendar_url = format!("http://localhost:{}/mcp", calendar.port());
    let raw = http_send(
        proxy.addr(),
        &with_ambient_headers(&json_post(
            "/v1/messages",
            &request_body(&[client_server(&calendar_url)]),
        )),
    );

    assert_eq!(parse_status(&raw), 200, "the request should succeed: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    let results: Vec<&Value> = response["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|block| block["type"] == "mcp_tool_result")
        .collect();
    assert_eq!(results.len(), 1, "one call runs: {response:#}");
    assert_eq!(results[0]["is_error"], false, "the call succeeds: {response:#}");
    assert!(
        results[0]["content"]
            .to_string()
            .contains("mock result for list_events"),
        "the request-named server answers the call: {response:#}"
    );

    assert_eq!(calendar.tool_call_count("list_events"), 1);
    let requests = calendar.received_requests();
    assert!(!requests.is_empty(), "the request-named server is dialed");
    for request in &requests {
        let method = request.json_rpc_method.as_deref().unwrap_or(&request.http_method);
        assert_eq!(
            header(&request.headers, "authorization"),
            Some(format!("Bearer {CLIENT_TOKEN}").as_str()),
            "{method} carries the entry's credential"
        );
        assert_eq!(
            header(&request.headers, "host"),
            Some(format!("localhost:{}", calendar.port()).as_str()),
            "{method} carries the server's host"
        );
        for (name, value) in AMBIENT_HEADERS {
            assert!(
                header(&request.headers, name).is_none()
                    && request.headers.iter().all(|(_, sent)| !sent.contains(value)),
                "{method} must not carry the request's {name}"
            );
        }
    }
    assert!(
        calendar.sessions_minted() >= 1 && calendar.session_ids_for("tools/call").iter().all(Option::is_some),
        "the request-named server's calls run in a session it minted"
    );

    for request in model.requests() {
        assert!(
            !request.body.contains(CLIENT_TOKEN) && !request.headers.contains(CLIENT_TOKEN),
            "the inference backend must not receive the entry's credential"
        );
    }
}

#[test]
fn outbound_chain_policy_denies_a_request_named_server_by_host() {
    let model = StatefulCapturingBackend::new(vec![(200, answer_round())]).start_with_shutdown();
    let denied = start_server("list_events");
    let proxy = start_proxy(&example_config(model.port(), |yaml| yaml));

    // Same server, addressed by a host the policy does not admit.
    let denied_url = format!("http://127.0.0.1:{}/mcp", denied.port());
    let raw = http_send(
        proxy.addr(),
        &with_ambient_headers(&json_post("/v1/messages", &request_body(&[client_server(&denied_url)]))),
    );

    assert_ne!(parse_status(&raw), 200, "the denied server fails the request: {raw}");
    assert!(
        denied.received_requests().is_empty(),
        "policy stops every exchange before the denied server"
    );
    assert!(model.requests().is_empty(), "the model is never called");
}

#[test]
fn request_named_servers_are_rejected_by_default() {
    let model = StatefulCapturingBackend::new(vec![(200, answer_round())]).start_with_shutdown();
    let calendar = start_server("list_events");
    // Without `allow_client_servers: true`, the default rejects them.
    let proxy = start_proxy(&example_config(model.port(), |yaml| {
        replace_once(&yaml, "                allow_client_servers: true\n", "")
    }));

    let calendar_url = format!("http://localhost:{}/mcp", calendar.port());
    let raw = http_send(
        proxy.addr(),
        &with_ambient_headers(&json_post(
            "/v1/messages",
            &request_body(&[client_server(&calendar_url)]),
        )),
    );

    assert_eq!(parse_status(&raw), 400, "request-named servers are rejected: {raw}");
    let error: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(
        error
            .to_string()
            .contains("mcp_servers[0].url is not an MCP server configured"),
        "the client learns which entry is not configured: {error}"
    );
    assert!(calendar.received_requests().is_empty());
    assert!(model.requests().is_empty());
}

#[test]
fn allowing_client_servers_without_an_outbound_chain_fails_to_load() {
    let yaml = std::fs::read_to_string(example_config_path(EXAMPLE)).unwrap();
    let (head, rest) = yaml.split_once("                outbound_chain:\n").unwrap();
    let (_chain, tail) = rest.split_once("              - filter: router").unwrap();
    let yaml = format!("{head}              - filter: router{tail}");

    let error = resolve(&yaml).expect_err("the config must fail to load");
    assert!(
        error.contains("allow_client_servers: true requires outbound_chain"),
        "the error names the missing field: {error}"
    );
}

#[test]
fn outbound_chain_without_policy_fails_to_load() {
    let yaml = std::fs::read_to_string(example_config_path(EXAMPLE)).unwrap();
    let yaml = replace_once(
        &yaml,
        "                    - filter: policy\n                      config_path: examples/configs/anthropic/mcp-request-named-servers.ppe.yaml\n                      body_access: read_only\n",
        "                    - filter: request_id\n",
    );

    let error = resolve(&yaml).expect_err("the config must fail to load");
    assert!(
        error.contains("requires a `policy` filter in outbound_chain"),
        "the error names the missing filter: {error}"
    );
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Session-enforcing MCP server with one tool.
fn start_server(tool: &str) -> McpMockServerGuard {
    start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        tools: vec![McpToolFixture::new(tool)],
        ..McpMockConfig::default()
    })
}

/// The example config with `edit` applied, pointed at the test model and the
/// policy document resolved from the repository root.
fn example_config(model_port: u16, edit: impl FnOnce(String) -> String) -> Config {
    let yaml = edit(std::fs::read_to_string(example_config_path(EXAMPLE)).unwrap());
    let yaml = patch_yaml(
        &resolve_example_config_paths(&yaml),
        free_port(),
        &HashMap::from([("127.0.0.1:3001", model_port)]),
    );
    Config::from_yaml(&yaml).unwrap()
}

/// Build every pipeline of `yaml`, returning the build error.
fn resolve(yaml: &str) -> Result<(), String> {
    let config = Config::from_yaml(&resolve_example_config_paths(yaml)).map_err(|error| error.to_string())?;
    let subrequest_client = praxis_test_utils::test_subrequest_client();
    let registry = praxis_ai::build_full_registry(&subrequest_client);
    praxis_ai::resolve_pipelines(
        &config,
        &registry,
        &Arc::new(HashMap::new()),
        &praxis_core::kv::KvStoreRegistry::new(),
        &praxis_ai::InFlightRegistry::new(),
        &subrequest_client,
    )
    .map(|_pipelines| ())
    .map_err(|error| error.to_string())
}

/// `yaml` with its one occurrence of `from` replaced by `to`.
fn replace_once(yaml: &str, from: &str, to: &str) -> String {
    assert!(yaml.contains(from), "the edit must apply to the example");
    yaml.replacen(from, to, 1)
}

/// `request` with headers the client sends to Praxis itself.
fn with_ambient_headers(request: &str) -> String {
    let headers: String = AMBIENT_HEADERS
        .iter()
        .map(|(name, value)| format!("\r\n{name}: {value}"))
        .collect();
    request.replacen("\r\n\r\n", &format!("{headers}\r\n\r\n"), 1)
}

/// The client's own MCP server at `url`.
fn client_server(url: &str) -> Value {
    json!({"type": "url", "url": url, "name": "calendar", "authorization_token": CLIENT_TOKEN})
}

/// A non-streaming Messages request with one toolset per server.
fn request_body(servers: &[Value]) -> String {
    let toolsets: Vec<Value> = servers
        .iter()
        .map(|server| json!({"type": "mcp_toolset", "mcp_server_name": server["name"]}))
        .collect();
    json!({
        "model": MODEL,
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "What is on my calendar?"}],
        "mcp_servers": servers,
        "tools": toolsets,
    })
    .to_string()
}

/// A native Messages round asking for each `(id, name)` tool call.
fn tool_round(calls: &[(&str, &str)]) -> String {
    let content: Vec<Value> = calls
        .iter()
        .map(|(call_id, name)| json!({"type": "tool_use", "id": call_id, "name": name, "input": {"city": "Paris"}}))
        .collect();
    json!({
        "id": "msg_tools", "type": "message", "role": "assistant", "model": MODEL,
        "content": content,
        "stop_reason": "tool_use", "stop_sequence": null,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    })
    .to_string()
}

/// The model's final native Messages answer.
fn answer_round() -> String {
    json!({
        "id": "msg_final", "type": "message", "role": "assistant", "model": MODEL,
        "content": [{"type": "text", "text": "Sunny, and you are free."}],
        "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 20, "output_tokens": 7},
    })
    .to_string()
}

/// The value of header `name` (case-insensitive), if present once.
fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    let mut values = headers
        .iter()
        .filter(|(header, _)| header.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str());
    let first = values.next();
    assert!(values.next().is_none(), "header {name} appears more than once");
    first
}
