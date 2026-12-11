// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the mcp-request-named-servers example config.
//!
//! A Responses request names its own MCP server with `server_url`. Its calls
//! run `outbound_chain`, whose `policy` admits servers by host. The server
//! receives only what the tool entry gives it, none of the request's headers.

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
const EXAMPLE: &str = "openai/responses/mcp-request-named-servers.yaml";

/// Headers the client sends to Praxis, which a request-named server must not
/// receive.
const AMBIENT_HEADERS: [(&str, &str); 3] = [
    ("x-user-mcp-key", "ambient-user-key"),
    ("x-mcp-authorized", "ambient-assertion"),
    ("x-tenant-id", "acme"),
];

/// Credential the client gives its own MCP server.
const CLIENT_TOKEN: &str = "calendar-token";

/// Header the client sets for its own MCP server.
const CLIENT_HEADER: (&str, &str) = ("x-calendar-account", "work");

/// Function name of the request-named server's tool.
const CLIENT_TOOL: &str = "calendar__list_events";

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn request_named_server_receives_only_what_the_tool_entry_gives_it() {
    let model = StatefulCapturingBackend::new(vec![
        (200, function_call_round(&[("call_1", CLIENT_TOOL)])),
        (200, final_round()),
    ])
    .start_with_shutdown();
    let calendar = start_server("list_events");
    let proxy = start_proxy(&example_config(model.port(), |yaml| yaml));

    let calendar_url = format!("http://localhost:{}/mcp", calendar.port());
    let raw = http_send(
        proxy.addr(),
        &with_ambient_headers(&json_post(
            "/v1/responses",
            &request_body(&[client_tool(&calendar_url)]),
        )),
    );

    assert_eq!(parse_status(&raw), 200, "the request should succeed: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert!(
        response["output"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item["type"] == "mcp_call"
                && item["output"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("mock result for list_events")),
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
            "{method} carries the tool entry's credential"
        );
        assert_eq!(
            header(&request.headers, CLIENT_HEADER.0),
            Some(CLIENT_HEADER.1),
            "{method} carries the tool entry's header"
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
            "the inference backend must not receive the tool entry's credential"
        );
    }
}

#[test]
fn outbound_chain_policy_denies_a_request_named_server_by_host() {
    let model = StatefulCapturingBackend::new(vec![(200, final_round())]).start_with_shutdown();
    let denied = start_server("list_events");
    let proxy = start_proxy(&example_config(model.port(), |yaml| yaml));

    // Same server, addressed by a host the policy does not admit.
    let denied_url = format!("http://127.0.0.1:{}/mcp", denied.port());
    let raw = http_send(
        proxy.addr(),
        &with_ambient_headers(&json_post("/v1/responses", &request_body(&[client_tool(&denied_url)]))),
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
    let model = StatefulCapturingBackend::new(vec![(200, final_round())]).start_with_shutdown();
    let calendar = start_server("list_events");
    // Without `require_connector: false`, the default rejects them.
    let proxy = start_proxy(&example_config(model.port(), |yaml| {
        replace_once(&yaml, "                require_connector: false\n", "")
    }));

    let calendar_url = format!("http://localhost:{}/mcp", calendar.port());
    let raw = http_send(
        proxy.addr(),
        &with_ambient_headers(&json_post(
            "/v1/responses",
            &request_body(&[client_tool(&calendar_url)]),
        )),
    );

    assert_eq!(parse_status(&raw), 400, "request-named servers are rejected: {raw}");
    assert!(
        parse_body(&raw).contains("Direct MCP server URLs are disabled by your administrator"),
        "the client learns direct servers are disabled: {raw}"
    );
    assert!(calendar.received_requests().is_empty());
    assert!(model.requests().is_empty());
}

#[test]
fn accepting_request_named_servers_without_an_outbound_chain_fails_to_load() {
    let yaml = std::fs::read_to_string(example_config_path(EXAMPLE)).unwrap();
    let (head, rest) = yaml.split_once("                outbound_chain:\n").unwrap();
    let (_chain, tail) = rest.split_once("              - filter: openai_agentic_loop").unwrap();
    let yaml = format!("{head}              - filter: openai_agentic_loop{tail}");

    let error = resolve(&yaml).expect_err("the config must fail to load");
    assert!(
        error.contains("require_connector: false requires outbound_chain"),
        "the error names the missing field: {error}"
    );
}

#[test]
fn outbound_chain_without_policy_fails_to_load() {
    let yaml = std::fs::read_to_string(example_config_path(EXAMPLE)).unwrap();
    let yaml = replace_once(
        &yaml,
        "                    - filter: policy\n                      config_path: examples/configs/openai/responses/mcp-request-named-servers.ppe.yaml\n                      body_access: read_only\n",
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
fn client_tool(url: &str) -> Value {
    json!({
        "type": "mcp",
        "server_label": "calendar",
        "server_url": url,
        "authorization": CLIENT_TOKEN,
        "headers": {CLIENT_HEADER.0: CLIENT_HEADER.1},
        "require_approval": "never"
    })
}

/// A non-streaming Responses request with `tools`.
fn request_body(tools: &[Value]) -> String {
    json!({
        "model": "gpt-4.1",
        "input": "What is on my calendar?",
        "parallel_tool_calls": false,
        "tools": tools
    })
    .to_string()
}

/// A model round asking for each `(call_id, name)` tool call.
fn function_call_round(calls: &[(&str, &str)]) -> String {
    let output: Vec<Value> = calls
        .iter()
        .map(|(call_id, name)| {
            json!({
                "type": "function_call",
                "id": format!("fc_{call_id}"),
                "call_id": call_id,
                "name": name,
                "arguments": "{}",
                "status": "completed"
            })
        })
        .collect();
    json!({"id": "resp_tools", "object": "response", "status": "completed", "output": output}).to_string()
}

/// The model's final assistant message.
fn final_round() -> String {
    json!({
        "id": "resp_final",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Sunny, and you are free."}]
        }]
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
