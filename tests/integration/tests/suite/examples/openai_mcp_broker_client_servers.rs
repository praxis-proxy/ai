// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the mcp-broker-client-servers example config.
//!
//! One Responses request uses the `tools` connector, served by the `mcp`
//! broker in `outbound_chain`, and an MCP server named by `server_url`, which
//! runs `client_server_chain`. The request-named server receives only what
//! the client gave it; `policy` in its chain admits it by host.

use std::{collections::HashMap, sync::Arc};

use praxis_core::config::Config;
use praxis_test_utils::{
    McpMockConfig, McpMockServerGuard, McpToolFixture, StatefulCapturingBackend, example_config_path, free_port,
    http_send, json_post, parse_body, parse_status, patch_yaml, start_mcp_mock_server_with_config, start_proxy,
};
use serde_json::{Value, json};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Example under test.
const EXAMPLE: &str = "openai/responses/mcp-broker-client-servers.yaml";

/// Policy documents the example references by repository path.
const POLICIES: [&str; 2] = [
    "examples/configs/openai/responses/mcp-broker-client-servers.ppe.yaml",
    "examples/configs/openai/responses/mcp-broker-chain.ppe.yaml",
];

/// Per-user MCP bearer captured by `callout_credentials`.
const USER_KEY: &str = "gateway-user-key";

/// Authorization assertion captured by `callout_credentials`.
const ASSERTION: &str = "gateway-assertion";

/// Tenant header the connector forwards to its connectors.
const TENANT: &str = "acme";

/// Credential the client gives its own MCP server.
const CLIENT_TOKEN: &str = "calendar-token";

/// Header the client sets for its own MCP server.
const CLIENT_HEADER: (&str, &str) = ("x-calendar-account", "work");

/// Function name of the broker's weather tool.
const BROKER_TOOL: &str = "tools__weather_get_weather";

/// Function name of the request-named server's tool.
const CLIENT_TOOL: &str = "calendar__list_events";

/// Request headers the gateway adds only to connector exchanges.
const GATEWAY_HEADERS: [&str; 3] = ["x-mcp-authorized", "x-tenant-id", "x-gateway-route"];

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn one_request_uses_the_broker_and_a_request_named_server() {
    let model = StatefulCapturingBackend::new(vec![
        (
            200,
            function_call_round(&[("call_1", BROKER_TOOL), ("call_2", CLIENT_TOOL)]),
        ),
        (200, final_round()),
    ])
    .start_with_shutdown();
    let weather = start_server("get_weather");
    let calendar = start_server("list_events");
    let proxy = start_proxy(&example_config(model.port(), &weather, |yaml| yaml));

    let calendar_url = format!("http://localhost:{}/mcp", calendar.port());
    let raw = http_send(
        proxy.addr(),
        &with_gateway_headers(&json_post(
            "/v1/responses",
            &request_body(&[broker_tool(), client_tool(&calendar_url)]),
        )),
    );

    assert_eq!(parse_status(&raw), 200, "the request should succeed: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    let outputs: Vec<&str> = response["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "mcp_call")
        .map(|item| item["output"].as_str().unwrap_or_default())
        .collect();
    assert!(
        outputs.iter().any(|out| out.contains("mock result for get_weather"))
            && outputs.iter().any(|out| out.contains("mock result for list_events")),
        "both servers answer their call: {response:#}"
    );

    // The broker's server still receives the gateway's identity.
    assert_eq!(weather.tool_call_count("get_weather"), 1);
    let call = weather
        .received_requests()
        .into_iter()
        .find(|request| request.json_rpc_method.as_deref() == Some("tools/call"))
        .unwrap();
    for (name, value) in [
        ("authorization", format!("Bearer {USER_KEY}")),
        ("x-mcp-authorized", ASSERTION.to_owned()),
        ("x-tenant-id", TENANT.to_owned()),
        ("x-gateway-route", "broker".to_owned()),
    ] {
        assert_eq!(
            header(&call.headers, name),
            Some(value.as_str()),
            "broker server {name}"
        );
    }

    // The request-named server receives only what the client gave it.
    assert_eq!(calendar.tool_call_count("list_events"), 1);
    let weather_sessions = weather.session_ids_for("tools/call");
    let requests = calendar.received_requests();
    assert!(!requests.is_empty(), "the request-named server is dialed");
    for request in &requests {
        let method = request.json_rpc_method.as_deref().unwrap_or(&request.http_method);
        assert_eq!(
            header(&request.headers, "authorization"),
            Some(format!("Bearer {CLIENT_TOKEN}").as_str()),
            "{method} carries the client's own credential"
        );
        assert_eq!(
            header(&request.headers, CLIENT_HEADER.0),
            Some(CLIENT_HEADER.1),
            "{method} carries the client's own header"
        );
        assert_eq!(
            header(&request.headers, "host"),
            Some(format!("localhost:{}", calendar.port()).as_str()),
            "{method} carries the server's host"
        );
        for name in GATEWAY_HEADERS {
            assert!(
                header(&request.headers, name).is_none(),
                "{method} must not carry {name}"
            );
        }
        for (name, value) in &request.headers {
            assert!(
                !value.contains(USER_KEY) && !value.contains(ASSERTION),
                "{method} header {name} must not carry a gateway credential"
            );
        }
        let session = header(&request.headers, "mcp-session-id").map(str::to_owned);
        assert!(
            session.is_none() || !weather_sessions.contains(&session),
            "{method} must not carry a broker session id"
        );
    }
    assert!(
        calendar.sessions_minted() >= 1 && calendar.session_ids_for("tools/call").iter().all(Option::is_some),
        "the request-named server's calls run in a session it minted"
    );

    for request in model.requests() {
        for secret in [USER_KEY, ASSERTION, CLIENT_TOKEN] {
            assert!(
                !request.body.contains(secret) && !request.headers.contains(secret),
                "the inference backend must not receive {secret}"
            );
        }
    }
}

#[test]
fn client_server_chain_policy_denies_a_request_named_server_by_host() {
    let model = StatefulCapturingBackend::new(vec![(200, final_round())]).start_with_shutdown();
    let weather = start_server("get_weather");
    let denied = start_server("list_events");
    let proxy = start_proxy(&example_config(model.port(), &weather, |yaml| yaml));

    // Same server, addressed by a host the policy does not admit.
    let denied_url = format!("http://127.0.0.1:{}/mcp", denied.port());
    let raw = http_send(
        proxy.addr(),
        &with_gateway_headers(&json_post("/v1/responses", &request_body(&[client_tool(&denied_url)]))),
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
    let weather = start_server("get_weather");
    let calendar = start_server("list_events");
    // Without `require_connector: false`, the default rejects them.
    let proxy = start_proxy(&example_config(model.port(), &weather, |yaml| {
        replace_once(&yaml, "                require_connector: false\n", "")
    }));

    let calendar_url = format!("http://localhost:{}/mcp", calendar.port());
    let raw = http_send(
        proxy.addr(),
        &with_gateway_headers(&json_post(
            "/v1/responses",
            &request_body(&[broker_tool(), client_tool(&calendar_url)]),
        )),
    );

    assert_eq!(parse_status(&raw), 400, "request-named servers are rejected: {raw}");
    assert!(
        parse_body(&raw).contains("Direct MCP server URLs are disabled by your administrator"),
        "the client learns to use a connector_id: {raw}"
    );
    assert!(calendar.received_requests().is_empty());
    assert!(model.requests().is_empty());
}

#[test]
fn accepting_request_named_servers_without_a_client_server_chain_fails_to_load() {
    let yaml = std::fs::read_to_string(example_config_path(EXAMPLE)).unwrap();
    let (head, rest) = yaml.split_once("                client_server_chain:\n").unwrap();
    let (_chain, tail) = rest.split_once("              - filter: openai_agentic_loop").unwrap();
    let yaml = format!("{head}              - filter: openai_agentic_loop{tail}");

    let error = resolve(&yaml).expect_err("the config must fail to load");
    assert!(
        error.contains("require_connector: false requires client_server_chain"),
        "the error names the missing field: {error}"
    );
}

#[test]
fn client_server_chain_without_policy_fails_to_load() {
    let yaml = std::fs::read_to_string(example_config_path(EXAMPLE)).unwrap();
    let yaml = replace_once(
        &yaml,
        "                    - filter: policy\n                      config_path: examples/configs/openai/responses/mcp-broker-client-servers.ppe.yaml\n                      body_access: read_only\n",
        "",
    );

    let error = resolve(&yaml).expect_err("the config must fail to load");
    assert!(
        error.contains("client_server_chain must hold a `policy` filter"),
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

/// The example config with `edit` applied, pointed at the test backends and
/// the absolute policy documents.
fn example_config(model_port: u16, weather: &McpMockServerGuard, edit: impl FnOnce(String) -> String) -> Config {
    let yaml = edit(std::fs::read_to_string(example_config_path(EXAMPLE)).unwrap());
    let yaml = patch_yaml(
        &absolute_policies(yaml),
        free_port(),
        &HashMap::from([("127.0.0.1:3001", model_port), ("127.0.0.1:8001", weather.port())]),
    );
    Config::from_yaml(&yaml).unwrap()
}

/// `yaml` with each policy path made absolute.
fn absolute_policies(mut yaml: String) -> String {
    for policy in POLICIES {
        let absolute = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(policy)
            .canonicalize()
            .unwrap();
        yaml = yaml.replace(policy, &absolute.to_string_lossy());
    }
    yaml
}

/// Build every pipeline of `yaml`, returning the build error.
fn resolve(yaml: &str) -> Result<(), String> {
    let config = Config::from_yaml(&absolute_policies(yaml.to_owned())).map_err(|error| error.to_string())?;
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

/// `request` with the headers the trusted boundary sets.
fn with_gateway_headers(request: &str) -> String {
    request.replacen(
        "\r\n\r\n",
        &format!("\r\nx-user-mcp-key: {USER_KEY}\r\nx-mcp-authorized: {ASSERTION}\r\nx-tenant-id: {TENANT}\r\n\r\n"),
        1,
    )
}

/// The `tools` connector, served by the broker.
fn broker_tool() -> Value {
    json!({
        "type": "mcp",
        "server_label": "tools",
        "connector_id": "tools",
        "require_approval": "never"
    })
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
        "input": "What is the weather in Paris, and what is on my calendar?",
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
