// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the mcp-broker-chain example config.
//!
//! `openai_mcp_connector` serves a `broker_path` connector through the `mcp`
//! broker in its outbound chain: the broker answers the connector's MCP
//! session itself, opens one backend session on the server's cluster, and
//! `policy` decides each call by its broker tool name.

use std::{
    collections::HashMap,
    io::Write as _,
    net::TcpStream,
    time::{Duration, Instant},
};

use praxis_test_utils::{
    McpMockConfig, McpMockServerGuard, McpToolFixture, StatefulCapturingBackend, example_config_path, free_port,
    http_send, json_post, parse_body, parse_status, patch_yaml, start_body_aware_backend,
    start_mcp_mock_server_with_config, start_proxy,
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Credential the client puts on the MCP tool entry.
const TOOL_TOKEN: &str = "broker-chain-token";

/// Function name the model uses for the allowed broker tool.
const ALLOWED_TOOL: &str = "tools__weather_get_weather";

/// Function name the model uses for the tool `policy` denies.
const DENIED_TOOL: &str = "tools__weather_delete_forecast";

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn broker_in_connector_chain_serves_session_policy_and_credentials() {
    let model = StatefulCapturingBackend::new(vec![
        (200, function_call_round("resp_1", &[("call_1", ALLOWED_TOOL)])),
        (
            200,
            function_call_round("resp_2", &[("call_2", ALLOWED_TOOL), ("call_3", DENIED_TOOL)]),
        ),
        (200, final_round("resp_3")),
    ])
    .start_with_shutdown();
    let weather = start_weather_server();
    let proxy = start_proxy(&example_config(model.port(), &weather));

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request_body(false)));

    assert_eq!(parse_status(&raw), 200, "Responses request should succeed: {raw}");
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    let calls: Vec<&serde_json::Value> = response["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "mcp_call")
        .collect();
    assert_eq!(
        calls.len(),
        3,
        "every model tool call gets an mcp_call item: {response:#}"
    );
    assert!(
        calls[0]["output"]
            .as_str()
            .is_some_and(|out| out.contains("mock result for get_weather")),
        "the allowed call returns the server result: {:#}",
        calls[0]
    );
    assert!(
        calls[2]["error"].is_object(),
        "the denied call is a tool error: {:#}",
        calls[2]
    );

    assert_eq!(
        weather.method_count("initialize"),
        1,
        "the broker opens one backend session for the request; the connector's own initialize stays in the chain"
    );
    assert_eq!(
        weather.method_count("tools/list"),
        0,
        "the broker answers the connector's tools/list"
    );
    assert_eq!(
        weather.tool_call_count("get_weather"),
        2,
        "one tools/call per allowed model call"
    );
    assert_eq!(
        weather.tool_call_count("delete_forecast"),
        0,
        "the denied call never reaches the server"
    );
    let sessions = weather.session_ids_for("tools/call");
    assert!(
        sessions
            .iter()
            .all(|session| *session == sessions[0] && session.is_some()),
        "both calls reuse the one backend session"
    );
    for request in weather.received_requests() {
        if request.json_rpc_method.as_deref() == Some("tools/call") {
            assert!(
                has_header(&request.headers, "authorization", &format!("Bearer {TOOL_TOKEN}")),
                "tools/call carries the forwarded credential"
            );
        }
    }
    for request in model.requests() {
        assert!(
            !request.body.contains(TOOL_TOKEN) && !request.headers.contains(TOOL_TOKEN),
            "the inference backend never receives the MCP credential"
        );
    }

    wait_for(|| weather.received_requests().iter().any(|r| r.http_method == "DELETE"));
}

#[test]
fn broker_in_connector_chain_streams_mcp_calls_before_completion() {
    let model = StatefulCapturingBackend::new(vec![
        (200, streamed_function_call_round("resp_1", "call_1", ALLOWED_TOOL)),
        (200, streamed_final_round("resp_2")),
    ])
    .start_with_shutdown();
    let weather = start_weather_server();
    let proxy = start_proxy(&example_config(model.port(), &weather));

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request_body(true)));

    assert_eq!(parse_status(&raw), 200, "streamed request should succeed: {raw}");
    let body = parse_body(&raw);
    let call_done = body
        .find("response.mcp_call.completed")
        .unwrap_or_else(|| panic!("the stream carries the mcp_call lifecycle: {body}"));
    let completed = body
        .find("response.completed")
        .unwrap_or_else(|| panic!("the stream ends with response.completed: {body}"));
    assert!(call_done < completed, "mcp_call events arrive before the final event");
    assert_eq!(weather.tool_call_count("get_weather"), 1);
}

/// With `discover: true`, the broker learns the server's tools from the
/// server's own `tools/list`, sent inside the caller's backend session, and
/// answers the connector's `tools/list` from that listing.
#[test]
fn broker_in_connector_chain_discovers_server_tools() {
    let model = start_tool_round_model();
    let weather = start_weather_server();
    let proxy = start_proxy(&discovery_config(model.port(), &weather));

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request_body(false)));

    assert_eq!(parse_status(&raw), 200, "Responses request should succeed: {raw}");
    assert_eq!(
        weather.method_count("tools/list"),
        1,
        "the broker lists the server's tools once for this caller"
    );
    assert!(
        weather.received_requests().iter().any(|request| {
            request.json_rpc_method.as_deref() == Some("tools/list")
                && has_header(&request.headers, "authorization", &format!("Bearer {TOOL_TOKEN}"))
        }),
        "discovery runs with the caller's credential"
    );
    let first_round = model.requests().into_iter().next().expect("the model is called");
    assert!(
        first_round.body.contains(ALLOWED_TOOL),
        "the model sees the discovered tool under the broker's prefix"
    );
    assert!(
        !first_round.body.contains("delete_forecast"),
        "a tool hidden by tool_overrides never reaches the model"
    );
    assert_eq!(
        weather.tool_call_count("get_weather"),
        1,
        "the discovered tool is callable"
    );
}

/// With room for one backend session, a slot the broker failed to release
/// would refuse the next Responses request's call. A backend error must
/// release it through the completion hook.
#[test]
fn broker_releases_its_session_slot_after_a_backend_error() {
    let model = start_tool_round_model();
    let weather = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        tools_call_not_found: true,
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let proxy = start_proxy(&one_session_config(model.port(), &weather));

    for attempt in 1..=2 {
        let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request_body(false)));
        assert_eq!(
            parse_status(&raw),
            200,
            "request {attempt} completes with a tool error: {raw}"
        );
        assert_eq!(
            weather.tool_call_count("get_weather"),
            attempt,
            "request {attempt}'s call reaches the server, so the earlier slot was released"
        );
    }
}

/// A call the connector abandons at its timeout closes the connector's MCP
/// session. The broker ends the backend session with it, so the next call
/// opens a new one instead of reusing a session left mid-call.
#[test]
fn abandoned_call_does_not_leave_its_backend_session_in_use() {
    let model = StatefulCapturingBackend::new(vec![
        (200, function_call_round("resp_1", &[("call_1", ALLOWED_TOOL)])),
        (200, function_call_round("resp_2", &[("call_2", ALLOWED_TOOL)])),
        (200, final_round("resp_3")),
    ])
    .start_with_shutdown();
    let weather = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        tool_call_delay: Some(Duration::from_millis(500)),
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let config = example_config_with(model.port(), &weather, |yaml| {
        replace_once(
            &yaml,
            "              - filter: openai_mcp_connector\n",
            "              - filter: openai_mcp_connector\n                call_timeout_ms: 200\n",
        )
    });
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request_body(false)));

    assert_eq!(parse_status(&raw), 200, "timed-out calls are tool errors: {raw}");
    let sessions = weather.session_ids_for("tools/call");
    // Plain `assert!` keeps session ids out of the failure output.
    assert!(sessions.len() == 2, "both calls reach the server");
    assert!(
        sessions[0] != sessions[1],
        "the second call must not reuse the session its abandoned call was on"
    );
}

/// A client that drops the Responses stream while a call is in flight must
/// not leave the broker's session slot held.
#[test]
fn broker_releases_its_session_slot_when_the_client_drops_the_stream() {
    let model = start_tool_round_model();
    let weather = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        tool_call_delay: Some(Duration::from_secs(1)),
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let proxy = start_proxy(&one_session_config(model.port(), &weather));

    let mut dropped = TcpStream::connect(proxy.addr()).unwrap();
    dropped
        .write_all(json_post("/v1/responses", &request_body(true)).as_bytes())
        .unwrap();
    wait_for(|| weather.tool_call_count("get_weather") == 1);
    drop(dropped);

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request_body(false)));

    assert_eq!(parse_status(&raw), 200, "the next request succeeds: {raw}");
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    let call = response["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "mcp_call")
        .unwrap();
    assert!(call["error"].is_null(), "the next request's call succeeds: {call:#}");
    assert_eq!(weather.tool_call_count("get_weather"), 2);
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// A model that asks for the allowed tool once per Responses request, then
/// answers; streamed when the request streams.
fn start_tool_round_model() -> praxis_test_utils::StatefulCapturingGuard {
    start_body_aware_backend(|body| {
        let round = if body.contains("function_call_output") {
            final_round("resp_final")
        } else if body.contains(r#""stream":true"#) {
            streamed_function_call_round("resp_tool", "call_1", ALLOWED_TOOL)
        } else {
            function_call_round("resp_tool", &[("call_1", ALLOWED_TOOL)])
        };
        (200, round)
    })
}

/// [`example_config`] with room for a single backend session.
fn one_session_config(model_port: u16, weather: &McpMockServerGuard) -> praxis_core::config::Config {
    example_config_with(model_port, weather, |yaml| {
        replace_once(
            &yaml,
            "                        handshake_timeout_ms: 5000\n",
            "                        handshake_timeout_ms: 5000\n                        max_sessions: 1\n",
        )
    })
}

/// [`example_config`] with the weather server's tools discovered instead of
/// listed, and `delete_forecast` hidden.
fn discovery_config(model_port: u16, weather: &McpMockServerGuard) -> praxis_core::config::Config {
    example_config_with(model_port, weather, |yaml| {
        replace_once(
            &yaml,
            "                          tools:\n\
             \x20                           - name: get_weather\n\
             \x20                             description: Get the weather for a location\n\
             \x20                           - name: delete_forecast\n\
             \x20                             description: Delete a stored forecast\n",
            "                          discover: true\n\
             \x20                         tool_overrides:\n\
             \x20                           - name: delete_forecast\n\
             \x20                             hidden: true\n",
        )
    })
}

/// Session-enforcing weather server with the two broker tools.
fn start_weather_server() -> McpMockServerGuard {
    start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        tools: vec![
            McpToolFixture::new("get_weather"),
            McpToolFixture::new("delete_forecast"),
        ],
        ..McpMockConfig::default()
    })
}

/// The example config, pointed at the test backends and the absolute policy
/// document.
fn example_config(model_port: u16, weather: &McpMockServerGuard) -> praxis_core::config::Config {
    example_config_with(model_port, weather, |yaml| yaml)
}

/// `yaml` with its one occurrence of `from` replaced by `to`.
fn replace_once(yaml: &str, from: &str, to: &str) -> String {
    assert!(yaml.contains(from), "the edit must apply to the example");
    yaml.replacen(from, to, 1)
}

/// [`example_config`] with `edit` applied to the example YAML.
fn example_config_with(
    model_port: u16,
    weather: &McpMockServerGuard,
    edit: impl FnOnce(String) -> String,
) -> praxis_core::config::Config {
    let path = example_config_path("openai/responses/mcp-broker-chain.yaml");
    let yaml = edit(std::fs::read_to_string(path).unwrap());
    let policy = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/configs/openai/responses/mcp-broker-chain.ppe.yaml")
        .canonicalize()
        .unwrap();
    let yaml = yaml.replacen(
        "examples/configs/openai/responses/mcp-broker-chain.ppe.yaml",
        &policy.to_string_lossy(),
        1,
    );
    let yaml = patch_yaml(
        &yaml,
        free_port(),
        &HashMap::from([("127.0.0.1:3001", model_port), ("127.0.0.1:8001", weather.port())]),
    );
    praxis_core::config::Config::from_yaml(&yaml).unwrap()
}

/// A Responses request using the `tools` connector, sequential tool calls.
fn request_body(stream: bool) -> String {
    serde_json::json!({
        "model": "gpt-4.1",
        "input": "What is the weather in Paris?",
        "stream": stream,
        "parallel_tool_calls": false,
        "tools": [{
            "type": "mcp",
            "server_label": "tools",
            "connector_id": "tools",
            "authorization": TOOL_TOKEN,
            "require_approval": "never"
        }]
    })
    .to_string()
}

/// A model round asking for each `(call_id, name)` tool call.
fn function_call_round(id: &str, calls: &[(&str, &str)]) -> String {
    let output: Vec<serde_json::Value> = calls
        .iter()
        .map(|(call_id, name)| {
            serde_json::json!({
                "type": "function_call",
                "id": format!("fc_{call_id}"),
                "call_id": call_id,
                "name": name,
                "arguments": "{}",
                "status": "completed"
            })
        })
        .collect();
    serde_json::json!({"id": id, "object": "response", "status": "completed", "output": output}).to_string()
}

/// The model's final assistant message.
fn final_round(id: &str) -> String {
    serde_json::json!({
        "id": id,
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Sunny."}]
        }]
    })
    .to_string()
}

/// One SSE event with its `type` set.
fn sse_event(event: &str, mut payload: serde_json::Value) -> String {
    payload["type"] = serde_json::Value::String(event.to_owned());
    format!("event: {event}\ndata: {payload}\n\n")
}

/// A streamed model round asking for one tool call.
fn streamed_function_call_round(id: &str, call_id: &str, name: &str) -> String {
    let item = serde_json::json!({
        "type": "function_call",
        "id": format!("fc_{call_id}"),
        "call_id": call_id,
        "name": name,
        "arguments": "{}",
        "status": "completed"
    });
    [
        sse_event(
            "response.created",
            serde_json::json!({"response": {"id": id, "object": "response", "status": "in_progress", "output": []}, "sequence_number": 0}),
        ),
        sse_event(
            "response.output_item.added",
            serde_json::json!({"response_id": id, "output_index": 0, "item": item, "sequence_number": 1}),
        ),
        sse_event(
            "response.function_call_arguments.done",
            serde_json::json!({"response_id": id, "item_id": item["id"], "output_index": 0, "arguments": "{}", "sequence_number": 2}),
        ),
        sse_event(
            "response.completed",
            serde_json::json!({"response": {"id": id, "object": "response", "status": "completed", "output": [item]}, "sequence_number": 3}),
        ),
    ]
    .concat()
}

/// The model's final assistant message, streamed.
fn streamed_final_round(id: &str) -> String {
    let message = serde_json::json!({
        "type": "message",
        "id": "msg_final",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Sunny."}]
    });
    [
        sse_event(
            "response.created",
            serde_json::json!({"response": {"id": id, "object": "response", "status": "in_progress", "output": []}, "sequence_number": 0}),
        ),
        sse_event(
            "response.output_text.delta",
            serde_json::json!({"response_id": id, "item_id": "msg_final", "output_index": 0, "content_index": 0, "delta": "Sunny.", "sequence_number": 1}),
        ),
        sse_event(
            "response.completed",
            serde_json::json!({"response": {"id": id, "object": "response", "status": "completed", "output": [message]}, "sequence_number": 2}),
        ),
    ]
    .concat()
}

/// Whether `headers` has `name` (case-insensitive) set to `value`.
fn has_header(headers: &[(String, String)], name: &str, value: &str) -> bool {
    headers
        .iter()
        .any(|(header, current)| header.eq_ignore_ascii_case(name) && current == value)
}

/// Poll `condition` for up to five seconds.
fn wait_for(condition: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !condition() {
        assert!(Instant::now() < deadline, "condition not met within five seconds");
        std::thread::sleep(Duration::from_millis(20));
    }
}
