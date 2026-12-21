// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the anthropic/mcp-broker-chain.yaml example.
//!
//! `anthropic_mcp_connector` serves a `broker_path` connector, selected by the
//! request's `mcp_servers[].name`, through the `mcp` broker in its outbound
//! chain: the broker answers the connector's MCP session itself, opens one
//! backend session on the server's cluster, and `policy` decides each call by
//! its broker tool name. Counts come from what the MCP server received.

use std::{
    collections::HashMap,
    io::{Read as _, Write as _},
    net::TcpStream,
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

use praxis_test_utils::{
    McpMockConfig, McpMockServerGuard, McpToolFixture, StatefulCapturingBackend, example_config_path, free_port,
    http_send, json_post, json_post_with_header, parse_body, parse_status, patch_yaml,
    start_mcp_mock_server_with_config, start_proxy,
};
use serde_json::{Value, json};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Example under test.
const EXAMPLE: &str = "anthropic/mcp-broker-chain.yaml";

/// Policy document the example references by its repository path.
const POLICY: &str = "examples/configs/anthropic/mcp-broker-chain.ppe.yaml";

/// Model served by the native Messages backend.
const MODEL: &str = "openai/gpt-oss-20b";

/// Credential the client puts on the `mcp_servers` entry.
const TOOL_TOKEN: &str = "anthropic-broker-token";

/// Address the client declares; never dialed for a `broker_path` connector.
const DECLARED_URL: &str = "https://unused.example/mcp";

/// Name the model uses for the allowed broker tool.
const ALLOWED_TOOL: &str = "tools__weather_get_weather";

/// Name the model uses for the tool `policy` denies.
const DENIED_TOOL: &str = "tools__weather_delete_forecast";

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn broker_in_connector_chain_serves_session_policy_and_credentials() {
    let model = StatefulCapturingBackend::new(vec![
        (200, tool_round("msg_1", &[("toolu_1", ALLOWED_TOOL)])),
        (
            200,
            tool_round("msg_2", &[("toolu_2", ALLOWED_TOOL), ("toolu_3", DENIED_TOOL)]),
        ),
        (200, answer_round("msg_3")),
    ])
    .start_with_shutdown();
    let weather = start_weather_server();
    let proxy = start_proxy(&example_config(model.port(), &weather));

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/messages", &request_body(false, &toolset())),
    );

    assert_eq!(parse_status(&raw), 200, "Messages request should succeed: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    let blocks = response["content"].as_array().unwrap();
    let uses: Vec<&Value> = blocks.iter().filter(|b| b["type"] == "mcp_tool_use").collect();
    let results: Vec<&Value> = blocks.iter().filter(|b| b["type"] == "mcp_tool_result").collect();
    assert_eq!(
        uses.len(),
        3,
        "every model tool call gets an mcp_tool_use block: {response:#}"
    );
    assert!(
        uses.iter().all(|block| block["server_name"] == "tools"),
        "blocks carry the request's server name: {response:#}"
    );
    assert_eq!(
        uses[0]["name"], "weather_get_weather",
        "the client sees the broker tool name"
    );
    assert_eq!(results[0]["is_error"], false, "the allowed call succeeds: {response:#}");
    assert!(
        results[0]["content"]
            .to_string()
            .contains("mock result for get_weather"),
        "the allowed call returns the server result: {response:#}"
    );
    assert_eq!(
        results[2]["is_error"], true,
        "the denied call is a tool error: {response:#}"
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
    assert!(
        weather
            .received_requests()
            .iter()
            .filter(|r| r.json_rpc_method.as_deref() == Some("tools/call"))
            .all(|r| r.body.contains(r#""city":"Paris""#)),
        "the model's arguments reach the server through the broker's schema check"
    );
    let sessions = weather.session_ids_for("tools/call");
    assert!(
        sessions
            .iter()
            .all(|session| *session == sessions[0] && session.is_some()),
        "both calls reuse the one backend session"
    );
    assert!(
        !weather.received_requests().iter().any(|r| r.http_method == "GET"),
        "the broker answers the connector's GET stream itself"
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
        assert!(
            !request.body.contains(DECLARED_URL),
            "the declared url never reaches the inference backend"
        );
    }

    wait_for(|| weather.received_requests().iter().any(|r| r.http_method == "DELETE"));
    assert_eq!(
        weather
            .received_requests()
            .iter()
            .filter(|r| r.http_method == "DELETE")
            .count(),
        1,
        "the server receives the one backend session's DELETE when the request ends"
    );
}

#[test]
fn unknown_server_name_is_rejected_without_dialing() {
    let model = StatefulCapturingBackend::new(vec![(200, answer_round("msg_1"))]).start_with_shutdown();
    let weather = start_weather_server();
    let proxy = start_proxy(&example_config(model.port(), &weather));
    let mut body: Value = serde_json::from_str(&request_body(false, &toolset())).unwrap();
    body["mcp_servers"][0]["name"] = json!("other");
    body["mcp_servers"][0]["url"] = json!(format!("http://{}/mcp", weather.endpoint()));
    body["tools"][0]["mcp_server_name"] = json!("other");

    let raw = http_send(proxy.addr(), &json_post("/v1/messages", &body.to_string()));

    assert_eq!(parse_status(&raw), 400, "{raw}");
    let error: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(
        !error.to_string().contains(&weather.endpoint()),
        "the error does not echo the declared url"
    );
    assert!(model.requests().is_empty(), "the model is never called");
    assert!(
        weather.received_requests().is_empty(),
        "a URL matching the server itself is still never dialed"
    );
}

/// An `mcp_toolset` `configs` entry names the broker's prefixed tool.
#[test]
fn toolset_configs_use_the_broker_tool_names() {
    let model = StatefulCapturingBackend::new(vec![(200, answer_round("msg_1"))]).start_with_shutdown();
    let weather = start_weather_server();
    let proxy = start_proxy(&example_config(model.port(), &weather));
    let toolset = json!({
        "type": "mcp_toolset",
        "mcp_server_name": "tools",
        "default_config": {"enabled": false},
        "configs": {"weather_get_weather": {"enabled": true}},
    });

    let raw = http_send(proxy.addr(), &json_post("/v1/messages", &request_body(false, &toolset)));

    assert_eq!(parse_status(&raw), 200, "{raw}");
    let first: Value = serde_json::from_str(&model.requests()[0].body).unwrap();
    let names: Vec<&str> = first["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, [ALLOWED_TOOL], "only the enabled broker tool reaches the model");
}

/// The client receives the MCP result while the final model round is still
/// open, so the reply streams before the Messages exchange completes. The
/// connector sends a round's results ahead of the next round's first bytes, so
/// the model holds the final round after its first event.
#[test]
fn broker_in_connector_chain_streams_mcp_results_before_completion() {
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let model = start_held_model(Arc::clone(&gate));
    let weather = start_weather_server();
    let proxy = start_proxy(&example_config(model, &weather));

    let mut client = TcpStream::connect(proxy.addr()).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    client
        .write_all(json_post("/v1/messages", &request_body(true, &toolset())).as_bytes())
        .unwrap();
    let mut received = Vec::new();
    let mut chunk = [0_u8; 4096];
    while !String::from_utf8_lossy(&received).contains("\"mcp_tool_result\"") {
        let read = client
            .read(&mut chunk)
            .expect("the MCP result arrives while the final round is held");
        assert!(read > 0, "the stream ended before the MCP result");
        received.extend_from_slice(&chunk[..read]);
    }
    assert!(
        !String::from_utf8_lossy(&received).contains("message_stop"),
        "the exchange is still open when the MCP result arrives"
    );
    let (released, signal) = &*gate;
    *released.lock().unwrap() = true;
    signal.notify_all();
    client.read_to_end(&mut received).unwrap();

    let stream = String::from_utf8_lossy(&received);
    assert!(
        stream.contains("message_stop"),
        "the stream ends with message_stop: {stream}"
    );
    assert_eq!(weather.tool_call_count("get_weather"), 1);
}

/// With `discover: true`, the broker learns the server's tools from the
/// server's own `tools/list`, sent with the caller's credential, and answers
/// the connector's `tools/list` from that listing.
#[test]
fn broker_in_connector_chain_discovers_server_tools() {
    let model = StatefulCapturingBackend::new(vec![
        (200, tool_round("msg_1", &[("toolu_1", ALLOWED_TOOL)])),
        (200, answer_round("msg_2")),
    ])
    .start_with_shutdown();
    let weather = start_weather_server();
    let proxy = start_proxy(&discovery_config(model.port(), &weather));

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/messages", &request_body(false, &toolset())),
    );

    assert_eq!(parse_status(&raw), 200, "Messages request should succeed: {raw}");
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

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// A streaming native model: the first round asks for the allowed tool; the
/// final round sends its first event, then waits for `gate` before finishing.
/// Returns the model's port.
fn start_held_model(gate: Arc<(Mutex<bool>, Condvar)>) -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                let body = read_request_body(&mut stream);
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n")
                    .unwrap();
                if !body.contains("tool_result") {
                    stream
                        .write_all(streamed_tool_round("msg_1", "toolu_1", ALLOWED_TOOL).as_bytes())
                        .unwrap();
                    return;
                }
                let answer = streamed_answer_round("msg_2");
                let (first, rest) = answer.split_once("\n\n").unwrap();
                stream.write_all(format!("{first}\n\n").as_bytes()).unwrap();
                stream.flush().unwrap();
                let (released, signal) = &*gate;
                let guard = released.lock().unwrap();
                let (_guard, wait) = signal
                    .wait_timeout_while(guard, Duration::from_secs(10), |released| !*released)
                    .unwrap();
                if !wait.timed_out() {
                    stream.write_all(rest.as_bytes()).unwrap();
                }
            });
        }
    });
    port
}

/// Read one HTTP/1.1 request with a `content-length` body; return the body.
fn read_request_body(stream: &mut TcpStream) -> String {
    let mut raw = Vec::new();
    let mut byte = [0_u8; 1];
    while !raw.ends_with(b"\r\n\r\n") {
        assert_eq!(stream.read(&mut byte).unwrap(), 1, "request headers end early");
        raw.push(byte[0]);
    }
    let headers = String::from_utf8_lossy(&raw).to_ascii_lowercase();
    let length: usize = headers
        .lines()
        .find_map(|line| line.strip_prefix("content-length:"))
        .map_or(0, |value| value.trim().parse().unwrap());
    let mut body = vec![0_u8; length];
    stream.read_exact(&mut body).unwrap();
    String::from_utf8(body).unwrap()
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

/// [`example_config`] with the weather server's tools discovered instead of
/// listed, and `delete_forecast` hidden.
fn discovery_config(model_port: u16, weather: &McpMockServerGuard) -> praxis_core::config::Config {
    example_config_with(model_port, weather, |yaml| {
        let start = yaml
            .find("                          tools:\n")
            .expect("the example lists static tools");
        let end = yaml[start..]
            .find("\n\n")
            .map_or(yaml.len(), |offset| start + offset + 1);
        let from = yaml[start..end].to_owned();
        assert!(
            from.contains("- name: delete_forecast"),
            "the edit must cover the whole catalog"
        );
        yaml.replacen(
            &from,
            "                          discover: true\n\
             \x20                         tool_overrides:\n\
             \x20                           - name: delete_forecast\n\
             \x20                             hidden: true\n",
            1,
        )
    })
}

/// [`example_config`] with `edit` applied to the example YAML.
fn example_config_with(
    model_port: u16,
    weather: &McpMockServerGuard,
    edit: impl FnOnce(String) -> String,
) -> praxis_core::config::Config {
    let yaml = edit(std::fs::read_to_string(example_config_path(EXAMPLE)).unwrap());
    let policy = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(POLICY)
        .canonicalize()
        .unwrap();
    let yaml = yaml.replacen(POLICY, &policy.to_string_lossy(), 1);
    let yaml = patch_yaml(
        &yaml,
        free_port(),
        &HashMap::from([("127.0.0.1:3001", model_port), ("127.0.0.1:8001", weather.port())]),
    );
    praxis_core::config::Config::from_yaml(&yaml).unwrap()
}

/// The toolset exposing every broker tool.
fn toolset() -> Value {
    json!({"type": "mcp_toolset", "mcp_server_name": "tools"})
}

/// A Messages request selecting the `tools` connector by name.
fn request_body(stream: bool, toolset: &Value) -> String {
    json!({
        "model": MODEL,
        "max_tokens": 256,
        "stream": stream,
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
        "mcp_servers": [{
            "type": "url",
            "url": DECLARED_URL,
            "name": "tools",
            "authorization_token": TOOL_TOKEN,
        }],
        "tools": [toolset],
    })
    .to_string()
}

/// A native Messages round asking for each `(id, name)` tool call.
fn tool_round(id: &str, calls: &[(&str, &str)]) -> String {
    let content: Vec<Value> = calls
        .iter()
        .map(|(call_id, name)| json!({"type": "tool_use", "id": call_id, "name": name, "input": {"city": "Paris"}}))
        .collect();
    json!({
        "id": id, "type": "message", "role": "assistant", "model": MODEL,
        "content": content,
        "stop_reason": "tool_use", "stop_sequence": null,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    })
    .to_string()
}

/// The model's final native Messages answer.
fn answer_round(id: &str) -> String {
    json!({
        "id": id, "type": "message", "role": "assistant", "model": MODEL,
        "content": [{"type": "text", "text": "It is sunny in Paris."}],
        "stop_reason": "end_turn", "stop_sequence": null,
        "usage": {"input_tokens": 20, "output_tokens": 7},
    })
    .to_string()
}

/// One Messages SSE event.
fn sse_event(payload: &Value) -> String {
    format!("event: {}\ndata: {payload}\n\n", payload["type"].as_str().unwrap())
}

/// A streamed native round asking for one tool call.
fn streamed_tool_round(id: &str, call_id: &str, name: &str) -> String {
    [
        json!({"type": "message_start", "message": {"id": id, "type": "message", "role": "assistant", "model": MODEL, "content": [], "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 10, "output_tokens": 0}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": call_id, "name": name, "input": {}}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"city\":\"Paris\"}"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null}, "usage": {"output_tokens": 5}}),
        json!({"type": "message_stop"}),
    ]
    .iter()
    .map(sse_event)
    .collect()
}

/// The model's final answer, streamed.
fn streamed_answer_round(id: &str) -> String {
    [
        json!({"type": "message_start", "message": {"id": id, "type": "message", "role": "assistant", "model": MODEL, "content": [], "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 20, "output_tokens": 0}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Sunny."}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": 7}}),
        json!({"type": "message_stop"}),
    ]
    .iter()
    .map(sse_event)
    .collect()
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

// -----------------------------------------------------------------------------
// Per-caller identity across agent-loop rounds
// -----------------------------------------------------------------------------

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

/// [`example_config`] with the connector forwarding the per-user credential and
/// the per-caller policy document in its place.
fn caller_identity_config(
    model_port: u16,
    weather: &McpMockServerGuard,
    dir: &std::path::Path,
) -> praxis_core::config::Config {
    example_config_with(model_port, weather, |yaml| {
        let policy = dir.join("policy.yaml").to_string_lossy().into_owned();
        yaml.replacen(POLICY, &policy, 1).replacen(
            "              - filter: anthropic_mcp_connector\n                connectors:\n",
            "              - filter: anthropic_mcp_connector\n                forward_headers:\n                  \
                 - x-user-dept-key\n                connectors:\n",
            1,
        )
    })
}

/// Per-caller allow and deny on a hosted MCP call in a re-entry round (#2393).
///
/// The model emits the tool call in round one; `anthropic_mcp_connector`
/// dispatches `tools/call` on the iterative request router's re-entry round,
/// whose request begins with empty headers. The connector captures its
/// `forward_headers` selection on the initial round and re-sends it on every
/// later round, so the outbound-chain `policy` resolves each caller on the
/// re-entry call: the allowed caller's call executes on the server and the
/// denied caller's never reaches it.
#[test]
fn policy_decides_per_caller_on_the_reentry_round() {
    let model = StatefulCapturingBackend::new(vec![
        (200, tool_round("msg_1", &[("toolu_1", ALLOWED_TOOL)])),
        (200, answer_round("msg_2")),
        (200, tool_round("msg_3", &[("toolu_2", ALLOWED_TOOL)])),
        (200, answer_round("msg_4")),
    ])
    .start_with_shutdown();
    let weather = start_weather_server();
    let dir = tempfile::tempdir().expect("policy tempdir");
    write_caller_policy(dir.path());
    let proxy = start_proxy(&caller_identity_config(model.port(), &weather, dir.path()));

    // The allowed caller: the captured credential reaches the re-entry
    // dispatch, the outbound-chain policy admits the subject, and the server
    // executes the call.
    let alice = json_post_with_header(
        "/v1/messages",
        &request_body(false, &toolset()),
        "x-user-dept-key: Bearer dept-test-alice",
    );
    let raw = http_send(proxy.addr(), &alice);
    assert_eq!(parse_status(&raw), 200, "the allowed caller's request succeeds: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    let results: Vec<&Value> = response["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|block| block["type"] == "mcp_tool_result")
        .collect();
    assert_eq!(results.len(), 1, "one dispatched call: {response:#}");
    assert_eq!(results[0]["is_error"], false, "the allowed call succeeds: {response:#}");
    assert_eq!(weather.tool_call_count("get_weather"), 1);

    // The denied caller: authenticated, so discovery succeeds, but the
    // re-entry call is denied by the per-caller rule and never reaches the
    // server.
    let bob = json_post_with_header(
        "/v1/messages",
        &request_body(false, &toolset()),
        "x-user-dept-key: Bearer dept-test-bob",
    );
    let raw = http_send(proxy.addr(), &bob);
    assert_eq!(
        parse_status(&raw),
        200,
        "a denied tool is a tool error, not a request error: {raw}"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    let results: Vec<&Value> = response["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|block| block["type"] == "mcp_tool_result")
        .collect();
    assert_eq!(results.len(), 1, "one dispatched call: {response:#}");
    assert_eq!(
        results[0]["is_error"], true,
        "the denied call is a tool error: {response:#}"
    );
    assert_eq!(
        weather.tool_call_count("get_weather"),
        1,
        "the denied re-entry call never reaches the server"
    );
    assert_eq!(
        model.requests().len(),
        4,
        "each caller's loop runs one dispatch round and one final round"
    );
}
