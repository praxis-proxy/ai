// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Acceptance tests proving `examples/configs/openai/responses/client-tool-compat.yaml`
//! restores Codex's real default-profile tool declarations losslessly, in both
//! buffered and streaming mode, and fails closed on unsupported or malformed backend
//! output.
//!
//! `codex_default_profile_capture` captured two sanitized Codex 0.172.0 first-turn
//! requests directly off the wire: `fixtures/codex-cli/default-profile-first-request.json`
//! and `default-profile-mcp-first-request.json`. Of the tools Codex actually declares
//! in those captures, exactly two are the "rich" client-owned shapes
//! `openai_client_tool_compat` lowers and restores — the `custom` `apply_patch` tool
//! and the client-executed `tool_search` tool — identically in both fixtures. Every
//! other declared tool (`exec_command`, `write_stdin`, `request_user_input`,
//! `view_image`, `get_goal`, `create_goal`, `update_goal`, and in the MCP fixture
//! `list_mcp_resources`/`list_mcp_resource_templates`/`read_mcp_resource`) is a plain
//! `function` tool the backend already understands natively, plus one hosted
//! `web_search` tool `openai_client_tool_compat` never touches. There is no
//! `namespace`-type tool and no rich `shell`-type tool in Codex's real default
//! profile; that coverage lives in `openai_client_tool_compat/tests.rs`'s synthetic
//! unit tests, not here.
//!
//! The MCP fixture's configured `weather` server does not change this: Codex 0.172.0
//! *defers* that server's `get_weather` tool rather than declaring it up front — the
//! request's `tools` array never contains it, and the only trace is a developer-message
//! line listing `mcp__weather` under "Deferred tool namespaces". The real MCP tool only
//! reaches the model on a later turn, once a client-executed `tool_search` call returns
//! a `tool_search_output` that `openai_client_tool_compat` hoists into a namespace
//! (`collect_discovered_tools`/`tool_search_output_is_hoistable`/`merge_discovered_tools`
//! in `openai_client_tool_compat/mod.rs`). Neither fixture's first request exercises
//! that hoist-and-restore path, so namespace-tool lowering/restoration is not covered
//! here; it remains covered only by the synthetic unit tests in
//! `openai_client_tool_compat/tests.rs`.
//!
//! These tests POST the captured fixture bodies through a pipeline built from the
//! shipped example config, with a scripted backend standing in for the model. They
//! never spawn the real Codex binary.
//!
//! ## The private lowered name
//!
//! `openai_client_tool_compat` lowers each rich tool to a private `function` name
//! before forwarding the request upstream. For a top-level (non-namespaced) tool
//! this is deterministic, not discovered: `lower_custom` claims the tool's own
//! declared name verbatim (so `apply_patch` lowers to a function literally named
//! `apply_patch`), and `lower_tool_search` always claims the fixed name
//! `tool_search` (see `apis/src/openai/responses/openai_client_tool_compat/mod.rs`).
//! So the scripted backend replies below are authored directly against those names,
//! and separately verified against the request Praxis actually sent upstream.

use std::{collections::HashMap, time::Duration};

use praxis_test_utils::{
    CapturedHttpRequest, HttpBackendEvent, HttpBackendGuard, HttpServerAction, example_config_path, free_port,
    http_send, json_post, parse_body, parse_header, parse_status, patch_yaml, start_proxy, start_scripted_http_backend,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

use super::opencode::fixture_path;

/// A patch satisfying the pinned Codex `apply_patch` grammar.
const VALID_PATCH: &str = "*** Begin Patch\n*** Add File: hello.txt\n+hello world\n*** End Patch\n";

/// A backend `function_call` arguments payload that cannot satisfy the pinned
/// `apply_patch` grammar: freeform text with none of the required patch headers.
const MALFORMED_PATCH: &str = "this is not a patch";

/// The exact buffered lossy-restore rejection text for a malformed `apply_patch`
/// backend call (the buffered rejection names the client's declared tool, not the
/// private lowered wire name — which happens to be the same string here, since a
/// top-level custom tool's lowered name is its own declared name).
const LOSSY_RESTORE_MESSAGE: &str =
    "backend returned a custom_tool_call function call for tool 'apply_patch' that cannot be restored losslessly";

// -----------------------------------------------------------------------------
// Fixture and config loading
// -----------------------------------------------------------------------------

/// Load a Codex capture fixture (see `codex_default_profile_capture`) as a mutable JSON value.
fn load_fixture(name: &str) -> Value {
    let path = fixture_path(&format!("codex-cli/{name}"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read fixture {}: {err}", path.display()));
    serde_json::from_str(&text).expect("Codex capture fixture should be valid JSON")
}

/// Build the shipped `client-tool-compat.yaml` example, pointed at `proxy_port` and
/// `backend_port`, with its SQLite store redirected to a private temp database.
fn client_tool_compat_config(proxy_port: u16, backend_port: u16, db_url: &str) -> praxis_core::config::Config {
    let path = example_config_path("openai/responses/client-tool-compat.yaml");
    let yaml = std::fs::read_to_string(path).expect("read client-tool-compat example");
    let yaml = yaml.replace("sqlite://responses.db?mode=rwc", db_url);
    let yaml = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", backend_port)]));
    praxis_core::config::Config::from_yaml(&yaml).expect("parse client-tool-compat config")
}

/// Every plain `function`-typed tool name a fixture's `tools` array declares.
/// `apply_patch` (`custom`) and `tool_search` are excluded by construction: neither
/// is declared with `"type":"function"`.
fn plain_function_tool_names(tools: &[Value]) -> Vec<&str> {
    tools
        .iter()
        .filter(|tool| tool["type"] == "function")
        .filter_map(|tool| tool["name"].as_str())
        .collect()
}

/// Wait for the one request the scripted backend should receive.
async fn next_request(backend: &mut HttpBackendGuard) -> CapturedHttpRequest {
    let event = tokio::time::timeout(Duration::from_secs(5), backend.next_event())
        .await
        .expect("scripted backend should receive the lowered request within five seconds")
        .expect("scripted backend event channel should remain open");
    let HttpBackendEvent::Request(request) = event else {
        panic!("expected a captured HTTP request, got {event:?}");
    };
    request
}

/// Assert that no request ever reaches the scripted backend within a short window —
/// used to prove a fail-closed rejection short-circuits before any upstream call.
async fn assert_backend_never_contacted(backend: &mut HttpBackendGuard) {
    let outcome = tokio::time::timeout(Duration::from_millis(200), backend.next_event()).await;
    assert!(
        outcome.is_err(),
        "the backend must never be contacted when the request fails closed: {outcome:?}"
    );
}

// -----------------------------------------------------------------------------
// Buffered and streaming restoration through the real default profile
// -----------------------------------------------------------------------------

/// Scripted backend reply: lowered `function_call`s for `apply_patch` (a valid
/// patch) and `tool_search` (valid arguments), the two rich tools Codex's default
/// profile actually declares.
fn restoring_backend_response() -> Value {
    json!({
        "id": "resp_codex_default",
        "object": "response",
        "status": "completed",
        "output": [
            {
                "type": "function_call",
                "id": "fc_ap1",
                "call_id": "call_ap1",
                "name": "apply_patch",
                "arguments": json!({"input": VALID_PATCH}).to_string(),
                "status": "completed"
            },
            {
                "type": "function_call",
                "id": "fc_ts1",
                "call_id": "call_ts1",
                "name": "tool_search",
                "arguments": r#"{"query":"apply a patch"}"#,
                "status": "completed"
            }
        ]
    })
}

/// Assert that `restored` carries the `apply_patch` and `tool_search` output items
/// restored to their canonical typed shapes, never the private lowered
/// `function_call` form.
fn assert_output_restored_losslessly(output: &[Value]) {
    let apply_patch = output
        .iter()
        .find(|item| item["type"] == "custom_tool_call")
        .unwrap_or_else(|| panic!("apply_patch should restore to a custom_tool_call: {output:?}"));
    assert_eq!(apply_patch["name"], "apply_patch", "restored custom tool name");
    assert_eq!(apply_patch["call_id"], "call_ap1", "restored custom call_id");
    assert_eq!(apply_patch["input"], VALID_PATCH, "the exact patch bytes are restored");

    let tool_search = output
        .iter()
        .find(|item| item["type"] == "tool_search_call")
        .unwrap_or_else(|| panic!("tool_search should restore to a tool_search_call: {output:?}"));
    assert_eq!(tool_search["execution"], "client", "restored client execution marker");
    assert_eq!(tool_search["call_id"], "call_ts1", "restored tool_search call_id");
    assert_eq!(
        tool_search["arguments"],
        json!({"query": "apply a patch"}),
        "tool_search arguments parsed back to a structured object"
    );

    assert!(
        output.iter().all(|item| item["type"] != "function_call"),
        "no lowered function_call may reach the client: {output:?}"
    );
}

/// Drive `fixture_name` through the pipeline buffered (`stream: false`) and assert
/// both the client-visible restoration and the backend-visible lowering.
async fn assert_fixture_restores_losslessly_buffered(fixture_name: &str, db_label: &str) {
    let mut fixture = load_fixture(fixture_name);
    fixture["stream"] = json!(false);
    let declared_tools = fixture["tools"].as_array().expect("fixture tools array");
    let plain_names = plain_function_tool_names(declared_tools);
    assert!(
        !plain_names.is_empty(),
        "the fixture should declare at least one plain function tool: {fixture_name}"
    );

    let mut backend = start_scripted_http_backend(
        "POST",
        "/v1/responses",
        vec![HttpServerAction::Json {
            status: 200,
            body: restoring_backend_response().to_string(),
        }],
    )
    .await;
    let proxy_port = free_port();
    let db = praxis_test_utils::TempSqlite::new(db_label);
    let config = client_tool_compat_config(proxy_port, backend.port(), db.url());
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &fixture.to_string()));

    assert_eq!(
        parse_status(&raw),
        200,
        "buffered restoration of {fixture_name} should return 200: {raw}"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("client response should be JSON");
    let output = response["output"].as_array().expect("response output array");
    assert_eq!(output.len(), 2, "two restored output items: {response}");
    assert_output_restored_losslessly(output);

    // Request phase: every declared tool reached the backend, lowered or not.
    let request = next_request(&mut backend).await;
    let backend_body: Value = serde_json::from_slice(&request.body).expect("backend request body should be JSON");
    let backend_tools = backend_body["tools"].as_array().expect("backend tools array");
    assert_eq!(
        backend_tools.len(),
        declared_tools.len(),
        "lowering must not drop or add declared tools: {backend_body}"
    );
    assert!(
        backend_tools
            .iter()
            .all(|tool| tool["type"] != "custom" && tool["type"] != "tool_search"),
        "no rich custom or tool_search tool may reach the backend: {backend_body}"
    );
    let apply_patch_tool = backend_tools
        .iter()
        .find(|tool| tool["name"] == "apply_patch")
        .unwrap_or_else(|| panic!("apply_patch should reach the backend lowered: {backend_body}"));
    assert_eq!(
        apply_patch_tool["type"], "function",
        "apply_patch lowered to a function"
    );
    let tool_search_tool = backend_tools
        .iter()
        .find(|tool| tool["name"] == "tool_search")
        .unwrap_or_else(|| panic!("tool_search should reach the backend lowered: {backend_body}"));
    assert_eq!(
        tool_search_tool["type"], "function",
        "tool_search lowered to a function"
    );

    for name in &plain_names {
        let declared = declared_tools
            .iter()
            .find(|tool| tool["name"] == *name && tool["type"] == "function")
            .unwrap_or_else(|| panic!("fixture should declare the plain tool {name}: {fixture_name}"));
        let forwarded = backend_tools
            .iter()
            .find(|tool| tool["name"] == *name && tool["type"] == "function")
            .unwrap_or_else(|| {
                panic!("plain tool {name} should reach the backend unlowered under its original name: {backend_body}")
            });
        assert_eq!(
            forwarded, declared,
            "plain tool {name} must reach the backend byte-for-byte unchanged, not just under the same name and type"
        );
    }

    let declared_web_search = declared_tools
        .iter()
        .find(|tool| tool["type"] == "web_search")
        .unwrap_or_else(|| panic!("fixture should declare a hosted web_search tool: {fixture_name}"));
    let forwarded_web_search = backend_tools
        .iter()
        .find(|tool| tool["type"] == "web_search")
        .unwrap_or_else(|| panic!("hosted web_search tool should reach the backend unchanged: {backend_body}"));
    assert_eq!(
        forwarded_web_search, declared_web_search,
        "hosted web_search tool must reach the backend byte-for-byte unchanged"
    );
}

/// Codex's real (non-MCP) default-profile first request restores `apply_patch` and
/// `tool_search` losslessly in buffered mode, and every plain function tool
/// (`exec_command`, `write_stdin`, etc.) reaches the backend unlowered.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_profile_first_request_restores_losslessly_buffered() {
    assert_fixture_restores_losslessly_buffered(
        "default-profile-first-request.json",
        "codex_client_tool_compat_default_buffered",
    )
    .await;
}

/// Codex's real MCP-profile first request restores the same way: `apply_patch` and
/// `tool_search` restore identically, and the MCP-resource plain functions
/// (`list_mcp_resources`, etc.) pass through unlowered alongside the others. The
/// configured MCP server's own tool (`get_weather`) is deferred by Codex rather than
/// declared in this first request (see the module doc), so this test does not
/// exercise namespace-tool lowering/restoration — that remains covered only by the
/// synthetic unit tests in `openai_client_tool_compat/tests.rs`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_profile_first_request_restores_losslessly() {
    assert_fixture_restores_losslessly_buffered(
        "default-profile-mcp-first-request.json",
        "codex_client_tool_compat_mcp_buffered",
    )
    .await;
}

/// Render one SSE event line (`event: <type>\ndata: <json>\n\n`).
fn sse_event(event_type: &str, payload: &Value) -> String {
    format!("event: {event_type}\ndata: {payload}\n\n")
}

/// Parse a dechunked SSE body into `(event name, JSON payload)` pairs, skipping any
/// frame whose `data:` is not JSON (e.g. the terminal `[DONE]` sentinel).
fn sse_events(body: &str) -> Vec<(&str, Value)> {
    body.split("\n\n")
        .filter(|frame| !frame.trim().is_empty())
        .filter_map(|frame| {
            let mut event = None;
            let mut data = None;
            for line in frame.lines() {
                if let Some(rest) = line.strip_prefix("event: ") {
                    event = Some(rest);
                } else if let Some(rest) = line.strip_prefix("data: ") {
                    data = serde_json::from_str::<Value>(rest).ok();
                }
            }
            Some((event?, data?))
        })
        .collect()
}

/// The streamed lifecycle for a lowered `apply_patch` call: added -> arguments
/// delta -> arguments done -> item done, all under output index 0.
fn apply_patch_stream_events() -> Vec<String> {
    let arguments = json!({"input": VALID_PATCH}).to_string();
    vec![
        sse_event(
            "response.output_item.added",
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 0,
                "output_index": 0,
                "item": {"type": "function_call", "id": "fc_ap1", "call_id": "call_ap1", "name": "apply_patch", "arguments": ""}
            }),
        ),
        sse_event(
            "response.function_call_arguments.delta",
            &json!({
                "type": "response.function_call_arguments.delta",
                "sequence_number": 1,
                "item_id": "fc_ap1",
                "output_index": 0,
                "delta": arguments
            }),
        ),
        sse_event(
            "response.function_call_arguments.done",
            &json!({
                "type": "response.function_call_arguments.done",
                "sequence_number": 2,
                "item_id": "fc_ap1",
                "output_index": 0,
                "arguments": arguments
            }),
        ),
        sse_event(
            "response.output_item.done",
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 3,
                "output_index": 0,
                "item": {
                    "type": "function_call", "id": "fc_ap1", "call_id": "call_ap1", "name": "apply_patch",
                    "arguments": arguments, "status": "completed"
                }
            }),
        ),
    ]
}

/// The streamed lifecycle for a lowered `tool_search` call: added -> arguments
/// delta -> arguments done -> item done, all under output index 1.
fn tool_search_stream_events() -> Vec<String> {
    let arguments = r#"{"query":"apply a patch"}"#;
    vec![
        sse_event(
            "response.output_item.added",
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 4,
                "output_index": 1,
                "item": {"type": "function_call", "id": "fc_ts1", "call_id": "call_ts1", "name": "tool_search", "arguments": ""}
            }),
        ),
        sse_event(
            "response.function_call_arguments.delta",
            &json!({
                "type": "response.function_call_arguments.delta",
                "sequence_number": 5,
                "item_id": "fc_ts1",
                "output_index": 1,
                "delta": arguments
            }),
        ),
        sse_event(
            "response.function_call_arguments.done",
            &json!({
                "type": "response.function_call_arguments.done",
                "sequence_number": 6,
                "item_id": "fc_ts1",
                "output_index": 1,
                "arguments": arguments
            }),
        ),
        sse_event(
            "response.output_item.done",
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 7,
                "output_index": 1,
                "item": {
                    "type": "function_call", "id": "fc_ts1", "call_id": "call_ts1", "name": "tool_search",
                    "arguments": arguments, "status": "completed"
                }
            }),
        ),
    ]
}

/// The terminal `response.completed` + `[DONE]` pair closing the logical stream,
/// still carrying the backend's lowered (unrestored) snapshot — restoration of the
/// committed snapshot is the pipeline's job, not the backend's.
fn terminal_stream_events() -> Vec<String> {
    let apply_patch_arguments = json!({"input": VALID_PATCH}).to_string();
    vec![
        sse_event(
            "response.completed",
            &json!({
                "type": "response.completed",
                "sequence_number": 8,
                "response": {
                    "id": "resp_codex_default_stream",
                    "object": "response",
                    "status": "completed",
                    "output": [
                        {"type": "function_call", "id": "fc_ap1", "call_id": "call_ap1", "name": "apply_patch", "arguments": apply_patch_arguments},
                        {"type": "function_call", "id": "fc_ts1", "call_id": "call_ts1", "name": "tool_search", "arguments": r#"{"query":"apply a patch"}"#}
                    ],
                    "tools": [
                        {"type": "function", "name": "apply_patch"},
                        {"type": "function", "name": "tool_search"}
                    ]
                }
            }),
        ),
        "event: done\ndata: [DONE]\n\n".to_owned(),
    ]
}

/// Codex's real default-profile first request restores `apply_patch` and
/// `tool_search` live in the SSE lifecycle (`stream: true`): the
/// `response.output_item.done` events carry the restored
/// `custom_tool_call`/`tool_search_call` items, never the private lowered
/// `function_call` shape.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_profile_first_request_restores_losslessly_streaming() {
    let fixture = load_fixture("default-profile-first-request.json");
    assert_eq!(
        fixture["stream"], true,
        "the real Codex capture should request a stream"
    );

    let mut events = apply_patch_stream_events();
    events.extend(tool_search_stream_events());
    events.extend(terminal_stream_events());
    let backend = start_scripted_http_backend(
        "POST",
        "/v1/responses",
        vec![HttpServerAction::StreamSse {
            events,
            // Real (not zero) spacing between scripted events, so reading the
            // first one and then the rest below actually exercises delivery
            // before the backend's EOF, not an artifact of a client that
            // collects the whole response regardless of pacing.
            inter_event_delay: Duration::from_millis(200),
        }],
    )
    .await;
    let proxy_port = free_port();
    let db = praxis_test_utils::TempSqlite::new("codex_client_tool_compat_default_streaming");
    let config = client_tool_compat_config(proxy_port, backend.port(), db.url());
    let proxy = start_proxy(&config);

    // `http_send` only returns once the connection reaches EOF, so it cannot tell
    // a Praxis that streams incrementally from one that buffers the whole
    // response and releases it at once. Read the connection by hand instead:
    // assert the first scripted event arrives before the backend has sent the
    // rest, then read to EOF for the final assertions below.
    let mut stream = tokio::net::TcpStream::connect(proxy.addr())
        .await
        .expect("streaming client should connect to Praxis");
    stream
        .write_all(json_post("/v1/responses", &fixture.to_string()).as_bytes())
        .await
        .expect("streaming request should be written");
    let mut received = Vec::new();
    let mut chunk = [0_u8; 4096];
    loop {
        let read = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut chunk))
            .await
            .expect("apply_patch's first streamed event should arrive before the backend's EOF")
            .expect("streaming response should be readable");
        assert!(read > 0, "stream ended before apply_patch's first event: {received:?}");
        received.extend_from_slice(&chunk[..read]);
        if received.windows(b"call_ap1".len()).any(|window| window == b"call_ap1") {
            break;
        }
    }
    assert!(
        !received.windows(b"[DONE]".len()).any(|window| window == b"[DONE]"),
        "apply_patch's first event must be observed before the stream's terminal frame, \
         not merely before this read call returns"
    );
    loop {
        let read = stream
            .read(&mut chunk)
            .await
            .expect("streaming response should be readable");
        if read == 0 {
            break;
        }
        received.extend_from_slice(&chunk[..read]);
    }
    let raw = String::from_utf8(received).expect("streamed response should be valid UTF-8");

    assert_eq!(
        parse_status(&raw),
        200,
        "streaming restoration should return 200: {raw}"
    );
    assert_eq!(
        parse_header(&raw, "content-type").as_deref(),
        Some("text/event-stream"),
        "streaming response keeps the SSE content type"
    );
    // Parse out the actual `response.output_item.done` finalizations and assert per
    // item, rather than loose substring checks against the whole body — a
    // `custom_tool_call`-typed placeholder legitimately opens the lifecycle at
    // `output_item.added` before arguments arrive (see the malformed-streaming
    // sibling test), and flat substrings could pass even if the two restored
    // items' identities got cross-wired (e.g. tool_search's call_id attributed to
    // apply_patch's item).
    let body = parse_body(&raw);
    let events = sse_events(&body);
    let done_items: Vec<&Value> = events
        .iter()
        .filter(|(name, _)| *name == "response.output_item.done")
        .map(|(_, payload)| &payload["item"])
        .collect();
    assert_eq!(
        done_items.len(),
        2,
        "both restored output items should finalize via output_item.done: {body}"
    );

    let apply_patch_done = done_items
        .iter()
        .find(|item| item["call_id"] == "call_ap1")
        .unwrap_or_else(|| panic!("apply_patch's output_item.done should be streamed: {body}"));
    assert_eq!(
        apply_patch_done["type"], "custom_tool_call",
        "the finalized apply_patch call is restored to a custom_tool_call: {body}"
    );
    assert_eq!(
        apply_patch_done["name"], "apply_patch",
        "restored custom tool name: {body}"
    );
    assert_eq!(
        apply_patch_done["input"], VALID_PATCH,
        "the exact patch bytes are restored on the finalized call: {body}"
    );

    let tool_search_done = done_items
        .iter()
        .find(|item| item["call_id"] == "call_ts1")
        .unwrap_or_else(|| panic!("tool_search's output_item.done should be streamed: {body}"));
    assert_eq!(
        tool_search_done["type"], "tool_search_call",
        "the finalized tool_search call is restored to a tool_search_call: {body}"
    );
    assert_eq!(
        tool_search_done["execution"], "client",
        "the finalized tool_search call is marked client-executed: {body}"
    );
    assert_eq!(
        tool_search_done["arguments"],
        json!({"query": "apply a patch"}),
        "tool_search arguments parsed back to a structured object on the finalized call: {body}"
    );

    // The terminal `response.completed` snapshot must carry the same two restored
    // items as the `output_item.done` events, not just omit the raw lowered shape —
    // a snapshot that dropped or mistyped an item while merely avoiding the literal
    // `function_call` substring would otherwise pass unnoticed.
    let completed_response = events
        .iter()
        .find(|(name, _)| *name == "response.completed")
        .map(|(_, payload)| &payload["response"])
        .unwrap_or_else(|| panic!("a terminal response.completed event should be streamed: {body}"));
    let completed_output = completed_response["output"]
        .as_array()
        .unwrap_or_else(|| panic!("response.completed should carry an output array: {body}"));
    assert_eq!(
        completed_output.len(),
        2,
        "both restored output items should appear in the terminal snapshot: {body}"
    );

    let apply_patch_completed = completed_output
        .iter()
        .find(|item| item["call_id"] == "call_ap1")
        .unwrap_or_else(|| panic!("apply_patch should appear in the terminal snapshot: {body}"));
    assert_eq!(
        apply_patch_completed["type"], "custom_tool_call",
        "the terminal snapshot restores apply_patch to a custom_tool_call: {body}"
    );
    assert_eq!(
        apply_patch_completed["name"], "apply_patch",
        "restored custom tool name in the terminal snapshot: {body}"
    );
    assert_eq!(
        apply_patch_completed["input"], VALID_PATCH,
        "the exact patch bytes are restored in the terminal snapshot: {body}"
    );

    let tool_search_completed = completed_output
        .iter()
        .find(|item| item["call_id"] == "call_ts1")
        .unwrap_or_else(|| panic!("tool_search should appear in the terminal snapshot: {body}"));
    assert_eq!(
        tool_search_completed["type"], "tool_search_call",
        "the terminal snapshot restores tool_search to a tool_search_call: {body}"
    );
    assert_eq!(
        tool_search_completed["execution"], "client",
        "the terminal snapshot marks tool_search as client-executed: {body}"
    );
    assert_eq!(
        tool_search_completed["arguments"],
        json!({"query": "apply a patch"}),
        "tool_search arguments parsed back to a structured object in the terminal snapshot: {body}"
    );

    assert!(
        !body.contains(r#""type":"function_call""#),
        "no lowered function_call may reach the client on the stream: {body}"
    );
}

// -----------------------------------------------------------------------------
// Fail closed: an unsupported apply_patch grammar is rejected before upstream
// -----------------------------------------------------------------------------

/// Mutating the real `apply_patch` declaration's grammar `definition` to something
/// not byte-identical to the pinned Codex grammar must fail closed with HTTP 400
/// before any upstream call — never silently forward an unrecognized grammar to a
/// function-only backend.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsupported_grammar_fails_closed_before_upstream() {
    let mut fixture = load_fixture("default-profile-first-request.json");
    fixture["stream"] = json!(false);
    let tools = fixture["tools"].as_array_mut().expect("fixture tools array");
    let apply_patch = tools
        .iter_mut()
        .find(|tool| tool["name"] == "apply_patch")
        .expect("fixture should declare apply_patch");
    apply_patch["format"]["definition"] = json!("start: not_the_pinned_grammar");

    // The backend would 200 if ever contacted; the test asserts it is not.
    let mut backend = start_scripted_http_backend(
        "POST",
        "/v1/responses",
        vec![HttpServerAction::Json {
            status: 200,
            body: json!({"id": "resp_never", "object": "response", "status": "completed", "output": []}).to_string(),
        }],
    )
    .await;
    let proxy_port = free_port();
    let db = praxis_test_utils::TempSqlite::new("codex_client_tool_compat_unsupported_grammar");
    let config = client_tool_compat_config(proxy_port, backend.port(), db.url());
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &fixture.to_string()));

    assert_eq!(
        parse_status(&raw),
        400,
        "an unpinned apply_patch grammar must fail closed before upstream: {raw}"
    );
    let body = parse_body(&raw);
    assert!(
        body.contains("apply_patch"),
        "the rejection names the offending tool: {body}"
    );
    assert_backend_never_contacted(&mut backend).await;
}

// -----------------------------------------------------------------------------
// Fail closed: a malformed restore never becomes a partial or substituted call
// -----------------------------------------------------------------------------

/// A backend `function_call` under `apply_patch`'s lowered name whose arguments
/// violate the pinned grammar must fail closed with HTTP 502 in buffered mode —
/// never a partial or substituted `custom_tool_call`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn malformed_restore_fails_closed_without_partial_or_substituted_call_buffered() {
    let mut fixture = load_fixture("default-profile-first-request.json");
    fixture["stream"] = json!(false);

    let backend_response = json!({
        "id": "resp_malformed",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_bad",
            "call_id": "call_bad",
            "name": "apply_patch",
            "arguments": json!({"input": MALFORMED_PATCH}).to_string(),
            "status": "completed"
        }]
    });
    let backend = start_scripted_http_backend(
        "POST",
        "/v1/responses",
        vec![HttpServerAction::Json {
            status: 200,
            body: backend_response.to_string(),
        }],
    )
    .await;
    let proxy_port = free_port();
    let db = praxis_test_utils::TempSqlite::new("codex_client_tool_compat_malformed_buffered");
    let config = client_tool_compat_config(proxy_port, backend.port(), db.url());
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &fixture.to_string()));

    assert_eq!(
        parse_status(&raw),
        502,
        "a grammar-violating backend call must fail closed with 502: {raw}"
    );
    let body = parse_body(&raw);
    let error: Value = serde_json::from_str(&body).expect("buffered rejection body should be JSON");
    assert_eq!(
        error["error"]["message"], LOSSY_RESTORE_MESSAGE,
        "the rejection names the client's declared tool, not a private wire name: {body}"
    );
    assert!(
        !body.contains(MALFORMED_PATCH),
        "the malformed call must not surface to the client in any shape: {body}"
    );
}

/// The same malformed `apply_patch` backend output streaming (`stream: true`) ends
/// the SSE stream in a terminal `error` event, never a partial or wrong-tool
/// `response.output_item.done`, and the malformed call is never typed as
/// `custom_tool_call`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn malformed_restore_fails_closed_without_partial_or_substituted_call_streaming() {
    let fixture = load_fixture("default-profile-first-request.json");
    assert_eq!(
        fixture["stream"], true,
        "the real Codex capture should request a stream"
    );

    let arguments = json!({"input": MALFORMED_PATCH}).to_string();
    let events = vec![
        sse_event(
            "response.output_item.added",
            &json!({
                "type": "response.output_item.added",
                "sequence_number": 0,
                "output_index": 0,
                "item": {"type": "function_call", "id": "fc_bad", "call_id": "call_bad", "name": "apply_patch", "arguments": ""}
            }),
        ),
        sse_event(
            "response.function_call_arguments.delta",
            &json!({
                "type": "response.function_call_arguments.delta",
                "sequence_number": 1,
                "item_id": "fc_bad",
                "output_index": 0,
                "delta": arguments
            }),
        ),
        sse_event(
            "response.function_call_arguments.done",
            &json!({
                "type": "response.function_call_arguments.done",
                "sequence_number": 2,
                "item_id": "fc_bad",
                "output_index": 0,
                "arguments": arguments
            }),
        ),
        sse_event(
            "response.output_item.done",
            &json!({
                "type": "response.output_item.done",
                "sequence_number": 3,
                "output_index": 0,
                "item": {
                    "type": "function_call", "id": "fc_bad", "call_id": "call_bad", "name": "apply_patch",
                    "arguments": arguments, "status": "completed"
                }
            }),
        ),
        sse_event(
            "response.completed",
            &json!({
                "type": "response.completed",
                "sequence_number": 4,
                "response": {
                    "id": "resp_malformed_stream",
                    "object": "response",
                    "status": "completed",
                    "output": [{"type": "function_call", "id": "fc_bad", "call_id": "call_bad", "name": "apply_patch", "arguments": arguments}],
                    "tools": [{"type": "function", "name": "apply_patch"}]
                }
            }),
        ),
        "event: done\ndata: [DONE]\n\n".to_owned(),
    ];
    let backend = start_scripted_http_backend(
        "POST",
        "/v1/responses",
        vec![HttpServerAction::StreamSse {
            events,
            inter_event_delay: Duration::ZERO,
        }],
    )
    .await;
    let proxy_port = free_port();
    let db = praxis_test_utils::TempSqlite::new("codex_client_tool_compat_malformed_streaming");
    let config = client_tool_compat_config(proxy_port, backend.port(), db.url());
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &fixture.to_string()));

    // The stream is already committed (headers sent) by the time the malformed
    // call is detected, so the failure surfaces as an SSE terminal error, not a
    // non-200 status.
    assert_eq!(
        parse_status(&raw),
        200,
        "a committed stream stays 200 even when it ends in an error event: {raw}"
    );
    let body = parse_body(&raw);
    assert!(
        body.contains(r#""type":"error""#),
        "the malformed restore must end the stream in a terminal error event: {body}"
    );
    assert!(
        body.contains("client tool restoration failed"),
        "the terminal error names the client-tool restoration failure: {body}"
    );
    // An empty-input `custom_tool_call` placeholder legitimately opens the item
    // lifecycle at `output_item.added` (the same way a successful restore does,
    // before arguments arrive) — that is not the partial/substituted call this test
    // guards against. The guarantee is broader than "not finalized as
    // custom_tool_call": this call must never reach any finalized shape at all, nor
    // may the stream reach a successful terminal response, regardless of which
    // (possibly wrong) type a bug might finalize or substitute it as.
    assert!(
        sse_events(&body)
            .iter()
            .all(|(name, _)| *name != "response.output_item.done"),
        "no output_item.done may finalize the malformed call under any type: {body}"
    );
    assert!(
        sse_events(&body).iter().all(|(name, _)| *name != "response.completed"),
        "the stream must not reach a successful response.completed terminal event: {body}"
    );
    assert!(
        !body.contains(MALFORMED_PATCH),
        "the malformed call must not surface to the client in any shape: {body}"
    );
}
