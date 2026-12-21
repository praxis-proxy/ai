// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Integration tests for the `openai_client_tool_compat` example config.
//!
//! These tests drive the `client-tool-compat.yaml` pipeline end to end: a rich
//! Codex-style Responses client talks to a function-only Responses backend
//! (modeled by a capturing mock) through `POST /v1/responses`, with no
//! `/v1/chat/completions` in the chain and no client-owned tool executed inside
//! Praxis. They assert both directions of the adapter:
//!
//! - request phase: rich `custom`, `namespace`, local `shell`, and client-executed `tool_search` declarations are
//!   lowered to private `function` tools on the wire the backend receives;
//! - response phase: the backend's `function_call` output items are restored to their canonical typed items
//!   (`custom_tool_call`, namespaced `function_call`, `shell_call`, `tool_search_call`) and the original
//!   `tools`/`tool_choice` are echoed back to the client.
//!
//! A request that declares no rich client tools stays a byte-transparent
//! passthrough, so native traffic is unchanged.

use std::collections::HashMap;

use praxis_test_utils::{
    Backend, CapturedRequest, StatefulCapturingBackend, StatefulCapturingGuard, TempSqlite, build_pipeline,
    example_config_path, free_port, http_send, json_post, parse_body, parse_header, parse_status, patch_yaml,
    start_proxy, start_uri_echo_backend,
};

// -----------------------------------------------------------------------------
// Config loader
// -----------------------------------------------------------------------------

/// Load the `client-tool-compat.yaml` example, pointing the proxy at `proxy_port`,
/// the inference backend at `model_port`, and the response store at a private temp
/// SQLite database so tests do not share persisted state.
fn load_client_tool_compat_config(proxy_port: u16, model_port: u16, db_url: &str) -> praxis_core::config::Config {
    let path = example_config_path("openai/responses/client-tool-compat.yaml");
    let yaml = std::fs::read_to_string(path).expect("read client-tool-compat example");
    let yaml = yaml.replace("sqlite://responses.db?mode=rwc", db_url);
    let yaml = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", model_port)]));
    praxis_core::config::Config::from_yaml(&yaml).expect("parse client-tool-compat config")
}

/// Like [`load_client_tool_compat_config`] but with the `openai_stream_events`
/// filter removed from the inference step, so the streaming-restoration marker is
/// never armed. Exercises the missing-owner fail-closed path (#1159).
fn load_client_tool_compat_config_without_stream_owner(
    proxy_port: u16,
    model_port: u16,
    db_url: &str,
) -> praxis_core::config::Config {
    let path = example_config_path("openai/responses/client-tool-compat.yaml");
    let yaml = std::fs::read_to_string(path).expect("read client-tool-compat example");
    let yaml = yaml.replace("sqlite://responses.db?mode=rwc", db_url);
    // Drop the streaming owner line; the remaining filters keep their order.
    let yaml = yaml
        .lines()
        .filter(|line| line.trim() != "- filter: openai_stream_events")
        .collect::<Vec<_>>()
        .join("\n");
    let yaml = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", model_port)]));
    praxis_core::config::Config::from_yaml(&yaml).expect("parse client-tool-compat config without stream owner")
}

/// The backend requests that are not the harness readiness probe.
///
/// `start_proxy` waits for the listener by sending `GET /`, and the chain's
/// catch-all route forwards every path it does not otherwise handle to the
/// inference backend. That probe is therefore visible to the mock alongside the
/// rounds under test, the same way `azure_translation` skips Pingora's
/// health-check probe. It consumes no scripted response: the mock answers
/// probes itself.
///
/// Only that one request is dropped, so a fail-closed assertion still catches
/// anything that reached the backend by some other method or path.
fn backend_requests(model: &StatefulCapturingGuard) -> Vec<CapturedRequest> {
    model
        .requests()
        .into_iter()
        .filter(|request| !(request.method == "GET" && request.uri == "/"))
        .collect()
}

/// The backend requests that are inference rounds.
///
/// Narrower than [`backend_requests`]: round counting is about the POSTs the
/// adapter issues, so anything else the chain forwards is not one.
fn inference_requests(model: &StatefulCapturingGuard) -> Vec<CapturedRequest> {
    backend_requests(model)
        .into_iter()
        .filter(|request| request.method == "POST")
        .collect()
}

// -----------------------------------------------------------------------------
// Pipeline build
// -----------------------------------------------------------------------------

#[test]
fn example_config_builds_pipeline() {
    let db = TempSqlite::new("client_tool_compat_build");
    let config = load_client_tool_compat_config(free_port(), 19951, db.url());
    let _pipeline = build_pipeline(&config);
}

// -----------------------------------------------------------------------------
// Bodyless traffic a coding client also sends
// -----------------------------------------------------------------------------

#[test]
fn bodyless_models_probe_reaches_the_backend() {
    // `GET /v1/models` carries no body. The chain leads with
    // `openai_responses_request`, which resolves the operation from the
    // request head, so a path it does not recognize is released rather than
    // rejected for carrying no JSON. A body-only classifier under
    // `on_invalid: reject` would answer 400 "request body is not JSON" here.
    let backend = start_uri_echo_backend();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_models_probe");
    let config = load_client_tool_compat_config(proxy_port, backend.port(), db.url());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "bodyless model-discovery probe should return 200: {raw}"
    );
    assert_eq!(
        parse_body(&raw),
        "/v1/models",
        "model-discovery path must reach the backend unchanged"
    );
}

// -----------------------------------------------------------------------------
// Protocol ownership on the catch-all route
// -----------------------------------------------------------------------------

/// The chain classifies OpenAI operations from the request head.
///
/// `openai_responses_request` resolves Responses operations only, so the
/// `POST /v1/chat/completions` a coding client also sends through this
/// chain's catch-all route leaves it with no operation identity at all.
/// `ai_operation` resolves one for every OpenAI operation, from the head
/// alone, which is what the body classifier this chain used to lead with
/// could only do after reading a body.
///
/// Pinned at the pipeline rather than on the wire, because the facts that
/// ownership produces are internal: the published application protocol and
/// operation ID, and the protocol-shaped error formatter keyed off them.
/// Nothing on this chain's own routes exercises the formatter either — every
/// route runs inside the `iterative_request_router` step, which answers an
/// upstream transport failure with its own 502 rather than through the
/// `fail_to_proxy` path that consults it. So the assertion is on chain
/// composition: nothing else here classifies non-Responses OpenAI traffic,
/// and removing the filter silently drops that.
#[test]
fn the_chain_owns_the_openai_protocol_decision() {
    let db = TempSqlite::new("client_tool_compat_protocol_owner");
    let config = load_client_tool_compat_config(free_port(), 19952, db.url());
    let pipeline = build_pipeline(&config);

    assert!(
        pipeline.contains_filter("ai_operation"),
        "the chain must keep a request-head operation classifier so the \
         non-Responses traffic it forwards still resolves to an OpenAI \
         protocol"
    );
}

// -----------------------------------------------------------------------------
// Round trip: custom tool lowered on the way out, restored on the way back
// -----------------------------------------------------------------------------

/// A `custom` client tool is lowered to a private `function` the backend accepts,
/// and the backend's `function_call` reply is restored to a `custom_tool_call`
/// with the original `tools` echoed back — all through `POST /v1/responses`.
#[test]
fn custom_tool_round_trip_lowers_and_restores() {
    let backend_response = serde_json::json!({
        "id": "resp_custom",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_abc",
            "call_id": "call_abc",
            "name": "apply_patch",
            "arguments": r#"{"input":"*** Begin Patch"}"#,
            "status": "completed"
        }]
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_custom");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Apply the patch.",
        "tools": [{
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a unified diff to the workspace."
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(parse_status(&raw), 200, "custom round trip should return 200: {raw}");

    // Request phase: the backend saw a lowered private `function`, never a
    // `custom` tool.
    let model_reqs = inference_requests(&model);
    assert_eq!(model_reqs.len(), 1, "one inference round for a single client tool call");
    let backend_body: serde_json::Value =
        serde_json::from_str(&model_reqs[0].body).expect("backend request body should be JSON");
    let backend_tools = backend_body["tools"]
        .as_array()
        .expect("backend request should carry lowered tools");
    assert_eq!(backend_tools.len(), 1, "one tool lowered: {backend_body}");
    assert_eq!(backend_tools[0]["type"], "function", "custom lowered to function");
    assert_eq!(backend_tools[0]["name"], "apply_patch", "lowered name preserved");
    assert!(
        backend_tools.iter().all(|tool| tool["type"] != "custom"),
        "no rich custom tool may reach the backend: {backend_body}"
    );

    // Response phase: the client sees the restored typed item and the echoed
    // original tools.
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("client response should be JSON");
    assert_eq!(response["id"], "resp_custom", "backend response id preserved");
    let output = response["output"].as_array().expect("output array present");
    assert_eq!(output.len(), 1, "one restored output item: {response}");
    assert_eq!(
        output[0]["type"], "custom_tool_call",
        "function_call restored to custom"
    );
    assert_eq!(output[0]["name"], "apply_patch", "restored custom name");
    assert_eq!(output[0]["call_id"], "call_abc", "restored call_id");
    assert_eq!(output[0]["id"], "ctc_abc", "restored public custom item id");
    assert_eq!(
        output[0]["input"], "*** Begin Patch",
        "custom input unwrapped from the lowered arguments: {response}"
    );
    let echoed_tools = response["tools"].as_array().expect("echoed tools present");
    assert_eq!(
        echoed_tools[0]["type"], "custom",
        "the client sees its original custom tool, not the lowered function: {response}"
    );
}

// -----------------------------------------------------------------------------
// Round trip: local shell lowered on the way out, restored on the way back
// -----------------------------------------------------------------------------

/// A local `shell` client tool is lowered to a private `function`, and the
/// backend's `function_call` reply is restored to a `shell_call`. The backend's
/// `in_progress` status is preserved verbatim (never coerced to `completed`), the
/// optional `action` fields it omitted are normalized to explicit nulls, and the
/// call is stamped with a `local` environment so it stays client-executed.
#[test]
fn shell_tool_round_trip_lowers_and_restores() {
    let backend_response = serde_json::json!({
        "id": "resp_shell",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_sh1",
            "call_id": "call_sh1",
            "name": "shell",
            // The lowered function omits timeout_ms/max_output_length, and the
            // backend reports the call still running.
            "arguments": r#"{"commands":["ls","-la"]}"#,
            "status": "in_progress"
        }]
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_shell");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "List the files.",
        "tools": [{"type": "shell", "environment": {"type": "local"}}]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(parse_status(&raw), 200, "shell round trip should return 200: {raw}");

    // Request phase: the backend saw a private `function` named `shell`, never a
    // rich `shell`/`local_shell` tool.
    let model_reqs = inference_requests(&model);
    assert_eq!(model_reqs.len(), 1, "one inference round");
    let backend_body: serde_json::Value =
        serde_json::from_str(&model_reqs[0].body).expect("backend request body should be JSON");
    let backend_tools = backend_body["tools"]
        .as_array()
        .expect("backend request should carry lowered tools");
    assert_eq!(backend_tools[0]["type"], "function", "shell lowered to function");
    assert_eq!(backend_tools[0]["name"], "shell", "lowered shell name preserved");
    assert!(
        backend_tools
            .iter()
            .all(|tool| tool["type"] != "shell" && tool["type"] != "local_shell"),
        "no rich shell tool may reach the backend: {backend_body}"
    );

    // Response phase: the `function_call` is restored to a `shell_call`.
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("client response should be JSON");
    let output = response["output"].as_array().expect("output array present");
    assert_eq!(output.len(), 1, "one restored output item: {response}");
    assert_eq!(output[0]["type"], "shell_call", "function_call restored to shell");
    assert_eq!(output[0]["call_id"], "call_sh1", "restored call_id");
    assert_eq!(output[0]["id"], "sh_sh1", "restored public shell item id");
    assert_eq!(
        output[0]["status"], "in_progress",
        "the backend's in_progress status is preserved, not coerced to completed: {response}"
    );
    assert_eq!(
        output[0]["environment"]["type"], "local",
        "the restored shell call is stamped local so it stays client-executed"
    );
    assert_eq!(
        output[0]["action"]["commands"],
        serde_json::json!(["ls", "-la"]),
        "shell commands round-trip through the lowered arguments"
    );
    let action = output[0]["action"].as_object().expect("action object present");
    assert!(
        action.contains_key("timeout_ms") && action["timeout_ms"].is_null(),
        "the omitted timeout_ms is normalized to an explicit null: {response}"
    );
    assert!(
        action.contains_key("max_output_length") && action["max_output_length"].is_null(),
        "the omitted max_output_length is normalized to an explicit null: {response}"
    );
    let echoed_tools = response["tools"].as_array().expect("echoed tools present");
    assert_eq!(
        echoed_tools[0]["type"], "shell",
        "the client sees its original shell tool, not the lowered function: {response}"
    );
}

// -----------------------------------------------------------------------------
// Round trip: namespace member lowered on the way out, restored on the way back
// -----------------------------------------------------------------------------

/// A `namespace` member is lowered to a flat private `function`, and the backend's
/// `function_call` reply is restored to its namespaced form with the member name
/// and `namespace` recovered and the original `namespace` tool echoed back.
#[test]
fn namespace_tool_round_trip_lowers_and_restores() {
    let backend_response = serde_json::json!({
        "id": "resp_ns",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_ns1",
            "call_id": "call_ns1",
            "name": "agentic_ns__utils__read_file",
            "arguments": r#"{"path":"/etc/hosts"}"#,
            "status": "completed"
        }]
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_namespace");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Read the hosts file.",
        "tools": [{
            "type": "namespace",
            "name": "utils",
            "description": "Local filesystem utilities.",
            "tools": [{
                "type": "function",
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": false
                }
            }]
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(parse_status(&raw), 200, "namespace round trip should return 200: {raw}");

    // Request phase: the backend saw a flat private function name.
    let model_reqs = inference_requests(&model);
    assert_eq!(model_reqs.len(), 1, "one inference round");
    let backend_body: serde_json::Value =
        serde_json::from_str(&model_reqs[0].body).expect("backend request body should be JSON");
    let backend_tools = backend_body["tools"]
        .as_array()
        .expect("backend request should carry lowered tools");
    assert_eq!(
        backend_tools[0]["type"], "function",
        "namespace member lowered to function"
    );
    assert_eq!(
        backend_tools[0]["name"], "agentic_ns__utils__read_file",
        "namespace member flattened to a private function name: {backend_body}"
    );
    assert!(
        backend_tools[0]["description"]
            .as_str()
            .is_some_and(|description| description.contains("Local filesystem utilities.")),
        "the namespace's model-visible description is folded into the flattened member: {backend_body}"
    );

    // Response phase: the flat `function_call` is restored to its namespaced form.
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("client response should be JSON");
    let output = response["output"].as_array().expect("output array present");
    assert_eq!(output.len(), 1, "one restored output item: {response}");
    assert_eq!(
        output[0]["type"], "function_call",
        "a namespaced call restores to a function_call, not a custom item: {response}"
    );
    assert_eq!(output[0]["name"], "read_file", "restored member name");
    assert_eq!(output[0]["namespace"], "utils", "restored namespace");
    assert_eq!(output[0]["call_id"], "call_ns1", "restored call_id");
    assert_eq!(
        output[0]["arguments"], r#"{"path":"/etc/hosts"}"#,
        "namespace call arguments pass through unchanged"
    );
    let echoed_tools = response["tools"].as_array().expect("echoed tools present");
    assert_eq!(
        echoed_tools[0]["type"], "namespace",
        "the client sees its original namespace tool: {response}"
    );
}

// -----------------------------------------------------------------------------
// Round trip: a Codex MCP namespace whose group name carries the `__` delimiter
// -----------------------------------------------------------------------------

/// Codex names an MCP tool namespace `mcp__{server}`, so the `__` the adapter uses
/// to delimit the flattened `agentic_ns__{namespace}__{member}` wire name appears
/// inside the group name itself. Such a pair cannot take the verbatim wire name (it
/// would re-split into a different namespace/member pair), so it is flattened
/// through the hashed branch — and must not be rejected, which would break every
/// Codex session that attaches an MCP server.
#[test]
fn codex_mcp_namespace_group_round_trips_through_the_hashed_wire_name() {
    // The flat wire name for (`mcp__codex_tui`, `read_file`), pinned by the
    // `namespace_member_name` unit tests in `praxis-ai-apis`.
    const FLAT: &str = "agentic_ns__mcp__codex_tui__read_file___68857b231df97733";

    let backend_response = serde_json::json!({
        "id": "resp_mcp_ns",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_mcp1",
            "call_id": "call_mcp1",
            "name": FLAT,
            "arguments": r#"{"path":"/etc/hosts"}"#,
            "status": "completed"
        }]
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_mcp_namespace");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Read the hosts file.",
        "tools": [{
            "type": "namespace",
            "name": "mcp__codex_tui",
            "description": "Codex MCP tools.",
            "tools": [{
                "type": "function",
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": false
                }
            }]
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "an MCP-style namespace group name must not be rejected: {raw}"
    );

    // Request phase: the backend saw the hashed flat private function name.
    let model_reqs = inference_requests(&model);
    assert_eq!(model_reqs.len(), 1, "one inference round");
    let backend_body: serde_json::Value =
        serde_json::from_str(&model_reqs[0].body).expect("backend request body should be JSON");
    let backend_tools = backend_body["tools"]
        .as_array()
        .expect("backend request should carry lowered tools");
    assert_eq!(
        backend_tools[0]["type"], "function",
        "the MCP namespace member lowered to a function"
    );
    assert_eq!(
        backend_tools[0]["name"], FLAT,
        "the delimiter-bearing group flattened through the hashed branch: {backend_body}"
    );

    // Response phase: the flat `function_call` restores to its namespaced form with
    // the group name recovered verbatim, delimiter and all.
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("client response should be JSON");
    let output = response["output"].as_array().expect("output array present");
    assert_eq!(output.len(), 1, "one restored output item: {response}");
    assert_eq!(output[0]["name"], "read_file", "restored member name");
    assert_eq!(
        output[0]["namespace"], "mcp__codex_tui",
        "the group name is restored verbatim: {response}"
    );
    let echoed_tools = response["tools"].as_array().expect("echoed tools present");
    assert_eq!(
        echoed_tools[0]["name"], "mcp__codex_tui",
        "the client sees its original namespace tool: {response}"
    );
}

// -----------------------------------------------------------------------------
// Round trip: namespaced custom member lowered on the way out, restored on the way back
// -----------------------------------------------------------------------------

/// A `custom` member of a `namespace` is lowered to a flat private `function`, and
/// the backend's `function_call` reply is restored to a namespaced
/// `custom_tool_call`: the member name and `namespace` are recovered, the single
/// string `input` is unwrapped, and the original `namespace` tool is echoed back
/// (#1158 requires flattening both function and custom namespace members).
#[test]
fn namespace_custom_member_round_trip_lowers_and_restores() {
    let backend_response = serde_json::json!({
        "id": "resp_ns_custom",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_nsc1",
            "call_id": "call_nsc1",
            "name": "agentic_ns__git__freeform",
            "arguments": r#"{"input":"*** Begin Patch"}"#,
            "status": "completed"
        }]
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_namespace_custom");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Apply a freeform patch.",
        "tools": [{
            "type": "namespace",
            "name": "git",
            "description": "Version control operations.",
            "tools": [{
                "type": "custom",
                "name": "freeform",
                "description": "Apply a freeform patch."
            }]
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "namespaced custom round trip should return 200: {raw}"
    );

    // Request phase: the backend saw a flat private function name and no rich
    // custom or namespace tool.
    let model_reqs = inference_requests(&model);
    assert_eq!(model_reqs.len(), 1, "one inference round");
    let backend_body: serde_json::Value =
        serde_json::from_str(&model_reqs[0].body).expect("backend request body should be JSON");
    let backend_tools = backend_body["tools"]
        .as_array()
        .expect("backend request should carry lowered tools");
    assert_eq!(
        backend_tools[0]["type"], "function",
        "namespaced custom member lowered to function"
    );
    assert_eq!(
        backend_tools[0]["name"], "agentic_ns__git__freeform",
        "namespaced custom member flattened to a private function name: {backend_body}"
    );
    assert!(
        backend_tools
            .iter()
            .all(|tool| tool["type"] != "custom" && tool["type"] != "namespace"),
        "no rich custom or namespace tool may reach the backend: {backend_body}"
    );

    // Response phase: the flat `function_call` is restored to a namespaced
    // `custom_tool_call`.
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("client response should be JSON");
    let output = response["output"].as_array().expect("output array present");
    assert_eq!(output.len(), 1, "one restored output item: {response}");
    assert_eq!(
        output[0]["type"], "custom_tool_call",
        "a namespaced custom member restores to a custom_tool_call: {response}"
    );
    assert_eq!(output[0]["name"], "freeform", "restored member name");
    assert_eq!(output[0]["namespace"], "git", "restored namespace on the custom call");
    assert_eq!(output[0]["call_id"], "call_nsc1", "restored call_id");
    assert_eq!(output[0]["id"], "ctc_nsc1", "restored public custom item id");
    assert_eq!(
        output[0]["input"], "*** Begin Patch",
        "the freeform input is unwrapped from the lowered arguments: {response}"
    );
    let echoed_tools = response["tools"].as_array().expect("echoed tools present");
    assert_eq!(
        echoed_tools[0]["type"], "namespace",
        "the client sees its original namespace tool: {response}"
    );
}

// -----------------------------------------------------------------------------
// Round trip: client tool_search lowered on the way out, restored on the way back
// -----------------------------------------------------------------------------

/// A client-executed `tool_search` tool is lowered to a private `function`, and
/// the backend's `function_call` reply is restored to a `tool_search_call` with
/// `execution: client` and the original `tool_search` tool echoed back.
#[test]
fn tool_search_round_trip_lowers_and_restores() {
    let backend_response = serde_json::json!({
        "id": "resp_ts",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_ts1",
            "call_id": "call_ts1",
            "name": "tool_search",
            "arguments": r#"{"query":"weather"}"#,
            "status": "completed"
        }]
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_tool_search");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Find a weather tool.",
        "tools": [{"type": "tool_search"}]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "tool_search round trip should return 200: {raw}"
    );

    // Request phase: the backend saw a private `function` named `tool_search`.
    let model_reqs = inference_requests(&model);
    assert_eq!(model_reqs.len(), 1, "one inference round");
    let backend_body: serde_json::Value =
        serde_json::from_str(&model_reqs[0].body).expect("backend request body should be JSON");
    let backend_tools = backend_body["tools"]
        .as_array()
        .expect("backend request should carry lowered tools");
    assert_eq!(backend_tools[0]["type"], "function", "tool_search lowered to function");
    assert_eq!(
        backend_tools[0]["name"], "tool_search",
        "lowered tool_search name preserved"
    );

    // Response phase: the `function_call` is restored to a `tool_search_call`.
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("client response should be JSON");
    let output = response["output"].as_array().expect("output array present");
    assert_eq!(output.len(), 1, "one restored output item: {response}");
    assert_eq!(
        output[0]["type"], "tool_search_call",
        "function_call restored to tool_search_call"
    );
    assert_eq!(output[0]["execution"], "client", "restored client execution marker");
    assert_eq!(output[0]["call_id"], "call_ts1", "restored call_id");
    assert_eq!(output[0]["id"], "tsc_ts1", "restored public tool_search item id");
    assert_eq!(
        output[0]["arguments"],
        serde_json::json!({"query": "weather"}),
        "tool_search arguments parsed back to a structured object"
    );
    let echoed_tools = response["tools"].as_array().expect("echoed tools present");
    assert_eq!(
        echoed_tools[0]["type"], "tool_search",
        "the client sees its original tool_search tool: {response}"
    );
}

// -----------------------------------------------------------------------------
// Round trip: a discovered tool becomes callable on the continuation turn
// -----------------------------------------------------------------------------

/// A full search -> result -> discovered-call round trip. Turn 1 lowers a client
/// `tool_search` and restores the backend's `function_call` to a
/// `tool_search_call`. The client executes the search and returns a
/// `tool_search_output` carrying a discovered `custom` tool. Turn 2 must hoist the
/// discovered tool into the backend's declared functions so a function-only backend
/// can invoke it, and restore the returned `function_call` to a `custom_tool_call`.
#[test]
fn discovered_tool_round_trip_becomes_callable() {
    let search_response = serde_json::json!({
        "id": "resp_ts",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_ts1",
            "call_id": "call_ts1",
            "name": "tool_search",
            "arguments": r#"{"query":"apply a patch"}"#,
            "status": "completed"
        }]
    });
    let discovered_call_response = serde_json::json!({
        "id": "resp_ap",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_ap1",
            "call_id": "call_ap1",
            "name": "apply_patch",
            "arguments": r#"{"input":"*** Begin Patch"}"#,
            "status": "completed"
        }]
    });
    let model = StatefulCapturingBackend::new(vec![
        (200, search_response.to_string()),
        (200, discovered_call_response.to_string()),
    ])
    .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_discovered");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    // Turn 1: the client declares tool_search and receives a restored
    // tool_search_call.
    let turn1 = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Find and apply a patch.",
        "tools": [{"type": "tool_search"}]
    });
    let raw1 = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&turn1).unwrap()),
    );
    assert_eq!(parse_status(&raw1), 200, "turn 1 should return 200: {raw1}");
    let response1: serde_json::Value = serde_json::from_str(&parse_body(&raw1)).expect("turn 1 response is JSON");
    let search_call = response1["output"][0].clone();
    assert_eq!(
        search_call["type"], "tool_search_call",
        "turn 1 restores a tool_search_call: {response1}"
    );

    // Turn 2: the client executed the search and returns a discovered `custom`
    // tool, then re-declares tool_search for the continuation.
    let turn2 = serde_json::json!({
        "model": "gpt-4.1",
        "input": [
            {"type": "message", "role": "user", "content": "Find and apply a patch."},
            search_call,
            {
                "type": "tool_search_output",
                "call_id": "call_ts1",
                "status": "completed",
                "tools": [{
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a unified diff.",
                    "format": {"type": "text"}
                }]
            }
        ],
        "tools": [{"type": "tool_search"}]
    });
    let raw2 = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&turn2).unwrap()),
    );
    assert_eq!(parse_status(&raw2), 200, "turn 2 should return 200: {raw2}");

    // Request phase of turn 2: the backend must see the discovered `apply_patch`
    // tool declared as a private function so it can call it.
    let model_reqs = inference_requests(&model);
    assert_eq!(model_reqs.len(), 2, "two inference rounds");
    let backend_body: serde_json::Value =
        serde_json::from_str(&model_reqs[1].body).expect("turn 2 backend body is JSON");
    let backend_tools = backend_body["tools"].as_array().expect("turn 2 backend tools");
    let hoisted = backend_tools
        .iter()
        .find(|tool| tool["name"] == "apply_patch")
        .unwrap_or_else(|| panic!("the discovered tool is hoisted for the backend: {backend_body}"));
    assert_eq!(
        hoisted["type"], "function",
        "the discovered custom tool is lowered to a private function"
    );

    // Response phase of turn 2: the returned function_call is restored to a
    // custom_tool_call for the discovered tool.
    let response2: serde_json::Value = serde_json::from_str(&parse_body(&raw2)).expect("turn 2 response is JSON");
    let output = response2["output"].as_array().expect("turn 2 output array");
    assert_eq!(
        output[0]["type"], "custom_tool_call",
        "the discovered call is restored to a custom_tool_call: {response2}"
    );
    assert_eq!(output[0]["name"], "apply_patch", "restored discovered tool name");
    assert_eq!(output[0]["input"], "*** Begin Patch", "restored freeform input");
    let echoed_tools = response2["tools"].as_array().expect("turn 2 echoed tools");
    assert!(
        echoed_tools.iter().all(|tool| tool["name"] != "apply_patch"),
        "the discovered tool is not echoed into the response tools (it was never declared): {response2}"
    );
}

// -----------------------------------------------------------------------------
// Request phase: every rich client tool type lowers to a private function
// -----------------------------------------------------------------------------

/// A request mixing `custom`, `namespace`, local `shell`, and client-executed
/// `tool_search` declarations reaches the backend as private `function` tools
/// only — proving the outbound lowering covers all four rich shapes.
#[test]
fn all_client_tool_types_lower_to_functions() {
    let backend_response = serde_json::json!({
        "id": "resp_empty",
        "object": "response",
        "status": "completed",
        "output": []
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_all_types");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Use the available tools.",
        "tools": [
            {"type": "custom", "name": "apply_patch", "description": "Apply a unified diff."},
            {
                "type": "namespace",
                "name": "utils",
                "description": "Local filesystem utilities.",
                "tools": [{
                    "type": "function",
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                        "additionalProperties": false
                    }
                }]
            },
            {"type": "shell", "environment": {"type": "local"}},
            {"type": "tool_search"}
        ]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "mixed rich-tool request should return 200: {raw}"
    );

    let model_reqs = inference_requests(&model);
    assert_eq!(model_reqs.len(), 1, "one inference round");
    let backend_body: serde_json::Value =
        serde_json::from_str(&model_reqs[0].body).expect("backend request body should be JSON");
    let backend_tools = backend_body["tools"]
        .as_array()
        .expect("backend request should carry lowered tools");

    assert!(
        backend_tools.iter().all(|tool| tool["type"] == "function"),
        "every rich client tool must reach the backend as a function: {backend_body}"
    );
    let names: Vec<&str> = backend_tools.iter().filter_map(|tool| tool["name"].as_str()).collect();
    assert!(names.contains(&"apply_patch"), "custom lowered: {names:?}");
    assert!(
        names.contains(&"agentic_ns__utils__read_file"),
        "namespace member flattened: {names:?}"
    );
    assert!(names.contains(&"shell"), "shell lowered: {names:?}");
    assert!(names.contains(&"tool_search"), "tool_search lowered: {names:?}");
}

// -----------------------------------------------------------------------------
// Streaming: a rich client tool fails closed without the streaming owner
// -----------------------------------------------------------------------------

/// A streaming request that declares a rich `custom` client tool fails closed
/// with HTTP 500 before any upstream call when the `openai_stream_events` logical
/// SSE owner is NOT in the pipeline to restore the lowered calls — an operator
/// misconfiguration. The lowered private function name is never streamed to the
/// client in an un-restored SSE event, and the backend must never be contacted.
#[test]
fn streaming_rich_client_tool_without_stream_owner_fails_closed() {
    // The backend would 200 if ever contacted; the test asserts it is not.
    let backend_response = serde_json::json!({
        "id": "resp_never",
        "object": "response",
        "status": "completed",
        "output": []
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_streaming_no_owner");
    // Config variant WITHOUT openai_stream_events so the marker is never armed.
    let config = load_client_tool_compat_config_without_stream_owner(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "stream": true,
        "input": "Apply the patch.",
        "tools": [{
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a unified diff to the workspace."
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(
        parse_status(&raw),
        500,
        "streaming rich client tools without openai_stream_events must fail closed: {raw}"
    );
    let body = parse_body(&raw);
    assert!(
        body.contains("openai_stream_events"),
        "the rejection names the missing streaming owner: {body}"
    );
    assert!(
        backend_requests(&model).is_empty(),
        "the backend must never be contacted when the request fails closed"
    );
}

// -----------------------------------------------------------------------------
// Fail closed: an unsupported legacy local_shell declaration is rejected upstream
// -----------------------------------------------------------------------------

/// The legacy `local_shell` tool restores to a distinct `local_shell_call` output
/// shape this adapter does not yet reconstruct, so a `local_shell` declaration
/// fails closed with HTTP 400 before any upstream call rather than being forwarded
/// to a function-only backend as an unsupported tool. The backend must never be
/// contacted.
#[test]
fn local_shell_declaration_fails_closed_before_upstream() {
    // The backend would 200 if ever contacted; the test asserts it is not.
    let backend_response = serde_json::json!({
        "id": "resp_never",
        "object": "response",
        "status": "completed",
        "output": []
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_local_shell");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Run a command.",
        "tools": [{"type": "local_shell"}]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(
        parse_status(&raw),
        400,
        "an unsupported local_shell declaration must fail closed: {raw}"
    );
    let body = parse_body(&raw);
    assert!(
        body.contains("local_shell"),
        "the rejection names the unsupported tool: {body}"
    );
    assert!(
        backend_requests(&model).is_empty(),
        "the backend must never be contacted when the request fails closed"
    );
}

// -----------------------------------------------------------------------------
// Native passthrough: a plain function tool is unchanged in both directions
// -----------------------------------------------------------------------------

/// A request that declares only a plain `function` tool is a transparent
/// passthrough: the backend receives the tool unchanged and the client receives
/// the backend's `function_call` reply without any typed-item restoration.
#[test]
fn native_function_tool_passes_through_unchanged() {
    let backend_response = serde_json::json!({
        "id": "resp_native",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_weather",
            "call_id": "call_weather",
            "name": "get_weather",
            "arguments": r#"{"location":"SF"}"#,
            "status": "completed"
        }]
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_native");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "What is the weather in SF?",
        "tools": [{
            "type": "function",
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
                "additionalProperties": false
            }
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(parse_status(&raw), 200, "native passthrough should return 200: {raw}");

    // The backend saw the plain function tool untouched.
    let model_reqs = inference_requests(&model);
    assert_eq!(model_reqs.len(), 1, "one inference round");
    let backend_body: serde_json::Value =
        serde_json::from_str(&model_reqs[0].body).expect("backend request body should be JSON");
    let backend_tools = backend_body["tools"]
        .as_array()
        .expect("backend request should carry the function tool");
    assert_eq!(backend_tools.len(), 1, "one tool forwarded: {backend_body}");
    assert_eq!(backend_tools[0]["type"], "function", "function forwarded verbatim");
    assert_eq!(backend_tools[0]["name"], "get_weather", "function name unchanged");

    // The client sees the model's function_call unchanged — no restoration.
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("client response should be JSON");
    let output = response["output"].as_array().expect("output array present");
    assert_eq!(output.len(), 1, "one output item: {response}");
    assert_eq!(
        output[0]["type"], "function_call",
        "a plain function_call must not be restyled: {response}"
    );
    assert_eq!(output[0]["name"], "get_weather", "function name preserved");
    assert!(
        output.iter().all(|item| item["type"] != "custom_tool_call"),
        "native traffic must not gain a restored typed item: {response}"
    );
}

// -----------------------------------------------------------------------------
// Streaming: a custom client tool is restored live in the SSE lifecycle
// -----------------------------------------------------------------------------

/// A streaming request that declares a rich `custom` client tool has the tool
/// lowered to a private `function` on the wire and the backend's streamed
/// `function_call` lifecycle restored live to a `custom_tool_call` — with the
/// single string parameter unwrapped into the plain-string `input` — by the
/// `openai_stream_events` owner (#1159). The client never sees a bare
/// `function_call` output item for the restored tool.
#[test]
fn streaming_custom_tool_restores_lifecycle() {
    let sse_body = concat!(
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"apply_patch\",\"arguments\":\"\"}}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":0,\"delta\":\"{\\\"input\\\":\\\"*** Begin Patch\\\"}\"}\n\n",
        "event: response.function_call_arguments.done\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_1\",\"output_index\":0,\"arguments\":\"{\\\"input\\\":\\\"*** Begin Patch\\\"}\"}\n\n",
        "event: response.output_item.done\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"apply_patch\",\"arguments\":\"{\\\"input\\\":\\\"*** Begin Patch\\\"}\"}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_custom_stream\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"apply_patch\",\"arguments\":\"{\\\"input\\\":\\\"*** Begin Patch\\\"}\"}],\"tools\":[{\"type\":\"function\",\"name\":\"apply_patch\"}]}}\n\n",
        "event: done\ndata: [DONE]\n\n",
    );
    let model = Backend::fixed(sse_body)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_stream_custom");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "stream": true,
        "input": "Apply the patch.",
        "tools": [{
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a unified diff to the workspace."
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "streaming custom restore should return 200: {raw}"
    );
    assert_eq!(
        parse_header(&raw, "content-type").as_deref(),
        Some("text/event-stream"),
        "streaming response keeps the SSE content type"
    );
    let body = parse_body(&raw);
    assert!(
        body.contains("\"type\":\"custom_tool_call\""),
        "the streamed function_call is restored to a custom_tool_call: {body}"
    );
    assert!(
        body.contains("*** Begin Patch"),
        "the custom input is unwrapped and streamed to the client: {body}"
    );
}

// -----------------------------------------------------------------------------
// Streaming: a local shell client tool is restored live to a shell_call
// -----------------------------------------------------------------------------

/// A streaming request that declares a local `shell` client tool has the tool
/// lowered to a private `function` named `shell` and the backend's streamed
/// `function_call` restored live to a `shell_call` with `environment.type ==
/// "local"` and the shell commands recovered (#1159).
#[test]
fn streaming_shell_tool_restores_local_shell_call() {
    let sse_body = concat!(
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_sh1\",\"call_id\":\"call_sh1\",\"name\":\"shell\",\"arguments\":\"\"}}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_sh1\",\"output_index\":0,\"delta\":\"{\\\"commands\\\":[\\\"ls\\\",\\\"-la\\\"]}\"}\n\n",
        "event: response.function_call_arguments.done\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_sh1\",\"output_index\":0,\"arguments\":\"{\\\"commands\\\":[\\\"ls\\\",\\\"-la\\\"]}\"}\n\n",
        "event: response.output_item.done\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_sh1\",\"call_id\":\"call_sh1\",\"name\":\"shell\",\"arguments\":\"{\\\"commands\\\":[\\\"ls\\\",\\\"-la\\\"]}\"}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_shell_stream\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"id\":\"fc_sh1\",\"call_id\":\"call_sh1\",\"name\":\"shell\",\"arguments\":\"{\\\"commands\\\":[\\\"ls\\\",\\\"-la\\\"]}\"}],\"tools\":[{\"type\":\"function\",\"name\":\"shell\"}]}}\n\n",
        "event: done\ndata: [DONE]\n\n",
    );
    let model = Backend::fixed(sse_body)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_stream_shell");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "stream": true,
        "input": "List the files.",
        "tools": [{"type": "shell", "environment": {"type": "local"}}]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "streaming shell restore should return 200: {raw}"
    );
    let body = parse_body(&raw);
    assert!(
        body.contains("\"type\":\"shell_call\""),
        "the streamed function_call is restored to a shell_call: {body}"
    );
    assert!(
        body.contains("\"local\""),
        "the restored shell call is stamped with a local environment: {body}"
    );
    assert!(
        body.contains("\"ls\"") && body.contains("\"-la\""),
        "the shell commands are recovered onto the restored call: {body}"
    );
}

// -----------------------------------------------------------------------------
// Streaming: a namespace member never leaks its private lowered name
// -----------------------------------------------------------------------------

/// A streaming request that declares a `namespace` member has the member lowered
/// to a flat private `function` name (`agentic_ns__utils__read_file`) and the
/// backend's streamed `function_call` restored in place to its namespaced form
/// (bare member name `read_file`, `namespace` `utils` re-added). The private
/// lowered name must never appear anywhere in the streamed body (#1159).
#[test]
fn streaming_namespace_member_never_leaks_private_name() {
    let sse_body = concat!(
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_ns1\",\"call_id\":\"call_ns1\",\"name\":\"agentic_ns__utils__read_file\",\"arguments\":\"\"}}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_ns1\",\"output_index\":0,\"delta\":\"{\\\"path\\\":\\\"/etc/hosts\\\"}\"}\n\n",
        "event: response.function_call_arguments.done\n",
        "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_ns1\",\"output_index\":0,\"arguments\":\"{\\\"path\\\":\\\"/etc/hosts\\\"}\"}\n\n",
        "event: response.output_item.done\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\"fc_ns1\",\"call_id\":\"call_ns1\",\"name\":\"agentic_ns__utils__read_file\",\"arguments\":\"{\\\"path\\\":\\\"/etc/hosts\\\"}\"}}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_ns_stream\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"id\":\"fc_ns1\",\"call_id\":\"call_ns1\",\"name\":\"agentic_ns__utils__read_file\",\"arguments\":\"{\\\"path\\\":\\\"/etc/hosts\\\"}\"}],\"tools\":[{\"type\":\"function\",\"name\":\"agentic_ns__utils__read_file\"}]}}\n\n",
        "event: done\ndata: [DONE]\n\n",
    );
    let model = Backend::fixed(sse_body)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_stream_namespace");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "stream": true,
        "input": "Read the hosts file.",
        "tools": [{
            "type": "namespace",
            "name": "utils",
            "description": "Local filesystem utilities.",
            "tools": [{
                "type": "function",
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": false
                }
            }]
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "streaming namespace restore should return 200: {raw}"
    );
    let body = parse_body(&raw);
    assert!(
        !body.contains("agentic_ns__"),
        "the private lowered namespace name must never reach the client on the stream: {body}"
    );
    assert!(
        body.contains("\"name\":\"read_file\""),
        "the restored namespaced call carries the bare member name: {body}"
    );
    assert!(
        body.contains("\"namespace\":\"utils\""),
        "the restored namespaced call re-adds its namespace: {body}"
    );
}

#[test]
fn namespace_blank_description_is_accepted_by_pinned_schema() {
    // NamespaceToolParam requires `description` as a string but does not set
    // minLength, so empty and whitespace-only values must reach the backend.
    // Missing / non-string descriptions stay rejected.
    use serde_json::json;

    let mut outcomes = Vec::new();
    for (label, description) in [
        ("nonblank", Some(json!("Utilities"))),
        ("empty", Some(json!(""))),
        ("whitespace", Some(json!("   "))),
        ("missing", None),
        ("nonstring", Some(json!(17))),
    ] {
        let response = json!({
            "id": "resp_namespace_validation",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "test",
            "output": [],
            "error": null,
            "incomplete_details": null,
            "instructions": null,
            "max_output_tokens": null,
            "parallel_tool_calls": true,
            "previous_response_id": null,
            "reasoning": {"effort": null, "summary": null},
            "store": false,
            "temperature": 1.0,
            "text": {"format": {"type": "text"}},
            "tool_choice": "auto",
            "tools": [],
            "top_p": 1.0,
            "truncation": "disabled",
            "usage": {
                "input_tokens": 1,
                "output_tokens": 0,
                "total_tokens": 1,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0}
            },
            "metadata": {}
        });
        let backend = StatefulCapturingBackend::new(vec![(200, response.to_string())]).start_with_shutdown();
        let db = TempSqlite::new("namespace_blank_description");
        let config = load_client_tool_compat_config(free_port(), backend.port(), db.url());
        let proxy = start_proxy(&config);
        let mut tool = json!({
            "type": "namespace",
            "name": "n",
            "tools": [{
                "type": "function",
                "name": "f",
                "parameters": {"type": "object", "properties": {}},
                "strict": false
            }]
        });
        if let Some(value) = description {
            tool["description"] = value;
        }
        let request = json!({
            "model": "test",
            "input": "hi",
            "stream": false,
            "store": false,
            "tools": [tool]
        });
        let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request.to_string()));
        let count = inference_requests(&backend).len();
        let status = parse_status(&raw);
        outcomes.push((label, status, count));
    }

    assert_eq!(outcomes[0], ("nonblank", 200, 1), "positive control");
    assert_eq!(
        outcomes[1],
        ("empty", 200, 1),
        "empty string description is schema-valid"
    );
    assert_eq!(
        outcomes[2],
        ("whitespace", 200, 1),
        "whitespace-only description is schema-valid"
    );
    assert_eq!(
        outcomes[3],
        ("missing", 400, 0),
        "required description remains required"
    );
    assert_eq!(outcomes[4], ("nonstring", 400, 0), "description remains a string");
}

// -----------------------------------------------------------------------------
// Streaming: a deferred shell opening still precedes a later parallel function
// -----------------------------------------------------------------------------

/// Build the backend SSE body for a parallel shell + ordinary-function round where
/// the upstream announces openings in order (`[0, 1]`) but the ordinary function at
/// index 1 streams and completes its arguments *before* the shell at index 0.
///
/// A `shell` call cannot be announced as a schema-valid `shell_call` until its
/// arguments are final, so Praxis suppresses the raw `output_item.added` at index 0
/// and synthesizes the typed opening at `arguments.done` (#1159 Task 6). Because the
/// shell's arguments arrive last, that synthesized opening would otherwise be emitted
/// after index 1's opening, flipping the client-visible order to `[1, 0]` and
/// tripping the OpenAI SDK streaming accumulator (#1767). Returned as either one
/// coalesced chunk or one chunk per event.
fn shell_opening_order_sse(coalesced: bool) -> Vec<String> {
    // (event, data) pairs for each upstream SSE frame, in the order the backend emits
    // them: both items open in index order (0 then 1), the ordinary function at index 1
    // streams and completes first, then the shell at index 0 completes last. Raw-string
    // data keeps the embedded JSON quotes unescaped and keeps this fixture off the stack
    // (clippy::large_stack_frames).
    let frames: [(&str, &str); 9] = [
        (
            "response.output_item.added",
            r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_sh1","call_id":"call_sh1","name":"shell","arguments":"","status":"in_progress"}}"#,
        ),
        (
            "response.output_item.added",
            r#"{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_lookup","call_id":"call_lookup","name":"lookup","arguments":"","status":"in_progress"}}"#,
        ),
        (
            "response.function_call_arguments.delta",
            r#"{"type":"response.function_call_arguments.delta","output_index":1,"item_id":"fc_lookup","delta":"{}"}"#,
        ),
        (
            "response.function_call_arguments.done",
            r#"{"type":"response.function_call_arguments.done","output_index":1,"item_id":"fc_lookup","name":"lookup","arguments":"{}"}"#,
        ),
        (
            "response.output_item.done",
            r#"{"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","id":"fc_lookup","call_id":"call_lookup","name":"lookup","arguments":"{}","status":"completed"}}"#,
        ),
        (
            "response.function_call_arguments.delta",
            r#"{"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_sh1","delta":"{\"commands\":[\"pwd\"]}"}"#,
        ),
        (
            "response.function_call_arguments.done",
            r#"{"type":"response.function_call_arguments.done","output_index":0,"item_id":"fc_sh1","name":"shell","arguments":"{\"commands\":[\"pwd\"]}"}"#,
        ),
        (
            "response.output_item.done",
            r#"{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_sh1","call_id":"call_sh1","name":"shell","arguments":"{\"commands\":[\"pwd\"]}","status":"completed"}}"#,
        ),
        (
            "response.completed",
            r#"{"type":"response.completed","response":{"id":"resp_order","object":"response","status":"completed","output":[{"type":"function_call","id":"fc_sh1","call_id":"call_sh1","name":"shell","arguments":"{\"commands\":[\"pwd\"]}","status":"completed"},{"type":"function_call","id":"fc_lookup","call_id":"call_lookup","name":"lookup","arguments":"{}","status":"completed"}],"parallel_tool_calls":true,"tool_choice":"auto","tools":[]}}"#,
        ),
    ];
    let rendered: Vec<String> = frames
        .iter()
        .map(|(event, data)| format!("event: {event}\ndata: {data}\n\n"))
        .collect();
    if coalesced { vec![rendered.concat()] } else { rendered }
}

/// Drive the parallel shell + function round and assert the client-visible openings
/// stay contiguous and ascending (`[0, 1]`), with the terminal output ordered
/// `shell_call` then `function_call` (#1767). Parameterized over chunk framing so
/// both a coalesced chunk and one-event-per-chunk delivery are covered.
fn assert_shell_opening_order_preserved(coalesced: bool) {
    let model = Backend::chunked(shell_opening_order_sse(coalesced))
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_stream_order");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Inspect the environment and look up data.",
        "stream": true,
        "parallel_tool_calls": true,
        "tools": [
            {"type": "shell", "environment": {"type": "local"}},
            {
                "type": "function",
                "name": "lookup",
                "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": false},
                "strict": true
            }
        ]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "streaming parallel shell order should return 200: {raw}"
    );
    let body = parse_body(&raw);

    let events: Vec<serde_json::Value> = body
        .split("\n\n")
        .filter_map(|frame| frame.lines().find_map(|line| line.strip_prefix("data: ")))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("each streamed data line is JSON"))
        .collect();

    // Exactly one terminal, no error frame.
    assert_eq!(
        events.iter().filter(|e| e["type"] == "response.completed").count(),
        1,
        "exactly one response.completed: {body}"
    );
    assert!(
        !events
            .iter()
            .any(|e| e["type"] == "response.failed" || e["type"] == "error"),
        "no failure frame may appear: {body}"
    );

    // The regression: openings must be announced in ascending, contiguous index
    // order even though the shell's opening is deferred until its arguments.done.
    let openings: Vec<u64> = events
        .iter()
        .filter(|e| e["type"] == "response.output_item.added")
        .map(|e| e["output_index"].as_u64().expect("added events carry an output_index"))
        .collect();
    assert_eq!(
        openings,
        vec![0, 1],
        "the deferred shell opening must still precede the later function (SDK accumulator \
         requires contiguous ascending openings): {body}"
    );

    // Reordering the deferred opening ahead of the staged events must not make
    // sequence numbers run backwards: they are stamped in emission order (#1767).
    let sequence_numbers: Vec<u64> = events.iter().filter_map(|e| e["sequence_number"].as_u64()).collect();
    assert!(
        sequence_numbers.windows(2).all(|pair| pair[0] < pair[1]),
        "client sequence_numbers must increase monotonically in emission order: {sequence_numbers:?}"
    );

    // The terminal output stays ordered: shell_call at index 0, function_call at 1.
    let completed = events
        .iter()
        .find(|e| e["type"] == "response.completed")
        .expect("a response.completed frame");
    assert_eq!(completed["response"]["output"][0]["type"], "shell_call", "{body}");
    assert_eq!(completed["response"]["output"][1]["type"], "function_call", "{body}");
}

/// A deferred shell opening still precedes a later parallel function when each SSE
/// event arrives in its own chunk (#1767).
#[test]
fn streaming_deferred_shell_opening_precedes_later_function_separate_chunks() {
    assert_shell_opening_order_preserved(false);
}

/// A deferred shell opening still precedes a later parallel function when the whole
/// round arrives coalesced into a single chunk (#1767).
#[test]
fn streaming_deferred_shell_opening_precedes_later_function_coalesced_chunk() {
    assert_shell_opening_order_preserved(true);
}

/// Two deferred shell openings straddling an ordinary function (indices 0, 1, 2) where
/// the function completes first and the shells complete in order: the earlier shell's
/// fill must release the staged function opening even though the later shell is still
/// pending, so openings stay `[0, 1, 2]` (#1767). A naive "flush only when no opening
/// is pending" instead emits `[0, 2, 1]`.
#[test]
fn streaming_two_deferred_shell_openings_release_prefix_in_order() {
    // Upstream opens 0 (shell), 1 (function), 2 (shell) in order; the function at
    // index 1 completes first, then shell 0, then shell 2.
    let frames: [(&str, &str); 13] = [
        (
            "response.output_item.added",
            r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_sh_a","call_id":"call_sh_a","name":"shell","arguments":"","status":"in_progress"}}"#,
        ),
        (
            "response.output_item.added",
            r#"{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_lookup","call_id":"call_lookup","name":"lookup","arguments":"","status":"in_progress"}}"#,
        ),
        (
            "response.output_item.added",
            r#"{"type":"response.output_item.added","output_index":2,"item":{"type":"function_call","id":"fc_sh_b","call_id":"call_sh_b","name":"shell","arguments":"","status":"in_progress"}}"#,
        ),
        (
            "response.function_call_arguments.delta",
            r#"{"type":"response.function_call_arguments.delta","output_index":1,"item_id":"fc_lookup","delta":"{}"}"#,
        ),
        (
            "response.function_call_arguments.done",
            r#"{"type":"response.function_call_arguments.done","output_index":1,"item_id":"fc_lookup","name":"lookup","arguments":"{}"}"#,
        ),
        (
            "response.output_item.done",
            r#"{"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","id":"fc_lookup","call_id":"call_lookup","name":"lookup","arguments":"{}","status":"completed"}}"#,
        ),
        (
            "response.function_call_arguments.delta",
            r#"{"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_sh_a","delta":"{\"commands\":[\"pwd\"]}"}"#,
        ),
        (
            "response.function_call_arguments.done",
            r#"{"type":"response.function_call_arguments.done","output_index":0,"item_id":"fc_sh_a","name":"shell","arguments":"{\"commands\":[\"pwd\"]}"}"#,
        ),
        (
            "response.output_item.done",
            r#"{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_sh_a","call_id":"call_sh_a","name":"shell","arguments":"{\"commands\":[\"pwd\"]}","status":"completed"}}"#,
        ),
        (
            "response.function_call_arguments.delta",
            r#"{"type":"response.function_call_arguments.delta","output_index":2,"item_id":"fc_sh_b","delta":"{\"commands\":[\"ls\"]}"}"#,
        ),
        (
            "response.function_call_arguments.done",
            r#"{"type":"response.function_call_arguments.done","output_index":2,"item_id":"fc_sh_b","name":"shell","arguments":"{\"commands\":[\"ls\"]}"}"#,
        ),
        (
            "response.output_item.done",
            r#"{"type":"response.output_item.done","output_index":2,"item":{"type":"function_call","id":"fc_sh_b","call_id":"call_sh_b","name":"shell","arguments":"{\"commands\":[\"ls\"]}","status":"completed"}}"#,
        ),
        (
            "response.completed",
            r#"{"type":"response.completed","response":{"id":"resp_order","object":"response","status":"completed","output":[{"type":"function_call","id":"fc_sh_a","call_id":"call_sh_a","name":"shell","arguments":"{\"commands\":[\"pwd\"]}","status":"completed"},{"type":"function_call","id":"fc_lookup","call_id":"call_lookup","name":"lookup","arguments":"{}","status":"completed"},{"type":"function_call","id":"fc_sh_b","call_id":"call_sh_b","name":"shell","arguments":"{\"commands\":[\"ls\"]}","status":"completed"}],"parallel_tool_calls":true,"tool_choice":"auto","tools":[]}}"#,
        ),
    ];
    let body_frames: Vec<String> = frames
        .iter()
        .map(|(event, data)| format!("event: {event}\ndata: {data}\n\n"))
        .collect();
    let model = Backend::chunked(body_frames)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_stream_order_multi");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Inspect the environment twice and look up data.",
        "stream": true,
        "parallel_tool_calls": true,
        "tools": [
            {"type": "shell", "environment": {"type": "local"}},
            {
                "type": "function",
                "name": "lookup",
                "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": false},
                "strict": true
            }
        ]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "multi-shell parallel order should return 200: {raw}"
    );
    let body = parse_body(&raw);

    let events: Vec<serde_json::Value> = body
        .split("\n\n")
        .filter_map(|frame| frame.lines().find_map(|line| line.strip_prefix("data: ")))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("each streamed data line is JSON"))
        .collect();

    let openings: Vec<u64> = events
        .iter()
        .filter(|e| e["type"] == "response.output_item.added")
        .map(|e| e["output_index"].as_u64().expect("added events carry an output_index"))
        .collect();
    assert_eq!(
        openings,
        vec![0, 1, 2],
        "an earlier shell fill must release the staged function opening before the later \
         shell opens, keeping openings ascending: {body}"
    );

    let sequence_numbers: Vec<u64> = events.iter().filter_map(|e| e["sequence_number"].as_u64()).collect();
    assert!(
        sequence_numbers.windows(2).all(|pair| pair[0] < pair[1]),
        "client sequence_numbers must increase monotonically: {sequence_numbers:?}"
    );

    let completed = events
        .iter()
        .find(|e| e["type"] == "response.completed")
        .expect("a response.completed frame");
    let output_types: Vec<&str> = completed["response"]["output"]
        .as_array()
        .expect("terminal output array")
        .iter()
        .map(|item| item["type"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(
        output_types,
        vec!["shell_call", "function_call", "shell_call"],
        "terminal output keeps its index order: {body}"
    );
}

/// Two adjacent deferred shell openings (indices 0, 1) with an ordinary item at index 2,
/// where the later shell (index 1) completes before the earlier shell (index 0). The
/// synthesized opening for index 1 is therefore staged *after* index 2's events, so a
/// release in arrival order would emit openings `[0, 2, 1]`. Releasing in output-index
/// order keeps them `[0, 1, 2]` (#1767).
#[test]
fn streaming_later_deferred_opening_releases_in_index_order() {
    let frames: [(&str, &str); 13] = [
        (
            "response.output_item.added",
            r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_sh_a","call_id":"call_sh_a","name":"shell","arguments":"","status":"in_progress"}}"#,
        ),
        (
            "response.output_item.added",
            r#"{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_sh_b","call_id":"call_sh_b","name":"shell","arguments":"","status":"in_progress"}}"#,
        ),
        (
            "response.output_item.added",
            r#"{"type":"response.output_item.added","output_index":2,"item":{"type":"function_call","id":"fc_lookup","call_id":"call_lookup","name":"lookup","arguments":"","status":"in_progress"}}"#,
        ),
        (
            "response.function_call_arguments.delta",
            r#"{"type":"response.function_call_arguments.delta","output_index":2,"item_id":"fc_lookup","delta":"{}"}"#,
        ),
        (
            "response.function_call_arguments.done",
            r#"{"type":"response.function_call_arguments.done","output_index":2,"item_id":"fc_lookup","name":"lookup","arguments":"{}"}"#,
        ),
        (
            "response.output_item.done",
            r#"{"type":"response.output_item.done","output_index":2,"item":{"type":"function_call","id":"fc_lookup","call_id":"call_lookup","name":"lookup","arguments":"{}","status":"completed"}}"#,
        ),
        (
            "response.function_call_arguments.delta",
            r#"{"type":"response.function_call_arguments.delta","output_index":1,"item_id":"fc_sh_b","delta":"{\"commands\":[\"ls\"]}"}"#,
        ),
        (
            "response.function_call_arguments.done",
            r#"{"type":"response.function_call_arguments.done","output_index":1,"item_id":"fc_sh_b","name":"shell","arguments":"{\"commands\":[\"ls\"]}"}"#,
        ),
        (
            "response.output_item.done",
            r#"{"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","id":"fc_sh_b","call_id":"call_sh_b","name":"shell","arguments":"{\"commands\":[\"ls\"]}","status":"completed"}}"#,
        ),
        (
            "response.function_call_arguments.delta",
            r#"{"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_sh_a","delta":"{\"commands\":[\"pwd\"]}"}"#,
        ),
        (
            "response.function_call_arguments.done",
            r#"{"type":"response.function_call_arguments.done","output_index":0,"item_id":"fc_sh_a","name":"shell","arguments":"{\"commands\":[\"pwd\"]}"}"#,
        ),
        (
            "response.output_item.done",
            r#"{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_sh_a","call_id":"call_sh_a","name":"shell","arguments":"{\"commands\":[\"pwd\"]}","status":"completed"}}"#,
        ),
        (
            "response.completed",
            r#"{"type":"response.completed","response":{"id":"resp_order","object":"response","status":"completed","output":[{"type":"function_call","id":"fc_sh_a","call_id":"call_sh_a","name":"shell","arguments":"{\"commands\":[\"pwd\"]}","status":"completed"},{"type":"function_call","id":"fc_sh_b","call_id":"call_sh_b","name":"shell","arguments":"{\"commands\":[\"ls\"]}","status":"completed"},{"type":"function_call","id":"fc_lookup","call_id":"call_lookup","name":"lookup","arguments":"{}","status":"completed"}],"parallel_tool_calls":true,"tool_choice":"auto","tools":[]}}"#,
        ),
    ];
    let body_frames: Vec<String> = frames
        .iter()
        .map(|(event, data)| format!("event: {event}\ndata: {data}\n\n"))
        .collect();
    let model = Backend::chunked(body_frames)
        .header("content-type", "text/event-stream")
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_stream_order_outoforder");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Inspect the environment twice and look up data.",
        "stream": true,
        "parallel_tool_calls": true,
        "tools": [
            {"type": "shell", "environment": {"type": "local"}},
            {
                "type": "function",
                "name": "lookup",
                "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": false},
                "strict": true
            }
        ]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "out-of-order shell completion should return 200: {raw}"
    );
    let body = parse_body(&raw);

    let events: Vec<serde_json::Value> = body
        .split("\n\n")
        .filter_map(|frame| frame.lines().find_map(|line| line.strip_prefix("data: ")))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("each streamed data line is JSON"))
        .collect();

    let openings: Vec<u64> = events
        .iter()
        .filter(|e| e["type"] == "response.output_item.added")
        .map(|e| e["output_index"].as_u64().expect("added events carry an output_index"))
        .collect();
    assert_eq!(
        openings,
        vec![0, 1, 2],
        "a later shell's synthesized opening, staged out of arrival order, must still be \
         released in index order: {body}"
    );

    let sequence_numbers: Vec<u64> = events.iter().filter_map(|e| e["sequence_number"].as_u64()).collect();
    assert!(
        sequence_numbers.windows(2).all(|pair| pair[0] < pair[1]),
        "client sequence_numbers must increase monotonically: {sequence_numbers:?}"
    );

    let completed = events
        .iter()
        .find(|e| e["type"] == "response.completed")
        .expect("a response.completed frame");
    let output_types: Vec<&str> = completed["response"]["output"]
        .as_array()
        .expect("terminal output array")
        .iter()
        .map(|item| item["type"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(
        output_types,
        vec!["shell_call", "shell_call", "function_call"],
        "terminal output keeps its index order: {body}"
    );
}

// -----------------------------------------------------------------------------
// Stored continuation: client-owned tool history survives replay (#1764)
// -----------------------------------------------------------------------------

/// A completed backend response object the store can persist and rehydrate.
fn history_backend_response(id: &str, store: bool) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "error": null,
        "incomplete_details": null,
        "instructions": null,
        "max_output_tokens": null,
        "model": "gpt-4.1",
        "output": [{
            "type": "message",
            "id": "msg_history",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Acknowledged", "annotations": [], "logprobs": []}]
        }],
        "parallel_tool_calls": true,
        "previous_response_id": null,
        "reasoning": null,
        "store": store,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0}
        },
        "metadata": {}
    })
}

/// Drive the two-request stored-continuation flow and return the backend request
/// bodies for both rounds (`store: true` first request, then a `store: false`
/// continuation keyed by `previous_response_id`).
///
/// `custom` selects between client-owned `custom_tool_call`/`custom_tool_call_output`
/// history (the #1764 regression) and ordinary `function_call`/`function_call_output`
/// history (the positive control). Either pair carries the same `call_history`
/// `call_id` and `SENTINEL` output.
#[expect(
    clippy::large_stack_frames,
    reason = "stored continuation JSON values are bounded integration-test fixtures"
)]
fn stored_client_tool_continuation(custom: bool) -> (serde_json::Value, serde_json::Value) {
    const SENTINEL: &str = "PRIOR_CLIENT_TOOL_RESULT_SENTINEL";

    let model = StatefulCapturingBackend::new(vec![
        (200, history_backend_response("resp_history_1", true).to_string()),
        (200, history_backend_response("resp_history_2", false).to_string()),
    ])
    .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_stored_history");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let (tools, call, output) = if custom {
        (
            serde_json::json!([{"type": "custom", "name": "do_work"}]),
            serde_json::json!({
                "type": "custom_tool_call",
                "call_id": "call_history",
                "name": "do_work",
                "input": "Prior invocation"
            }),
            serde_json::json!({
                "type": "custom_tool_call_output",
                "call_id": "call_history",
                "output": SENTINEL
            }),
        )
    } else {
        (
            serde_json::json!([{
                "type": "function",
                "name": "do_work",
                "parameters": {"type": "object", "properties": {}},
                "strict": false
            }]),
            serde_json::json!({
                "type": "function_call",
                "call_id": "call_history",
                "name": "do_work",
                "arguments": "{}"
            }),
            serde_json::json!({
                "type": "function_call_output",
                "call_id": "call_history",
                "output": SENTINEL
            }),
        )
    };

    // First request: a rich client-tool history is stored under resp_history_1.
    let first = serde_json::json!({
        "model": "gpt-4.1",
        "input": [
            {"type": "message", "role": "user", "content": "Previous turn"},
            call,
            output
        ],
        "tools": tools,
        "stream": false,
        "store": true
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&first).unwrap()),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "valid initial rich history must succeed: {raw}"
    );
    let first_response: serde_json::Value =
        serde_json::from_str(&parse_body(&raw)).expect("first response should be JSON");
    let stored_id = first_response["id"].as_str().expect("first response carries an id");

    // Second request: a stored continuation keyed by previous_response_id.
    let second = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Continue from the prior result",
        "tools": tools,
        "previous_response_id": stored_id,
        "stream": false,
        "store": false
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&second).unwrap()),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "valid stored continuation must complete: {raw}"
    );

    let posts = inference_requests(&model);
    assert_eq!(posts.len(), 2, "exactly two inference rounds: one per request");
    for post in &posts {
        assert_eq!(post.uri, "/v1/responses", "every round hits native /v1/responses");
    }
    let first_wire: serde_json::Value =
        serde_json::from_str(&posts[0].body).expect("first backend body should be JSON");
    let second_wire: serde_json::Value =
        serde_json::from_str(&posts[1].body).expect("second backend body should be JSON");

    // Control: the first round already lowers the client-owned pair to the
    // function shape, so the result sentinel reaches the backend.
    let first_items = first_wire["input"].as_array().expect("first backend input is an array");
    assert!(
        first_items
            .iter()
            .any(|item| item["type"] == "function_call_output" && item["output"] == SENTINEL),
        "initial lowering must send the client-tool result to the backend: {first_wire}"
    );

    (second_wire, serde_json::json!(SENTINEL))
}

/// #1764 positive control: ordinary `function_call`/`function_call_output`
/// history already survives stored replay and reaches the continuation backend.
#[test]
fn stored_function_tool_history_survives_continuation() {
    let (second_wire, sentinel) = stored_client_tool_continuation(false);
    let items = second_wire["input"]
        .as_array()
        .expect("second backend input is an array");
    let call_pos = items
        .iter()
        .position(|item| item["type"] == "function_call" && item["call_id"] == "call_history");
    let output_pos = items.iter().position(|item| {
        item["type"] == "function_call_output" && item["call_id"] == "call_history" && item["output"] == sentinel
    });
    assert!(
        call_pos.is_some() && output_pos.is_some() && call_pos < output_pos,
        "the stored function call/output pair must replay in order: {second_wire}"
    );
}

/// #1764 regression: a stored `custom_tool_call`/`custom_tool_call_output` pair
/// must survive replay and be lowered to the function shape on the continuation
/// backend request, instead of being silently dropped before adapter lowering.
#[test]
fn stored_custom_tool_history_survives_continuation() {
    let (second_wire, sentinel) = stored_client_tool_continuation(true);
    let items = second_wire["input"]
        .as_array()
        .expect("second backend input is an array");
    assert!(
        items
            .iter()
            .all(|item| item["type"] != "custom_tool_call" && item["type"] != "custom_tool_call_output"),
        "no raw custom item may reach the function-only backend: {second_wire}"
    );
    let call_pos = items
        .iter()
        .position(|item| item["type"] == "function_call" && item["call_id"] == "call_history");
    let output_pos = items.iter().position(|item| {
        item["type"] == "function_call_output" && item["call_id"] == "call_history" && item["output"] == sentinel
    });
    assert!(
        call_pos.is_some() && output_pos.is_some() && call_pos < output_pos,
        "the stored custom call/output pair must replay and lower in order: {second_wire}"
    );
}

/// #2048: a stored `shell_call`/`shell_call_output` pair must survive replay and
/// be lowered to the function shape on the continuation backend request, instead
/// of being silently dropped before adapter lowering.
#[test]
fn stored_shell_tool_history_survives_continuation() {
    const SENTINEL: &str = "SHELL_RESULT_SENTINEL";

    let model = StatefulCapturingBackend::new(vec![
        (200, history_backend_response("resp_shell_1", true).to_string()),
        (200, history_backend_response("resp_shell_2", false).to_string()),
    ])
    .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("shell_tool_stored_history");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let first = serde_json::json!({
        "model": "gpt-4.1",
        "input": [
            {"type": "message", "role": "user", "content": "Previous turn"},
            {
                "type": "shell_call",
                "call_id": "call_history",
                "action": {"commands": ["ls"]},
                "environment": {"type": "local"},
                "id": "sh_9",
                "status": "completed"
            },
            {
                "type": "shell_call_output",
                "call_id": "call_history",
                "output": [{"stdout": SENTINEL, "stderr": "", "outcome": {"type": "exit", "exit_code": 0}}]
            }
        ],
        "tools": [{"type": "shell"}],
        "stream": false,
        "store": true
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&first).unwrap()),
    );
    assert_eq!(parse_status(&raw), 200, "initial shell history must succeed: {raw}");
    let first_response: serde_json::Value =
        serde_json::from_str(&parse_body(&raw)).expect("first response should be JSON");
    let stored_id = first_response["id"].as_str().expect("first response carries an id");

    let second = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Continue from the prior result",
        "tools": [{"type": "shell"}],
        "previous_response_id": stored_id,
        "stream": false,
        "store": false
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&second).unwrap()),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "stored shell continuation must complete: {raw}"
    );

    let posts = inference_requests(&model);
    assert_eq!(posts.len(), 2, "exactly two inference rounds");
    let second_wire: serde_json::Value =
        serde_json::from_str(&posts[1].body).expect("second backend body should be JSON");
    let items = second_wire["input"]
        .as_array()
        .expect("second backend input is an array");
    assert!(
        items
            .iter()
            .all(|item| item["type"] != "shell_call" && item["type"] != "shell_call_output"),
        "no raw shell item may reach the function-only backend: {second_wire}"
    );
    let call_pos = items
        .iter()
        .position(|item| item["type"] == "function_call" && item["call_id"] == "call_history");
    let output_pos = items.iter().position(|item| {
        item["type"] == "function_call_output"
            && item["call_id"] == "call_history"
            && item["output"].as_str().is_some_and(|o| o.contains(SENTINEL))
    });
    assert!(
        call_pos.is_some() && output_pos.is_some() && call_pos < output_pos,
        "the stored shell call/output pair must replay and lower in order: {second_wire}"
    );
}

/// #2048: a stored `tool_search_call`/`tool_search_output` pair must survive
/// replay and be lowered to the function shape on the continuation backend
/// request.
#[test]
fn stored_tool_search_history_survives_continuation() {
    const SENTINEL: &str = "DISCOVERED_TOOL_SENTINEL";

    let model = StatefulCapturingBackend::new(vec![
        (200, history_backend_response("resp_search_1", true).to_string()),
        (200, history_backend_response("resp_search_2", false).to_string()),
    ])
    .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("tool_search_stored_history");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let first = serde_json::json!({
        "model": "gpt-4.1",
        "input": [
            {"type": "message", "role": "user", "content": "Previous turn"},
            {
                "type": "tool_search_call",
                "call_id": "call_history",
                "execution": "client",
                "arguments": {"query": "lookup"},
                "id": "tsc_1"
            },
            {
                "type": "tool_search_output",
                "call_id": "call_history",
                "tools": [{"type": "custom", "name": "do_work", "description": SENTINEL}]
            }
        ],
        "tools": [{"type": "tool_search"}],
        "stream": false,
        "store": true
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&first).unwrap()),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "initial tool_search history must succeed: {raw}"
    );
    let first_response: serde_json::Value =
        serde_json::from_str(&parse_body(&raw)).expect("first response should be JSON");
    let stored_id = first_response["id"].as_str().expect("first response carries an id");

    let second = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Continue from the prior result",
        "tools": [{"type": "tool_search"}],
        "previous_response_id": stored_id,
        "stream": false,
        "store": false
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&second).unwrap()),
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "stored tool_search continuation must complete: {raw}"
    );

    let posts = inference_requests(&model);
    assert_eq!(posts.len(), 2, "exactly two inference rounds");
    let second_wire: serde_json::Value =
        serde_json::from_str(&posts[1].body).expect("second backend body should be JSON");
    let items = second_wire["input"]
        .as_array()
        .expect("second backend input is an array");
    assert!(
        items
            .iter()
            .all(|item| item["type"] != "tool_search_call" && item["type"] != "tool_search_output"),
        "no raw tool_search item may reach the function-only backend: {second_wire}"
    );
    let call_pos = items
        .iter()
        .position(|item| item["type"] == "function_call" && item["call_id"] == "call_history");
    let output_pos = items.iter().position(|item| {
        item["type"] == "function_call_output"
            && item["call_id"] == "call_history"
            && item["output"].as_str().is_some_and(|o| o.contains(SENTINEL))
    });
    assert!(
        call_pos.is_some() && output_pos.is_some() && call_pos < output_pos,
        "the stored tool_search call/output pair must replay and lower in order: {second_wire}"
    );
}

/// #2048: typed `apply_patch_call` and `computer_call` history items have no
/// lossless function shape, so a continuation carrying them fails closed with an
/// actionable 400 naming the item type, before any upstream call, instead of
/// being forwarded raw to a function-only backend (or failing later in the Chat
/// translator with a generic unsupported-item error).
#[test]
fn typed_apply_patch_and_computer_history_items_fail_closed_before_upstream() {
    let backend_response = serde_json::json!({
        "id": "resp_never_reached",
        "object": "response",
        "status": "completed",
        "output": []
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_typed_reject");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": [
            {"type": "message", "role": "user", "content": "Previous turn"},
            {
                "type": "apply_patch_call",
                "call_id": "call_patch",
                "id": "apc_1",
                "status": "completed",
                "operation": {"type": "create_file", "path": "hello.txt", "diff": "+hello"}
            },
            {
                "type": "apply_patch_call_output",
                "call_id": "call_patch",
                "status": "completed",
                "output": "Applied successfully"
            },
            {
                "type": "computer_call",
                "call_id": "call_comp",
                "id": "cc_1",
                "status": "completed",
                "action": {"type": "click", "x": 100, "y": 200},
                "pending_safety_checks": []
            },
            {
                "type": "computer_call_output",
                "call_id": "call_comp",
                "output": {"type": "computer_screenshot", "image_url": "data:image/png;base64,abc"}
            }
        ]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );

    assert_eq!(
        parse_status(&raw),
        400,
        "an unlowerable typed history item must fail closed: {raw}"
    );
    let body = parse_body(&raw);
    assert!(
        body.contains("apply_patch_call"),
        "the rejection names the first unlowerable item type: {body}"
    );
    assert!(
        body.contains("remove them from the conversation history"),
        "the rejection tells the client what to change: {body}"
    );
    assert!(
        backend_requests(&model).is_empty(),
        "the backend must never be contacted when the request fails closed"
    );
}

// -----------------------------------------------------------------------------
// Round trip: Codex apply_patch grammar lowered with a pattern, restored, validated
// -----------------------------------------------------------------------------

/// The pinned Codex apply_patch grammar, read from the same vendored file the filter
/// recognizes so the declaration is accepted and lowered with a pattern.
const APPLY_PATCH_GRAMMAR: &str =
    include_str!("../../../../../apis/src/openai/responses/openai_client_tool_compat/apply_patch.lark");

/// A `custom` tool declaring the pinned apply_patch grammar is lowered to a private
/// `function` whose `input` carries a JSON-Schema `pattern`, and the backend's
/// `function_call` (a grammar-valid patch) is restored to a `custom_tool_call` whose
/// `input` is the exact patch, with the original grammar declaration echoed back.
#[test]
fn apply_patch_grammar_round_trip_lowers_with_pattern_and_restores() {
    let patch = "*** Begin Patch\n*** Add File: hello.txt\n+hello world\n*** End Patch\n";
    let args = serde_json::json!({ "input": patch }).to_string();
    let backend_response = serde_json::json!({
        "id": "resp_ap",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_ap",
            "call_id": "call_ap",
            "name": "apply_patch",
            "arguments": args,
            "status": "completed"
        }]
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_apply_patch_grammar");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Apply the patch.",
        "tools": [{
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a unified diff to the workspace.",
            "format": {"type": "grammar", "syntax": "lark", "definition": APPLY_PATCH_GRAMMAR}
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );
    assert_eq!(parse_status(&raw), 200, "grammar round trip should return 200: {raw}");

    // Request phase: the backend saw a pattern-constrained private function.
    let model_reqs = inference_requests(&model);
    assert_eq!(
        model_reqs.len(),
        1,
        "exactly one inference round for a single tool call"
    );
    let backend_body: serde_json::Value = serde_json::from_str(&model_reqs[0].body).expect("backend body JSON");
    let tool = &backend_body["tools"][0];
    assert_eq!(tool["type"], "function", "custom grammar tool lowered to function");
    assert_eq!(tool["name"], "apply_patch");
    assert!(
        tool["parameters"]["properties"]["input"]["pattern"].is_string(),
        "the lowered input is constrained by a grammar pattern: {backend_body}"
    );
    assert!(
        backend_body["tools"]
            .as_array()
            .unwrap()
            .iter()
            .all(|t| t["type"] != "custom"),
        "no rich custom tool may reach the backend: {backend_body}"
    );

    // Response phase: restored custom_tool_call with the exact patch; echoed grammar tool.
    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("client response JSON");
    let item = &response["output"][0];
    assert_eq!(
        item["type"], "custom_tool_call",
        "function_call restored to custom: {response}"
    );
    assert_eq!(item["name"], "apply_patch");
    assert_eq!(item["input"], patch, "the exact patch bytes are restored: {response}");
    assert_eq!(
        response["tools"][0]["format"]["type"], "grammar",
        "the client sees its original grammar declaration: {response}"
    );
}

/// A backend `function_call` whose decoded `input` violates the grammar never
/// becomes a completed `custom_tool_call`: buffered restoration fails closed with
/// HTTP 502, host-side (independent of whatever the backend enforced).
#[test]
fn apply_patch_grammar_malformed_backend_output_returns_502() {
    let args = serde_json::json!({ "input": "this is not a patch" }).to_string();
    let backend_response = serde_json::json!({
        "id": "resp_bad",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "function_call",
            "id": "fc_bad",
            "call_id": "call_bad",
            "name": "apply_patch",
            "arguments": args,
            "status": "completed"
        }]
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("client_tool_compat_apply_patch_malformed");
    let config = load_client_tool_compat_config(proxy_port, model.port(), db.url());
    let proxy = start_proxy(&config);

    let request = serde_json::json!({
        "model": "gpt-4.1",
        "input": "Apply the patch.",
        "tools": [{
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a unified diff to the workspace.",
            "format": {"type": "grammar", "syntax": "lark", "definition": APPLY_PATCH_GRAMMAR}
        }]
    });
    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/responses", &serde_json::to_string(&request).unwrap()),
    );
    assert_eq!(
        parse_status(&raw),
        502,
        "a backend patch that violates the grammar fails closed with 502: {raw}"
    );
}
