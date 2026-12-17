// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Integration tests for MCP static catalog and broker behavior.

use std::collections::HashMap;

use praxis_core::config::Config;
use praxis_test_utils::{
    CapturedRequest, StatefulCapturingGuard, free_port, http_get, http_send, load_example_config, parse_body,
    parse_status, start_backend_with_shutdown, start_body_aware_backend, start_echo_backend, start_header_echo_backend,
    start_proxy, start_uri_echo_backend, wait_for_http,
};

// -----------------------------------------------------------------------------
// Current Tests
// -----------------------------------------------------------------------------

#[test]
fn mcp_broker_initialize_returns_session() {
    let backend_guard = start_backend_with_shutdown("backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body =
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#;
    let request = json_post("/mcp", body);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "initialize should return 200");
    let response_body = parse_body(&raw);
    assert!(
        response_body.contains("protocolVersion"),
        "should contain protocolVersion: {response_body}"
    );
    let parsed: serde_json::Value = serde_json::from_str(&response_body).unwrap();
    assert_eq!(
        parsed["result"]["serverInfo"]["name"], "praxis",
        "should contain Praxis server name: {response_body}"
    );
    assert!(
        raw.contains("mcp-session-id:"),
        "response should contain mcp-session-id header"
    );
    assert_ne!(
        response_body, "backend",
        "response should come from Praxis, not backend"
    );
}

#[test]
fn mcp_broker_tools_list_returns_prefixed_catalog() {
    let backend_guard = start_backend_with_shutdown("backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body = r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#;
    let request = json_post("/mcp", body);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "tools/list should return 200");
    let response_body = parse_body(&raw);
    assert!(
        response_body.contains("weather_get_weather"),
        "should contain prefixed weather tool: {response_body}"
    );
    assert!(
        response_body.contains("cal_create_event"),
        "should contain prefixed calendar tool: {response_body}"
    );
    let parsed: serde_json::Value = serde_json::from_str(&response_body).unwrap();
    let tools = parsed["result"]["tools"].as_array().unwrap();
    assert!(
        tools.iter().all(|tool| tool.get("inputSchema").is_some()),
        "every returned tool should include inputSchema: {response_body}"
    );
    assert_eq!(
        tools[1]["inputSchema"],
        serde_json::json!({"type": "object", "additionalProperties": false}),
        "tools without configured schema should get a closed object inputSchema"
    );
    assert_ne!(
        response_body, "backend",
        "response should come from Praxis, not backend"
    );
}

#[test]
fn mcp_broker_example_serves_prefixed_catalog() {
    let weather_guard = start_backend_with_shutdown("weather");
    let calendar_guard = start_backend_with_shutdown("calendar");
    let proxy_port = free_port();

    let config = load_example_config(
        "payload-processing/mcp-static-catalog.yaml",
        proxy_port,
        HashMap::from([
            ("127.0.0.1:3001", weather_guard.port()),
            ("127.0.0.1:3002", calendar_guard.port()),
        ]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/mcp", r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#),
    );

    assert_eq!(parse_status(&raw), 200, "tools/list should return 200");
    let body = parse_body(&raw);
    assert!(
        body.contains("weather_get_weather"),
        "weather tool should include prefix: {body}"
    );
    assert!(
        body.contains("weather_forecast"),
        "weather forecast should include prefix: {body}"
    );
    assert!(
        body.contains("cal_create_event"),
        "calendar create tool should include prefix: {body}"
    );
    assert!(
        body.contains("cal_list_events"),
        "calendar list tool should include prefix: {body}"
    );
    assert!(
        body.contains(r#""city""#),
        "example inputSchema should be preserved: {body}"
    );
}

#[test]
fn mcp_broker_ping_returns_result() {
    let backend_guard = start_backend_with_shutdown("backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body = r#"{"jsonrpc":"2.0","id":5,"method":"ping"}"#;
    let request = json_post("/mcp", body);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "ping should return 200");
    let response_body = parse_body(&raw);
    assert!(
        response_body.contains(r#""result":{}"#),
        "ping should return empty result: {response_body}"
    );
    assert!(
        response_body.contains(r#""id":5"#),
        "ping should preserve numeric id: {response_body}"
    );
}

#[test]
fn mcp_broker_initialized_notification_returns_202() {
    let backend_guard = start_backend_with_shutdown("backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
    let request = json_post("/mcp", body);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 202, "notifications/initialized should return 202");
    assert_eq!(
        parse_body(&raw),
        "",
        "accepted notifications should not include a JSON-RPC response body"
    );
}

#[test]
fn mcp_broker_ping_with_null_id_rejected() {
    let backend_guard = start_backend_with_shutdown("backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body = r#"{"jsonrpc":"2.0","id":null,"method":"ping"}"#;
    let request = json_post("/mcp", body);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(
        parse_status(&raw),
        200,
        "null request ids should return JSON-RPC errors"
    );
    let response_body = parse_body(&raw);
    assert!(
        response_body.contains("-32600"),
        "null request ids should return invalid request: {response_body}"
    );
    assert!(
        response_body.contains(r#""id":null"#),
        "invalid id response should use null id: {response_body}"
    );
}

#[test]
fn mcp_broker_ping_with_missing_id_rejected() {
    let backend_guard = start_backend_with_shutdown("backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body = r#"{"jsonrpc":"2.0","method":"ping"}"#;
    let request = json_post("/mcp", body);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(
        parse_status(&raw),
        200,
        "request methods without ids should return JSON-RPC errors"
    );
    let response_body = parse_body(&raw);
    assert!(
        response_body.contains("-32600"),
        "missing request ids should return invalid request: {response_body}"
    );
}

#[test]
fn mcp_broker_unsupported_method_returns_method_not_found() {
    let backend_guard = start_backend_with_shutdown("backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body = r#"{"jsonrpc":"2.0","id":7,"method":"resources/list"}"#;
    let request = json_post("/mcp", body);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(
        parse_status(&raw),
        200,
        "unsupported method should return a JSON-RPC error response"
    );
    let response_body = parse_body(&raw);
    assert!(
        response_body.contains("-32601"),
        "unsupported method should return -32601: {response_body}"
    );
}

#[test]
fn mcp_current_tools_call_returns_unsupported() {
    let backend_guard = start_backend_with_shutdown("not-reachable-backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body =
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"weather_get_weather","arguments":{}}}"#;
    let request = json_post("/mcp", body);
    let raw = http_send(proxy.addr(), &request);

    let status = parse_status(&raw);
    let response_body = parse_body(&raw);

    assert_eq!(status, 200, "current-profile tools/call must return -32601");
    assert!(
        response_body.contains("-32601"),
        "current-profile tools/call must return -32601: {response_body}"
    );
    assert!(
        !response_body.contains("not-reachable-backend"),
        "current-profile tools/call must not reach the backend"
    );
}

#[test]
fn mcp_broker_delete_returns_controlled_response() {
    let backend_guard = start_backend_with_shutdown("backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let request = format!(
        "DELETE /mcp HTTP/1.1\r\n\
         Host: localhost\r\n\
         Mcp-Session-Id: mcp-test-session\r\n\
         Connection: close\r\n\
         \r\n"
    );
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 204, "DELETE with session should return 204");
}

#[test]
fn mcp_broker_wrong_path_returns_404() {
    let backend_guard = start_backend_with_shutdown("backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
    let request = json_post("/not-mcp", body);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 404, "POST to /not-mcp should return 404");
    assert!(
        !parse_body(&raw).contains("backend"),
        "wrong-path request must not reach backend"
    );
}

#[test]
fn mcp_broker_ping_with_query_param() {
    let backend_guard = start_backend_with_shutdown("not-reachable-backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body = r#"{"jsonrpc":"2.0","id":9,"method":"ping"}"#;
    let request = json_post("/mcp?x=1", body);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(
        parse_status(&raw),
        200,
        "POST /mcp?x=1 should match configured MCP path"
    );
    let response_body = parse_body(&raw);
    assert!(
        response_body.contains(r#""result":{}"#),
        "ping should return empty result: {response_body}"
    );
    assert!(
        !response_body.contains("not-reachable-backend"),
        "query-param request must not reach backend"
    );
}

// -----------------------------------------------------------------------------
// Stateless Tests
// -----------------------------------------------------------------------------

#[test]
fn mcp_stateless_server_discover_returns_200() {
    let backend_guard = start_backend_with_shutdown("not-reachable-backend");
    let proxy_port = free_port();

    let yaml = stateless_broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = &stateless_rpc_body(1, "server/discover", None);
    let request = stateless_post("/mcp", body_str, "server/discover", None);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "server/discover should return 200");
    let body = parse_body(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["result"]["resultType"], "complete");
    assert!(parsed["result"]["supportedVersions"].is_array());
    assert!(parsed["result"]["ttlMs"].is_number());
    assert_eq!(parsed["result"]["cacheScope"], "public");
    assert_eq!(parsed["result"]["serverInfo"]["name"], "praxis");
    assert!(
        parsed["result"]["serverInfo"]["version"].is_string(),
        "serverInfo must include version"
    );
    assert!(
        !raw.contains("mcp-session-id:"),
        "stateless server/discover must not return session header"
    );
    assert!(
        !body.contains("not-reachable-backend"),
        "server/discover must not contact backend"
    );
}

#[test]
fn mcp_stateless_discovery_outage_returns_502() {
    // The only server discovers its tools and nothing listens on its port.
    let proxy_port = free_port();
    let dead_port = free_port();
    let metrics_address = format!("127.0.0.1:{}", free_port());
    let yaml = format!(
        r#"
admin:
  metrics_address: "{metrics_address}"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
clusters:
  - name: mcp-metrics-outage
    endpoints: ["127.0.0.1:{dead_port}"]
filter_chains:
  - name: main
    filters:
      - filter: mcp
        path: /mcp
        protocol_profile: stateless
        discovery:
          timeout_ms: 2000
        servers:
          - name: mcp-metrics-outage
            cluster: mcp-metrics-outage
            path: /mcp
            tool_prefix: "weather_"
            discover: true
      - filter: load_balancer
        clusters:
          - name: mcp-metrics-outage
insecure_options:
  allow_private_endpoints: true
"#
    );
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    wait_for_http(&metrics_address);

    let raw = http_send(
        proxy.addr(),
        &stateless_post("/mcp", &stateless_rpc_body(9, "tools/list", None), "tools/list", None),
    );
    let metrics = scrape_metrics(&metrics_address);
    assert_eq!(
        metric_sample(
            &metrics,
            "praxis_ai_mcp_broker_discovery_failures_total",
            &[r#"server="mcp-metrics-outage""#, r#"reason="rejected""#],
        ),
        Some("1"),
        "one rejected discovery call must be counted for this server:\n{metrics}"
    );

    assert_eq!(parse_status(&raw), 502, "every upstream failed: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 9,
            "error": {
                "code": -32603,
                "message": "tool discovery failed",
                // The chain answers the refused dial with 502, a rejection.
                "data": {"servers": [{"server": "mcp-metrics-outage", "reason": "rejected"}]},
            },
        }),
        "an outage must not read as an empty catalog"
    );
}

#[test]
fn mcp_stateless_tools_list_merges_paginated_discovery() {
    use praxis_test_utils::start_body_aware_backend;
    use serde_json::{Value, json};

    let start_paged_backend = |first_tool: &'static str, second_tool: &'static str, next_cursor: &'static str| {
        start_body_aware_backend(move |body| {
            let request: Value = serde_json::from_str(body).unwrap();
            assert_eq!(request["method"], "tools/list");

            let cursor = request["params"].get("cursor");
            let tool = if let Some(cursor) = cursor {
                assert_eq!(cursor, next_cursor);
                second_tool
            } else {
                first_tool
            };
            // MCP 2026-07-28 requires cache hints on every complete listing page:
            // https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching
            let mut result = json!({
                "resultType": "complete",
                "tools": [{"name": tool, "inputSchema": {"type": "object"}}],
                "ttlMs": 300_000,
                "cacheScope": "public",
            });
            if cursor.is_none() {
                result["nextCursor"] = json!(next_cursor);
            }
            (
                200,
                json!({"jsonrpc": "2.0", "id": request["id"], "result": result}).to_string(),
            )
        })
    };

    let weather = start_paged_backend("alerts", "forecast", "weather-page-2");
    let calendar = start_paged_backend("create_event", "list_events", "calendar-page-2");
    let yaml = format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
clusters:
  - name: weather-mcp
    endpoints: ["127.0.0.1:{weather_port}"]
  - name: calendar-mcp
    endpoints: ["127.0.0.1:{calendar_port}"]
filter_chains:
  - name: main
    filters:
      - filter: mcp
        path: /mcp
        protocol_profile: stateless
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            discover: true
          - name: calendar
            cluster: calendar-mcp
            path: /mcp
            tool_prefix: "cal_"
            discover: true
      - filter: load_balancer
        clusters:
          - name: weather-mcp
          - name: calendar-mcp
insecure_options:
  allow_private_endpoints: true
"#,
        proxy_port = free_port(),
        weather_port = weather.port(),
        calendar_port = calendar.port(),
    );
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let raw = http_send(
        proxy.addr(),
        &stateless_post("/mcp", &stateless_rpc_body(1, "tools/list", None), "tools/list", None),
    );

    assert_eq!(parse_status(&raw), 200, "tools/list: {raw}");
    let body: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    let result = &body["result"];
    assert!(result.get("nextCursor").is_none(), "client listing: {body}");
    let mut names: Vec<_> = result["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("missing tools: {body}"))
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "cal_create_event",
            "cal_list_events",
            "weather_alerts",
            "weather_forecast"
        ]
    );

    for (backend, next_cursor) in [(&weather, "weather-page-2"), (&calendar, "calendar-page-2")] {
        let requests: Vec<Value> = backend
            .requests()
            .into_iter()
            .filter(|request| request.method == "POST")
            .map(|request| serde_json::from_str(&request.body).unwrap())
            .collect();
        assert_eq!(requests.len(), 2, "expected two requests for {next_cursor}");
        assert_eq!(requests[0]["method"], "tools/list");
        assert_eq!(requests[1]["method"], "tools/list");
        assert!(requests[0]["params"].get("cursor").is_none());
        assert_eq!(requests[1]["params"]["cursor"], next_cursor);
    }
}

#[test]
fn mcp_stateless_tools_list_returns_catalog_with_cache_metadata() {
    let backend_guard = start_backend_with_shutdown("not-reachable-backend");
    let proxy_port = free_port();

    let yaml = stateless_broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = &stateless_rpc_body(2, "tools/list", None);
    let request = stateless_post("/mcp", body_str, "tools/list", None);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "stateless tools/list should return 200");
    let body = parse_body(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["result"]["resultType"], "complete");
    assert!(parsed["result"]["ttlMs"].is_number());
    assert_eq!(parsed["result"]["cacheScope"], "public");
    assert!(parsed["result"]["tools"].is_array());
    assert!(body.contains("weather_get_weather"), "should include prefixed tools");
    assert!(
        !raw.contains("mcp-session-id:"),
        "stateless response must not include session header"
    );
    assert!(
        !body.contains("not-reachable-backend"),
        "tools/list must not contact backend"
    );
}

#[test]
fn mcp_stateless_tools_call_routes_to_weather_backend() {
    let weather_guard = start_echo_backend();
    let calendar_guard = start_backend_with_shutdown("calendar-backend");
    let proxy_port = free_port();

    let yaml = stateless_two_backend_yaml(proxy_port, weather_guard.port(), calendar_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = &stateless_rpc_body(
        3,
        "tools/call",
        Some(r#""name":"weather_get_weather","arguments":{"city":"NYC"}"#),
    );
    let request = stateless_post("/mcp", body_str, "tools/call", Some("weather_get_weather"));
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "routed tools/call should return 200");
    let body = parse_body(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        parsed["params"]["name"], "get_weather",
        "backend should receive stripped params.name"
    );
    assert!(
        !body.contains("calendar-backend"),
        "weather tool must not reach calendar backend"
    );
}

#[test]
fn mcp_stateless_tools_call_routes_to_calendar_backend() {
    let weather_guard = start_backend_with_shutdown("weather-backend");
    let calendar_guard = start_echo_backend();
    let proxy_port = free_port();

    let yaml = stateless_two_backend_yaml(proxy_port, weather_guard.port(), calendar_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = &stateless_rpc_body(4, "tools/call", Some(r#""name":"cal_create_event","arguments":{}"#));
    let request = stateless_post("/mcp", body_str, "tools/call", Some("cal_create_event"));
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "routed tools/call should return 200");
    let body = parse_body(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        parsed["params"]["name"], "create_event",
        "backend should receive stripped params.name"
    );
    assert!(
        !body.contains("weather-backend"),
        "calendar tool must not reach weather backend"
    );
}

#[test]
fn mcp_stateless_tools_call_backend_receives_rewritten_path() {
    let backend_guard = start_uri_echo_backend();
    let proxy_port = free_port();

    let yaml = stateless_custom_path_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = &stateless_rpc_body(5, "tools/call", Some(r#""name":"weather_get_weather","arguments":{}"#));
    let request = stateless_post("/mcp", body_str, "tools/call", Some("weather_get_weather"));
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "routed tools/call should return 200");
    let body = parse_body(&raw);
    assert_eq!(
        body, "/backend/v1/mcp",
        "backend should receive configured backend path"
    );
}

#[test]
fn mcp_stateless_tools_call_backend_sees_rewritten_mcp_name() {
    let backend_guard = start_header_echo_backend();
    let proxy_port = free_port();

    let yaml = stateless_broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = &stateless_rpc_body(6, "tools/call", Some(r#""name":"weather_get_weather","arguments":{}"#));
    let request = stateless_post("/mcp", body_str, "tools/call", Some("weather_get_weather"));
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "routed tools/call should return 200");
    let body = parse_body(&raw);
    assert!(
        body.contains("mcp-name: get_weather"),
        "backend should see rewritten mcp-name header: {body}"
    );
}

#[test]
fn mcp_stateless_tools_call_unknown_tool_returns_400() {
    let backend_guard = start_backend_with_shutdown("not-reachable-backend");
    let proxy_port = free_port();

    let yaml = stateless_broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = &stateless_rpc_body(7, "tools/call", Some(r#""name":"nonexistent_tool","arguments":{}"#));
    let request = stateless_post("/mcp", body_str, "tools/call", Some("nonexistent_tool"));
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 400, "unknown tool should return 400");
    let body = parse_body(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["error"]["code"], -32602, "should return -32602 InvalidParams");
    assert!(
        !body.contains("not-reachable-backend"),
        "unknown tool must not reach backend"
    );
}

#[test]
fn mcp_stateless_tools_call_malformed_params_returns_400() {
    let backend_guard = start_backend_with_shutdown("not-reachable-backend");
    let proxy_port = free_port();

    let yaml = stateless_broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = r#"{"jsonrpc":"2.0","id":8,"method":"tools/call"}"#;
    let request = stateless_post("/mcp", body_str, "tools/call", Some("weather_get_weather"));
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 400, "missing params should return 400");
    let body = parse_body(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["error"]["code"], -32602, "should return -32602 InvalidParams");
    assert!(
        !body.contains("not-reachable-backend"),
        "malformed params must not reach backend"
    );
}

#[test]
fn mcp_stateless_tools_call_backend_sees_repaired_content_length() {
    let body_str = &stateless_rpc_body(
        9,
        "tools/call",
        Some(r#""name":"weather_get_weather","arguments":{"city":"NYC"}"#),
    );
    let request = stateless_post("/mcp", body_str, "tools/call", Some("weather_get_weather"));

    let echo_guard = start_echo_backend();
    let echo_proxy_port = free_port();
    let echo_config = Config::from_yaml(&stateless_single_backend_yaml(echo_proxy_port, echo_guard.port())).unwrap();
    let echo_proxy = start_proxy(&echo_config);

    let echo_raw = http_send(echo_proxy.addr(), &request);
    assert_eq!(parse_status(&echo_raw), 200, "echo route should return 200");
    let mutated_body = parse_body(&echo_raw);
    assert!(
        mutated_body.contains("\"get_weather\""),
        "mutated body should contain stripped tool name: {mutated_body}"
    );
    assert!(
        !mutated_body.contains("weather_get_weather"),
        "mutated body must not contain prefixed tool name: {mutated_body}"
    );
    let expected_len = mutated_body.len();

    let header_guard = start_header_echo_backend();
    let header_proxy_port = free_port();
    let header_config =
        Config::from_yaml(&stateless_single_backend_yaml(header_proxy_port, header_guard.port())).unwrap();
    let header_proxy = start_proxy(&header_config);

    let header_raw = http_send(header_proxy.addr(), &request);
    assert_eq!(parse_status(&header_raw), 200, "header route should return 200");
    let headers_body = parse_body(&header_raw);

    let cl_values: Vec<&str> = headers_body
        .lines()
        .filter(|line| line.to_lowercase().starts_with("content-length:"))
        .collect();
    assert_eq!(
        cl_values.len(),
        1,
        "backend should receive exactly one content-length header: {headers_body}"
    );
    let cl: usize = cl_values[0]
        .split_once(':')
        .map(|(_, v)| v.trim())
        .unwrap()
        .parse()
        .expect("content-length should be numeric");
    assert_eq!(
        cl, expected_len,
        "content-length ({cl}) must equal mutated body length ({expected_len})"
    );
}

#[test]
fn mcp_stateless_missing_mcp_method_rejects_with_400_32020() {
    let backend_guard = start_backend_with_shutdown("not-reachable-backend");
    let proxy_port = free_port();

    let yaml = stateless_broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = stateless_rpc_body(4, "tools/list", None);
    let request = format!(
        "POST /mcp HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         MCP-Protocol-Version: 2026-07-28\r\n\
         Connection: close\r\n\
         \r\n\
         {body_str}",
        body_str.len(),
    );
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 400, "missing Mcp-Method should return 400");
    let body = parse_body(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["error"]["code"], -32020, "should return -32020 header mismatch");
}

#[test]
fn mcp_stateless_notifications_initialized_rejects_with_404_32601() {
    let backend_guard = start_backend_with_shutdown("not-reachable-backend");
    let proxy_port = free_port();

    let yaml = stateless_broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = stateless_notification_body("notifications/initialized");
    let request = stateless_post("/mcp", &body_str, "notifications/initialized", None);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(
        parse_status(&raw),
        404,
        "stateless notifications/initialized should be removed with the initialize handshake"
    );
    let body = parse_body(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["error"]["code"], -32601, "should return method not found");
    assert!(
        !body.contains("not-reachable-backend"),
        "stateless notifications/initialized must not hit backend"
    );
}

#[test]
fn mcp_stateless_ping_returns_method_not_found() {
    let backend_guard = start_backend_with_shutdown("not-reachable-backend");
    let proxy_port = free_port();

    let yaml = stateless_broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = stateless_rpc_body(10, "ping", None);
    let request = stateless_post("/mcp", &body_str, "ping", None);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 404, "stateless ping should return 404");
    let body = parse_body(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["error"]["code"], -32601, "should return method not found");
    assert!(
        !body.contains("not-reachable-backend"),
        "stateless ping must not hit backend"
    );
}

#[test]
fn mcp_stateless_unsupported_version_rejects_with_400_32022() {
    let backend_guard = start_backend_with_shutdown("not-reachable-backend");
    let proxy_port = free_port();

    let yaml = stateless_broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = stateless_rpc_body_with_version(5, "tools/list", "9999-12-31");
    let request = format!(
        "POST /mcp HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         MCP-Protocol-Version: 9999-12-31\r\n\
         Mcp-Method: tools/list\r\n\
         Connection: close\r\n\
         \r\n\
         {body_str}",
        body_str.len(),
    );
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 400, "unsupported version should return 400");
    let body = parse_body(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        parsed["error"]["code"], -32022,
        "should return -32022 unsupported version"
    );
    assert!(
        parsed["error"]["data"]["supported"].is_array(),
        "should include supported list"
    );
    assert!(
        parsed["error"]["data"]["requested"].is_string(),
        "should include requested version"
    );
}

#[test]
fn mcp_stateless_malformed_client_info_rejected() {
    let backend_guard = start_backend_with_shutdown("not-reachable-backend");
    let proxy_port = free_port();

    let yaml = stateless_broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body_str = r#"{"jsonrpc":"2.0","id":6,"method":"tools/list","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientInfo":"not-an-object","io.modelcontextprotocol/clientCapabilities":{}}}}"#;
    let request = stateless_post("/mcp", body_str, "tools/list", None);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 400, "malformed clientInfo should return 400");
    let body = parse_body(&raw);
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["error"]["code"], -32020, "should return -32020 header mismatch");
}

#[test]
fn mcp_current_initialize_still_returns_session_header() {
    let backend_guard = start_backend_with_shutdown("backend");
    let proxy_port = free_port();

    let yaml = broker_yaml(proxy_port, backend_guard.port());
    let config = Config::from_yaml(&yaml).unwrap();
    let proxy = start_proxy(&config);

    let body =
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#;
    let request = json_post("/mcp", body);
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "current initialize should return 200");
    assert!(
        raw.contains("mcp-session-id:"),
        "current profile initialize must still return session header"
    );
}

// -----------------------------------------------------------------------------
// Stateless Metrics
// -----------------------------------------------------------------------------

#[test]
fn mcp_stateless_list_and_call_report_metrics() {
    let weather = start_discovering_tool_backend("get_weather");
    let calendar = start_discovering_tool_backend("list_events");
    let weather_endpoint = format!("127.0.0.1:{}", weather.port());
    let metrics_address = format!("127.0.0.1:{}", free_port());
    let yaml = format!(
        r#"
admin:
  metrics_address: "{metrics_address}"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
clusters:
  - name: mcp-metrics-weather
    endpoints: ["{weather_endpoint}"]
  - name: mcp-metrics-calendar
    endpoints: ["127.0.0.1:{calendar_port}"]
filter_chains:
  - name: main
    filters:
      - filter: mcp
        path: /mcp
        protocol_profile: stateless
        servers:
          - name: mcp-metrics-weather
            cluster: mcp-metrics-weather
            path: /mcp
            tool_prefix: "weather_"
            discover: true
          - name: mcp-metrics-calendar
            cluster: mcp-metrics-calendar
            path: /mcp
            tool_prefix: "cal_"
            discover: true
      - filter: load_balancer
        clusters:
          - name: mcp-metrics-weather
          - name: mcp-metrics-calendar
insecure_options:
  allow_private_endpoints: true
"#,
        proxy_port = free_port(),
        calendar_port = calendar.port(),
    );
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    wait_for_http(&metrics_address);

    let list_body = stateless_rpc_body(1, "tools/list", None);
    let list = http_send(proxy.addr(), &stateless_post("/mcp", &list_body, "tools/list", None));
    assert_eq!(parse_status(&list), 200, "tools/list: {list}");
    let catalog: serde_json::Value = serde_json::from_str(&parse_body(&list)).unwrap();
    let tools = catalog["result"]["tools"].as_array().unwrap();
    for name in ["weather_get_weather", "cal_list_events"] {
        assert!(tools.iter().any(|tool| tool["name"] == name), "tools/list: {catalog}");
    }
    let after_list = scrape_metrics(&metrics_address);

    let call_body = stateless_rpc_body(2, "tools/call", Some(r#""name":"weather_get_weather","arguments":{}"#));
    let call = http_send(
        proxy.addr(),
        &stateless_post("/mcp", &call_body, "tools/call", Some("weather_get_weather")),
    );
    assert_eq!(parse_status(&call), 200, "tools/call: {call}");
    let result: serde_json::Value = serde_json::from_str(&parse_body(&call)).unwrap();
    assert_eq!(result["result"]["content"][0]["text"], "get_weather");
    let after_call = scrape_metrics(&metrics_address);

    let labels = [
        r#"cluster="mcp-metrics-weather""#,
        &format!(r#"endpoint="{weather_endpoint}""#),
        r#"status_class="2xx""#,
    ];
    assert_eq!(
        metric_sample(&after_list, "praxis_upstream_requests_total", &labels).unwrap_or("0"),
        "0",
        "discovery must leave the forwarded request counter at zero:\n{after_list}"
    );
    assert_eq!(
        metric_sample(&after_call, "praxis_upstream_requests_total", &labels),
        Some("1"),
        "one forwarded call must be counted for the weather endpoint:\n{after_call}"
    );
}

/// Serve stateless discovery and tool results for a single tool.
fn start_discovering_tool_backend(tool: &'static str) -> StatefulCapturingGuard {
    use serde_json::{Value, json};

    start_body_aware_backend(move |body| {
        let request: Value = serde_json::from_str(body).unwrap();
        let result = match request["method"].as_str() {
            Some("tools/list") => json!({
                "resultType": "complete",
                "tools": [{"name": tool, "inputSchema": {"type": "object"}}],
                "ttlMs": 300_000,
                "cacheScope": "public",
            }),
            Some("tools/call") => {
                assert_eq!(
                    request["params"]["name"], tool,
                    "the backend must receive its original tool name"
                );
                json!({"resultType": "complete", "content": [{"type": "text", "text": tool}]})
            },
            _ => panic!("unexpected MCP request: {request}"),
        };
        (
            200,
            json!({"jsonrpc": "2.0", "id": request["id"], "result": result}).to_string(),
        )
    })
}

// -----------------------------------------------------------------------------
// Stateless Trace Headers
// -----------------------------------------------------------------------------

const CLIENT_TRACE_ID: &str = "4bf92f3577b34da6a3ce929d0e0e4736";
const CLIENT_PARENT_ID: &str = "00f067aa0ba902b7";

#[test]
fn mcp_stateless_trace_headers_reach_discovery_and_tool_call() {
    let traced_headers = format!("Host: localhost\r\nTraceparent: 00-{CLIENT_TRACE_ID}-{CLIENT_PARENT_ID}-01\r\n");
    for (headers, trace_id) in [
        (traced_headers.as_str(), Some(CLIENT_TRACE_ID)),
        ("Host: localhost\r\n", None),
    ] {
        let backend = start_discovering_tool_backend("get_weather");
        let proxy = start_proxy(&traced_stateless_broker_config(backend.port()));
        let list = stateless_rpc_body(1, "tools/list", None);
        let list_request = stateless_post_with_headers("/mcp", &list, "tools/list", None, headers);
        let raw = http_send(proxy.addr(), &list_request);
        assert_eq!(parse_status(&raw), 200, "tools/list: {raw}");
        let catalog: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        assert_eq!(
            catalog["result"]["tools"][0]["name"], "weather_get_weather",
            "tools/list: {catalog}"
        );

        let call = stateless_rpc_body(2, "tools/call", Some(r#""name":"weather_get_weather","arguments":{}"#));
        let call_request =
            stateless_post_with_headers("/mcp", &call, "tools/call", Some("weather_get_weather"), headers);
        let raw = http_send(proxy.addr(), &call_request);
        assert_eq!(parse_status(&raw), 200, "tools/call: {raw}");
        let result: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        assert_eq!(
            result["result"]["content"][0]["text"], "get_weather",
            "tools/call: {result}"
        );

        let requests = backend.requests();
        let [discovery, call] = requests.as_slice() else {
            panic!(
                "expected one discovery and one forwarded call, captured {} requests",
                requests.len()
            );
        };
        assert_trace_headers(call, "tools/call", trace_id);
        assert_trace_headers(discovery, "tools/list", trace_id);
    }
}

#[test]
fn mcp_stateless_trace_headers_reach_failed_discovery() {
    let backend = start_body_aware_backend(|_| (500, r#"{"error":"discovery failed"}"#.to_owned()));
    let proxy = start_proxy(&traced_stateless_broker_config(backend.port()));
    let headers = format!("Host: localhost\r\nTraceparent: 00-{CLIENT_TRACE_ID}-{CLIENT_PARENT_ID}-01\r\n");
    let list = stateless_rpc_body(1, "tools/list", None);
    let request = stateless_post_with_headers("/mcp", &list, "tools/list", None, &headers);
    let raw = http_send(proxy.addr(), &request);
    assert_eq!(parse_status(&raw), 502, "failed discovery: {raw}");
    let error: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(error["error"]["code"], -32603, "failed discovery: {error}");

    let requests = backend.requests();
    let [discovery] = requests.as_slice() else {
        panic!("expected one failed discovery, captured {} requests", requests.len());
    };
    assert_trace_headers(discovery, "tools/list", Some(CLIENT_TRACE_ID));
}

fn assert_trace_headers(request: &CapturedRequest, method: &str, client_trace_id: Option<&str>) {
    let body: serde_json::Value = serde_json::from_str(&request.body).unwrap();
    assert_eq!(body["method"], method, "unexpected upstream request: {body}");
    let traceparents: Vec<_> = captured_header_values(&request.headers, "traceparent").collect();
    let [traceparent] = traceparents.as_slice() else {
        panic!("{method} must carry one traceparent, got {traceparents:?}");
    };
    let fields = traceparent.split('-').collect::<Vec<_>>();
    let ["00", trace_id, parent_id, flags] = fields.as_slice() else {
        panic!("invalid traceparent on {method}: {traceparent}");
    };
    for (id, len) in [(trace_id, 32), (parent_id, 16)] {
        assert_eq!(id.len(), len, "invalid traceparent on {method}: {traceparent}");
        assert!(
            id.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) && id.bytes().any(|b| b != b'0'),
            "invalid traceparent on {method}: {traceparent}"
        );
    }
    assert!(
        flags.len() == 2 && flags.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "invalid trace flags on {method}: {traceparent}"
    );
    if let Some(client_trace_id) = client_trace_id {
        assert_eq!(*trace_id, client_trace_id, "{method} must continue the client's trace");
        assert_ne!(*parent_id, CLIENT_PARENT_ID, "{method} must have a new parent ID");
    }
    let request_ids: Vec<_> = captured_header_values(&request.headers, "x-request-id").collect();
    assert!(
        matches!(request_ids.as_slice(), [id] if !id.is_empty()),
        "{method} must carry one request ID"
    );
}

fn captured_header_values<'a>(headers: &'a str, name: &str) -> impl Iterator<Item = &'a str> {
    headers.lines().filter_map(move |line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

fn traced_stateless_broker_config(backend_port: u16) -> Config {
    let proxy_port = free_port();
    Config::from_yaml(&format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
clusters:
  - name: weather-mcp
    endpoints: ["127.0.0.1:{backend_port}"]
filter_chains:
  - name: main
    filters:
      - filter: trace_context
      - filter: mcp
        path: /mcp
        protocol_profile: stateless
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            discover: true
      - filter: load_balancer
        clusters:
          - name: weather-mcp
insecure_options:
  allow_private_endpoints: true
"#,
    ))
    .unwrap()
}

#[cfg(feature = "policy-engine")]
mod stateless_policy {
    //! Stateless broker tests with policy checks before upstream routing.

    use std::{
        fmt::Write as _,
        fs,
        io::{BufRead as _, BufReader, Read as _, Write as _},
        net::TcpStream,
        path::Path,
        sync::mpsc,
        thread::sleep,
        time::{Duration, Instant},
    };

    use openssl::sha::sha256;
    use praxis_test_utils::{
        StatefulCapturingGuard, net::backend::spawn_tcp_server_with_shutdown, parse_header, start_body_aware_backend,
    };
    use serde_json::{Value, json};

    use super::{
        Config, captured_header_values, free_port, http_send, parse_body, parse_status, start_proxy,
        stateless_post_with_headers, stateless_rpc_body,
    };

    /// Prefix of the two local fixture credentials.
    const KEY_PREFIX: &str = "mcp-test-";

    #[test]
    fn stateless_discovery_with_outbound_filters_does_not_share_the_catalog() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use praxis_filter::{FilterAction, FilterError, HttpFilter, HttpFilterContext};
        use praxis_test_utils::{registry_with, start_proxy_with_registry};

        // The subrequest carries no caller credentials. Its outbound chain
        // can still select credentials or a catalog using downstream context.
        struct DiscoveryCaller;
        #[async_trait::async_trait]
        impl HttpFilter for DiscoveryCaller {
            fn name(&self) -> &'static str {
                "discovery_caller"
            }

            async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
                let port = ctx.client_socket_addr.expect("downstream socket address").port();
                ctx.request_headers_to_set
                    .push((http::HeaderName::from_static("x-discovery-caller"), port.into()));
                Ok(FilterAction::Continue)
            }
        }

        let requests = AtomicUsize::new(0);
        let weather = start_body_aware_backend(move |body| {
            let request: Value = serde_json::from_str(body).unwrap();
            assert_eq!(request["method"], "tools/list");
            let tool = match requests.fetch_add(1, Ordering::Relaxed) {
                0 => "alice_only",
                1 => "bob_only",
                _ => panic!("unexpected discovery request"),
            };
            (
                200,
                json!({
                    "jsonrpc": "2.0",
                    "id": request["id"],
                    "result": {
                        "resultType": "complete",
                        "tools": [{"name": tool, "inputSchema": {"type": "object"}}],
                        "ttlMs": 300_000,
                        "cacheScope": "public"
                    }
                })
                .to_string(),
            )
        });
        let dir = tempfile::tempdir().unwrap();
        write_policy(dir.path(), "");
        let config = stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port())],
            r#"      - filter: mcp
        require_policy: true
        path: /mcp
        protocol_profile: stateless
        discovery:
          outbound_filters:
            - filter: discovery_caller
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            discover: true"#,
        );
        let registry = registry_with("discovery_caller", || Box::new(DiscoveryCaller));
        let proxy = start_proxy_with_registry(&config, &registry);

        let alice = TcpStream::connect(proxy.addr()).unwrap();
        let bob = TcpStream::connect(proxy.addr()).unwrap();
        for (index, (mut stream, caller, expected)) in [(alice, "alice", "alice_only"), (bob, "bob", "bob_only")]
            .into_iter()
            .enumerate()
        {
            let port = stream.local_addr().unwrap().port().to_string();
            stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let body = stateless_rpc_body(1, "tools/list", None);
            let post = policy_post("localhost", caller, &body, "tools/list", None);
            stream.write_all(post.as_bytes()).unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            assert_eq!(parse_status(&response), 200, "{caller}: {response}");
            let listed: Value = serde_json::from_str(&parse_body(&response)).unwrap();
            assert_eq!(listed["result"]["tools"][0]["name"], expected, "{caller}: {listed}");

            let captured = weather.requests();
            assert_eq!(captured.len(), index + 1, "{caller} needs a separate discovery");
            let headers = &captured[index].headers;
            assert!(captured_header_values(headers, "x-discovery-caller").eq([port.as_str()]));
            assert_eq!(captured_header_values(headers, "authorization").next(), None);
        }
    }

    #[test]
    fn access_log_records_allowed_and_denied_tool_calls() {
        const TOOL: &str = "weather_get_weather";

        let weather = super::start_discovering_tool_backend("get_weather");
        let dir = tempfile::tempdir().unwrap();
        let log_path = dir.path().join("access.ndjson");
        write_policy(
            dir.path(),
            r#"routes:
  - tool: weather_get_weather
    authorization:
      pre_invocation:
        - "require(subject.id == 'alice')"
    assertions:
      request:
        headers:
          - name: x-audit-caller
            from: subject.id
"#,
        );
        let mut config = stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port())],
            r#"      - filter: mcp
        name: mcp-broker
        require_policy: true
        path: /mcp
        protocol_profile: stateless
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            tools:
              - name: get_weather
                description: Get current weather"#,
        );
        let filters: Vec<_> = serde_yaml::from_str(&format!(
            r#"
- filter: trace_context
- filter: access_log
  fields:
    - request_id
    - trace_id
    - status
    - cluster
    - upstream
    - metadata.mcp.method
    - metadata.mcp.name
    - response_header.x-policy-violation
    - request_header.x-audit-caller
  response_headers: [x-policy-violation]
  request_headers: [x-audit-caller]
  sink:
    type: file
    path: "{}"
"#,
            log_path.display(),
        ))
        .unwrap();
        config.filter_chains[0].filters.splice(..0, filters);
        let proxy = start_proxy(&config);

        let body = stateless_rpc_body(1, "tools/call", Some(r#""name":"weather_get_weather","arguments":{}"#));
        for (index, (caller, status)) in [(Some("alice"), 200), (Some("bob"), 200), (None, 401)]
            .into_iter()
            .enumerate()
        {
            let request = match caller {
                Some(caller) => policy_post("localhost", caller, &body, "tools/call", Some(TOOL)),
                None => stateless_post_with_headers("/mcp", &body, "tools/call", Some(TOOL), "Host: localhost\r\n"),
            };
            let response = http_send(proxy.addr(), &request);
            assert_eq!(parse_status(&response), status, "{caller:?}: {response}");

            let record = read_access_record(&log_path, index + 1);
            assert_eq!(record["status"], status.to_string(), "{caller:?}: {record}");
            // Required authentication rejects before the broker reads the body.
            let (method, name) = if caller.is_some() {
                ("tools/call", TOOL)
            } else {
                ("-", "-")
            };
            assert_eq!(record["metadata.mcp.method"], method, "{caller:?}: {record}");
            assert_eq!(record["metadata.mcp.name"], name, "{caller:?}: {record}");
            let request_id = record["request_id"].as_str().expect("logged request ID");
            assert!(!request_id.is_empty() && request_id != "-", "{caller:?}: {record}");

            let requests = weather.requests();
            assert_eq!(requests.len(), 1, "only Alice's call should reach weather");
            if caller == Some("alice") {
                let result: Value = serde_json::from_str(&parse_body(&response)).unwrap();
                assert_eq!(result["result"]["content"][0]["text"], "get_weather");
                let upstream_headers = &requests[0].headers;
                assert_eq!(
                    captured_header_values(upstream_headers, "x-request-id").next(),
                    Some(request_id)
                );
                assert_eq!(record["cluster"], "weather-mcp");
                assert_eq!(record["upstream"], format!("127.0.0.1:{}", weather.port()));
                // PPE writes the verified subject after authorization. A denied call's
                // record can contain the original, client-controlled header value.
                assert_eq!(record["request_header.x-audit-caller"], "alice");
                assert_eq!(
                    captured_header_values(upstream_headers, "x-audit-caller").next(),
                    Some("alice")
                );
            } else {
                // Denial after resolution can have a cluster, but never a connected upstream.
                assert_eq!(record["upstream"], "-", "{caller:?}: {record}");
                if caller.is_none() {
                    assert_eq!(record["cluster"], "-", "{caller:?}: {record}");
                }
                if caller == Some("bob") {
                    let denied: Value = serde_json::from_str(&parse_body(&response)).unwrap();
                    assert_eq!(denied["error"]["code"], -32001, "{denied}");
                }
                assert!(
                    parse_header(&response, "x-policy-violation").is_some(),
                    "{caller:?}: {response}"
                );
            }
        }
    }

    fn read_access_record(path: &Path, expected_count: usize) -> Value {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let log = fs::read_to_string(path).unwrap();
            if log.ends_with('\n') && log.lines().count() >= expected_count {
                assert_eq!(log.lines().count(), expected_count, "access log:\n{log}");
                return serde_json::from_str(log.lines().next_back().unwrap()).expect("valid NDJSON access record");
            }
            assert!(
                Instant::now() < deadline,
                "expected {expected_count} access records:\n{log}"
            );
            sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn elicitation_retry_checks_policy_and_reaches_the_same_server() {
        const TOOL: &str = "weather_get_weather";

        // MCP 2026-07-28, Multi Round-Trip Requests, Basic Workflow:
        // https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr#basic-workflow
        let input_required = json!({
            "resultType": "input_required",
            "inputRequests": {
                "city": {
                    "method": "elicitation/create",
                    "params": {
                        "mode": "form",
                        "message": "Which city?",
                        "requestedSchema": {
                            "type": "object",
                            "properties": {"name": {"type": "string"}},
                            "required": ["name"]
                        }
                    }
                }
            },
            "requestState": "weather-round-1"
        });
        let complete = json!({
            "resultType": "complete",
            "content": [{"type": "text", "text": "Dublin: cloudy"}]
        });
        let weather = start_elicitation_backend(input_required.clone(), complete.clone());
        let calendar = start_body_aware_backend(|_| (500, r#"{"error":"unexpected calendar call"}"#.to_owned()));

        let dir = tempfile::tempdir().unwrap();
        write_policy(
            dir.path(),
            r#"routes:
  - tool: weather_get_weather
    authorization:
      pre_invocation:
        - "require(subject.id == 'alice')"
"#,
        );
        let config = stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port()), ("calendar-mcp", calendar.port())],
            r#"      - filter: mcp
        name: mcp-broker
        require_policy: true
        path: /mcp
        protocol_profile: stateless
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            tools:
              - name: get_weather
                description: Get current weather
          - name: calendar
            cluster: calendar-mcp
            path: /mcp
            tool_prefix: "cal_"
            tools:
              - name: create_event
                description: Create a calendar event"#,
        );
        let proxy = start_proxy(&config);
        let call = |caller, body: &Value| {
            let request = policy_post("localhost", caller, &body.to_string(), "tools/call", Some(TOOL));
            http_send(proxy.addr(), &request)
        };
        let mut request: Value = serde_json::from_str(&stateless_rpc_body(1, "tools/call", None)).unwrap();
        request["params"]["name"] = json!(TOOL);
        request["params"]["arguments"] = json!({});
        request["params"]["_meta"]["io.modelcontextprotocol/clientCapabilities"] = json!({"elicitation": {"form": {}}});

        let first = call("alice", &request);
        assert_eq!(parse_status(&first), 200, "initial call: {first}");
        assert_eq!(parse_header(&first, "Mcp-Session-Id"), None);
        let mut first: Value = serde_json::from_str(&parse_body(&first)).unwrap();
        assert_eq!(first["id"], request["id"]);
        assert_eq!(first["result"], input_required);
        assert_eq!(tool_calls(&weather).len(), 1, "only the initial call reached weather");

        request["params"]["inputResponses"] = json!({"city": {"action": "accept", "content": {"name": "Dublin"}}});
        request["params"]["requestState"] = first["result"]["requestState"].take();
        request["id"] = json!(2);
        let weather_requests = weather.requests().len();
        let calendar_requests = calendar.requests().len();
        let denied = call("bob", &request);
        assert_eq!(parse_status(&denied), 200, "policy denial: {denied}");
        let denied: Value = serde_json::from_str(&parse_body(&denied)).unwrap();
        assert_eq!(
            denied["error"]["code"], -32001,
            "policy should deny Bob's retry: {denied}"
        );
        assert_eq!(denied["id"], request["id"]);
        assert_eq!(
            weather.requests().len(),
            weather_requests,
            "Bob's retry must not reach weather"
        );
        assert_eq!(
            calendar.requests().len(),
            calendar_requests,
            "Bob's retry must not reach calendar"
        );

        request["id"] = json!(3);
        let reply = call("alice", &request);
        assert_eq!(parse_status(&reply), 200, "authorized retry: {reply}");
        let reply: Value = serde_json::from_str(&parse_body(&reply)).unwrap();
        assert_eq!(reply["id"], request["id"]);
        assert_eq!(reply["result"], complete);

        let calls = tool_calls(&weather);
        assert_eq!(
            calls.len(),
            2,
            "weather should receive the initial call and Alice's retry"
        );
        assert_eq!(calls[0]["params"]["name"], "get_weather");
        assert_eq!(calls[1]["params"]["name"], "get_weather");
        assert_eq!(
            calls[1]["params"]["inputResponses"],
            request["params"]["inputResponses"]
        );
        assert_eq!(calls[1]["params"]["requestState"], request["params"]["requestState"]);
        assert!(
            tool_calls(&calendar).is_empty(),
            "calendar should receive no tool calls"
        );
    }

    #[test]
    fn cel_policy_uses_resolved_mcp_facts_and_typed_request_context() {
        const TOOL: &str = "weather_get_weather";

        let weather = mcp_result_backend("weather result");
        let dir = tempfile::tempdir().unwrap();
        write_policy(
            dir.path(),
            r#"routes:
  - tool: weather_get_weather
    authorization:
      pre_invocation:
        - cel:
            expr: >-
              custom.mcp.method == 'tools/call' &&
              mcp.tool.name == 'get_weather' && mcp.tool.server_id == 'weather' &&
              subject.id == 'alice' && http.request_headers['x-tenant'] == 'north' &&
              args.limit == 3 && args.enabled == true
"#,
        );
        let proxy = start_proxy(&stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port())],
            POLICY_FACTS_BROKER,
        ));
        let call = |id, caller, tenant, arguments| {
            let body = tool_call_body(id, TOOL, arguments);
            let headers = format!("{}X-Tenant: {tenant}\r\n", policy_headers("localhost", caller));
            let request = stateless_post_with_headers("/mcp", &body, "tools/call", Some(TOOL), &headers);
            let raw = http_send(proxy.addr(), &request);
            (parse_status(&raw), parse_body(&raw))
        };

        let (status, body) = call(1, "alice", "north", json!({"limit": 3, "enabled": true}));
        assert_eq!(status, 200, "authorized call: {body}");
        let response: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(response["result"]["content"][0]["text"], "weather result");
        let calls = tool_calls(&weather);
        assert_eq!(calls.len(), 1, "the authorized call should reach weather");
        assert_eq!(calls[0]["params"]["name"], "get_weather");
        assert_eq!(calls[0]["params"]["arguments"]["limit"], 3);
        assert_eq!(calls[0]["params"]["arguments"]["enabled"], true);

        for (id, caller, tenant, arguments) in [
            (2, "bob", "north", json!({"limit": 3, "enabled": true})),
            (3, "alice", "south", json!({"limit": 3, "enabled": true})),
            (4, "alice", "north", json!({"limit": "3", "enabled": true})),
        ] {
            let (status, body) = call(id, caller, tenant, arguments);
            assert_eq!(status, 200, "denied call should be a JSON-RPC response: {body}");
            let response: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(response["error"]["code"], -32001, "policy denial: {body}");
        }
        assert_eq!(
            tool_calls(&weather).len(),
            1,
            "wrong caller, request header, or argument type must not dispatch"
        );
    }

    #[test]
    fn stateless_policy_checks_authentication_and_protocol_before_cold_discovery() {
        const TOOL: &str = "weather_get_weather";
        let weather = mcp_result_backend("weather result");
        let dir = tempfile::tempdir().unwrap();
        write_policy(
            dir.path(),
            r#"routes:
  - tool: weather_get_weather
    authorization:
      pre_invocation:
        - cel: { expr: "mcp.tool.server_id == 'weather'" }
"#,
        );
        let broker = POLICY_FACTS_BROKER.replace(
            "            tools:\n              - name: get_weather\n                description: Get current weather",
            "            discover: true",
        );
        let proxy = start_proxy(&stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port())],
            &broker,
        ));
        let body = tool_call_body(1, TOOL, json!({}));
        let unauthenticated = policy_post("localhost", "unknown", &body, "tools/call", Some(TOOL));
        let raw = http_send(proxy.addr(), &unauthenticated);
        assert_eq!(parse_status(&raw), 401, "{raw}");
        let mismatched = policy_post("localhost", "alice", &body, "tools/call", Some("other"));
        let raw = http_send(proxy.addr(), &mismatched);
        let response: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        assert_eq!(
            response["error"]["message"],
            "Mcp-Name header does not match body params.name/uri"
        );
        assert!(
            weather.requests().is_empty(),
            "neither rejected request must send any discovery or invocation traffic"
        );
    }

    #[test]
    fn unselected_resolver_never_falls_through_to_upstream() {
        const TOOL: &str = "shared_lookup";
        let weather = mcp_result_backend("weather result");
        let calendar = mcp_result_backend("calendar result");
        let dir = tempfile::tempdir().unwrap();
        write_policy(dir.path(), "routes: []\n");
        let proxy = start_proxy(&stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port()), ("calendar-mcp", calendar.port())],
            CONDITIONAL_FACT_BROKERS,
        ));
        let body = tool_call_body(1, TOOL, json!({}));
        let request = policy_post("unmatched.test", "alice", &body, "tools/call", Some(TOOL));
        let raw = http_send(proxy.addr(), &request);

        if parse_status(&raw) == 200 {
            let response: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            assert!(
                response["error"].is_object(),
                "unresolved call unexpectedly succeeded: {raw}"
            );
        } else {
            assert!(
                parse_status(&raw) >= 400,
                "unresolved call unexpectedly succeeded: {raw}"
            );
        }
        assert!(weather.requests().is_empty());
        assert!(calendar.requests().is_empty());
    }

    #[test]
    fn cel_false_denies_before_stateless_dispatch() {
        const TOOL: &str = "weather_get_weather";

        let weather = mcp_result_backend("weather result");
        let dir = tempfile::tempdir().unwrap();
        write_policy(
            dir.path(),
            r#"routes:
  - tool: weather_get_weather
    authorization:
      pre_invocation:
        - cel: { expr: "subject.id == 'alice'" }
"#,
        );
        let proxy = start_proxy(&stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port())],
            POLICY_FACTS_BROKER,
        ));
        let call = |id, caller| {
            let body = tool_call_body(id, TOOL, json!({}));
            let request = policy_post("localhost", caller, &body, "tools/call", Some(TOOL));
            http_send(proxy.addr(), &request)
        };

        let allowed = call(1, "alice");
        assert_eq!(parse_status(&allowed), 200, "Alice's call: {allowed}");
        let denied = call(2, "bob");
        assert_eq!(parse_status(&denied), 200, "Bob's denial: {denied}");
        let denial: Value = serde_json::from_str(&parse_body(&denied)).unwrap();
        assert_eq!(denial["error"]["code"], -32001, "CEL false should deny: {denied}");
        assert_eq!(tool_calls(&weather).len(), 1, "only Alice's call should reach weather");
    }

    #[test]
    fn cel_evaluation_error_denies_before_stateless_dispatch() {
        const TOOL: &str = "weather_get_weather";

        let weather = mcp_result_backend("weather result");
        let dir = tempfile::tempdir().unwrap();
        write_policy(
            dir.path(),
            r#"routes:
  - tool: weather_get_weather
    authorization:
      pre_invocation:
        - cel: { expr: "1 / args.divisor > 0" }
"#,
        );
        let proxy = start_proxy(&stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port())],
            POLICY_FACTS_BROKER,
        ));
        let body = tool_call_body(1, TOOL, json!({"divisor": 0}));
        let request = policy_post("localhost", "alice", &body, "tools/call", Some(TOOL));
        let raw = http_send(proxy.addr(), &request);

        assert_eq!(parse_status(&raw), 200, "evaluation error should be JSON-RPC: {raw}");
        let response: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        assert_eq!(
            response["error"]["code"], -32001,
            "PPE's default deny-on-error behavior should reject evaluation errors: {raw}"
        );
        assert!(
            tool_calls(&weather).is_empty(),
            "an evaluation error must not dispatch to weather"
        );
    }

    #[test]
    fn no_applicable_cel_rule_preserves_stateless_dispatch() {
        const TOOL: &str = "weather_get_weather";

        let weather = mcp_result_backend("weather result");
        let dir = tempfile::tempdir().unwrap();
        write_policy(dir.path(), "routes: []\n");
        let proxy = start_proxy(&stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port())],
            POLICY_FACTS_BROKER,
        ));
        let body = tool_call_body(1, TOOL, json!({}));
        let request = policy_post("localhost", "bob", &body, "tools/call", Some(TOOL));
        let raw = http_send(proxy.addr(), &request);

        assert_eq!(parse_status(&raw), 200, "call without an applicable route: {raw}");
        let response: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        assert_eq!(response["result"]["content"][0]["text"], "weather result");
        assert_eq!(
            tool_calls(&weather).len(),
            1,
            "no applicable CEL route must not add a restriction"
        );
    }

    #[test]
    fn host_conditional_brokers_authorize_same_exposed_tool_by_server_id() {
        const TOOL: &str = "shared_lookup";

        let weather = mcp_result_backend("weather result");
        let calendar = mcp_result_backend("calendar result");
        let dir = tempfile::tempdir().unwrap();
        write_policy(
            dir.path(),
            r#"routes:
  - tool: shared_lookup
    authorization:
      pre_invocation:
        - cel:
            expr: >-
              custom.mcp.method == 'tools/call' &&
              mcp.tool.name == 'lookup' && mcp.tool.server_id == 'weather'
"#,
        );
        let proxy = start_proxy(&stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port()), ("calendar-mcp", calendar.port())],
            CONDITIONAL_FACT_BROKERS,
        ));
        let call = |id, host| {
            let body = tool_call_body(id, TOOL, json!({"query": "status"}));
            let request = policy_post(host, "alice", &body, "tools/call", Some(TOOL));
            http_send(proxy.addr(), &request)
        };

        let calendar_denied = call(1, "calendar.test");
        assert_eq!(
            parse_status(&calendar_denied),
            200,
            "calendar broker should return a policy denial: {calendar_denied}"
        );
        let denial: Value = serde_json::from_str(&parse_body(&calendar_denied)).unwrap();
        assert_eq!(
            denial["error"]["code"], -32001,
            "the selected calendar broker must not inherit weather authorization"
        );
        assert!(
            tool_calls(&calendar).is_empty(),
            "the denied call must not reach the calendar backend"
        );
        assert!(
            tool_calls(&weather).is_empty(),
            "the call must not fall through to the other conditional broker"
        );

        let weather_allowed = call(2, "weather.test");
        assert_eq!(
            parse_status(&weather_allowed),
            200,
            "weather broker should be authorized: {weather_allowed}"
        );
        let response: Value = serde_json::from_str(&parse_body(&weather_allowed)).unwrap();
        assert_eq!(response["result"]["content"][0]["text"], "weather result");
        let calls = tool_calls(&weather);
        assert_eq!(calls.len(), 1, "weather backend should receive one authorized call");
        assert_eq!(calls[0]["params"]["name"], "lookup");
        assert!(tool_calls(&calendar).is_empty());
    }

    #[test]
    fn discovered_tools_are_visible_and_callable_per_host() {
        const TOOL: &str = "weather_forecast";

        let weather = start_body_aware_backend(|body| {
            let request: Value = serde_json::from_str(body).unwrap();
            let result = match request["method"].as_str() {
                // MCP 2026-07-28 requires cache hints on complete listings:
                // https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching
                Some("tools/list") => json!({
                    "resultType": "complete",
                    "tools": [
                        {"name": "alerts", "inputSchema": {"type": "object"}},
                        {"name": "forecast", "inputSchema": {"type": "object"}}
                    ],
                    "ttlMs": 300_000,
                    "cacheScope": "public"
                }),
                Some("tools/call") => json!({
                    "resultType": "complete",
                    "content": [{"type": "text", "text": "Dublin: cloudy"}]
                }),
                _ => panic!("unexpected weather request: {request}"),
            };
            (
                200,
                json!({"jsonrpc": "2.0", "id": request["id"], "result": result}).to_string(),
            )
        });
        let dir = tempfile::tempdir().unwrap();
        write_policy(
            dir.path(),
            r#"routes:
  - tool: weather_forecast
    authorization:
      pre_invocation:
        - "require(subject.id == 'alice')"
"#,
        );
        let proxy = start_proxy(&stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port())],
            PER_HOST_BROKERS,
        ));
        let post = |host, caller, body: &str, method, tool| {
            let raw = http_send(proxy.addr(), &policy_post(host, caller, body, method, tool));
            (
                parse_status(&raw),
                serde_json::from_str::<Value>(&parse_body(&raw)).unwrap(),
            )
        };
        let list = stateless_rpc_body(1, "tools/list", None);
        for (host, has_forecast) in [("alerts.test", false), ("weather.test", true)] {
            let (status, body) = post(host, "alice", &list, "tools/list", None);
            assert_eq!(status, 200, "{host} tools/list: {body}");
            let tools = body["result"]["tools"].as_array().unwrap();
            assert!(
                tools.iter().any(|tool| tool["name"] == "weather_alerts"),
                "{host}: {body}"
            );
            assert_eq!(
                tools.iter().any(|tool| tool["name"] == TOOL),
                has_forecast,
                "{host}: {body}"
            );
        }

        let call = |id, host, caller| {
            let body = stateless_rpc_body(id, "tools/call", Some(r#""name":"weather_forecast","arguments":{}"#));
            post(host, caller, &body, "tools/call", Some(TOOL))
        };
        let (status, body) = call(2, "alerts.test", "alice");
        assert_eq!(status, 400, "hidden forecast: {body}");
        assert_eq!(body["error"]["code"], -32602, "hidden forecast: {body}");
        assert!(tool_calls(&weather).is_empty(), "the hidden tool must not be called");

        let (status, body) = call(3, "weather.test", "alice");
        assert_eq!(status, 200, "Alice's forecast: {body}");
        assert_eq!(body["id"], 3);
        assert_eq!(body["result"]["resultType"], "complete");
        assert_eq!(body["result"]["content"][0]["text"], "Dublin: cloudy");
        let calls = tool_calls(&weather);
        assert_eq!(calls.len(), 1, "only Alice's visible forecast should reach weather");
        assert_eq!(calls[0]["params"]["name"], "forecast");

        let (status, body) = call(4, "weather.test", "bob");
        assert_eq!(status, 200, "policy denial: {body}");
        assert_eq!(body["error"]["code"], -32001, "policy should deny Bob: {body}");
        assert_eq!(tool_calls(&weather).len(), 1, "Bob's tool call must not reach weather");
    }

    #[test]
    fn tool_progress_streams_on_the_post_response() {
        const TOOL: &str = "weather_forecast";
        const IO_TIMEOUT: Duration = Duration::from_secs(5);

        let (record_request, requests) = mpsc::channel();
        let weather = spawn_tcp_server_with_shutdown(move |mut stream| {
            stream.set_read_timeout(Some(IO_TIMEOUT)).unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut headers = String::new();
            while !headers.ends_with("\r\n\r\n") {
                if reader.read_line(&mut headers).unwrap() == 0 {
                    assert!(headers.is_empty(), "upstream request head was incomplete");
                    return;
                }
            }
            let length = parse_header(&headers, "content-length").map_or(0, |length| length.parse().unwrap());
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let call = if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&body).unwrap()
            };
            let progress = json!({
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {"progressToken": call["params"]["_meta"]["progressToken"], "progress": 1}
            });
            let complete = json!({
                "jsonrpc": "2.0",
                "id": call["id"],
                "result": {"resultType": "complete", "content": [{"type": "text", "text": "Dublin: cloudy"}]}
            });
            let (release, wait_for_release) = mpsc::channel();
            record_request.send((headers, call, release)).unwrap();

            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\n\
                      Content-Type: text/event-stream\r\n\
                      Transfer-Encoding: chunked\r\n\
                      Connection: close\r\n\r\n",
                )
                .unwrap();
            write_sse_chunk(&mut stream, &progress);
            // The sender is dropped if the test aborts before releasing the response.
            if wait_for_release.recv().is_ok() {
                write_sse_chunk(&mut stream, &complete);
                stream.write_all(b"0\r\n\r\n").unwrap();
            }
        });
        let dir = tempfile::tempdir().unwrap();
        write_policy(
            dir.path(),
            r#"routes:
  - tool: weather_forecast
    authorization:
      pre_invocation:
        - "require(subject.id == 'alice')"
"#,
        );
        let proxy = start_proxy(&stateless_policy_config(
            free_port(),
            &dir.path().join("policy.yaml"),
            &[("weather-mcp", weather.port())],
            r#"      - filter: mcp
        name: mcp-broker
        require_policy: true
        path: /mcp
        protocol_profile: stateless
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            tools:
              - name: forecast
                description: Get the forecast"#,
        ));
        let mut call: Value = serde_json::from_str(&stateless_rpc_body(1, "tools/call", None)).unwrap();
        call["params"]["name"] = json!(TOOL);
        call["params"]["arguments"] = json!({});
        call["params"]["_meta"]["progressToken"] = json!("forecast-progress");
        let post = policy_post("localhost", "alice", &call.to_string(), "tools/call", Some(TOOL));
        let mut client = TcpStream::connect(proxy.addr()).unwrap();
        client.set_read_timeout(Some(IO_TIMEOUT)).unwrap();
        client.write_all(post.as_bytes()).unwrap();

        let (headers, upstream_call, release) = requests
            .recv_timeout(IO_TIMEOUT)
            .expect("upstream should receive the POST");
        assert_eq!(headers.lines().next(), Some("POST /mcp HTTP/1.1"));
        assert_eq!(upstream_call["method"], "tools/call");
        assert_eq!(upstream_call["params"]["name"], "forecast");
        assert_eq!(
            upstream_call["params"]["_meta"]["progressToken"],
            call["params"]["_meta"]["progressToken"]
        );

        let mut client = BufReader::new(client);
        let mut raw = String::new();
        let progress_event = loop {
            let count = client
                .read_line(&mut raw)
                .expect("progress should arrive before the upstream is released");
            assert!(count > 0, "response ended before the progress event: {raw}");
            let body = parse_body(&raw);
            if body.ends_with("\n\n") {
                break body;
            }
        };
        assert_eq!(parse_status(&raw), 200, "{raw}");
        assert_eq!(parse_header(&raw, "content-type").as_deref(), Some("text/event-stream"));
        assert_eq!(parse_header(&raw, "Mcp-Session-Id"), None);
        let progress = sse_data(&progress_event);
        assert_eq!(progress["jsonrpc"], "2.0");
        assert_eq!(progress["method"], "notifications/progress");
        assert_eq!(
            progress["params"]["progressToken"],
            call["params"]["_meta"]["progressToken"]
        );
        assert_eq!(progress["params"]["progress"], 1);

        release
            .send(())
            .expect("upstream should wait for the test to release it");
        client.read_to_string(&mut raw).expect("POST response should finish");
        let body = parse_body(&raw);
        let complete = sse_data(
            body.strip_prefix(&progress_event)
                .expect("response should keep the progress event"),
        );
        assert_eq!(complete["jsonrpc"], "2.0");
        assert_eq!(complete["id"], call["id"]);
        assert_eq!(complete["result"]["resultType"], "complete");
        assert_eq!(complete["result"]["content"][0]["text"], "Dublin: cloudy");
        assert!(
            matches!(requests.try_recv(), Err(mpsc::TryRecvError::Empty)),
            "upstream should receive exactly one request"
        );
    }

    fn write_sse_chunk(stream: &mut TcpStream, message: &Value) {
        let event = format!("data: {message}\n\n");
        write!(stream, "{:x}\r\n{event}\r\n", event.len()).unwrap();
    }

    fn sse_data(event: &str) -> Value {
        let data = event
            .strip_prefix("data: ")
            .and_then(|data| data.strip_suffix("\n\n"))
            .expect("a complete SSE data event");
        serde_json::from_str(data).unwrap()
    }

    const POLICY_FACTS_BROKER: &str = r#"      - filter: mcp
        name: mcp-broker
        require_policy: true
        path: /mcp
        protocol_profile: stateless
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            tools:
              - name: get_weather
                description: Get current weather"#;

    const CONDITIONAL_FACT_BROKERS: &str = r#"      - filter: mcp
        name: weather-broker
        conditions:
          - when:
              headers: {host: weather.test}
        path: /mcp
        protocol_profile: stateless
        require_policy: true
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "shared_"
            tools:
              - name: lookup
                description: Weather lookup
      - filter: mcp
        name: calendar-broker
        conditions:
          - when:
              headers: {host: calendar.test}
        path: /mcp
        protocol_profile: stateless
        require_policy: true
        servers:
          - name: calendar
            cluster: calendar-mcp
            path: /mcp
            tool_prefix: "shared_"
            tools:
              - name: lookup
                description: Calendar lookup"#;

    const PER_HOST_BROKERS: &str = r#"      - filter: mcp
        name: alerts-broker
        require_policy: true
        conditions:
          - when:
              headers: {host: alerts.test}
        path: /mcp
        protocol_profile: stateless
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            discover: true
            tool_overrides:
              - name: forecast
                hidden: true
      - filter: mcp
        name: weather-broker
        require_policy: true
        conditions:
          - when:
              headers: {host: weather.test}
        path: /mcp
        protocol_profile: stateless
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            discover: true"#;

    /// Return a normal tool result while capturing each on-wire backend request.
    fn mcp_result_backend(text: &'static str) -> StatefulCapturingGuard {
        start_body_aware_backend(move |body| {
            let request: Value = serde_json::from_str(body).unwrap();
            (
                200,
                json!({
                    "jsonrpc": "2.0",
                    "id": request["id"],
                    "result": {"content": [{"type": "text", "text": text}]}
                })
                .to_string(),
            )
        })
    }

    /// Answer with the final result once the client supplies the city and echoes the state.
    fn start_elicitation_backend(input_required: Value, complete: Value) -> StatefulCapturingGuard {
        start_body_aware_backend(move |body| {
            let call: Value = serde_json::from_str(body).unwrap();
            let params = &call["params"];
            let response = &params["inputResponses"]["city"];
            let result = if response["action"] == "accept"
                && response["content"]["name"] == "Dublin"
                && params["requestState"] == input_required["requestState"]
            {
                &complete
            } else {
                &input_required
            };
            (
                200,
                json!({"jsonrpc": "2.0", "id": call["id"], "result": result}).to_string(),
            )
        })
    }

    /// Read the recorded MCP tool calls in arrival order.
    fn tool_calls(backend: &StatefulCapturingGuard) -> Vec<Value> {
        backend
            .requests()
            .into_iter()
            .filter(|request| request.method == "POST")
            .map(|request| serde_json::from_str::<Value>(&request.body).unwrap())
            .filter(|request| request["method"] == "tools/call")
            .collect()
    }

    /// Set up both fixture identities and install the test's per-tool routes.
    fn write_policy(dir: &Path, routes: &str) {
        let mut keys = String::from("keys:\n");
        for caller in ["alice", "bob"] {
            keys.push_str("  - hash: sha256:");
            for byte in sha256(format!("{KEY_PREFIX}{caller}").as_bytes()) {
                write!(keys, "{byte:02x}").unwrap();
            }
            writeln!(keys, "\n    user: {caller}").unwrap();
        }
        let keys_path = dir.join("keys.yaml");
        fs::write(&keys_path, keys).unwrap();
        let policy = format!(
            r#"plugins:
  - name: test-api-keys
    kind: identity/api-key
    hooks: [identity.resolve]
    on_error: fail
    config:
      credential:
        kind: header
        name: Authorization
      prefix: "Bearer {KEY_PREFIX}"
      provider:
        kind: file
        path: "{keys_path}"
        index: sha256
      record_map:
        subject:
          id: user
global:
  authentication: [test-api-keys]
"#,
            keys_path = keys_path.display(),
        );
        fs::write(
            dir.join("policy.yaml"),
            format!("{policy}  pdp:\n    - kind: cel\n{routes}"),
        )
        .unwrap();
    }

    /// Authenticate before discovery, then authorize the exact resolved target.
    fn stateless_policy_config(proxy_port: u16, policy_path: &Path, clusters: &[(&str, u16)], brokers: &str) -> Config {
        let mut cluster_config = String::new();
        let mut cluster_refs = String::new();
        for (name, port) in clusters {
            writeln!(
                cluster_config,
                "  - name: {name}\n    endpoints: [\"127.0.0.1:{port}\"]"
            )
            .unwrap();
            writeln!(cluster_refs, "          - name: {name}").unwrap();
        }
        let yaml = format!(
            r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
clusters:
{cluster_config}
filter_chains:
  - name: main
    filters:
{brokers}
      - filter: policy
        authenticate_at_head: required
        config_path: "{policy_path}"
        body_access: read_only
      - filter: load_balancer
        clusters:
{cluster_refs}
insecure_options:
  allow_private_endpoints: true
"#,
            policy_path = policy_path.display(),
            cluster_config = cluster_config.trim_end(),
            cluster_refs = cluster_refs.trim_end(),
        );
        Config::from_yaml(&yaml).unwrap()
    }

    /// Build a stateless MCP POST for a fixture caller and virtual host.
    fn policy_post(host: &str, caller: &str, body: &str, method: &str, tool: Option<&str>) -> String {
        stateless_post_with_headers("/mcp", body, method, tool, &policy_headers(host, caller))
    }

    fn policy_headers(host: &str, caller: &str) -> String {
        format!("Host: {host}\r\nAuthorization: Bearer {KEY_PREFIX}{caller}\r\n")
    }

    /// Build a stateless tools/call with structured arguments.
    fn tool_call_body(id: u64, tool: &str, arguments: Value) -> String {
        let mut request: Value = serde_json::from_str(&stateless_rpc_body(id, "tools/call", None)).unwrap();
        request["params"]["name"] = json!(tool);
        request["params"]["arguments"] = arguments;
        request.to_string()
    }
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// Scrape the proxy's Prometheus metrics listener.
fn scrape_metrics(address: &str) -> String {
    let (status, body) = http_get(address, "/metrics", None);
    assert_eq!(status, 200, "the metrics listener should serve /metrics: {body}");
    body
}

/// Find a labeled sample regardless of how the recorder orders its labels.
fn metric_sample<'a>(metrics: &'a str, name: &str, labels: &[&str]) -> Option<&'a str> {
    metrics.lines().find_map(|line| {
        let (sample, value) = line.split_once(' ')?;
        let (sample_name, sample_labels) = sample.split_once('{')?;
        let sample_labels = sample_labels.strip_suffix('}')?;
        (sample_name == name
            && sample_labels.split(',').count() == labels.len()
            && labels
                .iter()
                .all(|label| sample_labels.split(',').any(|actual| actual == *label)))
        .then_some(value)
    })
}

/// Stateless request metadata fragment for `params._meta`.
const STATELESS_META: &str = concat!(
    r#""_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","#,
    r#""io.modelcontextprotocol/clientInfo":{"name":"test","version":"1.0"},"#,
    r#""io.modelcontextprotocol/clientCapabilities":{}}"#,
);

fn stateless_rpc_body(id: u64, method: &str, extra_params: Option<&str>) -> String {
    let extra = extra_params.map_or(String::new(), |p| format!(",{p}"));
    format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}","params":{{{STATELESS_META}{extra}}}}}"#)
}

fn stateless_notification_body(method: &str) -> String {
    format!(r#"{{"jsonrpc":"2.0","method":"{method}","params":{{{STATELESS_META}}}}}"#)
}

fn stateless_rpc_body_with_version(id: u64, method: &str, version: &str) -> String {
    format!(
        r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}","params":{{"_meta":{{"io.modelcontextprotocol/protocolVersion":"{version}","io.modelcontextprotocol/clientInfo":{{"name":"test","version":"1.0"}},"io.modelcontextprotocol/clientCapabilities":{{}}}}}}}}"#,
    )
}

fn json_post(path: &str, body: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {body}",
        body.len(),
    )
}

fn stateless_post(path: &str, body: &str, method: &str, mcp_name: Option<&str>) -> String {
    stateless_post_with_headers(path, body, method, mcp_name, "Host: localhost\r\n")
}

/// Build a stateless MCP POST with the caller's HTTP headers.
fn stateless_post_with_headers(
    path: &str,
    body: &str,
    method: &str,
    mcp_name: Option<&str>,
    request_headers: &str,
) -> String {
    let mut headers = format!(
        "POST {path} HTTP/1.1\r\n\
         {request_headers}\
         Accept: application/json, text/event-stream\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         MCP-Protocol-Version: 2026-07-28\r\n\
         Mcp-Method: {method}\r\n",
        body.len(),
    );
    if let Some(name) = mcp_name {
        headers.push_str(&format!("Mcp-Name: {name}\r\n"));
    }
    headers.push_str("Connection: close\r\n\r\n");
    headers.push_str(body);
    headers
}

fn broker_yaml(proxy_port: u16, backend_port: u16) -> String {
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: mcp
        path: /mcp
        max_body_bytes: 65536
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            tools:
              - name: get_weather
                description: Get current weather
          - name: calendar
            cluster: calendar-mcp
            path: /mcp
            tool_prefix: "cal_"
            tools:
              - name: create_event
                description: Create a calendar event
      - filter: load_balancer
        clusters:
          - name: weather-mcp
            endpoints:
              - "127.0.0.1:{backend_port}"
          - name: calendar-mcp
            endpoints:
              - "127.0.0.1:{backend_port}"
insecure_options:
  allow_private_endpoints: true
"#,
    )
}

fn stateless_broker_yaml(proxy_port: u16, backend_port: u16) -> String {
    stateless_two_backend_yaml(proxy_port, backend_port, backend_port)
}

fn stateless_two_backend_yaml(proxy_port: u16, weather_port: u16, calendar_port: u16) -> String {
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: mcp
        path: /mcp
        max_body_bytes: 65536
        protocol_profile: stateless
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            tools:
              - name: get_weather
                description: Get current weather
          - name: calendar
            cluster: calendar-mcp
            path: /mcp
            tool_prefix: "cal_"
            tools:
              - name: create_event
                description: Create a calendar event
      - filter: load_balancer
        clusters:
          - name: weather-mcp
            endpoints:
              - "127.0.0.1:{weather_port}"
          - name: calendar-mcp
            endpoints:
              - "127.0.0.1:{calendar_port}"
insecure_options:
  allow_private_endpoints: true
"#,
    )
}

fn stateless_single_backend_yaml(proxy_port: u16, backend_port: u16) -> String {
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: mcp
        path: /mcp
        max_body_bytes: 65536
        protocol_profile: stateless
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            tools:
              - name: get_weather
                description: Get current weather
      - filter: load_balancer
        clusters:
          - name: weather-mcp
            endpoints:
              - "127.0.0.1:{backend_port}"
insecure_options:
  allow_private_endpoints: true
"#,
    )
}

fn stateless_custom_path_yaml(proxy_port: u16, backend_port: u16) -> String {
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: mcp
        path: /mcp
        max_body_bytes: 65536
        protocol_profile: stateless
        servers:
          - name: weather
            cluster: weather-mcp
            path: /backend/v1/mcp
            tool_prefix: "weather_"
            tools:
              - name: get_weather
                description: Get current weather
      - filter: load_balancer
        clusters:
          - name: weather-mcp
            endpoints:
              - "127.0.0.1:{backend_port}"
insecure_options:
  allow_private_endpoints: true
"#,
    )
}
