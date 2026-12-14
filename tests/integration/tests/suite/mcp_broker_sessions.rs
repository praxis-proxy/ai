// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Integration tests for current-profile MCP broker backend sessions against
//! session-enforcing MCP backends.

use praxis_core::config::Config;
use praxis_test_utils::{
    McpMockConfig, McpMockServerGuard, McpToolFixture, PraxisProcess, free_port, http_send, parse_body, parse_header,
    parse_status, start_mcp_mock_server_with_config, start_proxy,
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn current_profile_tools_call_initializes_backend_session_then_forwards() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let raw = http_send(proxy.addr(), &tools_call(&gateway, 3, "weather_get_weather"));

    assert_eq!(parse_status(&raw), 200, "tools/call should succeed: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["id"], 3, "client request id must be preserved: {body}");
    assert_eq!(
        body["result"]["content"][0]["text"], "mock result for get_weather",
        "backend result must reach the client: {body}"
    );
    assert_eq!(
        weather.method_count("initialize"),
        1,
        "backend must be initialized once"
    );
    assert_eq!(
        weather.method_count("notifications/initialized"),
        1,
        "backend must receive notifications/initialized"
    );
    let call_sessions = weather.session_ids_for("tools/call");
    assert_eq!(
        call_sessions,
        vec![Some("mock-mcp-session-1".to_owned())],
        "tools/call must carry the backend session, not the gateway session"
    );
    assert_eq!(
        weather.session_ids_for("notifications/initialized"),
        call_sessions,
        "notifications/initialized must use the same backend session"
    );
    assert_eq!(
        weather.last_tool_call_name().as_deref(),
        Some("get_weather"),
        "prefix stripped"
    );
    assert_eq!(
        calendar.method_count("initialize"),
        0,
        "untouched servers are not initialized"
    );
}

#[test]
fn current_profile_reuses_backend_session_across_calls() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    for id in 1..=3 {
        let raw = http_send(proxy.addr(), &tools_call(&gateway, id, "weather_get_weather"));
        assert_eq!(parse_status(&raw), 200, "call {id} should succeed: {raw}");
    }

    assert_eq!(
        weather.method_count("initialize"),
        1,
        "an existing session must be reused"
    );
    assert_eq!(
        weather.tool_call_count("get_weather"),
        3,
        "every call must reach the backend"
    );
}

#[test]
fn current_profile_scopes_backend_sessions_per_gateway_session_and_server() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());
    let first = initialize_gateway(proxy.addr());
    let second = initialize_gateway(proxy.addr());

    assert_eq!(
        parse_status(&http_send(proxy.addr(), &tools_call(&first, 1, "weather_get_weather"))),
        200
    );
    assert_eq!(
        parse_status(&http_send(proxy.addr(), &tools_call(&second, 2, "weather_get_weather"))),
        200
    );
    assert_eq!(
        parse_status(&http_send(proxy.addr(), &tools_call(&first, 3, "cal_create_event"))),
        200
    );

    assert_eq!(
        weather.sessions_minted(),
        2,
        "each gateway session gets its own backend session"
    );
    assert_eq!(
        calendar.sessions_minted(),
        1,
        "each server gets its own backend session"
    );
}

#[test]
fn current_profile_backend_404_reinitializes_on_next_call() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());
    let gateway = initialize_gateway(proxy.addr());
    assert_eq!(
        parse_status(&http_send(
            proxy.addr(),
            &tools_call(&gateway, 1, "weather_get_weather")
        )),
        200
    );

    weather.expire_sessions();
    let expired = http_send(proxy.addr(), &tools_call(&gateway, 2, "weather_get_weather"));

    assert_backend_session_expired(&expired, 2);
    assert_eq!(
        weather.tool_call_count("get_weather"),
        2,
        "the expired call must be dispatched once, not retried"
    );
    assert_eq!(weather.sessions_minted(), 1, "the handshake waits for the next call");

    let recovered = http_send(proxy.addr(), &tools_call(&gateway, 3, "weather_get_weather"));

    assert_eq!(
        parse_status(&recovered),
        200,
        "the next call on the same gateway session must reinitialize: {recovered}"
    );
    assert_eq!(weather.sessions_minted(), 2, "a fresh backend session must be created");
    assert_eq!(
        weather.session_ids_for("tools/call"),
        ["mock-mcp-session-1", "mock-mcp-session-1", "mock-mcp-session-2"].map(|id| Some(id.to_owned())),
        "the recovered call must use the new backend session"
    );
}

#[test]
fn current_profile_backend_404_on_first_forwarded_call_keeps_gateway_session() {
    let weather = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        expire_sessions_once_initialized: true,
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let expired = http_send(proxy.addr(), &tools_call(&gateway, 1, "weather_get_weather"));

    assert_backend_session_expired(&expired, 1);
    assert_eq!(
        weather.tool_call_count("get_weather"),
        1,
        "the expired call must be dispatched once, not retried"
    );

    let next = http_send(proxy.addr(), &tools_call(&gateway, 2, "weather_get_weather"));

    assert_backend_session_expired(&next, 2);
    assert_eq!(weather.sessions_minted(), 2, "the next call must run a fresh handshake");
    let other = http_send(proxy.addr(), &tools_call(&gateway, 3, "cal_create_event"));
    assert_eq!(
        parse_status(&other),
        200,
        "the gateway session must stay usable: {other}"
    );
}

#[test]
fn current_profile_sessionless_backend_404_keeps_gateway_session() {
    let weather = start_mcp_mock_server_with_config(McpMockConfig {
        stateful_sessions: false,
        tools_call_not_found: true,
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let rejected = http_send(proxy.addr(), &tools_call(&gateway, 1, "weather_get_weather"));

    assert_eq!(
        parse_status(&rejected),
        200,
        "a backend 404 must not reach the client: {rejected}"
    );
    let body: serde_json::Value = serde_json::from_str(&parse_body(&rejected)).unwrap();
    assert_eq!(body["id"], 1, "client request id must be preserved: {body}");
    assert_eq!(body["error"]["code"], -32603, "a rejected call must be -32603: {body}");
    assert_eq!(
        body["error"]["data"],
        serde_json::json!({ "server": "weather", "reason": "rejected", "status": 404 }),
        "the error must name the server, the reason, and the backend status: {body}"
    );
    assert_eq!(
        weather.session_ids_for("tools/call"),
        [None],
        "the call must be dispatched once, without a session"
    );
    let other = http_send(proxy.addr(), &tools_call(&gateway, 2, "cal_create_event"));
    assert_eq!(
        parse_status(&other),
        200,
        "the gateway session must stay usable: {other}"
    );
}

#[test]
fn current_profile_backend_404_leaves_other_backend_sessions_in_use() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());
    let gateway = initialize_gateway(proxy.addr());
    for (id, tool) in [(1, "weather_get_weather"), (2, "cal_create_event")] {
        let raw = http_send(proxy.addr(), &tools_call(&gateway, id, tool));
        assert_eq!(parse_status(&raw), 200, "{tool} must succeed: {raw}");
    }

    weather.expire_sessions();
    let expired = http_send(proxy.addr(), &tools_call(&gateway, 3, "weather_get_weather"));
    let other = http_send(proxy.addr(), &tools_call(&gateway, 4, "cal_create_event"));

    assert_backend_session_expired(&expired, 3);
    assert_eq!(
        parse_status(&other),
        200,
        "the calendar call must succeed on the same gateway session: {other}"
    );
    assert_eq!(
        calendar.method_count("initialize"),
        1,
        "the calendar session must not be reinitialized"
    );
    assert_eq!(
        calendar.session_ids_for("tools/call"),
        vec![Some("mock-mcp-session-1".to_owned()); 2],
        "both calendar calls must use the original backend session"
    );
}

#[test]
fn current_profile_failed_handshake_after_backend_404_keeps_gateway_session() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());
    let gateway = initialize_gateway(proxy.addr());
    assert_eq!(
        parse_status(&http_send(
            proxy.addr(),
            &tools_call(&gateway, 1, "weather_get_weather")
        )),
        200
    );
    weather.expire_sessions();
    assert_backend_session_expired(
        &http_send(proxy.addr(), &tools_call(&gateway, 2, "weather_get_weather")),
        2,
    );
    let weather_endpoint = weather.endpoint();
    drop(weather);
    wait_until_refused(&weather_endpoint);

    let failed = http_send(proxy.addr(), &tools_call(&gateway, 3, "weather_get_weather"));
    let other = http_send(proxy.addr(), &tools_call(&gateway, 4, "cal_create_event"));

    assert_eq!(
        parse_status(&failed),
        200,
        "a failed handshake is a JSON-RPC error: {failed}"
    );
    let body: serde_json::Value = serde_json::from_str(&parse_body(&failed)).unwrap();
    assert_eq!(body["id"], 3, "client request id must be preserved: {body}");
    assert_eq!(
        body["error"]["message"], "backend session initialization failed",
        "the fresh handshake failure must be reported: {body}"
    );
    assert_eq!(
        parse_status(&other),
        200,
        "the gateway session must stay usable: {other}"
    );
}

#[test]
fn current_profile_pins_backend_session_to_its_endpoint() {
    // Two replicas of the weather server behind one cluster. Each replica only
    // knows the sessions it minted, so a handshake or call that lands on the
    // other replica gets a 404. Round-robin would alternate between them.
    let replica_a = start_session_backend("get_weather");
    let replica_b = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let yaml = with_weather_replicas(&session_broker_yaml(&replica_a, &calendar, ""), &replica_a, &replica_b);
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    for id in 1..=4 {
        let raw = http_send(proxy.addr(), &tools_call(&gateway, id, "weather_get_weather"));
        assert_eq!(
            parse_status(&raw),
            200,
            "call {id} must reach the session's replica: {raw}"
        );
    }

    let (owner, other) = if replica_a.sessions_minted() == 1 {
        (&replica_a, &replica_b)
    } else {
        (&replica_b, &replica_a)
    };
    assert_eq!(owner.sessions_minted(), 1, "exactly one backend session must exist");
    assert_eq!(other.sessions_minted(), 0, "the other replica must not be initialized");
    assert_eq!(
        owner.method_count("notifications/initialized"),
        1,
        "notifications/initialized must reach the replica that minted the session"
    );
    assert_eq!(
        owner.tool_call_count("get_weather"),
        4,
        "every call must reach the replica that owns the session"
    );
    assert_eq!(
        other.received_requests().len(),
        0,
        "nothing may reach the replica without the session"
    );
}

#[test]
fn current_profile_unreachable_pinned_replica_reinitializes_on_survivor() {
    // The replica that issued the session goes away. Core answers the pinned
    // call with a 502 from its connect-failure path, which never reaches the
    // response hook; the session must still be dropped so the next call
    // initializes on the surviving replica instead of retrying the dead one.
    let replica_a = start_session_backend("get_weather");
    let replica_b = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let yaml = with_weather_replicas(&session_broker_yaml(&replica_a, &calendar, ""), &replica_a, &replica_b);
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let first = http_send(proxy.addr(), &tools_call(&gateway, 1, "weather_get_weather"));
    assert_eq!(parse_status(&first), 200, "first call must succeed: {first}");

    let (owner, survivor) = if replica_a.sessions_minted() == 1 {
        (replica_a, replica_b)
    } else {
        (replica_b, replica_a)
    };
    let owner_endpoint = owner.endpoint();
    drop(owner);
    wait_until_refused(&owner_endpoint);

    let failed = http_send(proxy.addr(), &tools_call(&gateway, 2, "weather_get_weather"));
    assert_eq!(
        parse_status(&failed),
        502,
        "a call pinned to the stopped replica must fail: {failed}"
    );

    let recovered = http_send(proxy.addr(), &tools_call(&gateway, 3, "weather_get_weather"));
    assert_eq!(
        parse_status(&recovered),
        200,
        "the next call must initialize on the surviving replica: {recovered}"
    );
    assert_eq!(
        survivor.sessions_minted(),
        1,
        "the surviving replica must mint the replacement session"
    );
    assert_eq!(
        survivor.tool_call_count("get_weather"),
        1,
        "the recovered call must reach the surviving replica"
    );
}

#[test]
fn current_profile_initializes_backend_sessions_on_healthy_endpoints_only() {
    // Two replicas of the weather server behind one cluster; health checks
    // mark `down` unhealthy while it still serves MCP, so any exchange that
    // ignores health would succeed there and pin its session to it.
    // Round-robin over four handshakes would reach both replicas. Health
    // checks run in the server binary, not the in-process harness.
    let healthy = start_session_backend("get_weather");
    let down = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        // Answers the GET probe with 404 instead of the 405 the probe expects.
        serve_get_stream: true,
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let calendar = start_session_backend("create_event");
    let yaml = with_weather_health_check(&with_weather_replicas(
        &session_broker_yaml(&healthy, &calendar, ""),
        &healthy,
        &down,
    ));
    let addr = Config::from_yaml(&yaml).unwrap().listeners[0].address.clone();
    let _proxy = PraxisProcess::spawn(&yaml, &addr);
    wait_for_probes(&down, 2);

    for id in 1..=4 {
        let gateway = initialize_gateway(&addr);
        for call in 0..2 {
            let raw = http_send(&addr, &tools_call(&gateway, id * 10 + call, "weather_get_weather"));
            assert_eq!(parse_status(&raw), 200, "session {id} call {call} must succeed: {raw}");
        }
    }

    assert_eq!(
        healthy.sessions_minted(),
        4,
        "every backend session must be created on the healthy replica"
    );
    assert_eq!(
        healthy.method_count("notifications/initialized"),
        4,
        "each handshake must complete on the healthy replica"
    );
    assert_eq!(
        healthy.tool_call_count("get_weather"),
        8,
        "every call must stay on the session's healthy replica"
    );
    let mcp_on_down: Vec<_> = down
        .received_requests()
        .into_iter()
        .filter(|request| request.http_method != "GET")
        .map(|request| (request.http_method, request.json_rpc_method))
        .collect();
    assert!(
        mcp_on_down.is_empty(),
        "the unhealthy replica may receive health probes only: {mcp_on_down:?}"
    );
}

#[test]
fn current_profile_backend_handshake_follows_allowed_private_upstreams() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let yaml = with_weather_hostname(&session_broker_yaml(&weather, &calendar, ""), &weather).replace(
        "  allow_private_endpoints: true\n",
        "  allow_private_endpoints: true\n  allow_private_upstreams: true\n",
    );
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let raw = http_send(proxy.addr(), &tools_call(&gateway, 1, "weather_get_weather"));

    assert_eq!(
        parse_status(&raw),
        200,
        "an allowed private upstream must be reachable: {raw}"
    );
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body["result"]["content"][0]["text"], "mock result for get_weather",
        "the call must reach the backend: {body}"
    );
    assert_eq!(
        weather.method_count("initialize"),
        1,
        "the handshake must dial the private upstream"
    );
}

#[test]
fn current_profile_backend_handshake_refuses_private_upstreams_by_default() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let yaml = with_weather_hostname(&session_broker_yaml(&weather, &calendar, ""), &weather);
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let raw = http_send(proxy.addr(), &tools_call(&gateway, 1, "weather_get_weather"));

    assert_eq!(parse_status(&raw), 200, "a failed handshake is a JSON-RPC error: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["error"]["code"], -32603, "the handshake must fail: {body}");
    assert_eq!(
        weather.received_requests().len(),
        0,
        "a private upstream must not be dialed unless the operator allows it"
    );
}

#[test]
fn current_profile_rejects_oversized_chunked_handshake() {
    let weather = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        oversized_initialize_bytes: Some(256 * 1024),
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(
        &Config::from_yaml(&session_broker_yaml(&weather, &calendar, "max_response_bytes: 16384")).unwrap(),
    );
    let gateway = initialize_gateway(proxy.addr());

    let raw = http_send(proxy.addr(), &tools_call(&gateway, 4, "weather_get_weather"));

    assert_eq!(parse_status(&raw), 200, "handshake failure is a JSON-RPC error: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body["error"]["code"], -32603,
        "handshake failure must be -32603: {body}"
    );
    assert_eq!(
        body["error"]["data"]["reason"], "response_too_large",
        "oversized handshake must be classified: {body}"
    );
    assert_eq!(
        weather.tool_call_count("get_weather"),
        0,
        "the call must not be forwarded"
    );
}

#[test]
fn current_profile_handshake_completes_on_sse_reply_that_stays_open() {
    let weather = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        sse_initialize_held_open: true,
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let started = std::time::Instant::now();
    let raw = http_send(proxy.addr(), &tools_call(&gateway, 5, "weather_get_weather"));

    assert_eq!(parse_status(&raw), 200, "tools/call should succeed: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body["result"]["content"][0]["text"], "mock result for get_weather",
        "the handshake must finish without waiting for the stream to close: {body}"
    );
    assert!(
        started.elapsed() < std::time::Duration::from_secs(4),
        "the handshake must not wait for the 5 s handshake timeout"
    );
    assert_eq!(
        weather.session_ids_for("tools/call"),
        vec![Some("mock-mcp-session-1".to_owned())],
        "the call must carry the session from the SSE handshake"
    );
}

#[test]
fn current_profile_handshake_answers_backend_ping_before_initialize_result() {
    // Two replicas behind one cluster, each holding its `initialize` result
    // until it receives the pong. The default round-robin load balancer picks
    // by a monotonic counter, so an unpinned pong would be the handshake
    // chain's next pick and land on the other replica, which rejects the
    // unknown session and fails the handshake.
    let ping_backend = || {
        start_mcp_mock_server_with_config(McpMockConfig {
            enforce_sessions: true,
            ping_before_initialize_result: true,
            tools: vec![McpToolFixture::new("get_weather")],
            ..McpMockConfig::default()
        })
    };
    let (replica_a, replica_b) = (ping_backend(), ping_backend());
    let calendar = start_session_backend("create_event");
    let yaml = with_weather_replicas(&session_broker_yaml(&replica_a, &calendar, ""), &replica_a, &replica_b);
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let call = tools_call(&gateway, 7, "weather_get_weather").replacen(
        "Host: localhost\r\n",
        "Host: localhost\r\nAuthorization: Bearer ping-token\r\n",
        1,
    );
    let raw = http_send(proxy.addr(), &call);

    assert_eq!(parse_status(&raw), 200, "tools/call should succeed: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body["result"]["content"][0]["text"], "mock result for get_weather",
        "the handshake must complete once the ping is answered: {body}"
    );
    let (owner, other) = if replica_a.sessions_minted() == 1 {
        (&replica_a, &replica_b)
    } else {
        (&replica_b, &replica_a)
    };
    assert_eq!(
        other.received_requests().len(),
        0,
        "nothing may reach the replica without the session"
    );
    let pongs: Vec<_> = owner
        .received_requests()
        .into_iter()
        .filter(|r| r.json_rpc_method.is_none())
        .collect();
    assert_eq!(pongs.len(), 1, "the ping is answered once, on the session's replica");
    let pong: serde_json::Value = serde_json::from_str(&pongs[0].body).unwrap();
    assert_eq!(
        pong,
        serde_json::json!({ "jsonrpc": "2.0", "id": "mock-ping-mock-mcp-session-1", "result": {} }),
        "the pong echoes the ping id with an empty result"
    );
    let header = |name: &str| {
        pongs[0]
            .headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    };
    assert_eq!(
        header("authorization"),
        Some("Bearer ping-token"),
        "credential forwarded"
    );
    assert_eq!(header("mcp-session-id"), Some("mock-mcp-session-1"), "session id sent");
    assert_eq!(
        replica_a.sessions_minted() + replica_b.sessions_minted(),
        1,
        "one backend session"
    );
    assert_eq!(
        owner.session_ids_for("tools/call"),
        vec![Some("mock-mcp-session-1".to_owned())],
        "the call carries the session from the pinged handshake"
    );
}

#[test]
fn current_profile_ping_reply_shares_the_stream_slot_at_max_connections() {
    // One connection slot. The `initialize` stream holds it while the server
    // waits for the pong, so the pong must share the stream's slot instead of
    // claiming a second one.
    let weather = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        ping_before_initialize_result: true,
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let calendar = start_session_backend("create_event");
    let yaml = with_weather_max_connections(&session_broker_yaml(&weather, &calendar, ""), &weather);
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let raw = http_send(proxy.addr(), &tools_call(&gateway, 7, "weather_get_weather"));

    assert_eq!(parse_status(&raw), 200, "tools/call should succeed: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body["result"]["content"][0]["text"], "mock result for get_weather",
        "the handshake must complete once the ping is answered: {body}"
    );
    let pongs = weather
        .received_requests()
        .into_iter()
        .filter(|r| r.json_rpc_method.is_none())
        .count();
    assert_eq!(
        pongs, 1,
        "the pong must reach the server while the stream holds the slot"
    );
}

#[test]
fn current_profile_pinned_exchange_still_counts_against_max_connections() {
    // One connection slot. While one gateway session's `initialize` stream
    // holds it, another gateway session's termination is pinned to the same
    // endpoint but belongs to no open stream, so it is shed.
    let weather = start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        ping_before_initialize_result: true,
        initialize_result_delay: Some(std::time::Duration::from_millis(1000)),
        tools: vec![McpToolFixture::new("get_weather")],
        ..McpMockConfig::default()
    });
    let calendar = start_session_backend("create_event");
    let yaml = with_weather_max_connections(&session_broker_yaml(&weather, &calendar, ""), &weather);
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let ending = initialize_gateway(proxy.addr());
    let raw = http_send(proxy.addr(), &tools_call(&ending, 3, "weather_get_weather"));
    assert_eq!(parse_status(&raw), 200, "the first session's call succeeds: {raw}");

    let holding = initialize_gateway(proxy.addr());
    let addr = proxy.addr().to_owned();
    let call = tools_call(&holding, 4, "weather_get_weather");
    let held = std::thread::spawn(move || http_send(&addr, &call));
    let second_pong = serde_json::json!("mock-ping-mock-mcp-session-2");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !weather
        .received_requests()
        .iter()
        .any(|r| r.json_rpc_method.is_none() && r.json_rpc_id.as_ref() == Some(&second_pong))
    {
        assert!(
            std::time::Instant::now() < deadline,
            "the held handshake's pong must reach the server"
        );
        std::thread::yield_now();
    }
    let raw = http_send(
        proxy.addr(),
        &format!("DELETE /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {ending}\r\nConnection: close\r\n\r\n"),
    );
    let call = held.join().unwrap();

    assert_eq!(parse_status(&raw), 204, "the gateway session ends: {raw}");
    assert_eq!(parse_status(&call), 200, "the held handshake completes: {call}");
    let terminations = weather
        .received_requests()
        .into_iter()
        .filter(|r| r.http_method == "DELETE")
        .count();
    assert_eq!(
        terminations, 0,
        "a pinned exchange outside the open stream must not take its slot"
    );
}

#[test]
fn current_profile_handshake_works_through_a_buffering_outbound_filter() {
    // `json_body` with a response operation buffers response bodies, so the
    // handshake reply is read whole instead of streamed.
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let extra = "outbound_filters:\n            - filter: json_body\n              content_types: [application/json]\n              request_extract:\n                - pointer: /method\n                  metadata: mcp.method\n              response_remove: [/unused]";
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, extra)).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let raw = http_send(proxy.addr(), &tools_call(&gateway, 6, "weather_get_weather"));

    assert_eq!(parse_status(&raw), 200, "tools/call should succeed: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body["result"]["content"][0]["text"], "mock result for get_weather",
        "a chain that buffers responses must still complete the handshake: {body}"
    );
    assert_eq!(weather.method_count("initialize"), 1, "one handshake");
}

#[cfg(feature = "policy-engine")]
#[test]
fn current_profile_cel_denies_cold_and_warm_calls_before_stateful_dispatch() {
    let weather = start_session_backend("radar");
    let calendar = start_session_backend("create_event");
    let dir = tempfile::tempdir().unwrap();
    let policy_path = write_stateful_policy(
        dir.path(),
        r#"routes:
  - tool: weather_radar
    args:
      marker: "str | omit"
    authorization:
      pre_invocation:
        - cel:
            expr: >-
              custom.mcp.method == 'tools/call' &&
              mcp.tool.name == 'radar' && mcp.tool.server_id == 'weather' &&
              subject.id == 'alice' && http.request_headers['x-tenant'] == 'north' &&
              args.limit == 3 && args.enabled == true && args.divisor / args.denominator > 0
"#,
    );
    let yaml = policy_stateful_broker_yaml(&weather, &calendar, &policy_path);
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let gateway = initialize_policy_gateway(proxy.addr(), "alice");

    let other_caller = http_send(
        proxy.addr(),
        &policy_tools_call(&gateway, 10, "bob", "north", serde_json::json!({})),
    );
    assert_eq!(parse_status(&other_caller), 404, "gateway session belongs to Alice");
    let delete =
        format!("DELETE /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {gateway}\r\nConnection: close\r\n\r\n");
    let other_delete = http_send(proxy.addr(), &ppe_request(&delete, "bob", None));
    assert_eq!(
        parse_status(&other_delete),
        404,
        "Bob cannot end Alice's gateway session"
    );
    let bad_credential = http_send(
        proxy.addr(),
        &policy_tools_call(&gateway, 11, "unknown", "north", serde_json::json!({})),
    );
    assert_eq!(parse_status(&bad_credential), 401, "invalid caller: {bad_credential}");
    assert!(weather.received_requests().is_empty(), "neither request may discover");

    // A false CEL result on a cold catalog may discover tools and establish a
    // backend session, but must not send the attempted invocation anywhere.
    let cold_denied = http_send(
        proxy.addr(),
        &policy_tools_call(
            &gateway,
            1,
            "alice",
            "south",
            serde_json::json!({
                "limit": 3,
                "enabled": true,
                "divisor": 4,
                "denominator": 2,
                "marker": "cold-denied-args"
            }),
        ),
    );
    assert_policy_denial(&cold_denied, 1);
    assert_eq!(weather.method_count("initialize"), 1, "cold discovery initializes once");
    assert_eq!(weather.method_count("notifications/initialized"), 1);
    assert_eq!(
        weather.method_count("tools/list"),
        1,
        "the cold call discovers the tool"
    );
    assert_eq!(weather.tool_call_count("radar"), 0, "CEL false must not dispatch");

    // A CEL evaluation error on the same verified caller also must not
    // dispatch arguments, even though discovery and the backend session are warm.
    let evaluation_error = http_send(
        proxy.addr(),
        &policy_tools_call(
            &gateway,
            2,
            "alice",
            "north",
            serde_json::json!({
                "limit": 3,
                "enabled": true,
                "divisor": 4,
                "denominator": 0,
                "marker": "alice-eval-args"
            }),
        ),
    );
    assert_policy_denial(&evaluation_error, 2);
    assert_eq!(weather.tool_call_count("radar"), 0, "CEL errors must not dispatch");

    let allowed_arguments = serde_json::json!({
        "limit": 3,
        "enabled": true,
        "divisor": 4,
        "denominator": 2,
        "marker": "alice-allowed-args"
    });
    let allowed = http_send(
        proxy.addr(),
        &policy_tools_call(&gateway, 3, "alice", "north", allowed_arguments.clone()),
    );
    assert_eq!(parse_status(&allowed), 200, "authorized stateful call: {allowed}");
    let allowed_body: serde_json::Value = serde_json::from_str(&parse_body(&allowed)).unwrap();
    assert_eq!(
        allowed_body["result"]["content"][0]["text"], "mock result for radar",
        "the authorized tool result must reach the client: {allowed_body}"
    );

    // A warm backend session must not bypass the false CEL decision.
    let warm_denied = http_send(
        proxy.addr(),
        &policy_tools_call(
            &gateway,
            4,
            "alice",
            "south",
            serde_json::json!({
                "limit": 3,
                "enabled": true,
                "divisor": 4,
                "denominator": 2,
                "marker": "warm-denied-args"
            }),
        ),
    );
    assert_policy_denial(&warm_denied, 4);
    assert_eq!(weather.tool_call_count("radar"), 1, "warm denial must not dispatch");

    let warm_allowed = http_send(
        proxy.addr(),
        &policy_tools_call(
            &gateway,
            5,
            "alice",
            "north",
            serde_json::json!({
                "limit": 3,
                "enabled": true,
                "divisor": 4,
                "denominator": 2,
                "marker": "alice-warm-args"
            }),
        ),
    );
    assert_eq!(parse_status(&warm_allowed), 200, "warm authorized call: {warm_allowed}");
    assert_eq!(weather.method_count("initialize"), 1, "warm calls reuse the session");
    assert_eq!(weather.method_count("tools/list"), 1, "warm calls reuse the catalog");
    assert_eq!(
        weather.tool_call_count("radar"),
        2,
        "only the two allowed calls dispatch"
    );

    let requests = weather.received_requests();
    assert!(
        requests
            .iter()
            .filter(|request| request.json_rpc_method.as_deref() != Some("tools/call"))
            .all(|request| !request
                .headers
                .iter()
                .any(|(name, _)| name.eq_ignore_ascii_case("authorization"))),
        "discovery and session setup must not receive the inbound bearer"
    );
    for marker in ["cold-denied-args", "alice-eval-args", "warm-denied-args"] {
        assert!(
            requests.iter().all(|request| !request.body.contains(marker)),
            "denied arguments {marker} must not reach discovery or session setup"
        );
    }
    let calls: Vec<_> = requests
        .iter()
        .filter(|request| request.json_rpc_method.as_deref() == Some("tools/call"))
        .collect();
    assert_eq!(calls.len(), 2, "only authorized calls reach the backend");
    let forwarded: Vec<_> = calls
        .iter()
        .map(|request| serde_json::from_str::<serde_json::Value>(&request.body).unwrap())
        .collect();
    assert_eq!(
        forwarded[0]["params"]["name"], "radar",
        "the prefix is removed for dispatch"
    );
    assert_eq!(forwarded[0]["params"]["arguments"]["limit"], allowed_arguments["limit"]);
    for invocation in forwarded {
        assert!(
            invocation["params"]["arguments"].get("marker").is_none(),
            "arguments omitted by PPE cannot reach the authorized target"
        );
    }

    let discovery_sessions = weather.session_ids_for("tools/list");
    let invocation_sessions = weather.session_ids_for("tools/call");
    assert_eq!(
        discovery_sessions,
        [Some("mock-mcp-session-1".to_owned())],
        "discovery must use the session created for the cold request"
    );
    assert_eq!(
        invocation_sessions,
        vec![discovery_sessions[0].clone(); 2],
        "both authorized calls must use the exact session that discovered the tool"
    );
}

#[cfg(feature = "policy-engine")]
#[test]
fn current_profile_no_applicable_cel_rule_preserves_stateful_dispatch() {
    let weather = start_session_backend("radar");
    let calendar = start_session_backend("create_event");
    let dir = tempfile::tempdir().unwrap();
    let policy_path = write_stateful_policy(dir.path(), "routes: []\n");
    let yaml =
        policy_stateful_broker_yaml(&weather, &calendar, &policy_path).replace("max_age_ms: 30000", "max_age_ms: 200");
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let gateway = initialize_policy_gateway(proxy.addr(), "alice");

    let arguments = serde_json::json!({"query": "status", "limit": 2});
    let raw = http_send(
        proxy.addr(),
        &policy_tools_call(&gateway, 1, "alice", "north", arguments.clone()),
    );

    assert_eq!(parse_status(&raw), 200, "no applicable CEL route: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(body["result"]["content"][0]["text"], "mock result for radar");
    assert_eq!(weather.method_count("tools/list"), 1);
    assert_eq!(
        weather.tool_call_count("radar"),
        1,
        "no matching rule must preserve forwarding"
    );
    let requests = weather.received_requests();
    let call = requests
        .iter()
        .find(|request| request.json_rpc_method.as_deref() == Some("tools/call"))
        .expect("the call must reach the discovered backend");
    let forwarded: serde_json::Value = serde_json::from_str(&call.body).unwrap();
    assert_eq!(forwarded["params"]["arguments"], arguments);
    assert_eq!(
        weather.session_ids_for("tools/list"),
        weather.session_ids_for("tools/call"),
        "the no-rule call must reuse its discovery session"
    );
    assert!(
        requests
            .iter()
            .filter(|request| request.json_rpc_method.as_deref() != Some("tools/call"))
            .all(|request| !request
                .headers
                .iter()
                .any(|(name, _)| name.eq_ignore_ascii_case("authorization"))),
        "the inbound bearer must not be forwarded during discovery"
    );

    weather.set_tools(vec![McpToolFixture::new("alerts")]);
    let bob_gateway = initialize_policy_gateway(proxy.addr(), "bob");
    let bob = http_send(
        proxy.addr(),
        &policy_tools_call(&bob_gateway, 2, "bob", "north", serde_json::json!({})),
    );
    let bob_body: serde_json::Value = serde_json::from_str(&parse_body(&bob)).unwrap();
    assert_eq!(
        bob_body["error"]["message"], "unknown tool",
        "Bob must discover his own catalog"
    );
    assert_eq!(weather.method_count("tools/list"), 2);
    assert_eq!(weather.sessions_minted(), 2);

    // Wait past Alice's max age. A successful refresh no longer offers radar.
    std::thread::sleep(std::time::Duration::from_millis(300));
    let expired = http_send(
        proxy.addr(),
        &policy_tools_call(&gateway, 3, "alice", "north", serde_json::json!({})),
    );
    let expired_body: serde_json::Value = serde_json::from_str(&parse_body(&expired)).unwrap();
    assert_eq!(expired_body["error"]["message"], "unknown tool");
    assert_eq!(weather.method_count("tools/list"), 3);
    assert_eq!(
        weather.tool_call_count("radar"),
        1,
        "removed tool must not be forwarded"
    );
}

#[test]
fn current_profile_discovery_follows_a_changed_tool_list() {
    let weather = start_session_backend("radar");
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&discovery_broker_yaml(&weather, &calendar)).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let first = listed_tools(proxy.addr(), &gateway);
    assert_eq!(
        first,
        ["weather_radar", "cal_create_event"],
        "the weather tools come from its tools/list, kept prefixed"
    );
    assert_eq!(
        weather.session_ids_for("tools/list"),
        vec![Some("mock-mcp-session-1".to_owned())],
        "discovery runs inside the caller's backend session"
    );
    assert_eq!(
        calendar.method_count("initialize"),
        0,
        "static servers are not contacted"
    );

    let raw = http_send(proxy.addr(), &tools_call(&gateway, 3, "weather_radar"));
    assert_eq!(parse_status(&raw), 200, "a discovered tool is callable: {raw}");
    assert!(parse_body(&raw).contains("mock result for radar"), "{raw}");
    assert_eq!(
        weather.session_ids_for("tools/call"),
        vec![Some("mock-mcp-session-1".to_owned())],
        "the call reuses the discovery session"
    );
    assert_eq!(weather.sessions_minted(), 1);

    weather.set_tools(vec![McpToolFixture::new("alerts")]);
    // Past max_age (200 ms), with no tools/list in between.
    std::thread::sleep(std::time::Duration::from_millis(300));

    let raw = http_send(proxy.addr(), &tools_call(&gateway, 4, "weather_radar"));
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body["error"]["message"], "unknown tool",
        "a call past max_age rediscovers the server first, and the removed tool is unknown: {body}"
    );
    assert_eq!(weather.tool_call_count("radar"), 1, "the removed tool is not forwarded");
    assert_eq!(
        weather.method_count("tools/list"),
        2,
        "the call refreshed the aged listing"
    );

    assert_eq!(
        listed_tools(proxy.addr(), &gateway),
        ["weather_alerts", "cal_create_event"],
        "the rediscovered listing replaces the server's tools"
    );
    assert_eq!(
        weather.method_count("tools/list"),
        2,
        "the refreshed listing is reused while fresh"
    );
}

#[test]
fn current_profile_discovery_outage_is_an_error_not_an_empty_list() {
    // The only server discovers its tools and nothing listens on its port.
    let proxy_port = free_port();
    let dead_port = free_port();
    let yaml = format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
clusters:
  - name: weather-mcp
    endpoints: ["127.0.0.1:{dead_port}"]
filter_chains:
  - name: main
    filters:
      - filter: mcp
        path: /mcp
        discovery: {{}}
        backend_sessions:
          handshake_timeout_ms: 2000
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
"#
    );
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/mcp",
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
            Some(&gateway),
        ),
    );

    assert_eq!(parse_status(&raw), 200, "a JSON-RPC error on the session: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body,
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 2,
            "error": {
                "code": -32603,
                "message": "tool discovery failed",
                // The chain answers the refused dial with 502, a rejection.
                "data": {"servers": [{"server": "weather", "reason": "rejected"}]},
            },
        }),
        "an outage must not read as an empty catalog"
    );
}

#[test]
fn current_profile_discovery_runs_on_the_backend_session_endpoint() {
    // Two replicas behind one cluster, each knowing only the sessions it
    // minted. Round-robin would move the exchanges after `initialize` to the
    // other replica, which rejects the unknown session.
    let replica_a = start_session_backend("radar");
    let replica_b = start_session_backend("radar");
    let calendar = start_session_backend("create_event");
    let yaml = with_weather_replicas(&discovery_broker_yaml(&replica_a, &calendar), &replica_a, &replica_b);
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let gateway = initialize_gateway(proxy.addr());

    assert_eq!(
        listed_tools(proxy.addr(), &gateway),
        ["weather_radar", "cal_create_event"],
        "discovery must list the tools of the session's replica"
    );
    let raw = http_send(proxy.addr(), &tools_call(&gateway, 3, "weather_radar"));
    assert_eq!(parse_status(&raw), 200, "a discovered tool is callable: {raw}");

    let (owner, other) = owner_and_other(&replica_a, &replica_b);
    assert_eq!(
        owner.method_count("notifications/initialized"),
        1,
        "notifications/initialized must reach the replica that minted the session"
    );
    // `max_age_ms` may expire before the call and refresh discovery, so
    // allow more than one listing as long as each runs in the session.
    let listings = owner.session_ids_for("tools/list");
    assert!(
        !listings.is_empty() && listings.iter().all(|id| id.as_deref() == Some("mock-mcp-session-1")),
        "discovery must run in the session on its replica"
    );
    assert_eq!(
        owner.tool_call_count("radar"),
        1,
        "the call must reach the session's replica"
    );
    assert_eq!(
        other.received_requests().len(),
        0,
        "nothing may reach the replica without the session"
    );
}

#[test]
fn current_profile_delete_terminates_backend_session_on_its_endpoint() {
    let replica_a = start_session_backend("get_weather");
    let replica_b = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let yaml = with_weather_replicas(&session_broker_yaml(&replica_a, &calendar, ""), &replica_a, &replica_b);
    let proxy = start_proxy(&Config::from_yaml(&yaml).unwrap());
    let gateway = initialize_gateway(proxy.addr());
    let raw = http_send(proxy.addr(), &tools_call(&gateway, 1, "weather_get_weather"));
    assert_eq!(parse_status(&raw), 200, "first call must succeed: {raw}");

    let raw = http_send(
        proxy.addr(),
        &format!("DELETE /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {gateway}\r\nConnection: close\r\n\r\n"),
    );

    assert_eq!(parse_status(&raw), 204, "gateway DELETE must succeed: {raw}");
    let (owner, other) = owner_and_other(&replica_a, &replica_b);
    let deletes: Vec<_> = owner
        .received_requests()
        .into_iter()
        .filter(|r| r.http_method == "DELETE")
        .collect();
    assert_eq!(
        deletes.len(),
        1,
        "the DELETE must reach the replica holding the session"
    );
    assert_eq!(
        deletes[0]
            .headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case("mcp-session-id"))
            .map(|(_, v)| v.as_str()),
        Some("mock-mcp-session-1"),
        "the DELETE must name the backend session"
    );
    assert_eq!(
        other.received_requests().len(),
        0,
        "nothing may reach the replica without the session"
    );
}

#[test]
fn current_profile_tools_call_without_gateway_session_is_rejected() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());

    let raw = http_send(
        proxy.addr(),
        &json_post("/mcp", &call_body(1, "weather_get_weather"), None),
    );

    assert_eq!(
        parse_status(&raw),
        400,
        "missing Mcp-Session-Id must be rejected: {raw}"
    );
    assert_eq!(
        weather.method_count("initialize"),
        0,
        "no backend handshake without a session"
    );
}

#[test]
fn current_profile_delete_terminates_backend_sessions() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());
    let gateway = initialize_gateway(proxy.addr());
    assert_eq!(
        parse_status(&http_send(
            proxy.addr(),
            &tools_call(&gateway, 1, "weather_get_weather")
        )),
        200
    );

    let raw = http_send(
        proxy.addr(),
        &format!("DELETE /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {gateway}\r\nConnection: close\r\n\r\n"),
    );

    assert_eq!(parse_status(&raw), 204, "gateway DELETE must succeed");
    let deletes: Vec<_> = weather
        .received_requests()
        .into_iter()
        .filter(|r| r.http_method == "DELETE")
        .collect();
    assert_eq!(deletes.len(), 1, "the backend session must be terminated");
}

#[test]
fn current_profile_never_issued_gateway_session_is_not_found() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());

    let raw = http_send(proxy.addr(), &tools_call("mcp-forged", 1, "weather_get_weather"));

    assert_eq!(parse_status(&raw), 404, "a never-issued id must be a 404: {raw}");
    assert_eq!(
        weather.method_count("initialize"),
        0,
        "a never-issued id must open no backend session"
    );
}

#[test]
fn current_profile_ended_gateway_session_is_not_found_until_reinitialized() {
    let weather = start_session_backend("get_weather");
    let calendar = start_session_backend("create_event");
    let proxy = start_proxy(&Config::from_yaml(&session_broker_yaml(&weather, &calendar, "")).unwrap());
    let gateway = initialize_gateway(proxy.addr());
    let delete =
        format!("DELETE /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {gateway}\r\nConnection: close\r\n\r\n");
    assert_eq!(
        parse_status(&http_send(proxy.addr(), &delete)),
        204,
        "DELETE must end the session"
    );

    let raw = http_send(proxy.addr(), &tools_call(&gateway, 1, "weather_get_weather"));
    assert_eq!(parse_status(&raw), 404, "an ended id must be a 404: {raw}");
    assert_eq!(
        weather.method_count("initialize"),
        0,
        "an ended id must open no backend session"
    );
    let get = format!("GET /mcp HTTP/1.1\r\nHost: localhost\r\nMcp-Session-Id: {gateway}\r\nConnection: close\r\n\r\n");
    assert_eq!(
        parse_status(&http_send(proxy.addr(), &get)),
        404,
        "a reconnecting GET with an ended id must be a 404"
    );
    let reinit =
        r#"{"jsonrpc":"2.0","id":3,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#;
    let raw = http_send(proxy.addr(), &json_post("/mcp", reinit, Some(&gateway)));
    assert_eq!(
        parse_status(&raw),
        404,
        "initialize carrying an ended id must be a 404: {raw}"
    );

    let fresh = initialize_gateway(proxy.addr());
    let raw = http_send(proxy.addr(), &tools_call(&fresh, 2, "weather_get_weather"));
    assert_eq!(
        parse_status(&raw),
        200,
        "a new initialize must issue a working id: {raw}"
    );
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(
        body["result"]["content"][0]["text"], "mock result for get_weather",
        "the fresh id's call must succeed at the backend: {raw}"
    );
    assert_eq!(
        weather.tool_call_count("get_weather"),
        1,
        "only the fresh id's call reaches the backend"
    );
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Start a session-enforcing MCP backend exposing one tool.
fn start_session_backend(tool: &str) -> McpMockServerGuard {
    start_mcp_mock_server_with_config(McpMockConfig {
        enforce_sessions: true,
        tools: vec![McpToolFixture::new(tool)],
        ..McpMockConfig::default()
    })
}

/// Broker config with `backend_sessions`; `extra` adds session settings.
fn session_broker_yaml(weather: &McpMockServerGuard, calendar: &McpMockServerGuard, extra: &str) -> String {
    let proxy_port = free_port();
    let extra = if extra.is_empty() {
        String::new()
    } else {
        format!("\n          {extra}")
    };
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
clusters:
  - name: weather-mcp
    endpoints: ["{weather}"]
  - name: calendar-mcp
    endpoints: ["{calendar}"]
filter_chains:
  - name: main
    filters:
      - filter: mcp
        path: /mcp
        backend_sessions:
          handshake_timeout_ms: 5000{extra}
        servers:
          - name: weather
            cluster: weather-mcp
            path: /mcp
            tool_prefix: "weather_"
            tools:
              - name: get_weather
          - name: calendar
            cluster: calendar-mcp
            path: /mcp
            tool_prefix: "cal_"
            tools:
              - name: create_event
      - filter: load_balancer
        clusters:
          - name: weather-mcp
          - name: calendar-mcp
insecure_options:
  allow_private_endpoints: true
"#,
        weather = weather.endpoint(),
        calendar = calendar.endpoint(),
    )
}

/// Write the verified fixture callers and CEL policy to a temporary PPE file.
#[cfg(feature = "policy-engine")]
fn write_stateful_policy(dir: &std::path::Path, routes: &str) -> std::path::PathBuf {
    const KEY_PREFIX: &str = "mcp-test-";

    let keys = ["alice", "bob"]
        .into_iter()
        .map(|caller| {
            let digest = openssl::sha::sha256(format!("{KEY_PREFIX}{caller}").as_bytes());
            let hash = digest
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<Vec<_>>()
                .join("");
            format!("  - hash: sha256:{hash}\n    user: {caller}\n")
        })
        .collect::<Vec<_>>()
        .join("");
    let keys_path = dir.join("keys.yaml");
    std::fs::write(&keys_path, format!("keys:\n{keys}")).unwrap();

    let policy_path = dir.join("policy.yaml");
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
    std::fs::write(dir.join("transport-policy.yaml"), policy).unwrap();
    std::fs::write(&policy_path, format!("global:\n  pdp: [{{kind: cel}}]\n{routes}")).unwrap();
    policy_path
}

/// Broker, classifier, and PPE configuration for stateful policy acceptance tests.
#[cfg(feature = "policy-engine")]
fn policy_stateful_broker_yaml(
    weather: &McpMockServerGuard,
    calendar: &McpMockServerGuard,
    policy_path: &std::path::Path,
) -> String {
    let proxy_port = free_port();
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
clusters:
  - name: weather-mcp
    endpoints: ["{weather}"]
  - name: calendar-mcp
    endpoints: ["{calendar}"]
filter_chains:
  - name: main
    filters:
      - filter: policy
        name: mcp-authn
        config_path: "{transport_policy_path}"
      - filter: mcp
        name: mcp-classify
        conditions:
          - when:
              methods: ["POST"]
      - filter: mcp
        name: mcp-broker
        path: /mcp
        phase: resolve
        discovery:
          max_age_ms: 30000
        backend_sessions:
          handshake_timeout_ms: 5000
          forward_headers: []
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
            tools:
              - name: create_event
      - filter: policy
        name: mcp-authz
        mode: authorize
        config_path: "{policy_path}"
        body_access: read_write
      - filter: mcp
        name: mcp-dispatch
        phase: dispatch
      - filter: load_balancer
        clusters:
          - name: weather-mcp
          - name: calendar-mcp
insecure_options:
  allow_private_endpoints: true
"#,
        policy_path = policy_path.display(),
        transport_policy_path = policy_path.with_file_name("transport-policy.yaml").display(),
        weather = weather.endpoint(),
        calendar = calendar.endpoint(),
    )
}

/// Add the authenticated caller and optional client context headers.
#[cfg(feature = "policy-engine")]
fn ppe_request(raw: &str, caller: &str, tenant: Option<&str>) -> String {
    let tenant_header = tenant.map_or_else(String::new, |tenant| format!("X-Tenant: {tenant}\r\n"));
    raw.replacen(
        "Host: localhost\r\n",
        &format!("Host: localhost\r\nAuthorization: Bearer mcp-test-{caller}\r\n{tenant_header}"),
        1,
    )
}

/// Initialize a gateway session as an authenticated fixture caller.
#[cfg(feature = "policy-engine")]
fn initialize_policy_gateway(addr: &str, caller: &str) -> String {
    let body =
        r#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#;
    let raw = http_send(addr, &ppe_request(&json_post("/mcp", body, None), caller, None));
    assert_eq!(parse_status(&raw), 200, "broker initialize should succeed: {raw}");
    parse_header(&raw, "mcp-session-id").expect("broker must issue a gateway session")
}

/// Build an authenticated `tools/call` to the discovered weather tool.
#[cfg(feature = "policy-engine")]
fn policy_tools_call(gateway: &str, id: u64, caller: &str, tenant: &str, arguments: serde_json::Value) -> String {
    let mut request = serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {"name": "weather_radar"}
    });
    request["params"]["arguments"] = arguments;
    let body = request.to_string();
    ppe_request(&json_post("/mcp", &body, Some(gateway)), caller, Some(tenant))
}

/// Assert a policy false result or CEL evaluation error uses PPE's deny response.
#[cfg(feature = "policy-engine")]
fn assert_policy_denial(raw: &str, id: u64) {
    assert_eq!(parse_status(raw), 200, "policy denial is a JSON-RPC response: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(raw)).unwrap();
    assert_eq!(body["id"], id, "the client request id must be preserved: {body}");
    assert_eq!(
        body["error"]["code"], -32001,
        "PPE must deny false and evaluation errors: {body}"
    );
}

/// [`session_broker_yaml`] with discovery on the weather server, rediscovered
/// after 200 ms.
fn discovery_broker_yaml(weather: &McpMockServerGuard, calendar: &McpMockServerGuard) -> String {
    session_broker_yaml(weather, calendar, "")
        .replace(
            "        backend_sessions:",
            "        discovery:\n          max_age_ms: 200\n        backend_sessions:",
        )
        .replace(
            "            tool_prefix: \"weather_\"\n            tools:\n              - name: get_weather",
            "            tool_prefix: \"weather_\"\n            discover: true",
        )
}

/// `yaml` with the weather cluster limited to one connection.
fn with_weather_max_connections(yaml: &str, weather: &McpMockServerGuard) -> String {
    yaml.replacen(
        &format!("endpoints: [\"{}\"]\n", weather.endpoint()),
        &format!("endpoints: [\"{}\"]\n    max_connections: 1\n", weather.endpoint()),
        1,
    )
}

/// `yaml` with the weather cluster served by two replicas, `a` and `b`.
fn with_weather_replicas(yaml: &str, a: &McpMockServerGuard, b: &McpMockServerGuard) -> String {
    yaml.replacen(
        &format!("endpoints: [\"{}\"]", a.endpoint()),
        &format!("endpoints: [\"{}\", \"{}\"]", a.endpoint(), b.endpoint()),
        1,
    )
}

/// `yaml` with an HTTP health check on the weather cluster. A probe of
/// `/healthz` passes on a mock answering every GET with 405; one marked
/// unhealthy after a single failure.
fn with_weather_health_check(yaml: &str) -> String {
    yaml.replacen(
        "  - name: calendar-mcp\n",
        "    health_check:\n      type: http\n      path: /healthz\n      expected_status: 405\n      \
         interval_ms: 1000\n      timeout_ms: 900\n      unhealthy_threshold: 1\n  - name: calendar-mcp\n",
        1,
    )
    .replace(
        "  allow_private_endpoints: true\n",
        "  allow_private_endpoints: true\n  allow_private_health_checks: true\n",
    )
}

/// `yaml` with the weather cluster addressed by a hostname that resolves to
/// `backend`'s loopback address.
fn with_weather_hostname(yaml: &str, backend: &McpMockServerGuard) -> String {
    let port = backend.endpoint().rsplit_once(':').unwrap().1.to_owned();
    yaml.replacen(
        &format!("endpoints: [\"{}\"]", backend.endpoint()),
        &format!("endpoints: [\"localhost:{port}\"]"),
        1,
    )
}

/// Wait until `backend` has received `count` health probes, so the probe
/// before the last one has been evaluated.
fn wait_for_probes(backend: &McpMockServerGuard, count: usize) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while backend
        .received_requests()
        .iter()
        .filter(|request| request.http_method == "GET")
        .count()
        < count
    {
        assert!(
            std::time::Instant::now() < deadline,
            "health checks never probed {}",
            backend.endpoint()
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// The replica that minted the only backend session, then the other one.
fn owner_and_other<'a>(
    a: &'a McpMockServerGuard,
    b: &'a McpMockServerGuard,
) -> (&'a McpMockServerGuard, &'a McpMockServerGuard) {
    assert_eq!(
        a.sessions_minted() + b.sessions_minted(),
        1,
        "exactly one backend session must exist"
    );
    if a.sessions_minted() == 1 { (a, b) } else { (b, a) }
}

/// The tool names a gateway session's `tools/list` returns.
fn listed_tools(addr: &str, gateway: &str) -> Vec<String> {
    let raw = http_send(
        addr,
        &json_post(
            "/mcp",
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
            Some(gateway),
        ),
    );
    assert_eq!(parse_status(&raw), 200, "tools/list should succeed: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    body["result"]["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("tools/list must return tools: {body}"))
        .iter()
        .map(|tool| tool["name"].as_str().unwrap().to_owned())
        .collect()
}

/// Assert `raw` answers call `id` with the broker's backend-session-expired
/// error instead of the backend's `404`.
fn assert_backend_session_expired(raw: &str, id: u64) {
    assert_eq!(parse_status(raw), 200, "a backend 404 must not reach the client: {raw}");
    let body: serde_json::Value = serde_json::from_str(&parse_body(raw)).unwrap();
    assert_eq!(body["id"], id, "client request id must be preserved: {body}");
    assert_eq!(
        body["error"]["code"], -32603,
        "backend session expiry must be -32603: {body}"
    );
    assert_eq!(
        body["error"]["data"],
        serde_json::json!({ "server": "weather", "reason": "session_expired" }),
        "the error must name the server and the reason: {body}"
    );
}

/// Wait until a stopped mock no longer accepts connections on `endpoint`.
fn wait_until_refused(endpoint: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while std::net::TcpStream::connect(endpoint).is_ok() {
        assert!(
            std::time::Instant::now() < deadline,
            "stopped replica {endpoint} still accepts connections"
        );
        std::thread::yield_now();
    }
}

/// Initialize with the broker and return the gateway session id.
fn initialize_gateway(addr: &str) -> String {
    let body =
        r#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{}}}"#;
    let raw = http_send(addr, &json_post("/mcp", body, None));
    assert_eq!(parse_status(&raw), 200, "broker initialize should succeed: {raw}");
    parse_header(&raw, "mcp-session-id").expect("broker must issue a gateway session")
}

/// A `tools/call` on the gateway session.
fn tools_call(gateway: &str, id: u64, tool: &str) -> String {
    json_post("/mcp", &call_body(id, tool), Some(gateway))
}

/// Serialize a `tools/call` body.
fn call_body(id: u64, tool: &str) -> String {
    format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"{tool}","arguments":{{}}}}}}"#)
}

/// Build a JSON POST with optional `Mcp-Session-Id`.
fn json_post(path: &str, body: &str, session: Option<&str>) -> String {
    let session = session.map_or_else(String::new, |s| format!("Mcp-Session-Id: {s}\r\n"));
    format!(
        "POST {path} HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         Accept: application/json, text/event-stream\r\n\
         MCP-Protocol-Version: 2025-03-26\r\n\
         {session}\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {body}",
        body.len(),
    )
}
