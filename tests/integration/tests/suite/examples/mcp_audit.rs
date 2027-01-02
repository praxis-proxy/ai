// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! MCP audit example tests.
//!
//! Audit events are log output, so these run the real `praxis-ai` binary and
//! read its captured logs.

use std::{collections::HashMap, time::Duration};

use praxis_test_utils::{
    PraxisProcess, allow_loopback_endpoints, example_config_path, free_port, http_send, parse_status, patch_yaml,
    start_backend_with_shutdown, start_slow_backend,
};

const TOOLS_CALL: &str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_weather"}}"#;
const MISSING_NAME: &str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{}}"#;
const TOOLS_LIST: &str = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#;

#[test]
fn mcp_audit_example_records_every_outcome_with_the_verified_tenant() {
    let backend = start_backend_with_shutdown("ok");
    let identity = "x-auth-tenant: tenant-a\r\nx-auth-user: alice\r\nx-tenant-id: spoofed\r\n";
    let (statuses, events) = run(
        str::to_owned,
        backend.port(),
        &[(identity, TOOLS_CALL), (identity, TOOLS_LIST), (identity, MISSING_NAME)],
    );

    assert_eq!((statuses[0], statuses[1]), (200, 200));
    assert_eq!(events.len(), 3, "one event per request: {events:#?}");
    for (event, name) in events.iter().zip(["completed", "initiated", "rejected"]) {
        assert!(event.contains(&format!("mcp.call.{name}")), "expected {name}: {event}");
        assert!(event.contains("tenant-a"), "verified tenant missing: {event}");
        assert!(!event.contains("spoofed"), "unverified tenant recorded: {event}");
    }
}

#[test]
fn mcp_audit_omits_tenant_without_a_verified_owner() {
    let backend = start_backend_with_shutdown("ok");
    let (_, events) = run(
        without_state_owner,
        backend.port(),
        &[("x-tenant-id: spoofed\r\n", TOOLS_CALL)],
    );
    assert_eq!(events.len(), 1, "one event: {events:#?}");
    assert!(!events[0].contains("tenant"), "tenant must be omitted: {}", events[0]);
}

#[test]
fn mcp_audit_records_unreachable_upstream() {
    let (statuses, events) = run(without_state_owner, free_port(), &[("", TOOLS_CALL)]);
    assert_gateway_failure(statuses[0], &events);
}

#[test]
fn mcp_audit_records_response_denied_by_a_later_filter() {
    // Response hooks run in reverse, so `timeout` turns the backend's 200 into
    // a 504 before `mcp` sees it.
    let backend = start_slow_backend("ok", Duration::from_millis(300));
    let deny = |yaml: &str| {
        without_state_owner(yaml).replacen(
            "      - filter: router\n",
            "      - filter: timeout\n        timeout_ms: 50\n\n      - filter: router\n",
            1,
        )
    };
    let (statuses, events) = run(deny, backend, &[("", TOOLS_CALL)]);
    assert_eq!(statuses[0], 504, "the client receives the denial");
    assert_gateway_failure(statuses[0], &events);
}

/// Assert exactly one terminal event carrying the client's status.
fn assert_gateway_failure(status: u16, events: &[String]) {
    assert!(status >= 500, "expected a gateway failure, got {status}");
    assert_eq!(events.len(), 1, "one terminal event: {events:#?}");
    assert!(events[0].contains("mcp.call.completed"), "{}", events[0]);
    assert!(events[0].contains("mcp-server"), "cluster missing: {}", events[0]);
    assert!(
        events[0].contains("mcp_gateway_status") && events[0].contains(&status.to_string()),
        "client status missing: {}",
        events[0]
    );
    assert!(!events[0].contains("mcp_upstream_status"), "{}", events[0]);
}

/// Remove the `state_owner` entry from the example.
fn without_state_owner(yaml: &str) -> String {
    let (before, entry) = yaml
        .split_once("      - filter: state_owner\n")
        .expect("state_owner entry");
    let (_, after) = entry.split_once("      - filter: mcp\n").expect("mcp entry");
    format!("{before}      - filter: mcp\n{after}")
}

/// Run the example, edited by `edit`, against `backend`. Sends each
/// `(headers, body)` in turn and returns the statuses and audit log lines.
fn run(edit: impl FnOnce(&str) -> String, backend: u16, requests: &[(&str, &str)]) -> (Vec<u16>, Vec<String>) {
    let port = free_port();
    let yaml = std::fs::read_to_string(example_config_path("mcp-audit.yaml")).expect("read example");
    let yaml = patch_yaml(&yaml, port, &HashMap::from([("127.0.0.1:3000", backend)]));
    let addr = format!("127.0.0.1:{port}");
    let mut proxy = PraxisProcess::spawn(&edit(&allow_loopback_endpoints(&yaml)), &addr);
    let statuses = requests
        .iter()
        .map(|(headers, body)| {
            let request = format!(
                "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{headers}\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            parse_status(&http_send(&addr, &request))
        })
        .collect();
    proxy.terminate();
    let events = proxy
        .logs()
        .lines()
        .filter(|line| line.contains("praxis_ai::mcp_audit"))
        .map(str::to_owned)
        .collect();
    (statuses, events)
}
