// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Simulator-backed environment integration tests.
//!
//! Proves the AI gateway can route OpenAI-compatible traffic
//! through generic `ext_proc` + `endpoint_selector` to an
//! `llm-d-inference-sim` container backend.

use praxis_test_utils::{
    free_port, json_post, parse_body, start_header_echo_backend, start_mock_routing_processor,
    start_mock_routing_processor_with_overwrite_reply_header, start_simulator,
};

const PREFILLER_HEADER: &str = "x-llm-d-prefiller-host-port";
const EPP_PREFILLER: &str = "10.42.0.15:8000";
const ENCODER_HEADER: &str = "x-llm-d-encoder-hosts-ports";
const EPP_ENCODER: &str = "10.42.0.25:8000";

// -----------------------------------------------------------------------------
// Proxy Helper
// -----------------------------------------------------------------------------

fn start_sim_proxy(proxy_port: u16, processor_port: u16) -> praxis_test_utils::ProxyGuard {
    let config_yaml = format!(
        r#"
insecure_options:
  allow_private_endpoints: true

clusters:
  - name: picker
    endpoints: ["127.0.0.1:{processor_port}"]
    http: {{version: h2}}

listeners:
  - name: sim-env
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [sim-chain]

filter_chains:
  - name: sim-chain
    filters:
      - filter: ext_proc
        cluster: picker
        message_timeout_ms: 5000
        lifecycle_timeout_ms: 10000
        status_on_error: 503
        processing_mode:
          request_body_mode: full_duplex_streamed
          response_header_mode: skip
      - filter: endpoint_selector
        source_header: x-gateway-destination-endpoint
        required: true
        status_on_required_failure: 503
        strip_header: true
"#
    );

    let config = praxis_core::config::Config::from_yaml(&config_yaml).expect("sim env config should parse");
    let subrequest_client = praxis_test_utils::test_subrequest_client();
    let registry = praxis_ai::build_full_registry(&subrequest_client);
    praxis_test_utils::start_proxy_with_registry(&config, &registry)
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn simulator_chat_completion_routes_through_praxis() {
    let sim = start_simulator();
    let proc_guard = start_mock_routing_processor(&sim.endpoint());
    let proxy_port = free_port();
    let _proxy = start_sim_proxy(proxy_port, proc_guard.port());

    let body = format!(
        r#"{{"model":"{}","messages":[{{"role":"user","content":"hello"}}],"max_tokens":5}}"#,
        sim.model()
    );
    let proxy_addr = format!("127.0.0.1:{proxy_port}");
    let raw = praxis_test_utils::http_send(&proxy_addr, &json_post("/v1/chat/completions", &body));
    let status = praxis_test_utils::parse_status(&raw);
    let response_body = parse_body(&raw);
    assert_eq!(status, 200, "chat completion should succeed through Praxis");
    assert!(
        !response_body.is_empty(),
        "simulator should return a non-empty response body"
    );

    let json: serde_json::Value = serde_json::from_str(&response_body)
        .unwrap_or_else(|e| panic!("response should be valid JSON: {e}\nbody: {response_body}"));
    assert_eq!(
        json.get("model").and_then(|v| v.as_str()),
        Some(sim.model()),
        "response model should match simulator model"
    );
}

#[test]
fn simulator_spoofed_destination_header_ignored() {
    let sim = start_simulator();
    let proc_guard = start_mock_routing_processor(&sim.endpoint());
    let proxy_port = free_port();
    let _proxy = start_sim_proxy(proxy_port, proc_guard.port());

    let body = format!(
        r#"{{"model":"{}","messages":[{{"role":"user","content":"spoof"}}],"max_tokens":5}}"#,
        sim.model()
    );
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\n\
         x-gateway-destination-endpoint: 10.99.99.99:9999\r\n\
         Content-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let proxy_addr = format!("127.0.0.1:{proxy_port}");
    let raw = praxis_test_utils::http_send(&proxy_addr, &request);
    let status = praxis_test_utils::parse_status(&raw);
    assert_eq!(
        status, 200,
        "spoofed destination header should be ignored; request should route to simulator"
    );
}

#[test]
fn epp_prefiller_header_reaches_selected_decode_backend() {
    let decode = start_header_echo_backend();
    let processor = start_mock_routing_processor_with_overwrite_reply_header(
        &format!("127.0.0.1:{}", decode.port()),
        (PREFILLER_HEADER, EPP_PREFILLER),
    );
    let proxy_port = free_port();
    let _proxy = start_sim_proxy(proxy_port, processor.port());

    let body = r#"{"model":"Qwen/Qwen3-0.6B","prompt":"P/D contract","max_tokens":1}"#;
    let request = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\n\
         {PREFILLER_HEADER}: 192.0.2.1:9999\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len(),
    );
    let raw = praxis_test_utils::http_send(&format!("127.0.0.1:{proxy_port}"), &request);

    assert_eq!(
        praxis_test_utils::parse_status(&raw),
        200,
        "the EPP-selected decode backend should respond"
    );
    let echoed = parse_body(&raw);
    let values: Vec<_> = echoed
        .lines()
        .filter_map(|line| line.split_once(':'))
        .filter(|(name, _)| name.trim().eq_ignore_ascii_case(PREFILLER_HEADER))
        .map(|(_, value)| value.trim())
        .collect();
    assert_eq!(
        values,
        [EPP_PREFILLER],
        "the selected decode backend must receive exactly the authoritative EPP prefiller address"
    );
}

#[test]
fn epp_encoder_header_reaches_selected_decode_backend() {
    let decode = start_header_echo_backend();
    let processor = start_mock_routing_processor_with_overwrite_reply_header(
        &format!("127.0.0.1:{}", decode.port()),
        (ENCODER_HEADER, EPP_ENCODER),
    );
    let proxy_port = free_port();
    let _proxy = start_sim_proxy(proxy_port, processor.port());

    let body = r#"{"model":"Qwen/Qwen3-0.6B","prompt":"Encode contract","max_tokens":1}"#;
    let request = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\n\
         {ENCODER_HEADER}: 192.0.2.1:9999\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len(),
    );
    let raw = praxis_test_utils::http_send(&format!("127.0.0.1:{proxy_port}"), &request);

    assert_eq!(
        praxis_test_utils::parse_status(&raw),
        200,
        "the EPP-selected decode backend should respond"
    );
    let echoed = parse_body(&raw);
    let values: Vec<_> = echoed
        .lines()
        .filter_map(|line| line.split_once(':'))
        .filter(|(name, _)| name.trim().eq_ignore_ascii_case(ENCODER_HEADER))
        .map(|(_, value)| value.trim())
        .collect();
    assert_eq!(
        values,
        [EPP_ENCODER],
        "the selected decode backend must receive exactly the authoritative EPP encoder address"
    );
}

#[test]
fn simulator_repeated_requests_no_crosstalk() {
    let sim = start_simulator();
    let proc_guard = start_mock_routing_processor(&sim.endpoint());
    let proxy_port = free_port();
    let _proxy = start_sim_proxy(proxy_port, proc_guard.port());

    let proxy_addr = format!("127.0.0.1:{proxy_port}");
    let baseline = proc_guard.stream_count();
    for i in 0..3 {
        let body = format!(
            r#"{{"model":"{}","messages":[{{"role":"user","content":"repeat {i}"}}],"max_tokens":5}}"#,
            sim.model()
        );
        let raw = praxis_test_utils::http_send(&proxy_addr, &json_post("/v1/chat/completions", &body));
        let status = praxis_test_utils::parse_status(&raw);
        assert_eq!(status, 200, "request {i} should succeed");
    }
    let streams = proc_guard.stream_count() - baseline;
    assert_eq!(
        streams, 3,
        "each request should use one Process stream (used {streams})"
    );
}

#[test]
fn simulator_health_endpoint_reachable() {
    let sim = start_simulator();
    let raw = praxis_test_utils::http_send(&sim.endpoint(), "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let status = praxis_test_utils::parse_status(&raw);
    assert_eq!(status, 200, "simulator health endpoint should return 200");
}

#[test]
fn simulator_metrics_endpoint_reachable() {
    let sim = start_simulator();
    let raw = praxis_test_utils::http_send(&sim.endpoint(), "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let status = praxis_test_utils::parse_status(&raw);
    let body = parse_body(&raw);

    assert_eq!(status, 200, "simulator metrics endpoint should return 200");
    assert!(!body.trim().is_empty(), "simulator metrics body should be non-empty");
}

#[test]
fn simulator_processor_failure_returns_status_on_error() {
    let sim = start_simulator();
    let unused_port = free_port();
    let proxy_port = free_port();
    let _proxy = start_sim_proxy(proxy_port, unused_port);

    let body = format!(
        r#"{{"model":"{}","messages":[{{"role":"user","content":"fail"}}],"max_tokens":5}}"#,
        sim.model()
    );
    let proxy_addr = format!("127.0.0.1:{proxy_port}");
    let raw = praxis_test_utils::http_send(&proxy_addr, &json_post("/v1/chat/completions", &body));
    let status = praxis_test_utils::parse_status(&raw);
    assert_eq!(status, 503, "processor failure should return status_on_error 503");
}
