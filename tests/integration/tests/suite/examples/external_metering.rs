// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Tests for the external metering example configuration.

use std::collections::HashMap;

use praxis_test_utils::{
    Backend, RoutedBackend, StatefulCapturingBackend, StatefulCapturingGuard, free_port, http_send,
    json_post_with_header, parse_body, parse_status, start_header_echo_backend,
};

// -----------------------------------------------------------------------------
// Config Parsing
// -----------------------------------------------------------------------------

#[test]
fn external_metering_config_parses() {
    let metering_port = free_port();
    let config = super::load_example_config(
        "external-metering.yaml",
        29800,
        HashMap::from([("127.0.0.1:3000", 29801_u16), ("127.0.0.1:9090", metering_port)]),
    );

    assert_eq!(config.listeners.len(), 1, "should have 1 listener");
}

// -----------------------------------------------------------------------------
// Balance Check — Access Granted
// -----------------------------------------------------------------------------

#[test]
fn external_metering_allows_request_when_balance_available() {
    let backend_guard = start_header_echo_backend();
    let backend_port = backend_guard.port();
    let proxy_port = free_port();

    let balance_body = r#"{"hasAccess": true, "balance": 9000.0}"#;
    let metering_port = RoutedBackend::new()
        .route("/api/v1/customers", 200, balance_body)
        .route("/api/v1/events", 204, "")
        .start();

    let config = super::load_example_config(
        "external-metering.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend_port), ("127.0.0.1:9090", metering_port)]),
    );

    let proxy = praxis_test_utils::start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: localhost\r\n\
         x-tenant-username: alice\r\n\
         x-tenant-group: engineering\r\n\
         Connection: close\r\n\r\n",
    );

    assert_eq!(parse_status(&raw), 200, "should proxy request when balance available");
}

// -----------------------------------------------------------------------------
// Fail-Closed — Metering Unavailable
// -----------------------------------------------------------------------------

#[test]
fn external_metering_rejects_when_fail_closed_and_metering_down() {
    let backend_guard = start_header_echo_backend();
    let backend_port = backend_guard.port();
    let proxy_port = free_port();

    // Point the metering cluster at a port with nothing listening
    let metering_port = free_port();

    let path = praxis_test_utils::example_config_path("external-metering.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap();
    let patched = praxis_test_utils::patch_yaml(
        &yaml,
        proxy_port,
        &HashMap::from([("127.0.0.1:3000", backend_port), ("127.0.0.1:9090", metering_port)]),
    )
    .replace("fail_open: true", "fail_open: false");
    let config = praxis_core::config::Config::from_yaml(&patched).unwrap();

    let proxy = praxis_test_utils::start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: localhost\r\n\
         x-tenant-username: alice\r\n\
         Connection: close\r\n\r\n",
    );

    assert_eq!(
        parse_status(&raw),
        503,
        "should reject with 503 when metering is unavailable and fail_open=false"
    );
    let body = parse_body(&raw);
    assert!(
        body.contains("metering system unavailable"),
        "rejection body should mention metering unavailable: {body}"
    );
}

// -----------------------------------------------------------------------------
// Identity Headers Stripped
// -----------------------------------------------------------------------------

#[test]
fn external_metering_strips_tenant_and_auth_headers() {
    let backend_guard = start_header_echo_backend();
    let backend_port = backend_guard.port();
    let proxy_port = free_port();

    let balance_body = r#"{"hasAccess": true, "balance": 9000.0}"#;
    let metering_port = RoutedBackend::new()
        .route("/api/v1/customers", 200, balance_body)
        .route("/api/v1/events", 204, "")
        .start();

    let config = super::load_example_config(
        "external-metering.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend_port), ("127.0.0.1:9090", metering_port)]),
    );

    let proxy = praxis_test_utils::start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: localhost\r\n\
         x-tenant-username: alice\r\n\
         x-tenant-group: engineering\r\n\
         x-tenant-organization-id: org-9\r\n\
         x-tenant-cost-center: cc-7\r\n\
         Authorization: Bearer sk-client-secret\r\n\
         x-api-key: client-key\r\n\
         Connection: close\r\n\r\n",
    );

    assert_eq!(parse_status(&raw), 200, "should proxy successfully");
    let body = parse_body(&raw);
    assert!(
        !body.contains("x-tenant-username"),
        "tenant header should be stripped from upstream: {body}"
    );
    assert!(!body.contains("x-tenant-organization-id") && !body.contains("org-9"));
    assert!(!body.contains("x-tenant-cost-center") && !body.contains("cc-7"));
    assert!(
        !body.contains("sk-client-secret"),
        "authorization should be stripped from upstream: {body}"
    );
    assert!(
        !body.contains("client-key"),
        "x-api-key should be stripped from upstream: {body}"
    );
}

// -----------------------------------------------------------------------------
// Usage CloudEvent — Provider and Reasoning Tokens
// -----------------------------------------------------------------------------

#[test]
fn external_metering_event_carries_provider_and_reasoning_tokens() {
    // Upstream returns an OpenAI-shaped JSON body with reasoning tokens, so
    // token_count writes token.reasoning for external_metering to read back.
    let usage_body = r#"{"id":"resp-1","object":"chat.completion","usage":{"prompt_tokens":10,"completion_tokens":90,"total_tokens":100,"completion_tokens_details":{"reasoning_tokens":64}}}"#;
    let backend_guard = Backend::status(200, usage_body)
        .header("Content-Type", "application/json")
        .start_with_shutdown();
    let backend_port = backend_guard.port();
    let proxy_port = free_port();

    // Metering mock: the balance check (GET) is answered first, then the
    // fire-and-forget usage report (POST /api/v1/events), whose body we
    // capture to inspect the emitted CloudEvent.
    let metering = StatefulCapturingBackend::new(vec![
        (200, r#"{"hasAccess": true, "balance": 9000.0}"#.to_owned()),
        (204, String::new()),
    ])
    .start_with_shutdown();
    let metering_port = metering.port();

    let config = super::load_example_config(
        "external-metering.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend_port), ("127.0.0.1:9090", metering_port)]),
    );

    let proxy = praxis_test_utils::start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: localhost\r\n\
         x-tenant-username: alice\r\n\
         x-tenant-group: engineering\r\n\
         x-tenant-organization-id: org-9\r\n\
         x-tenant-cost-center: cc-7\r\n\
         Content-Type: application/json\r\n\
         Content-Length: 2\r\n\
         Connection: close\r\n\r\n{}",
    );
    assert_eq!(
        parse_status(&raw),
        200,
        "request should be proxied when balance is available"
    );

    let event = wait_for_usage_event(&metering);
    let json: serde_json::Value = serde_json::from_str(&event).expect("usage event body should be valid JSON");

    assert_eq!(json["type"], "inference.tokens.used", "should be a usage event");
    assert_eq!(json["subject"], "alice");
    assert_eq!(
        json["data"]["provider"], "openai",
        "the configured provider must appear on the ext-proc data path where cluster_name() is None"
    );
    assert_eq!(
        json["data"]["reasoning_tokens"], 64,
        "reasoning tokens published by token_count must reach the usage CloudEvent"
    );
    assert_eq!(json["data"]["completion_tokens"], 90);
    assert_eq!(json["data"]["prompt_tokens"], 10);
    assert_eq!(json["data"]["user"], "alice");
    assert_eq!(json["data"]["organization_id"], "org-9");
    assert_eq!(json["data"]["cost_center"], "cc-7");
}

/// Poll the metering mock until the fire-and-forget usage report POST
/// arrives, returning its body. Panics if it does not arrive in time.
pub(super) fn wait_for_usage_event(metering: &StatefulCapturingGuard) -> String {
    for _ in 0..50 {
        if let Some(req) = metering
            .requests()
            .into_iter()
            .find(|r| r.method == "POST" && r.uri.ends_with("/api/v1/events"))
        {
            return req.body;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    panic!("metering usage report POST was not received within 5s");
}

// -----------------------------------------------------------------------------
// No Identity — Metering Skipped
// -----------------------------------------------------------------------------

#[test]
fn external_metering_skips_when_no_identity() {
    let backend_guard = start_header_echo_backend();
    let backend_port = backend_guard.port();
    let proxy_port = free_port();

    // No metering mock needed — filter skips entirely without identity
    let metering_port = free_port();

    let config = super::load_example_config(
        "external-metering.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend_port), ("127.0.0.1:9090", metering_port)]),
    );

    let proxy = praxis_test_utils::start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        "GET / HTTP/1.1\r\n\
         Host: localhost\r\n\
         Connection: close\r\n\r\n",
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "should proxy without metering when no identity headers"
    );
}

// -----------------------------------------------------------------------------
// Provider-Resolved Model
// -----------------------------------------------------------------------------

#[test]
fn external_metering_uses_client_model_resolved_by_model_to_provider() {
    let backend = StatefulCapturingBackend::new(vec![(200, r#"{"ok":true}"#.to_owned())]).start_with_shutdown();
    let metering = StatefulCapturingBackend::new(vec![
        (200, r#"{"hasAccess": true, "balance": 9000.0}"#.to_owned()),
        (204, String::new()),
    ])
    .start_with_shutdown();
    let proxy_port = free_port();
    let yaml = format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: external_metering
        cluster: metering
        path: /billing/
        outbound_chain:
          name: billing-outbound
          filters:
            - filter: credential_injection
              clusters:
                - name: metering
                  header: x-billing-auth
                  value: example-key
        feature_key: "inference-tokens"
        source: "ai-gateway"
        provider: "vertex"
        fail_open: false
        identity_header_prefix: "x-tenant-"
      - filter: model_to_provider
        models:
          - model: claude-sonnet-4-5
            upstream: backend
            target_model: claude-sonnet-4-5@20250929
            paths: [/v1/messages]
      - filter: load_balancer
        clusters:
          - name: backend
            endpoints:
              - "127.0.0.1:{backend_port}"
clusters:
  - name: metering
    endpoints: ["127.0.0.1:{metering_port}"]

insecure_options:
  allow_private_endpoints: true
"#,
        metering_port = metering.port(),
        backend_port = backend.port(),
    );
    let config = praxis_core::config::Config::from_yaml(&yaml).unwrap();

    let proxy = praxis_test_utils::start_proxy(&config);
    let raw = http_send(
        proxy.addr(),
        &json_post_with_header(
            "/v1/messages",
            r#"{"model":"claude-sonnet-4-5","messages":[]}"#,
            "x-tenant-username: alice",
        ),
    );
    assert_eq!(parse_status(&raw), 200, "metered request should be proxied");
    let forwarded = backend.requests();
    assert_eq!(forwarded.len(), 1, "the metered request must reach its provider once");
    let body: serde_json::Value = serde_json::from_str(&forwarded[0].body).expect("provider body must be JSON");
    assert_eq!(
        body["model"], "claude-sonnet-4-5@20250929",
        "the provider must receive the rewritten target"
    );

    let balance = metering
        .requests()
        .into_iter()
        .find(|r| r.method == "GET")
        .expect("the balance check should reach the metering service");
    assert!(
        balance.uri.ends_with("?model=claude-sonnet-4-5"),
        "the balance check should name the client model, not the provider target: {}",
        balance.uri
    );
    let event = wait_for_usage_event(&metering);
    let calls = metering.requests();
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls[0].uri,
        "/billing/api/v1/customers/alice/entitlements/inference-tokens/value?model=claude-sonnet-4-5"
    );
    assert_eq!(calls[1].uri, "/billing/api/v1/events");
    assert!(calls.iter().all(|request| {
        request
            .headers
            .to_ascii_lowercase()
            .contains("x-billing-auth: example-key")
    }));
    let json: serde_json::Value = serde_json::from_str(&event).expect("usage event body should be valid JSON");
    assert_eq!(
        json["data"]["model"], "claude-sonnet-4-5",
        "usage should be reported against the client model"
    );
}

/// Make one metered request. A negative balance returns 429 and an
/// unavailable verdict returns 503, so neither outcome needs an inference backend.
fn probe_billing(clusters: &str, outbound: &str, insecure: &str) -> u16 {
    let port = free_port();
    let yaml = format!(
        r#"
listeners:
  - name: main
    address: "127.0.0.1:{port}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: external_metering
        cluster: billing
        default_username: alice
        fail_open: false
{outbound}
clusters:
{clusters}
insecure_options: {insecure}
"#
    );
    let config = praxis_core::config::Config::from_yaml(&yaml).unwrap();
    let proxy = praxis_test_utils::start_proxy(&config);
    let response = http_send(
        proxy.addr(),
        "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    parse_status(&response)
}

#[test]
fn external_metering_requires_cluster_client_certificate() {
    let certificates = praxis_test_utils::TestCertificates::generate();
    let client = certificates.generate_client_cert();
    let metering = praxis_test_utils::start_mtls_backend(&certificates, r#"{"hasAccess":false}"#);
    let credential = format!(
        "\n      client_cert:\n        cert_path: {}\n        key_path: {}",
        client.cert_path.display(),
        client.key_path.display()
    );
    for (client_certificate, expected) in [(credential.as_str(), 429), ("", 503)] {
        let clusters = format!(
            r#"  - name: billing
    endpoints: ["127.0.0.1:{metering}"]
    tls:
      sni: localhost
      ca:
        ca_path: {}{client_certificate}"#,
            certificates.ca_cert_path.display()
        );
        assert_eq!(
            probe_billing(&clusters, "", "{allow_private_endpoints: true}"),
            expected
        );
    }
}

#[test]
fn external_metering_private_hostname_follows_cluster_policy() {
    let metering = Backend::status(200, r#"{"hasAccess":false}"#).start();
    let clusters = format!("  - name: billing\n    endpoints: ['localhost:{metering}']");
    assert_eq!(probe_billing(&clusters, "", "{allow_private_endpoints: true}"), 503);
    assert_eq!(
        probe_billing(
            &clusters,
            "",
            "{allow_private_endpoints: true, allow_private_upstreams: true}"
        ),
        429
    );
}

#[test]
fn external_metering_outbound_chain_cannot_switch_clusters() {
    let billing = StatefulCapturingBackend::new(vec![(200, r#"{"hasAccess":false}"#.to_owned())]).start_with_shutdown();
    let other = StatefulCapturingBackend::new(vec![(200, r#"{"hasAccess":true}"#.to_owned())]).start_with_shutdown();
    let clusters = format!(
        r#"  - name: billing
    endpoints: ["127.0.0.1:{}"]
  - name: other
    endpoints: ["127.0.0.1:{}"]"#,
        billing.port(),
        other.port()
    );
    let outbound = r#"        outbound_chain:
          name: billing-outbound
          filters:
            - filter: router
              routes:
                - path_prefix: /
                  cluster: other"#;
    assert_eq!(
        probe_billing(&clusters, outbound, "{allow_private_endpoints: true}"),
        503
    );
    assert!(other.requests().is_empty());
}
