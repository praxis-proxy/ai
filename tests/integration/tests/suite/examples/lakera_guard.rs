// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional integration tests for the `lakera-guard` example config.

use std::collections::HashMap;

use praxis_test_utils::{
    example_config_path, free_port, http_send, parse_status, patch_yaml, start_backend_with_shutdown, start_proxy,
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn lakera_guard_rejects_flagged() {
    let (mock_lakera_port, _lakera_guard) = start_mock_lakera(true);
    let backend_guard = start_backend_with_shutdown("upstream ok");
    let proxy_port = free_port();

    let config = load_lakera_config(proxy_port, mock_lakera_port, backend_guard.port(), "");
    let proxy = start_proxy(&config);

    let payload = r#"{"model":"test","messages":[{"role":"user","content":"bad"}]}"#;
    let raw = http_send(
        proxy.addr(),
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
             Host: localhost\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {payload}",
            payload.len()
        ),
    );

    assert_eq!(parse_status(&raw), 403, "flagged request should be rejected with 403");
}

#[test]
fn lakera_guard_passes_clean() {
    let (mock_lakera_port, _lakera_guard) = start_mock_lakera(false);
    let backend_guard = start_backend_with_shutdown("upstream ok");
    let proxy_port = free_port();

    let config = load_lakera_config(proxy_port, mock_lakera_port, backend_guard.port(), "");
    let proxy = start_proxy(&config);

    let payload = r#"{"model":"test","messages":[{"role":"user","content":"hello"}]}"#;
    let raw = http_send(
        proxy.addr(),
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
             Host: localhost\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {payload}",
            payload.len()
        ),
    );

    assert_eq!(parse_status(&raw), 200, "clean request should return 200 from upstream");
    assert!(
        raw.contains("upstream ok"),
        "clean request should receive upstream body"
    );
}

#[test]
fn lakera_guard_get_bypasses_callout() {
    // The example scopes the callout to `methods: [POST]`, so a GET must
    // reach the upstream without a callout — even when Lakera would flag it.
    let (mock_lakera_port, _lakera_guard) = start_mock_lakera(true);
    let backend_guard = start_backend_with_shutdown("upstream ok");
    let proxy_port = free_port();

    let config = load_lakera_config(proxy_port, mock_lakera_port, backend_guard.port(), "");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        "GET /v1/models HTTP/1.1\r\n\
         Host: localhost\r\n\
         Connection: close\r\n\r\n",
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "GET should bypass the POST-scoped callout and reach upstream"
    );
    assert!(raw.contains("upstream ok"), "GET should receive the upstream body");
}

#[test]
fn lakera_guard_cluster_presents_client_certificate() {
    use praxis_test_utils::{TestCertificates, start_mtls_backend};

    let certificates = TestCertificates::generate();
    let client = certificates.generate_client_cert();
    let policy = start_mtls_backend(&certificates, r#"{"flagged":false}"#);
    let backend = start_backend_with_shutdown("upstream ok");
    let tls = format!(
        "    tls:\n      sni: localhost\n      ca: {{ ca_path: '{}' }}",
        certificates.ca_cert_path.display()
    );
    let authenticated = format!(
        "{tls}\n      client_cert: {{ cert_path: '{}', key_path: '{}' }}",
        client.cert_path.display(),
        client.key_path.display()
    );
    for (settings, expected) in [(&tls, 403), (&authenticated, 200)] {
        let config = load_lakera_config(free_port(), policy, backend.port(), settings);
        let proxy = start_proxy(&config);
        let response = http_send(
            proxy.addr(),
            "POST / HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"messages\":[]}",
        );
        assert_eq!(parse_status(&response), expected, "{response}");
    }
}

#[test]
fn lakera_guard_uses_cluster_address_policy() {
    let (port, _guard) = start_mock_lakera(false);
    for (host, allow_literals, allow_hostnames, trusted, expected) in [
        ("127.0.0.1", false, false, "[]", None),
        ("localhost", true, false, "[]", Some(403)),
        ("localhost", true, true, "[]", Some(200)),
        // Scoped trust permits RFC 1918 and ULA addresses. Loopback still requires the global opt-in.
        ("localhost", true, false, "[localhost]", Some(403)),
    ] {
        let proxy_port = free_port();
        let yaml = format!(
            r#"
insecure_options:
  allow_private_endpoints: {allow_literals}
  allow_private_upstreams: {allow_hostnames}
listeners:
  - name: web
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [check]
clusters:
  - name: policy
    endpoints: ["{host}:{port}"]
    trusted_private_endpoints: {trusted}
filter_chains:
  - name: check
    filters:
      - filter: http_callout
        target: {{ cluster: policy }}
        request: {{ phase: request_headers }}
      - filter: static_response
        status: 200
        body: passed
"#
        );
        let config = praxis_core::config::Config::from_yaml(&yaml);
        if let Some(expected) = expected {
            let proxy = start_proxy(&config.expect("valid cluster configuration"));
            let raw = http_send(
                proxy.addr(),
                "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            );
            assert_eq!(parse_status(&raw), expected, "address policy case for {host}");
        } else {
            assert!(config.unwrap_err().to_string().contains("allow_private_endpoints"));
        }
    }
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// Load and patch the Lakera Guard example config.
fn load_lakera_config(proxy_port: u16, lakera_port: u16, backend_port: u16, tls: &str) -> praxis_core::config::Config {
    let path = example_config_path("lakera-guard.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));

    let yaml = yaml
        .replace("api.lakera.ai:443", &format!("127.0.0.1:{lakera_port}"))
        .replace("    tls: { sni: api.lakera.ai }", tls)
        .replace("env_var: LAKERA_API_KEY", "value: test-key");

    let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3000", backend_port)]));
    praxis_core::config::Config::from_yaml(&patched).unwrap_or_else(|e| panic!("parse lakera-guard.yaml: {e}"))
}

/// Start a mock Lakera Guard backend that returns a fixed response.
///
/// Returns `(port, guard)`. The guard keeps the backend alive.
fn start_mock_lakera(flagged: bool) -> (u16, praxis_test_utils::net::backend::BackendGuard) {
    let body = if flagged {
        r#"{"flagged":true}"#
    } else {
        r#"{"flagged":false}"#
    };
    let guard = start_backend_with_shutdown(body);
    let port = guard.port();
    (port, guard)
}
