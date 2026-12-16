// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Tests for the OpenTelemetry trace export example configuration.
//!
//! The example enables `telemetry.otlp_endpoint`. The in-process harness
//! does not call `init_tracing`, so no exporter runtime is created here and
//! no collector needs to run; these tests cover configuration parsing and
//! that a configured telemetry section does not disturb request serving.
//! End-to-end export against an OTLP receiver is covered by the SDK
//! integration test that runs the real binary.

use std::collections::HashMap;

use praxis_test_utils::{free_port, http_send, parse_status, start_backend_with_shutdown, start_proxy};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn telemetry_otlp_config_parses_and_sets_endpoint() {
    let backend_port_guard = start_backend_with_shutdown("ok");
    let backend_port = backend_port_guard.port();
    let proxy_port = free_port();
    let config = super::load_example_config(
        "telemetry-otlp.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend_port)]),
    );

    let endpoint = config.telemetry.otlp_endpoint.as_deref().expect("otlp_endpoint");
    assert!(
        endpoint.contains("4317"),
        "expected the collector endpoint to survive port patching, got {endpoint}"
    );
    assert_eq!(config.telemetry.service_name.as_deref(), Some("praxis-ai"));
    assert_eq!(config.telemetry.environment.as_deref(), Some("example"));
    assert_eq!(config.telemetry.batch_interval_secs, Some(2));
}

#[test]
fn telemetry_otlp_proxies_requests_with_telemetry_configured() {
    let backend_port_guard = start_backend_with_shutdown("ok");
    let backend_port = backend_port_guard.port();
    let proxy_port = free_port();
    let config = super::load_example_config(
        "telemetry-otlp.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend_port)]),
    );
    let _proxy = start_proxy(&config);

    let raw = http_send(
        &format!("127.0.0.1:{proxy_port}"),
        "GET /anything HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    let status = parse_status(&raw);
    assert!(status == 200 || status == 404, "unexpected status {status}: {raw}");
}
