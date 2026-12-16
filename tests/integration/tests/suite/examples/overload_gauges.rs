// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Pressure sampling through the real AI gateway's metrics endpoint.

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use praxis_test_utils::{
    PraxisProcess, allow_loopback_endpoints, collect_responses, example_config_path, free_port, http_get,
    open_requests, patch_yaml, start_keepalive_backend, wait_for_tcp,
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn overload_gauges_example_pressure_rises_under_load_and_recovers() {
    let backend = start_keepalive_backend("ok", Duration::from_secs(4));
    let (port, admin) = (free_port(), free_port());
    let mut proxy = PraxisProcess::spawn(&example_yaml(port, admin, backend.port(), Some(true)), &addr(port));
    wait_for_tcp(&addr(admin));

    let idle = wait_for_pressure(admin, |pressure| pressure < 0.01);
    let requests = open_requests(&addr(port), "/", 4);
    let loaded = wait_for_pressure(admin, |pressure| pressure > idle + 0.1);

    assert_eq!(
        http_get(&addr(port), "/", None).0,
        503,
        "the configured four-request hard limit still applies"
    );
    let report = collect_responses(requests);
    assert!(
        report.only(&[200]) && report.total() == 4,
        "gauges alone must admit every request within the hard limit: {report:?}\n{}",
        proxy.logs()
    );
    let recovered = wait_for_pressure(admin, |pressure| pressure < loaded);
    assert!(
        recovered < loaded,
        "pressure falls again after requests complete: idle={idle}, loaded={loaded}, recovered={recovered}"
    );
    eprintln!("connection pressure: idle={idle}, loaded={loaded}, recovered={recovered}; responses={report:?}");
    assert!(
        proxy.terminate().success(),
        "the sampler allows a clean gateway shutdown"
    );
}

#[test]
fn overload_gauges_are_absent_when_omitted() {
    assert_pressure_disabled(None);
}

#[test]
fn overload_gauges_are_absent_when_false() {
    assert_pressure_disabled(Some(false));
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// Run the example on test ports with a small connection cap and optional gauges.
fn example_yaml(port: u16, admin: u16, backend: u16, enabled: Option<bool>) -> String {
    let yaml = std::fs::read_to_string(example_config_path("overload-gauges.yaml")).expect("read example");
    assert!(yaml.contains("overload_gauges: true"), "the example opts in to gauges");
    assert!(
        yaml.contains("max_connections: 1000"),
        "the example has a connection cap"
    );
    let ports = HashMap::from([("127.0.0.1:9901", admin), ("127.0.0.1:3000", backend)]);
    let yaml = allow_loopback_endpoints(&patch_yaml(&yaml, port, &ports));
    let setting = enabled.map_or_else(String::new, |value| format!("overload_gauges: {value}"));
    format!(
        "shutdown_timeout_secs: 1\n{}",
        yaml.replace("overload_gauges: true", &setting)
            .replace("max_connections: 1000", "max_connections: 4")
    )
}

/// Verify ordinary metrics still work with pressure sampling disabled.
fn assert_pressure_disabled(enabled: Option<bool>) {
    let backend = start_keepalive_backend("ok", Duration::ZERO);
    let (port, admin) = (free_port(), free_port());
    let _proxy = PraxisProcess::spawn(&example_yaml(port, admin, backend.port(), enabled), &addr(port));
    wait_for_tcp(&addr(admin));
    assert_eq!(http_get(&addr(port), "/", None).0, 200, "the gateway serves requests");

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let body = scrape(admin);
        assert!(
            body.lines().any(|line| line.starts_with("praxis_http_requests_total{")),
            "ordinary gateway metrics must remain available:\n{body}"
        );
        assert!(
            !body.lines().any(|line| line.starts_with("praxis_overload_pressure{")),
            "disabled gauges must publish no resource pressure samples:\n{body}"
        );
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Latest metrics scrape, requiring a working metrics endpoint.
fn scrape(admin: u16) -> String {
    let (status, body) = http_get(&addr(admin), "/metrics", None);
    assert_eq!(status, 200, "the gateway metrics endpoint must serve successfully");
    body
}

/// Wait for the connections pressure sample to satisfy `accept`.
fn wait_for_pressure(admin: u16, accept: impl Fn(f64) -> bool) -> f64 {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let body = scrape(admin);
        if let Some(pressure) = body.lines().find_map(|line| {
            let (labels, value) = line.strip_prefix("praxis_overload_pressure{")?.split_once("} ")?;
            if labels.split(',').any(|label| label == "resource=\"connections\"") {
                value.parse::<f64>().ok()
            } else {
                None
            }
        }) && accept(pressure)
        {
            return pressure;
        }
        assert!(
            Instant::now() < deadline,
            "connections pressure did not update:\n{body}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Loopback address for `port`.
fn addr(port: u16) -> String {
    format!("127.0.0.1:{port}")
}
