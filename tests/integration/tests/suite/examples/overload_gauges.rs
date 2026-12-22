// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Pressure sampling through the real AI gateway's metrics endpoint.

use std::{
    collections::HashMap,
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

use praxis_test_utils::{
    PraxisProcess, StatefulCapturingGuard, allow_loopback_endpoints, collect_responses, example_config_path, free_port,
    http_get, open_requests, patch_yaml, start_body_aware_backend, wait_for_tcp,
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn overload_gauges_example_pressure_rises_under_load_and_recovers() {
    let (backend, gate) = held_capturing_backend();
    let (port, admin) = (free_port(), free_port());
    let mut proxy = PraxisProcess::spawn(&example_yaml(port, admin, backend.port(), Some(true)), &addr(port));
    wait_for_tcp(&addr(admin));

    let idle = wait_for_pressure(admin, |pressure| pressure < 0.01);
    let requests = open_requests(&addr(port), "/pressure?case=admitted", 4);
    gate.wait_for_requests(4);
    let loaded = wait_for_pressure(admin, |pressure| pressure > 0.62);

    assert_eq!(
        http_get(&addr(port), "/pressure?case=rejected", None).0,
        503,
        "the configured four-request hard limit still applies"
    );
    gate.wait_for_requests(4);
    wait_for_pressure(admin, |pressure| pressure > loaded);
    gate.release();
    let report = collect_responses(requests);
    assert!(
        report.only(&[200]) && report.total() == 4,
        "gauges alone must admit every request within the hard limit: {report:?}\n{}",
        proxy.logs()
    );
    assert_forwarded_requests(&backend, "/pressure?case=admitted", 4);
    assert_eq!(
        http_get(&addr(port), "/pressure?case=admitted", None).0,
        200,
        "gauges alone must keep admitting requests after the busy batch completes"
    );
    assert_forwarded_requests(&backend, "/pressure?case=admitted", 5);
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

#[test]
fn overload_gauges_use_configured_startup_thresholds() {
    let (backend, gate) = held_capturing_backend();
    let (port, admin) = (free_port(), free_port());
    let yaml = example_yaml(port, admin, backend.port(), Some(true)).replace(
        "overload_gauges: true",
        "overload_gauges: true\n  overload_thresholds:\n    connections:\n      scaling: 0.5\n      saturation: 0.7",
    );
    let _proxy = PraxisProcess::spawn(&yaml, &addr(port));
    wait_for_tcp(&addr(admin));
    wait_for_pressure(admin, |pressure| pressure < 0.01);
    let requests = open_requests(&addr(port), "/pressure?case=thresholds", 3);
    gate.wait_for_requests(3);
    wait_for_pressure(admin, |pressure| pressure > 0.62);
    gate.release();
    let report = collect_responses(requests);
    assert!(report.only(&[200]) && report.total() == 3, "{report:?}");
    assert_forwarded_requests(&backend, "/pressure?case=thresholds", 3);
}

#[test]
#[cfg(target_os = "linux")]
fn overload_gauges_publish_heap_and_descriptor_inputs() {
    let backend = delayed_capturing_backend(Duration::ZERO);
    let (port, admin) = (free_port(), free_port());
    let yaml = example_yaml(port, admin, backend.port(), Some(true)).replace(
        "overload_gauges: true",
        "overload_gauges: true\n  max_memory_bytes: 1073741824\n  max_open_files: 4096",
    );
    let proxy = PraxisProcess::spawn(&yaml, &addr(port));
    let status = std::fs::read_to_string(format!("/proc/{}/status", proxy.pid())).unwrap();
    assert!(status.contains("RssAnon:"), "Linux must expose anonymous RSS");
    assert!(proxy.open_fds() > 0, "Linux must expose the gateway's descriptors");
    wait_for_tcp(&addr(admin));
    for resource in ["heap", "file_descriptors"] {
        wait_for_resource_pressure(admin, resource, |pressure| (0.0..=1.0).contains(&pressure));
    }
    assert_eq!(http_get(&addr(port), "/pressure?case=resources", None).0, 200);
    assert_forwarded_requests(&backend, "/pressure?case=resources", 1);
}

#[test]
fn enabled_gauges_warn_when_resource_caps_change_on_reload() {
    let backend = delayed_capturing_backend(Duration::ZERO);
    let (port, admin) = (free_port(), free_port());
    let yaml = example_yaml(port, admin, backend.port(), Some(true));
    let proxy = PraxisProcess::spawn(&yaml, &addr(port));
    wait_for_log(&proxy, "config file watcher started");
    wait_for_tcp(&addr(admin));
    wait_for_pressure(admin, |pressure| pressure < 0.01);
    proxy.write_config(&yaml.replace(
        "max_connections: 4",
        "max_connections: 8\n  max_memory_bytes: 1073741824",
    ));
    for setting in ["max_connections", "max_memory_bytes"] {
        wait_for_log(&proxy, &format!("runtime.{setting} changed; requires restart"));
    }
    wait_for_log(&proxy, "config reload complete");
    assert!(
        !scrape(admin)
            .lines()
            .any(|line| line.starts_with("praxis_overload_pressure{") && line.contains("resource=\"heap\"")),
        "adding a heap cap on reload must retain the startup sampler"
    );
    assert_eq!(http_get(&addr(port), "/pressure?case=caps", None).0, 200);
    assert_forwarded_requests(&backend, "/pressure?case=caps", 1);
}

#[test]
fn overload_settings_reload_warns_that_restart_is_required() {
    let backend = delayed_capturing_backend(Duration::ZERO);
    let (port, admin) = (free_port(), free_port());
    let yaml = example_yaml(port, admin, backend.port(), Some(false));
    let proxy = PraxisProcess::spawn(&yaml, &addr(port));
    wait_for_log(&proxy, "config file watcher started");
    let updated = yaml.replace(
        "overload_gauges: false",
        "overload_gauges: true\n  overload_thresholds:\n    connections:\n      scaling: 0.5\n      saturation: 0.9",
    );
    proxy.write_config(&updated);
    wait_for_log(&proxy, "runtime.overload_thresholds changed; requires restart");
    wait_for_log(&proxy, "config reload complete");

    let logs = proxy.logs();
    for setting in ["overload_gauges", "overload_thresholds"] {
        assert!(
            logs.contains(&format!("runtime.{setting} changed; requires restart")),
            "reload must explain that {setting} needs a restart:\n{logs}"
        );
    }
    assert_eq!(http_get(&addr(port), "/pressure?case=reloaded", None).0, 200);
    assert_no_pressure_samples(admin);
    assert_forwarded_requests(&backend, "/pressure?case=reloaded", 1);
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
    let backend = delayed_capturing_backend(Duration::ZERO);
    let (port, admin) = (free_port(), free_port());
    let _proxy = PraxisProcess::spawn(&example_yaml(port, admin, backend.port(), enabled), &addr(port));
    wait_for_tcp(&addr(admin));
    assert_eq!(
        http_get(&addr(port), "/pressure?case=disabled", None).0,
        200,
        "the gateway serves requests"
    );
    assert_no_pressure_samples(admin);
    assert_forwarded_requests(&backend, "/pressure?case=disabled", 1);
}

/// Observe several sampling intervals while ordinary gateway metrics remain available.
fn assert_no_pressure_samples(admin: u16) {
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

/// Capture forwarded requests while holding their responses open for `delay`.
fn delayed_capturing_backend(delay: Duration) -> StatefulCapturingGuard {
    start_body_aware_backend(move |_| {
        std::thread::sleep(delay);
        (200, "ok".to_owned())
    })
}

/// Release blocked backend workers on success and during assertion unwinding.
#[derive(Default)]
struct ResponseGate(Arc<(Mutex<GateState>, Condvar)>);

#[derive(Default)]
struct GateState {
    released: bool,
    received: usize,
}

impl ResponseGate {
    fn release(&self) {
        let (released, signal) = &*self.0;
        released.lock().unwrap().released = true;
        signal.notify_all();
    }

    fn wait_for_requests(&self, count: usize) {
        let (state, signal) = &*self.0;
        let (state, wait) = signal
            .wait_timeout_while(state.lock().unwrap(), Duration::from_secs(5), |state| {
                state.received < count
            })
            .unwrap();
        let received = state.received;
        drop(state);
        assert!(!wait.timed_out(), "backend received {received} of {count} requests");
        assert_eq!(received, count, "only admitted requests must reach the backend");
    }
}

impl Drop for ResponseGate {
    fn drop(&mut self) {
        self.release();
    }
}

/// Hold responses until explicitly released; bound the wait if the test stalls.
fn held_capturing_backend() -> (StatefulCapturingGuard, ResponseGate) {
    let gate = ResponseGate::default();
    let held = Arc::clone(&gate.0);
    let backend = start_body_aware_backend(move |_| {
        let (state, signal) = &*held;
        {
            let mut arrival = state.lock().unwrap();
            arrival.received += 1;
        }
        signal.notify_all();
        let (guard, wait) = signal
            .wait_timeout_while(state.lock().unwrap(), Duration::from_secs(30), |state| !state.released)
            .unwrap();
        drop(guard);
        assert!(!wait.timed_out(), "the test must release held backend responses");
        (200, "ok".to_owned())
    });
    (backend, gate)
}

/// Check every admitted request's method and target, including its query string.
fn assert_forwarded_requests(backend: &StatefulCapturingGuard, target: &str, count: usize) {
    let requests = backend.requests();
    assert_eq!(requests.len(), count, "only admitted requests must reach the backend");
    for request in requests {
        assert_eq!(request.method, "GET", "the HTTP method must be preserved");
        assert_eq!(request.uri, target, "the request target must be preserved");
    }
}

/// Wait for a watcher lifecycle event instead of relying on a fixed reload delay.
fn wait_for_log(proxy: &PraxisProcess, message: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let logs = proxy.logs();
        if logs.contains(message) {
            return;
        }
        assert!(Instant::now() < deadline, "missing log message {message:?}:\n{logs}");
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
    wait_for_resource_pressure(admin, "connections", accept)
}

/// Wait for a specific resource's pressure sample, allowing extra metric labels.
fn wait_for_resource_pressure(admin: u16, resource: &str, accept: impl Fn(f64) -> bool) -> f64 {
    let deadline = Instant::now() + Duration::from_secs(5);
    let resource_label = format!("resource=\"{resource}\"");
    loop {
        let body = scrape(admin);
        if let Some(pressure) = body.lines().find_map(|line| {
            let (labels, value) = line.strip_prefix("praxis_overload_pressure{")?.split_once("} ")?;
            if labels.split(',').any(|label| label == resource_label) {
                value.parse::<f64>().ok()
            } else {
                None
            }
        }) && accept(pressure)
        {
            return pressure;
        }
        assert!(Instant::now() < deadline, "{resource} pressure did not update:\n{body}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Loopback address for `port`.
fn addr(port: u16) -> String {
    format!("127.0.0.1:{port}")
}
