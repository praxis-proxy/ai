// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! HTTP/gRPC coverage for model admission, guardrails, routing and EPP.

use praxis_test_utils::start_mock_endpoint_picker_processor;

use super::*;

#[test]
fn semantic_pipeline_authorizes_selected_model_before_pool_specific_epp() {
    let fixture = Fixture::new();
    let small = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", fixture.small.port()));
    let reasoning = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", fixture.reasoning.port()));
    let rails = StatefulCapturingBackend::new(vec![
        (200, r#"{"status":"modified","content":"masked"}"#.into()),
        (200, r#"{"status":"passed","content":"private-marker-513"}"#.into()),
        (200, r#"{"status":"blocked","content":"private-marker-513"}"#.into()),
    ])
    .start_with_shutdown();
    let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
    yaml["runtime"]["work_stealing"] = true.into();
    yaml["insecure_options"]["allow_private_upstreams"] = true.into();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    // Screening is listed after the authorization witness and runs in that phase,
    // rather than jumping ahead of authorization during body pre-read.
    let route = filters
        .iter()
        .position(|filter| filter["filter"] == "intelligent_route")
        .unwrap();
    filters.insert(route, serde_yaml::from_str(&format!("filter: ai_guardrails\ndefer_request_processing: true\nprovider:\n  type: nemo\n  endpoint: http://127.0.0.1:{}/v1/checks", rails.port())).unwrap());
    filters.insert(0, serde_yaml::from_str("filter: ai_operation").unwrap());
    // The published model selects a pool first. Each EPP is administratively bound
    // to that pool; untrusted request stamps were replaced by model_selection.
    filters.pop(); // EPP + endpoint_selector replace ordinary load balancing here.
    for (model, port) in [("small-model", small.port()), ("reasoning-model", reasoning.port())] {
        filters.push(
            serde_yaml::from_str(&format!(
                r#"
filter: ext_proc
conditions:
  - when:
      headers:
        x-gateway-model-name: {model}
target: http://127.0.0.1:{port}
defer_request_processing: true
endpoint_picker_protocol: true
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: send
  response_body_mode: full_duplex_streamed
"#
            ))
            .unwrap(),
        );
    }
    filters.push(serde_yaml::from_str("filter: endpoint_selector\nsource_header: x-gateway-destination-endpoint\nrequired: true\nstrip_header: true").unwrap());
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = start_pipeline(&config);

    let denied = http_send(proxy.addr(), &post("REASONING", "X-Test-Deny: yes\r\n"));
    assert_eq!(parse_status(&denied), 403, "{denied}");
    assert_eq!(small.stream_count(), 0);
    assert_eq!(reasoning.stream_count(), 0);
    assert!(rails.requests().is_empty(), "denied requests must not call guardrails");
    fixture.assert_no_requests();

    for (label, pool) in [("SIMPLE", "pool-a"), ("REASONING", "pool-b")] {
        let response = http_send(proxy.addr(), &post(label, ""));
        assert_eq!(
            parse_status(&response),
            200,
            "{response}; guardrails={}, small EPP={} {:?}, reasoning EPP={} {:?}",
            rails.requests().len(),
            small.stream_count(),
            small.protocol_error(),
            reasoning.stream_count(),
            reasoning.protocol_error()
        );
        assert_eq!(parse_body(&response), pool);
    }
    let blocked = http_send(proxy.addr(), &post("REASONING", ""));
    assert_eq!(parse_status(&blocked), 403, "{blocked}");
    assert_eq!(small.stream_count(), 1);
    assert_eq!(reasoning.stream_count(), 1);
    assert_eq!(
        small.served_endpoint(),
        Some(format!("127.0.0.1:{}", fixture.small.port()))
    );
    assert_eq!(
        reasoning.served_endpoint(),
        Some(format!("127.0.0.1:{}", fixture.reasoning.port()))
    );
    assert_eq!(small.protocol_error(), None);
    assert_eq!(reasoning.protocol_error(), None);
    assert_eq!(rails.requests().len(), 3);
    for (epp, worker, model, content) in [
        (&small, &fixture.small, "small-model", "masked"),
        (&reasoning, &fixture.reasoning, "reasoning-model", "private-marker-513"),
    ] {
        let requests = worker.requests();
        assert_eq!(requests.len(), 1, "blocked requests must not dispatch");
        let bodies = epp.request_bodies();
        assert_eq!(bodies.len(), 1);
        let epp_body: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
        let worker_body: serde_json::Value = serde_json::from_str(&requests[0].body).unwrap();
        assert_eq!(
            epp_body, worker_body,
            "EPP and worker must receive the same screened request"
        );
        assert_eq!(worker_body["model"], model);
        assert_eq!(worker_body["messages"][0]["content"], content);
    }
    assert!(fixture.remote.requests().is_empty());
}

#[cfg(feature = "token-rate-limit-filter")]
#[test]
fn semantic_pipeline_quota_uses_selected_model_instead_of_spoofed_client_identity() {
    let fixture = Fixture::new();
    let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    let authorization = filters
        .iter()
        .position(|filter| filter["filter"] == "authorization_witness")
        .unwrap();
    filters.insert(
        authorization + 1,
        serde_yaml::from_str(
            r#"
filter: token_rate_limit
backend: {kind: memory}
key: {header: x-gateway-model-name}
rules:
  - name: per-model
    algorithm: sliding_window
    window: 1h
    capacity: 1
    reserved_tokens: 1
"#,
        )
        .unwrap(),
    );
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = start_pipeline(&config);
    // Denial occurs before reservation. Both admitted requests have identical
    // client model/header values but consume separate selected-model budgets.
    for (label, extra, expected) in [
        ("REASONING", "X-Test-Deny: yes\r\n", 403),
        ("REASONING", "", 200),
        ("REASONING", "", 429),
        ("SIMPLE", "", 200),
    ] {
        let response = http_send(proxy.addr(), &post(label, extra));
        assert_eq!(parse_status(&response), expected, "{label} {extra}: {response}");
    }
    assert_eq!(fixture.small.requests().len(), 1);
    assert_eq!(fixture.reasoning.requests().len(), 1);
    assert!(fixture.remote.requests().is_empty());
}

fn start_pipeline(config: &praxis_core::config::Config) -> praxis_test_utils::ProxyGuard {
    let registry = registry();
    let client = praxis_ai::create_subrequest_client(config);
    praxis_ai::resolve_pipelines(
        config,
        &registry,
        &Arc::new(HashMap::new()),
        &praxis_core::kv::KvStoreRegistry::new(),
        &praxis_ai::InFlightRegistry::new(),
        &client,
    )
    .expect("the production resolver must accept the composed pipeline");
    start_proxy_with_registry(config, &registry)
}
