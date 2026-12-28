// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! HTTP/gRPC coverage for model admission, guardrails, routing and EPP.

use praxis_test_utils::start_mock_endpoint_picker_processor;
use serde_json::{Value, json};

use super::*;

#[test]
fn semantic_pipeline_applies_degradation_before_opening_either_picker() {
    let fixture = Fixture::new();
    let small = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", fixture.small.port()));
    let reasoning = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", fixture.reasoning.port()));
    let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
    install_pickers(
        &mut yaml,
        &[
            ("small-model", "small", small.port()),
            ("reasoning-model", "reasoning", reasoning.port()),
        ],
    );
    let start = |yaml: &serde_yaml::Value| {
        let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(yaml).unwrap()).unwrap();
        start_proxy_with_registry(&config, &registry())
    };
    let failures = |proxy: &str, cases: &[(&str, &str, &str, u16)]| {
        for &(label, extra, error, status) in cases {
            let response = http_send(proxy, &post(label, extra));
            assert_eq!(parse_status(&response), status, "{label}: {response}");
            if !error.is_empty() {
                let body: Value = serde_json::from_str(&parse_body(&response)).unwrap();
                assert_eq!(body["error"]["code"], error, "{label}");
            }
            assert_eq!(small.stream_count(), 0, "{label}: small EPP was called");
            assert_eq!(reasoning.stream_count(), 0, "{label}: reasoning EPP was called");
            fixture.assert_no_requests();
        }
    };
    let policy = &mut configured_filter(&mut yaml, "model_selection")["complexity_policy"]["on_failure"];
    policy["low_margin"] = serde_yaml::from_str("{action: reject, status: 503}").unwrap();
    let rejecting = start(&yaml);
    failures(
        rejecting.addr(),
        &[
            ("UNAVAILABLE", "", "unavailable", 503),
            ("LOW-MARGIN", "", "low_margin", 503),
            ("TIMEOUT", "", "timeout", 503),
            ("TIMEOUT-UNBOUNDED", "", "timeout", 503),
        ],
    );
    drop(rejecting);
    yaml["listeners"][0]["address"] = format!("127.0.0.1:{}", free_port()).into();
    let policy = &mut configured_filter(&mut yaml, "model_selection")["complexity_policy"]["on_failure"];
    for reason in ["unavailable", "low_margin"] {
        policy[reason] = serde_yaml::from_str("{action: fallback, model: small-model}").unwrap();
    }
    let falling_back = start(&yaml);
    failures(
        falling_back.addr(),
        &[
            ("OVERLOAD", "", "overload", 503),
            ("TIMEOUT-EXPIRED", "", "timeout", 503),
            ("TIMEOUT-UNKNOWN", "", "timeout", 503),
            ("LATE-SIMPLE", "", "timeout", 503),
            ("UNAVAILABLE", "X-Test-Deny: small-model\r\n", "", 403),
        ],
    );
    for (index, label) in ["UNAVAILABLE", "LOW-MARGIN", "TIMEOUT", "TIMEOUT-UNBOUNDED"]
        .into_iter()
        .enumerate()
    {
        let response = http_send(falling_back.addr(), &post(label, ""));
        assert_eq!(parse_status(&response), 200, "{label}: {response}");
        assert_eq!(parse_body(&response), "pool-a", "{label}");
        assert_eq!(small.stream_count(), u32::try_from(index + 1).unwrap(), "{label}");
        assert_eq!(fixture.small.requests().len(), index + 1, "{label}");
        assert_eq!(reasoning.stream_count(), 0, "{label}");
        assert!(fixture.reasoning.requests().is_empty());
        assert!(fixture.remote.requests().is_empty());
    }
}

#[test]
fn semantic_pipeline_authorizes_selected_model_before_pool_specific_epp() {
    let fixture = Fixture::new();
    let small = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", fixture.small.port()));
    let reasoning = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", fixture.reasoning.port()));
    let rails = StatefulCapturingBackend::new(vec![
        (200, r#"{"status":"modified","content":"masked"}"#.into()),
        (200, r#"{"status":"passed","content":"reasoning question"}"#.into()),
        (200, r#"{"status":"blocked","content":"blocked question"}"#.into()),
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
    install_pickers(
        &mut yaml,
        &[
            ("small-model", "small", small.port()),
            ("reasoning-model", "reasoning", reasoning.port()),
        ],
    );
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = start_proxy_with_registry(&config, &registry());

    let denied = http_send(proxy.addr(), &post("REASONING", "X-Test-Deny: reasoning-model\r\n"));
    assert_eq!(parse_status(&denied), 403, "{denied}");
    assert_eq!(small.stream_count(), 0, "denied request reached the small picker");
    assert_eq!(
        reasoning.stream_count(),
        0,
        "denied request reached the reasoning picker"
    );
    assert!(rails.requests().is_empty(), "denied requests must not call guardrails");
    fixture.assert_no_requests();

    let send_message = |label, content: &str| {
        let body = json!({"model": "client-choice", "messages": [{"role": "user", "content": content}]});
        http_send(proxy.addr(), &post_body(label, "", &body.to_string()))
    };
    for (label, pool, content) in [
        ("SIMPLE", "pool-a", "private question"),
        ("REASONING", "pool-b", "reasoning question"),
    ] {
        let response = send_message(label, content);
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
        assert_eq!(parse_body(&response), pool, "{label} request reached the wrong worker");
    }
    let blocked = send_message("REASONING", "blocked question");
    assert_eq!(parse_status(&blocked), 403, "{blocked}");
    assert_eq!(
        small.stream_count(),
        1,
        "only the allowed SIMPLE request should reach the small picker"
    );
    assert_eq!(
        reasoning.stream_count(),
        1,
        "only the allowed REASONING request should reach the reasoning picker"
    );
    assert_eq!(
        small.served_endpoint(),
        Some(format!("127.0.0.1:{}", fixture.small.port())),
        "small picker should select the small worker"
    );
    assert_eq!(
        reasoning.served_endpoint(),
        Some(format!("127.0.0.1:{}", fixture.reasoning.port())),
        "reasoning picker should select the reasoning worker"
    );
    assert_eq!(small.protocol_error(), None, "small picker protocol error");
    assert_eq!(reasoning.protocol_error(), None, "reasoning picker protocol error");
    assert_screened_messages(&rails, &["private question", "reasoning question", "blocked question"]);
    for (epp, worker, model, content) in [
        (&small, &fixture.small, "small-model", "masked"),
        (&reasoning, &fixture.reasoning, "reasoning-model", "reasoning question"),
    ] {
        let requests = worker.requests();
        assert_eq!(requests.len(), 1, "blocked requests must not dispatch");
        let bodies = epp.request_bodies();
        assert_eq!(bodies.len(), 1, "{model} picker should receive one admitted body");
        let epp_body: Value = serde_json::from_slice(&bodies[0]).unwrap();
        let worker_body: Value = serde_json::from_str(&requests[0].body).unwrap();
        assert_eq!(
            epp_body, worker_body,
            "EPP and worker must receive the same screened request"
        );
        assert_eq!(worker_body["model"], model, "worker should receive its selected model");
        assert_eq!(
            worker_body["messages"][0]["content"], content,
            "{model} worker should receive screened content"
        );
    }
    assert!(
        fixture.remote.requests().is_empty(),
        "no request should reach the remote worker"
    );
}

#[test]
fn semantic_pipeline_picker_certificate_failure_is_isolated_to_its_pool() {
    use praxis_test_utils::net::{TestCertificates, ext_proc_mock::start_tls_endpoint_picker};

    let fixture = Fixture::new();
    let certs = TestCertificates::generate_for_san("picker.example");
    let small = start_tls_endpoint_picker(&format!("127.0.0.1:{}", fixture.small.port()), &certs, false);
    let reasoning = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", fixture.reasoning.port()));
    let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
    install_pickers(
        &mut yaml,
        &[
            ("small-model", "small", small.port()),
            ("reasoning-model", "reasoning", reasoning.port()),
        ],
    );
    let mut config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let picker = config
        .clusters
        .iter_mut()
        .find(|cluster| cluster.name.as_ref() == "small-model-picker")
        .unwrap();
    picker.tls =
        Some(serde_json::from_value(json!({"sni": "wrong.example", "ca": {"ca_path": certs.ca_cert_path}})).unwrap());
    let proxy = start_proxy_with_registry(&config, &registry());
    let failed = http_send(proxy.addr(), &post("SIMPLE", ""));
    // This fixture configures the picker error response as 502.
    assert_eq!(parse_status(&failed), 502, "{failed}");
    fixture.assert_no_requests();
    assert_eq!(small.stream_count(), 0);
    assert_eq!(reasoning.stream_count(), 0);
    let ok = http_send(proxy.addr(), &post("REASONING", ""));
    assert_eq!(parse_status(&ok), 200, "{ok}");
    assert_eq!(parse_body(&ok), "pool-b");
    assert_eq!(reasoning.stream_count(), 1);
    assert!(fixture.small.requests().is_empty());
}

#[test]
fn semantic_pipeline_rejects_missing_or_wrong_pool_before_opening_epp_stream() {
    let fixture = Fixture::new();
    let picker = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", fixture.small.port()));
    for (skip_router, required_pool) in [(true, "small"), (false, "reasoning")] {
        let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
        yaml["runtime"]["work_stealing"] = true.into();
        if skip_router {
            configured_filter(&mut yaml, "intelligent_route")["conditions"] =
                serde_yaml::from_str("[{when: {headers: {x-test-route: enabled}}}]").unwrap();
        }
        install_pickers(&mut yaml, &[("small-model", required_pool, picker.port())]);
        let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
        let proxy = start_proxy_with_registry(&config, &registry());
        let response = http_send(proxy.addr(), &post("SIMPLE", ""));
        assert_eq!(parse_status(&response), 502, "{response}");
        assert_eq!(
            picker.stream_count(),
            0,
            "unexpected picker stream for skip_router={skip_router}, required_pool={required_pool}"
        );
        fixture.assert_no_requests();
    }
}

#[test]
fn semantic_pipeline_skipped_picker_stops_before_fallback_balancing() {
    let fixture = Fixture::new();
    let picker = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", fixture.small.port()));
    let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
    yaml["runtime"]["work_stealing"] = true.into();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    let balancer = filters.pop().unwrap();
    assert_eq!(
        balancer["filter"], "load_balancer",
        "fixture must end with fallback balancing"
    );
    install_pickers(&mut yaml, &[("small-model", "small", picker.port())]);
    yaml["filter_chains"][0]["filters"]
        .as_sequence_mut()
        .unwrap()
        .push(balancer);
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = start_proxy_with_registry(&config, &registry());
    let response = http_send(proxy.addr(), &post("REASONING", ""));
    assert_eq!(parse_status(&response), 500, "{response}");
    assert_eq!(
        picker.stream_count(),
        0,
        "reasoning request should skip the small picker"
    );
    fixture.assert_no_requests();
}

#[test]
fn semantic_pipeline_core_policy_authorizes_the_selected_public_model() {
    let fixture = Fixture::new();
    let policy = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy.path(),
        r#"
routes:
  - llm: small-model
    authorization:
      pre_invocation:
        - "llm.input.max_tokens > 4096: deny"
  - llm: reasoning-model
    authorization:
      pre_invocation:
        - "deny('restricted model', 'restricted_model')"
"#,
    )
    .unwrap();
    let rails = StatefulCapturingBackend::new(vec![(200, r#"{"status":"passed","content":"message"}"#.into())])
        .start_with_shutdown();
    let picker = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", fixture.small.port()));
    let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
    yaml["runtime"]["work_stealing"] = true.into();
    yaml["insecure_options"]["allow_private_upstreams"] = true.into();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    let auth = filters
        .iter()
        .position(|entry| entry["filter"] == "authorization_witness")
        .unwrap();
    filters[auth] = serde_yaml::from_str("filter: policy\nbody_access: read_only").unwrap();
    filters[auth]["config_path"] = policy.path().to_str().unwrap().into();
    filters.insert(auth + 1, serde_yaml::from_str(&format!("filter: ai_guardrails\ndefer_request_processing: true\nprovider: {{type: nemo, endpoint: 'http://127.0.0.1:{}/v1/checks'}}", rails.port())).unwrap());
    filters.insert(0, serde_yaml::from_str("filter: ai_operation").unwrap());
    install_pickers(&mut yaml, &[("small-model", "small", picker.port())]);
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    // Rebuilding the same listener against an HTTP-only policy must fail
    // before activation, even though the filter order itself is identical.
    let l7_policy = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        l7_policy.path(),
        "global:\n  authorization:\n    pre_invocation: [\"require(authenticated)\"]\n",
    )
    .unwrap();
    let mut streaming = yaml.clone();
    configured_filter(&mut streaming, "policy")["config_path"] = l7_policy.path().to_str().unwrap().into();
    let mut embeddings = streaming.clone();
    configured_filter(&mut embeddings, "policy")["conditions"] =
        serde_yaml::from_str("[{when: {path: /v1/embeddings}}]").unwrap();
    let embeddings = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&embeddings).unwrap()).unwrap();
    let error = validate_pipeline(&embeddings, &registry()).expect_err("Core rejects conditional security by default");
    assert!(
        error.to_string().contains("will be bypassed for non-matching requests"),
        "the embeddings policy should pass semantic validation and reach Core's conditional-security check: {error}"
    );
    let mut early = streaming.clone();
    let chain = early["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    let identity = chain.remove(auth + 1); // ai_operation was inserted at index zero
    assert_eq!(
        identity["filter"], "policy",
        "move the HTTP identity policy before selection"
    );
    chain.insert(0, identity);
    let mut early_model_policy = early.clone();
    configured_filter(&mut early_model_policy, "policy")["config_path"] = policy.path().to_str().unwrap().into();
    let early_model_policy =
        praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&early_model_policy).unwrap()).unwrap();
    let error =
        validate_pipeline(&early_model_policy, &registry()).expect_err("model-aware policy must follow selection");
    assert!(error.to_string().contains("Core policy after selection"), "{error}");
    let early = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&early).unwrap()).unwrap();
    validate_pipeline(&early, &registry()).expect("a streaming HTTP identity policy may precede selection");
    let streaming = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&streaming).unwrap()).unwrap();
    let error = validate_pipeline(&streaming, &registry()).expect_err("HTTP policy can authorize on the first chunk");
    assert!(error.to_string().contains("buffered read-only Core policy"), "{error}");
    let proxy = start_proxy_with_registry(&config, &registry());
    let body = r#"{"model":"small-model","messages":[{"role":"user","content":"message"}]}"#;
    let denied = http_send(proxy.addr(), &post_body("REASONING", "", body));
    assert_eq!(parse_status(&denied), 403, "{denied}");
    assert!(denied.contains("restricted_model"), "{denied}");
    assert!(rails.requests().is_empty(), "Core denial should precede screening");
    assert_eq!(
        picker.stream_count(),
        0,
        "Core denial should precede endpoint selection"
    );
    fixture.assert_no_requests();
    let allowed = http_send(proxy.addr(), &post_body("SIMPLE", "", body));
    assert_eq!(parse_status(&allowed), 200, "{allowed}");
    assert_screened_messages(&rails, &["message"]);
    let expected: Value = serde_json::from_str(body).unwrap();
    assert_eq!(
        picker.stream_count(),
        1,
        "allowed SIMPLE request should open one small picker stream"
    );
    let bodies = picker.request_bodies();
    assert_eq!(bodies.len(), 1, "small picker should receive one request body");
    assert_eq!(
        serde_json::from_slice::<Value>(&bodies[0]).unwrap(),
        expected,
        "small picker received the wrong body"
    );
    let requests = fixture.small.requests();
    assert_eq!(
        requests.len(),
        1,
        "allowed SIMPLE request should reach the small worker once"
    );
    assert_eq!(
        serde_json::from_str::<Value>(&requests[0].body).unwrap(),
        expected,
        "small worker received the wrong body"
    );
}

fn assert_screened_messages(rails: &StatefulCapturingGuard, expected: &[&str]) {
    let checks = rails.requests();
    assert_eq!(
        checks.len(),
        expected.len(),
        "NeMo should screen each admitted request once"
    );
    for (check, content) in checks.iter().zip(expected) {
        let payload: Value = serde_json::from_str(&check.body).expect("NeMo request JSON");
        assert_eq!(
            payload["messages"],
            json!([{"role": "user", "content": content}]),
            "unexpected NeMo input for {content:?}"
        );
    }
}

/// Replace ordinary balancing with deferred pickers and a required endpoint selector.
fn install_pickers(yaml: &mut serde_yaml::Value, pickers: &[(&str, &str, u16)]) {
    if yaml["clusters"].is_null() {
        yaml["clusters"] = serde_yaml::Value::Sequence(Vec::new());
    }
    for (model, _, port) in pickers {
        let cluster = serde_yaml::from_str(&format!(
            "name: {model}-picker\nendpoints: ['127.0.0.1:{port}']\nhttp: {{version: h2}}"
        ))
        .unwrap();
        yaml["clusters"].as_sequence_mut().unwrap().push(cluster);
    }
    yaml["insecure_options"]["allow_private_endpoints"] = true.into();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    filters.retain(|entry| entry["filter"] != "load_balancer");
    for (model, pool, _) in pickers {
        filters.push(
            serde_yaml::from_str(&format!(
                r#"
filter: ext_proc
conditions:
  - when:
      headers:
        x-gateway-model-name: {model}
cluster: {model}-picker
defer_request_processing: true
endpoint_picker_protocol: true
required_pool: {pool}
status_on_error: 502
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
conditions: [{when: {methods: [POST], path: /v1/chat/completions}}]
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
    let proxy = start_proxy_with_registry(&config, &registry());
    let noncanonical = post("REASONING", "").replacen("POST ", "post ", 1);
    let rejected = http_send(proxy.addr(), &noncanonical);
    // RFC 9110 §9.1 makes methods case-sensitive; §15.5.6 requires Allow on 405.
    assert_eq!(parse_status(&rejected), 405, "{rejected}");
    assert_eq!(
        praxis_test_utils::parse_header(&rejected, "allow").as_deref(),
        Some("POST"),
        "lowercase post must advertise POST: {rejected}"
    );
    // Denial occurs before reservation. Both admitted requests have identical
    // client model/header values but consume separate selected-model budgets.
    for (label, extra, expected) in [
        ("REASONING", "X-Test-Deny: reasoning-model\r\n", 403),
        ("REASONING", "", 200),
        ("REASONING", "", 429),
        ("SIMPLE", "", 200),
    ] {
        let response = http_send(proxy.addr(), &post(label, extra));
        assert_eq!(parse_status(&response), expected, "{label} {extra}: {response}");
    }
    assert_eq!(
        fixture.small.requests().len(),
        1,
        "small worker should receive its admitted request"
    );
    assert_eq!(
        fixture.reasoning.requests().len(),
        1,
        "reasoning worker should receive only its admitted request"
    );
    assert!(
        fixture.remote.requests().is_empty(),
        "quota cases should never dispatch to the remote worker"
    );
}

fn validate_pipeline(
    config: &praxis_core::config::Config,
    registry: &praxis_filter::FilterRegistry,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let client = praxis_ai::create_subrequest_client(config);
    praxis_ai::resolve_pipelines(
        config,
        registry,
        &Arc::new(HashMap::new()),
        &praxis_core::kv::KvStoreRegistry::new(),
        &praxis_ai::InFlightRegistry::new(),
        &client,
    )
    .map(|_| ())
}
