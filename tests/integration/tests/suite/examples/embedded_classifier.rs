// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Published example: real native evidence through the existing model policy.

use std::collections::HashMap;

use praxis_test_utils::{
    StatefulCapturingBackend, free_port, http_send, parse_body, parse_status, start_proxy_with_registry,
};

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one published pipeline fixture validates native evidence, policy, and streaming end to end"
)]
#[ignore = "requires verified pinned ModelCar; exercised by the native-classifier CI job"]
fn embedded_classifier_example_uses_real_evidence_and_preserves_content() {
    let dir = std::env::var("EMBEDDED_CLASSIFIER_MODEL_DIR").expect("pinned model fixture");
    let sse = "data: {\"delta\":\"ok\"}\n\ndata: [DONE]\n\n";
    let small = StatefulCapturingBackend::new(vec![(200, "small".into()), (200, sse.into())]).start_with_shutdown();
    let reasoning = StatefulCapturingBackend::new(vec![(200, "reasoning".into()); 4]).start_with_shutdown();
    let forbidden = StatefulCapturingBackend::new(vec![(200, "forbidden".into()); 4]).start_with_shutdown();
    let config = super::load_example_config(
        "embedded-classifier.yaml",
        free_port(),
        HashMap::from([
            ("127.0.0.1:3000", small.port()),
            ("127.0.0.1:3001", reasoning.port()),
            ("127.0.0.1:3002", forbidden.port()),
        ]),
    );
    let overlay = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        overlay.path(),
        include_str!("../../../../../examples/configs/data/complexity-routing-overlay.json"),
    )
    .unwrap();
    let mut config = serde_yaml::to_value(config).unwrap();
    let filters = config["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    for filter in filters {
        match filter["filter"].as_str() {
            Some("semantic_classifier") => {
                filter["model_dir"] = dir.clone().into();
            },
            Some("model_selection") => {
                filter["complexity_policy"]["overlay_file"] = overlay.path().to_str().unwrap().into();
            },
            Some("intelligent_route") => {
                filter["overlay_file"] = overlay.path().to_str().unwrap().into();
            },
            _ => {},
        }
    }
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&config).unwrap()).unwrap();
    let proxy = start_proxy_with_registry(&config, &praxis_ai_filters::build_ai_registry());
    for (text, expected, model) in [
        ("What is the capital of France?", "small", "small-model"),
        (
            "Prove by mathematical induction that the sum of the first n odd positive integers equals n squared.",
            "reasoning",
            "reasoning-model",
        ),
        ("What is the capital of France?", sse, "small-model"),
    ] {
        let body=serde_json::json!({"model":"untrusted-hint","messages":[{"role":"user","content":text}],"extra":{"preserve":true},"stream":expected.starts_with("data:")}).to_string();
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let raw = http_send(proxy.addr(), &request);
        assert_eq!(parse_status(&raw), 200, "{raw}");
        assert_eq!(parse_body(&raw), expected);
        assert!(
            raw.to_ascii_lowercase()
                .contains(&format!("x-gateway-model-name: {model}"))
        );
    }
    assert!(forbidden.requests().is_empty());
    for backend in [&small, &reasoning] {
        let requests = backend.requests();
        assert_eq!(requests.len(), if backend.port() == small.port() { 2 } else { 1 });
        let body: serde_json::Value = serde_json::from_str(&requests.first().unwrap().body).unwrap();
        assert_eq!(body["extra"], serde_json::json!({"preserve":true}));
        assert_ne!(body["model"], "untrusted-hint");
    }
}
