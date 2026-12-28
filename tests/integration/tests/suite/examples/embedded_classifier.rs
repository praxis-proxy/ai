// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Published example: real native evidence through the existing model policy.

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use bytes::Bytes;
use praxis_ai_filters::inference::{
    complexity_policy::{ComplexityEvidence, NotAttemptedReason},
    semantic_classifier::SemanticClassifierFilter,
};
use praxis_filter::{BodyAccess, BodyMode, FilterAction, FilterError, FilterFactory, HttpFilter, HttpFilterContext};
use praxis_test_utils::{
    StatefulCapturingBackend, free_port, http_send, parse_body, parse_status, start_proxy_with_registry,
};

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one published pipeline fixture validates native evidence, policy, and streaming end to end"
)]
#[ignore = "requires verified pinned ModelCar; exercised by the native-classifier CI job"]
fn embedded_classifier_example_covers_policy_failure_bypass_and_streaming() {
    let dir = std::env::var("EMBEDDED_CLASSIFIER_MODEL_DIR").expect("pinned model fixture");
    let sse = "data: {\"delta\":\"ok\"}\n\ndata: [DONE]\n\n";
    let small = StatefulCapturingBackend::new(vec![(200, "small".into()), (200, sse.into()), (200, "small".into())])
        .start_with_shutdown();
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
    let config = counted_config(config);
    let calls = Arc::new(AtomicUsize::new(0));
    let declines = Arc::new(AtomicUsize::new(0));
    let mut registry = praxis_ai_filters::build_ai_registry();
    let observed_calls = Arc::clone(&calls);
    let observed_declines = Arc::clone(&declines);
    registry
        .register(
            "counted_native",
            FilterFactory::Http(Arc::new(move |cfg| {
                Ok(Box::new(CountedNative {
                    inner: SemanticClassifierFilter::from_config(cfg)?,
                    calls: Arc::clone(&observed_calls),
                    declines: Arc::clone(&observed_declines),
                }))
            })),
        )
        .unwrap();
    let proxy = start_proxy_with_registry(&config, &registry);
    for (text, expected, model, name) in [
        ("What is the capital of Portugal?", "small", "small-model", None),
        (
            "Prove by mathematical induction that the sum of the first n odd positive integers equals n squared.",
            "reasoning",
            "reasoning-model",
            None,
        ),
        ("What is the capital of Portugal?", sse, "small-model", None),
        (
            "What is the capital of Portugal?",
            "small",
            "small-model",
            Some("Alice"),
        ),
    ] {
        let mut input = serde_json::json!({"model":"untrusted-hint","messages":[{"role":"user","content":text}],"extra":{"preserve":true},"stream":expected.starts_with("data:")});
        if let Some(name) = name {
            input["messages"][0]["name"] = name.into();
        }
        let body = input.to_string();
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
    assert_eq!(
        calls.load(Ordering::SeqCst),
        4,
        "positive control: real native filter invoked"
    );
    // This stays under the byte cap, but exceeds the pinned 256-token limit.
    // Native tokenizer preflight returns InputLimit; policy handles it as abstain.
    let too_long =
        serde_json::json!({"model":"untrusted-hint","messages":[{"role":"user","content":"hello ".repeat(400)}]})
            .to_string();
    let raw = http_send(proxy.addr(), &post(&too_long));
    assert_eq!(parse_status(&raw), 503, "{raw}");
    let error: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(error["error"]["code"], "abstain");
    assert_eq!(calls.load(Ordering::SeqCst), 5);
    assert_eq!(declines.load(Ordering::SeqCst), 1, "real producer published InputLimit");
    // Oversized raw JSON declines before parsing, even when its actual text is tiny.
    let oversized = serde_json::json!({"model":"untrusted-hint","messages":[{"role":"user","content":"hello"}],"extra":"x".repeat(128 * 1024)}).to_string();
    let raw = http_send(proxy.addr(), &post(&oversized));
    assert_eq!(parse_status(&raw), 503, "{raw}");
    let error: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(error["error"]["code"], "abstain");
    assert_eq!(calls.load(Ordering::SeqCst), 6);
    assert_eq!(declines.load(Ordering::SeqCst), 2, "pre-parse cap publishes InputLimit");
    assert_zero_call_bypass(&registry, &calls);
    let named: serde_json::Value = serde_json::from_str(&small.requests()[2].body).unwrap();
    assert_eq!(
        named["messages"][0]["name"], "Alice",
        "forwarded message identity must be preserved"
    );
    assert!(forbidden.requests().is_empty());
    for backend in [&small, &reasoning] {
        let requests = backend.requests();
        assert_eq!(requests.len(), if backend.port() == small.port() { 3 } else { 1 });
        let body: serde_json::Value = serde_json::from_str(&requests.first().unwrap().body).unwrap();
        assert_eq!(body["extra"], serde_json::json!({"preserve":true}));
        assert_ne!(body["model"], "untrusted-hint");
    }
}


/// Observe calls to the real native implementation without fabricating evidence.
struct CountedNative {
    inner: Box<dyn HttpFilter>,
    calls: Arc<AtomicUsize>,
    declines: Arc<AtomicUsize>,
}

#[async_trait]
impl HttpFilter for CountedNative {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn request_body_access(&self) -> BodyAccess {
        self.inner.request_body_access()
    }

    fn request_body_mode(&self) -> BodyMode {
        self.inner.request_body_mode()
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        self.inner.on_request(ctx).await
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if end_of_stream {
            self.calls.fetch_add(1, Ordering::SeqCst);
        }
        let result = self.inner.on_request_body(ctx, body, end_of_stream).await;
        if matches!(
            ctx.extensions.get::<ComplexityEvidence>(),
            Some(ComplexityEvidence::NotAttempted(NotAttemptedReason::InputLimit))
        ) {
            self.declines.fetch_add(1, Ordering::SeqCst);
        }
        result
    }
}

/// Real HTTP bypasses share the same instrumented registry as the positive control.
fn assert_zero_call_bypass(registry: &praxis_filter::FilterRegistry, calls: &AtomicUsize) {
    let small = StatefulCapturingBackend::new(vec![(200, "bypass".into()); 4]).start_with_shutdown();
    let reasoning = StatefulCapturingBackend::new(vec![(200, "wrong-pool".into()); 4]).start_with_shutdown();
    let body = serde_json::json!({"model":"small","messages":[{"role":"user","content":"Prove by mathematical induction that the sum of the first n odd positive integers equals n squared."}]}).to_string();
    for respect_client in [false, true] {
        let config = super::load_example_config(
            "model-selection.yaml",
            free_port(),
            HashMap::from([("127.0.0.1:3000", small.port()), ("127.0.0.1:3001", reasoning.port())]),
        );
        let mut yaml = serde_yaml::to_value(config).unwrap();
        if !respect_client {
            // Ordinary proxy route: no semantic selection or classifier installed.
            let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
            filters.retain(|filter| matches!(filter["filter"].as_str(), Some("router" | "load_balancer")));
            filters[0]["routes"] = serde_yaml::from_str("- path: /v1/chat/completions\n  cluster: small").unwrap();
        }
        let config = counted_config(yaml);
        let proxy = start_proxy_with_registry(&config, registry);
        let before = calls.load(Ordering::SeqCst);
        let raw = http_send(proxy.addr(), &post(&body));
        assert_eq!(parse_status(&raw), 200, "respect_client={respect_client}: {raw}");
        assert_eq!(
            parse_body(&raw),
            "bypass",
            "bypassed request must reach its configured upstream"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            before,
            "zero native calls: respect_client={respect_client}"
        );
        if respect_client {
            assert!(
                raw.to_ascii_lowercase().contains("x-gateway-model-name: small"),
                "respect-client must stamp the requested model"
            );
        }
    }
    assert_eq!(small.requests().len(), 2, "both bypass cases must forward exactly once");
    for request in small.requests() {
        assert_eq!(request.body, body, "bypass must preserve the original inference body");
    }
    assert!(
        reasoning.requests().is_empty(),
        "reasoning prompt must still honor client model small"
    );
}

fn post(body: &str) -> String {
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}


/// Instrument every native producer in these configs, including accidental additions
/// to a bypass chain. Its implementation and evidence remain the production ones.
fn counted_config(mut yaml: serde_yaml::Value) -> praxis_core::config::Config {
    for chain in yaml["filter_chains"].as_sequence_mut().unwrap() {
        for filter in chain["filters"].as_sequence_mut().unwrap() {
            if filter["filter"] == "semantic_classifier" {
                filter["filter"] = "counted_native".into();
            }
        }
    }
    praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap()
}
