// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Real HTTP policy/stamp/authorization/routing with controlled classifier evidence.

use std::{collections::HashMap, sync::Arc};

use async_trait::async_trait;
use bytes::Bytes;
use praxis_ai_filters::inference::complexity_policy::{
    ClassifierRevision, ComplexityEvidence, DegradeReason, RankedComplexity,
};
use praxis_filter::{
    BodyAccess, BodyMode, BodyRequirement, FilterAction, FilterError, FilterFactory, HttpFilter, HttpFilterContext,
    Rejection,
};
use praxis_test_utils::{
    StatefulCapturingBackend, StatefulCapturingGuard, free_port, http_send, parse_body, parse_status,
    start_proxy_with_registry,
};

/// Test-only producer. Production has no header-to-evidence path.
struct EvidenceFixture;

#[async_trait]
impl HttpFilter for EvidenceFixture {
    fn name(&self) -> &'static str {
        "evidence_fixture"
    }

    async fn on_request(&self, _: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(BodyRequirement::Required)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer { max_bytes: None }
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        _: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }
        let label = ctx
            .request
            .headers
            .get("x-test-label")
            .and_then(|value| value.to_str().ok())
            .unwrap_or("SIMPLE");
        let evidence = match label {
            "OVERLOAD" => ComplexityEvidence::Unavailable(DegradeReason::RemoteOverload),
            "TIMEOUT" => ComplexityEvidence::Unavailable(DegradeReason::RemoteDeadline),
            _ => ComplexityEvidence::Ranked {
                revision: ClassifierRevision {
                    classifier_id: "fixture-complexity".into(),
                    model_revision: "fixture-model-1".into(),
                    tokenizer_revision: "fixture-tokenizer-1".into(),
                    taxonomy_revision: "fixture-taxonomy-1".into(),
                },
                ranked: vec![
                    RankedComplexity {
                        label: label.into(),
                        score: 0.9,
                    },
                    RankedComplexity {
                        label: "COMPLEX".into(),
                        score: 0.1,
                    },
                ]
                .into_boxed_slice(),
            },
        };
        ctx.extensions.insert(evidence);
        Ok(FilterAction::Continue)
    }
}

/// Witness that downstream authorization sees the effective public model.
struct AuthorizationWitness;

#[async_trait]
impl HttpFilter for AuthorizationWitness {
    fn name(&self) -> &'static str {
        "authorization_witness"
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        let model = ctx
            .request
            .headers
            .get("x-gateway-model-name")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(
            matches!(model, "small-model" | "reasoning-model"),
            "authorization must see the selected public model"
        );
        if ctx.request.headers.contains_key("x-test-deny") && model == "reasoning-model" {
            return Ok(FilterAction::Reject(Rejection::status(403)));
        }
        assert_eq!(
            ctx.filter_metadata.get("complexity_policy.chosen_model").unwrap(),
            model,
            "policy metadata and trusted identity must agree"
        );
        Ok(FilterAction::Continue)
    }
}

struct Fixture {
    small: StatefulCapturingGuard,
    reasoning: StatefulCapturingGuard,
    remote: StatefulCapturingGuard,
    overlay: tempfile::NamedTempFile,
}

impl Fixture {
    fn new() -> Self {
        let backend = |body: &str| StatefulCapturingBackend::new(vec![(200, body.into()); 20]).start_with_shutdown();
        let overlay = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            overlay.path(),
            include_str!("../../../../../examples/configs/data/complexity-routing-overlay.json"),
        )
        .unwrap();
        Self {
            small: backend("pool-a"),
            reasoning: backend("pool-b"),
            remote: backend("forbidden"),
            overlay,
        }
    }

    fn config(&self, inject: bool) -> praxis_core::config::Config {
        let config = super::load_example_config(
            "complexity-policy.yaml",
            free_port(),
            HashMap::from([
                ("127.0.0.1:3000", self.small.port()),
                ("127.0.0.1:3001", self.reasoning.port()),
                ("127.0.0.1:3002", self.remote.port()),
            ]),
        );
        let mut yaml = serde_yaml::to_value(config).unwrap();
        let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
        filters[0]["complexity_policy"]["overlay_file"] = self.overlay.path().to_str().unwrap().into();
        filters[1]["overlay_file"] = self.overlay.path().to_str().unwrap().into();
        if inject {
            filters.insert(1, serde_yaml::from_str("filter: authorization_witness").unwrap());
            filters.insert(0, serde_yaml::from_str("filter: evidence_fixture").unwrap());
        }
        praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap()
    }

    fn assert_no_requests(&self) {
        assert!(
            self.small.requests().is_empty(),
            "small pool must not receive a rejected request"
        );
        assert!(
            self.reasoning.requests().is_empty(),
            "reasoning pool must not receive a rejected request"
        );
        assert!(
            self.remote.requests().is_empty(),
            "forbidden pool must never receive a request"
        );
    }
}

fn registry() -> praxis_filter::FilterRegistry {
    let mut registry = praxis_ai_filters::build_ai_registry();
    registry
        .register(
            "evidence_fixture",
            FilterFactory::Http(Arc::new(|_| Ok(Box::new(EvidenceFixture)))),
        )
        .unwrap();
    registry
        .register(
            "authorization_witness",
            FilterFactory::Http(Arc::new(|_| Ok(Box::new(AuthorizationWitness)))),
        )
        .unwrap();
    registry
}

fn post(label: &str, extra: &str) -> String {
    let body = r#"{"model":"client-choice","messages":[{"role":"user","content":"private-marker-513"}],"stream":false,"extra":{"z":1,"a":2}}"#;
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Test-Label: {label}\r\nX-Gateway-Model-Name: forged\r\nX-Gateway-Model-Name: remote-model\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

#[test]
fn complexity_policy_example_routes_two_pools_and_explicit_fallback() {
    let fixture = Fixture::new();
    let proxy = start_proxy_with_registry(&fixture.config(true), &registry());
    for (label, response, model) in [
        ("SIMPLE", "pool-a", "small-model"),
        ("REASONING", "pool-b", "reasoning-model"),
        ("MEDIUM", "pool-a", "small-model"),
    ] {
        let raw = http_send(proxy.addr(), &post(label, ""));
        assert_eq!(parse_status(&raw), 200, "{raw}");
        assert_eq!(parse_body(&raw), response);
        assert!(
            raw.to_ascii_lowercase()
                .contains(&format!("x-gateway-model-name: {model}"))
        );
    }
    assert_eq!(fixture.small.requests().len(), 2);
    assert_eq!(fixture.reasoning.requests().len(), 1);
    assert!(fixture.remote.requests().is_empty());
    for (backend, model) in [(&fixture.small, "small-model"), (&fixture.reasoning, "reasoning-model")] {
        for request in backend.requests() {
            let body: serde_json::Value = serde_json::from_str(&request.body).unwrap();
            assert_eq!(body["model"], model);
            assert_eq!(body["messages"][0]["content"], "private-marker-513");
            assert_eq!(body["extra"], serde_json::json!({"z":1,"a":2}));
            let stamps: Vec<_> = request
                .headers
                .lines()
                .filter_map(|line| line.split_once(':'))
                .filter(|(key, _)| key.eq_ignore_ascii_case("x-gateway-model-name"))
                .map(|(_, value)| value.trim())
                .collect();
            assert_eq!(stamps, [model]);
        }
    }
}

#[test]
fn complexity_policy_failures_and_authorization_never_reach_inference() {
    let fixture = Fixture::new();
    let proxy = start_proxy_with_registry(&fixture.config(true), &registry());
    for (label, extra, status) in [
        ("UNKNOWN", "", 503),
        ("OVERLOAD", "", 429),
        ("TIMEOUT", "", 503),
        ("REASONING", "X-Test-Deny: yes\r\n", 403),
    ] {
        let raw = http_send(proxy.addr(), &post(label, extra));
        assert_eq!(parse_status(&raw), status, "{raw}");
        assert!(!parse_body(&raw).contains("private-marker-513"));
    }
    fixture.assert_no_requests();
}

#[test]
fn complexity_policy_example_without_classifier_fails_closed() {
    let fixture = Fixture::new();
    let proxy = start_proxy_with_registry(&fixture.config(false), &registry());
    let raw = http_send(proxy.addr(), &post("SIMPLE", ""));
    assert_eq!(parse_status(&raw), 503, "{raw}");
    assert!(parse_body(&raw).contains("missing_evidence"));
    fixture.assert_no_requests();
}

#[test]
fn complexity_policy_rejects_router_bypass_and_publication_mismatch() {
    for mismatch in [false, true] {
        let fixture = Fixture::new();
        let mut config = serde_yaml::to_value(fixture.config(true)).unwrap();
        let filters = config["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
        // Changing provenance leaves the semantic digest valid, but makes this
        // a different publication snapshot from the one the policy validated.
        let alternate = tempfile::NamedTempFile::new().unwrap();
        if mismatch {
            let original = std::fs::read_to_string(fixture.overlay.path()).unwrap();
            std::fs::write(alternate.path(), original.replace("example-only", "other-publication")).unwrap();
            filters[3]["overlay_file"] = alternate.path().to_str().unwrap().into();
        } else {
            filters[3] =
                serde_yaml::from_str("filter: router\nroutes:\n  - path_prefix: /\n    cluster: remote").unwrap();
        }
        let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&config).unwrap()).unwrap();
        let proxy = start_proxy_with_registry(&config, &registry());
        let raw = http_send(proxy.addr(), &post("SIMPLE", ""));
        assert_eq!(parse_status(&raw), 503, "{raw}");
        fixture.assert_no_requests();
    }
}

#[test]
fn complexity_policy_requests_do_not_share_classification_or_selection() {
    let fixture = Fixture::new();
    let proxy = start_proxy_with_registry(&fixture.config(true), &registry());
    std::thread::scope(|scope| {
        for index in 0..16 {
            let address = proxy.addr();
            scope.spawn(move || {
                let (label, pool) = if index % 2 == 0 {
                    ("SIMPLE", "pool-a")
                } else {
                    ("REASONING", "pool-b")
                };
                let raw = http_send(address, &post(label, ""));
                assert_eq!(parse_status(&raw), 200, "{raw}");
                assert_eq!(parse_body(&raw), pool);
            });
        }
    });
    assert_eq!(fixture.small.requests().len(), 8);
    assert_eq!(fixture.reasoning.requests().len(), 8);
    assert!(fixture.remote.requests().is_empty());
}

#[test]
fn complexity_policy_reload_changes_target_and_retains_last_good_on_invalid_update() {
    let fixture = Fixture::new();
    let mut config = serde_yaml::to_value(fixture.config(false)).unwrap();
    // Explicit missing-evidence fallback exercises the production factory and
    // watcher without installing a synthetic classifier in the real server.
    config["filter_chains"][0]["filters"][0]["complexity_policy"]["on_failure"]["missing_evidence"] =
        serde_yaml::from_str("{action: fallback, model: small-model}").unwrap();
    let proxy = praxis_test_utils::start_reloadable_proxy(&serde_yaml::to_string(&config).unwrap());
    let raw = http_send(proxy.addr(), &post("IGNORED", ""));
    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(parse_body(&raw), "pool-a");
    config["filter_chains"][0]["filters"][0]["complexity_policy"]["revision"] = "example-policy-2".into();
    config["filter_chains"][0]["filters"][0]["complexity_policy"]["on_failure"]["missing_evidence"]["model"] =
        "reasoning-model".into();
    proxy.reload(&serde_yaml::to_string(&config).unwrap());
    let raw = http_send(proxy.addr(), &post("IGNORED", ""));
    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(parse_body(&raw), "pool-b");
    config["filter_chains"][0]["filters"][0]["complexity_policy"]["on_failure"]["missing_evidence"]["model"] =
        "remote-model".into();
    proxy.reload(&serde_yaml::to_string(&config).unwrap());
    let raw = http_send(proxy.addr(), &post("IGNORED", ""));
    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(
        parse_body(&raw),
        "pool-b",
        "invalid residency update must retain the prior pipeline"
    );
    assert!(fixture.remote.requests().is_empty());
}
