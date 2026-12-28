// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Real HTTP policy/stamp/authorization/routing with controlled classifier evidence.

#[cfg(feature = "llmd-ext-proc")]
mod pipeline;

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use bytes::Bytes;
use praxis_ai_filters::inference::complexity_policy::{
    ClassificationCause, ClassificationFailure, ClassificationRequestBudget, ClassifierRevision, ComplexityEvidence,
    EvidenceDefect, NotAttemptedReason, RankedComplexity, RankedEvidence,
};
use praxis_filter::{
    BodyAccess, BodyMode, BodyRequirement, FilterAction, FilterError, FilterFactory, HttpFilter, HttpFilterContext,
    Rejection,
};
use praxis_test_utils::{
    StatefulCapturingBackend, StatefulCapturingGuard, free_port, http_send, parse_body, parse_status,
    start_proxy_with_registry,
};

use crate::classifier_conformance::{Scenario, assert_outcomes};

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
        let evidence = fixture_evidence(if label == "LATE-SIMPLE" { "SIMPLE" } else { label });
        match label {
            "TIMEOUT-EXPIRED" | "LATE-SIMPLE" => ctx.extensions.insert(ClassificationRequestBudget::Deadline(
                Instant::now() - Duration::from_secs(1),
            )),
            "TIMEOUT" => ctx.extensions.insert(ClassificationRequestBudget::Deadline(
                Instant::now() + Duration::from_secs(10),
            )),
            "TIMEOUT-UNBOUNDED" => ctx.extensions.insert(ClassificationRequestBudget::Unbounded),
            _ => {},
        }
        ctx.extensions.insert(evidence);
        Ok(FilterAction::Continue)
    }
}

fn fixture_evidence(label: &str) -> ComplexityEvidence {
    match label {
        "OVERLOAD" => ComplexityEvidence::Failed {
            failure: ClassificationFailure::Overload,
            cause: ClassificationCause::LocalAdmission,
        },
        "TIMEOUT" | "TIMEOUT-EXPIRED" | "TIMEOUT-UNKNOWN" | "TIMEOUT-UNBOUNDED" => ComplexityEvidence::Failed {
            failure: ClassificationFailure::Timeout,
            cause: ClassificationCause::LocalDeadline,
        },
        "UNAVAILABLE" => ComplexityEvidence::Failed {
            failure: ClassificationFailure::Unavailable,
            cause: ClassificationCause::Runtime,
        },
        "ABSTAIN" => ComplexityEvidence::Abstained,
        "SKIPPED" => ComplexityEvidence::NotAttempted(NotAttemptedReason::InputLimit),
        "UNSUPPORTED" => ComplexityEvidence::NotAttempted(NotAttemptedReason::UnsupportedInput),
        "INVALID" => ComplexityEvidence::InvalidEvidence(EvidenceDefect::InvalidResult),
        "INCOMPATIBLE" => ComplexityEvidence::InvalidEvidence(EvidenceDefect::IncompatibleRevision),
        _ => RankedEvidence::new(
            ClassifierRevision {
                classifier_id: "fixture-complexity".into(),
                model_revision: "fixture-model-1".into(),
                tokenizer_revision: "fixture-tokenizer-1".into(),
                taxonomy_revision: "fixture-taxonomy-1".into(),
                score_semantics: "fixture-raw-score-v1".into(),
            },
            vec![
                RankedComplexity {
                    label: if label == "LOW-MARGIN" { "REASONING" } else { label }.into(),
                    score: if label == "LOW-MARGIN" { 0.2 } else { 0.9 },
                },
                RankedComplexity {
                    label: "COMPLEX".into(),
                    score: 0.1,
                },
            ]
            .into_boxed_slice(),
        )
        .map_or_else(ComplexityEvidence::InvalidEvidence, ComplexityEvidence::Classified),
    }
}

#[tokio::test]
async fn complexity_policy_fixture_covers_the_producer_contract_cases() {
    assert_outcomes(async |scenario| {
        fixture_evidence(match scenario {
            Scenario::Classified => "SIMPLE",
            Scenario::Abstained => "ABSTAIN",
            Scenario::UnsupportedInput => "UNSUPPORTED",
            Scenario::InputLimit => "SKIPPED",
            Scenario::Unavailable => "UNAVAILABLE",
            Scenario::Overload => "OVERLOAD",
            Scenario::Deadline => "TIMEOUT",
            Scenario::MalformedEvidence => "UNKNOWN",
            Scenario::IncompatibleRevision => "INCOMPATIBLE",
        })
    })
    .await;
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
        if ctx.request.headers.get("x-test-deny").is_some_and(|deny| deny == model) {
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
        let backend = |body: &str| StatefulCapturingBackend::new(vec![(200, body.into()); 500]).start_with_shutdown();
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
        for filter in filters.iter_mut() {
            if filter["filter"] == "model_selection" {
                filter["complexity_policy"]["overlay_file"] = self.overlay.path().to_str().unwrap().into();
            } else if filter["filter"] == "intelligent_route" {
                filter["overlay_file"] = self.overlay.path().to_str().unwrap().into();
            }
        }
        if inject {
            let selection = filters
                .iter()
                .position(|filter| filter["filter"] == "model_selection")
                .unwrap();
            let mut evidence: serde_yaml::Value = serde_yaml::from_str("filter: evidence_fixture").unwrap();
            evidence["conditions"] = filters[selection]["conditions"].clone();
            filters.insert(
                selection + 1,
                serde_yaml::from_str("filter: authorization_witness").unwrap(),
            );
            filters.insert(selection, evidence);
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

fn configured_filter<'a>(config: &'a mut serde_yaml::Value, name: &str) -> &'a mut serde_yaml::Value {
    config["filter_chains"][0]["filters"]
        .as_sequence_mut()
        .unwrap()
        .iter_mut()
        .find(|filter| filter["filter"] == name)
        .unwrap()
}

fn registry() -> praxis_filter::FilterRegistry {
    let mut registry = praxis_ai::build_full_registry(&praxis_test_utils::test_subrequest_client());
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
    post_body(label, extra, body)
}

fn post_body(label: &str, extra: &str, body: &str) -> String {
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
fn complexity_policy_example_reports_decisions_without_prompt_content() {
    const TRACE_ID: &str = "4bf92f3577b34da6a3ce929d0e0e4736";
    const REVISION: &str = "observability-518-fixture";
    let fixture = Fixture::new();
    let log_dir = tempfile::tempdir().unwrap();
    let log_path = log_dir.path().join("access.ndjson");
    let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
    let metrics_addr = format!("127.0.0.1:{}", free_port());
    yaml["admin"]["metrics_address"] = metrics_addr.clone().into();
    configured_filter(&mut yaml, "model_selection")["complexity_policy"]["revision"] = REVISION.into();
    yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap().insert(
        1,
        serde_yaml::to_value(serde_json::json!({
            "filter": "access_log",
            "fields": [
                "request_id", "status", "cluster",
                "metadata.model_selection.effective_model", "metadata.complexity_policy.outcome"
            ],
            "sink": { "type": "file", "path": log_path }
        }))
        .unwrap(),
    );
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = start_proxy_with_registry(&config, &registry());
    let cases = [
        ("SIMPLE", "small-model", "small", "ok", 200),
        ("REASONING", "reasoning-model", "reasoning", "ok", 200),
        ("OVERLOAD", "-", "-", "failed", 503),
        ("TIMEOUT-EXPIRED", "-", "-", "failed", 503),
    ];
    for (input, _, _, _, status) in cases {
        let headers = format!("X-Request-ID: obs-{input}\r\nTraceparent: 00-{TRACE_ID}-00f067aa0ba902b7-01\r\n");
        let response = http_send(proxy.addr(), &post(input, &headers));
        assert_eq!(parse_status(&response), status, "{response}");
    }
    for (backend, label) in [(&fixture.small, "SIMPLE"), (&fixture.reasoning, "REASONING")] {
        let requests = backend.requests();
        let [request] = requests.as_slice() else {
            panic!("{label} reached its pool {} times", requests.len());
        };
        let header_values = |name: &str| {
            request
                .headers
                .lines()
                .filter_map(|line| {
                    let (key, value) = line.split_once(':')?;
                    key.eq_ignore_ascii_case(name).then(|| value.trim())
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(header_values("x-request-id"), [format!("obs-{label}")]);
        let traceparents = header_values("traceparent");
        let [traceparent] = traceparents.as_slice() else {
            panic!("{label} must forward one traceparent: {traceparents:?}");
        };
        let fields: Vec<_> = traceparent.split('-').collect();
        let ["00", trace_id, hop_id, "01"] = fields.as_slice() else {
            panic!("invalid upstream traceparent: {traceparent}");
        };
        assert_eq!(*trace_id, TRACE_ID);
        assert_eq!(hop_id.len(), 16);
        assert_ne!(*hop_id, "00f067aa0ba902b7");
    }

    let deadline = Instant::now() + Duration::from_secs(2);
    let log = loop {
        let log = std::fs::read_to_string(&log_path).unwrap();
        if log.ends_with('\n') && log.lines().count() >= cases.len() {
            break log;
        }
        assert!(Instant::now() < deadline, "incomplete access log: {log}");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(!log.contains("private-marker-513"), "{log}");
    let records: Vec<serde_json::Value> = log.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    assert_eq!(records.len(), cases.len());
    for (input, model, cluster, outcome, status) in cases {
        let record = records
            .iter()
            .find(|record| record["request_id"] == format!("obs-{input}"))
            .unwrap();
        assert_eq!(record["status"], status.to_string(), "{record}");
        assert_eq!(record["cluster"], cluster, "{record}");
        assert_eq!(record["metadata.model_selection.effective_model"], model, "{record}");
        assert_eq!(record["metadata.complexity_policy.outcome"], outcome, "{record}");
    }

    praxis_test_utils::net::wait::wait_for_tcp(&metrics_addr);
    let (status, metrics) = praxis_test_utils::http_get(&metrics_addr, "/metrics", None);
    assert_eq!(status, 200);
    let decision_samples: Vec<_> = metrics
        .lines()
        .filter(|line| line.starts_with("praxis_ai_complexity_policy_decisions_total{"))
        .filter(|line| line.contains(&format!("policy_revision=\"{REVISION}\"")))
        .collect();
    assert_eq!(decision_samples.len(), cases.len(), "{decision_samples:?}");
    for (label, model, outcome, reason) in [
        ("SIMPLE", "small-model", "ok", "none"),
        ("REASONING", "reasoning-model", "ok", "none"),
        ("none", "none", "failed", "overload"),
        ("none", "none", "failed", "timeout"),
    ] {
        assert!(
            decision_samples.iter().any(|sample| {
                sample.contains(&format!("complexity_label=\"{label}\""))
                    && sample.contains(&format!("chosen_model=\"{model}\""))
                    && sample.contains(&format!("outcome=\"{outcome}\""))
                    && sample.contains(&format!("degrade_reason=\"{reason}\""))
                    && sample.ends_with(" 1")
            }),
            "{decision_samples:?}"
        );
    }
    assert!(!metrics.contains("private-marker-513"));
}

#[test]
fn complexity_policy_failures_and_authorization_never_reach_inference() {
    let fixture = Fixture::new();
    let proxy = start_proxy_with_registry(&fixture.config(true), &registry());
    for (label, extra, status) in [
        ("UNKNOWN", "", 503),
        ("OVERLOAD", "", 503),
        ("TIMEOUT", "", 503),
        ("ABSTAIN", "", 503),
        ("SKIPPED", "", 503),
        ("REASONING", "X-Test-Deny: reasoning-model\r\n", 403),
    ] {
        let raw = http_send(proxy.addr(), &post(label, extra));
        assert_eq!(parse_status(&raw), status, "{raw}");
        assert!(!parse_body(&raw).contains("private-marker-513"));
    }
    fixture.assert_no_requests();
}

#[test]
fn complexity_policy_degradation_uses_the_configured_pool_only_while_budget_remains() {
    let fixture = Fixture::new();
    let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
    let failure = &mut configured_filter(&mut yaml, "model_selection")["complexity_policy"]["on_failure"];
    for reason in ["unavailable", "abstain", "invalid_evidence"] {
        failure[reason] = serde_yaml::from_str("{action: fallback, model: small-model}").unwrap();
    }
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = start_proxy_with_registry(&config, &registry());
    for (label, code) in [
        ("OVERLOAD", "overload"),
        ("TIMEOUT-EXPIRED", "timeout"),
        ("TIMEOUT-UNKNOWN", "timeout"),
        ("LATE-SIMPLE", "timeout"),
    ] {
        for stream in [true, false] {
            let body = format!(r#"{{"model":"reasoning-model","messages":[],"stream":{stream}}}"#);
            let raw = http_send(proxy.addr(), &post_body(label, "", &body));
            assert_eq!(parse_status(&raw), 503, "{raw}");
            let payload: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            assert_eq!(payload["error"]["code"], code);
            assert_eq!(payload["error"]["type"], "server_error");
        }
    }
    fixture.assert_no_requests();
    let denied = http_send(proxy.addr(), &post("UNAVAILABLE", "X-Test-Deny: small-model\r\n"));
    assert_eq!(parse_status(&denied), 403, "{denied}");
    fixture.assert_no_requests();
    for label in [
        "UNAVAILABLE",
        "TIMEOUT",
        "TIMEOUT-UNBOUNDED",
        "ABSTAIN",
        "SKIPPED",
        "INVALID",
        "LOW-MARGIN",
    ] {
        let raw = http_send(proxy.addr(), &post(label, ""));
        assert_eq!(parse_status(&raw), 200, "{raw}");
        assert_eq!(parse_body(&raw), "pool-a");
    }
    assert_eq!(fixture.small.requests().len(), 7);
    assert!(fixture.reasoning.requests().is_empty());
    assert!(fixture.remote.requests().is_empty());
}

#[cfg(feature = "token-rate-limit-filter")]
#[test]
fn complexity_policy_reserves_tokens_only_after_successful_selection() {
    let fixture = Fixture::new();
    let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
    let metrics_addr = format!("127.0.0.1:{}", free_port());
    yaml["admin"]["metrics_address"] = metrics_addr.clone().into();
    configured_filter(&mut yaml, "model_selection")["complexity_policy"]["on_failure"]["unavailable"] =
        serde_yaml::from_str("{action: fallback, model: small-model}").unwrap();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    let router = filters
        .iter()
        .position(|filter| filter["filter"] == "intelligent_route")
        .unwrap();
    filters.insert(
        router,
        serde_yaml::from_str(
            "filter: token_rate_limit\nconditions: [{when: {methods: [POST], path: /v1/chat/completions}}]\nbackend: {kind: memory}\nkey: {header: X-Gateway-Model-Name}\nrules:\n  - {name: classifier_fallback_2351, algorithm: sliding_window, window: 1h, capacity: 12, reserved_tokens: 12}",
        )
        .unwrap(),
    );
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = start_proxy_with_registry(&config, &registry());
    praxis_test_utils::net::wait::wait_for_tcp(&metrics_addr);
    let reserved = || {
        let (status, body) = praxis_test_utils::http_get(&metrics_addr, "/metrics", None);
        assert_eq!(status, 200);
        body.lines()
            .find_map(|line| line.strip_prefix("praxis_trl_tokens_reserved_total{rule=\"classifier_fallback_2351\"} "))
            .map_or(0, |count| count.parse::<u64>().unwrap())
    };
    let before = reserved();
    for label in ["OVERLOAD", "TIMEOUT-UNKNOWN", "TIMEOUT-EXPIRED", "INVALID"] {
        assert_eq!(parse_status(&http_send(proxy.addr(), &post(label, ""))), 503);
    }
    assert_eq!(reserved(), before, "selection rejection must create zero reservations");
    fixture.assert_no_requests();

    let accepted = http_send(proxy.addr(), &post("UNAVAILABLE", ""));
    assert_eq!(parse_status(&accepted), 200);
    assert_eq!(parse_body(&accepted), "pool-a");
    assert_eq!(
        reserved(),
        before + 12,
        "the fallback reserves against the real limiter"
    );
    let second = post("UNAVAILABLE", "").replace("forged", "rotated-client-hint");
    assert_eq!(parse_status(&http_send(proxy.addr(), &second)), 429);
    assert_eq!(reserved(), before + 12);
    assert_eq!(fixture.small.requests().len(), 1);
    assert!(fixture.reasoning.requests().is_empty());
    assert!(fixture.remote.requests().is_empty());
}

#[test]
fn complexity_policy_example_without_classifier_fails_closed() {
    let fixture = Fixture::new();
    let proxy = start_proxy_with_registry(&fixture.config(false), &registry());
    let raw = http_send(proxy.addr(), &post("SIMPLE", ""));
    assert_eq!(parse_status(&raw), 503, "{raw}");
    assert!(parse_body(&raw).contains("invalid_evidence"));
    fixture.assert_no_requests();
}

#[test]
fn complexity_policy_rejects_router_bypass_and_publication_mismatch() {
    for mismatch in [false, true] {
        let fixture = Fixture::new();
        let mut config = serde_yaml::to_value(fixture.config(true)).unwrap();
        let router = configured_filter(&mut config, "intelligent_route");
        // Changing provenance leaves the semantic digest valid, but makes this
        // a different publication snapshot from the one the policy validated.
        let alternate = tempfile::NamedTempFile::new().unwrap();
        if mismatch {
            let original = std::fs::read_to_string(fixture.overlay.path()).unwrap();
            std::fs::write(alternate.path(), original.replace("example-only", "other-publication")).unwrap();
            router["overlay_file"] = alternate.path().to_str().unwrap().into();
        } else {
            *router = serde_yaml::from_str("filter: router\nroutes:\n  - path_prefix: /\n    cluster: remote").unwrap();
        }
        let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&config).unwrap()).unwrap();
        let proxy = start_proxy_with_registry(&config, &registry());
        let raw = http_send(proxy.addr(), &post("SIMPLE", ""));
        assert_eq!(parse_status(&raw), 503, "{raw}");
        let body: serde_json::Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        let (code, remedy) = if mismatch {
            ("route_binding_mismatch", "Ask your administrator to align")
        } else {
            ("policy_route_unverified", "Ask your administrator to route")
        };
        assert_eq!(body["error"]["code"], code);
        assert!(body["error"]["message"].as_str().unwrap().contains(remedy));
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
    configured_filter(&mut config, "model_selection")["complexity_policy"]["on_failure"]["invalid_evidence"] =
        serde_yaml::from_str("{action: fallback, model: small-model}").unwrap();
    let proxy = praxis_test_utils::start_reloadable_proxy(&serde_yaml::to_string(&config).unwrap());
    let raw = http_send(proxy.addr(), &post("IGNORED", ""));
    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(parse_body(&raw), "pool-a");
    configured_filter(&mut config, "model_selection")["complexity_policy"]["revision"] = "example-policy-2".into();
    configured_filter(&mut config, "model_selection")["complexity_policy"]["on_failure"]["invalid_evidence"]["model"] =
        "reasoning-model".into();
    proxy.write_config(&serde_yaml::to_string(&config).unwrap());
    let deadline = Instant::now() + Duration::from_secs(10);
    let raw = loop {
        let raw = http_send(proxy.addr(), &post("IGNORED", ""));
        if parse_status(&raw) == 200 && parse_body(&raw) == "pool-b" {
            break raw;
        }
        assert!(Instant::now() < deadline, "policy reload did not reach pool-b: {raw}");
        std::thread::sleep(Duration::from_millis(25));
    };
    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(parse_body(&raw), "pool-b");
    configured_filter(&mut config, "model_selection")["complexity_policy"]["on_failure"]["invalid_evidence"]["model"] =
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


#[test]
fn complexity_policy_omitted_model_uses_evidence_and_preserves_other_body_bytes() {
    let fixture = Fixture::new();
    let proxy = start_proxy_with_registry(&fixture.config(true), &registry());
    let body = r#"{ "messages" : [{"role":"user","content":"private-marker-513"}], "extra":1.2500 }"#;
    for (label, expected, backend, model) in [
        ("SIMPLE", "pool-a", &fixture.small, "small-model"),
        ("REASONING", "pool-b", &fixture.reasoning, "reasoning-model"),
    ] {
        let response = http_send(proxy.addr(), &post_body(label, "", body));
        assert_eq!(parse_status(&response), 200, "{response}");
        assert_eq!(parse_body(&response), expected);
        let requests = backend.requests();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].body.starts_with(body.strip_suffix('}').unwrap()));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&requests[0].body).unwrap()["model"],
            model
        );
    }
    assert!(fixture.remote.requests().is_empty());
}

#[test]
fn complexity_policy_example_rejects_bypasses_before_pool_forwarding() {
    let fixture = Fixture::new();
    let proxy = start_proxy_with_registry(&fixture.config(true), &registry());
    for (method, path, status) in [
        ("GET", "/v1/chat/completions", 405),
        ("PUT", "/v1/chat/completions?attempt=spoof", 405),
        ("HEAD", "/v1/chat/completions", 405),
        ("POST", "/v1/responses", 404),
        ("GET", "/v1/models", 404),
    ] {
        let request = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nX-Gateway-Model-Name: small-model\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let response = http_send(proxy.addr(), &request);
        assert_eq!(parse_status(&response), status, "{method} {path}: {response}");
        if status == 405 {
            assert!(response.to_ascii_lowercase().contains("allow: post"));
        }
    }
    fixture.assert_no_requests();
}

#[cfg(feature = "openai-responses")]
#[test]
fn complexity_policy_backend_translation_keeps_public_routing_and_authorization_identity() {
    let fixture = Fixture::new();
    let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    let router = filters
        .iter()
        .position(|filter| filter["filter"] == "intelligent_route")
        .unwrap();
    filters.insert(
        router,
        serde_yaml::from_str(
            "filter: openai_responses_model_rewrite\nmodel_aliases:\n  small-model: provider-small-v2",
        )
        .unwrap(),
    );
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = start_proxy_with_registry(&config, &registry());
    let response = http_send(proxy.addr(), &post("SIMPLE", ""));
    assert_eq!(parse_status(&response), 200, "{response}");
    assert_eq!(parse_body(&response), "pool-a");
    assert!(
        response
            .to_ascii_lowercase()
            .contains("x-gateway-model-name: small-model")
    );
    let requests = fixture.small.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&requests[0].body).unwrap()["model"],
        "provider-small-v2"
    );
    assert!(
        requests[0]
            .headers
            .to_ascii_lowercase()
            .contains("x-gateway-model-name: small-model")
    );
    assert!(fixture.reasoning.requests().is_empty());
    assert!(fixture.remote.requests().is_empty());
}

#[test]
fn complexity_policy_rejects_late_public_identity_mutation() {
    for change in [
        "request_set: [{name: X-Gateway-Model-Name, value: remote-model}]",
        "request_remove: [X-Gateway-Model-Name]",
        "request_add: [{name: X-Gateway-Model-Name, value: remote-model}]",
    ] {
        let fixture = Fixture::new();
        let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
        yaml["filter_chains"][0]["filters"]
            .as_sequence_mut()
            .unwrap()
            .push(serde_yaml::from_str(&format!("filter: headers\n{change}")).unwrap());
        let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
        let proxy = start_proxy_with_registry(&config, &registry());
        let response = http_send(proxy.addr(), &post("SIMPLE", ""));
        assert_eq!(parse_status(&response), 503, "{change}: {response}");
        fixture.assert_no_requests();
    }
}

#[test]
fn complexity_policy_required_hook_allows_bodyless_non_chat_requests() {
    let fixture = Fixture::new();
    let mut yaml = serde_yaml::to_value(fixture.config(false)).unwrap();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    // Deliberately exercise selection without the example's method/path guards.
    filters.retain(|filter| filter["filter"] != "static_response");
    let selection = filters
        .iter_mut()
        .find(|filter| filter["filter"] == "model_selection")
        .unwrap();
    selection
        .as_mapping_mut()
        .unwrap()
        .remove(serde_yaml::Value::from("conditions"));
    let balancer = filters
        .iter()
        .position(|filter| filter["filter"] == "load_balancer")
        .unwrap();
    filters.insert(balancer, serde_yaml::from_str(
        "filter: router\nconditions:\n  - when:\n      path: /health\nroutes:\n  - path_prefix: /health\n    cluster: small",
    ).unwrap());
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = start_proxy_with_registry(&config, &registry());
    for method in ["GET", "HEAD", "OPTIONS"] {
        let request = format!("{method} /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        let response = http_send(proxy.addr(), &request);
        assert_eq!(parse_status(&response), 200, "{method}: {response}");
        assert!(!response.to_ascii_lowercase().contains("x-gateway-model-name:"));
    }
    // Chat still requires evidence; broad filter matching must not weaken selection.
    let response = http_send(proxy.addr(), &post("SIMPLE", ""));
    assert_eq!(parse_status(&response), 503, "{response}");
    assert!(parse_body(&response).contains("invalid_evidence"));
    assert_eq!(fixture.small.requests().len(), 3);
    assert!(fixture.reasoning.requests().is_empty());
    assert!(fixture.remote.requests().is_empty());
}

/// Exercise the production resolver, including startup/reload contract checks.
fn policy_pipeline_error(config: &praxis_core::config::Config) -> String {
    let client = praxis_ai::create_subrequest_client(config);
    praxis_ai::resolve_pipelines(
        config,
        &registry(),
        &Arc::new(HashMap::new()),
        &praxis_core::kv::KvStoreRegistry::new(),
        &praxis_ai::InFlightRegistry::new(),
        &client,
    )
    .err()
    .expect("unsafe policy pipeline must be rejected")
    .to_string()
}

#[test]
fn complexity_policy_server_rejects_branch_bypass_before_activation() {
    for rejoin in ["lb", "terminal"] {
        let fixture = Fixture::new();
        let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
        let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
        let selection = filters
            .iter()
            .position(|filter| filter["filter"] == "model_selection")
            .unwrap();
        let branch = format!(
            "filter: headers\nrequest_set: [{{name: X-Branch-Host, value: seen}}]\nbranch_chains:\n  - name: bypass-lb\n    rejoin: {rejoin}\n    chains:\n      - name: bypass-route\n        filters:\n          - filter: router\n            routes: [{{path_prefix: /, cluster: remote}}]"
        );
        filters.insert(selection, serde_yaml::from_str(&branch).unwrap());
        configured_filter(&mut yaml, "load_balancer")["name"] = "lb".into();
        let mut config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
        config.insecure_options.skip_pipeline_validation = rejoin == "terminal";
        assert!(policy_pipeline_error(&config).contains("branches before model_selection"));
        fixture.assert_no_requests();
    }
}

#[test]
fn complexity_policy_server_rejects_stamped_header_conditions() {
    let fixture = Fixture::new();
    let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
    configured_filter(&mut yaml, "model_selection")["conditions"] =
        serde_yaml::from_str("- unless: {headers_present: [X-Gateway-Model-Name]}").unwrap();
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    assert!(policy_pipeline_error(&config).contains("method/path predicates"));
    // Inherited chain conditions must be checked after expansion too.
    configured_filter(&mut yaml, "model_selection")["conditions"] = serde_yaml::Value::Sequence(Vec::new());
    yaml["filter_chains"][0]["conditions"] =
        serde_yaml::from_str("- unless: {headers_present: [X-Gateway-Model-Name]}").unwrap();
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    assert!(policy_pipeline_error(&config).contains("method/path predicates"));
    fixture.assert_no_requests();
}

#[test]
fn complexity_policy_late_branch_cannot_change_the_verified_pool() {
    for rejoin in ["lb", "terminal"] {
        let fixture = Fixture::new();
        let mut yaml = serde_yaml::to_value(fixture.config(true)).unwrap();
        configured_filter(&mut yaml, "load_balancer")["name"] = "lb".into();
        let mut branch_balancer = configured_filter(&mut yaml, "load_balancer").clone();
        branch_balancer
            .as_mapping_mut()
            .unwrap()
            .remove(serde_yaml::Value::from("name"));
        let router = configured_filter(&mut yaml, "intelligent_route");
        router["branch_chains"] = serde_yaml::from_str(&format!("- name: late-route\n  rejoin: {rejoin}\n  chains:\n    - name: change-cluster\n      filters:\n        - filter: router\n          routes: [{{path_prefix: /, cluster: remote}}]")).unwrap();
        if rejoin == "terminal" {
            // A terminal branch must select an endpoint itself to reach forwarding.
            router["branch_chains"][0]["chains"][0]["filters"]
                .as_sequence_mut()
                .unwrap()
                .push(branch_balancer);
        }
        let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
        let proxy = start_proxy_with_registry(&config, &registry());
        let response = http_send(proxy.addr(), &post("SIMPLE", ""));
        assert_eq!(parse_status(&response), 503, "{rejoin}: {response}");
        let body: serde_json::Value = serde_json::from_str(&parse_body(&response)).unwrap();
        assert_eq!(body["error"]["code"], "policy_route_unverified");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("Ask your administrator to route")
        );
        fixture.assert_no_requests();
    }
}

#[test]
fn complexity_policy_preserves_the_configured_request_size_ceiling() {
    let fixture = Fixture::new();
    let mut config = fixture.config(true);
    // Keep the listener's configured ceiling above Core's default JSON bound.
    let ceiling = 12 * 1024 * 1024;
    config.body_limits.max_buffer_bytes = ceiling.try_into().unwrap();
    config.body_limits.max_request_bytes = Some(ceiling);
    let proxy = start_proxy_with_registry(&config, &registry());
    let body = format!(
        r#"{{"model":"client-choice","messages":[{{"role":"user","content":"{}"}}]}}"#,
        "x".repeat(11 * 1024 * 1024)
    );
    let response = http_send(proxy.addr(), &post_body("SIMPLE", "", &body));
    assert_eq!(parse_status(&response), 200, "{response}");
    assert_eq!(parse_body(&response), "pool-a");
    let too_large = format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}]}}"#,
        "x".repeat(ceiling)
    );
    let response = http_send(proxy.addr(), &post_body("SIMPLE", "", &too_large));
    assert_eq!(parse_status(&response), 413, "{response}");
    assert_eq!(fixture.small.requests().len(), 1);
    assert!(fixture.reasoning.requests().is_empty());
    assert!(fixture.remote.requests().is_empty());
}

#[test]
fn complexity_policy_server_accepts_inert_mcp_schema_examples() {
    for enabled in [false, true] {
        let fixture = Fixture::new();
        let mut yaml = serde_yaml::to_value(fixture.config(false)).unwrap();
        let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
        if !enabled {
            filters.retain(|filter| filter["filter"] != "model_selection");
        }
        filters.insert(0, serde_yaml::from_str(
            "filter: mcp\nconditions: [{when: {path: /mcp}}]\nservers:\n  - name: tools\n    cluster: small\n    tools:\n      - name: echo\n        input_schema: {type: object, examples: [{filter: model_selection, complexity_policy: {}}]}",
        ).unwrap());
        let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
        let client = praxis_ai::create_subrequest_client(&config);
        let result = praxis_ai::resolve_pipelines(
            &config,
            &registry(),
            &Arc::new(HashMap::new()),
            &praxis_core::kv::KvStoreRegistry::new(),
            &praxis_ai::InFlightRegistry::new(),
            &client,
        );
        assert!(result.is_ok(), "policy enabled={enabled}: {:?}", result.err());
        fixture.assert_no_requests();
    }
}
