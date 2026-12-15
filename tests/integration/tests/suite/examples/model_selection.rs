// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Real HTTP routing through the example, with a controlled semantic integration.

mod participation;

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use bytes::Bytes;
use praxis_ai_filters::{
    ClassificationCause, ClassificationFailure, ClassificationOutcome, ClassifiedEvidence, DegradeReason,
    EvidenceContract, EvidenceDefect, ModelSelectionFilter, NotAttemptedReason, SemanticModelSelector,
};
use praxis_filter::{
    BodyAccess, BodyMode, BodyRequirement, FilterAction, FilterError, FilterFactory, HttpFilter, HttpFilterContext,
    Rejection,
};
use praxis_test_utils::{
    StatefulCapturingBackend, StatefulCapturingGuard, free_port, http_send, parse_body, parse_header, parse_status,
    start_proxy_with_registry,
};
use serde_json::{Map, Value};

/// Retained history, tool/schema order, unknown fields, and escapes must survive selection.
const AUTO_BODY_FIELDS: &str = r#"
"messages": [
  {"role":"user","content":"Hello"},
  {"role":"assistant","content":"Hi"},
  {"role":"user","content":"Now prove a theorem"}
],
"tools": [
  {"type":"function","function":{"name":"zebra","parameters":{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"number","enum":[18446744073709551617,1.23000]}}}}},
  {"type":"function","function":{"name":"alpha","parameters":{"type":"object","properties":{"second":{"type":"boolean"},"first":{"type":"string"}}}}}
],
"extra": {"z":"caf\u00e9","a":[2,1]},
"stream": false
"#;

const AUTO_MODE: &str = r#"mode: auto_route
    semantic_policy:
      margin:
        threshold: 0.5
        score_semantics: raw-logit-v1
        classifier_revision: classifier-1
        model_revision: model-1
        tokenizer_revision: tokenizer-1
        taxonomy_revision: taxonomy-1
      not_attempted: abstain
      fallbacks:
        unavailable: safe-fallback
        abstain: safe-fallback
        invalid_evidence: safe-fallback
        low_margin: safe-fallback"#;

const SEMANTIC_POLICY_VALUE: &str = r#"
margin:
  threshold: 0.5
  score_semantics: raw-logit-v1
  classifier_revision: classifier-1
  model_revision: model-1
  tokenizer_revision: tokenizer-1
  taxonomy_revision: taxonomy-1
not_attempted: abstain
fallbacks:
  unavailable: safe-fallback
  abstain: safe-fallback
  invalid_evidence: safe-fallback
  low_margin: safe-fallback
"#;

/// Counts calls to the synthetic policy mapping; no model classification is simulated.
struct Selector(Arc<AtomicUsize>);

#[async_trait]
impl SemanticModelSelector for Selector {
    async fn select_model(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        request: &Map<String, Value>,
        _: &ClassifiedEvidence,
    ) -> Result<String, Rejection> {
        assert!(
            !request.contains_key("model"),
            "client intent must not bias semantic input"
        );
        assert_eq!(
            ctx.request.method,
            http::Method::POST,
            "selector needs original request context"
        );
        assert_eq!(
            ctx.request.uri.path(),
            "/v1/chat/completions",
            "selector needs original inference path"
        );
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok("reasoning-large".into())
    }

    async fn select_fallback(
        &self,
        _: &mut HttpFilterContext<'_>,
        _: &Map<String, Value>,
        reference: &str,
        _: DegradeReason,
    ) -> Result<Option<String>, Rejection> {
        Ok((reference == "safe-fallback").then(|| "small".to_owned()))
    }
}

/// Producer double for the typed handoff; this is not classifier interoperability evidence.
struct OutcomeFilter(ClassificationOutcome);

#[async_trait]
impl HttpFilter for OutcomeFilter {
    fn name(&self) -> &'static str {
        "test_semantic_outcome"
    }

    async fn on_request(&self, _: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        _: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if end_of_stream && ctx.request.method == http::Method::POST && ctx.request.uri.path() == "/v1/chat/completions"
        {
            ctx.extensions.insert(self.0.clone());
        }
        Ok(FilterAction::Continue)
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(BodyRequirement::Required)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer { max_bytes: None }
    }

    fn needs_request_context(&self) -> bool {
        true
    }
}

#[test]
fn model_selection_respect_routes_explicit_small_and_rejects_unknown() {
    let backends = Backends::new();
    let config = backends.config();
    let proxy = praxis_test_utils::start_proxy(&config);
    let body = r#"{"model":"small","messages":[{"role":"user","content":"Prove a difficult theorem"}],"vendor_extension":1e400}"#;
    let raw = http_send(proxy.addr(), &post(body));
    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(parse_body(&raw), "small-response");
    Backends::assert_request(&backends.small, body, "small");
    let raw = http_send(proxy.addr(), &post(r#"{"model":"unknown","messages":[]}"#));
    assert_eq!(parse_status(&raw), 404, "no catalog route must fail closed: {raw}");
    assert_eq!(backends.small.requests().len(), 1);
    assert!(backends.large.requests().is_empty());
}

#[test]
pub(crate) fn model_selection_auto_routes_missing_and_explicit_model_in_same_conversation() {
    let backends = Backends::new();
    let yaml = serde_yaml::to_string(&backends.config()).unwrap();
    let configured = yaml.replace("mode: respect_client", AUTO_MODE).replace(
        "- filter: model_selection",
        "- filter: test_semantic_outcome\n  - filter: wired_model_selection",
    );
    let config =
        praxis_core::config::Config::from_yaml(&configured).unwrap_or_else(|error| panic!("{error}\n{configured}"));
    let calls = Arc::new(AtomicUsize::new(0));
    let selector: Arc<dyn SemanticModelSelector> = Arc::new(Selector(calls.clone()));
    let mut registry = praxis_ai_filters::build_ai_registry();
    registry
        .register(
            "test_semantic_outcome",
            FilterFactory::Http(Arc::new(|_| Ok(Box::new(OutcomeFilter(healthy_outcome()))))),
        )
        .unwrap();
    registry
        .register(
            "wired_model_selection",
            FilterFactory::Http(Arc::new(move |config| {
                ModelSelectionFilter::from_config_with_selector(config, selector.clone())
            })),
        )
        .unwrap();
    let proxy = start_proxy_with_registry(&config, &registry);
    for supplied in ["", r#""model":"small","#] {
        let body = format!("{{{supplied}{AUTO_BODY_FIELDS}}}");
        let raw = http_send(proxy.addr(), &post(&body));
        assert_eq!(parse_status(&raw), 200, "{raw}");
        assert_eq!(parse_body(&raw), "large-response");
        assert!(
            raw.to_ascii_lowercase()
                .contains("x-gateway-model-name: reasoning-large"),
            "Studio needs the selected identity: {raw}"
        );
        let mut expected: Value = serde_json::from_str(&body).unwrap();
        expected["model"] = "reasoning-large".into();
        let requests = backends.large.requests();
        let request = requests.last().unwrap();
        assert!(
            request.body.contains("18446744073709551617,1.23000"),
            "numeric tokens changed: {}",
            request.body
        );
        praxis_test_utils::body_contract::assert_json_changes_only(
            body.as_bytes(),
            request.body.as_bytes(),
            &["/model"],
        );
        let actual: Value = serde_json::from_str(&request.body).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(
            praxis_test_utils::body_contract::retained_json_order_mismatch(&expected, &actual),
            None,
            "active model selection must retain object-member and nested order"
        );
        assert_stamp_and_length(request, "reasoning-large");
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(backends.small.requests().is_empty());
}

#[test]
fn model_selection_auto_without_policy_map_fails_pipeline_construction() {
    let mut config: serde_yaml::Value = serde_yaml::from_str("mode: auto_route").unwrap();
    config["semantic_policy"] = serde_yaml::from_str(SEMANTIC_POLICY_VALUE).unwrap();
    assert!(ModelSelectionFilter::from_config(&config).is_err());
}

#[test]
fn model_selection_degradation_fallback_and_rejection_reach_only_permitted_targets() {
    let cases = [
        (
            ClassificationOutcome::Failed(ClassificationFailure::Unavailable(ClassificationCause::Runtime)),
            Some("unavailable"),
        ),
        (
            ClassificationOutcome::Failed(ClassificationFailure::Overload(ClassificationCause::Capacity)),
            None,
        ),
        (
            ClassificationOutcome::Failed(ClassificationFailure::Timeout(ClassificationCause::Deadline)),
            Some("timeout"),
        ),
        (ClassificationOutcome::Abstained, Some("abstain")),
        (
            ClassificationOutcome::NotAttempted(NotAttemptedReason::UnsupportedInput),
            Some("not_attempted"),
        ),
        (
            ClassificationOutcome::InvalidEvidence(EvidenceDefect::Malformed),
            Some("invalid_evidence"),
        ),
        (low_margin_outcome(), Some("low_margin")),
    ];
    for (outcome, fallback_case) in cases {
        let backends = Backends::new();
        let mut yaml = serde_yaml::to_value(backends.config()).unwrap();
        configure_mode(&mut yaml, "auto_route");
        let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
        let selection = filters
            .iter()
            .position(|entry| entry["filter"].as_str() == Some("wired_model_selection"))
            .unwrap();
        filters.insert(
            selection,
            serde_yaml::from_str("filter: test_semantic_outcome").unwrap(),
        );
        let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
        let registry = selection_registry_with_outcome(outcome);
        let proxy = start_proxy_with_registry(&config, &registry);
        let raw = http_send(
            proxy.addr(),
            &post(r#"{"model":"reasoning-large","messages":[],"stream":true}"#),
        );
        if fallback_case.is_some() {
            assert_eq!(parse_status(&raw), 200, "{fallback_case:?}: {raw}");
            assert_eq!(backends.small.requests().len(), 1, "{fallback_case:?}");
        } else {
            assert_eq!(parse_status(&raw), 503, "overload: {raw}");
            let envelope: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            assert_eq!(envelope["error"]["code"], "semantic_overload");
            assert!(backends.small.requests().is_empty());
        }
        assert!(backends.large.requests().is_empty(), "{fallback_case:?}");
    }
}

#[test]
fn model_selection_unavailable_without_fallback_dispatches_nothing() {
    let backends = Backends::new();
    let mut yaml = serde_yaml::to_value(backends.config()).unwrap();
    configure_mode(&mut yaml, "auto_route");
    let selection = configured_filter(&mut yaml, "wired_model_selection");
    selection["semantic_policy"]["fallbacks"] = serde_yaml::from_str("{}").unwrap();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    let selection = filters
        .iter()
        .position(|entry| entry["filter"].as_str() == Some("wired_model_selection"))
        .unwrap();
    filters.insert(
        selection,
        serde_yaml::from_str("filter: test_semantic_outcome").unwrap(),
    );
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let registry = selection_registry_with_outcome(ClassificationOutcome::Failed(ClassificationFailure::Unavailable(
        ClassificationCause::Connection,
    )));
    let proxy = start_proxy_with_registry(&config, &registry);
    let raw = http_send(proxy.addr(), &post(r#"{"messages":[]}"#));
    assert_eq!(parse_status(&raw), 503, "{raw}");
    let envelope: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    assert_eq!(envelope["error"]["code"], "semantic_unavailable");
    assert!(backends.small.requests().is_empty());
    assert!(backends.large.requests().is_empty());
}

#[test]
fn model_selection_invalid_or_missing_body_fails_before_pool_forwarding() {
    let backends = Backends::new();
    let proxy = praxis_test_utils::start_proxy(&backends.config());
    for body in [
        "",
        "{",
        "[]",
        r#"{"messages":[]}"#,
        r#"{"model":null}"#,
        r#"{"model":"small","model":"reasoning-large"}"#,
    ] {
        let raw = http_send(proxy.addr(), &post(body));
        assert_eq!(parse_status(&raw), 400, "invalid inference request: {raw}");
    }
    assert!(backends.small.requests().is_empty());
    assert!(backends.large.requests().is_empty());
}

#[test]
fn model_selection_invalid_identities_fail_before_selection_and_pool_forwarding() {
    for mode in ["respect_client", "auto_route"] {
        let backends = Backends::new();
        let mut yaml = serde_yaml::to_value(backends.config()).unwrap();
        configure_mode(&mut yaml, mode);
        let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
        let registry = selection_registry();
        let proxy = start_proxy_with_registry(&config, &registry);
        for model in [
            " small",
            "small ",
            " small ",
            "\tsmall",
            "small\t",
            "\u{a0}small",
            "small\u{a0}",
            "publishers/ns/models/café",
            "模型",
            "model-🚀",
        ] {
            let body = serde_json::json!({"model":model,"messages":[]}).to_string();
            let raw = http_send(proxy.addr(), &post(&body));
            assert_eq!(parse_status(&raw), 400, "invalid model in {mode}: {raw}");
            let envelope: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
            assert_eq!(envelope["error"]["code"], "invalid_model");
            assert!(!raw.to_ascii_lowercase().contains("x-gateway-model-name:"));
        }
        assert!(backends.small.requests().is_empty());
        assert!(backends.large.requests().is_empty());
    }
}

#[test]
fn model_selection_example_rejects_non_post_chat_requests_before_pool_forwarding() {
    for mode in ["respect_client", "auto_route"] {
        let backends = Backends::new();
        let mut yaml = serde_yaml::to_value(backends.config()).unwrap();
        configure_mode(&mut yaml, mode);
        let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
        let registry = selection_registry();
        let proxy = start_proxy_with_registry(&config, &registry);
        for method in ["GET", "HEAD", "PUT", "PATCH", "DELETE", "OPTIONS"] {
            for path in ["/v1/chat/completions", "/v1/chat/completions?stream=true"] {
                for hints in [
                    "X-Gateway-Model-Name: small\r\n",
                    "X-Gateway-Model-Name: reasoning-large\r\n",
                    "X-Gateway-Model-Name: small\r\nx-gateway-model-name: reasoning-large\r\n",
                    "",
                ] {
                    let request = format!(
                        "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{hints}Content-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let raw = http_send(proxy.addr(), &request);
                    assert_eq!(parse_status(&raw), 405, "{mode}, {method}, {path}, {hints:?}: {raw}");
                    assert_eq!(parse_header(&raw, "allow").as_deref(), Some("POST"));
                }
            }
        }
        assert!(
            backends.small.requests().is_empty(),
            "rejected methods must not reach small"
        );
        assert!(
            backends.large.requests().is_empty(),
            "rejected methods must not reach large"
        );
    }
}

#[test]
fn model_selection_non_inference_requests_reach_their_routes_in_both_modes() {
    for mode in ["respect_client", "auto_route"] {
        let backends = Backends::new();
        let mut yaml = serde_yaml::to_value(backends.config()).unwrap();
        configure_mode(&mut yaml, mode);
        let routes = configured_filter(&mut yaml, "router")["routes"]
            .as_sequence_mut()
            .unwrap();
        for path in ["/health", "/v1/models"] {
            routes.push(serde_yaml::to_value(serde_json::json!({"path_prefix":path,"cluster":"small"})).unwrap());
        }
        let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
        let registry = selection_registry();
        let proxy = start_proxy_with_registry(&config, &registry);
        for path in ["/health", "/v1/models"] {
            let request = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            let raw = http_send(proxy.addr(), &request);
            assert_eq!(parse_status(&raw), 200, "{mode}: {raw}");
            assert!(!raw.to_ascii_lowercase().contains("x-gateway-model-name:"));
        }
        assert_eq!(backends.small.requests().len(), 2);
        assert!(backends.large.requests().is_empty());
    }
}

#[test]
fn model_selection_kserve_translation_preserves_public_routing_identity() {
    let backends = Backends::new();
    let mut yaml = serde_yaml::to_value(backends.config()).unwrap();
    configured_filter(&mut yaml, "router")["routes"][0]["headers"]["x-gateway-model-name"] =
        "publishers/ns/models/small".into();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    let router = filters
        .iter()
        .position(|entry| entry["filter"].as_str() == Some("router"))
        .unwrap();
    filters.insert(
        router,
        serde_yaml::from_str("filter: llmisvc_model_provider_resolver\nheader: X-Gateway-Model-Name").unwrap(),
    );
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = praxis_test_utils::start_proxy(&config);
    let body = r#"{"model":"publishers/ns/models/small","messages":[]}"#;
    let request = post(body).replace(
        "X-Gateway-Model-Name: spoof",
        "X-Gateway-Model-Name: publishers/ns/models/spoof",
    );
    let raw = http_send(proxy.addr(), &request);
    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert!(
        raw.to_ascii_lowercase()
            .contains("x-gateway-model-name: publishers/ns/models/small")
    );
    let requests = backends.small.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(serde_json::from_str::<Value>(&request.body).unwrap()["model"], "small");
    assert_stamp_and_length(request, "publishers/ns/models/small");
    assert!(backends.large.requests().is_empty());
}

/// Find the intended filter independently of endpoint-admission entries in the example.
fn configured_filter<'a>(yaml: &'a mut serde_yaml::Value, name: &str) -> &'a mut serde_yaml::Value {
    yaml["filter_chains"][0]["filters"]
        .as_sequence_mut()
        .unwrap()
        .iter_mut()
        .find(|entry| entry["filter"].as_str() == Some(name))
        .unwrap()
}

pub(super) fn configure_mode(yaml: &mut serde_yaml::Value, mode: &str) {
    let filter = configured_filter(yaml, "model_selection");
    filter["mode"] = mode.into();
    if mode == "auto_route" {
        filter["filter"] = "wired_model_selection".into();
        filter["semantic_policy"] = serde_yaml::from_str(SEMANTIC_POLICY_VALUE).unwrap();
    }
}

pub(super) fn selection_registry() -> praxis_filter::FilterRegistry {
    selection_registry_inner(None)
}

fn selection_registry_with_outcome(outcome: ClassificationOutcome) -> praxis_filter::FilterRegistry {
    selection_registry_inner(Some(outcome))
}

fn selection_registry_inner(outcome: Option<ClassificationOutcome>) -> praxis_filter::FilterRegistry {
    let selector: Arc<dyn SemanticModelSelector> = Arc::new(Selector(Arc::new(AtomicUsize::new(0))));
    let mut registry = praxis_ai_filters::build_ai_registry();
    registry
        .register(
            "wired_model_selection",
            FilterFactory::Http(Arc::new(move |config| {
                ModelSelectionFilter::from_config_with_selector(config, selector.clone())
            })),
        )
        .unwrap();
    if let Some(outcome) = outcome {
        registry
            .register(
                "test_semantic_outcome",
                FilterFactory::Http(Arc::new(move |_| Ok(Box::new(OutcomeFilter(outcome.clone()))))),
            )
            .unwrap();
    }
    registry
}

fn evidence_with_margin(margin: f64) -> ClassifiedEvidence {
    ClassifiedEvidence::new(
        EvidenceContract::new("raw-logit-v1", "classifier-1", "model-1", "tokenizer-1", "taxonomy-1").unwrap(),
        [("reasoning".into(), 1.0), ("simple".into(), 1.0 - margin)],
    )
    .unwrap()
}

fn healthy_outcome() -> ClassificationOutcome {
    ClassificationOutcome::Classified(evidence_with_margin(1.0))
}

fn low_margin_outcome() -> ClassificationOutcome {
    ClassificationOutcome::Classified(evidence_with_margin(0.25))
}

/// The actual example, with real listeners and two distinguishable capturing pools.
struct Backends {
    small: StatefulCapturingGuard,
    large: StatefulCapturingGuard,
}

impl Backends {
    fn new() -> Self {
        Self {
            small: StatefulCapturingBackend::new(vec![(200, "small-response".into()), (200, "small-response".into())])
                .start_with_shutdown(),
            large: StatefulCapturingBackend::new(vec![(200, "large-response".into()), (200, "large-response".into())])
                .start_with_shutdown(),
        }
    }

    fn config(&self) -> praxis_core::config::Config {
        super::load_example_config(
            "model-selection.yaml",
            free_port(),
            HashMap::from([
                ("127.0.0.1:3000", self.small.port()),
                ("127.0.0.1:3001", self.large.port()),
            ]),
        )
    }

    fn assert_request(backend: &StatefulCapturingGuard, body: &str, model: &str) {
        let requests = backend.requests();
        assert_eq!(requests.len(), 1, "exactly one request should reach the chosen pool");
        assert_eq!(requests[0].body, body, "respect mode must preserve request bytes");
        assert_stamp_and_length(&requests[0], model);
    }
}

/// Duplicate client stamps must become exactly one trusted value; framing matches the new body.
fn assert_stamp_and_length(request: &praxis_test_utils::CapturedRequest, model: &str) {
    let headers: Vec<_> = request
        .headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .collect();
    let stamps: Vec<_> = headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("x-gateway-model-name"))
        .map(|(_, value)| value.trim())
        .collect();
    assert_eq!(
        stamps,
        [model],
        "duplicate client headers must become one trusted stamp"
    );
    let length = headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .unwrap()
        .1
        .trim()
        .parse::<usize>()
        .unwrap();
    assert_eq!(length, request.body.len(), "core must repair framing after selection");
}

/// Supply duplicate malicious routing hints independently of the body model.
fn post(body: &str) -> String {
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Gateway-Model-Name: spoof\r\nX-Gateway-Model-Name: small\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}
