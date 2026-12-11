// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Deterministic policy and composition checks; no live classifier claims.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test assertions and controlled fixtures"
)]

use bytes::Bytes;
use http::Method;
use praxis_filter::{FilterAction, SelectedUpstreamBodyOutcome};

use super::*;
use crate::{
    IntelligentRouteFilter, ModelSelectionFilter,
    test_utils::{make_filter_context, make_request},
};

const OVERLAY: &str = include_str!("../../../../examples/configs/data/complexity-routing-overlay.json");
const EXAMPLE: &str = include_str!("../../../../examples/configs/complexity-policy.yaml");

/// Capture structured fields at all levels, including accidental prompt logs.
fn capture_log_output(run: impl FnOnce()) -> String {
    use std::fmt::Write as _;

    use tracing_subscriber::layer::SubscriberExt as _;
    struct Capture(Arc<std::sync::Mutex<String>>);
    struct Fields<'a>(&'a mut String);
    impl tracing::field::Visit for Fields<'_> {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            write!(self.0, " {}={value:?}", field.name()).unwrap();
        }
    }
    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
        fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
            event.record(&mut Fields(&mut self.0.lock().unwrap()));
        }
    }
    let output = Arc::new(std::sync::Mutex::new(String::new()));
    tracing::subscriber::with_default(tracing_subscriber::registry().with(Capture(Arc::clone(&output))), run);
    std::mem::take(&mut *output.lock().unwrap())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "assert all exported observation fields and privacy together"
)]
fn complexity_policy_metrics_and_logs_have_bounded_labels_and_no_prompt() {
    let (_file, config) = fixture();
    let mut policy = policy(&config);
    policy.config.on_failure.insert(
        DegradeReason::UnknownLabel,
        FailureAction::Fallback {
            model: "small-model".into(),
        },
    );
    let evidence = evidence(&policy, &[("private-unknown-label", 0.9)]);
    let request = make_request(Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&request);
    ctx.extensions.insert(evidence);
    let input = serde_json::json!({"messages":[{"role":"user","content":"private-prompt-513"}]})
        .as_object()
        .unwrap()
        .clone();
    let recorder = metrics_util::debugging::DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    let output = capture_log_output(|| {
        metrics::with_local_recorder(&recorder, || {
            assert_eq!(
                futures::executor::block_on(policy.select_model(&mut ctx, &input)).unwrap(),
                "small-model"
            );
        });
    });
    let snapshots = snapshotter.snapshot().into_vec();
    assert_eq!(snapshots.len(), 1);
    let (key, _, _, value) = &snapshots[0];
    assert_eq!(key.key().name(), "praxis_ai_complexity_policy_decisions_total");
    assert_eq!(value, &metrics_util::debugging::DebugValue::Counter(1));
    let labels: std::collections::BTreeMap<_, _> =
        key.key().labels().map(|label| (label.key(), label.value())).collect();
    for (key, value) in [
        ("chosen_model", "small-model"),
        ("complexity_label", "unknown"),
        ("policy_revision", "example-policy-1"),
        ("outcome", "degraded"),
        ("degrade_reason", "unknown_label"),
    ] {
        assert_eq!(labels.get(key), Some(&value));
        assert!(output.contains(&format!("{key}=\"{value}\"")), "{output}");
    }
    assert!(!output.contains("private-unknown-label"));
    assert!(!output.contains("private-prompt-513"));
    assert!(!format!("{labels:?}").contains("private-unknown-label"));
}

fn fixture() -> (tempfile::NamedTempFile, serde_yaml::Value) {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), OVERLAY).unwrap();
    let example: serde_yaml::Value = serde_yaml::from_str(EXAMPLE).unwrap();
    let mut config = example["filter_chains"][0]["filters"][0].clone();
    config["complexity_policy"]["overlay_file"] = file.path().to_str().unwrap().into();
    (file, config)
}

fn policy(config: &serde_yaml::Value) -> ComplexityPolicy {
    let config: ComplexityPolicyConfig = serde_yaml::from_value(config["complexity_policy"].clone()).unwrap();
    let catalog = RouteSnapshot::from_overlay(OVERLAY.as_bytes()).unwrap();
    config.validate(&catalog).unwrap();
    ComplexityPolicy {
        config,
        catalog_hash: catalog.content_hash,
    }
}

fn evidence(policy: &ComplexityPolicy, labels: &[(&str, f32)]) -> ComplexityEvidence {
    ComplexityEvidence::Ranked {
        revision: policy.config.classifier.clone(),
        ranked: labels
            .iter()
            .map(|(label, score)| RankedComplexity {
                label: (*label).into(),
                score: *score,
            })
            .collect(),
    }
}

#[test]
fn complexity_policy_mapping_margin_and_unmapped_are_deterministic() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    for (labels, expected) in [
        (vec![("SIMPLE", 0.8)], Ok(("small-model", Complexity::Simple))),
        (
            vec![("REASONING", 0.75), ("SIMPLE", 0.5)],
            Ok(("reasoning-model", Complexity::Reasoning)),
        ),
        (
            vec![("REASONING", 0.74), ("SIMPLE", 0.5)],
            Err(DegradeReason::LowMargin),
        ),
        (vec![("REASONING", 0.9)], Err(DegradeReason::MissingMargin)),
        (
            vec![("MEDIUM", 0.9), ("SIMPLE", 0.1)],
            Err(DegradeReason::UnmappedLabel),
        ),
        (vec![("COMPLEX", 0.9)], Err(DegradeReason::UnmappedLabel)),
        (
            vec![("NEW_LABEL", 0.9), ("SIMPLE", 0.1)],
            Err(DegradeReason::UnknownLabel),
        ),
    ] {
        assert_eq!(policy.evaluate(Some(&evidence(&policy, &labels))), expected);
    }
}

#[test]
fn complexity_policy_rejects_bad_rankings_and_unqualified_scores() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    for labels in [
        vec![],
        vec![("SIMPLE", f32::NAN)],
        vec![("SIMPLE", f32::INFINITY)],
        vec![("SIMPLE", 0.1), ("REASONING", 0.9)],
        vec![("SIMPLE", 0.9), ("SIMPLE", 0.1)],
    ] {
        assert_eq!(
            policy.evaluate(Some(&evidence(&policy, &labels))),
            Err(DegradeReason::InvalidEvidence)
        );
    }
    let mut changed = evidence(&policy, &[("SIMPLE", 0.9)]);
    if let ComplexityEvidence::Ranked { revision, .. } = &mut changed {
        revision.tokenizer_revision = "new".into();
    }
    assert_eq!(policy.evaluate(Some(&changed)), Err(DegradeReason::RevisionMismatch));
    assert_eq!(policy.evaluate(None), Err(DegradeReason::MissingEvidence));
    assert_eq!(
        policy.evaluate(Some(&ComplexityEvidence::Unavailable(DegradeReason::RemoteDeadline))),
        Err(DegradeReason::RemoteDeadline)
    );
}

#[test]
fn complexity_policy_config_rejects_unpublished_forbidden_and_optional_maps() {
    let (_file, config) = fixture();
    for model in ["unpublished-model", "remote-model"] {
        let mut changed = config.clone();
        changed["complexity_policy"]["mappings"]["SIMPLE"]["model"] = model.into();
        assert!(ModelSelectionFilter::from_config(&changed).is_err());
        let mut changed = config.clone();
        changed["complexity_policy"]["on_failure"]["low_margin"]["model"] = model.into();
        assert!(ModelSelectionFilter::from_config(&changed).is_err());
    }
    for field in ["cost", "sensitivity"] {
        let mut changed = config.clone();
        changed["complexity_policy"][field] = serde_yaml::Value::Mapping(serde_yaml::Mapping::default());
        assert!(ModelSelectionFilter::from_config(&changed).is_err());
    }
    let mut changed = config.clone();
    changed["mode"] = "respect_client".into();
    assert!(ModelSelectionFilter::from_config(&changed).is_err());
    let mut changed = config.clone();
    changed["complexity_policy"]["on_failure"]["remote_overload"] =
        serde_yaml::from_str("{action: fallback, model: small-model}").unwrap();
    assert!(ModelSelectionFilter::from_config(&changed).is_err());
    for value in ["-.inf", ".nan", "-0.1"] {
        let mut changed = config.clone();
        changed["complexity_policy"]["mappings"]["REASONING"]["min_margin"] = serde_yaml::from_str(value).unwrap();
        assert!(ModelSelectionFilter::from_config(&changed).is_err());
    }
}

#[test]
fn complexity_policy_checks_all_destinations_and_complete_scope() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    let mut catalog = RouteSnapshot::from_overlay(OVERLAY.as_bytes()).unwrap();
    catalog.candidates[2].name = Arc::from("small-model");
    assert!(
        policy.config.validate(&catalog).is_err(),
        "a second forbidden pool must not slip through"
    );
    let mut changed = config;
    changed["complexity_policy"]["expected_overlay_scope"] = serde_yaml::from_str("{}").unwrap();
    assert!(ModelSelectionFilter::from_config(&changed).is_err());
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "check a sequence of selections and a fresh request together"
)]
async fn complexity_policy_selection_is_request_local_and_observable() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    for (input, expected) in [
        ("SIMPLE", "small-model"),
        ("REASONING", "reasoning-model"),
        ("MEDIUM", "small-model"),
    ] {
        let request = make_request(Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.extensions
            .insert(evidence(&policy, &[(input, 0.9), ("COMPLEX", 0.1)]));
        assert_eq!(policy.select_model(&mut ctx, &Map::new()).await.unwrap(), expected);
        assert_eq!(
            ctx.filter_metadata.get("complexity_policy.chosen_model").unwrap(),
            expected
        );
        assert_eq!(
            ctx.filter_metadata.get("complexity_policy.policy_revision").unwrap(),
            "example-policy-1"
        );
        assert!(ctx.cluster.is_none(), "the policy does not select clusters");
        assert!(
            ctx.request_headers_to_set.is_empty(),
            "the policy does not stamp headers"
        );
    }
    let request = make_request(Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&request);
    assert!(
        policy.select_model(&mut ctx, &Map::new()).await.is_err(),
        "previous request evidence must not leak"
    );
}

#[tokio::test]
async fn complexity_policy_preserves_distinct_failures_and_explicit_fallback() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    for reason in [
        DegradeReason::LocalDeadline,
        DegradeReason::RemoteDeadline,
        DegradeReason::LocalOverload,
        DegradeReason::RemoteOverload,
        DegradeReason::Abstained,
        DegradeReason::TransportUnavailable,
    ] {
        let request = make_request(Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.extensions.insert(ComplexityEvidence::Unavailable(reason));
        let rejection = policy.select_model(&mut ctx, &Map::new()).await.unwrap_err();
        assert_eq!(rejection.status, if reason.is_overload() { 429 } else { 503 });
        assert_eq!(
            ctx.filter_metadata.get("complexity_policy.degrade_reason").unwrap(),
            reason.as_str()
        );
        assert!(ctx.extensions.get::<PolicyRouteBinding>().is_none());
    }
    assert_eq!(policy.degrade(DegradeReason::UnmappedLabel).unwrap(), "small-model");
    assert!(policy.degrade(DegradeReason::UnknownLabel).is_err());
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "exercise the complete policy/router/forwarding lifecycle"
)]
async fn complexity_policy_requires_verified_pool_route_before_forwarding() {
    let (file, config) = fixture();
    let policy = policy(&config);
    let filter = ModelSelectionFilter::from_config(&config).unwrap();
    let mut request = make_request(Method::POST, "/v1/chat/completions");
    // Real adapters materialize the pre-read stamp before the request phase.
    request
        .headers
        .insert("x-gateway-model-name", "small-model".parse().unwrap());
    let mut ctx = make_filter_context(&request);
    ctx.extensions.insert(evidence(&policy, &[("SIMPLE", 0.9)]));
    let mut body = Some(Bytes::from_static(b"{\"model\":\"spoof\",\"messages\":[]}"));
    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    ctx.cluster = Some(Arc::from("remote"));
    assert!(matches!(
        filter
            .on_selected_upstream_request_body(&mut ctx, &mut body)
            .await
            .unwrap(),
        SelectedUpstreamBodyOutcome::Reject(_)
    ));
    ctx.cluster = None;
    let router_config =
        serde_yaml::to_value(serde_json::json!({"overlay_file": file.path(), "model_header":"X-Gateway-Model-Name"}))
            .unwrap();
    let router = IntelligentRouteFilter::from_config(&router_config).unwrap();
    assert!(matches!(
        router.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(ctx.cluster.as_deref(), Some("small"));
    assert!(matches!(
        filter
            .on_selected_upstream_request_body(&mut ctx, &mut body)
            .await
            .unwrap(),
        SelectedUpstreamBodyOutcome::Continue
    ));
    ctx.cluster = Some(Arc::from("remote"));
    assert!(matches!(
        filter
            .on_selected_upstream_request_body(&mut ctx, &mut body)
            .await
            .unwrap(),
        SelectedUpstreamBodyOutcome::Reject(_)
    ));
}
