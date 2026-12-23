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

use std::time::Duration;

use bytes::Bytes;
use http::Method;
use praxis_filter::{FilterAction, SelectedUpstreamBodyOutcome};

use super::*;
use crate::{
    IntelligentRouteFilter, ModelSelectionFilter,
    test_utils::{capture_thread_tracing, make_filter_context, make_request},
};

const OVERLAY: &str = include_str!("../../../../examples/configs/data/complexity-routing-overlay.json");
const EXAMPLE: &str = include_str!("../../../../examples/configs/complexity-policy.yaml");

/// Capture structured fields at all levels, including accidental prompt logs.
fn capture_log_output(run: impl FnOnce()) -> String {
    use std::fmt::Write as _;

    struct Capture(Arc<std::sync::Mutex<String>>);
    struct Fields<'a>(&'a mut String);
    impl tracing::field::Visit for Fields<'_> {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            write!(self.0, " {}={value:?}", field.name()).unwrap();
        }
    }
    impl<S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>>
        tracing_subscriber::Layer<S> for Capture
    {
        fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
            let mut output = self.0.lock().unwrap();
            event.record(&mut Fields(&mut output));
            output.push('\n');
        }

        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            _: &tracing::span::Id,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if attrs.metadata().name() == "semantic_classify" {
                let mut output = self.0.lock().unwrap();
                attrs.record(&mut Fields(&mut output));
                output.push('\n');
            }
        }

        fn on_record(
            &self,
            id: &tracing::span::Id,
            values: &tracing::span::Record<'_>,
            ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if ctx.span(id).is_some_and(|span| span.name() == "semantic_classify") {
                let mut output = self.0.lock().unwrap();
                output.push_str("semantic_classify");
                values.record(&mut Fields(&mut output));
                output.push('\n');
            }
        }
    }
    let output = Arc::new(std::sync::Mutex::new(String::new()));
    let _capture = capture_thread_tracing(Arc::new(Capture(Arc::clone(&output))));
    run();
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
        FailurePolicyReason::InvalidEvidence,
        FailureAction::Fallback {
            model: "small-model".into(),
        },
    );
    let evidence = evidence(&policy, &[("private-unknown-label", 0.9), ("SIMPLE", 0.1)]);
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
        ("complexity_label", "none"),
        ("policy_revision", "example-policy-1"),
        ("outcome", "degraded"),
        ("degrade_reason", "invalid_evidence"),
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
    let mut config = example["filter_chains"][0]["filters"]
        .as_sequence()
        .unwrap()
        .iter()
        .find(|filter| filter["filter"] == "model_selection")
        .unwrap()
        .clone();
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
    RankedEvidence::new(
        policy.config.classifier.clone(),
        labels
            .iter()
            .map(|(label, score)| RankedComplexity {
                label: (*label).into(),
                score: *score,
            })
            .collect(),
    )
    .map_or_else(ComplexityEvidence::InvalidEvidence, ComplexityEvidence::Classified)
}

#[cfg(feature = "llmd-semantic-classifier")]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "check producer and downstream policy fields for the same span"
)]
fn classifier_trace_keeps_ranking_and_reports_policy_fallback() {
    use crate::inference::semantic_classifier::{classification_span, record_classification};

    let (_file, config) = fixture();
    let policy = policy(&config);
    let metadata = trace_metadata(&policy.config.classifier);
    let request = make_request(Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&request);
    let evidence = evidence(&policy, &[("REASONING", 0.625), ("SIMPLE", 0.5)]);
    let output = capture_log_output(|| {
        let span = classification_span(Some("test-request-id"), &metadata);
        record_classification(&span, &evidence, Duration::from_millis(4));
        ctx.extensions.insert(evidence);
        ctx.extensions.insert(ClassificationSpan(span));
        let model = futures::executor::block_on(policy.select_model(&mut ctx, &Map::new())).unwrap();
        assert_eq!(model, "small-model");
        assert!(ctx.extensions.get::<ClassificationSpan>().is_none());
    });
    for field in [
        "semantic_classify top_label=\"REASONING\"",
        "semantic_classify margin=0.125",
        "semantic_classify classify_ms=4.0",
        "semantic_classify degrade_reason=\"low_margin\"",
        "request_id=\"test-request-id\"",
        "model_revision=\"fixture-model-1\"",
        "taxonomy_revision=\"fixture-taxonomy-1\"",
    ] {
        assert!(output.contains(field), "missing {field}: {output}");
    }
}

#[cfg(feature = "llmd-semantic-classifier")]
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "compare both failure paths and the fields intentionally omitted"
)]
fn classifier_trace_distinguishes_deadline_from_overload_without_a_ranking() {
    use crate::inference::semantic_classifier::{classification_span, record_classification};

    let (_file, config) = fixture();
    let policy = policy(&config);
    let model = trace_metadata(&policy.config.classifier);
    for (failure, cause, outcome, reason) in [
        (
            ClassificationFailure::Timeout,
            ClassificationCause::LocalDeadline,
            "deadline",
            "timeout",
        ),
        (
            ClassificationFailure::Overload,
            ClassificationCause::LocalAdmission,
            "overload",
            "overload",
        ),
    ] {
        let request = make_request(Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&request);
        let output = capture_log_output(|| {
            let span = classification_span(ctx.request_id(), &model);
            let evidence = ComplexityEvidence::Failed { failure, cause };
            record_classification(&span, &evidence, Duration::from_millis(4));
            ctx.extensions.insert(evidence);
            ctx.extensions.insert(ClassificationSpan(span));
            let rejected = futures::executor::block_on(policy.select_model(&mut ctx, &Map::new())).unwrap_err();
            assert_eq!(rejected.status, 503);
        });
        assert!(
            output.contains(&format!("semantic_classify outcome=\"{outcome}\"")),
            "{output}"
        );
        assert!(
            output.contains(&format!("semantic_classify degrade_reason=\"{reason}\"")),
            "{output}"
        );
        assert!(
            !output.contains(" top_label=") && !output.contains(" margin="),
            "{output}"
        );
    }
}

/// Revision-qualified metadata for span tests that do not load model weights.
#[cfg(feature = "llmd-semantic-classifier")]
fn trace_metadata(revisions: &ClassifierRevision) -> llm_d_sc::classify::RuntimeMetadata {
    llm_d_sc::classify::RuntimeMetadata {
        classifier_id: revisions.classifier_id.clone(),
        model_revision: revisions.model_revision.clone(),
        tokenizer_revision: revisions.tokenizer_revision.clone(),
        taxonomy_revision: revisions.taxonomy_revision.clone(),
        signal: "complexity".into(),
        artifact_digest: None,
        ranking_mode: llm_d_sc::classify::RankingMode::AnchorCosine,
    }
}

#[test]
fn complexity_policy_mapping_margin_and_unmapped_are_deterministic() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    for (labels, expected) in [
        (
            vec![("SIMPLE", 0.8), ("REASONING", 0.5)],
            Ok(("small-model", Complexity::Simple)),
        ),
        (
            vec![("REASONING", 0.75), ("SIMPLE", 0.5)],
            Ok(("reasoning-model", Complexity::Reasoning)),
        ),
        (
            vec![("REASONING", 0.74), ("SIMPLE", 0.5)],
            Err(DegradeReason::LowMargin),
        ),
        (vec![("REASONING", 0.9)], Err(DegradeReason::InvalidEvidence)),
        (
            vec![("MEDIUM", 0.9), ("SIMPLE", 0.1)],
            Err(DegradeReason::UnmappedLabel),
        ),
        (
            vec![("NEW_LABEL", 0.9), ("SIMPLE", 0.1)],
            Err(DegradeReason::InvalidEvidence),
        ),
    ] {
        assert_eq!(policy.evaluate(Some(&evidence(&policy, &labels))), expected);
    }
}

#[test]
fn complexity_policy_rejects_bad_rankings() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    for labels in [
        vec![],
        vec![("SIMPLE", f32::NAN), ("REASONING", 0.1)],
        vec![("SIMPLE", f32::INFINITY), ("REASONING", 0.1)],
        vec![("SIMPLE", 0.1), ("REASONING", 0.9)],
        vec![("SIMPLE", 0.9), ("SIMPLE", 0.1)],
        vec![("SIMPLE", 0.9), ("UNKNOWN", 0.1)],
        vec![
            ("SIMPLE", 4.0),
            ("MEDIUM", 3.0),
            ("COMPLEX", 2.0),
            ("REASONING", 1.0),
            ("SIMPLE", 0.0),
        ],
    ] {
        assert!(matches!(
            evidence(&policy, &labels),
            ComplexityEvidence::InvalidEvidence(EvidenceDefect::MalformedRanking)
        ));
    }
    assert!(matches!(
        evidence(&policy, &[("SIMPLE", 0.9)]),
        ComplexityEvidence::InvalidEvidence(EvidenceDefect::MissingRunnerUp)
    ));
}

#[test]
fn complexity_policy_rejects_unqualified_score_revisions() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    let mut changed = evidence(&policy, &[("SIMPLE", 0.9), ("COMPLEX", 0.1)]);
    if let ComplexityEvidence::Classified(classified) = &mut changed {
        classified.revision.tokenizer_revision = "new".into();
    }
    assert_eq!(policy.evaluate(Some(&changed)), Err(DegradeReason::InvalidEvidence));
    assert_eq!(policy.evaluate(None), Err(DegradeReason::InvalidEvidence));
    if let ComplexityEvidence::Classified(classified) = &mut changed {
        classified.revision.tokenizer_revision = policy.config.classifier.tokenizer_revision.clone();
        classified.revision.score_semantics = "unqualified-score-kind".into();
    }
    assert_eq!(policy.evaluate(Some(&changed)), Err(DegradeReason::InvalidEvidence));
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
    changed["complexity_policy"]["on_failure"]["overload"] =
        serde_yaml::from_str("{action: fallback, model: small-model}").unwrap();
    assert!(ModelSelectionFilter::from_config(&changed).is_err());
    for value in ["null", "-.inf", ".nan", "-0.1"] {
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
    catalog.candidates[2].admission_state = crate::routing::descriptor::AdmissionState::ExistingOnly;
    assert!(
        policy.config.validate(&catalog).is_err(),
        "draining affinity candidates must also be permitted"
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
#[expect(
    clippy::too_many_lines,
    reason = "verify every embedded classifier failure and its bounded cause"
)]
async fn complexity_policy_preserves_distinct_failures_and_explicit_fallback() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    for (failure, cause, reason) in [
        (
            ClassificationFailure::Timeout,
            ClassificationCause::LocalDeadline,
            DegradeReason::Timeout,
        ),
        (
            ClassificationFailure::Overload,
            ClassificationCause::LocalAdmission,
            DegradeReason::Overload,
        ),
        (
            ClassificationFailure::Unavailable,
            ClassificationCause::Runtime,
            DegradeReason::Unavailable,
        ),
    ] {
        let request = make_request(Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.extensions.insert(ComplexityEvidence::Failed { failure, cause });
        let rejection = policy.select_model(&mut ctx, &Map::new()).await.unwrap_err();
        assert_eq!(rejection.status, 503);
        assert_eq!(
            ctx.filter_metadata.get("complexity_policy.degrade_reason").unwrap(),
            reason.as_str()
        );
        assert_eq!(
            ctx.filter_metadata.get("complexity_policy.classifier_cause"),
            Some(cause.as_str())
        );
        assert!(ctx.extensions.get::<PolicyRouteBinding>().is_none());
    }
    assert_eq!(
        policy.degrade(DegradeReason::UnmappedLabel, true).unwrap(),
        "small-model"
    );
    assert!(policy.degrade(DegradeReason::InvalidEvidence, true).is_err());
}

#[test]
fn complexity_policy_observes_caller_expiry_alongside_classifier_timeout() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    let request = make_request(Method::POST, "/v1/chat/completions");
    let now = Instant::now();
    for (deadline, expired) in [(now, true), (now + Duration::from_secs(60), false)] {
        let mut ctx = make_filter_context(&request);
        ctx.extensions.insert(ClassificationRequestBudget::Deadline(deadline));
        ctx.extensions.insert(ComplexityEvidence::Failed {
            failure: ClassificationFailure::Timeout,
            cause: ClassificationCause::LocalDeadline,
        });

        let output = capture_log_output(|| {
            let rejection = futures::executor::block_on(policy.select_model(&mut ctx, &Map::new())).unwrap_err();
            assert_eq!(rejection.status, 503);
        });
        let metadata = &ctx.filter_metadata;
        assert_eq!(metadata.get("complexity_policy.degrade_reason"), Some("timeout"));
        assert_eq!(
            metadata.get("complexity_policy.classifier_cause"),
            Some("local_deadline")
        );
        let observed_expiry = metadata.get("complexity_policy.caller_deadline_expired");
        assert_eq!(observed_expiry, expired.then_some("true"));
        assert!(output.contains("classifier_cause=\"local_deadline\""), "{output}");
        let expected = format!("caller_deadline_expired={expired}");
        assert!(output.contains(&expected), "{output}");
    }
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
    // Selection integration materializes the pre-read stamp before the request phase.
    request
        .headers
        .insert("x-gateway-model-name", "small-model".parse().unwrap());
    request
        .headers
        .insert("x-request-id", "semantic-route-test".parse().unwrap());
    let mut ctx = make_filter_context(&request);
    ctx.extensions
        .insert(evidence(&policy, &[("SIMPLE", 0.9), ("COMPLEX", 0.1)]));
    let mut body = Some(Bytes::from_static(
        br#"{"model":"spoof","messages":[{"role":"user","content":"private-semantic-route-test"}]}"#,
    ));
    let stamp_log = capture_log_output(|| {
        let action = futures::executor::block_on(filter.on_request_body(&mut ctx, &mut body, true)).unwrap();
        assert!(matches!(action, FilterAction::Continue));
    });
    let decision = stamp_log.find("complexity policy decision").expect("policy event");
    let stamp = stamp_log.find("semantic model stamped").expect("stamp event");
    assert!(decision < stamp, "{stamp_log}");
    assert!(!stamp_log.contains("semantic pool selected"), "{stamp_log}");
    assert!(!stamp_log.contains("private-semantic-route-test"), "{stamp_log}");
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
    let route_log = capture_log_output(|| {
        let action = futures::executor::block_on(router.on_request(&mut ctx)).unwrap();
        assert!(matches!(action, FilterAction::Continue));
    });
    let route_event = route_log
        .lines()
        .find(|line| line.contains("semantic pool selected"))
        .expect("route event");
    assert!(route_event.contains("pool=\"small\""), "{route_event}");
    let stamp_event = stamp_log
        .lines()
        .find(|line| line.contains("semantic model stamped"))
        .expect("stamp event");
    for event in [stamp_event, route_event] {
        assert!(event.contains("chosen_model=\"small-model\""), "{event}");
        assert!(event.contains("request_id=\"semantic-route-test\""), "{event}");
    }
    assert!(!route_log.contains("private-semantic-route-test"), "{route_log}");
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


#[test]
fn complexity_policy_targets_reuse_the_merged_model_identity_contract() {
    let (_file, config) = fixture();
    for model in [
        "",
        " small-model",
        "small-model ",
        "modèle",
        "small\u{7f}",
        &"m".repeat(257),
    ] {
        let mut policy = policy(&config);
        let mut catalog = RouteSnapshot::from_overlay(OVERLAY.as_bytes()).unwrap();
        catalog.candidates[0].name = Arc::from(model);
        policy.config.mappings.get_mut(&Complexity::Simple).unwrap().model = model.into();
        let error = policy.config.validate(&catalog).unwrap_err();
        assert!(error.to_string().contains("model identity contract"), "{error}");

        policy.config.mappings.remove(&Complexity::Simple);
        policy.config.on_failure.clear();
        policy.config.on_failure.insert(
            FailurePolicyReason::LowMargin,
            FailureAction::Fallback { model: model.into() },
        );
        let error = policy.config.validate(&catalog).unwrap_err();
        assert!(
            error.to_string().contains("model identity contract"),
            "fallback: {error}"
        );
    }
}

#[test]
fn complexity_policy_accepts_raw_scores_and_rejects_unknown_runners_up() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    for scores in [[-2.0, -3.0], [20.0, 19.0], [0.75, 0.5]] {
        let evidence = evidence(&policy, &[("REASONING", scores[0]), ("SIMPLE", scores[1])]);
        assert_eq!(
            policy.evaluate(Some(&evidence)),
            Ok(("reasoning-model", Complexity::Reasoning))
        );
    }
    let unknown = evidence(&policy, &[("REASONING", 0.9), ("private-new-label", 0.1)]);
    assert_eq!(policy.evaluate(Some(&unknown)), Err(DegradeReason::InvalidEvidence));
    let tied = evidence(&policy, &[("REASONING", 1.0), ("SIMPLE", 1.0)]);
    assert_eq!(policy.evaluate(Some(&tied)), Err(DegradeReason::LowMargin));
}

#[test]
fn complexity_policy_maps_all_four_labels_when_explicitly_configured() {
    let (_file, config) = fixture();
    let mut policy = policy(&config);
    for label in [Complexity::Medium, Complexity::Complex] {
        policy.config.mappings.insert(
            label,
            config::Mapping {
                model: "small-model".into(),
                min_margin: 0.0,
            },
        );
        assert_eq!(
            policy.evaluate(Some(&evidence(&policy, &[(label.as_str(), 1.0), ("SIMPLE", 0.0)]))),
            Ok(("small-model", label))
        );
    }
}

#[test]
fn complexity_policy_rejects_invalid_publication_before_activation() {
    let (file, config) = fixture();
    let mut changed = config.clone();
    changed["complexity_policy"]["expected_overlay_scope"]["gateway"] = "another-gateway".into();
    assert!(ModelSelectionFilter::from_config(&changed).is_err());
    std::fs::write(file.path(), OVERLAY.replace("small-model", "other-model")).unwrap();
    assert!(
        ModelSelectionFilter::from_config(&config).is_err(),
        "altered content must not pass the stored digest"
    );
}

#[test]
#[ignore = "manual policy evaluation microbenchmark; excludes classifier, transport and routing"]
#[expect(
    clippy::print_stderr,
    reason = "report the explicitly requested microbenchmark result"
)]
fn complexity_policy_evaluation_benchmark() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    let evidence = evidence(
        &policy,
        &[("REASONING", 1.0), ("COMPLEX", 0.6), ("MEDIUM", 0.3), ("SIMPLE", 0.1)],
    );
    let iterations = 1_000_000_u32;
    let started = Instant::now();
    for _ in 0..iterations {
        assert!(
            std::hint::black_box(&policy)
                .evaluate(Some(std::hint::black_box(&evidence)))
                .is_ok()
        );
    }
    let nanos = started.elapsed().as_nanos() / u128::from(iterations);
    eprintln!(
        "complexity_policy: {iterations} four-label, revision-qualified margin evaluations; {nanos} ns/evaluation"
    );
}

#[test]
fn complexity_policy_binding_rejects_pending_identity_changes() {
    let mut request = make_request(Method::POST, "/v1/chat/completions");
    let header = http::HeaderName::from_static("x-gateway-model-name");
    request.headers.insert(header.clone(), "small-model".parse().unwrap());
    let mut ctx = make_filter_context(&request);
    assert!(identity_matches(&ctx, &header, "small-model"));
    ctx.request_headers_to_set
        .push((header.clone(), "small-model".parse().unwrap()));
    assert!(identity_matches(&ctx, &header, "small-model"));
    ctx.request_headers_to_set
        .push((header.clone(), "remote-model".parse().unwrap()));
    assert!(!identity_matches(&ctx, &header, "small-model"));
    ctx.request_headers_to_set.clear();
    ctx.request_headers_to_remove.push(header.clone());
    assert!(!identity_matches(&ctx, &header, "small-model"));
    ctx.request_headers_to_remove.clear();
    ctx.extra_request_headers
        .push(("x-gateway-model-name".into(), "remote-model".into()));
    assert!(!identity_matches(&ctx, &header, "small-model"));
}


#[test]
fn complexity_policy_rejects_control_characters_in_promoted_identities() {
    let (_file, config) = fixture();
    for revision in ["release-2026.12", &"r".repeat(256), &"é".repeat(128)] {
        let mut changed = config.clone();
        changed["complexity_policy"]["revision"] = revision.into();
        assert!(ModelSelectionFilter::from_config(&changed).is_ok());
    }
    for revision in ["a\tb", "a\nb", "a\0b", "a\u{7f}b", "a\u{85}b", "  ", &"r".repeat(257)] {
        let mut changed = config.clone();
        changed["complexity_policy"]["revision"] = revision.into();
        assert!(ModelSelectionFilter::from_config(&changed).is_err(), "{revision:?}");
    }
    for field in [
        "classifier_id",
        "score_semantics",
        "model_revision",
        "tokenizer_revision",
        "taxonomy_revision",
    ] {
        let mut changed = config.clone();
        changed["complexity_policy"]["classifier"][field] = "a\tb".into();
        assert!(ModelSelectionFilter::from_config(&changed).is_err(), "{field}");
    }
}

#[test]
fn complexity_policy_zero_margin_still_requires_two_scores() {
    let (_file, config) = fixture();
    let mut policy = policy(&config);
    let top_only = evidence(&policy, &[("REASONING", 0.75)]);
    let tied = evidence(&policy, &[("REASONING", 0.75), ("SIMPLE", 0.75)]);
    let mapping = policy.config.mappings.get_mut(&Complexity::Reasoning).unwrap();
    mapping.min_margin = 0.0;
    assert_eq!(policy.evaluate(Some(&top_only)), Err(DegradeReason::InvalidEvidence));
    assert_eq!(
        policy.evaluate(Some(&tied)),
        Ok(("reasoning-model", Complexity::Reasoning))
    );
}

#[test]
fn complexity_policy_reject_status_is_validated_during_deserialization() {
    for status in [0, 200, 400, 500, 65535] {
        let yaml = format!("action: reject\nstatus: {status}");
        assert!(serde_yaml::from_str::<FailureAction>(&yaml).is_err(), "{status}");
    }
    for expected in [429, 503] {
        let yaml = format!("action: reject\nstatus: {expected}");
        let FailureAction::Reject { status } = serde_yaml::from_str(&yaml).unwrap() else {
            panic!("expected rejection action");
        };
        assert_eq!(status.get(), expected);
    }
}

#[test]
fn complexity_policy_enforces_failure_statuses_and_timeout_configuration() {
    let (_file, config) = fixture();
    for (reason, action, accepted) in [
        ("overload", "{action: reject, status: 429}", false),
        ("abstain", "{action: reject, status: 429}", false),
        ("low_margin", "{action: reject, status: 429}", false),
        ("timeout", "{action: fallback, model: small-model}", false),
        ("abstain", "{action: reject, status: 503}", true),
        ("low_margin", "{action: reject, status: 503}", true),
        ("unavailable", "{action: reject, status: 429}", true),
    ] {
        let mut changed = config.clone();
        changed["complexity_policy"]["on_failure"][reason] = serde_yaml::from_str(action).unwrap();
        assert_eq!(
            ModelSelectionFilter::from_config(&changed).is_ok(),
            accepted,
            "{reason}: {action}"
        );
    }
}

#[tokio::test]
async fn complexity_policy_duplicate_selection_has_actionable_error() {
    let (_file, config) = fixture();
    let policy = policy(&config);
    let request = make_request(Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&request);
    ctx.extensions
        .insert(evidence(&policy, &[("SIMPLE", 0.9), ("COMPLEX", 0.1)]));
    assert_eq!(policy.select_model(&mut ctx, &Map::new()).await.unwrap(), "small-model");
    let rejection = policy.select_model(&mut ctx, &Map::new()).await.unwrap_err();
    assert_eq!(rejection.status, 503);
    let body: Value = serde_json::from_slice(&rejection.body.unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "policy_order");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Ask your administrator to configure one automatic model selection step")
    );
}
