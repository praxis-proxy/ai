// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Input, provenance, score, and configuration boundaries.

use llm_d_sc::classify::{ClassificationResult, ClassifyStatus, RankedSignal, RankingMode, RuntimeMetadata};

use super::{
    super::complexity_policy::{ComplexityEvidence, EvidenceDefect, NotAttemptedReason},
    *,
};

/// Parse a text conversation through the real extraction boundary.
#[expect(
    clippy::needless_pass_by_value,
    reason = "consume one-off JSON fixtures for readable boundary assertions"
)]
fn extract(value: serde_json::Value) -> Result<String, NotAttemptedReason> {
    input::extract(&serde_json::to_vec(&value).unwrap())
}

#[test]
fn chat_text_v1_preserves_history_and_latest_turn() {
    assert_eq!(extract(serde_json::json!({"messages":[{"role":"system","content":"Be precise."},{"role":"user","content":"First"},{"role":"assistant","content":"Response"},{"role":"user","content":"Now prove it"}]})).unwrap(), "system: Be precise.\n\nuser: First\n\nassistant: Response\n\nuser: Now prove it");
}

#[test]
fn single_user_matches_upstream_bare_input() {
    assert_eq!(
        extract(serde_json::json!({"model":"ignored","messages":[{"role":"user","content":"  factual lookup  "}]}))
            .unwrap(),
        "factual lookup"
    );
}

#[test]
fn text_parts_preserve_order() {
    assert_eq!(extract(serde_json::json!({"messages":[{"role":"user","content":[{"type":"text","text":"first"},{"type":"text","text":"second"}]}]})).unwrap(), "first\nsecond");
}

#[test]
fn unsupported_content_never_silently_loses_context() {
    for value in [
        serde_json::json!({"messages":[{"role":"user","content":[{"type":"text","text":"visible"},{"type":"image_url","image_url":{"url":"hidden"}}]}]}),
        serde_json::json!({"messages":[{"role":"assistant","content":"text","tool_calls":[]}]}),
        serde_json::json!({"messages":[{"role":"tool","content":"hidden tool result"}]}),
        serde_json::json!({"messages":[{"role":"user","content":"text"}],"tools":[]}),
        serde_json::json!({"messages":[]}),
        serde_json::json!({"messages":[{"role":"user","content":"  "}]}),
    ] {
        assert_eq!(extract(value), Err(NotAttemptedReason::UnsupportedInput));
    }
}

#[test]
fn byte_limit_is_exact_and_never_truncates() {
    for (length, accepted) in [(16_384, true), (16_385, false)] {
        let outcome = extract(serde_json::json!({"messages":[{"role":"user","content":"x".repeat(length)}]}));
        assert_eq!(outcome.is_ok(), accepted);
        if !accepted {
            assert_eq!(outcome, Err(NotAttemptedReason::InputLimit));
        }
    }
}

#[test]
fn malformed_and_duplicate_model_members_are_declined() {
    assert_eq!(
        input::extract(br#"{"messages":[]"#),
        Err(NotAttemptedReason::UnsupportedInput)
    );
    assert_eq!(
        input::extract(br#"{"model":"a","model":"b","messages":[{"role":"user","content":"hello"}]}"#),
        Err(NotAttemptedReason::UnsupportedInput)
    );
}

/// Fixture identity independent of the downloaded model.
fn metadata() -> RuntimeMetadata {
    RuntimeMetadata {
        classifier_id: "complexity".into(),
        signal: "complexity".into(),
        model_revision: "model-pin".into(),
        tokenizer_revision: "token-pin".into(),
        taxonomy_revision: "taxonomy-pin".into(),
        artifact_digest: Some("digest".into()),
        ranking_mode: RankingMode::TrainedHead,
    }
}

/// Native answer retaining its exact declared provenance.
fn answer() -> ClassificationResult {
    let m = metadata();
    ClassificationResult {
        classifier_id: m.classifier_id,
        model_revision: m.model_revision,
        tokenizer_revision: m.tokenizer_revision,
        taxonomy_revision: m.taxonomy_revision,
        status: ClassifyStatus::Ok,
        ranked: vec![
            RankedSignal {
                id: "SIMPLE".into(),
                score: 0.2,
            },
            RankedSignal {
                id: "REASONING".into(),
                score: 0.8,
            },
        ],
    }
}

#[test]
fn ranking_uses_highest_score_and_preserves_complete_consumer_ranking() {
    let ComplexityEvidence::Classified(value) = result::validate(answer(), &metadata()) else {
        panic!("expected classification")
    };
    assert_eq!(value.ranked().len(), 2);
    assert_eq!(value.ranked().first().unwrap().label, "REASONING");
    assert_eq!(value.ranked().last().unwrap().label, "SIMPLE");
}

#[test]
fn stale_revisions_never_reach_policy() {
    let mut r = answer();
    r.tokenizer_revision = "stale".into();
    assert!(matches!(
        result::validate(r, &metadata()),
        ComplexityEvidence::InvalidEvidence(EvidenceDefect::IncompatibleRevision)
    ));
}

#[test]
fn malformed_scores_labels_duplicates_and_missing_runner_up_are_distinct() {
    for mutate in [0, 1, 2, 3, 4] {
        let mut r = answer();
        match mutate {
            0 => r.ranked.first_mut().unwrap().score = f64::NAN,
            1 => r.ranked.first_mut().unwrap().score = 1.1,
            2 => r.ranked.first_mut().unwrap().id = "unknown".into(),
            3 => r.ranked.first_mut().unwrap().id = "REASONING".into(),
            _ => {
                r.ranked.pop();
            },
        }
        assert!(matches!(
            result::validate(r, &metadata()),
            ComplexityEvidence::InvalidEvidence(_)
        ));
    }
}

#[test]
fn abstention_cannot_carry_contradictory_ranking() {
    let mut r = answer();
    r.status = ClassifyStatus::Abstain;
    assert!(matches!(
        result::validate(r.clone(), &metadata()),
        ComplexityEvidence::InvalidEvidence(_)
    ));
    r.ranked.clear();
    assert!(matches!(
        result::validate(r, &metadata()),
        ComplexityEvidence::Abstained
    ));
}

#[test]
fn zero_limits_and_unknown_fields_fail_before_loading() {
    for fields in [
        "workers: 0\nqueue_bound: 4\ntimeout_ms: 100",
        "workers: 4\nqueue_bound: 0\ntimeout_ms: 100",
        "workers: 4\nqueue_bound: 4\ntimeout_ms: 0",
        "workers: 4\nqueue_bound: 4\ntimeout_ms: 100\nunknown: true",
        "workers: 5\nqueue_bound: 4\ntimeout_ms: 100",
    ] {
        let value = serde_yaml::from_str(&format!("model_dir: /missing\nexpected_digest: invalid\n{fields}")).unwrap();
        let error = SemanticClassifierFilter::from_config(&value).err().unwrap().to_string();
        assert!(
            error.contains(if fields.starts_with("workers: 5") {
                "invalid worker/admission limits"
            } else if fields.contains("unknown:") {
                "unknown field"
            } else {
                "nonzero"
            }),
            "expected configuration validation, got {error}"
        );
    }
}

#[test]
fn completeness_is_explicit_and_delta_is_not_full() {
    let cfg:Config=serde_yaml::from_str("model_dir: /missing\nexpected_digest: invalid\nworkers: 4\nqueue_bound: 4\ntimeout_ms: 100\ncontext_completeness: delta").unwrap();
    assert!(matches!(cfg.context_completeness, ContextCompleteness::Delta));
}


#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one live resident fixture exercises inference and rollback without sharing process-global state between tests"
)]
#[ignore = "requires verified pinned ModelCar; see embedded-classifier guide"]
async fn real_model_filter_and_reload() {
    use crate::test_utils::{make_filter_context, make_request};
    let dir = std::env::var("EMBEDDED_CLASSIFIER_MODEL_DIR").expect("model fixture directory");
    let cfg:serde_yaml::Value=serde_yaml::from_str(&format!("model_dir: {dir}\nexpected_digest: blake3:d6a7f9582d3af81a88673f53c9512427c6d13c35f9fc93ec574840d4841cf995\nworkers: 4\nqueue_bound: 4\ntimeout_ms: 500\ncontext_completeness: full")).unwrap();
    {
        let candidate = SemanticClassifierFilter::from_config(&cfg).unwrap();
        let owner = resident::RESIDENT.lock().unwrap().clone();
        drop(candidate);
        assert!(
            owner.upgrade().is_none(),
            "discarded first candidate must release residency"
        );
        let mut corrected = cfg.clone();
        corrected["workers"] = 3.into();
        assert!(
            SemanticClassifierFilter::from_config(&corrected).is_ok(),
            "corrected candidate can change settings before activation"
        );
    }
    let filter = SemanticClassifierFilter::from_config(&cfg).unwrap();
    let factual = "What is the capital of France?";
    let induction =
        "Prove by mathematical induction that the sum of the first n odd positive integers equals n squared.";
    futures::future::join_all(
        [
            (factual, "SIMPLE"),
            (induction, "REASONING"),
            (factual, "SIMPLE"),
            (induction, "REASONING"),
        ]
        .into_iter()
        .map(|(text, label)| {
            let filter = filter.as_ref();
            async move {
                let request = make_request(http::Method::POST, "/v1/chat/completions");
                let mut ctx = make_filter_context(&request);
                let raw = Bytes::from(
                    serde_json::to_vec(
                        &serde_json::json!({"model":"client","messages":[{"role":"user","content":text}]}),
                    )
                    .unwrap(),
                );
                let mut body = Some(raw.clone());
                assert!(matches!(
                    filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
                    FilterAction::Continue
                ));
                assert_eq!(body, Some(raw));
                assert_eq!(ctx.filter_metadata.get("semantic_classifier.label"), Some(label));
                assert!(matches!(
                    ctx.extensions.get::<ComplexityEvidence>(),
                    Some(ComplexityEvidence::Classified(_))
                ));
            }
        }),
    )
    .await;
    // The trusted caller can impose an earlier cutoff than the configured 500 ms.
    for budget in [Duration::ZERO, Duration::from_millis(1)] {
        let request = make_request(http::Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.extensions
            .insert(ClassificationRequestBudget::Deadline(Instant::now() + budget));
        let raw = Bytes::from(serde_json::json!({"messages":[{"role":"user","content":"Explain in detail how hash tables handle collisions and resizing, with a mathematical complexity analysis."}]}).to_string());
        let mut body = Some(raw.clone());
        assert!(matches!(
            filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(body, Some(raw));
        assert!(matches!(
            ctx.extensions.get::<ComplexityEvidence>(),
            Some(ComplexityEvidence::Failed {
                failure: ClassificationFailure::Timeout,
                cause: ClassificationCause::LocalDeadline
            })
        ));
    }
    for _ in 0..3 {
        assert!(SemanticClassifierFilter::from_config(&cfg).is_ok());
        let mut invalid = cfg.clone();
        invalid["workers"] = 3.into();
        assert!(SemanticClassifierFilter::from_config(&invalid).is_err());
        invalid = cfg.clone();
        invalid["expected_digest"] = "corrupt".into();
        assert!(SemanticClassifierFilter::from_config(&invalid).is_err());
        assert!(SemanticClassifierFilter::from_config(&cfg).is_ok());
    }
}


#[test]
fn ranking_mode_is_honest_and_anchor_scores_are_not_probabilities() {
    let mut expected = metadata();
    expected.ranking_mode = RankingMode::AnchorCosine;
    let mut raw = answer();
    raw.ranked.first_mut().unwrap().score = -0.25;
    assert!(matches!(
        result::validate(raw, &expected),
        ComplexityEvidence::Classified(_)
    ));
    assert_eq!(result::revision(&expected).score_semantics, "llmd-anchor-cosine-f32-v1");
    assert_eq!(
        result::revision(&metadata()).score_semantics,
        "llmd-trained-head-softmax-f32-v1"
    );
}

#[test]
fn role_only_history_and_unknown_message_semantics_are_declined() {
    for value in [
        serde_json::json!({"messages":[{"role":"system","content":""},{"role":"user","content":" "}]}),
        serde_json::json!({"messages":[{"role":"assistant","content":"text","audio":{"id":"unseen-audio"}}]}),
    ] {
        assert_eq!(extract(value), Err(NotAttemptedReason::UnsupportedInput));
    }
}


#[test]
fn warmup_requires_policy_usable_complexity_evidence() {
    assert!(resident::validate_warmup(answer(), &metadata()).is_ok());
    let mut unknown = answer();
    unknown.ranked[0].id = "OTHER_TAXONOMY".into();
    assert!(resident::validate_warmup(unknown, &metadata()).is_err());
    for status in [ClassifyStatus::Abstain, ClassifyStatus::Error] {
        let mut rejected = answer();
        rejected.status = status;
        rejected.ranked.clear();
        assert!(resident::validate_warmup(rejected, &metadata()).is_err());
    }
    let mut invalid = answer();
    invalid.model_revision = "wrong-revision".into();
    assert!(resident::validate_warmup(invalid, &metadata()).is_err());
}

#[test]
fn extraction_expiry_overrides_both_valid_and_declined_input() {
    for extracted in [
        Ok("text".into()),
        Err(NotAttemptedReason::InputLimit),
        Err(NotAttemptedReason::UnsupportedInput),
    ] {
        assert!(matches!(
            checked_extraction(extracted, Instant::now()),
            ControlFlow::Break(ComplexityEvidence::Failed {
                failure: ClassificationFailure::Timeout,
                cause: ClassificationCause::LocalDeadline
            })
        ));
    }
    assert!(matches!(
        checked_extraction(
            Err(NotAttemptedReason::InputLimit),
            Instant::now() + Duration::from_secs(1)
        ),
        ControlFlow::Break(ComplexityEvidence::NotAttempted(NotAttemptedReason::InputLimit))
    ));
    assert_eq!(
        checked_extraction(Ok("text".into()), Instant::now() + Duration::from_secs(1))
            .continue_value()
            .unwrap(),
        "text"
    );
}
