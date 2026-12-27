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
fn raw_body_limit_is_checked_before_json_parsing() {
    let mut raw = serde_json::to_vec(&serde_json::json!({"messages":[{"role":"user","content":"hello"}]})).unwrap();
    raw.resize(input::MAX_BODY_BYTES, b' ');
    assert_eq!(input::extract(&raw).unwrap(), "hello");
    raw.push(b' ');
    assert_eq!(input::extract(&raw), Err(NotAttemptedReason::InputLimit));

    // Invalid JSON above the cap must take the size path rather than parse failure.
    assert_eq!(
        input::extract(&vec![b'['; input::MAX_BODY_BYTES + 1]),
        Err(NotAttemptedReason::InputLimit)
    );
    assert_eq!(
        input::extract(&vec![b'['; input::MAX_BODY_BYTES]),
        Err(NotAttemptedReason::UnsupportedInput)
    );
}

#[test]
fn escaped_text_at_the_text_limit_fits_the_body_budget() {
    let raw = format!(
        "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
        "\\u0061".repeat(16_384)
    );
    assert_eq!(input::extract(raw.as_bytes()).unwrap(), "a".repeat(16_384));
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
pub(super) fn metadata() -> RuntimeMetadata {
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
pub(super) fn answer() -> ClassificationResult {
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


/// Retain nested `ModelCar` files when constructing a loadable replacement.
fn copy_artifact(source: &std::path::Path, target: &std::path::Path) {
    std::fs::create_dir_all(target).unwrap();
    for entry in std::fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        let destination = target.join(entry.file_name());
        if entry.path().is_dir() {
            copy_artifact(&entry.path(), &destination);
        } else {
            std::fs::copy(entry.path(), destination).unwrap();
        }
    }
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
    executor::tests::assert_failed_enable_preserves_pipeline(&cfg).await;
    {
        let candidate = SemanticClassifierFilter::from_config(&cfg).unwrap();
        let owner = std::sync::Weak::clone(&resident::RESIDENT.lock().unwrap().0);
        drop(candidate);
        assert!(
            owner.upgrade().is_none(),
            "discarded first candidate must release residency"
        );
        let mut corrected = cfg.clone();
        corrected["workers"] = 3.into();
        let cutoff = Instant::now() + Duration::from_secs(5);
        loop {
            match SemanticClassifierFilter::from_config(&corrected) {
                Ok(candidate) => {
                    drop(candidate);
                    break;
                },
                Err(error) if error.to_string().contains("draining") && Instant::now() < cutoff => {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                },
                Err(error) => panic!("corrected candidate failed: {error}"),
            }
        }
        while resident::RESIDENT.lock().unwrap().1.upgrade().is_some() {
            assert!(Instant::now() < cutoff, "candidate workers must shut down");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    let replacement = tempfile::tempdir().unwrap();
    copy_artifact(std::path::Path::new(&dir), replacement.path());
    let tokenizer_path = replacement.path().join("tokenizer.json");
    let mut tokenizer: serde_json::Value = serde_json::from_slice(&std::fs::read(&tokenizer_path).unwrap()).unwrap();
    let france = tokenizer["model"]["vocab"]["france"].clone();
    let induction = tokenizer["model"]["vocab"]["induction"].clone();
    assert!(france.is_number() && induction.is_number());
    tokenizer["model"]["vocab"]["france"] = induction;
    tokenizer["model"]["vocab"]["induction"] = france;
    std::fs::write(tokenizer_path, serde_json::to_vec(&tokenizer).unwrap()).unwrap();
    let digest = llm_d_sc::runtime::modelcar_digest(
        replacement.path(),
        llm_d_sc::runtime::modelcar_required_files(replacement.path()),
    )
    .unwrap();
    assert_ne!(digest, resident::QUALIFIED_DIGEST);
    assert!(
        llm_d_sc::classify::CandleClassifier::from_modelcar_with(
            replacement.path(),
            llm_d_sc::taxonomy::ClassifierDefinition::resolve("complexity").unwrap()
        )
        .is_ok()
    );
    let mut changed = cfg.clone();
    changed["model_dir"] = replacement.path().to_str().unwrap().into();
    changed["expected_digest"] = digest.into();
    let error = SemanticClassifierFilter::from_config(&changed)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("unqualified ModelCar"),
        "replacement cannot claim the old policy pins: {error}"
    );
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
    let resident_cfg: Config = serde_yaml::from_value(cfg.clone()).unwrap();
    let runtime = Resident::get(&resident_cfg).unwrap();
    let entered = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let release = Arc::new(std::sync::Barrier::new(2));
    *resident::FORWARD_GATE.lock().unwrap() = Some((Arc::clone(&entered), Arc::clone(&release)));
    let mut pending = Box::pin(
        runtime.classify(
            serde_json::to_vec(&serde_json::json!({"messages":[{"role":"user","content":"native-drain-regression"}]}))
                .unwrap()
                .into(),
            ContextCompleteness::Full,
            Instant::now() + Duration::from_secs(60),
        ),
    );
    assert!(futures::poll!(&mut pending).is_pending());
    tokio::time::timeout(Duration::from_secs(5), async {
        while !entered.load(std::sync::atomic::Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    drop(pending);
    drop(runtime);
    drop(filter);
    let reenable = SemanticClassifierFilter::from_config(&cfg).err().map(|e| e.to_string());
    *resident::FORWARD_GATE.lock().unwrap() = None;
    release.wait();
    assert!(
        reenable.as_deref().is_some_and(|e| e.contains("draining")),
        "old running work must prevent a fresh admission pool"
    );
    let cutoff = Instant::now() + Duration::from_secs(5);
    while resident::RESIDENT.lock().unwrap().1.upgrade().is_some() {
        assert!(
            Instant::now() < cutoff,
            "old inference must finish and release its lease"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        SemanticClassifierFilter::from_config(&cfg).is_ok(),
        "reenable succeeds after drain"
    );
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


#[test]
fn admission_above_native_semaphore_limit_is_rejected_before_model_io() {
    let value = serde_yaml::from_str(&format!(
        "model_dir: /missing\nexpected_digest: invalid\nworkers: 4\nqueue_bound: {}\ntimeout_ms: 100",
        tokio::sync::Semaphore::MAX_PERMITS + 1
    ))
    .unwrap();
    let error = SemanticClassifierFilter::from_config(&value).err().unwrap().to_string();
    assert!(error.contains("invalid worker/admission limits"), "{error}");
}

#[test]
fn message_names_are_identity_metadata_not_classifier_text() {
    let named =
        serde_json::json!({"messages":[{"role":"user","name":"Alice","content":"What is the capital of France?"}]});
    let unnamed = serde_json::json!({"messages":[{"role":"user","content":"What is the capital of France?"}]});
    assert_eq!(extract(named.clone()).unwrap(), extract(unnamed).unwrap());
    for name in [serde_json::Value::Null, serde_json::json!(42)] {
        let mut invalid = named.clone();
        invalid["messages"][0]["name"] = name;
        assert_eq!(extract(invalid), Err(NotAttemptedReason::UnsupportedInput));
    }
}


#[test]
fn classifier_outcome_counter_distinguishes_overload_and_deadline() {
    use metrics_util::debugging::{DebugValue, DebuggingRecorder};

    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        for (failure, cause) in [
            (ClassificationFailure::Overload, ClassificationCause::LocalAdmission),
            (ClassificationFailure::Timeout, ClassificationCause::LocalDeadline),
        ] {
            record_classifier_metrics(&result::failure(failure, cause), Duration::from_millis(4));
        }
    });
    let mut outcomes = Vec::new();
    for (key, _, _, value) in snapshotter.snapshot().into_vec() {
        if key.key().name() == "praxis_ai_classifier_outcomes_total" {
            assert!(matches!(value, DebugValue::Counter(1)));
            let labels = key.key().labels().collect::<Vec<_>>();
            assert_eq!(labels.len(), 1);
            assert_eq!(labels[0].key(), "outcome");
            outcomes.push(labels[0].value().to_owned());
        }
    }
    outcomes.sort_unstable();
    assert_eq!(outcomes, ["deadline", "overload"]);
}

#[test]
fn model_info_exposes_one_bounded_qualified_identity_series() {
    let recorder = metrics_util::debugging::DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    for value in [1.0, 0.0] {
        metrics::with_local_recorder(&recorder, || resident::model_info(value));
        let snapshot = snapshotter.snapshot().into_vec();
        assert_eq!(snapshot.len(), 1);
        let (key, _, _, observed) = &snapshot[0];
        assert_eq!(key.key().name(), "praxis_ai_classifier_model_info");
        let labels: std::collections::BTreeMap<_, _> = key.key().labels().map(|l| (l.key(), l.value())).collect();
        assert_eq!(labels.len(), 4);
        assert_eq!(labels["artifact_digest"], resident::QUALIFIED_DIGEST);
        assert_eq!(labels["model_revision"], "c5f55ef419d268ba843c544dc00988d1e9878044");
        assert_eq!(labels["tokenizer_revision"], labels["model_revision"]);
        assert_eq!(labels["taxonomy_revision"], "scr-default-anchors-v1");
        assert!(matches!(observed, metrics_util::debugging::DebugValue::Gauge(gauge) if f64::from(*gauge) == value));
    }
}
#[cfg(target_os = "linux")]
mod startup;
