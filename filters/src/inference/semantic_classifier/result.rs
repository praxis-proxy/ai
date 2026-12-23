// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Native result validation and handoff to the existing transport-neutral policy.

use llm_d_sc::classify::{ClassificationResult, ClassifyError, ClassifyStatus, RankingMode, RuntimeMetadata};

use crate::inference::complexity_policy::{
    ClassificationCause, ClassificationFailure, ClassifierRevision, ComplexityEvidence, EvidenceDefect,
    NotAttemptedReason, RankedComplexity, RankedEvidence,
};

/// Name the loaded decision rule, never assuming that all artifacts ship a head.
pub(super) fn score_semantics(mode: RankingMode) -> &'static str {
    match mode {
        RankingMode::TrainedHead => "llmd-trained-head-softmax-f32-v1",
        RankingMode::AnchorCosine => "llmd-anchor-cosine-f32-v1",
    }
}

/// Preserve declared revisions and identify score interpretation explicitly.
pub(super) fn revision(metadata: &RuntimeMetadata) -> ClassifierRevision {
    ClassifierRevision {
        classifier_id: metadata.classifier_id.clone(),
        model_revision: metadata.model_revision.clone(),
        tokenizer_revision: metadata.tokenizer_revision.clone(),
        taxonomy_revision: metadata.taxonomy_revision.clone(),
        score_semantics: score_semantics(metadata.ranking_mode).to_owned(),
    }
}

/// A native function call supplies correlation; validate its artifact provenance.
pub(super) fn validate(result: ClassificationResult, expected: &RuntimeMetadata) -> ComplexityEvidence {
    if result.classifier_id != expected.classifier_id
        || result.model_revision != expected.model_revision
        || result.tokenizer_revision != expected.tokenizer_revision
        || result.taxonomy_revision != expected.taxonomy_revision
    {
        return ComplexityEvidence::InvalidEvidence(EvidenceDefect::IncompatibleRevision);
    }
    match result.status {
        ClassifyStatus::Ok => ranking(result.ranked, expected),
        ClassifyStatus::Error => failure(ClassificationFailure::Unavailable, ClassificationCause::Runtime),
        ClassifyStatus::Abstain if result.ranked.is_empty() => ComplexityEvidence::Abstained,
        ClassifyStatus::Abstain => ComplexityEvidence::InvalidEvidence(EvidenceDefect::InvalidResult),
    }
}

/// Map native errors without exposing internal details or changing policy meaning.
pub(super) fn from_runtime(
    answer: Result<ClassificationResult, ClassifyError>,
    metadata: &RuntimeMetadata,
) -> ComplexityEvidence {
    match answer {
        Ok(answer) => validate(answer, metadata),
        Err(ClassifyError::Unavailable(reason)) if reason == super::resident::INPUT_LIMIT => {
            ComplexityEvidence::NotAttempted(NotAttemptedReason::InputLimit)
        },
        Err(ClassifyError::RequestExpired) => {
            failure(ClassificationFailure::Timeout, ClassificationCause::LocalDeadline)
        },
        Err(_) => failure(ClassificationFailure::Unavailable, ClassificationCause::Runtime),
    }
}

/// Match upstream's f32 protobuf scores at the shared policy boundary.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "the existing policy and upstream protobuf both use f32; score semantics name this conversion"
)]
fn ranking(raw: Vec<llm_d_sc::classify::RankedSignal>, expected: &RuntimeMetadata) -> ComplexityEvidence {
    if raw.iter().any(|v| {
        !v.score.is_finite() || (expected.ranking_mode == RankingMode::TrainedHead && !(0.0..=1.0).contains(&v.score))
    }) {
        return ComplexityEvidence::InvalidEvidence(EvidenceDefect::MalformedRanking);
    }
    let mut ranked: Vec<_> = raw
        .into_iter()
        .map(|v| RankedComplexity {
            label: v.id,
            score: v.score as f32,
        })
        .collect();
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    match RankedEvidence::new(revision(expected), ranked.into_boxed_slice()) {
        Ok(evidence) => ComplexityEvidence::Classified(evidence),
        Err(defect) => ComplexityEvidence::InvalidEvidence(defect),
    }
}

/// Produce typed errors without leaking library errors or request data.
pub(super) const fn failure(failure: ClassificationFailure, cause: ClassificationCause) -> ComplexityEvidence {
    ComplexityEvidence::Failed { failure, cause }
}

/// Closed metric and access-log vocabulary, independent of policy application.
pub(super) const fn outcome(evidence: &ComplexityEvidence) -> &'static str {
    match evidence {
        ComplexityEvidence::Classified(_) => "classified",
        ComplexityEvidence::Abstained => "abstained",
        ComplexityEvidence::NotAttempted(NotAttemptedReason::InputLimit) => "input_limit",
        ComplexityEvidence::NotAttempted(NotAttemptedReason::UnsupportedInput) => "unsupported_input",
        ComplexityEvidence::Failed {
            failure: ClassificationFailure::Timeout,
            ..
        } => "deadline",
        ComplexityEvidence::Failed {
            failure: ClassificationFailure::Overload,
            ..
        } => "overload",
        ComplexityEvidence::Failed {
            failure: ClassificationFailure::Unavailable,
            ..
        } => "unavailable",
        ComplexityEvidence::InvalidEvidence(_) => "invalid_evidence",
    }
}
