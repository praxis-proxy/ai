// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Request-local handoff from classification to policy; never populated from headers.

use std::time::Instant;

use serde::Deserialize;

/// Complexity taxonomy understood by the policy configuration.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Complexity {
    /// Factual or otherwise simple request.
    Simple,
    /// Intermediate complexity.
    Medium,
    /// Complex request.
    Complex,
    /// Reasoning-oriented request.
    Reasoning,
}

impl Complexity {
    /// Bounded observation label, independent of untrusted classifier text.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Simple => "SIMPLE",
            Self::Medium => "MEDIUM",
            Self::Complex => "COMPLEX",
            Self::Reasoning => "REASONING",
        }
    }

    /// Interpret only the supported complexity taxonomy.
    pub(super) fn parse(label: &str) -> Option<Self> {
        match label {
            "SIMPLE" => Some(Self::Simple),
            "MEDIUM" => Some(Self::Medium),
            "COMPLEX" => Some(Self::Complex),
            "REASONING" => Some(Self::Reasoning),
            _ => None,
        }
    }
}

/// Exact classifier tuple against which scores and thresholds were qualified.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ClassifierRevision {
    /// Classifier implementation/mode identity.
    pub classifier_id: String,
    /// Model artifact revision.
    pub model_revision: String,
    /// Tokenizer revision.
    pub tokenizer_revision: String,
    /// Label taxonomy revision.
    pub taxonomy_revision: String,
    /// Name of the documented raw-score semantics used to qualify the margin.
    pub score_semantics: String,
}

impl ClassifierRevision {
    /// Apply the same identity bounds to the configured policy and delivery manifest.
    ///
    /// # Errors
    /// Returns an error if any identity is blank, oversized, or unsafe to promote.
    pub fn validate(&self) -> Result<(), praxis_filter::FilterError> {
        for value in [
            &self.classifier_id,
            &self.model_revision,
            &self.tokenizer_revision,
            &self.taxonomy_revision,
            &self.score_semantics,
        ] {
            super::config::validate_name(value)?;
        }
        Ok(())
    }
}

/// One received ranking entry; a score is not assumed to be a probability.
#[derive(Clone, Debug)]
pub struct RankedComplexity {
    /// Raw label, validated before it is used or observed.
    pub label: String,
    /// Raw classifier score, in descending received order.
    pub score: f32,
}

/// Structurally validated evidence. The policy separately checks revision compatibility.
#[derive(Clone, Debug)]
pub struct RankedEvidence {
    /// Provenance of the original scores.
    pub(super) revision: ClassifierRevision,
    /// Complete received order, preserved for downstream consumers.
    ranked: Box<[RankedComplexity]>,
    /// Top validated taxonomy label.
    pub(in crate::inference) top: Complexity,
    /// Raw top-minus-second difference, widened before subtraction.
    pub(in crate::inference) margin: f64,
}

impl RankedEvidence {
    /// Validate the producer's ranking once, retaining its original order and scores.
    ///
    /// # Errors
    /// Rejects a missing runner-up, non-finite score, unknown or duplicate label,
    /// or ascending/out-of-bounds ranking. The embedded producer publishes the returned defect.
    pub fn new(revision: ClassifierRevision, ranked: Box<[RankedComplexity]>) -> Result<Self, EvidenceDefect> {
        let [top, second, ..] = ranked.as_ref() else {
            return Err(if ranked.is_empty() {
                EvidenceDefect::MalformedRanking
            } else {
                EvidenceDefect::MissingRunnerUp
            });
        };
        if ranked.len() > 4 {
            return Err(EvidenceDefect::MalformedRanking);
        }
        for (index, entry) in ranked.iter().enumerate() {
            if !entry.score.is_finite()
                || Complexity::parse(&entry.label).is_none()
                || ranked
                    .iter()
                    .take(index)
                    .any(|prior| prior.label == entry.label || prior.score < entry.score)
            {
                return Err(EvidenceDefect::MalformedRanking);
            }
        }
        let label = Complexity::parse(&top.label).ok_or(EvidenceDefect::MalformedRanking)?;
        let margin = f64::from(top.score) - f64::from(second.score);
        Ok(Self {
            revision,
            ranked,
            top: label,
            margin,
        })
    }

    /// Validated raw ranking in producer order.
    #[must_use]
    pub fn ranked(&self) -> &[RankedComplexity] {
        &self.ranked
    }
}

/// Bounded evidence defect reported by the embedded producer or ranking validator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvidenceDefect {
    /// The embedded producer could not validate its result.
    InvalidResult,
    /// The ranking violated the complexity taxonomy, count, order or score contract.
    MalformedRanking,
    /// Only one score was available.
    MissingRunnerUp,
    /// Evidence came from an incompatible classifier or score contract.
    IncompatibleRevision,
}

impl EvidenceDefect {
    /// Stable evidence defect for observation.
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidResult => "invalid_result",
            Self::MalformedRanking => "malformed_ranking",
            Self::MissingRunnerUp => "missing_runner_up",
            Self::IncompatibleRevision => "incompatible_revision",
        }
    }
}

/// The caller budget already resolved by the embedded producer or request runtime.
///
/// Publish it in request extensions before selection. A missing budget is
/// unknown. The classifier's own cutoff is not the caller's deadline.
#[derive(Clone, Copy, Debug)]
pub enum ClassificationRequestBudget {
    /// The existing absolute deadline for the caller's request.
    Deadline(Instant),
    /// The request runtime determined that the caller has no finite deadline.
    Unbounded,
}

/// Transport-neutral request handoff for the complexity policy.
///
/// The embedded producer inserts this into `ctx.extensions` only for the
/// current request. It must qualify supported input/completeness and validate
/// correlation before publishing. Cancellation ends the request without an
/// outcome. The producer maps runtime failures into the categories below.
#[derive(Clone, Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "request extensions already box the outcome; avoid another allocation for the normal ranking"
)]
pub enum ComplexityEvidence {
    /// Ranked result validated by the producer boundary.
    Classified(RankedEvidence),
    /// The classifier ran but did not produce usable evidence.
    Abstained,
    /// The request was unsupported or exceeded a documented input limit.
    NotAttempted(NotAttemptedReason),
    /// Runtime failure with a bounded cause for observation.
    Failed {
        /// Category used by degradation policy.
        failure: ClassificationFailure,
        /// Diagnostic detail, independent of the fallback decision.
        cause: ClassificationCause,
    },
    /// The embedded producer detected malformed, incompatible, or uncorrelated evidence.
    InvalidEvidence(EvidenceDefect),
}

/// Canonical runtime failure categories.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClassificationFailure {
    /// The classifier could not run.
    Unavailable,
    /// The embedded executor could not admit the work.
    Overload,
    /// Classification did not complete within its allowed time.
    Timeout,
}

/// Bounded diagnostic detail. Policy decisions use only the failure category.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClassificationCause {
    /// A local classifier runtime failed.
    Runtime,
    /// Local admission could not accept work.
    LocalAdmission,
    /// A local classification deadline elapsed.
    LocalDeadline,
}

impl ClassificationCause {
    /// Stable diagnostic label for logs and request metadata.
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::LocalAdmission => "local_admission",
            Self::LocalDeadline => "local_deadline",
        }
    }
}

/// Why the embedded producer skipped classification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NotAttemptedReason {
    /// The request shape was unsupported.
    UnsupportedInput,
    /// The request exceeded a documented input limit.
    InputLimit,
}

impl NotAttemptedReason {
    /// Stable diagnostic label for logs and request metadata.
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedInput => "unsupported_input",
            Self::InputLimit => "input_limit",
        }
    }
}

/// Bounded policy decision vocabulary shared by configuration and observation.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "snake_case")]
pub enum DegradeReason {
    /// The embedded classifier runtime is unavailable.
    Unavailable,
    /// Classification capacity exhausted.
    Overload,
    /// Classification or caller deadline elapsed.
    Timeout,
    /// The classifier declined to classify or intentionally skipped the request.
    Abstain,
    /// Missing, malformed, incompatible, or otherwise unusable evidence.
    InvalidEvidence,
    /// A known top label has no configured mapping.
    UnmappedLabel,
    /// Margin does not meet the configured threshold.
    LowMargin,
}

impl DegradeReason {
    /// Stable observation value; never includes classifier error details.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unavailable => "unavailable",
            Self::Overload => "overload",
            Self::Timeout => "timeout",
            Self::Abstain => "abstain",
            Self::InvalidEvidence => "invalid_evidence",
            Self::UnmappedLabel => "unmapped_label",
            Self::LowMargin => "low_margin",
        }
    }
}
