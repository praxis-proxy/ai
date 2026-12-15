// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Transport-neutral semantic-classification evidence and outcomes.

use std::collections::HashSet;

/// Maximum retained bytes for labels, revisions, and score-semantics names.
const MAX_IDENTIFIER_BYTES: usize = 128;

/// The score and artifact contract under which evidence was produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvidenceContract {
    /// Documented meaning of the producer's raw scores.
    score_semantics: Box<str>,
    /// Classifier implementation/configuration revision.
    classifier_revision: Box<str>,
    /// Classifier model revision.
    model_revision: Box<str>,
    /// Tokenizer revision.
    tokenizer_revision: Box<str>,
    /// Label taxonomy revision.
    taxonomy_revision: Box<str>,
}

impl EvidenceContract {
    /// Build a bounded evidence contract.
    ///
    /// # Errors
    /// Returns the corresponding evidence defect when an identifier is missing
    /// or cannot safely cross the request-scoped handoff.
    pub fn new(
        score_semantics: impl Into<Box<str>>,
        classifier_revision: impl Into<Box<str>>,
        model_revision: impl Into<Box<str>>,
        tokenizer_revision: impl Into<Box<str>>,
        taxonomy_revision: impl Into<Box<str>>,
    ) -> Result<Self, EvidenceDefect> {
        let contract = Self {
            score_semantics: score_semantics.into(),
            classifier_revision: classifier_revision.into(),
            model_revision: model_revision.into(),
            tokenizer_revision: tokenizer_revision.into(),
            taxonomy_revision: taxonomy_revision.into(),
        };
        for revision in [
            contract.score_semantics.as_ref(),
            contract.classifier_revision.as_ref(),
            contract.model_revision.as_ref(),
            contract.tokenizer_revision.as_ref(),
            contract.taxonomy_revision.as_ref(),
        ] {
            if revision.is_empty() {
                return Err(EvidenceDefect::MissingRevision);
            }
            if !bounded_identifier(revision) {
                return Err(EvidenceDefect::InvalidRevision);
            }
        }
        Ok(contract)
    }

    /// Documented raw-score semantics.
    pub fn score_semantics(&self) -> &str {
        &self.score_semantics
    }

    /// Classifier implementation/configuration revision.
    pub fn classifier_revision(&self) -> &str {
        &self.classifier_revision
    }

    /// Classifier model revision.
    pub fn model_revision(&self) -> &str {
        &self.model_revision
    }

    /// Tokenizer revision.
    pub fn tokenizer_revision(&self) -> &str {
        &self.tokenizer_revision
    }

    /// Taxonomy revision used by the labels.
    pub fn taxonomy_revision(&self) -> &str {
        &self.taxonomy_revision
    }
}

/// One producer-ranked label and its unmodified score.
#[derive(Clone, Debug, PartialEq)]
pub struct RankedSignal {
    /// Producer label.
    label: Box<str>,
    /// Unmodified producer score.
    score: f64,
}

impl RankedSignal {
    /// Label published by the producer.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Raw producer score; it is not interpreted as a probability.
    pub fn score(&self) -> f64 {
        self.score
    }
}

/// Structurally validated, producer-ranked classification evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassifiedEvidence {
    /// Artifact and score contract declared by the producer.
    contract: EvidenceContract,
    /// Complete producer ranking in received order.
    ranked: Box<[RankedSignal]>,
    /// Validated top-minus-runner-up difference.
    margin: f64,
}

impl ClassifiedEvidence {
    /// Validate evidence at the producer-adapter boundary without sorting,
    /// normalizing, or fabricating a runner-up.
    ///
    /// # Errors
    /// Returns a bounded defect suitable for `InvalidEvidence`.
    #[expect(
        clippy::too_many_lines,
        reason = "structural evidence validation is one producer-boundary invariant"
    )]
    pub fn new(
        contract: EvidenceContract,
        ranked: impl IntoIterator<Item = (String, f64)>,
    ) -> Result<Self, EvidenceDefect> {
        let ranked: Vec<_> = ranked
            .into_iter()
            .map(|(label, score)| RankedSignal {
                label: label.into_boxed_str(),
                score,
            })
            .collect();
        if ranked.is_empty() {
            return Err(EvidenceDefect::EmptyRanking);
        }
        if ranked.len() == 1 {
            return Err(EvidenceDefect::MissingRunnerUp);
        }
        let mut labels = HashSet::with_capacity(ranked.len());
        for signal in &ranked {
            if !bounded_identifier(&signal.label) {
                return Err(EvidenceDefect::InvalidLabel);
            }
            if !signal.score.is_finite() {
                return Err(EvidenceDefect::NonFiniteScore);
            }
            if !labels.insert(signal.label.as_ref()) {
                return Err(EvidenceDefect::DuplicateLabel);
            }
        }
        if ranked
            .windows(2)
            .any(|pair| matches!(pair, [left, right] if left.score < right.score))
        {
            return Err(EvidenceDefect::UnorderedRanking);
        }
        let top = ranked.first().ok_or(EvidenceDefect::EmptyRanking)?;
        let second = ranked.get(1).ok_or(EvidenceDefect::MissingRunnerUp)?;
        let margin = top.score - second.score;
        if !margin.is_finite() {
            return Err(EvidenceDefect::NonFiniteMargin);
        }
        Ok(Self {
            contract,
            ranked: ranked.into_boxed_slice(),
            margin,
        })
    }

    /// Evidence contract used by the producer.
    pub fn contract(&self) -> &EvidenceContract {
        &self.contract
    }

    /// Complete ranking in producer order.
    pub fn ranked(&self) -> &[RankedSignal] {
        &self.ranked
    }

    /// Top-minus-runner-up margin. Equality with a configured threshold is
    /// not low margin because degradation uses the strict `< T` predicate.
    pub fn margin(&self) -> f64 {
        self.margin
    }
}

/// Bounded, transport-neutral cause retained for observation only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassificationCause {
    /// Classifier runtime or model is unavailable after a healthy build.
    Runtime,
    /// A connection or exchange could not be established.
    Connection,
    /// A circuit breaker rejected the exchange.
    CircuitOpen,
    /// Producer capacity was exhausted.
    Capacity,
    /// Admission could not complete in time.
    Admission,
    /// Classification did not finish before its deadline.
    Deadline,
    /// A structured application/protocol failure had no narrower cause.
    Protocol,
}

impl ClassificationCause {
    /// Bounded observation value; policy must not key on it.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::Connection => "connection",
            Self::CircuitOpen => "circuit_open",
            Self::Capacity => "capacity",
            Self::Admission => "admission",
            Self::Deadline => "deadline",
            Self::Protocol => "protocol",
        }
    }
}

/// Canonical classification failure. Policy keys only on the variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassificationFailure {
    /// Runtime classification is unavailable.
    Unavailable(ClassificationCause),
    /// Classification could not admit work because capacity is exhausted.
    Overload(ClassificationCause),
    /// Classification exceeded its allowed time.
    Timeout(ClassificationCause),
}

/// Why a producer intentionally did not attempt classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotAttemptedReason {
    /// The request shape is outside the documented input profile.
    UnsupportedInput,
    /// The supported input exceeded a documented producer limit.
    InputLimit,
}

/// Structural or compatibility reason evidence is unusable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvidenceDefect {
    /// No handoff value was published.
    Missing,
    /// A required revision was absent.
    MissingRevision,
    /// A revision identifier was unbounded or unsafe.
    InvalidRevision,
    /// Evidence revisions or score semantics do not match policy.
    IncompatibleRevision,
    /// The ranking was empty.
    EmptyRanking,
    /// Margin evaluation had no runner-up.
    MissingRunnerUp,
    /// A label was empty, unbounded, or unsafe.
    InvalidLabel,
    /// A label occurred more than once.
    DuplicateLabel,
    /// A score was NaN or infinite.
    NonFiniteScore,
    /// Top-minus-runner-up overflowed despite finite scores.
    NonFiniteMargin,
    /// Producer order was not descending by score.
    UnorderedRanking,
    /// The producer reported another structured evidence defect.
    Malformed,
}

impl EvidenceDefect {
    /// Bounded observation value for the structural owner.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::MissingRevision => "missing_revision",
            Self::InvalidRevision => "invalid_revision",
            Self::IncompatibleRevision => "incompatible_revision",
            Self::EmptyRanking => "empty_ranking",
            Self::MissingRunnerUp => "missing_runner_up",
            Self::InvalidLabel => "invalid_label",
            Self::DuplicateLabel => "duplicate_label",
            Self::NonFiniteScore => "non_finite_score",
            Self::NonFiniteMargin => "non_finite_margin",
            Self::UnorderedRanking => "unordered_ranking",
            Self::Malformed => "malformed",
        }
    }
}

/// Canonical request-scoped producer handoff consumed by degradation policy.
#[derive(Clone, Debug, PartialEq)]
pub enum ClassificationOutcome {
    /// Structurally validated ranked evidence is available.
    Classified(ClassifiedEvidence),
    /// The producer ran but declined to classify.
    Abstained,
    /// The producer intentionally did not run for documented input reasons.
    NotAttempted(NotAttemptedReason),
    /// Runtime classification failed.
    Failed(ClassificationFailure),
    /// Evidence was missing, malformed, or incompatible.
    InvalidEvidence(EvidenceDefect),
}

/// Check the request-scoped handoff's bounded identifier contract.
fn bounded_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_IDENTIFIER_BYTES
        && value.is_ascii()
        && value.trim() == value
        && !value.chars().any(char::is_control)
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test assertion conveniences")]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests use known-valid constructors and fixed rankings"
)]
mod tests {
    use super::*;

    fn contract() -> EvidenceContract {
        EvidenceContract::new("raw-logit-v1", "classifier-1", "model-1", "tokenizer-1", "taxonomy-1").unwrap()
    }

    #[test]
    fn evidence_validation_does_not_repair_rankings() {
        for (ranked, defect) in [
            (vec![], EvidenceDefect::EmptyRanking),
            (vec![("a".into(), 1.0)], EvidenceDefect::MissingRunnerUp),
            (
                vec![("a".into(), f64::NAN), ("b".into(), 0.0)],
                EvidenceDefect::NonFiniteScore,
            ),
            (
                vec![("a".into(), 0.0), ("b".into(), 1.0)],
                EvidenceDefect::UnorderedRanking,
            ),
            (
                vec![("a".into(), f64::MAX), ("b".into(), -f64::MAX)],
                EvidenceDefect::NonFiniteMargin,
            ),
            (
                vec![("a".into(), 1.0), ("a".into(), 0.0)],
                EvidenceDefect::DuplicateLabel,
            ),
        ] {
            assert_eq!(ClassifiedEvidence::new(contract(), ranked), Err(defect));
        }
    }

    #[test]
    fn evidence_preserves_raw_scores_and_producer_order() {
        let evidence =
            ClassifiedEvidence::new(contract(), [("reasoning".into(), 4.25), ("simple".into(), 3.75)]).unwrap();
        assert_eq!(evidence.margin(), 0.5);
        assert_eq!(evidence.ranked()[0].label(), "reasoning");
        assert_eq!(evidence.ranked()[0].score(), 4.25);
    }

    #[test]
    fn contract_identifiers_are_present_and_bounded() {
        assert_eq!(
            EvidenceContract::new("", "classifier", "model", "tokenizer", "taxonomy"),
            Err(EvidenceDefect::MissingRevision)
        );
        assert_eq!(
            EvidenceContract::new(
                "x".repeat(MAX_IDENTIFIER_BYTES + 1),
                "classifier",
                "model",
                "tokenizer",
                "taxonomy"
            ),
            Err(EvidenceDefect::InvalidRevision)
        );
    }
}
