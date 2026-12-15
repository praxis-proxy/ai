// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Request-local handoff from classification to policy; never populated from headers.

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

/// One received ranking entry; a score is not assumed to be a probability.
#[derive(Clone, Debug)]
pub struct RankedComplexity {
    /// Raw label, validated before it is used or observed.
    pub label: String,
    /// Raw classifier score, in descending received order.
    pub score: f32,
}

/// Transport-neutral request handoff for the complexity policy.
///
/// The classifier adapter inserts this into `ctx.extensions` only for the
/// current request. It must qualify supported input/completeness and validate
/// correlation before publishing. Cancellation ends the request without an
/// outcome. The adapter maps its own failures into the categories below.
#[derive(Clone, Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "request extensions already box the outcome; avoid another allocation for the normal ranking"
)]
pub enum ComplexityEvidence {
    /// Received ranking for the pinned classifier tuple.
    Ranked {
        /// Provenance of these scores.
        revision: ClassifierRevision,
        /// Received order; policy never sorts or chooses a lower-ranked label.
        ranked: Box<[RankedComplexity]>,
    },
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
    /// The adapter detected malformed, incompatible, or uncorrelated evidence.
    InvalidEvidence,
}

/// Canonical runtime failure categories.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClassificationFailure {
    /// The classifier could not run.
    Unavailable,
    /// The classifier or its outbound path could not admit the work.
    Overload,
    /// Classification did not complete within its allowed time.
    Timeout,
}

/// Bounded diagnostic detail. Policy decisions use only the failure category.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClassificationCause {
    /// A local classifier runtime failed.
    Runtime,
    /// Establishing the connection failed.
    Connect,
    /// I/O failed after connection setup.
    Io,
    /// An open circuit prevented the call.
    CircuitOpen,
    /// Local admission could not accept work.
    LocalAdmission,
    /// A local classification deadline elapsed.
    LocalDeadline,
    /// A remote classifier reported a failure.
    Remote,
}

impl ClassificationCause {
    /// Stable diagnostic label for logs and request metadata.
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::Connect => "connect",
            Self::Io => "io",
            Self::CircuitOpen => "circuit_open",
            Self::LocalAdmission => "local_admission",
            Self::LocalDeadline => "local_deadline",
            Self::Remote => "remote",
        }
    }
}

/// Why an adapter skipped classification.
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
    /// Runtime or transport unavailable.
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
    /// Stable observation value; never includes remote error messages.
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
