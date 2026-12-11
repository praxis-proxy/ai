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
}

/// One received ranking entry; a score is not assumed to be a probability.
#[derive(Clone, Debug)]
pub struct RankedComplexity {
    /// Raw label, validated before it is used or observed.
    pub label: String,
    /// Raw classifier score, in descending received order.
    pub score: f32,
}

/// Provisional consumer projection of #2338’s validated, correlated complexity evidence.
///
/// The classifier adapter inserts this into `ctx.extensions` only for the
/// current request. It must qualify supported input/completeness and validate
/// correlation before publishing. This type neither implements transport nor
/// claims to be the still-unmerged #2338 wire/client API.
#[derive(Clone, Debug)]
pub enum ComplexityEvidence {
    /// Received ranking for the pinned classifier tuple (possibly top-k only).
    Ranked {
        /// Provenance of these scores.
        revision: ClassifierRevision,
        /// Received order; policy never sorts or chooses a lower-ranked label.
        ranked: Box<[RankedComplexity]>,
    },
    /// Distinct failure handed to the configured degradation policy.
    Unavailable(DegradeReason),
}

/// Bounded failure vocabulary shared with the degradation integration.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "snake_case")]
pub enum DegradeReason {
    /// No classifier evidence was installed for this request.
    MissingEvidence,
    /// The classifier declined to classify.
    Abstained,
    /// Input shape or size was outside the qualified classifier contract.
    UnsupportedInput,
    /// Local admission rejected the call.
    LocalOverload,
    /// Server returned `RESOURCE_EXHAUSTED`.
    RemoteOverload,
    /// Local deadline expired.
    LocalDeadline,
    /// Server reported `DEADLINE_EXCEEDED`.
    RemoteDeadline,
    /// Transport/connectivity failure.
    TransportUnavailable,
    /// Classifier reported application unavailability.
    ApplicationUnavailable,
    /// Other explicit classifier rejection.
    ClassifierRejected,
    /// Malformed, uncorrelated, or otherwise unusable evidence.
    InvalidEvidence,
    /// Scores came from a different classifier/model/tokenizer/taxonomy tuple.
    RevisionMismatch,
    /// A received label is outside the supported taxonomy.
    UnknownLabel,
    /// A known top label has no configured mapping.
    UnmappedLabel,
    /// The required top-versus-second margin cannot be computed.
    MissingMargin,
    /// Margin does not meet the configured threshold.
    LowMargin,
}

impl DegradeReason {
    /// Stable observation value; never includes remote error messages.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MissingEvidence => "missing_evidence",
            Self::Abstained => "abstained",
            Self::UnsupportedInput => "unsupported_input",
            Self::LocalOverload => "local_overload",
            Self::RemoteOverload => "remote_overload",
            Self::LocalDeadline => "local_deadline",
            Self::RemoteDeadline => "remote_deadline",
            Self::TransportUnavailable => "transport_unavailable",
            Self::ApplicationUnavailable => "application_unavailable",
            Self::ClassifierRejected => "classifier_rejected",
            Self::InvalidEvidence => "invalid_evidence",
            Self::RevisionMismatch => "revision_mismatch",
            Self::UnknownLabel => "unknown_label",
            Self::UnmappedLabel => "unmapped_label",
            Self::MissingMargin => "missing_margin",
            Self::LowMargin => "low_margin",
        }
    }

    /// Overload is shed rather than redirected to inference.
    pub(super) const fn is_overload(self) -> bool {
        matches!(self, Self::LocalOverload | Self::RemoteOverload)
    }
}
