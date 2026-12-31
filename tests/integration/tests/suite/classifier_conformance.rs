// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Shared embedded producer cases. Supply classifier inputs and inspect the normalized handoff.

use praxis_ai_filters::inference::complexity_policy::{
    ClassificationFailure, ComplexityEvidence, EvidenceDefect, NotAttemptedReason,
};

/// Input or runtime condition to arrange before invoking the embedded producer.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Scenario {
    Classified,
    Abstained,
    UnsupportedInput,
    InputLimit,
    Unavailable,
    Overload,
    Deadline,
    MalformedEvidence,
    IncompatibleRevision,
}

/// Run these cases against each embedded producer integration and verify its
/// normalized request-scoped outcome.
pub(crate) async fn assert_outcomes(mut classify: impl AsyncFnMut(Scenario) -> ComplexityEvidence) {
    use ClassificationFailure::{Overload, Timeout, Unavailable};
    use Scenario as S;

    for scenario in [
        S::Classified,
        S::Abstained,
        S::UnsupportedInput,
        S::InputLimit,
        S::Unavailable,
        S::Overload,
        S::Deadline,
        S::MalformedEvidence,
        S::IncompatibleRevision,
    ] {
        let evidence = classify(scenario).await;
        assert!(
            matches!(
                (scenario, evidence),
                (S::Classified, ComplexityEvidence::Classified(_))
                    | (S::Abstained, ComplexityEvidence::Abstained)
                    | (
                        S::UnsupportedInput,
                        ComplexityEvidence::NotAttempted(NotAttemptedReason::UnsupportedInput)
                    )
                    | (
                        S::InputLimit,
                        ComplexityEvidence::NotAttempted(NotAttemptedReason::InputLimit)
                    )
                    | (
                        S::Unavailable,
                        ComplexityEvidence::Failed {
                            failure: Unavailable,
                            ..
                        }
                    )
                    | (S::Overload, ComplexityEvidence::Failed { failure: Overload, .. })
                    | (S::Deadline, ComplexityEvidence::Failed { failure: Timeout, .. })
                    | (
                        S::MalformedEvidence,
                        ComplexityEvidence::InvalidEvidence(
                            EvidenceDefect::MalformedRanking | EvidenceDefect::InvalidResult
                        )
                    )
                    | (
                        S::IncompatibleRevision,
                        ComplexityEvidence::InvalidEvidence(EvidenceDefect::IncompatibleRevision)
                    )
            ),
            "unexpected canonical outcome for {scenario:?}"
        );
    }
}
