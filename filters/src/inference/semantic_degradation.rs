// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Condition-specific degradation over canonical classifier outcomes.
//!
//! This module deliberately has no producer, transport, or executor imports.

use serde::Deserialize;

use super::semantic_classification::{
    ClassificationFailure, ClassificationOutcome, ClassifiedEvidence, EvidenceContract, EvidenceDefect,
    NotAttemptedReason,
};

/// Stable bounded reason published for fallback and rejection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DegradeReason {
    /// Runtime classifier unavailability.
    Unavailable,
    /// Classifier capacity exhaustion.
    Overload,
    /// Classification deadline exceeded.
    Timeout,
    /// Producer abstention, including configured not-attempted mapping.
    Abstain,
    /// Valid evidence whose strict top-minus-runner-up margin is below `T`.
    LowMargin,
    /// Missing, malformed, or incompatible evidence.
    InvalidEvidence,
}

impl DegradeReason {
    /// Shared serialized value owned by the degradation-observation contract.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unavailable => "unavailable",
            Self::Overload => "overload",
            Self::Timeout => "timeout",
            Self::Abstain => "abstain",
            Self::LowMargin => "low_margin",
            Self::InvalidEvidence => "invalid_evidence",
        }
    }
}

/// Explicit mapping for documented cases where classification did not run.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum NotAttemptedPolicy {
    /// Apply abstention policy.
    Abstain,
    /// Apply invalid-evidence policy.
    InvalidEvidence,
}

/// Optional Policy Map fallback references by canonical condition.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FallbackConfig {
    /// Policy Map reference used for unavailable and live-budget timeout outcomes.
    unavailable: Option<String>,
    /// Policy Map reference used for abstention.
    abstain: Option<String>,
    /// Policy Map reference used for invalid or missing evidence.
    invalid_evidence: Option<String>,
    /// Policy Map reference used for valid but low-margin evidence.
    low_margin: Option<String>,
}

/// Margin threshold and exact producer evidence contract.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MarginConfig {
    /// Strict low-margin threshold: `top - second < threshold`.
    threshold: f64,
    /// Documented raw-score semantics; scores are not probabilities.
    score_semantics: String,
    /// Classifier implementation/configuration revision accepted by policy.
    classifier_revision: String,
    /// Classifier model revision accepted by policy.
    model_revision: String,
    /// Tokenizer revision accepted by policy.
    tokenizer_revision: String,
    /// Taxonomy revision accepted by policy.
    taxonomy_revision: String,
}

/// Auto-route semantic evidence and degradation configuration.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SemanticPolicyConfig {
    /// Threshold and exact evidence compatibility contract.
    margin: MarginConfig,
    /// Treat unsupported/over-limit input as abstention or invalid evidence.
    not_attempted: NotAttemptedPolicy,
    /// Optional condition-specific Policy Map references. Absence rejects.
    #[serde(default)]
    fallbacks: FallbackConfig,
}

/// Validated degradation configuration bound to one evidence contract.
pub(crate) struct SemanticDegradationPolicy {
    /// Strict low-margin threshold.
    threshold: f64,
    /// Only evidence with this exact contract can enter normal mapping.
    contract: EvidenceContract,
    /// Explicit mapping for documented producer skips.
    not_attempted: NotAttemptedPolicy,
    /// Unavailability and live-budget timeout fallback reference.
    unavailable_fallback: Option<Box<str>>,
    /// Abstention fallback reference.
    abstain_fallback: Option<Box<str>>,
    /// Invalid/missing evidence fallback reference.
    invalid_evidence_fallback: Option<Box<str>>,
    /// Valid low-margin evidence fallback reference.
    low_margin_fallback: Option<Box<str>>,
}

/// Pure degradation decision before Policy Map resolution.
pub(crate) enum SemanticDecision<'a> {
    /// Continue through normal evidence mapping.
    Normal(&'a ClassifiedEvidence),
    /// Resolve one explicit reference through the Policy Map.
    Fallback {
        /// Configured Policy Map reference.
        reference: &'a str,
        /// Stable degradation category.
        reason: DegradeReason,
        /// Optional bounded canonical cause.
        cause: Option<&'static str>,
    },
    /// Reject without Policy Map mapping or dispatch.
    Reject {
        /// Stable degradation category.
        reason: DegradeReason,
        /// Optional bounded canonical cause.
        cause: Option<&'static str>,
    },
}

impl SemanticDegradationPolicy {
    /// Validate all evidence bindings and fallback references at pipeline build.
    #[expect(
        clippy::too_many_lines,
        reason = "one-time validation keeps all semantic policy invariants together"
    )]
    pub(crate) fn new(config: SemanticPolicyConfig) -> Result<Self, String> {
        if !config.margin.threshold.is_finite() || config.margin.threshold.is_sign_negative() {
            return Err("model_selection: semantic_policy.margin.threshold must be finite and non-negative".into());
        }
        let contract = EvidenceContract::new(
            config.margin.score_semantics,
            config.margin.classifier_revision,
            config.margin.model_revision,
            config.margin.tokenizer_revision,
            config.margin.taxonomy_revision,
        )
        .map_err(|defect| {
            format!(
                "model_selection: invalid semantic evidence contract: {}",
                defect.as_str()
            )
        })?;
        for reference in [
            config.fallbacks.unavailable.as_deref(),
            config.fallbacks.abstain.as_deref(),
            config.fallbacks.invalid_evidence.as_deref(),
            config.fallbacks.low_margin.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if !valid_reference(reference) {
                return Err(
                    "model_selection: fallback references must be 1-128 printable ASCII bytes without surrounding whitespace"
                        .into(),
                );
            }
        }
        Ok(Self {
            threshold: config.margin.threshold,
            contract,
            not_attempted: config.not_attempted,
            unavailable_fallback: config.fallbacks.unavailable.map(String::into_boxed_str),
            abstain_fallback: config.fallbacks.abstain.map(String::into_boxed_str),
            invalid_evidence_fallback: config.fallbacks.invalid_evidence.map(String::into_boxed_str),
            low_margin_fallback: config.fallbacks.low_margin.map(String::into_boxed_str),
        })
    }

    /// Decide from only the canonical outcome and shared request-budget state.
    #[expect(
        clippy::too_many_lines,
        reason = "the canonical decision table remains visible as one exhaustive match"
    )]
    pub(crate) fn decide<'a>(
        &'a self,
        outcome: Option<&'a ClassificationOutcome>,
        request_budget_remains: bool,
    ) -> SemanticDecision<'a> {
        let Some(outcome) = outcome else {
            return Self::fallback_or_reject(
                self.invalid_evidence_fallback.as_deref(),
                DegradeReason::InvalidEvidence,
                Some(EvidenceDefect::Missing.as_str()),
            );
        };
        match outcome {
            ClassificationOutcome::Classified(evidence) => {
                if evidence.contract() != &self.contract {
                    return Self::fallback_or_reject(
                        self.invalid_evidence_fallback.as_deref(),
                        DegradeReason::InvalidEvidence,
                        Some(EvidenceDefect::IncompatibleRevision.as_str()),
                    );
                }
                if evidence.margin() < self.threshold {
                    return Self::fallback_or_reject(
                        self.low_margin_fallback.as_deref(),
                        DegradeReason::LowMargin,
                        None,
                    );
                }
                SemanticDecision::Normal(evidence)
            },
            ClassificationOutcome::Abstained => {
                Self::fallback_or_reject(self.abstain_fallback.as_deref(), DegradeReason::Abstain, None)
            },
            ClassificationOutcome::NotAttempted(reason) => match self.not_attempted {
                NotAttemptedPolicy::Abstain => Self::fallback_or_reject(
                    self.abstain_fallback.as_deref(),
                    DegradeReason::Abstain,
                    Some(not_attempted_cause(*reason)),
                ),
                NotAttemptedPolicy::InvalidEvidence => Self::fallback_or_reject(
                    self.invalid_evidence_fallback.as_deref(),
                    DegradeReason::InvalidEvidence,
                    Some(not_attempted_cause(*reason)),
                ),
            },
            ClassificationOutcome::Failed(ClassificationFailure::Unavailable(cause)) => Self::fallback_or_reject(
                self.unavailable_fallback.as_deref(),
                DegradeReason::Unavailable,
                Some(cause.as_str()),
            ),
            ClassificationOutcome::Failed(ClassificationFailure::Overload(cause)) => SemanticDecision::Reject {
                reason: DegradeReason::Overload,
                cause: Some(cause.as_str()),
            },
            ClassificationOutcome::Failed(ClassificationFailure::Timeout(cause)) => {
                if request_budget_remains {
                    Self::fallback_or_reject(
                        self.unavailable_fallback.as_deref(),
                        DegradeReason::Timeout,
                        Some(cause.as_str()),
                    )
                } else {
                    SemanticDecision::Reject {
                        reason: DegradeReason::Timeout,
                        cause: Some(cause.as_str()),
                    }
                }
            },
            ClassificationOutcome::InvalidEvidence(defect) => Self::fallback_or_reject(
                self.invalid_evidence_fallback.as_deref(),
                DegradeReason::InvalidEvidence,
                Some(defect.as_str()),
            ),
        }
    }

    /// Convert one optional configured reference into a decision.
    fn fallback_or_reject<'a>(
        reference: Option<&'a str>,
        reason: DegradeReason,
        cause: Option<&'static str>,
    ) -> SemanticDecision<'a> {
        reference.map_or(SemanticDecision::Reject { reason, cause }, |reference| {
            SemanticDecision::Fallback {
                reference,
                reason,
                cause,
            }
        })
    }
}

/// Validate a bounded Policy Map reference without interpreting it as a model.
fn valid_reference(reference: &str) -> bool {
    !reference.is_empty()
        && reference.len() <= 128
        && reference.is_ascii()
        && reference.trim() == reference
        && !reference.chars().any(char::is_control)
}

/// Map explicit producer skips to bounded observation causes.
const fn not_attempted_cause(reason: NotAttemptedReason) -> &'static str {
    match reason {
        NotAttemptedReason::UnsupportedInput => "unsupported_input",
        NotAttemptedReason::InputLimit => "input_limit",
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test assertion conveniences")]
#[allow(
    clippy::unwrap_used,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    reason = "tests keep the normative decision table and fixture construction readable"
)]
mod tests {
    use super::*;
    use crate::inference::{ClassificationCause, ClassificationOutcome};

    const CONFIG: &str = "
margin:
  threshold: 0.5
  score_semantics: raw-logit-v1
  classifier_revision: classifier-1
  model_revision: model-1
  tokenizer_revision: tokenizer-1
  taxonomy_revision: taxonomy-1
not_attempted: abstain
fallbacks:
  unavailable: safe
  abstain: safe
  invalid_evidence: safe
  low_margin: safe
";

    fn policy(yaml: &str) -> SemanticDegradationPolicy {
        SemanticDegradationPolicy::new(serde_yaml::from_str(yaml).unwrap()).unwrap()
    }

    fn evidence(margin: f64) -> ClassificationOutcome {
        ClassificationOutcome::Classified(
            ClassifiedEvidence::new(
                EvidenceContract::new("raw-logit-v1", "classifier-1", "model-1", "tokenizer-1", "taxonomy-1").unwrap(),
                [("top".into(), 1.0), ("second".into(), 1.0 - margin)],
            )
            .unwrap(),
        )
    }

    fn assert_fallback(decision: SemanticDecision<'_>, reason: DegradeReason) {
        assert!(matches!(
            decision,
            SemanticDecision::Fallback {
                reference: "safe",
                reason: actual,
                ..
            } if actual == reason
        ));
    }

    #[test]
    fn every_degradation_row_uses_only_its_explicit_policy() {
        let policy = policy(CONFIG);
        assert_fallback(
            policy.decide(
                Some(&ClassificationOutcome::Failed(ClassificationFailure::Unavailable(
                    ClassificationCause::Runtime,
                ))),
                true,
            ),
            DegradeReason::Unavailable,
        );
        assert!(matches!(
            policy.decide(
                Some(&ClassificationOutcome::Failed(ClassificationFailure::Overload(
                    ClassificationCause::Capacity,
                ))),
                true,
            ),
            SemanticDecision::Reject {
                reason: DegradeReason::Overload,
                ..
            }
        ));
        assert_fallback(
            policy.decide(
                Some(&ClassificationOutcome::Failed(ClassificationFailure::Timeout(
                    ClassificationCause::Deadline,
                ))),
                true,
            ),
            DegradeReason::Timeout,
        );
        assert!(matches!(
            policy.decide(
                Some(&ClassificationOutcome::Failed(ClassificationFailure::Timeout(
                    ClassificationCause::Deadline,
                ))),
                false,
            ),
            SemanticDecision::Reject {
                reason: DegradeReason::Timeout,
                ..
            }
        ));
        assert_fallback(
            policy.decide(Some(&ClassificationOutcome::Abstained), true),
            DegradeReason::Abstain,
        );
        assert_fallback(
            policy.decide(
                Some(&ClassificationOutcome::NotAttempted(
                    NotAttemptedReason::UnsupportedInput,
                )),
                true,
            ),
            DegradeReason::Abstain,
        );
        assert_fallback(
            policy.decide(
                Some(&ClassificationOutcome::InvalidEvidence(EvidenceDefect::Malformed)),
                true,
            ),
            DegradeReason::InvalidEvidence,
        );
        assert_fallback(policy.decide(None, true), DegradeReason::InvalidEvidence);
    }

    #[test]
    fn margin_below_is_low_equal_and_above_are_normal() {
        let policy = policy(CONFIG);
        assert_fallback(policy.decide(Some(&evidence(0.49)), true), DegradeReason::LowMargin);
        assert!(matches!(
            policy.decide(Some(&evidence(0.5)), true),
            SemanticDecision::Normal(_)
        ));
        assert!(matches!(
            policy.decide(Some(&evidence(0.51)), true),
            SemanticDecision::Normal(_)
        ));
    }

    #[test]
    fn incompatible_contract_never_enters_normal_mapping() {
        let policy = policy(CONFIG);
        let incompatible = ClassificationOutcome::Classified(
            ClassifiedEvidence::new(
                EvidenceContract::new("probability-v1", "classifier-1", "model-1", "tokenizer-1", "taxonomy-1")
                    .unwrap(),
                [("top".into(), 0.9), ("second".into(), 0.1)],
            )
            .unwrap(),
        );
        assert_fallback(policy.decide(Some(&incompatible), true), DegradeReason::InvalidEvidence);
    }

    #[test]
    fn absent_fallbacks_fail_closed_and_not_attempted_mapping_is_explicit() {
        let policy = policy(
            &CONFIG
                .replace("not_attempted: abstain", "not_attempted: invalid_evidence")
                .replace(
                    "fallbacks:\n  unavailable: safe\n  abstain: safe\n  invalid_evidence: safe\n  low_margin: safe\n",
                    "",
                ),
        );
        assert!(matches!(
            policy.decide(
                Some(&ClassificationOutcome::NotAttempted(NotAttemptedReason::InputLimit)),
                true,
            ),
            SemanticDecision::Reject {
                reason: DegradeReason::InvalidEvidence,
                ..
            }
        ));
        assert!(matches!(
            policy.decide(
                Some(&ClassificationOutcome::Failed(ClassificationFailure::Unavailable(
                    ClassificationCause::Runtime,
                ))),
                true,
            ),
            SemanticDecision::Reject {
                reason: DegradeReason::Unavailable,
                ..
            }
        ));
    }

    #[test]
    fn threshold_and_contract_have_no_implicit_defaults() {
        for yaml in [
            &CONFIG.replace("threshold: 0.5", "threshold: .nan"),
            &CONFIG.replace("threshold: 0.5", "threshold: -0.1"),
            &CONFIG.replace("score_semantics: raw-logit-v1", "score_semantics: ''"),
        ] {
            let config: SemanticPolicyConfig = serde_yaml::from_str(yaml).unwrap();
            assert!(SemanticDegradationPolicy::new(config).is_err());
        }
    }

    #[test]
    fn policy_module_has_no_producer_or_transport_imports() {
        let source = include_str!("semantic_degradation.rs");
        let imports: String = source
            .lines()
            .filter(|line| line.trim_start().starts_with("use "))
            .collect();
        for forbidden in [
            concat!("to", "nic"),
            concat!("g", "rpc"),
            concat!("Outbound", "Http"),
            concat!("Callout", "TransportFailure"),
            concat!("embedded", "_executor"),
        ] {
            assert!(!imports.contains(forbidden), "producer-specific import: {forbidden}");
        }
    }
}
