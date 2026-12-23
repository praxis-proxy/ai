// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Complexity evidence → permitted public model, composed with `model_selection`.
//! No transport, prompt parsing, backend translation, or endpoint selection.

mod config;
mod evidence;
mod routing;

use std::{sync::Arc, time::Instant};

use async_trait::async_trait;
pub(crate) use config::ComplexityPolicyConfig;
use config::{FailureAction, FailurePolicyReason};
pub use evidence::{
    ClassificationCause, ClassificationFailure, ClassificationRequestBudget, ClassifierRevision, Complexity,
    ComplexityEvidence, DegradeReason, EvidenceDefect, NotAttemptedReason, RankedComplexity, RankedEvidence,
};
use praxis_ai_apis::RecordAiMetadata as _;
use praxis_filter::{FilterError, HttpFilterContext, Rejection};
pub(crate) use routing::{PolicyRouteBinding, identity_matches, mark_route_binding, validate_route_binding};
use serde_json::{Map, Value};

use super::{SemanticModelSelector, model_selection::error};
use crate::routing::overlay::{RouteSnapshot, read_overlay_bounded};

/// Producer span retained only until policy can attach the actual degradation decision.
#[cfg(feature = "llmd-semantic-classifier")]
pub(super) struct ClassificationSpan(pub(super) tracing::Span);

/// Compiled, immutable policy. Rebuilt by the existing configuration reload path.
pub(crate) struct ComplexityPolicy {
    /// Validated configuration, including explicit failure decisions.
    config: ComplexityPolicyConfig,
    /// Exact publication snapshot fingerprint, also checked by the pool router.
    catalog_hash: [u8; 32],
}

impl ComplexityPolicy {
    /// Reuse the bounded overlay reader and validated routing snapshot format.
    pub(crate) fn build(config: ComplexityPolicyConfig) -> Result<Arc<dyn SemanticModelSelector>, FilterError> {
        let content = read_overlay_bounded(&config.overlay_file).map_err(|error| {
            FilterError::from(format!("complexity_policy: cannot read publication overlay: {error}"))
        })?;
        let catalog = RouteSnapshot::from_overlay_with_scope(&content, Some(&config.expected_overlay_scope))?;
        config.validate(&catalog)?;
        Ok(Arc::new(Self {
            config,
            catalog_hash: catalog.content_hash,
        }))
    }

    /// Inspect borrowed evidence without cloning prompts, rankings, or catalog entries.
    fn evaluate(&self, evidence: Option<&ComplexityEvidence>) -> Result<(&str, Complexity), DegradeReason> {
        let classified = match evidence {
            Some(ComplexityEvidence::Classified(classified)) => classified,
            Some(ComplexityEvidence::Abstained | ComplexityEvidence::NotAttempted(_)) => {
                return Err(DegradeReason::Abstain);
            },
            Some(ComplexityEvidence::InvalidEvidence(_)) | None => return Err(DegradeReason::InvalidEvidence),
            Some(ComplexityEvidence::Failed { failure, .. }) => {
                return Err(match failure {
                    ClassificationFailure::Unavailable => DegradeReason::Unavailable,
                    ClassificationFailure::Overload => DegradeReason::Overload,
                    ClassificationFailure::Timeout => DegradeReason::Timeout,
                });
            },
        };
        if classified.revision != self.config.classifier {
            return Err(DegradeReason::InvalidEvidence);
        }
        let label = classified.top;
        let rule = self.config.mappings.get(&label).ok_or(DegradeReason::UnmappedLabel)?;
        if classified.margin < f64::from(rule.min_margin) {
            return Err(DegradeReason::LowMargin);
        }
        Ok((&rule.model, label))
    }

    /// Apply the explicit failure table; no client model or implicit largest model.
    fn degrade(&self, reason: DegradeReason, budget_remains: bool) -> Result<&str, Rejection> {
        let policy_reason = match reason {
            DegradeReason::Unavailable => Some(FailurePolicyReason::Unavailable),
            DegradeReason::Overload => Some(FailurePolicyReason::Overload),
            DegradeReason::Timeout if budget_remains => Some(FailurePolicyReason::Unavailable),
            DegradeReason::Timeout => None,
            DegradeReason::Abstain => Some(FailurePolicyReason::Abstain),
            DegradeReason::InvalidEvidence => Some(FailurePolicyReason::InvalidEvidence),
            DegradeReason::UnmappedLabel => Some(FailurePolicyReason::UnmappedLabel),
            DegradeReason::LowMargin => Some(FailurePolicyReason::LowMargin),
        };
        let configured_action = policy_reason.and_then(|reason| self.config.on_failure.get(&reason));
        let status = match configured_action {
            Some(FailureAction::Fallback { model }) => return Ok(model),
            Some(FailureAction::Reject { status }) => status.get(),
            None => 503,
        };
        Err(error(
            status,
            reason.as_str(),
            "Automatic model selection is unavailable. Retry or contact your administrator.",
        ))
    }
}

#[async_trait]
impl SemanticModelSelector for ComplexityPolicy {
    #[expect(
        clippy::too_many_lines,
        reason = "observe the chosen policy result before installing its route binding"
    )]
    async fn select_model(&self, ctx: &mut HttpFilterContext<'_>, _: &Map<String, Value>) -> Result<String, Rejection> {
        // Pre-read precedes request-phase routing. Reject repeated selection here;
        // the router and selected-upstream hook enforce the later route binding.
        if ctx.extensions.get::<PolicyRouteBinding>().is_some() {
            return Err(error(
                503,
                "policy_order",
                "Automatic model selection is unavailable. Ask your administrator to configure one automatic model selection step before model routing.",
            ));
        }
        let evidence = ctx.extensions.get::<ComplexityEvidence>();
        let (budget_remains, caller_deadline_expired) = match ctx.extensions.get::<ClassificationRequestBudget>() {
            Some(ClassificationRequestBudget::Deadline(deadline)) if *deadline <= Instant::now() => (false, true),
            Some(ClassificationRequestBudget::Deadline(_) | ClassificationRequestBudget::Unbounded) => (true, false),
            None => (false, false),
        };
        let evaluated = if caller_deadline_expired {
            Err(DegradeReason::Timeout)
        } else {
            self.evaluate(evidence)
        };
        let (selection, reason) = match evaluated {
            Ok((model, _)) => (Ok(model), None),
            Err(reason) => (self.degrade(reason, budget_remains), Some(reason)),
        };
        let classifier_observation = observe_evidence(evidence, reason, caller_deadline_expired);
        observe(
            ctx,
            &self.config.revision,
            &classifier_observation,
            selection.as_ref().ok().copied(),
            reason,
        );
        let model = selection?;
        ctx.extensions.insert(PolicyRouteBinding {
            model: Arc::from(model),
            catalog_hash: self.catalog_hash,
            routed_cluster: None,
        });
        Ok(model.to_owned())
    }
}

/// Bounded diagnostics for the evidence received and the caller budget at selection.
struct ClassifierObservation {
    /// Validated top label, or `none` when the policy cannot use it.
    label: &'static str,
    /// Available classifier detail, independent of the policy decision.
    cause: Option<&'static str>,
    /// Whether the trusted caller deadline had expired at selection.
    caller_deadline_expired: bool,
}

impl ClassifierObservation {
    /// Record optional classifier and deadline diagnostics in request metadata.
    fn record_metadata(&self, ctx: &mut HttpFilterContext<'_>) {
        if let Some(cause) = self.cause {
            ctx.record_ai_metadata("complexity_policy.classifier_cause", cause);
        }
        if self.caller_deadline_expired {
            ctx.record_ai_metadata("complexity_policy.caller_deadline_expired", "true");
        }
    }
}

/// Report only validated labels and bounded producer detail.
fn observe_evidence(
    evidence: Option<&ComplexityEvidence>,
    reason: Option<DegradeReason>,
    caller_deadline_expired: bool,
) -> ClassifierObservation {
    let cause = match evidence {
        Some(ComplexityEvidence::Failed { cause, .. }) => Some(cause.as_str()),
        Some(ComplexityEvidence::NotAttempted(cause)) => Some(cause.as_str()),
        Some(ComplexityEvidence::InvalidEvidence(defect)) => Some(defect.as_str()),
        _ if caller_deadline_expired => Some("caller_deadline"),
        Some(ComplexityEvidence::Classified(_)) if reason == Some(DegradeReason::InvalidEvidence) => {
            Some(EvidenceDefect::IncompatibleRevision.as_str())
        },
        None => Some("missing_evidence"),
        _ => None,
    };
    let label = match evidence {
        Some(ComplexityEvidence::Classified(evidence)) if !caller_deadline_expired && cause.is_none() => {
            evidence.top.as_str()
        },
        _ => "none",
    };
    ClassifierObservation {
        label,
        cause,
        caller_deadline_expired,
    }
}

/// Record the policy reason consistently on the request and any producer span.
fn record_degrade_reason(ctx: &mut HttpFilterContext<'_>, reason: Option<DegradeReason>) -> &'static str {
    let reason = reason.map_or("none", DegradeReason::as_str);
    #[cfg(feature = "llmd-semantic-classifier")]
    if let Some(span) = ctx.extensions.remove::<ClassificationSpan>() {
        span.0.record("degrade_reason", reason);
    }
    ctx.record_ai_metadata("complexity_policy.degrade_reason", reason);
    reason
}

/// Record policy provenance before stamping; outcomes do not claim upstream success.
fn observe(
    ctx: &mut HttpFilterContext<'_>,
    revision: &str,
    classifier: &ClassifierObservation,
    model: Option<&str>,
    reason: Option<DegradeReason>,
) {
    let outcome = match (model, reason) {
        (None, _) => "failed",
        (Some(_), Some(_)) => "degraded",
        (Some(_), None) => "ok",
    };
    ctx.record_ai_metadata("complexity_policy.policy_revision", revision);
    ctx.record_ai_metadata("complexity_policy.complexity_label", classifier.label);
    ctx.record_ai_metadata("complexity_policy.outcome", outcome);
    if let Some(model) = model {
        ctx.record_ai_metadata("complexity_policy.chosen_model", model);
    }
    let reason = record_degrade_reason(ctx, reason);
    classifier.record_metadata(ctx);
    metrics::counter!("praxis_ai_complexity_policy_decisions_total",
        "chosen_model" => model.unwrap_or("none").to_owned(), "complexity_label" => classifier.label,
        "policy_revision" => revision.to_owned(), "outcome" => outcome, "degrade_reason" => reason)
    .increment(1);
    tracing::debug!(
        request_id = ctx.request_id(),
        chosen_model = model,
        complexity_label = classifier.label,
        policy_revision = revision,
        outcome,
        degrade_reason = reason,
        classifier_cause = classifier.cause,
        caller_deadline_expired = classifier.caller_deadline_expired,
        "complexity policy decision"
    );
}

#[cfg(test)]
mod tests;
