// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Complexity evidence → permitted public model, composed with `model_selection`.
//! No transport, prompt parsing, backend translation, or endpoint selection.

mod config;
mod evidence;
mod routing;

use std::sync::Arc;

use async_trait::async_trait;
pub(crate) use config::ComplexityPolicyConfig;
use config::FailureAction;
pub use evidence::{
    ClassificationCause, ClassificationFailure, ClassifierRevision, Complexity, ComplexityEvidence, DegradeReason,
    NotAttemptedReason, RankedComplexity,
};
use praxis_ai_apis::RecordAiMetadata as _;
use praxis_filter::{FilterError, HttpFilterContext, Rejection};
pub(crate) use routing::{PolicyRouteBinding, identity_matches, mark_route_binding, validate_route_binding};
use serde_json::{Map, Value};

use super::{
    SemanticModelSelector,
    model_selection::{error, request_budget_remains},
};
use crate::routing::overlay::{RouteSnapshot, read_overlay_bounded};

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
        let (revision, ranked) = match evidence {
            Some(ComplexityEvidence::Ranked { revision, ranked }) => (revision, ranked),
            Some(ComplexityEvidence::Abstained | ComplexityEvidence::NotAttempted(_)) => {
                return Err(DegradeReason::Abstain);
            },
            Some(ComplexityEvidence::InvalidEvidence) | None => return Err(DegradeReason::InvalidEvidence),
            Some(ComplexityEvidence::Failed { failure, .. }) => {
                return Err(match failure {
                    ClassificationFailure::Unavailable => DegradeReason::Unavailable,
                    ClassificationFailure::Overload => DegradeReason::Overload,
                    ClassificationFailure::Timeout => DegradeReason::Timeout,
                });
            },
        };
        if revision != &self.config.classifier {
            return Err(DegradeReason::InvalidEvidence);
        }
        validate_ranking(ranked)?;
        let [top, second, ..] = ranked.as_ref() else {
            return Err(DegradeReason::InvalidEvidence);
        };
        let label = Complexity::parse(&top.label).ok_or(DegradeReason::InvalidEvidence)?;
        let rule = self.config.mappings.get(&label).ok_or(DegradeReason::UnmappedLabel)?;
        // Widen before subtracting so two finite f32 scores cannot overflow.
        if f64::from(top.score) - f64::from(second.score) < f64::from(rule.min_margin) {
            return Err(DegradeReason::LowMargin);
        }
        Ok((&rule.model, label))
    }

    /// Apply the explicit failure table; no client model or implicit largest model.
    fn degrade(&self, reason: DegradeReason, budget_remains: bool) -> Result<&str, Rejection> {
        let configured_action = match reason {
            DegradeReason::Timeout if budget_remains => self.config.on_failure.get(&DegradeReason::Unavailable),
            DegradeReason::Overload | DegradeReason::Timeout => None,
            reason => self.config.on_failure.get(&reason),
        };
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
        let budget_remains = request_budget_remains(ctx);
        let evaluated = if budget_remains {
            self.evaluate(evidence)
        } else {
            Err(DegradeReason::Timeout)
        };
        let (selection, reason) = match evaluated {
            Ok((model, _)) => (Ok(model), None),
            Err(reason) => (self.degrade(reason, budget_remains), Some(reason)),
        };
        let classifier_observation = if budget_remains {
            (observed_label(evidence), observed_cause(evidence))
        } else {
            ("none", Some("caller_deadline"))
        };
        observe(
            ctx,
            &self.config.revision,
            classifier_observation,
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

/// Validate received order/uniqueness without reinterpreting raw score semantics.
fn validate_ranking(ranked: &[RankedComplexity]) -> Result<(), DegradeReason> {
    if !(2..=4).contains(&ranked.len()) {
        return Err(DegradeReason::InvalidEvidence);
    }
    for (index, entry) in ranked.iter().enumerate() {
        if !entry.score.is_finite()
            || entry.label.is_empty()
            || entry.label.len() > 256
            || ranked
                .iter()
                .take(index)
                .any(|prior| prior.label == entry.label || prior.score < entry.score)
        {
            return Err(DegradeReason::InvalidEvidence);
        }
        if Complexity::parse(&entry.label).is_none() {
            return Err(DegradeReason::InvalidEvidence);
        }
    }
    Ok(())
}

/// Unknown classifier strings never become metric labels or log fields.
fn observed_label(evidence: Option<&ComplexityEvidence>) -> &'static str {
    match evidence {
        Some(ComplexityEvidence::Ranked { ranked, .. }) => ranked
            .first()
            .and_then(|top| Complexity::parse(&top.label))
            .map_or("unknown", Complexity::as_str),
        _ => "none",
    }
}

/// Bounded producer detail for observation, after the policy decision.
fn observed_cause(evidence: Option<&ComplexityEvidence>) -> Option<&'static str> {
    match evidence {
        Some(ComplexityEvidence::Failed { cause, .. }) => Some(cause.as_str()),
        Some(ComplexityEvidence::NotAttempted(cause)) => Some(cause.as_str()),
        _ => None,
    }
}

/// Record policy provenance before stamping; outcomes do not claim upstream success.
fn observe(
    ctx: &mut HttpFilterContext<'_>,
    revision: &str,
    (label, cause): (&'static str, Option<&'static str>),
    model: Option<&str>,
    reason: Option<DegradeReason>,
) {
    let outcome = match (model, reason) {
        (None, _) => "failed",
        (Some(_), Some(_)) => "degraded",
        (Some(_), None) => "ok",
    };
    ctx.record_ai_metadata("complexity_policy.policy_revision", revision);
    ctx.record_ai_metadata("complexity_policy.complexity_label", label);
    ctx.record_ai_metadata("complexity_policy.outcome", outcome);
    if let Some(model) = model {
        ctx.record_ai_metadata("complexity_policy.chosen_model", model);
    }
    let reason = reason.map_or("none", DegradeReason::as_str);
    ctx.record_ai_metadata("complexity_policy.degrade_reason", reason);
    if let Some(cause) = cause {
        ctx.record_ai_metadata("complexity_policy.classifier_cause", cause);
    }
    metrics::counter!("praxis_ai_complexity_policy_decisions_total",
        "chosen_model" => model.unwrap_or("none").to_owned(), "complexity_label" => label,
        "policy_revision" => revision.to_owned(), "outcome" => outcome, "degrade_reason" => reason)
    .increment(1);
    tracing::debug!(
        chosen_model = model,
        complexity_label = label,
        policy_revision = revision,
        outcome,
        degrade_reason = reason,
        classifier_cause = cause,
        "complexity policy decision"
    );
}

#[cfg(test)]
mod tests;
