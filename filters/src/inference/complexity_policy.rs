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
pub use evidence::{ClassifierRevision, Complexity, ComplexityEvidence, DegradeReason, RankedComplexity};
use praxis_ai_apis::RecordAiMetadata as _;
use praxis_filter::{FilterError, HttpFilterContext, Rejection};
pub(crate) use routing::{PolicyRouteBinding, identity_matches, mark_route_binding, validate_route_binding};
use serde_json::{Map, Value};

use super::{SemanticModelSelector, model_selection::error};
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
        let Some(evidence) = evidence else {
            return Err(DegradeReason::MissingEvidence);
        };
        let (revision, ranked) = match evidence {
            ComplexityEvidence::Ranked { revision, ranked } => (revision, ranked),
            ComplexityEvidence::Unavailable(reason) => return Err(*reason),
        };
        if revision != &self.config.classifier {
            return Err(DegradeReason::RevisionMismatch);
        }
        validate_ranking(ranked)?;
        let top = ranked.first().ok_or(DegradeReason::InvalidEvidence)?;
        let label = Complexity::parse(&top.label).ok_or(DegradeReason::UnknownLabel)?;
        let rule = self.config.mappings.get(&label).ok_or(DegradeReason::UnmappedLabel)?;
        if let Some(threshold) = rule.min_margin {
            let second = ranked.get(1).ok_or(DegradeReason::MissingMargin)?;
            // Widen before subtracting so two finite f32 scores cannot overflow.
            if f64::from(top.score) - f64::from(second.score) < f64::from(threshold) {
                return Err(DegradeReason::LowMargin);
            }
        }
        Ok((&rule.model, label))
    }

    /// Apply the explicit failure table; no client model or implicit largest model.
    fn degrade(&self, reason: DegradeReason) -> Result<&str, Rejection> {
        let status = match self.config.on_failure.get(&reason) {
            Some(FailureAction::Fallback { model }) => return Ok(model),
            Some(FailureAction::Reject { status }) => status.get(),
            None if reason.is_overload() => 429,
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
        let label = observed_label(evidence);
        let (selection, reason) = match self.evaluate(evidence) {
            Ok((model, _)) => (Ok(model), None),
            Err(reason) => (self.degrade(reason), Some(reason)),
        };
        observe(
            ctx,
            &self.config.revision,
            label,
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
    if ranked.is_empty() || ranked.len() > 4 {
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
            return Err(DegradeReason::UnknownLabel);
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

/// Record policy provenance before stamping; outcomes do not claim upstream success.
fn observe(
    ctx: &mut HttpFilterContext<'_>,
    revision: &str,
    label: &'static str,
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
        "complexity policy decision"
    );
}

#[cfg(test)]
mod tests;
