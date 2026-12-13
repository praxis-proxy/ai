// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Configuration compiled once per pipeline generation.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

use praxis_ai_apis::promotion::is_promotable_value;
use praxis_filter::FilterError;
use serde::Deserialize;

use super::{ClassifierRevision, Complexity, DegradeReason};
use crate::routing::{
    descriptor::CapabilityKind,
    overlay::{ExpectedOverlayScope, RouteSnapshot},
};

/// Complexity-only policy; target names refer to the existing published overlay.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ComplexityPolicyConfig {
    /// Operator revision, changed with each policy update.
    pub revision: String,
    /// Same trusted, versioned publication overlay consumed by `intelligent_route`.
    pub overlay_file: PathBuf,
    /// Required publication scope: `network`, `gateway`, `namespace` and `local_site` must all be present and match.
    pub expected_overlay_scope: ExpectedOverlayScope,
    /// Explicit residency boundary; every candidate for a target must be inside it.
    pub allowed_sites: BTreeSet<String>,
    /// Exact tuple used to qualify label and score semantics.
    pub classifier: ClassifierRevision,
    /// Top-label to public-model mapping; supported keys are SIMPLE, MEDIUM, COMPLEX and REASONING.
    /// A subset is allowed; an unmapped top label follows `on_failure` rather than a lower-ranked mapping.
    pub mappings: BTreeMap<Complexity, Mapping>,
    /// Explicit degradation decisions. Missing entries reject with 503 (overload: 429).
    /// Each reason maps to `{action: fallback, model: ...}` or `{action: reject, status: ...}`.
    /// Local/remote overload must reject; all fallback models use the same publication/residency checks.
    #[serde(default)]
    pub on_failure: BTreeMap<DegradeReason, FailureAction>,
}

/// A model reference and optional raw-score margin requirement.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Mapping {
    /// Published public identity; never a URL, endpoint, or invented cluster.
    pub model: String,
    /// Minimum top-minus-second score for the pinned classifier tuple.
    /// Any configured value, including zero, requires two scores; omit for top-1 evidence.
    pub min_margin: Option<f32>,
}

/// The small policy-map/degradation handoff; transport and failure-policy integration remain separate.
#[derive(Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum FailureAction {
    /// Explicit permitted fallback; validated exactly like a normal target.
    Fallback {
        /// Published fallback model.
        model: String,
    },
    /// OpenAI-shaped failure before any inference forwarding.
    Reject {
        /// Only 429 and 503 are supported by this degradation boundary.
        status: RejectionStatus,
    },
}

/// Status accepted by the policy rejection boundary.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(try_from = "u16")]
pub(crate) enum RejectionStatus {
    /// Shed overload.
    TooManyRequests,
    /// Selection or routing is unavailable.
    ServiceUnavailable,
}

impl TryFrom<u16> for RejectionStatus {
    type Error = &'static str;

    fn try_from(status: u16) -> Result<Self, Self::Error> {
        match status {
            429 => Ok(Self::TooManyRequests),
            503 => Ok(Self::ServiceUnavailable),
            _ => Err("complexity_policy: rejection status must be 429 or 503"),
        }
    }
}

impl RejectionStatus {
    /// Validated HTTP status for a client-safe rejection.
    pub(super) const fn get(self) -> u16 {
        match self {
            Self::TooManyRequests => 429,
            Self::ServiceUnavailable => 503,
        }
    }
}

impl ComplexityPolicyConfig {
    /// Validate bounded configuration and all references before activation.
    pub(super) fn validate(&self, catalog: &RouteSnapshot) -> Result<(), FilterError> {
        self.validate_identity()?;
        for rule in self.mappings.values() {
            self.validate_target(&rule.model, catalog)?;
            if rule.min_margin.is_some_and(|value| !value.is_finite() || value < 0.0) {
                return Err("complexity_policy: min_margin must be finite and nonnegative".into());
            }
        }
        for (reason, action) in &self.on_failure {
            match action {
                FailureAction::Fallback { model } if !reason.is_overload() => self.validate_target(model, catalog)?,
                FailureAction::Reject { .. } => {},
                FailureAction::Fallback { .. } => return Err("complexity_policy: overload must reject".into()),
            }
        }
        Ok(())
    }

    /// Require explicit, bounded identity and residency configuration.
    fn validate_identity(&self) -> Result<(), FilterError> {
        let classifier = &self.classifier;
        let scope = &self.expected_overlay_scope;
        for field in [&scope.network, &scope.gateway, &scope.namespace, &scope.local_site] {
            validate_name(
                field
                    .as_deref()
                    .ok_or("complexity_policy: complete expected_overlay_scope is required")?,
            )?;
        }
        for value in [
            &self.revision,
            &classifier.classifier_id,
            &classifier.model_revision,
            &classifier.tokenizer_revision,
            &classifier.taxonomy_revision,
        ] {
            validate_name(value)?;
        }
        if self.allowed_sites.is_empty() || self.allowed_sites.len() > 128 || self.mappings.is_empty() {
            return Err("complexity_policy: mappings and 1..128 allowed_sites are required".into());
        }
        for site in &self.allowed_sites {
            validate_name(site)?;
        }
        Ok(())
    }

    /// Check every destination, including affinity/draining candidates, not just the first.
    fn validate_target(&self, model: &str, catalog: &RouteSnapshot) -> Result<(), FilterError> {
        if !crate::inference::model_selection::valid_model(model) {
            return Err("complexity_policy: target must satisfy the model_selection model identity contract".into());
        }
        let mut found = false;
        for candidate in &catalog.candidates {
            if candidate.kind == CapabilityKind::InferenceModel && candidate.name.as_ref() == model {
                found = true;
                if !self.allowed_sites.contains(candidate.site.as_ref()) {
                    return Err(format!("complexity_policy: model {model:?} has a forbidden destination").into());
                }
            }
        }
        if !found {
            return Err(format!("complexity_policy: model {model:?} is not in the published routing overlay").into());
        }
        Ok(())
    }
}

/// Bound configured values before they reach headers or observation labels.
fn validate_name(value: &str) -> Result<(), FilterError> {
    if value.trim().is_empty() || !is_promotable_value(value) || value.chars().any(char::is_control) {
        return Err(
            "complexity_policy: identities must be nonblank, control-free, header-safe and at most 256 bytes".into(),
        );
    }
    Ok(())
}
