// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Enforce the publication snapshot validated by a semantic decision.

use std::sync::Arc;

use http::HeaderName;
use praxis_ai_apis::RecordAiMetadata as _;
use praxis_filter::{FilterAction, HttpFilterContext, PendingHeaderResult, Rejection};

use crate::{
    inference::model_selection::{EFFECTIVE_MODEL, error},
    routing::overlay::RouteSnapshot,
};

/// Proxy-owned binding; never serialized to a client-controlled header.
#[derive(Clone)]
pub(crate) struct PolicyRouteBinding {
    /// Selected public identity, independent of backend-name translation.
    pub model: Arc<str>,
    /// Exact scope and destination set validated by policy.
    pub catalog_hash: [u8; 32],
    /// Set only after `intelligent_route` applies a matching candidate.
    pub routed_cluster: Option<Arc<str>>,
}

/// Refuse revision changes or shortcuts before pool/affinity selection.
pub(crate) fn validate_route_binding(
    ctx: &mut HttpFilterContext<'_>,
    snapshot: &RouteSnapshot,
    header: &HeaderName,
) -> Result<(), Rejection> {
    let Some(binding) = ctx.extensions.get::<PolicyRouteBinding>() else {
        return Ok(());
    };
    if ctx.cluster.is_none()
        && ctx.filter_metadata.get("mcp.method").is_none()
        && binding.catalog_hash == snapshot.content_hash
        && identity_matches(ctx, header, &binding.model)
    {
        return Ok(());
    }
    ctx.record_ai_metadata("complexity_policy.degrade_reason", "route_binding_mismatch");
    Err(error(
        503,
        "route_binding_mismatch",
        "Model routing is unavailable. Ask your administrator to align automatic selection and routing with the same published models and public model identity.",
    ))
}

/// Record the applied cluster without copying a cluster name.
pub(crate) fn mark_route_binding(ctx: &mut HttpFilterContext<'_>, action: &FilterAction) {
    if matches!(action, FilterAction::Continue)
        && let Some(binding) = ctx.extensions.get_mut::<PolicyRouteBinding>()
    {
        binding.routed_cluster.clone_from(&ctx.cluster);
        if let Some(pool) = ctx.cluster.as_deref() {
            tracing::debug!(
                request_id = ctx.request_id(),
                chosen_model = ctx.filter_metadata.get(EFFECTIVE_MODEL),
                pool,
                "semantic pool selected"
            );
        }
    }
}

/// Require the router's identity to survive pending downstream header mutations.
pub(crate) fn identity_matches(ctx: &HttpFilterContext<'_>, header: &HeaderName, model: &str) -> bool {
    if ctx.request.headers.get(header).and_then(|value| value.to_str().ok()) != Some(model) {
        return false;
    }
    match ctx.pending_header_value(header) {
        Ok(PendingHeaderResult::Absent) => true,
        Ok(PendingHeaderResult::Value(value)) => value == model,
        Ok(PendingHeaderResult::Removed) | Err(_) => false,
    }
}
