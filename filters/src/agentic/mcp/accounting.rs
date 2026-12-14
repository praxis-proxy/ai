// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Adapter for future Kuadrant MCP Gateway integration. Today the Praxis classifier alone supplies the envelope.
//! Charge an admitted MCP tool invocation once, using the classifier's
//! validated envelope. Discovery and initialization do not consume units.

use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use praxis_filter::HttpFilterContext;
use serde::Deserialize;
use uuid::Uuid;

use super::envelope::{McpEnvelope, McpMethod};
use crate::usage_accounting::{AccountingConfig, Charge, Denial, Operation};

/// Per-instance request state. The buffered body and request hooks can run
/// in either order. Only the second phase can commit the admission.
enum Phase {
    /// The head authenticated first. No bearer token is retained.
    Verified(String),
    /// The body ran first. No balance has been touched yet.
    Classified(ToolCall),
}

/// Minimal validated facts needed after the pre-read body is released.
struct ToolCall {
    /// Scoped retry key supplied by the caller.
    key: Uuid,
    /// Allowlisted tool, bounded by configuration validation.
    resource: String,
    /// Fixed admission fee selected by this policy.
    units: u32,
}

/// The tool price map is also the allowlist for this tenant and project.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ToolAccounting {
    /// Shared [identity, storage and budgets](../../operations/usage-accounting.md).
    policy: AccountingConfig,
    /// Fixed admission fee for each allowed tool.
    tools: BTreeMap<String, u32>,
}

impl ToolAccounting {
    /// Reject unpriced or ambiguous configurations before accepting requests.
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            !self.tools.is_empty()
                && self.tools.iter().all(|(name, price)| !name.trim().is_empty()
                    && name.len() <= 128
                    && !name.chars().any(char::is_control)
                    && *price > 0),
            "expected a map of allowed tools to positive prices"
        );
        self.policy
            .validate(self.tools.values().copied().max().unwrap_or_default())
    }

    /// Authenticate every method exactly once, even when there is no body.
    /// A rejected identity can never spend the buffered call's key or budget.
    pub(super) async fn authorize(&self, ctx: &mut HttpFilterContext<'_>) -> Result<(), u16> {
        let id = ctx.current_filter_id.ok_or(503_u16)?;
        let subject = self.policy.authenticate(ctx).await.ok_or(403_u16)?.subject;
        match Self::take_phase(ctx, id)? {
            Some(Phase::Classified(call)) => self.charge(&subject, call).await,
            Some(Phase::Verified(_)) => Err(403),
            None => {
                ctx.filter_state.insert(id, Box::new(Phase::Verified(subject)));
                Ok(())
            },
        }
    }

    /// Fail closed if a pipeline supplies an unexpected state for this instance.
    fn take_phase(ctx: &mut HttpFilterContext<'_>, id: usize) -> Result<Option<Phase>, u16> {
        ctx.filter_state
            .remove(&id)
            .map(|value| value.downcast::<Phase>().map(|phase| *phase).map_err(|_err| 503_u16))
            .transpose()
    }

    /// Reject missing, malformed or ambiguous retry identifiers.
    fn operation_id(ctx: &HttpFilterContext<'_>) -> Result<Uuid, u16> {
        let mut keys = ctx.request.headers.get_all("idempotency-key").iter();
        keys.next()
            .and_then(|v| v.to_str().ok())
            .and_then(|v| Uuid::parse_str(v).ok())
            .filter(|id| !id.is_nil() && keys.next().is_none())
            .ok_or(400_u16)
    }

    /// Require an explicit UUID. JSON-RPC IDs are only unique in a session.
    pub(super) async fn admit(&self, ctx: &mut HttpFilterContext<'_>, mcp: &McpEnvelope) -> Result<(), u16> {
        if mcp.method != McpMethod::ToolsCall {
            return Ok(());
        }
        let id = ctx.current_filter_id.ok_or(503_u16)?;
        let resource = mcp.name.as_deref().ok_or(400_u16)?;
        let units = *self.tools.get(resource).ok_or(403_u16)?;
        let call = ToolCall {
            key: Self::operation_id(ctx)?,
            resource: resource.to_owned(),
            units,
        };
        match Self::take_phase(ctx, id)? {
            Some(Phase::Verified(subject)) => self.charge(&subject, call).await,
            Some(Phase::Classified(_)) => Err(400),
            None => {
                ctx.filter_state.insert(id, Box::new(Phase::Classified(call)));
                Ok(())
            },
        }
    }

    /// Commit only when both local identity and envelope checks succeeded.
    async fn charge(&self, subject: &str, call: ToolCall) -> Result<(), u16> {
        let op = Operation {
            subject,
            protocol: "mcp",
            key: call.key,
            resource: &call.resource,
            charge: Charge::Fixed(call.units),
        };
        self.policy
            .debit(op)
            .await
            .map(|_receipt| ())
            .map_err(|denial| match denial {
                Denial::Duplicate => 409,
                Denial::Exhausted => 429,
                Denial::PolicyConflict | Denial::Unavailable => 503,
            })
    }
}
