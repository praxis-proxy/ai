// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Adapt durable unit accounting to the lifecycle of one Responses turn.
//! The shared policy selects the backend. This adapter handles only admission
//! and settlement, so a new driver needs no WebSocket-specific code.

use serde::Deserialize;
use uuid::Uuid;

use crate::usage_accounting::{AccountingConfig, Charge, Denial, Operation, Receipt};

/// A conservative debit covers interruptions, including process termination.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TurnAccounting {
    /// Shared [identity, storage and budgets](../../operations/usage-accounting.md).
    pub policy: AccountingConfig,
    /// Units held at admission until replaced by actual token usage.
    pub reserve_tokens: u32,
    /// Provider-specific worst-case framing tokens for an independent text prompt.
    pub input_overhead_tokens: u32,
}

impl TurnAccounting {
    /// Consume a scoped UUID exactly once, including across reconnects.
    pub async fn admit(&self, subject: &str, model: &str, key: Uuid) -> Result<Receipt, &'static str> {
        let op = Operation {
            subject,
            resource: model,
            protocol: "responses",
            key,
            charge: Charge::Reserved(self.reserve_tokens),
        };
        self.policy.debit(op).await.map_err(|error| match error {
            Denial::Duplicate => "duplicate_operation",
            Denial::Exhausted => "budget_exhausted",
            Denial::PolicyConflict => "accounting_policy_conflict",
            Denial::Unavailable => "accounting_unavailable",
        })
    }

    /// A missing total leaves the conservative charge intact. A known zero
    /// is distinguishable from an interrupted turn.
    pub async fn settle(&self, receipt: Receipt, total: Option<u32>) -> Result<(), &'static str> {
        // Unknown usage remains reserved for the reconciliation worker, which
        // records it separately from a provider-confirmed full charge.
        let Some(total) = total else { return Ok(()) };
        self.policy
            .settle(receipt, total)
            .await
            .map_err(|_error| "accounting_unavailable")
    }
}
