// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Storage contract for both protocol adapters. A new backend implements this
//! interface and binds its own connection settings in the driver factory.

use async_trait::async_trait;
use uuid::Uuid;

use super::AccountingConfig;

/// A reservation covers unknown usage until a correlated terminal arrives.
/// A fixed fee is final at admission, even if the tool later fails.
#[derive(Clone, Copy)]
pub(crate) enum Charge {
    /// Responses usage in tokens.
    #[cfg(any(feature = "responses-websocket-filter", test))]
    Reserved(u32),
    /// Fixed tool fee for future Kuadrant MCP Gateway integration.
    Fixed(u32),
}

/// Protocol-neutral admission request. Never retains prompts or tool arguments.
pub(crate) struct Operation<'a> {
    /// Authenticated principal within the bound scope.
    pub subject: &'a str,
    /// Protocol discriminator in the idempotency key.
    pub protocol: &'static str,
    /// Client-supplied UUID reused across retries.
    pub key: Uuid,
    /// Allowed model or tool.
    pub resource: &'a str,
    /// Initial cost.
    pub charge: Charge,
}

/// Immutable identifier for settling one admitted operation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Receipt(
    #[cfg_attr(
        all(
            feature = "usage-accounting-postgres",
            not(any(feature = "responses-websocket-filter", test))
        ),
        expect(dead_code, reason = "fixed fees are final at admission")
    )]
    pub(super) i64,
);

#[cfg(feature = "responses-websocket-filter")]
impl Receipt {
    /// Stable reference within the configured ledger, independent of export retries.
    pub(crate) const fn audit_id(self) -> i64 {
        self.0
    }
}

/// Stable errors for protocol adapters. Database details stay private.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Denial {
    /// Previously accepted operation, including a pending reservation.
    Duplicate,
    /// At least one level has insufficient units.
    Exhausted,
    /// A different duration or ceiling is already active in this window.
    PolicyConflict,
    /// Persistence failed or the driver cannot confirm an outcome.
    Unavailable,
}

/// Replace the persistence implementation without changing protocol parsing.
/// Implementations must serialize competing writers and deduplicate settlement.
#[async_trait]
pub(crate) trait Ledger: std::fmt::Debug + Send + Sync {
    /// Commit an admission debit before permitting dispatch.
    async fn debit(&self, policy: &AccountingConfig, op: Operation<'_>) -> Result<Receipt, Denial>;
    /// Persist intent before the first possible provider write.
    #[cfg(any(feature = "responses-websocket-filter", test))]
    async fn begin_dispatch(&self, policy: &AccountingConfig, receipt: Receipt) -> Result<(), Denial>;
    /// Replace a provisional debit once. Repeating an identical settlement is safe.
    #[cfg(any(feature = "responses-websocket-filter", test))]
    async fn settle(&self, policy: &AccountingConfig, receipt: Receipt, units: u32) -> Result<(), Denial>;
}
