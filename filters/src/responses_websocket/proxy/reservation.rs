// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! A reservation outlives its caller. The ledger also records the dispatch
//! boundary so a process exit can be recovered without relying on Drop.

use std::sync::Arc;

use uuid::Uuid;

use super::Proxy;
use crate::usage_accounting::Receipt;

/// Until the first provider send is polled, cancellation is known to cost zero.
pub(super) struct Reservation {
    /// Keep the original policy alive across a pipeline reload.
    proxy: Arc<Proxy>,
    /// Backend receipt for this turn.
    receipt: Receipt,
    /// Suppress refunds after a possibly partial write or a completed settlement.
    refundable: bool,
}

impl Reservation {
    /// Even when the client goes away during admission, the receiving task
    /// finishes creating the guard. A lost database acknowledgement is covered
    /// by the ledger's expiry of unclaimed reservations.
    pub(super) async fn create(
        proxy: Arc<Proxy>,
        subject: Arc<str>,
        model: String,
        key: Uuid,
    ) -> Result<Self, &'static str> {
        tokio::spawn(async move {
            let policy = proxy.config.accounting.as_ref().ok_or("accounting_unavailable")?;
            let receipt = policy.admit(&subject, &model, key).await?;
            Ok(Self {
                proxy,
                receipt,
                refundable: true,
            })
        })
        .await
        .map_err(|_error| "accounting_unavailable")?
    }

    /// A durable acknowledgement must precede the first provider write.
    pub(super) async fn claim(&mut self) -> Result<(), &'static str> {
        let policy = self.proxy.config.accounting.as_ref().ok_or("accounting_unavailable")?;
        policy
            .policy
            .begin_dispatch(self.receipt)
            .await
            .map_err(|_error| "accounting_unavailable")?;
        self.refundable = false;
        Ok(())
    }

    /// Reference the accepted operation when joining telemetry to its audit trail.
    pub(super) fn audit_id(&self) -> i64 {
        self.receipt.audit_id()
    }

    /// Once a total is known, finishing the observation must survive normal
    /// WebSocket cancellation, including credential expiry and drain.
    pub(super) async fn settle(mut self, units: Option<u32>) -> Result<(), &'static str> {
        let Some(units) = units else { return Ok(()) };
        self.refundable = false;
        let owner = Arc::clone(&self.proxy);
        let receipt = self.receipt;
        tokio::spawn(async move { record(&owner, receipt, units).await })
            .await
            .map_err(|_error| "accounting_unavailable")?
    }
}

/// A committed observation can be recovered by any replica. If storage was
/// unreachable, the ledger retains only the receipt and dispatch marker.
async fn record(proxy: &Proxy, receipt: Receipt, units: u32) -> Result<(), &'static str> {
    let policy = proxy.config.accounting.as_ref().ok_or("accounting_unavailable")?;
    let result = policy.settle(receipt, Some(units)).await;
    if result.is_err() {
        metrics::counter!("praxis_usage_settlement_errors_total").increment(1);
        tracing::error!("could not confirm usage settlement");
    }
    result
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.refundable
            && let Ok(runtime) = tokio::runtime::Handle::try_current()
        {
            let proxy = Arc::clone(&self.proxy);
            let receipt = self.receipt;
            // Best-effort immediate refund. If the runtime is already stopping,
            // an unclaimed reservation also expires at zero in the database.
            runtime.spawn(async move {
                let _result = record(&proxy, receipt, 0).await;
            });
        }
    }
}
