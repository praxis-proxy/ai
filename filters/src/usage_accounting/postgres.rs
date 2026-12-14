// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Runtime client for the externally provisioned accounting functions.
//! Each call is a single atomic statement. No database or schema is created.

pub(super) mod monitor;

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use sqlx::{
    PgPool,
    postgres::{PgConnectOptions, PgPoolOptions, PgSslMode},
};
use tokio::sync::OnceCell;

use super::{AccountingConfig, Charge, Denial, Ledger, Operation, Receipt};

/// Bound to one configured project for the lifetime of a filter.
#[derive(Debug)]
pub(super) struct PostgresLedger {
    /// Environment variable name only. Resolve its secret on first use.
    url_env: String,
    /// A pool belongs to a single filter policy and reconciliation worker.
    pool: OnceCell<Arc<PgPool>>,
}

impl From<sqlx::Error> for Denial {
    fn from(error: sqlx::Error) -> Self {
        match error
            .as_database_error()
            .and_then(sqlx::error::DatabaseError::code)
            .as_deref()
        {
            Some("P4101") => return Self::Exhausted,
            Some("P4102") => {
                metrics::counter!("praxis_usage_policy_conflicts_total").increment(1);
                tracing::warn!("another budget policy is active for this window");
                return Self::PolicyConflict;
            },
            _ => {},
        }
        tracing::error!("external usage ledger call failed");
        Self::Unavailable
    }
}

/// A Unix socket has no TLS layer. TCP always requires hostname and CA checks.
pub(super) fn connection_options(url: &str) -> Result<PgConnectOptions, Denial> {
    let options = url.parse::<PgConnectOptions>().map_err(|_error| Denial::Unavailable)?;
    if options.get_socket().is_none() && !matches!(options.get_ssl_mode(), PgSslMode::VerifyFull) {
        return Err(Denial::Unavailable);
    }
    Ok(options.options([("statement_timeout", "4000"), ("lock_timeout", "2000")]))
}

impl PostgresLedger {
    /// The factory validates the variable name. No environment or network I/O at bind time.
    pub(super) fn new(url_env: String) -> Self {
        Self {
            url_env,
            pool: OnceCell::new(),
        }
    }

    /// On-demand initialization also works for embedded filter runtimes.
    pub(super) async fn pool(&self, policy: &AccountingConfig) -> Result<&Arc<PgPool>, Denial> {
        self.connect(&policy.tenant, &policy.project).await
    }

    /// The background monitor and requests share one pool per policy.
    async fn connect(&self, tenant: &str, project: &str) -> Result<&Arc<PgPool>, Denial> {
        self.pool
            .get_or_try_init(|| async {
                let url = std::env::var(&self.url_env).map_err(|_error| Denial::Unavailable)?;
                let pool = Arc::new(
                    PgPoolOptions::new()
                        .max_connections(4)
                        .acquire_timeout(Duration::from_secs(3))
                        .connect_with(connection_options(&url)?)
                        .await?,
                );
                reconcile(&pool, tenant, project).await?;
                Ok(pool)
            })
            .await
    }
}

/// Bound each background transaction. Multiple replicas can drain different rows.
pub(super) async fn reconcile(pool: &PgPool, tenant: &str, project: &str) -> Result<i32, Denial> {
    Ok(sqlx::query_scalar("SELECT praxis_usage.reconcile($1,$2)")
        .bind(tenant)
        .bind(project)
        .fetch_one(pool)
        .await?)
}

#[async_trait]
impl Ledger for PostgresLedger {
    async fn debit(&self, policy: &AccountingConfig, op: Operation<'_>) -> Result<Receipt, Denial> {
        #[cfg(not(any(feature = "responses-websocket-filter", test)))]
        let Charge::Fixed(units) = op.charge;
        #[cfg(any(feature = "responses-websocket-filter", test))]
        let (Charge::Fixed(units) | Charge::Reserved(units)) = op.charge;
        let limits = &policy.budgets;
        if units == 0 || units > limits.subject || !super::valid(op.subject) || op.key.is_nil() {
            return Err(Denial::Unavailable);
        }
        let id: i64 = sqlx::query_scalar("SELECT praxis_usage.admit($1,$2,$3,$4,$5::text::uuid,$6,$7,$8,$9,$10)")
            .bind(&policy.tenant)
            .bind(&policy.project)
            .bind(op.subject)
            .bind(op.protocol)
            .bind(op.key.to_string())
            .bind(op.resource)
            .bind(i64::from(units))
            .bind(matches!(op.charge, Charge::Fixed(_)))
            .bind(i64::from(limits.window_seconds))
            .bind(
                [limits.tenant, limits.project, limits.subject]
                    .map(i64::from)
                    .as_slice(),
            )
            .fetch_one(self.pool(policy).await?.as_ref())
            .await?;
        if id == 0 {
            return Err(Denial::Duplicate);
        }
        Ok(Receipt(id))
    }

    #[cfg(any(feature = "responses-websocket-filter", test))]
    async fn begin_dispatch(&self, policy: &AccountingConfig, receipt: Receipt) -> Result<(), Denial> {
        let claimed: bool = sqlx::query_scalar("SELECT praxis_usage.begin_dispatch($1,$2,$3)")
            .bind(&policy.tenant)
            .bind(&policy.project)
            .bind(receipt.0)
            .fetch_one(self.pool(policy).await?.as_ref())
            .await?;
        claimed.then_some(()).ok_or(Denial::Duplicate)
    }

    #[cfg(any(feature = "responses-websocket-filter", test))]
    async fn settle(&self, policy: &AccountingConfig, receipt: Receipt, units: u32) -> Result<(), Denial> {
        let pool = self.pool(policy).await?.as_ref();
        // Once observed, another replica can finish this receipt even if the
        // balance update or its acknowledgement fails.
        let accepted = observe(pool, policy, receipt, units).await?;
        if !accepted {
            return Err(Denial::Duplicate);
        }
        sqlx::query("SELECT praxis_usage.reconcile($1,$2,$3)")
            .bind(&policy.tenant)
            .bind(&policy.project)
            .bind(receipt.0)
            .execute(pool)
            .await?;
        Ok(())
    }
}

/// Only retry transient storage failures. A conflicting receipt, permission
/// error or invalid policy cannot be repaired by resubmitting the statement.
#[cfg(any(feature = "responses-websocket-filter", test))]
fn transient(error: &sqlx::Error) -> bool {
    matches!(
        error,
        sqlx::Error::Io(_) | sqlx::Error::PoolTimedOut | sqlx::Error::WorkerCrashed
    ) || error
        .as_database_error()
        .and_then(sqlx::error::DatabaseError::code)
        .is_some_and(|code| {
            code.starts_with("08")
                || matches!(
                    code.as_ref(),
                    "55P03" | "57014" | "40001" | "40P01" | "57P01" | "57P02" | "57P03"
                )
        })
}

/// Resubmit the same immutable observation after lock contention or a lost
/// acknowledgement. Never re-enter admission or dispatch to the provider.
/// A prolonged outage leaves the dispatched receipt for explicit review.
#[cfg(any(feature = "responses-websocket-filter", test))]
async fn observe(pool: &PgPool, policy: &AccountingConfig, receipt: Receipt, units: u32) -> Result<bool, Denial> {
    let mut delays = [100, 300, 900].into_iter();
    let write = async {
        loop {
            let result = sqlx::query_scalar("SELECT praxis_usage.observe($1,$2,$3,$4)")
                .bind(&policy.tenant)
                .bind(&policy.project)
                .bind(receipt.0)
                .bind(i64::from(units))
                .fetch_one(pool)
                .await;
            match result {
                Err(error) if transient(&error) => {
                    let Some(delay) = delays.next() else {
                        return Err(error.into());
                    };
                    metrics::counter!("praxis_usage_observation_retries_total").increment(1);
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                },
                other => return other.map_err(Denial::from),
            }
        }
    };
    tokio::time::timeout(Duration::from_secs(12), write)
        .await
        .map_err(|_elapsed| Denial::Unavailable)?
}
