// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Weak registrations follow filter reloads. Binding a policy does no I/O.
//! The serving runtime drives checks even when no client has connected.

use std::sync::{Arc, Mutex, Weak};

use futures::{StreamExt as _, stream};

use super::{Denial, PostgresLedger, reconcile};

/// Keep only the scope needed to reconcile idle filters.
#[derive(Clone)]
struct Scope {
    /// No ownership of a retired policy.
    ledger: Weak<PostgresLedger>,
    /// Operator-assigned tenant.
    tenant: String,
    /// Operator-assigned project.
    project: String,
}

/// Process-local policy inventory. Never hold this lock over database I/O.
static POLICIES: Mutex<Vec<Scope>> = Mutex::new(Vec::new());

/// Register the pool without reading a secret at configuration time.
pub(in crate::usage_accounting) fn track(url_env: String, tenant: &str, project: &str) -> Arc<PostgresLedger> {
    let ledger = Arc::new(PostgresLedger::new(url_env));
    let mut scopes = POLICIES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    scopes.retain(|scope| scope.ledger.strong_count() > 0);
    scopes.push(Scope {
        ledger: Arc::downgrade(&ledger),
        tenant: tenant.to_owned(),
        project: project.to_owned(),
    });
    drop(scopes);
    ledger
}

/// Verify the writer connection, current schema and runtime grants. Reconcile
/// only this policy's scope. Never create synthetic charges for health checks.
async fn probe(scope: Scope) -> Result<(i64, i64), Denial> {
    let Some(ledger) = scope.ledger.upgrade() else {
        return Ok((0, 0));
    };
    let pool = ledger.connect(&scope.tenant, &scope.project).await?.as_ref();
    reconcile(pool, &scope.tenant, &scope.project).await?;
    let (ready, pending, oldest): (bool, i64, i64) = sqlx::query_as(
        "SELECT current_setting('transaction_read_only') = 'off'
         AND has_function_privilege('praxis_usage.admit(text,text,text,text,uuid,text,bigint,boolean,bigint,bigint[])','EXECUTE')
         AND has_function_privilege('praxis_usage.begin_dispatch(text,text,bigint)','EXECUTE')
         AND has_function_privilege('praxis_usage.observe(text,text,bigint,bigint)','EXECUTE'),
         outstanding,oldest FROM praxis_usage.health($1,$2)"
    ).bind(&scope.tenant).bind(&scope.project).fetch_one(pool).await?;
    ready.then_some((pending, oldest)).ok_or(Denial::Unavailable)
}

/// Run one bounded pass over active policies. A caller embedding the filters
/// outside the Praxis server should invoke this on startup and every 30 seconds.
/// The result is dependency readiness, independent of process liveness.
pub async fn refresh_accounting() -> bool {
    let ready = tokio::time::timeout(std::time::Duration::from_secs(25), check_policies())
        .await
        .unwrap_or_else(|_timeout| {
            metrics::counter!("praxis_usage_recovery_errors_total").increment(1);
            tracing::warn!("usage accounting checks timed out");
            false
        });
    metrics::gauge!("praxis_usage_ready").set(f64::from(ready));
    ready
}

/// Bound simultaneous probes and report pending work only on a complete pass.
async fn check_policies() -> bool {
    let scopes = POLICIES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let mut results = stream::iter(scopes).map(probe).buffer_unordered(8);
    let (mut ready, mut maximum, mut age) = (true, 0, 0);
    while let Some(result) = results.next().await {
        if let Ok((pending, oldest)) = result {
            // Multiple adapters can point at the same project. Report
            // the busiest scope rather than summing duplicate counts.
            maximum = maximum.max(pending);
            age = age.max(oldest);
        } else {
            ready = false;
            metrics::counter!("praxis_usage_recovery_errors_total").increment(1);
            tracing::warn!("usage accounting dependency unavailable, will retry");
        }
    }
    if ready {
        metrics::gauge!("praxis_usage_max_pending").set(f64::from(u32::try_from(maximum).unwrap_or(u32::MAX)));
        metrics::gauge!("praxis_usage_oldest_pending_seconds").set(f64::from(u32::try_from(age).unwrap_or(u32::MAX)));
    }
    ready
}
