// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Store expiry, attachment deadlines and leased generation retirement.

use std::time::Duration;

use praxis_ai_store::vector_stores::{CatalogError, CleanupClaim, GenerationKey, LeaseToken};
use sqlx::{AssertSqlSafe, Row as _, postgres::PgRow};

use super::{NOW, PostgresVectorStoreCatalog as Catalog, Result, Tx, attachments, ingestion, micros};

/// Delete one or all memberships, handing off their current generations to
/// the reaper. Only single-file removals require a live store: store-wide
/// expiry and deletion already mark the store and increment its revision.
pub(super) async fn remove(
    c: &Catalog,
    tx: &mut Tx<'_>,
    tenant: &str,
    store: &str,
    file: Option<&str>,
) -> Result<bool> {
    let s = &c.stores;
    let sql = format!(
        "WITH removed AS (
            DELETE FROM {s}_attachments WHERE tenant_id=$1 AND store_id=$2
              AND ($3::text IS NULL OR (file_id=$3 AND {live}))
            RETURNING generation
        ), retired AS (
            UPDATE {s}_attempts SET cleanup_at=statement_timestamp() WHERE generation IN (SELECT generation FROM removed)
        ) SELECT EXISTS (SELECT 1 FROM removed)",
        live = attachments::live_store_guard(s),
    );
    let removed: bool = sqlx::query_scalar(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .bind(file)
        .fetch_one(&mut **tx)
        .await?;
    if removed && file.is_some() {
        c.advance(tx, tenant, store).await?;
    }
    Ok(removed)
}

/// Recheck the deadline under the store lock, marking the store at most once.
pub(super) async fn expire(c: &Catalog, tx: &mut Tx<'_>, tenant: &str, store: &str) -> Result<bool> {
    let sql = format!(
        "UPDATE {} SET expired=true, revision=revision+1 WHERE tenant_id=$1 AND id=$2
        AND NOT hidden AND NOT expired AND expires_at <= {NOW}",
        c.stores
    );
    let expired = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .execute(&mut **tx)
        .await?
        .rows_affected()
        != 0;
    if expired {
        remove(c, tx, tenant, store, None).await?;
    }
    Ok(expired)
}

/// Lock candidates in deadline order, skipping busy stores.
pub(super) async fn expire_due(c: &Catalog, limit: u32) -> Result<u32> {
    let mut tx = c.write().await?;
    let sql = format!(
        "SELECT tenant_id, id FROM {} WHERE NOT hidden AND NOT expired AND expires_at <= {NOW}
        ORDER BY expires_at LIMIT $1 FOR UPDATE SKIP LOCKED",
        c.stores
    );
    let rows: Vec<(String, String)> = sqlx::query_as(AssertSqlSafe(sql))
        .bind(i64::from(limit))
        .fetch_all(&mut *tx)
        .await?;
    let mut count = 0;
    for (tenant, store) in rows {
        count += u32::from(expire(c, &mut tx, &tenant, &store).await?);
    }
    tx.commit().await?;
    Ok(count)
}

/// A lapsed worker may still write to its generation until the index fences
/// it. Never reuse that generation for a later job or attempt.
pub(super) async fn retire(c: &Catalog, tx: &mut Tx<'_>, generation: Option<&str>) -> Result<()> {
    if let Some(generation) = generation {
        let sql = format!(
            "UPDATE {}_attempts SET cleanup_at=statement_timestamp() WHERE generation=$1",
            c.stores
        );
        sqlx::query(AssertSqlSafe(sql))
            .bind(generation)
            .execute(&mut **tx)
            .await?;
    }
    Ok(())
}

/// Select the earliest due transitions across both queues. Lock only the
/// parent rows so all worker paths use the same lock order.
pub(super) async fn sweep(c: &Catalog, limit: u32) -> Result<u32> {
    let mut tx = c.write().await?;
    let s = &c.stores;
    let sql = format!(
        "SELECT a.tenant_id, a.store_id, a.file_id, a.instance, a.status
        FROM {s}_attachments a JOIN {s} s ON s.tenant_id=a.tenant_id AND s.id=a.store_id
        WHERE NOT s.hidden AND NOT s.expired AND (s.expires_at IS NULL OR s.expires_at > {NOW})
          AND a.status IN ('in_progress','failed') AND coalesce(a.detach_at,a.ingestion_deadline) <= {NOW}
        ORDER BY coalesce(a.detach_at,a.ingestion_deadline) LIMIT $1 FOR UPDATE OF s SKIP LOCKED"
    );
    let rows = sqlx::query(AssertSqlSafe(sql))
        .bind(i64::from(limit))
        .fetch_all(&mut *tx)
        .await?;
    let mut count = 0;
    for row in &rows {
        count += u32::from(transition(c, &mut tx, row).await?);
    }
    tx.commit().await?;
    Ok(count)
}

/// Re-read after locking: a completed job or replacement must not inherit a
/// candidate's transition. Retention begins now, not at the missed deadline.
async fn transition(c: &Catalog, tx: &mut Tx<'_>, row: &PgRow) -> Result<bool> {
    let tenant = row.try_get("tenant_id")?;
    let store = row.try_get("store_id")?;
    let file = row.try_get("file_id")?;
    let status: &str = row.try_get("status")?;
    let sql = format!(
        "SELECT a.generation FROM {s}_attachments a JOIN {s} s ON s.tenant_id=a.tenant_id AND s.id=a.store_id
        WHERE a.tenant_id=$1 AND a.store_id=$2 AND a.file_id=$3 AND a.instance=$4 AND a.status=$5
          AND NOT s.hidden AND NOT s.expired AND (s.expires_at IS NULL OR s.expires_at > {NOW})
          AND coalesce(a.detach_at,a.ingestion_deadline) <= {NOW}",
        s = c.stores
    );
    let Some(current) = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .bind(file)
        .bind(row.try_get::<&str, _>("instance")?)
        .bind(status)
        .fetch_optional(&mut **tx)
        .await?
    else {
        return Ok(false);
    };
    if status == "failed" {
        return remove(c, tx, tenant, store, Some(file)).await;
    }
    ingestion::timeout(c, tx, (tenant, store, file), current.try_get("generation")?).await?;
    Ok(true)
}

/// Lease exactly one generation, including abandoned cleanup work.
pub(super) async fn claim(c: &Catalog, lease_for: Duration) -> Result<Option<CleanupClaim>> {
    let mut tx = c.write().await?;
    let s = &c.stores;
    let sql = format!(
        "UPDATE {s}_attempts SET cleanup_token=gen_random_uuid()::text,
            cleanup_at=statement_timestamp() + $1::bigint * interval '1 microsecond'
        WHERE generation=(SELECT generation FROM {s}_attempts WHERE cleanup_at <= statement_timestamp()
            ORDER BY cleanup_at LIMIT 1 FOR UPDATE SKIP LOCKED)
        RETURNING generation, cleanup_token"
    );
    let row: Option<(String, String)> = sqlx::query_as(AssertSqlSafe(sql))
        .bind(micros(lease_for)?)
        .fetch_optional(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(row.map(|(generation, token)| CleanupClaim {
        generation: GenerationKey::new(generation),
        lease: LeaseToken::new(token),
    }))
}

/// Consume only the current token. Keep accepted outcomes, but discard rows
/// for superseded attempts which can never have a successful replay.
pub(super) async fn finish(c: &Catalog, claim: &CleanupClaim) -> Result<()> {
    let mut tx = c.write().await?;
    let s = &c.stores;
    let sql = format!(
        "UPDATE {s}_attempts SET cleanup_token=NULL, cleanup_at=NULL
        WHERE generation=$1 AND cleanup_token=$2 RETURNING outcome IS NULL"
    );
    let discard: bool = sqlx::query_scalar(AssertSqlSafe(sql))
        .bind(claim.generation.as_str())
        .bind(claim.lease.as_str())
        .fetch_optional(&mut *tx)
        .await?
        .ok_or(CatalogError::LeaseLost)?;
    if discard {
        let sql = format!("DELETE FROM {s}_attempts WHERE generation=$1");
        sqlx::query(AssertSqlSafe(sql))
            .bind(claim.generation.as_str())
            .execute(&mut *tx)
            .await?;
    }
    tx.commit().await?;
    Ok(())
}
