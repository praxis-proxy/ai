// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Store settings, computed visibility and snapshot aggregates.

use praxis_ai_store::{
    StateOwner,
    vector_stores::{
        CatalogError, Change, EmbeddingProfile, ExpirationPolicy, FileCounts, IntegerIn, NewAttachment,
        NewStoreSettings, RecordPage, StoreChanges, StoreListQuery, StoreRecord, StoreStatus, VectorStoreId,
    },
};
use sqlx::{AssertSqlSafe, Row as _, postgres::PgRow};

use super::{NOW, PostgresVectorStoreCatalog as Catalog, Result, Tx, attachments, invalid, lifecycle, page::Listing};

/// Derive aggregates from visible memberships instead of synchronizing separate
/// counters on every state transition. Expiry masks them even before a sweep.
fn select(s: &str) -> String {
    format!(
        "SELECT m.id, m.name, m.description, m.metadata::text, m.days, m.created_at,
        m.last_active_at, m.expires_at, (m.expired OR coalesce(m.expires_at <= {NOW},false)) AS due, totals.*
        FROM {s} m CROSS JOIN LATERAL (
            SELECT count(*) FILTER (WHERE status='in_progress') AS pending,
                   count(*) FILTER (WHERE status='completed') AS completed,
                   count(*) FILTER (WHERE status='failed') AS failed,
                   count(*) FILTER (WHERE status='cancelled') AS cancelled,
                   coalesce(sum(usage_bytes),0)::text AS usage
            FROM {s}_attachments a WHERE a.tenant_id=m.tenant_id AND a.store_id=m.id
              AND NOT m.expired AND (m.expires_at IS NULL OR m.expires_at > {NOW})
        ) totals"
    )
}

/// Convert a count without truncating or wrapping.
fn count(row: &PgRow, column: &str) -> Result<u64> {
    u64::try_from(row.try_get::<i64, _>(column)?).map_err(super::conversion)
}

/// Counts include failed memberships until the actual detach transaction.
fn counts(row: &PgRow) -> Result<FileCounts> {
    let in_progress = count(row, "pending")?;
    let completed = count(row, "completed")?;
    let failed = count(row, "failed")?;
    let cancelled = count(row, "cancelled")?;
    Ok(FileCounts {
        in_progress,
        completed,
        failed,
        cancelled,
        total: in_progress + completed + failed + cancelled,
    })
}

/// Decode and revalidate the bounded duration from storage.
fn expiration(days: i32) -> Result<ExpirationPolicy> {
    let days = u32::try_from(days)
        .ok()
        .and_then(IntegerIn::new)
        .ok_or_else(|| invalid("invalid expiration policy"))?;
    Ok(ExpirationPolicy { days })
}

/// Decode the settings and aggregate projection together.
fn record(row: &PgRow) -> Result<StoreRecord> {
    let file_counts = counts(row)?;
    let status = if row.try_get("due")? {
        StoreStatus::Expired
    } else if file_counts.in_progress > 0 {
        StoreStatus::InProgress
    } else {
        StoreStatus::Completed
    };
    Ok(StoreRecord {
        id: VectorStoreId::new(row.try_get::<String, _>("id")?),
        name: row.try_get("name")?,
        description: row.try_get("description")?,
        metadata: row
            .try_get::<Option<&str>, _>("metadata")?
            .map(serde_json::from_str)
            .transpose()?,
        expiration: row.try_get::<Option<i32>, _>("days")?.map(expiration).transpose()?,
        created_at: row.try_get("created_at")?,
        last_active_at: row.try_get("last_active_at")?,
        expires_at: row.try_get("expires_at")?,
        status,
        file_counts,
        usage_bytes: row.try_get::<&str, _>("usage")?.parse().map_err(super::conversion)?,
    })
}

/// Read one store, including within a creating or updating transaction.
async fn read(c: &Catalog, tx: &mut Tx<'_>, tenant: &str, store: &str) -> Result<StoreRecord> {
    let sql = format!(
        "{} WHERE m.tenant_id=$1 AND m.id=$2 AND NOT m.hidden",
        select(&c.stores)
    );
    let row = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .fetch_optional(&mut **tx)
        .await?
        .ok_or(CatalogError::StoreMissing)?;
    record(&row)
}

/// Create and admit the entire batch, or leave no store or jobs behind.
#[expect(clippy::too_many_arguments, reason = "one atomic creation request")]
pub(super) async fn create(
    c: &Catalog,
    owner: &StateOwner,
    store: &str,
    settings: NewStoreSettings,
    profile: EmbeddingProfile,
    files: Vec<NewAttachment>,
) -> Result<StoreRecord> {
    super::validate_store_id(store)?;
    let mut tx = c.write().await?;
    let sql = format!(
        "INSERT INTO {} (tenant_id,id,owner_issuer,owner_subject,name,description,metadata,days,profile)
        VALUES ($1,$2,$3,$4,$5,$6,$7::text::json,$8,$9::text::json) ON CONFLICT DO NOTHING",
        c.stores
    );
    let created = sqlx::query(AssertSqlSafe(sql))
        .bind(owner.tenant_id())
        .bind(store)
        .bind(owner.issuer())
        .bind(owner.subject())
        .bind(settings.name)
        .bind(settings.description)
        .bind(settings.metadata.map(|m| serde_json::to_string(&m)).transpose()?)
        .bind(settings.expiration.map(|p| i64::from(p.days.get())))
        .bind(serde_json::to_string(&profile)?)
        .execute(&mut *tx)
        .await?;
    if created.rows_affected() == 0 {
        return Err(CatalogError::Conflict { retry_after: None }.into());
    }
    if !files.is_empty() {
        attachments::admit(c, &mut tx, owner, store, &files).await?;
    }
    let value = read(c, &mut tx, owner.tenant_id(), store).await?;
    tx.commit().await?;
    Ok(value)
}

/// Visible store including logically expired stores.
pub(super) async fn get(c: &Catalog, tenant: &str, store: &str) -> Result<StoreRecord> {
    super::validate_store_id(store)?;
    let mut tx = c.snapshot().await?;
    let value = read(c, &mut tx, tenant, store).await?;
    tx.commit().await?;
    Ok(value)
}

/// Tenant-local keyset page with aggregates.
pub(super) async fn list(c: &Catalog, tenant: &str, query: StoreListQuery) -> Result<RecordPage<StoreRecord>> {
    let mut tx = c.snapshot().await?;
    let listing = Listing {
        table: &c.stores,
        tenant,
        store: None,
        status: None,
    };
    let page = listing
        .rows(&mut tx, select(&c.stores), &query, VectorStoreId::as_str)
        .await?;
    tx.commit().await?;
    Ok(RecordPage {
        items: page.items.iter().map(record).collect::<Result<_>>()?,
        has_more: page.has_more,
    })
}

/// Apply a nullable field patch.
fn patch<T>(current: Option<T>, change: Change<T>) -> Option<T> {
    match change {
        Change::Unchanged => current,
        Change::Set(v) => Some(v),
        Change::Clear => None,
    }
}

/// Do not let a change revive an overdue store. Expiry is committed even when
/// the requested update itself must return `StoreExpired`.
pub(super) async fn update(c: &Catalog, tenant: &str, store: &str, changes: StoreChanges) -> Result<StoreRecord> {
    let mut tx = c.write().await?;
    c.lock(&mut tx, tenant, store).await?;
    let old = read(c, &mut tx, tenant, store).await?;
    let sql = format!(
        "UPDATE {} SET name=$3, metadata=$4::text::json, days=$5
        WHERE tenant_id=$1 AND id=$2 AND NOT expired AND (expires_at IS NULL OR expires_at > {NOW})",
        c.stores
    );
    let changed = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .bind(patch(Some(old.name), changes.name).unwrap_or_default())
        .bind(
            patch(old.metadata, changes.metadata)
                .map(|m| serde_json::to_string(&m))
                .transpose()?,
        )
        .bind(patch(old.expiration, changes.expiration).map(|p| i64::from(p.days.get())))
        .execute(&mut *tx)
        .await?;
    lifecycle::expire(c, &mut tx, tenant, store).await?;
    if changed.rows_affected() == 0 {
        tx.commit().await?;
        return Err(CatalogError::StoreExpired.into());
    }
    let updated = read(c, &mut tx, tenant, store).await?;
    tx.commit().await?;
    Ok(updated)
}

/// Retire all generations and hide the store, including when expired.
pub(super) async fn hide(c: &Catalog, tenant: &str, store: &str) -> Result<()> {
    super::validate_store_id(store)?;
    let mut tx = c.write().await?;
    let sql = format!(
        "UPDATE {} SET hidden=true, revision=revision+1 WHERE tenant_id=$1 AND id=$2 AND NOT hidden",
        c.stores
    );
    if sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .execute(&mut *tx)
        .await?
        .rows_affected()
        == 0
    {
        return Err(CatalogError::StoreMissing.into());
    }
    lifecycle::remove(c, &mut tx, tenant, store, None).await?;
    tx.commit().await?;
    Ok(())
}
