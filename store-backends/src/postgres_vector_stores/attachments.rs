// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Admission, membership visibility and content reads.

use praxis_ai_store::{
    StateOwner,
    vector_stores::{
        AttachmentKey, AttachmentListQuery, AttachmentRecord, AttachmentState, Attributes, CatalogError, ChunkSizes,
        FileStatus, GenerationKey, IngestionFailure, IngestionFailureCode, LimitKind, NewAttachment, PublishedContent,
        RecordPage, ReportedChunking, SafeClientMessage, VectorStoreId,
    },
};
use sqlx::{AssertSqlSafe, Row as _, postgres::PgRow};

use super::{NOW, PostgresVectorStoreCatalog as Catalog, Result, Tx, attributes, invalid, lifecycle, page::Listing};

/// Check the parent first so an invalid file ID cannot mask a missing or expired store.
async fn check_key(c: &Catalog, tx: &mut Tx<'_>, tenant: &str, key: &AttachmentKey) -> Result<()> {
    c.live(tx, tenant, key.store_id.as_str()).await?;
    validate_file_id(&key.file_id)
}

/// Reject IDs that cannot be stored or looked up as `text`.
fn validate_file_id(file: &str) -> Result<()> {
    if !super::valid_text(file) {
        return Err(CatalogError::AttachmentMissing.into());
    }
    Ok(())
}

/// Admit a nonempty batch under the previously inserted or locked store row.
pub(super) async fn admit(
    c: &Catalog,
    tx: &mut Tx<'_>,
    owner: &StateOwner,
    store: &str,
    files: &[NewAttachment],
) -> Result<()> {
    if files.len() > 500 {
        return Err(CatalogError::LimitExceeded(LimitKind::InitialFiles).into());
    }
    let tenant = owner.tenant_id();
    c.live(tx, tenant, store).await?;
    for file in files {
        validate_file_id(&file.file_id)?;
    }
    let sql = format!(
        "SELECT count(*) FROM {}_attachments WHERE tenant_id=$1 AND store_id=$2",
        c.stores
    );
    let count: i64 = sqlx::query_scalar(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .fetch_one(&mut **tx)
        .await?;
    let size = i64::try_from(files.len()).map_err(super::conversion)?;
    if size > c.capacity - count {
        return Err(CatalogError::LimitExceeded(LimitKind::StoreFiles).into());
    }
    let inserted = insert(c, tx, owner, store, files).await?;
    if inserted != files.len() as u64 {
        // The insert skips expired stores as well as duplicate memberships.
        c.live(tx, tenant, store).await?;
        return Err(CatalogError::Conflict { retry_after: None }.into());
    }
    c.advance(tx, tenant, store).await
}

/// Guard a membership write at its own statement timestamp. The first two
/// parameters are the tenant and the locked store, respectively.
pub(super) fn live_store_guard(s: &str) -> String {
    format!(
        "EXISTS (SELECT 1 FROM {s} WHERE tenant_id=$1 AND id=$2
            AND NOT hidden AND NOT expired AND (expires_at IS NULL OR expires_at > {NOW}))"
    )
}

/// Check expiry at the same statement timestamp that sets `created_at` for the whole batch.
fn insert_sql(s: &str) -> String {
    format!(
        "INSERT INTO {s}_attachments (tenant_id, store_id, owner_issuer, owner_subject, ingestion_deadline,
        file_id, filename, attributes, max_tokens, overlap_tokens)
        SELECT $1,$2,$3,$4,{NOW}+$5,f.id,f.name,f.attrs,f.size,f.overlap
        FROM unnest($6::text[], $7::text[], $8::jsonb[], $9::bigint[], $10::bigint[]) AS f(id,name,attrs,size,overlap)
        WHERE {live}
        ON CONFLICT DO NOTHING",
        live = live_store_guard(s),
    )
}

/// `ON CONFLICT` also catches duplicates within the batch; the caller rolls back any partial insert.
async fn insert(c: &Catalog, tx: &mut Tx<'_>, owner: &StateOwner, store: &str, files: &[NewAttachment]) -> Result<u64> {
    let attributes = files
        .iter()
        .map(|f| attributes::encode(f.attributes.as_ref()))
        .collect::<Result<Vec<_>>>()?;
    let sizes = |get: fn(ChunkSizes) -> u32| files.iter().map(|f| i64::from(get(f.chunking))).collect::<Vec<_>>();
    Ok(sqlx::query(AssertSqlSafe(insert_sql(&c.stores)))
        .bind(owner.tenant_id())
        .bind(store)
        .bind(owner.issuer())
        .bind(owner.subject())
        .bind(c.lifetime)
        .bind(files.iter().map(|f| f.file_id.as_str()).collect::<Vec<_>>())
        .bind(files.iter().map(|f| f.filename.as_str()).collect::<Vec<_>>())
        .bind(attributes)
        .bind(sizes(ChunkSizes::max_tokens))
        .bind(sizes(ChunkSizes::overlap_tokens))
        .execute(&mut **tx)
        .await?
        .rows_affected())
}

/// Read the pinned settings for both the API projection and ingestion jobs.
pub(super) fn chunking(row: &PgRow) -> Result<ChunkSizes> {
    let tokens = |key: &str| u32::try_from(row.try_get::<i32, _>(key)?).map_err(super::conversion);
    ChunkSizes::new(tokens("max_tokens")?, tokens("overlap_tokens")?).ok_or_else(|| invalid("invalid chunk sizes"))
}

/// Stored status literal for list filtering.
fn name(status: FileStatus) -> &'static str {
    match status {
        FileStatus::InProgress => "in_progress",
        FileStatus::Completed => "completed",
        FileStatus::Failed => "failed",
        FileStatus::Cancelled => "cancelled",
    }
}

/// Parse the constrained status column.
fn status(row: &PgRow) -> Result<FileStatus> {
    match row.try_get::<&str, _>("status")? {
        "in_progress" => Ok(FileStatus::InProgress),
        "completed" => Ok(FileStatus::Completed),
        "failed" => Ok(FileStatus::Failed),
        "cancelled" => Ok(FileStatus::Cancelled),
        _ => Err(invalid("unknown attachment status")),
    }
}

/// Do not promote arbitrary database text to client-facing static messages.
fn failure(c: &Catalog, row: &PgRow) -> Result<IngestionFailure> {
    let code = match row.try_get::<&str, _>("failure_code")? {
        "invalid_file" => IngestionFailureCode::InvalidFile,
        "unsupported_file" => IngestionFailureCode::UnsupportedFile,
        "server_error" => IngestionFailureCode::ServerError,
        _ => return Err(invalid("unknown ingestion failure code")),
    };
    let text: &str = row.try_get("failure_message")?;
    let message = c
        .messages
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(text)
        .copied()
        .ok_or_else(|| invalid("unregistered ingestion failure message"))?;
    Ok(IngestionFailure {
        code,
        message: SafeClientMessage(message),
    })
}

/// Membership projection shared by list, retrieval and updates.
fn record(c: &Catalog, row: &PgRow) -> Result<AttachmentRecord> {
    let state = match status(row)? {
        FileStatus::InProgress => AttachmentState::InProgress,
        FileStatus::Cancelled => AttachmentState::Cancelled,
        FileStatus::Failed => AttachmentState::Failed {
            last_error: failure(c, row)?,
        },
        FileStatus::Completed => AttachmentState::Completed {
            usage_bytes: row
                .try_get::<&str, _>("usage_bytes")?
                .parse()
                .map_err(super::conversion)?,
        },
    };
    Ok(AttachmentRecord {
        key: AttachmentKey {
            store_id: VectorStoreId::new(row.try_get::<String, _>("store_id")?),
            file_id: row.try_get("file_id")?,
        },
        created_at: row.try_get("created_at")?,
        attributes: attributes::decode(row)?,
        chunking: Some(ReportedChunking::Static(chunking(row)?)),
        state,
    })
}

/// Columns required for rendering an attachment.
const COLUMNS: &str = "store_id, file_id, created_at, attributes, max_tokens, overlap_tokens,
    status, usage_bytes::text, failure_code, failure_message";

/// Address an attachment only after the store check.
async fn read(c: &Catalog, tx: &mut Tx<'_>, tenant: &str, key: &AttachmentKey) -> Result<AttachmentRecord> {
    let sql = format!(
        "SELECT {COLUMNS} FROM {}_attachments WHERE tenant_id=$1 AND store_id=$2 AND file_id=$3",
        c.stores
    );
    let row = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(key.store_id.as_str())
        .bind(&key.file_id)
        .fetch_optional(&mut **tx)
        .await?
        .ok_or(CatalogError::AttachmentMissing)?;
    record(c, &row)
}

/// Admit a single new membership and pending job.
pub(super) async fn attach(
    c: &Catalog,
    owner: &StateOwner,
    store: &VectorStoreId,
    file: NewAttachment,
) -> Result<AttachmentRecord> {
    let mut tx = c.write().await?;
    c.lock(&mut tx, owner.tenant_id(), store.as_str()).await?;
    admit(c, &mut tx, owner, store.as_str(), std::slice::from_ref(&file)).await?;
    let key = AttachmentKey {
        store_id: store.clone(),
        file_id: file.file_id,
    };
    let value = read(c, &mut tx, owner.tenant_id(), &key).await?;
    tx.commit().await?;
    Ok(value)
}

/// Read a membership and its ingestion state.
pub(super) async fn get(c: &Catalog, tenant: &str, key: &AttachmentKey) -> Result<AttachmentRecord> {
    let mut tx = c.snapshot().await?;
    check_key(c, &mut tx, tenant, key).await?;
    let value = read(c, &mut tx, tenant, key).await?;
    tx.commit().await?;
    Ok(value)
}

/// List only visible memberships in the specified store.
pub(super) async fn list(
    c: &Catalog,
    tenant: &str,
    store: &str,
    query: AttachmentListQuery,
) -> Result<RecordPage<AttachmentRecord>> {
    let mut tx = c.snapshot().await?;
    c.live(&mut tx, tenant, store).await?;
    let table = format!("{}_attachments", c.stores);
    let listing = Listing {
        table: &table,
        tenant,
        store: Some(store),
        status: query.status.map(name),
    };
    let page = listing
        .rows(
            &mut tx,
            format!("SELECT {COLUMNS} FROM {table} m"),
            &query.page,
            String::as_str,
        )
        .await?;
    tx.commit().await?;
    Ok(RecordPage {
        items: page.items.iter().map(|r| record(c, r)).collect::<Result<_>>()?,
        has_more: page.has_more,
    })
}

/// An identical replacement is not a search revision change.
pub(super) async fn replace(
    c: &Catalog,
    tenant: &str,
    key: &AttachmentKey,
    value: Option<Attributes>,
) -> Result<AttachmentRecord> {
    let mut tx = c.write().await?;
    let store = key.store_id.as_str();
    c.lock(&mut tx, tenant, store).await?;
    check_key(c, &mut tx, tenant, key).await?;
    // Use the same numeric equality as search, keeping SQL NULL distinct from {}.
    let sql = format!(
        "UPDATE {s}_attachments SET attributes=$4 WHERE tenant_id=$1 AND store_id=$2 AND file_id=$3
         AND attributes IS DISTINCT FROM $4 AND {live} RETURNING {COLUMNS}",
        s = c.stores,
        live = live_store_guard(&c.stores),
    );
    let updated = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .bind(&key.file_id)
        .bind(attributes::encode(value.as_ref())?)
        .fetch_optional(&mut *tx)
        .await?;
    let current = if let Some(row) = updated {
        c.advance(&mut tx, tenant, store).await?;
        record(c, &row)?
    } else {
        // Distinguish expiry from an unchanged or missing membership.
        c.live(&mut tx, tenant, store).await?;
        read(c, &mut tx, tenant, key).await?
    };
    tx.commit().await?;
    Ok(current)
}

/// Remove a membership and revoke the current attempt in one commit.
pub(super) async fn hide(c: &Catalog, tenant: &str, key: &AttachmentKey) -> Result<()> {
    let store = key.store_id.as_str();
    let mut tx = c.write().await?;
    c.lock(&mut tx, tenant, store).await?;
    check_key(c, &mut tx, tenant, key).await?;
    if !lifecycle::remove(c, &mut tx, tenant, store, Some(&key.file_id)).await? {
        c.live(&mut tx, tenant, store).await?;
        return Err(CatalogError::AttachmentMissing.into());
    }
    tx.commit().await?;
    Ok(())
}

/// Fetch the publication and corresponding manifest in one snapshot.
pub(super) async fn content(c: &Catalog, tenant: &str, key: &AttachmentKey) -> Result<PublishedContent> {
    let mut tx = c.snapshot().await?;
    check_key(c, &mut tx, tenant, key).await?;
    let sql = format!(
        "SELECT status, generation, manifest::text FROM {}_attachments
        WHERE tenant_id=$1 AND store_id=$2 AND file_id=$3",
        c.stores
    );
    let row = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(key.store_id.as_str())
        .bind(&key.file_id)
        .fetch_optional(&mut *tx)
        .await?
        .ok_or(CatalogError::AttachmentMissing)?;
    tx.commit().await?;
    let status = status(&row)?;
    if status != FileStatus::Completed {
        return Err(CatalogError::ContentNotReady(status).into());
    }
    Ok(PublishedContent {
        generation: GenerationKey::new(row.try_get::<String, _>("generation")?),
        manifest: serde_json::from_str(row.try_get("manifest")?)?,
    })
}
