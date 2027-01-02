// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Ingestion lease fencing and durable outcome receipts.

use std::time::Duration;

use praxis_ai_store::{
    StateOwner,
    vector_stores::{
        AttachmentKey, CatalogError, GenerationKey, IngestionClaim, IngestionFailure, IngestionFailureCode,
        IngestionInput, IngestionOutcome, LeaseToken, VectorStoreId,
    },
};
use sqlx::{AssertSqlSafe, Row as _, postgres::PgRow};

use super::{NOW, PostgresVectorStoreCatalog as Catalog, Result, Tx, attachments, invalid, lifecycle, micros};

/// The store is locked before the reservation statement takes its snapshot.
pub(super) async fn claim(c: &Catalog, lease_for: Duration) -> Result<Option<IngestionClaim>> {
    let mut tx = c.write().await?;
    let s = &c.stores;
    let sql = format!(
        "SELECT a.tenant_id, a.store_id, a.file_id, a.instance
        FROM {s}_attachments a JOIN {s} s ON s.tenant_id=a.tenant_id AND s.id=a.store_id
        WHERE a.status='in_progress' AND a.run_at <= statement_timestamp() AND a.ingestion_deadline > {NOW}
            AND NOT s.hidden AND NOT s.expired AND (s.expires_at IS NULL OR s.expires_at > {NOW})
        ORDER BY a.run_at LIMIT 1 FOR UPDATE OF s SKIP LOCKED"
    );
    let Some(job) = sqlx::query(AssertSqlSafe(sql)).fetch_optional(&mut *tx).await? else {
        return Ok(None);
    };
    let Some(row) = reserve(c, &mut tx, &job, lease_for).await? else {
        return Ok(None);
    };
    lifecycle::retire(c, &mut tx, row.try_get("previous")?).await?;
    let claim = decode(&row)?;
    tx.commit().await?;
    Ok(Some(claim))
}

/// Recheck the exact job and both deadlines. The old generation comes from
/// this snapshot, not from the initial scan before locking the store.
async fn reserve(c: &Catalog, tx: &mut Tx<'_>, job: &PgRow, lease_for: Duration) -> Result<Option<PgRow>> {
    let s = &c.stores;
    let sql = format!(
        "WITH job AS (
        SELECT a.tenant_id,a.store_id,a.file_id,a.instance,a.owner_issuer,a.owner_subject,
               a.max_tokens,a.overlap_tokens,s.profile::text,a.generation AS previous
        FROM {s}_attachments a JOIN {s} s ON s.tenant_id=a.tenant_id AND s.id=a.store_id
        WHERE a.tenant_id=$1 AND a.store_id=$2 AND a.file_id=$3 AND a.instance=$4
          AND a.status='in_progress' AND a.run_at <= statement_timestamp() AND a.ingestion_deadline > {NOW}
          AND NOT s.hidden AND NOT s.expired AND (s.expires_at IS NULL OR s.expires_at > {NOW})
    ), attempt AS (
        INSERT INTO {s}_attempts (tenant_id,store_id,file_id,instance)
        SELECT tenant_id,store_id,file_id,instance FROM job RETURNING generation,lease
    ) UPDATE {s}_attachments a SET generation=g.generation,
        run_at=least(to_timestamp(a.ingestion_deadline),statement_timestamp()+$5::bigint * interval '1 microsecond')
        FROM job j, attempt g WHERE a.tenant_id=j.tenant_id AND a.store_id=j.store_id AND a.file_id=j.file_id
        RETURNING j.*, g.generation, g.lease"
    );
    Ok(sqlx::query(AssertSqlSafe(sql))
        .bind(job.try_get::<&str, _>("tenant_id")?)
        .bind(job.try_get::<&str, _>("store_id")?)
        .bind(job.try_get::<&str, _>("file_id")?)
        .bind(job.try_get::<&str, _>("instance")?)
        .bind(micros(lease_for)?)
        .fetch_optional(&mut **tx)
        .await?)
}

/// Only the admission owner's trusted components are used for the download.
fn decode(row: &PgRow) -> Result<IngestionClaim> {
    let owner = StateOwner::from_trusted_parts(
        row.try_get::<&str, _>("tenant_id")?,
        row.try_get::<&str, _>("owner_issuer")?,
        row.try_get::<&str, _>("owner_subject")?,
    )
    .map_err(super::conversion)?;
    Ok(IngestionClaim {
        generation: GenerationKey::new(row.try_get::<String, _>("generation")?),
        lease: LeaseToken::new(row.try_get::<String, _>("lease")?),
        input: IngestionInput {
            owner,
            key: AttachmentKey {
                store_id: VectorStoreId::new(row.try_get::<String, _>("store_id")?),
                file_id: row.try_get("file_id")?,
            },
            chunking: attachments::chunking(row)?,
            profile: serde_json::from_str(row.try_get("profile")?)?,
        },
    })
}

/// Public address of the membership associated with this claim.
fn address(claim: &IngestionClaim) -> (&str, &str, &str) {
    (
        claim.input.owner.tenant_id(),
        claim.input.key.store_id.as_str(),
        &claim.input.key.file_id,
    )
}

/// Both renewals and first outcomes must match the lease, generation, and
/// membership instance and be strictly before all deadlines at the write.
fn guarded_update(s: &str, changes: &str) -> String {
    format!(
        "UPDATE {s}_attachments a SET {changes} FROM {s} s, {s}_attempts g
        WHERE a.tenant_id=$1 AND a.store_id=$2 AND a.file_id=$3 AND a.generation=$4 AND g.lease=$5
          AND g.generation=a.generation AND g.instance=a.instance AND g.outcome IS NULL
          AND s.tenant_id=a.tenant_id AND s.id=a.store_id AND NOT s.hidden AND NOT s.expired
          AND (s.expires_at IS NULL OR s.expires_at > {NOW}) AND a.ingestion_deadline > {NOW}
          AND a.status='in_progress' AND a.run_at > statement_timestamp()"
    )
}

/// Lock even a hidden store so an accepted receipt remains replayable.
async fn lock(c: &Catalog, tx: &mut Tx<'_>, claim: &IngestionClaim) -> Result<()> {
    let (tenant, store, file) = address(claim);
    if !super::valid_text(file) {
        return Err(CatalogError::LeaseLost.into());
    }
    match c.lock(tx, tenant, store).await {
        Err(super::Failure::Catalog(CatalogError::StoreMissing)) => Err(CatalogError::LeaseLost.into()),
        other => other,
    }
}

/// Extend without truncating a still-valid longer lease.
pub(super) async fn renew(c: &Catalog, claim: &IngestionClaim, lease_for: Duration) -> Result<()> {
    let mut tx = c.write().await?;
    lock(c, &mut tx, claim).await?;
    let (tenant, store, file) = address(claim);
    let sql = guarded_update(
        &c.stores,
        "run_at=least(to_timestamp(a.ingestion_deadline),
        greatest(a.run_at, statement_timestamp()+$6::bigint * interval '1 microsecond'))",
    );
    let result = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .bind(file)
        .bind(claim.generation.as_str())
        .bind(claim.lease.as_str())
        .bind(micros(lease_for)?)
        .execute(&mut *tx)
        .await?;
    if result.rows_affected() == 0 {
        return Err(CatalogError::LeaseLost.into());
    }
    tx.commit().await?;
    Ok(())
}

/// Stable public failure categories.
fn code(error: IngestionFailure) -> &'static str {
    match error.code {
        IngestionFailureCode::InvalidFile => "invalid_file",
        IngestionFailureCode::UnsupportedFile => "unsupported_file",
        IngestionFailureCode::ServerError => "server_error",
    }
}

/// Time out the instance checked by the sweep under the store lock, even if
/// it has not been claimed yet. Retire any in-flight attempt atomically.
pub(super) async fn timeout(
    c: &Catalog,
    tx: &mut Tx<'_>,
    key: (&str, &str, &str),
    generation: Option<&str>,
) -> Result<()> {
    lifecycle::retire(c, tx, generation).await?;
    let error = IngestionFailure::TIMEOUT;
    let sql = format!(
        "UPDATE {}_attachments SET status='failed', generation=NULL, run_at=NULL, failure_code=$4,
        failure_message=$5, detach_at={NOW}+$6 WHERE tenant_id=$1 AND store_id=$2 AND file_id=$3",
        c.stores
    );
    sqlx::query(AssertSqlSafe(sql))
        .bind(key.0)
        .bind(key.1)
        .bind(key.2)
        .bind(code(error))
        .bind(error.message.0)
        .bind(c.retention)
        .execute(&mut **tx)
        .await?;
    Ok(())
}

/// Only the publication keeps the generation attached. The lease guard is
/// applied to each transition in the very same SQL statement.
fn changes(outcome: &IngestionOutcome) -> String {
    match outcome {
        IngestionOutcome::Publish { .. } => {
            "status='completed', run_at=NULL, usage_bytes=$6::text::numeric, manifest=$7::text::json".to_owned()
        },
        IngestionOutcome::RetryAfter(_) => {
            "generation=NULL, run_at=statement_timestamp()+$6::bigint * interval '1 microsecond'".to_owned()
        },
        IngestionOutcome::Fail(_) => format!(
            "status='failed', generation=NULL, run_at=NULL, failure_code=$6, failure_message=$7, detach_at={NOW}+$8"
        ),
    }
}

/// Apply the outcome with the lease guard in the same statement. Retry
/// backoff never moves the ingestion deadline.
async fn apply(c: &Catalog, tx: &mut Tx<'_>, claim: &IngestionClaim, outcome: &IngestionOutcome) -> Result<()> {
    let (tenant, store, file) = address(claim);
    let sql = guarded_update(&c.stores, &changes(outcome));
    let query = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .bind(file)
        .bind(claim.generation.as_str())
        .bind(claim.lease.as_str());
    let query = match outcome {
        IngestionOutcome::Publish { usage_bytes, manifest } => query
            .bind(usage_bytes.to_string())
            .bind(serde_json::to_string(manifest)?),
        IngestionOutcome::RetryAfter(delay) => query.bind(micros(*delay)?),
        IngestionOutcome::Fail(error) => {
            c.register_failure_message(error.message);
            query.bind(code(*error)).bind(error.message.0).bind(c.retention)
        },
    };
    if query.execute(&mut **tx).await?.rows_affected() == 0 {
        return Err(CatalogError::LeaseLost.into());
    }
    if matches!(outcome, IngestionOutcome::Publish { .. }) {
        advance_publication(c, tx, tenant, store).await?;
    }
    Ok(())
}

/// The store lock keeps the sum stable, and this statement sees the guarded
/// attachment update. Reject overflow before recording the outcome receipt.
async fn advance_publication(c: &Catalog, tx: &mut Tx<'_>, tenant: &str, store: &str) -> Result<()> {
    let s = &c.stores;
    let sql = format!(
        "UPDATE {s} SET revision=revision+1 WHERE tenant_id=$1 AND id=$2
        AND (SELECT sum(usage_bytes) FROM {s}_attachments WHERE tenant_id=$1 AND store_id=$2) <= {max}",
        max = u64::MAX,
    );
    let result = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .execute(&mut **tx)
        .await?;
    if result.rows_affected() == 0 {
        return Err(invalid("store usage exceeds u64::MAX"));
    }
    Ok(())
}

/// Require the same generation, token and address even for a replay.
async fn accepted(c: &Catalog, tx: &mut Tx<'_>, claim: &IngestionClaim) -> Result<Option<String>> {
    let (tenant, store, file) = address(claim);
    let s = &c.stores;
    let sql = format!(
        "SELECT outcome FROM {s}_attempts WHERE tenant_id=$1 AND store_id=$2 AND file_id=$3
        AND generation=$4 AND lease=$5"
    );
    Ok(sqlx::query_scalar(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .bind(file)
        .bind(claim.generation.as_str())
        .bind(claim.lease.as_str())
        .fetch_optional(&mut **tx)
        .await?
        .ok_or(CatalogError::LeaseLost)?)
}

/// Record a receipt even for retries. Match the original duration, not its
/// rounded timestamp. A replay cannot extend retention or reschedule a job.
pub(super) async fn finish(c: &Catalog, claim: &IngestionClaim, outcome: &IngestionOutcome) -> Result<()> {
    let mut tx = c.write().await?;
    lock(c, &mut tx, claim).await?;
    let receipt = serde_json::to_string(outcome)?;
    if let Some(old) = accepted(c, &mut tx, claim).await? {
        return if old == receipt {
            Ok(())
        } else {
            Err(CatalogError::Conflict { retry_after: None }.into())
        };
    }
    apply(c, &mut tx, claim, outcome).await?;
    let sql = format!(
        "UPDATE {}_attempts SET outcome=$2, cleanup_at=CASE WHEN $3 THEN NULL ELSE statement_timestamp() END
        WHERE generation=$1",
        c.stores
    );
    sqlx::query(AssertSqlSafe(sql))
        .bind(claim.generation.as_str())
        .bind(receipt)
        .bind(matches!(outcome, IngestionOutcome::Publish { .. }))
        .execute(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(())
}
