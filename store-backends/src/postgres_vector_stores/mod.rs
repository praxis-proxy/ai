// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! `PostgreSQL` vector store catalog. A store row is the serialization point
//! for all changes to its memberships, including worker and reaper changes.
//! The membership itself is the job. Attempts outlive memberships for cleanup
//! and exact outcome replay. No operation accesses the Files catalog.

mod attachments;
mod attributes;
mod catalog;
mod ingestion;
mod lifecycle;
mod page;
mod schema;
mod search;
mod stores;

use std::{collections::HashSet, sync::RwLock, time::Duration};

use praxis_ai_store::{
    PoolConfig,
    vector_stores::{
        AttachmentPolicy, CatalogError, CatalogResult, IngestionFailure, PositiveSeconds, SafeClientMessage,
    },
};
use sqlx::{AssertSqlSafe, Postgres, Transaction};

use crate::{
    PgTlsConfig,
    pool::apply_pool_config,
    postgres::pg_connect_options,
    postgres_retry::{PgBackendError, PgFailure, classify},
    redact_connection_error,
};

/// Durable, tenant-scoped vector store catalog backed by `PostgreSQL`.
///
/// The configured table name also serves as the prefix for the `_attachments`,
/// `_attempts` and `_schema_version` tables. Workers and readers must share the
/// same tables, attachment policy and capacity. Register any custom static
/// failure messages on every reader via [`Self::register_failure_message`].
pub struct PostgresVectorStoreCatalog {
    /// Connection pool shared by request and worker transactions.
    pool: sqlx::PgPool,
    /// Validated table name; auxiliary names derive from this one.
    stores: String,
    /// Maximum number of visible memberships per store.
    capacity: i64,
    /// Maximum lifetime from admission, in seconds.
    lifetime: i64,
    /// Time from failure to automatic detach, in seconds.
    retention: i64,
    /// Only statically approved messages may be restored from the database.
    messages: RwLock<HashSet<&'static str>>,
    /// Used only to redact backend errors.
    redact_url: String,
}

/// SQL clock for public timestamps and second-granularity deadlines. Unlike
/// `now()`, this advances past time spent waiting for a lock.
const NOW: &str = "floor(extract(epoch FROM statement_timestamp()))::bigint";

/// Local transaction type.
type Tx<'a> = Transaction<'a, Postgres>;

/// Defer database error classification and redaction to the trait boundary.
#[derive(Debug)]
enum Failure {
    /// Driver error, possibly retryable.
    Sql(sqlx::Error),
    /// Business error or invalid persisted data.
    Catalog(CatalogError),
}

/// Result before mapping a driver error to a redacted catalog failure.
type Result<T> = std::result::Result<T, Failure>;

impl From<sqlx::Error> for Failure {
    fn from(e: sqlx::Error) -> Self {
        Self::Sql(e)
    }
}

impl From<CatalogError> for Failure {
    fn from(e: CatalogError) -> Self {
        Self::Catalog(e)
    }
}

impl From<serde_json::Error> for Failure {
    fn from(e: serde_json::Error) -> Self {
        Self::Catalog(CatalogError::Backend(Box::new(e)))
    }
}

/// `PostgreSQL` `text` and `jsonb` cannot represent U+0000.
fn valid_text(text: &str) -> bool {
    !text.contains('\0')
}

/// An ID outside the `text` domain cannot match a stored resource.
fn validate_store_id(store: &str) -> Result<()> {
    if !valid_text(store) {
        return Err(CatalogError::StoreMissing.into());
    }
    Ok(())
}

/// Invalid stored data or unrepresentable input.
fn invalid(message: &'static str) -> Failure {
    CatalogError::Backend(message.into()).into()
}

/// Microseconds, rounded up to the database's timestamp resolution.
fn micros(duration: Duration) -> Result<i64> {
    i64::try_from(duration.as_nanos().div_ceil(1_000)).map_err(conversion)
}

/// `PostgreSQL` timestamps end before Unix second `9_224_318_016_000`. Leave
/// over 7,000 years from the Unix epoch for the database clock when adding
/// either duration. Claims and renewals convert the resulting ingestion
/// deadline from `BIGINT` to `TIMESTAMPTZ`.
const MAX_POLICY_SECONDS: i64 = 9_000_000_000_000;

/// Reject unsafe deadlines before opening the pool or admitting any jobs.
fn policy_seconds(field: &str, value: PositiveSeconds) -> CatalogResult<i64> {
    match i64::try_from(value.get()) {
        Ok(seconds) if seconds <= MAX_POLICY_SECONDS => Ok(seconds),
        _ => Err(CatalogError::Backend(Box::new(PgBackendError::new(
            PgFailure::NonRetryable,
            format!("{field} exceeds the PostgreSQL catalog limit of {MAX_POLICY_SECONDS} seconds"),
        )))),
    }
}

/// Wrap an initialization or driver error without disclosing credentials.
fn backend(url: &str, class: PgFailure, error: &dyn std::fmt::Display) -> PgBackendError {
    PgBackendError::new(class, redact_connection_error(url, &error.to_string()))
}

impl PostgresVectorStoreCatalog {
    /// Connect and initialize the versioned catalog and its auxiliary tables.
    /// `max_files` applies to each store, including failed memberships. Initial
    /// admission also has an independent limit of 500 files per request.
    /// Each attachment policy duration is limited to 9,000,000,000,000 seconds
    /// so deadlines fit both `BIGINT` and `TIMESTAMPTZ`.
    ///
    /// # Errors
    /// Returns a backend error for invalid configuration, a connection failure,
    /// or a schema incompatible with the catalog.
    #[expect(
        clippy::too_many_arguments,
        reason = "connection settings and independent catalog limits"
    )]
    pub async fn new(
        database_url: &str,
        stores_table: &str,
        tls: &PgTlsConfig<'_>,
        pool_config: Option<&PoolConfig>,
        max_files: u32,
        policy: AttachmentPolicy,
    ) -> CatalogResult<Self> {
        let config_error = |e| CatalogError::Backend(Box::new(backend(database_url, PgFailure::NonRetryable, &e)));
        let lifetime = policy_seconds("max_ingestion_lifetime", policy.max_ingestion_lifetime)?;
        let retention = policy_seconds("failed_attachment_retention", policy.failed_attachment_retention)?;
        schema::validate(stores_table).map_err(config_error)?;
        let options = pg_connect_options(database_url, tls).map_err(config_error)?;
        let pool = Box::pin(apply_pool_config(sqlx::postgres::PgPoolOptions::new(), pool_config).connect_with(options))
            .await
            .map_err(|e| CatalogError::Backend(Box::new(backend(database_url, PgFailure::Unavailable, &e))))?;
        Box::pin(schema::initialize(&pool, stores_table))
            .await
            .map_err(config_error)?;
        Ok(Self {
            pool,
            stores: stores_table.to_owned(),
            capacity: i64::from(max_files),
            lifetime,
            retention,
            messages: RwLock::new(HashSet::from([IngestionFailure::TIMEOUT.message.0])),
            redact_url: database_url.to_owned(),
        })
    }

    /// Register an approved failure message on startup so readers can restore
    /// failures written by other processes or previous runs. The built-in
    /// timeout and messages supplied by local workers are registered automatically.
    pub fn register_failure_message(&self, message: SafeClientMessage) {
        self.messages
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(message.0);
    }

    /// Close the connection pool.
    pub async fn close(&self) {
        self.pool.close().await;
    }

    /// Writes take fresh snapshots after locking.
    async fn write(&self) -> Result<Tx<'_>> {
        self.begin("BEGIN ISOLATION LEVEL READ COMMITTED").await
    }

    /// Store visibility, cursors, and the requested records share a snapshot.
    async fn snapshot(&self) -> Result<Tx<'_>> {
        self.begin("BEGIN ISOLATION LEVEL REPEATABLE READ, READ ONLY").await
    }

    /// Use the same bounded lock and statement waits as the Files catalog.
    async fn begin(&self, statement: &'static str) -> Result<Tx<'_>> {
        let mut tx = Box::pin(self.pool.begin_with(statement)).await?;
        sqlx::query("SET LOCAL lock_timeout = '1s'").execute(&mut *tx).await?;
        sqlx::query("SET LOCAL statement_timeout = '30s'")
            .execute(&mut *tx)
            .await?;
        Ok(tx)
    }

    /// Lock before checking the deadline in a separate statement. Keep hidden
    /// rows lockable for ingestion receipts even after store deletion.
    async fn lock(&self, tx: &mut Tx<'_>, tenant: &str, store: &str) -> Result<()> {
        validate_store_id(store)?;
        let sql = format!("SELECT 1 FROM {} WHERE tenant_id=$1 AND id=$2 FOR UPDATE", self.stores);
        sqlx::query(AssertSqlSafe(sql))
            .bind(tenant)
            .bind(store)
            .fetch_optional(&mut **tx)
            .await?
            .ok_or(CatalogError::StoreMissing)?;
        Ok(())
    }

    /// Check visibility before attachment access, returning the search revision.
    async fn live(&self, tx: &mut Tx<'_>, tenant: &str, store: &str) -> Result<i64> {
        validate_store_id(store)?;
        let sql = format!(
            "SELECT revision, expired OR coalesce(expires_at <= {NOW}, false) FROM {}
             WHERE tenant_id=$1 AND id=$2 AND NOT hidden",
            self.stores
        );
        let (revision, expired): (i64, bool) = sqlx::query_as(AssertSqlSafe(sql))
            .bind(tenant)
            .bind(store)
            .fetch_optional(&mut **tx)
            .await?
            .ok_or(CatalogError::StoreMissing)?;
        if expired {
            return Err(CatalogError::StoreExpired.into());
        }
        Ok(revision)
    }

    /// Advance the revision only for a change to membership or eligibility.
    async fn advance(&self, tx: &mut Tx<'_>, tenant: &str, store: &str) -> Result<()> {
        let sql = format!(
            "UPDATE {} SET revision=revision+1 WHERE tenant_id=$1 AND id=$2",
            self.stores
        );
        sqlx::query(AssertSqlSafe(sql))
            .bind(tenant)
            .bind(store)
            .execute(&mut **tx)
            .await?;
        Ok(())
    }

    /// Separate domain outcomes from retryable failures.
    fn attempt<T>(&self, result: Result<T>) -> std::result::Result<CatalogResult<T>, PgBackendError> {
        match result {
            Ok(value) => Ok(Ok(value)),
            Err(Failure::Catalog(e)) => Ok(Err(e)),
            Err(Failure::Sql(e)) => Err(backend(&self.redact_url, classify(&e), &e)),
        }
    }

    /// Map one attempt to the public contract.
    fn finish<T>(&self, result: Result<T>) -> CatalogResult<T> {
        self.attempt(result).map_err(|e| CatalogError::Backend(Box::new(e)))?
    }
}

/// Retain the underlying cause of a failed numeric or identity conversion.
fn conversion(e: impl std::error::Error + Send + Sync + 'static) -> Failure {
    CatalogError::Backend(Box::new(e)).into()
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::indexing_slicing,
    reason = "tests"
)]
mod tests;
