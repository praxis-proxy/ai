// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Exact pgvector search and immutable, generation-scoped chunk storage.

mod read;
mod schema;
mod write;

use async_trait::async_trait;
use praxis_ai_store::{
    PoolConfig, StoreError,
    vector_stores::{
        Candidate, Chunk, DependencyError, EmbeddedChunk, EmbeddingVector, GenerationKey, GenerationSource, IndexError,
        IndexResult, IndexedUsage, Stream, VectorIndex,
    },
};

use crate::{
    PgTlsConfig,
    pool::apply_pool_config,
    postgres::pg_connect_options,
    postgres_retry::{PgBackendError, PgFailure, classify},
    redact_connection_error,
};

/// A `PostgreSQL` vector index backed by the pgvector extension.
///
/// The index owns a pool and schema independent of the catalog. Each
/// [query](VectorIndex::nearest) supplies its own [`GenerationSource`].
/// The only shared identifiers are generation keys, which must be unique
/// across the lifetime of these tables, including discarded generations.
pub struct PgVectorIndex {
    /// Dedicated to index operations, never used to access catalog data.
    pool: sqlx::PgPool,
    /// Validated generation table and prefix for auxiliary tables.
    table: String,
}

impl PgVectorIndex {
    /// Connect to the index database and initialize `table`, `table_chunks`
    /// and `table_schema_version`. Install the `vector` extension if absent.
    /// It can also be provisioned in advance by a database administrator.
    /// If any index table exists in the current schema, all three must be
    /// present and permanent, and `table_schema_version` must contain
    /// exactly one row matching the supported version.
    ///
    /// # Errors
    /// Returns an error for invalid settings, an unavailable database, or
    /// an incompatible schema or missing extension.
    pub async fn new(
        database_url: &str,
        table: &str,
        tls: &PgTlsConfig<'_>,
        pool_config: Option<&PoolConfig>,
    ) -> IndexResult<Self> {
        let config_error = |e: StoreError| invalid(redact_connection_error(database_url, &e.to_string()));
        schema::validate(table).map_err(config_error)?;
        let options = pg_connect_options(database_url, tls).map_err(config_error)?;
        let pool = Box::pin(apply_pool_config(sqlx::postgres::PgPoolOptions::new(), pool_config).connect_with(options))
            .await
            .map_err(|e| IndexError::Transient(redact_connection_error(database_url, &e.to_string()).into()))?;
        Box::pin(schema::initialize(&pool, table)).await.map_err(config_error)?;
        Ok(Self {
            pool,
            table: table.to_owned(),
        })
    }

    /// Close the index pool without closing the catalog.
    pub async fn close(&self) {
        self.pool.close().await;
    }
}

/// Permanent input, configuration or data error.
fn invalid(error: impl Into<DependencyError>) -> IndexError {
    IndexError::Backend(error.into())
}

/// Keep bound text, embeddings and connection details out of driver errors.
fn database(error: sqlx::Error) -> IndexError {
    let class = match error.as_database_error() {
        // PostgreSQL also uses 57014 for deliberate cancellations. Only retry confirmed statement timeouts.
        Some(db) if db.code().as_deref() == Some("57014") && db.message().contains("statement timeout") => {
            PgFailure::Retryable
        },
        _ => classify(&error),
    };
    let message = match error {
        sqlx::Error::Database(db) => format!("vector index SQLSTATE {}", db.code().as_deref().unwrap_or("unknown")),
        _ => "vector index database operation failed".to_owned(),
    };
    let source = Box::new(PgBackendError::new(class, message));
    match class {
        PgFailure::Unavailable | PgFailure::Retryable => IndexError::Transient(source),
        PgFailure::NonRetryable => IndexError::Backend(source),
    }
}

/// pgvector's full-precision `vector` accepts 1 to 16,000 finite components.
fn dimensions(vector: &[f32]) -> IndexResult<i32> {
    if !(1..=16_000).contains(&vector.len()) || !vector.iter().all(|v| v.is_finite()) {
        return Err(invalid("invalid embedding"));
    }
    i32::try_from(vector.len()).map_err(invalid)
}

#[async_trait]
impl VectorIndex for PgVectorIndex {
    async fn put_chunks(&self, generation: &GenerationKey, chunks: Vec<EmbeddedChunk>) -> IndexResult<()> {
        write::put(self, generation.as_str().as_bytes(), chunks).await
    }

    async fn seal(&self, generation: &GenerationKey) -> IndexResult<IndexedUsage> {
        write::seal(self, generation.as_str().as_bytes()).await
    }

    async fn open_chunks(&self, generation: &GenerationKey) -> IndexResult<Stream<Chunk, IndexError>> {
        read::open(self, generation.as_str().as_bytes()).await
    }

    async fn nearest(
        &self,
        source: &GenerationSource,
        query: &EmbeddingVector,
        limit: u32,
    ) -> IndexResult<Vec<Candidate>> {
        read::nearest(self, source, query, limit).await
    }

    async fn discard(&self, generation: &GenerationKey) -> IndexResult<()> {
        write::discard(self, generation.as_str().as_bytes()).await
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::too_many_lines,
    clippy::indexing_slicing,
    reason = "tests"
)]
mod tests;
