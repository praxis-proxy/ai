// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Serialize every write, seal and discard on the generation row. The lock
//! is taken before reading or deleting chunks, including on first use.

use praxis_ai_store::vector_stores::{EmbeddedChunk, IndexError, IndexResult, IndexedUsage};
use sqlx::{AssertSqlSafe, Postgres, QueryBuilder};

use super::{PgVectorIndex, database, dimensions, invalid};
use crate::postgres_transaction::{self, Tx};

/// Create or lock this generation and pin its first nonempty batch's
/// dimension. A discarded generation can never be resurrected.
async fn lock(tx: &mut Tx, table: &str, key: &[u8], dims: Option<i32>) -> IndexResult<Option<i64>> {
    let sql = format!(
        "INSERT INTO {table} AS g (generation, dimensions) VALUES ($1, $2)
         ON CONFLICT (generation) DO UPDATE SET dimensions = COALESCE(g.dimensions, EXCLUDED.dimensions)
         WHERE NOT g.discarded AND
           (g.dimensions IS NULL OR EXCLUDED.dimensions IS NULL OR g.dimensions = EXCLUDED.dimensions)
         RETURNING usage_bytes"
    );
    sqlx::query_scalar(AssertSqlSafe(sql))
        .bind(key)
        .bind(dims)
        .fetch_optional(&mut **tx)
        .await
        .map_err(database)?
        .ok_or(IndexError::Conflict)
}

/// Collapse exact duplicates before ON CONFLICT: `PostgreSQL` cannot update
/// the same row twice in one INSERT. Compare the actual bits, including -0.
fn prepare(chunks: &mut Vec<EmbeddedChunk>) -> IndexResult<Option<i32>> {
    let Some(first) = chunks.first() else { return Ok(None) };
    let dims = dimensions(&first.vector)?;
    for item in &*chunks {
        if dimensions(&item.vector)? != dims {
            return Err(IndexError::Conflict);
        }
    }
    chunks.sort_unstable_by_key(|item| item.chunk.ordinal);
    chunks
        .dedup_by(|a, b| a.chunk == b.chunk && a.vector.iter().zip(&b.vector).all(|(x, y)| x.to_bits() == y.to_bits()));
    if chunks.array_windows().any(|[a, b]| a.chunk.ordinal == b.chunk.ordinal) {
        return Err(IndexError::Conflict);
    }
    Ok(Some(dims))
}

/// Conditional upsert counts only new rows and exact replays. Bind `real[]`
/// and cast on the server to avoid decimal conversion of embedding values.
async fn insert(tx: &mut Tx, table: &str, key: &[u8], chunks: &[EmbeddedChunk]) -> IndexResult<()> {
    let mut sql = QueryBuilder::<Postgres>::new(format!(
        "INSERT INTO {table}_chunks AS c (generation, ordinal, start_byte, content, embedding) "
    ));
    sql.push_values(chunks, |mut row, item| {
        row.push_bind(key)
            .push_bind(i64::from(item.chunk.ordinal))
            .push_bind(item.chunk.start_byte.to_string())
            .push_unseparated("::numeric")
            .push_bind(item.chunk.text.as_bytes())
            .push_bind(&item.vector)
            .push_unseparated("::vector");
    });
    sql.push(
        " ON CONFLICT (generation, ordinal) DO UPDATE SET ordinal = EXCLUDED.ordinal
              WHERE c.start_byte = EXCLUDED.start_byte AND c.content = EXCLUDED.content
              AND vector_send(c.embedding) = vector_send(EXCLUDED.embedding)",
    );
    let result = sql
        .build()
        .persistent(false)
        .execute(&mut **tx)
        .await
        .map_err(database)?;
    if usize::try_from(result.rows_affected()) != Ok(chunks.len()) {
        return Err(IndexError::Conflict);
    }
    Ok(())
}

/// Split large inputs below the bind limit but roll back the entire batch
/// on any conflict, including one discovered in the last statement.
pub(super) async fn put(index: &PgVectorIndex, key: &[u8], mut chunks: Vec<EmbeddedChunk>) -> IndexResult<()> {
    let dims = prepare(&mut chunks)?;
    let mut tx = postgres_transaction::write(&index.pool).await.map_err(database)?;
    if lock(&mut tx, &index.table, key, dims).await?.is_some() {
        return Err(IndexError::Conflict);
    }
    for batch in chunks.chunks(256) {
        insert(&mut tx, &index.table, key, batch).await?;
    }
    tx.commit().await.map_err(database)
}

/// Count each stored UTF-8 byte (including overlap) and four bytes per
/// embedding component, not `PostgreSQL` row overhead or replayed writes.
async fn usage(tx: &mut Tx, table: &str, key: &[u8]) -> IndexResult<i64> {
    let sql = format!(
        "UPDATE {table} g SET usage_bytes = totals.text_bytes + totals.n * COALESCE(g.dimensions, 0) * 4
         FROM (SELECT COALESCE(sum(octet_length(content)), 0) AS text_bytes, count(*) AS n
               FROM {table}_chunks WHERE generation = $1
               HAVING count(*) = COALESCE(max(ordinal) + 1, 0)) AS totals
         WHERE g.generation = $1 RETURNING usage_bytes"
    );
    sqlx::query_scalar(AssertSqlSafe(sql))
        .bind(key)
        .fetch_optional(&mut **tx)
        .await
        .map_err(database)?
        .ok_or(IndexError::Conflict)
}

/// Lock first so the aggregate sees all writes that won the race to seal.
pub(super) async fn seal(index: &PgVectorIndex, key: &[u8]) -> IndexResult<IndexedUsage> {
    let mut tx = postgres_transaction::write(&index.pool).await.map_err(database)?;
    let stored = match lock(&mut tx, &index.table, key, None).await? {
        Some(bytes) => bytes,
        None => usage(&mut tx, &index.table, key).await?,
    };
    let bytes = u64::try_from(stored).map_err(invalid)?;
    tx.commit().await.map_err(database)?;
    Ok(IndexedUsage { bytes })
}

/// Keep a durable tombstone even if the first write hasn't happened yet.
pub(super) async fn discard(index: &PgVectorIndex, key: &[u8]) -> IndexResult<()> {
    let mut tx = postgres_transaction::write(&index.pool).await.map_err(database)?;
    let table = &index.table;
    sqlx::query(AssertSqlSafe(format!(
        "INSERT INTO {table} (generation, discarded) VALUES ($1, true)
         ON CONFLICT (generation) DO UPDATE SET discarded = true, usage_bytes = NULL, dimensions = NULL"
    )))
    .bind(key)
    .execute(&mut *tx)
    .await
    .map_err(database)?;
    sqlx::query(AssertSqlSafe(format!(
        "DELETE FROM {table}_chunks WHERE generation = $1"
    )))
    .bind(key)
    .execute(&mut *tx)
    .await
    .map_err(database)?;
    tx.commit().await.map_err(database)
}
