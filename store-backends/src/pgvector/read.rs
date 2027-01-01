// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Ordered content snapshots and exact, eligibility-first top-k search.

use futures::{StreamExt as _, TryStreamExt as _};
use praxis_ai_store::vector_stores::{
    Candidate, Chunk, GenerationKey, GenerationSource, IndexError, IndexResult, Score, Stream,
};
use sqlx::{AssertSqlSafe, Row as _, postgres::PgRow};

use super::{PgVectorIndex, database, dimensions, invalid};
use crate::postgres_transaction::{self, Tx};

/// Decode only the original bytes, without the embedding.
fn chunk(row: &PgRow) -> IndexResult<Chunk> {
    let ordinal = row.try_get::<i64, _>("ordinal").map_err(database)?;
    let start = row.try_get::<&str, _>("start_byte").map_err(database)?;
    Ok(Chunk {
        ordinal: u32::try_from(ordinal).map_err(invalid)?,
        start_byte: start.parse().map_err(invalid)?,
        text: String::from_utf8(row.try_get("content").map_err(database)?).map_err(|e| invalid(e.utf8_error()))?,
    })
}

/// Establish the snapshot before returning a reader. A later discard cannot
/// truncate it, even if no chunk has yet been polled.
pub(super) async fn open(index: &PgVectorIndex, key: &[u8]) -> IndexResult<Stream<Chunk, IndexError>> {
    let mut tx = postgres_transaction::snapshot(&index.pool).await.map_err(database)?;
    let table = &index.table;
    let sealed = sqlx::query_scalar::<_, bool>(AssertSqlSafe(format!(
        "SELECT EXISTS (SELECT FROM {table} WHERE generation = $1 AND usage_bytes IS NOT NULL)"
    )))
    .bind(key)
    .fetch_one(&mut *tx)
    .await
    .map_err(database)?;
    if !sealed {
        return Err(IndexError::GenerationMissing);
    }
    let rows = postgres_transaction::cursor(tx, |sql| {
        sql.push("SELECT ordinal, start_byte::text, content FROM ")
            .push(table)
            .push("_chunks WHERE generation = ")
            .push_bind(key)
            .push(" ORDER BY ordinal");
    })
    .await
    .map_err(database)?;
    Ok(rows.map(|row| chunk(&row.map_err(database)?)).boxed())
}

/// Decode the same chunk fields plus search identity and bounded score.
fn candidate(row: &PgRow) -> IndexResult<Candidate> {
    let key = String::from_utf8(row.try_get("generation").map_err(database)?).map_err(|e| invalid(e.utf8_error()))?;
    let score = Score::new(row.try_get("score").map_err(database)?).ok_or_else(|| invalid("invalid similarity"))?;
    Ok(Candidate {
        generation: GenerationKey::new(key),
        chunk: chunk(row)?,
        score,
    })
}

/// Each published generation must be sealed in the ranking snapshot,
/// even if empty, unless a concurrent discard left a tombstone.
async fn validate_batch(tx: &mut Tx, table: &str, keys: &[&[u8]]) -> IndexResult<()> {
    let missing = sqlx::query_scalar::<_, bool>(AssertSqlSafe(format!(
        "SELECT EXISTS (
             SELECT FROM unnest($1::bytea[]) AS requested(generation)
             LEFT JOIN {table} g USING (generation)
             WHERE g.generation IS NULL OR (g.usage_bytes IS NULL AND NOT g.discarded)
         )"
    )))
    .bind(keys)
    .fetch_one(&mut **tx)
    .await
    .map_err(database)?;
    if missing {
        return Err(IndexError::GenerationMissing);
    }
    Ok(())
}

/// Restrict before LIMIT. Normalize before cosine distance to avoid float4
/// overflow/underflow, map distance [0,2] to score [1,0], and give undefined
/// cosine (zero norm) score zero. BYTEA ordering matches Rust string order.
async fn ranked(
    tx: &mut Tx,
    table: &str,
    keys: &[GenerationKey],
    query: &[f32],
    limit: u32,
) -> IndexResult<Vec<Candidate>> {
    let keys: Vec<_> = keys.iter().map(|k| k.as_str().as_bytes()).collect();
    validate_batch(tx, table, &keys).await?;
    // A zero limit skips ranking, not validation of this or later batches.
    if limit == 0 {
        return Ok(Vec::new());
    }
    let sql = format!(
        "SELECT generation, ordinal, start_byte::text, content,
                COALESCE(NULLIF(1 - (l2_normalize(embedding) <=> l2_normalize($2::vector)) / 2,
                                'NaN'::float8), 0) AS score
         FROM {table}_chunks JOIN {table} USING (generation)
         WHERE generation = ANY($1) AND usage_bytes IS NOT NULL
         ORDER BY score DESC, generation, ordinal LIMIT $3"
    );
    sqlx::query(AssertSqlSafe(sql))
        .bind(keys)
        .bind(query)
        .bind(i64::from(limit))
        .fetch(&mut **tx)
        .map(|row| candidate(&row.map_err(database)?))
        .try_collect()
        .await
}

/// The global top k is a subset of the union of each batch's top k, with
/// the same tie-breakers. Never materialize the full membership set.
pub(super) async fn nearest(
    index: &PgVectorIndex,
    source: &GenerationSource,
    query: &[f32],
    limit: u32,
) -> IndexResult<Vec<Candidate>> {
    dimensions(query)?;
    let mut batches = source.open().await?.try_chunks(256);
    let mut tx = postgres_transaction::snapshot(&index.pool).await.map_err(database)?;
    let mut best = Vec::new();
    while let Some(batch) = batches.next().await {
        let keys = batch.map_err(|e| e.1)?;
        best.extend(ranked(&mut tx, &index.table, &keys, query, limit).await?);
        best.sort_unstable_by(Candidate::rank_order);
        best.truncate(limit as usize);
    }
    tx.commit().await.map_err(database)?;
    Ok(best)
}
