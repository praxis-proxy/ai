// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Use a disposable pgvector database in `PGVECTOR_DATABASE_URL` or `DATABASE_URL`.

use futures::{StreamExt as _, TryStreamExt as _, stream};
use praxis_ai_store::vector_stores::{
    CatalogError, Chunk, EmbeddedChunk, GenerationKey, GenerationSource, IndexError, VectorIndex as _,
};
use praxis_core::{id::IdGenerator, time::SystemTimeSource};
use sqlx::AssertSqlSafe;

use super::{PgVectorIndex, database, dimensions, schema};
use crate::{PgTlsConfig, SslMode};

/// Each query gets an independent stream, without a catalog database.
fn source(keys: Vec<GenerationKey>) -> GenerationSource {
    GenerationSource::new(move || {
        let keys = keys.clone();
        async move { Ok(stream::iter(keys.into_iter().map(Ok)).boxed()) }
    })
}

impl PgVectorIndex {
    /// Connect to a separate index instance when configured, including in CI.
    pub(crate) async fn for_test(name: &str) -> Self {
        let tls = PgTlsConfig {
            ssl_mode: Some(SslMode::Disable),
            ..PgTlsConfig::default()
        };
        let url = std::env::var("PGVECTOR_DATABASE_URL")
            .or_else(|_| std::env::var("DATABASE_URL"))
            .unwrap();
        Self::new(&url, name, &tls, None).await.unwrap()
    }
}

async fn index() -> PgVectorIndex {
    let name = format!("vi_{}", IdGenerator::new().generate(&SystemTimeSource));
    PgVectorIndex::for_test(&name).await
}

fn item(ordinal: u32, text: &str, vector: &[f32]) -> EmbeddedChunk {
    EmbeddedChunk {
        chunk: Chunk {
            ordinal,
            start_byte: u64::from(ordinal),
            text: text.into(),
        },
        vector: vector.to_vec(),
    }
}

#[test]
fn reject_bad_identifiers_and_vectors() {
    schema::validate(&"a".repeat(48)).unwrap();
    for name in ["", "A", "two.words", "1", "index;--", &"a".repeat(49)] {
        assert!(schema::validate(name).is_err());
    }
    for vector in [vec![], vec![0.0; 16_001], vec![f32::INFINITY], vec![f32::NAN]] {
        assert!(dimensions(&vector).is_err());
    }
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL with pgvector"]
async fn statement_timeouts_are_transient_but_user_cancellations_are_not() {
    let index = index().await;
    let mut tx = crate::postgres_transaction::write(&index.pool).await.unwrap();
    sqlx::query("SET LOCAL statement_timeout = '10ms'")
        .execute(&mut *tx)
        .await
        .unwrap();
    let timeout = sqlx::query("SELECT pg_sleep(1)").execute(&mut *tx).await.unwrap_err();
    tx.rollback().await.unwrap();

    let canceled = sqlx::query("SELECT pg_cancel_backend(pg_backend_pid()), pg_sleep(1)")
        .execute(&index.pool)
        .await
        .unwrap_err();
    for error in [&timeout, &canceled] {
        assert_eq!(error.as_database_error().unwrap().code().as_deref(), Some("57014"));
    }
    assert!(matches!(database(timeout), IndexError::Transient(_)));
    assert!(matches!(database(canceled), IndexError::Backend(_)));
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL with pgvector"]
async fn initialization_rejects_incompatible_generation_columns() {
    for change in [
        "ALTER COLUMN usage_bytes SET DEFAULT 0",
        "ALTER COLUMN dimensions SET DEFAULT 1",
        "ALTER COLUMN discarded SET DEFAULT true",
        "ALTER COLUMN discarded DROP DEFAULT",
        "ALTER COLUMN usage_bytes SET NOT NULL",
        "ALTER COLUMN dimensions SET NOT NULL",
        "ALTER COLUMN discarded DROP NOT NULL",
        // A generated expression can look like the correct default but cannot be overwritten by discard.
        "DROP COLUMN discarded, ADD COLUMN discarded BOOLEAN NOT NULL GENERATED ALWAYS AS (false) STORED",
    ] {
        let index = index().await;
        let sql = format!("ALTER TABLE {} {change}", index.table);
        sqlx::query(AssertSqlSafe(sql)).execute(&index.pool).await.unwrap();
        let result = schema::initialize(&index.pool, &index.table).await;
        assert!(
            matches!(&result, Err(e) if e.to_string().contains("incompatible vector index table")),
            "{change}: {result:?}"
        );
    }
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL with pgvector"]
async fn initialization_rejects_unlogged_index_tables() {
    for suffix in ["_chunks", "", "_schema_version"] {
        let index = index().await;
        let table = format!("{}{suffix}", index.table);
        if suffix.is_empty() {
            // A logged chunk table cannot reference an unlogged generation table.
            let sql = format!("ALTER TABLE {table}_chunks SET UNLOGGED");
            sqlx::query(AssertSqlSafe(sql)).execute(&index.pool).await.unwrap();
        }
        let sql = format!("ALTER TABLE {table} SET UNLOGGED");
        sqlx::query(AssertSqlSafe(sql)).execute(&index.pool).await.unwrap();
        let result = schema::initialize(&index.pool, &index.table).await;
        assert!(
            matches!(&result, Err(e) if e.to_string().ends_with(&format!("incompatible vector index table: {table}"))),
            "unlogged {table}: {result:?}"
        );
    }
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL with pgvector"]
async fn initialization_rejects_missing_index_tables() {
    let index = index().await;
    let key = GenerationKey::new("sealed");
    let original = item(0, "text", &[1.0, 0.0]);
    index.put_chunks(&key, vec![original.clone()]).await.unwrap();
    assert_eq!(index.seal(&key).await.unwrap().bytes, 12);

    let backup = format!("{}_backup", index.table);
    for suffix in ["_chunks", "", "_schema_version"] {
        let table = format!("{}{suffix}", index.table);
        let sql = format!("ALTER TABLE {table} RENAME TO {backup}");
        sqlx::query(AssertSqlSafe(sql)).execute(&index.pool).await.unwrap();
        let result = schema::initialize(&index.pool, &index.table).await;
        assert!(
            matches!(&result, Err(e) if e.to_string().contains(&format!("incomplete vector index: missing {table}"))),
            "missing {table}: {result:?}"
        );
        // Restoring the table must not collide with a newly created replacement.
        let sql = format!("ALTER TABLE {backup} RENAME TO {table}");
        sqlx::query(AssertSqlSafe(sql)).execute(&index.pool).await.unwrap();
    }
    schema::initialize(&index.pool, &index.table).await.unwrap();
    assert_eq!(
        index.open_chunks(&key).await.unwrap().try_next().await.unwrap(),
        Some(original.chunk)
    );
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL with pgvector"]
async fn initialization_rejects_inconsistent_schema_versions() {
    let index = index().await;
    let table = format!("{}_schema_version", index.table);
    for (change, expected) in [
        (format!("INSERT INTO {table} (version) VALUES (2)"), vec![1, 2]),
        (format!("DELETE FROM {table} WHERE version = 1"), vec![2]),
        (format!("DELETE FROM {table}"), vec![]),
    ] {
        sqlx::query(AssertSqlSafe(change)).execute(&index.pool).await.unwrap();
        let result = schema::initialize(&index.pool, &index.table).await;
        assert!(
            matches!(&result, Err(e) if e.to_string().contains("schema version mismatch")),
            "versions {expected:?}: {result:?}"
        );
        // Reopening must not repair or stamp an existing version table.
        let sql = format!("SELECT version FROM {table} ORDER BY version");
        let stored: Vec<i64> = sqlx::query_scalar(AssertSqlSafe(sql))
            .fetch_all(&index.pool)
            .await
            .unwrap();
        assert_eq!(stored, expected);
    }
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL with pgvector"]
async fn exact_replays_and_atomic_conflicts_survive_restart() {
    let index = index().await;
    let key = GenerationKey::new("generation\0A");
    let original = item(0, "é\0", &[1.0, -0.0]);
    let mut second = item(1, "🔥", &[1.0, 2.0]);
    second.chunk.start_byte = u64::MAX;
    assert!(matches!(
        index.open_chunks(&key).await,
        Err(IndexError::GenerationMissing)
    ));
    index
        .put_chunks(&key, vec![original.clone(), original.clone()])
        .await
        .unwrap();
    assert!(matches!(
        index.open_chunks(&key).await,
        Err(IndexError::GenerationMissing)
    ));
    let mut offset = original.clone();
    offset.chunk.start_byte += 1;
    for conflict in [
        offset,
        item(0, "é", &[1.0, -0.0]),
        item(0, "é\0", &[2.0, -0.0]),
        item(0, "é\0", &[1.0, 0.0]),
        item(0, "é\0", &[1.0]),
    ] {
        assert!(matches!(
            index.put_chunks(&key, vec![second.clone(), conflict]).await,
            Err(IndexError::Conflict)
        ));
    }
    // No part of a conflicting batch stuck, including the insert at ordinal 1.
    second.chunk.text.push('!');
    index
        .put_chunks(&key, vec![second.clone(), original.clone()])
        .await
        .unwrap();
    index.put_chunks(&key, vec![original.clone()]).await.unwrap();
    let usage = index.seal(&key).await.unwrap();
    assert_eq!(usage.bytes, 3 + 5 + 2 * 2 * 4);
    index.close().await;
    let reopened = PgVectorIndex::for_test(&index.table).await;
    assert_eq!(reopened.seal(&key).await.unwrap(), usage);
    assert!(matches!(
        reopened.put_chunks(&key, vec![original.clone()]).await,
        Err(IndexError::Conflict)
    ));
    let chunks = reopened
        .open_chunks(&key)
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(chunks, vec![original.chunk, second.chunk]);
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL with pgvector"]
async fn seal_empty_and_discard_before_writes() {
    let index = index().await;
    let empty = GenerationKey::new("empty");
    assert_eq!(index.seal(&empty).await.unwrap().bytes, 0);
    assert_eq!(index.open_chunks(&empty).await.unwrap().try_next().await.unwrap(), None);
    assert!(matches!(
        index.put_chunks(&empty, vec![]).await,
        Err(IndexError::Conflict)
    ));
    let late = GenerationKey::new("late");
    index.discard(&late).await.unwrap();
    index.discard(&late).await.unwrap();
    index.close().await;
    let reopened = PgVectorIndex::for_test(&index.table).await;
    assert!(matches!(reopened.seal(&late).await, Err(IndexError::Conflict)));
    assert!(matches!(
        reopened.put_chunks(&late, vec![item(0, "x", &[1.0])]).await,
        Err(IndexError::Conflict)
    ));
    assert!(matches!(
        reopened.open_chunks(&late).await,
        Err(IndexError::GenerationMissing)
    ));
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL with pgvector"]
async fn racing_writers_and_discard_are_serialized() {
    let index = index().await;
    let key = GenerationKey::new("race");
    let left = item(0, "left", &[1.0]);
    let right = item(0, "right", &[2.0]);
    let results = tokio::join!(
        index.put_chunks(&key, vec![left.clone()]),
        index.put_chunks(&key, vec![right.clone()]),
    );
    let winner = if results.0.is_ok() {
        assert!(matches!(results.1, Err(IndexError::Conflict)));
        left
    } else {
        assert!(matches!(results.0, Err(IndexError::Conflict)));
        results.1.unwrap();
        right
    };
    index.put_chunks(&key, vec![winner]).await.unwrap();
    let (seal, discard) = tokio::join!(index.seal(&key), index.discard(&key));
    assert!(matches!(seal, Ok(_) | Err(IndexError::Conflict)));
    discard.unwrap();
    assert!(matches!(index.seal(&key).await, Err(IndexError::Conflict)));
    assert!(matches!(
        index.open_chunks(&key).await,
        Err(IndexError::GenerationMissing)
    ));
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL with pgvector"]
async fn failed_writes_and_incomplete_seals_leave_the_generation_writable() {
    let index = index().await;
    let key = GenerationKey::new("gap");
    let first = item(0, "first", &[1.0]);
    let second = item(1, "second", &[2.0]);
    let conflict = item(1, "different", &[2.0]);
    assert!(matches!(
        index
            .put_chunks(&key, vec![first.clone(), second.clone(), conflict])
            .await,
        Err(IndexError::Conflict)
    ));
    index.put_chunks(&key, vec![second]).await.unwrap();
    assert!(matches!(index.seal(&key).await, Err(IndexError::Conflict)));
    index.put_chunks(&key, vec![first]).await.unwrap();
    assert_eq!(index.seal(&key).await.unwrap().bytes, 19);
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL with pgvector"]
async fn reader_snapshot_survives_discard_across_pages() {
    let key = GenerationKey::new("multi-page");
    let index = index().await;
    let rows = (0..300).rev().map(|i| item(i, "x", &[1.0])).collect();
    index.put_chunks(&key, rows).await.unwrap();
    assert_eq!(index.seal(&key).await.unwrap().bytes, 1500);
    let mut open = index.open_chunks(&key).await.unwrap();
    index.discard(&key).await.unwrap();
    for ordinal in 0..300 {
        assert_eq!(open.try_next().await.unwrap(), Some(item(ordinal, "x", &[1.0]).chunk));
    }
    assert_eq!(open.try_next().await.unwrap(), None);
    assert!(matches!(
        index.open_chunks(&key).await,
        Err(IndexError::GenerationMissing)
    ));
    assert!(matches!(index.seal(&key).await, Err(IndexError::Conflict)));
    let sql = format!("SELECT count(*) FROM {}_chunks", index.table);
    let count: i64 = sqlx::query_scalar(AssertSqlSafe(sql))
        .fetch_one(&index.pool)
        .await
        .unwrap();
    assert_eq!(count, 0);
    assert!(
        index
            .nearest(&source(vec![key]), &vec![1.0], 1)
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL with pgvector"]
async fn only_sealed_eligible_chunks_compete_for_the_limit() {
    let index = index().await;
    let discarded = GenerationKey::new("discarded");
    index.discard(&discarded).await.unwrap();
    let mut keys = vec![discarded, GenerationKey::new("z")];
    // Put "a" in the next batch without adding any competing chunks.
    for i in 0..256 {
        let empty = GenerationKey::new(i.to_string());
        assert_eq!(index.seal(&empty).await.unwrap().bytes, 0);
        keys.push(empty);
    }
    keys.push(GenerationKey::new("a"));
    let eligible = source(keys.clone());
    let query = vec![2.0, 0.0];
    for name in ["hidden", "pending", "z", "a", "other-dimensions"] {
        let key = GenerationKey::new(name);
        let vectors = match name {
            "z" => vec![item(0, "z", &[0.0, 1.0])],
            "a" => vec![
                item(1, "later", &[1.0, 1.0]),
                item(0, "first", &[0.0, 2.0]),
                item(2, "zero", &[0.0, 0.0]),
            ],
            "other-dimensions" => vec![item(0, name, &[1.0])],
            _ => vec![item(0, name, &query)],
        };
        index.put_chunks(&key, vectors).await.unwrap();
        if name != "pending" {
            index.seal(&key).await.unwrap();
        }
    }
    let top = index.nearest(&eligible, &query, 2).await.unwrap();
    assert_eq!(top.len(), 2);
    assert_eq!(top[0].generation.as_str(), "a");
    assert_eq!(top[0].chunk, item(1, "later", &[]).chunk);
    assert!(top[0].score.get() > 0.85 && top[0].score.get() < 0.86);
    assert_eq!(top[1].chunk.text, "first");
    assert_eq!(top[1].score.get(), 0.5);
    let all = index.nearest(&eligible, &query, 9).await.unwrap();
    assert_eq!(all.len(), 4);
    assert_eq!(all[2].generation.as_str(), "z");
    assert_eq!(all[3].score.get(), 0.0);
    assert!(index.nearest(&eligible, &query, 0).await.unwrap().is_empty());
    assert!(index.nearest(&eligible, &vec![1.0], 1).await.is_err());
    let other = source(vec![GenerationKey::new("hidden")]);
    let hit = index.nearest(&other, &query, 1).await.unwrap();
    assert_eq!(hit[0].generation.as_str(), "hidden");

    // Late failures must discard earlier hits and propagate even at limit zero.
    for name in ["absent", "pending"] {
        let mut incomplete = keys.clone();
        incomplete.push(GenerationKey::new(name));
        let incomplete = source(incomplete);
        for limit in [0, 1] {
            assert!(
                matches!(
                    index.nearest(&incomplete, &query, limit).await,
                    Err(IndexError::GenerationMissing)
                ),
                "{name}, limit={limit}"
            );
        }
    }
    let missing = GenerationSource::new(|| async { Err(CatalogError::StoreMissing) });
    let interrupted = GenerationSource::new(move || {
        let rows = keys
            .clone()
            .into_iter()
            .map(Ok)
            .chain([Err(CatalogError::StoreExpired)]);
        async move { Ok(stream::iter(rows).boxed()) }
    });
    for limit in [0, 1] {
        assert!(matches!(
            index.nearest(&missing, &query, limit).await,
            Err(IndexError::Eligibility(CatalogError::StoreMissing))
        ));
        assert!(matches!(
            index.nearest(&interrupted, &query, limit).await,
            Err(IndexError::Eligibility(CatalogError::StoreExpired))
        ));
    }
}
