// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Schema owned exclusively by the index. No catalog tables or identifiers.

use praxis_ai_store::{StoreError, validate_table_identifier};
use sqlx::AssertSqlSafe;

use crate::{
    postgres::{begin_initialization, run_ddl},
    schemas::{validate_postgres_identifier_case, validate_postgres_identifier_len},
};

/// The only schema version supported by this index.
const SCHEMA_VERSION: i64 = 1;

/// All interpolated names derive from this one validated identifier.
pub(super) fn validate(table: &str) -> Result<(), StoreError> {
    validate_table_identifier(table)?;
    validate_postgres_identifier_case("vector index table", table)?;
    validate_postgres_identifier_len("vector index table", table, 63 - "_schema_version".len())
}

/// Generation keys and chunk text are UTF-8 bytes, including U+0000. One
/// index can serve profiles with different dimensions. A non-null usage
/// marks a sealed generation, including the empty generation (zero bytes).
fn ddl(t: &str) -> [String; 5] {
    [
        "CREATE EXTENSION IF NOT EXISTS vector".to_owned(),
        format!(
            "CREATE TABLE {t} (
            generation BYTEA PRIMARY KEY,
            dimensions INTEGER CHECK (dimensions > 0),
            usage_bytes BIGINT CHECK (usage_bytes >= 0),
            discarded BOOLEAN NOT NULL DEFAULT false,
            CHECK (NOT discarded OR usage_bytes IS NULL)
        )"
        ),
        format!(
            "CREATE TABLE {t}_chunks (
            generation BYTEA NOT NULL CONSTRAINT {t}_generation_fk REFERENCES {t}(generation),
            ordinal BIGINT NOT NULL CHECK (ordinal BETWEEN 0 AND 4294967295),
            start_byte NUMERIC(20,0) NOT NULL CHECK (start_byte >= 0),
            content BYTEA NOT NULL,
            embedding vector NOT NULL,
            PRIMARY KEY (generation, ordinal)
        )"
        ),
        format!("CREATE TABLE {t}_schema_version (version BIGINT CONSTRAINT {t}_version_pk PRIMARY KEY)"),
        format!("INSERT INTO {t}_schema_version (version) VALUES ({SCHEMA_VERSION})"),
    ]
}

/// Require permanent tables so crash recovery cannot truncate sealed data.
/// Check column types (including vector typmod), nullability and defaults,
/// the immediate conflict target and absence of other uniqueness constraints.
const CHECK_TABLE_QUERY: &str = "
    SELECT t.relpersistence = 'p'
        AND ARRAY(SELECT attname || ' ' || format_type(atttypid, atttypmod)
                      || CASE WHEN attnotnull THEN ' NOT NULL' ELSE '' END
                      || CASE WHEN attgenerated <> '' OR attidentity <> '' THEN ' GENERATED'
                              WHEN atthasdef THEN ' DEFAULT ' || pg_get_expr(adbin, adrelid)
                              ELSE '' END
                  FROM pg_attribute
                  LEFT JOIN pg_attrdef ON adrelid = attrelid AND adnum = attnum
                  WHERE attrelid = t.oid AND attnum > 0 AND NOT attisdropped
                  ORDER BY attnum) = $2
        AND ARRAY(SELECT pg_get_indexdef(indexrelid, n, false) FROM pg_index
                  CROSS JOIN LATERAL generate_series(1, indnkeyatts) AS n
                  WHERE indrelid = t.oid AND indisprimary AND indimmediate AND indisvalid
                  ORDER BY n) = $3
        AND NOT EXISTS (SELECT FROM pg_index WHERE indrelid = t.oid AND indisunique AND NOT indisprimary)
    FROM pg_catalog.pg_class t
    WHERE t.oid = $1::regclass";

/// Unlike catalog keys, these keys are `bytea` and `bigint`, not text.
async fn check_table(
    connection: &mut sqlx::PgConnection,
    table: &str,
    columns: &[&str],
    key: &[&str],
) -> Result<(), StoreError> {
    let valid: bool = sqlx::query_scalar(CHECK_TABLE_QUERY)
        .bind(table)
        .bind(columns)
        .bind(key)
        .fetch_one(connection)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    if !valid {
        return Err(StoreError::Database(format!(
            "incompatible vector index table: {table}"
        )));
    }
    Ok(())
}

/// The first write omits `usage_bytes` and `discarded`. A discard before
/// the first write omits `dimensions` and `usage_bytes`.
const GENERATION_COLUMNS: &[&str] = &[
    "generation bytea NOT NULL",
    "dimensions integer",
    "usage_bytes bigint",
    "discarded boolean NOT NULL DEFAULT false",
];

/// Use unconstrained `vector` to support different profiles in one table.
const CHUNK_COLUMNS: &[&str] = &[
    "generation bytea NOT NULL",
    "ordinal bigint NOT NULL",
    "start_byte numeric(20,0) NOT NULL",
    "content bytea NOT NULL",
    "embedding vector NOT NULL",
];

/// Require the pgvector operations used at runtime and normalize identifier
/// quoting for `pg_get_indexdef` and `format_type` before checking the layout.
async fn check_layout(tx: &mut sqlx::PgConnection, table: &str, chunks: &str, version: &str) -> Result<(), StoreError> {
    sqlx::query("SELECT vector_send(l2_normalize('[1]'::vector))")
        .execute(&mut *tx)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    sqlx::query("SET LOCAL quote_all_identifiers = off")
        .execute(&mut *tx)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    check_table(tx, table, GENERATION_COLUMNS, &["generation"]).await?;
    check_table(tx, chunks, CHUNK_COLUMNS, &["generation", "ordinal"]).await?;
    check_table(tx, version, &["version bigint NOT NULL"], &["version"]).await
}

/// Only creation stamps the version. A second row is enough to reject
/// conflicting records without reading the rest of the table.
async fn check_version(tx: &mut sqlx::PgConnection, table: &str) -> Result<(), StoreError> {
    let sql = format!("SELECT version FROM {table} LIMIT 2");
    let versions: Vec<i64> = sqlx::query_scalar(AssertSqlSafe(sql))
        .fetch_all(tx)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let problem = match versions.as_slice() {
        [SCHEMA_VERSION] => return Ok(()),
        [] => "missing version record".to_owned(),
        [stored] => format!("stored version {stored}"),
        _ => "multiple version records".to_owned(),
    };
    Err(StoreError::Database(format!(
        "schema version mismatch in '{table}': {problem}, expected exactly one record for version {SCHEMA_VERSION}"
    )))
}

/// Install or validate the entire index under the schema lock.
pub(super) async fn initialize(pool: &sqlx::PgPool, table: &str) -> Result<(), StoreError> {
    let mut tx = begin_initialization(pool).await?;
    let chunks = format!("{table}_chunks");
    let version = format!("{table}_schema_version");
    // All three tables are installed atomically in the locked schema. A table
    // later in search_path must not mask a partial restore.
    let required = [table, &chunks, &version];
    let missing: Vec<String> = sqlx::query_scalar(
        "SELECT name FROM unnest($1::text[]) AS required(name)
         WHERE NOT EXISTS (SELECT FROM pg_catalog.pg_tables
                           WHERE schemaname = current_schema() AND tablename = required.name)",
    )
    .bind(required.as_slice())
    .fetch_all(&mut *tx)
    .await
    .map_err(|e| StoreError::Database(e.to_string()))?;
    if missing.len() == required.len() {
        run_ddl(&mut tx, &ddl(table)).await?;
    } else if !missing.is_empty() {
        return Err(StoreError::Database(format!(
            "incomplete vector index: missing {}",
            missing.join(", ")
        )));
    }
    check_layout(&mut tx, table, &chunks, &version).await?;
    check_version(&mut tx, &version).await?;
    tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))
}
