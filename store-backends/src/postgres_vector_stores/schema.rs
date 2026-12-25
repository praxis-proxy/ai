// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Tables and indexes owned exclusively by the vector store catalog.

use praxis_ai_store::{StoreError, validate_table_identifier};

use super::NOW;
use crate::{
    postgres::{begin_initialization, check_schema_version, run_ddl, validate_column_type, validate_expected_tables},
    schemas::{ExpectedTable, validate_postgres_identifier_case, validate_postgres_identifier_len},
};

/// Validate before interpolating the base name or any derived names. Leave
/// space for the longest suffix, including constraint-backed indexes.
pub(super) fn validate(stores: &str) -> Result<(), StoreError> {
    validate_table_identifier(stores)?;
    validate_postgres_identifier_case("vector stores table", stores)?;
    validate_postgres_identifier_len("vector stores table", stores, 63 - "_attachments_pkey".len())
}

/// Use the fully parenthesized form returned by `pg_get_expr` for both DDL and validation.
const EXPIRY_EXPRESSION: &str = "(COALESCE(last_active_at, created_at) + (days * 86400))";

/// Pinned profile and settings. Deriving the deadline here keeps updates and
/// activity on the same anchor, even across catalog restarts.
fn stores(s: &str) -> String {
    format!(
        "CREATE TABLE IF NOT EXISTS {s} (
        tenant_id TEXT NOT NULL, id TEXT NOT NULL,
        owner_issuer TEXT NOT NULL, owner_subject TEXT NOT NULL,
        name TEXT NOT NULL, description TEXT, metadata JSON, profile JSON NOT NULL,
        created_at BIGINT NOT NULL DEFAULT {NOW}, last_active_at BIGINT,
        days INTEGER CHECK (days BETWEEN 1 AND 365),
        expires_at BIGINT GENERATED ALWAYS AS {EXPIRY_EXPRESSION} STORED,
        hidden BOOLEAN NOT NULL DEFAULT false, expired BOOLEAN NOT NULL DEFAULT false,
        revision BIGINT NOT NULL DEFAULT 0,
        PRIMARY KEY (tenant_id, id)
    )"
    )
}

/// One row per current membership. For an in-progress job, `run_at` is the
/// first claim time, retry time or current lease deadline. `generation` is
/// non-null only for an active lease or a published generation.
fn attachments(s: &str) -> String {
    format!(
        "CREATE TABLE IF NOT EXISTS {s}_attachments (
        tenant_id TEXT NOT NULL, store_id TEXT NOT NULL, file_id TEXT NOT NULL,
        instance TEXT NOT NULL DEFAULT gen_random_uuid()::text,
        owner_issuer TEXT NOT NULL, owner_subject TEXT NOT NULL,
        filename TEXT NOT NULL, attributes JSONB, max_tokens INTEGER NOT NULL, overlap_tokens INTEGER NOT NULL,
        created_at BIGINT NOT NULL DEFAULT {NOW}, ingestion_deadline BIGINT NOT NULL,
        status TEXT NOT NULL DEFAULT 'in_progress' CHECK (status IN ('in_progress','completed','failed','cancelled')),
        run_at TIMESTAMPTZ DEFAULT statement_timestamp(), generation TEXT,
        usage_bytes NUMERIC(20,0) NOT NULL DEFAULT 0 CHECK (usage_bytes >= 0), manifest JSON,
        failure_code TEXT, failure_message TEXT, detach_at BIGINT,
        PRIMARY KEY (tenant_id, store_id, file_id),
        FOREIGN KEY (tenant_id, store_id) REFERENCES {s} (tenant_id, id),
        CHECK ((status = 'in_progress') = (run_at IS NOT NULL)),
        CHECK ((status = 'failed') = (detach_at IS NOT NULL)),
        CHECK ((status = 'completed') = (manifest IS NOT NULL))
    )"
    )
}

/// The generation is globally unique, and never rebound to a replacement
/// membership. Cleanup leaves accepted outcomes intact for replay.
fn attempts(s: &str) -> String {
    format!(
        "CREATE TABLE IF NOT EXISTS {s}_attempts (
        generation TEXT PRIMARY KEY DEFAULT gen_random_uuid()::text,
        tenant_id TEXT NOT NULL, store_id TEXT NOT NULL, file_id TEXT NOT NULL, instance TEXT NOT NULL,
        lease TEXT NOT NULL DEFAULT gen_random_uuid()::text, outcome TEXT,
        cleanup_at TIMESTAMPTZ, cleanup_token TEXT
    )"
    )
}

/// Index only active queue entries for global worker scans.
fn ddl(s: &str) -> Vec<String> {
    vec![
        stores(s),
        attachments(s),
        attempts(s),
        format!("CREATE TABLE IF NOT EXISTS {s}_schema_version (version BIGINT CONSTRAINT {s}_version_pk PRIMARY KEY)"),
        format!("CREATE INDEX IF NOT EXISTS {s}_list ON {s} (tenant_id, created_at, id) WHERE NOT hidden"),
        format!(
            "CREATE INDEX IF NOT EXISTS {s}_expiry ON {s} (expires_at) WHERE NOT hidden AND NOT expired AND expires_at IS NOT NULL"
        ),
        format!("CREATE INDEX IF NOT EXISTS {s}_members ON {s}_attachments (tenant_id, store_id, created_at, file_id)"),
        format!("CREATE INDEX IF NOT EXISTS {s}_published ON {s}_attachments (generation) WHERE status='completed'"),
        format!("CREATE INDEX IF NOT EXISTS {s}_jobs ON {s}_attachments (run_at) WHERE status='in_progress'"),
        format!(
            "CREATE INDEX IF NOT EXISTS {s}_sweep ON {s}_attachments ((coalesce(detach_at, ingestion_deadline))) WHERE status IN ('in_progress','failed')"
        ),
        format!("CREATE INDEX IF NOT EXISTS {s}_cleanup ON {s}_attempts (cleanup_at) WHERE cleanup_at IS NOT NULL"),
    ]
}

/// Store settings and audit fields.
const STORES: ExpectedTable = ExpectedTable {
    columns: &[
        "tenant_id",
        "id",
        "owner_issuer",
        "owner_subject",
        "name",
        "description",
        "metadata",
        "profile",
        "created_at",
        "last_active_at",
        "days",
        "expires_at",
        "hidden",
        "expired",
        "revision",
    ],
    primary_key: &["tenant_id", "id"],
    unique_indexes: &[],
};

/// Membership, publication and job fields.
const ATTACHMENTS: ExpectedTable = ExpectedTable {
    columns: &[
        "tenant_id",
        "store_id",
        "file_id",
        "instance",
        "owner_issuer",
        "owner_subject",
        "filename",
        "attributes",
        "max_tokens",
        "overlap_tokens",
        "created_at",
        "ingestion_deadline",
        "status",
        "run_at",
        "generation",
        "usage_bytes",
        "manifest",
        "failure_code",
        "failure_message",
        "detach_at",
    ],
    primary_key: &["tenant_id", "store_id", "file_id"],
    unique_indexes: &[],
};

/// Lease and replay fields.
const ATTEMPTS: ExpectedTable = ExpectedTable {
    columns: &[
        "generation",
        "tenant_id",
        "store_id",
        "file_id",
        "instance",
        "lease",
        "outcome",
        "cleanup_at",
        "cleanup_token",
    ],
    primary_key: &["generation"],
    unique_indexes: &[],
};

/// Required columns and key shapes, including for pre-existing tables.
fn expected(s: &str) -> [(String, ExpectedTable); 3] {
    [
        (s.to_owned(), STORES),
        (format!("{s}_attachments"), ATTACHMENTS),
        (format!("{s}_attempts"), ATTEMPTS),
    ]
}

/// A plain column or a different activity anchor can silently break expiration.
async fn validate_expiry(connection: &mut sqlx::PgConnection, s: &str) -> Result<(), StoreError> {
    let valid: bool = sqlx::query_scalar(
        "SELECT EXISTS (
            SELECT 1 FROM pg_catalog.pg_attribute a
            JOIN pg_catalog.pg_class t ON t.oid = a.attrelid
            JOIN pg_catalog.pg_namespace n ON n.oid = t.relnamespace
            JOIN pg_catalog.pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
            WHERE n.nspname = current_schema() AND t.relname = $1
              AND a.attname = 'expires_at' AND NOT a.attisdropped
              AND a.atttypid = 'pg_catalog.int8'::regtype AND a.attgenerated = 's'
              AND pg_catalog.pg_get_expr(d.adbin, d.adrelid) = $2
        )",
    )
    .bind(s)
    .bind(EXPIRY_EXPRESSION)
    .fetch_one(connection)
    .await
    .map_err(|e| StoreError::Database(e.to_string()))?;
    if !valid {
        return Err(StoreError::Database(format!(
            "schema validation failed: {s}.expires_at must be BIGINT GENERATED ALWAYS AS {EXPIRY_EXPRESSION} STORED; \
             explicit schema repair required"
        )));
    }
    Ok(())
}

/// Install atomically under the shared schema advisory lock.
pub(super) async fn initialize(pool: &sqlx::PgPool, s: &str) -> Result<(), StoreError> {
    let mut tx = begin_initialization(pool).await?;
    run_ddl(&mut tx, &ddl(s)).await?;
    validate_expected_tables(&mut tx, &expected(s)).await?;
    // Keep pg_get_expr's identifier quoting consistent with EXPIRY_EXPRESSION.
    sqlx::query("SET LOCAL quote_all_identifiers = off")
        .execute(&mut *tx)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    validate_expiry(&mut tx, s).await?;
    validate_column_type(&mut tx, &format!("{s}_attachments"), "attributes", "JSONB").await?;
    check_schema_version(&mut tx, &format!("{s}_schema_version"), 1).await?;
    tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))
}
