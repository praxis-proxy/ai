// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! DDL, identifier validation and initialization for the file catalog schema.
//!
//! One configured table holds every file row. The schema version table and the
//! index names derive from it, the same way the response
//! store derives its auxiliary names.

use praxis_ai_store::{SchemaObject, StoreError, validate_table_identifier};

use crate::{
    postgres::{begin_initialization, check_schema_version, run_ddl, validate_expected_tables},
    schemas::{ExpectedTable, validate_postgres_identifier_case, validate_postgres_identifier_len},
};

/// Default name of the files table until configuration is wired in.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "no caller until provisioning is wired in (#504)")
)]
pub(crate) const DEFAULT_FILES_TABLE: &str = "openai_files";

/// Current files schema version. Bump this when the DDL changes.
pub(super) const FILES_SCHEMA_VERSION: i64 = 1;

/// Suffix appended to the files table name for the schema version table.
const VERSION_SUFFIX: &str = "_schema_version";

/// Suffix appended to the files table name for the store binding table.
///
/// Shorter than [`VERSION_SUFFIX`], so [`MAX_FILES_TABLE_LEN`] is unchanged.
const BINDING_SUFFIX: &str = "_store_binding";

/// Suffix of the listing index, which also serves the tenant quota sum.
const LIST_INDEX_SUFFIX: &str = "_list_idx";

/// Suffix of the partial index behind the expiry sweep.
const EXPIRY_INDEX_SUFFIX: &str = "_expiry_idx";

/// Suffix of the partial index behind the abandoned-upload sweep.
const PENDING_INDEX_SUFFIX: &str = "_pending_idx";

/// Suffix of the partial index behind the cleanup lease claim.
const LEASE_INDEX_SUFFIX: &str = "_lease_idx";

/// Suffix of the files table primary-key constraint (and its index).
const PRIMARY_KEY_SUFFIX: &str = "_pkey";

/// Suffix of the unique constraint on `storage_key`.
const STORAGE_KEY_UNIQUE_SUFFIX: &str = "_storage_uq";

/// Suffix of the schema version table primary-key constraint.
const VERSION_KEY_SUFFIX: &str = "_ver_pkey";

/// Suffix of the store binding table primary-key constraint.
const BINDING_KEY_SUFFIX: &str = "_bind_pkey";

/// `PostgreSQL` truncates identifiers longer than this many bytes.
pub(super) const POSTGRES_MAX_IDENTIFIER_LEN: usize = 63;

/// Longest files table name: the longest derived suffix must still fit.
pub(super) const MAX_FILES_TABLE_LEN: usize = POSTGRES_MAX_IDENTIFIER_LEN - VERSION_SUFFIX.len();

/// Columns the files table must contain.
const FILES_COLUMNS: &[&str] = &[
    "id",
    "tenant_id",
    "owner_issuer",
    "owner_subject",
    "storage_key",
    "filename",
    "purpose",
    "state",
    "bytes",
    "created_at",
    "expires_at",
    "lease_until",
    "claim_token",
];

/// The files table contract: primary key `id` and a unique `storage_key`.
const FILES_TABLE: ExpectedTable = ExpectedTable {
    columns: FILES_COLUMNS,
    primary_key: &["id"],
    unique_indexes: &[&["storage_key"]],
};

/// The store binding table contract: a singleton primary key.
const BINDING_TABLE: ExpectedTable = ExpectedTable {
    columns: &["singleton", "store_id", "bound_at"],
    primary_key: &["singleton"],
    unique_indexes: &[],
};

/// Derive the schema version table name from the files table name.
pub(crate) fn version_table(files: &str) -> String {
    format!("{files}{VERSION_SUFFIX}")
}

/// Derive the store binding table name from the files table name.
///
/// The table holds at most one row recording the byte store this catalog's
/// `storage_key`s live in (one bucket per catalog). It is created now so that
/// enforcing the binding later needs no schema version bump; nothing reads or
/// writes it yet (#504).
pub(crate) fn binding_table(files: &str) -> String {
    format!("{files}{BINDING_SUFFIX}")
}

/// Derive the listing index name from the files table name.
pub(super) fn list_index(files: &str) -> String {
    format!("{files}{LIST_INDEX_SUFFIX}")
}

/// Derive the expiry sweep index name from the files table name.
pub(super) fn expiry_index(files: &str) -> String {
    format!("{files}{EXPIRY_INDEX_SUFFIX}")
}

/// Derive the abandoned-upload sweep index name from the files table name.
pub(super) fn pending_index(files: &str) -> String {
    format!("{files}{PENDING_INDEX_SUFFIX}")
}

/// Derive the cleanup lease index name from the files table name.
pub(super) fn lease_index(files: &str) -> String {
    format!("{files}{LEASE_INDEX_SUFFIX}")
}

/// Derive the files table primary-key constraint name.
///
/// Constraints are named explicitly, so the names are deterministic and the
/// collision inventory does not depend on `PostgreSQL`'s name generation. Every
/// constraint suffix is no longer than [`VERSION_SUFFIX`], so
/// [`MAX_FILES_TABLE_LEN`] still bounds them.
pub(super) fn primary_key(files: &str) -> String {
    format!("{files}{PRIMARY_KEY_SUFFIX}")
}

/// Derive the `storage_key` unique constraint name.
pub(super) fn storage_key_unique(files: &str) -> String {
    format!("{files}{STORAGE_KEY_UNIQUE_SUFFIX}")
}

/// Derive the schema version table primary-key constraint name.
pub(super) fn version_key(files: &str) -> String {
    format!("{files}{VERSION_KEY_SUFFIX}")
}

/// Derive the store binding table primary-key constraint name.
pub(super) fn binding_key(files: &str) -> String {
    format!("{files}{BINDING_KEY_SUFFIX}")
}

/// Every table and index the files schema creates for one files table name,
/// including the indexes behind its named key constraints.
///
/// Must stay in lockstep with `generate_files_ddl`; the server's offline
/// collision check compares these names. Indexes share the relation
/// namespace with tables, so `f1` and `f1_pkey` collide.
pub(crate) fn schema_objects(files: &str) -> Vec<SchemaObject> {
    vec![
        SchemaObject::new("files primary-key index", primary_key(files)),
        SchemaObject::new("files storage-key unique index", storage_key_unique(files)),
        SchemaObject::new("files schema-version primary-key index", version_key(files)),
        SchemaObject::new("files store-binding primary-key index", binding_key(files)),
        SchemaObject::new("files_table", files),
        SchemaObject::new("files schema-version table", version_table(files)),
        SchemaObject::new("files store-binding table", binding_table(files)),
        SchemaObject::new("files list index", list_index(files)),
        SchemaObject::new("files expiry index", expiry_index(files)),
        SchemaObject::new("files pending index", pending_index(files)),
        SchemaObject::new("files lease index", lease_index(files)),
    ]
}

/// Validate the files table name against shared and `PostgreSQL` rules.
///
/// The name is interpolated unquoted into DDL, so it must be a plain
/// lowercase identifier short enough for every derived name to fit.
pub(crate) fn validate_files_table(files: &str) -> Result<(), StoreError> {
    validate_table_identifier(files)?;
    validate_postgres_identifier_case("files table name", files)?;
    validate_postgres_identifier_len("files table name", files, MAX_FILES_TABLE_LEN)
}

/// DDL for the files table itself.
fn files_table_ddl(files: &str) -> String {
    let pkey = primary_key(files);
    let unique = storage_key_unique(files);
    format!(
        "CREATE TABLE IF NOT EXISTS {files} (\n\
         \x20 id            TEXT   CONSTRAINT {pkey} PRIMARY KEY,\n\
         \x20 tenant_id     TEXT   NOT NULL,\n\
         \x20 owner_issuer  TEXT   NOT NULL,\n\
         \x20 owner_subject TEXT   NOT NULL,\n\
         \x20 storage_key   TEXT   NOT NULL CONSTRAINT {unique} UNIQUE,\n\
         \x20 filename      TEXT   NOT NULL,\n\
         \x20 purpose       TEXT,\n\
         \x20 state         TEXT   NOT NULL\n\
         \x20               CHECK (state IN ('pending','ready','failed','deletion_pending')),\n\
         \x20 bytes         BIGINT NOT NULL CHECK (bytes >= 0),\n\
         \x20 created_at    BIGINT NOT NULL DEFAULT extract(epoch FROM now())::bigint,\n\
         \x20 expires_at    BIGINT,\n\
         \x20 lease_until  BIGINT NOT NULL DEFAULT extract(epoch FROM now())::bigint,\n\
         \x20 claim_token   TEXT\n\
         )"
    )
}

/// DDL for the listing index, which also serves the tenant quota sum.
///
/// `tenant_id` is the prefix, so the sum scans only the tenant's rows; ordered
/// paging reads `ready` rows in (`created_at`, `id`) order.
fn list_index_ddl(files: &str) -> String {
    let index = list_index(files);
    format!("CREATE INDEX IF NOT EXISTS {index} ON {files} (tenant_id, state, created_at, id)")
}

/// DDL for the expiry sweep index. Partial, so it holds only rows still waiting for cleanup.
fn expiry_index_ddl(files: &str) -> String {
    let index = expiry_index(files);
    format!(
        "CREATE INDEX IF NOT EXISTS {index} ON {files} (expires_at) \
         WHERE state = 'ready' AND expires_at IS NOT NULL"
    )
}

/// DDL for the abandoned-upload sweep index. Partial, like the other cleanup indexes.
fn pending_index_ddl(files: &str) -> String {
    let index = pending_index(files);
    format!("CREATE INDEX IF NOT EXISTS {index} ON {files} (created_at) WHERE state = 'pending'")
}

/// DDL for the cleanup lease index. Partial, like the other cleanup indexes.
fn lease_index_ddl(files: &str) -> String {
    let index = lease_index(files);
    format!(
        "CREATE INDEX IF NOT EXISTS {index} ON {files} (lease_until) \
         WHERE state IN ('failed', 'deletion_pending')"
    )
}

/// DDL for the schema version table: one `version` row, checked at startup.
fn version_table_ddl(files: &str) -> String {
    let versions = version_table(files);
    let key = version_key(files);
    format!("CREATE TABLE IF NOT EXISTS {versions} (version BIGINT CONSTRAINT {key} PRIMARY KEY)")
}

/// DDL for the store binding table: at most one row, enforced by the `singleton` key.
///
/// The key is `TEXT` because the shared schema validator accepts only text keys.
fn binding_table_ddl(files: &str) -> String {
    let binding = binding_table(files);
    let key = binding_key(files);
    format!(
        "CREATE TABLE IF NOT EXISTS {binding} (\n\
         \x20 singleton TEXT        CONSTRAINT {key} PRIMARY KEY DEFAULT 'binding' CHECK (singleton = 'binding'),\n\
         \x20 store_id  TEXT        NOT NULL,\n\
         \x20 bound_at  TIMESTAMPTZ NOT NULL DEFAULT now()\n\
         )"
    )
}

/// Generate the idempotent DDL statements for the files schema.
pub(super) fn generate_files_ddl(files: &str) -> Result<Vec<String>, StoreError> {
    validate_files_table(files)?;
    Ok(vec![
        files_table_ddl(files),
        list_index_ddl(files),
        expiry_index_ddl(files),
        pending_index_ddl(files),
        lease_index_ddl(files),
        version_table_ddl(files),
        binding_table_ddl(files),
    ])
}

/// The configured byte store differs from the one this catalog is bound to.
///
/// Carries only store identities (bucket and prefix), never a connection URL.
#[derive(Debug)]
pub struct StoreBindingMismatch {
    /// Identity recorded in the binding row.
    pub bound: String,
    /// Identity from the current configuration.
    pub configured: String,
}

impl std::fmt::Display for StoreBindingMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "file catalog is bound to store '{}' but the configuration names store '{}'; one catalog serves one \
             bucket and prefix, so use a new files_table or follow the store rotation runbook",
            self.bound, self.configured
        )
    }
}

impl std::error::Error for StoreBindingMismatch {}

/// Failure of [`initialize_files_schema`].
#[derive(Debug)]
pub(crate) enum InitializationError {
    /// DDL, validation, version or database failure.
    Store(StoreError),
    /// The catalog is bound to a different byte store.
    Binding(StoreBindingMismatch),
}

impl std::fmt::Display for InitializationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Store(e) => e.fmt(f),
            Self::Binding(e) => e.fmt(f),
        }
    }
}

impl From<StoreError> for InitializationError {
    fn from(e: StoreError) -> Self {
        Self::Store(e)
    }
}

/// Bind the catalog to `store_id`, or verify an existing binding.
///
/// The first build inserts the singleton row; later builds read it back.
/// Runs inside the initialization transaction, so the schema lock serializes
/// concurrent first builds and exactly one identity wins.
async fn bind_store(
    connection: &mut sqlx::PgConnection,
    files: &str,
    store_id: &str,
) -> Result<(), InitializationError> {
    let binding = binding_table(files);
    let database = |e: sqlx::Error| InitializationError::Store(StoreError::Database(e.to_string()));
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {binding} (store_id) VALUES ($1) ON CONFLICT (singleton) DO NOTHING"
    )))
    .bind(store_id)
    .execute(&mut *connection)
    .await
    .map_err(database)?;
    let bound: String = sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT store_id FROM {binding}")))
        .fetch_one(&mut *connection)
        .await
        .map_err(database)?;
    if bound == store_id {
        Ok(())
    } else {
        Err(InitializationError::Binding(StoreBindingMismatch {
            bound,
            configured: store_id.to_owned(),
        }))
    }
}

/// Create and validate the files schema under the shared schema lock.
///
/// Runs in one transaction: take the lock, run the DDL, validate the table
/// against its contract (an existing incompatible table would otherwise be kept
/// silently by `IF NOT EXISTS`), stamp or check the schema version, then bind
/// the catalog to `store_id` or verify the existing binding.
///
/// # Errors
///
/// Returns [`InitializationError::Store`] for an invalid table name, a DDL or
/// database failure, an incompatible existing table, or a version mismatch, and
/// [`InitializationError::Binding`] when the catalog is bound to another store.
pub(crate) async fn initialize_files_schema(
    pool: &sqlx::PgPool,
    files: &str,
    store_id: &str,
) -> Result<(), InitializationError> {
    let ddl = generate_files_ddl(files)?;
    let mut initialization = begin_initialization(pool).await?;
    run_ddl(&mut initialization, &ddl).await?;
    validate_expected_tables(
        &mut initialization,
        &[(files.to_owned(), FILES_TABLE), (binding_table(files), BINDING_TABLE)],
    )
    .await?;
    check_schema_version(&mut initialization, &version_table(files), FILES_SCHEMA_VERSION).await?;
    bind_store(&mut initialization, files, store_id).await?;
    initialization
        .commit()
        .await
        .map_err(|e| InitializationError::Store(StoreError::Database(e.to_string())))
}
