// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! [`SqliteResponseStore`] — `SQLite` backend for the response store.

use async_trait::async_trait;
use futures::TryStreamExt as _;
use percent_encoding::percent_decode_str;
use praxis_ai_store::{ConversationSnapshot, StateOwner};
use sqlx::{
    AssertSqlSafe, Row as _, SqlitePool,
    sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions},
};
use tracing::info;

use super::{
    BudgetedRecord, ConversationItemRecord, ConversationItemStore, ConversationRecord, EventLogStatus,
    PendingApprovalRecord, PoolConfig, ResponseCasOutcome, ResponseEventRecord, ResponseRecord, ResponseStore,
    StoreError, SweepStats,
    compression::{StoreCompressionConfig, decode, decode_bounded, decode_budgeted, decode_bytes, run_blocking},
    json_payload_charge, json_values_charge, json_values_fit,
    pool::apply_pool_config,
    retained_charge,
    schemas::{
        ActualKeyColumn, ActualTable, ActualUniqueIndex, SCHEMA_VERSION, SchemaCheck, SqlDialect, TableNames,
        check_schema, ddl_error, events_table, expected_tables, generate_ddl, pending_approvals_table,
        schema_version_table, sqlite_has_text_affinity, sqlite_key_column_folding,
    },
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// SQLite's extended primary-key constraint code, distinct from unique indexes.
const SQLITE_CONSTRAINT_PRIMARYKEY: &str = "1555";

// -----------------------------------------------------------------------------
// SqliteResponseStore
// -----------------------------------------------------------------------------

/// SQLite-backed response store.
///
/// Uses [`sqlx::SqlitePool`] for async connection pooling. Table
/// names are configurable per provider (e.g., `openai_responses`,
/// `google_interactions`) to isolate data per provider.
pub struct SqliteResponseStore {
    /// Connection pool.
    pool: SqlitePool,
    #[cfg(test)]
    history_read_probe: Option<std::sync::Arc<tests::HistoryReadProbe>>,
    /// Configured table names.
    tables: TableNames,
    /// Payload compression codec applied on write.
    compression: StoreCompressionConfig,
}

impl SqliteResponseStore {
    /// Create a new store and initialize the schema.
    ///
    /// The `database_url` is a `SQLite` connection string. Use
    /// `"sqlite::memory:"` for in-memory databases (testing) or
    /// `"sqlite:///path/to/db.sqlite?mode=rwc"` for file-backed.
    ///
    /// `responses_table` and `conversations_table` are the SQL
    /// table names to use. These come from the filter's YAML
    /// config (e.g., `openai_responses`). `items_table` is
    /// optional and enables conversation item storage.
    ///
    /// `compression` selects the optional codec applied to the
    /// responses table's payload columns on write; when omitted, those
    /// payloads are stored as raw JSON bytes. Reads auto-detect the
    /// format, so records written under any setting remain readable.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Database`] if the connection, schema
    /// initialization, or table name validation fails.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "constructor grew a compression parameter alongside table and pool options"
    )]
    pub async fn new(
        database_url: &str,
        responses_table: &str,
        conversations_table: &str,
        items_table: Option<&str>,
        pool_config: Option<&PoolConfig>,
        compression: Option<&StoreCompressionConfig>,
    ) -> Result<Self, StoreError> {
        if let Some(compression) = compression {
            compression.validate().map_err(StoreError::InvalidInput)?;
        }
        let tables = TableNames {
            responses: responses_table.to_owned(),
            conversations: conversations_table.to_owned(),
            items: items_table.map(str::to_owned),
        };
        let ddl = generate_ddl(&tables, SqlDialect::Sqlite)?;

        let options: SqliteConnectOptions = database_url
            .parse()
            .map_err(|e: sqlx::Error| StoreError::Database(e.to_string()))?;

        // WAL lets a file-backed snapshot reader coexist with a committing writer.
        // Memory databases keep their native journal and single-connection pool.
        let options = if is_memory_database_url(database_url) {
            options
        } else {
            options.journal_mode(SqliteJournalMode::Wal)
        };
        let pool = sqlite_pool_options(database_url, pool_config)
            .connect_with(options.create_if_missing(true))
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        for statement in &ddl {
            sqlx::query(AssertSqlSafe(statement.as_str()))
                .execute(&pool)
                .await
                .map_err(|e| ddl_error(statement, &e))?;
        }

        validate_schema(&pool, &tables).await?;
        check_schema_version(&pool, &tables).await?;

        info!(
            responses = responses_table,
            conversations = conversations_table,
            "response store initialized"
        );
        Ok(Self {
            pool,
            #[cfg(test)]
            history_read_probe: None,
            tables,
            compression: compression.cloned().unwrap_or_default(),
        })
    }

    /// Close the connection pool, releasing its connections.
    ///
    /// Called when the backend is retired from the process-wide cache so a
    /// reload does not leak pools.
    pub async fn close(&self) {
        self.pool.close().await;
    }

    /// Encode one response object into its stored form with the active codec.
    async fn encode_object(&self, value: &serde_json::Value) -> Result<Vec<u8>, StoreError> {
        let json = serde_json::to_vec(value).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let mut encoded = self.compression.encode_byte_values(&[&json]).await?.into_iter();
        let Some(payload) = encoded.next() else {
            return Err(StoreError::Serialization("compression returned no payload".to_owned()));
        };
        // With `algorithm: none` the codec hands back a borrow of `json`, so the
        // buffer we already own is the stored form: move it rather than copying
        // the whole object on every transition. zstd allocates its own frame.
        Ok(match payload {
            std::borrow::Cow::Borrowed(_) => json,
            std::borrow::Cow::Owned(frame) => frame,
        })
    }

    /// Insert or update a conversation row shared by both store traits.
    #[expect(clippy::too_many_lines, reason = "linear owner- and legacy-preserving SQL upsert")]
    async fn upsert_conversation_record(&self, record: &ConversationRecord) -> Result<(), StoreError> {
        let messages = serde_json::to_string(&record.messages).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let metadata = serde_json::to_string(&record.metadata).map_err(|e| StoreError::Serialization(e.to_string()))?;

        let sql = format!(
            "INSERT INTO {} \
             (conversation_id, tenant_id, owner_issuer, owner_subject, created_at, metadata, messages) \
             VALUES (?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(conversation_id) \
             DO UPDATE SET messages = excluded.messages, \
             metadata = excluded.metadata \
             WHERE tenant_id = excluded.tenant_id \
               AND owner_issuer = excluded.owner_issuer \
               AND owner_subject = excluded.owner_subject \
               AND (substr({table}.messages, 1, 19) <> '{{\"legacy_messages\":' \
                    OR {table}.messages = excluded.messages)",
            self.tables.conversations,
            table = self.tables.conversations
        );

        let result = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(&record.conversation_id)
            .bind(record.owner.tenant_id())
            .bind(record.owner.issuer())
            .bind(record.owner.subject())
            .bind(record.created_at)
            .bind(&metadata)
            .bind(&messages)
            .execute(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        if result.rows_affected() == 0 {
            return Err(StoreError::Database(
                "conversation upsert rejected by owner or legacy history guard".to_owned(),
            ));
        }
        Ok(())
    }

    /// Retrieve a conversation row shared by both store traits.
    async fn get_conversation_record(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
    ) -> Result<Option<ConversationRecord>, StoreError> {
        let sql = format!(
            "SELECT conversation_id, tenant_id, owner_issuer, owner_subject, created_at, metadata, messages \
             FROM {} \
             WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.conversations
        );

        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        row.map(|r| row_to_conversation_record(&r)).transpose()
    }

    /// Delete only a conversation row.
    async fn delete_conversation_record(&self, owner: &StateOwner, conversation_id: &str) -> Result<bool, StoreError> {
        let sql = format!(
            "DELETE FROM {} WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.conversations
        );

        let result = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        Ok(result.rows_affected() > 0)
    }
}

/// Build pool options for the requested `SQLite` database URL.
///
/// In-memory databases are pinned to a single connection regardless
/// of pool config (required to keep the database alive). For
/// file-backed databases, user-supplied [`PoolConfig`] values are
/// applied on top of sqlx defaults.
fn sqlite_pool_options(database_url: &str, pool_config: Option<&PoolConfig>) -> SqlitePoolOptions {
    if is_memory_database_url(database_url) {
        SqlitePoolOptions::new()
            .max_connections(1)
            .min_connections(1)
            .idle_timeout(None)
            .max_lifetime(None)
    } else {
        apply_pool_config(SqlitePoolOptions::new(), pool_config)
    }
}

/// Return whether the database URL targets an in-memory `SQLite` database.
pub(crate) fn is_memory_database_url(database_url: &str) -> bool {
    let url = database_url
        .trim()
        .strip_prefix("sqlite://")
        .or_else(|| database_url.trim().strip_prefix("sqlite:"))
        .unwrap_or_else(|| database_url.trim());
    let (database, query) = url.split_once('?').unwrap_or((url, ""));
    let database = percent_decode_str(database).decode_utf8_lossy();
    // Empty path (`sqlite://`, `sqlite://?mode=rwc`) and private memory/memdb URLs
    // are connection-local; pin them to one connection like `:memory:`. Shared
    // memdb names (`/` or `\` prefix, length > 1) stay multi-connection.
    // A bare empty string is not a URL.
    if database.is_empty() {
        return !database_url.trim().is_empty();
    }
    if matches!(database.as_ref(), ":memory:" | "file::memory:") {
        return true;
    }
    let mut memory_mode = false;
    let mut last_vfs = None;
    for param in query.split('&') {
        let param = percent_decode_str(param).decode_utf8_lossy();
        let Some((key, value)) = param.split_once('=') else {
            continue;
        };
        if key.eq_ignore_ascii_case("mode") && value.eq_ignore_ascii_case("memory") {
            memory_mode = true;
        } else if key.eq_ignore_ascii_case("vfs") {
            last_vfs = Some(value.to_ascii_lowercase());
        }
    }
    if memory_mode {
        return true;
    }
    last_vfs.as_deref() == Some("memdb") && !is_shared_memdb_database_name(database.as_ref())
}

/// Memdb VFS shares decoded names longer than one byte that start with `/` or `\`.
pub(crate) fn is_shared_memdb_database_name(database: &str) -> bool {
    let bytes = database.as_bytes();
    matches!(bytes.first(), Some(b'/' | b'\\') if bytes.len() > 1)
}

/// Fetch column names for a `SQLite` table via `PRAGMA table_info`.
async fn table_column_names(pool: &SqlitePool, table: &str) -> Result<Vec<String>, StoreError> {
    let pragma = format!("PRAGMA table_info({table})");
    let rows = sqlx::query(AssertSqlSafe(pragma.as_str()))
        .fetch_all(pool)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    rows.iter()
        .map(|row| row.try_get::<String, _>("name"))
        .collect::<Result<_, _>>()
        .map_err(|e| StoreError::Database(e.to_string()))
}

/// Fetch ordered primary key columns for a `SQLite` table, each paired with
/// its declared type.
///
/// `PRAGMA table_info` reports `pk` as 0 for non-key columns and the
/// column's 1-based position within the primary key otherwise, so sorting
/// by it reconstructs the composite key in declaration order. The declared
/// type carries the column's affinity, which the index pragmas do not expose.
async fn primary_key_columns(pool: &SqlitePool, table: &str) -> Result<Vec<(String, String)>, StoreError> {
    let pragma = format!("PRAGMA table_info({table})");
    let rows = sqlx::query(AssertSqlSafe(pragma.as_str()))
        .fetch_all(pool)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;

    let mut key_columns: Vec<(i64, (String, String))> = Vec::new();
    for row in &rows {
        let position: i64 = row.try_get("pk").map_err(|e| StoreError::Database(e.to_string()))?;
        if position > 0 {
            let name: String = row.try_get("name").map_err(|e| StoreError::Database(e.to_string()))?;
            let declared_type: String = row.try_get("type").map_err(|e| StoreError::Database(e.to_string()))?;
            key_columns.push((position, (name, declared_type)));
        }
    }
    key_columns.sort_by_key(|(position, _)| *position);
    Ok(key_columns.into_iter().map(|(_, column)| column).collect())
}

/// Build a `SQLite` table's primary key columns with per-column folding
/// verdicts.
///
/// The declared type (carrying affinity) comes from `PRAGMA table_info` via
/// [`primary_key_columns`]; the collation governing each key column's equality
/// comes from the primary key's backing auto-index (`pragma_index_list` origin
/// `'pk'`, then `pragma_index_xinfo`). A single-column `INTEGER PRIMARY KEY`
/// aliases the rowid and has no auto-index, so it carries no collation and is
/// caught by the affinity half of [`sqlite_key_column_folding`].
async fn table_primary_key(pool: &SqlitePool, table: &str) -> Result<Vec<ActualKeyColumn>, StoreError> {
    let declared = primary_key_columns(pool, table).await?;
    let collations = match primary_key_index_name(pool, table).await? {
        Some(index) => index_key_collations(pool, &index).await?,
        None => Vec::new(),
    };
    Ok(declared
        .into_iter()
        .map(|(name, declared_type)| {
            let collation = collations
                .iter()
                .find(|(column, _)| column == &name)
                .and_then(|(_, collation)| collation.as_deref());
            ActualKeyColumn {
                folding: sqlite_key_column_folding(&declared_type, collation),
                name,
            }
        })
        .collect())
}

/// Fetch the name of a `SQLite` table's primary key auto-index, if any.
///
/// A composite (or any non-`INTEGER`) primary key is backed by an auto-index
/// reported by `pragma_index_list` with `origin = 'pk'`; a single-column
/// `INTEGER PRIMARY KEY` aliases the rowid and has none. The table name is
/// bound as a parameter so a quoted or special name does not break the query.
async fn primary_key_index_name(pool: &SqlitePool, table: &str) -> Result<Option<String>, StoreError> {
    let rows = sqlx::query("SELECT name, origin FROM pragma_index_list(?)")
        .bind(table)
        .fetch_all(pool)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    for row in &rows {
        let origin: String = row.try_get("origin").map_err(|e| StoreError::Database(e.to_string()))?;
        if origin == "pk" {
            return Ok(Some(
                row.try_get("name").map_err(|e| StoreError::Database(e.to_string()))?,
            ));
        }
    }
    Ok(None)
}

/// Fetch the key columns of a `SQLite` index paired with their collations via
/// the `pragma_index_xinfo` table-valued function.
///
/// The index name is bound as a parameter so a name that needs quoting does not
/// break the query. `index_xinfo` marks the columns named in the index with
/// `key = 1` and the auxiliary rowid/covering columns with `key = 0`, which are
/// skipped. A NULL name is an expression key column (never present on our
/// primary keys) and is also skipped. The collation is returned verbatim;
/// [`sqlite_key_column_folding`] decides whether it folds distinct values.
async fn index_key_collations(pool: &SqlitePool, index: &str) -> Result<Vec<(String, Option<String>)>, StoreError> {
    let rows = sqlx::query("SELECT name, coll, \"key\" AS is_key FROM pragma_index_xinfo(?)")
        .bind(index)
        .fetch_all(pool)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let mut collations = Vec::new();
    for row in &rows {
        let is_key: i64 = row.try_get("is_key").map_err(|e| StoreError::Database(e.to_string()))?;
        if is_key == 0 {
            continue;
        }
        let name: Option<String> = row.try_get("name").map_err(|e| StoreError::Database(e.to_string()))?;
        let collation: Option<String> = row.try_get("coll").map_err(|e| StoreError::Database(e.to_string()))?;
        if let Some(name) = name {
            collations.push((name, collation));
        }
    }
    Ok(collations)
}

/// Fetch the unique indexes on a `SQLite` table other than the primary key's
/// auto-index, each with the columns it covers, via `pragma_index_list` and
/// `pragma_index_info`.
///
/// The table name is bound as a parameter so a quoted or special name does not
/// break the query. `pragma_index_list` reports every index with a `unique`
/// flag and an `origin` (`'pk'` for the primary key, `'u'` for a `UNIQUE`
/// constraint, `'c'` for a `CREATE UNIQUE INDEX`). Every unique index whose
/// origin is not `'pk'` is compared against the store's own generated unique
/// indexes by column set; anything else is rejected fail-closed rather than
/// proved a safe superset, since a narrower unique key loses rows via
/// `INSERT OR REPLACE`.
async fn table_extra_unique_indexes(pool: &SqlitePool, table: &str) -> Result<Vec<ActualUniqueIndex>, StoreError> {
    let rows = sqlx::query("SELECT name, \"unique\" AS is_unique, origin FROM pragma_index_list(?)")
        .bind(table)
        .fetch_all(pool)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let mut indexes = Vec::new();
    for row in &rows {
        let is_unique: i64 = row
            .try_get("is_unique")
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let origin: String = row.try_get("origin").map_err(|e| StoreError::Database(e.to_string()))?;
        if is_unique == 0 || origin == "pk" {
            continue;
        }
        let name: String = row.try_get("name").map_err(|e| StoreError::Database(e.to_string()))?;
        let columns = index_columns(pool, &name).await?;
        indexes.push(ActualUniqueIndex { name, columns });
    }
    indexes.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(indexes)
}

/// Fetch the columns a `SQLite` index covers, in index order, via
/// `pragma_index_info`.
///
/// The index name is bound as a parameter. `pragma_index_info` lists one row per
/// indexed column ordered by `seqno`, so the returned columns preserve the
/// index's declared order.
async fn index_columns(pool: &SqlitePool, index: &str) -> Result<Vec<String>, StoreError> {
    let rows = sqlx::query("SELECT name FROM pragma_index_info(?) ORDER BY seqno")
        .bind(index)
        .fetch_all(pool)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let mut columns = Vec::with_capacity(rows.len());
    for row in &rows {
        let name: Option<String> = row.try_get("name").map_err(|e| StoreError::Database(e.to_string()))?;
        if let Some(name) = name {
            columns.push(name);
        }
    }
    Ok(columns)
}

/// Discover each tenant-scoped table's schema and compare it against the schema
/// this store generates before the schema version is stamped.
///
/// The single [`check_schema`] comparison fails closed on any deviation -- a
/// missing column, a primary key that is not the exact ordered contract, a key
/// column with a non-TEXT affinity or folding collation, or a unique index whose
/// column set is not one the store itself generates -- because
/// `CREATE TABLE IF NOT EXISTS` preserves a pre-existing table that could
/// silently lose data across tenants under `INSERT OR REPLACE`. The global schema
/// version table holds no tenant data and is validated by value in
/// [`check_schema_version`], not here.
async fn validate_schema(pool: &SqlitePool, tables: &TableNames) -> Result<(), StoreError> {
    let expected = expected_tables(tables);
    let mut actuals = Vec::with_capacity(expected.len());
    for (table_name, _) in &expected {
        actuals.push(ActualTable {
            columns: table_column_names(pool, table_name).await?,
            primary_key: table_primary_key(pool, table_name).await?,
            // SQLite has no deferrable constraints; a primary key is always immediate.
            primary_key_immediate: true,
            unique_indexes: table_extra_unique_indexes(pool, table_name).await?,
        });
    }

    let checks: Vec<SchemaCheck<'_>> = expected
        .iter()
        .zip(&actuals)
        .map(|((name, contract), actual)| (name.as_str(), *contract, actual))
        .collect();
    check_schema(&checks)?;
    validate_messages_type(pool, &tables.conversations).await
}

/// Require the conversation JSON column to retain TEXT affinity.
async fn validate_messages_type(pool: &SqlitePool, table: &str) -> Result<(), StoreError> {
    let declared_type: String = sqlx::query_scalar("SELECT type FROM pragma_table_info(?) WHERE name = 'messages'")
        .bind(table)
        .fetch_one(pool)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    if !sqlite_has_text_affinity(&declared_type) {
        return Err(StoreError::Database(format!(
            "schema validation failed: {table}.messages has type '{declared_type}', expected TEXT affinity; explicit schema repair required"
        )));
    }
    Ok(())
}

/// Stamp or validate the schema version.
async fn check_schema_version(pool: &SqlitePool, tables: &TableNames) -> Result<(), StoreError> {
    let vt = schema_version_table(&tables.responses);
    let select = format!("SELECT version FROM {vt}");
    let row: Option<i64> = sqlx::query_scalar(AssertSqlSafe(select.as_str()))
        .fetch_optional(pool)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;

    match row {
        None => {
            let insert = format!("INSERT OR IGNORE INTO {vt} (version) VALUES (?)");
            sqlx::query(AssertSqlSafe(insert.as_str()))
                .bind(SCHEMA_VERSION)
                .execute(pool)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?;
            Ok(())
        },
        Some(v) if v == SCHEMA_VERSION => Ok(()),
        Some(v) => Err(StoreError::Database(format!(
            "schema version mismatch in '{vt}': stored version {v}, \
             expected {SCHEMA_VERSION}; database recreation required"
        ))),
    }
}

#[async_trait]
#[expect(
    clippy::too_many_lines,
    clippy::large_stack_frames,
    reason = "owner-scoped SQL methods keep all bindings explicit"
)]
impl ResponseStore for SqliteResponseStore {
    async fn upsert_response(&self, record: &ResponseRecord) -> Result<(), StoreError> {
        let [response_object, input, messages] = self.compression.encode(record).await?;

        let sql = format!(
            "INSERT INTO {} \
             (id, tenant_id, owner_issuer, owner_subject, created_at, model, response_object, input, messages) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET created_at = excluded.created_at, model = excluded.model, \
             response_object = excluded.response_object, input = excluded.input, messages = excluded.messages \
             WHERE tenant_id = excluded.tenant_id AND owner_issuer = excluded.owner_issuer \
               AND owner_subject = excluded.owner_subject",
            self.tables.responses
        );

        let result = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(&record.id)
            .bind(record.owner.tenant_id())
            .bind(record.owner.issuer())
            .bind(record.owner.subject())
            .bind(record.created_at)
            .bind(&record.model)
            .bind(&response_object)
            .bind(&input)
            .bind(&messages)
            .execute(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        require_owner_preserving_write(result.rows_affected(), "response")
    }

    async fn compare_and_swap_response_object(
        &self,
        owner: &StateOwner,
        id: &str,
        expected_response_object: &serde_json::Value,
        response_object: &serde_json::Value,
    ) -> Result<ResponseCasOutcome, StoreError> {
        // Encode before opening the transaction: compressing a large object is
        // the slowest step here, and `BEGIN IMMEDIATE` would otherwise hold the
        // write lock across it. The cost is a wasted encode when the comparison
        // then fails, which is the rarer path.
        let next = self.encode_object(response_object).await?;

        // `BEGIN IMMEDIATE` takes the write lock up front so the read, the
        // comparison and the update are one atomic step and cannot interleave
        // with a competing claimant.
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        let select = format!(
            "SELECT response_object FROM {} \
             WHERE id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.responses
        );
        let row = sqlx::query(AssertSqlSafe(select.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        // Owner-scoped, so another principal's record is indistinguishable
        // from a missing one. Dropping the transaction rolls it back.
        let Some(row) = row else {
            return Ok(ResponseCasOutcome::NotFound);
        };
        let stored_bytes: Vec<u8> = row
            .try_get("response_object")
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let stored = run_blocking(move || decode(&stored_bytes)).await?;
        if &stored != expected_response_object {
            return Ok(ResponseCasOutcome::Mismatch);
        }

        let update = format!(
            "UPDATE {} SET response_object = ? \
             WHERE id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.responses
        );
        sqlx::query(AssertSqlSafe(update.as_str()))
            .bind(&next)
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(ResponseCasOutcome::Applied)
    }

    async fn get_response(&self, owner: &StateOwner, id: &str) -> Result<Option<ResponseRecord>, StoreError> {
        let sql = format!(
            "SELECT id, tenant_id, owner_issuer, owner_subject, created_at, model, \
                    response_object, input, messages \
             FROM {} \
             WHERE id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.responses
        );

        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        match row {
            Some(row) => run_blocking(move || row_to_response_record(&row)).await.map(Some),
            None => Ok(None),
        }
    }

    async fn get_response_bounded(
        &self,
        owner: &StateOwner,
        id: &str,
        max_bytes: usize,
    ) -> Result<Option<ResponseRecord>, StoreError> {
        let limit = i64::try_from(max_bytes).map_err(|_overflow| StoreError::PayloadTooLarge)?;
        let sql = format!(
            "SELECT id, tenant_id, owner_issuer, owner_subject, created_at, model, \
                    response_object, input, messages \
             FROM {} \
             WHERE id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ? \
               AND length(CAST(model AS BLOB)) + length(response_object) + length(input) + length(messages) <= ?",
            self.tables.responses
        );
        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(limit)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        if let Some(row) = row {
            return run_blocking(move || row_to_response_record_bounded(&row, max_bytes))
                .await
                .map(Some);
        }
        let exists_sql = format!(
            "SELECT 1 FROM {} WHERE id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.responses
        );
        let exists = sqlx::query_scalar::<_, i64>(AssertSqlSafe(exists_sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        if exists.is_some() {
            Err(StoreError::PayloadTooLarge)
        } else {
            Ok(None)
        }
    }

    async fn get_response_budgeted(
        &self,
        owner: &StateOwner,
        id: &str,
        max_charge_bytes: usize,
    ) -> Result<Option<BudgetedRecord<ResponseRecord>>, StoreError> {
        let raw_limit = max_charge_bytes / praxis_ai_store::RETAINED_JSON_BYTE_MULTIPLIER;
        let limit = i64::try_from(raw_limit).map_err(|_overflow| StoreError::PayloadTooLarge)?;
        let sql = format!(
            "SELECT id, tenant_id, owner_issuer, owner_subject, created_at, model, \
                    response_object, input, messages \
             FROM {} \
             WHERE id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ? \
               AND length(CAST(id AS BLOB)) + length(CAST(model AS BLOB)) + \
                   length(response_object) + length(input) + length(messages) <= ?",
            self.tables.responses
        );
        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(limit)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        if let Some(row) = row {
            return run_blocking(move || row_to_response_record_budgeted(&row, max_charge_bytes))
                .await
                .map(Some);
        }
        let exists_sql = format!(
            "SELECT 1 FROM {} WHERE id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.responses
        );
        let exists = sqlx::query_scalar::<_, i64>(AssertSqlSafe(exists_sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        if exists.is_some() {
            Err(StoreError::PayloadTooLarge)
        } else {
            Ok(None)
        }
    }

    async fn delete_response(&self, owner: &StateOwner, id: &str) -> Result<bool, StoreError> {
        let delete_response_sql = format!(
            "DELETE FROM {} WHERE id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.responses
        );
        // Any pending approvals this response issued must go with it, so a
        // deleted response leaves no consumable approval behind and retains no
        // sensitive tool arguments. Both deletes commit atomically.
        let delete_approvals_sql = format!(
            "DELETE FROM {} WHERE response_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            pending_approvals_table(&self.tables.responses)
        );
        // The durable SSE event log dies with the response so nothing stays
        // replayable after a DELETE. Same transaction, same owner scope.
        let delete_events_sql = format!(
            "DELETE FROM {} WHERE response_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            events_table(&self.tables.responses)
        );

        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        let result = sqlx::query(AssertSqlSafe(delete_response_sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        sqlx::query(AssertSqlSafe(delete_approvals_sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        sqlx::query(AssertSqlSafe(delete_events_sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;

        Ok(result.rows_affected() > 0)
    }

    async fn get_conversation(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
    ) -> Result<Option<ConversationRecord>, StoreError> {
        self.get_conversation_record(owner, conversation_id).await
    }

    async fn get_conversation_bounded(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        max_bytes: usize,
    ) -> Result<Option<ConversationRecord>, StoreError> {
        self.conversation_record_within(owner, conversation_id, max_bytes).await
    }

    async fn get_conversation_budgeted(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        max_charge_bytes: usize,
    ) -> Result<Option<BudgetedRecord<ConversationRecord>>, StoreError> {
        self.conversation_record_budgeted(owner, conversation_id, max_charge_bytes)
            .await
    }

    async fn record_pending_approvals(
        &self,
        owner: &StateOwner,
        response_id: &str,
        records: &[PendingApprovalRecord],
        created_at: i64,
    ) -> Result<(), StoreError> {
        if records.is_empty() {
            return Ok(());
        }
        let sql = pending_approval_insert_sql(&self.tables.responses);

        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        for record in records {
            sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .bind(response_id)
                .bind(&record.approval_id)
                .bind(&record.server_label)
                .bind(&record.tool_name)
                .bind(&record.arguments)
                .bind(&record.target_fingerprint)
                .bind(created_at)
                .bind(Option::<i64>::None)
                .bind(response_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .execute(&mut *tx)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?;
        }

        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(())
    }

    #[expect(clippy::too_many_lines, reason = "sequential per-record bind within a transaction")]
    async fn persist_response_with_pending_approvals(
        &self,
        record: &ResponseRecord,
        pending_approvals: &[PendingApprovalRecord],
    ) -> Result<(), StoreError> {
        // No approvals: nothing to make atomic, so take the plain upsert path.
        if pending_approvals.is_empty() {
            return self.upsert_response(record).await;
        }

        let [response_object, input, messages] = self.compression.encode(record).await?;

        let upsert_sql = format!(
            "INSERT INTO {} \
             (id, tenant_id, owner_issuer, owner_subject, created_at, model, response_object, input, messages) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET created_at = excluded.created_at, model = excluded.model, \
             response_object = excluded.response_object, input = excluded.input, messages = excluded.messages \
             WHERE tenant_id = excluded.tenant_id AND owner_issuer = excluded.owner_issuer \
               AND owner_subject = excluded.owner_subject",
            self.tables.responses
        );
        let approval_sql = pending_approval_insert_sql(&self.tables.responses);

        // One transaction so the response and its pending approvals commit
        // together or not at all. Serialized against delete_response, this closes
        // the window where a concurrent DELETE could land between the two writes
        // and orphan an approval row still holding the tool arguments.
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        let result = sqlx::query(AssertSqlSafe(upsert_sql.as_str()))
            .bind(&record.id)
            .bind(record.owner.tenant_id())
            .bind(record.owner.issuer())
            .bind(record.owner.subject())
            .bind(record.created_at)
            .bind(&record.model)
            .bind(&response_object)
            .bind(&input)
            .bind(&messages)
            .execute(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        require_owner_preserving_write(result.rows_affected(), "response")?;

        for approval in pending_approvals {
            sqlx::query(AssertSqlSafe(approval_sql.as_str()))
                .bind(record.owner.tenant_id())
                .bind(record.owner.issuer())
                .bind(record.owner.subject())
                .bind(&record.id)
                .bind(&approval.approval_id)
                .bind(&approval.server_label)
                .bind(&approval.tool_name)
                .bind(&approval.arguments)
                .bind(&approval.target_fingerprint)
                .bind(record.created_at)
                .bind(Option::<i64>::None)
                .bind(&record.id)
                .bind(record.owner.tenant_id())
                .bind(record.owner.issuer())
                .bind(record.owner.subject())
                .execute(&mut *tx)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?;
        }

        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(())
    }

    async fn persist_response_with_pending_approvals_if_absent(
        &self,
        record: &ResponseRecord,
        pending_approvals: &[PendingApprovalRecord],
    ) -> Result<bool, StoreError> {
        let [response_object, input, messages] = self.compression.encode(record).await?;
        let insert_sql = format!(
            "INSERT INTO {} \
             (id, tenant_id, owner_issuer, owner_subject, created_at, model, response_object, input, messages) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
            self.tables.responses
        );
        let approval_sql = pending_approval_insert_sql(&self.tables.responses);
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let inserted = sqlx::query(AssertSqlSafe(insert_sql.as_str()))
            .bind(&record.id)
            .bind(record.owner.tenant_id())
            .bind(record.owner.issuer())
            .bind(record.owner.subject())
            .bind(record.created_at)
            .bind(&record.model)
            .bind(&response_object)
            .bind(&input)
            .bind(&messages)
            .execute(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?
            .rows_affected()
            == 1;
        if !inserted {
            return Ok(false);
        }
        for approval in pending_approvals {
            sqlx::query(AssertSqlSafe(approval_sql.as_str()))
                .bind(record.owner.tenant_id())
                .bind(record.owner.issuer())
                .bind(record.owner.subject())
                .bind(&record.id)
                .bind(&approval.approval_id)
                .bind(&approval.server_label)
                .bind(&approval.tool_name)
                .bind(&approval.arguments)
                .bind(&approval.target_fingerprint)
                .bind(record.created_at)
                .bind(Option::<i64>::None)
                .bind(&record.id)
                .bind(record.owner.tenant_id())
                .bind(record.owner.issuer())
                .bind(record.owner.subject())
                .execute(&mut *tx)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?;
        }
        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(true)
    }

    async fn get_pending_approvals(
        &self,
        owner: &StateOwner,
        response_id: &str,
        approval_ids: &[&str],
    ) -> Result<Vec<PendingApprovalRecord>, StoreError> {
        if approval_ids.is_empty() {
            return Ok(Vec::new());
        }
        let table = pending_approvals_table(&self.tables.responses);
        let placeholders = std::iter::repeat_n("?", approval_ids.len())
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT approval_id, server_label, tool_name, arguments, target_fingerprint \
             FROM {table} \
             WHERE tenant_id = ? AND owner_issuer = ? AND owner_subject = ? \
               AND response_id = ? AND approval_id IN ({placeholders})"
        );

        let mut query = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(response_id);
        for approval_id in approval_ids {
            query = query.bind(*approval_id);
        }
        let rows = query
            .fetch_all(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        rows.iter().map(row_to_pending_approval_record).collect()
    }

    async fn pending_approval_payload_bytes(
        &self,
        owner: &StateOwner,
        response_id: &str,
        approval_ids: &[&str],
    ) -> Result<usize, StoreError> {
        if approval_ids.is_empty() {
            return Ok(0);
        }
        let table = pending_approvals_table(&self.tables.responses);
        let placeholders = std::iter::repeat_n("?", approval_ids.len())
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT COALESCE(SUM(length(CAST(approval_id AS BLOB)) + length(CAST(server_label AS BLOB)) + \
             length(CAST(tool_name AS BLOB)) + length(CAST(arguments AS BLOB)) + \
             length(CAST(target_fingerprint AS BLOB))), 0) FROM {table} \
             WHERE tenant_id = ? AND owner_issuer = ? AND owner_subject = ? \
               AND response_id = ? AND approval_id IN ({placeholders})"
        );
        let mut query = sqlx::query_scalar::<_, i64>(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(response_id);
        for approval_id in approval_ids {
            query = query.bind(*approval_id);
        }
        let bytes = query
            .fetch_one(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        usize::try_from(bytes).map_err(|e| StoreError::Database(format!("pending approval payload size overflow: {e}")))
    }

    async fn consume_approvals(
        &self,
        owner: &StateOwner,
        response_id: &str,
        approval_ids: &[&str],
        consumed_at: i64,
    ) -> Result<Option<usize>, StoreError> {
        if approval_ids.is_empty() {
            return Ok(None);
        }
        let table = pending_approvals_table(&self.tables.responses);
        // Conditional transition outstanding->consumed, scoped to the issuing
        // response. Callers looked the rows up first under the same response_id,
        // so a zero-row update means the approval was already consumed rather
        // than never issued.
        let sql = format!(
            "UPDATE {table} SET consumed_at = ? \
             WHERE tenant_id = ? AND owner_issuer = ? AND owner_subject = ? \
               AND response_id = ? AND approval_id = ? AND consumed_at IS NULL"
        );

        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        // Lock rows in a deterministic (id-sorted) order, matching the Postgres
        // backend for a uniform contract (SQLite serializes writers so it cannot
        // itself deadlock); the returned index stays the caller-slice position.
        let mut ordered: Vec<(usize, &str)> = approval_ids.iter().copied().enumerate().collect();
        ordered.sort_unstable_by_key(|&(_, id)| id);
        for (index, approval_id) in ordered {
            let result = sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(consumed_at)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .bind(response_id)
                .bind(approval_id)
                .execute(&mut *tx)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?;
            if result.rows_affected() == 0 {
                // Already consumed by a prior request, or a duplicate earlier
                // in this batch. Roll back so no id in the batch is claimed.
                tx.rollback().await.map_err(|e| StoreError::Database(e.to_string()))?;
                return Ok(Some(index));
            }
        }

        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(None)
    }

    async fn append_events(
        &self,
        owner: &StateOwner,
        response_id: &str,
        events: &[ResponseEventRecord],
    ) -> Result<(), StoreError> {
        if events.is_empty() {
            return Ok(());
        }
        // One blocking hop compresses every payload; reads decode via `decode_bytes`.
        let payloads = self
            .compression
            .encode_byte_values(&events.iter().map(|event| event.payload.as_slice()).collect::<Vec<_>>())
            .await?;
        let sql = events_insert_sql(&self.tables.responses);

        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        for (event, payload) in events.iter().zip(&payloads) {
            // `Cow::Borrowed` (the `none` default) binds the event bytes directly;
            // only a zstd frame owns, and `as_ref` borrows either without a copy.
            let payload = payload.as_ref();
            sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .bind(response_id)
                .bind(pad_sequence(event.sequence_number))
                .bind(&event.event_type)
                .bind(payload)
                .bind(i64::from(event.terminal))
                .bind(event.created_at)
                .bind(response_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .execute(&mut *tx)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?;
        }

        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(())
    }

    async fn list_events_after(
        &self,
        owner: &StateOwner,
        response_id: &str,
        after: Option<u64>,
        limit: u32,
    ) -> Result<Vec<ResponseEventRecord>, StoreError> {
        let table = events_table(&self.tables.responses);
        // The padded TEXT sequence sorts and compares identically to the numeric
        // order (fixed width, zero-filled), so a lexical `>` cursor is exact and
        // no CAST is needed. A `None` cursor drops the predicate entirely rather
        // than picking a sentinel below zero, so sequence 0 is included.
        let cursor_clause = if after.is_some() {
            " AND sequence_number > ?"
        } else {
            ""
        };
        let sql = format!(
            "SELECT tenant_id, owner_issuer, owner_subject, response_id, sequence_number, \
                    event_type, payload, terminal, created_at \
             FROM {table} \
             WHERE tenant_id = ? AND owner_issuer = ? AND owner_subject = ? AND response_id = ?{cursor_clause} \
             ORDER BY sequence_number ASC \
             LIMIT ?"
        );

        let mut query = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(response_id);
        if let Some(cursor) = after {
            query = query.bind(pad_sequence(cursor));
        }
        let rows = query
            .bind(i64::from(limit))
            .fetch_all(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        run_blocking(move || rows.iter().map(row_to_event_record).collect()).await
    }

    async fn event_log_status(&self, owner: &StateOwner, response_id: &str) -> Result<EventLogStatus, StoreError> {
        let table = events_table(&self.tables.responses);
        // One indexed aggregate distinguishes "no log" (count 0) from "incomplete"
        // (rows, no terminal) from "replayable" (has_terminal). MAX over the padded
        // TEXT key equals the numeric maximum thanks to the fixed-width padding.
        let sql = format!(
            "SELECT COUNT(*) AS cnt, MAX(sequence_number) AS max_seq, COALESCE(MAX(terminal), 0) AS has_terminal \
             FROM {table} \
             WHERE tenant_id = ? AND owner_issuer = ? AND owner_subject = ? AND response_id = ?"
        );
        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(response_id)
            .fetch_one(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        let count: i64 = row.try_get("cnt").map_err(|e| StoreError::Database(e.to_string()))?;
        if count == 0 {
            return Ok(EventLogStatus::Absent);
        }
        let max_seq: Option<String> = row
            .try_get("max_seq")
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let has_terminal: i64 = row
            .try_get("has_terminal")
            .map_err(|e| StoreError::Database(e.to_string()))?;
        // COUNT(*) > 0 guarantees MAX(sequence_number) is non-null; a NULL here
        // means the row set is corrupt, so fail closed rather than fabricate a
        // sequence.
        let max_sequence = max_seq
            .as_deref()
            .map(parse_sequence)
            .transpose()?
            .ok_or_else(|| StoreError::Database("event log has rows but no maximum sequence number".to_owned()))?;
        if has_terminal != 0 {
            Ok(EventLogStatus::Replayable { max_sequence })
        } else {
            Ok(EventLogStatus::Incomplete { max_sequence })
        }
    }

    async fn sweep_expired(&self, cutoff_secs: i64, batch_size: u32) -> Result<SweepStats, StoreError> {
        let mut stats = SweepStats::default();

        // Sweep responses table
        // Use primary key (id) instead of rowid to support WITHOUT ROWID tables
        let responses_sql = format!(
            "DELETE FROM {} WHERE id IN (SELECT id FROM {} WHERE created_at < ? LIMIT ?)",
            self.tables.responses, self.tables.responses
        );
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let result = sqlx::query(AssertSqlSafe(responses_sql.as_str()))
            .bind(cutoff_secs)
            .bind(batch_size)
            .execute(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        stats.responses = result.rows_affected();
        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;

        // Sweep conversations table
        // Use primary key (conversation_id) instead of rowid to support WITHOUT ROWID tables
        let conversations_sql = format!(
            "DELETE FROM {} WHERE conversation_id IN (SELECT conversation_id FROM {} WHERE created_at < ? LIMIT ?)",
            self.tables.conversations, self.tables.conversations
        );
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let result = sqlx::query(AssertSqlSafe(conversations_sql.as_str()))
            .bind(cutoff_secs)
            .bind(batch_size)
            .execute(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        stats.conversations = result.rows_affected();
        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;

        // Sweep items table if present
        // Use composite primary key (tenant_id, owner_issuer, owner_subject, item_id)
        // instead of rowid to support WITHOUT ROWID tables
        if let Some(items_table) = &self.tables.items {
            let items_sql = format!(
                "DELETE FROM {items_table} WHERE (tenant_id, owner_issuer, owner_subject, item_id) IN \
                 (SELECT tenant_id, owner_issuer, owner_subject, item_id FROM {items_table} WHERE created_at < ? LIMIT ?)"
            );
            let mut tx = self
                .pool
                .begin()
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?;
            let result = sqlx::query(AssertSqlSafe(items_sql.as_str()))
                .bind(cutoff_secs)
                .bind(batch_size)
                .execute(&mut *tx)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?;
            stats.items = result.rows_affected();
            tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        }

        // Sweep pending_approvals table
        // Use composite primary key (response_id, approval_id) instead of rowid
        // to support WITHOUT ROWID tables
        let approvals_table = pending_approvals_table(&self.tables.responses);
        let approvals_sql = format!(
            "DELETE FROM {approvals_table} WHERE (response_id, approval_id) IN \
             (SELECT response_id, approval_id FROM {approvals_table} WHERE created_at < ? LIMIT ?)"
        );
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let result = sqlx::query(AssertSqlSafe(approvals_sql.as_str()))
            .bind(cutoff_secs)
            .bind(batch_size)
            .execute(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        stats.pending_approvals = result.rows_affected();
        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;

        // Sweep events table
        // Use composite primary key (response_id, sequence_number) instead of rowid
        // to support WITHOUT ROWID tables
        let events_table_name = events_table(&self.tables.responses);
        let events_sql = format!(
            "DELETE FROM {events_table_name} WHERE (response_id, sequence_number) IN \
             (SELECT response_id, sequence_number FROM {events_table_name} WHERE created_at < ? LIMIT ?)"
        );
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let result = sqlx::query(AssertSqlSafe(events_sql.as_str()))
            .bind(cutoff_secs)
            .bind(batch_size)
            .execute(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        stats.events = result.rows_affected();
        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;

        Ok(stats)
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "async_trait counts the store method group as one expansion"
)]
#[async_trait]
impl ConversationItemStore for SqliteResponseStore {
    async fn create_conversation_with_items(
        &self,
        record: &ConversationRecord,
        items: &[ConversationItemRecord],
    ) -> Result<(), StoreError> {
        require_matching_item_scope(&record.owner, &record.conversation_id, items)?;
        let metadata = serde_json::to_string(&record.metadata).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let messages = serde_json::to_string(&record.messages).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let sql = format!(
            "INSERT INTO {} (conversation_id, tenant_id, owner_issuer, owner_subject, created_at, metadata, messages) VALUES (?, ?, ?, ?, ?, ?, ?)",
            self.tables.conversations
        );
        sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(&record.conversation_id)
            .bind(record.owner.tenant_id())
            .bind(record.owner.issuer())
            .bind(record.owner.subject())
            .bind(record.created_at)
            .bind(&metadata)
            .bind(&messages)
            .execute(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        if !items.is_empty() {
            let items_table = self
                .tables
                .items
                .as_deref()
                .ok_or_else(|| StoreError::Unavailable("items table not configured".to_owned()))?;
            sqlite_create_items_and_sync(
                &mut tx,
                items_table,
                &self.tables.conversations,
                &record.owner,
                &record.conversation_id,
                items,
                None,
            )
            .await?;
        }
        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(())
    }

    async fn upsert_conversation(&self, record: &ConversationRecord) -> Result<(), StoreError> {
        self.upsert_conversation_record(record).await
    }

    async fn update_conversation_messages(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        messages: &serde_json::Value,
    ) -> Result<bool, StoreError> {
        let messages = serde_json::to_string(messages).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let sql = format!(
            "UPDATE {} SET messages = ?1 WHERE conversation_id = ?2 AND tenant_id = ?3 \
             AND owner_issuer = ?4 AND owner_subject = ?5 \
             AND (substr(messages, 1, 19) <> '{{\"legacy_messages\":' OR messages = ?1)",
            self.tables.conversations
        );

        let result = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(&messages)
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        Ok(result.rows_affected() > 0)
    }

    async fn update_conversation_metadata(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        metadata: &serde_json::Value,
    ) -> Result<bool, StoreError> {
        let metadata = serde_json::to_string(metadata).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let sql = format!(
            "UPDATE {} SET metadata = ? WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.conversations
        );

        let result = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(&metadata)
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        Ok(result.rows_affected() > 0)
    }

    async fn compare_and_swap_conversation_messages(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        expected_messages: &serde_json::Value,
        messages: &serde_json::Value,
    ) -> Result<bool, StoreError> {
        let expected =
            serde_json::to_string(expected_messages).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let messages = serde_json::to_string(messages).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let sql = format!(
            "UPDATE {} SET messages = ?1 WHERE conversation_id = ?2 AND tenant_id = ?3 \
             AND owner_issuer = ?4 AND owner_subject = ?5 AND messages = ?6 \
             AND (substr(messages, 1, 19) <> '{{\"legacy_messages\":' OR messages = ?1)",
            self.tables.conversations
        );
        let result = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(&messages)
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(&expected)
            .execute(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(result.rows_affected() > 0)
    }

    async fn get_conversation(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
    ) -> Result<Option<ConversationRecord>, StoreError> {
        self.get_conversation_record(owner, conversation_id).await
    }

    async fn delete_conversation(&self, owner: &StateOwner, conversation_id: &str) -> Result<bool, StoreError> {
        self.delete_conversation_record(owner, conversation_id).await
    }

    async fn create_conversation_items(&self, items: &[ConversationItemRecord]) -> Result<(), StoreError> {
        let table = self
            .tables
            .items
            .as_deref()
            .ok_or_else(|| StoreError::Unavailable("items table not configured".to_owned()))?;

        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        let sql = format!(
            "INSERT INTO {table} \
             (item_id, tenant_id, owner_issuer, owner_subject, conversation_id, item_data, created_at, position) \
             SELECT ?, tenant_id, owner_issuer, owner_subject, conversation_id, ?, ?, ? \
             FROM {} \
             WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.conversations
        );

        for item in items {
            let item_data =
                serde_json::to_string(&item.item_data).map_err(|e| StoreError::Serialization(e.to_string()))?;

            let result = sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(&item.item_id)
                .bind(&item_data)
                .bind(item.created_at)
                .bind(item.position)
                .bind(&item.conversation_id)
                .bind(item.owner.tenant_id())
                .bind(item.owner.issuer())
                .bind(item.owner.subject())
                .execute(&mut *tx)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?;
            if result.rows_affected() != 1 {
                return Err(StoreError::Database(
                    "conversation item owner does not match its parent".to_owned(),
                ));
            }
        }

        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(())
    }

    async fn list_conversation_items(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        after_item_id: Option<&str>,
        limit: u32,
        ascending: bool,
    ) -> Result<Vec<ConversationItemRecord>, StoreError> {
        let table = self
            .tables
            .items
            .as_deref()
            .ok_or_else(|| StoreError::Unavailable("items table not configured".to_owned()))?;

        let direction = if ascending { "ASC" } else { "DESC" };
        let cursor_operator = if ascending { ">" } else { "<" };

        let rows = if let Some(item_id) = after_item_id {
            let Some(position) = self.conversation_item_position(owner, conversation_id, item_id).await? else {
                return Ok(Vec::new());
            };
            let sql = format!(
                "SELECT item_id, tenant_id, owner_issuer, owner_subject, conversation_id, item_data, created_at, position \
                 FROM {table} \
                 WHERE tenant_id = ? AND owner_issuer = ? AND owner_subject = ? AND conversation_id = ? \
                   AND (position {cursor_operator} ? \
                        OR (position = ? AND item_id {cursor_operator} ?)) \
                 ORDER BY position {direction}, item_id {direction} \
                 LIMIT ?"
            );
            sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .bind(conversation_id)
                .bind(position)
                .bind(position)
                .bind(item_id)
                .bind(limit)
                .fetch_all(&self.pool)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?
        } else {
            let sql = format!(
                "SELECT item_id, tenant_id, owner_issuer, owner_subject, conversation_id, item_data, created_at, position \
                 FROM {table} \
                 WHERE tenant_id = ? AND owner_issuer = ? AND owner_subject = ? AND conversation_id = ? \
                 ORDER BY position {direction}, item_id {direction} \
                 LIMIT ?"
            );
            sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .bind(conversation_id)
                .bind(limit)
                .fetch_all(&self.pool)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?
        };

        rows.iter().map(row_to_conversation_item_record).collect()
    }

    async fn get_existing_conversation_item_ids(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        item_ids: &[&str],
    ) -> Result<Vec<String>, StoreError> {
        let table = self
            .tables
            .items
            .as_deref()
            .ok_or_else(|| StoreError::Unavailable("items table not configured".to_owned()))?;

        if item_ids.is_empty() {
            return Ok(Vec::new());
        }

        let placeholders: String = std::iter::repeat_n("?", item_ids.len()).collect::<Vec<_>>().join(", ");
        let sql = format!(
            "SELECT item_id FROM {table} \
             WHERE tenant_id = ? AND owner_issuer = ? AND owner_subject = ? \
               AND conversation_id = ? AND item_id IN ({placeholders})"
        );

        let mut query = sqlx::query_scalar::<_, String>(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id);
        for id in item_ids {
            query = query.bind(*id);
        }

        query
            .fetch_all(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))
    }

    async fn get_conversation_item(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        item_id: &str,
    ) -> Result<Option<ConversationItemRecord>, StoreError> {
        let table = self
            .tables
            .items
            .as_deref()
            .ok_or_else(|| StoreError::Unavailable("items table not configured".to_owned()))?;

        let sql = format!(
            "SELECT item_id, tenant_id, owner_issuer, owner_subject, conversation_id, item_data, created_at, position \
             FROM {table} \
             WHERE item_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ? AND conversation_id = ?"
        );

        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(item_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        row.map(|r| row_to_conversation_item_record(&r)).transpose()
    }

    async fn delete_conversation_item(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        item_id: &str,
    ) -> Result<bool, StoreError> {
        let table = self
            .tables
            .items
            .as_deref()
            .ok_or_else(|| StoreError::Unavailable("items table not configured".to_owned()))?;

        let sql = format!(
            "DELETE FROM {table} WHERE item_id = ? AND tenant_id = ? AND owner_issuer = ? \
             AND owner_subject = ? AND conversation_id = ?"
        );

        let result = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(item_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .execute(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        Ok(result.rows_affected() > 0)
    }

    async fn conversation_item_position(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        item_id: &str,
    ) -> Result<Option<i64>, StoreError> {
        let table = self
            .tables
            .items
            .as_deref()
            .ok_or_else(|| StoreError::Unavailable("items table not configured".to_owned()))?;

        let sql = format!(
            "SELECT position FROM {table} \
             WHERE item_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ? AND conversation_id = ?"
        );

        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(item_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        row.map(|r| r.try_get("position").map_err(|e| StoreError::Database(e.to_string())))
            .transpose()
    }

    async fn max_item_position(&self, owner: &StateOwner, conversation_id: &str) -> Result<i64, StoreError> {
        let table = self
            .tables
            .items
            .as_deref()
            .ok_or_else(|| StoreError::Unavailable("items table not configured".to_owned()))?;

        let sql = format!(
            "SELECT COALESCE(MAX(position), 0) AS max_pos \
             FROM {table} \
             WHERE tenant_id = ? AND owner_issuer = ? AND owner_subject = ? AND conversation_id = ?"
        );

        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .fetch_one(&self.pool)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        row.try_get("max_pos").map_err(|e| StoreError::Database(e.to_string()))
    }

    async fn conversation_history(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
    ) -> Result<Option<Vec<serde_json::Value>>, StoreError> {
        self.conversation_history_within(owner, conversation_id).await
    }

    async fn create_items_and_sync_messages(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        items: &[ConversationItemRecord],
    ) -> Result<(), StoreError> {
        self.create_items_and_sync_messages_with_limit(owner, conversation_id, items, None)
            .await
    }

    async fn create_items_and_sync_messages_bounded(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        items: &[ConversationItemRecord],
        max_append_charge_bytes: usize,
    ) -> Result<(), StoreError> {
        self.create_items_and_sync_messages_with_limit(owner, conversation_id, items, Some(max_append_charge_bytes))
            .await
    }

    async fn delete_item_and_sync_messages(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        item_id: &str,
    ) -> Result<bool, StoreError> {
        Ok(self
            .delete_item_and_get_conversation(owner, conversation_id, item_id)
            .await?
            .is_some())
    }

    async fn delete_item_and_get_conversation(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        item_id: &str,
    ) -> Result<Option<ConversationSnapshot>, StoreError> {
        let items_table = self
            .tables
            .items
            .as_deref()
            .ok_or_else(|| StoreError::Unavailable("items table not configured".to_owned()))?;
        let conv_table = &self.tables.conversations;

        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        let sql = format!(
            "SELECT conversation_id, created_at, metadata FROM {conv_table} WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?"
        );
        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?
            .ok_or(StoreError::NotFound)?;
        let metadata: String = row
            .try_get("metadata")
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let snapshot = ConversationSnapshot {
            conversation_id: row
                .try_get("conversation_id")
                .map_err(|e| StoreError::Database(e.to_string()))?,
            created_at: row
                .try_get("created_at")
                .map_err(|e| StoreError::Database(e.to_string()))?,
            metadata: serde_json::from_str(&metadata).map_err(|e| StoreError::Serialization(e.to_string()))?,
        };
        let deleted =
            sqlite_delete_item_and_sync(&mut tx, items_table, conv_table, owner, conversation_id, item_id).await?;

        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(deleted.then_some(snapshot))
    }
}

#[expect(
    clippy::multiple_inherent_impl,
    reason = "transactional cache helpers sit beside their trait implementation"
)]
impl SqliteResponseStore {
    /// Preflight and reconstruct a conversation in one stable read transaction.
    /// The size-only query runs before any JSON column is returned to the process.
    #[expect(
        clippy::too_many_lines,
        reason = "one read transaction keeps the size preflight and reconstruction on the same snapshot"
    )]
    async fn conversation_record_within(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        max_bytes: usize,
    ) -> Result<Option<ConversationRecord>, StoreError> {
        // `usize::MAX` is used by unbudgeted callers to request reconstruction
        // without an effective size ceiling. SQLite lengths are signed 64-bit
        // values, so saturating preserves that meaning.
        let limit = i64::try_from(max_bytes).unwrap_or(i64::MAX);
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let (message_bytes, item_bytes, item_exists) = if let Some(table) = self.tables.items.as_deref() {
            let item_scope = "i.conversation_id = c.conversation_id AND i.tenant_id = c.tenant_id \
                 AND i.owner_issuer = c.owner_issuer AND i.owner_subject = c.owner_subject";
            (
                format!(
                    "CASE WHEN substr(c.messages, 1, 19) = '{{\"legacy_messages\":' \
                       THEN length(CAST(c.messages AS BLOB)) - 20 \
                       WHEN EXISTS (SELECT 1 FROM {table} i WHERE {item_scope}) THEN 0 \
                       ELSE length(CAST(c.messages AS BLOB)) END"
                ),
                format!(
                    "COALESCE((SELECT SUM(length(CAST(i.item_data AS BLOB))) FROM {table} i \
                       WHERE {item_scope}), 0)"
                ),
                format!("EXISTS (SELECT 1 FROM {table} i WHERE {item_scope})"),
            )
        } else {
            (
                "CASE WHEN substr(c.messages, 1, 19) = '{\"legacy_messages\":' \
                   THEN length(CAST(c.messages AS BLOB)) - 20 \
                   ELSE length(CAST(c.messages AS BLOB)) END"
                    .to_owned(),
                "0".to_owned(),
                "0".to_owned(),
            )
        };
        let raw_size = format!("length(CAST(c.metadata AS BLOB)) + ({message_bytes}) + ({item_bytes})");
        let size_sql = format!(
            "SELECT ({raw_size}) <= ? AS within_limit FROM {} c \
             WHERE c.conversation_id = ? AND c.tenant_id = ? \
               AND c.owner_issuer = ? AND c.owner_subject = ?",
            self.tables.conversations
        );
        let size_row = sqlx::query(AssertSqlSafe(size_sql.as_str()))
            .bind(limit)
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let Some(size_row) = size_row else {
            return Ok(None);
        };
        let fits: bool = size_row
            .try_get("within_limit")
            .map_err(|e| StoreError::Database(e.to_string()))?;
        if !fits {
            return Err(StoreError::PayloadTooLarge);
        }

        // Item rows supersede the old snapshot except for an explicitly wrapped
        // legacy prefix. Project stale snapshots away before transferring them.
        let messages_projection = if self.tables.items.is_some() {
            format!(
                "CASE WHEN {item_exists} AND substr(c.messages, 1, 19) <> '{{\"legacy_messages\":' \
                 THEN '[]' ELSE c.messages END"
            )
        } else {
            "c.messages".to_owned()
        };
        let record_sql = format!(
            "SELECT c.conversation_id, c.tenant_id, c.owner_issuer, c.owner_subject, c.created_at, \
                    c.metadata, ({messages_projection}) AS messages \
             FROM {} c WHERE c.conversation_id = ? AND c.tenant_id = ? \
               AND c.owner_issuer = ? AND c.owner_subject = ?",
            self.tables.conversations
        );
        let row = sqlx::query(AssertSqlSafe(record_sql.as_str()))
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let Some(row) = row else {
            return Ok(None);
        };
        let mut record = row_to_conversation_record(&row)?;
        let mut item_rows = Vec::new();
        if let Some(table) = self.tables.items.as_deref() {
            let items_sql = format!(
                "SELECT item_data FROM {table} WHERE conversation_id = ? AND tenant_id = ? \
                 AND owner_issuer = ? AND owner_subject = ? ORDER BY position ASC, item_id ASC"
            );
            let mut rows = sqlx::query_scalar::<_, String>(AssertSqlSafe(items_sql.as_str()))
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .fetch(&mut *tx);
            while let Some(json) = rows.try_next().await.map_err(|e| StoreError::Database(e.to_string()))? {
                item_rows.push(serde_json::from_str(&json).map_err(|e| StoreError::Serialization(e.to_string()))?);
            }
        }
        record.messages = serde_json::Value::Array(super::reconstruct_conversation_history(record.messages, item_rows));
        if !json_values_fit(&[&record.metadata, &record.messages], max_bytes) {
            return Err(StoreError::PayloadTooLarge);
        }
        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(Some(record))
    }

    /// Reconstruct history after a byte-and-structure preflight. The database
    /// query bounds the total raw JSON before transferring columns; each JSON
    /// value is scanned before deserialization.
    #[expect(
        clippy::too_many_lines,
        reason = "one read transaction keeps charge preflight and reconstruction on the same snapshot"
    )]
    #[cfg_attr(
        feature = "sqlite",
        expect(
            clippy::large_stack_frames,
            reason = "the async_trait boundary boxes this single-snapshot reconstruction future"
        )
    )]
    async fn conversation_record_budgeted(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        max_charge_bytes: usize,
    ) -> Result<Option<BudgetedRecord<ConversationRecord>>, StoreError> {
        let id_charge = json_values_charge(std::iter::empty(), &[conversation_id], max_charge_bytes)?;
        let remaining = max_charge_bytes
            .checked_sub(id_charge)
            .ok_or(StoreError::PayloadTooLarge)?;
        let raw_limit = remaining / praxis_ai_store::RETAINED_JSON_BYTE_MULTIPLIER;
        let limit = i64::try_from(raw_limit).unwrap_or(i64::MAX);
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let (message_bytes, item_bytes, item_exists) = if let Some(table) = self.tables.items.as_deref() {
            let item_scope = "i.conversation_id = c.conversation_id AND i.tenant_id = c.tenant_id \
                 AND i.owner_issuer = c.owner_issuer AND i.owner_subject = c.owner_subject";
            (
                format!(
                    "CASE WHEN substr(c.messages, 1, 19) = '{{\"legacy_messages\":' \
                       THEN length(CAST(c.messages AS BLOB)) \
                       WHEN EXISTS (SELECT 1 FROM {table} i WHERE {item_scope}) THEN 2 \
                       ELSE length(CAST(c.messages AS BLOB)) END"
                ),
                format!(
                    "COALESCE((SELECT SUM(length(CAST(i.item_data AS BLOB))) FROM {table} i \
                       WHERE {item_scope}), 0)"
                ),
                format!("EXISTS (SELECT 1 FROM {table} i WHERE {item_scope})"),
            )
        } else {
            (
                "length(CAST(c.messages AS BLOB))".to_owned(),
                "0".to_owned(),
                "0".to_owned(),
            )
        };
        let raw_size = format!("length(CAST(c.metadata AS BLOB)) + ({message_bytes}) + ({item_bytes})");
        let size_sql = format!(
            "SELECT ({raw_size}) <= ? AS within_limit FROM {} c \
             WHERE c.conversation_id = ? AND c.tenant_id = ? \
               AND c.owner_issuer = ? AND c.owner_subject = ?",
            self.tables.conversations
        );
        let size_row = sqlx::query(AssertSqlSafe(size_sql.as_str()))
            .bind(limit)
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let Some(size_row) = size_row else {
            return Ok(None);
        };
        let fits: bool = size_row
            .try_get("within_limit")
            .map_err(|e| StoreError::Database(e.to_string()))?;
        if !fits {
            return Err(StoreError::PayloadTooLarge);
        }

        let messages_projection = if self.tables.items.is_some() {
            format!(
                "CASE WHEN {item_exists} AND substr(c.messages, 1, 19) <> '{{\"legacy_messages\":' \
                 THEN '[]' ELSE c.messages END"
            )
        } else {
            "c.messages".to_owned()
        };
        let record_sql = format!(
            "SELECT c.conversation_id, c.tenant_id, c.owner_issuer, c.owner_subject, c.created_at, \
                    c.metadata, ({messages_projection}) AS messages \
             FROM {} c WHERE c.conversation_id = ? AND c.tenant_id = ? \
               AND c.owner_issuer = ? AND c.owner_subject = ?",
            self.tables.conversations
        );
        let row = sqlx::query(AssertSqlSafe(record_sql.as_str()))
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let Some(row) = row else {
            return Ok(None);
        };
        let metadata_json: String = row
            .try_get("metadata")
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let messages_json: String = row
            .try_get("messages")
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let mut charge = id_charge;
        let metadata_charge = json_payload_charge(metadata_json.as_bytes(), max_charge_bytes - charge)?;
        charge = charge.checked_add(metadata_charge).ok_or(StoreError::PayloadTooLarge)?;
        let messages_charge = json_payload_charge(messages_json.as_bytes(), max_charge_bytes - charge)?;
        charge = charge.checked_add(messages_charge).ok_or(StoreError::PayloadTooLarge)?;
        let metadata = serde_json::from_str(&metadata_json).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let snapshot: serde_json::Value =
            serde_json::from_str(&messages_json).map_err(|e| StoreError::Serialization(e.to_string()))?;

        let mut item_rows = Vec::new();
        if let Some(table) = self.tables.items.as_deref() {
            let items_sql = format!(
                "SELECT item_data FROM {table} WHERE conversation_id = ? AND tenant_id = ? \
                 AND owner_issuer = ? AND owner_subject = ? ORDER BY position ASC, item_id ASC"
            );
            let mut rows = sqlx::query_scalar::<_, String>(AssertSqlSafe(items_sql.as_str()))
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .fetch(&mut *tx);
            while let Some(json) = rows.try_next().await.map_err(|e| StoreError::Database(e.to_string()))? {
                let row_charge = json_payload_charge(json.as_bytes(), max_charge_bytes - charge)?;
                charge = charge.checked_add(row_charge).ok_or(StoreError::PayloadTooLarge)?;
                item_rows.push(serde_json::from_str(&json).map_err(|e| StoreError::Serialization(e.to_string()))?);
            }
        }
        let item_count = item_rows.len();
        let legacy_count = snapshot
            .get("legacy_messages")
            .and_then(serde_json::Value::as_array)
            .map_or(0, Vec::len);
        let extra_commas = if item_count == 0 {
            0
        } else if legacy_count == 0 {
            item_count.saturating_sub(1)
        } else {
            item_count
        };
        charge = charge
            .checked_add(retained_charge(extra_commas, 0).ok_or(StoreError::PayloadTooLarge)?)
            .filter(|value| *value <= max_charge_bytes)
            .ok_or(StoreError::PayloadTooLarge)?;
        let messages = serde_json::Value::Array(super::reconstruct_conversation_history(snapshot, item_rows));
        let record = ConversationRecord {
            conversation_id: row
                .try_get("conversation_id")
                .map_err(|e| StoreError::Database(e.to_string()))?,
            owner: row_to_owner(&row)?,
            created_at: row
                .try_get("created_at")
                .map_err(|e| StoreError::Database(e.to_string()))?,
            metadata,
            messages,
        };
        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(Some(BudgetedRecord {
            record,
            charge_bytes: charge,
        }))
    }

    /// Reconstruct a conversation's full history (legacy prefix + item rows).
    #[expect(
        clippy::too_many_lines,
        reason = "linear history reconstruction reads item rows and the legacy prefix in one snapshot"
    )]
    async fn conversation_history_within(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
    ) -> Result<Option<Vec<serde_json::Value>>, StoreError> {
        let Some(table) = self.tables.items.as_deref() else {
            return Ok(self
                .get_conversation_record(owner, conversation_id)
                .await?
                .map(|record| super::reconstruct_conversation_history(record.messages, Vec::new())));
        };
        let mut tx = self
            .pool
            .begin()
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let exists_sql = format!(
            "SELECT 1 FROM {} WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.conversations
        );
        let exists = sqlx::query(AssertSqlSafe(exists_sql.as_str()))
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        if exists.is_none() {
            return Ok(None);
        }
        let select_sql = format!(
            "SELECT item_data FROM {table} WHERE conversation_id = ? AND tenant_id = ? \
             AND owner_issuer = ? AND owner_subject = ? ORDER BY position ASC, item_id ASC"
        );
        #[cfg(not(test))]
        let mut history = Vec::new();
        // The test wrapper observes ownership of the actual decoded prefix.
        #[cfg(test)]
        let history = tests::ReadHistory::new();
        {
            let mut rows = sqlx::query_scalar::<_, String>(AssertSqlSafe(select_sql.as_str()))
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .fetch(&mut *tx);
            while let Some(json) = rows.try_next().await.map_err(|e| StoreError::Database(e.to_string()))? {
                history.push(serde_json::from_str(&json).map_err(|e| StoreError::Serialization(e.to_string()))?);
                #[cfg(test)]
                if let Some(probe) = &self.history_read_probe {
                    probe.after_row(&history).await;
                }
            }
        }
        #[cfg(test)]
        let mut history = history.into_inner();
        let projection = if history.is_empty() {
            "messages"
        } else {
            "CASE WHEN substr(messages, 1, 19) = '{\"legacy_messages\":' THEN messages ELSE '[]' END"
        };
        let legacy_sql = format!(
            "SELECT {projection} FROM {} WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            self.tables.conversations
        );
        let json = sqlx::query_scalar::<_, String>(AssertSqlSafe(legacy_sql.as_str()))
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_one(&mut *tx)
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;
        let snapshot = serde_json::from_str(&json).map_err(|e| StoreError::Serialization(e.to_string()))?;
        history = super::reconstruct_conversation_history(snapshot, history);
        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(Some(history))
    }

    /// Append items and migrate a cache-only legacy prefix in one transaction.
    #[expect(
        clippy::too_many_lines,
        reason = "parent check and bounded append share one SQLite transaction"
    )]
    async fn create_items_and_sync_messages_with_limit(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        items: &[ConversationItemRecord],
        max_append_charge_bytes: Option<usize>,
    ) -> Result<(), StoreError> {
        require_matching_item_scope(owner, conversation_id, items)?;

        let items_table = self
            .tables
            .items
            .as_deref()
            .ok_or_else(|| StoreError::Unavailable("items table not configured".to_owned()))?;
        let conv_table = &self.tables.conversations;

        let mut tx = self
            .pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        sqlite_require_conversation(&mut tx, conv_table, owner, conversation_id).await?;
        if items.is_empty() {
            tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
            return Ok(());
        }

        sqlite_create_items_and_sync(
            &mut tx,
            items_table,
            conv_table,
            owner,
            conversation_id,
            items,
            max_append_charge_bytes,
        )
        .await?;

        tx.commit().await.map_err(|e| StoreError::Database(e.to_string()))?;
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// Transactional Helpers
// -----------------------------------------------------------------------------

/// Check existence after `BEGIN IMMEDIATE` so a concurrent delete cannot pass
/// the check and commit before the item mutation.
async fn sqlite_require_conversation(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    conv_table: &str,
    owner: &StateOwner,
    conversation_id: &str,
) -> Result<(), StoreError> {
    let sql = format!(
        "SELECT 1 FROM {conv_table} \
         WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?"
    );
    let row = sqlx::query(AssertSqlSafe(sql.as_str()))
        .bind(conversation_id)
        .bind(owner.tenant_id())
        .bind(owner.issuer())
        .bind(owner.subject())
        .fetch_optional(&mut **tx)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    if row.is_none() {
        return Err(StoreError::NotFound);
    }
    Ok(())
}

/// Body of [`SqliteResponseStore::create_items_and_sync_messages`].
///
/// Runs inside a `BEGIN IMMEDIATE` transaction managed by the caller.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "transactional helper that threads table names and scope identifiers"
)]
async fn sqlite_create_items_and_sync(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    items_table: &str,
    conv_table: &str,
    owner: &StateOwner,
    conversation_id: &str,
    items: &[ConversationItemRecord],
    max_append_charge_bytes: Option<usize>,
) -> Result<(), StoreError> {
    let remaining_budget = max_append_charge_bytes
        .map(|maximum| {
            let append_charge = super::conversation_append_charge(conversation_id, items, maximum)?;
            maximum.checked_sub(append_charge).ok_or(StoreError::PayloadTooLarge)
        })
        .transpose()?;
    let max_legacy_json_bytes = remaining_budget.map_or(usize::MAX, |remaining| {
        remaining / praxis_ai_store::RETAINED_JSON_BYTE_MULTIPLIER
    });
    let max_legacy_json_bytes = i64::try_from(max_legacy_json_bytes).unwrap_or(i64::MAX);
    let scope_sql = format!(
        "SELECT CASE WHEN EXISTS (SELECT 1 FROM {items_table} \
         WHERE conversation_id = ?5 AND tenant_id = ?6 AND owner_issuer = ?7 AND owner_subject = ?8) \
         THEN NULL WHEN length(CAST(messages AS BLOB)) <= ?9 THEN messages ELSE NULL END AS cached, \
         CASE WHEN NOT EXISTS (SELECT 1 FROM {items_table} \
         WHERE conversation_id = ?5 AND tenant_id = ?6 AND owner_issuer = ?7 AND owner_subject = ?8) \
         AND messages IS NOT NULL AND length(CAST(messages AS BLOB)) > ?9 THEN 1 ELSE 0 END AS legacy_too_large \
         FROM {conv_table} WHERE conversation_id = ?1 AND tenant_id = ?2 \
         AND owner_issuer = ?3 AND owner_subject = ?4"
    );
    let writable = sqlx::query(AssertSqlSafe(scope_sql.as_str()))
        .bind(conversation_id)
        .bind(owner.tenant_id())
        .bind(owner.issuer())
        .bind(owner.subject())
        .bind(conversation_id)
        .bind(owner.tenant_id())
        .bind(owner.issuer())
        .bind(owner.subject())
        .bind(max_legacy_json_bytes)
        .fetch_optional(&mut **tx)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let writable = writable.ok_or_else(|| StoreError::Database("conversation missing".to_owned()))?;
    let legacy_too_large: i64 = writable
        .try_get("legacy_too_large")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    if legacy_too_large != 0 {
        return Err(StoreError::PayloadTooLarge);
    }
    let cached: Option<String> = writable
        .try_get("cached")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    if let Some(json) = cached {
        if let Some(remaining) = remaining_budget {
            let cache_charge = json_payload_charge(json.as_bytes(), remaining)?;
            let remaining = remaining.checked_sub(cache_charge).ok_or(StoreError::PayloadTooLarge)?;
            // The first append wraps a cache-only array as an explicit legacy
            // prefix. Reserve that small wrapper when the raw value is an array;
            // its contents are scanned before any Value tree is constructed.
            if json.trim_start().starts_with('[') {
                let wrapper_charge = retained_charge(20, 2).ok_or(StoreError::PayloadTooLarge)?;
                if wrapper_charge > remaining {
                    return Err(StoreError::PayloadTooLarge);
                }
            }
        }
        let cached: serde_json::Value =
            serde_json::from_str(&json).map_err(|e| StoreError::Serialization(e.to_string()))?;
        if cached.as_array().is_some_and(|messages| !messages.is_empty()) {
            // The first append is the only mutation that copies a legacy prefix.
            let prefix = serde_json::to_string(&serde_json::json!({"legacy_messages": cached}))
                .map_err(|e| StoreError::Serialization(e.to_string()))?;
            let sql = format!(
                "UPDATE {conv_table} SET messages = ? WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?"
            );
            sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(prefix)
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .execute(&mut **tx)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?;
        } else if !cached.is_null()
            && !cached.is_array()
            && !cached.get("legacy_messages").is_some_and(serde_json::Value::is_array)
        {
            return Err(StoreError::Serialization(
                "invalid legacy conversation history".to_owned(),
            ));
        }
    }

    let max_sql = format!(
        "SELECT COALESCE(MAX(position), 0) AS max_pos \
         FROM {items_table} \
         WHERE tenant_id = ? AND owner_issuer = ? AND owner_subject = ? AND conversation_id = ?"
    );
    let max_row = sqlx::query(AssertSqlSafe(max_sql.as_str()))
        .bind(owner.tenant_id())
        .bind(owner.issuer())
        .bind(owner.subject())
        .bind(conversation_id)
        .fetch_one(&mut **tx)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let max_pos: i64 = max_row
        .try_get("max_pos")
        .map_err(|e| StoreError::Database(e.to_string()))?;

    let insert_sql = format!(
        "INSERT INTO {items_table} \
         (item_id, tenant_id, owner_issuer, owner_subject, conversation_id, item_data, created_at, position) \
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
    );
    for (i, item) in items.iter().enumerate() {
        let offset = i64::try_from(i).unwrap_or(i64::MAX);
        let position = max_pos.saturating_add(1).saturating_add(offset);
        let item_data = serde_json::to_string(&item.item_data).map_err(|e| StoreError::Serialization(e.to_string()))?;

        sqlx::query(AssertSqlSafe(insert_sql.as_str()))
            .bind(&item.item_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .bind(&item_data)
            .bind(item.created_at)
            .bind(position)
            .execute(&mut **tx)
            .await
            .map_err(|error| {
                // This table's primary key is the owner-scoped item ID. Position
                // conflicts use a separate unique index and remain database errors.
                if error
                    .as_database_error()
                    .is_some_and(|database| database.code().as_deref() == Some(SQLITE_CONSTRAINT_PRIMARYKEY))
                {
                    StoreError::InvalidInput(format!("conversation item '{}' already exists", item.item_id))
                } else {
                    StoreError::Database(error.to_string())
                }
            })?;
    }

    sqlite_invalidate_messages(tx, conv_table, owner, conversation_id).await
}

/// Body of [`SqliteResponseStore::delete_item_and_sync_messages`].
#[expect(
    clippy::too_many_arguments,
    reason = "transactional helper that threads table names and scope identifiers"
)]
async fn sqlite_delete_item_and_sync(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    items_table: &str,
    conv_table: &str,
    owner: &StateOwner,
    conversation_id: &str,
    item_id: &str,
) -> Result<bool, StoreError> {
    let delete_sql = format!(
        "DELETE FROM {items_table} WHERE item_id = ? AND tenant_id = ? AND owner_issuer = ? \
         AND owner_subject = ? AND conversation_id = ?"
    );
    let result = sqlx::query(AssertSqlSafe(delete_sql.as_str()))
        .bind(item_id)
        .bind(owner.tenant_id())
        .bind(owner.issuer())
        .bind(owner.subject())
        .bind(conversation_id)
        .execute(&mut **tx)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;

    if result.rows_affected() == 0 {
        return Ok(false);
    }

    sqlite_invalidate_messages(tx, conv_table, owner, conversation_id).await?;
    Ok(true)
}

/// Clear a stale array in the mutation transaction, including after the last
/// item is deleted so old cached rows cannot reappear. The caller checked the
/// parent under `BEGIN IMMEDIATE`; skip the write when the cache is already
/// empty or holds the preserved legacy prefix.
async fn sqlite_invalidate_messages(
    tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    conv_table: &str,
    owner: &StateOwner,
    conversation_id: &str,
) -> Result<(), StoreError> {
    let update_sql = format!(
        "UPDATE {conv_table} SET messages = '[]' \
         WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ? \
         AND (messages IS NULL OR (messages <> '[]' AND substr(messages, 1, 19) <> '{{\"legacy_messages\":'))"
    );
    sqlx::query(AssertSqlSafe(update_sql.as_str()))
        .bind(conversation_id)
        .bind(owner.tenant_id())
        .bind(owner.issuer())
        .bind(owner.subject())
        .execute(&mut **tx)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;

    Ok(())
}

// -----------------------------------------------------------------------------
// Row Conversion
// -----------------------------------------------------------------------------

/// Build the insert-if-absent SQL for recording pending approvals.
///
/// `ON CONFLICT DO NOTHING` guarantees a re-emit never resets `consumed_at` back
/// to outstanding, so an already-consumed approval can never be replayed.
fn pending_approval_insert_sql(responses_table: &str) -> String {
    let table = pending_approvals_table(responses_table);
    format!(
        "INSERT INTO {table} \
         (tenant_id, owner_issuer, owner_subject, response_id, approval_id, server_label, tool_name, arguments, \
         target_fingerprint, created_at, consumed_at) \
         SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ? \
         WHERE EXISTS (SELECT 1 FROM {responses_table} WHERE id = ? AND tenant_id = ? \
           AND owner_issuer = ? AND owner_subject = ?) \
         ON CONFLICT (response_id, approval_id) DO NOTHING"
    )
}

/// Build the insert-if-absent SQL for the durable SSE event log.
///
/// `WHERE EXISTS(... responses ... owner triple)` refuses to attach events to a
/// response the caller does not own, and `ON CONFLICT DO NOTHING` makes a
/// re-released chunk idempotent instead of a duplicate-key error.
fn events_insert_sql(responses_table: &str) -> String {
    let table = events_table(responses_table);
    format!(
        "INSERT INTO {table} \
         (tenant_id, owner_issuer, owner_subject, response_id, sequence_number, event_type, payload, \
         terminal, created_at) \
         SELECT ?, ?, ?, ?, ?, ?, ?, ?, ? \
         WHERE EXISTS (SELECT 1 FROM {responses_table} WHERE id = ? AND tenant_id = ? \
           AND owner_issuer = ? AND owner_subject = ?) \
         ON CONFLICT (response_id, sequence_number) DO NOTHING"
    )
}

/// Fixed-width, zero-padded decimal form of an event sequence number.
///
/// The event-log primary key stores `sequence_number` as TEXT because the key
/// column folding contract requires TEXT affinity. Zero-padding to the width of
/// `u64::MAX` (20 digits) makes lexical ordering identical to numeric ordering,
/// so `ORDER BY sequence_number` and a `sequence_number > ?` cursor are exact
/// without a per-row CAST.
fn pad_sequence(sequence_number: u64) -> String {
    format!("{sequence_number:020}")
}

/// Parse a stored padded sequence back into its numeric value.
fn parse_sequence(stored: &str) -> Result<u64, StoreError> {
    stored
        .parse::<u64>()
        .map_err(|e| StoreError::Database(format!("invalid stored sequence_number '{stored}': {e}")))
}

/// Turn an owner-filtered upsert no-op into a bounded, identity-free error.
fn require_owner_preserving_write(rows_affected: u64, resource: &str) -> Result<(), StoreError> {
    if rows_affected == 1 {
        Ok(())
    } else {
        tracing::warn!(resource, "resource id is already owned by another principal");
        Err(StoreError::Database(format!("{resource} id collision")))
    }
}

/// Require every transactional item to match its authorized parent scope.
fn require_matching_item_scope(
    owner: &StateOwner,
    conversation_id: &str,
    items: &[ConversationItemRecord],
) -> Result<(), StoreError> {
    if items
        .iter()
        .all(|item| &item.owner == owner && item.conversation_id == conversation_id)
    {
        Ok(())
    } else {
        Err(StoreError::InvalidInput(
            "conversation item scope does not match its parent".to_owned(),
        ))
    }
}

/// Convert a sqlx row to a [`PendingApprovalRecord`].
fn row_to_pending_approval_record(row: &sqlx::sqlite::SqliteRow) -> Result<PendingApprovalRecord, StoreError> {
    Ok(PendingApprovalRecord {
        approval_id: row
            .try_get("approval_id")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        server_label: row
            .try_get("server_label")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        tool_name: row
            .try_get("tool_name")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        arguments: row
            .try_get("arguments")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        target_fingerprint: row
            .try_get("target_fingerprint")
            .map_err(|e| StoreError::Database(e.to_string()))?,
    })
}

/// Convert a sqlx row to a [`ResponseRecord`].
fn row_to_response_record(row: &sqlx::sqlite::SqliteRow) -> Result<ResponseRecord, StoreError> {
    row_to_response_record_with_limit(row, None)
}

/// Decode a response row while enforcing the aggregate encoded and decoded limit.
fn row_to_response_record_bounded(
    row: &sqlx::sqlite::SqliteRow,
    max_bytes: usize,
) -> Result<ResponseRecord, StoreError> {
    row_to_response_record_with_limit(row, Some(max_bytes))
}

/// Decode a response row, charging each JSON column against the remaining
/// allowance and returning the total measured charge.
#[expect(
    clippy::too_many_lines,
    reason = "each JSON column is charged and decoded in sequence"
)]
fn row_to_response_record_budgeted(
    row: &sqlx::sqlite::SqliteRow,
    max_charge_bytes: usize,
) -> Result<BudgetedRecord<ResponseRecord>, StoreError> {
    let id: &str = row.try_get("id").map_err(|e| StoreError::Database(e.to_string()))?;
    let model: &str = row.try_get("model").map_err(|e| StoreError::Database(e.to_string()))?;
    let mut remaining = max_charge_bytes
        .checked_sub(json_values_charge(std::iter::empty(), &[id, model], max_charge_bytes)?)
        .ok_or(StoreError::PayloadTooLarge)?;
    let response_object_json: Vec<u8> = row
        .try_get("response_object")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let input_json: Vec<u8> = row.try_get("input").map_err(|e| StoreError::Database(e.to_string()))?;
    let messages_json: Vec<u8> = row
        .try_get("messages")
        .map_err(|e| StoreError::Database(e.to_string()))?;

    let (response_object, charge) = decode_budgeted(&response_object_json, remaining)?;
    remaining = remaining.checked_sub(charge).ok_or(StoreError::PayloadTooLarge)?;
    let (input, charge) = decode_budgeted(&input_json, remaining)?;
    remaining = remaining.checked_sub(charge).ok_or(StoreError::PayloadTooLarge)?;
    let (messages, charge) = decode_budgeted(&messages_json, remaining)?;
    remaining = remaining.checked_sub(charge).ok_or(StoreError::PayloadTooLarge)?;

    Ok(BudgetedRecord {
        record: ResponseRecord {
            id: id.to_owned(),
            owner: row_to_owner(row)?,
            created_at: row
                .try_get("created_at")
                .map_err(|e| StoreError::Database(e.to_string()))?,
            model: model.to_owned(),
            response_object,
            input,
            messages,
        },
        charge_bytes: max_charge_bytes - remaining,
    })
}

/// Convert a response row, optionally applying a bounded decode to its JSON columns.
#[expect(
    clippy::too_many_lines,
    reason = "reads three stored columns and constructs one record"
)]
fn row_to_response_record_with_limit(
    row: &sqlx::sqlite::SqliteRow,
    max_bytes: Option<usize>,
) -> Result<ResponseRecord, StoreError> {
    let model: &str = row.try_get("model").map_err(|e| StoreError::Database(e.to_string()))?;
    let response_object_json: Vec<u8> = row
        .try_get("response_object")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let input_json: Vec<u8> = row.try_get("input").map_err(|e| StoreError::Database(e.to_string()))?;
    let messages_json: Vec<u8> = row
        .try_get("messages")
        .map_err(|e| StoreError::Database(e.to_string()))?;

    let (response_object, input, messages) = if let Some(max_bytes) = max_bytes {
        let mut remaining = max_bytes.checked_sub(model.len()).ok_or(StoreError::PayloadTooLarge)?;
        let mut bounded = |stored: &[u8]| {
            let (value, bytes) = decode_bounded(stored, remaining)?;
            remaining -= bytes;
            Ok::<_, StoreError>(value)
        };
        (
            bounded(&response_object_json)?,
            bounded(&input_json)?,
            bounded(&messages_json)?,
        )
    } else {
        (
            decode(&response_object_json)?,
            decode(&input_json)?,
            decode(&messages_json)?,
        )
    };

    Ok(ResponseRecord {
        id: row.try_get("id").map_err(|e| StoreError::Database(e.to_string()))?,
        owner: row_to_owner(row)?,
        created_at: row
            .try_get("created_at")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        model: model.to_owned(),
        response_object,
        input,
        messages,
    })
}

/// Convert a sqlx row to a [`ResponseEventRecord`].
fn row_to_event_record(row: &sqlx::sqlite::SqliteRow) -> Result<ResponseEventRecord, StoreError> {
    let payload_bytes: Vec<u8> = row
        .try_get("payload")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let sequence_number: String = row
        .try_get("sequence_number")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let terminal: i64 = row
        .try_get("terminal")
        .map_err(|e| StoreError::Database(e.to_string()))?;

    Ok(ResponseEventRecord {
        response_id: row
            .try_get("response_id")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        owner: row_to_owner(row)?,
        sequence_number: parse_sequence(&sequence_number)?,
        event_type: row
            .try_get("event_type")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        payload: decode_bytes(payload_bytes)?,
        terminal: terminal != 0,
        created_at: row
            .try_get("created_at")
            .map_err(|e| StoreError::Database(e.to_string()))?,
    })
}

/// Convert a sqlx row to a [`ConversationItemRecord`].
fn row_to_conversation_item_record(row: &sqlx::sqlite::SqliteRow) -> Result<ConversationItemRecord, StoreError> {
    let item_data_json: String = row
        .try_get("item_data")
        .map_err(|e| StoreError::Database(e.to_string()))?;

    Ok(ConversationItemRecord {
        item_id: row
            .try_get("item_id")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        owner: row_to_owner(row)?,
        conversation_id: row
            .try_get("conversation_id")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        item_data: serde_json::from_str(&item_data_json).map_err(|e| StoreError::Serialization(e.to_string()))?,
        created_at: row
            .try_get("created_at")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        position: row
            .try_get("position")
            .map_err(|e| StoreError::Database(e.to_string()))?,
    })
}

/// Convert a sqlx row to a [`ConversationRecord`].
fn row_to_conversation_record(row: &sqlx::sqlite::SqliteRow) -> Result<ConversationRecord, StoreError> {
    let messages_json: String = row
        .try_get("messages")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let metadata_json: String = row
        .try_get("metadata")
        .map_err(|e| StoreError::Database(e.to_string()))?;

    Ok(ConversationRecord {
        conversation_id: row
            .try_get("conversation_id")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        owner: row_to_owner(row)?,
        created_at: row
            .try_get("created_at")
            .map_err(|e| StoreError::Database(e.to_string()))?,
        metadata: serde_json::from_str(&metadata_json).map_err(|e| StoreError::Serialization(e.to_string()))?,
        messages: serde_json::from_str(&messages_json).map_err(|e| StoreError::Serialization(e.to_string()))?,
    })
}

/// Decode and validate the immutable owner columns in a persisted row.
fn row_to_owner(row: &sqlx::sqlite::SqliteRow) -> Result<StateOwner, StoreError> {
    let tenant_id: String = row
        .try_get("tenant_id")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let issuer: String = row
        .try_get("owner_issuer")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let subject: String = row
        .try_get("owner_subject")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    StateOwner::from_trusted_parts(tenant_id, issuer, subject)
        .map_err(|e| StoreError::Database(format!("invalid persisted owner: {e}")))
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests")]
mod tests {
    use std::sync::{Arc, Mutex, Weak};

    use super::*;

    #[tokio::test]
    #[expect(clippy::too_many_lines, reason = "one cache-state matrix observes row updates")]
    async fn invalidation_updates_only_stale_or_null_caches() {
        let pool = SqlitePool::connect("sqlite::memory:").await.unwrap();
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
        let mut tx = pool.begin().await.unwrap();
        sqlx::query(
            "CREATE TEMP TABLE nullable_conversations AS SELECT 'c' AS conversation_id, \
             'tenant' AS tenant_id, 'issuer' AS owner_issuer, 'subject' AS owner_subject, \
             CAST(NULL AS TEXT) AS messages",
        )
        .execute(&mut *tx)
        .await
        .unwrap();

        for (cache, expected, writes) in [
            (None, "[]", 1),
            (Some("[]"), "[]", 0),
            (Some("{\"legacy_messages\":[]}"), "{\"legacy_messages\":[]}", 0),
            (Some("[1]"), "[]", 1),
        ] {
            sqlx::query(
                "UPDATE nullable_conversations SET messages = ? \
                 WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            )
            .bind(cache)
            .bind("c")
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&mut *tx)
            .await
            .unwrap();
            sqlite_invalidate_messages(&mut tx, "nullable_conversations", &owner, "c")
                .await
                .unwrap();
            let changed: i64 = sqlx::query_scalar("SELECT changes()")
                .fetch_one(&mut *tx)
                .await
                .unwrap();
            assert_eq!(changed, writes, "cache: {cache:?}");
            let messages: Option<String> = sqlx::query_scalar(
                "SELECT messages FROM nullable_conversations \
                 WHERE conversation_id = ? AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            )
            .bind("c")
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_one(&mut *tx)
            .await
            .unwrap();
            assert_eq!(messages.as_deref(), Some(expected));
        }
    }

    #[tokio::test]
    async fn history_read_cancellation_releases_partial_progress() {
        tokio::time::timeout(std::time::Duration::from_secs(10), history_read_cleanup(true))
            .await
            .expect("cancelled history read must release its only connection");
    }

    #[tokio::test]
    async fn history_read_error_releases_partial_progress() {
        tokio::time::timeout(std::time::Duration::from_secs(10), history_read_cleanup(false))
            .await
            .expect("failed history read must release its only connection");
    }

    #[tokio::test]
    #[expect(clippy::too_many_lines, reason = "linear SQL mutation regression assertions")]
    async fn mutations_do_not_materialize_corrupt_history() {
        let store = SqliteResponseStore::new(
            "sqlite::memory:",
            "responses",
            "conversations",
            Some("items"),
            None,
            None,
        )
        .await
        .unwrap();
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
        store
            .upsert_conversation(&ConversationRecord {
                owner: owner.clone(),
                conversation_id: "c".into(),
                created_at: 1,
                metadata: serde_json::json!({}),
                messages: serde_json::json!([]),
            })
            .await
            .unwrap();
        let item = |id: &str| ConversationItemRecord {
            owner: owner.clone(),
            conversation_id: "c".into(),
            item_id: id.into(),
            created_at: 1,
            position: 0,
            item_data: serde_json::json!({"id": id}),
        };
        store
            .create_items_and_sync_messages(&owner, "c", &[item("old")])
            .await
            .unwrap();
        sqlx::query("UPDATE items SET item_data = ? WHERE item_id = 'old'")
            .bind("{broken-json")
            .execute(&store.pool)
            .await
            .unwrap();
        store
            .create_items_and_sync_messages(&owner, "c", &[item("new")])
            .await
            .unwrap();
        assert!(store.delete_item_and_sync_messages(&owner, "c", "new").await.unwrap());
        let raw: String = sqlx::query_scalar("SELECT item_data FROM items WHERE item_id = 'old'")
            .fetch_one(&store.pool)
            .await
            .unwrap();
        assert_eq!(raw, "{broken-json");
        assert_eq!(
            ConversationItemStore::get_conversation(&store, &owner, "c")
                .await
                .unwrap()
                .unwrap()
                .messages,
            serde_json::json!([])
        );
        assert!(store.conversation_history(&owner, "c").await.is_err());
        assert!(store.delete_item_and_sync_messages(&owner, "c", "old").await.unwrap());
        assert_eq!(store.conversation_history(&owner, "c").await.unwrap(), Some(vec![]));
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "linear two-connection snapshot and writer assertions"
    )]
    async fn file_history_snapshot_does_not_block_committing_writer() {
        let dir = tempfile::tempdir().unwrap();
        let url = format!("sqlite://{}?mode=rwc", dir.path().join("history.db").display());
        let store = SqliteResponseStore::new(&url, "responses", "conversations", Some("items"), None, None)
            .await
            .unwrap();
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
        store
            .upsert_conversation(&ConversationRecord {
                owner: owner.clone(),
                conversation_id: "c".into(),
                created_at: 1,
                metadata: serde_json::json!({}),
                messages: serde_json::json!([]),
            })
            .await
            .unwrap();
        let item = |id: &str| ConversationItemRecord {
            owner: owner.clone(),
            conversation_id: "c".into(),
            item_id: id.into(),
            created_at: 1,
            position: 0,
            item_data: serde_json::json!({"id": id}),
        };
        store
            .create_items_and_sync_messages(&owner, "c", &[item("old")])
            .await
            .unwrap();
        let mut reader = store.pool.begin().await.unwrap();
        let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM items WHERE conversation_id = 'c'")
            .fetch_one(&mut *reader)
            .await
            .unwrap();
        assert_eq!(count, 1, "reader establishes the old snapshot");
        let write = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            store.create_items_and_sync_messages(&owner, "c", &[item("new")]),
        )
        .await;
        let snapshot_count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM items WHERE conversation_id = 'c'")
            .fetch_one(&mut *reader)
            .await
            .unwrap();
        reader.commit().await.unwrap();
        assert!(
            write.is_ok(),
            "writer must commit while the snapshot reader is still active"
        );
        write.unwrap().unwrap();
        assert_eq!(snapshot_count, 1, "the reader retains its original snapshot");
        let mode: String = sqlx::query_scalar("PRAGMA journal_mode")
            .fetch_one(&store.pool)
            .await
            .unwrap();
        assert_eq!(mode, "wal", "file-backed stores must enable WAL");
        assert_eq!(
            store.conversation_history(&owner, "c").await.unwrap(),
            Some(vec![serde_json::json!({"id": "old"}), serde_json::json!({"id": "new"})]),
            "a subsequent history read includes the committed append"
        );
        store.pool.close().await;
    }

    #[tokio::test]
    async fn history_without_items_table_preserves_legacy_cache() {
        let store = SqliteResponseStore::new("sqlite::memory:", "responses", "conversations", None, None, None)
            .await
            .unwrap();
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
        let messages = serde_json::json!([{"role": "user", "content": "legacy"}]);
        store
            .upsert_conversation(&ConversationRecord {
                owner: owner.clone(),
                conversation_id: "legacy".into(),
                created_at: 1,
                metadata: serde_json::json!({}),
                messages: messages.clone(),
            })
            .await
            .unwrap();
        assert_eq!(
            store.conversation_history(&owner, "legacy").await.unwrap(),
            Some(messages.as_array().unwrap().clone())
        );
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "one fixture covers raw, compressed, and owner-scoped bounded reads"
    )]
    async fn bounded_response_read_rejects_raw_and_compressed_history() {
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
        let mut record = ResponseRecord {
            id: "resp_bounded".to_owned(),
            owner: owner.clone(),
            created_at: 1,
            model: "test".to_owned(),
            response_object: serde_json::json!({"status": "completed", "output": []}),
            input: serde_json::json!("hello"),
            messages: serde_json::json!([]),
        };
        let raw = SqliteResponseStore::new(
            "sqlite::memory:",
            "bounded_responses_raw",
            "bounded_conversations_raw",
            None,
            None,
            None,
        )
        .await
        .unwrap();
        raw.upsert_response(&record).await.unwrap();
        assert!(
            raw.get_response_bounded(&owner, &record.id, 4_096)
                .await
                .unwrap()
                .is_some()
        );

        record.messages = serde_json::json!([{"role": "assistant", "content": "x".repeat(16_384)}]);
        raw.upsert_response(&record).await.unwrap();
        assert!(
            matches!(
                raw.get_response_bounded(&owner, &record.id, 4_096).await,
                Err(StoreError::PayloadTooLarge)
            ),
            "oversized raw response messages must exceed the bounded read limit"
        );
        // An oversized invalid column still reports the size failure: SQL
        // excludes the blob before JSON decoding can inspect it.
        sqlx::query("UPDATE bounded_responses_raw SET messages = ? WHERE id = ?")
            .bind("not-json".repeat(2_048))
            .bind(&record.id)
            .execute(&raw.pool)
            .await
            .unwrap();
        assert!(
            matches!(
                raw.get_response_bounded(&owner, &record.id, 4_096).await,
                Err(StoreError::PayloadTooLarge)
            ),
            "oversized invalid raw messages must report the size limit before JSON decoding"
        );
        let other = StateOwner::from_trusted_parts("other", "issuer", "subject").unwrap();
        assert!(
            raw.get_response_bounded(&other, &record.id, 4_096)
                .await
                .unwrap()
                .is_none(),
            "bounded reads must not reveal another owner's record"
        );
        // The non-JSON model column also belongs to the fetched snapshot.
        sqlx::query("UPDATE bounded_responses_raw SET model = ?, messages = ? WHERE id = ?")
            .bind("m".repeat(16_384))
            .bind("[]")
            .bind(&record.id)
            .execute(&raw.pool)
            .await
            .unwrap();
        assert!(
            matches!(
                raw.get_response_bounded(&owner, &record.id, 4_096).await,
                Err(StoreError::PayloadTooLarge)
            ),
            "an oversized model column must count toward the raw response snapshot limit"
        );

        let codec = StoreCompressionConfig {
            algorithm: praxis_ai_store::CompressionAlgorithm::Zstd,
            level: None,
        };
        let compressed = SqliteResponseStore::new(
            "sqlite::memory:",
            "bounded_responses_zstd",
            "bounded_conversations_zstd",
            None,
            None,
            Some(&codec),
        )
        .await
        .unwrap();
        compressed.upsert_response(&record).await.unwrap();
        assert!(
            matches!(
                compressed.get_response_bounded(&owner, &record.id, 4_096).await,
                Err(StoreError::PayloadTooLarge)
            ),
            "a compressed response whose decoded payload exceeds the limit must be rejected"
        );

        let conversation = ConversationRecord {
            conversation_id: "conv_bounded".to_owned(),
            owner: owner.clone(),
            created_at: 1,
            metadata: serde_json::json!({}),
            messages: serde_json::json!([{"role": "assistant", "content": "x".repeat(16_384)}]),
        };
        raw.upsert_conversation(&conversation).await.unwrap();
        assert!(
            matches!(
                raw.get_conversation_bounded(&owner, &conversation.conversation_id, 4_096)
                    .await,
                Err(StoreError::PayloadTooLarge)
            ),
            "oversized raw conversation messages must exceed the bounded read limit"
        );
        sqlx::query("UPDATE bounded_conversations_raw SET messages = ? WHERE conversation_id = ?")
            .bind("not-json".repeat(2_048))
            .bind(&conversation.conversation_id)
            .execute(&raw.pool)
            .await
            .unwrap();
        assert!(
            matches!(
                raw.get_conversation_bounded(&owner, &conversation.conversation_id, 4_096)
                    .await,
                Err(StoreError::PayloadTooLarge)
            ),
            "oversized invalid snapshot JSON must fail the SQL size preflight before decoding"
        );
        sqlx::query("UPDATE bounded_conversations_raw SET metadata = ?, messages = '[]' WHERE conversation_id = ?")
            .bind("not-json".repeat(2_048))
            .bind(&conversation.conversation_id)
            .execute(&raw.pool)
            .await
            .unwrap();
        assert!(
            matches!(
                raw.get_conversation_bounded(&owner, &conversation.conversation_id, 4_096)
                    .await,
                Err(StoreError::PayloadTooLarge)
            ),
            "oversized metadata must fail the SQL size preflight before decoding"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "one bounded-read regression test covers item-row preflight, legacy-prefix reconstruction, and exact-fit admission"
    )]
    async fn bounded_conversation_preflights_item_rows_before_decoding_snapshot() {
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
        let store = SqliteResponseStore::new(
            "sqlite::memory:",
            "bounded_item_responses",
            "bounded_item_conversations",
            Some("bounded_conversation_items"),
            None,
            None,
        )
        .await
        .unwrap();
        let conversation = ConversationRecord {
            conversation_id: "conv_item_bounded".to_owned(),
            owner: owner.clone(),
            created_at: 1,
            metadata: serde_json::json!({}),
            messages: serde_json::json!([]),
        };
        store.upsert_conversation(&conversation).await.unwrap();
        sqlx::query(
            "UPDATE bounded_item_conversations SET metadata = 'not-json', messages = 'not-json' \
             WHERE conversation_id = ?",
        )
        .bind(&conversation.conversation_id)
        .execute(&store.pool)
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO bounded_conversation_items \
             (item_id, tenant_id, owner_issuer, owner_subject, conversation_id, item_data, created_at, position) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind("item_bounded")
        .bind(owner.tenant_id())
        .bind(owner.issuer())
        .bind(owner.subject())
        .bind(&conversation.conversation_id)
        .bind("not-json".repeat(2_048))
        .bind(1_i64)
        .bind(0_i64)
        .execute(&store.pool)
        .await
        .unwrap();

        assert!(
            matches!(
                store
                    .get_conversation_bounded(&owner, &conversation.conversation_id, 4_096)
                    .await,
                Err(StoreError::PayloadTooLarge)
            ),
            "oversized item rows must be rejected before malformed snapshot columns are decoded"
        );

        let metadata = serde_json::json!({"source": "legacy"});
        let prefix = serde_json::json!([{"role": "user", "content": "before"}]);
        let item = serde_json::json!({"type": "message", "role": "assistant", "content": "after"});
        let snapshot = serde_json::to_string(&serde_json::json!({"legacy_messages": prefix.clone()})).unwrap();
        sqlx::query("UPDATE bounded_item_conversations SET metadata = ?, messages = ? WHERE conversation_id = ?")
            .bind(serde_json::to_string(&metadata).unwrap())
            .bind(snapshot)
            .bind(&conversation.conversation_id)
            .execute(&store.pool)
            .await
            .unwrap();
        sqlx::query("UPDATE bounded_conversation_items SET item_data = ? WHERE item_id = 'item_bounded'")
            .bind(serde_json::to_string(&item).unwrap())
            .execute(&store.pool)
            .await
            .unwrap();

        let mut expected_messages = prefix.as_array().unwrap().clone();
        expected_messages.push(item);
        let expected_messages = serde_json::Value::Array(expected_messages);
        let exact_bytes =
            serde_json::to_vec(&metadata).unwrap().len() + serde_json::to_vec(&expected_messages).unwrap().len();
        let bounded = store
            .get_conversation_bounded(&owner, &conversation.conversation_id, exact_bytes)
            .await
            .unwrap()
            .expect("an exact-fit legacy prefix and item row must be admitted");
        assert_eq!(
            bounded.messages, expected_messages,
            "bounded reconstruction must preserve the legacy prefix and item row"
        );
        assert!(
            matches!(
                store
                    .get_conversation_bounded(&owner, &conversation.conversation_id, exact_bytes - 1)
                    .await,
                Err(StoreError::PayloadTooLarge)
            ),
            "one byte below the reconstructed message size must reject"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "compressed-row regression checks both encoded and decoded charges"
    )]
    async fn compressed_response_read_counts_model_with_decoded_json() {
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
        let codec = StoreCompressionConfig {
            algorithm: praxis_ai_store::CompressionAlgorithm::Zstd,
            level: None,
        };
        let store = SqliteResponseStore::new(
            "sqlite::memory:",
            "bounded_model_responses",
            "bounded_model_conversations",
            None,
            None,
            Some(&codec),
        )
        .await
        .unwrap();
        let record = ResponseRecord {
            id: "resp_bounded_model".to_owned(),
            owner: owner.clone(),
            created_at: 1,
            model: "m".repeat(3_900),
            response_object: serde_json::json!({"output": "x".repeat(512)}),
            input: serde_json::json!([]),
            messages: serde_json::json!([]),
        };
        store.upsert_response(&record).await.unwrap();
        let encoded_bytes: i64 = sqlx::query_scalar(
            "SELECT length(CAST(model AS BLOB)) + length(response_object) + length(input) + length(messages) \
             FROM bounded_model_responses WHERE id = ?",
        )
        .bind(&record.id)
        .fetch_one(&store.pool)
        .await
        .unwrap();
        assert!(encoded_bytes <= 4_096, "the encoded SQL row must pass its preflight");
        assert!(
            matches!(
                store.get_response_bounded(&owner, &record.id, 4_096).await,
                Err(StoreError::PayloadTooLarge)
            ),
            "the decoded JSON and model must share the same response limit"
        );
    }

    #[test]
    fn memory_url_short_form() {
        assert!(
            is_memory_database_url("sqlite::memory:"),
            "short-form memory URL should be detected"
        );
    }

    #[test]
    fn memory_url_slash_form() {
        assert!(
            is_memory_database_url("sqlite://:memory:"),
            "slash-form memory URL should be detected"
        );
    }

    #[test]
    fn memory_url_forms_with_query_parameters() {
        for url in [
            ":memory:",
            "sqlite://file::memory:",
            "sqlite://%3Amemory%3A",
            "sqlite::memory:?cache=shared",
            "sqlite://:memory:?cache=shared",
        ] {
            assert!(
                is_memory_database_url(url),
                "memory URL with query parameters should be detected: {url}"
            );
        }
    }

    #[test]
    fn memory_url_query_param() {
        assert!(
            is_memory_database_url("sqlite:///test.db?mode=memory"),
            "mode=memory query param should be detected"
        );
    }

    #[test]
    fn memory_url_query_param_not_first() {
        assert!(
            is_memory_database_url("sqlite:///test.db?cache=shared&mode=memory"),
            "mode=memory should be detected even when not the first query param"
        );
    }

    #[test]
    fn memory_url_whitespace_trimmed() {
        assert!(
            is_memory_database_url("  sqlite::memory:  "),
            "leading/trailing whitespace should be trimmed"
        );
    }

    #[test]
    fn file_url_is_not_memory() {
        assert!(
            !is_memory_database_url("sqlite:///path/to/db.sqlite"),
            "file-backed URL should not be detected as memory"
        );
    }

    #[test]
    fn file_url_with_mode_rwc_is_not_memory() {
        assert!(
            !is_memory_database_url("sqlite:///test.db?mode=rwc"),
            "mode=rwc should not be detected as memory"
        );
    }

    #[test]
    fn empty_url_is_not_memory() {
        assert!(
            !is_memory_database_url(""),
            "empty URL should not be detected as memory"
        );
    }

    #[test]
    fn empty_sqlite_path_and_relative_memdb_are_single_connection() {
        for url in [
            "sqlite://",
            "sqlite://?mode=rwc",
            "sqlite://private?vfs=memdb",
            "sqlite://%2F?vfs=memdb",
            "sqlite://%5C?vfs=memdb",
        ] {
            assert!(
                is_memory_database_url(url),
                "connection-private SQLite URL must pin one connection: {url}"
            );
        }
        for url in [
            "sqlite:///tmp/praxis-absolute-memdb?vfs=memdb",
            "sqlite://%5Cshared?vfs=memdb",
            r"sqlite://\shared?vfs=memdb",
        ] {
            assert!(
                !is_memory_database_url(url),
                "shared memdb names stay multi-connection: {url}"
            );
        }
    }

    #[test]
    fn vfs_query_uses_final_parameter_value() {
        assert!(
            !is_memory_database_url("sqlite:///tmp/disposable.db?vfs=memdb&vfs=unix"),
            "final vfs=unix must keep file-backed handling"
        );
        assert!(
            is_memory_database_url("sqlite://private?vfs=unix&vfs=memdb"),
            "final vfs=memdb on a relative name must stay single-connection"
        );
        assert!(
            !is_memory_database_url("sqlite:///tmp/shared?vfs=unix&vfs=memdb"),
            "final vfs=memdb on an absolute name stays multi-connection"
        );
    }

    // -------------------------------------------------------------------------
    // Test Utilities
    // -------------------------------------------------------------------------

    #[expect(
        clippy::too_many_lines,
        reason = "real SQL fixture, cancellation/error, and recovery assertions"
    )]
    async fn history_read_cleanup(cancel: bool) {
        let mut store = SqliteResponseStore::new(
            "sqlite::memory:",
            "responses",
            "conversations",
            Some("items"),
            None,
            None,
        )
        .await
        .unwrap();
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
        let legacy = serde_json::json!({"id": "legacy"});
        store
            .upsert_conversation(&ConversationRecord {
                owner: owner.clone(),
                conversation_id: "c".into(),
                created_at: 1,
                metadata: serde_json::json!({"keep": true}),
                messages: serde_json::json!([legacy]),
            })
            .await
            .unwrap();
        // 64 rows overflow SQLx's 50-row worker channel: the reader pauses after
        // one decoded row while the worker is parked on a full channel, so
        // cancellation and failure must unblock the worker before the rollback
        // can run. Three rows only ever exercised dropping buffered rows.
        let items: Vec<_> = (0..64)
            .map(|index| ConversationItemRecord {
                owner: owner.clone(),
                conversation_id: "c".into(),
                item_id: format!("item_{index:08}"),
                created_at: 1,
                position: 0,
                item_data: serde_json::json!({"id": index, "content": "x".repeat(64)}),
            })
            .collect();
        store.create_items_and_sync_messages(&owner, "c", &items).await.unwrap();
        if !cancel {
            sqlx::query(
                "UPDATE items SET item_data = '{broken-json' WHERE conversation_id = 'c' AND item_id = ? \
                 AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            )
            .bind(&items.get(1).unwrap().item_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&store.pool)
            .await
            .unwrap();
        }
        let before = read_snapshot(&store, &owner).await;
        interrupt_history_read(&mut store, &owner, &items.first().unwrap().item_data, cancel).await;
        let mut connection = store.pool.acquire().await.unwrap();
        sqlx::query("BEGIN")
            .execute(&mut *connection)
            .await
            .expect("cancel/error rolled back the old transaction");
        sqlx::query("ROLLBACK").execute(&mut *connection).await.unwrap();
        drop(connection);
        assert_eq!(
            read_snapshot(&store, &owner).await,
            before,
            "reads must preserve item bytes, positions, and legacy cache"
        );
        let stranger = StateOwner::from_trusted_parts("other-tenant", "issuer", "subject").unwrap();
        assert!(
            store.conversation_history(&stranger, "c").await.unwrap().is_none(),
            "a different tenant must not read the conversation history"
        );
        if !cancel {
            sqlx::query(
                "UPDATE items SET item_data = ? WHERE conversation_id = 'c' AND item_id = ? \
                 AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
            )
            .bind(serde_json::to_string(&items.get(1).unwrap().item_data).unwrap())
            .bind(&items.get(1).unwrap().item_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&store.pool)
            .await
            .unwrap();
        }
        let mut expected = Vec::with_capacity(items.len() + 1);
        expected.push(legacy);
        for item in &items {
            expected.push(item.item_data.clone());
        }
        assert_eq!(
            store.conversation_history(&owner, "c").await.unwrap(),
            Some(expected),
            "recovery preserves the complete legacy prefix and position/item-id ordering"
        );
        store.close().await;
    }

    #[expect(
        clippy::too_many_lines,
        reason = "linear checkpoint, cancellation, and ownership-release assertions"
    )]
    async fn interrupt_history_read(
        store: &mut SqliteResponseStore,
        owner: &StateOwner,
        expected: &serde_json::Value,
        cancel: bool,
    ) {
        let probe = Arc::new(HistoryReadProbe::default());
        store.history_read_probe = Some(Arc::clone(&probe));
        let mut read = Box::pin(store.conversation_history(owner, "c"));
        let early = tokio::select! {
            result = &mut read => Some(result),
            () = probe.reached.notified() => None,
        };
        assert!(
            early.is_none(),
            "reader completed before the decoded-prefix checkpoint: {early:?}"
        );
        {
            let prefix = probe
                .prefix
                .lock()
                .unwrap()
                .upgrade()
                .expect("reader owns the allocated prefix");
            let values = prefix.lock().unwrap();
            assert_eq!(values.len(), 1, "pause after a decoded row, not pool acquisition");
            assert_eq!(
                values.first(),
                Some(expected),
                "the prefix holds the first ordered item"
            );
            drop(values);
        }
        assert_eq!(store.pool.size(), 1, "the memory store pool has exactly one connection");
        assert_eq!(store.pool.num_idle(), 0, "reader holds the only lease");
        if cancel {
            drop(read);
        } else {
            probe.resume.notify_one();
            assert!(
                matches!(read.await, Err(StoreError::Serialization(_))),
                "corrupt second row must not return the valid prefix"
            );
        }
        assert!(
            probe.prefix.lock().unwrap().upgrade().is_none(),
            "the actual decoded vector and its payloads were dropped"
        );
        store.history_read_probe = None;
    }

    async fn read_snapshot(store: &SqliteResponseStore, owner: &StateOwner) -> (String, Vec<(String, i64, String)>) {
        let cache = sqlx::query_scalar(
            "SELECT messages FROM conversations WHERE conversation_id = 'c' \
             AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ?",
        )
        .bind(owner.tenant_id())
        .bind(owner.issuer())
        .bind(owner.subject())
        .fetch_one(&store.pool)
        .await
        .unwrap();
        let rows = sqlx::query_as(
            "SELECT item_id, position, item_data FROM items WHERE conversation_id = 'c' \
             AND tenant_id = ? AND owner_issuer = ? AND owner_subject = ? ORDER BY position, item_id",
        )
        .bind(owner.tenant_id())
        .bind(owner.issuer())
        .bind(owner.subject())
        .fetch_all(&store.pool)
        .await
        .unwrap();
        (cache, rows)
    }

    #[derive(Default)]
    pub(super) struct HistoryReadProbe {
        prefix: Mutex<Weak<Mutex<Vec<serde_json::Value>>>>,
        reached: tokio::sync::Notify,
        resume: tokio::sync::Notify,
    }

    impl HistoryReadProbe {
        pub(super) async fn after_row(&self, history: &ReadHistory) {
            if history.0.lock().unwrap().len() == 1 {
                *self.prefix.lock().unwrap() = Arc::downgrade(&history.0);
                self.reached.notify_one();
                self.resume.notified().await;
            }
        }
    }

    // Weak observes the allocation that owns the real decoded values, not a
    // detached drop sentinel. No guard is held while the reader is suspended.
    pub(super) struct ReadHistory(Arc<Mutex<Vec<serde_json::Value>>>);

    impl ReadHistory {
        pub(super) fn new() -> Self {
            Self(Arc::new(Mutex::new(Vec::new())))
        }

        pub(super) fn push(&self, item: serde_json::Value) {
            self.0.lock().unwrap().push(item);
        }

        pub(super) fn into_inner(self) -> Vec<serde_json::Value> {
            Arc::try_unwrap(self.0).unwrap().into_inner().unwrap()
        }
    }
}
