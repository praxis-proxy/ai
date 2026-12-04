// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! [`PostgresResponseStore`] — `PostgreSQL` backend for the response store.

use std::path::Path;

use async_trait::async_trait;
use futures::TryStreamExt as _;
use praxis_ai_store::{ConversationSnapshot, StateOwner};
use sqlx::{
    AssertSqlSafe, Row as _,
    postgres::{PgConnectOptions, PgPoolOptions, PgRow, PgSslMode},
};
use tracing::info;

use super::{
    BudgetedRecord, ConversationItemRecord, ConversationItemStore, ConversationRecord, EventLogStatus,
    PendingApprovalRecord, PoolConfig, ResponseCasOutcome, ResponseEventRecord, ResponseRecord, ResponseStore, SslMode,
    StoreError,
    compression::{StoreCompressionConfig, decode, decode_bounded, decode_budgeted, decode_bytes, run_blocking},
    json_payload_charge, json_values_charge, json_values_fit,
    pool::apply_pool_config,
    postgres_tls::PgTlsConfig,
    retained_charge,
    schemas::{
        ActualKeyColumn, ActualTable, ActualUniqueIndex, ExpectedTable, SCHEMA_VERSION, SchemaCheck, SqlDialect,
        TableNames, check_schema, ddl_error, events_table, expected_tables, generate_ddl, pending_approvals_table,
        pg_key_column_folding, schema_version_table, validate_postgres_identifiers,
    },
};

/// Map the SQL-free [`SslMode`] onto sqlx's [`PgSslMode`].
///
/// A free function rather than a `From` impl: both types are now foreign to this
/// crate, so the orphan rule forbids the trait impl.
pub fn to_pg_ssl_mode(mode: SslMode) -> PgSslMode {
    match mode {
        SslMode::Disable => PgSslMode::Disable,
        SslMode::Prefer => PgSslMode::Prefer,
        SslMode::Require => PgSslMode::Require,
        SslMode::VerifyCa => PgSslMode::VerifyCa,
        SslMode::VerifyFull => PgSslMode::VerifyFull,
    }
}

// -----------------------------------------------------------------------------
// PostgresResponseStore
// -----------------------------------------------------------------------------

/// PostgreSQL-backed response store.
///
/// Uses [`sqlx::PgPool`] for async connection pooling. Table names
/// are configurable per provider (e.g., `openai_responses`,
/// `google_interactions`) to isolate data per provider.
pub struct PostgresResponseStore {
    /// Connection pool.
    pool: sqlx::PgPool,
    #[cfg(test)]
    history_read_probe: Option<std::sync::Arc<tests::HistoryReadProbe>>,
    /// Configured table names.
    tables: TableNames,
    /// Payload compression codec applied on write.
    compression: StoreCompressionConfig,
    /// Connection URL, held only to redact it from runtime query errors.
    redact_url: String,
}

impl PostgresResponseStore {
    /// Create a new store and initialize the schema.
    ///
    /// The `database_url` is a `PostgreSQL` connection string
    /// (e.g., `"postgres://user:pass@host:5432/praxis"`).
    ///
    /// `responses_table` and `conversations_table` are the SQL
    /// table names to use. These come from the filter's YAML
    /// config (e.g., `openai_responses`).
    ///
    /// `items_table`, when provided, enables the conversation items
    /// table for storing individual conversation entries.
    /// Schema initialization and validation run in one transaction under
    /// a per-schema advisory lock, with a 30-second lock timeout.
    ///
    /// `tls` carries the TLS mode and certificate paths. `ssl_mode`
    /// always overrides any `sslmode` in the URL — explicitly when
    /// provided, or with the [`SslMode::VerifyFull`] default when
    /// omitted. Use [`SslMode::VerifyCa`] or [`SslMode::VerifyFull`]
    /// with `ssl_root_cert` to verify the server against a custom CA,
    /// and `ssl_client_cert`/`ssl_client_key` for mutual TLS.
    /// Certificate path existence is validated at connection time, not
    /// at construction. See [`PgTlsConfig`] for the certificate-
    /// authentication compliance profile.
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
        reason = "distinct connection, table-name, TLS, pool, and compression inputs are clearer passed explicitly than bundled"
    )]
    pub async fn new(
        database_url: &str,
        responses_table: &str,
        conversations_table: &str,
        items_table: Option<&str>,
        tls: &PgTlsConfig<'_>,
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
        validate_postgres_identifiers(&tables)?;
        let ddl = generate_ddl(&tables, SqlDialect::Postgres)?;

        let options = pg_connect_options(database_url, tls)?;
        let pool = Box::pin(apply_pool_config(PgPoolOptions::new(), pool_config).connect_with(options))
            .await
            .map_err(|e| StoreError::Database(e.to_string()))?;

        Box::pin(initialize_schema(&pool, &tables, &ddl)).await?;

        info!(
            responses = responses_table,
            conversations = conversations_table,
            "postgres response store initialized"
        );
        Ok(Self {
            pool,
            #[cfg(test)]
            history_read_probe: None,
            tables,
            compression: compression.cloned().unwrap_or_default(),
            redact_url: database_url.to_owned(),
        })
    }

    /// Close the connection pool, releasing its connections.
    ///
    /// Called when the backend is retired from the process-wide cache so a
    /// reload does not leak pools.
    pub async fn close(&self) {
        self.pool.close().await;
    }

    /// Wrap a runtime query error, redacting the connection URL and any embedded
    /// credentials before it becomes a [`StoreError::Database`].
    fn db_err(&self, e: impl std::fmt::Display) -> StoreError {
        StoreError::Database(super::redact_connection_error(&self.redact_url, &e.to_string()))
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

    /// Append items at the next positions and invalidate the retired message cache.
    ///
    /// Separate from the trait method so the insert loop and cache invalidation
    /// live in a boxed future; inlined into the trait method, the combined
    /// future exceeds the workspace's stack-size budget.
    ///
    /// Runs inside the caller's transaction, so an error rolls back the items it
    /// already inserted.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "transactional helper that threads table names and scope identifiers"
    )]
    async fn insert_items_and_sync(
        &self,
        tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
        items_table: &str,
        conv_table: &str,
        owner: &StateOwner,
        conversation_id: &str,
        items: &[ConversationItemRecord],
    ) -> Result<(), StoreError> {
        let max_sql = format!(
            "SELECT COALESCE(MAX(position), 0) AS max_pos \
             FROM {items_table} \
             WHERE tenant_id = $1 AND owner_issuer = $2 AND owner_subject = $3 AND conversation_id = $4"
        );
        let max_row = sqlx::query(AssertSqlSafe(max_sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .fetch_one(&mut **tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        let max_pos: i64 = max_row.try_get("max_pos").map_err(|e| self.db_err(&e))?;

        let insert_sql = format!(
            "INSERT INTO {items_table} \
             (item_id, tenant_id, owner_issuer, owner_subject, conversation_id, item_data, created_at, position) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8) \
             ON CONFLICT (tenant_id, owner_issuer, owner_subject, item_id) DO NOTHING"
        );
        for (i, item) in items.iter().enumerate() {
            let offset = i64::try_from(i).unwrap_or(i64::MAX);
            let position = max_pos.saturating_add(1).saturating_add(offset);
            let item_data =
                serde_json::to_string(&item.item_data).map_err(|e| StoreError::Serialization(e.to_string()))?;

            let result = sqlx::query(AssertSqlSafe(insert_sql.as_str()))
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
                .map_err(|e| self.db_err(&e))?;
            if result.rows_affected() == 0 {
                return Err(StoreError::InvalidInput(format!(
                    "conversation item '{}' already exists",
                    item.item_id
                )));
            }
        }

        pg_invalidate_messages(tx, conv_table, owner, conversation_id).await
    }

    /// Insert or update a conversation row shared by both store traits.
    #[expect(clippy::too_many_lines, reason = "linear owner- and legacy-preserving SQL upsert")]
    async fn upsert_conversation_record(&self, record: &ConversationRecord) -> Result<(), StoreError> {
        let messages = serde_json::to_string(&record.messages).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let metadata = serde_json::to_string(&record.metadata).map_err(|e| StoreError::Serialization(e.to_string()))?;

        let sql = format!(
            "INSERT INTO {} \
             (conversation_id, tenant_id, owner_issuer, owner_subject, created_at, metadata, messages) \
             VALUES ($1, $2, $3, $4, $5, $6, $7) \
             ON CONFLICT (conversation_id) DO UPDATE SET \
             messages = EXCLUDED.messages, \
             metadata = EXCLUDED.metadata \
             WHERE {}.tenant_id = EXCLUDED.tenant_id \
               AND {}.owner_issuer = EXCLUDED.owner_issuer \
               AND {}.owner_subject = EXCLUDED.owner_subject \
               AND (left({table}.messages, 19) <> '{{\"legacy_messages\":' \
                    OR {table}.messages = EXCLUDED.messages)",
            self.tables.conversations,
            self.tables.conversations,
            self.tables.conversations,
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
            .map_err(|e| self.db_err(&e))?;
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
            "SELECT conversation_id, tenant_id, owner_issuer, owner_subject, created_at, \
                    metadata, messages \
             FROM {} \
             WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
            self.tables.conversations
        );

        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| self.db_err(&e))?;

        row.map(|r| row_to_conversation_record(&r)).transpose()
    }

    /// Delete only a conversation row.
    async fn delete_conversation_record(&self, owner: &StateOwner, conversation_id: &str) -> Result<bool, StoreError> {
        let sql = format!(
            "DELETE FROM {} WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
            self.tables.conversations
        );

        let result = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&self.pool)
            .await
            .map_err(|e| self.db_err(&e))?;

        Ok(result.rows_affected() > 0)
    }
}

/// Initialize and validate shared tables under a transaction-scoped schema lock.
/// Called in a boxed future to bound the constructor's stack frame.
async fn initialize_schema(pool: &sqlx::PgPool, tables: &TableNames, ddl: &[String]) -> Result<(), StoreError> {
    let mut initialization = begin_initialization(pool).await?;
    run_ddl(&mut initialization, ddl).await?;
    validate_schema(&mut initialization, tables).await?;
    let version_table = schema_version_table(&tables.responses);
    check_schema_version(&mut initialization, &version_table, SCHEMA_VERSION).await?;
    initialization
        .commit()
        .await
        .map_err(|e| StoreError::Database(e.to_string()))
}

/// Open the schema-initialization transaction and take the shared schema lock.
///
/// Serializes schema setup across tenant runtimes, not just this process. The
/// lock is shared by every store domain, so the response store and the file
/// catalog never initialize concurrently.
pub(crate) async fn begin_initialization(
    pool: &sqlx::PgPool,
) -> Result<sqlx::Transaction<'_, sqlx::Postgres>, StoreError> {
    let initialization = Box::pin(pool.begin())
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    lock_initialization(initialization).await
}

/// Take the shared schema lock on an open initialization transaction.
pub(crate) async fn lock_initialization(
    mut initialization: sqlx::Transaction<'_, sqlx::Postgres>,
) -> Result<sqlx::Transaction<'_, sqlx::Postgres>, StoreError> {
    sqlx::query("SET LOCAL lock_timeout = '30s'")
        .execute(&mut *initialization)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    sqlx::query("SELECT pg_advisory_xact_lock(hashtext('praxis-ai-store-init'), hashtext(current_schema()))")
        .execute(&mut *initialization)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    Ok(initialization)
}

/// Run generated DDL statements in order, mapping errors through [`ddl_error`].
pub(crate) async fn run_ddl(connection: &mut sqlx::PgConnection, ddl: &[String]) -> Result<(), StoreError> {
    for statement in ddl {
        sqlx::query(AssertSqlSafe(statement.as_str()))
            .execute(&mut *connection)
            .await
            .map_err(|e| ddl_error(statement, &e))?;
    }
    Ok(())
}

/// Build `PostgreSQL` connection options from a URL and TLS settings.
///
/// Always applies an SSL mode: the explicit override when provided,
/// otherwise [`SslMode::VerifyFull`]. This overrides any `sslmode`
/// embedded in the URL to ensure TLS-verified connections by default,
/// and applies the configured root CA and client certificate/key.
///
/// When [`PgTlsConfig::require_certificate_authentication`] is set, the
/// options are rebuilt from a password-file-free base so a stray
/// `~/.pgpass` entry cannot inject a password that would drive
/// application-side (`RustCrypto`) SCRAM/MD5 cryptography. Filter
/// validation has already rejected any password embedded in the URL and
/// the `PGPASSWORD` environment variable, so the effective password is
/// `None`.
pub(crate) fn pg_connect_options(database_url: &str, tls: &PgTlsConfig<'_>) -> Result<PgConnectOptions, StoreError> {
    let parsed: PgConnectOptions = database_url
        .parse()
        .map_err(|e: sqlx::Error| StoreError::Database(e.to_string()))?;

    let mut options = if tls.require_certificate_authentication {
        rebuild_without_password_file(&parsed)
    } else {
        parsed
    };

    let effective_mode = tls.ssl_mode.unwrap_or_default();
    options = options.ssl_mode(to_pg_ssl_mode(effective_mode));

    if let Some(cert_path) = tls.ssl_root_cert {
        options = options.ssl_root_cert(Path::new(cert_path));
    }
    if let Some(cert_path) = tls.ssl_client_cert {
        options = options.ssl_client_cert(Path::new(cert_path));
    }
    if let Some(key_path) = tls.ssl_client_key {
        options = options.ssl_client_key(Path::new(key_path));
    }

    Ok(options)
}

/// Rebuild connection options from a password-file-free base.
///
/// Copies only the addressing fields (host, port, socket, username,
/// database) from `parsed` onto [`PgConnectOptions::new_without_pgpass`],
/// which never reads `~/.pgpass`. TLS fields are applied by the caller.
/// The resulting password is `None` (the `PGPASSWORD` environment
/// variable is rejected by the compliance-profile validation before this
/// runs), so no password reaches the connection.
///
/// Copying only addressing fields is lossless here because compliance-profile
/// validation runs first and fails closed on any other URL connection parameter
/// (`application_name`, `options`/`options[...]`, `statement-cache-capacity`) —
/// see `postgres_url_dropped_connection_param`. `SQLx` exposes no getter for the
/// statement-cache capacity and `get_options` cannot round-trip through the
/// key/value `options` setter, so those parameters cannot be carried faithfully;
/// rejecting them upstream keeps this rebuild from silently dropping settings
/// such as `search_path` that would otherwise redirect store DDL and queries.
fn rebuild_without_password_file(parsed: &PgConnectOptions) -> PgConnectOptions {
    let mut rebuilt = PgConnectOptions::new_without_pgpass()
        .host(parsed.get_host())
        .port(parsed.get_port())
        .username(parsed.get_username());
    if let Some(database) = parsed.get_database() {
        rebuilt = rebuilt.database(database);
    }
    if let Some(socket) = parsed.get_socket() {
        rebuilt = rebuilt.socket(socket);
    }
    rebuilt
}

/// Fetch column names for a `PostgreSQL` table from `information_schema`.
async fn table_column_names(connection: &mut sqlx::PgConnection, table: &str) -> Result<Vec<String>, StoreError> {
    sqlx::query_scalar::<_, String>(
        "SELECT column_name FROM information_schema.columns \
         WHERE table_schema = current_schema() AND table_name = $1",
    )
    .bind(table)
    .fetch_all(connection)
    .await
    .map_err(|e| StoreError::Database(e.to_string()))
}

/// Fetch a `PostgreSQL` table's primary key columns with the metadata needed to
/// prove each preserves distinct key values, plus whether the key is immediate.
///
/// Reading the key from `pg_index.indisprimary` scoped to `t.relname = $1`
/// returns only *this* table's own primary key, so a same-named constraint on
/// another table cannot leak in. Only the leading `indnkeyatts` attributes are
/// key columns, excluding any `PRIMARY KEY ... INCLUDE (...)` covering column; a
/// primary key never contains an expression column, so `attname` and `typname`
/// are always present.
///
/// Each key column carries: its type OID (`pg_attribute.atttypid`, read without
/// resolving domains -- a domain reports its own OID and fails the allow-list
/// with no recursive walk); whether its collation is deterministic
/// (`pg_collation.collisdeterministic`, `NULL` for a non-collatable column); and
/// whether its operator class is the built-in default B-tree class for the
/// column type -- keyed structurally on `pg_opclass.opcnamespace = 'pg_catalog'`,
/// `pg_am.amname = 'btree'`, `pg_opclass.opcdefault`, and `pg_opclass.opcintype =
/// text` (see [`PRIMARY_KEY_QUERY`] for why the input type is `text`, not the
/// column's own OID), never on a spoofable class name, and read as `NULL`/untrusted
/// fail-closed. [`pg_key_column_folding`] turns that metadata into a verdict.
/// `pg_index.indimmediate` is constant across the index's rows; a deferrable key
/// cannot arbitrate an `ON CONFLICT` upsert.
async fn table_primary_key(
    connection: &mut sqlx::PgConnection,
    table: &str,
) -> Result<(Vec<ActualKeyColumn>, bool), StoreError> {
    let rows = sqlx::query(PRIMARY_KEY_QUERY)
        .bind(table)
        .fetch_all(connection)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;

    let mut columns = Vec::with_capacity(rows.len());
    // A table with no primary key yields no rows; report it as immediate so the
    // empty key fails the shape check rather than the deferrable check.
    let mut immediate = true;
    for row in &rows {
        let (column, row_immediate) = pk_row_to_key_column(row)?;
        immediate = row_immediate;
        columns.push(column);
    }
    Ok((columns, immediate))
}

/// Parse one row from [`PRIMARY_KEY_QUERY`] into a key column plus the index's
/// `indimmediate` flag. That flag is index-level, so it is identical for every
/// row of the key; the caller keeps the last one read.
fn pk_row_to_key_column(row: &PgRow) -> Result<(ActualKeyColumn, bool), StoreError> {
    let name: String = row
        .try_get("column_name")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let type_oid: i64 = row
        .try_get("type_oid")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let type_name: String = row
        .try_get("type_name")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let immediate: bool = row
        .try_get("immediate")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let collation_deterministic: Option<bool> = row
        .try_get("collation_deterministic")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    // A missing operator class classifies as untrusted (fail-closed).
    let operator_class_trusted: Option<bool> = row
        .try_get("operator_class_trusted")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let column = ActualKeyColumn {
        folding: pg_key_column_folding(
            type_oid,
            &type_name,
            collation_deterministic,
            operator_class_trusted.unwrap_or(false),
        ),
        name,
    };
    Ok((column, immediate))
}

/// Catalog query backing [`table_primary_key`]. `$1` binds the table name; see
/// that function's docs for how each selected column is interpreted.
///
/// `operator_class_trusted` is true only for `text_ops`, the `pg_catalog` default
/// B-tree operator class whose input type is `text`. `PostgreSQL` backs both
/// `text` and `varchar` key columns with `text_ops`: `varchar` is binary-coercible
/// to `text`, so its default B-tree class is `text_ops` and reports
/// `opcintype = text` even though the column's own type OID is `varchar`. (A
/// built-in `varchar_ops` exists but is non-default and is never auto-selected for
/// a column.) The check therefore compares against `text`'s OID rather than the
/// column's own type, so both allow-listed key types (`text`, `varchar`) pass,
/// while `bpchar_ops`, `citext_ops`, and any non-default custom class fail
/// (`opcdefault` is false for a non-default class, and no second default class can
/// exist for `text`).
const PRIMARY_KEY_QUERY: &str = "SELECT a.attname AS column_name, a.atttypid::int8 AS type_oid, \
            ty.typname AS type_name, i.indimmediate AS immediate, \
            coll.collisdeterministic AS collation_deterministic, \
            (oc.opcnamespace = 'pg_catalog'::regnamespace \
             AND am.amname = 'btree' \
             AND oc.opcdefault \
             AND oc.opcintype = 'pg_catalog.text'::regtype) AS operator_class_trusted \
     FROM pg_index i \
     JOIN pg_class t ON t.oid = i.indrelid \
     JOIN pg_namespace n ON n.oid = t.relnamespace \
     CROSS JOIN LATERAL unnest(i.indkey::int2[], i.indcollation::oid[], i.indclass::oid[]) \
         WITH ORDINALITY AS k(attnum, colloid, opclassoid, ord) \
     JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = k.attnum \
     JOIN pg_type ty ON ty.oid = a.atttypid \
     LEFT JOIN pg_collation coll ON coll.oid = k.colloid \
     JOIN pg_opclass oc ON oc.oid = k.opclassoid \
     JOIN pg_am am ON am.oid = oc.opcmethod \
     WHERE i.indisprimary \
       AND k.ord <= i.indnkeyatts \
       AND t.relname = $1 \
       AND n.nspname = current_schema() \
     ORDER BY k.ord";

/// Query for the unique indexes on a `PostgreSQL` table other than the primary
/// key, each with the columns it covers.
///
/// `pg_index.indisunique AND NOT indisprimary` covers every `UNIQUE` constraint
/// and standalone `CREATE UNIQUE INDEX`. No `indisready`/`indislive` filter is
/// applied: an invalid or half-built unique index is still an unexpected
/// deviation from the generated schema and is compared fail-closed. Each index's
/// columns are resolved through `indkey` so [`check_schema`] can accept exactly
/// the store's own generated unique indexes by column set and reject any other --
/// a narrower key that reintroduces cross-tenant data loss, or a redundant one.
///
/// Expression index members have `attnum = 0` and are dropped by the
/// `pg_attribute` join, so an expression-based unique index resolves to fewer
/// columns than any expected set and is rejected fail-closed.
const UNIQUE_INDEX_QUERY: &str = "SELECT ix.relname AS index_name, \
            array_agg(a.attname ORDER BY k.ord) AS columns \
     FROM pg_index i \
     JOIN pg_class t ON t.oid = i.indrelid \
     JOIN pg_class ix ON ix.oid = i.indexrelid \
     JOIN pg_namespace n ON n.oid = t.relnamespace \
     JOIN LATERAL unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord) ON true \
     JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = k.attnum \
     WHERE i.indisunique \
       AND NOT i.indisprimary \
       AND t.relname = $1 \
       AND n.nspname = current_schema() \
     GROUP BY ix.relname \
     ORDER BY ix.relname";

/// Fetch the unique indexes on a `PostgreSQL` table other than the primary key,
/// each with the columns it covers, via [`UNIQUE_INDEX_QUERY`].
async fn table_extra_unique_indexes(
    connection: &mut sqlx::PgConnection,
    table: &str,
) -> Result<Vec<ActualUniqueIndex>, StoreError> {
    let rows = sqlx::query(UNIQUE_INDEX_QUERY)
        .bind(table)
        .fetch_all(connection)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;
    rows.iter().map(pg_row_to_unique_index).collect()
}

/// Convert one [`UNIQUE_INDEX_QUERY`] row into an [`ActualUniqueIndex`].
fn pg_row_to_unique_index(row: &PgRow) -> Result<ActualUniqueIndex, StoreError> {
    let name: String = row
        .try_get("index_name")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    let columns: Vec<String> = row
        .try_get("columns")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    Ok(ActualUniqueIndex { name, columns })
}

/// Discover each tenant-scoped table's schema and compare it against the schema
/// this store generates before the schema version is stamped.
///
/// The single [`check_schema`] comparison fails closed on any deviation -- a
/// missing column, a primary key that is not the exact ordered contract, a key
/// column with a folding type/collation/operator class, a deferrable key, or a
/// unique index whose column set is not one the store itself generates -- because
/// `CREATE TABLE IF NOT EXISTS` preserves a pre-existing table that could
/// silently lose data across tenants. The global schema version table holds no
/// tenant data and is validated by value in [`check_schema_version`], not here.
async fn validate_schema(connection: &mut sqlx::PgConnection, tables: &TableNames) -> Result<(), StoreError> {
    validate_expected_tables(connection, &expected_tables(tables)).await?;
    validate_messages_type(connection, &tables.conversations).await
}

/// Discover each expected table's schema and compare it against its contract
/// with the single fail-closed [`check_schema`].
pub(crate) async fn validate_expected_tables(
    connection: &mut sqlx::PgConnection,
    expected: &[(String, ExpectedTable)],
) -> Result<(), StoreError> {
    let mut actuals = Vec::with_capacity(expected.len());
    for (table_name, _) in expected {
        let columns = table_column_names(connection, table_name).await?;
        let (primary_key, primary_key_immediate) = table_primary_key(connection, table_name).await?;
        let unique_indexes = table_extra_unique_indexes(connection, table_name).await?;
        actuals.push(ActualTable {
            columns,
            primary_key,
            primary_key_immediate,
            unique_indexes,
        });
    }

    let checks: Vec<SchemaCheck<'_>> = expected
        .iter()
        .zip(&actuals)
        .map(|((name, contract), actual)| (name.as_str(), *contract, actual))
        .collect();
    check_schema(&checks)
}

/// Require the built-in TEXT type used by string decoding and prefix guards.
async fn validate_messages_type(connection: &mut sqlx::PgConnection, table: &str) -> Result<(), StoreError> {
    let row = sqlx::query(
        "SELECT format_type(a.atttypid, a.atttypmod) AS declared_type, \
                a.atttypid = 'pg_catalog.text'::regtype AS supported \
         FROM pg_catalog.pg_attribute a \
         JOIN pg_catalog.pg_class t ON t.oid = a.attrelid \
         JOIN pg_catalog.pg_namespace n ON n.oid = t.relnamespace \
         WHERE n.nspname = current_schema() AND t.relname = $1 \
           AND a.attname = 'messages' AND a.attnum > 0 AND NOT a.attisdropped",
    )
    .bind(table)
    .fetch_one(connection)
    .await
    .map_err(|e| StoreError::Database(e.to_string()))?;
    let supported: bool = row
        .try_get("supported")
        .map_err(|e| StoreError::Database(e.to_string()))?;
    if !supported {
        let actual: String = row
            .try_get("declared_type")
            .map_err(|e| StoreError::Database(e.to_string()))?;
        return Err(StoreError::Database(format!(
            "schema validation failed: {table}.messages has type '{actual}', expected TEXT; explicit schema repair required"
        )));
    }
    Ok(())
}

/// Stamp or validate the schema version stored in `version_table`.
pub(crate) async fn check_schema_version(
    connection: &mut sqlx::PgConnection,
    version_table: &str,
    expected_version: i64,
) -> Result<(), StoreError> {
    let vt = version_table;
    let select = format!("SELECT version FROM {vt}");
    let row: Option<i64> = sqlx::query_scalar(AssertSqlSafe(select.as_str()))
        .fetch_optional(&mut *connection)
        .await
        .map_err(|e| StoreError::Database(e.to_string()))?;

    match row {
        None => {
            let insert = format!("INSERT INTO {vt} (version) VALUES ($1) ON CONFLICT (version) DO NOTHING");
            sqlx::query(AssertSqlSafe(insert.as_str()))
                .bind(expected_version)
                .execute(connection)
                .await
                .map_err(|e| StoreError::Database(e.to_string()))?;
            Ok(())
        },
        Some(v) if v == expected_version => Ok(()),
        Some(v) => Err(StoreError::Database(format!(
            "schema version mismatch in '{vt}': stored version {v}, \
             expected {expected_version}; database recreation required"
        ))),
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::large_stack_frames,
    reason = "async_trait counts the store method group as one expansion"
)]
#[async_trait]
impl ResponseStore for PostgresResponseStore {
    async fn upsert_response(&self, record: &ResponseRecord) -> Result<(), StoreError> {
        let [response_object, input, messages] = self.compression.encode(record).await?;

        let sql = format!(
            "INSERT INTO {} \
             (id, tenant_id, owner_issuer, owner_subject, created_at, model, response_object, input, messages) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) \
             ON CONFLICT (id) DO UPDATE SET \
             created_at = EXCLUDED.created_at, \
             model = EXCLUDED.model, \
             response_object = EXCLUDED.response_object, \
             input = EXCLUDED.input, \
             messages = EXCLUDED.messages \
             WHERE {}.tenant_id = EXCLUDED.tenant_id \
               AND {}.owner_issuer = EXCLUDED.owner_issuer \
               AND {}.owner_subject = EXCLUDED.owner_subject",
            self.tables.responses, self.tables.responses, self.tables.responses, self.tables.responses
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
            .map_err(|e| self.db_err(&e))?;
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
        // the slowest step here, and `FOR UPDATE` would otherwise hold the row
        // lock across it. The cost is a wasted encode when the comparison then
        // fails, which is the rarer path.
        let next = self.encode_object(response_object).await?;

        // `FOR UPDATE` holds the row for the life of the transaction so the
        // read, the comparison and the update are one atomic step and cannot
        // interleave with a competing claimant. The begin future is boxed to
        // keep this method inside the workspace stack-size budget.
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;

        let select = format!(
            "SELECT response_object FROM {} \
             WHERE id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 \
             FOR UPDATE",
            self.tables.responses
        );
        let row = sqlx::query(AssertSqlSafe(select.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        // Owner-scoped, so another principal's record is indistinguishable
        // from a missing one. Dropping the transaction rolls it back.
        let Some(row) = row else {
            return Ok(ResponseCasOutcome::NotFound);
        };
        let stored_bytes: Vec<u8> = row.try_get("response_object").map_err(|e| self.db_err(&e))?;
        let stored = run_blocking(move || decode(&stored_bytes)).await?;
        if &stored != expected_response_object {
            return Ok(ResponseCasOutcome::Mismatch);
        }

        let update = format!(
            "UPDATE {} SET response_object = $1 \
             WHERE id = $2 AND tenant_id = $3 AND owner_issuer = $4 AND owner_subject = $5",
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
            .map_err(|e| self.db_err(&e))?;
        tx.commit().await.map_err(|e| self.db_err(&e))?;
        Ok(ResponseCasOutcome::Applied)
    }

    async fn get_response(&self, owner: &StateOwner, id: &str) -> Result<Option<ResponseRecord>, StoreError> {
        let sql = format!(
            "SELECT id, tenant_id, owner_issuer, owner_subject, created_at, model, \
                    response_object, input, messages \
             FROM {} \
             WHERE id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
            self.tables.responses
        );

        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| self.db_err(&e))?;

        match row {
            Some(row) => run_blocking(move || row_to_response_record(&row)).await.map(Some),
            None => Ok(None),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "bounded read checks owner and payload size before decoding"
    )]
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
             WHERE id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 \
               AND octet_length(model)::bigint + octet_length(response_object)::bigint + octet_length(input)::bigint + \
                   octet_length(messages)::bigint <= $5",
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
            .map_err(|e| self.db_err(&e))?;
        if let Some(row) = row {
            return run_blocking(move || row_to_response_record_bounded(&row, max_bytes))
                .await
                .map(Some);
        }
        let exists_sql = format!(
            "SELECT 1 FROM {} WHERE id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
            self.tables.responses
        );
        let exists = sqlx::query_scalar::<_, i32>(AssertSqlSafe(exists_sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| self.db_err(&e))?;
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
             WHERE id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 \
               AND octet_length(id)::bigint + octet_length(model)::bigint + \
                   octet_length(response_object)::bigint + octet_length(input)::bigint + \
                   octet_length(messages)::bigint <= $5",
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
            .map_err(|e| self.db_err(&e))?;
        if let Some(row) = row {
            return run_blocking(move || row_to_response_record_budgeted(&row, max_charge_bytes))
                .await
                .map(Some);
        }
        let exists_sql = format!(
            "SELECT 1 FROM {} WHERE id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
            self.tables.responses
        );
        let exists = sqlx::query_scalar::<_, i32>(AssertSqlSafe(exists_sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| self.db_err(&e))?;
        if exists.is_some() {
            Err(StoreError::PayloadTooLarge)
        } else {
            Ok(None)
        }
    }

    async fn delete_response(&self, owner: &StateOwner, id: &str) -> Result<bool, StoreError> {
        // Delete the response and any pending approvals it issued in one atomic
        // transaction: a deleted response must leave no consumable approval
        // behind and retain no sensitive tool arguments.
        let delete_response_sql = format!(
            "DELETE FROM {} WHERE id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
            self.tables.responses
        );
        let delete_approvals_sql = format!(
            "DELETE FROM {} WHERE response_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
            pending_approvals_table(&self.tables.responses)
        );
        // The durable SSE event log dies with the response so nothing stays
        // replayable after a DELETE. Same transaction, same owner scope.
        let delete_events_sql = format!(
            "DELETE FROM {} WHERE response_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
            events_table(&self.tables.responses)
        );
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;
        let result = sqlx::query(AssertSqlSafe(delete_response_sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        sqlx::query(AssertSqlSafe(delete_approvals_sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        sqlx::query(AssertSqlSafe(delete_events_sql.as_str()))
            .bind(id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        tx.commit().await.map_err(|e| self.db_err(&e))?;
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

    #[expect(clippy::too_many_lines, reason = "sequential per-record bind within a transaction")]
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
        let table = pending_approvals_table(&self.tables.responses);
        // Insert-if-absent: an approval already recorded (and possibly already
        // consumed) must never be reset back to outstanding, so a re-emit is a
        // no-op rather than a `consumed_at` reset that would enable replay.
        let sql = format!(
            "INSERT INTO {table} \
             (tenant_id, owner_issuer, owner_subject, response_id, approval_id, server_label, tool_name, arguments, \
             target_fingerprint, created_at, consumed_at) \
             SELECT $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11 \
             WHERE EXISTS (SELECT 1 FROM {} WHERE id = $12 AND tenant_id = $13 \
               AND owner_issuer = $14 AND owner_subject = $15) \
             ON CONFLICT (response_id, approval_id) DO NOTHING",
            self.tables.responses
        );

        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;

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
                .map_err(|e| self.db_err(&e))?;
        }

        tx.commit().await.map_err(|e| self.db_err(&e))?;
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
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) \
             ON CONFLICT (id) DO UPDATE SET \
             created_at = EXCLUDED.created_at, \
             model = EXCLUDED.model, \
             response_object = EXCLUDED.response_object, \
             input = EXCLUDED.input, \
             messages = EXCLUDED.messages \
             WHERE {}.tenant_id = EXCLUDED.tenant_id \
               AND {}.owner_issuer = EXCLUDED.owner_issuer \
               AND {}.owner_subject = EXCLUDED.owner_subject",
            self.tables.responses, self.tables.responses, self.tables.responses, self.tables.responses
        );
        let approvals_table = pending_approvals_table(&self.tables.responses);
        // Insert-if-absent so a re-emit never resets an already-consumed row back
        // to outstanding (which would enable replay).
        let approval_sql = format!(
            "INSERT INTO {approvals_table} \
             (tenant_id, owner_issuer, owner_subject, response_id, approval_id, server_label, tool_name, arguments, \
             target_fingerprint, created_at, consumed_at) \
             SELECT $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11 \
             WHERE EXISTS (SELECT 1 FROM {} WHERE id = $12 AND tenant_id = $13 \
               AND owner_issuer = $14 AND owner_subject = $15) \
             ON CONFLICT (response_id, approval_id) DO NOTHING",
            self.tables.responses
        );

        // One transaction so the response and its pending approvals commit
        // together or not at all. Serialized against delete_response, this closes
        // the window where a concurrent DELETE could land between the two writes
        // and orphan an approval row still holding the tool arguments.
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;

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
            .map_err(|e| self.db_err(&e))?;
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
                .map_err(|e| self.db_err(&e))?;
        }

        tx.commit().await.map_err(|e| self.db_err(&e))?;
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
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) ON CONFLICT (id) DO NOTHING",
            self.tables.responses
        );
        let approvals_table = pending_approvals_table(&self.tables.responses);
        let approval_sql = format!(
            "INSERT INTO {approvals_table} \
             (tenant_id, owner_issuer, owner_subject, response_id, approval_id, server_label, tool_name, arguments, \
             target_fingerprint, created_at, consumed_at) \
             SELECT $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11 \
             WHERE EXISTS (SELECT 1 FROM {} WHERE id = $12 AND tenant_id = $13 \
               AND owner_issuer = $14 AND owner_subject = $15) \
             ON CONFLICT (response_id, approval_id) DO NOTHING",
            self.tables.responses
        );
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;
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
            .map_err(|e| self.db_err(&e))?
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
                .map_err(|e| self.db_err(&e))?;
        }
        tx.commit().await.map_err(|e| self.db_err(&e))?;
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
        // Owner occupies $1-$3 and the issuing response is $4.
        let placeholders = (0..approval_ids.len())
            .map(|i| format!("${}", i + 5))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT approval_id, server_label, tool_name, arguments, target_fingerprint \
             FROM {table} \
             WHERE tenant_id = $1 AND owner_issuer = $2 AND owner_subject = $3 \
               AND response_id = $4 AND approval_id IN ({placeholders})"
        );

        let mut query = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(response_id);
        for approval_id in approval_ids {
            query = query.bind(*approval_id);
        }
        let rows = Box::pin(query.fetch_all(&self.pool))
            .await
            .map_err(|e| self.db_err(&e))?;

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
        let placeholders = (0..approval_ids.len())
            .map(|i| format!("${}", i + 5))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT COALESCE(SUM(octet_length(approval_id) + octet_length(server_label) + \
             octet_length(tool_name) + octet_length(arguments) + octet_length(target_fingerprint)), 0) \
             FROM {table} WHERE tenant_id = $1 AND owner_issuer = $2 AND owner_subject = $3 \
               AND response_id = $4 AND approval_id IN ({placeholders})"
        );
        let mut query = sqlx::query_scalar::<_, i64>(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(response_id);
        for approval_id in approval_ids {
            query = query.bind(*approval_id);
        }
        let bytes = Box::pin(query.fetch_one(&self.pool))
            .await
            .map_err(|e| self.db_err(&e))?;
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
            "UPDATE {table} SET consumed_at = $1 \
             WHERE tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 \
               AND response_id = $5 AND approval_id = $6 AND consumed_at IS NULL"
        );

        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;

        // Lock rows in a deterministic (id-sorted) order so two concurrent
        // resumes overlapping in opposite order cannot deadlock (see trait doc);
        // the returned index stays the caller-slice position.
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
                .map_err(|e| self.db_err(&e))?;
            if result.rows_affected() == 0 {
                // Already consumed by a prior request, or a duplicate earlier
                // in this batch. Roll back so no id in the batch is claimed.
                tx.rollback().await.map_err(|e| self.db_err(&e))?;
                return Ok(Some(index));
            }
        }

        tx.commit().await.map_err(|e| self.db_err(&e))?;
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
        let lock_sql = events_parent_lock_sql(&self.tables.responses);
        let sql = events_insert_sql(&self.tables.responses);

        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;

        // Pin the parent response row so a concurrent `delete_response` cannot
        // remove it between the guard below and the inserts, which would orphan
        // the event payloads. Missing parent => nothing to attach events to.
        let parent = sqlx::query(AssertSqlSafe(lock_sql.as_str()))
            .bind(response_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        if parent.is_none() {
            tx.rollback().await.map_err(|e| self.db_err(&e))?;
            return Ok(());
        }

        // One batched multi-row INSERT instead of a round trip per event. With
        // the parent row already locked `FOR SHARE`, per-event awaits only add
        // latency (thousands of events * one round trip each delays the withheld
        // terminal frame by seconds). `UNNEST` pairs the per-event arrays by
        // position while the owner triple and response id stay shared scalars, so
        // the statement keeps nine bind parameters regardless of event count.
        let sequence_numbers: Vec<String> = events.iter().map(|event| pad_sequence(event.sequence_number)).collect();
        let event_types: Vec<&str> = events.iter().map(|event| event.event_type.as_str()).collect();
        let terminals: Vec<i64> = events.iter().map(|event| i64::from(event.terminal)).collect();
        let created_ats: Vec<i64> = events.iter().map(|event| event.created_at).collect();
        // Bind a borrowed view of each payload; `Cow::Borrowed` (the `none`
        // default) points straight at the event bytes, so this array holds
        // pointers, not payload copies.
        let payload_refs: Vec<&[u8]> = payloads.iter().map(|payload| &**payload).collect();

        sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(response_id)
            .bind(sequence_numbers)
            .bind(event_types)
            .bind(payload_refs)
            .bind(terminals)
            .bind(created_ats)
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;

        tx.commit().await.map_err(|e| self.db_err(&e))?;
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
        // than picking a sentinel below zero, so sequence 0 is included. The limit
        // placeholder number shifts by one when the cursor predicate is present.
        let (cursor_clause, limit_placeholder) = if after.is_some() {
            (" AND sequence_number > $5", "$6")
        } else {
            ("", "$5")
        };
        let sql = format!(
            "SELECT tenant_id, owner_issuer, owner_subject, response_id, sequence_number, \
                    event_type, payload, terminal, created_at \
             FROM {table} \
             WHERE tenant_id = $1 AND owner_issuer = $2 AND owner_subject = $3 AND response_id = $4{cursor_clause} \
             ORDER BY sequence_number ASC \
             LIMIT {limit_placeholder}"
        );

        let mut query = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(response_id);
        if let Some(cursor) = after {
            query = query.bind(pad_sequence(cursor));
        }
        let rows = Box::pin(query.bind(i64::from(limit)).fetch_all(&self.pool))
            .await
            .map_err(|e| self.db_err(&e))?;

        run_blocking(move || rows.iter().map(row_to_event_record).collect()).await
    }

    async fn event_log_status(&self, owner: &StateOwner, response_id: &str) -> Result<EventLogStatus, StoreError> {
        let table = events_table(&self.tables.responses);
        // One indexed aggregate distinguishes "no log" (count 0) from "incomplete"
        // (rows, no terminal) from "replayable" (has_terminal). MAX over the padded
        // TEXT key equals the numeric maximum thanks to the fixed-width padding.
        let sql = format!(
            "SELECT COUNT(*) AS cnt, MAX(sequence_number) AS max_seq, \
                    COALESCE(MAX(terminal), 0) AS has_terminal \
             FROM {table} \
             WHERE tenant_id = $1 AND owner_issuer = $2 AND owner_subject = $3 AND response_id = $4"
        );
        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(response_id)
            .fetch_one(&self.pool)
            .await
            .map_err(|e| self.db_err(&e))?;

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

    async fn sweep_expired(&self, cutoff_secs: i64, batch_size: u32) -> Result<super::SweepStats, StoreError> {
        let mut stats = super::SweepStats::default();

        // Each sweep keys the batch on `(tableoid, ctid)`, not `ctid` alone.
        // `ctid` is unique only WITHIN a single physical table, so on a
        // partitioned table a `ctid` chosen from one partition can match an
        // unexpired row in another partition and delete it. `tableoid`
        // identifies the owning partition, making the pair globally unique
        // across partitions; on a plain (non-partitioned) table every row
        // shares one `tableoid`, so the pair reduces to `ctid` and stays
        // correct. Schema validation accepts operator-created partitioned
        // tables (it checks columns and unique indexes only), so this must be
        // safe regardless of partitioning.

        // Sweep responses table
        let responses_sql = format!(
            "DELETE FROM {} WHERE (tableoid, ctid) IN (SELECT tableoid, ctid FROM {} WHERE created_at < $1 LIMIT $2)",
            self.tables.responses, self.tables.responses
        );
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;
        sqlx::query(AssertSqlSafe("SET LOCAL statement_timeout = '30s'"))
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        let result = sqlx::query(AssertSqlSafe(responses_sql.as_str()))
            .bind(cutoff_secs)
            .bind(i64::from(batch_size))
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        stats.responses = result.rows_affected();
        tx.commit().await.map_err(|e| self.db_err(&e))?;

        // Sweep conversations table
        let conversations_sql = format!(
            "DELETE FROM {} WHERE (tableoid, ctid) IN (SELECT tableoid, ctid FROM {} WHERE created_at < $1 LIMIT $2)",
            self.tables.conversations, self.tables.conversations
        );
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;
        sqlx::query(AssertSqlSafe("SET LOCAL statement_timeout = '30s'"))
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        let result = sqlx::query(AssertSqlSafe(conversations_sql.as_str()))
            .bind(cutoff_secs)
            .bind(i64::from(batch_size))
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        stats.conversations = result.rows_affected();
        tx.commit().await.map_err(|e| self.db_err(&e))?;

        // Sweep items table if present
        if let Some(items_table) = &self.tables.items {
            let items_sql = format!(
                "DELETE FROM {items_table} WHERE (tableoid, ctid) IN (SELECT tableoid, ctid FROM {items_table} WHERE created_at < $1 LIMIT $2)"
            );
            let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;
            sqlx::query(AssertSqlSafe("SET LOCAL statement_timeout = '30s'"))
                .execute(&mut *tx)
                .await
                .map_err(|e| self.db_err(&e))?;
            let result = sqlx::query(AssertSqlSafe(items_sql.as_str()))
                .bind(cutoff_secs)
                .bind(i64::from(batch_size))
                .execute(&mut *tx)
                .await
                .map_err(|e| self.db_err(&e))?;
            stats.items = result.rows_affected();
            tx.commit().await.map_err(|e| self.db_err(&e))?;
        }

        // Sweep pending_approvals table
        let approvals_table = pending_approvals_table(&self.tables.responses);
        let approvals_sql = format!(
            "DELETE FROM {approvals_table} WHERE (tableoid, ctid) IN (SELECT tableoid, ctid FROM {approvals_table} WHERE created_at < $1 LIMIT $2)"
        );
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;
        sqlx::query(AssertSqlSafe("SET LOCAL statement_timeout = '30s'"))
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        let result = sqlx::query(AssertSqlSafe(approvals_sql.as_str()))
            .bind(cutoff_secs)
            .bind(i64::from(batch_size))
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        stats.pending_approvals = result.rows_affected();
        tx.commit().await.map_err(|e| self.db_err(&e))?;

        // Sweep events table
        let events_table_name = events_table(&self.tables.responses);
        let events_sql = format!(
            "DELETE FROM {events_table_name} WHERE (tableoid, ctid) IN (SELECT tableoid, ctid FROM {events_table_name} WHERE created_at < $1 LIMIT $2)"
        );
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;
        sqlx::query(AssertSqlSafe("SET LOCAL statement_timeout = '30s'"))
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        let result = sqlx::query(AssertSqlSafe(events_sql.as_str()))
            .bind(cutoff_secs)
            .bind(i64::from(batch_size))
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        stats.events = result.rows_affected();
        tx.commit().await.map_err(|e| self.db_err(&e))?;

        Ok(stats)
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "async_trait counts the store method group as one expansion"
)]
#[async_trait]
impl ConversationItemStore for PostgresResponseStore {
    async fn create_conversation_with_items(
        &self,
        record: &ConversationRecord,
        items: &[ConversationItemRecord],
    ) -> Result<(), StoreError> {
        require_matching_item_scope(&record.owner, &record.conversation_id, items)?;
        let metadata = serde_json::to_string(&record.metadata).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let messages = serde_json::to_string(&record.messages).map_err(|e| StoreError::Serialization(e.to_string()))?;
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;
        let sql = format!(
            "INSERT INTO {} (conversation_id, tenant_id, owner_issuer, owner_subject, created_at, metadata, messages) VALUES ($1, $2, $3, $4, $5, $6, $7)",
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
            .map_err(|e| self.db_err(&e))?;
        if !items.is_empty() {
            let items_table = self
                .tables
                .items
                .as_deref()
                .ok_or_else(|| StoreError::Unavailable("items table not configured".to_owned()))?;
            Box::pin(self.insert_items_and_sync(
                &mut tx,
                items_table,
                &self.tables.conversations,
                &record.owner,
                &record.conversation_id,
                items,
            ))
            .await?;
        }
        tx.commit().await.map_err(|e| self.db_err(&e))?;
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
            "UPDATE {} SET messages = $1 WHERE conversation_id = $2 AND tenant_id = $3 \
             AND owner_issuer = $4 AND owner_subject = $5 \
             AND (left(messages, 19) <> '{{\"legacy_messages\":' OR messages = $1)",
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
            .map_err(|e| self.db_err(&e))?;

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
            "UPDATE {} SET metadata = $1 WHERE conversation_id = $2 AND tenant_id = $3 \
             AND owner_issuer = $4 AND owner_subject = $5",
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
            .map_err(|e| self.db_err(&e))?;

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
            "UPDATE {} SET messages = $1 WHERE conversation_id = $2 AND tenant_id = $3 \
             AND owner_issuer = $4 AND owner_subject = $5 AND messages = $6 \
             AND (left(messages, 19) <> '{{\"legacy_messages\":' OR messages = $1)",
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
            .map_err(|e| self.db_err(&e))?;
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

        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;

        let sql = format!(
            "INSERT INTO {table} \
             (item_id, tenant_id, owner_issuer, owner_subject, conversation_id, item_data, created_at, position) \
             SELECT $1, tenant_id, owner_issuer, owner_subject, conversation_id, $2, $3, $4 \
             FROM {} \
             WHERE conversation_id = $5 AND tenant_id = $6 AND owner_issuer = $7 AND owner_subject = $8",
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
                .map_err(|e| self.db_err(&e))?;
            if result.rows_affected() != 1 {
                return Err(StoreError::Database(
                    "conversation item owner does not match its parent".to_owned(),
                ));
            }
        }

        tx.commit().await.map_err(|e| self.db_err(&e))?;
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
                 WHERE tenant_id = $1 AND owner_issuer = $2 AND owner_subject = $3 AND conversation_id = $4 \
                   AND (position {cursor_operator} $5 \
                        OR (position = $6 AND item_id {cursor_operator} $7)) \
                 ORDER BY position {direction}, item_id {direction} \
                 LIMIT $8"
            );
            sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .bind(conversation_id)
                .bind(position)
                .bind(position)
                .bind(item_id)
                .bind(i64::from(limit))
                .fetch_all(&self.pool)
                .await
                .map_err(|e| self.db_err(&e))?
        } else {
            let sql = format!(
                "SELECT item_id, tenant_id, owner_issuer, owner_subject, conversation_id, item_data, created_at, position \
                 FROM {table} \
                 WHERE tenant_id = $1 AND owner_issuer = $2 AND owner_subject = $3 AND conversation_id = $4 \
                 ORDER BY position {direction}, item_id {direction} \
                 LIMIT $5"
            );
            sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .bind(conversation_id)
                .bind(i64::from(limit))
                .fetch_all(&self.pool)
                .await
                .map_err(|e| self.db_err(&e))?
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

        let sql = format!(
            "SELECT item_id FROM {table} \
             WHERE tenant_id = $1 AND owner_issuer = $2 AND owner_subject = $3 \
               AND conversation_id = $4 AND item_id = ANY($5)"
        );

        let ids: Vec<&str> = item_ids.to_vec();
        sqlx::query_scalar::<_, String>(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .bind(&ids)
            .fetch_all(&self.pool)
            .await
            .map_err(|e| self.db_err(&e))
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
             WHERE item_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 \
               AND conversation_id = $5"
        );

        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(item_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| self.db_err(&e))?;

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
            "DELETE FROM {table} WHERE item_id = $1 AND tenant_id = $2 AND owner_issuer = $3 \
             AND owner_subject = $4 AND conversation_id = $5"
        );

        let result = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(item_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .execute(&self.pool)
            .await
            .map_err(|e| self.db_err(&e))?;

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
             WHERE item_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 \
               AND conversation_id = $5"
        );

        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(item_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| self.db_err(&e))?;

        row.map(|r| r.try_get("position").map_err(|e| self.db_err(&e)))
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
             WHERE tenant_id = $1 AND owner_issuer = $2 AND owner_subject = $3 AND conversation_id = $4"
        );

        let row = sqlx::query(AssertSqlSafe(sql.as_str()))
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .fetch_one(&self.pool)
            .await
            .map_err(|e| self.db_err(&e))?;

        row.try_get("max_pos").map_err(|e| self.db_err(&e))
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
        self.delete_item_and_sync_messages_inner(owner, conversation_id, item_id)
            .await
    }
}

#[expect(
    clippy::multiple_inherent_impl,
    reason = "transactional cache helpers sit beside their trait implementation"
)]
impl PostgresResponseStore {
    /// Preflight and reconstruct a conversation in one stable read transaction.
    /// The size-only query runs before any JSON column is returned to the process.
    #[expect(
        clippy::too_many_lines,
        reason = "one read transaction keeps the size preflight and reconstruction on the same snapshot"
    )]
    #[cfg_attr(
        feature = "postgres",
        expect(
            clippy::large_stack_frames,
            reason = "the async_trait boundary boxes this single-snapshot reconstruction future"
        )
    )]
    async fn conversation_record_within(
        &self,
        owner: &StateOwner,
        conversation_id: &str,
        max_bytes: usize,
    ) -> Result<Option<ConversationRecord>, StoreError> {
        // `usize::MAX` is used by unbudgeted callers to request reconstruction
        // without an effective size ceiling. PostgreSQL byte lengths are signed
        // 64-bit values, so saturating preserves that meaning.
        let limit = i64::try_from(max_bytes).unwrap_or(i64::MAX);
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        let (message_bytes, item_bytes, item_exists) = if let Some(table) = self.tables.items.as_deref() {
            let item_scope = "i.conversation_id = c.conversation_id AND i.tenant_id = c.tenant_id \
                 AND i.owner_issuer = c.owner_issuer AND i.owner_subject = c.owner_subject";
            (
                format!(
                    "CASE WHEN left(c.messages, 19) = '{{\"legacy_messages\":' \
                       THEN octet_length(c.messages)::bigint - 20 \
                       WHEN EXISTS (SELECT 1 FROM {table} i WHERE {item_scope}) THEN 0 \
                       ELSE octet_length(c.messages)::bigint END"
                ),
                format!(
                    "COALESCE((SELECT SUM(octet_length(i.item_data)::bigint) FROM {table} i \
                       WHERE {item_scope}), 0::bigint)"
                ),
                format!("EXISTS (SELECT 1 FROM {table} i WHERE {item_scope})"),
            )
        } else {
            (
                "CASE WHEN left(c.messages, 19) = '{\"legacy_messages\":' \
                   THEN octet_length(c.messages)::bigint - 20 \
                   ELSE octet_length(c.messages)::bigint END"
                    .to_owned(),
                "0::bigint".to_owned(),
                "FALSE".to_owned(),
            )
        };
        let raw_size = format!("octet_length(c.metadata)::bigint + ({message_bytes}) + ({item_bytes})");
        let size_sql = format!(
            "SELECT ({raw_size}) <= $5 AS within_limit FROM {} c \
             WHERE c.conversation_id = $1 AND c.tenant_id = $2 \
               AND c.owner_issuer = $3 AND c.owner_subject = $4",
            self.tables.conversations
        );
        let size_row = Box::pin(
            sqlx::query(AssertSqlSafe(size_sql.as_str()))
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .bind(limit)
                .fetch_optional(&mut *tx),
        )
        .await
        .map_err(|e| self.db_err(&e))?;
        let Some(size_row) = size_row else {
            return Ok(None);
        };
        let fits: bool = size_row.try_get("within_limit").map_err(|e| self.db_err(&e))?;
        if !fits {
            return Err(StoreError::PayloadTooLarge);
        }

        // Item rows supersede the old snapshot except for an explicitly wrapped
        // legacy prefix. Project stale snapshots away before transferring them.
        let messages_projection = if self.tables.items.is_some() {
            format!(
                "CASE WHEN {item_exists} AND left(c.messages, 19) <> '{{\"legacy_messages\":' \
                 THEN '[]' ELSE c.messages END"
            )
        } else {
            "c.messages".to_owned()
        };
        let record_sql = format!(
            "SELECT c.conversation_id, c.tenant_id, c.owner_issuer, c.owner_subject, c.created_at, \
                    c.metadata, ({messages_projection}) AS messages \
             FROM {} c WHERE c.conversation_id = $1 AND c.tenant_id = $2 \
               AND c.owner_issuer = $3 AND c.owner_subject = $4",
            self.tables.conversations
        );
        let row = Box::pin(
            sqlx::query(AssertSqlSafe(record_sql.as_str()))
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .fetch_optional(&mut *tx),
        )
        .await
        .map_err(|e| self.db_err(&e))?;
        let Some(row) = row else {
            return Ok(None);
        };
        let mut record = row_to_conversation_record(&row)?;
        let mut item_rows = Vec::new();
        if let Some(table) = self.tables.items.as_deref() {
            let items_sql = format!(
                "SELECT item_data FROM {table} WHERE conversation_id = $1 AND tenant_id = $2 \
                 AND owner_issuer = $3 AND owner_subject = $4 ORDER BY position ASC, item_id ASC"
            );
            let mut rows = Box::pin(
                sqlx::query_scalar::<_, String>(AssertSqlSafe(items_sql.as_str()))
                    .bind(conversation_id)
                    .bind(owner.tenant_id())
                    .bind(owner.issuer())
                    .bind(owner.subject())
                    .fetch(&mut *tx),
            );
            while let Some(json) = rows.try_next().await.map_err(|e| self.db_err(&e))? {
                item_rows.push(serde_json::from_str(&json).map_err(|e| StoreError::Serialization(e.to_string()))?);
            }
        }
        record.messages = serde_json::Value::Array(super::reconstruct_conversation_history(record.messages, item_rows));
        if !json_values_fit(&[&record.metadata, &record.messages], max_bytes) {
            return Err(StoreError::PayloadTooLarge);
        }
        Box::pin(tx.commit()).await.map_err(|e| self.db_err(&e))?;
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
        any(feature = "postgres", feature = "postgres-cert-auth"),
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
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        let (message_bytes, item_bytes, item_exists) = if let Some(table) = self.tables.items.as_deref() {
            let item_scope = "i.conversation_id = c.conversation_id AND i.tenant_id = c.tenant_id \
                 AND i.owner_issuer = c.owner_issuer AND i.owner_subject = c.owner_subject";
            (
                format!(
                    "CASE WHEN left(c.messages, 19) = '{{\"legacy_messages\":' \
                       THEN octet_length(c.messages)::bigint \
                       WHEN EXISTS (SELECT 1 FROM {table} i WHERE {item_scope}) THEN 2 \
                       ELSE octet_length(c.messages)::bigint END"
                ),
                format!(
                    "COALESCE((SELECT SUM(octet_length(i.item_data)::bigint) FROM {table} i \
                       WHERE {item_scope}), 0::bigint)"
                ),
                format!("EXISTS (SELECT 1 FROM {table} i WHERE {item_scope})"),
            )
        } else {
            (
                "octet_length(c.messages)::bigint".to_owned(),
                "0::bigint".to_owned(),
                "FALSE".to_owned(),
            )
        };
        let raw_size = format!("octet_length(c.metadata)::bigint + ({message_bytes}) + ({item_bytes})");
        let size_sql = format!(
            "SELECT ({raw_size}) <= $5 AS within_limit FROM {} c \
             WHERE c.conversation_id = $1 AND c.tenant_id = $2 \
               AND c.owner_issuer = $3 AND c.owner_subject = $4",
            self.tables.conversations
        );
        let size_row = Box::pin(
            sqlx::query(AssertSqlSafe(size_sql.as_str()))
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .bind(limit)
                .fetch_optional(&mut *tx),
        )
        .await
        .map_err(|e| self.db_err(&e))?;
        let Some(size_row) = size_row else {
            return Ok(None);
        };
        let fits: bool = size_row.try_get("within_limit").map_err(|e| self.db_err(&e))?;
        if !fits {
            return Err(StoreError::PayloadTooLarge);
        }

        let messages_projection = if self.tables.items.is_some() {
            format!(
                "CASE WHEN {item_exists} AND left(c.messages, 19) <> '{{\"legacy_messages\":' \
                 THEN '[]' ELSE c.messages END"
            )
        } else {
            "c.messages".to_owned()
        };
        let record_sql = format!(
            "SELECT c.conversation_id, c.tenant_id, c.owner_issuer, c.owner_subject, c.created_at, \
                    c.metadata, ({messages_projection}) AS messages \
             FROM {} c WHERE c.conversation_id = $1 AND c.tenant_id = $2 \
               AND c.owner_issuer = $3 AND c.owner_subject = $4",
            self.tables.conversations
        );
        let row = Box::pin(
            sqlx::query(AssertSqlSafe(record_sql.as_str()))
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .fetch_optional(&mut *tx),
        )
        .await
        .map_err(|e| self.db_err(&e))?;
        let Some(row) = row else {
            return Ok(None);
        };
        let metadata_json: String = row.try_get("metadata").map_err(|e| self.db_err(&e))?;
        let messages_json: String = row.try_get("messages").map_err(|e| self.db_err(&e))?;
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
                "SELECT item_data FROM {table} WHERE conversation_id = $1 AND tenant_id = $2 \
                 AND owner_issuer = $3 AND owner_subject = $4 ORDER BY position ASC, item_id ASC"
            );
            let mut rows = Box::pin(
                sqlx::query_scalar::<_, String>(AssertSqlSafe(items_sql.as_str()))
                    .bind(conversation_id)
                    .bind(owner.tenant_id())
                    .bind(owner.issuer())
                    .bind(owner.subject())
                    .fetch(&mut *tx),
            );
            while let Some(json) = rows.try_next().await.map_err(|e| self.db_err(&e))? {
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
            conversation_id: row.try_get("conversation_id").map_err(|e| self.db_err(&e))?,
            owner: row_to_owner(&row)?,
            created_at: row.try_get("created_at").map_err(|e| self.db_err(&e))?,
            metadata,
            messages,
        };
        Box::pin(tx.commit()).await.map_err(|e| self.db_err(&e))?;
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
            return Ok(Box::pin(self.get_conversation_record(owner, conversation_id))
                .await?
                .map(|record| super::reconstruct_conversation_history(record.messages, Vec::new())));
        };
        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        let exists_sql = format!(
            "SELECT 1 FROM {} WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
            self.tables.conversations
        );
        let exists = Box::pin(
            sqlx::query(AssertSqlSafe(exists_sql.as_str()))
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .fetch_optional(&mut *tx),
        )
        .await
        .map_err(|e| self.db_err(&e))?;
        if exists.is_none() {
            return Ok(None);
        }
        let select_sql = format!(
            "SELECT item_data FROM {table} WHERE conversation_id = $1 AND tenant_id = $2 \
             AND owner_issuer = $3 AND owner_subject = $4 ORDER BY position ASC, item_id ASC"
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
            while let Some(json) = rows.try_next().await.map_err(|e| self.db_err(&e))? {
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
            "CASE WHEN left(messages, 19) = '{\"legacy_messages\":' THEN messages ELSE '[]' END"
        };
        let legacy_sql = format!(
            "SELECT {projection} FROM {} WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
            self.tables.conversations
        );
        let json = Box::pin(
            sqlx::query_scalar::<_, String>(AssertSqlSafe(legacy_sql.as_str()))
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .fetch_one(&mut *tx),
        )
        .await
        .map_err(|e| self.db_err(&e))?;
        let snapshot = serde_json::from_str(&json).map_err(|e| StoreError::Serialization(e.to_string()))?;
        history = super::reconstruct_conversation_history(snapshot, history);
        Box::pin(tx.commit()).await.map_err(|e| self.db_err(&e))?;
        Ok(Some(history))
    }

    /// Append items and migrate a cache-only legacy prefix in one transaction.
    #[expect(
        clippy::too_many_lines,
        reason = "transactional insert and bounded append share one lock"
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

        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;

        let lock_sql = format!(
            "SELECT 1 FROM {conv_table} \
             WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 \
             FOR UPDATE"
        );
        let locked = Box::pin(
            sqlx::query(AssertSqlSafe(lock_sql.as_str()))
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .fetch_optional(&mut *tx),
        )
        .await
        .map_err(|e| self.db_err(&e))?;
        if locked.is_none() {
            return Err(StoreError::NotFound);
        }

        if items.is_empty() {
            Box::pin(tx.commit()).await.map_err(|e| self.db_err(&e))?;
            return Ok(());
        }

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
             WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4) \
             THEN NULL WHEN octet_length(messages)::bigint <= $5 THEN messages ELSE NULL END AS cached, \
             CASE WHEN NOT EXISTS (SELECT 1 FROM {items_table} \
             WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4) \
             AND messages IS NOT NULL AND octet_length(messages)::bigint > $5 THEN TRUE ELSE FALSE END AS legacy_too_large \
             FROM {conv_table} WHERE conversation_id = $1 AND tenant_id = $2 \
             AND owner_issuer = $3 AND owner_subject = $4"
        );
        let writable = Box::pin(
            sqlx::query(AssertSqlSafe(scope_sql.as_str()))
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .bind(max_legacy_json_bytes)
                .fetch_optional(&mut *tx),
        )
        .await
        .map_err(|e| self.db_err(&e))?;
        let writable = writable.ok_or(StoreError::NotFound)?;
        let legacy_too_large: bool = writable.try_get("legacy_too_large").map_err(|e| self.db_err(&e))?;
        if legacy_too_large {
            return Err(StoreError::PayloadTooLarge);
        }
        let cached: Option<String> = writable.try_get("cached").map_err(|e| self.db_err(&e))?;
        if let Some(json) = cached {
            if let Some(remaining) = remaining_budget {
                let cache_charge = json_payload_charge(json.as_bytes(), remaining)?;
                let remaining = remaining.checked_sub(cache_charge).ok_or(StoreError::PayloadTooLarge)?;
                // The first append wraps a cache-only array as an explicit legacy
                // prefix; reserve the object/key overhead before parsing it.
                if json.trim_start().starts_with('[') {
                    let wrapper_charge = retained_charge(20, 2).ok_or(StoreError::PayloadTooLarge)?;
                    if wrapper_charge > remaining {
                        return Err(StoreError::PayloadTooLarge);
                    }
                }
            }
            Box::pin(pg_preserve_legacy_prefix(self, &mut tx, owner, conversation_id, &json)).await?;
        }

        Box::pin(self.insert_items_and_sync(&mut tx, items_table, conv_table, owner, conversation_id, items)).await?;

        Box::pin(tx.commit()).await.map_err(|e| self.db_err(&e))?;
        Ok(())
    }

    /// Delete one item and rebuild its conversation cache transactionally.
    #[expect(
        clippy::too_many_lines,
        reason = "transactional delete and cache update share one lock"
    )]
    async fn delete_item_and_sync_messages_inner(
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

        let mut tx = Box::pin(self.pool.begin()).await.map_err(|e| self.db_err(&e))?;

        let lock_sql = format!(
            "SELECT conversation_id, created_at, metadata FROM {conv_table} \
             WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 \
             FOR UPDATE"
        );
        let locked = sqlx::query(AssertSqlSafe(lock_sql.as_str()))
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_optional(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;
        let row = locked.ok_or(StoreError::NotFound)?;
        let metadata: String = row.try_get("metadata").map_err(|e| self.db_err(&e))?;
        let snapshot = ConversationSnapshot {
            conversation_id: row.try_get("conversation_id").map_err(|e| self.db_err(&e))?,
            created_at: row.try_get("created_at").map_err(|e| self.db_err(&e))?,
            metadata: serde_json::from_str(&metadata).map_err(|e| StoreError::Serialization(e.to_string()))?,
        };

        let delete_sql = format!(
            "DELETE FROM {items_table} \
             WHERE item_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 \
               AND conversation_id = $5"
        );
        let result = sqlx::query(AssertSqlSafe(delete_sql.as_str()))
            .bind(item_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .bind(conversation_id)
            .execute(&mut *tx)
            .await
            .map_err(|e| self.db_err(&e))?;

        if result.rows_affected() == 0 {
            tx.commit().await.map_err(|e| self.db_err(&e))?;
            return Ok(None);
        }

        pg_invalidate_messages(&mut tx, conv_table, owner, conversation_id).await?;

        tx.commit().await.map_err(|e| self.db_err(&e))?;
        Ok(Some(snapshot))
    }
}

// -----------------------------------------------------------------------------
// Transactional Helpers
// -----------------------------------------------------------------------------

/// Keep prefix preparation and its SQL future out of the append stack frame.
async fn pg_preserve_legacy_prefix(
    store: &PostgresResponseStore,
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    owner: &StateOwner,
    conversation_id: &str,
    json: &str,
) -> Result<(), StoreError> {
    if let Some(prefix) = pg_prepare_legacy_prefix(json)? {
        let conv_table = &store.tables.conversations;
        let sql = format!(
            "UPDATE {conv_table} SET messages = $1 WHERE conversation_id = $2 AND tenant_id = $3 AND owner_issuer = $4 AND owner_subject = $5"
        );
        Box::pin(
            sqlx::query(AssertSqlSafe(sql.as_str()))
                .bind(prefix)
                .bind(conversation_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .execute(&mut **tx),
        )
        .await
        .map_err(|e| store.db_err(&e))?;
    }
    Ok(())
}

/// Prepare the one-time legacy copy outside the async transaction frame.
fn pg_prepare_legacy_prefix(json: &str) -> Result<Option<String>, StoreError> {
    let cached: serde_json::Value = serde_json::from_str(json).map_err(|e| StoreError::Serialization(e.to_string()))?;
    if cached.as_array().is_some_and(|messages| !messages.is_empty()) {
        // The first append is the only mutation that copies a legacy prefix.
        return serde_json::to_string(&serde_json::json!({"legacy_messages": cached}))
            .map(Some)
            .map_err(|e| StoreError::Serialization(e.to_string()));
    }
    if !cached.is_null()
        && !cached.is_array()
        && !cached.get("legacy_messages").is_some_and(serde_json::Value::is_array)
    {
        return Err(StoreError::Serialization(
            "invalid legacy conversation history".to_owned(),
        ));
    }
    Ok(None)
}

/// Clear a stale array while preserving the canonical internal prefix written
/// at first append. The caller holds the owner-scoped parent row lock, so an
/// unchanged empty cache or prefix needs no conversation-row update.
async fn pg_invalidate_messages(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    conv_table: &str,
    owner: &StateOwner,
    conversation_id: &str,
) -> Result<(), StoreError> {
    let update_sql = format!(
        "UPDATE {conv_table} SET messages = '[]' \
         WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 \
         AND (messages IS NULL OR (messages <> '[]' AND left(messages, 19) <> '{{\"legacy_messages\":'))"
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

/// Build the batched insert SQL for the durable SSE event log.
///
/// The owner triple and response id are shared scalars (`$1`-`$4`); the
/// per-event columns arrive as five position-paired arrays expanded by `UNNEST`
/// (`$5`-`$9`), so one statement inserts an entire chunk regardless of event
/// count. Owner scoping and parent existence are guaranteed by the caller's
/// `FOR SHARE` lock ([`events_parent_lock_sql`]) rather than a per-row
/// `WHERE EXISTS`; `ON CONFLICT DO NOTHING` keeps a re-released chunk idempotent
/// instead of raising a duplicate-key error.
fn events_insert_sql(responses_table: &str) -> String {
    let table = events_table(responses_table);
    format!(
        "INSERT INTO {table} \
         (tenant_id, owner_issuer, owner_subject, response_id, sequence_number, event_type, payload, \
         terminal, created_at) \
         SELECT $1, $2, $3, $4, ev.seq, ev.event_type, ev.payload, ev.terminal, ev.created_at \
         FROM UNNEST($5::text[], $6::text[], $7::bytea[], $8::int8[], $9::int8[]) \
           AS ev(seq, event_type, payload, terminal, created_at) \
         ON CONFLICT (response_id, sequence_number) DO NOTHING"
    )
}

/// Lock the parent response row `FOR SHARE` before appending its events.
///
/// `append_events` runs under READ COMMITTED, so without this lock the batched
/// [`events_insert_sql`] could attach events to a parent that a concurrent
/// `delete_response` removes an instant later, leaving orphaned event payloads
/// behind after the delete reports success. Taking a `FOR SHARE` lock on the
/// parent row at the start of the append transaction conflicts with the
/// exclusive row lock `DELETE` acquires, so the two transactions serialize:
/// either the parent is already gone (the append becomes a no-op) or it stays
/// pinned until the append commits, after which the delete's own
/// `DELETE FROM {responses}_events` removes the freshly written rows. This lock
/// is also the sole owner/existence guard for the insert, which no longer
/// carries a per-row `WHERE EXISTS`.
fn events_parent_lock_sql(responses_table: &str) -> String {
    format!(
        "SELECT 1 FROM {responses_table} \
         WHERE id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 \
         FOR SHARE"
    )
}

/// Fixed-width, zero-padded decimal form of an event sequence number.
///
/// The event-log primary key stores `sequence_number` as TEXT because the key
/// column folding contract requires TEXT affinity. Zero-padding to the width of
/// `u64::MAX` (20 digits) makes lexical ordering identical to numeric ordering,
/// so `ORDER BY sequence_number` and a `sequence_number > $N` cursor are exact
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
fn row_to_pending_approval_record(row: &PgRow) -> Result<PendingApprovalRecord, StoreError> {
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
fn row_to_response_record(row: &PgRow) -> Result<ResponseRecord, StoreError> {
    row_to_response_record_with_limit(row, None)
}

/// Decode a response row while enforcing the aggregate encoded and decoded limit.
fn row_to_response_record_bounded(row: &PgRow, max_bytes: usize) -> Result<ResponseRecord, StoreError> {
    row_to_response_record_with_limit(row, Some(max_bytes))
}

/// Decode a response row, charging each JSON column against the remaining
/// allowance and returning the total measured charge.
#[expect(
    clippy::too_many_lines,
    reason = "each JSON column is charged and decoded in sequence"
)]
fn row_to_response_record_budgeted(
    row: &PgRow,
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
fn row_to_response_record_with_limit(row: &PgRow, max_bytes: Option<usize>) -> Result<ResponseRecord, StoreError> {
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
fn row_to_event_record(row: &PgRow) -> Result<ResponseEventRecord, StoreError> {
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
fn row_to_conversation_item_record(row: &PgRow) -> Result<ConversationItemRecord, StoreError> {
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
fn row_to_conversation_record(row: &PgRow) -> Result<ConversationRecord, StoreError> {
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
fn row_to_owner(row: &PgRow) -> Result<StateOwner, StoreError> {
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
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    #[expect(clippy::too_many_lines, reason = "one cache-state matrix observes row updates")]
    async fn invalidation_updates_only_stale_or_null_caches() {
        let url = std::env::var("DATABASE_URL").expect("disposable test database");
        let pool = PgPoolOptions::new().connect(&url).await.unwrap();
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
        let mut tx = pool.begin().await.unwrap();
        sqlx::query(
            "CREATE TEMP TABLE nullable_conversations AS SELECT 'c'::text AS conversation_id, \
             'tenant'::text AS tenant_id, 'issuer'::text AS owner_issuer, 'subject'::text AS owner_subject, \
             NULL::text AS messages",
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
                "UPDATE nullable_conversations SET messages = $1 \
                 WHERE conversation_id = $2 AND tenant_id = $3 AND owner_issuer = $4 AND owner_subject = $5",
            )
            .bind(cache)
            .bind("c")
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .execute(&mut *tx)
            .await
            .unwrap();
            let updates_before: i64 = sqlx::query_scalar(
                "SELECT pg_stat_get_xact_tuples_updated('pg_temp.nullable_conversations'::regclass)",
            )
            .fetch_one(&mut *tx)
            .await
            .unwrap();
            pg_invalidate_messages(&mut tx, "nullable_conversations", &owner, "c")
                .await
                .unwrap();
            let updates_after: i64 = sqlx::query_scalar(
                "SELECT pg_stat_get_xact_tuples_updated('pg_temp.nullable_conversations'::regclass)",
            )
            .fetch_one(&mut *tx)
            .await
            .unwrap();
            assert_eq!(updates_after - updates_before, writes, "cache: {cache:?}");
            let messages: Option<String> = sqlx::query_scalar(
                "SELECT messages FROM nullable_conversations \
                 WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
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
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    #[expect(
        clippy::too_many_lines,
        reason = "concurrent initialization and single-connection regression"
    )]
    async fn shared_startup_serializes_schema_initialization() {
        let url = std::env::var("DATABASE_URL").expect("disposable test database");
        let suffix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let responses = format!("shared_responses_{suffix}");
        let conversations = format!("shared_conversations_{suffix}");
        let items = format!("shared_items_{suffix}");
        let tls = PgTlsConfig {
            ssl_mode: Some(SslMode::Disable),
            ..PgTlsConfig::default()
        };
        // One connection proves schema checks stay on the transaction's connection.
        let pool = PoolConfig {
            max_connections: Some(1),
            ..PoolConfig::default()
        };
        let start =
            || PostgresResponseStore::new(&url, &responses, &conversations, Some(&items), &tls, Some(&pool), None);
        let stores = tokio::time::timeout(
            std::time::Duration::from_secs(40),
            futures::future::join_all((0..8).map(|_| start())),
        )
        .await
        .expect("concurrent schema initialization must finish");
        for store in stores {
            let store = store.expect("every runtime must initialize the same tables");
            let sql = format!("SELECT count(*) FROM {}", schema_version_table(&responses));
            let versions: i64 = sqlx::query_scalar(AssertSqlSafe(sql.as_str()))
                .fetch_one(&store.pool)
                .await
                .unwrap();
            assert_eq!(versions, 1);
            store.close().await;
        }
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn shared_schema_failure_rolls_back_initialization() {
        let url = std::env::var("DATABASE_URL").expect("disposable test database");
        let pool = Box::pin(PgPoolOptions::new().connect(&url)).await.unwrap();
        let suffix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let responses = format!("rollback_responses_{suffix}");
        let conversations = format!("rollback_conversations_{suffix}");
        let sql = format!("CREATE TABLE {conversations} (conversation_id TEXT PRIMARY KEY)");
        sqlx::query(AssertSqlSafe(sql.as_str())).execute(&pool).await.unwrap();
        let tls = PgTlsConfig {
            ssl_mode: Some(SslMode::Disable),
            ..PgTlsConfig::default()
        };
        assert!(
            PostgresResponseStore::new(&url, &responses, &conversations, None, &tls, None, None)
                .await
                .is_err()
        );
        let table: Option<String> = sqlx::query_scalar("SELECT to_regclass($1)::text")
            .bind(&responses)
            .fetch_one(&pool)
            .await
            .unwrap();
        assert!(table.is_none(), "failed initialization must not leave partial tables");
        pool.close().await;
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    #[expect(clippy::too_many_lines, reason = "shared PostgreSQL ownership matrix")]
    async fn shared_database_enforces_tenant_and_principal_ownership() {
        let url = std::env::var("DATABASE_URL").expect("disposable test database");
        let suffix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let responses = format!("owner_responses_{suffix}");
        let conversations = format!("owner_conversations_{suffix}");
        let items = format!("owner_items_{suffix}");
        let tls = PgTlsConfig {
            ssl_mode: Some(SslMode::Disable),
            ..PgTlsConfig::default()
        };
        let first = PostgresResponseStore::new(&url, &responses, &conversations, Some(&items), &tls, None, None)
            .await
            .unwrap();
        let second = PostgresResponseStore::new(&url, &responses, &conversations, Some(&items), &tls, None, None)
            .await
            .unwrap();
        let owner = StateOwner::from_trusted_parts("tenant-uid", "issuer", "alice").unwrap();
        let response = ResponseRecord {
            id: "resp_shared".to_owned(),
            owner: owner.clone(),
            created_at: 1,
            model: "mock".to_owned(),
            response_object: serde_json::json!({"id": "resp_shared"}),
            input: serde_json::json!([{"role": "user", "content": "original"}]),
            messages: serde_json::json!([{"role": "assistant", "content": "history"}]),
        };
        first.upsert_response(&response).await.unwrap();
        first
            .upsert_conversation(&ConversationRecord {
                conversation_id: "conv_shared".to_owned(),
                owner: owner.clone(),
                created_at: 1,
                metadata: serde_json::json!({}),
                messages: serde_json::json!([]),
            })
            .await
            .unwrap();
        let item = ConversationItemRecord {
            conversation_id: "conv_shared".to_owned(),
            owner: owner.clone(),
            item_id: "item_shared".to_owned(),
            created_at: 1,
            position: 0,
            item_data: serde_json::json!({"id": "item_shared", "type": "message", "role": "user", "content": []}),
        };
        first
            .create_items_and_sync_messages(&owner, "conv_shared", std::slice::from_ref(&item))
            .await
            .unwrap();
        for foreign in [
            StateOwner::from_trusted_parts("other-tenant-uid", "issuer", "alice").unwrap(),
            StateOwner::from_trusted_parts("replacement-tenant-uid", "issuer", "alice").unwrap(),
            StateOwner::from_trusted_parts("tenant-uid", "issuer", "bob").unwrap(),
            StateOwner::from_trusted_parts("tenant-uid", "other-issuer", "alice").unwrap(),
        ] {
            assert!(second.get_response(&foreign, "resp_shared").await.unwrap().is_none());
            assert!(!second.delete_response(&foreign, "resp_shared").await.unwrap());
            assert!(
                ConversationItemStore::get_conversation(&second, &foreign, "conv_shared")
                    .await
                    .unwrap()
                    .is_none()
            );
            assert!(
                second
                    .conversation_history(&foreign, "conv_shared")
                    .await
                    .unwrap()
                    .is_none()
            );
            assert!(
                second
                    .list_conversation_items(&foreign, "conv_shared", None, 20, true)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert!(
                second
                    .get_conversation_item(&foreign, "conv_shared", "item_shared")
                    .await
                    .unwrap()
                    .is_none()
            );
            assert!(
                !second
                    .delete_conversation_item(&foreign, "conv_shared", "item_shared")
                    .await
                    .unwrap()
            );
            assert!(
                !ConversationItemStore::delete_conversation(&second, &foreign, "conv_shared")
                    .await
                    .unwrap()
            );
            assert!(matches!(
                second
                    .create_items_and_sync_messages(&foreign, "conv_shared", &[])
                    .await,
                Err(StoreError::NotFound)
            ));
        }
        let loaded = second.get_response(&owner, "resp_shared").await.unwrap().unwrap();
        assert_eq!(loaded.input, response.input);
        assert_eq!(loaded.messages, response.messages);
        assert_eq!(
            second
                .list_conversation_items(&owner, "conv_shared", None, 20, true)
                .await
                .unwrap()
                .len(),
            1
        );
        assert!(second.delete_response(&owner, "resp_shared").await.unwrap());
        assert!(
            ConversationItemStore::delete_conversation(&second, &owner, "conv_shared")
                .await
                .unwrap()
        );
        first.close().await;
        second.close().await;
    }

    #[tokio::test]
    #[ignore = "requires local PostgreSQL via DATABASE_URL"]
    async fn history_read_cancellation_releases_partial_progress() {
        tokio::time::timeout(std::time::Duration::from_secs(40), history_read_cleanup(true))
            .await
            .expect("cancelled history read must release its only connection");
    }

    #[tokio::test]
    #[ignore = "requires local PostgreSQL via DATABASE_URL"]
    async fn history_read_error_releases_partial_progress() {
        tokio::time::timeout(std::time::Duration::from_secs(40), history_read_cleanup(false))
            .await
            .expect("failed history read must release its only connection");
    }

    #[tokio::test]
    #[ignore = "requires local PostgreSQL via DATABASE_URL"]
    #[expect(clippy::too_many_lines, reason = "linear SQL mutation regression assertions")]
    async fn mutations_do_not_materialize_corrupt_history() {
        let url = std::env::var("DATABASE_URL").expect("local test database");
        let store = PostgresResponseStore::new(
            &url,
            "history_test_responses",
            "history_test_conversations",
            Some("history_test_items"),
            &PgTlsConfig {
                ssl_mode: Some(SslMode::Disable),
                ..PgTlsConfig::default()
            },
            None,
            None,
        )
        .await
        .unwrap();
        let owner = StateOwner::from_trusted_parts("history-test", "issuer", "subject").unwrap();
        let conversation_id = format!(
            "history_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        store
            .upsert_conversation(&ConversationRecord {
                owner: owner.clone(),
                conversation_id: conversation_id.clone(),
                created_at: 1,
                metadata: serde_json::json!({}),
                messages: serde_json::json!([]),
            })
            .await
            .unwrap();
        let item = |id: &str| ConversationItemRecord {
            owner: owner.clone(),
            conversation_id: conversation_id.clone(),
            item_id: format!("{conversation_id}_{id}"),
            created_at: 1,
            position: 0,
            item_data: serde_json::json!({"id": id}),
        };
        let old = item("old");
        let new = item("new");
        store
            .create_items_and_sync_messages(&owner, &conversation_id, std::slice::from_ref(&old))
            .await
            .unwrap();
        sqlx::query("UPDATE history_test_items SET item_data = $1 WHERE item_id = $2")
            .bind("{broken-json")
            .bind(&old.item_id)
            .execute(&store.pool)
            .await
            .unwrap();
        store
            .create_items_and_sync_messages(&owner, &conversation_id, std::slice::from_ref(&new))
            .await
            .unwrap();
        assert!(
            store
                .delete_item_and_sync_messages(&owner, &conversation_id, &new.item_id)
                .await
                .unwrap()
        );
        let raw: String = sqlx::query_scalar("SELECT item_data FROM history_test_items WHERE item_id = $1")
            .bind(&old.item_id)
            .fetch_one(&store.pool)
            .await
            .unwrap();
        assert_eq!(raw, "{broken-json");
        assert_eq!(
            ConversationItemStore::get_conversation(&store, &owner, &conversation_id)
                .await
                .unwrap()
                .unwrap()
                .messages,
            serde_json::json!([])
        );
        assert!(store.conversation_history(&owner, &conversation_id).await.is_err());
        assert!(
            store
                .delete_item_and_sync_messages(&owner, &conversation_id, &old.item_id)
                .await
                .unwrap()
        );
        assert_eq!(
            store.conversation_history(&owner, &conversation_id).await.unwrap(),
            Some(vec![])
        );
        ConversationItemStore::delete_conversation(&store, &owner, &conversation_id)
            .await
            .unwrap();
    }

    #[test]
    fn connect_options_defaults_to_verify_full() {
        let options = pg_connect_options("postgres://user:pass@example.com/db", &PgTlsConfig::default())
            .expect("URL without sslmode should parse");

        assert!(
            matches!(options.get_ssl_mode(), PgSslMode::VerifyFull),
            "default ssl_mode should be VerifyFull"
        );
    }

    #[test]
    fn connect_options_default_overrides_url_sslmode() {
        let options = pg_connect_options(
            "postgres://user:pass@example.com/db?sslmode=prefer",
            &PgTlsConfig::default(),
        )
        .expect("URL with sslmode should parse");

        assert!(
            matches!(options.get_ssl_mode(), PgSslMode::VerifyFull),
            "default VerifyFull should override URL sslmode"
        );
    }

    #[test]
    fn connect_options_uses_explicit_sslmode_override() {
        let tls = PgTlsConfig {
            ssl_mode: Some(SslMode::Disable),
            ..PgTlsConfig::default()
        };
        let options = pg_connect_options("postgres://user:pass@example.com/db?sslmode=verify-full", &tls)
            .expect("URL with override should parse");

        assert!(
            matches!(options.get_ssl_mode(), PgSslMode::Disable),
            "explicit ssl_mode should override URL sslmode"
        );
    }

    #[test]
    fn connect_options_applies_ssl_root_cert() {
        let tls = PgTlsConfig {
            ssl_root_cert: Some("/path/to/ca.pem"),
            ..PgTlsConfig::default()
        };
        pg_connect_options("postgres://user:pass@example.com/db", &tls).expect("ssl_root_cert path should be accepted");
    }

    #[test]
    fn connect_options_applies_client_cert_and_key() {
        let tls = PgTlsConfig {
            ssl_mode: Some(SslMode::VerifyFull),
            ssl_root_cert: Some("/path/to/ca.pem"),
            ssl_client_cert: Some("/path/to/client.pem"),
            ssl_client_key: Some("/path/to/client.key"),
            require_certificate_authentication: false,
        };
        pg_connect_options("postgres://user@example.com/db", &tls).expect("client cert/key paths should be accepted");
    }

    #[test]
    fn connect_options_cert_auth_preserves_addressing() {
        // The compliance-profile rebuild must retain host, port, username, and
        // database while dropping password sources.
        let tls = PgTlsConfig {
            ssl_mode: Some(SslMode::VerifyFull),
            ssl_root_cert: Some("/path/to/ca.pem"),
            ssl_client_cert: Some("/path/to/client.pem"),
            ssl_client_key: Some("/path/to/client.key"),
            require_certificate_authentication: true,
        };
        let options = pg_connect_options("postgres://cert-user@example.com:6543/praxis", &tls)
            .expect("compliance profile URL should parse");

        assert_eq!(options.get_host(), "example.com");
        assert_eq!(options.get_port(), 6543);
        assert_eq!(options.get_username(), "cert-user");
        assert_eq!(options.get_database(), Some("praxis"));
        assert!(matches!(options.get_ssl_mode(), PgSslMode::VerifyFull));
    }

    #[test]
    fn events_parent_lock_scopes_by_owner_and_takes_share_lock() {
        let sql = events_parent_lock_sql("openai_responses");

        // Serializing the append against a concurrent delete depends on a
        // `FOR SHARE` lock on the owned parent row, not the derived event table.
        assert!(
            sql.contains("FROM openai_responses"),
            "locks the parent responses table: {sql}"
        );
        assert!(sql.ends_with("FOR SHARE"), "acquires a shared row lock: {sql}");
        assert!(
            sql.contains("id = $1")
                && sql.contains("tenant_id = $2")
                && sql.contains("owner_issuer = $3")
                && sql.contains("owner_subject = $4"),
            "scopes the lock to the owned response row: {sql}"
        );
    }

    #[test]
    fn events_insert_sql_is_a_single_batched_unnest() {
        let sql = events_insert_sql("openai_responses");

        // One statement inserts an entire chunk, so the terminal frame is never
        // withheld for a per-event round trip.
        assert_eq!(
            sql.matches("INSERT INTO").count(),
            1,
            "the batched append is exactly one INSERT: {sql}"
        );
        assert!(
            sql.contains("INSERT INTO openai_responses_events"),
            "inserts into the derived event-log table: {sql}"
        );
        // Casts must match the event-log DDL column affinities: sequence_number
        // TEXT, event_type TEXT, payload BYTEA, terminal BIGINT, created_at BIGINT.
        assert!(
            sql.contains("UNNEST($5::text[], $6::text[], $7::bytea[], $8::int8[], $9::int8[])"),
            "position-paired arrays cast to the event-log column types: {sql}"
        );
        assert!(
            !sql.contains("WHERE EXISTS"),
            "the parent existence guard is the caller's FOR SHARE lock, not a per-row WHERE EXISTS: {sql}"
        );
        assert!(
            sql.contains("ON CONFLICT (response_id, sequence_number) DO NOTHING"),
            "a re-released chunk stays idempotent: {sql}"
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
        let url = std::env::var("DATABASE_URL").expect("local test database");
        let suffix = if cancel { "cancel" } else { "error" };
        let mut store = PostgresResponseStore::new(
            &url,
            &format!("read_{suffix}_responses"),
            &format!("read_{suffix}_conversations"),
            Some(&format!("read_{suffix}_items")),
            &PgTlsConfig {
                ssl_mode: Some(SslMode::Disable),
                ..PgTlsConfig::default()
            },
            Some(&PoolConfig {
                max_connections: Some(1),
                min_connections: Some(1),
                ..PoolConfig::default()
            }),
            None,
        )
        .await
        .unwrap();
        let conversation_id = format!(
            "read_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
        let legacy = serde_json::json!({"id": "legacy"});
        store
            .upsert_conversation(&ConversationRecord {
                owner: owner.clone(),
                conversation_id: conversation_id.clone(),
                created_at: 1,
                metadata: serde_json::json!({"keep": true}),
                messages: serde_json::json!([legacy]),
            })
            .await
            .unwrap();
        let items: Vec<_> = ["z", "a", "m"]
            .into_iter()
            .map(|id| ConversationItemRecord {
                owner: owner.clone(),
                conversation_id: conversation_id.clone(),
                item_id: format!("{conversation_id}_{id}"),
                created_at: 1,
                position: 0,
                item_data: serde_json::json!({"id": id, "content": "x".repeat(65_536)}),
            })
            .collect();
        store
            .create_items_and_sync_messages(&owner, &conversation_id, &items)
            .await
            .unwrap();
        let table = store.tables.items.as_deref().unwrap();
        // A data-row query missing any owner column is a cross-tenant leak, even
        // in a fixture: scope every write to the owning tenant and principal.
        let update = format!(
            "UPDATE {table} SET item_data = $1 WHERE conversation_id = $2 AND item_id = $3 \
             AND tenant_id = $4 AND owner_issuer = $5 AND owner_subject = $6"
        );
        if !cancel {
            sqlx::query(AssertSqlSafe(update.as_str()))
                .bind("{broken-json")
                .bind(&conversation_id)
                .bind(&items.get(1).unwrap().item_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .execute(&store.pool)
                .await
                .unwrap();
        }
        let before = read_snapshot(&store, &owner, &conversation_id).await;
        // The pool's only connection: capture its server backend pid so recovery
        // proves the interrupted session itself survived, not that the pool
        // silently opened a replacement.
        let mut connection = store.pool.acquire().await.unwrap();
        let backend_pid: i32 = sqlx::query_scalar("SELECT pg_backend_pid()")
            .fetch_one(&mut *connection)
            .await
            .unwrap();
        drop(connection);
        // Only the interrupted read and connection recovery run under the short
        // timeout: the generous fixture envelope above covers setup, so setup
        // duration cannot consume the read timeout.
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            interrupt_history_read(
                &mut store,
                &owner,
                &conversation_id,
                &items.first().unwrap().item_data,
                cancel,
            )
            .await;
            let mut connection = store.pool.acquire().await.unwrap();
            let recovered_pid: i32 = sqlx::query_scalar("SELECT pg_backend_pid()")
                .fetch_one(&mut *connection)
                .await
                .unwrap();
            assert_eq!(
                recovered_pid, backend_pid,
                "the interrupted connection itself recovered, not a replacement session"
            );
            let read_only: String = sqlx::query_scalar("SHOW transaction_read_only")
                .fetch_one(&mut *connection)
                .await
                .unwrap();
            assert_eq!(
                read_only, "off",
                "the history reader's read-only transaction was rolled back"
            );
        })
        .await
        .expect("interrupted history read and connection recovery finish within 10 seconds");
        assert_eq!(
            read_snapshot(&store, &owner, &conversation_id).await,
            before,
            "reads must preserve item bytes, positions, and legacy cache"
        );
        let stranger = StateOwner::from_trusted_parts("other-tenant", "issuer", "subject").unwrap();
        assert!(
            store
                .conversation_history(&stranger, &conversation_id)
                .await
                .unwrap()
                .is_none()
        );
        if !cancel {
            sqlx::query(AssertSqlSafe(update.as_str()))
                .bind(serde_json::to_string(&items.get(1).unwrap().item_data).unwrap())
                .bind(&conversation_id)
                .bind(&items.get(1).unwrap().item_id)
                .bind(owner.tenant_id())
                .bind(owner.issuer())
                .bind(owner.subject())
                .execute(&store.pool)
                .await
                .unwrap();
        }
        let expected = vec![
            legacy,
            items.first().unwrap().item_data.clone(),
            items.get(1).unwrap().item_data.clone(),
            items.get(2).unwrap().item_data.clone(),
        ];
        assert_eq!(
            store.conversation_history(&owner, &conversation_id).await.unwrap(),
            Some(expected),
            "recovery preserves the complete legacy prefix and position/item-id ordering"
        );
        ConversationItemStore::delete_conversation(&store, &owner, &conversation_id)
            .await
            .unwrap();
        store.close().await;
    }

    #[expect(
        clippy::too_many_lines,
        reason = "linear checkpoint, cancellation, and ownership-release assertions"
    )]
    async fn interrupt_history_read(
        store: &mut PostgresResponseStore,
        owner: &StateOwner,
        conversation_id: &str,
        expected: &serde_json::Value,
        cancel: bool,
    ) {
        let probe = Arc::new(HistoryReadProbe::default());
        store.history_read_probe = Some(Arc::clone(&probe));
        let mut read = Box::pin(store.conversation_history(owner, conversation_id));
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
            assert_eq!(values.first(), Some(expected));
            drop(values);
        }
        assert_eq!(store.pool.size(), 1);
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

    async fn read_snapshot(
        store: &PostgresResponseStore,
        owner: &StateOwner,
        conversation_id: &str,
    ) -> (String, Vec<(String, i64, String)>) {
        let cache_sql = format!(
            "SELECT messages FROM {} WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4",
            store.tables.conversations
        );
        let cache = sqlx::query_scalar(AssertSqlSafe(cache_sql.as_str()))
            .bind(conversation_id)
            .bind(owner.tenant_id())
            .bind(owner.issuer())
            .bind(owner.subject())
            .fetch_one(&store.pool)
            .await
            .unwrap();
        let items_sql = format!(
            "SELECT item_id, position, item_data FROM {} WHERE conversation_id = $1 AND tenant_id = $2 AND owner_issuer = $3 AND owner_subject = $4 ORDER BY position, item_id",
            store.tables.items.as_deref().unwrap()
        );
        let rows = sqlx::query_as(AssertSqlSafe(items_sql.as_str()))
            .bind(conversation_id)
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
