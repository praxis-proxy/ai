// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Concrete store-backend factories and connection-error redaction.
//!
//! The factories wrap the existing SQL backends (still in apis pre-#1260) as
//! [`praxis_ai_store::StoreBackendFactory`] implementations the lifecycle layer provisions. They
//! own the backend-specific config, classify a build failure so the cache
//! applies the tested policy (SQLite permanent-init failure is unavailable;
//! Postgres transient connect is retryable), compute the dedup key, and close
//! the pool on retirement.

#[cfg(any(feature = "sqlite", feature = "_postgres"))]
use std::time::Duration;

#[cfg(any(feature = "sqlite", feature = "_postgres"))]
use praxis_ai_store::BackendError;

#[cfg(any(feature = "sqlite", feature = "_postgres"))]
use super::redact_connection_error;

/// A permanent build failure, redacted, as a backend-unavailable error.
#[cfg(any(feature = "sqlite", feature = "_postgres"))]
fn permanent(url: &str, message: &str) -> BackendError {
    BackendError::Unavailable(redact_connection_error(url, message))
}

/// Maximum time one backend may spend opening its pool and preparing schemas.
///
/// Pool acquisition timeouts do not bound a schema statement waiting on a
/// database lock, so provisioning needs its own end-to-end deadline.
#[cfg(any(feature = "sqlite", feature = "_postgres"))]
const BACKEND_INITIALIZATION_TIMEOUT: Duration = Duration::from_secs(30);

/// A transient build failure, redacted, so provisioning retries within budget.
#[cfg(feature = "_postgres")]
fn transient(url: &str, message: &str) -> BackendError {
    BackendError::Transient(redact_connection_error(url, message))
}

/// A stable fingerprint of the pool overrides for the dedup key.
#[cfg(any(feature = "sqlite", feature = "_postgres"))]
fn pool_fingerprint(pool: Option<&crate::PoolConfig>) -> String {
    let pool = pool.cloned().unwrap_or_default();
    format!(
        "{}/{}/{}/{}",
        pool.max_connections.unwrap_or(praxis_ai_store::DEFAULT_MAX_CONNECTIONS),
        pool.min_connections.unwrap_or(praxis_ai_store::DEFAULT_MIN_CONNECTIONS),
        pool.idle_timeout_secs
            .unwrap_or(praxis_ai_store::DEFAULT_IDLE_TIMEOUT_SECS),
        pool.acquire_timeout_secs
            .unwrap_or(praxis_ai_store::DEFAULT_ACQUIRE_TIMEOUT_SECS),
    )
}

/// A stable fingerprint of the compression override for the dedup key.
#[cfg(any(feature = "sqlite", feature = "_postgres"))]
fn compression_fingerprint(compression: Option<&praxis_ai_store::StoreCompressionConfig>) -> String {
    use praxis_ai_store::CompressionAlgorithm;

    match compression {
        None
        | Some(praxis_ai_store::StoreCompressionConfig {
            algorithm: CompressionAlgorithm::None,
            level: None,
        }) => "none".to_owned(),
        Some(praxis_ai_store::StoreCompressionConfig {
            algorithm: CompressionAlgorithm::None,
            level: Some(level),
        }) => format!("invalid-none/{level}"),
        Some(praxis_ai_store::StoreCompressionConfig {
            algorithm: CompressionAlgorithm::Zstd,
            level,
        }) => format!("zstd/{}", level.unwrap_or(3)),
    }
}

/// Borrow a config's TLS fields as a [`crate::PgTlsConfig`].
#[cfg(feature = "_postgres")]
fn tls_config<'a>(
    ssl_mode: Option<praxis_ai_store::SslMode>,
    ssl_root_cert: Option<&'a secrecy::SecretString>,
    ssl_client_cert: Option<&'a secrecy::SecretString>,
    ssl_client_key: Option<&'a secrecy::SecretString>,
    require_certificate_authentication: bool,
) -> crate::PgTlsConfig<'a> {
    crate::PgTlsConfig {
        require_certificate_authentication,
        ssl_client_cert: ssl_client_cert.map(secrecy::ExposeSecret::expose_secret),
        ssl_client_key: ssl_client_key.map(secrecy::ExposeSecret::expose_secret),
        ssl_mode,
        ssl_root_cert: ssl_root_cert.map(secrecy::ExposeSecret::expose_secret),
    }
}

/// Re-validate the database host (guards DNS rebinding) and run the fail-closed
/// TLS/auth check, before any pool opens. Shared by every Postgres factory.
#[cfg(feature = "_postgres")]
fn validate_host_and_tls(
    backend_id: &str,
    url: &str,
    allow_private: bool,
    tls: &crate::PgTlsConfig<'_>,
) -> Result<(), BackendError> {
    crate::postgres_url::revalidate_postgres_host(backend_id, url, allow_private)
        .map_err(|e| BackendError::Config(e.to_string()))?;
    tls.validate(backend_id, url)
        .map_err(|e| BackendError::Config(e.to_string()))
}

/// The physical Postgres namespace a URL addresses.
///
/// Byte-identical for every Postgres factory: cross-factory schema-object
/// collision checks compare these keys.
#[cfg(feature = "_postgres")]
fn postgres_namespace_key(url: &str) -> Result<praxis_ai_store::BackendNamespaceKey, BackendError> {
    use std::str::FromStr as _;

    let options = sqlx::postgres::PgConnectOptions::from_str(url)
        .map_err(|error| BackendError::Config(format!("invalid PostgreSQL database URL: {error}")))?;
    let database = options.get_database().unwrap_or_else(|| options.get_username());
    let endpoint = options
        .get_socket()
        .map_or_else(|| options.get_host().to_owned(), |socket| socket.display().to_string());
    Ok(praxis_ai_store::BackendNamespaceKey::new(format!(
        "postgres\u{1f}{endpoint}\u{1f}{}\u{1f}{database}\u{1f}{}",
        options.get_port(),
        search_path_options(options.get_options().unwrap_or_default())
    )))
}

/// Split a libpq `options` string into arguments.
///
/// libpq separates arguments on unescaped whitespace, and a backslash makes the
/// next character literal (so `\ ` is a space inside an argument).
/// See <https://www.postgresql.org/docs/current/libpq-connect.html#LIBPQ-CONNECT-OPTIONS>.
#[cfg(feature = "_postgres")]
fn split_libpq_options(options: &str) -> Vec<String> {
    let mut arguments = Vec::new();
    let mut current = String::new();
    let mut in_argument = false;
    let mut chars = options.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                // A trailing lone backslash is kept literally.
                current.push(chars.next().unwrap_or('\\'));
                in_argument = true;
            },
            c if c.is_whitespace() => {
                if in_argument {
                    arguments.push(std::mem::take(&mut current));
                    in_argument = false;
                }
            },
            c => {
                current.push(c);
                in_argument = true;
            },
        }
    }
    if in_argument {
        arguments.push(current);
    }
    arguments
}

/// The effective `search_path` of a libpq `options` string, as a canonical
/// `search_path=<value>` setting; empty when none is set.
///
/// Only `search_path` changes which schema a table name resolves to. Other
/// runtime settings (for example `statement_timeout`) must not split the
/// namespace, or they would hide quota and schema collisions. A setting
/// is written `-c name=value`, `-cname=value` or `--name=value`; the last
/// `search_path` wins, as it does on the server.
#[cfg(feature = "_postgres")]
fn search_path_options(options: &str) -> String {
    let arguments = split_libpq_options(options);
    let mut arguments = arguments.iter().map(String::as_str);
    let mut search_path = None;
    while let Some(argument) = arguments.next() {
        let setting = match argument {
            "-c" => arguments.next(),
            _ => argument.strip_prefix("-c").or_else(|| argument.strip_prefix("--")),
        };
        if let Some((name, value)) = setting.and_then(|setting| setting.split_once('='))
            && name.replace('-', "_").eq_ignore_ascii_case("search_path")
        {
            search_path = Some(format!("search_path={value}"));
        }
    }
    search_path.unwrap_or_default()
}

/// SQLite-backed store-backend factory.
#[cfg(feature = "sqlite")]
mod sqlite {
    use std::{str::FromStr as _, sync::Arc};

    use async_trait::async_trait;
    use percent_encoding::percent_decode_str;
    use praxis_ai_store::{
        BackendHandle, BackendNamespaceKey, EffectiveConfigKey, PoolConfig, ProvisionedBackend, RetireBackend,
        StoreBackendFactory, StoreCompressionConfig,
    };
    use secrecy::{ExposeSecret as _, SecretString};
    use serde::Deserialize;
    use serde_json::Value;
    use sqlx::sqlite::SqliteConnectOptions;

    use super::{BACKEND_INITIALIZATION_TIMEOUT, BackendError, permanent};
    use crate::{
        SqliteResponseStore,
        sqlite::{is_memory_database_url, is_shared_memdb_database_name},
    };

    /// Backend id the SQLite factory answers to.
    pub(crate) const BACKEND_ID: &str = "sqlite";

    /// Inline configuration for a SQLite-backed store.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct SqliteConfig {
        /// SQLite connection string.
        database_url: SecretString,
        /// Responses table name.
        responses_table: String,
        /// Conversations table name.
        conversations_table: String,
        /// Optional conversation-items table name.
        #[serde(default)]
        items_table: Option<String>,
        /// Optional connection-pool overrides.
        #[serde(default)]
        pool: Option<PoolConfig>,
        /// Optional payload compression for stored JSON columns.
        #[serde(default)]
        compression: Option<StoreCompressionConfig>,
    }

    /// Retirement hook that closes a SQLite pool.
    struct SqliteRetire {
        /// The store whose pool is closed on retirement.
        store: Arc<SqliteResponseStore>,
    }

    #[async_trait]
    impl RetireBackend for SqliteRetire {
        async fn retire(&self) {
            self.store.close().await;
        }
    }

    /// Provisions SQLite-backed persisted-state stores.
    pub(crate) struct SqliteBackendFactory;

    impl SqliteBackendFactory {
        /// Parse the inline config, failing with a config error.
        fn parse(config: &Value) -> Result<SqliteConfig, BackendError> {
            serde_json::from_value(config.clone()).map_err(|e| BackendError::Config(e.to_string()))
        }
    }

    #[async_trait]
    impl StoreBackendFactory for SqliteBackendFactory {
        fn backend_id(&self) -> &str {
            BACKEND_ID
        }

        fn effective_key(&self, config: &Value) -> Result<EffectiveConfigKey, BackendError> {
            let cfg = Self::parse(config)?;
            let url = cfg.database_url.expose_secret();
            let pool = if is_memory_database_url(url) {
                "in-memory-single-connection".to_owned()
            } else {
                super::pool_fingerprint(cfg.pool.as_ref())
            };
            // Keep responses/conversations spellings exact so standalone private
            // listeners that differ only by table case keep independent pools.
            // Combined configs lowercase conversations/items in plan::combined_config
            // before this key is computed; Folded identity compares fold in
            // filter_identity_match.
            let key = format!(
                "sqlite\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}",
                url,
                cfg.responses_table,
                cfg.conversations_table,
                cfg.items_table.as_deref().unwrap_or("").to_ascii_lowercase(),
                pool,
                super::compression_fingerprint(cfg.compression.as_ref()),
            );
            Ok(EffectiveConfigKey::new(key))
        }

        fn schema_objects(&self, config: &Value) -> Result<Option<Vec<praxis_ai_store::SchemaObject>>, BackendError> {
            let cfg = Self::parse(config)?;
            Ok(Some(praxis_ai_store::responses_schema_objects(
                &cfg.responses_table,
                &cfg.conversations_table,
                cfg.items_table.as_deref(),
            )))
        }

        #[expect(
            clippy::too_many_lines,
            reason = "SQLite URI mode, cache, and filename semantics form one namespace decision"
        )]
        fn namespace_key(&self, config: &Value) -> Result<Option<BackendNamespaceKey>, BackendError> {
            let cfg = Self::parse(config)?;
            let url = cfg.database_url.expose_secret();
            let sqlite_url = url
                .trim()
                .strip_prefix("sqlite://")
                .or_else(|| url.trim().strip_prefix("sqlite:"))
                .unwrap_or_else(|| url.trim());
            let (database, query) = sqlite_url.split_once('?').unwrap_or((sqlite_url, ""));
            let database = percent_decode_str(database).decode_utf8_lossy();
            let mut memory_mode = false;
            let mut shared_cache = false;
            let mut last_vfs = None;
            for parameter in query.split('&') {
                let parameter = percent_decode_str(parameter).decode_utf8_lossy();
                let Some((key, value)) = parameter.split_once('=') else {
                    continue;
                };
                if key.eq_ignore_ascii_case("mode") && value.eq_ignore_ascii_case("memory") {
                    memory_mode = true;
                    shared_cache = true;
                } else if key.eq_ignore_ascii_case("cache") && value.eq_ignore_ascii_case("private") {
                    shared_cache = false;
                } else if key.eq_ignore_ascii_case("cache") && value.eq_ignore_ascii_case("shared") {
                    shared_cache = true;
                } else if key.eq_ignore_ascii_case("vfs") {
                    last_vfs = Some(value.to_ascii_lowercase());
                }
            }
            let memory_vfs = last_vfs.as_deref() == Some("memdb");
            let shared_memdb = memory_vfs && is_shared_memdb_database_name(database.as_ref());
            let private_memory = database.is_empty()
                || database == ":memory:"
                || (database == "file::memory:" && !shared_cache)
                || (memory_mode && !shared_cache)
                || (memory_vfs && !shared_memdb);
            if private_memory {
                return Ok(None);
            }
            let options = SqliteConnectOptions::from_str(url)
                .map_err(|error| BackendError::Config(format!("invalid SQLite database URL: {error}")))?;
            let (namespace_kind, path) = if memory_vfs {
                ("sqlite-memdb", options.get_filename().to_path_buf())
            } else if memory_mode {
                ("sqlite-memory-mode", options.get_filename().to_path_buf())
            } else if database == "file::memory:" {
                ("sqlite-memory-uri", options.get_filename().to_path_buf())
            } else {
                let path = std::path::absolute(options.get_filename())
                    .map_err(|error| BackendError::Config(format!("cannot resolve SQLite database path: {error}")))?;
                ("sqlite-file", path)
            };
            Ok(Some(BackendNamespaceKey::new(format!(
                "{namespace_kind}\u{1f}{}",
                path.display()
            ))))
        }

        async fn build(&self, config: &Value) -> Result<ProvisionedBackend, BackendError> {
            let cfg = Self::parse(config)?;
            let url = cfg.database_url.expose_secret();
            // SQLite init failure is permanent: fail the build unavailable.
            let store = tokio::time::timeout(
                BACKEND_INITIALIZATION_TIMEOUT,
                SqliteResponseStore::new(
                    url,
                    &cfg.responses_table,
                    &cfg.conversations_table,
                    cfg.items_table.as_deref(),
                    cfg.pool.as_ref(),
                    cfg.compression.as_ref(),
                ),
            )
            .await
            .map_err(|_elapsed| permanent(url, "backend initialization timed out after 30 seconds"))?
            .map_err(|e| permanent(url, &e.to_string()))?;

            let store = Arc::new(store);
            Ok(ProvisionedBackend {
                retire: Arc::new(SqliteRetire {
                    store: Arc::clone(&store),
                }),
                backend: BackendHandle::persisted_state(store),
            })
        }
    }
}

/// Postgres-backed store-backend factory.
#[cfg(feature = "_postgres")]
mod postgres {
    use std::sync::Arc;

    use async_trait::async_trait;
    use praxis_ai_store::{
        BackendHandle, BackendNamespaceKey, EffectiveConfigKey, PoolConfig, ProvisionedBackend, RetireBackend, SslMode,
        StoreBackendFactory, StoreCompressionConfig, StoreError,
    };
    use secrecy::{ExposeSecret as _, SecretString};
    use serde::Deserialize;
    use serde_json::Value;

    use super::{BACKEND_INITIALIZATION_TIMEOUT, BackendError, permanent, transient};
    use crate::{PgTlsConfig, PostgresResponseStore};

    /// Backend id the Postgres factory answers to.
    pub(crate) const BACKEND_ID: &str = "postgres";

    /// Inline configuration for a Postgres-backed store.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct PostgresConfig {
        /// Postgres connection string.
        database_url: SecretString,
        /// Responses table name.
        responses_table: String,
        /// Conversations table name.
        conversations_table: String,
        /// Optional conversation-items table name.
        #[serde(default)]
        items_table: Option<String>,
        /// Optional connection-pool overrides.
        #[serde(default)]
        pool: Option<PoolConfig>,
        /// TLS verification mode.
        #[serde(default)]
        ssl_mode: Option<SslMode>,
        /// Path to a PEM CA the server certificate is verified against.
        #[serde(default)]
        ssl_root_cert: Option<SecretString>,
        /// Path to a PEM client certificate for mutual TLS.
        #[serde(default)]
        ssl_client_cert: Option<SecretString>,
        /// Path to the PEM client key paired with `ssl_client_cert`.
        #[serde(default)]
        ssl_client_key: Option<SecretString>,
        /// Enforce the certificate-authentication compliance profile.
        #[serde(default)]
        require_certificate_authentication: bool,
        /// Permit a private/loopback database host (opt-in).
        #[serde(default)]
        allow_private_database_url: bool,
        /// Optional payload compression for stored JSON columns.
        #[serde(default)]
        compression: Option<StoreCompressionConfig>,
    }

    /// Retirement hook that closes a Postgres pool.
    struct PostgresRetire {
        /// The store whose pool is closed on retirement.
        store: Arc<PostgresResponseStore>,
    }

    #[async_trait]
    impl RetireBackend for PostgresRetire {
        async fn retire(&self) {
            self.store.close().await;
        }
    }

    /// Provisions Postgres-backed persisted-state stores.
    pub(crate) struct PostgresBackendFactory;

    impl PostgresConfig {
        /// Borrow the TLS fields as a `PgTlsConfig`.
        fn tls_config(&self) -> PgTlsConfig<'_> {
            super::tls_config(
                self.ssl_mode,
                self.ssl_root_cert.as_ref(),
                self.ssl_client_cert.as_ref(),
                self.ssl_client_key.as_ref(),
                self.require_certificate_authentication,
            )
        }
    }

    impl PostgresBackendFactory {
        /// Parse the inline config, failing with a config error.
        fn parse(config: &Value) -> Result<PostgresConfig, BackendError> {
            serde_json::from_value(config.clone()).map_err(|e| BackendError::Config(e.to_string()))
        }

        /// Open and validate the pool. A connect failure is transient so the
        /// cache retries within budget. A bad host is a permanent config error.
        async fn connect(cfg: &PostgresConfig) -> Result<PostgresResponseStore, BackendError> {
            let url = cfg.database_url.expose_secret();
            let tls = cfg.tls_config();
            // Re-validate the host on every attempt (guards DNS rebinding) and run
            // the same fail-closed TLS/auth check the filter runs.
            super::validate_host_and_tls(BACKEND_ID, url, cfg.allow_private_database_url, &tls)?;
            tokio::time::timeout(
                BACKEND_INITIALIZATION_TIMEOUT,
                Box::pin(PostgresResponseStore::new(
                    url,
                    &cfg.responses_table,
                    &cfg.conversations_table,
                    cfg.items_table.as_deref(),
                    &tls,
                    cfg.pool.as_ref(),
                    cfg.compression.as_ref(),
                )),
            )
            .await
            .map_err(|_elapsed| permanent(url, "backend initialization timed out after 30 seconds"))?
            .map_err(|error| classify_initialization_error(url, &error))
        }
    }

    /// Preserve terminal schema diagnostics instead of retrying them as
    /// connectivity failures.
    pub(super) fn classify_initialization_error(url: &str, error: &StoreError) -> BackendError {
        let message = error.to_string();
        if matches!(
            error,
            StoreError::InvalidInput(_) | StoreError::Serialization(_) | StoreError::Unavailable(_)
        ) || message.contains("database recreation required")
        {
            permanent(url, &message)
        } else {
            transient(url, &message)
        }
    }

    #[async_trait]
    impl StoreBackendFactory for PostgresBackendFactory {
        fn backend_id(&self) -> &str {
            BACKEND_ID
        }

        fn effective_key(&self, config: &Value) -> Result<EffectiveConfigKey, BackendError> {
            let cfg = Self::parse(config)?;
            // Key on the cert-path values, not mere presence: distinct trust
            // anchors or client identities at different paths are distinct pools.
            let key = format!(
                "postgres\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{:?}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}",
                cfg.database_url.expose_secret(),
                cfg.responses_table,
                cfg.conversations_table,
                cfg.items_table.as_deref().unwrap_or(""),
                cfg.ssl_mode.unwrap_or_default(),
                cfg.ssl_root_cert.as_ref().map_or("", |s| s.expose_secret()),
                cfg.ssl_client_cert.as_ref().map_or("", |s| s.expose_secret()),
                cfg.ssl_client_key.as_ref().map_or("", |s| s.expose_secret()),
                cfg.require_certificate_authentication,
                super::pool_fingerprint(cfg.pool.as_ref()),
                super::compression_fingerprint(cfg.compression.as_ref()),
            );
            Ok(EffectiveConfigKey::new(key))
        }

        fn schema_objects(&self, config: &Value) -> Result<Option<Vec<praxis_ai_store::SchemaObject>>, BackendError> {
            let cfg = Self::parse(config)?;
            Ok(Some(praxis_ai_store::responses_schema_objects(
                &cfg.responses_table,
                &cfg.conversations_table,
                cfg.items_table.as_deref(),
            )))
        }

        fn namespace_key(&self, config: &Value) -> Result<Option<BackendNamespaceKey>, BackendError> {
            let cfg = Self::parse(config)?;
            super::postgres_namespace_key(cfg.database_url.expose_secret()).map(Some)
        }

        fn validate_config(&self, config: &Value) -> Result<(), BackendError> {
            let cfg = Self::parse(config)?;
            let url = cfg.database_url.expose_secret();
            // Run the SSRF-sensitive host check and the filter's fail-closed TLS/auth
            // check at construction so a private or loopback host fails fatally at
            // startup rather than looping in async provisioning with readiness
            // stuck at failed.
            super::validate_host_and_tls(BACKEND_ID, url, cfg.allow_private_database_url, &cfg.tls_config())
        }

        async fn build(&self, config: &Value) -> Result<ProvisionedBackend, BackendError> {
            let cfg = Self::parse(config)?;
            let store = Arc::new(Self::connect(&cfg).await?);
            Ok(ProvisionedBackend {
                retire: Arc::new(PostgresRetire {
                    store: Arc::clone(&store),
                }),
                backend: BackendHandle::persisted_state(store),
            })
        }
    }
}

/// Postgres-backed file-catalog factory.
#[cfg(feature = "_postgres")]
mod postgres_files_factory {
    use std::sync::Arc;

    use async_trait::async_trait;
    use praxis_ai_store::{
        BackendHandle, BackendNamespaceKey, CatalogError, EffectiveConfigKey, POSTGRES_FILE_CATALOG_BACKEND_ID,
        PoolConfig, ProvisionedBackend, RetireBackend, SslMode, StoreBackendFactory,
    };
    use secrecy::{ExposeSecret as _, SecretString};
    use serde::Deserialize;
    use serde_json::Value;

    use super::{BACKEND_INITIALIZATION_TIMEOUT, BackendError, permanent, transient};
    use crate::{
        PgTlsConfig, PostgresFileCatalog, StoreBindingMismatch,
        postgres_files::{
            retry::{PgBackendError, PgFailure},
            schema,
        },
    };

    /// The flat catalog mapping.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct CatalogConfig {
        /// Postgres connection string.
        database_url: SecretString,
        /// Files table name.
        files_table: String,
        /// Per-tenant byte quota.
        tenant_quota_bytes: u64,
        /// Identity of the byte store (bucket and prefix) this catalog serves,
        /// bound in the catalog on first build.
        store_id: String,
        /// Optional connection-pool overrides.
        #[serde(default)]
        pool: Option<PoolConfig>,
        /// TLS verification mode.
        #[serde(default)]
        ssl_mode: Option<SslMode>,
        /// Path to a PEM CA the server certificate is verified against.
        #[serde(default)]
        ssl_root_cert: Option<SecretString>,
        /// Path to a PEM client certificate for mutual TLS.
        #[serde(default)]
        ssl_client_cert: Option<SecretString>,
        /// Path to the PEM client key paired with `ssl_client_cert`.
        #[serde(default)]
        ssl_client_key: Option<SecretString>,
        /// Enforce the certificate-authentication compliance profile.
        #[serde(default)]
        require_certificate_authentication: bool,
        /// Permit a private/loopback database host (opt-in).
        #[serde(default)]
        allow_private_database_url: bool,
    }

    impl CatalogConfig {
        /// Borrow the TLS fields as a `PgTlsConfig`.
        fn tls_config(&self) -> PgTlsConfig<'_> {
            super::tls_config(
                self.ssl_mode,
                self.ssl_root_cert.as_ref(),
                self.ssl_client_cert.as_ref(),
                self.ssl_client_key.as_ref(),
                self.require_certificate_authentication,
            )
        }

        /// Everything that needs no I/O: host, TLS, table identifier, quota.
        fn validate(&self) -> Result<(), BackendError> {
            super::validate_host_and_tls(
                POSTGRES_FILE_CATALOG_BACKEND_ID,
                self.database_url.expose_secret(),
                self.allow_private_database_url,
                &self.tls_config(),
            )?;
            schema::validate_files_table(&self.files_table).map_err(|e| BackendError::Config(e.to_string()))?;
            if self.store_id.is_empty() {
                return Err(BackendError::Config("store_id must not be empty".to_owned()));
            }
            if i64::try_from(self.tenant_quota_bytes).is_err() {
                return Err(BackendError::Config(format!(
                    "tenant_quota_bytes {} exceeds the supported maximum {}",
                    self.tenant_quota_bytes,
                    i64::MAX
                )));
            }
            Ok(())
        }
    }

    /// Retirement hook that closes the catalog's pool.
    struct CatalogRetire {
        /// The catalog whose pool is closed on retirement.
        catalog: Arc<PostgresFileCatalog>,
    }

    #[async_trait]
    impl RetireBackend for CatalogRetire {
        async fn retire(&self) {
            self.catalog.close().await;
        }
    }

    /// Map a catalog initialization failure: connectivity is transient so the
    /// cache retries within budget; schema and limit failures are terminal.
    pub(super) fn classify_initialization_error(url: &str, error: &CatalogError) -> BackendError {
        let message = std::error::Error::source(error).map_or_else(|| error.to_string(), ToString::to_string);
        match error {
            CatalogError::Backend(source)
                if source
                    .downcast_ref::<PgBackendError>()
                    .is_some_and(|e| matches!(e.class, PgFailure::Unavailable | PgFailure::Retryable)) =>
            {
                transient(url, &message)
            },
            _ => permanent(url, &message),
        }
    }

    /// A store binding mismatch is a configuration error, not a backend
    /// failure: retrying cannot help. Names only bucket and prefix identities.
    fn binding_mismatch(error: &CatalogError) -> Option<BackendError> {
        match error {
            CatalogError::Backend(source) => source
                .downcast_ref::<StoreBindingMismatch>()
                .map(|mismatch| BackendError::Config(mismatch.to_string())),
            _ => None,
        }
    }

    /// Provisions Postgres-backed file catalogs.
    pub(crate) struct PostgresFileCatalogFactory;

    impl PostgresFileCatalogFactory {
        /// Parse the catalog mapping, failing with a config error.
        fn parse(config: &Value) -> Result<CatalogConfig, BackendError> {
            serde_json::from_value(config.clone()).map_err(|e| BackendError::Config(e.to_string()))
        }
    }

    #[async_trait]
    impl StoreBackendFactory for PostgresFileCatalogFactory {
        fn backend_id(&self) -> &str {
            POSTGRES_FILE_CATALOG_BACKEND_ID
        }

        fn effective_key(&self, config: &Value) -> Result<EffectiveConfigKey, BackendError> {
            let cfg = Self::parse(config)?;
            // The quota is held per catalog instance, so a different quota needs
            // a different instance. The store identity is bound at build, so a
            // different store needs a fresh build that checks it.
            let key = format!(
                "postgres_files\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{:?}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}",
                cfg.database_url.expose_secret(),
                cfg.files_table,
                cfg.tenant_quota_bytes,
                cfg.store_id,
                cfg.ssl_mode.unwrap_or_default(),
                cfg.ssl_root_cert.as_ref().map_or("", |s| s.expose_secret()),
                cfg.ssl_client_cert.as_ref().map_or("", |s| s.expose_secret()),
                cfg.ssl_client_key.as_ref().map_or("", |s| s.expose_secret()),
                cfg.require_certificate_authentication,
                super::pool_fingerprint(cfg.pool.as_ref()),
            );
            Ok(EffectiveConfigKey::new(key))
        }

        fn schema_objects(&self, config: &Value) -> Result<Option<Vec<praxis_ai_store::SchemaObject>>, BackendError> {
            Ok(Some(schema::schema_objects(&Self::parse(config)?.files_table)))
        }

        fn namespace_key(&self, config: &Value) -> Result<Option<BackendNamespaceKey>, BackendError> {
            let cfg = Self::parse(config)?;
            super::postgres_namespace_key(cfg.database_url.expose_secret()).map(Some)
        }

        fn validate_config(&self, config: &Value) -> Result<(), BackendError> {
            Self::parse(config)?.validate()
        }

        async fn build(&self, config: &Value) -> Result<ProvisionedBackend, BackendError> {
            let cfg = Self::parse(config)?;
            // Re-validate on every attempt: the host check guards DNS rebinding.
            cfg.validate()?;
            let url = cfg.database_url.expose_secret();
            let tls = cfg.tls_config();
            let catalog = tokio::time::timeout(
                BACKEND_INITIALIZATION_TIMEOUT,
                Box::pin(PostgresFileCatalog::new(
                    url,
                    &cfg.files_table,
                    &tls,
                    cfg.pool.as_ref(),
                    cfg.tenant_quota_bytes,
                    &cfg.store_id,
                )),
            )
            .await
            .map_err(|_elapsed| transient(url, "backend initialization timed out after 30 seconds"))?
            .map_err(|error| binding_mismatch(&error).unwrap_or_else(|| classify_initialization_error(url, &error)))?;
            let catalog = Arc::new(catalog);
            Ok(ProvisionedBackend {
                retire: Arc::new(CatalogRetire {
                    catalog: Arc::clone(&catalog),
                }),
                backend: BackendHandle::file_catalog(catalog),
            })
        }
    }
}

/// The concrete store-backend factories compiled into this build, for a binary
/// to inject into the lifecycle cache. Empty when no backend feature is set.
#[cfg(any(feature = "sqlite", feature = "_postgres"))]
#[must_use]
#[expect(clippy::vec_init_then_push, reason = "each push is feature-gated")]
pub fn store_backend_factories() -> Vec<std::sync::Arc<dyn praxis_ai_store::StoreBackendFactory>> {
    let mut factories: Vec<std::sync::Arc<dyn praxis_ai_store::StoreBackendFactory>> = Vec::new();
    #[cfg(feature = "sqlite")]
    factories.push(std::sync::Arc::new(sqlite::SqliteBackendFactory));
    #[cfg(feature = "_postgres")]
    factories.push(std::sync::Arc::new(postgres::PostgresBackendFactory));
    #[cfg(feature = "_postgres")]
    factories.push(std::sync::Arc::new(postgres_files_factory::PostgresFileCatalogFactory));
    factories
}

#[cfg(test)]
#[cfg(feature = "sqlite")]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::expect_used, clippy::panic, reason = "tests")]
mod tests {
    use std::sync::Arc;

    use praxis_ai_store::StoreBackendFactory;
    use praxis_ai_store_lifecycle::{BackendCache, ProvisionError, StoreRef};
    use serde_json::json;
    use tempfile::TempDir;

    #[cfg(feature = "_postgres")]
    use super::postgres::PostgresBackendFactory;
    use super::sqlite::SqliteBackendFactory;

    fn with_field(mut config: serde_json::Value, name: &str, value: serde_json::Value) -> serde_json::Value {
        config
            .as_object_mut()
            .expect("test store config must be an object")
            .insert(name.to_owned(), value);
        config
    }

    /// Build a cache holding only the real SQLite factory.
    fn sqlite_cache() -> BackendCache {
        let factory: Arc<dyn StoreBackendFactory> = Arc::new(SqliteBackendFactory);
        BackendCache::new(vec![factory])
    }

    /// A store reference against a file-backed SQLite database at `path`.
    fn sqlite_ref(name: &str, dir: &TempDir, file: &str) -> StoreRef {
        let url = format!("sqlite://{}/{file}?mode=rwc", dir.path().display());
        StoreRef {
            name: Arc::from(name),
            backend_id: Arc::from("sqlite"),
            config: json!({
                "database_url": url,
                "responses_table": "responses",
                "conversations_table": "conversations",
                "items_table": "conversation_items",
            }),
        }
    }

    fn sqlite_table_case_fixture(responses: &str, conversations: &str, items: &str) -> serde_json::Value {
        json!({
            "database_url": "sqlite::memory:",
            "responses_table": responses,
            "conversations_table": conversations,
            "items_table": items,
        })
    }

    #[test]
    fn sqlite_effective_key_folds_items_table_case_only() {
        let factory = SqliteBackendFactory;
        let lower = sqlite_table_case_fixture("responses", "conversations", "items");
        let mixed_items = sqlite_table_case_fixture("responses", "conversations", "Items");
        assert_eq!(
            factory.effective_key(&lower).expect("lower key"),
            factory.effective_key(&mixed_items).expect("mixed items key"),
            "ASCII case-only items_table spellings must share one SQLite identity"
        );
    }

    #[test]
    fn sqlite_effective_key_keeps_conversations_table_case() {
        let factory = SqliteBackendFactory;
        let lower = sqlite_table_case_fixture("responses", "conversations", "items");
        let mixed = sqlite_table_case_fixture("responses", "CONVERSATIONS", "items");
        assert_ne!(
            factory.effective_key(&lower).expect("lower key"),
            factory.effective_key(&mixed).expect("mixed conversations key"),
            "standalone conversations_table case must keep distinct private pool identities"
        );
    }

    #[test]
    fn sqlite_effective_key_keeps_responses_table_case() {
        let factory = SqliteBackendFactory;
        let lower = sqlite_table_case_fixture("responses", "conversations", "items");
        let mixed = sqlite_table_case_fixture("Responses", "conversations", "items");
        assert_ne!(
            factory.effective_key(&lower).expect("lower key"),
            factory.effective_key(&mixed).expect("mixed responses key"),
            "standalone Responses table case must keep distinct private pool identities"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "compares every semantically equivalent default form"
    )]
    fn sqlite_effective_key_canonicalizes_pool_and_compression_defaults() {
        let base = json!({
            "database_url": "sqlite::memory:",
            "responses_table": "responses",
            "conversations_table": "conversations",
        });
        let factory = SqliteBackendFactory;
        let expected = factory.effective_key(&base).expect("base key");

        let empty_pool = factory
            .effective_key(&with_field(base.clone(), "pool", json!({})))
            .expect("empty pool key");
        let explicit_pool = factory
            .effective_key(&with_field(
                base.clone(),
                "pool",
                json!({
                    "max_connections": 10,
                    "min_connections": 0,
                    "idle_timeout_secs": 600,
                    "acquire_timeout_secs": 30,
                }),
            ))
            .expect("explicit pool defaults key");
        let compression_none = factory
            .effective_key(&with_field(base.clone(), "compression", json!({"algorithm": "none"})))
            .expect("explicit no-compression key");
        assert_eq!(empty_pool, expected);
        assert_eq!(explicit_pool, expected);
        assert_eq!(compression_none, expected);

        let implicit_zstd = factory
            .effective_key(&with_field(base.clone(), "compression", json!({"algorithm": "zstd"})))
            .expect("implicit zstd level key");
        let explicit_zstd = factory
            .effective_key(&with_field(
                base,
                "compression",
                json!({"algorithm": "zstd", "level": 3}),
            ))
            .expect("explicit zstd level key");
        assert_eq!(implicit_zstd, explicit_zstd);
    }

    #[test]
    fn sqlite_effective_key_ignores_pool_for_memory_databases() {
        let factory = SqliteBackendFactory;
        for database_url in ["sqlite::memory:", "sqlite:///tmp/praxis-shared?mode=memory"] {
            let config = |max_connections| {
                json!({
                    "database_url": database_url,
                    "responses_table": "responses",
                    "conversations_table": "conversations",
                    "pool": { "max_connections": max_connections },
                })
            };

            assert_eq!(
                factory.effective_key(&config(1)).expect("first pool key"),
                factory.effective_key(&config(8)).expect("second pool key"),
                "in-memory SQLite always uses one connection: {database_url}"
            );
        }

        let file_config = |max_connections| {
            json!({
                "database_url": "sqlite:///tmp/praxis-file.db?mode=rwc",
                "responses_table": "responses",
                "conversations_table": "conversations",
                "pool": { "max_connections": max_connections },
            })
        };
        assert_ne!(
            factory.effective_key(&file_config(1)).expect("first file pool key"),
            factory.effective_key(&file_config(8)).expect("second file pool key"),
            "file-backed pool settings remain part of backend identity"
        );
    }

    #[test]
    fn sqlite_namespace_key_ignores_pool_and_compression() {
        let base = json!({
            "database_url": "sqlite:///tmp/praxis-namespace.db?mode=rwc",
            "responses_table": "responses",
            "conversations_table": "conversations",
        });
        let factory = SqliteBackendFactory;
        let expected = factory.namespace_key(&base).expect("base namespace key");
        let different_runtime_settings = with_field(
            with_field(base, "pool", json!({"max_connections": 3})),
            "compression",
            json!({"algorithm": "zstd", "level": 5}),
        );

        assert_eq!(
            factory
                .namespace_key(&different_runtime_settings)
                .expect("namespace key with runtime overrides"),
            expected
        );
    }

    #[test]
    fn sqlite_private_memory_urls_have_no_namespace_key() {
        let factory = SqliteBackendFactory;
        for database_url in [
            "sqlite::memory:",
            "sqlite://:memory:",
            "sqlite://file::memory:",
            "sqlite://%3Amemory%3A",
            "sqlite://?mode=memory",
            "sqlite://",
            "sqlite://?mode=rwc",
            "sqlite://private?mode=memory&cache=private",
            "sqlite://private?vfs=memdb",
        ] {
            let config = json!({
                "database_url": database_url,
                "responses_table": "responses",
                "conversations_table": "conversations",
            });
            assert_eq!(
                factory.namespace_key(&config).expect("private memory namespace"),
                None,
                "{database_url}"
            );
        }
    }

    #[test]
    fn sqlite_named_shared_memory_has_stable_namespace_key() {
        let factory = SqliteBackendFactory;
        for database_url in ["sqlite://shared?mode=memory", "sqlite://file::memory:?cache=shared"] {
            let config = json!({
                "database_url": database_url,
                "responses_table": "responses",
                "conversations_table": "conversations",
            });

            let first = factory.namespace_key(&config).expect("first named memory namespace");
            let second = factory.namespace_key(&config).expect("second named memory namespace");
            assert!(first.is_some(), "{database_url}");
            assert_eq!(first, second, "{database_url}");
        }
    }

    #[test]
    fn sqlite_absolute_memdb_has_stable_namespace_key() {
        let factory = SqliteBackendFactory;
        let config = json!({
            "database_url": "sqlite:///tmp/praxis-absolute-memdb?vfs=memdb",
            "responses_table": "responses",
            "conversations_table": "conversations",
        });

        let first = factory.namespace_key(&config).expect("first memdb namespace");
        let second = factory.namespace_key(&config).expect("second memdb namespace");
        assert!(first.is_some(), "absolute memdb names are shared across connections");
        assert_eq!(first, second);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "the three namespace boundary assertions belong in one regression test"
    )]
    fn sqlite_named_memory_is_distinct_from_disk_at_same_path() {
        let factory = SqliteBackendFactory;
        let config = |database_url| {
            json!({
                "database_url": database_url,
                "responses_table": "responses",
                "conversations_table": "conversations",
            })
        };

        assert_ne!(
            factory
                .namespace_key(&config("sqlite:///tmp/praxis-namespace.db?mode=memory"))
                .expect("memory namespace"),
            factory
                .namespace_key(&config("sqlite:///tmp/praxis-namespace.db?mode=rwc"))
                .expect("file namespace"),
        );
        assert_ne!(
            factory
                .namespace_key(&config("sqlite:///tmp/praxis-namespace.db?vfs=memdb"))
                .expect("memdb namespace"),
            factory
                .namespace_key(&config("sqlite:///tmp/praxis-namespace.db?mode=rwc"))
                .expect("file namespace"),
        );
        assert_ne!(
            factory
                .namespace_key(&config("sqlite:///tmp/praxis-namespace.db?vfs=memdb"))
                .expect("memdb namespace"),
            factory
                .namespace_key(&config("sqlite:///tmp/praxis-namespace.db?mode=memory"))
                .expect("shared-cache memory namespace"),
        );
    }

    #[test]
    fn sqlite_named_memory_preserves_exact_uri_name() {
        let factory = SqliteBackendFactory;
        let config = |database_url| {
            json!({
                "database_url": database_url,
                "responses_table": "responses",
                "conversations_table": "conversations",
            })
        };
        let absolute = format!(
            "sqlite://{}?mode=memory",
            std::env::current_dir()
                .expect("current directory")
                .join("praxis-named-memory")
                .display()
        );

        assert_ne!(
            factory
                .namespace_key(&config("sqlite://praxis-named-memory?mode=memory"))
                .expect("relative named memory namespace"),
            factory
                .namespace_key(&config(&absolute))
                .expect("absolute named memory namespace"),
        );
    }

    #[cfg(feature = "_postgres")]
    #[test]
    fn postgres_effective_key_canonicalizes_default_ssl_mode() {
        let base = json!({
            "database_url": "postgresql://user@8.8.8.8/store",
            "responses_table": "responses",
            "conversations_table": "conversations",
        });
        let factory = PostgresBackendFactory;
        let implicit = factory.effective_key(&base).expect("implicit TLS key");
        let explicit = factory
            .effective_key(&with_field(base, "ssl_mode", json!("verify-full")))
            .expect("explicit TLS key");

        assert_eq!(implicit, explicit);
    }

    #[cfg(feature = "_postgres")]
    #[test]
    fn postgres_namespace_key_ignores_credentials_tls_pool_and_compression() {
        let base = json!({
            "database_url": "postgresql://user:secret@db.example.com/store",
            "responses_table": "responses",
            "conversations_table": "conversations",
        });
        let factory = PostgresBackendFactory;
        let expected = factory.namespace_key(&base).expect("base namespace key");
        let different_runtime_settings = with_field(
            with_field(
                with_field(
                    with_field(
                        base,
                        "database_url",
                        json!("postgresql://user:other@db.example.com/store"),
                    ),
                    "ssl_mode",
                    json!("require"),
                ),
                "pool",
                json!({"max_connections": 3}),
            ),
            "compression",
            json!({"algorithm": "zstd", "level": 5}),
        );

        assert_eq!(
            factory
                .namespace_key(&different_runtime_settings)
                .expect("namespace key with runtime overrides"),
            expected
        );
    }

    #[cfg(feature = "_postgres")]
    #[test]
    fn postgres_namespace_key_conservatively_ignores_roles() {
        let base = json!({
            "database_url": "postgresql://first@db.example.com/store",
            "responses_table": "responses",
            "conversations_table": "conversations",
        });
        let factory = PostgresBackendFactory;
        let expected = factory.namespace_key(&base).expect("base namespace key");
        assert_eq!(
            factory
                .namespace_key(&with_field(
                    base,
                    "database_url",
                    json!("postgresql://second@db.example.com/store"),
                ))
                .expect("second-role namespace key"),
            expected,
            "credentials cannot hide collisions in the same explicit database"
        );
    }

    #[cfg(feature = "_postgres")]
    #[test]
    fn postgres_namespace_key_ignores_runtime_options_but_keeps_search_path() {
        let factory = PostgresBackendFactory;
        let key = |query: &str| {
            factory
                .namespace_key(&json!({
                    "database_url": format!("postgresql://u@db.example.com/store{query}"),
                    "responses_table": "responses",
                    "conversations_table": "conversations",
                }))
                .expect("namespace key")
        };
        let plain = key("");
        assert_eq!(
            plain,
            key("?options=-cstatement_timeout%3D30000"),
            "runtime-only options do not change the namespace"
        );
        let first = key("?options=-csearch_path%3Da");
        assert_ne!(plain, first, "search_path selects a schema");
        assert_ne!(first, key("?options=-csearch_path%3Db"));
        assert_eq!(first, key("?options[search_path]=a&options[statement_timeout]=1"));
    }

    #[cfg(feature = "_postgres")]
    #[test]
    fn search_path_options_reads_every_libpq_form() {
        for options in [
            "-c search_path=a",
            "-csearch_path=a",
            "--search_path=a",
            "--search-path=a",
            "-c statement_timeout=1 -c search_path=a",
            "  -c   search_path=a  ",
            "-c search_path=b -c search_path=a",
        ] {
            assert_eq!(super::search_path_options(options), "search_path=a", "{options}");
        }
        for options in ["", "-c statement_timeout=1", "-d 5 -S 64", "--", "-c", "-c search_path"] {
            assert_eq!(super::search_path_options(options), "", "{options}");
        }
    }

    #[cfg(feature = "_postgres")]
    #[test]
    fn search_path_options_honors_backslash_escapes() {
        let parse = super::search_path_options;
        // `\ ` is a literal space inside one argument.
        assert_eq!(parse(r"-c search_path=a\ b"), "search_path=a b");
        // `\\` is a literal backslash.
        assert_eq!(parse(r"-c search_path=a\\b"), r"search_path=a\b");
        // An escaped space does not end the argument, so the rest is part of the value.
        assert_eq!(parse(r"-csearch_path=a\ -cb=c"), "search_path=a -cb=c");
        // sqlx writes `options[search_path]=a b` in this escaped form.
        assert_eq!(parse(r"-c search_path=a\ b"), parse(r"-csearch_path=a\ b"));
    }

    #[cfg(feature = "_postgres")]
    #[test]
    fn postgres_namespace_key_distinguishes_socket_ports() {
        let factory = PostgresBackendFactory;
        let socket_config = |port| {
            json!({
                "database_url": format!("postgresql:///store?host=/tmp&port={port}"),
                "responses_table": "responses",
                "conversations_table": "conversations",
            })
        };
        assert_ne!(
            factory
                .namespace_key(&socket_config(5432))
                .expect("first socket namespace key"),
            factory
                .namespace_key(&socket_config(5433))
                .expect("second socket namespace key"),
            "PostgreSQL socket filenames include the server port"
        );
    }

    #[tokio::test]
    async fn initial_load_builds_real_sqlite() {
        let dir = TempDir::new().expect("tempdir");
        let cache = sqlite_cache();

        let provisioned = cache
            .provision(&[sqlite_ref("default", &dir, "a.db")])
            .await
            .expect("real sqlite initial load");

        assert!(provisioned.registry.contains("default"));
    }

    #[tokio::test]
    async fn reload_reuses_same_sqlite_backend() {
        let dir = TempDir::new().expect("tempdir");
        let cache = sqlite_cache();
        let refs = [sqlite_ref("default", &dir, "a.db")];

        let gen1 = cache.provision(&refs).await.expect("gen1");
        let gen2 = cache.provision(&refs).await.expect("gen2");

        // Reused: releasing gen1 must not close the pool gen2 still uses, so a
        // gen2 provision-equivalent still resolves.
        gen1.lease.release().await;
        assert!(gen2.registry.contains("default"));
        gen2.lease.release().await;
    }

    #[tokio::test]
    async fn changed_url_builds_a_second_backend() {
        let dir = TempDir::new().expect("tempdir");
        let cache = sqlite_cache();

        let gen1 = cache
            .provision(&[sqlite_ref("default", &dir, "a.db")])
            .await
            .expect("gen1 on a.db");
        let gen2 = cache
            .provision(&[sqlite_ref("default", &dir, "b.db")])
            .await
            .expect("gen2 on b.db");

        assert!(gen1.registry.contains("default"));
        assert!(gen2.registry.contains("default"));
        gen1.lease.release().await;
        gen2.lease.release().await;
    }

    #[tokio::test]
    async fn unavailable_at_build_fails_closed_distinct_from_unknown() {
        let cache = sqlite_cache();
        // A read-only URL for a file that does not exist cannot initialize the
        // schema: a permanent SQLite failure.
        let bad = StoreRef {
            name: Arc::from("default"),
            backend_id: Arc::from("sqlite"),
            config: json!({
                "database_url": "sqlite:///nonexistent-dir/does-not-exist.db?mode=ro",
                "responses_table": "responses",
                "conversations_table": "conversations",
            }),
        };

        let result = cache.provision(&[bad]).await;
        let Err(err) = result else {
            panic!("expected a build failure")
        };
        match err {
            ProvisionError::Backend {
                source: praxis_ai_store::BackendError::Unavailable(_),
                ..
            } => {},
            other => panic!("expected backend-unavailable, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn dedup_shares_one_sqlite_pool() {
        let dir = TempDir::new().expect("tempdir");
        let cache = sqlite_cache();

        // Two names, one effective config (same url + tables) -> one backend.
        let provisioned = cache
            .provision(&[
                sqlite_ref("responses", &dir, "shared.db"),
                sqlite_ref("conversations", &dir, "shared.db"),
            ])
            .await
            .expect("both provision onto one pool");

        assert!(provisioned.registry.contains("responses"));
        assert!(provisioned.registry.contains("conversations"));
        assert!(
            provisioned.registry.shares_storage_with(&provisioned.registry),
            "same registry",
        );
        provisioned.lease.release().await;
    }
}

#[cfg(test)]
#[cfg(feature = "_postgres")]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::expect_used, clippy::indexing_slicing, clippy::panic, reason = "tests")]
mod postgres_tests {
    use praxis_ai_store::{BackendError, BackendHandle, StoreBackendFactory as _, StoreError};
    use serde_json::json;

    use super::{
        postgres::{PostgresBackendFactory, classify_initialization_error},
        postgres_files_factory::PostgresFileCatalogFactory,
    };

    #[test]
    fn schema_initialization_errors_are_terminal() {
        let schema_error = StoreError::Database(
            "schema validation failed: incompatible table; database recreation required".to_owned(),
        );
        assert!(matches!(
            classify_initialization_error("postgresql://user:secret@example.com/store", &schema_error),
            BackendError::Unavailable(message)
                if message.contains("database recreation required") && !message.contains("secret")
        ));

        let connection_error = StoreError::Database("connection refused".to_owned());
        assert!(matches!(
            classify_initialization_error("postgresql://user@example.com/store", &connection_error),
            BackendError::Transient(message) if message.contains("connection refused")
        ));
    }

    /// A client-cert mTLS config the response-store filter accepts must also
    /// pass factory validation: the factory runs the same TLS check.
    #[test]
    fn validate_accepts_client_cert_mtls_config() {
        let cfg = json!({
            "database_url": "postgres://svc@db.example.com:5432/app",
            "allow_private_database_url": true,
            "responses_table": "responses",
            "conversations_table": "conversations",
            "ssl_mode": "verify-full",
            "ssl_root_cert": "/etc/pki/ca.pem",
            "ssl_client_cert": "/etc/pki/client.pem",
            "ssl_client_key": "/etc/pki/client.key",
            "require_certificate_authentication": true,
        });
        PostgresBackendFactory
            .validate_config(&cfg)
            .expect("a client-cert config the filter accepts must validate");
    }

    /// A client cert under a non-verifying `ssl_mode` must be rejected, matching
    /// the filter's fail-closed check: `require` encrypts but does not verify.
    #[test]
    fn validate_rejects_client_cert_with_unverified_ssl_mode() {
        let cfg = json!({
            "database_url": "postgres://svc@db.example.com:5432/app",
            "allow_private_database_url": true,
            "responses_table": "responses",
            "conversations_table": "conversations",
            "ssl_mode": "require",
            "ssl_client_cert": "/etc/pki/client.pem",
            "ssl_client_key": "/etc/pki/client.key",
            "require_certificate_authentication": true,
        });
        let err = PostgresBackendFactory
            .validate_config(&cfg)
            .expect_err("a client cert under an unverified ssl_mode must be rejected")
            .to_string();
        // Assert the ssl_mode reason, so allowing the DNS host cannot let this
        // pass for the wrong reason.
        assert!(err.contains("verify-ca") && err.contains("verify-full"), "got: {err}");
    }

    /// A different client-certificate path is a different connection identity,
    /// so it must change the dedup key rather than collide onto one pool.
    #[test]
    fn client_cert_path_changes_the_effective_key() {
        let base = json!({
            "database_url": "postgres://svc@db.example.com:5432/app",
            "responses_table": "responses",
            "conversations_table": "conversations",
            "ssl_mode": "verify-full",
            "ssl_client_cert": "/etc/pki/client-a.pem",
            "ssl_client_key": "/etc/pki/client.key",
        });
        let mut other = base.clone();
        other
            .as_object_mut()
            .expect("object")
            .insert("ssl_client_cert".to_owned(), json!("/etc/pki/client-b.pem"));

        let k1 = PostgresBackendFactory.effective_key(&base).expect("base key");
        let k2 = PostgresBackendFactory.effective_key(&other).expect("other-cert key");
        assert_ne!(k1, k2, "a different client-certificate path must change the dedup key");
    }

    /// Certificate authentication changes the connection identity, so it must
    /// change the dedup key.
    #[test]
    fn cert_authentication_changes_the_effective_key() {
        let base = json!({
            "database_url": "postgres://svc@db.example.com:5432/app",
            "responses_table": "responses",
            "conversations_table": "conversations",
        });
        let mut with_cert = base.clone();
        with_cert
            .as_object_mut()
            .expect("object")
            .insert("require_certificate_authentication".to_owned(), json!(true));

        let k1 = PostgresBackendFactory.effective_key(&base).expect("base key");
        let k2 = PostgresBackendFactory.effective_key(&with_cert).expect("cert-auth key");
        assert_ne!(k1, k2, "certificate authentication must change the dedup key");
    }

    /// A files catalog config with a public literal IP, so the host check passes
    /// without the private-host opt-in.
    fn catalog_config() -> serde_json::Value {
        json!({
            "database_url": "postgres://svc@93.184.216.34:5432/app",
            "files_table": "openai_files",
            "tenant_quota_bytes": 1024,
            "store_id": "s3:bucket/files/",
        })
    }

    fn with(mut config: serde_json::Value, name: &str, value: serde_json::Value) -> serde_json::Value {
        config.as_object_mut().expect("object").insert(name.to_owned(), value);
        config
    }

    #[test]
    fn files_effective_key_changes_with_table_quota_tls_and_pool() {
        let base = PostgresFileCatalogFactory
            .effective_key(&catalog_config())
            .expect("base");
        for (field, value) in [
            ("files_table", json!("other_files")),
            ("tenant_quota_bytes", json!(2048)),
            ("store_id", json!("s3:other/files/")),
            ("ssl_mode", json!("require")),
            ("ssl_root_cert", json!("/etc/pki/ca.pem")),
            ("require_certificate_authentication", json!(true)),
            ("pool", json!({"max_connections": 3})),
        ] {
            let other = PostgresFileCatalogFactory
                .effective_key(&with(catalog_config(), field, value))
                .expect("key");
            assert_ne!(base, other, "{field} must change the dedup key");
        }
        assert_eq!(
            base,
            PostgresFileCatalogFactory
                .effective_key(&catalog_config())
                .expect("again")
        );
    }

    /// Cross-factory collision checks compare these keys, so they must match.
    #[test]
    fn files_namespace_key_equals_the_response_stores() {
        let responses = json!({
            "database_url": "postgres://svc:pw@db.example.com:5432/app?options=-csearch_path%3Dx",
            "responses_table": "responses",
            "conversations_table": "conversations",
        });
        let files = with(catalog_config(), "database_url", responses["database_url"].clone());
        assert_eq!(
            PostgresBackendFactory.namespace_key(&responses).expect("responses"),
            PostgresFileCatalogFactory.namespace_key(&files).expect("files"),
        );
    }

    #[test]
    fn files_validate_accepts_a_valid_config() {
        PostgresFileCatalogFactory
            .validate_config(&catalog_config())
            .expect("valid config");
    }

    #[test]
    fn files_validate_rejects_bad_config() {
        let mut missing_store_id = catalog_config();
        missing_store_id.as_object_mut().expect("object").remove("store_id");
        let cases = [
            (
                with(catalog_config(), "database_url", json!("postgres://svc@127.0.0.1/app")),
                "private",
            ),
            (
                with(catalog_config(), "files_table", json!("f".repeat(60))),
                "files table",
            ),
            (with(catalog_config(), "files_table", json!("Bad-Name")), "table name"),
            (
                with(catalog_config(), "tenant_quota_bytes", json!(u64::MAX)),
                "tenant_quota_bytes",
            ),
            (with(catalog_config(), "surprise", json!(1)), "surprise"),
            (with(catalog_config(), "store_id", json!("")), "store_id"),
            (missing_store_id, "store_id"),
        ];
        for (config, needle) in cases {
            match PostgresFileCatalogFactory.validate_config(&config) {
                Err(BackendError::Config(message)) => {
                    assert!(message.to_lowercase().contains(needle), "{needle}: {message}");
                },
                other => panic!("{needle}: expected a config error, got {other:?}"),
            }
        }
    }

    #[test]
    fn factory_validates_and_keys_a_postgres_catalog() {
        let config = catalog_config();
        PostgresFileCatalogFactory.validate_config(&config).expect("valid");
        assert!(PostgresFileCatalogFactory.effective_key(&config).is_ok());
        assert!(
            PostgresFileCatalogFactory
                .namespace_key(&config)
                .expect("namespace")
                .is_some()
        );
    }

    /// `BackendCache` keys factories by id; a duplicate would silently replace one.
    #[test]
    fn factory_ids_are_unique() {
        let factories = super::store_backend_factories();
        let ids: std::collections::HashSet<String> = factories.iter().map(|f| f.backend_id().to_owned()).collect();
        assert_eq!(ids.len(), factories.len());
    }

    #[test]
    fn catalog_initialization_errors_are_classified() {
        use praxis_ai_store::CatalogError;

        use super::postgres_files_factory::classify_initialization_error as classify;
        use crate::postgres_files::retry::PgBackendError;

        let url = "postgresql://user:secret@example.com/store";
        let backend = |e: PgBackendError| CatalogError::Backend(Box::new(e));
        assert!(matches!(
            classify(url, &backend(PgBackendError::new(
                crate::postgres_files::retry::PgFailure::Unavailable,
                "connection refused".to_owned()
            ))),
            BackendError::Transient(m) if m.contains("connection refused")
        ));
        assert!(matches!(
            classify(
                url,
                &backend(PgBackendError::non_retryable("schema incompatible secret"))
            ),
            BackendError::Unavailable(_)
        ));
        assert!(matches!(
            classify(url, &CatalogError::Conflict),
            BackendError::Unavailable(_)
        ));
    }

    /// Builds through the factory against a disposable database, then retires.
    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn factory_builds_a_postgres_catalog_and_retire_closes_it() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let config = json!({
            "database_url": std::env::var("DATABASE_URL").expect("DATABASE_URL"),
            "files_table": format!("factory_{nanos}"),
            "tenant_quota_bytes": 1024,
            "store_id": "s3:bucket/files/",
            "ssl_mode": "disable",
            "allow_private_database_url": true,
        });
        let built = PostgresFileCatalogFactory.build(&config).await.expect("build");
        assert!(matches!(built.backend, BackendHandle::FileCatalog(_)));
        built.retire.retire().await;
    }
}
