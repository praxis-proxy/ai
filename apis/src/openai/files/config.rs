// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Configuration for the `openai_files` filter.

use praxis_ai_store::{POSTGRES_FILE_CATALOG_BACKEND_ID, PoolConfig, SslMode, validate_table_identifier};
#[cfg(feature = "_store-postgres")]
use praxis_ai_store_backends::{PgTlsConfig, postgres_url};
use praxis_filter::{FilterError, parse_filter_config};
use secrecy::{ExposeSecret as _, SecretString};
use serde::Deserialize;
use serde_json::Value;

/// Filter type name: the `filter:` value in YAML, the name in error messages,
/// and the type the serving runtime scans chains for.
pub const FILES_FILTER_NAME: &str = "openai_files";

/// Default Postgres table for the file catalog.
const DEFAULT_FILES_TABLE: &str = "openai_files";

// -----------------------------------------------------------------------------
// FilesConfig
// -----------------------------------------------------------------------------

/// YAML configuration for the [`OpenaiFilesFilter`].
///
/// Unknown fields are rejected so a misspelled setting fails at pipeline
/// construction.
///
/// [`OpenaiFilesFilter`]: super::OpenaiFilesFilter
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FilesConfig {
    /// Metadata catalog settings.
    ///
    /// `singleton_map` lets the YAML `Value` the filter receives select the
    /// backend by key, which its default enum handling reserves for `!tags`.
    #[serde(with = "serde_yaml::with::singleton_map")]
    pub catalog: CatalogConfig,
}

/// The `catalog:` mapping of [`FilesConfig`]: exactly one backend key.
/// [`catalog_backend_id`] maps each variant to the id of the factory that
/// provisions it.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CatalogConfig {
    /// `PostgreSQL` catalog. Requires `store-postgres`.
    Postgres(PostgresCatalogConfig),
}

/// The `catalog.postgres:` mapping.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(
    not(feature = "_store-postgres"),
    expect(dead_code, reason = "the TLS fields are read only by Postgres validation")
)]
pub(crate) struct PostgresCatalogConfig {
    /// Database connection URL. Wrapped in [`SecretString`] to prevent
    /// accidental logging of credentials.
    pub database_url: SecretString,

    /// Table name for file records. Defaults to `openai_files`.
    #[serde(default = "default_files_table")]
    pub files_table: String,

    /// Per-tenant byte quota across live and reserved files.
    pub tenant_quota_bytes: u64,

    /// Connection pool tuning options.
    #[serde(default)]
    pub pool: Option<PoolConfig>,

    /// TLS mode for `PostgreSQL` connections.
    #[serde(default)]
    pub ssl_mode: Option<SslMode>,

    /// Path to a PEM-encoded root CA certificate.
    #[serde(default)]
    pub ssl_root_cert: Option<SecretString>,

    /// Path to a PEM-encoded client certificate for mutual TLS.
    #[serde(default)]
    pub ssl_client_cert: Option<SecretString>,

    /// Path to the PEM-encoded PKCS#8 private key for `ssl_client_cert`.
    #[serde(default)]
    pub ssl_client_key: Option<SecretString>,

    /// Enforce the certificate-authentication compliance profile.
    #[serde(default)]
    pub require_certificate_authentication: bool,

    /// Allow `PostgreSQL` URLs that target local-sensitive addresses
    /// (local development and tests only).
    #[serde(default)]
    pub allow_private_database_url: bool,
}

/// Serde default for [`PostgresCatalogConfig::files_table`].
fn default_files_table() -> String {
    DEFAULT_FILES_TABLE.to_owned()
}

impl PostgresCatalogConfig {
    /// Borrow the `PostgreSQL` TLS settings as a [`PgTlsConfig`].
    #[cfg(feature = "_store-postgres")]
    fn tls_config(&self) -> PgTlsConfig<'_> {
        PgTlsConfig {
            ssl_mode: self.ssl_mode,
            ssl_root_cert: self.ssl_root_cert.as_ref().map(secrecy::ExposeSecret::expose_secret),
            ssl_client_cert: self.ssl_client_cert.as_ref().map(secrecy::ExposeSecret::expose_secret),
            ssl_client_key: self.ssl_client_key.as_ref().map(secrecy::ExposeSecret::expose_secret),
            require_certificate_authentication: self.require_certificate_authentication,
        }
    }
}

// -----------------------------------------------------------------------------
// Validation
// -----------------------------------------------------------------------------

/// Reject the Postgres catalog when it was not compiled into this binary.
#[cfg_attr(
    feature = "_store-postgres",
    expect(clippy::unnecessary_wraps, reason = "builds without Postgres reject the backend")
)]
fn validate_postgres_available() -> Result<(), FilterError> {
    #[cfg(not(feature = "_store-postgres"))]
    return Err(format!(
        "{FILES_FILTER_NAME}: catalog backend 'postgres' is unavailable; rebuild with the 'store-postgres' or \
         'store-postgres-cert-auth' feature"
    )
    .into());
    #[cfg(feature = "_store-postgres")]
    Ok(())
}

/// Validate the parsed configuration.
pub(crate) fn validate_config(cfg: &FilesConfig) -> Result<(), FilterError> {
    match &cfg.catalog {
        CatalogConfig::Postgres(catalog) => validate_postgres(catalog),
    }
}

/// Validate the `catalog.postgres:` settings.
fn validate_postgres(catalog: &PostgresCatalogConfig) -> Result<(), FilterError> {
    validate_postgres_available()?;
    let database_url = catalog.database_url.expose_secret();
    if database_url.is_empty() {
        return Err(format!("{FILES_FILTER_NAME}: catalog 'database_url' must not be empty").into());
    }
    validate_table_identifier(&catalog.files_table)
        .map_err(|e| format!("{FILES_FILTER_NAME}: invalid catalog files_table: {e}"))?;
    if i64::try_from(catalog.tenant_quota_bytes).is_err() {
        return Err(format!(
            "{FILES_FILTER_NAME}: catalog 'tenant_quota_bytes' must not exceed {}",
            i64::MAX
        )
        .into());
    }
    if let Some(pool) = &catalog.pool {
        pool.validate().map_err(|e| format!("{FILES_FILTER_NAME}: {e}"))?;
    }
    #[cfg(feature = "_store-postgres")]
    {
        postgres_url::validate_postgres_database_url(
            FILES_FILTER_NAME,
            database_url,
            catalog.allow_private_database_url,
        )?;
        catalog.tls_config().validate(FILES_FILTER_NAME, database_url)?;
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Store Ref
// -----------------------------------------------------------------------------

/// Id of the store backend factory that provisions this filter entry's catalog.
///
/// # Errors
///
/// Returns [`FilterError`] when the config does not parse.
pub fn catalog_backend_id(filter_config: &serde_yaml::Value) -> Result<&'static str, FilterError> {
    let cfg: FilesConfig = parse_filter_config(FILES_FILTER_NAME, filter_config)?;
    Ok(match cfg.catalog {
        CatalogConfig::Postgres(_) => POSTGRES_FILE_CATALOG_BACKEND_ID,
    })
}

/// Build the catalog factory config for a filter-chain entry: the flat
/// mapping under the selected `catalog` backend key.
///
/// The serving-runtime provisioner reads this so it can register the catalog
/// into the per-listener registry the filter resolves at request time. The
/// parsed config applies the defaults (`files_table`); every other value,
/// including secrets, passes through from the original YAML without a
/// round-trip. The backend is selected by [`catalog_backend_id`].
///
/// # Errors
///
/// Returns [`FilterError`] when the config does not parse or cannot be mapped to
/// JSON.
pub fn store_ref_config(filter_config: &serde_yaml::Value) -> Result<Value, FilterError> {
    let cfg: FilesConfig = parse_filter_config(FILES_FILTER_NAME, filter_config)?;
    let mut config = serde_json::to_value(filter_config)
        .map_err(|e| FilterError::from(format!("{FILES_FILTER_NAME}: config is not representable as JSON: {e}")))?;
    let CatalogConfig::Postgres(parsed) = cfg.catalog;
    let Some(Value::Object(mut catalog)) = config
        .get_mut("catalog")
        .and_then(|c| c.get_mut("postgres"))
        .map(Value::take)
    else {
        return Err(format!("{FILES_FILTER_NAME}: 'catalog.postgres' must be a mapping").into());
    };
    catalog.insert("files_table".to_owned(), Value::String(parsed.files_table));
    Ok(Value::Object(catalog))
}

#[cfg(test)]
#[expect(clippy::expect_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use serde_json::json;

    use super::*;

    fn yaml(text: &str) -> serde_yaml::Value {
        serde_yaml::from_str(text).expect("test yaml")
    }

    const MINIMAL: &str =
        "catalog:\n  postgres:\n    database_url: postgres://u:p@127.0.0.1/db\n    tenant_quota_bytes: 1024\n";

    #[test]
    fn store_ref_config_applies_defaults_and_unwraps_backend_key() {
        let config = store_ref_config(&yaml(MINIMAL)).expect("config");
        assert_eq!(
            config,
            json!({
                "database_url": "postgres://u:p@127.0.0.1/db",
                "tenant_quota_bytes": 1024,
                "files_table": "openai_files",
            })
        );
        assert_eq!(
            catalog_backend_id(&yaml(MINIMAL)).expect("id"),
            POSTGRES_FILE_CATALOG_BACKEND_ID
        );
    }

    #[test]
    fn store_ref_config_keeps_configured_table_and_passthrough_fields() {
        let text =
            format!("{MINIMAL}    files_table: my_files\n    ssl_mode: require\n    pool:\n      max_connections: 3\n");
        let config = store_ref_config(&yaml(&text)).expect("config");
        assert_eq!(config["files_table"], "my_files");
        assert_eq!(config["ssl_mode"], "require");
        assert_eq!(config["pool"]["max_connections"], 3);
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let top = format!("{MINIMAL}other: 1\n");
        assert!(store_ref_config(&yaml(&top)).is_err());
        let nested = format!("{MINIMAL}    bogus: 1\n");
        assert!(store_ref_config(&yaml(&nested)).is_err());
    }

    #[test]
    fn catalog_is_required() {
        assert!(store_ref_config(&yaml("{}")).is_err());
        assert!(
            store_ref_config(&yaml(
                "catalog:\n  sqlite:\n    database_url: x\n    tenant_quota_bytes: 1\n"
            ))
            .is_err()
        );
        assert!(store_ref_config(&yaml("catalog: {}\n")).is_err());
        let two = format!("{MINIMAL}  sqlite:\n    database_url: x\n");
        assert!(store_ref_config(&yaml(&two)).is_err());
    }

    #[test]
    fn validation_rejects_bad_catalog_settings() {
        let parse =
            |text: &str| -> Result<FilesConfig, FilterError> { parse_filter_config(FILES_FILTER_NAME, &yaml(text)) };
        let mut cfg = parse(MINIMAL).expect("parse");
        let CatalogConfig::Postgres(catalog) = &mut cfg.catalog;
        catalog.allow_private_database_url = true;
        assert_eq!(validate_config(&cfg).is_ok(), cfg!(feature = "_store-postgres"));
        let CatalogConfig::Postgres(catalog) = &mut cfg.catalog;
        catalog.tenant_quota_bytes = u64::MAX;
        assert!(validate_config(&cfg).is_err());
        let CatalogConfig::Postgres(catalog) = &mut cfg.catalog;
        catalog.tenant_quota_bytes = 1;
        catalog.files_table = "bad name".to_owned();
        assert!(validate_config(&cfg).is_err());
    }
}
