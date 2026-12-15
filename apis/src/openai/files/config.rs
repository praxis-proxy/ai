// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Configuration for the `openai_files` filter.

use std::{num::NonZeroU32, time::Duration};

use praxis_ai_store::{POSTGRES_FILE_CATALOG_BACKEND_ID, PoolConfig, SslMode, validate_table_identifier};
#[cfg(feature = "_store-postgres")]
use praxis_ai_store_backends::{PgTlsConfig, postgres_url};
use praxis_filter::{FilterError, parse_filter_config};
use secrecy::{ExposeSecret as _, SecretString};
use serde::Deserialize;
use serde_json::Value;

use super::cleanup::validate_cleanup;
use crate::credential_source::CredentialSource;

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
    #[serde(with = "serde_yaml::with::singleton_map")]
    pub catalog: CatalogConfig,

    /// Byte store settings: exactly one backend key.
    #[serde(with = "serde_yaml::with::singleton_map")]
    pub store: StoreConfig,

    /// Maximum size of one file in bytes. Defaults to 512 MiB.
    #[serde(default = "default_max_file_bytes")]
    pub max_file_bytes: u64,

    /// Time allowed for one upload, from quota reservation through catalog
    /// completion (humantime, for example `15m`). Defaults to 5 minutes.
    /// Together with `reconciliation_timeout`, it must be at most 60 minutes.
    #[serde(default = "default_upload_timeout", with = "humantime_serde")]
    pub upload_timeout: Duration,

    /// Extra time to recover a timed-out catalog completion or to clean up a
    /// failed upload; `0s` leaves cleanup to the reaper. Defaults to 10 seconds.
    #[serde(default = "default_reconciliation_timeout", with = "humantime_serde")]
    pub reconciliation_timeout: Duration,

    /// Time between cleanup passes (humantime). Defaults to 1 minute.
    #[serde(default = "default_sweep_interval", with = "humantime_serde")]
    pub sweep_interval: Duration,

    /// Rows handled by one catalog call of the cleanup pass. Defaults to 100.
    #[serde(default = "default_sweep_batch_size")]
    pub sweep_batch_size: NonZeroU32,
}

/// Serde default for [`FilesConfig::max_file_bytes`]: the OpenAI file size limit.
const fn default_max_file_bytes() -> u64 {
    512 * 1024 * 1024
}

/// Serde default for [`FilesConfig::upload_timeout`].
const fn default_upload_timeout() -> Duration {
    Duration::from_mins(5)
}

/// Serde default for [`FilesConfig::reconciliation_timeout`].
const fn default_reconciliation_timeout() -> Duration {
    Duration::from_secs(10)
}

/// Serde default for [`FilesConfig::sweep_interval`].
const fn default_sweep_interval() -> Duration {
    Duration::from_mins(1)
}

/// Serde default for [`FilesConfig::sweep_batch_size`].
const fn default_sweep_batch_size() -> NonZeroU32 {
    NonZeroU32::MIN.saturating_add(99)
}

// -----------------------------------------------------------------------------
// StoreConfig
// -----------------------------------------------------------------------------

/// The `store:` mapping of [`FilesConfig`]: exactly one backend key, naming
/// where file bytes live.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum StoreConfig {
    /// An S3-compatible object store reached through a top-level `clusters:` entry.
    S3(S3StoreConfig),
}

/// The `store.s3:` mapping.
///
/// Unknown fields are rejected, as in the rest of the filter config.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(
    not(any(test, feature = "openai-files-s3")),
    expect(dead_code, reason = "read when the store is built")
)]
pub(crate) struct S3StoreConfig {
    /// Name of the top-level cluster that carries the store endpoint.
    pub cluster: String,

    /// Bucket name. Part of the store identity.
    pub bucket: String,

    /// Optional key prefix inside the bucket. Part of the store identity.
    /// Normalized on parse: one trailing `/` is removed.
    #[serde(default, deserialize_with = "deserialize_prefix")]
    pub prefix: String,

    /// Region used for request signing.
    pub region: String,

    /// Operator attestation that the bucket aborts incomplete multipart
    /// uploads. Must be `true`.
    #[serde(default)]
    pub multipart_lifecycle_configured: bool,

    /// Static credentials, each from a shared credential source. Read once when
    /// the filter is built: a rotated secret file or an expired session token
    /// has no effect until the pipeline is rebuilt, so byte-store requests can
    /// fail until the configuration reloads or the proxy restarts.
    // TEMPORARY: inline credentials stand in for cluster-level SigV4 signing,
    // which core lacks. They become optional once it lands:
    // https://github.com/praxis-proxy/praxis/issues/1786
    pub credentials: S3Credentials,
}

/// The `store.credentials:` mapping: static S3 keys.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(
    not(feature = "openai-files-s3"),
    expect(dead_code, reason = "resolved when the store is built")
)]
pub(crate) struct S3Credentials {
    /// Access key id.
    pub access_key_id: CredentialSource,

    /// Secret access key.
    pub secret_access_key: CredentialSource,

    /// Optional session token for temporary credentials.
    #[serde(default)]
    pub session_token: Option<CredentialSource>,
}

impl StoreConfig {
    /// Identity of the configured byte store: `s3:{bucket}/{prefix}`.
    ///
    /// The endpoint and cluster are excluded on purpose, so renaming a cluster
    /// or pointing it at an alias does not look like a different store. The
    /// prefix is already normalized by deserialization.
    pub(crate) fn store_id(&self) -> String {
        match self {
            Self::S3(s3) => format!("s3:{}/{}", s3.bucket, s3.prefix),
        }
    }
}

/// Deserialize the key prefix, removing one trailing `/` (`files/` is `files`).
///
/// Shape errors (leading `/`, empty segments) are left for [`validate_store`]
/// so they are reported with the filter name. A lone `/` is kept so that
/// validation rejects it.
fn deserialize_prefix<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    let prefix = String::deserialize(deserializer)?;
    Ok(match prefix.strip_suffix('/') {
        Some(rest) if !rest.is_empty() => rest.to_owned(),
        _ => prefix,
    })
}

/// Validate the `store:` mapping without any I/O.
///
/// Checks only what any object-store backend needs; names and regions are the
/// provider's to judge.
fn validate_store(store: &StoreConfig) -> Result<(), FilterError> {
    match store {
        StoreConfig::S3(s3) => validate_s3(s3),
    }
}

/// Validate the `store.s3:` settings.
fn validate_s3(store: &S3StoreConfig) -> Result<(), FilterError> {
    for (name, value) in [
        ("cluster", &store.cluster),
        ("bucket", &store.bucket),
        ("region", &store.region),
    ] {
        if value.is_empty() {
            return Err(format!("{FILES_FILTER_NAME}: store '{name}' must not be empty").into());
        }
    }
    if store.bucket.contains('/') {
        return Err(format!("{FILES_FILTER_NAME}: store 'bucket' must not contain '/'; use 'prefix'").into());
    }
    if store.prefix.starts_with('/') || store.prefix.ends_with('/') || store.prefix.contains("//") {
        return Err(format!(
            "{FILES_FILTER_NAME}: store 'prefix' must not start with '/' or contain empty segments ('//')"
        )
        .into());
    }
    if !store.multipart_lifecycle_configured {
        return Err(format!(
            "{FILES_FILTER_NAME}: store 'multipart_lifecycle_configured' must be true. Configure a lifecycle rule on \
             the bucket that aborts incomplete multipart uploads, then set it to attest that (see the openai_files \
             filter documentation)"
        )
        .into());
    }
    Ok(())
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

/// Validate the parsed configuration.
pub(crate) fn validate_config(cfg: &FilesConfig) -> Result<(), FilterError> {
    if cfg.max_file_bytes == 0 {
        return Err(format!("{FILES_FILTER_NAME}: 'max_file_bytes' must be greater than zero").into());
    }
    validate_cleanup(cfg)?;
    match &cfg.catalog {
        CatalogConfig::Postgres(catalog) => validate_postgres(catalog)?,
    }
    validate_store(&cfg.store)?;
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
/// mapping under the selected `catalog` backend key, plus the `store_id` of the configured
/// byte store.
///
/// The serving-runtime provisioner reads this so it can register the catalog
/// into the per-listener registry the filter resolves at request time. The
/// parsed config applies the defaults (`files_table`); every other value,
/// including secrets, passes through from the original YAML without a
/// round-trip. The backend is selected by [`catalog_backend_id`]. The
/// `store_id` is part of the effective key, so a changed bucket or prefix
/// builds a new catalog, which checks the identity bound in the database.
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
    catalog.insert("store_id".to_owned(), Value::String(cfg.store.store_id()));
    Ok(Value::Object(catalog))
}

#[cfg(test)]
#[expect(clippy::expect_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use serde_json::json;

    use super::{
        super::cleanup::{CLEANUP_LEASE, STORE_DELETE_TIMEOUT, cleanup_policy_from_files},
        *,
    };

    fn yaml(text: &str) -> serde_yaml::Value {
        serde_yaml::from_str(text).expect("test yaml")
    }

    const CATALOG: &str =
        "catalog:\n  postgres:\n    database_url: postgres://u:p@127.0.0.1/db\n    tenant_quota_bytes: 1024\n";

    const STORE: &str = "store:\n  s3:\n    cluster: s3\n    bucket: praxis-files\n    prefix: files/\n    region: \
         us-east-1\n    multipart_lifecycle_configured: true\n    credentials:\n      access_key_id: { value: AKIA }\n      \
         secret_access_key: { env_var: S3_SECRET }\n";

    fn minimal() -> String {
        format!("{CATALOG}{STORE}")
    }

    fn with_store(store: &str) -> String {
        format!("{CATALOG}{store}")
    }

    /// The `store:` block with one line replaced.
    fn store_with(old: &str, new: &str) -> String {
        assert!(STORE.contains(old), "{old}");
        with_store(&STORE.replace(old, new))
    }

    fn parse(text: &str) -> Result<FilesConfig, FilterError> {
        parse_filter_config(FILES_FILTER_NAME, &yaml(text))
    }

    fn s3(cfg: &FilesConfig) -> &S3StoreConfig {
        let StoreConfig::S3(s3) = &cfg.store;
        s3
    }

    #[test]
    fn store_ref_config_applies_defaults_and_unwraps_backend_key() {
        let config = store_ref_config(&yaml(&minimal())).expect("config");
        assert_eq!(
            config,
            json!({
                "database_url": "postgres://u:p@127.0.0.1/db",
                "tenant_quota_bytes": 1024,
                "files_table": "openai_files",
                "store_id": "s3:praxis-files/files",
            })
        );
        assert_eq!(
            catalog_backend_id(&yaml(&minimal())).expect("id"),
            POSTGRES_FILE_CATALOG_BACKEND_ID
        );
    }

    #[test]
    fn store_ref_config_keeps_configured_table_and_passthrough_fields() {
        let text = format!(
            "{CATALOG}    files_table: my_files\n    ssl_mode: require\n    pool:\n      max_connections: 3\n{STORE}"
        );
        let config = store_ref_config(&yaml(&text)).expect("config");
        assert_eq!(config["files_table"], "my_files");
        assert_eq!(config["ssl_mode"], "require");
        assert_eq!(config["pool"]["max_connections"], 3);
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let top = format!("{}other: 1\n", minimal());
        assert!(store_ref_config(&yaml(&top)).is_err());
        let nested = format!("{CATALOG}    bogus: 1\n{STORE}");
        assert!(store_ref_config(&yaml(&nested)).is_err());
        assert!(
            store_ref_config(&yaml(&store_with(
                "    bucket: praxis-files\n",
                "    bucket: praxis-files\n    bogus: 1\n"
            )))
            .is_err()
        );
        assert!(
            store_ref_config(&yaml(&store_with(
                "    credentials:\n",
                "    credentials:\n      extra: { value: x }\n"
            )))
            .is_err()
        );
    }

    #[test]
    fn catalog_and_store_are_required() {
        assert!(store_ref_config(&yaml("{}")).is_err());
        assert!(store_ref_config(&yaml(CATALOG)).is_err(), "store is required");
        assert!(store_ref_config(&yaml(STORE)).is_err(), "catalog is required");
        assert!(
            store_ref_config(&yaml(
                "catalog:\n  sqlite:\n    database_url: x\n    tenant_quota_bytes: 1\n"
            ))
            .is_err()
        );
        assert!(store_ref_config(&yaml("catalog: {}\n")).is_err());
        let two = format!("{CATALOG}  sqlite:\n    database_url: x\n{STORE}");
        assert!(store_ref_config(&yaml(&two)).is_err());
    }

    #[test]
    fn validation_rejects_bad_catalog_settings() {
        let parse =
            |text: &str| -> Result<FilesConfig, FilterError> { parse_filter_config(FILES_FILTER_NAME, &yaml(text)) };
        let mut cfg = parse(&minimal()).expect("parse");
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

    #[test]
    fn unknown_store_backend_is_rejected() {
        assert!(parse(&store_with("  s3:", "  filesystem:")).is_err());
    }

    #[test]
    fn credential_sources_parse_and_session_token_is_optional() {
        let cfg = parse(&minimal()).expect("parse");
        let credentials = &s3(&cfg).credentials;
        assert!(credentials.session_token.is_none());
        let with_token = store_with(
            "secret_access_key: { env_var: S3_SECRET }\n",
            "secret_access_key: { file: /run/secrets/s3 }\n      session_token: { env_var: S3_TOKEN }\n",
        );
        let cfg = parse(&with_token).expect("parse");
        let credentials = &s3(&cfg).credentials;
        assert!(credentials.session_token.is_some());
        assert!(
            parse(&store_with("{ value: AKIA }", "AKIA")).is_err(),
            "scalar shorthand"
        );
    }

    #[test]
    fn service_limits_default_and_can_be_overridden() {
        let cfg = parse(&minimal()).expect("parse");
        assert_eq!(cfg.max_file_bytes, 512 * 1024 * 1024);
        assert_eq!(cfg.upload_timeout, Duration::from_mins(5));
        assert_eq!(cfg.reconciliation_timeout, Duration::from_secs(10));

        let text = format!(
            "{}max_file_bytes: 1000\nupload_timeout: 2m\nreconciliation_timeout: 0s\n",
            minimal()
        );
        let cfg = parse(&text).expect("parse");
        assert_eq!(cfg.max_file_bytes, 1000);
        assert_eq!(cfg.upload_timeout, Duration::from_mins(2));
        assert_eq!(cfg.reconciliation_timeout, Duration::ZERO);
        // The limits belong to the filter, not the catalog backend's key.
        let config = store_ref_config(&yaml(&text)).expect("config");
        assert!(config.get("max_file_bytes").is_none());
        assert!(parse(&format!("{}upload_timeout: soon\n", minimal())).is_err());
    }

    #[test]
    fn zero_max_file_bytes_is_rejected() {
        let cfg = parse(&format!("{}max_file_bytes: 0\n", minimal())).expect("parse");
        let error = validate_config(&cfg).expect_err("zero limit").to_string();
        assert!(error.contains("max_file_bytes"), "{error}");
    }

    #[test]
    fn store_validation_rejects_bad_settings() {
        for (old, new) in [
            ("    bucket: praxis-files\n", "    bucket: ''\n"),
            ("    bucket: praxis-files\n", "    bucket: a/b\n"),
            ("    prefix: files/\n", "    prefix: /files\n"),
            ("    prefix: files/\n", "    prefix: a//b\n"),
            ("    cluster: s3\n", "    cluster: ''\n"),
            ("    region: us-east-1\n", "    region: ''\n"),
        ] {
            let cfg = parse(&store_with(old, new)).expect("parses");
            assert!(validate_store(&cfg.store).is_err(), "{new}");
        }
    }

    #[test]
    fn store_validation_is_provider_agnostic() {
        // Naming rules belong to the provider; only the shape is checked here.
        for (old, new) in [
            ("    bucket: praxis-files\n", "    bucket: Mixed_Case.Bucket\n"),
            ("    bucket: praxis-files\n", "    bucket: data--use1-az4--x-s3\n"),
            ("    region: us-east-1\n", "    region: auto\n"),
            ("    prefix: files/\n", "    prefix: a/b/../c\n"),
        ] {
            let cfg = parse(&store_with(old, new)).expect("parses");
            assert!(validate_store(&cfg.store).is_ok(), "{new}");
        }
    }

    #[test]
    fn lifecycle_attestation_must_be_true() {
        for text in [
            store_with(
                "multipart_lifecycle_configured: true",
                "multipart_lifecycle_configured: false",
            ),
            store_with("    multipart_lifecycle_configured: true\n", ""),
        ] {
            let cfg = parse(&text).expect("parses");
            let error = validate_store(&cfg.store).expect_err("attestation").to_string();
            assert!(error.contains("multipart_lifecycle_configured"), "{error}");
            assert!(error.contains("lifecycle rule"), "{error}");
        }
    }

    #[test]
    fn prefix_is_normalized_on_parse() {
        for (given, expected) in [("files", "files"), ("files/", "files"), ("", "")] {
            let cfg = parse(&store_with("    prefix: files/\n", &format!("    prefix: '{given}'\n"))).expect("parses");
            assert_eq!(s3(&cfg).prefix, expected, "{given}");
        }
    }

    #[test]
    fn store_id_ignores_cluster_region_and_credentials() {
        let base = parse(&minimal()).expect("parse").store.store_id();
        for (old, new) in [
            ("    cluster: s3\n", "    cluster: other\n"),
            ("    region: us-east-1\n", "    region: eu-west-1\n"),
            ("{ value: AKIA }", "{ value: OTHER }"),
        ] {
            let id = parse(&store_with(old, new)).expect("parse").store.store_id();
            assert_eq!(base, id, "{new}");
        }
        let other_bucket = parse(&store_with("praxis-files", "other-files")).expect("parse");
        assert_ne!(base, other_bucket.store.store_id());
    }

    #[test]
    fn cleanup_policy_defaults() {
        let policy = cleanup_policy_from_files(&yaml(&minimal())).expect("policy");
        assert_eq!(policy.sweep_interval, Duration::from_mins(1));
        assert_eq!(policy.batch_size.get(), 100);
        assert_eq!(policy.lease, CLEANUP_LEASE);
        assert_eq!(policy.store_delete_timeout, STORE_DELETE_TIMEOUT);
    }

    #[test]
    fn cleanup_policy_follows_configured_keys() {
        let text = format!("{}sweep_interval: 5s\nsweep_batch_size: 7\n", minimal());
        let policy = cleanup_policy_from_files(&yaml(&text)).expect("policy");
        assert_eq!(policy.sweep_interval, Duration::from_secs(5));
        assert_eq!(policy.batch_size.get(), 7);
    }

    #[test]
    fn cleanup_policy_accepts_upload_limits_up_to_sixty_minutes() {
        let at_limit = format!("{}upload_timeout: 59m\nreconciliation_timeout: 1m\n", minimal());
        let policy = cleanup_policy_from_files(&yaml(&at_limit)).expect("60 minutes is allowed");
        assert_eq!(policy, cleanup_policy_from_files(&yaml(&minimal())).expect("defaults"));

        let over_limit = format!("{}upload_timeout: 60m\n", minimal());
        let error = cleanup_policy_from_files(&yaml(&over_limit)).expect_err("default reconciliation exceeds the cap");
        assert!(error.to_string().contains("must be at most 60 minutes"), "{error}");
    }

    #[test]
    fn cleanup_rejects_zero_interval_and_zero_batch() {
        let zero_interval = format!("{}sweep_interval: 0s\n", minimal());
        let error = cleanup_policy_from_files(&yaml(&zero_interval)).expect_err("zero interval");
        assert!(error.to_string().contains("sweep_interval"), "{error}");
        let zero_batch = format!("{}sweep_batch_size: 0\n", minimal());
        assert!(cleanup_policy_from_files(&yaml(&zero_batch)).is_err());
    }

    #[test]
    fn sweep_keys_stay_out_of_the_catalog_ref_config() {
        let text = format!("{}sweep_interval: 5s\nsweep_batch_size: 7\n", minimal());
        let config = store_ref_config(&yaml(&text)).expect("config");
        assert_eq!(config, store_ref_config(&yaml(&minimal())).expect("config"));
    }
}
