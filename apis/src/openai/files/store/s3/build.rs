// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! The constructor for the S3 file store described by the filter's `store:` config.

use std::sync::Arc;

use object_store::{ClientOptions, RetryConfig, aws::AmazonS3Builder, client::HttpConnector};
use praxis_filter::FilterError;
use zeroize::Zeroizing;

use super::{FileStore, S3FileStore};
use crate::{
    credential_source::{CredentialSource, DiagnosticContext, resolve_raw_token},
    openai::files::{FILES_FILTER_NAME, config::S3StoreConfig},
};

/// Resolve one `store.credentials` source, naming `field` in every error.
///
/// This adds only a fixed label to the source module's error, which carries the
/// variable name or file path but not the secret.
fn resolve(source: &CredentialSource, field: &str) -> Result<Zeroizing<String>, FilterError> {
    let ctx = DiagnosticContext {
        owner: FILES_FILTER_NAME,
        reference: None,
    };
    resolve_raw_token(source, &ctx).map_err(|error| format!("{error} (store.credentials.{field})").into())
}

/// Build the S3 file store described by `cfg`, sending requests through
/// `connector`.
///
/// Credentials are read now from `cfg.credentials`, so an unset variable or
/// unreadable file fails here. They are passed to the builder explicitly: the
/// ambient `AWS_*` variables are never read. Requests are path-style, and
/// the cluster owns transport retries and request deadlines. Keys sit under
/// `cfg.prefix` when it is set.
/// The signing endpoint comes from the cluster's fixed HTTP authority.
///
/// # Errors
///
/// Returns [`FilterError`] when a credential cannot be resolved or the S3
/// client cannot be built.
pub(crate) fn build_s3_file_store(
    cfg: &S3StoreConfig,
    endpoint: String,
    connector: impl HttpConnector,
) -> Result<Arc<dyn FileStore>, FilterError> {
    let credentials = &cfg.credentials;
    let access_key_id = resolve(&credentials.access_key_id, "access_key_id")?;
    let secret_access_key = resolve(&credentials.secret_access_key, "secret_access_key")?;
    let session_token = credentials
        .session_token
        .as_ref()
        .map(|source| resolve(source, "session_token"))
        .transpose()?;
    let builder = configure(cfg, &access_key_id, &secret_access_key, connector);
    let builder = with_signing_origin(builder, endpoint, session_token.as_ref().map(|token| token.as_str()));
    let store = if cfg.prefix.is_empty() {
        S3FileStore::new(builder)
    } else {
        S3FileStore::with_prefix(builder, &cfg.prefix)
    }
    .map_err(|error| -> FilterError {
        format!("{FILES_FILTER_NAME}: cannot build the S3 file store: {error}").into()
    })?;
    Ok(Arc::new(store))
}

/// Configure the S3 builder: explicit credentials and path-style requests.
fn configure(
    cfg: &S3StoreConfig,
    access_key_id: &str,
    secret_access_key: &str,
    connector: impl HttpConnector,
) -> AmazonS3Builder {
    AmazonS3Builder::new()
        .with_bucket_name(&cfg.bucket)
        .with_region(&cfg.region)
        .with_client_options(
            ClientOptions::new()
                .with_allow_http(cfg.allow_http)
                .with_timeout_disabled(),
        )
        .with_access_key_id(access_key_id)
        .with_secret_access_key(secret_access_key)
        // The SDK shares one budget for transport and embedded S3 errors.
        // Only the connector retries transient errors inside a 200 completion.
        .with_retry(RetryConfig {
            max_retries: 0,
            ..RetryConfig::default()
        })
        .with_http_connector(connector)
}

/// Apply the cluster's signing origin and the optional session token.
///
/// Kept apart from [`build_s3_file_store`] because every by-value builder call is a
/// 1.5 KB stack temporary, and one function holding them all exceeds clippy's
/// stack-frame limit.
fn with_signing_origin(builder: AmazonS3Builder, endpoint: String, token: Option<&str>) -> AmazonS3Builder {
    let builder = builder.with_endpoint(endpoint);
    if let Some(token) = token {
        builder.with_token(token)
    } else {
        builder
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests")]
mod tests {
    use object_store::{ClientConfigKey, aws::AmazonS3ConfigKey, client::HttpClient};

    use super::*;

    #[derive(Debug)]
    struct UnusedConnector;

    impl HttpConnector for UnusedConnector {
        fn connect(&self, _options: &ClientOptions) -> object_store::Result<HttpClient> {
            Err(object_store::Error::NotSupported {
                source: "unexpected transport initialization".into(),
            })
        }
    }

    fn config(access: &str, secret: &str, extra: &str) -> S3StoreConfig {
        serde_yaml::from_str(&format!(
            "cluster: s3\nbucket: praxis-files\nprefix: files/\nregion: us-east-1\n\
             multipart_lifecycle_configured: true\ncredentials:\n  access_key_id: {access}\n  \
             secret_access_key: {secret}\n{extra}"
        ))
        .expect("store config")
    }

    fn error_of(cfg: &S3StoreConfig) -> String {
        build_s3_file_store(cfg, "https://s3.example.com/".to_owned(), UnusedConnector)
            .map(|_| ())
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn configured_store_leaves_the_request_deadline_to_the_cluster() {
        let cfg = config("{ value: k }", "{ value: s }", "");
        let builder = configure(&cfg, "k", "s", UnusedConnector);
        assert_eq!(
            builder.get_config_value(&AmazonS3ConfigKey::Client(ClientConfigKey::Timeout)),
            None
        );
    }

    #[test]
    fn unresolvable_sources_fail_naming_the_field() {
        let cfg = config("{ env_var: PRAXIS_TEST_S3_UNSET_VARIABLE }", "{ value: s }", "");
        let error = error_of(&cfg);
        assert!(error.contains("PRAXIS_TEST_S3_UNSET_VARIABLE"), "{error}");
        assert!(error.contains("store.credentials.access_key_id"), "{error}");

        let cfg = config("{ value: k }", "{ file: /nonexistent/praxis-test-secret }", "");
        let error = error_of(&cfg);
        assert!(error.contains("store.credentials.secret_access_key"), "{error}");

        let cfg = config("{ value: k }", "{ value: s }", "  session_token: { value: '  ' }\n");
        let error = error_of(&cfg);
        assert!(error.contains("store.credentials.session_token"), "{error}");
    }

    #[test]
    fn secrets_stay_out_of_errors_and_logs() {
        // Oversized, so each source fails while holding the marker.
        let secret = "marker-secret-must-not-leak".repeat(1024);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secret");
        std::fs::write(&path, &secret).unwrap();
        let mut errors: [String; 2] = Default::default();
        let logs = crate::test_utils::capture_log_output(|| {
            let by_value = config(&format!("{{ value: {secret} }}"), "{ value: s }", "");
            let by_file = config("{ value: k }", &format!("{{ file: {} }}", path.display()), "");
            errors = [error_of(&by_value), error_of(&by_file)];
        });
        let [by_value_error, by_file_error] = &errors;
        assert!(
            by_value_error.contains("store.credentials.access_key_id"),
            "{by_value_error}"
        );
        assert!(
            by_file_error.contains("store.credentials.secret_access_key"),
            "{by_file_error}"
        );
        for text in errors.iter().chain([&logs]) {
            assert!(!text.contains("marker-secret"), "{text}");
        }
    }
}
