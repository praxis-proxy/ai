// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! The shared constructor for the S3 file store described by the filter's
//! `store:` config. The reaper reuses it.

#![cfg_attr(not(test), expect(dead_code, reason = "called when the filter builds its store"))]

use std::sync::Arc;

use object_store::{aws::AmazonS3Builder, client::HttpConnector};
use praxis_filter::FilterError;
use zeroize::Zeroizing;

use super::{FileStore, S3FileStore};
use crate::{
    credential_source::{CredentialSource, DiagnosticContext, resolve_raw_token},
    openai::files::{FILES_FILTER_NAME, config::StoreConfig},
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
/// `object_store` owns retries. Keys sit under `cfg.prefix` when it is set.
///
/// `endpoint` overrides the AWS endpoint for the region; `None` keeps the
/// default.
///
/// # Errors
///
/// Returns [`FilterError`] when a credential cannot be resolved or the S3
/// client cannot be built.
pub(crate) fn build_s3_file_store(
    cfg: &StoreConfig,
    endpoint: Option<&str>,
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

    let mut builder = AmazonS3Builder::new()
        .with_bucket_name(&cfg.bucket)
        .with_region(&cfg.region)
        .with_access_key_id(access_key_id.as_str())
        .with_secret_access_key(secret_access_key.as_str())
        .with_virtual_hosted_style_request(false)
        .with_http_connector(connector);
    if let Some(token) = &session_token {
        builder = builder.with_token(token.as_str());
    }
    if let Some(endpoint) = endpoint {
        // The caller builds the endpoint, so the scheme is deliberate.
        builder = builder
            .with_endpoint(endpoint)
            .with_allow_http(endpoint.starts_with("http://"));
    }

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

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests")]
mod tests {
    use super::*;
    use crate::openai::files::store::connector::tests::pending_connector;

    fn config(access: &str, secret: &str, extra: &str) -> StoreConfig {
        serde_yaml::from_str(&format!(
            "backend: s3\ncluster: s3\nbucket: praxis-files\nprefix: files/\nregion: us-east-1\n\
             multipart_lifecycle_configured: true\ncredentials:\n  access_key_id: {access}\n  \
             secret_access_key: {secret}\n{extra}"
        ))
        .expect("store config")
    }

    fn error_of(cfg: &StoreConfig) -> String {
        match build_s3_file_store(cfg, None, pending_connector()) {
            Ok(_) => panic!("expected an error"),
            Err(error) => error.to_string(),
        }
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
        let mut errors = Vec::new();
        let logs = crate::test_utils::capture_log_output(|| {
            let by_value = config(&format!("{{ value: {secret} }}"), "{ value: s }", "");
            let by_file = config("{ value: k }", &format!("{{ file: {} }}", path.display()), "");
            errors = vec![error_of(&by_value), error_of(&by_file)];
        });
        assert!(errors[0].contains("store.credentials.access_key_id"), "{}", errors[0]);
        assert!(
            errors[1].contains("store.credentials.secret_access_key"),
            "{}",
            errors[1]
        );
        for text in errors.iter().chain([&logs]) {
            assert!(!text.contains("marker-secret"), "{text}");
        }
    }
}
