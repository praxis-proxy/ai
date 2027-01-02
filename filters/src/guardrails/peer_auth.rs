// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Shared peer TLS trust bundle and Kubernetes service account token helpers
//! used by `NeMo` guardrail callouts.
//!
//! **Planned:** reuse by `maas-api` selection callouts.

use praxis_ai_apis::credential_source::{self, CredentialSource, DiagnosticContext, SecretHandle, WatchHandle};
use praxis_core::connectivity::PreparedTarget;
use praxis_filter::{DeferredCredential, FilterError, PendingCredentials, RequestExtensions, StagedUpstream};
use praxis_tls::{CaConfig, CachedClusterTls, ClusterTls};
use serde::Deserialize;

/// PEM trust bundle for an HTTPS callout peer.
///
/// The bundle replaces the process roots for this peer's upstream only.
/// Hostname verification stays enabled.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PeerTlsConfig {
    /// Path to the PEM file of CAs that signed the peer server certificate.
    pub ca_file: String,
}

/// Pod service account token and the peer `host:port` allowed to receive it.
pub(in crate::guardrails) struct PeerServiceAccount {
    /// Pre-assembled `Bearer` header value. An empty snapshot refuses the call.
    pub(in crate::guardrails) header: SecretHandle,
    /// Keeps the token file watcher alive while this callout owner exists.
    pub(in crate::guardrails) _watch: Option<WatchHandle>,
    /// Exact `host:port` the executor resolves for `endpoint`.
    pub(in crate::guardrails) authority: String,
}

/// Loaded TLS CA material and rotating bearer token.
pub(in crate::guardrails) struct LoadedPeerMaterial {
    /// Optional peer-specific trust store.
    pub ca: Option<CachedClusterTls>,
    /// Optional rotating service account token.
    pub service_account: Option<PeerServiceAccount>,
}

/// Load the peer CA bundle and service account token named in config.
///
/// # Errors
///
/// Returns [`FilterError`] when the CA file or token file cannot be read,
/// when a CA is set on a plaintext endpoint, or when a token file is set on
/// an `http` endpoint whose host is not loopback.
pub(in crate::guardrails) fn load_peer_material(
    owner: &'static str,
    endpoint: &str,
    tls: Option<&PeerTlsConfig>,
    token_file: Option<&str>,
) -> Result<LoadedPeerMaterial, FilterError> {
    let ca = match tls {
        Some(tls) => {
            require_https_for_ca(owner, endpoint)?;
            let cached = load_provider_ca(owner, &tls.ca_file)?;
            Some(cached)
        },
        None => None,
    };
    let service_account = match token_file {
        Some(path) => {
            let account = open_service_account(owner, path, endpoint)?;
            Some(account)
        },
        None => None,
    };
    Ok(LoadedPeerMaterial { ca, service_account })
}

/// Read and watch `token_file`, publishing it as a `Bearer` header value.
///
/// # Errors
///
/// Returns [`FilterError`] when the endpoint cannot carry a token, or when the
/// file is missing, empty, oversized, or does not form a valid header value.
pub(in crate::guardrails) fn open_service_account(
    owner: &'static str,
    token_file: &str,
    endpoint: &str,
) -> Result<PeerServiceAccount, FilterError> {
    require_token_transport(owner, endpoint)?;
    let authority = praxis_ai_apis::credential_authority(owner, endpoint)?;
    let ctx = DiagnosticContext { owner, reference: None };
    let source = CredentialSource::File(token_file.to_owned());
    let transform = credential_source::bearer_header(owner, "token_file");
    let (header, watch) = credential_source::build_one(ctx, &source, transform)?;
    Ok(PeerServiceAccount {
        header,
        _watch: watch,
        authority,
    })
}

/// Reject `tls.ca_file` on a plaintext endpoint.
///
/// # Errors
///
/// Returns [`FilterError`] when the endpoint is not `https`.
pub(in crate::guardrails) fn require_https_for_ca(owner: &'static str, endpoint: &str) -> Result<(), FilterError> {
    let url = url::Url::parse(endpoint).map_err(|error| -> FilterError { format!("{owner}: {error}").into() })?;
    if url.scheme() == "https" {
        return Ok(());
    }
    Err(format!("{owner}: 'tls.ca_file' requires an https endpoint").into())
}

/// Reject a service account token on plaintext except for a loopback host.
///
/// # Errors
///
/// Returns [`FilterError`] when `endpoint` is `http` and its host is not
/// loopback. `https` is always accepted.
pub(in crate::guardrails) fn require_token_transport(owner: &'static str, endpoint: &str) -> Result<(), FilterError> {
    let url = url::Url::parse(endpoint).map_err(|error| -> FilterError { format!("{owner}: {error}").into() })?;
    if url.scheme() == "https" || url.host().as_ref().is_some_and(host_is_loopback) {
        return Ok(());
    }
    Err(format!("{owner}: 'token_file' requires https unless the endpoint host is loopback").into())
}

/// Whether `host` is `localhost`, `127.0.0.0/8`, or `::1`.
fn host_is_loopback(host: &url::Host<&str>) -> bool {
    match host {
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => {
            address.is_loopback() || address.to_ipv4_mapped().is_some_and(|mapped| mapped.is_loopback())
        },
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
    }
}

/// Load `tls.ca_file` as this peer's only trust anchors.
///
/// Verification stays enabled. The caller sets SNI from the endpoint host.
///
/// # Errors
///
/// Returns [`FilterError`] when the path is empty, traverses a parent
/// directory, or the PEM cannot be read.
pub(in crate::guardrails) fn load_provider_ca(
    owner: &'static str,
    ca_file: &str,
) -> Result<CachedClusterTls, FilterError> {
    if ca_file.is_empty() {
        return Err(format!("{owner}: 'tls.ca_file' must not be empty").into());
    }
    let tls = ClusterTls {
        ca: Some(CaConfig {
            ca_path: ca_file.to_owned(),
            crl_paths: Vec::new(),
        }),
        client_cert: None,
        sni: None,
        verify: true,
    };
    tls.validate()
        .map_err(|error| -> FilterError { format!("{owner}: invalid tls.ca_file: {error}").into() })?;
    CachedClusterTls::try_from_config(&tls)
        .map_err(|error| -> FilterError { format!("{owner}: failed to load tls.ca_file: {error}").into() })
}

/// Stage a resolved peer upstream, attaching the configured CA when present.
///
/// The CA replaces the process roots for this upstream. The SNI and hostname
/// check stay those of the prepared target.
///
/// # Errors
///
/// Returns [`FilterError`] when the target has no TLS material to verify.
pub(in crate::guardrails) fn stage_peer_upstream(
    owner: &'static str,
    target: &PreparedTarget,
    ca: Option<&CachedClusterTls>,
) -> Result<StagedUpstream, FilterError> {
    let mut staged = StagedUpstream::from_prepared_target(target)?;
    let Some(ca) = ca else {
        return Ok(staged);
    };
    let sni = staged
        .0
        .tls
        .as_ref()
        .and_then(|existing| existing.sni().map(str::to_owned))
        .ok_or_else(|| -> FilterError { format!("{owner}: 'tls.ca_file' requires an https endpoint").into() })?;
    let mut tls = ca.clone();
    tls.set_sni(sni);
    staged.0.tls = Some(tls);
    Ok(staged)
}

/// Stage the service account token for injection after the outbound chain.
///
/// The executor writes `Authorization` only once the dial is pinned to
/// `authority`. The header is not on the request that chain sees, so a filter
/// there cannot remove or replace it. A configured token that cannot be read
/// refuses the call before anything is sent.
///
/// # Errors
///
/// Returns [`FilterError`] when a token file is configured and the latest
/// reload produced no usable token.
pub(in crate::guardrails) fn stage_service_account_token(
    owner: &'static str,
    account: Option<&PeerServiceAccount>,
    extensions: &mut RequestExtensions,
) -> Result<(), FilterError> {
    let Some(account) = account else {
        return Ok(());
    };
    let snapshot = account.header.current();
    let Some(value) = snapshot.payload.as_deref() else {
        tracing::debug!("{owner}: service account token unavailable");
        return Err(format!("{owner}: service account token unavailable").into());
    };
    let credential = DeferredCredential::new(&account.authority, http::header::AUTHORIZATION, value.as_str())?;
    let mut pending = PendingCredentials::new();
    pending.push(credential);
    extensions.insert(pending);
    Ok(())
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use praxis_ai_apis::credential_source::{self, SecretHandle};
    use praxis_filter::PendingCredentials;
    use zeroize::Zeroizing;

    use super::*;

    const TEST_OWNER: &str = "peer-auth-test";

    fn fixed_account(payload: Option<&str>) -> PeerServiceAccount {
        PeerServiceAccount {
            header: SecretHandle::new(credential_source::SecretSnapshot {
                payload: payload.map(|value| Zeroizing::new(value.to_owned())),
            }),
            _watch: None,
            authority: "127.0.0.1:3001".to_owned(),
        }
    }

    fn write_token(contents: &str) -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("token");
        std::fs::write(&path, contents).unwrap();
        (dir, path.to_str().unwrap().to_owned())
    }

    #[test]
    fn available_token_is_staged_as_a_deferred_credential() {
        let account = fixed_account(Some("Bearer sa-jwt"));
        let mut extensions = RequestExtensions::default();
        stage_service_account_token(TEST_OWNER, Some(&account), &mut extensions).unwrap();
        let pending = extensions.get::<PendingCredentials>().unwrap();
        assert!(!pending.is_empty(), "credential staged");
    }

    #[test]
    fn token_file_is_published_as_a_bearer_header_value() {
        let (_dir, path) = write_token("sa-jwt\n");
        let account = open_service_account(TEST_OWNER, &path, "http://127.0.0.1:3001/v1/checks").unwrap();
        assert_eq!(
            account.header.current().payload.as_deref().map(String::as_str),
            Some("Bearer sa-jwt")
        );
        assert_eq!(account.authority, "127.0.0.1:3001");
    }

    #[test]
    fn token_that_cannot_be_a_header_value_is_rejected_at_startup() {
        let (_dir, path) = write_token("sa\u{7f}jwt\n");
        let err = open_service_account(TEST_OWNER, &path, "http://127.0.0.1:3001/v1/checks")
            .err()
            .unwrap();
        assert!(err.to_string().contains("not a valid header value"), "{err}");
    }

    #[test]
    fn token_file_http_requires_a_loopback_host() {
        assert!(require_token_transport(TEST_OWNER, "https://nemo.default.svc:8443/v1/checks").is_ok());
        assert!(require_token_transport(TEST_OWNER, "http://127.0.0.1:3001/v1/checks").is_ok());
        assert!(require_token_transport(TEST_OWNER, "http://localhost:3001/v1/checks").is_ok());
        assert!(require_token_transport(TEST_OWNER, "http://[::1]:3001/v1/checks").is_ok());
        assert!(require_token_transport(TEST_OWNER, "http://[::ffff:127.0.0.1]:3001/v1/checks").is_ok());
        let err = require_token_transport(TEST_OWNER, "http://nemo:8000/v1/checks").unwrap_err();
        assert!(err.to_string().contains("loopback"), "{err}");
    }

    #[test]
    fn omitted_token_adds_no_authorization() {
        let mut extensions = RequestExtensions::default();
        stage_service_account_token(TEST_OWNER, None, &mut extensions).unwrap();
        assert!(extensions.get::<PendingCredentials>().is_none());
    }

    #[test]
    fn unavailable_token_refuses_the_call() {
        let account = fixed_account(None);
        let mut extensions = RequestExtensions::default();
        let err = stage_service_account_token(TEST_OWNER, Some(&account), &mut extensions).unwrap_err();
        assert!(err.to_string().contains("unavailable"), "{err}");
        assert!(extensions.get::<PendingCredentials>().is_none());
    }

    #[test]
    fn ca_file_requires_https() {
        let error = require_https_for_ca(TEST_OWNER, "http://nemo.example/v1/checks").unwrap_err();
        assert!(format!("{error}").contains("https"));
        require_https_for_ca(TEST_OWNER, "https://nemo.example/v1/checks").unwrap();
    }

    #[test]
    fn ca_file_loads_pem_and_keeps_verification() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("ca.crt");
        let key = rcgen::KeyPair::generate().unwrap();
        let mut params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        params.distinguished_name.push(rcgen::DnType::CommonName, "test-ca");
        let certificate = params.self_signed(&key).unwrap();
        std::fs::write(&path, certificate.pem()).unwrap();
        let cached = load_provider_ca(TEST_OWNER, path.to_str().unwrap()).unwrap();
        assert!(cached.verify(), "hostname verification stays enabled");
        assert!(cached.ca().is_some(), "the provider bundle is this peer's trust store");
        assert!(cached.sni().is_none(), "SNI is applied from the endpoint at call time");
    }

    #[test]
    fn ca_file_rejects_missing_file() {
        let error = load_provider_ca(TEST_OWNER, "/tmp/does-not-exist-nemo-ca.pem").unwrap_err();
        assert!(format!("{error}").contains("tls.ca_file"));
    }

    #[test]
    fn ca_file_rejects_parent_directory() {
        let error = load_provider_ca(TEST_OWNER, "/tmp/../etc/passwd").unwrap_err();
        assert!(format!("{error}").contains("tls.ca_file"));
    }

    #[test]
    fn ca_file_rejects_empty_path() {
        let error = load_provider_ca(TEST_OWNER, "").unwrap_err();
        assert!(format!("{error}").contains("must not be empty"));
    }
}
