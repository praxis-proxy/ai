// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Shared peer TLS trust bundle and Kubernetes service account token helpers
//! used by guardrail callouts (`NeMo` providers and `maas-api` selection).

use std::path::PathBuf;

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

/// Loaded TLS CA material, rotating bearer token, and referenced file paths.
pub(in crate::guardrails) struct LoadedPeerMaterial {
    /// Optional peer-specific trust store.
    pub ca: Option<CachedClusterTls>,
    /// Optional rotating service account token.
    pub service_account: Option<PeerServiceAccount>,
    /// Filesystem paths referenced by `tls.ca_file` and `token_file`.
    pub referenced_files: Vec<PathBuf>,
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
    let mut referenced_files = Vec::new();
    let ca = match tls {
        Some(tls) => {
            require_https_for_ca(owner, endpoint)?;
            let cached = load_provider_ca(owner, &tls.ca_file)?;
            referenced_files.push(PathBuf::from(&tls.ca_file));
            Some(cached)
        },
        None => None,
    };
    let service_account = match token_file {
        Some(path) => {
            let account = open_service_account(owner, path, endpoint)?;
            referenced_files.push(PathBuf::from(path));
            Some(account)
        },
        None => None,
    };
    Ok(LoadedPeerMaterial {
        ca,
        service_account,
        referenced_files,
    })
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
