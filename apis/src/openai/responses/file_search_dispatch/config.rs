// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Filter configuration for `file_search_dispatch`.

use std::time::Duration;

use praxis_core::config::ChainRef;
use praxis_filter::{FilterError, has_dot_dot_traversal};
use serde::Deserialize;

use super::client::MAX_CONCURRENT_SEARCHES;
use crate::{
    callout_policy::OnFailure, json_body::MAX_JSON_BODY_BYTES, openai::api_client, subrequest::SubRequestClient,
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Default maximum response body size: 10 MiB.
const DEFAULT_MAX_RESPONSE_BYTES: usize = 10_485_760; // 10 MiB

/// Maximum response body size for one callout: 64 MiB.
const MAX_RESPONSE_BYTES: usize = MAX_JSON_BODY_BYTES;

/// Maximum successful wire bytes retained across one execution: 64 MiB.
const MAX_TOTAL_RESPONSE_BYTES: usize = MAX_JSON_BODY_BYTES;

/// Default maximum combined router and file-search continuation state: 50 MiB.
const DEFAULT_MAX_STATE_BYTES: usize = 52_428_800;

/// Maximum combined continuation state: 256 MiB.
const MAX_STATE_BYTES: usize = 268_435_456;

/// Maximum callout timeout: 60 seconds.
const MAX_TIMEOUT_MS: u64 = 60_000;

/// Default callout timeout in milliseconds (5 seconds).
const DEFAULT_TIMEOUT_MS: u64 = 5_000;

// -----------------------------------------------------------------------------
// Public types
// -----------------------------------------------------------------------------

/// Filter configuration from YAML.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FileSearchFilterConfig {
    /// Inline outbound filters or a named top-level `filter_chains` reference.
    /// Defaults to an empty chain. The bound cluster supplies the destination,
    /// TLS, and address policy for every callout. A filter that changes the
    /// selected cluster causes the callout to fail.
    #[serde(default = "default_outbound_chain")]
    pub outbound_chain: ChainRef,

    /// Optional callout-credential slot. When configured, every vector-store
    /// request uses that caller-scoped value as its `Authorization` header.
    /// The executor injects it after the outbound chain for the configured
    /// cluster only, including retries to other endpoints in that cluster.
    /// Include only endpoints authorized to receive the same caller credential.
    #[serde(default)]
    pub user_credential: Option<String>,

    /// Behaviour when a vector-store callout fails.
    pub on_failure: Option<OnFailure>,

    /// Headers to forward from the original request to the
    /// vector store API for authentication and tenant isolation.
    /// No downstream headers are forwarded by default.
    #[serde(default)]
    pub forward_headers: Vec<String>,

    /// Maximum response body size in bytes per callout.
    pub max_response_bytes: Option<usize>,

    /// Maximum cumulative successful response bytes per filter execution.
    pub max_total_response_bytes: Option<usize>,

    /// Maximum combined iterative-router and file-search continuation
    /// bytes. The filter's value may differ from the enclosing
    /// `iterative_request_router`; the smaller limit wins at runtime.
    pub max_state_bytes: Option<usize>,

    /// Whole-call timeout in milliseconds. Inside an iterative request router,
    /// the effective timeout is capped by the router's remaining deadline.
    pub timeout_ms: Option<u64>,

    /// Vector-store destination declared in top-level `clusters:`. Configure
    /// the cluster's `tls:` block for HTTPS. Port 443 alone uses plaintext.
    /// Cluster callouts block cloud metadata addresses even when private
    /// upstreams are allowed.
    pub cluster: String,

    /// Base path for the vector-store API. Defaults to `/`.
    /// Starts with a single slash and excludes query strings, fragments,
    /// backslashes, repeated slashes, and dot segments.
    #[serde(default = "default_path")]
    pub path: String,
}

/// Default vector-store API base path.
fn default_path() -> String {
    "/".to_owned()
}

/// Default `outbound_chain` when the field is omitted: an empty inline chain.
///
/// `outbound_chain` is optional. Callouts still run through the shared
/// sub-request executor (that dispatch is unconditional); an empty chain simply
/// applies no extra filters (pure passthrough). Operators supply a chain only to
/// attach cross-cutting concerns such as credential injection, tracing, or
/// request tagging. The name is a label only — inline chains are not looked up,
/// so it never needs to be globally unique.
fn default_outbound_chain() -> ChainRef {
    ChainRef::Inline {
        name: "openai_file_search_dispatch_outbound".to_owned(),
        filters: Vec::new(),
    }
}

/// Validated configuration.
pub(crate) struct ValidatedConfig {
    /// Vector-store API base path with trailing slashes removed.
    pub base_path: String,

    /// Optional caller-scoped credential slot required by this callout.
    pub user_credential: Option<String>,

    /// Shared sub-request transport driving the outbound chain.
    pub subrequest_client: SubRequestClient,

    /// Header names forwarded from the original request to the vector store.
    pub forward_header_names: Vec<http::HeaderName>,

    /// Search failure handling policy.
    pub on_failure: OnFailure,

    /// Maximum response body size per callout.
    pub max_response_bytes: usize,

    /// Maximum cumulative successful response bytes.
    pub max_total_response_bytes: usize,

    /// Maximum combined iterative-router and file-search continuation bytes.
    pub max_state_bytes: usize,

    /// Whole-call timeout.
    pub timeout: Duration,
}

/// Build validated config from filter config with a shared sub-request
/// client.
#[expect(clippy::too_many_lines, reason = "linear validation and config construction")]
pub(crate) fn build_config_with_client(
    cfg: &FileSearchFilterConfig,
    client: SubRequestClient,
) -> Result<ValidatedConfig, FilterError> {
    validate_base_path(&cfg.path, &cfg.cluster)?;
    if cfg.user_credential.as_ref().is_some_and(String::is_empty) {
        return Err("openai_file_search_dispatch: user_credential must not be empty".into());
    }
    let on_failure = cfg.on_failure.unwrap_or(OnFailure::Closed);
    let (max_response_bytes, max_total_response_bytes) =
        response_limits(cfg.max_response_bytes, cfg.max_total_response_bytes)?;
    let max_state_bytes = validated_state_limit(cfg.max_state_bytes)?;
    let timeout_ms = validated_timeout(cfg.timeout_ms)?;
    let mut forward_headers = cfg.forward_headers.clone();
    api_client::validate_forward_headers("openai_file_search_dispatch", &mut forward_headers)?;
    if cfg.user_credential.is_some()
        && forward_headers
            .iter()
            .any(|name| name == http::header::AUTHORIZATION.as_str())
    {
        return Err(
            "openai_file_search_dispatch: forward_headers must not include authorization when user_credential is configured"
                .into(),
        );
    }
    let forward_header_names = forward_headers
        .iter()
        .filter_map(|name| http::HeaderName::from_bytes(name.as_bytes()).ok())
        .collect();

    Ok(ValidatedConfig {
        base_path: cfg.path.trim_end_matches('/').to_owned(),
        user_credential: cfg.user_credential.clone(),
        subrequest_client: client,
        forward_header_names,
        on_failure,
        max_response_bytes,
        max_total_response_bytes,
        max_state_bytes,
        timeout: Duration::from_millis(timeout_ms),
    })
}

// -----------------------------------------------------------------------------
// Private helpers
// -----------------------------------------------------------------------------

/// Validate the configured prefix before appending the vector-store search route.
fn validate_base_path(path: &str, cluster: &str) -> Result<(), FilterError> {
    if !path.starts_with('/')
        || path.contains("//")
        || path.contains(['?', '#', '\\'])
        || path.parse::<http::Uri>().is_err()
        || path
            .split('/')
            .any(|segment| segment == "." || segment.eq_ignore_ascii_case("%2e"))
        || has_dot_dot_traversal(path)
    {
        return Err(format!(
            "openai_file_search_dispatch: cluster '{cluster}': path must start with a single / and contain no query, fragment, backslash, repeated slash, or dot segment"
        )
        .into());
    }
    Ok(())
}

/// Resolve and validate the combined continuation-state limit.
fn validated_state_limit(configured: Option<usize>) -> Result<usize, FilterError> {
    let limit = configured.unwrap_or(DEFAULT_MAX_STATE_BYTES);
    if limit == 0 {
        return Err("openai_file_search_dispatch: max_state_bytes must be greater than 0".into());
    }
    if limit > MAX_STATE_BYTES {
        return Err(format!("openai_file_search_dispatch: max_state_bytes must not exceed {MAX_STATE_BYTES}").into());
    }
    Ok(limit)
}

/// Resolve and validate the per-call and total response limits.
#[expect(clippy::too_many_lines, reason = "paired limits require ordered validation")]
fn response_limits(per_call: Option<usize>, total: Option<usize>) -> Result<(usize, usize), FilterError> {
    let per_call = per_call.unwrap_or(DEFAULT_MAX_RESPONSE_BYTES);
    if per_call == 0 {
        return Err("openai_file_search_dispatch: max_response_bytes must be greater than 0".into());
    }
    if per_call > MAX_RESPONSE_BYTES {
        return Err(
            format!("openai_file_search_dispatch: max_response_bytes must not exceed {MAX_RESPONSE_BYTES}").into(),
        );
    }

    let total = match total {
        Some(limit) => limit,
        None => per_call
            .checked_mul(MAX_CONCURRENT_SEARCHES)
            .ok_or_else(|| -> FilterError {
                "openai_file_search_dispatch: default max_total_response_bytes overflows usize".into()
            })?
            .min(MAX_TOTAL_RESPONSE_BYTES),
    };
    if total == 0 {
        return Err("openai_file_search_dispatch: max_total_response_bytes must be greater than 0".into());
    }
    if total < per_call {
        return Err("openai_file_search_dispatch: max_total_response_bytes must be at least max_response_bytes".into());
    }
    if total > MAX_TOTAL_RESPONSE_BYTES {
        return Err(format!(
            "openai_file_search_dispatch: max_total_response_bytes must not exceed {MAX_TOTAL_RESPONSE_BYTES}"
        )
        .into());
    }
    Ok((per_call, total))
}

/// Resolve and validate the callout timeout.
fn validated_timeout(configured: Option<u64>) -> Result<u64, FilterError> {
    let timeout_ms = configured.unwrap_or(DEFAULT_TIMEOUT_MS);
    if timeout_ms == 0 {
        return Err("openai_file_search_dispatch: timeout_ms must be greater than 0".into());
    }
    if timeout_ms > MAX_TIMEOUT_MS {
        return Err(format!("openai_file_search_dispatch: timeout_ms must not exceed {MAX_TIMEOUT_MS}").into());
    }
    Ok(timeout_ms)
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    #[test]
    fn config_security_enforces_resource_ceilings() {
        assert!(response_limits(Some(MAX_RESPONSE_BYTES.saturating_add(1)), None).is_err());
        assert!(response_limits(None, Some(MAX_TOTAL_RESPONSE_BYTES.saturating_add(1))).is_err());
        assert!(validated_timeout(Some(MAX_TIMEOUT_MS.saturating_add(1))).is_err());
    }

    #[test]
    fn config_defaults_omitted_outbound_chain_to_empty_inline() {
        // `outbound_chain` is optional: omitting it yields an empty inline chain
        // (pure passthrough) rather than a config error.
        let cfg: FileSearchFilterConfig = serde_yaml::from_str("cluster: vector-stores\n").unwrap();
        assert!(
            matches!(&cfg.outbound_chain, ChainRef::Inline { filters, .. } if filters.is_empty()),
            "omitted outbound_chain should default to an empty inline chain"
        );
    }

    #[test]
    fn config_accepts_user_credential() {
        let cfg: FileSearchFilterConfig =
            serde_yaml::from_str("cluster: vector-stores\nuser_credential: ogx_files\n").unwrap();
        let validated = build_config_with_client(&cfg, crate::subrequest::isolated_client(1)).unwrap();
        assert_eq!(validated.user_credential.as_deref(), Some("ogx_files"));
    }

    #[test]
    fn config_rejects_ambient_authorization_with_user_credential() {
        let cfg: FileSearchFilterConfig = serde_yaml::from_str(
            "cluster: vector-stores\nuser_credential: ogx_files\nforward_headers: [authorization]\n",
        )
        .unwrap();
        assert!(build_config_with_client(&cfg, crate::subrequest::isolated_client(1)).is_err());
    }
}
