// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Deserialized YAML configuration types for the external metering filter.

use praxis_ai_apis::credential_source::CredentialSource;
use praxis_core::config::ChainRef;
use praxis_filter::FilterError;
use serde::Deserialize;

use crate::identity::{DEFAULT_IDENTITY_HEADER_PREFIX, DEFAULT_IDENTITY_METADATA_NAMESPACE};

/// Default HTTP timeout for metering service calls (5 seconds).
const DEFAULT_TIMEOUT_SECONDS: u64 = 5;

/// Default entitlement feature key for balance checks.
const DEFAULT_FEATURE_KEY: &str = "inference-tokens";

/// Default `CloudEvents` `source` field.
const DEFAULT_SOURCE: &str = "ai-gateway";

/// Deserialized YAML config for the `external_metering` filter.
///
/// ```yaml
/// filter: external_metering
/// cluster: metering
/// path: /
/// timeout_seconds: 5
/// feature_key: "inference-tokens"
/// source: "ai-gateway"
/// provider: "openai"
/// fail_open: true
/// identity_header_prefix: "x-tenant-"
/// identity_metadata_namespace: "identity"
/// default_username: "anonymous"
/// default_model: "unknown"
/// model_policy_check: true
/// ```
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ExternalMeteringConfig {
    /// Metering service declared in top-level `clusters`.
    pub cluster: String,

    /// Base path prepended to the entitlement and events API paths. Defaults to `/`. Must start with `/` and contain
    /// no query or fragment.
    #[serde(default = "root_path")]
    pub path: String,

    /// Named or inline filter chain run around both metering calls. Defaults to an empty chain.
    #[serde(default = "default_outbound_chain")]
    pub outbound_chain: ChainRef,

    /// HTTP timeout in seconds for all metering calls.
    #[serde(default = "default_timeout_seconds")]
    pub timeout_seconds: u64,

    /// Entitlement feature key used in balance check URL path.
    #[serde(default = "default_feature_key")]
    pub feature_key: String,

    /// `CloudEvents` `source` field value.
    #[serde(default = "default_source")]
    pub source: String,

    /// Static provider name attributed to emitted `CloudEvents`.
    #[serde(default)]
    pub provider: Option<String>,

    /// When `true` (default), requests proceed when the budget verdict is
    /// unavailable — the metering service is unreachable, times out, or
    /// returns an unusable payload. When `false`, such requests are
    /// rejected with 503. This is the *billing* gate's availability
    /// policy: with `model_policy_check` enabled, an unavailable model
    /// verdict still rejects with 503 regardless of this setting.
    #[serde(default = "default_true")]
    pub fail_open: bool,

    /// When `true`, the entitlement preflight also enforces the metering
    /// service's model-policy verdict (`modelAllowed` in the response): an
    /// explicit denial rejects with 403 before any provider request,
    /// regardless of `fail_open`. Disabled by default for compatibility
    /// with services that return only `hasAccess`.
    ///
    /// When enabled, every metered request needs a trusted tenant identity
    /// and a resolvable public model; the request body is pre-read (bounded
    /// by the standard JSON body limit, 10 MiB; larger bodies reject with
    /// 413) so the verdict is decided before provider dispatch. Every
    /// available model source — the identity header, the
    /// `model_to_provider` client model, and (when no client model was
    /// recorded, since a recorded rewrite leaves the body naming the
    /// provider target) the request body — must agree: conflicting
    /// non-empty sources, or a body `"model"` member that is ambiguous
    /// (duplicate key spellings, whether plain or escaped) or undecodable
    /// (an escaped or non-string value), reject with 403 rather than
    /// authorizing a model the provider does not receive. A single escaped
    /// key spelling such as `"\u006dodel"` still names `"model"` and is a
    /// normal model source. When identity comes from
    /// raw `{prefix}*` request headers, the ingress boundary must strip
    /// client-supplied copies and set the headers from authenticated
    /// data: this filter cannot distinguish client-set headers.
    #[serde(default)]
    pub model_policy_check: bool,

    /// Prefix for tenant identity headers to capture and strip.
    /// Expected headers: `{prefix}username`, `{prefix}group`,
    /// `{prefix}subscription`, `{prefix}model`, `{prefix}organization-id`,
    /// `{prefix}cost-center`.
    #[serde(default = "default_identity_header_prefix")]
    pub identity_header_prefix: String,

    /// Metadata namespace the `identity_header_guard` filter writes captured
    /// identity headers under. Must match that filter's
    /// `metadata_namespace` setting when both run in one pipeline.
    #[serde(default = "default_identity_metadata_namespace")]
    pub identity_metadata_namespace: String,

    /// Custom claim on a policy/auth filter's verified identity (tier 0) to
    /// meter as the tenant username. When unset, the verified subject id is
    /// used. Only consulted when an upstream filter (e.g. the `policy` engine)
    /// published an `AuthenticatedIdentity` for the request.
    #[serde(default)]
    pub identity_username_claim: Option<String>,

    /// Custom claim on a policy/auth filter's verified identity (tier 0) to
    /// meter as the tenant group. When unset, no group is taken from the
    /// verified identity.
    #[serde(default)]
    pub identity_group_claim: Option<String>,

    /// Fallback username when no identity header is present.
    /// If set, requests without `{prefix}username` are still metered
    /// under this name. If unset, metering is skipped entirely.
    #[serde(default)]
    pub default_username: Option<String>,

    /// Fallback model name when no identity model header is present.
    #[serde(default)]
    pub default_model: Option<String>,

    /// Optional internal bearer token for authenticating metering callouts
    /// (the balance check and the usage report). One of `value | env_var |
    /// file`, read through the shared [`CredentialSource`] core: bounded reads,
    /// restart-free file rotation (ideal for a Kubernetes projected Secret),
    /// and fail-closed publication. When omitted, callouts are sent
    /// unauthenticated (unchanged behavior).
    #[serde(default)]
    pub internal_auth_token: Option<CredentialSource>,
}

/// Validate config at construction time.
pub(super) fn validate_config(cfg: &ExternalMeteringConfig) -> Result<(), FilterError> {
    if cfg.cluster.trim().is_empty() {
        return Err("external_metering: cluster must not be empty".into());
    }
    if !cfg.path.starts_with('/')
        || cfg.path.contains(['?', '#'])
        || cfg.path.parse::<http::uri::PathAndQuery>().is_err()
    {
        return Err(format!(
            "external_metering: cluster '{}': path must be an absolute path without query or fragment",
            cfg.cluster
        )
        .into());
    }

    if cfg.timeout_seconds == 0 {
        return Err("external_metering: timeout_seconds must be greater than 0".into());
    }

    if cfg.identity_header_prefix.is_empty() {
        return Err("external_metering: identity_header_prefix must not be empty".into());
    }

    // A prefix with characters that cannot appear in an HTTP header name
    // (e.g. a space) would silently match nothing, leaving tenant identity
    // headers unstripped while the filter reports healthy.
    if http::header::HeaderName::from_bytes(cfg.identity_header_prefix.as_bytes()).is_err() {
        return Err(
            "external_metering: identity_header_prefix must contain only valid HTTP header name characters".into(),
        );
    }

    if cfg.identity_metadata_namespace.is_empty() {
        return Err("external_metering: identity_metadata_namespace must not be empty".into());
    }

    Ok(())
}

/// Serde default for `timeout_seconds`.
fn default_timeout_seconds() -> u64 {
    DEFAULT_TIMEOUT_SECONDS
}

/// Serde default for `feature_key`.
fn default_feature_key() -> String {
    DEFAULT_FEATURE_KEY.to_owned()
}

/// Serde default for `source`.
fn default_source() -> String {
    DEFAULT_SOURCE.to_owned()
}

/// Serde default for `fail_open`.
fn default_true() -> bool {
    true
}

/// Serde default for `identity_header_prefix`.
fn default_identity_header_prefix() -> String {
    DEFAULT_IDENTITY_HEADER_PREFIX.to_owned()
}

/// Serde default for `identity_metadata_namespace`.
fn default_identity_metadata_namespace() -> String {
    DEFAULT_IDENTITY_METADATA_NAMESPACE.to_owned()
}

/// Default base path for the metering API.
fn root_path() -> String {
    "/".to_owned()
}

/// Use a passthrough chain when no outbound filters are configured.
fn default_outbound_chain() -> ChainRef {
    ChainRef::Inline {
        name: "external_metering_outbound".to_owned(),
        filters: Vec::new(),
    }
}
