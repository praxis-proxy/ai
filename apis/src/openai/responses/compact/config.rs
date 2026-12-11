// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Configuration for the `openai_responses_compact` filter.

use praxis_core::config::ChainRef;
use praxis_filter::FilterError;
use serde::Deserialize;

use crate::callout_policy::{self, CalloutSettings, OnFailure};

/// Default callout timeout (30 seconds — summarization can be slow).
const DEFAULT_TIMEOUT_MS: u64 = 30_000;

/// Default HTTP status when the summarization callout fails in closed mode.
const DEFAULT_STATUS_ON_ERROR: u16 = 502;

// -----------------------------------------------------------------------------
// CompactFilterConfig (YAML deserialization)
// -----------------------------------------------------------------------------

/// Raw YAML config, deserialized then validated.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CompactFilterConfig {
    /// Allow summarization callouts from the `StreamBuffer` pre-read
    /// phase, before header-phase security filters execute.
    ///
    /// This must be explicitly enabled only when an outer trust
    /// boundary authenticates and authorizes requests before they
    /// reach this listener.
    #[serde(default)]
    pub allow_pre_security_callout: bool,

    /// Top-level cluster serving Chat Completions summarization requests.
    pub cluster: String,

    /// Absolute request path on the summarization cluster, without a query or fragment. Defaults to
    /// `/v1/chat/completions`.
    #[serde(default = "default_path")]
    pub path: String,

    /// Inline filter chain or named chain applied to the anonymous summarization request. Use credential injection
    /// here for operator authentication.
    #[serde(default = "default_outbound_chain")]
    pub outbound_chain: ChainRef,

    /// Default model for summarization when not overridden
    /// in the request's `context_management`.
    #[serde(default = "default_model")]
    pub default_model: String,

    /// Tiktoken encoding name for local token estimation of the
    /// conversation text.
    #[serde(default = "default_tiktoken_encoding")]
    pub tiktoken_encoding: String,

    /// Prefix prepended to the summary when translating compaction
    /// items to backend messages. Defaults to
    /// `"[Previous conversation summary]\n\n"`.
    #[serde(default)]
    pub summary_prefix: Option<String>,

    /// Callout timeout in milliseconds.
    #[serde(default)]
    pub timeout_ms: Option<u64>,

    /// Failure mode for the inference callout.
    #[serde(default)]
    pub on_failure: Option<OnFailure>,

    /// HTTP error status code (`400..=599`) to return when rejecting on error.
    #[serde(default)]
    pub status_on_error: Option<u16>,
}

/// Default Chat Completions endpoint on the cluster.
fn default_path() -> String {
    "/v1/chat/completions".to_owned()
}

/// Run the cluster callout even when no outbound filters are configured.
fn default_outbound_chain() -> ChainRef {
    ChainRef::Inline {
        name: "openai_responses_compact_outbound".to_owned(),
        filters: Vec::new(),
    }
}

/// Default summarization model when not overridden per-request.
fn default_model() -> String {
    "gpt-4o-mini".to_owned()
}

/// Default tiktoken encoding for local token estimation.
fn default_tiktoken_encoding() -> String {
    "cl100k_base".to_owned()
}

// -----------------------------------------------------------------------------
// ValidatedConfig (post-validation)
// -----------------------------------------------------------------------------

/// Validated configuration with defaults applied.
#[derive(Debug)]
pub(super) struct ValidatedConfig {
    /// Validated origin-form path on the cluster.
    pub path: http::Uri,

    /// Default model for summarization.
    pub default_model: String,

    /// Tiktoken encoding name.
    pub tiktoken_encoding: String,

    /// Prefix prepended to the summary in backend messages.
    pub summary_prefix: String,

    /// Shared callout settings (timeout, failure mode, status).
    pub callout: CalloutSettings,
}

/// Supported tiktoken encoding names.
const SUPPORTED_ENCODINGS: &[&str] = &["cl100k_base", "o200k_base"];

/// Validate raw config and apply defaults.
///
/// # Errors
///
/// Returns [`FilterError`] if `allow_pre_security_callout` is not
/// `true`, the cluster or path is invalid, `tiktoken_encoding` is not a
/// supported encoding name, `timeout_ms` is zero, or
/// `status_on_error` is out of range.
#[expect(clippy::too_many_lines, reason = "assemble all validated compact settings together")]
pub(super) fn build_config(raw: &CompactFilterConfig) -> Result<ValidatedConfig, FilterError> {
    validate_pre_security_callout(raw)?;
    if raw.cluster.trim().is_empty() {
        return Err("openai_responses_compact: cluster must name a top-level cluster".into());
    }
    let path = validate_path(&raw.path, &raw.cluster)?;

    if !SUPPORTED_ENCODINGS.contains(&raw.tiktoken_encoding.as_str()) {
        return Err(FilterError::from(format!(
            "openai_responses_compact: unsupported tiktoken_encoding {:?}; supported: {}",
            raw.tiktoken_encoding,
            SUPPORTED_ENCODINGS.join(", ")
        )));
    }

    let timeout_ms =
        callout_policy::validate_timeout_ms("openai_responses_compact", raw.timeout_ms, DEFAULT_TIMEOUT_MS)?;

    let status_on_error = callout_policy::validate_status_on_error(
        "openai_responses_compact",
        raw.status_on_error,
        DEFAULT_STATUS_ON_ERROR,
    )?;

    Ok(ValidatedConfig {
        path,
        default_model: raw.default_model.clone(),
        tiktoken_encoding: raw.tiktoken_encoding.clone(),
        summary_prefix: raw
            .summary_prefix
            .clone()
            .unwrap_or_else(|| crate::openai::responses::compact::DEFAULT_SUMMARY_PREFIX.to_owned()),
        callout: CalloutSettings {
            timeout_ms,
            on_failure: raw.on_failure.unwrap_or(OnFailure::Closed),
            status_on_error,
        },
    })
}

/// Parse an origin-form request path for the configured cluster.
fn validate_path(path: &str, cluster: &str) -> Result<http::Uri, FilterError> {
    let invalid_path = || {
        FilterError::from(format!(
            "openai_responses_compact: cluster '{cluster}': path must start with / and contain no query or fragment"
        ))
    };
    if !path.starts_with('/') || path.contains(['?', '#']) {
        return Err(invalid_path());
    }
    path.parse().map_err(|_invalid_uri| invalid_path())
}

/// Require explicit acknowledgement of the pre-read security boundary.
fn validate_pre_security_callout(cfg: &CompactFilterConfig) -> Result<(), FilterError> {
    if !cfg.allow_pre_security_callout {
        return Err(
            "openai_responses_compact: 'allow_pre_security_callout' must be true because StreamBuffer body callouts run before header-phase security filters; place authentication and authorization in an outer trust boundary"
                .into(),
        );
    }
    Ok(())
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests")]
mod yaml_tests {
    use super::*;

    #[test]
    fn on_failure_open_deserializes_from_yaml() {
        let cfg: CompactFilterConfig =
            serde_yaml::from_str("cluster: inference\non_failure: open").expect("should deserialize");
        assert_eq!(cfg.on_failure, Some(OnFailure::Open));
    }

    #[test]
    fn on_failure_closed_deserializes_from_yaml() {
        let cfg: CompactFilterConfig =
            serde_yaml::from_str("cluster: inference\non_failure: closed").expect("should deserialize");
        assert_eq!(cfg.on_failure, Some(OnFailure::Closed));
    }

    #[test]
    fn on_failure_absent_defaults_to_none() {
        let cfg: CompactFilterConfig = serde_yaml::from_str("cluster: inference").expect("should deserialize");
        assert_eq!(cfg.on_failure, None);
    }

    #[test]
    fn pre_security_callout_defaults_to_false() {
        let cfg: CompactFilterConfig = serde_yaml::from_str("cluster: inference").expect("should deserialize");
        assert!(
            !cfg.allow_pre_security_callout,
            "pre-security callouts must be disabled until explicitly acknowledged"
        );
    }
}
