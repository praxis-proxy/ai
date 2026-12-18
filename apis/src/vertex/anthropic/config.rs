// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Configuration for the Vertex AI dialect filter.

use praxis_filter::FilterError;
use serde::Deserialize;

/// Default maximum request/response body size (32 MiB): long Claude
/// contexts are large, and the request body is buffered to read `model`
/// and `stream` before they move into the URL.
pub(crate) const DEFAULT_MAX_BODY_BYTES: usize = 33_554_432; // 32 MiB

/// YAML-facing filter name, shared with the filter module.
pub(super) const FILTER_NAME: &str = "anthropic_messages_to_vertexai_anthropic";

/// YAML configuration for the [`AnthropicMessagesToVertexaiAnthropicFilter`].
///
/// [`AnthropicMessagesToVertexaiAnthropicFilter`]: super::AnthropicMessagesToVertexaiAnthropicFilter
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct VertexAnthropicConfig {
    /// GCP project the upstream URL is built against.
    pub project: String,

    /// Vertex location; `global` routes through the multi-region
    /// endpoint and is the recommended default.
    #[serde(default = "default_location")]
    pub location: String,

    /// Deprecated, ignored. The `anthropic-beta` header is forwarded
    /// verbatim. Kept so existing configs load; a non-empty value logs a
    /// deprecation warning at config load. Will be rejected in a future
    /// release.
    #[serde(default)]
    pub beta_allowlist: Vec<String>,

    /// Maximum buffered request or JSON response size, and maximum
    /// in-flight SSE frame size, in bytes.
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
}

/// Serde default for [`VertexAnthropicConfig::location`].
fn default_location() -> String {
    "global".to_owned()
}

/// Serde default for [`VertexAnthropicConfig::max_body_bytes`].
fn default_max_body_bytes() -> usize {
    DEFAULT_MAX_BODY_BYTES
}

/// Whether a character may appear in a URL path component built from
/// user-supplied or operator-supplied model identity. Deliberately an
/// allowlist so a crafted `model` value can never inject path
/// structure (`/`, `..`), query bytes (`?`, `#`), or the `:rawPredict`
/// verb separator (`:`).
pub(crate) fn is_safe_model_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | '@')
}

/// Validate identity components (`project`, `location`) used
/// verbatim in the upstream URL path.
fn validate_path_component(filter: &str, field: &str, value: &str) -> Result<(), FilterError> {
    if value.is_empty() || !value.chars().all(is_safe_model_char) {
        return Err(FilterError::from(format!(
            "{filter}: {field} '{value}' is invalid: only ASCII letters, digits, and '.', '-', '_', '@' are allowed"
        )));
    }
    Ok(())
}

/// Validate the parsed configuration: every field that lands verbatim
/// in the upstream URL is checked at config time, so a misconfiguration
/// fails at pipeline build rather than per request.
///
/// A set-but-deprecated `beta_allowlist` logs a warning instead of
/// failing: `deny_unknown_fields` would otherwise take down pipelines
/// that still carry the key, and the header is forwarded verbatim
/// regardless, so the value needs no validation on its way out.
pub(crate) fn build_config(cfg: VertexAnthropicConfig) -> Result<VertexAnthropicConfig, FilterError> {
    praxis_filter::builtins::http::payload_processing::config_validation::validate_max_body_bytes(
        FILTER_NAME,
        cfg.max_body_bytes,
    )?;
    validate_path_component(FILTER_NAME, "project", &cfg.project)?;
    validate_path_component(FILTER_NAME, "location", &cfg.location)?;
    if !cfg.beta_allowlist.is_empty() {
        tracing::warn!(
            filter = FILTER_NAME,
            "beta_allowlist is deprecated and ignored: anthropic-beta is forwarded verbatim. \
             Remove the key; a future release will reject it"
        );
    }
    Ok(cfg)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    fn config(yaml: &str) -> Result<VertexAnthropicConfig, FilterError> {
        let parsed: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        let cfg: VertexAnthropicConfig = praxis_filter::parse_filter_config(FILTER_NAME, &parsed)?;
        build_config(cfg)
    }

    #[test]
    fn defaults_applied() {
        let cfg = config("project: my-project").unwrap();
        assert_eq!(cfg.location, "global");
        assert_eq!(cfg.max_body_bytes, DEFAULT_MAX_BODY_BYTES);
    }

    #[test]
    fn rejects_path_injection_in_url_components() {
        for yaml in [
            "project: my-project/../evil",
            "project: \"my project\"",
            "project: my-project\nlocation: global?x=1",
            "project: my-project\nlocation: europe:west1",
        ] {
            assert!(config(yaml).is_err(), "must reject: {yaml}");
        }
    }

    #[test]
    fn accepts_valid_components() {
        let cfg = config("project: gcp-jboyer-san-gemini\nlocation: us-east5").unwrap();
        assert_eq!(cfg.location, "us-east5");
    }

    #[test]
    fn beta_allowlist_parses_but_is_ignored() {
        // The deprecated key must keep loading during the deprecation
        // window so existing pipelines start; the filter forwards the
        // header verbatim either way.
        let cfg = config("project: p\nbeta_allowlist: [context-1m-2025-08-07]").unwrap();
        assert_eq!(cfg.beta_allowlist, ["context-1m-2025-08-07".to_owned()]);
    }

    #[test]
    fn beta_allowlist_set_logs_deprecation_warning() {
        let logs = crate::test_utils::capture_log_output(|| {
            config("project: p\nbeta_allowlist: [context-1m-2025-08-07]").unwrap();
        });
        assert!(
            logs.contains("beta_allowlist is deprecated"),
            "expected a deprecation warning for a non-empty beta_allowlist, got: {logs}"
        );
    }

    #[test]
    fn beta_allowlist_unset_logs_no_deprecation_warning() {
        let logs = crate::test_utils::capture_log_output(|| {
            config("project: p").unwrap();
        });
        assert!(
            !logs.contains("beta_allowlist"),
            "no deprecation warning expected for an unset beta_allowlist, got: {logs}"
        );
    }

    #[test]
    fn rejects_removed_model_mapping_fields() {
        assert!(config("project: p\nmodel_prefix: vertex/").is_err());
        assert!(config("project: p\nmodel_pins: {}").is_err());
    }
}
