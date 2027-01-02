// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Configuration types for the Anthropic Messages request processor.

use praxis_filter::{
    FilterError,
    builtins::http::payload_processing::{OnInvalidBehavior, config_validation::validate_max_body_bytes},
};
use serde::Deserialize;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Default maximum request body size for `StreamBuffer` mode (1 MiB).
///
/// Smaller than the OpenAI Responses default (10 MiB) because Anthropic
/// Messages API payloads are typically text-only and do not carry inline
/// file data URLs.  Operators needing larger payloads can override via
/// `max_body_bytes` in config.
const DEFAULT_MAX_BODY_BYTES: usize = 1_048_576; // 1 MiB

// -----------------------------------------------------------------------------
// Behavior Enums
// -----------------------------------------------------------------------------

// -----------------------------------------------------------------------------
// AnthropicMessagesRequestHeaders
// -----------------------------------------------------------------------------

/// Configurable header names for promoted routing facts.
///
/// Transport, credential, API-key, and reserved internal names
/// (`x-praxis-*`, `x-ext-protocol-*`, `x-ext-agent-*`, `x-mcp-*`, `x-a2a-*`) are rejected.
/// Each field may use its dedicated default or a custom header
/// outside those prefixes.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AnthropicMessagesRequestHeaders {
    /// Header name for the detected format.
    ///
    /// Must not be a hop-by-hop, framing, Host, credential, API-key, or
    /// reserved internal header (`x-praxis-*`, `x-ext-protocol-*`,
    /// `x-ext-agent-*`, `x-mcp-*`, `x-a2a-*`). Dedicated default
    /// `x-praxis-ai-format` remains allowed.
    #[serde(default = "default_format_header")]
    pub format: Option<String>,

    /// Header name for the extracted model value.
    ///
    /// Must not be a hop-by-hop, framing, Host, credential, API-key, or
    /// reserved internal header (`x-praxis-*`, `x-ext-protocol-*`,
    /// `x-ext-agent-*`, `x-mcp-*`, `x-a2a-*`). Dedicated default
    /// `x-praxis-ai-model` remains allowed. Must not overwrite other
    /// classification facts such as `x-praxis-ai-format`.
    #[serde(default = "default_model_header")]
    pub model: Option<String>,

    /// Header name for the extracted stream flag.
    ///
    /// Must not be a hop-by-hop, framing, Host, credential, API-key, or
    /// reserved internal header (`x-praxis-*`, `x-ext-protocol-*`,
    /// `x-ext-agent-*`, `x-mcp-*`, `x-a2a-*`). Dedicated default
    /// `x-praxis-ai-stream` remains allowed.
    #[serde(default = "default_stream_header")]
    pub stream: Option<String>,
}

impl Default for AnthropicMessagesRequestHeaders {
    fn default() -> Self {
        Self {
            format: default_format_header(),
            model: default_model_header(),
            stream: default_stream_header(),
        }
    }
}

/// Default format header name.
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default functions require Option return type"
)]
fn default_format_header() -> Option<String> {
    Some("x-praxis-ai-format".to_owned())
}

/// Default model header name.
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default functions require Option return type"
)]
fn default_model_header() -> Option<String> {
    Some("x-praxis-ai-model".to_owned())
}

/// Default stream header name.
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default functions require Option return type"
)]
fn default_stream_header() -> Option<String> {
    Some("x-praxis-ai-stream".to_owned())
}

// -----------------------------------------------------------------------------
// AnthropicMessagesRequestConfig
// -----------------------------------------------------------------------------

/// YAML configuration for the [`AnthropicMessagesRequestFilter`].
///
/// [`AnthropicMessagesRequestFilter`]: super::AnthropicMessagesRequestFilter
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AnthropicMessagesRequestConfig {
    /// Behavior when the body cannot be classified.
    #[serde(default = "OnInvalidBehavior::default_continue")]
    pub on_invalid: OnInvalidBehavior,

    /// Maximum body size in bytes for `StreamBuffer` mode.
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,

    /// Header names for promoted classification facts.
    ///
    /// Must not be hop-by-hop, framing, Host, credential, API-key, or
    /// reserved internal names (`x-praxis-*`, `x-ext-protocol-*`,
    /// `x-ext-agent-*`, `x-mcp-*`, `x-a2a-*`). Dedicated defaults
    /// remain allowed.
    #[serde(default)]
    pub headers: AnthropicMessagesRequestHeaders,
}

/// Default max body bytes.
fn default_max_body_bytes() -> usize {
    DEFAULT_MAX_BODY_BYTES
}

// -----------------------------------------------------------------------------
// Config Validation
// -----------------------------------------------------------------------------

/// Validate the parsed configuration.
pub(crate) fn build_config(cfg: AnthropicMessagesRequestConfig) -> Result<AnthropicMessagesRequestConfig, FilterError> {
    validate_max_body_bytes("anthropic_messages_request", cfg.max_body_bytes)?;
    validate_anthropic_request_headers(&cfg.headers)?;
    Ok(cfg)
}

/// Validate dedicated names and reject collisions across header fields.
fn validate_anthropic_request_headers(headers: &AnthropicMessagesRequestHeaders) -> Result<(), FilterError> {
    for (field, name, dedicated) in [
        ("format", headers.format.as_deref(), "x-praxis-ai-format"),
        ("model", headers.model.as_deref(), "x-praxis-ai-model"),
        ("stream", headers.stream.as_deref(), "x-praxis-ai-stream"),
    ] {
        crate::promotion::validate_dedicated_promotion_header("anthropic_messages_request", field, name, &[dedicated])?;
    }
    crate::promotion::reject_duplicate_promotion_fields(
        "anthropic_messages_request",
        &[
            ("format", headers.format.as_deref()),
            ("model", headers.model.as_deref()),
            ("stream", headers.stream.as_deref()),
        ],
    )
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::needless_raw_strings,
    clippy::needless_raw_string_hashes,
    reason = "tests"
)]
mod tests {
    use super::*;

    // -- Serde defaults -------------------------------------------------------

    #[test]
    fn serde_defaults_anthropic_messages_request_config() {
        let cfg: AnthropicMessagesRequestConfig = serde_yaml::from_str("{}").unwrap();

        assert_eq!(cfg.max_body_bytes, 1_048_576, "default should be 1 MiB");
        assert_eq!(cfg.on_invalid, OnInvalidBehavior::Continue);
    }

    #[test]
    fn default_max_body_bytes_is_1_mib() {
        assert_eq!(DEFAULT_MAX_BODY_BYTES, 1_048_576);
    }

    #[test]
    fn anthropic_messages_request_headers_defaults() {
        let h = AnthropicMessagesRequestHeaders::default();
        assert_eq!(h.format.as_deref(), Some("x-praxis-ai-format"));
        assert_eq!(h.model.as_deref(), Some("x-praxis-ai-model"));
        assert_eq!(h.stream.as_deref(), Some("x-praxis-ai-stream"));
    }

    // -- deny_unknown_fields --------------------------------------------------

    #[test]
    fn deny_unknown_fields_anthropic_messages_request_config() {
        let res = serde_yaml::from_str::<AnthropicMessagesRequestConfig>(
            r#"
bogus: true
"#,
        );
        assert!(res.is_err());
    }

    #[test]
    fn deny_unknown_fields_anthropic_messages_request_headers() {
        let res = serde_yaml::from_str::<AnthropicMessagesRequestHeaders>(
            r#"
format: x-test
extra: true
"#,
        );
        assert!(res.is_err());
    }

    // -- build_config ---------------------------------------------------------

    #[test]
    fn build_config_minimal_ok() {
        let cfg: AnthropicMessagesRequestConfig = serde_yaml::from_str("{}").unwrap();
        assert!(build_config(cfg).is_ok());
    }

    #[test]
    fn build_config_zero_max_body_bytes_rejected() {
        let cfg = AnthropicMessagesRequestConfig {
            on_invalid: OnInvalidBehavior::default_continue(),
            max_body_bytes: 0,
            headers: AnthropicMessagesRequestHeaders::default(),
        };
        let err = build_config(cfg).unwrap_err();
        assert!(
            err.to_string().contains("must be greater than 0"),
            "expected 'must be greater than 0' error, got: {err}"
        );
    }

    #[test]
    fn build_config_invalid_header_name_rejected() {
        let cfg = AnthropicMessagesRequestConfig {
            on_invalid: OnInvalidBehavior::default_continue(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            headers: AnthropicMessagesRequestHeaders {
                format: Some("not a valid header!".into()),
                model: default_model_header(),
                stream: default_stream_header(),
            },
        };
        let err = build_config(cfg).unwrap_err();
        assert!(
            err.to_string().contains("not a valid HTTP header name"),
            "expected invalid header error, got: {err}"
        );
    }

    #[test]
    fn build_config_valid_custom_headers_ok() {
        let cfg = AnthropicMessagesRequestConfig {
            on_invalid: OnInvalidBehavior::default_continue(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            headers: AnthropicMessagesRequestHeaders {
                format: Some("x-custom-format".into()),
                model: Some("x-custom-model".into()),
                stream: Some("x-custom-stream".into()),
            },
        };
        assert!(build_config(cfg).is_ok());
    }

    #[test]
    fn build_config_authorization_header_rejected() {
        let cfg = AnthropicMessagesRequestConfig {
            on_invalid: OnInvalidBehavior::default_continue(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            headers: AnthropicMessagesRequestHeaders {
                format: default_format_header(),
                model: Some("authorization".into()),
                stream: default_stream_header(),
            },
        };
        let err = build_config(cfg).unwrap_err();
        assert!(
            err.to_string().contains("authorization"),
            "authorization promotion header should be rejected: {err}"
        );
    }

    #[test]
    fn build_config_api_key_header_rejected() {
        let cfg = AnthropicMessagesRequestConfig {
            on_invalid: OnInvalidBehavior::default_continue(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            headers: AnthropicMessagesRequestHeaders {
                format: default_format_header(),
                model: Some("x-api-key".into()),
                stream: default_stream_header(),
            },
        };
        let err = build_config(cfg).unwrap_err();
        assert!(
            err.to_string().contains("x-api-key"),
            "x-api-key promotion header should be rejected: {err}"
        );
    }

    #[test]
    fn build_config_unrelated_internal_header_rejected() {
        let cfg = AnthropicMessagesRequestConfig {
            on_invalid: OnInvalidBehavior::default_continue(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            headers: AnthropicMessagesRequestHeaders {
                format: Some("x-praxis-route".into()),
                model: default_model_header(),
                stream: default_stream_header(),
            },
        };
        let err = build_config(cfg).unwrap_err();
        assert!(
            err.to_string().contains("x-praxis-route"),
            "unrelated x-praxis-* promotion header should be rejected: {err}"
        );
    }

    #[test]
    fn build_config_model_header_rejects_format_routing_fact() {
        let cfg = AnthropicMessagesRequestConfig {
            on_invalid: OnInvalidBehavior::default_continue(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            headers: AnthropicMessagesRequestHeaders {
                format: default_format_header(),
                model: Some("x-praxis-ai-format".into()),
                stream: default_stream_header(),
            },
        };
        let err = build_config(cfg).unwrap_err();
        assert!(
            err.to_string().contains("x-praxis-ai-format"),
            "client-derived model must not overwrite format routing: {err}"
        );
    }

    #[test]
    fn build_config_format_header_rejects_model_rewrite_fact() {
        let cfg = AnthropicMessagesRequestConfig {
            on_invalid: OnInvalidBehavior::default_continue(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            headers: AnthropicMessagesRequestHeaders {
                format: Some("x-praxis-ai-effective-model".into()),
                model: default_model_header(),
                stream: default_stream_header(),
            },
        };
        let err = build_config(cfg).unwrap_err();
        assert!(
            err.to_string().contains("x-praxis-ai-effective-model"),
            "format fact must not overwrite model-rewrite routing: {err}"
        );
    }

    #[test]
    fn build_config_rejects_duplicate_promotion_headers() {
        let cfg = AnthropicMessagesRequestConfig {
            on_invalid: OnInvalidBehavior::default_continue(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            headers: AnthropicMessagesRequestHeaders {
                format: Some("x-foo".into()),
                model: Some("X-Foo".into()),
                stream: default_stream_header(),
            },
        };
        let err = build_config(cfg).unwrap_err();
        assert!(
            err.to_string().contains("same header name"),
            "duplicate format and model headers should be rejected: {err}"
        );
    }

    // -- reserved protocol prefixes ------------------------------------------

    #[test]
    fn build_config_rejects_mcp_promotion_target() {
        let cfg = AnthropicMessagesRequestConfig {
            on_invalid: OnInvalidBehavior::default_continue(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            headers: AnthropicMessagesRequestHeaders {
                format: default_format_header(),
                model: Some("x-mcp-method".into()),
                stream: default_stream_header(),
            },
        };
        let err = build_config(cfg).unwrap_err();
        assert!(
            err.to_string().contains("x-mcp-method"),
            "x-mcp-* promotion target should be rejected: {err}"
        );
    }

    #[test]
    fn build_config_rejects_a2a_promotion_target() {
        let cfg = AnthropicMessagesRequestConfig {
            on_invalid: OnInvalidBehavior::default_continue(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            headers: AnthropicMessagesRequestHeaders {
                format: Some("x-a2a-family".into()),
                model: default_model_header(),
                stream: default_stream_header(),
            },
        };
        let err = build_config(cfg).unwrap_err();
        assert!(
            err.to_string().contains("x-a2a-family"),
            "x-a2a-* promotion target should be rejected: {err}"
        );
    }

    // -- null header disables promotion ---------------------------------------

    #[test]
    fn null_header_disables_promotion() {
        let cfg: AnthropicMessagesRequestConfig = serde_yaml::from_str(
            r#"
headers:
  format: null
  model: null
  stream: null
"#,
        )
        .unwrap();

        assert!(cfg.headers.format.is_none());
        assert!(cfg.headers.model.is_none());
        assert!(cfg.headers.stream.is_none());
        assert!(build_config(cfg).is_ok());
    }
}
