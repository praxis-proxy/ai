// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Configuration types for the MCP filter.

use praxis_filter::{
    FilterError,
    builtins::http::payload_processing::{OnInvalidBehavior, config_validation::validate_max_body_bytes},
};
use serde::Deserialize;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Default maximum request body size for `StreamBuffer` mode (64 `KiB`).
pub(crate) const DEFAULT_MAX_BODY_BYTES: usize = 65_536;

// -----------------------------------------------------------------------------
// Behavior Enums
// -----------------------------------------------------------------------------

/// Header validation mismatch behavior.
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MismatchBehavior {
    /// Reject the request with a JSON-RPC error response.
    #[default]
    Reject,
    /// Ignore the mismatch and continue processing.
    Ignore,
}

/// Header validation missing behavior.
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MissingHeaderBehavior {
    /// Ignore the missing headers and continue processing.
    #[default]
    Ignore,
    /// Synthesize the missing headers from body-derived values.
    Synthesize,
    /// Reject the request when expected MCP headers are absent.
    Reject,
}

// -----------------------------------------------------------------------------
// HeaderValidation
// -----------------------------------------------------------------------------

/// Header validation config controlling how header/body mismatches are handled.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct HeaderValidation {
    /// Behavior when header value conflicts with body-derived value.
    #[serde(default)]
    pub mismatch: MismatchBehavior,
    /// Behavior when expected MCP headers are absent.
    #[serde(default)]
    pub missing: MissingHeaderBehavior,
}

// -----------------------------------------------------------------------------
// McpHeaders
// -----------------------------------------------------------------------------

/// Promoted header names for MCP metadata.
///
/// Transport, credential, API-key, core reserved (`x-praxis-*`,
/// `x-ext-protocol-*`, `x-ext-agent-*`), and AI-specific reserved
/// (`x-a2a-*`) names are rejected. Each field may use its dedicated
/// `x-praxis-mcp-*` default, its legacy `x-mcp-*` name, or a custom
/// header outside reserved prefixes.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct McpHeaders {
    /// Header name for the JSON-RPC kind (e.g. `x-praxis-mcp-kind`).
    #[serde(default = "default_kind_header")]
    pub kind: Option<String>,
    /// Header name for the MCP method (e.g. `x-praxis-mcp-method`).
    #[serde(default = "default_method_header")]
    pub method: Option<String>,
    /// Header name for the tool/resource/prompt name (e.g. `x-praxis-mcp-name`).
    #[serde(default = "default_name_header")]
    pub name: Option<String>,
    /// Header name for the MCP protocol version (e.g. `x-praxis-mcp-protocol-version`).
    #[serde(default = "default_protocol_version_header")]
    pub protocol_version: Option<String>,
    /// Header name for MCP session presence (e.g. `x-praxis-mcp-session-present`).
    #[serde(default = "default_session_present_header")]
    pub session_present: Option<String>,
}

impl Default for McpHeaders {
    fn default() -> Self {
        Self {
            kind: default_kind_header(),
            method: default_method_header(),
            name: default_name_header(),
            protocol_version: default_protocol_version_header(),
            session_present: default_session_present_header(),
        }
    }
}

/// Default method header name.
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default functions require Option return type"
)]
fn default_method_header() -> Option<String> {
    Some("x-praxis-mcp-method".to_owned())
}

/// Default name header name.
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default functions require Option return type"
)]
fn default_name_header() -> Option<String> {
    Some("x-praxis-mcp-name".to_owned())
}

/// Default kind header name.
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default functions require Option return type"
)]
fn default_kind_header() -> Option<String> {
    Some("x-praxis-mcp-kind".to_owned())
}

/// Default protocol-version header name.
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default functions require Option return type"
)]
fn default_protocol_version_header() -> Option<String> {
    Some("x-praxis-mcp-protocol-version".to_owned())
}

/// Default session-present header name.
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default functions require Option return type"
)]
fn default_session_present_header() -> Option<String> {
    Some("x-praxis-mcp-session-present".to_owned())
}

// -----------------------------------------------------------------------------
// McpConfig
// -----------------------------------------------------------------------------

/// YAML configuration for the MCP filter.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct McpConfig {
    /// Header validation settings.
    #[serde(default)]
    pub header_validation: HeaderValidation,

    /// Header names for MCP metadata promotion.
    ///
    /// Must not be hop-by-hop, framing, Host, credential, API-key, or
    /// reserved internal names (`x-praxis-*`, `x-ext-protocol-*`,
    /// `x-ext-agent-*`, `x-a2a-*`). Each field's dedicated
    /// `x-praxis-mcp-*` default and its legacy `x-mcp-*` name remain
    /// allowed.
    #[serde(default)]
    pub headers: McpHeaders,

    /// Maximum body size in bytes for `StreamBuffer`.
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,

    /// Invalid input handling behavior.
    #[serde(default = "OnInvalidBehavior::default_reject")]
    pub on_invalid: OnInvalidBehavior,
}

/// Default max body bytes.
fn default_max_body_bytes() -> usize {
    DEFAULT_MAX_BODY_BYTES
}

// -----------------------------------------------------------------------------
// Config Validation
// -----------------------------------------------------------------------------

/// Validate and build the final configuration.
pub(crate) fn build_config(cfg: McpConfig) -> Result<McpConfig, FilterError> {
    validate_max_body_bytes("mcp", cfg.max_body_bytes)?;
    validate_mcp_field_headers(&cfg.headers)?;
    praxis_ai_apis::promotion::reject_duplicate_promotion_fields(
        "mcp",
        &[
            ("method", cfg.headers.method.as_deref()),
            ("name", cfg.headers.name.as_deref()),
            ("kind", cfg.headers.kind.as_deref()),
            ("protocol_version", cfg.headers.protocol_version.as_deref()),
            ("session_present", cfg.headers.session_present.as_deref()),
        ],
    )?;
    Ok(cfg)
}

/// Validate each MCP promotion header against its dedicated and legacy names.
fn validate_mcp_field_headers(h: &McpHeaders) -> Result<(), FilterError> {
    let v = praxis_ai_apis::promotion::validate_dedicated_promotion_header;
    v(
        "mcp",
        "method",
        h.method.as_deref(),
        &["x-praxis-mcp-method", "x-mcp-method"],
    )?;
    v("mcp", "name", h.name.as_deref(), &["x-praxis-mcp-name", "x-mcp-name"])?;
    v("mcp", "kind", h.kind.as_deref(), &["x-praxis-mcp-kind", "x-mcp-kind"])?;
    v(
        "mcp",
        "protocol_version",
        h.protocol_version.as_deref(),
        &["x-praxis-mcp-protocol-version"],
    )?;
    v(
        "mcp",
        "session_present",
        h.session_present.as_deref(),
        &["x-praxis-mcp-session-present", "x-mcp-session"],
    )
}
