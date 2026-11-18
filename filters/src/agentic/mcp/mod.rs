// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! MCP protocol filter for body-aware routing and static catalog behavior.

mod broker;
pub(crate) mod audit;
pub(crate) mod metrics;
pub(crate) mod config;
pub(crate) mod envelope;
pub(crate) mod protocol;

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::err_expect,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::needless_raw_strings,
    clippy::needless_raw_string_hashes,
    reason = "tests"
)]
mod tests;

use std::{borrow::Cow, time::SystemTime};

use async_trait::async_trait;
use bytes::Bytes;
use praxis_ai_apis::{RecordAiMetadata as _, promotion::contains_control_chars};
use praxis_filter::{
    BodyAccess, BodyMode, FilterAction, FilterError, HttpFilter, HttpFilterContext, Rejection,
    builtins::http::payload_processing::{MAX_DYNAMIC_VALUE_LEN, OnInvalidBehavior, json_rpc::config::JsonRpcConfig},
    parse_filter_config,
};
use tracing::{trace, warn};

pub use self::broker::McpBrokerBackendSelectorFilter;
use self::{
    config::{McpConfig, MismatchBehavior, MissingHeaderBehavior, build_config},
    envelope::{McpEnvelope, extract_mcp_envelope},
};
use self::metrics::{
    record_mcp_request, record_filter_rejection, record_tool_call_completed,
    McpMetricsState,
};
use self::envelope::McpMethod;
use self::audit::{
    META_AUDIT_METHOD, META_AUDIT_PROTOCOL_VERSION, META_AUDIT_SESSION_ID,
    META_AUDIT_START_NS, META_AUDIT_TENANT, META_AUDIT_TOOL,
    emit_completed, emit_non_tool, emit_rejected, log_audit_enabled, request_start_ns,
};

// -----------------------------------------------------------------------------
// McpFilter
// -----------------------------------------------------------------------------

/// Extracts MCP protocol metadata from JSON-RPC request bodies and promotes
/// method, tool/resource/prompt name, JSON-RPC kind, protocol version, and
/// session presence to request headers/filter results; stores session ID in
/// durable metadata.
///
/// Recognized methods include `initialize`, `tools/call`, `tools/list`,
/// `resources/read`, `resources/list`, `prompts/get`, `prompts/list`,
/// and `ping`.
///
/// Methods requiring a name selector (`tools/call`, `resources/read`,
/// `prompts/get`) return a JSON-RPC error if the selector is missing
/// and `on_invalid` is `reject`.
///
/// Writes `mcp.*` and `json_rpc.*` entries to the filter result set
/// for branch chain conditions.
///
/// # YAML
///
/// ```yaml
/// filter: mcp
/// ```
///
/// # Full YAML
///
/// ```yaml
/// filter: mcp
/// max_body_bytes: 65536
/// on_invalid: reject
/// header_validation:
///   mismatch: reject
///   missing: ignore
/// headers:
///   method: x-praxis-mcp-method
///   name: x-praxis-mcp-name
///   kind: x-praxis-mcp-kind
///   protocol_version: x-praxis-mcp-protocol-version
///   session_present: x-praxis-mcp-session-present
/// ```
pub struct McpFilter {
    /// Parsed filter configuration.
    config: McpConfig,
    /// Shared JSON-RPC parser configuration.
    json_rpc_config: JsonRpcConfig,
    /// Maximum body bytes for `StreamBuffer`.
    max_body_bytes: usize,
}

impl McpFilter {
    /// Create a filter from parsed YAML config.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is invalid.
    ///
    /// [`FilterError`]: praxis_filter::FilterError
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        Self::from_config_with_binding(config, None, None)
    }

    /// Create a filter with a chain-binding context, which the static catalog
    /// broker needs to bind its `backend_sessions` handshake chain.
    ///
    /// `fallback_client` is used for handshakes when the request context
    /// exposes no shared sub-request client.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is invalid or the broker's
    /// handshake chain cannot be bound.
    ///
    /// [`FilterError`]: praxis_filter::FilterError
    pub fn from_config_with_binding(
        config: &serde_yaml::Value,
        binding: Option<&praxis_filter::ChainBindingContext<'_>>,
        fallback_client: Option<praxis_core::subrequest::SubRequestClient>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        if broker::McpBrokerFilter::matches_config(config) {
            return broker::McpBrokerFilter::from_config_with_binding(config, binding, fallback_client);
        }

        let cfg: McpConfig = parse_filter_config("mcp", config)?;
        let validated_config = build_config(cfg)?;
        let max_body_bytes = validated_config.max_body_bytes;
        let json_rpc_config = build_json_rpc_config(max_body_bytes);

        Ok(Box::new(Self {
            config: validated_config,
            json_rpc_config,
            max_body_bytes,
        }))
    }
}

#[async_trait]
impl HttpFilter for McpFilter {
    fn name(&self) -> &'static str {
        "mcp"
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer {
            max_bytes: Some(self.max_body_bytes),
        }
    }

    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    #[expect(clippy::too_many_lines, reason = "32 lines; two over limit due to parsed field refs")]
    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {

        // One-time audit startup log
        {
            use std::sync::atomic::{AtomicBool, Ordering};
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::Relaxed) {
                log_audit_enabled();
            }
        }

        let parsed = match praxis_filter::builtins::http::payload_processing::body_parsing::parse_json_rpc_body(
            body.as_ref(),
            end_of_stream,
            &self.json_rpc_config,
            self.config.on_invalid,
        ) {
            Ok(Some(p)) => p,
            Ok(None) => return Ok(FilterAction::Continue),
            Err(action) => {
                record_filter_rejection("unknown", "invalid_jsonrpc");
                return action;
            },
        };

        let mcp_envelope = extract_mcp_envelope(&parsed.value, &parsed.method, &ctx.request.headers);

        let tenant_header = ctx.request.headers
            .get("x-tenant-id")
            .and_then(|v| v.to_str().ok());

        if let Some(action) = reject_missing_required_selector(&mcp_envelope, &parsed.envelope, &self.config) {
            emit_rejected(
                mcp_envelope.method.as_str(),
                mcp_envelope.name.as_deref(),
                mcp_envelope.session_id.as_deref(),
                mcp_envelope.protocol_version.as_deref(),
                tenant_header,
                "invalid_params",
            );
            return Ok(action);
        }

        if let Err(action) = validate_mcp_headers(ctx, &mcp_envelope, &parsed.envelope, &self.config) {
            emit_rejected(
                mcp_envelope.method.as_str(),
                mcp_envelope.name.as_deref(),
                mcp_envelope.session_id.as_deref(),
                mcp_envelope.protocol_version.as_deref(),
                tenant_header,
                "header_mismatch",
            );
            return Ok(action);
        }

        write_metadata(ctx, &parsed.envelope, &mcp_envelope);
        promote_mcp_headers(
            &mcp_envelope,
            &parsed.envelope,
            &self.config,
            &mut ctx.extra_request_headers,
        );
        promote_filter_results(ctx, &parsed.envelope, &mcp_envelope)?;

        trace!(
            mcp_method = mcp_envelope.method.as_str(),
            mcp_name = ?mcp_envelope.name,
            session_present = mcp_envelope.session_id.is_some(),
            "extracted MCP envelope metadata"
        );

        // ── MCP metrics (request phase) ──
        let method_str = mcp_envelope.method.as_str();
        let pv = mcp_envelope
            .protocol_version
            .as_deref()
            .unwrap_or("unknown");
        record_mcp_request(method_str, pv);

        // For tools/call, store the start time and tool name for response-phase metrics.
        if matches!(mcp_envelope.method, McpMethod::ToolsCall) {
            let epoch_ns = SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let tool_name = mcp_envelope.name.clone().unwrap_or_default();
            ctx.insert_filter_state(McpMetricsState {
                start_ns: epoch_ns as u64,
                tool_name,
            });
        }


        // ── MCP audit (request phase) ──────────────────────────────────────
        if matches!(mcp_envelope.method, McpMethod::ToolsCall) {
            ctx.set_metadata(META_AUDIT_METHOD, mcp_envelope.method.as_str());
            if let Some(ref name) = mcp_envelope.name {
                ctx.set_metadata(META_AUDIT_TOOL, name.clone());
            }
            if let Some(ref sid) = mcp_envelope.session_id {
                ctx.set_metadata(META_AUDIT_SESSION_ID, sid.clone());
            }
            if let Some(ref pv) = mcp_envelope.protocol_version {
                ctx.set_metadata(META_AUDIT_PROTOCOL_VERSION, pv.clone());
            }
            if let Some(tenant) = tenant_header {
                ctx.set_metadata(META_AUDIT_TENANT, tenant);
            }
            ctx.set_metadata(META_AUDIT_START_NS, request_start_ns().to_string());
        } else {
            emit_non_tool(
                mcp_envelope.method.as_str(),
                mcp_envelope.session_id.as_deref(),
                mcp_envelope.protocol_version.as_deref(),
                tenant_header,
            );
        }

        Ok(FilterAction::Release)
    }

    async fn on_response(
        &self,
        ctx: &mut HttpFilterContext<'_>,
    ) -> Result<FilterAction, FilterError> {
        // Only record duration for tool calls that stored state in the request phase.
        if let Some(state) = ctx.get_filter_state::<McpMetricsState>() {
            let now_ns = SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            let duration_seconds =
                (now_ns.saturating_sub(state.start_ns)) as f64 / 1_000_000_000.0;

            let tool = &state.tool_name;
            let cluster = ctx.cluster_name().unwrap_or("unknown");
            let is_error = ctx
                .response_header
                .as_ref()
                .map_or(false, |r| r.status.as_u16() >= 400);
            let transport_status = if is_error { "error" } else { "ok" };

            record_tool_call_completed(tool, cluster, transport_status, duration_seconds);
        }
        
        // ── MCP audit (response phase) ─────────────────────────────────────
        // Fires only for tools/call requests that stored metadata in the
        // request phase above.
        if let Some(method) = ctx.get_metadata(META_AUDIT_METHOD) {
            if let Some(start_ns_str) = ctx.get_metadata(META_AUDIT_START_NS) {
                let start_ns: u128 = start_ns_str.parse().unwrap_or(0);
                let tool = ctx.get_metadata(META_AUDIT_TOOL).unwrap_or("unknown");
                let cluster = ctx.cluster_name().unwrap_or("unknown");
                let session_id = ctx
                    .get_metadata(META_AUDIT_SESSION_ID)
                    .filter(|s| !s.is_empty());
                let protocol_version = ctx
                    .get_metadata(META_AUDIT_PROTOCOL_VERSION)
                    .filter(|s| !s.is_empty());
                let tenant = ctx
                    .get_metadata(META_AUDIT_TENANT)
                    .filter(|s| !s.is_empty());
                let upstream_status = ctx
                    .response_header
                    .as_ref()
                    .map_or(200u16, |r| r.status.as_u16());

                emit_completed(
                    tool,
                    cluster,
                    &method,
                    session_id.as_deref(),
                    protocol_version.as_deref(),
                    tenant.as_deref(),
                    upstream_status,
                    start_ns,
                );
            }
        }
        Ok(FilterAction::Continue)
    }

}

// -----------------------------------------------------------------------------
// Private Utilities
// -----------------------------------------------------------------------------

/// Build a [`JsonRpcConfig`] for the shared parser with MCP-appropriate defaults.
///
/// Used by both the classifier filter and the broker filter.
///
/// [`JsonRpcConfig`]: praxis_filter::builtins::http::payload_processing::json_rpc::config::JsonRpcConfig
pub(crate) fn build_json_rpc_config(max_body_bytes: usize) -> JsonRpcConfig {
    use praxis_filter::builtins::http::payload_processing::json_rpc::config::{BatchPolicy, JsonRpcHeaders};

    let headers = JsonRpcHeaders {
        id: None,
        kind: None,
        method: None,
    };

    JsonRpcConfig {
        batch_policy: BatchPolicy::Reject,
        headers,
        max_batch_size: 100,
        max_body_bytes,
        on_invalid: OnInvalidBehavior::Continue,
    }
}

/// Selector-bearing methods cannot be trusted when the selector is absent or malformed.
fn reject_missing_required_selector(
    mcp: &McpEnvelope,
    envelope: &praxis_filter::builtins::http::payload_processing::json_rpc::envelope::JsonRpcEnvelope,
    config: &McpConfig,
) -> Option<FilterAction> {
    let requires = mcp.method.requires_name() || mcp.method.requires_uri();
    if requires && mcp.name.is_none() {
        match config.on_invalid {
            OnInvalidBehavior::Reject | OnInvalidBehavior::Error => {
                    record_filter_rejection(mcp.method.as_str(), "invalid_params");
                    Some(mcp_invalid_params_rejection(envelope))
                },
            OnInvalidBehavior::Continue => Some(FilterAction::Continue),
        }
    } else {
        None
    }
}

/// Validate `Mcp-Method` and `Mcp-Name` headers against body-derived values.
///
/// When `missing: synthesize` is configured and a standard MCP header is
/// absent, the body-derived value is injected as an upstream request header.
fn validate_mcp_headers(
    ctx: &mut HttpFilterContext<'_>,
    mcp: &McpEnvelope,
    envelope: &praxis_filter::builtins::http::payload_processing::json_rpc::envelope::JsonRpcEnvelope,
    config: &McpConfig,
) -> Result<(), FilterAction> {
    validate_single_header(ctx, "mcp-method", mcp.method.as_str(), envelope, config)?;

    if let Some(name) = &mcp.name {
        validate_single_header(ctx, "mcp-name", name, envelope, config)?;
    } else if ctx.request.headers.get("mcp-name").is_some() {
        match config.header_validation.mismatch {
            MismatchBehavior::Reject => {
                warn!("client sent Mcp-Name header but body method has no name");
                record_filter_rejection("unknown", "header_mismatch");
                return Err(mcp_header_mismatch_rejection(envelope));
            },
            MismatchBehavior::Ignore => {},
        }
    }

    Ok(())
}

/// Validate a single MCP header value against its body-derived counterpart.
#[expect(clippy::too_many_lines, reason = "present/missing/invalid UTF-8 branches")]
fn validate_single_header(
    ctx: &mut HttpFilterContext<'_>,
    header_name: &str,
    body_value: &str,
    envelope: &praxis_filter::builtins::http::payload_processing::json_rpc::envelope::JsonRpcEnvelope,
    config: &McpConfig,
) -> Result<(), FilterAction> {
    match ctx.request.headers.get(header_name) {
        Some(raw_value) => {
            let Ok(header_value) = raw_value.to_str() else {
                match config.header_validation.mismatch {
                    MismatchBehavior::Reject => {
                        warn!(header_name = header_name, "MCP header contains invalid UTF-8");
                        record_filter_rejection("unknown", "header_mismatch");
                return Err(mcp_header_mismatch_rejection(envelope));
                    },
                    MismatchBehavior::Ignore => return Ok(()),
                }
            };
            if header_value != body_value {
                match config.header_validation.mismatch {
                    MismatchBehavior::Reject => {
                        warn!(
                            header_name = header_name,
                            header_value = header_value,
                            body_value = body_value,
                            "MCP header/body mismatch"
                        );
                        record_filter_rejection("unknown", "header_mismatch");
                return Err(mcp_header_mismatch_rejection(envelope));
                    },
                    MismatchBehavior::Ignore => {},
                }
            }
        },
        None => match config.header_validation.missing {
            MissingHeaderBehavior::Reject => {
                record_filter_rejection("unknown", "missing_header");
                return Err(FilterAction::Reject(Rejection::status(400)));
            },
            MissingHeaderBehavior::Synthesize => {
                if !contains_control_chars(body_value) && body_value.len() <= MAX_DYNAMIC_VALUE_LEN {
                    ctx.extra_request_headers
                        .push((Cow::Owned(header_name.to_owned()), body_value.to_owned()));
                }
            },
            MissingHeaderBehavior::Ignore => {},
        },
    }

    Ok(())
}

/// Build the JSON-RPC error -32602 (`InvalidParams`) rejection.
fn mcp_invalid_params_rejection(
    envelope: &praxis_filter::builtins::http::payload_processing::json_rpc::envelope::JsonRpcEnvelope,
) -> FilterAction {
    mcp_json_rpc_error_rejection(envelope, -32602, "InvalidParams")
}

/// Build the JSON-RPC error -32001 (`HeaderMismatch`) rejection.
fn mcp_header_mismatch_rejection(
    envelope: &praxis_filter::builtins::http::payload_processing::json_rpc::envelope::JsonRpcEnvelope,
) -> FilterAction {
    mcp_json_rpc_error_rejection(envelope, -32001, "HeaderMismatch")
}

/// MCP rejections preserve JSON-RPC IDs so clients can correlate errors.
///
/// Returns HTTP 200 per the JSON-RPC over HTTP spec: application-level
/// errors are conveyed inside the JSON-RPC error object, not via HTTP
/// status codes. Only transport-level failures (malformed HTTP, non-JSON
/// bodies) use HTTP 4xx.
fn mcp_json_rpc_error_rejection(
    envelope: &praxis_filter::builtins::http::payload_processing::json_rpc::envelope::JsonRpcEnvelope,
    code: i32,
    message: &str,
) -> FilterAction {
    use praxis_filter::builtins::http::payload_processing::json_rpc::envelope::JsonRpcIdKind;

    let id_json = match (&envelope.id, &envelope.id_kind) {
        (Some(id), JsonRpcIdKind::Integer | JsonRpcIdKind::Number) => id.clone(),
        (Some(id), JsonRpcIdKind::String) => serde_json::to_string(id).unwrap_or_else(|_| "null".to_owned()),
        _ => "null".to_owned(),
    };
    let message_json = serde_json::to_string(message).unwrap_or_else(|_| "\"internal error\"".to_owned());
    let body = Bytes::from(format!(
        r#"{{"jsonrpc":"2.0","error":{{"code":{code},"message":{message_json}}},"id":{id_json}}}"#,
    ));
    FilterAction::Reject(
        Rejection::status(200)
            .with_header("content-type", "application/json")
            .with_body(body),
    )
}

/// Write durable metadata that persists across all Pingora lifecycle phases.
fn write_metadata(
    ctx: &mut HttpFilterContext<'_>,
    envelope: &praxis_filter::builtins::http::payload_processing::json_rpc::envelope::JsonRpcEnvelope,
    mcp: &McpEnvelope,
) {
    let max_len = MAX_DYNAMIC_VALUE_LEN;

    let method_str = mcp.method.as_str();
    if !contains_control_chars(method_str) && method_str.len() <= max_len {
        ctx.record_ai_metadata("json_rpc.method", method_str);
        ctx.record_ai_metadata("mcp.method", method_str);
    }
    ctx.record_ai_metadata("json_rpc.kind", envelope.kind.as_str());

    if let Some(name) = &mcp.name
        && !contains_control_chars(name)
        && name.len() <= max_len
    {
        ctx.record_ai_metadata("mcp.name", name.clone());
    }
    if let Some(sid) = &mcp.session_id
        && !contains_control_chars(sid)
        && sid.len() <= max_len
    {
        ctx.record_ai_metadata("mcp.session_id", sid.clone());
    }
    if let Some(pv) = &mcp.protocol_version
        && !contains_control_chars(pv)
        && pv.len() <= max_len
    {
        ctx.record_ai_metadata("mcp.protocol_version", pv.clone());
    }
}

/// Promote MCP metadata to internal request headers.
fn promote_mcp_headers(
    mcp: &McpEnvelope,
    envelope: &praxis_filter::builtins::http::payload_processing::json_rpc::envelope::JsonRpcEnvelope,
    config: &McpConfig,
    headers: &mut Vec<(Cow<'static, str>, String)>,
) {
    let max_len = MAX_DYNAMIC_VALUE_LEN;

    if let Some(header_name) = &config.headers.method {
        let method_str = mcp.method.as_str();
        if !contains_control_chars(method_str) && method_str.len() <= max_len {
            headers.push((Cow::Owned(header_name.clone()), method_str.to_owned()));
        }
    }

    if let Some(header_name) = &config.headers.name
        && let Some(name) = &mcp.name
        && !contains_control_chars(name)
        && name.len() <= max_len
    {
        headers.push((Cow::Owned(header_name.clone()), name.clone()));
    }

    if let Some(header_name) = &config.headers.protocol_version
        && let Some(pv) = &mcp.protocol_version
        && !contains_control_chars(pv)
        && pv.len() <= max_len
    {
        headers.push((Cow::Owned(header_name.clone()), pv.clone()));
    }

    if let Some(header_name) = &config.headers.kind {
        headers.push((Cow::Owned(header_name.clone()), envelope.kind.as_str().to_owned()));
    }

    if let Some(header_name) = &config.headers.session_present {
        let present = if mcp.session_id.is_some() { "true" } else { "false" };
        headers.push((Cow::Owned(header_name.clone()), present.to_owned()));
    }
}

/// Promote MCP metadata to filter results for router branch conditions.
fn promote_filter_results(
    ctx: &mut HttpFilterContext<'_>,
    envelope: &praxis_filter::builtins::http::payload_processing::json_rpc::envelope::JsonRpcEnvelope,
    mcp: &McpEnvelope,
) -> Result<(), FilterError> {
    let results = ctx.filter_results.entry("mcp").or_default();
    let method_str = mcp.method.as_str();
    if !contains_control_chars(method_str) && method_str.len() <= MAX_DYNAMIC_VALUE_LEN {
        results.set("method", method_str.to_owned())?;
    }

    if let Some(name) = &mcp.name
        && !contains_control_chars(name)
        && name.len() <= MAX_DYNAMIC_VALUE_LEN
    {
        results.set("name", name.clone())?;
    }

    if let Some(pv) = &mcp.protocol_version
        && !contains_control_chars(pv)
        && pv.len() <= MAX_DYNAMIC_VALUE_LEN
    {
        results.set("protocol_version", pv.clone())?;
    }

    let session_present = if mcp.session_id.is_some() { "true" } else { "false" };
    results.set("session_present", session_present)?;
    results.set("kind", envelope.kind.as_str())?;

    Ok(())
}
