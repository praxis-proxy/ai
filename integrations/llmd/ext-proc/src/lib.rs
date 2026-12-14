// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// Copyright (c) 2026 Praxis Contributors

//! AI-owned `llm-d` `ext_proc` compatibility layer for Praxis AI.
//!
//! # `llm-d` Only
//!
//! This crate is an AI-owned compatibility layer exclusively for
//! [`llm-d`] integration. It is **not** general-purpose Envoy
//! `ext_proc` support.
//!
//! - `publish = false` - not available on crates.io.
//! - Native Praxis filters are preferred for general extension work.
//! - No compatibility or support is promised for non-`llm-d` use cases.
//! - APIs, configuration, and protobuf types may change or be removed.
//! - Other use cases require a maintainer discussion/request on `GitHub`.
//!
//! # Anti-Pattern Warning
//!
//! External processing adds a gRPC hop to every request, introducing
//! latency, operational complexity, and a new failure domain.
//! Praxis's native filter system - in-process, zero-copy, with
//! body streaming - handles most use cases with less overhead and
//! no network boundary. This crate exists solely because `llm-d`'s
//! current EPP protocol is Envoy `ext_proc`.
//!
//! # Overview
//!
//! Provides an [`HttpFilter`] that sends request and response data
//! to an external gRPC server via the Envoy [`ext_proc`] protocol.
//! The configuration surface mirrors Envoy's [`ExternalProcessor`]
//! proto.
//!
//! # Registration
//!
//! This filter is not included in [`FilterRegistry::with_builtins`].
//! Register it explicitly (feature-gated in Praxis AI):
//!
//! ```ignore
//! use praxis_filter::FilterRegistry;
//!
//! let mut registry = FilterRegistry::with_builtins();
//! registry.register(
//!     "ext_proc",
//!     praxis_filter::http_builtin(
//!         praxis_ai_llmd_ext_proc::ExtProcFilter::from_config,
//!     ),
//! ).unwrap();
//! ```
//!
//! [`llm-d`]: https://github.com/llm-d/llm-d
//! [`HttpFilter`]: praxis_filter::HttpFilter
//! [`FilterRegistry::with_builtins`]: praxis_filter::FilterRegistry::with_builtins
//! [`ext_proc`]: https://www.envoyproxy.io/docs/envoy/latest/api-v3/service/ext_proc/v3/external_processor.proto
//! [`ExternalProcessor`]: https://www.envoyproxy.io/docs/envoy/latest/api-v3/extensions/filters/http/ext_proc/v3/ext_proc.proto

#![deny(unreachable_pub)]

mod callout;
pub(crate) mod duplex;
mod mutations;
/// Protobuf and gRPC types for the Envoy `ext_proc` protocol.
///
/// **`llm-d` only:** These types are exposed for `llm-d` integration
/// tests that implement mock `ExternalProcessor` servers. No API
/// stability is guaranteed for non-`llm-d` use cases.
pub mod proto;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use http::header::CONTENT_LENGTH;
use praxis_filter::{
    BodyAccess, BodyMode, FilterAction, FilterError, HttpFilter, HttpFilterContext, Rejection,
    SelectedUpstreamBodyOutcome, TrustedHeaderMutation, parse_filter_config,
};
use serde::Deserialize;
use tokio::sync::{mpsc as TokioMpsc, oneshot as TokioOneshot};
use tonic::transport::{Channel, Endpoint};
use tracing::Instrument as _;

use crate::{
    duplex::{ExchangeConfig, ExchangeError, ExchangeEvent, ExtProcExchange},
    proto::envoy::service::{
        common::v3::{HeaderValue, Metadata, header_value_option::HeaderAppendAction},
        ext_proc::v3::{
            BodyResponse, HeaderMutation, HeadersResponse, HttpBody, HttpHeaders, ImmediateResponse, body_mutation,
            processing_request,
        },
    },
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Default per-message timeout in milliseconds.
const DEFAULT_MESSAGE_TIMEOUT_MS: u64 = 200;

/// Default HTTP status code returned on processor errors.
const DEFAULT_STATUS_ON_ERROR: u16 = 500;

/// Default deferred close timeout in milliseconds for best-effort
/// trailing stream cleanup.
const DEFAULT_DEFERRED_CLOSE_TIMEOUT_MS: u64 = 5000;

/// Default lifecycle timeout in milliseconds for coalesced drain.
const DEFAULT_LIFECYCLE_TIMEOUT_MS: u64 = 5000;

/// Maximum lifecycle timeout in milliseconds (5 minutes).
const MAX_LIFECYCLE_TIMEOUT_MS: u64 = 300_000;

/// Defense-in-depth cap for coalesced processor body mutations.
///
/// Matches Praxis's global absolute body ceiling without adding a
/// production dependency on `praxis-core` just for the constant.
const MAX_COALESCED_BODY_BYTES: usize = 67_108_864; // 64 MiB

/// Split buffered requests into messages well below gRPC's receive limit.
const REQUEST_BODY_CHUNK_BYTES: usize = 65_536; // 64 KiB

/// Number of response-body events that can wait for the EPP session.
const RESPONSE_BODY_REPORT_QUEUE_CAPACITY: usize = 8;

/// Endpoint Picker Protocol destination header.
const DESTINATION_ENDPOINT_HEADER: &str = "x-gateway-destination-endpoint";

/// Endpoint Picker Protocol metadata namespace.
const ENDPOINT_PICKER_METADATA_NAMESPACE: &str = "envoy.lb";

/// Endpoint Picker Protocol response metadata key.
const SERVED_ENDPOINT_METADATA_KEY: &str = "x-gateway-destination-endpoint-served";

// -----------------------------------------------------------------------------
// Phase
// -----------------------------------------------------------------------------

/// Processing phase for dispatching mutations to the correct target.
#[derive(Debug, Clone, Copy)]
enum Phase {
    /// Request headers phase.
    Request,

    /// Response headers phase.
    Response,
}

impl std::fmt::Display for Phase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Request => f.write_str("request"),
            Self::Response => f.write_str("response"),
        }
    }
}

// -----------------------------------------------------------------------------
// ExtProcConfig
// -----------------------------------------------------------------------------

/// YAML configuration for the `ext_proc` filter.
///
/// Includes all protocol-level fields from Envoy's [`ExternalProcessor`]
/// proto so that existing `ext_proc` workloads can be ported with
/// minimal changes.
///
/// ```yaml
/// filter: ext_proc
/// target: "http://127.0.0.1:50051"
/// message_timeout_ms: 200
/// processing_mode:
///   request_header_mode: send
///   response_header_mode: send
///   request_body_mode: none
///   response_body_mode: none
/// ```
///
/// `failure_mode` is not part of this config. It is a pipeline-level
/// concern specified on the [`FilterEntry`] wrapper and enforced by
/// the pipeline executor.
///
/// # Envoy-specific fields not included
///
/// The following Envoy `ExternalProcessor` fields are not included
/// because they are tied to Envoy-internal subsystems with no Praxis
/// equivalent:
///
/// - `grpc_service` / `http_service` - Envoy service discovery config; use `target` URI instead
/// - `request_attributes` / `response_attributes` - Envoy attribute system
/// - `stat_prefix` - Envoy stats scoping
/// - `filter_metadata` - Envoy filter state for access logging
/// - `metadata_options` - Envoy dynamic metadata namespace forwarding/receiving
/// - `disable_clear_route_cache` / `route_cache_action` - Envoy route cache management
/// - `processing_request_modifier` / `on_processing_response` - Envoy extension point decorators (alpha)
///
/// [`FilterEntry`]: praxis_filter::FilterEntry
/// [`ExternalProcessor`]: https://www.envoyproxy.io/docs/envoy/latest/api-v3/extensions/filters/http/ext_proc/v3/ext_proc.proto
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors Envoy ExternalProcessor proto fields"
)]
struct ExtProcConfig {
    /// Start full-duplex processing in pipeline order, after earlier request
    /// filters have run and before the return value selects the endpoint.
    #[serde(default)]
    defer_request_processing: bool,

    /// Enforce the Endpoint Picker Protocol header/metadata contract.
    ///
    /// Requires `runtime.work_stealing: true`: the response-body reporting
    /// bridge runs asynchronous gRPC work from a synchronous hook and needs
    /// Tokio's multi-thread runtime.
    ///
    /// EPP accounts for the response the worker sent. Response-body hooks run
    /// in reverse filter order, so list any filter that rewrites the response
    /// body, such as a protocol translator, before `ext_proc`. Praxis AI
    /// rejects a pipeline that lists one after it.
    ///
    /// Requires an unconditional filter entry: `response_conditions` must be
    /// empty. EPP response-header and response-body hooks share one lifecycle
    /// and must therefore be dispatched together.
    #[serde(default)]
    endpoint_picker_protocol: bool,

    /// When `true`, the content-length header is preserved after
    /// external processing body mutation. Only relevant for body
    /// send modes that enable mutation.
    #[serde(default)]
    allow_content_length_header: bool,

    /// Whether the external processor may override the processing
    /// mode via `mode_override` in its responses.
    #[serde(default)]
    allow_mode_override: bool,

    /// Allowlist of processing modes the processor may override to.
    /// Only evaluated when `allow_mode_override` is `true`.
    #[serde(default)]
    allowed_override_modes: Vec<ProcessingModeConfig>,

    /// Best-effort timeout in milliseconds for trailing gRPC stream
    /// cleanup after the expected processor response is consumed.
    /// Zero skips cleanup entirely. Default: 5000.
    #[serde(default = "default_deferred_close_timeout_ms")]
    deferred_close_timeout_ms: u64,

    /// When `true`, `ImmediateResponse` messages from the processor
    /// are ignored.
    #[serde(default)]
    disable_immediate_response: bool,

    /// Controls which request/response headers are forwarded to the
    /// external processor. When unset, all headers are forwarded.
    forward_rules: Option<ForwardRulesConfig>,

    /// Maximum time in milliseconds to wait for deferred processor
    /// lifecycle responses in full-duplex coalesced mode. Default:
    /// 5000 (5 seconds). Covers the entire drain at request body
    /// EOS, not individual messages.
    #[serde(default = "default_lifecycle_timeout_ms")]
    lifecycle_timeout_ms: u64,

    /// Upper bound in milliseconds for `override_message_timeout`
    /// values sent by the external processor. When set, the server
    /// may extend the per-message timeout up to this limit.
    max_message_timeout_ms: Option<u64>,

    /// Per-message timeout in milliseconds.
    /// Maps to Envoy's `message_timeout`.
    #[serde(default = "default_message_timeout_ms")]
    message_timeout_ms: u64,

    /// Restricts which headers the external processor is allowed to
    /// mutate. When unset, all headers may be modified except
    /// pseudo-headers and `host`.
    mutation_rules: Option<MutationRulesConfig>,

    /// Observation-only mode. When enabled, request/response data is
    /// sent to the processor but the pipeline does not wait for a
    /// response before continuing.
    #[serde(default)]
    observability_mode: bool,

    /// Controls which parts of the request/response are sent to the
    /// external processor. Maps to Envoy's `processing_mode`.
    #[serde(default)]
    processing_mode: ProcessingModeConfig,

    /// Send body to the processor as it arrives without waiting for
    /// the header response. Only applies to `streamed` body mode.
    #[serde(default)]
    send_body_without_waiting_for_header_response: bool,

    /// HTTP status code returned to the downstream client when the
    /// external processor returns an error, fails to respond, or
    /// cannot be reached. Default: 500.
    ///
    /// This takes precedence over the pipeline-level `failure_mode`:
    /// processor errors are converted to a rejection with this
    /// status code before the pipeline sees the result, so
    /// `failure_mode: open` does not produce fail-open behaviour
    /// for `ext_proc` callout errors.
    #[serde(default = "default_status_on_error")]
    status_on_error: u16,

    /// gRPC endpoint URI of the external processing server.
    target: String,
}

/// Returns the default message timeout in milliseconds.
fn default_message_timeout_ms() -> u64 {
    DEFAULT_MESSAGE_TIMEOUT_MS
}

/// Returns the default HTTP status on processor error.
fn default_status_on_error() -> u16 {
    DEFAULT_STATUS_ON_ERROR
}

/// Returns the default deferred close timeout in milliseconds.
fn default_deferred_close_timeout_ms() -> u64 {
    DEFAULT_DEFERRED_CLOSE_TIMEOUT_MS
}

/// Returns the default lifecycle timeout in milliseconds.
fn default_lifecycle_timeout_ms() -> u64 {
    DEFAULT_LIFECYCLE_TIMEOUT_MS
}

// -----------------------------------------------------------------------------
// ProcessingModeConfig
// -----------------------------------------------------------------------------

/// Controls which parts of the HTTP request and response are
/// forwarded to the external processor.
///
/// Mirrors Envoy's [`ProcessingMode`] proto.
///
/// [`ProcessingMode`]: https://www.envoyproxy.io/docs/envoy/latest/api-v3/extensions/filters/http/ext_proc/v3/processing_mode.proto
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProcessingModeConfig {
    /// How to handle request headers. Default: `send`.
    #[serde(default = "HeaderSendMode::send")]
    request_header_mode: HeaderSendMode,

    /// How to handle response headers. Default: `send`.
    #[serde(default = "HeaderSendMode::send")]
    response_header_mode: HeaderSendMode,

    /// How to handle the request body. Default: `none`.
    #[serde(default)]
    request_body_mode: BodySendMode,

    /// How to handle the response body. Default: `none`.
    #[serde(default)]
    response_body_mode: BodySendMode,

    /// How to handle request trailers. Default: `skip`.
    #[serde(default)]
    request_trailer_mode: HeaderSendMode,

    /// How to handle response trailers. Default: `skip`.
    #[serde(default)]
    response_trailer_mode: HeaderSendMode,
}

impl Default for ProcessingModeConfig {
    /// Envoy defaults: headers are sent, bodies are skipped,
    /// trailers are skipped.
    fn default() -> Self {
        Self {
            request_header_mode: HeaderSendMode::Send,
            response_header_mode: HeaderSendMode::Send,
            request_body_mode: BodySendMode::None,
            response_body_mode: BodySendMode::None,
            request_trailer_mode: HeaderSendMode::Skip,
            response_trailer_mode: HeaderSendMode::Skip,
        }
    }
}

// -----------------------------------------------------------------------------
// HeaderSendMode / BodySendMode
// -----------------------------------------------------------------------------

/// Controls whether headers or trailers are forwarded.
///
/// Default is `skip` (matching Envoy's trailer default). Header
/// fields that default to `send` use an explicit serde default.
#[derive(Debug, Default, Deserialize, PartialEq, Eq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum HeaderSendMode {
    /// Forward to the external processor.
    Send,

    /// Do not forward.
    #[default]
    Skip,
}

impl HeaderSendMode {
    /// Serde default function for header fields (request/response).
    fn send() -> Self {
        Self::Send
    }
}

/// Controls whether and how the message body is forwarded.
#[derive(Debug, Default, Deserialize, PartialEq, Eq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BodySendMode {
    /// Do not send the body. This is the default.
    #[default]
    None,

    /// Stream body chunks as they arrive.
    Streamed,

    /// Buffer the entire body and send it at once.
    Buffered,

    /// Buffer up to the configured limit and send what fits.
    BufferedPartial,

    /// Full-duplex streaming with the external processor.
    FullDuplexStreamed,
}

impl std::fmt::Display for BodySendMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None => f.write_str("none"),
            Self::Streamed => f.write_str("streamed"),
            Self::Buffered => f.write_str("buffered"),
            Self::BufferedPartial => f.write_str("buffered_partial"),
            Self::FullDuplexStreamed => f.write_str("full_duplex_streamed"),
        }
    }
}

impl BodySendMode {
    /// Convert to the proto [`BodySendMode`] enum integer value.
    ///
    /// Uses the generated proto enum names so the mapping stays
    /// correct if proto field numbers change.
    ///
    /// [`BodySendMode`]: crate::proto::envoy::service::ext_proc::v3::BodySendMode
    pub(crate) fn to_proto_i32(self) -> i32 {
        use crate::proto::envoy::service::ext_proc::v3::BodySendMode as ProtoMode;
        match self {
            Self::None => ProtoMode::None as i32,
            Self::Streamed => ProtoMode::Streamed as i32,
            Self::Buffered => ProtoMode::Buffered as i32,
            Self::BufferedPartial => ProtoMode::BufferedPartial as i32,
            Self::FullDuplexStreamed => ProtoMode::FullDuplexStreamed as i32,
        }
    }

    /// Whether this mode is full-duplex streamed.
    pub(crate) fn is_full_duplex(self) -> bool {
        self == Self::FullDuplexStreamed
    }
}

// -----------------------------------------------------------------------------
// MutationRulesConfig / ForwardRulesConfig
// -----------------------------------------------------------------------------

/// Restricts which header mutations the external processor may apply.
///
/// Mirrors Envoy's `HeaderMutationRules`. When not configured, all
/// headers except pseudo-headers and `host` may be modified.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MutationRulesConfig {
    /// Headers the processor is allowed to mutate (allowlist).
    #[expect(dead_code, reason = "parsed for config compatibility; used in subsequent PRs")]
    #[serde(default)]
    allow: Vec<String>,

    /// Headers the processor is not allowed to mutate (denylist).
    #[expect(dead_code, reason = "parsed for config compatibility; used in subsequent PRs")]
    #[serde(default)]
    deny: Vec<String>,
}

/// Controls which headers are forwarded to the external processor.
///
/// Mirrors Envoy's `HeaderForwardingRules`. When not configured,
/// all headers are forwarded.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ForwardRulesConfig {
    /// Only forward headers matching these patterns.
    #[expect(dead_code, reason = "parsed for config compatibility; used in subsequent PRs")]
    #[serde(default)]
    allowed_headers: Vec<String>,

    /// Never forward headers matching these patterns.
    #[expect(dead_code, reason = "parsed for config compatibility; used in subsequent PRs")]
    #[serde(default)]
    disallowed_headers: Vec<String>,
}

// -----------------------------------------------------------------------------
// Validation
// -----------------------------------------------------------------------------

/// Reject config values for features not yet implemented.
///
/// Accepts the full config shape so that YAML is structurally valid.
/// Fields whose non-default values require unimplemented behaviour
/// produce a clear error rather than being silently ignored.
fn validate_config(cfg: &ExtProcConfig) -> Result<(), FilterError> {
    validate_core_fields(cfg)?;
    validate_processing_mode(cfg.processing_mode, cfg.endpoint_picker_protocol)?;
    validate_deferred_request_processing(cfg)?;
    validate_unsupported_features(cfg)
}

/// Validate the deferred request-processing prerequisites.
fn validate_deferred_request_processing(cfg: &ExtProcConfig) -> Result<(), FilterError> {
    if cfg.defer_request_processing && !cfg.processing_mode.request_body_mode.is_full_duplex() {
        return Err("ext_proc: defer_request_processing requires request_body_mode: full_duplex_streamed".into());
    }
    Ok(())
}

/// Reject configuration fields whose behavior is not implemented.
fn validate_unsupported_features(cfg: &ExtProcConfig) -> Result<(), FilterError> {
    if cfg.allow_mode_override {
        return Err("ext_proc: allow_mode_override is not yet supported".into());
    }
    if cfg.observability_mode {
        return Err("ext_proc: observability_mode is not yet supported".into());
    }
    if cfg.disable_immediate_response {
        return Err("ext_proc: disable_immediate_response is not yet supported".into());
    }
    if cfg.mutation_rules.is_some() {
        return Err("ext_proc: mutation_rules is not yet supported".into());
    }
    if cfg.forward_rules.is_some() {
        return Err("ext_proc: forward_rules is not yet supported".into());
    }
    if cfg.allow_content_length_header {
        return Err("ext_proc: allow_content_length_header is not yet supported".into());
    }
    if cfg.send_body_without_waiting_for_header_response {
        return Err("ext_proc: send_body_without_waiting_for_header_response is not yet supported".into());
    }
    if !cfg.allowed_override_modes.is_empty() {
        return Err("ext_proc: allowed_override_modes is not yet supported".into());
    }

    Ok(())
}

/// Validate core numeric fields.
#[expect(clippy::too_many_lines, reason = "sequential field validation")]
fn validate_core_fields(cfg: &ExtProcConfig) -> Result<(), FilterError> {
    if !(100..=599).contains(&cfg.status_on_error) {
        let code = cfg.status_on_error;
        return Err(
            format!("ext_proc: status_on_error {code} is not a valid HTTP status code (must be 100..=599)").into(),
        );
    }
    if cfg.message_timeout_ms == 0 {
        return Err("ext_proc: message_timeout_ms must be greater than 0".into());
    }
    if cfg.lifecycle_timeout_ms == 0 {
        return Err("ext_proc: lifecycle_timeout_ms must be greater than 0".into());
    }
    if cfg.lifecycle_timeout_ms > MAX_LIFECYCLE_TIMEOUT_MS {
        let ms = cfg.lifecycle_timeout_ms;
        return Err(
            format!("ext_proc: lifecycle_timeout_ms ({ms}) exceeds maximum ({MAX_LIFECYCLE_TIMEOUT_MS})").into(),
        );
    }
    if cfg.lifecycle_timeout_ms < cfg.message_timeout_ms {
        let lc = cfg.lifecycle_timeout_ms;
        let msg = cfg.message_timeout_ms;
        return Err(format!("ext_proc: lifecycle_timeout_ms ({lc}) must be >= message_timeout_ms ({msg})").into());
    }
    if let Some(max) = cfg.max_message_timeout_ms {
        if max == 0 {
            return Err("ext_proc: max_message_timeout_ms must be greater than 0".into());
        }
        if max < cfg.message_timeout_ms {
            let timeout = cfg.message_timeout_ms;
            return Err(
                format!("ext_proc: max_message_timeout_ms ({max}) must be >= message_timeout_ms ({timeout})").into(),
            );
        }
    }
    Ok(())
}

/// Reject unsupported [`ProcessingModeConfig`] values.
///
/// Accepts `request_body_mode: full_duplex_streamed` alongside the
/// existing `none` default. Other body modes (`streamed`, `buffered`,
/// `buffered_partial`) remain unsupported.
///
/// Request and response trailers remain unsupported because Pingora
/// has no request-trailer hooks in this integration path.
fn validate_processing_mode(pm: ProcessingModeConfig, endpoint_picker_protocol: bool) -> Result<(), FilterError> {
    if pm.request_header_mode == HeaderSendMode::Skip {
        return Err("ext_proc: request_header_mode 'skip' is not yet supported".into());
    }
    validate_request_body_mode(pm.request_body_mode)?;
    validate_response_lifecycle_profile(pm, endpoint_picker_protocol)?;
    validate_trailer_modes(pm)
}

/// Validate the supported request-body processing modes.
fn validate_request_body_mode(mode: BodySendMode) -> Result<(), FilterError> {
    if matches!(mode, BodySendMode::None | BodySendMode::FullDuplexStreamed) {
        return Ok(());
    }
    Err(
        format!("ext_proc: request_body_mode '{mode}' is not yet supported (only 'none' or 'full_duplex_streamed')")
            .into(),
    )
}

/// Validate the one complete response-lifecycle profile supported by this filter.
fn validate_response_lifecycle_profile(
    pm: ProcessingModeConfig,
    endpoint_picker_protocol: bool,
) -> Result<(), FilterError> {
    if !matches!(
        pm.response_body_mode,
        BodySendMode::None | BodySendMode::FullDuplexStreamed
    ) {
        let mode = pm.response_body_mode;
        return Err(format!(
            "ext_proc: response_body_mode '{mode}' is not yet supported (only 'none' or 'full_duplex_streamed')"
        )
        .into());
    }
    if pm.response_body_mode.is_full_duplex() && !pm.request_body_mode.is_full_duplex() {
        return Err(
            "ext_proc: response_body_mode 'full_duplex_streamed' requires request_body_mode 'full_duplex_streamed'"
                .into(),
        );
    }
    if pm.response_body_mode.is_full_duplex() && !endpoint_picker_protocol {
        return Err("ext_proc: response_body_mode 'full_duplex_streamed' requires endpoint_picker_protocol".into());
    }
    if pm.response_body_mode.is_full_duplex() && pm.response_header_mode != HeaderSendMode::Send {
        return Err("ext_proc: response_body_mode 'full_duplex_streamed' requires response_header_mode 'send'".into());
    }
    if endpoint_picker_protocol && !pm.response_body_mode.is_full_duplex() {
        return Err(
            "ext_proc: endpoint_picker_protocol requires request_body_mode and response_body_mode \
             'full_duplex_streamed' with response_header_mode 'send'"
                .into(),
        );
    }
    Ok(())
}

/// Validate the unsupported trailer processing modes.
fn validate_trailer_modes(pm: ProcessingModeConfig) -> Result<(), FilterError> {
    if pm.request_trailer_mode == HeaderSendMode::Send {
        return Err(
            "ext_proc: request_trailer_mode 'send' is not yet supported (Pingora has no request-trailer hooks)".into(),
        );
    }
    if pm.response_trailer_mode == HeaderSendMode::Send {
        return Err("ext_proc: response_trailer_mode 'send' is not yet supported".into());
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// ExtProcFilter
// -----------------------------------------------------------------------------

/// External processing filter using the Envoy `ext_proc` gRPC protocol.
///
/// Validates the target URI and config at construction time (fail-fast)
/// and builds a lazily-connecting gRPC channel.
///
/// # YAML configuration
///
/// ```yaml
/// filter: ext_proc
/// target: "http://127.0.0.1:50051"
/// message_timeout_ms: 200
/// status_on_error: 500
/// processing_mode:
///   request_header_mode: send
///   response_header_mode: send
///   request_body_mode: none
///   response_body_mode: none
/// ```
pub struct ExtProcFilter {
    /// Run the full-duplex request exchange at the filter's normal request hook.
    defer_request_processing: bool,

    /// Parsed gRPC endpoint for deferred channel construction.
    ///
    /// The channel is created lazily via [`channel`] on the first
    /// request, inside the Tokio runtime that will drive I/O.
    /// Constructing it eagerly in `from_config` would bind it to
    /// the pipeline-construction runtime, which may differ from
    /// the request-processing runtime (e.g. Pingora).
    ///
    /// [`channel`]: Self::channel
    endpoint: Endpoint,

    /// Lazily-initialized gRPC channel, created on first use
    /// inside the request-processing Tokio runtime.
    lazy_channel: std::sync::OnceLock<Channel>,

    /// Per-message timeout for gRPC calls.
    message_timeout: Duration,

    /// Upper bound for processor-requested timeout overrides.
    max_message_timeout: Option<Duration>,

    /// Best-effort timeout for trailing stream cleanup after the
    /// expected processor response has been consumed. Zero skips
    /// the drain entirely.
    deferred_close_timeout: Duration,

    /// Whether to enforce Endpoint Picker Protocol metadata semantics.
    endpoint_picker_protocol: bool,

    /// Bounded lifecycle timeout for coalesced drain at request
    /// body EOS. Separate from per-message timeout.
    lifecycle_timeout: Duration,

    /// How the request body is forwarded to the processor.
    request_body_mode: BodySendMode,

    /// How the response body is forwarded to the processor.
    response_body_mode: BodySendMode,

    /// Whether response headers are forwarded to the processor.
    response_header_mode: HeaderSendMode,

    /// HTTP status code returned on processor errors.
    status_on_error: u16,

    /// gRPC endpoint URI (retained for diagnostics).
    target: String,
}

impl std::fmt::Debug for ExtProcFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtProcFilter")
            .field("target", &self.target)
            .field("defer_request_processing", &self.defer_request_processing)
            .field("message_timeout", &self.message_timeout)
            .field("request_body_mode", &self.request_body_mode)
            .field("response_header_mode", &self.response_header_mode)
            .field("status_on_error", &self.status_on_error)
            .finish_non_exhaustive()
    }
}

impl ExtProcFilter {
    /// Create from parsed YAML config.
    ///
    /// Validates the target URI and all config fields at construction
    /// time. Unsupported non-default values are rejected with a clear
    /// error message.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is malformed, the
    /// target URI is invalid, or an unsupported feature is requested.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: ExtProcConfig = parse_filter_config("ext_proc", config)?;
        validate_config(&cfg)?;

        let target_uri: http::Uri = cfg.target.parse().map_err(|e| -> FilterError {
            let target = &cfg.target;
            format!("ext_proc: invalid target URI '{target}': {e}").into()
        })?;
        let endpoint = Channel::builder(target_uri);

        let message_timeout = Duration::from_millis(cfg.message_timeout_ms);

        Ok(Box::new(Self {
            defer_request_processing: cfg.defer_request_processing,
            deferred_close_timeout: Duration::from_millis(cfg.deferred_close_timeout_ms),
            endpoint_picker_protocol: cfg.endpoint_picker_protocol,
            endpoint,
            lazy_channel: std::sync::OnceLock::new(),
            lifecycle_timeout: Duration::from_millis(cfg.lifecycle_timeout_ms),
            max_message_timeout: cfg.max_message_timeout_ms.map(Duration::from_millis),
            message_timeout,
            request_body_mode: cfg.processing_mode.request_body_mode,
            response_body_mode: cfg.processing_mode.response_body_mode,
            response_header_mode: cfg.processing_mode.response_header_mode,
            status_on_error: cfg.status_on_error,
            target: cfg.target,
        }))
    }

    /// Convert a callout error into a rejection with [`status_on_error`].
    ///
    /// On success the action passes through unchanged. On error the
    /// processor failure is logged and a [`FilterAction::Reject`] is
    /// returned with the configured status code, matching Envoy's
    /// error-handling behaviour. Because the error is consumed here,
    /// the pipeline always sees `Ok(Reject(...))` - the pipeline-level
    /// `failure_mode` does not apply to `ext_proc` processor errors.
    ///
    /// [`status_on_error`]: ExtProcConfig::status_on_error
    fn call_or_reject(&self, result: Result<FilterAction, FilterError>) -> FilterAction {
        match result {
            Ok(action) => action,
            Err(e) => {
                tracing::warn!(
                    target = %self.target,
                    status = self.status_on_error,
                    error = %e,
                    "ext_proc: processor error, rejecting with status_on_error"
                );
                FilterAction::Reject(Rejection::status(self.status_on_error))
            },
        }
    }

    /// Get the gRPC channel, creating it lazily on first use.
    ///
    /// Uses [`OnceLock`] so initialization happens exactly once.
    /// `connect_lazy` defers the actual TCP/TLS handshake until
    /// the first gRPC call, so this method always returns a
    /// [`Channel`] without blocking.
    ///
    /// [`OnceLock`]: std::sync::OnceLock
    fn channel(&self) -> Channel {
        self.lazy_channel.get_or_init(|| self.endpoint.connect_lazy()).clone()
    }

    /// Convert an [`ExchangeError`] into a [`FilterError`].
    fn exchange_err(e: ExchangeError) -> FilterError {
        Box::new(e)
    }

    /// Build the [`ExchangeConfig`] for opening a duplex exchange.
    fn exchange_config(&self) -> ExchangeConfig {
        ExchangeConfig {
            message_timeout: self.message_timeout,
            max_message_timeout: self.max_message_timeout,
            request_body_mode: self.request_body_mode,
            response_body_mode: self.response_body_mode,
        }
    }

    /// Send one full-duplex message without allowing outbound backpressure to
    /// stall the proxy indefinitely.
    async fn send_with_timeout(
        exchange: &mut ExtProcExchange,
        request: processing_request::Request,
        timeout: Duration,
    ) -> Result<(), ExchangeError> {
        tokio::time::timeout(timeout, exchange.send(request))
            .await
            .map_err(|_elapsed| ExchangeError::Timeout)?
    }

    /// Best-effort trailing cleanup for non-lifecycle exchange paths.
    ///
    /// Calls `finish_sending()` then drains remaining server data
    /// within `deferred_close_timeout`. If the timeout is zero or
    /// the drain times out, the exchange is dropped without waiting.
    async fn bounded_cleanup(&self, exchange: &mut ExtProcExchange) {
        exchange.finish_sending();
        if self.deferred_close_timeout.is_zero() {
            return;
        }
        if tokio::time::timeout(self.deferred_close_timeout, exchange.drain_trailing())
            .await
            .is_err()
        {
            tracing::debug!(
                target = %self.target,
                "ext_proc: deferred close timeout during trailing drain"
            );
        }
    }

    /// Ensure the per-request exchange is open and request headers
    /// have been sent. Idempotent - returns immediately if headers
    /// were already sent.
    ///
    /// Stores [`ExtProcState`] in [`HttpFilterContext::filter_state`]
    /// so the exchange persists across `on_request` and
    /// `on_request_body` phases.
    fn ensure_exchange_and_send_headers(&self, ctx: &mut HttpFilterContext<'_>) -> Result<(), FilterError> {
        if ctx.get_filter_state::<ExtProcState>().is_some_and(|s| s.headers_sent) {
            return Ok(());
        }

        let state = self.open_duplex_exchange(mutations::request_to_proto_headers(ctx))?;
        ctx.insert_filter_state(state);
        Ok(())
    }

    /// Open the full-duplex exchange with its first request message queued.
    fn open_duplex_exchange(&self, headers: HttpHeaders) -> Result<ExtProcState, FilterError> {
        let headers_request = processing_request::Request::RequestHeaders(headers);

        let exchange =
            ExtProcExchange::open_with_request_headers(self.channel(), &self.exchange_config(), headers_request)
                .map_err(Self::exchange_err)?;

        Ok(ExtProcState {
            exchange_owner: ExchangeOwner::Request(exchange),
            headers_sent: true,
            request_phase_complete: false,
            body_replacement: None,
            response_bytes_reported: 0,
        })
    }

    /// Send the already buffered request in policy order. Use Core's completed
    /// body so the processor sees any upstream body edits made before this hook.
    async fn process_deferred_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if ctx
            .get_filter_state::<ExtProcState>()
            .is_some_and(|state| state.request_phase_complete)
        {
            return Ok(FilterAction::Continue);
        }

        let headers = mutations::prepare_deferred_request(ctx);
        let body = ctx.buffered_request_body.as_deref().ok_or_else(|| -> FilterError {
            "ext_proc: deferred request processing requires a buffered request body".into()
        })?;
        let mut state = self.open_duplex_exchange(headers)?;
        self.send_deferred_request_body(state.exchange_mut()?, body).await?;

        let finish_after_request = self.response_header_mode == HeaderSendMode::Skip;
        let action = self.drain_exchange_inner(&mut state, ctx, finish_after_request).await?;
        if matches!(action, FilterAction::Continue) {
            state.request_phase_complete = true;
            ctx.insert_filter_state(state);
        }
        Ok(action)
    }

    /// Send the buffered request body and its terminal marker to the processor.
    async fn send_deferred_request_body(&self, exchange: &mut ExtProcExchange, body: &[u8]) -> Result<(), FilterError> {
        for chunk in body.chunks(REQUEST_BODY_CHUNK_BYTES) {
            // The deferred body is split here, so each protobuf message needs
            // its own owned slice. Streaming hooks pass their `Bytes` directly.
            match exchange
                .send(request_body_message(Bytes::copy_from_slice(chunk), false))
                .await
            {
                // The request stream can close while an EPP rejection is still readable.
                Err(ExchangeError::SendFailed) => break,
                result => result.map_err(Self::exchange_err)?,
            }
        }
        self.finish_request_body(exchange).await.map_err(Self::exchange_err)
    }

    /// Send request headers and wait for the matching processor response.
    async fn process_request_headers_on_exchange(
        &self,
        ctx: &mut HttpFilterContext<'_>,
    ) -> Result<FilterAction, FilterError> {
        let mut state = self.open_and_send_request_headers(ctx).await?;
        let result = self.drain_header_response(&mut state, ctx).await;

        self.complete_request_header_processing(state, ctx, result).await
    }

    /// Open an exchange and send request headers as the first message.
    async fn open_and_send_request_headers(&self, ctx: &HttpFilterContext<'_>) -> Result<ExtProcState, FilterError> {
        let headers = mutations::request_to_proto_headers(ctx);
        let headers_request = processing_request::Request::RequestHeaders(headers);

        let mut state = ExtProcState {
            exchange_owner: ExchangeOwner::Request(ExtProcExchange::open(self.channel(), &self.exchange_config())),
            headers_sent: false,
            request_phase_complete: false,
            body_replacement: None,
            response_bytes_reported: 0,
        };
        tokio::time::timeout(self.message_timeout, state.exchange_mut()?.send(headers_request))
            .await
            .map_err(|_elapsed| -> FilterError { "ext_proc: message timeout during request headers".into() })?
            .map_err(Self::exchange_err)?;
        state.headers_sent = true;

        Ok(state)
    }

    /// Store, close, or fail the exchange after request-header processing.
    async fn complete_request_header_processing(
        &self,
        mut state: ExtProcState,
        ctx: &mut HttpFilterContext<'_>,
        result: Result<Option<FilterAction>, FilterError>,
    ) -> Result<FilterAction, FilterError> {
        match result {
            Ok(Some(action)) => {
                self.bounded_cleanup(state.exchange_mut()?).await;
                Ok(action)
            },
            Ok(None) if self.response_header_mode == HeaderSendMode::Send => {
                state.request_phase_complete = true;
                ctx.insert_filter_state(state);
                Ok(FilterAction::Continue)
            },
            Ok(None) => {
                state.request_phase_complete = true;
                self.bounded_cleanup(state.exchange_mut()?).await;
                Ok(FilterAction::Continue)
            },
            Err(e) => {
                state.exchange_mut()?.finish_sending();
                Err(e)
            },
        }
    }

    /// Drain the exchange after request body EOS: receive the
    /// deferred request-headers response, then all body responses.
    ///
    /// Applies header mutations from the headers response and
    /// coalesces streamed body response chunks into a single
    /// [`Bytes`] value that replaces `body`.
    ///
    /// Handles [`ImmediateResponse`] at any point by converting to
    /// [`FilterAction::Reject`].
    ///
    /// The exchange is temporarily removed from `filter_state` to
    /// satisfy the borrow checker - `receive()` needs `&mut exchange`
    /// while mutation helpers need `&mut ctx`. The exchange is
    /// reinserted before returning.
    ///
    /// [`ImmediateResponse`]: crate::proto::envoy::service::ext_proc::v3::ImmediateResponse
    async fn drain_exchange(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        // Take the exchange out of filter_state to avoid borrow
        // conflicts between `exchange.receive()` and `ctx` mutations.
        let mut state = ctx
            .remove_filter_state::<ExtProcState>()
            .ok_or_else(|| -> FilterError { "ext_proc: missing exchange state during drain".into() })?;

        let finish_after_request = self.response_header_mode == HeaderSendMode::Skip;
        let result = self.drain_exchange_inner(&mut state, ctx, finish_after_request).await;

        state.apply_body_replacement(body);

        if !finish_after_request && matches!(result, Ok(FilterAction::Continue)) {
            ctx.insert_filter_state(state);
        }

        result
    }

    /// Inner drain logic operating on an owned [`ExtProcState`].
    async fn drain_exchange_inner(
        &self,
        state: &mut ExtProcState,
        ctx: &mut HttpFilterContext<'_>,
        finish_after_request: bool,
    ) -> Result<FilterAction, FilterError> {
        if let Some(action) = self.drain_header_response(state, ctx).await? {
            let exchange = state.exchange_mut()?;
            exchange.finish_sending();
            exchange.drain_trailing().await;
            return Ok(action);
        }

        let result = self.drain_body_responses(state, ctx).await;
        if finish_after_request || !matches!(result, Ok(FilterAction::Continue)) {
            let exchange = state.exchange_mut()?;
            exchange.finish_sending();
            exchange.drain_trailing().await;
        } else {
            state.request_phase_complete = true;
        }
        result
    }

    /// Receive and apply the deferred request-headers response.
    ///
    /// Returns `Some(FilterAction)` for terminal events
    /// ([`ImmediateResponse`]), `None` to continue draining.
    ///
    /// [`ImmediateResponse`]: crate::proto::envoy::service::ext_proc::v3::ImmediateResponse
    async fn drain_header_response(
        &self,
        state: &mut ExtProcState,
        ctx: &mut HttpFilterContext<'_>,
    ) -> Result<Option<FilterAction>, FilterError> {
        let event = state.exchange_mut()?.receive().await.map_err(Self::exchange_err)?;

        match event {
            ExchangeEvent::RequestHeaders { response, metadata } => {
                if self.endpoint_picker_protocol {
                    validate_endpoint_picker_response(&response, metadata.as_ref())?;
                }
                apply_dynamic_metadata(metadata, ctx);
                if let Some(mutation) = response
                    .response
                    .as_ref()
                    .and_then(|common| common.header_mutation.as_ref())
                {
                    self.apply_full_duplex_request_mutation(mutation, ctx);
                }
                Ok(None)
            },
            ExchangeEvent::Immediate { response, metadata } => {
                apply_dynamic_metadata(metadata, ctx);
                Ok(Some(mutations::immediate_to_rejection(&response)))
            },
            other => Err(format!(
                "ext_proc: expected RequestHeaders or Immediate during drain, got {}",
                other.kind()
            )
            .into()),
        }
    }

    /// Receive body responses until EOS, coalescing chunks.
    #[expect(
        clippy::too_many_lines,
        reason = "body response loop with EOS and mutation extraction"
    )]
    async fn drain_body_responses(
        &self,
        state: &mut ExtProcState,
        ctx: &mut HttpFilterContext<'_>,
    ) -> Result<FilterAction, FilterError> {
        let mut coalesced = Vec::new();
        let mut has_body_mutation = false;
        let max_body_bytes = coalesced_body_limit(ctx);
        loop {
            let event = state.exchange_mut()?.receive().await.map_err(Self::exchange_err)?;
            match event {
                ExchangeEvent::RequestBody { response, metadata } => {
                    if self.endpoint_picker_protocol {
                        validate_endpoint_picker_body_response(&response, metadata.as_ref())?;
                    }
                    apply_dynamic_metadata(metadata, ctx);
                    if let Some(common) = &response.response
                        && let Some(mutation) = &common.header_mutation
                    {
                        self.apply_full_duplex_request_mutation(mutation, ctx);
                    }
                    if let Some((chunk, is_eos)) = extract_streamed_body(&response) {
                        has_body_mutation = true;
                        let new_len = coalesced.len().checked_add(chunk.len()).ok_or_else(|| -> FilterError {
                            "ext_proc: coalesced body mutation size overflow".into()
                        })?;
                        if new_len > max_body_bytes {
                            return Err(
                                format!("ext_proc: coalesced body mutation exceeds {max_body_bytes} bytes").into(),
                            );
                        }
                        coalesced.extend_from_slice(&chunk);
                        if is_eos {
                            break;
                        }
                    } else {
                        break;
                    }
                },
                ExchangeEvent::Immediate { response, metadata } => {
                    apply_dynamic_metadata(metadata, ctx);
                    return Ok(mutations::immediate_to_rejection(&response));
                },
                other => {
                    return Err(format!(
                        "ext_proc: expected RequestBody or Immediate during drain, got {}",
                        other.kind()
                    )
                    .into());
                },
            }
        }

        if has_body_mutation {
            state.body_replacement = Some(Bytes::from(coalesced));
            if self.defer_request_processing {
                ctx.request_header_mutations
                    .push(TrustedHeaderMutation::Remove(CONTENT_LENGTH));
            } else {
                mutations::begin_ordered_pre_read_mutations(ctx);
                ctx.request_headers_to_remove.push(CONTENT_LENGTH);
                ctx.pre_read_mutations
                    .push(TrustedHeaderMutation::Remove(CONTENT_LENGTH));
            }
        }
        Ok(FilterAction::Continue)
    }

    /// Write mutations into the queues for this exchange's request phase.
    fn apply_full_duplex_request_mutation(&self, mutation: &HeaderMutation, ctx: &mut HttpFilterContext<'_>) {
        if self.defer_request_processing {
            mutations::apply_deferred_request_header_mutation(mutation, ctx);
        } else {
            mutations::apply_request_header_mutation(mutation, ctx);
        }
    }

    /// Send the body terminator or allow a closed exchange to drain its reply.
    async fn finish_request_body(&self, exchange: &mut ExtProcExchange) -> Result<(), ExchangeError> {
        match exchange.send(request_body_message(Bytes::new(), true)).await {
            Err(ExchangeError::Closed) => {
                tracing::debug!(target = %self.target, "ext_proc: EOS body send skipped (exchange closed); proceeding to drain");
                Ok(())
            },
            Err(ExchangeError::SendFailed) => {
                tracing::warn!(target = %self.target, "ext_proc: EOS body send failed (channel closed); proceeding to drain");
                Ok(())
            },
            result => result,
        }
    }

    /// Send response headers on the existing exchange and apply the response.
    async fn process_response_headers_on_exchange(
        &self,
        ctx: &mut HttpFilterContext<'_>,
    ) -> Result<FilterAction, FilterError> {
        let mut state = ctx
            .remove_filter_state::<ExtProcState>()
            .ok_or_else(|| -> FilterError { "ext_proc: missing exchange state during response headers".into() })?;

        // No body hook follows such a response. A full-duplex processor is
        // told through the body event it is waiting for; any other mode has
        // only the headers to carry the end of the stream.
        let bodyless = response_has_no_body(ctx);
        let full_duplex = self.response_body_mode.is_full_duplex();
        let result = self
            .process_response_headers_inner(&mut state, ctx, bodyless && !full_duplex)
            .await;
        if matches!(result, Ok(FilterAction::Continue)) && full_duplex {
            if !state.is_released() {
                state = state.into_response_body_session(self.message_timeout)?;
                if bodyless {
                    return self.finish_bodyless_response(state, ctx).await;
                }
            }
            ctx.insert_filter_state(state);
        } else if result.is_ok() {
            if let Ok(exchange) = state.exchange_mut() {
                self.bounded_cleanup(exchange).await;
            }
        } else if let Ok(exchange) = state.exchange_mut() {
            exchange.finish_sending();
        }
        result
    }

    /// Complete response reporting for a response that has no body phase.
    ///
    /// llm-d records a normal completion for a chat request only on a
    /// terminal body event, so send the empty one the body hook would have
    /// sent. It is the sequence a processor sees when a response ends with an
    /// empty final frame.
    async fn finish_bodyless_response(
        &self,
        mut state: ExtProcState,
        ctx: &mut HttpFilterContext<'_>,
    ) -> Result<FilterAction, FilterError> {
        let terminal = HttpBody {
            body: Bytes::new(),
            end_of_stream: true,
        };
        let outcome = state
            .response_session_mut()?
            .report(terminal, true, self.message_timeout)
            .await?;
        // Reporting is over; a body hook that still runs must pass through.
        state.release_exchange();
        let result = response_body_outcome_action(outcome, ctx);
        if matches!(result, Ok(FilterAction::Continue)) {
            ctx.insert_filter_state(state);
        }
        result
    }

    /// Inner response-header processing using an owned [`ExtProcState`].
    ///
    /// Endpoint Picker Protocol bounds the send and matching response as one
    /// round trip because its full-duplex lifecycle has no internal receive
    /// deadline. General `ext_proc` retains Envoy timeout-override semantics.
    #[expect(clippy::too_many_lines, reason = "send + receive + classification match")]
    async fn process_response_headers_inner(
        &self,
        state: &mut ExtProcState,
        ctx: &mut HttpFilterContext<'_>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !state.request_phase_complete {
            return Err("ext_proc: response headers reached before request phase completed".into());
        }

        let headers = HttpHeaders {
            end_of_stream,
            ..mutations::response_to_proto_headers(ctx)
        };
        let metadata_context = self
            .endpoint_picker_protocol
            .then(|| served_endpoint_metadata(ctx))
            .transpose()?;
        let event = if self.endpoint_picker_protocol {
            // EPP keeps the exchange open for response-body accounting. Its
            // response-header exchange therefore has no internal active
            // processing deadline, so bound the complete round trip here.
            let exchange = state.exchange_mut()?;
            let result = tokio::time::timeout(self.message_timeout, async {
                match exchange
                    .send_with_metadata(processing_request::Request::ResponseHeaders(headers), metadata_context)
                    .await
                {
                    Ok(()) | Err(ExchangeError::SendFailed) => exchange.receive().await,
                    Err(error) => Err(error),
                }
            })
            .await
            .map_err(|_elapsed| -> FilterError { "ext_proc: message timeout processing response headers".into() })?;

            match result {
                Ok(event) => event,
                Err(ExchangeError::EmptyStream) => {
                    // A processor may make a valid destination selection, finish
                    // request processing, then cleanly close because it does not
                    // need response accounting. Preserve the upstream response;
                    // a gRPC status error or a close before request completion
                    // still reaches the regular fail-closed path.
                    state.release_exchange();
                    tracing::debug!(
                        target = %self.target,
                        "ext_proc: EPP closed cleanly after request processing; skipping response reporting"
                    );
                    return Ok(FilterAction::Continue);
                },
                Err(error) => return Err(Self::exchange_err(error)),
            }
        } else {
            // Preserve Envoy timeout-override handling for the general
            // ext_proc compatibility path. Non-full-duplex exchanges carry
            // their active-processing deadline inside `receive()`.
            tokio::time::timeout(
                self.message_timeout,
                state
                    .exchange_mut()?
                    .send_with_metadata(processing_request::Request::ResponseHeaders(headers), metadata_context),
            )
            .await
            .map_err(|_elapsed| -> FilterError { "ext_proc: message timeout sending response headers".into() })?
            .map_err(Self::exchange_err)?;
            state.exchange_mut()?.receive().await.map_err(Self::exchange_err)?
        };
        match event {
            ExchangeEvent::ResponseHeaders { response, metadata } => {
                apply_dynamic_metadata(metadata, ctx);
                if self.endpoint_picker_protocol {
                    mutations::apply_endpoint_picker_headers_response(&response, ctx, Phase::Response);
                } else {
                    mutations::apply_headers_response(&response, ctx, Phase::Response);
                }
                Ok(FilterAction::Continue)
            },
            ExchangeEvent::Immediate { response, metadata } => {
                apply_dynamic_metadata(metadata, ctx);
                Ok(mutations::immediate_to_rejection(&response))
            },
            other => Err(format!(
                "ext_proc: expected ResponseHeaders or Immediate during response, got {}",
                other.kind()
            )
            .into()),
        }
    }

    /// Report one streamed response chunk to EPP through the shared session.
    ///
    /// The Praxis response-body hook is currently synchronous, so
    /// [`HttpFilter::on_response_body`] bridges to this method with
    /// `block_in_place`. Keep the asynchronous gRPC exchange here so the
    /// bridge can be replaced by the generic async response hook tracked by
    /// `praxis#1105` when it becomes available. The session drains EPP output
    /// continuously, while only the terminal event waits for EPP completion.
    async fn report_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        let mut state = ctx
            .remove_filter_state::<ExtProcState>()
            .ok_or_else(|| -> FilterError { "ext_proc: missing exchange state during response body".into() })?;
        let chunk = body.clone().unwrap_or_default();
        let event = HttpBody {
            body: if end_of_stream && matches!(ctx.response_body_mode, BodyMode::StreamBuffer { .. }) {
                state.unreported_worker_bytes(&chunk, ctx.response_body_bytes)
            } else {
                state.response_bytes_reported = state.response_bytes_reported.saturating_add(chunk.len());
                chunk
            },
            end_of_stream,
        };
        let outcome = state
            .response_session_mut()?
            .report(event, end_of_stream, self.message_timeout)
            .await?;
        if matches!(outcome, ResponseBodyOutcome::Released) {
            state.release_exchange();
        }
        let result = response_body_outcome_action(outcome, ctx);

        finish_response_body(state, ctx, result, end_of_stream)
    }
}

/// Whether the upstream sent an interim head ahead of its final response.
///
/// The response hook runs for every head, so `103 Early Hints` arrives before
/// the response the processor is waiting to see. `101` is final: it ends the
/// HTTP exchange.
fn is_interim_response(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.response_header.as_ref().is_some_and(|response| {
        response.status.is_informational() && response.status != http::StatusCode::SWITCHING_PROTOCOLS
    })
}

/// Whether the response is delivered without a body phase.
///
/// That covers the statuses and methods that never carry a body and a
/// response that declares an empty one.
fn response_has_no_body(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.response_header.as_ref().is_some_and(|response| {
        praxis_filter::bodyless_response(response.status, &ctx.request.method)
            || (!response.headers.contains_key(http::header::TRANSFER_ENCODING)
                && declares_empty_body(&response.headers))
    })
}

/// Whether `Content-Length` declares a zero-length body.
///
/// The value is `1*DIGIT`, and a repeated or comma-joined field is valid when
/// every member is the same number (RFC 9110 section 8.6), so `00` and `0, 0`
/// declare an empty body just as `0` does.
fn declares_empty_body(headers: &http::HeaderMap) -> bool {
    let mut lengths = headers
        .get_all(CONTENT_LENGTH)
        .iter()
        .flat_map(|value| value.as_bytes().split(|byte| *byte == b','))
        .map(<[u8]>::trim_ascii)
        .peekable();
    lengths.peek().is_some() && lengths.all(|length| !length.is_empty() && length.iter().all(|digit| *digit == b'0'))
}

/// Convert a completed response-body session outcome into a filter action.
fn response_body_outcome_action(
    outcome: ResponseBodyOutcome,
    ctx: &mut HttpFilterContext<'_>,
) -> Result<FilterAction, FilterError> {
    match outcome {
        ResponseBodyOutcome::Continue | ResponseBodyOutcome::Released => Ok(FilterAction::Continue),
        ResponseBodyOutcome::Immediate { response, metadata } => {
            apply_dynamic_metadata(metadata, ctx);
            Ok(mutations::immediate_to_rejection(&response))
        },
        ResponseBodyOutcome::Error(message) => Err(message.into()),
    }
}

/// Store or close the exchange after processing one response-body event.
fn finish_response_body(
    state: ExtProcState,
    ctx: &mut HttpFilterContext<'_>,
    result: Result<FilterAction, FilterError>,
    end_of_stream: bool,
) -> Result<FilterAction, FilterError> {
    if !end_of_stream && matches!(&result, Ok(FilterAction::Continue)) {
        ctx.insert_filter_state(state);
    }
    result
}

/// Resolve the maximum bytes allowed for coalesced processor body
/// mutations in this request.
fn coalesced_body_limit(ctx: &HttpFilterContext<'_>) -> usize {
    match ctx.request_body_mode {
        BodyMode::StreamBuffer { max_bytes } => {
            max_bytes.map_or(MAX_COALESCED_BODY_BYTES, |limit| limit.min(MAX_COALESCED_BODY_BYTES))
        },
        BodyMode::SizeLimit { max_bytes } => max_bytes.min(MAX_COALESCED_BODY_BYTES),
        _ => MAX_COALESCED_BODY_BYTES,
    }
}

// -----------------------------------------------------------------------------
// ExtProcState
// -----------------------------------------------------------------------------

/// The result produced by the response-body reporting session.
enum ResponseBodyOutcome {
    /// EPP completed its response-body lifecycle.
    Continue,

    /// EPP closed cleanly and released Praxis from further response reporting.
    Released,

    /// EPP rejected the request after response headers were committed.
    Immediate {
        /// EPP's immediate response.
        response: Box<ImmediateResponse>,
        /// EPP metadata associated with the response.
        metadata: Option<prost_wkt_types::Struct>,
    },

    /// The reporting session could not complete.
    Error(String),
}

/// Owns the asynchronous EPP response-body reporting task for one request.
struct ResponseBodySession {
    /// Bounded channel carrying response chunks to the EPP task.
    chunks: TokioMpsc::Sender<HttpBody>,
    /// The task's only terminal outcome channel.
    outcome: Option<TokioOneshot::Receiver<ResponseBodyOutcome>>,
}

/// Result of waiting for bounded response-body queue capacity.
enum QueueWait {
    /// The body event entered the queue.
    Sent,
    /// The reporting task dropped the queue receiver.
    Closed,
    /// EPP completed the session while the queue was full.
    Outcome(Result<ResponseBodyOutcome, TokioOneshot::error::RecvError>),
    /// Bounded backpressure elapsed before either event completed.
    TimedOut,
    /// The session had already consumed its only outcome receiver.
    Completed,
}

impl ResponseBodySession {
    /// Start an EPP task that sends body events and drains all EPP replies.
    fn start(exchange: ExtProcExchange, message_timeout: Duration) -> Self {
        let (chunks, receiver) = TokioMpsc::channel(RESPONSE_BODY_REPORT_QUEUE_CAPACITY);
        let (outcome_sender, outcome) = TokioOneshot::channel();
        tokio::spawn(run_response_body_session(
            exchange,
            receiver,
            outcome_sender,
            message_timeout,
        ));
        Self {
            chunks,
            outcome: Some(outcome),
        }
    }

    /// Enqueue one body event and await EPP only for the terminal event.
    async fn report(
        &mut self,
        body: HttpBody,
        end_of_stream: bool,
        message_timeout: Duration,
    ) -> Result<ResponseBodyOutcome, FilterError> {
        if let Some(outcome) = self.take_ready_outcome()? {
            return Ok(outcome);
        }

        if end_of_stream {
            return self.finish(body, message_timeout).await;
        }

        if let Some(outcome) = self
            .enqueue(body, message_timeout, "ext_proc: message timeout queuing response body")
            .await?
        {
            return Ok(outcome);
        }
        Ok(self.take_ready_outcome()?.unwrap_or(ResponseBodyOutcome::Continue))
    }

    /// Send the terminal body event and await EPP's terminal result.
    async fn finish(&mut self, body: HttpBody, message_timeout: Duration) -> Result<ResponseBodyOutcome, FilterError> {
        if let Some(outcome) = self
            .enqueue(
                body,
                message_timeout,
                "ext_proc: message timeout queuing response body EOS",
            )
            .await?
        {
            return Ok(outcome);
        }
        self.await_outcome(message_timeout).await
    }

    /// Queue one body event, waiting only when bounded backpressure is active.
    async fn enqueue(
        &mut self,
        body: HttpBody,
        message_timeout: Duration,
        timeout_message: &'static str,
    ) -> Result<Option<ResponseBodyOutcome>, FilterError> {
        match self.chunks.try_send(body) {
            Ok(()) => Ok(None),
            Err(TokioMpsc::error::TrySendError::Full(body)) => {
                match self.wait_for_queue_or_outcome(body, message_timeout).await {
                    QueueWait::Sent => Ok(None),
                    QueueWait::Closed => self.ready_outcome_or_error("ext_proc: response-body session closed"),
                    QueueWait::Outcome(Ok(outcome)) => {
                        self.outcome = None;
                        Ok(Some(outcome))
                    },
                    QueueWait::Outcome(Err(_closed)) => {
                        self.outcome = None;
                        Err("ext_proc: response-body session closed before EPP completion".into())
                    },
                    QueueWait::TimedOut => self.ready_outcome_or_error(timeout_message),
                    QueueWait::Completed => {
                        Err("ext_proc: response-body session completed before EPP completion".into())
                    },
                }
            },
            Err(TokioMpsc::error::TrySendError::Closed(_body)) => {
                self.ready_outcome_or_error("ext_proc: response-body session closed")
            },
        }
    }

    /// Wait for bounded queue capacity or a terminal EPP outcome.
    async fn wait_for_queue_or_outcome(&mut self, body: HttpBody, message_timeout: Duration) -> QueueWait {
        let Some(outcome) = self.outcome.as_mut() else {
            return QueueWait::Completed;
        };
        let chunks = &self.chunks;
        match tokio::time::timeout(message_timeout, async {
            tokio::select! {
                sent = chunks.send(body) => {
                    if sent.is_ok() { QueueWait::Sent } else { QueueWait::Closed }
                },
                outcome = outcome => QueueWait::Outcome(outcome),
            }
        })
        .await
        {
            Ok(result) => result,
            Err(_elapsed) => QueueWait::TimedOut,
        }
    }

    /// Return a concurrent EPP outcome before falling back to a queue error.
    fn ready_outcome_or_error(&mut self, fallback: &'static str) -> Result<Option<ResponseBodyOutcome>, FilterError> {
        if let Some(outcome) = self.take_ready_outcome()? {
            return Ok(Some(outcome));
        }
        Err(fallback.into())
    }

    /// Observe an outcome that completed before the next body event.
    fn take_ready_outcome(&mut self) -> Result<Option<ResponseBodyOutcome>, FilterError> {
        let Some(receiver) = &mut self.outcome else {
            return Ok(None);
        };
        match receiver.try_recv() {
            Ok(outcome) => {
                self.outcome = None;
                Ok(Some(outcome))
            },
            Err(TokioOneshot::error::TryRecvError::Empty) => Ok(None),
            Err(TokioOneshot::error::TryRecvError::Closed) => {
                self.outcome = None;
                Err("ext_proc: response-body session closed before EPP completion".into())
            },
        }
    }

    /// Await the one terminal result after Praxis has sent EOS.
    async fn await_outcome(&mut self, message_timeout: Duration) -> Result<ResponseBodyOutcome, FilterError> {
        let receiver = self.outcome.take().ok_or_else(|| -> FilterError {
            "ext_proc: response-body session completed before EPP completion".into()
        })?;
        tokio::time::timeout(message_timeout, receiver)
            .await
            .map_err(|_elapsed| -> FilterError { "ext_proc: message timeout processing response body EOS".into() })?
            .map_err(|_closed| -> FilterError { "ext_proc: response-body session closed before EPP completion".into() })
    }
}

/// Run the full-duplex EPP response-body exchange for one HTTP response.
#[expect(clippy::too_many_lines, reason = "handles session lifecycle outcomes inline")]
async fn run_response_body_session(
    mut exchange: ExtProcExchange,
    mut chunks: TokioMpsc::Receiver<HttpBody>,
    mut outcome: TokioOneshot::Sender<ResponseBodyOutcome>,
    message_timeout: Duration,
) {
    let mut sent_eos = false;
    loop {
        tokio::select! {
            biased;
            _ = outcome.closed() => {
                exchange.finish_sending();
                return;
            },
            event = exchange.receive() => if let Some(result) = response_body_event_outcome(event, sent_eos) {
                drop(outcome.send(result));
                return;
            },
            body = chunks.recv(), if !sent_eos => if let Some(body) = body {
                let body_ends_stream = body.end_of_stream;
                match send_response_body_event(&mut exchange, body, sent_eos, message_timeout).await {
                    Ok(Some(result)) => {
                        exchange.finish_sending();
                        drop(outcome.send(result));
                        return;
                    },
                    Ok(None) => sent_eos = body_ends_stream,
                    Err(error) => {
                        drop(outcome.send(ResponseBodyOutcome::Error(error)));
                        return;
                    },
                }
            } else {
                exchange.finish_sending();
                drop(outcome.send(ResponseBodyOutcome::Error("ext_proc: response-body session ended before EOS".to_owned())));
                return;
            },
        }
    }
}

/// Handle one EPP response-body event, returning whether the session is done.
fn response_body_event_outcome(
    event: Result<ExchangeEvent, ExchangeError>,
    sent_eos: bool,
) -> Option<ResponseBodyOutcome> {
    match event {
        Ok(ExchangeEvent::ResponseBody { response, .. }) if response_body_eos(&response) => Some(if sent_eos {
            ResponseBodyOutcome::Continue
        } else {
            ResponseBodyOutcome::Error("ext_proc: EPP completed response body before Praxis sent EOS".to_owned())
        }),
        Ok(ExchangeEvent::ResponseBody { .. }) => None,
        Ok(ExchangeEvent::Immediate { response, metadata }) => Some(ResponseBodyOutcome::Immediate {
            response: Box::new(response),
            metadata,
        }),
        Ok(other) => Some(ResponseBodyOutcome::Error(format!(
            "ext_proc: expected ResponseBody or Immediate during response body, got {}",
            other.kind()
        ))),
        Err(ExchangeError::EmptyStream) => Some(ResponseBodyOutcome::Released),
        Err(error) => Some(ResponseBodyOutcome::Error(format!("ext_proc: {error}"))),
    }
}

/// Send one response-body message without allowing unbounded EPP backpressure.
async fn send_response_body_event(
    exchange: &mut ExtProcExchange,
    body: HttpBody,
    sent_eos: bool,
    message_timeout: Duration,
) -> Result<Option<ResponseBodyOutcome>, String> {
    let prepared = exchange
        .prepare_established_send(processing_request::Request::ResponseBody(body))
        .map_err(|error| format!("ext_proc: {error}"))?;
    let deadline = response_body_deadline(message_timeout)?;
    let reserve = prepared.reserve();
    tokio::pin!(reserve);

    loop {
        tokio::select! {
            biased;
            event = exchange.receive() => {
                if let Some(outcome) = response_body_event_outcome(event, sent_eos) {
                    return Ok(Some(outcome));
                }
            },
            reserved = &mut reserve => if let Ok(reserved) = reserved {
                exchange.commit_prepared_send(reserved).map_err(|error| format!("ext_proc: {error}"))?;
                return Ok(None);
            } else {
                // The peer stopped accepting request messages, but may
                // still send a terminal response on the open receive half.
                exchange.finish_sending();
                return receive_terminal_response_body_outcome(exchange, sent_eos, deadline).await.map(Some);
            },
            _ = tokio::time::sleep_until(deadline) => {
                return Err("ext_proc: message timeout awaiting terminal response".to_owned());
            },
        }
    }
}

/// Build the response-body deadline without panicking on an extreme timeout.
fn response_body_deadline(message_timeout: Duration) -> Result<tokio::time::Instant, String> {
    tokio::time::Instant::now()
        .checked_add(message_timeout)
        .ok_or_else(|| ExchangeError::DeadlineOverflow.to_string())
}

/// Receive the terminal EPP result after the outbound half has closed.
async fn receive_terminal_response_body_outcome(
    exchange: &mut ExtProcExchange,
    sent_eos: bool,
    deadline: tokio::time::Instant,
) -> Result<ResponseBodyOutcome, String> {
    loop {
        tokio::select! {
            biased;
            event = exchange.receive() => {
                if let Some(outcome) = response_body_event_outcome(event, sent_eos) {
                    return Ok(outcome);
                }
            },
            _ = tokio::time::sleep_until(deadline) => {
                return Err("ext_proc: message timeout sending response body".to_owned());
            },
        }
    }
}


/// Whether a body reply explicitly completes the full-duplex EPP lifecycle.
fn response_body_eos(response: &BodyResponse) -> bool {
    response
        .response
        .as_ref()
        .and_then(|common| common.body_mutation.as_ref())
        .and_then(|mutation| match &mutation.mutation {
            Some(body_mutation::Mutation::StreamedResponse(streamed)) => Some(streamed.end_of_stream),
            Some(_) | None => None,
        })
        .unwrap_or(false)
}

/// The unique owner of the EPP exchange for each lifecycle phase.
enum ExchangeOwner {
    /// The request and response-header phases own the gRPC exchange directly.
    Request(ExtProcExchange),
    /// The response-body session owns the gRPC exchange after response headers.
    ResponseBody(ResponseBodySession),
    /// EPP closed cleanly after a valid destination selection.
    Released,
}

/// Per-request state stored in [`HttpFilterContext::filter_state`].
///
/// Tracks the persistent duplex exchange and whether request
/// headers have been sent to the processor.
struct ExtProcState {
    /// The sole owner of the exchange for this lifecycle phase.
    exchange_owner: ExchangeOwner,

    /// Whether request headers have been committed to the exchange.
    headers_sent: bool,

    /// Whether request-phase processor responses have been consumed.
    request_phase_complete: bool,
    /// Replacement returned by EPP. An empty buffer means remove the body.
    body_replacement: Option<Bytes>,

    /// Response-body bytes already reported to EPP.
    response_bytes_reported: usize,
}

impl ExtProcState {
    /// Access the exchange while it is still owned by the request phase.
    fn exchange_mut(&mut self) -> Result<&mut ExtProcExchange, FilterError> {
        match &mut self.exchange_owner {
            ExchangeOwner::Request(exchange) => Ok(exchange),
            ExchangeOwner::ResponseBody(_) => Err("ext_proc: exchange is owned by response-body session".into()),
            ExchangeOwner::Released => Err("ext_proc: EPP response reporting was released".into()),
        }
    }

    /// Access the response-body session after it takes ownership of the exchange.
    fn response_session_mut(&mut self) -> Result<&mut ResponseBodySession, FilterError> {
        match &mut self.exchange_owner {
            ExchangeOwner::Request(_) => Err("ext_proc: response-body session has not started".into()),
            ExchangeOwner::ResponseBody(session) => Ok(session),
            ExchangeOwner::Released => Err("ext_proc: EPP response reporting was released".into()),
        }
    }

    /// Drop the exchange or reporting task after EPP cleanly releases it.
    fn release_exchange(&mut self) {
        self.exchange_owner = ExchangeOwner::Released;
    }

    /// Whether EPP has cleanly opted out of further response reporting.
    fn is_released(&self) -> bool {
        matches!(self.exchange_owner, ExchangeOwner::Released)
    }

    /// Transfer exchange ownership to the response-body reporting task.
    fn into_response_body_session(mut self, message_timeout: Duration) -> Result<Self, FilterError> {
        let previous = std::mem::replace(&mut self.exchange_owner, ExchangeOwner::Released);
        let ExchangeOwner::Request(exchange) = previous else {
            self.exchange_owner = previous;
            return Err("ext_proc: response-body session already owns exchange".into());
        };
        self.exchange_owner = ExchangeOwner::ResponseBody(ResponseBodySession::start(exchange, message_timeout));
        Ok(self)
    }

    /// Return the worker bytes EPP has not seen when a buffered response ends.
    ///
    /// While another filter buffers the response, each chunk is shown as the
    /// worker sent it and reported then. The terminal event instead carries
    /// the whole buffer, which filters that ran earlier in the response path
    /// may have rewritten, so its contents cannot be assumed to start with the
    /// reported bytes. `worker_bytes` is the pipeline's count of what the
    /// worker sent, taken before any filter ran.
    ///
    /// Only bytes that arrived together with end of stream are still owed.
    /// They can be recovered only from a buffer that kept the worker's length;
    /// a rewritten one no longer holds them.
    fn unreported_worker_bytes(&self, buffer: &Bytes, worker_bytes: u64) -> Bytes {
        let reported = self.response_bytes_reported;
        let worker_bytes = usize::try_from(worker_bytes).unwrap_or(usize::MAX);
        if worker_bytes <= reported {
            return Bytes::new();
        }
        if buffer.len() == worker_bytes {
            return buffer.slice(reported..);
        }
        tracing::warn!(
            unreported_bytes = worker_bytes - reported,
            "ext_proc: a filter rewrote the buffered response before its last worker bytes reached EPP"
        );
        Bytes::new()
    }

    /// Move an EPP replacement into the body that will be forwarded.
    fn apply_body_replacement(&mut self, body: &mut Option<Bytes>) {
        if let Some(replacement) = self.body_replacement.take() {
            *body = (!replacement.is_empty()).then_some(replacement);
        }
    }
}

/// Build one outbound body message from an owned protobuf body buffer.
fn request_body_message(body: Bytes, end_of_stream: bool) -> processing_request::Request {
    processing_request::Request::RequestBody(HttpBody { body, end_of_stream })
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Apply `dynamic_metadata` from a processor response to the filter
/// context's structured metadata under the `ext_proc` namespace.
fn apply_dynamic_metadata(metadata: Option<prost_wkt_types::Struct>, ctx: &mut HttpFilterContext<'_>) {
    if let Some(md) = metadata {
        for (key, value) in md.fields {
            let json_value = proto_value_to_json(&value);
            ctx.set_structured_metadata("ext_proc", &key, json_value);
        }
    }
}

/// Verify that an Endpoint Picker Protocol response reports one consistent
/// destination through both its header mutation and dynamic metadata.
fn validate_endpoint_picker_response(
    response: &HeadersResponse,
    metadata: Option<&prost_wkt_types::Struct>,
) -> Result<(), FilterError> {
    let header_value = endpoint_from_header_mutation(response)?;
    let metadata_value = endpoint_from_dynamic_metadata(metadata)?;
    if header_value != metadata_value {
        return Err("ext_proc: endpoint picker destination header and metadata disagree".into());
    }
    Ok(())
}

/// Reject request-body replies that try to alter an already validated EPP pick.
///
/// The EPP selection is defined solely by the matching destination header and
/// envoy.lb metadata on the request-headers response. Later body replies may
/// still mutate unrelated request headers or the body, but they cannot replace
/// or remove either part of that selection.
fn validate_endpoint_picker_body_response(
    response: &BodyResponse,
    metadata: Option<&prost_wkt_types::Struct>,
) -> Result<(), FilterError> {
    let mutates_destination = response
        .response
        .as_ref()
        .and_then(|common| common.header_mutation.as_ref())
        .is_some_and(|mutation| {
            mutation
                .set_headers
                .iter()
                .filter_map(|option| option.header.as_ref())
                .any(|header| header.key.eq_ignore_ascii_case(DESTINATION_ENDPOINT_HEADER))
                || mutation
                    .remove_headers
                    .iter()
                    .any(|header| header.eq_ignore_ascii_case(DESTINATION_ENDPOINT_HEADER))
        });
    if mutates_destination {
        return Err("ext_proc: endpoint picker request-body response must not mutate the destination header".into());
    }

    if metadata.is_some_and(|metadata| metadata.fields.contains_key(ENDPOINT_PICKER_METADATA_NAMESPACE)) {
        return Err("ext_proc: endpoint picker request-body response must not set envoy.lb metadata".into());
    }

    Ok(())
}

/// Extract the sole endpoint-picker destination from a header mutation.
fn endpoint_from_header_mutation(response: &HeadersResponse) -> Result<&str, FilterError> {
    let mutation = response
        .response
        .as_ref()
        .and_then(|common| common.header_mutation.as_ref())
        .ok_or_else(|| -> FilterError { "ext_proc: endpoint picker response is missing destination header".into() })?;
    let header = sole_destination_header(mutation)?;
    let value = if header.raw_value.is_empty() {
        header.value.as_str()
    } else {
        std::str::from_utf8(&header.raw_value).map_err(|_error| -> FilterError {
            "ext_proc: endpoint picker destination header is not valid UTF-8".into()
        })?
    };
    if value.is_empty() {
        return Err("ext_proc: endpoint picker destination header is empty".into());
    }
    // A value that cannot be installed as a header would be dropped after its
    // metadata was already published.
    if http::HeaderValue::from_str(value).is_err() {
        return Err("ext_proc: endpoint picker destination is not a valid header value".into());
    }
    Ok(value)
}

/// Find the one destination header that an EPP reply sets unconditionally.
fn sole_destination_header(mutation: &HeaderMutation) -> Result<&HeaderValue, FilterError> {
    let mut destinations = mutation
        .set_headers
        .iter()
        .filter_map(|option| option.header.as_ref().map(|header| (option, header)))
        .filter(|(_option, header)| header.key.eq_ignore_ascii_case(DESTINATION_ENDPOINT_HEADER));
    let (Some((option, header)), None) = (destinations.next(), destinations.next()) else {
        return Err("ext_proc: endpoint picker response must set exactly one destination header".into());
    };
    // Conditional actions depend on headers already present, so the validated
    // pick might never be published. llm-d sends the default (append) action.
    if matches!(
        mutations::resolve_append_action(option),
        HeaderAppendAction::OverwriteIfExists | HeaderAppendAction::AddIfAbsent
    ) {
        return Err("ext_proc: endpoint picker destination header must be set unconditionally".into());
    }
    Ok(header)
}

/// Extract the destination endpoint from Endpoint Picker dynamic metadata.
fn endpoint_from_dynamic_metadata(metadata: Option<&prost_wkt_types::Struct>) -> Result<&str, FilterError> {
    let namespace = metadata
        .and_then(|values| values.fields.get(ENDPOINT_PICKER_METADATA_NAMESPACE))
        .and_then(|value| match &value.kind {
            Some(prost_wkt_types::value::Kind::StructValue(namespace)) => Some(namespace),
            Some(_) | None => None,
        })
        .ok_or_else(|| -> FilterError { "ext_proc: endpoint picker response is missing envoy.lb metadata".into() })?;
    let value = namespace
        .fields
        .get(DESTINATION_ENDPOINT_HEADER)
        .and_then(|value| match &value.kind {
            Some(prost_wkt_types::value::Kind::StringValue(endpoint)) if !endpoint.is_empty() => Some(endpoint),
            Some(_) | None => None,
        })
        .ok_or_else(|| -> FilterError {
            "ext_proc: endpoint picker metadata is missing destination endpoint".into()
        })?;
    Ok(value)
}

/// Build the protocol metadata which tells the EPP which selected endpoint
/// actually served this response.
fn served_endpoint_metadata(ctx: &HttpFilterContext<'_>) -> Result<Metadata, FilterError> {
    let endpoint = ctx
        .upstream
        .as_ref()
        .ok_or_else(|| -> FilterError { "ext_proc: endpoint picker response has no selected upstream".into() })?;
    let mut values = std::collections::HashMap::new();
    values.insert(
        SERVED_ENDPOINT_METADATA_KEY.to_owned(),
        prost_wkt_types::Value {
            kind: Some(prost_wkt_types::value::Kind::StringValue(endpoint.address.to_string())),
        },
    );
    let mut filter_metadata = std::collections::HashMap::new();
    filter_metadata.insert(
        ENDPOINT_PICKER_METADATA_NAMESPACE.to_owned(),
        prost_wkt_types::Struct { fields: values },
    );
    Ok(Metadata { filter_metadata })
}

/// Convert a protobuf [`Value`] to a [`serde_json::Value`].
///
/// [`Value`]: prost_wkt_types::Value
pub(crate) fn proto_value_to_json(value: &prost_wkt_types::Value) -> serde_json::Value {
    match &value.kind {
        Some(prost_wkt_types::value::Kind::NumberValue(n)) => {
            serde_json::Number::from_f64(*n).map_or(serde_json::Value::Null, serde_json::Value::Number)
        },
        Some(prost_wkt_types::value::Kind::StringValue(s)) => serde_json::Value::String(s.clone()),
        Some(prost_wkt_types::value::Kind::BoolValue(b)) => serde_json::Value::Bool(*b),
        Some(prost_wkt_types::value::Kind::StructValue(s)) => {
            let map: serde_json::Map<String, serde_json::Value> = s
                .fields
                .iter()
                .map(|(k, v)| (k.clone(), proto_value_to_json(v)))
                .collect();
            serde_json::Value::Object(map)
        },
        Some(prost_wkt_types::value::Kind::ListValue(l)) => {
            let arr: Vec<serde_json::Value> = l.values.iter().map(proto_value_to_json).collect();
            serde_json::Value::Array(arr)
        },
        Some(prost_wkt_types::value::Kind::NullValue(_)) | None => serde_json::Value::Null,
    }
}

/// Extract the body bytes and EOS flag from a
/// [`BodyResponse`] containing a [`StreamedBodyResponse`].
///
/// Returns `None` when no body mutation is present - the caller
/// must preserve the original body. Returns `Some((bytes, eos))`
/// when a streamed body replacement is provided.
///
/// [`BodyResponse`]: crate::proto::envoy::service::ext_proc::v3::BodyResponse
/// [`StreamedBodyResponse`]: crate::proto::envoy::service::ext_proc::v3::StreamedBodyResponse
fn extract_streamed_body(response: &BodyResponse) -> Option<(Vec<u8>, bool)> {
    let bm = response.response.as_ref()?.body_mutation.as_ref()?;
    match &bm.mutation {
        Some(body_mutation::Mutation::StreamedResponse(sr)) => Some((sr.body.clone(), sr.end_of_stream)),
        _ => None,
    }
}

#[async_trait]
#[expect(
    clippy::too_many_lines,
    reason = "HttpFilter trait requires all hooks in one impl block"
)]
impl HttpFilter for ExtProcFilter {
    fn name(&self) -> &'static str {
        "ext_proc"
    }

    fn request_body_access(&self) -> BodyAccess {
        if self.request_body_mode.is_full_duplex() && !self.defer_request_processing {
            BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    fn request_body_mode(&self) -> BodyMode {
        if self.defer_request_processing {
            BodyMode::StreamBuffer {
                max_bytes: Some(MAX_COALESCED_BODY_BYTES),
            }
        } else if self.request_body_mode.is_full_duplex() {
            BodyMode::StreamBuffer { max_bytes: None }
        } else {
            BodyMode::Stream
        }
    }

    fn response_body_access(&self) -> BodyAccess {
        if self.response_body_mode.is_full_duplex() {
            BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    fn response_body_mode(&self) -> BodyMode {
        BodyMode::Stream
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if self.defer_request_processing {
            let span = if self.endpoint_picker_protocol {
                tracing::info_span!("epp")
            } else {
                tracing::Span::none()
            };
            return Ok(
                match tokio::time::timeout(
                    self.lifecycle_timeout,
                    self.process_deferred_request(ctx).instrument(span),
                )
                .await
                {
                    Ok(result) => self.call_or_reject(result),
                    Err(_) => self.call_or_reject(Err("ext_proc: lifecycle timeout during deferred request".into())),
                },
            );
        }

        if self.request_body_mode.is_full_duplex() {
            // Full-duplex: bootstrap the exchange and send headers,
            // then return Continue. Body processing happens in
            // on_request_body.
            let result = self.ensure_exchange_and_send_headers(ctx);
            return Ok(self.call_or_reject(result.map(|()| FilterAction::Continue)));
        }

        Ok(self.call_or_reject(self.process_request_headers_on_exchange(ctx).await))
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !self.request_body_mode.is_full_duplex() || self.defer_request_processing {
            return Ok(FilterAction::Continue);
        }

        // Idempotent bootstrap - handles the case where
        // StreamBuffer pre-read invokes on_request_body before
        // on_request.
        let bootstrap_result = self.ensure_exchange_and_send_headers(ctx);
        if let Err(e) = bootstrap_result {
            return Ok(self.call_or_reject(Err(e)));
        }

        if !end_of_stream {
            let send_result = {
                let state = ctx
                    .get_filter_state_mut::<ExtProcState>()
                    .ok_or_else(|| -> FilterError { "ext_proc: missing exchange state".into() })?;
                Self::send_with_timeout(
                    state.exchange_mut()?,
                    request_body_message(body.clone().unwrap_or_default(), false),
                    self.message_timeout,
                )
                .await
                .map_err(Self::exchange_err)
            };
            return Ok(self.call_or_reject(send_result.map(|()| FilterAction::Continue)));
        }

        // Synthetic EOS: send an empty terminal body marker.
        // The accumulated body was already sent incrementally
        // during pre-read. Do NOT resend it.
        let eos_result = {
            let state = ctx
                .get_filter_state_mut::<ExtProcState>()
                .ok_or_else(|| -> FilterError { "ext_proc: missing exchange state".into() })?;
            tokio::time::timeout(self.message_timeout, self.finish_request_body(state.exchange_mut()?))
                .await
                .map_err(|_elapsed| ExchangeError::Timeout)
                .and_then(std::convert::identity)
        };
        match eos_result {
            Ok(()) => {},
            Err(ExchangeError::Closed) => {
                tracing::debug!(
                    target = %self.target,
                    "ext_proc: EOS body send skipped (exchange closed); proceeding to drain"
                );
            },
            Err(ExchangeError::SendFailed) => {
                tracing::warn!(
                    target = %self.target,
                    "ext_proc: EOS body send failed (channel closed); proceeding to drain"
                );
            },
            Err(e) => {
                return Ok(self.call_or_reject(Err(Self::exchange_err(e))));
            },
        }

        // Drain responses with a bounded lifecycle timeout.
        let drain_timeout = self.lifecycle_timeout;
        let drain_result = tokio::time::timeout(drain_timeout, self.drain_exchange(ctx, body)).await;

        match drain_result {
            Ok(Ok(action)) => Ok(action),
            Ok(Err(e)) => Ok(self.call_or_reject(Err(e))),
            Err(_elapsed) => {
                tracing::warn!(
                    target = %self.target,
                    timeout_ms = drain_timeout.as_millis(),
                    "ext_proc: lifecycle timeout during response drain"
                );
                Ok(FilterAction::Reject(Rejection::status(self.status_on_error)))
            },
        }
    }

    fn selected_upstream_request_body_access(&self) -> BodyAccess {
        if self.defer_request_processing {
            BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    async fn on_selected_upstream_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<SelectedUpstreamBodyOutcome, FilterError> {
        if let Some(state) = ctx.get_filter_state_mut::<ExtProcState>() {
            state.apply_body_replacement(body);
        }
        Ok(SelectedUpstreamBodyOutcome::Continue)
    }

    async fn on_response(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if self.response_header_mode == HeaderSendMode::Skip || is_interim_response(ctx) {
            return Ok(FilterAction::Continue);
        }

        if ctx.get_filter_state::<ExtProcState>().is_some() {
            return Ok(self.call_or_reject(self.process_response_headers_on_exchange(ctx).await));
        }

        // Fail closed: response_header_mode is send but no exchange
        // survived the request phase. This indicates a lifecycle bug
        // or request-phase error that consumed the exchange.
        Ok(self.call_or_reject(Err(
            "ext_proc: response_header_mode is send but no exchange state from request phase".into(),
        )))
    }

    fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !self.response_body_mode.is_full_duplex() {
            return Ok(FilterAction::Continue);
        }

        if ctx
            .get_filter_state::<ExtProcState>()
            .is_some_and(ExtProcState::is_released)
        {
            if end_of_stream {
                drop(ctx.remove_filter_state::<ExtProcState>());
            }
            return Ok(FilterAction::Continue);
        }

        let handle = match tokio::runtime::Handle::try_current() {
            Ok(handle) if matches!(handle.runtime_flavor(), tokio::runtime::RuntimeFlavor::MultiThread) => handle,
            Ok(_) => {
                return Ok(self.call_or_reject(Err(
                    "ext_proc: full-duplex response processing requires a multi-thread Tokio runtime".into(),
                )));
            },
            Err(_) => {
                return Ok(self.call_or_reject(Err(
                    "ext_proc: full-duplex response processing requires a Tokio runtime".into(),
                )));
            },
        };
        let result =
            tokio::task::block_in_place(|| handle.block_on(self.report_response_body(ctx, body, end_of_stream)));
        Ok(self.call_or_reject(result))
    }
}

#[cfg(test)]
mod tests;
