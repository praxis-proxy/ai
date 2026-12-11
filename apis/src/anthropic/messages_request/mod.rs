// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Single request-body processor for the Anthropic create-message operation.
//!
//! Operation identity comes from the request head through the Anthropic
//! Messages registry, so the body is never inspected to decide whether this
//! filter applies. Neither body shape nor `anthropic-version` can override that
//! match: a Chat Completions-shaped body on `/v1/messages` is still the
//! create-message operation, and an Anthropic-shaped body on another path is
//! not.
//!
//! A matched body is deserialized exactly once, and that one parse produces
//! every fact this filter publishes: the routing metadata, the promoted headers
//! and filter results, and [`AnthropicMessagesState`]. The forwarded bytes are
//! left untouched; a later filter that transforms them does so explicitly.
//!
//! This filter owns that parse outright. The classifier and validator it
//! replaced each read the same body independently, and the classifier inferred
//! the protocol from body shape with an `anthropic-version` tiebreak — a
//! heuristic the registry makes unnecessary.
//!
//! # YAML
//!
//! ```yaml
//! filter: anthropic_messages_request
//! ```
//!
//! # Full YAML
//!
//! ```yaml
//! filter: anthropic_messages_request
//! on_invalid: reject
//! max_body_bytes: 1048576
//! headers:
//!   format: x-praxis-ai-format
//!   model: x-praxis-ai-model
//!   stream: x-praxis-ai-stream
//! ```

mod config;

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::needless_raw_strings,
    clippy::needless_raw_string_hashes,
    reason = "tests"
)]
mod tests;

use async_trait::async_trait;
use bytes::Bytes;
use praxis_filter::{
    BodyAccess, BodyMode, ErrorResponseFormatterHandle, FilterAction, FilterError, HttpFilter, HttpFilterContext,
    builtins::http::payload_processing::OnInvalidBehavior, parse_filter_config,
};
use tracing::{debug, trace};

use self::config::{AnthropicMessagesRequestConfig, build_config};
use crate::{
    RecordAiMetadata as _,
    anthropic::{
        routes::{AnthropicMessagesOperation, match_route},
        safeguards, wire,
    },
    classifier::{AiRequestFormat, ClassifiedRequest, classify_object},
    model_field::{self, DUPLICATE_MODEL_MESSAGE, ParseError},
    promotion::is_promotable_value,
};

/// Filter name as configured in a pipeline.
const FILTER_NAME: &str = "anthropic_messages_request";

/// Metadata key set to `"true"` when the body uses the Anthropic MCP connector.
///
/// Read by `anthropic_messages_protocol` after upstream selection to refuse the
/// connector on backends that cannot execute it. Metadata, unlike the typed
/// state, survives `iterative_request_router` re-entry.
pub(crate) const MCP_CONNECTOR_METADATA_KEY: &str = "anthropic_messages_request.mcp_connector";

/// [`MCP_CONNECTOR_METADATA_KEY`] value once Praxis has resolved the connector.
///
/// `anthropic_mcp_connector` rewrites the connector into plain tools, so the
/// backend no longer receives it and the protocol filter must not refuse it.
pub(crate) const MCP_CONNECTOR_RESOLVED: &str = "resolved";

/// Processes an Anthropic create-message body once and publishes its facts.
///
/// Structured image/audio content is published as `modality` metadata and a
/// branch result; it is never promoted to an HTTP header.
///
/// The registry decides which operation this filter owns, so only
/// `POST /v1/messages` has its body processed. Every other Anthropic Messages
/// operation — token counting, the batch family — is released without body
/// work but still gets the Anthropic error shape, because those are supported
/// endpoints and a chain may carry no other formatter. Traffic outside the
/// Messages surface is left entirely alone.
///
/// `on_invalid` governs the envelope: a missing, malformed, or non-object body
/// is refused with an Anthropic-compatible client error under `reject`, or
/// forwarded for the backend to answer under `continue`. A body that repeats its
/// top-level `model` is refused under either setting, because no single model
/// fact exists for routing to act on.
pub struct AnthropicMessagesRequestFilter {
    /// Parsed and validated configuration.
    config: AnthropicMessagesRequestConfig,
}

impl AnthropicMessagesRequestFilter {
    /// Apply `on_invalid` to a body that fails the create-message envelope rules.
    ///
    /// The two filters this replaced disagreed here, and which answer applied
    /// depended on whether a chain happened to include the validator: the
    /// validator refused a malformed body outright, while the classifier with
    /// `on_invalid: continue` forwarded it and let the backend decide. One
    /// filter cannot do both implicitly, so `on_invalid` selects it — `reject`
    /// for a gateway that refuses malformed payloads, `continue` for a chain
    /// that forwards them unchanged.
    fn handle_bad_envelope(&self, ctx: &mut HttpFilterContext<'_>, reason: &BadEnvelope) -> FilterAction {
        match (reason, self.config.on_invalid) {
            (BadEnvelope::DuplicateModel, _) | (_, OnInvalidBehavior::Reject | OnInvalidBehavior::Error) => {
                debug!(reason = reason.message(), "rejecting create-message envelope");
                FilterAction::Reject(wire::invalid_request_rejection(reason.message()))
            },
            (_, OnInvalidBehavior::Continue) => {
                // The head still identified Anthropic traffic, so the error
                // shape is installed even though the payload is forwarded.
                trace!(reason = reason.message(), "forwarding malformed create-message body");
                install_error_formatter(ctx);
                FilterAction::Release
            },
        }
    }

    /// Derive and publish every fact the one parse produced.
    ///
    /// The head already decided this is the create-message operation, so the
    /// endpoint is the authority on protocol: the format is Anthropic Messages
    /// whatever the payload's field mix resembles. The classifier this replaced
    /// had to guess from body shape and break ties on `anthropic-version`, which
    /// labelled an ordinary Anthropic body — `messages` with no Responses or
    /// Conversations markers — as Chat Completions.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] when a filter result cannot be published.
    fn publish_create_message_facts(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        object: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), FilterError> {
        let classified = classify_object(object, AiRequestFormat::AnthropicMessages);
        let mcp_connector = uses_mcp_connector(object);
        let safeguards = safeguards::body_requests_review(object);

        debug!(model = ?classified.model, mcp_connector, safeguards, "processed anthropic create-message body");

        write_metadata(ctx, &classified, mcp_connector);
        promote_headers(ctx, &classified, &self.config);
        promote_filter_results(ctx, &classified, mcp_connector)?;
        insert_state(ctx, &classified, mcp_connector, safeguards);
        Ok(())
    }

    /// Create a filter from parsed YAML config.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is invalid.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: AnthropicMessagesRequestConfig = parse_filter_config(FILTER_NAME, config)?;
        let validated = build_config(cfg)?;
        Ok(Box::new(Self { config: validated }))
    }
}

/// Proxy-required facts extracted from one Anthropic create-message body.
///
/// Published as a typed extension beside the promoted metadata. Consumers read
/// the metadata today, because it survives the iterative request/response loop
/// where request extensions are rebuilt; this is the typed form of the same
/// facts for anything running in the request phase.
///
/// The parsed body is deliberately not retained. Holding a whole JSON tree for
/// every request would only pay off if a consumer read it instead of parsing
/// the forwarded bytes, and none does.
#[derive(Clone, Debug)]
#[expect(clippy::struct_excessive_bools, reason = "independent body facts")]
pub struct AnthropicMessagesState {
    /// Extracted `model`, when present.
    pub model: Option<String>,

    /// Extracted `stream`, when present.
    pub stream: Option<bool>,

    /// Extracted `max_tokens`, when present.
    pub max_tokens: Option<u64>,

    /// Whether `tools` is a non-empty array.
    pub has_tools: bool,

    /// Whether the body uses the Anthropic MCP connector: a non-empty
    /// `mcp_servers` or any `tools` entry of type `mcp_toolset`.
    pub uses_mcp_connector: bool,

    /// Whether the body asks for Anthropic's server-side classifier review: a
    /// non-null `safeguards` field.
    ///
    /// `anthropic_messages_protocol` reads it after upstream selection to
    /// refuse the review on backends that cannot return `safeguard_results`.
    /// Request extensions, unlike filter metadata, reach every
    /// `iterative_request_router` step.
    pub requests_safeguard_review: bool,
}

#[async_trait]
impl HttpFilter for AnthropicMessagesRequestFilter {
    fn name(&self) -> &'static str {
        "anthropic_messages_request"
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer {
            max_bytes: Some(self.config.max_body_bytes),
        }
    }

    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }

        let Some(operation) = matched_operation(ctx) else {
            trace!(
                method = %ctx.request.method,
                path = ctx.request.uri.path(),
                "not an Anthropic Messages operation"
            );
            return Ok(FilterAction::Release);
        };

        // Every Anthropic Messages operation gets the Anthropic error shape,
        // not just the one whose body this filter processes. Token counting and
        // the batch family are supported endpoints with no body work here, and
        // the shipped native chain carries no other formatter — without this an
        // upstream failure on `POST /v1/messages/count_tokens` would answer an
        // Anthropic client with RFC 9457 problem details.
        install_error_formatter(ctx);

        if operation != AnthropicMessagesOperation::CreateMessage {
            trace!(
                path = ctx.request.uri.path(),
                "Anthropic Messages operation that carries no body to process"
            );
            return Ok(FilterAction::Release);
        }

        let object = match parse_envelope(body) {
            Ok(object) => object,
            Err(reason) => return Ok(self.handle_bad_envelope(ctx, &reason)),
        };

        self.publish_create_message_facts(ctx, &object)?;

        Ok(FilterAction::Release)
    }
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// The Anthropic Messages operation the request head resolves to, if any.
///
/// The registry is consulted directly rather than through the published
/// [`AiOperationMatch`] extension. The extension is visible here — `ai_operation`
/// publishes it from core's request-head phase, which runs before this filter's
/// `StreamBuffer` pre-read — but re-deriving from the same registry is an
/// allocation-free pure lookup that avoids re-checking the published protocol,
/// and yields an identical operation identity either way.
///
/// [`AiOperationMatch`]: crate::operation_classifier::AiOperationMatch
fn matched_operation(ctx: &HttpFilterContext<'_>) -> Option<AnthropicMessagesOperation> {
    match_route(ctx.request.method.as_str(), ctx.request.uri.path()).map(|route| route.spec.operation)
}

/// Install the Anthropic error response formatter.
///
/// The head already identified this as Anthropic traffic, so the formatter is
/// installed for every matched create-message request rather than depending on
/// what the body turned out to contain.
fn install_error_formatter(ctx: &mut HttpFilterContext<'_>) {
    let formatter =
        crate::anthropic::error_response_formatter::AnthropicErrorFormatter::from_request_headers(&ctx.request.headers);
    ctx.extensions.insert(ErrorResponseFormatterHandle::new(formatter));
}

/// Why a create-message envelope could not be accepted.
enum BadEnvelope {
    /// No body, or an empty one.
    Missing,
    /// Present but not parseable as JSON.
    NotJson,
    /// Valid JSON that is not a top-level object.
    NotObject,
    /// A top-level object that repeats `model`.
    DuplicateModel,
}

impl BadEnvelope {
    /// Client-facing reason text.
    const fn message(&self) -> &'static str {
        match *self {
            Self::Missing => "request body is required",
            Self::NotJson => "request body is not valid JSON",
            Self::NotObject => "request body is not a JSON object",
            Self::DuplicateModel => DUPLICATE_MODEL_MESSAGE,
        }
    }
}

/// Parse the create-message envelope, naming the first rule it breaks.
///
/// Returns the object itself rather than a `Value`, so the caller cannot be
/// handed a non-object and has nothing to unwrap.
fn parse_envelope(body: &Option<Bytes>) -> Result<serde_json::Map<String, serde_json::Value>, BadEnvelope> {
    let bytes = body
        .as_deref()
        .filter(|chunk| !chunk.is_empty())
        .ok_or(BadEnvelope::Missing)?;
    model_field::parse_object(bytes).map_err(|error| match error {
        ParseError::Json(error) => {
            debug!(%error, "create-message body is not valid JSON");
            BadEnvelope::NotJson
        },
        ParseError::NotObject => BadEnvelope::NotObject,
        ParseError::DuplicateModel => BadEnvelope::DuplicateModel,
    })
}

/// Whether the body uses the Anthropic MCP connector.
///
/// The connector is declared by `mcp_servers` (an empty list or `null`
/// configures nothing) or by a `tools` entry with `type: "mcp_toolset"`. A
/// malformed `mcp_servers` still counts: it signals connector intent, and the
/// backend owns validating its shape.
fn uses_mcp_connector(object: &serde_json::Map<String, serde_json::Value>) -> bool {
    let declares_servers = object
        .get("mcp_servers")
        .is_some_and(|servers| !servers.is_null() && servers.as_array().is_none_or(|list| !list.is_empty()));
    let declares_toolset = object
        .get("tools")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|tools| {
            tools
                .iter()
                .any(|tool| tool.get("type").and_then(serde_json::Value::as_str) == Some("mcp_toolset"))
        });
    declares_servers || declares_toolset
}

/// Write durable routing metadata.
fn write_metadata(ctx: &mut HttpFilterContext<'_>, classified: &ClassifiedRequest, mcp_connector: bool) {
    ctx.record_ai_metadata("anthropic_messages_request.format", classified.format.as_str());

    if let Some(model) = &classified.model
        && is_promotable_value(model)
    {
        ctx.record_ai_metadata("anthropic_messages_request.model", model.clone());
    }
    if let Some(stream) = classified.stream {
        ctx.record_ai_metadata(
            "anthropic_messages_request.stream",
            if stream { "true" } else { "false" },
        );
    }
    if let Some(max_tokens) = classified.max_tokens {
        ctx.record_ai_metadata("anthropic_messages_request.max_tokens", max_tokens.to_string());
    }
    if classified.has_tools {
        ctx.record_ai_metadata("anthropic_messages_request.has_tools", "true");
    }
    if mcp_connector {
        ctx.record_ai_metadata(MCP_CONNECTOR_METADATA_KEY, "true");
    }
    if let Some(modality) = classified.modality {
        ctx.record_ai_metadata(crate::classifier::MODALITY_METADATA_KEY, modality.as_str());
    }
}

/// Promote the configured routing headers.
fn promote_headers(
    ctx: &mut HttpFilterContext<'_>,
    classified: &ClassifiedRequest,
    config: &AnthropicMessagesRequestConfig,
) {
    if let Some(name) = &config.headers.format
        && let Ok(value) = http::HeaderValue::from_str(classified.format.as_str())
        && let Ok(header) = http::HeaderName::try_from(name.as_str())
    {
        ctx.request_headers_to_set.push((header, value));
    }
    if let Some(name) = &config.headers.model
        && let Some(model) = &classified.model
        && is_promotable_value(model)
        && let Ok(value) = http::HeaderValue::from_str(model)
        && let Ok(header) = http::HeaderName::try_from(name.as_str())
    {
        ctx.request_headers_to_set.push((header, value));
    }
    if let Some(name) = &config.headers.stream
        && let Some(stream) = classified.stream
        && let Ok(value) = http::HeaderValue::from_str(if stream { "true" } else { "false" })
        && let Ok(header) = http::HeaderName::try_from(name.as_str())
    {
        ctx.request_headers_to_set.push((header, value));
    }
}

/// Publish filter results for `on_result` branch conditions.
///
/// # Errors
///
/// Returns [`FilterError`] when a filter result cannot be published.
fn promote_filter_results(
    ctx: &mut HttpFilterContext<'_>,
    classified: &ClassifiedRequest,
    mcp_connector: bool,
) -> Result<(), FilterError> {
    let results = ctx.filter_results.entry(FILTER_NAME).or_default();

    results.set("format", classified.format.as_str())?;

    if let Some(model) = &classified.model
        && is_promotable_value(model)
    {
        results.set("model", model.clone())?;
    }
    if let Some(stream) = classified.stream {
        results.set("stream", if stream { "true" } else { "false" })?;
    }
    if let Some(max_tokens) = classified.max_tokens {
        results.set("max_tokens", max_tokens.to_string())?;
    }
    if classified.has_tools {
        results.set("has_tools", "true")?;
    }
    if let Some(modality) = classified.modality {
        results.set("modality", modality.as_str())?;
    }
    if mcp_connector {
        results.set("mcp_connector", "true")?;
    }

    Ok(())
}

/// Insert the typed facts derived from the one parse.
fn insert_state(
    ctx: &mut HttpFilterContext<'_>,
    classified: &ClassifiedRequest,
    mcp_connector: bool,
    requests_safeguard_review: bool,
) {
    ctx.extensions.insert(AnthropicMessagesState {
        model: classified.model.clone(),
        stream: classified.stream,
        max_tokens: classified.max_tokens,
        has_tools: classified.has_tools,
        uses_mcp_connector: mcp_connector,
        requests_safeguard_review,
    });
}
