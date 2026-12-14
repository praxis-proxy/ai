// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Request-head classification of supported AI operations.
//!
//! The filter identifies an operation from the HTTP method, normalized path,
//! and protocol headers alone. The request body is never read, buffered, or
//! modified, so the result is available before any body-handling decision is
//! made on listener pipelines.
//!
//! Classification runs once from the request-head phase, the lifecycle point
//! core runs before any downstream filter's buffered body pre-read and before
//! the main request phase. Publishing the match there makes it visible to a
//! consumer that parses the body under a buffered body mode
//! (`BodyMode::StreamBuffer`) — for example `openai_responses_request` — whose
//! pre-read core would otherwise run ahead of the request phase. The head phase
//! runs exactly once per request, so the match is published in a single pass
//! with no completion marker and without enrolling the filter in the body phase.
//!
//! Because the classifier no longer reads the body, it cannot be preempted by
//! the body-size limit core enforces during a pre-read: the head phase runs
//! ahead of every pre-read step, so an oversized body rejected with `413 Payload
//! Too Large` is still classified first. That closes the weaker-guarantee caveat
//! of the former body-phase workaround (praxis#1142), now provided as a
//! first-class request-head hook.
//!
//! Every protocol-owned registry is consulted through the shared matcher, so
//! OpenAI and Anthropic operations are recognized by one filter. The classifier
//! selects the client protocol for the shared Models routes from the
//! `anthropic-version` header, defaulting to OpenAI. Requests marked with
//! Google credential markers keep their existing Gemini Models routing.
//!
//! A matched operation is published three ways: a typed
//! [`AiOperationMatch`] in request extensions for downstream filters,
//! including registry body metadata and allocation-free path-parameter
//! locations; metadata and filter results for branching; and optional
//! proxy-owned routing headers applied to the upstream request.
//!
//! The headers are pending mutations applied when the request is forwarded, so
//! the `router` filter — which matches the downstream request headers — does not
//! see them during request-phase matching. Pipelines that branch on the
//! classification use `on_result` against the published filter results, which
//! are visible immediately. See the `openai/operation-classifier.yaml` example.
//!
//! Unmatched requests are left otherwise unchanged. Whether they are rejected,
//! forwarded to a fallback, or handled some other way is a routing policy
//! decision this filter does not make.

mod config;
mod models;

#[cfg(test)]
mod tests;

use async_trait::async_trait;
use bytes::Bytes;
use praxis_filter::{
    BodyAccess, BodyMode, BodyRequirement, ErrorResponseFormatterHandle, FilterAction, FilterError, HttpFilter,
    HttpFilterContext, parse_filter_config,
};
use tracing::debug;

use self::config::{OperationClassifierConfig, ValidatedConfig, build_config};
use crate::{
    RecordAiMetadata as _,
    anthropic::routes as anthropic_messages_routes,
    bedrock::routes as bedrock_routes,
    gemini::routes as gemini_routes,
    openai::{
        chat_completions::routes as chat_completions_routes, conversations::routes as conversations_routes,
        decisions::routes as decisions_routes, files::routes as files_routes, responses::routes as responses_routes,
        vector_stores::routes as vector_stores_routes,
    },
    operation::{ApplicationProtocol, OperationEntry, PathParameterOffsets, RequestBody, RouteParams, Transport},
};

/// Filter name as configured in a pipeline.
const FILTER_NAME: &str = "ai_operation";

/// Classifies supported AI operations from the request head.
///
/// Native Gemini requests retain their fallback route when they carry
/// `x-goog-api-key`, `Authorization` with `x-goog-user-project` or
/// `x-goog-api-client`, or a `key`, `access_token`, or `oauth_token` query parameter.
/// For other requests to `GET /v1/models` and `GET /v1/models/{model_id}`,
/// `anthropic-version` selects `anthropic_models`. Without that header the
/// filter selects `openai_models`. This uses the client request independently
/// of the upstream provider. The filter leaves version validation, model
/// responses, and pagination to the selected handler.
///
/// In a buffered outbound HTTP chain, set `buffered_http_callout: true` and
/// put this filter before the body consumers. The callout executor has no
/// request-head hook, so this mode publishes from pre-read using only the
/// request head. Keep this option off on listener pipelines so bodyless
/// requests and request-head policy see the classification.
pub struct AiOperationFilter {
    /// Validated configuration.
    config: ValidatedConfig,
}

impl AiOperationFilter {
    /// Create the filter from parsed YAML configuration.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] when configuration is invalid.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: OperationClassifierConfig = parse_filter_config(FILTER_NAME, config)?;
        let validated = build_config(&cfg)?;
        Ok(Box::new(Self { config: validated }))
    }

    /// Overwrite the configured routing headers with proxy-owned values.
    ///
    /// Uses set rather than append semantics so a client-supplied value of the
    /// same name cannot survive alongside the classifier's own. Registry
    /// protocol and operation IDs are `'static` literals, so the header values
    /// keep that backing storage instead of copying on every match.
    fn set_routing_headers(&self, ctx: &mut HttpFilterContext<'_>, matched: AiOperationMatch) {
        if let Some(name) = &self.config.application_protocol_header {
            let value = http::HeaderValue::from_static(matched.application_protocol.as_str());
            ctx.request_headers_to_set.push((name.clone(), value));
        }
        if let Some(name) = &self.config.operation_header {
            let value = http::HeaderValue::from_static(matched.operation_id);
            ctx.request_headers_to_set.push((name.clone(), value));
        }
    }

    /// Remove the configured routing headers from an unmatched request.
    ///
    /// An unmatched request carries no proxy-owned operation, so any value a
    /// client supplied under these names is stripped rather than forwarded.
    fn remove_routing_headers(&self, ctx: &mut HttpFilterContext<'_>) {
        if let Some(name) = &self.config.application_protocol_header {
            ctx.request_headers_to_remove.push(name.clone());
        }
        if let Some(name) = &self.config.operation_header {
            ctx.request_headers_to_remove.push(name.clone());
        }
    }

    /// Classify the request head and publish the result.
    ///
    /// Runs once from the request-head phase. It reads only the method, path,
    /// and protocol headers, so it classifies whether or not an operation
    /// matched and never inspects the body.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] when publishing a matched operation fails.
    fn classify_and_publish(&self, ctx: &mut HttpFilterContext<'_>) -> Result<(), FilterError> {
        let method = ctx.request.method.as_str();
        let transport = request_transport(method, &ctx.request.headers);
        let path = ctx.request.uri.path();

        let path_and_query = ctx
            .request
            .uri
            .path_and_query()
            .map_or(path, http::uri::PathAndQuery::as_str);
        if let Some(matched) = classify(method, path_and_query, transport, &ctx.request.headers) {
            debug!(
                method,
                path,
                application_protocol = matched.application_protocol.as_str(),
                operation_id = matched.operation_id,
                transport = matched.transport.as_str(),
                "classified AI operation"
            );
            publish_match(ctx, matched)?;
            install_error_formatter(ctx, matched.application_protocol);
            self.set_routing_headers(ctx, matched);
        } else {
            debug!(method, path, transport = transport.as_str(), "no AI operation matched");
            self.remove_routing_headers(ctx);
        }

        Ok(())
    }
}

/// One operation classified from a request head.
///
/// Stored in request extensions so downstream filters share one authoritative
/// operation identity rather than re-deriving it from the same method and path.
/// Every field is `'static`; path parameters are stored as byte offsets into
/// the immutable request path and can be borrowed again without cloning it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AiOperationMatch {
    /// Application protocol that owns the operation, for example
    /// `openai_responses`.
    pub application_protocol: ApplicationProtocol,

    /// Stable operation ID.
    pub operation_id: &'static str,

    /// Transport the operation was reached over.
    pub transport: Transport,

    /// Registry-derived runtime request-body shape.
    pub request_body: RequestBody,

    /// Checked byte ranges for parameters captured from the request path.
    pub path_parameters: PathParameterOffsets,
}

#[async_trait]
impl HttpFilter for AiOperationFilter {
    fn name(&self) -> &'static str {
        "ai_operation"
    }

    /// Classification happens in the request-head phase, so the request phase is
    /// a no-op.
    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    /// Classify from the request head and publish the match before any
    /// downstream buffered body pre-read.
    ///
    /// The head phase runs once per request, ahead of a consumer's
    /// `BodyMode::StreamBuffer` pre-read and the request phase, so a filter that
    /// parses the body still observes the published match. The body is never
    /// read, buffered, or altered.
    async fn on_request_head(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        self.classify_and_publish(ctx)?;
        Ok(FilterAction::Continue)
    }

    /// Use the request-head phase on listener pipelines.
    fn runs_request_head(&self) -> bool {
        !self.config.buffered_http_callout
    }

    fn request_body_access(&self) -> BodyAccess {
        if self.config.buffered_http_callout {
            BodyAccess::ReadOnly(BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    fn request_body_mode(&self) -> BodyMode {
        if self.config.buffered_http_callout {
            // The callout already owns a complete request body. Select the
            // ordering that publishes its operation before request routing.
            BodyMode::StreamBuffer {
                max_bytes: Some(crate::json_body::MAX_JSON_BODY_BYTES),
            }
        } else {
            BodyMode::Stream
        }
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        _body: &mut Option<Bytes>,
        _end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        self.classify_and_publish(ctx)?;
        Ok(FilterAction::BodyDone)
    }
}

/// Install the OpenAI error formatter for a matched OpenAI protocol.
///
/// Proxy-generated failures are returned in the shape the matched protocol's
/// clients expect rather than as RFC 9457 problem details.
///
/// Keyed off the operation resolved from the request head, so it does not
/// require a body, a successful parse, or any protocol-specific filter later
/// in the chain. A Chat Completions request therefore keeps OpenAI-shaped
/// errors without a Responses filter present, and a request whose body fails
/// to parse still gets them.
///
/// The head is the only place this can be decided for a bodyless operation.
/// `GET /v1/messages/batches/{id}` carries nothing to classify, so a
/// body-format filter can never install its formatter; without this, an
/// unreachable upstream would answer an Anthropic client with RFC 9457 problem
/// details.
///
/// Each protocol family is matched by its identifier prefix rather than an
/// enumerated list, so adding a registry to an existing family needs no change
/// here. A vendor protocol that shares neither prefix keeps the default shape.
fn install_error_formatter(ctx: &mut HttpFilterContext<'_>, protocol: ApplicationProtocol) {
    if protocol.as_str().starts_with("openai_") {
        ctx.extensions.insert(ErrorResponseFormatterHandle::new(
            crate::openai::error_response_formatter::OpenAiErrorFormatter,
        ));
    } else if protocol.as_str().starts_with("anthropic_") {
        // Built before the insert so the immutable borrow of the request head
        // ends before `extensions` is borrowed mutably.
        let formatter = crate::anthropic::error_response_formatter::AnthropicErrorFormatter::from_request_headers(
            &ctx.request.headers,
        );
        ctx.extensions.insert(ErrorResponseFormatterHandle::new(formatter));
    }
}

/// Publish a match as request extensions, metadata, and filter results.
///
/// The extension carries the generic identity for downstream filters, the
/// metadata is for logging and tracing, and the filter results are what
/// `on_result` branch conditions evaluate.
fn publish_match(ctx: &mut HttpFilterContext<'_>, matched: AiOperationMatch) -> Result<(), FilterError> {
    let application_protocol = matched.application_protocol.as_str();

    ctx.extensions.insert(matched);
    ctx.record_ai_metadata("ai_operation.application_protocol", application_protocol);
    ctx.record_ai_metadata("ai_operation.operation_id", matched.operation_id);

    let results = ctx.filter_results.entry(FILTER_NAME).or_default();
    results.set("application_protocol", application_protocol)?;
    results.set("operation_id", matched.operation_id)?;

    Ok(())
}

// -----------------------------------------------------------------------------
// Classification
// -----------------------------------------------------------------------------

/// Match a request head against every registered protocol.
///
/// HTTP-only registries are consulted in turn, so adding one is a new arm in
/// this list rather than a provider-specific branch anywhere else. Responses is
/// matched separately because transport is part of its operation identity: it is
/// the only protocol reachable over a `WebSocket` upgrade.
///
/// OpenAI and Anthropic share the Models paths. Header presence selects the
/// client protocol there; every other registry matches independently.
pub(crate) fn classify(
    method: &str,
    path: &str,
    transport: Transport,
    headers: &http::HeaderMap,
) -> Option<AiOperationMatch> {
    let http_match = (transport == Transport::Http).then(|| {
        classify_conversation(method, path)
            .or_else(|| classify_chat_completions(method, path))
            .or_else(|| classify_decisions(method, path))
            .or_else(|| classify_files(method, path))
            .or_else(|| classify_vector_stores(method, path))
            .or_else(|| classify_anthropic_messages(method, path))
            .or_else(|| classify_gemini(method, path))
            .or_else(|| classify_bedrock(method, path))
            .or_else(|| models::classify(method, path, headers))
    });
    http_match
        .flatten()
        .or_else(|| classify_responses(method, path, transport))
}

/// Match one Conversations operation.
fn classify_conversation(method: &str, path: &str) -> Option<AiOperationMatch> {
    conversations_routes::match_route(method, path).and_then(|route| classified(route.spec, route.params, path))
}

/// Match one Chat Completions operation.
fn classify_chat_completions(method: &str, path: &str) -> Option<AiOperationMatch> {
    chat_completions_routes::match_route(method, path).and_then(|route| classified(route.spec, route.params, path))
}

/// Match one Decisions operation.
fn classify_decisions(method: &str, path: &str) -> Option<AiOperationMatch> {
    decisions_routes::match_route(method, path).and_then(|route| classified(route.spec, route.params, path))
}

/// Match one Anthropic Messages operation.
fn classify_anthropic_messages(method: &str, path: &str) -> Option<AiOperationMatch> {
    anthropic_messages_routes::match_route(method, path).and_then(|route| classified(route.spec, route.params, path))
}

/// Match one Gemini operation.
fn classify_gemini(method: &str, path: &str) -> Option<AiOperationMatch> {
    gemini_routes::match_route(method, path).and_then(|route| classified(route.spec, route.params, path))
}

/// Match one Bedrock operation.
fn classify_bedrock(method: &str, path: &str) -> Option<AiOperationMatch> {
    bedrock_routes::match_route(method, path).and_then(|route| classified(route.spec, route.params, path))
}

/// Match one Files operation.
fn classify_files(method: &str, path: &str) -> Option<AiOperationMatch> {
    files_routes::match_route(method, path).and_then(|route| classified(route.spec, route.params, path))
}

/// Match one Vector Stores operation.
fn classify_vector_stores(method: &str, path: &str) -> Option<AiOperationMatch> {
    vector_stores_routes::match_route(method, path).and_then(|route| classified(route.spec, route.params, path))
}

/// Match one Responses operation.
fn classify_responses(method: &str, path: &str, transport: Transport) -> Option<AiOperationMatch> {
    responses_routes::match_route(method, path, transport).and_then(|route| classified(route.spec, route.params, path))
}

/// Build a published match from one registry entry and its parameters.
///
/// Reads the entry through [`OperationEntry`], so every registry — whatever
/// provider-specific wrapper it uses — is published identically and no provider
/// type appears in this module.
fn classified<T>(entry: &T, params: RouteParams<'_>, path: &str) -> Option<AiOperationMatch>
where
    T: OperationEntry,
{
    let spec = entry.spec();
    Some(AiOperationMatch {
        application_protocol: spec.application_protocol,
        operation_id: spec.operation_id,
        transport: spec.transport,
        request_body: spec.request_body,
        path_parameters: params.offsets_in(path)?,
    })
}

/// Determine the transport a request arrived over.
///
/// A `WebSocket` handshake is a `GET` carrying the opening handshake from
/// [RFC 6455 Section 4.1]. The method check is part of that definition, not an
/// optimization: without it, upgrade headers attached to a non-`GET` request
/// such as `POST /v1/responses` would select `WebSocket` transport and leave an
/// otherwise valid operation unclassified. `Connection` is a token list per
/// [RFC 9110 Section 7.6.1], so comma-separated and repeated field lines both
/// count. Exactly one `Upgrade` value is accepted, so a request nominating
/// several protocols is not treated as a `WebSocket` handshake.
///
/// [RFC 6455 Section 4.1]: https://datatracker.ietf.org/doc/html/rfc6455#section-4.1
/// [RFC 9110 Section 7.6.1]: https://datatracker.ietf.org/doc/html/rfc9110#section-7.6.1
fn request_transport(method: &str, headers: &http::HeaderMap) -> Transport {
    if method != http::Method::GET.as_str() {
        return Transport::Http;
    }

    let connection_upgrades = headers
        .get_all(http::header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .any(|token| token.trim().eq_ignore_ascii_case("upgrade"));

    let mut upgrade_values = headers.get_all(http::header::UPGRADE).iter();
    let upgrades_to_websocket = upgrade_values
        .next()
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("websocket"))
        && upgrade_values.next().is_none();

    if connection_upgrades && upgrades_to_websocket {
        Transport::WebSocket
    } else {
        Transport::Http
    }
}
