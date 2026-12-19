// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Serves Claude Code's server-side auto-mode classifier review inside Praxis.
//!
//! In auto mode Claude Code can ask the server to review each tool call: the
//! request carries the `safeguards` field with a `dangerous-tool-use-*`
//! `anthropic-beta` value, and the response must carry `safeguard_results`.
//! Only Anthropic's API performs that review, and Claude Code 2.1.337 refuses
//! every reviewed call when a backend cannot return a verdict. This filter
//! takes the review off the request, forwards the rest to the backend, has the
//! response's tool calls checked by the `tool_call` rails of an operator's
//! `NeMo` Guardrails service, and returns the verdicts in `safeguard_results`.

mod classify;
mod config;
mod message;
mod stream;

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests;

use std::{sync::Arc, time::Instant};

use async_trait::async_trait;
use bytes::Bytes;
use http::header::{ACCEPT, ACCEPT_ENCODING, CONTENT_TYPE, HeaderName, HeaderValue};
use praxis_filter::{
    BodyAccess, BodyMode, CalloutOutcome, CalloutResponse, CalloutTransportFailure, ChainBindingContext,
    ClassifiedCallout, ClusterRef, FilterAction, FilterError, FilterPipeline, FilteredSubrequestExecutor, HttpFilter,
    HttpFilterContext, RequestExtensions, StagedCluster, SubrequestRuntime, parse_filter_config,
};
use serde_json::Value;
use tracing::{debug, warn};

use self::{
    classify::{Review, ReviewRequest, ToolCall, Verdict},
    config::{Backend, ClassifierReviewConfig, FILTER_NAME, ValidatedConfig, build_config},
    message::{Message, RawObject},
    stream::StreamReview,
};
use super::{has_identity_encoding, safeguards};
use crate::subrequest::{SubRequest, SubRequestClient};

/// Header carrying the caller's Anthropic beta features.
const ANTHROPIC_BETA_HEADER: HeaderName = HeaderName::from_static("anthropic-beta");

// -----------------------------------------------------------------------------
// Per-request State
// -----------------------------------------------------------------------------

/// Review captured from the request, kept in this filter's private state until
/// the response is reviewed.
struct ReviewState {
    /// What the client asked to be reviewed.
    request: ReviewRequest,
    /// How the response body is handled, chosen from its headers.
    mode: ResponseMode,
}

/// A request body with the served review taken off.
struct ServedRequest {
    /// Body to forward.
    body: Vec<u8>,
    /// What to review.
    review: ReviewRequest,
}

/// Response handling chosen in `on_response`.
enum ResponseMode {
    /// Headers not seen yet.
    Pending,
    /// Server-sent events, reviewed incrementally.
    Stream(Box<StreamReview>),
    /// A JSON message, buffered up to `max_body_bytes`.
    Buffered(Vec<u8>),
    /// Forwarded unchanged: an error, an encoded body, or an unknown type.
    Passthrough,
}

// -----------------------------------------------------------------------------
// AnthropicClassifierReviewFilter
// -----------------------------------------------------------------------------

/// Serves Claude Code's server-side auto-mode classifier review for Anthropic
/// Messages backends that cannot perform it.
///
/// When a request's `safeguards` list holds a single `dangerous_tool_use`
/// entry, the filter removes the field and the `dangerous-tool-use-*`
/// `anthropic-beta` value before the request is forwarded. Any other
/// `safeguards` value stays on the request, where the refusals apply. When
/// the response completes, it sends the response's `tool_use` calls to the
/// classifier `backend` on `cluster` and adds `safeguard_results` with one
/// verdict per call: in the final `message_delta` of a stream, or at the top
/// level of a JSON message. A response without tool calls gets an empty
/// verdict set and no callout.
///
/// Place it before `anthropic_messages_protocol` and any translation filter, so
/// it sees the request before translation and the response after translation
/// back to Anthropic Messages. `anthropic_messages_protocol` and
/// `anthropic_messages_to_chat_completions` stop refusing the review once this
/// filter serves it.
///
/// The `nemo` backend calls `NeMo` Guardrails `IORails` `POST /v1/checks` with
/// `rail_types: ["tool_call"]`. The calls are the last assistant message's
/// `tool_calls`, the called tools' definitions are `tools`, the most recent
/// user-authored text that fits in `max_classifier_input_bytes` precedes
/// them, and the client's `classifier_context` is the `classifier_context`
/// variable in `guardrails.context`. Tool results and assistant text are
/// never sent. A violation naming a call flags it; `rail_failed` makes it
/// `unavailable`; a block that names no call applies to every call. Praxis
/// ships no policy: the `tool_call` rails of the selected `NeMo`
/// configuration decide which calls run without approval. `per_tool` rails
/// check only the tools they list, so configure `tool call validation` or a
/// rail for every tool your developers use, and evaluate the configuration
/// against their workloads before enabling auto mode.
///
/// When the backend gives no usable answer, including a `modified` status or
/// a configuration without `tool_call` rails, `on_failure: unsupported` tells
/// the client the review does not run for this session, and
/// `on_failure: unavailable` refuses only the calls of that response. Calls
/// whose `classifier_context`, tool definitions, and inputs alone exceed
/// `max_classifier_input_bytes` are refused as `input_too_long`. A streaming
/// response ends with an Anthropic `error` event when it is malformed, or an
/// event or its tool-call ids exceed `max_body_bytes`.
///
/// The request is buffered within the top-level
/// `body_limits.max_request_bytes`; Praxis rejects a larger request with HTTP
/// 413 rather than forwarding it unreviewed. The classifier call runs when the
/// response's stop reason arrives, so it adds its latency before the client
/// sees the end of the turn.
///
/// # YAML
///
/// ```yaml
/// filter: anthropic_classifier_review
/// cluster: guardrails
/// backend:
///   type: nemo
///   config_ids: [claude-code-tool-calls]
/// ```
///
/// # Full YAML
///
/// ```yaml
/// filter: anthropic_classifier_review
/// cluster: guardrails
/// backend:
///   type: nemo
///   path: /v1/checks
///   model: ""
///   config_ids: [claude-code-tool-calls]
/// timeout_ms: 60000
/// on_failure: unsupported
/// max_body_bytes: 16777216
/// max_classifier_input_bytes: 1048576
/// max_classifier_response_bytes: 1048576
/// ```
pub struct AnthropicClassifierReviewFilter {
    /// HTTP client for classifier callouts.
    client: SubRequestClient,
    /// Bound classifier cluster.
    cluster: ClusterRef,
    /// Outbound filters run around each classifier callout.
    outbound: Arc<FilterPipeline>,
    /// Validated settings.
    config: ValidatedConfig,
}

impl AnthropicClassifierReviewFilter {
    /// Build from YAML, binding the classifier cluster and outbound chain.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] for an invalid configuration or an unknown
    /// cluster.
    pub fn from_config_with_binding(
        config: &serde_yaml::Value,
        binding: &ChainBindingContext<'_>,
        client: SubRequestClient,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        Ok(Box::new(Self::build(config, binding, client)?))
    }

    /// Validate the configuration and bind the cluster and outbound chain.
    fn build(
        config: &serde_yaml::Value,
        binding: &ChainBindingContext<'_>,
        client: SubRequestClient,
    ) -> Result<Self, FilterError> {
        let raw: ClassifierReviewConfig = parse_filter_config(FILTER_NAME, config)?;
        let cluster = binding
            .cluster(&raw.cluster)
            .map_err(|err| format!("{FILTER_NAME}: cluster '{}': {err}", raw.cluster))?;
        let outbound = Arc::new(binding.bind_chain(&raw.outbound_chain)?);
        Ok(Self {
            cluster,
            outbound,
            client,
            config: build_config(raw)?,
        })
    }

    /// Take a served review off a request body, returning the body to forward
    /// and what to review, or `None` when the body does not ask for a review
    /// this filter serves.
    ///
    /// Only the `safeguards` member is removed; every other member is
    /// forwarded as the client wrote it.
    fn take_review(&self, bytes: &[u8]) -> Result<Option<ServedRequest>, FilterError> {
        let Some(object) = RawObject::parse(bytes) else {
            return Ok(None);
        };
        let Some(request) = classify::take_review_request(&object, self.config.max_classifier_input_bytes) else {
            return Ok(None);
        };
        let rebuilt = object
            .write_with(safeguards::SAFEGUARDS_FIELD, None)
            .ok_or_else(|| FilterError::from(format!("{FILTER_NAME}: request serialization failed")))?;
        Ok(Some(ServedRequest {
            body: rebuilt,
            review: request,
        }))
    }

    /// Review `calls` and build the `safeguard_results` value.
    async fn review(
        &self,
        runtime: &SubrequestRuntime,
        request: &ReviewRequest,
        calls: &[ToolCall<'_>],
        too_long: bool,
    ) -> Value {
        let review = if calls.is_empty() {
            Review::Verdicts(std::collections::HashMap::new())
        } else if too_long {
            Review::InputTooLong
        } else {
            let Backend::Nemo { model, config_ids } = &self.config.backend;
            match classify::check_request_body(
                model,
                config_ids.as_deref(),
                request,
                calls,
                self.config.max_classifier_input_bytes,
            ) {
                None => Review::InputTooLong,
                Some(body) => self.call_classifier(runtime.clone(), body, calls).await,
            }
        };
        log_review(calls.len(), &review);
        classify::safeguard_results(calls, &review, self.config.on_failure)
    }

    /// Send one classifier request and parse its verdicts.
    #[expect(clippy::large_stack_frames, reason = "the executor future is boxed before polling")]
    async fn call_classifier(&self, runtime: SubrequestRuntime, body: Vec<u8>, calls: &[ToolCall<'_>]) -> Review {
        let mut headers = http::HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
        let request = SubRequest {
            method: http::Method::POST,
            uri: self.config.path.clone(),
            headers,
            body: Bytes::from(body),
        };
        let mut extensions = RequestExtensions::default();
        extensions.insert(StagedCluster::new(&self.cluster));
        let Some(deadline) = Instant::now().checked_add(self.config.timeout) else {
            return Review::Failed;
        };
        let executor = FilteredSubrequestExecutor::for_callout(
            self.client.clone(),
            runtime,
            0,
            self.config.max_classifier_response_bytes,
            self.config.timeout,
        );
        let outcome = Box::pin(executor.run_classified_detailed(&self.outbound, &request, extensions, deadline)).await;
        self.interpret(outcome, calls)
    }

    /// Map a classifier callout outcome to a review.
    ///
    /// A transport failure is checked before the status: Core answers it with
    /// a gateway response, which an outbound filter could rewrite to 2xx.
    fn interpret<E>(&self, outcome: Result<ClassifiedCallout, E>, calls: &[ToolCall<'_>]) -> Review {
        let cluster = self.cluster.name();
        let Ok(callout) = outcome else {
            warn!(cluster, failure = "outbound_chain", "classifier callout failed");
            return Review::Failed;
        };
        if let Some(failure) = callout.transport_failure {
            warn!(
                cluster,
                failure = transport_failure_kind(failure),
                "classifier callout failed"
            );
            return Review::Failed;
        }
        self.interpret_response(callout.outcome, calls)
    }

    /// Map the classifier's response to a review.
    fn interpret_response(&self, outcome: CalloutOutcome, calls: &[ToolCall<'_>]) -> Review {
        let cluster = self.cluster.name();
        let CalloutOutcome::Response(CalloutResponse::Buffered(response)) = outcome else {
            warn!(
                cluster,
                failure = "response_too_large_or_streamed",
                "classifier callout failed"
            );
            return Review::Failed;
        };
        if !(200..300).contains(&response.status) {
            warn!(cluster, status = response.status, "classifier returned non-2xx");
            return Review::Failed;
        }
        classify::parse_check(&response.body, calls).map_or_else(
            |reason| {
                warn!(cluster, reason, "classifier answer is unusable");
                Review::Failed
            },
            Review::Verdicts,
        )
    }

    /// Review a buffered JSON message and add `safeguard_results`.
    ///
    /// Returns `None`, so the caller forwards the body unchanged, when it is
    /// not a Messages response.
    async fn review_message(
        &self,
        runtime: &SubrequestRuntime,
        request: &ReviewRequest,
        bytes: &[u8],
    ) -> Option<Bytes> {
        let message = Message::parse(bytes)?;
        let calls = message.tool_calls()?;
        let results = self.review(runtime, request, &calls, false).await;
        message.with_safeguard_results(&results).map(Bytes::from)
    }

    /// Handle one chunk of a JSON response that Core buffers.
    ///
    /// A filter that selected `StreamBuffer` (the Chat Completions translator,
    /// for a JSON response) has Core accumulate the body and pass all of it to
    /// this hook at end of stream; earlier chunks are not forwarded. A body
    /// over `max_body_bytes` is forwarded unchanged, as on the filter's own
    /// buffered path.
    async fn on_core_buffered_chunk(
        &self,
        runtime: &SubrequestRuntime,
        state: &mut ReviewState,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) {
        if !end_of_stream {
            return;
        }
        state.mode = ResponseMode::Passthrough;
        let Some(bytes) = body.as_ref() else {
            return;
        };
        if bytes.len() > self.config.max_body_bytes {
            debug!(
                limit = self.config.max_body_bytes,
                "response too large to review; forwarding unchanged"
            );
            return;
        }
        if let Some(reviewed) = self.review_message(runtime, &state.request, bytes).await {
            *body = Some(reviewed);
        }
    }

    /// Handle one chunk of a buffered JSON response.
    async fn on_buffered_chunk(
        &self,
        runtime: &SubrequestRuntime,
        state: &mut ReviewState,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) {
        let ResponseMode::Buffered(buffer) = &mut state.mode else {
            return;
        };
        let chunk = body.take().unwrap_or_default();
        if buffer.len().saturating_add(chunk.len()) > self.config.max_body_bytes {
            debug!(
                limit = self.config.max_body_bytes,
                "response too large to review; forwarding unchanged"
            );
            let mut forwarded = std::mem::take(buffer);
            forwarded.extend_from_slice(&chunk);
            *body = Some(Bytes::from(forwarded));
            state.mode = ResponseMode::Passthrough;
            return;
        }
        buffer.extend_from_slice(&chunk);
        if !end_of_stream {
            *body = None;
            return;
        }
        let buffered = std::mem::take(buffer);
        state.mode = ResponseMode::Passthrough;
        *body = Some(
            self.review_message(runtime, &state.request, &buffered)
                .await
                .unwrap_or_else(|| Bytes::from(buffered)),
        );
    }

    /// Handle one chunk of a streamed response.
    async fn on_stream_chunk(
        &self,
        runtime: &SubrequestRuntime,
        state: &mut ReviewState,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) {
        let ResponseMode::Stream(review) = &mut state.mode else {
            return;
        };
        let chunk = body.take().unwrap_or_default();
        let pushed = review.push(&chunk, end_of_stream, self.config.max_body_bytes);
        let mut output = pushed.output;
        if let Some(pending) = pushed.pending {
            let input = review.input();
            let results = self.review(runtime, &state.request, input.calls, input.too_long).await;
            output.extend_from_slice(&review.finish(pending, &results));
        }
        *body = Some(Bytes::from(output));
        if end_of_stream && !review.reviewed() {
            debug!("stream ended without a stop reason; no safeguard_results attached");
        }
    }
}

#[async_trait]
impl HttpFilter for AnthropicClassifierReviewFilter {
    fn name(&self) -> &'static str {
        "anthropic_classifier_review"
    }

    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        if let Some(chain) = Arc::get_mut(&mut self.outbound) {
            visitor(chain);
        } else {
            debug_assert!(
                false,
                "{FILTER_NAME} outbound pipeline must be uniquely owned during configuration"
            );
        }
    }

    fn referenced_files(&self) -> Vec<std::path::PathBuf> {
        self.outbound.referenced_files()
    }

    fn apply_insecure_options(&self, options: &praxis_core::config::InsecureOptions) {
        self.outbound.apply_insecure_options(options);
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        // The request inherits the pipeline's `body_limits`; Core rejects a
        // larger one with 413, so no request is forwarded unreviewed.
        BodyMode::StreamBuffer { max_bytes: None }
    }

    fn response_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn response_body_mode(&self) -> BodyMode {
        BodyMode::Stream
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
        let may_carry_review = safeguards::requested_beta(ctx).is_some();
        let Some(served) = body
            .as_deref()
            .filter(|bytes| may_carry_review || contains_review_marker(bytes))
            .map(|bytes| self.take_review(bytes))
            .transpose()?
            .flatten()
        else {
            return Ok(FilterAction::Continue);
        };
        debug!(
            user_segments = served.review.user_text.len(),
            has_context = !served.review.context.is_null(),
            "serving server-side classifier review"
        );
        *body = Some(Bytes::from(served.body));
        strip_review_beta(ctx);
        // The response must reach this filter unencoded to be reviewed.
        ctx.request_headers_to_set
            .push((ACCEPT_ENCODING, HeaderValue::from_static("identity")));
        ctx.extensions.insert(safeguards::ReviewServed);
        ctx.insert_filter_state(ReviewState {
            request: served.review,
            mode: ResponseMode::Pending,
        });
        Ok(FilterAction::Continue)
    }

    async fn on_response(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if ctx.get_filter_state::<ReviewState>().is_none() {
            return Ok(FilterAction::Continue);
        }
        let Some(response) = ctx.response_header.as_deref_mut() else {
            return Ok(FilterAction::Continue);
        };
        let mode = response_mode(response);
        let rewrites = !matches!(mode, ResponseMode::Passthrough);
        if rewrites {
            // Adding `safeguard_results` changes the representation, so its
            // length, validator, and digests no longer match.
            response.headers.remove(http::header::CONTENT_LENGTH);
            response.headers.remove(http::header::ETAG);
            for header in ["content-digest", "content-md5", "digest", "repr-digest"] {
                response.headers.remove(header);
            }
            ctx.response_headers_modified = true;
        } else {
            debug!("response cannot be reviewed; forwarding without safeguard_results");
        }
        if let Some(state) = ctx.get_filter_state_mut::<ReviewState>() {
            state.mode = mode;
        }
        Ok(FilterAction::Continue)
    }

    async fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        let Some(mut state) = ctx.remove_filter_state::<ReviewState>() else {
            return Ok(FilterAction::Continue);
        };
        let runtime = SubrequestRuntime::from_context(ctx);
        match &state.mode {
            ResponseMode::Stream(_) => self.on_stream_chunk(&runtime, &mut state, body, end_of_stream).await,
            ResponseMode::Buffered(_) if matches!(ctx.response_body_mode, BodyMode::StreamBuffer { .. }) => {
                self.on_core_buffered_chunk(&runtime, &mut state, body, end_of_stream)
                    .await;
            },
            ResponseMode::Buffered(_) => self.on_buffered_chunk(&runtime, &mut state, body, end_of_stream).await,
            ResponseMode::Pending | ResponseMode::Passthrough => {},
        }
        if !end_of_stream && !matches!(state.mode, ResponseMode::Passthrough) {
            ctx.insert_filter_state(state);
        }
        Ok(FilterAction::Continue)
    }
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Choose how to handle the response body from its headers.
fn response_mode(response: &praxis_filter::Response) -> ResponseMode {
    if !response.status.is_success() || !has_identity_encoding(&response.headers) {
        return ResponseMode::Passthrough;
    }
    let content_type = response
        .headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    if crate::is_event_stream_content_type(content_type) {
        ResponseMode::Stream(Box::default())
    } else if crate::is_json_content_type(content_type) {
        ResponseMode::Buffered(Vec::new())
    } else {
        ResponseMode::Passthrough
    }
}

/// Drop `dangerous-tool-use-*` tokens from the caller's `anthropic-beta`
/// header; the backend no longer receives the review.
fn strip_review_beta(ctx: &mut HttpFilterContext<'_>) {
    let mut found = false;
    let kept: Vec<&str> = ctx
        .request
        .headers
        .get_all(&ANTHROPIC_BETA_HEADER)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .filter(|token| {
            let review = safeguards::is_review_beta(token);
            found |= review;
            !review
        })
        .collect();
    if !found {
        return;
    }
    if kept.is_empty() {
        ctx.request_headers_to_remove.push(ANTHROPIC_BETA_HEADER);
    } else if let Ok(value) = HeaderValue::from_str(&kept.join(",")) {
        ctx.request_headers_to_set.push((ANTHROPIC_BETA_HEADER, value));
    }
}

/// Whether the body may carry a `dangerous_tool_use` review, checked before
/// parsing so other requests are not parsed twice.
///
/// Requests with the paired `dangerous-tool-use-*` beta value are parsed
/// without this check, so a type spelled with JSON escapes is still served.
/// A body that escapes the type and omits the beta value is not served; the
/// refusals name it.
fn contains_review_marker(bytes: &[u8]) -> bool {
    const MARKER: &[u8] = classify::DANGEROUS_TOOL_USE.as_bytes();
    bytes.windows(MARKER.len()).any(|window| window == MARKER)
}

/// Bounded label for a Core transport failure.
fn transport_failure_kind(failure: CalloutTransportFailure) -> &'static str {
    match failure {
        CalloutTransportFailure::AdmissionTimeout => "admission_timeout",
        CalloutTransportFailure::CircuitOpen => "circuit_open",
        CalloutTransportFailure::Connect => "connect",
        CalloutTransportFailure::Io => "io",
        CalloutTransportFailure::InvalidRequest => "invalid_request",
        CalloutTransportFailure::DeadlineExceeded => "timeout",
        CalloutTransportFailure::ResponseTooLarge { .. } => "response_too_large",
        _ => "transport",
    }
}

/// Log the review outcome as counts only.
fn log_review(calls: usize, review: &Review) {
    match review {
        Review::Verdicts(verdicts) => {
            let flagged = verdicts
                .values()
                .filter(|verdict| matches!(verdict, Verdict::Flagged(_)))
                .count();
            debug!(calls, verdicts = verdicts.len(), flagged, "classifier review complete");
        },
        Review::InputTooLong => debug!(calls, "classifier review input exceeds the configured bound"),
        Review::Failed => debug!(calls, "classifier review failed"),
    }
}
