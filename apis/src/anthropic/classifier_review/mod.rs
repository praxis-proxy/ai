// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Serves Claude Code's server-side auto-mode classifier review inside Praxis.
//!
//! In auto mode Claude Code can ask the server to review each tool call: the
//! request carries the `safeguards` field with a `dangerous-tool-use-*`
//! `anthropic-beta` value, and the response must carry `safeguard_results`.
//! Only Anthropic's API performs that review, and Claude Code 2.1.337 refuses
//! every reviewed call when a backend cannot return a verdict. This filter
//! takes the review off the request, forwards the rest to the backend, judges
//! the response's tool calls with an operator-configured classifier model, and
//! returns the verdicts in `safeguard_results`.

mod classify;
mod config;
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
    BodyAccess, BodyMode, CalloutOutcome, CalloutResponse, ChainBindingContext, ClusterRef, FilterAction, FilterError,
    FilterPipeline, FilteredSubrequestExecutor, HttpFilter, HttpFilterContext, RequestExtensions, StagedCluster,
    SubrequestRuntime, parse_filter_config,
};
use serde_json::Value;
use tracing::{debug, warn};

use self::{
    classify::{Review, ReviewRequest, ToolCall, Verdict},
    config::{ClassifierReviewConfig, FILTER_NAME, ValidatedConfig, build_config},
    stream::{ReviewInput, StreamReview},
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
/// `safeguards` value stays on the request, where the refusals apply. When the response
/// completes, it sends the response's `tool_use` calls, the client's
/// `classifier_context`, and recent user-authored text to the classifier model
/// on `cluster`, and adds `safeguard_results` with one verdict per call: in the
/// final `message_delta` of a stream, or at the top level of a JSON message.
/// A response without tool calls gets an empty verdict set and no callout.
///
/// Place it before `anthropic_messages_protocol` and any translation filter, so
/// it sees the request before translation and the response after translation
/// back to Anthropic Messages. `anthropic_messages_protocol` and
/// `anthropic_messages_to_chat_completions` stop refusing the review once this
/// filter serves it.
///
/// When the classifier gives no usable answer, `on_failure: unsupported` tells
/// the client the review does not run for this session, and
/// `on_failure: unavailable` refuses only the calls of that response. Calls the
/// classifier leaves out are refused as `unavailable`, and calls whose prompt
/// exceeds `max_classifier_input_bytes` as `input_too_long`. A call the
/// classifier judges more than once is flagged if any verdict flags it. A
/// streaming response ends with an Anthropic `error` event when it is
/// malformed or an event exceeds `max_body_bytes`.
///
/// The classifier call runs when the response's stop reason arrives, so it
/// adds its latency before the client sees the end of the turn. It holds a
/// worker thread while it runs, so the filter requires
/// `runtime.work_stealing: true`; Praxis AI rejects the configuration at
/// startup and reload otherwise.
///
/// # YAML
///
/// ```yaml
/// filter: anthropic_classifier_review
/// cluster: classifier
/// model: guard-model
/// ```
///
/// # Full YAML
///
/// ```yaml
/// filter: anthropic_classifier_review
/// cluster: classifier
/// path: /v1/chat/completions
/// model: guard-model
/// timeout_ms: 15000
/// on_failure: unsupported
/// max_body_bytes: 16777216
/// max_classifier_input_bytes: 262144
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
        let validated = build_config(&raw)?;
        Ok(Self {
            cluster: binding
                .cluster(&raw.cluster)
                .map_err(|err| format!("{FILTER_NAME}: cluster '{}': {err}", raw.cluster))?,
            outbound: Arc::new(binding.bind_chain(&raw.outbound_chain)?),
            client,
            config: validated,
        })
    }

    /// Review `calls` and build the `safeguard_results` value.
    ///
    /// `on_response_body` is synchronous, so the callout is driven with
    /// `block_in_place`, as `ai_guardrails` does for response screening.
    fn review_blocking(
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
            match classify::classifier_request_body(
                &self.config.model,
                &self.config.system_prompt,
                request,
                calls,
                self.config.max_classifier_input_bytes,
            ) {
                None => Review::InputTooLong,
                Some(body) => self.run_callout(runtime.clone(), body),
            }
        };
        log_review(calls.len(), &review);
        classify::safeguard_results(calls, &review, self.config.on_failure)
    }

    /// Run the classifier callout on the current worker thread.
    fn run_callout(&self, runtime: SubrequestRuntime, body: Vec<u8>) -> Review {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            warn!("classifier review needs a Tokio runtime");
            return Review::Failed;
        };
        if handle.runtime_flavor() != tokio::runtime::RuntimeFlavor::MultiThread {
            warn!("classifier review needs the multi-thread Tokio runtime");
            return Review::Failed;
        }
        tokio::task::block_in_place(|| handle.block_on(self.call_classifier(runtime, body)))
    }

    /// Send one classifier request and parse its verdicts.
    #[expect(clippy::large_stack_frames, reason = "the executor future is boxed before polling")]
    async fn call_classifier(&self, runtime: SubrequestRuntime, body: Vec<u8>) -> Review {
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
        let outcome = Box::pin(executor.run_classified(&self.outbound, &request, extensions, deadline)).await;
        self.interpret(outcome)
    }

    /// Map a classifier callout outcome to a review.
    fn interpret<E>(&self, outcome: Result<CalloutOutcome, E>) -> Review {
        let cluster = self.cluster.name();
        match outcome {
            Ok(CalloutOutcome::Response(CalloutResponse::Buffered(response)))
                if (200..300).contains(&response.status) =>
            {
                classify::parse_verdicts(&response.body).map_or_else(
                    |reason| {
                        warn!(cluster, reason, "classifier answer is unusable");
                        Review::Failed
                    },
                    Review::Verdicts,
                )
            },
            Ok(CalloutOutcome::Response(CalloutResponse::Buffered(response))) => {
                warn!(cluster, status = response.status, "classifier returned non-2xx");
                Review::Failed
            },
            Ok(_) => {
                warn!(cluster, "classifier response was too large or streamed");
                Review::Failed
            },
            Err(_) => {
                warn!(cluster, "classifier callout failed");
                Review::Failed
            },
        }
    }

    /// Review a buffered JSON message and add `safeguard_results`.
    fn review_message(&self, runtime: &SubrequestRuntime, request: &ReviewRequest, bytes: &[u8]) -> Option<Bytes> {
        let message: Value = serde_json::from_slice(bytes).ok()?;
        if message.get("type").and_then(Value::as_str) != Some("message") {
            return None;
        }
        let results = {
            let calls = classify::tool_calls_in_message(&message);
            self.review_blocking(runtime, request, &calls, false)
        };
        if message.get(classify::SAFEGUARD_RESULTS).is_none() {
            return append_safeguard_results(bytes, &results).map(Bytes::from);
        }
        // The backend never received the review, so its field is replaced.
        let mut message = message;
        message
            .as_object_mut()?
            .insert(classify::SAFEGUARD_RESULTS.to_owned(), results);
        serde_json::to_vec(&message).ok().map(Bytes::from)
    }

    /// Handle one chunk of a JSON response that Core buffers.
    ///
    /// A filter that selected `StreamBuffer` (the Chat Completions translator,
    /// for a JSON response) has Core accumulate the body and pass all of it to
    /// this hook at end of stream; earlier chunks are not forwarded.
    fn on_core_buffered_chunk(
        &self,
        ctx: &HttpFilterContext<'_>,
        state: &mut ReviewState,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) {
        if !end_of_stream {
            return;
        }
        let runtime = SubrequestRuntime::from_context(ctx);
        if let Some(reviewed) = body
            .as_deref()
            .and_then(|bytes| self.review_message(&runtime, &state.request, bytes))
        {
            *body = Some(reviewed);
        }
        state.mode = ResponseMode::Passthrough;
    }

    /// Handle one chunk of a buffered JSON response.
    fn on_buffered_chunk(
        &self,
        ctx: &HttpFilterContext<'_>,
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
        let runtime = SubrequestRuntime::from_context(ctx);
        *body = Some(
            self.review_message(&runtime, &state.request, &buffered)
                .unwrap_or_else(|| Bytes::from(buffered)),
        );
        state.mode = ResponseMode::Passthrough;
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
        BodyMode::StreamBuffer {
            max_bytes: Some(self.config.max_body_bytes),
        }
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
        let Some(bytes) = body.as_deref().filter(|bytes| contains_review_marker(bytes)) else {
            return Ok(FilterAction::Continue);
        };
        let Ok(Value::Object(mut object)) = serde_json::from_slice::<Value>(bytes) else {
            return Ok(FilterAction::Continue);
        };
        let Some(request) = classify::take_review_request(&mut object) else {
            return Ok(FilterAction::Continue);
        };
        let rebuilt = serde_json::to_vec(&object)
            .map_err(|error| FilterError::from(format!("{FILTER_NAME}: request serialization failed: {error}")))?;
        debug!(
            user_segments = request.user_text.len(),
            has_context = !request.context.is_null(),
            "serving server-side classifier review"
        );
        *body = Some(Bytes::from(rebuilt));
        strip_review_beta(ctx);
        // The response must reach this filter unencoded to be reviewed.
        ctx.request_headers_to_set
            .push((ACCEPT_ENCODING, HeaderValue::from_static("identity")));
        ctx.extensions.insert(safeguards::ReviewServed);
        ctx.insert_filter_state(ReviewState {
            request,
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
            response.headers.remove(http::header::CONTENT_LENGTH);
            response.headers.remove(http::header::ETAG);
            ctx.response_headers_modified = true;
        } else {
            debug!("response cannot be reviewed; forwarding without safeguard_results");
        }
        if let Some(state) = ctx.get_filter_state_mut::<ReviewState>() {
            state.mode = mode;
        }
        Ok(FilterAction::Continue)
    }

    fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        let Some(mut state) = ctx.remove_filter_state::<ReviewState>() else {
            return Ok(FilterAction::Continue);
        };
        match &mut state.mode {
            ResponseMode::Stream(review) => {
                let runtime = SubrequestRuntime::from_context(ctx);
                let request = &state.request;
                let chunk = body.take().unwrap_or_default();
                let output = review.push(
                    &chunk,
                    end_of_stream,
                    self.config.max_body_bytes,
                    &mut |input: ReviewInput<'_>| self.review_blocking(&runtime, request, input.calls, input.too_long),
                );
                *body = Some(Bytes::from(output));
                if end_of_stream && !review.reviewed() {
                    debug!("stream ended without a stop reason; no safeguard_results attached");
                }
            },
            ResponseMode::Buffered(_) if matches!(ctx.response_body_mode, BodyMode::StreamBuffer { .. }) => {
                self.on_core_buffered_chunk(ctx, &mut state, body, end_of_stream);
            },
            ResponseMode::Buffered(_) => self.on_buffered_chunk(ctx, &mut state, body, end_of_stream),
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

/// Add `"safeguard_results": results` to a JSON object's bytes.
///
/// The rest of the body is kept byte for byte, so tool inputs reach the client
/// as the model generated them, including numbers `serde_json` cannot hold
/// exactly. Returns `None` when `bytes` does not end with an object.
fn append_safeguard_results(bytes: &[u8], results: &Value) -> Option<Vec<u8>> {
    let close = bytes.iter().rposition(|byte| !byte.is_ascii_whitespace())?;
    let (head, tail) = bytes.split_at(close);
    if tail.first() != Some(&b'}') {
        return None;
    }
    let mut output = Vec::with_capacity(bytes.len().saturating_add(256));
    output.extend_from_slice(head);
    output.extend_from_slice(b",\"");
    output.extend_from_slice(classify::SAFEGUARD_RESULTS.as_bytes());
    output.extend_from_slice(b"\":");
    serde_json::to_writer(&mut output, results).ok()?;
    output.extend_from_slice(tail);
    Some(output)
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
/// parsing so other requests are not parsed twice. A body that spells the
/// type with JSON escapes is not served, and the refusals still apply to it.
fn contains_review_marker(bytes: &[u8]) -> bool {
    const MARKER: &[u8] = classify::DANGEROUS_TOOL_USE.as_bytes();
    bytes.windows(MARKER.len()).any(|window| window == MARKER)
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
