// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Responses API to Chat Completions translation.

mod config;

/// Finite provider error normalization.
mod error;

/// Incremental Chat Completions SSE to Responses SSE conversion.
pub(crate) mod stream;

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

use async_trait::async_trait;
use bytes::Bytes;
use praxis_filter::{
    BodyAccess, BodyMode, FilterAction, FilterError, HttpFilter, HttpFilterContext, Rejection,
    SelectedUpstreamBodyOutcome, SubRequestResponseMode, parse_filter_config,
};
use tracing::{debug, trace, warn};

use self::{
    config::{ResponsesToChatCompletionsConfig, build_config},
    error::normalize_provider_error,
    stream::{SnapshotInputs, StreamConverter},
};
use super::{
    agentic_loop::{
        AgenticBudgetPolicy,
        budget::{input_charge, output_charge},
    },
    body_limits::rewritten_body_too_large_rejection,
    bounded_json_size, enforce_agentic_stream_guard,
    error::{responses_error_body, responses_error_rejection},
    state::ResponsesState,
};
use crate::{
    RecordAiMetadata as _,
    classifier::is_responses_create,
    json_body::MAX_JSON_BODY_BYTES,
    openai::{
        responses::routes::{self as responses_routes, ResponsesOperation},
        translation::{
            chat_completions::{
                LOGPROB_BYTES_ERROR, ResponseContext, TranslationError, chat_response_to_response_resource,
                responses_state_to_chat_request_with_options,
            },
            reasoning::{ReasoningLossyFeature, ReasoningOptions, ReasoningTranslationOptions},
        },
    },
    operation::Transport,
};

/// Conservative allowance for the owned Chat request tree and its serialized body.
const CHAT_REQUEST_SOURCE_MULTIPLIER: usize = 8;
/// Map, message, and serializer capacity needed even for a short text input.
const CHAT_REQUEST_FIXED_RESERVE: usize = 4_096;
/// Request-phase admission error before any translated body is built.
const CHAT_REQUEST_OVERFLOW: &str = "Chat request translation exceeds a processing limit set by the platform administrator. Shorten `input` or remove unused `tools`. If you need to send the full request, ask your platform administrator to increase the request translation budget.";
/// Response-phase admission error before a buffered Chat body is parsed.
const CHAT_RESPONSE_OVERFLOW: &str = "Chat response translation exceeds a processing limit. Try lowering `max_output_tokens`, shortening `input` or `instructions`, or removing unused `tools`. If it persists, ask your platform administrator to increase the response translation budget.";
/// Reserve client-owned request fields cloned into opening and terminal snapshots.
const CHAT_STREAM_ECHO_MULTIPLIER: usize = 16;
/// Part of that reserve covers encoded opening and terminal snapshots in flight.
const CHAT_STREAM_OUTPUT_ECHO_MULTIPLIER: usize = 4;
/// Fixed share of the error reserve available for one encoded SSE callback.
const CHAT_STREAM_OUTPUT_BASE_ALLOWANCE: usize = 8_192;
/// Capacity for the one bounded error terminal if a stream exhausts its ledger.
const CHAT_STREAM_ERROR_RESERVE: usize = 16_384;
/// Vec growth on a one-byte partial frame can exceed the wire multiplier.
const CHAT_STREAM_MIN_TRANSIENT_CHARGE: usize = 256;
/// This filter's state for one translated exchange, kept in `filter_state`
/// from request translation until the response body ends. Absent means the
/// request was not translated, so its response is left alone.
struct Exchange {
    /// Responses resource creation timestamp, once the translated request
    /// is forwarded.
    created_at: Option<u64>,
    /// How the response body is translated, once its headers arrive.
    response: Option<ResponseTranslation>,
}

/// How a translated request's response body is translated back.
enum ResponseTranslation {
    /// A finite body, translated at end of stream.
    Finite(FiniteResponse),
    /// A Chat Completions SSE stream, converted incrementally. `None` once
    /// the converter is released after a failed callback.
    Stream(Option<Box<StreamConverter>>),
    /// A stream whose aggregate budget overflowed: later provider callbacks
    /// are dropped.
    StreamBudgetFailed,
}

/// A finite provider response, selected while response headers are mutable.
#[derive(Clone, Copy)]
enum FiniteResponse {
    /// A successful Chat Completions response.
    Success,
    /// A provider error with its upstream status.
    Error(http::StatusCode),
}

/// The creation timestamp recorded for this exchange's Responses resource.
fn recorded_created_at(ctx: &HttpFilterContext<'_>) -> Option<u64> {
    ctx.get_filter_state::<Exchange>()?.created_at
}

/// Final emitted bytes stay charged through downstream response filters and
/// can be released if another Chat inference round starts on this request.
struct ChatStreamOutputHandoff(usize);

/// Translates canonical Responses create requests for a Chat Completions backend.
///
/// The filter consumes the classification metadata and `ResponsesState`
/// produced by `openai_responses_request`.
/// It converts the enriched request to Chat Completions wire format, converts
/// successful Chat responses back to Responses resources while preserving
/// well-formed URL citations on assistant text and normalizing finite provider
/// errors while preserving their HTTP status.
///
/// Citation offsets follow the [Chat Completions message annotation
/// schema](https://platform.openai.com/docs/api-reference/chat/object#chat/object-message)'s
/// character indexes, which describes an inclusive end index. The filter also
/// accepts an end equal to the text length for providers that use exclusive
/// ends and forwards either form without shifting the offsets. Unsupported or
/// malformed annotations are skipped individually, and unknown fields on valid
/// citations are preserved. Citation offsets are resolved against string
/// content. For multipart Chat messages, the filter translates the content
/// parts and omits message-level citations.
/// Requests that include `message.output_text.logprobs` enable Chat Completions
/// `logprobs` independently of the optional `top_logprobs` count.
/// Supported hosted web-search tools are exposed to the Chat backend as a
/// private, bounded `web_search` function. Returned calls are restored to
/// canonical `web_search_call` output before downstream agentic filters run.
/// Streaming Chat Completions SSE responses, including citation annotations,
/// are translated incrementally into Responses SSE events by an internal state
/// machine that reuses the finite translation builders for the terminal snapshot.
/// A token or content-filter limit preserves the response's `incomplete`
/// status even when search arguments are unfinished. The interrupted search
/// item has status `failed` and no action, and is never dispatched.
///
/// Output text logprobs require integer arrays for `bytes` on the token and
/// every top alternative. Chat's nullable byte representation cannot be carried
/// faithfully into Responses: finite translation fails closed, and streaming
/// translation emits `response.failed` before emitting the unsupported token.
/// Include-only requests can therefore fail when a backend returns `bytes: null`
/// or other non-integer byte arrays; previously those requests did not ask Chat
/// for probabilities. Retry without requesting `message.output_text.logprobs`
/// or use a backend that returns integer byte arrays.
///
/// Requests that include `message.output_text.logprobs` enable Chat Completions
/// `logprobs` independently of the optional `top_logprobs` count. The translator
/// omits choice logprobs from finite messages and stream chunks that carry
/// reasoning, refusals, tool calls, or audio. After non-text stream output it
/// also omits detached logprobs until a text-only delta arrives.
///
/// Only `createResponse` has a Chat Completions translation. Any other
/// Responses HTTP operation that reaches this filter (compact, count input
/// tokens, cancel, get, delete, list input items) is rejected with a 400
/// naming the operation rather than forwarded to the Chat backend. An
/// operation an earlier filter answers first (for example
/// `openai_responses_store` serving the cancel, get, delete, and
/// list-input-items operations where configured) never reaches this guard.
/// WebSocket upgrades never reach it.
///
/// Configure `path_rewrite` after this filter when the upstream endpoint must
/// change from `/v1/responses` to `/v1/chat/completions`.
///
/// Function tools omit null `description` and `parameters` fields from the
/// outgoing Chat definition. Supplied strings and parameter objects, including
/// empty values and nulls inside a parameter schema, are preserved.
///
/// Requests using `previous_response_id` require
/// `openai_responses_store` and `openai_responses_rehydrate` earlier in the
/// request pipeline. The filter fails closed if stored history has not been
/// resolved, preventing a continuation from silently losing prior turns.
/// For finite web-search loops, place `openai_web_search_dispatch` and
/// `openai_agentic_loop` before this filter in an iterative-router step. The
/// reverse response order then restores the hosted call before those filters
/// inspect it.
///
/// The optional `reasoning` block selects a dialect that promotes raw
/// chain-of-thought returned by the backend into a Responses `reasoning`
/// output item. The default dialect `none` performs no extraction and
/// preserves only portable Chat Completions fields. The `vllm` dialect
/// reads the current `message.reasoning` field (falling back to the deprecated
/// `message.reasoning_content` alias) and emits it as a reasoning item whose
/// `content` is `reasoning_text`. Raw reasoning is never placed in the item
/// summary, which is reserved for safe summaries. No current dialect can
/// generate a safe summary, so `reasoning.summary: "auto"` (and the deprecated
/// `reasoning.generate_summary`) is treated as best effort and satisfied by
/// emitting no summary items, while an explicit value such as `"concise"` or
/// `"detailed"` is rejected, so the capability gap stays loud. Streaming responses
/// translate `delta.reasoning` (or `delta.reasoning_content`) incrementally into
/// `response.reasoning_text.delta` events under the same byte limit. On continuation,
/// raw reasoning is replayed into the following assistant turn's `reasoning` field,
/// preserving its ordinary `content`. Reasoning-only output becomes a standalone
/// assistant message at a turn boundary or end of input. Reasoning input requires
/// an enabled dialect and non-empty raw `reasoning_text` content; encrypted,
/// summary-only, and malformed items are rejected before forwarding.
///
/// The Chat Completions translation treats `reasoning.mode: "standard"` like an
/// omitted mode. Other explicit modes are rejected unless the operator enables
/// `allow_lossy_features: [reasoning_mode]`, which discards them. The rejection
/// identifies the requested mode. The adapter
/// does not report an effective mode because the backend does not confirm one.
///
/// The vLLM dialect replays available reasoning from all turns. When a request
/// specifies a context, finite and streaming responses report `all_turns` with
/// that dialect. The adapter rejects `current_turn` and rejects `all_turns` with
/// dialect `none` unless the operator enables
/// `allow_lossy_features: [reasoning_context]`. With dialect `none` the response
/// omits the effective context because reasoning replay is disabled.
///
/// To emit translated SSE events incrementally, this filter forces the
/// reconciled response body mode to `Stream` for the entire filter chain. The
/// protocol layer reconciles a single chain-wide response body mode with no
/// per-filter provenance, so this downgrade cannot be scoped to one neighbor: it
/// overrides every response filter's `StreamBuffer` requirement, not only
/// `openai_responses_store`'s. Only compose response-body filters after this one
/// that tolerate incremental fragments; `openai_stream_events` and
/// `openai_responses_store` are compatible because they persist streamed turns
/// from the accumulator, not a buffered body, whereas any other response-body
/// rewriter needing the complete buffered body would instead receive fragments.
///
/// # Streaming through the agentic loop
///
/// Because this filter runs inside the iterative router, it always declares the
/// streaming subrequest capability and selects the transport per request from
/// the effective `stream` bit: an effective `"stream": true` request uses
/// Praxis's typed streaming transport, and a buffered request uses the buffered
/// transport. Selecting streaming keeps each translated per-round stream internal
/// to the router instead of delivering the whole upstream SSE body to
/// `openai_agentic_loop` as one buffered blob — a blob is not a Responses
/// resource, so the loop could not detect a returned `web_search_call` and would
/// terminate before any search dispatches. With streaming, `openai_web_search_dispatch`
/// dispatches the search, inference resumes, and `openai_stream_events` (placed
/// first in the step) composes one client-facing Responses SSE lifecycle across
/// the model, search, and resumed model output.
/// Every response filter co-located in a step with this one must therefore use
/// `BodyMode::Stream`; a static `StreamBuffer` filter in the same step must
/// instead buffer dynamically (see `openai_file_search_dispatch`).
///
/// # YAML
///
/// ```yaml
/// filter: openai_responses_to_chat_completions
/// ```
///
/// # Full YAML
///
/// ```yaml
/// filter: openai_responses_to_chat_completions
/// max_rewritten_body_bytes: 67108864
/// reasoning:
///   dialect: vllm
///   max_reasoning_bytes: 65536
/// # Optional and intentionally lossy: explicitly permits discarding current_turn.
/// allow_lossy_features: [reasoning_context]
/// ```
pub struct ResponsesToChatCompletionsFilter {
    /// Parsed and validated body limits.
    config: ResponsesToChatCompletionsConfig,
}

/// Serialized outbound Chat Completions body paired with its effective `stream`
/// bit, captured during translation so transport selection never re-parses it.
type TranslatedRequest = (Vec<u8>, bool);

impl ResponsesToChatCompletionsFilter {
    /// Create the filter from YAML configuration.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] when the configuration contains unknown fields
    /// or an invalid body-size limit.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let parsed = if config.is_null() {
            ResponsesToChatCompletionsConfig::default()
        } else {
            parse_filter_config("openai_responses_to_chat_completions", config)?
        };
        Ok(Box::new(Self {
            config: build_config(parsed)?,
        }))
    }

    /// Build and size-check the owned Chat Completions request body, returning
    /// it alongside the effective outbound `stream` bit.
    ///
    /// The `stream` flag is read once from the in-memory translated value rather
    /// than re-deserializing the serialized bytes: translation copies `stream`
    /// verbatim from the client request (`map_stream_options`), so this is the
    /// same bit the backend sees, and the outbound body can carry multi-MB of
    /// rehydrated history we must not parse twice.
    fn translated_request_bytes(
        &self,
        ctx: &mut HttpFilterContext<'_>,
    ) -> Result<Result<TranslatedRequest, SelectedUpstreamBodyOutcome>, FilterError> {
        if !reserve_chat_request_source(ctx) {
            return Ok(Err(chat_request_budget_rejection()));
        }
        let translated = match translate_canonical_state(ctx, &self.config.reasoning, &self.config.allow_lossy_features)
        {
            Ok(value) => value,
            Err(outcome) => return Ok(Err(outcome)),
        };
        let stream = translated.get("stream") == Some(&serde_json::Value::Bool(true));
        if !reserve_chat_request_wire(ctx, &translated) {
            return Ok(Err(chat_request_budget_rejection()));
        }
        let serialized = serde_json::to_vec(&translated)
            .map_err(|error| -> FilterError { format!("openai_responses_to_chat_completions: {error}").into() })?;
        if serialized.len() > self.config.max_rewritten_body_bytes {
            debug!(
                body_bytes = serialized.len(),
                max_bytes = self.config.max_rewritten_body_bytes,
                "translated request body exceeds maximum size"
            );
            let rejection = rewritten_body_too_large_rejection(
                serialized.len(),
                self.config.max_rewritten_body_bytes,
                Some(
                    "Shorten `input` or remove unused `tools`. If you need to send the full request, ask your platform administrator to increase the translated request size limit.",
                ),
            );
            return Ok(Err(SelectedUpstreamBodyOutcome::Reject(rejection)));
        }
        Ok(Ok((serialized, stream)))
    }

    /// Transform one fully buffered finite provider response.
    fn transform_finite_response(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        finite: FiniteResponse,
    ) -> Result<FilterAction, FilterError> {
        match finite {
            FiniteResponse::Error(status) => {
                transform_provider_error(status, body, self.config.max_rewritten_body_bytes)?;
                Ok(FilterAction::Continue)
            },
            FiniteResponse::Success => self.transform_success_response(ctx, body),
        }
    }

    /// Translate a complete finite provider body, after reserving its parse
    /// and echo against the request budget.
    fn finish_finite_response(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        finite: FiniteResponse,
    ) -> Result<FilterAction, FilterError> {
        if !reserve_finite_chat_response(ctx, body.as_deref().unwrap_or_default()) {
            *body = None;
            ctx.record_ai_metadata("responses.skip_persist", "true");
            return Ok(FilterAction::Reject(responses_error_rejection(
                502,
                "server_error",
                CHAT_RESPONSE_OVERFLOW,
            )));
        }
        self.transform_finite_response(ctx, body, finite)
    }

    /// Convert and size-check a successful finite Chat response.
    fn transform_success_response(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        match translate_success_response(ctx, body.as_deref().unwrap_or_default(), &self.config.reasoning) {
            Ok(translated) if translated.len() <= self.config.max_rewritten_body_bytes => {
                *body = Some(translated);
                Ok(FilterAction::Continue)
            },
            Ok(translated) => {
                debug!(
                    body_bytes = translated.len(),
                    max_bytes = self.config.max_rewritten_body_bytes,
                    "translated response body exceeds maximum size"
                );
                Err("openai_responses_to_chat_completions: translated response exceeds maximum size".into())
            },
            Err(error) => reject_finite_translation_error(ctx, body, error.as_ref()),
        }
    }

    /// Install the streaming SSE converter while response headers are mutable.
    ///
    /// Rejects unsupported representations (non-`200`, content-encoded, or
    /// ranged) before headers commit and fails closed when the response id or
    /// creation timestamp is unavailable.
    #[expect(
        clippy::unnecessary_wraps,
        reason = "mirrors the fallible response dispatch handlers so on_response can return every branch uniformly with `?`/`return`"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "response setup keeps validation, budget admission, and converter installation in order"
    )]
    fn install_stream_converter(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        let streaming_requested = request_is_streaming(ctx);
        let Some(status) = ctx.response_header.as_ref().map(|response| response.status) else {
            return Ok(FilterAction::Continue);
        };
        if !streaming_requested {
            return Ok(sse_for_non_streaming_rejection());
        }
        if status != http::StatusCode::OK || has_unsupported_success_representation(ctx) {
            return Ok(FilterAction::Reject(responses_error_rejection(
                502,
                "server_error",
                "upstream provider returned an unsupported response representation. Ask your platform administrator to check the backend response status, content type, and encoding.",
            )));
        }
        let Some((response_id, created_at)) = stream_identity(ctx) else {
            return Ok(FilterAction::Reject(missing_pipeline_state()));
        };
        let Some(output_allowance) = reserve_chat_stream_snapshots(ctx) else {
            ctx.record_ai_metadata("responses.skip_persist", "true");
            return Ok(FilterAction::Reject(responses_error_rejection(
                502,
                "server_error",
                CHAT_RESPONSE_OVERFLOW,
            )));
        };
        // Downgrade the reconciled pipeline body mode to `Stream`. A downstream
        // `openai_responses_store` declares `StreamBuffer`, so without this the
        // protocol layer buffers the raw first chunk and, when the store
        // releases the stream, flushes that raw chunk verbatim — discarding this
        // filter's translation of it. Opting out of buffering lets each
        // translated chunk flow incrementally; the store still persists streamed
        // turns from the `openai_stream_events` accumulator, not the body buffer.
        //
        // This body mode is reconciled chain-wide with no per-filter provenance,
        // so the downgrade cannot be scoped to `openai_responses_store`: it applies
        // to every response filter. Composing any other downstream response-body
        // rewriter that needs the complete buffered body is therefore unsupported
        // (see the filter's "Response body mode" documentation).
        //
        // `set_response_body_mode` ratchets modes up only (StreamBuffer > Stream)
        // and cannot express this downgrade, so assign the field directly. The
        // protocol layer's `clamp_body_mode_to_ceiling` documents this exact
        // opt-out as always memory-safe.
        ctx.response_body_mode = BodyMode::Stream;
        prepare_transformed_stream_headers(ctx);
        let mut converter = StreamConverter::new(
            response_id,
            created_at,
            self.config.stream_limits(),
            self.config.reasoning,
        );
        converter.set_include_obfuscation(
            ctx.extensions
                .get::<ResponsesState>()
                .and_then(|state| state.request_body.pointer("/stream_options/include_obfuscation"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true),
        );
        converter.budget_output_allowance = output_allowance;
        resume_stream(ctx, Box::new(converter));
        Ok(FilterAction::Continue)
    }

    /// Translate one streaming response body callback incrementally.
    ///
    /// Emits only the Responses SSE events completed by the current chunk;
    /// partial provider framing is never forwarded. Recoverable translation
    /// failures surface as a `response.failed` event from the converter, so only
    /// internal serialization failures propagate as [`FilterError`].
    #[expect(
        clippy::too_many_lines,
        reason = "one callback reserves, converts, settles, and publishes a single stream chunk"
    )]
    fn transform_stream_response(
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        let converter = match ctx.get_filter_state_mut::<Exchange>().and_then(|e| e.response.as_mut()) {
            Some(ResponseTranslation::StreamBudgetFailed) => {
                *body = None;
                return Ok(FilterAction::Continue);
            },
            Some(ResponseTranslation::Stream(converter)) => converter.take(),
            Some(ResponseTranslation::Finite(_)) | None => None,
        };
        let Some(mut converter) = converter else {
            return Ok(FilterAction::Continue);
        };
        // The converter owns incomplete Chat SSE framing before it produces a
        // Responses event for the downstream accumulator to charge. Reserve the
        // source chunk first, including JSON-node and semantic-state headroom.
        let budgeted = ctx
            .extensions
            .get::<ResponsesState>()
            .is_some_and(|state| state.simple_budget.is_some());
        if budgeted && !release_chat_stream_output_handoff(ctx, &mut converter) {
            return Ok(chat_stream_budget_error(ctx, body));
        }
        let transient_charge = if budgeted {
            let charge = body
                .as_deref()
                .map_or(Some(0), |bytes| {
                    input_charge(bytes)?
                        .max(CHAT_STREAM_MIN_TRANSIENT_CHARGE)
                        .checked_add(converter.budget_framing_growth_charge()?)
                })
                .and_then(|source| source.checked_add(converter.budget_closeout_growth_charge()?));
            let admitted = ctx
                .extensions
                .get_mut::<ResponsesState>()
                .and_then(|state| state.simple_budget.as_mut())
                .is_some_and(|budget| charge.is_some_and(|charge| budget.reserve_additional_input(charge)));
            if !admitted {
                return Ok(chat_stream_budget_error(ctx, body));
            }
            charge.unwrap_or(0)
        } else {
            0
        };
        let now = ctx.time_source.now().as_secs();
        let Some(state) = ctx.extensions.get::<ResponsesState>() else {
            return Err(
                "openai_responses_to_chat_completions: missing Responses state for streaming translation".into(),
            );
        };
        // `input` was moved out of `request_body` at state init (#1618); rebuild the
        // client's input once for this stream so lifecycle snapshots echo it without
        // every heartbeat callback reconstructing it.
        converter.ensure_echoed_input(state);
        let inputs = SnapshotInputs {
            request_body: &state.request_body,
            tools: &state.tools,
            // The effective client-visible choice: the agentic-preserved original
            // when set, otherwise the canonical request choice. Both retain the
            // hosted form even after openai_file_search_dispatch lowers
            // request_body for the backend.
            original_tool_choice: state.original_tool_choice.as_ref().or(Some(&state.tool_choice)),
            citation_files: Some(&state.citation_files),
            citation_staging_limit: state.simple_budget.map(|budget| budget.remaining_bytes().unwrap_or(0)),
            now,
        };

        let mut out = Vec::new();
        if let Some(chunk) = body.take()
            && let Some(events) = converter.push(&chunk, &inputs)?
        {
            out.extend_from_slice(&events);
        }
        if end_of_stream && let Some(events) = converter.finish(&inputs)? {
            out.extend_from_slice(&events);
        }

        record_stream_reasoning_replay(ctx, &mut converter);
        if budgeted {
            let Some(mut reserved) = converter.budget_retained_charge.checked_add(transient_charge) else {
                return Ok(chat_stream_budget_error(ctx, body));
            };
            let Some(live) = (if end_of_stream {
                Some(0)
            } else {
                converter.budget_live_charge()
            }) else {
                return Ok(chat_stream_budget_error(ctx, body));
            };
            // The initial echo reserve already includes a bounded output
            // projection. Keep any excess charged across the downstream handoff.
            let output_charge = if out.is_empty() {
                0
            } else {
                out.capacity().saturating_sub(converter.budget_output_allowance)
            };
            let Some(retained) = live.checked_add(output_charge) else {
                return Ok(chat_stream_budget_error(ctx, body));
            };
            // The projection was reserved before conversion. Actual Vec
            // capacity can be higher; charge any remainder before handing the
            // translated body to downstream filters.
            let additional = retained.saturating_sub(reserved);
            if additional != 0 {
                let admitted = ctx
                    .extensions
                    .get_mut::<ResponsesState>()
                    .and_then(|state| state.simple_budget.as_mut())
                    .is_some_and(|budget| budget.reserve_additional_input(additional));
                if !admitted {
                    return Ok(chat_stream_budget_error(ctx, body));
                }
                reserved = retained;
            }
            let settled = ctx
                .extensions
                .get_mut::<ResponsesState>()
                .and_then(|state| state.simple_budget.as_mut())
                .is_some_and(|budget| budget.settle_additional_input(reserved, retained));
            if !settled {
                return Ok(chat_stream_budget_error(ctx, body));
            }
            converter.budget_retained_charge = retained;
            converter.budget_output_handoff_charge = output_charge;
            if end_of_stream && output_charge != 0 {
                ctx.extensions.insert(ChatStreamOutputHandoff(output_charge));
            }
        }

        if let Some(item_id) = converter.take_file_citation_rewrite_id()
            && let Some(state) = ctx.extensions.get_mut::<ResponsesState>()
        {
            state.streamed_file_citation_rewrites.insert(item_id);
        }
        *body = (!out.is_empty()).then(|| Bytes::from(out));
        if !end_of_stream {
            resume_stream(ctx, converter);
        }
        Ok(FilterAction::Continue)
    }
}

/// Reserve the request fields cloned into the opening pair and terminal
/// snapshots before the first Chat callback can create either resource.
#[expect(
    clippy::too_many_lines,
    reason = "one atomic reservation keeps snapshot measurement and ledger admission together"
)]
fn reserve_chat_stream_snapshots(ctx: &mut HttpFilterContext<'_>) -> Option<usize> {
    if let Some(handoff) = ctx.extensions.remove::<ChatStreamOutputHandoff>()
        && !ctx
            .extensions
            .get_mut::<ResponsesState>()
            .and_then(|state| state.simple_budget.as_mut())
            .is_some_and(|budget| budget.settle_additional_input(handoff.0, 0))
    {
        return None;
    }
    let Some(state) = ctx.extensions.get::<ResponsesState>() else {
        return ctx.extensions.get::<AgenticBudgetPolicy>().is_none().then_some(0);
    };
    if state.simple_budget.is_none() {
        return ctx.extensions.get::<AgenticBudgetPolicy>().is_none().then_some(0);
    }
    let charges = (|| {
        let request = bounded_json_size(&state.request_body, MAX_JSON_BODY_BYTES)
            .ok()
            .flatten()?;
        let tools = bounded_json_size(&state.tools, MAX_JSON_BODY_BYTES).ok().flatten()?;
        let choice = bounded_json_size(
            state.original_tool_choice.as_ref().unwrap_or(&state.tool_choice),
            MAX_JSON_BODY_BYTES,
        )
        .ok()
        .flatten()?;
        // `input` was moved out of `request_body` at init (#1618); the lifecycle
        // snapshots echo it back, so include the retained input in the projection.
        let input = bounded_json_size(&state.input, MAX_JSON_BODY_BYTES).ok().flatten()?;
        let source = request.checked_add(tools)?.checked_add(choice)?.checked_add(input)?;
        let reserve = source
            .checked_mul(CHAT_STREAM_ECHO_MULTIPLIER)?
            .checked_add(CHAT_STREAM_ERROR_RESERVE)?;
        let output_allowance = source
            .checked_mul(CHAT_STREAM_OUTPUT_ECHO_MULTIPLIER)?
            .checked_add(CHAT_STREAM_OUTPUT_BASE_ALLOWANCE)?;
        Some((reserve, output_allowance))
    })();
    let (charge, output_allowance) = charges?;
    ctx.extensions
        .get_mut::<ResponsesState>()
        .and_then(|state| state.simple_budget.as_mut())
        .and_then(|budget| budget.reserve_additional_input(charge).then_some(output_allowance))
}

/// The previous translated chunk has passed the downstream filters before
/// this callback begins, so its handoff charge can leave this owner's ledger.
fn release_chat_stream_output_handoff(ctx: &mut HttpFilterContext<'_>, converter: &mut StreamConverter) -> bool {
    let charge = converter.budget_output_handoff_charge;
    let Some(retained) = converter.budget_retained_charge.checked_sub(charge) else {
        return false;
    };
    if charge != 0
        && !ctx
            .extensions
            .get_mut::<ResponsesState>()
            .and_then(|state| state.simple_budget.as_mut())
            .is_some_and(|budget| budget.settle_additional_input(charge, 0))
    {
        return false;
    }
    converter.budget_retained_charge = retained;
    converter.budget_output_handoff_charge = 0;
    true
}

/// Hand the stream converter back to this exchange for the next callback.
fn resume_stream(ctx: &mut HttpFilterContext<'_>, converter: Box<StreamConverter>) {
    if let Some(exchange) = ctx.get_filter_state_mut::<Exchange>() {
        exchange.response = Some(ResponseTranslation::Stream(Some(converter)));
    }
}

/// The streaming body runs inside IRR, which discards response-body rejections.
/// Publish a sticky error and let the downstream stream owner emit it at EOS.
fn chat_stream_budget_error(ctx: &mut HttpFilterContext<'_>, body: &mut Option<Bytes>) -> FilterAction {
    *body = None;
    if let Some(exchange) = ctx.get_filter_state_mut::<Exchange>() {
        exchange.response = Some(ResponseTranslation::StreamBudgetFailed);
    }
    ctx.record_ai_metadata("responses.stream_error_code", "server_error");
    ctx.record_ai_metadata("responses.stream_error_message", CHAT_RESPONSE_OVERFLOW);
    ctx.record_ai_metadata("responses.skip_persist", "true");
    super::fs_arm_stream_stop(ctx);
    FilterAction::Continue
}

/// Reserve the independently owned Chat tree before request translation builds it.
/// The source consists of the canonical request plus enriched conversation turns;
/// the fixed allowance covers the new map and message wrappers for a short input.
fn reserve_chat_request_source(ctx: &mut HttpFilterContext<'_>) -> bool {
    let charge = {
        let Some(state) = ctx.extensions.get::<ResponsesState>() else {
            return true;
        };
        if state.simple_budget.is_none() {
            return true;
        }
        (|| {
            bounded_json_size(&state.request_body, MAX_JSON_BODY_BYTES)
                .ok()
                .flatten()?
                .checked_add(bounded_json_size(&state.messages, MAX_JSON_BODY_BYTES).ok().flatten()?)?
                .checked_mul(CHAT_REQUEST_SOURCE_MULTIPLIER)?
                .checked_add(CHAT_REQUEST_FIXED_RESERVE)
        })()
    };
    charge.is_some_and(|charge| {
        ctx.extensions
            .get_mut::<ResponsesState>()
            .and_then(|state| state.simple_budget.as_mut())
            .is_some_and(|budget| budget.reserve_additional_input(charge))
    })
}

/// The translated tree is still live when its outbound wire Vec is allocated.
fn reserve_chat_request_wire(ctx: &mut HttpFilterContext<'_>, translated: &serde_json::Value) -> bool {
    if ctx
        .extensions
        .get::<ResponsesState>()
        .is_none_or(|state| state.simple_budget.is_none())
    {
        return true;
    }
    let charge = bounded_json_size(translated, MAX_JSON_BODY_BYTES)
        .ok()
        .flatten()
        .and_then(|bytes| bytes.checked_mul(2));
    charge.is_some_and(|charge| {
        ctx.extensions
            .get_mut::<ResponsesState>()
            .and_then(|state| state.simple_budget.as_mut())
            .is_some_and(|budget| budget.reserve_additional_input(charge))
    })
}

/// Reject a Chat request whose additional translation owners cannot be reserved.
fn chat_request_budget_rejection() -> SelectedUpstreamBodyOutcome {
    SelectedUpstreamBodyOutcome::Reject(responses_error_rejection(
        413,
        "invalid_request_error",
        CHAT_REQUEST_OVERFLOW,
    ))
}

/// Reserve a parsed Chat tree and the derived Responses tree before JSON parse.
/// The loop subsequently charges the translated Responses wire independently.
fn reserve_finite_chat_response(ctx: &mut HttpFilterContext<'_>, body: &[u8]) -> bool {
    let echo_charge = {
        let Some(state) = ctx.extensions.get::<ResponsesState>() else {
            return true;
        };
        if state.simple_budget.is_none() {
            return true;
        }
        // `input` was moved out of `request_body` at init (#1618), so size the echo
        // from the parameters plus the retained input snapshot the resource rebuilds.
        bounded_json_size(&state.request_body, MAX_JSON_BODY_BYTES)
            .ok()
            .flatten()
            .and_then(|params| params.checked_add(bounded_json_size(&state.input, MAX_JSON_BODY_BYTES).ok().flatten()?))
            .and_then(|bytes| bytes.checked_mul(4))
    };
    let charge = echo_charge.and_then(|echo| output_charge(body)?.checked_add(echo));
    charge.is_some_and(|charge| {
        ctx.extensions
            .get_mut::<ResponsesState>()
            .and_then(|state| state.simple_budget.as_mut())
            .is_some_and(|budget| budget.reserve_additional_input(charge))
    })
}

#[async_trait]
#[expect(
    clippy::too_many_lines,
    reason = "the adapter owns request transport selection and finite and streaming response translation"
)]
impl HttpFilter for ResponsesToChatCompletionsFilter {
    fn name(&self) -> &'static str {
        "openai_responses_to_chat_completions"
    }

    fn selected_upstream_request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        // Accept up to the absolute ceiling; the pipeline's body_limits
        // decides the real raw cap. max_rewritten_body_bytes bounds only
        // the translated body this filter produces.
        BodyMode::StreamBuffer {
            max_bytes: Some(MAX_JSON_BODY_BYTES),
        }
    }

    fn response_body_mode(&self) -> BodyMode {
        BodyMode::Stream
    }

    fn response_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn may_select_streaming_subrequest_response(&self) -> bool {
        // This filter runs inside the iterative router and always advertises the
        // streaming subrequest capability. The transport is chosen per request in
        // the selected-upstream body hook from the effective `stream` bit: an effective
        // `"stream": true` request streams so each translated per-round stream
        // stays internal to the router (letting `openai_agentic_loop` parse it and
        // dispatch tools), and a buffered request buffers. A build-time flag would
        // make a `stream: true` request silently buffer — and so fail to dispatch
        // the search — by default, so the capability is declared unconditionally.
        true
    }

    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    async fn on_response(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if ctx.get_filter_state::<Exchange>().is_none() {
            return Ok(FilterAction::Continue);
        }

        if is_sse_response(ctx) {
            if ctx.response_header.as_ref().map(|response| response.status) == Some(http::StatusCode::OK) {
                return self.install_stream_converter(ctx);
            }
            return Ok(non_ok_sse_rejection());
        }

        if is_non_sse_streaming_success(ctx) {
            return Ok(non_sse_success_for_streaming_rejection());
        }

        let finite = match finite_response_transform(ctx) {
            Ok(Some(finite)) => finite,
            Ok(None) => return Ok(FilterAction::Continue),
            Err(action) => return Ok(action),
        };

        if let Some(exchange) = ctx.get_filter_state_mut::<Exchange>() {
            exchange.response = Some(ResponseTranslation::Finite(finite));
        }
        // Cap core's raw response buffer before the body callback can preflight
        // the Chat parse tree and translated Responses resource.
        if let Some(policy) = ctx.extensions.get::<AgenticBudgetPolicy>() {
            ctx.response_body_mode = BodyMode::StreamBuffer {
                max_bytes: Some(policy.max_irr_response_bytes().min(MAX_JSON_BODY_BYTES)),
            };
        } else {
            ctx.set_response_body_mode(BodyMode::StreamBuffer {
                max_bytes: Some(MAX_JSON_BODY_BYTES),
            });
        }
        prepare_transformed_response_headers(ctx);

        Ok(FilterAction::Continue)
    }

    async fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        let action = match ctx.get_filter_state::<Exchange>().and_then(|e| e.response.as_ref()) {
            Some(ResponseTranslation::Stream(_) | ResponseTranslation::StreamBudgetFailed) => {
                Self::transform_stream_response(ctx, body, end_of_stream)
            },
            Some(&ResponseTranslation::Finite(finite)) if end_of_stream => {
                self.finish_finite_response(ctx, body, finite)
            },
            Some(ResponseTranslation::Finite(_)) | None => Ok(FilterAction::Continue),
        };
        if end_of_stream {
            ctx.remove_filter_state::<Exchange>();
        }
        action
    }

    async fn on_selected_upstream_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<SelectedUpstreamBodyOutcome, FilterError> {
        if let Some(outcome) = request_disposition(ctx) {
            return Ok(outcome);
        }
        let (serialized, stream) = match self.translated_request_bytes(ctx)? {
            Ok(result) => result,
            Err(outcome) => return Ok(outcome),
        };
        ctx.request_headers_to_remove.push(http::header::ACCEPT_ENCODING);
        *body = Some(Bytes::from(serialized));
        ctx.insert_filter_state(Exchange {
            created_at: None,
            response: None,
        });
        select_terminal_response_mode(ctx, stream);
        if let Some(rejection) = enforce_agentic_stream_guard(ctx) {
            return Ok(SelectedUpstreamBodyOutcome::Reject(rejection));
        }
        let now = ctx.time_source.now().as_secs();
        let created_at = ctx
            .extensions
            .get_mut::<ResponsesState>()
            .map_or(now, |state| *state.response_created_at.get_or_insert(now));
        if let Some(exchange) = ctx.get_filter_state_mut::<Exchange>() {
            exchange.created_at = Some(created_at);
        }

        Ok(SelectedUpstreamBodyOutcome::Continue)
    }
}

/// Align the typed Praxis response transport with the effective outbound
/// `stream` bit.
///
/// `stream` is the bit copied verbatim from the client Responses request into
/// the translated Chat Completions body, captured during translation instead of
/// re-deserializing the (potentially multi-MB) outbound body. It selects the
/// transport matching the bytes left for the backend: incremental typed
/// streaming for an SSE request, buffered otherwise. Selecting streaming is what
/// keeps each translated per-round stream internal to the iterative router —
/// buffering it would deliver the whole SSE body to `openai_agentic_loop` as an
/// opaque blob it cannot parse as a Responses resource, so the loop would
/// terminate before `openai_web_search_dispatch` ever dispatches.
fn select_terminal_response_mode(ctx: &mut HttpFilterContext<'_>, stream: bool) {
    let mode = if stream {
        SubRequestResponseMode::Streaming
    } else {
        SubRequestResponseMode::Buffered
    };
    ctx.set_subrequest_response_mode(mode);
}

/// Decide whether the current request should translate, pass through
/// untouched, or fail closed.
fn request_disposition(ctx: &HttpFilterContext<'_>) -> Option<SelectedUpstreamBodyOutcome> {
    if !is_responses_create(&ctx.request.method, ctx.request.uri.path()) {
        return Some(reject_untranslatable_operation(ctx));
    }
    match ctx.filter_metadata.get("openai_responses_request.format") {
        Some("openai_responses") => None,
        Some(format) => {
            trace!(
                format,
                "leaving a request classified as a different API format untranslated"
            );
            Some(SelectedUpstreamBodyOutcome::Continue)
        },
        None if ctx
            .extensions
            .get::<ResponsesState>()
            .is_some_and(|state| state.response_id.is_some()) =>
        {
            trace!("using canonical Responses state across an iterative router metadata boundary");
            None
        },
        None => {
            warn!(
                prerequisite = "openai_responses_request",
                "request pipeline state is unavailable"
            );
            Some(SelectedUpstreamBodyOutcome::Reject(missing_pipeline_state()))
        },
    }
}

/// Convert the request filter's canonical state to a Chat request value.
fn translate_canonical_state(
    ctx: &HttpFilterContext<'_>,
    reasoning: &ReasoningOptions,
    allow_lossy_features: &[ReasoningLossyFeature],
) -> Result<serde_json::Value, SelectedUpstreamBodyOutcome> {
    let Some(state) = ctx.extensions.get::<ResponsesState>() else {
        warn!(
            prerequisite = "openai_responses_request",
            "request pipeline state is unavailable"
        );
        return Err(SelectedUpstreamBodyOutcome::Reject(missing_pipeline_state()));
    };
    ensure_previous_response_rehydrated(state)?;
    // Read the *outbound* tools/tool_choice through the accessor so a
    // `openai_client_tool_compat`-lowered request (rich client tools rewritten to
    // private `function` tools in `request_body` only) translates the lowered view
    // a function-only Chat backend can accept, not the canonical rich types that
    // are retained for response-side restore (issue #1206). For every non-compat
    // flow `request_body` mirrors canonical state, so this read is unchanged there.
    responses_state_to_chat_request_with_options(
        &state.request_body,
        &state.messages,
        state.request_tools(),
        state.request_tool_choice(),
        ReasoningTranslationOptions::new(reasoning, allow_lossy_features),
    )
    .map_err(|error| {
        if matches!(&error, TranslationError::UnsupportedReasoningMode(_)) {
            debug!(
                field = "reasoning.mode",
                "Responses request cannot be represented by Chat Completions"
            );
        } else {
            debug!(error = %error, "Responses request cannot be represented by Chat Completions");
        }
        SelectedUpstreamBodyOutcome::Reject(responses_error_rejection(
            400,
            "invalid_request_error",
            &error.to_string(),
        ))
    })
}

/// Require stored history before translating a continuation request.
fn ensure_previous_response_rehydrated(state: &ResponsesState) -> Result<(), SelectedUpstreamBodyOutcome> {
    if state.previous_response_id.is_some() && !state.history_rehydrated {
        warn!(
            prerequisite = "openai_responses_rehydrate",
            "previous_response_id was not resolved before Chat Completions translation"
        );
        return Err(SelectedUpstreamBodyOutcome::Reject(missing_pipeline_state()));
    }
    Ok(())
}

/// Return the client stream preference captured by the classifier.
fn request_is_streaming(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.filter_metadata.get("openai_responses_request.stream").map_or_else(
        || {
            ctx.extensions
                .get::<ResponsesState>()
                .and_then(|state| state.request_body.get("stream"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
        },
        |value| value == "true",
    )
}

/// Detect an SSE media type while response headers are still available.
fn is_sse_response(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.response_header
        .as_ref()
        .and_then(|response| response.headers.get(http::header::CONTENT_TYPE))
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("text/event-stream"))
}

/// Return whether a streaming request received a successful non-SSE response.
fn is_non_sse_streaming_success(ctx: &HttpFilterContext<'_>) -> bool {
    request_is_streaming(ctx)
        && ctx.response_header.as_ref().map(|response| response.status) == Some(http::StatusCode::OK)
}

/// Normalize a finite provider error using the response-phase status snapshot.
fn transform_provider_error(
    status: http::StatusCode,
    body: &mut Option<Bytes>,
    max_rewritten_body_bytes: usize,
) -> Result<(), FilterError> {
    let normalized = normalize_provider_error(status, body.as_deref().unwrap_or_default());
    let mut transformed = responses_error_body(&normalized.code, &normalized.message);
    if transformed.len() > max_rewritten_body_bytes {
        let fallback = normalize_provider_error(status, &[]);
        transformed = responses_error_body(&fallback.code, &fallback.message);
    }
    if transformed.len() > max_rewritten_body_bytes {
        return Err("openai_responses_to_chat_completions: normalized provider error exceeds maximum size".into());
    }
    *body = Some(transformed);
    Ok(())
}

/// Select finite success or error handling while response headers are mutable.
fn finite_response_transform(ctx: &HttpFilterContext<'_>) -> Result<Option<FiniteResponse>, FilterAction> {
    let Some(status) = ctx.response_header.as_ref().map(|response| response.status) else {
        return Ok(None);
    };
    if is_sse_response(ctx) {
        return Ok(None);
    }
    if status.is_success() {
        if status != http::StatusCode::OK || has_unsupported_success_representation(ctx) {
            return Err(FilterAction::Reject(responses_error_rejection(
                502,
                "server_error",
                "upstream provider returned an unsupported response representation. Ask your platform administrator to check the backend response status, content type, and encoding.",
            )));
        }
        return Ok(Some(FiniteResponse::Success));
    }
    Ok((status.is_client_error() || status.is_server_error()).then_some(FiniteResponse::Error(status)))
}

/// Return whether a successful finite body cannot be safely translated.
fn has_unsupported_success_representation(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.response_header.as_ref().is_some_and(|response| {
        response.headers.contains_key(http::header::CONTENT_ENCODING)
            || response.headers.contains_key(http::header::CONTENT_RANGE)
    })
}

/// Remove representation metadata invalidated by replacing a finite body.
fn prepare_transformed_response_headers(ctx: &mut HttpFilterContext<'_>) {
    if let Some(response) = &mut ctx.response_header {
        response.headers.remove(http::header::CONTENT_LENGTH);
        response.headers.remove(http::header::CONTENT_ENCODING);
        response.headers.remove(http::header::CONTENT_RANGE);
        response.headers.remove(http::header::ETAG);
        for header in ["content-digest", "content-md5", "digest", "repr-digest"] {
            response.headers.remove(header);
        }
        response.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("application/json"),
        );
        ctx.response_headers_modified = true;
    }
}

/// Retain the translator's turn boundary for stored replay across IRR re-entry.
fn record_stream_reasoning_replay(ctx: &mut HttpFilterContext<'_>, converter: &mut StreamConverter) {
    if let Some(reasoning_index) = converter.take_replay_reasoning_index()
        && let Some(state) = ctx.extensions.get_mut::<ResponsesState>()
    {
        // Match the stream accumulator's output offset. Request extensions
        // survive IRR re-entry and are visible to the outer response store.
        let start = state.accumulated_output.len();
        state.translated_reasoning_replay.push(start..=start + reasoning_index);
    }
}

/// Read the response id and creation timestamp needed to seed the converter.
fn stream_identity(ctx: &HttpFilterContext<'_>) -> Option<(String, u64)> {
    let state = ctx.extensions.get::<ResponsesState>();
    let response_id = ctx
        .filter_metadata
        .get("responses.response_id")
        .map(str::to_owned)
        .or_else(|| state.and_then(|state| state.response_id.clone()))?;
    let created_at = recorded_created_at(ctx).or_else(|| state.and_then(|state| state.response_created_at))?;
    Some((response_id, created_at))
}

/// Strip representation metadata invalidated by rewriting a streaming body while
/// preserving the `text/event-stream` media type shared by both SSE formats.
fn prepare_transformed_stream_headers(ctx: &mut HttpFilterContext<'_>) {
    if let Some(response) = &mut ctx.response_header {
        response.headers.remove(http::header::CONTENT_LENGTH);
        response.headers.remove(http::header::CONTENT_ENCODING);
        response.headers.remove(http::header::CONTENT_RANGE);
        response.headers.remove(http::header::ETAG);
        for header in ["content-digest", "content-md5", "digest", "repr-digest"] {
            response.headers.remove(header);
        }
        response.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        ctx.response_headers_modified = true;
    }
}

/// Convert a finite successful Chat response into a Responses resource.
fn translate_success_response(
    ctx: &HttpFilterContext<'_>,
    body: &[u8],
    reasoning: &ReasoningOptions,
) -> Result<Bytes, FilterError> {
    let state = ctx
        .extensions
        .get::<ResponsesState>()
        .ok_or_else(|| -> FilterError { "openai_responses_to_chat_completions: missing Responses state".into() })?;
    let response_id = ctx
        .filter_metadata
        .get("responses.response_id")
        .or(state.response_id.as_deref())
        .ok_or_else(|| -> FilterError { "openai_responses_to_chat_completions: missing response id".into() })?;
    let created_at = recorded_created_at(ctx)
        .or(state.response_created_at)
        .ok_or_else(|| -> FilterError { "openai_responses_to_chat_completions: missing creation timestamp".into() })?;
    let mut response_context =
        ResponseContext::from_responses_request(&state.request_body, response_id.to_owned(), created_at)
            .with_completed_at(ctx.time_source.now().as_secs())
            .with_reasoning_options(*reasoning);
    // Echo the client's canonical tool declarations, not the backend-lowered forms
    // that openai_file_search_dispatch writes into request_body (e.g. a hosted
    // `file_search` tool lowered to a private `function`). This mirrors how the
    // outbound request is built from `state.tools`/`state.tool_choice`.
    response_context.tools = &state.tools;
    response_context.tool_choice = state.original_tool_choice.as_ref().or(Some(&state.tool_choice));
    // `input` was moved out of `request_body` at state init (#1618), so echo the
    // client's input onto the resource from the shared history instead. `None`
    // leaves `from_responses_request`'s absent-input default in place.
    let echoed_input = super::request_input::input_echo_value(state);
    if let Some(echoed_input) = echoed_input.as_ref() {
        response_context.input = Some(echoed_input);
    }
    let provider_response: serde_json::Value = serde_json::from_slice(body)
        .map_err(|error| -> FilterError { format!("openai_responses_to_chat_completions: {error}").into() })?;
    // Keep translation errors typed until the finite handler can classify them.
    let translated = chat_response_to_response_resource(&provider_response, &response_context)?;
    let serialized = serde_json::to_vec(&translated)
        .map_err(|error| -> FilterError { format!("openai_responses_to_chat_completions: {error}").into() })?;
    Ok(Bytes::from(serialized))
}

/// Report unrepresentable token bytes without exposing the provider payload.
fn reject_finite_translation_error(
    ctx: &mut HttpFilterContext<'_>,
    body: &mut Option<Bytes>,
    error: &(dyn std::error::Error + 'static),
) -> Result<FilterAction, FilterError> {
    warn!(error = %error, "upstream provider returned an invalid Chat Completions response");
    if !matches!(
        error.downcast_ref::<TranslationError>(),
        Some(TranslationError::UnsupportedLogprobBytes)
    ) {
        return Err(format!("openai_responses_to_chat_completions: invalid Chat Completions response: {error}").into());
    }
    *body = None;
    ctx.record_ai_metadata("responses.skip_persist", "true");
    Ok(FilterAction::Reject(responses_error_rejection(
        500,
        "server_error",
        LOGPROB_BYTES_ERROR,
    )))
}

/// Build the fail-closed action for an SSE backend body on a non-streaming
/// request.
///
/// The client sent `stream:false` and expects a single finite JSON response. An
/// SSE backend body cannot satisfy that contract, and the finite path cannot
/// parse it as JSON, so fail closed with a finite error rather than translate it
/// into a Responses event stream the client never requested.
fn sse_for_non_streaming_rejection() -> FilterAction {
    FilterAction::Reject(responses_error_rejection(
        502,
        "server_error",
        "upstream provider returned a streaming response for a non-streaming request. Ask your platform administrator to route requests to a backend that honors `stream`.",
    ))
}

/// Reject a successful finite response that cannot satisfy a streaming client.
fn non_sse_success_for_streaming_rejection() -> FilterAction {
    FilterAction::Reject(responses_error_rejection(
        502,
        "server_error",
        "upstream provider returned a non-streaming success response for a streaming request. Set `stream` to false if you can use a buffered response, or ask your platform administrator to route requests to a backend that supports streaming.",
    ))
}

/// Reject a provider error stream without leaking Chat Completions framing.
fn non_ok_sse_rejection() -> FilterAction {
    FilterAction::Reject(responses_error_rejection(
        502,
        "server_error",
        "upstream provider returned an error event stream. Ask your platform administrator to check why the backend returned an SSE response for an HTTP error.",
    ))
}

/// Reject a non-create Responses HTTP operation, or pass through traffic
/// that is not a Responses operation at all.
///
/// Matches the route registry under `Transport::Http` so the guard does not
/// depend on `ai_operation` being in the pipeline. WebSocket upgrades never
/// reach this point; how the surrounding pipeline keeps them away (native
/// WebSocket route, `iterative_request_router` body requirement, or exact-path
/// router) is config-specific and documented in the filter's pipeline notes.
fn reject_untranslatable_operation(ctx: &HttpFilterContext<'_>) -> SelectedUpstreamBodyOutcome {
    if let Some(matched) =
        responses_routes::match_route(ctx.request.method.as_str(), ctx.request.uri.path(), Transport::Http)
        && matched.spec.operation != ResponsesOperation::CreateResponse
    {
        debug!(
            operation_id = matched.spec.operation_id(),
            "rejecting Responses operation with no Chat Completions translation"
        );
        return SelectedUpstreamBodyOutcome::Reject(untranslatable_rejection(matched.spec.operation));
    }
    // No registry match under `Transport::Http` (e.g. a plain `GET /v1/responses`,
    // which is registered only as the WebSocket handshake) passes through
    // unchanged, as does non-Responses traffic.
    SelectedUpstreamBodyOutcome::Continue
}

/// Client-facing label for a rejected Responses operation.
fn client_facing_operation_label(operation: ResponsesOperation) -> &'static str {
    match operation {
        ResponsesOperation::CompactConversation => "compact",
        ResponsesOperation::CountInputTokens => "count input tokens",
        ResponsesOperation::CancelResponse => "cancel",
        ResponsesOperation::GetResponse => "get response",
        ResponsesOperation::DeleteResponse => "delete response",
        ResponsesOperation::ListInputItems => "list input items",
        ResponsesOperation::CreateResponse | ResponsesOperation::CreateResponseWebSocket => "create response",
    }
}

/// Build the rejection for an untranslatable Responses operation.
fn untranslatable_rejection(operation: ResponsesOperation) -> Rejection {
    let label = client_facing_operation_label(operation);
    responses_error_rejection(
        400,
        "invalid_request_error",
        &format!(
            "The '{label}' operation is not supported on this route. \
             Ask your administrator to configure a native Responses endpoint \
             for this operation.",
        ),
    )
}

/// Build the fail-closed [`Rejection`] for missing classifier or validator state.
fn missing_pipeline_state() -> Rejection {
    responses_error_rejection(
        500,
        "server_error",
        "Request pipeline state is unavailable. Ask your platform administrator to check that the route prepares the Responses request and resolves any referenced history before translation.",
    )
}
