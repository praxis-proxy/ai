// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Compact filter: token counting and context window management.
//!
//! When a request's `context_management` contains a compaction
//! configuration and the token count exceeds the specified threshold,
//! this filter summarizes the conversation history via a sub-request
//! to an inference backend, replacing it with a single compaction
//! item. Runs after `rehydrate` (which populates messages and
//! previous usage) and after `openai_tool_parse`. Place
//! `openai_file_resolve` and `openai_doc_extract` before compact so
//! rewritten current-turn content is what compaction preserves.
//!
//! # Scope
//!
//! Compaction applies in two scenarios:
//!
//! - **Reactive** — multi-turn requests where `openai_responses_rehydrate` has loaded stored conversation history, i.e.
//!   requests that include `previous_response_id` or `conversation`. Single-turn requests (no stored history, even with
//!   `context_management` set) are released without compaction because there is no prior history to summarize.
//! - **Explicit** — `POST /v1/responses/compact`, which summarizes any previously stored response (plus optional inline
//!   `input`) regardless of rehydration, returning a `response.compaction` object. `model` is the only required field,
//!   so a schema-valid empty conversation is compacted as a no-op (issue #1139).
//!
//! See [`CompactFilter`] for the full description of both scenarios.
//!
//! Praxis runs `StreamBuffer` body hooks before header-phase request
//! filters. Configuration therefore requires an explicit
//! `allow_pre_security_callout: true` acknowledgement and should only
//! be used behind an outer authentication and authorization boundary.

pub(super) mod config;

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

use std::{borrow::Cow, collections::HashSet, time::Duration};

use async_trait::async_trait;
use base64::Engine as _;
use bytes::Bytes;
use praxis_filter::{
    BodyAccess, BodyMode, BoundUpstreamBodyOutcome, CalloutOutcome, CalloutResponse, ChainBindingContext, ClusterRef,
    FilterAction, FilterError, FilterPipeline, FilteredSubrequestExecutor, HttpFilter, HttpFilterContext,
    RequestExtensions, StagedCluster, SubrequestRuntime, parse_filter_config,
};
use serde_json::Value;
use tracing::{debug, warn};

use self::config::{CompactFilterConfig, ValidatedConfig, build_config};
use super::{
    agentic_loop::{
        AgenticBudgetPolicy,
        budget::{SimpleBudget, input_charge},
    },
    bound_body_outcome,
    error::{response_not_found_message, responses_error_rejection},
    history::MessageHistory,
    is_explicit_compact_request,
    state::{ResponsesState, mark_local_compaction_item},
};
use crate::{
    RecordAiMetadata as _,
    callout_policy::OnFailure,
    json_body::MAX_JSON_BODY_BYTES,
    model_field::{self, DUPLICATE_MODEL_MESSAGE, ParseError},
    state_owner::{StateOwner, require_state_owner},
    store::{OwnerScopedResponseStore, ResponseRecord, ResponseStoreRegistry, StoreError},
    subrequest::{self, SubRequest, SubRequestClient},
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Maximum response body size for summarization callouts (1 MiB).
const MAX_SUMMARIZATION_RESPONSE_BYTES: usize = 1_048_576;

/// Account for tokenization, rendered text, callout JSON, and the replacement
/// history while the original decoded history remains live.
const COMPACTION_SOURCE_MULTIPLIER: usize = 128;

/// A buffered callout can contain one JSON node per byte. Reserve space for
/// its transport, parsed tree, summary, base64 item, and history copies before
/// allowing the subrequest to read that many bytes.
const COMPACTION_RESPONSE_MULTIPLIER: usize = 320;

/// Store decoding can expand each raw JSON byte into a map or Vec node. This
/// allowance also covers the decoded record and subsequent history copies.
const COMPACTION_STORE_MULTIPLIER: usize = 512;

/// Reserve response-object assembly, Store serialization, and the returned
/// body before creating another owned projection of the compaction result.
const COMPACTION_PERSIST_MULTIPLIER: usize = 512;

/// Minimum allowed `compact_threshold` for compaction (1,000 tokens).
const MIN_COMPACT_THRESHOLD: u64 = 1_000; // 1,000 tokens

/// System prompt for the summarization call.
const SUMMARIZATION_SYSTEM_PROMPT: &str = "\
Summarize the following conversation concisely. \
Preserve all key facts, decisions, code snippets, \
user preferences, and important context. The summary \
will replace the full conversation history, so it must \
capture everything needed to continue coherently.";

pub use crate::openai::translation::chat_completions::DEFAULT_SUMMARY_PREFIX;

// -----------------------------------------------------------------------------
// CompactionParams
// -----------------------------------------------------------------------------

/// Parsed compaction parameters from the request's `context_management`.
#[derive(Debug, Eq, PartialEq)]
struct CompactionParams {
    /// Token threshold above which compaction triggers.
    compact_threshold: u64,
    /// Optional model override for the summarization call.
    compaction_model: Option<String>,
}

/// Distinguish budget exhaustion from other callout failures.
#[derive(Debug)]
enum SummarizationError {
    /// The response exceeded the effective byte cap.
    ResponseTooLarge,
    /// The configured timeout could not be represented as a deadline.
    InvalidDeadline,
    /// The outbound chain or executor returned an error.
    ExecutorError,
    /// The outbound chain selected streaming for a buffered callout.
    StreamingResponse,
    /// The executor returned an outcome this callout does not handle.
    UnsupportedOutcome,
}

/// Result of a successful summarization callout.
struct Summarization {
    /// The generated summary text.
    content: String,
    /// The callout's Chat Completions `usage` object, when reported.
    usage: Option<Value>,
}

// -----------------------------------------------------------------------------
// CompactFilter
// -----------------------------------------------------------------------------

/// Summarizes conversation history when the token count exceeds a
/// configured threshold.
///
/// `compact_threshold` in `context_management` must be an integer
/// of at least 1000. Invalid or missing `compact_threshold` values
/// produce an `invalid_request_error`.
///
/// Compaction applies in two scenarios:
///
/// - **Rehydrated history** - stored history loaded via `previous_response_id` or `conversation`. Only the stored
///   history is summarized; the current turn is preserved.
///
/// - **Explicit compact** - `POST /v1/responses/compact` with a required `model` and an optional inline `input`
///   conversation and/or `previous_response_id`. Loads any stored history, appends the inline input, summarizes the
///   combined conversation, and returns a `response.compaction` object (with `output` and `usage`) per the OpenAI
///   contract. A schema-valid empty conversation is not rejected: no callout is made and a no-op compaction is
///   persisted (issue #1139).
///
/// Direct input requests (full conversation in `input` with no stored history) skip reactive compaction because
/// `state.input == state.messages` - there is no separable "current turn" to preserve after summarization.
/// Requests without rehydrated history are released without compaction.
///
/// Explicit compact owns its body parse, including the budgeted handoff where
/// `openai_responses_request` releases before its duplicate-model check. A
/// compact body that repeats its top-level `model` is refused with HTTP 400
/// before any stored history is loaded or summarization call is made.
///
/// On listeners with `openai_agentic_loop.max_retained_bytes`, explicit compact
/// uses a bounded Store read and caps the summarization response before it is
/// buffered. Source expansion and persistence are charged to one request-wide
/// budget. An overflow returns 413 before the next payload owner is created.
///
/// Praxis runs `StreamBuffer` body hooks before header-phase request
/// filters. This filter therefore requires
/// `allow_pre_security_callout: true` and should only be used behind
/// an outer authentication and authorization boundary.
///
/// # YAML
///
/// ```yaml
/// filter: openai_responses_compact
/// allow_pre_security_callout: true
/// cluster: inference-backend
/// default_model: llama3.2:1b
/// ```
///
/// # Full YAML
///
/// ```yaml
/// filter: openai_responses_compact
/// allow_pre_security_callout: true
/// cluster: inference-backend
/// path: /v1/chat/completions
/// default_model: gpt-4o-mini
/// tiktoken_encoding: cl100k_base
/// summary_prefix: "[Previous conversation summary]\n\n"
/// timeout_ms: 30000
/// on_failure: closed
/// status_on_error: 502
/// ```
pub struct CompactFilter {
    /// HTTP client for the summarization inference call.
    client: SubRequestClient,
    /// Bound summarization cluster.
    cluster: ClusterRef,
    /// Per-instance outbound filters.
    outbound: std::sync::Arc<FilterPipeline>,
    /// Validated filter configuration.
    config: ValidatedConfig,
}

impl CompactFilter {
    /// Create a filter from parsed YAML config.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if config validation fails.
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
        for removed in ["inference_url", "allow_private_inference_url"] {
            if config.get(removed).is_some() {
                return Err(format!("openai_responses_compact: {removed} was removed; configure a top-level cluster and reference it with cluster").into());
            }
        }
        let cfg: CompactFilterConfig = parse_filter_config("openai_responses_compact", config)?;
        let validated = build_config(&cfg)?;
        eager_init_tiktoken(&validated.tiktoken_encoding);
        Ok(Self {
            cluster: binding
                .cluster(&cfg.cluster)
                .map_err(|err| format!("openai_responses_compact: cluster '{}': {err}", cfg.cluster))?,
            outbound: std::sync::Arc::new(binding.bind_chain(&cfg.outbound_chain)?),
            client,
            config: validated,
        })
    }

    /// Run the summarization callout and return the summary text.
    async fn execute_compaction(
        &self,
        runtime: SubrequestRuntime,
        state: &mut ResponsesState,
        params: &CompactionParams,
        conversation_text: &str,
    ) -> Result<Option<String>, FilterAction> {
        let model = params.compaction_model.as_deref().unwrap_or(&self.config.default_model);
        let instructions = state.request_body.get("instructions").and_then(Value::as_str);
        let request = build_summarization_request(conversation_text, instructions, model);
        let timeout = Duration::from_millis(self.config.callout.timeout_ms);
        let response_limit = compaction_response_limit(state.simple_budget)?;
        let result = self
            .execute_summarization_callout(runtime, request, response_limit, timeout)
            .await;
        if let Some(budget) = state.simple_budget.as_mut() {
            match &result {
                Ok(response) => {
                    let charge = input_charge(&response.body)
                        .and_then(|charge| response.body.len().checked_mul(16)?.checked_add(charge))
                        .ok_or_else(reject_compaction_budget)?;
                    if !budget.reserve_additional_input(charge) {
                        return Err(reject_compaction_budget());
                    }
                },
                Err(SummarizationError::ResponseTooLarge) if response_limit < MAX_SUMMARIZATION_RESPONSE_BYTES => {
                    return Err(reject_compaction_budget());
                },
                _ => {},
            }
        }
        Ok(self.handle_subrequest_result(result)?.map(|s| s.content))
    }

    /// Stage the configured cluster before running the outbound filters.
    #[expect(clippy::large_stack_frames, reason = "the executor future is boxed before polling")]
    async fn execute_summarization_callout(
        &self,
        runtime: SubrequestRuntime,
        mut request: SubRequest,
        response_limit: usize,
        timeout: Duration,
    ) -> Result<subrequest::SubResponse, SummarizationError> {
        request.uri = self.config.path.clone();
        let mut extensions = RequestExtensions::default();
        extensions.insert(StagedCluster::new(&self.cluster));
        let executor =
            FilteredSubrequestExecutor::for_callout(self.client.clone(), runtime, 0, response_limit, timeout);
        let deadline = std::time::Instant::now()
            .checked_add(timeout)
            .ok_or(SummarizationError::InvalidDeadline)?;
        match Box::pin(executor.run_classified(&self.outbound, &request, extensions, deadline)).await {
            Ok(CalloutOutcome::Response(CalloutResponse::Buffered(response))) => Ok(response),
            Ok(CalloutOutcome::ResponseTooLarge { .. }) => Err(SummarizationError::ResponseTooLarge),
            Ok(CalloutOutcome::Response(CalloutResponse::Streaming { .. })) => {
                Err(SummarizationError::StreamingResponse)
            },
            Ok(_) => Err(SummarizationError::UnsupportedOutcome),
            Err(_) => Err(SummarizationError::ExecutorError),
        }
    }

    /// Map a subrequest result to a parsed summarization or a filter action.
    fn handle_subrequest_result(
        &self,
        result: Result<subrequest::SubResponse, SummarizationError>,
    ) -> Result<Option<Summarization>, FilterAction> {
        match result {
            Ok(resp) if (200..300).contains(&(resp.status as usize)) => {
                parse_summarization_response(&resp.body).map(Some).or_else(|e| {
                    warn!(error = %e, "failed to parse summarization response");
                    self.on_callout_error("failed to parse summarization response")
                })
            },
            Ok(resp) => {
                warn!(status = resp.status, "summarization callout returned non-2xx");
                self.on_callout_error("summarization callout rejected")
            },
            Err(e) => {
                warn!(cluster = self.cluster.name(), failure = ?e, "summarization callout failed");
                self.on_callout_error("summarization callout failed")
            },
        }
    }

    /// Run a summarization callout for an explicit compact request.
    async fn summarize_messages(
        &self,
        runtime: SubrequestRuntime,
        req: &ExplicitCompactRequest,
        messages: &[Value],
        budget: &mut Option<SimpleBudget>,
    ) -> Result<Option<Summarization>, FilterAction> {
        let conversation_text = build_conversation_text(messages);
        let request = build_summarization_request(&conversation_text, req.instructions.as_deref(), &req.model);
        let timeout = Duration::from_millis(self.config.callout.timeout_ms);
        let response_limit = compaction_response_limit(*budget)?;
        let result = self
            .execute_summarization_callout(runtime, request, response_limit, timeout)
            .await;
        if let Some(budget) = budget.as_mut() {
            match &result {
                Ok(response) => reserve_compact_bytes(budget, response.body.len(), COMPACTION_RESPONSE_MULTIPLIER)?,
                Err(SummarizationError::ResponseTooLarge) if response_limit < MAX_SUMMARIZATION_RESPONSE_BYTES => {
                    return Err(reject_compaction_budget());
                },
                _ => {},
            }
        }
        self.handle_subrequest_result(result)
    }

    /// Apply the configured open/closed policy on a callout error.
    fn on_callout_error(&self, message: &str) -> Result<Option<Summarization>, FilterAction> {
        match self.config.callout.on_failure {
            OnFailure::Open => Ok(None),
            OnFailure::Closed => Err(FilterAction::Reject(responses_error_rejection(
                self.config.callout.status_on_error,
                "server_error",
                message,
            ))),
        }
    }

    /// Apply compaction results: replace the conversation history with
    /// the compaction item. The compacted messages are persisted by the
    /// normal response store filter as part of the eventual response.
    fn apply_compaction(&self, ctx: &mut HttpFilterContext<'_>, summary: &str) {
        let compaction_id = format!("compact_{}", ctx.id_generator.generate(ctx.time_source));
        let Some(state) = ctx.extensions.get_mut::<ResponsesState>() else {
            warn!("ResponsesState missing in apply_compaction");
            return;
        };
        replace_messages(
            state,
            &build_compaction_item(&compaction_id, summary, &self.config.summary_prefix),
        );
    }

    /// Check the threshold and run summarization if it is exceeded.
    async fn check_and_summarize(
        &self,
        runtime: SubrequestRuntime,
        state: &mut ResponsesState,
    ) -> Result<Option<String>, FilterAction> {
        let config = extract_compaction_config(&state.context_management)
            .map_err(|message| reject_compact(400, "invalid_request_error", &message))?;
        let Some(config) = config else {
            return Ok(None);
        };
        if previous_usage_total(state).is_some_and(|total| !exceeds_threshold(total, &config)) {
            return Ok(None);
        }
        if let Some(budget) = state.simple_budget.as_mut() {
            let bytes = count_json_bytes(&state.messages)
                .and_then(|history| count_json_bytes(&state.request_body)?.checked_add(history))
                .ok_or_else(reject_compaction_budget)?;
            let charge = bytes
                .checked_mul(COMPACTION_SOURCE_MULTIPLIER)
                .ok_or_else(reject_compaction_budget)?;
            if !budget.reserve_additional_input(charge) {
                return Err(reject_compaction_budget());
            }
        }
        let Some((params, conversation_text)) = should_compact(state, &self.config.tiktoken_encoding)
            .map_err(|msg| FilterAction::Reject(responses_error_rejection(400, "invalid_request_error", &msg)))?
        else {
            return Ok(None);
        };
        validate_reactive_compaction_source(state)?;
        self.execute_compaction(runtime, state, &params, &conversation_text)
            .await
    }

    /// Handle an explicit `POST /v1/responses/compact` request.
    ///
    /// Loads a stored conversation by `response_id`, compacts it via
    /// a summarization callout, stores the compacted result, and
    /// returns the new response.
    async fn handle_explicit_compact(
        &self,
        ctx: &HttpFilterContext<'_>,
        body: &Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        match self.do_explicit_compact(ctx, body).await {
            Ok(action) | Err(action) => Ok(action),
        }
    }

    /// Inner logic for explicit compact, using `FilterAction` as the error type.
    async fn do_explicit_compact(
        &self,
        ctx: &HttpFilterContext<'_>,
        body: &Option<Bytes>,
    ) -> Result<FilterAction, FilterAction> {
        let mut budget = explicit_compact_budget(ctx, body)?;
        let mut req = parse_compact_request_body(body)?;
        let (store, owner) = resolve_store_and_owner(ctx)?;
        let messages = collect_compact_messages(&store, &mut req, &mut budget).await?;
        let collected = CollectedExplicitCompact {
            store,
            owner,
            req,
            messages,
            budget,
        };
        Box::pin(self.finish_explicit_compact(ctx, collected)).await
    }

    /// Validate an already collected compact request, then summarize and
    /// persist it via [`Self::persist_explicit_compaction`].
    ///
    /// Keeping the phases separate prevents the callout and persistence
    /// futures from sharing one stack frame with the stored-history lookup
    /// future.
    async fn finish_explicit_compact(
        &self,
        ctx: &HttpFilterContext<'_>,
        collected: CollectedExplicitCompact,
    ) -> Result<FilterAction, FilterAction> {
        let CollectedExplicitCompact {
            store,
            owner,
            req,
            messages,
            mut budget,
        } = collected;
        validate_compaction_source(messages.iter())?;
        validate_no_pending_tool_calls(&messages)?;
        reserve_explicit_compact_source(budget.as_mut(), &messages)?;
        let writer = CompactionWriter {
            filter: self,
            ctx,
            store: &store,
            owner: &owner,
            req: &req,
            messages: &messages,
        };
        // The callout future carries a buffered response. Keep it off the
        // request filter's stack while the source messages remain live.
        let response_object = Box::pin(self.persist_explicit_compaction(&writer, &mut budget)).await?;
        let body_bytes = serde_json::to_vec(&response_object).unwrap_or_default();
        Ok(FilterAction::Reject(
            praxis_filter::Rejection::status(200)
                .with_header("content-type", "application/json")
                .with_body(Bytes::from(body_bytes)),
        ))
    }

    /// Summarize the collected conversation and persist the matching
    /// compaction result.
    ///
    /// Kept as a separate pinned phase so its callout and persistence futures
    /// stay off the request filter's stack (see [`Self::finish_explicit_compact`]).
    /// A schema-valid empty conversation (issue #1139) skips the callout —
    /// there is nothing to summarize — and persists a no-op compaction, the
    /// same result shape a fail-open callout failure produces.
    async fn persist_explicit_compaction(
        &self,
        writer: &CompactionWriter<'_>,
        budget: &mut Option<SimpleBudget>,
    ) -> Result<Value, FilterAction> {
        // `model` is the only required field, so a schema-valid request can
        // carry an empty conversation (issue #1139). There is nothing to
        // summarize, so no callout is made and the empty conversation is
        // persisted as a no-op compaction below.
        let summary = if writer.messages.is_empty() {
            debug!("explicit compact of an empty conversation; persisting no-op compaction");
            None
        } else {
            Box::pin(self.summarize_messages(
                SubrequestRuntime::from_context(writer.ctx),
                writer.req,
                writer.messages,
                budget,
            ))
            .await?
        };
        if let Some(summary) = summary {
            writer.persist_compacted(&summary, budget).await
        } else {
            if !writer.messages.is_empty() {
                warn!("fail-open compaction: summarization callout failed; persisting uncompacted no-op");
            }
            writer.persist_uncompacted(budget).await
        }
    }
}

/// Start a request-wide ledger before explicit compact parses its JSON body.
fn explicit_compact_budget(
    ctx: &HttpFilterContext<'_>,
    body: &Option<Bytes>,
) -> Result<Option<SimpleBudget>, FilterAction> {
    let Some(policy) = ctx.extensions.get::<AgenticBudgetPolicy>() else {
        return Ok(None);
    };
    let bytes = body.as_deref().unwrap_or_default();
    let charge = input_charge(bytes).ok_or_else(reject_compaction_budget)?;
    SimpleBudget::new_for_local_response(policy.max_retained_bytes(), charge)
        .map(Some)
        .ok_or_else(reject_compaction_budget)
}

/// Charge already owned JSON before copying it into another independent owner.
fn reserve_compact_json<T: serde::Serialize>(
    budget: &mut SimpleBudget,
    value: &T,
    multiplier: usize,
) -> Result<(), FilterAction> {
    let bytes = count_json_bytes(value).ok_or_else(reject_compaction_budget)?;
    reserve_compact_bytes(budget, bytes, multiplier)
}

/// Apply a checked worst-case multiplier to an independently owned payload.
fn reserve_compact_bytes(budget: &mut SimpleBudget, bytes: usize, multiplier: usize) -> Result<(), FilterAction> {
    let charge = bytes.checked_mul(multiplier).ok_or_else(reject_compaction_budget)?;
    if budget.reserve_additional_input(charge) {
        Ok(())
    } else {
        Err(reject_compaction_budget())
    }
}

/// Determine a transport cap before the callout can buffer a response. The
/// later charge uses its actual JSON shape, while this worst-case allowance
/// ensures even an unusually dense JSON tree fits before parsing begins.
fn compaction_response_limit(budget: Option<SimpleBudget>) -> Result<usize, FilterAction> {
    let Some(budget) = budget else {
        return Ok(MAX_SUMMARIZATION_RESPONSE_BYTES);
    };
    let bytes = budget.remaining_bytes().unwrap_or(0) / COMPACTION_RESPONSE_MULTIPLIER;
    if bytes == 0 {
        return Err(reject_compaction_budget());
    }
    Ok(bytes.min(MAX_SUMMARIZATION_RESPONSE_BYTES))
}

/// Count already parsed JSON without building another serialized payload.
fn count_json_bytes<T: serde::Serialize>(value: &T) -> Option<usize> {
    praxis_filter::json_size::serialized_len(value).ok()
}

/// Budget failures always terminate the request, including fail-open callouts.
fn reject_compaction_budget() -> FilterAction {
    reject_compact(
        413,
        "invalid_request_error",
        "Compaction exceeds a processing limit set by the platform administrator.",
    )
}

#[async_trait]
impl HttpFilter for CompactFilter {
    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        if let Some(chain) = std::sync::Arc::get_mut(&mut self.outbound) {
            visitor(chain);
        } else {
            debug_assert!(false, "outbound pipeline must be uniquely owned during configuration");
        }
    }

    fn referenced_files(&self) -> Vec<std::path::PathBuf> {
        self.outbound.referenced_files()
    }

    fn apply_insecure_options(&self, options: &praxis_core::config::InsecureOptions) {
        self.outbound.apply_insecure_options(options);
    }

    fn name(&self) -> &'static str {
        "openai_responses_compact"
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    }

    /// Also offer the bound-upstream phase so a chain may defer compaction until
    /// the router has bound a logical provider.
    ///
    /// Declaring both hooks is what lets an operator gate this filter with a
    /// `bound_upstream` condition: core schedules the bound-upstream hook when
    /// that condition is present and the pre-read hook otherwise, never both.
    /// The managed-responses barrier needs the deferred phase because
    /// `ResponsesState` — which carries the parsed `context_management` this
    /// filter validates and the rehydrated history it summarizes — is only
    /// minted once the body is bound. A standalone chain with no such condition
    /// still runs the pre-read hook.
    fn bound_upstream_request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer {
            max_bytes: Some(MAX_JSON_BODY_BYTES),
        }
    }

    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "reactive and explicit admission share the body hook"
    )]
    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }
        if is_explicit_compact_request(ctx) {
            return self.handle_explicit_compact(ctx, body).await;
        }
        if !is_responses_request(ctx) {
            return Ok(FilterAction::Release);
        }
        if let Some(action) = reject_invalid_compaction_config(ctx) {
            return Ok(action);
        }
        if !ensure_compactable_state(ctx) {
            return Ok(FilterAction::Release);
        }
        let runtime = SubrequestRuntime::from_context(ctx);
        let budgeted = ctx.extensions.get::<AgenticBudgetPolicy>().is_some();
        let Some(state) = ctx.extensions.get_mut::<ResponsesState>() else {
            warn!("ResponsesState missing after ensure_compactable_state");
            return Ok(FilterAction::Release);
        };
        if budgeted && state.simple_budget.is_none() {
            return Ok(reject_compact(
                500,
                "server_error",
                "retained-payload budget state is missing",
            ));
        }
        let summary = match self.check_and_summarize(runtime, state).await {
            Ok(Some(summary)) => summary,
            Ok(None) | Err(FilterAction::Release) => return Ok(FilterAction::Release),
            Err(action) => return Ok(action),
        };
        self.apply_compaction(ctx, &summary);
        ctx.record_ai_metadata("responses.compacted", "true");
        Ok(FilterAction::Release)
    }

    /// Same processing, deferred until a logical provider is bound.
    ///
    /// Shares one implementation with the pre-read hook so the two phases
    /// cannot diverge. A chain that gates compaction on `bound_upstream`
    /// metadata (the managed-responses barrier) schedules this filter in the
    /// bound phase, where `ResponsesState` is already minted, so
    /// `reject_invalid_compaction_config` observes the parsed
    /// `context_management` and summarization sees rehydrated history. A chain
    /// with no such condition still runs the pre-read hook above.
    async fn on_bound_upstream_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<BoundUpstreamBodyOutcome, FilterError> {
        // The bound-upstream phase receives the complete body, so end-of-stream
        // is always reached.
        let action = self.on_request_body(ctx, body, true).await?;
        bound_body_outcome(action)
    }
}

// -----------------------------------------------------------------------------
// Compaction Logic
// -----------------------------------------------------------------------------

/// Returns `true` when compaction should proceed.
fn ensure_compactable_state(ctx: &HttpFilterContext<'_>) -> bool {
    is_compactable(ctx.extensions.get::<ResponsesState>())
}

/// Reject the request when a compaction config is present but invalid.
///
/// Runs for every Responses request so an invalid `compact_threshold` is
/// rejected even when reactive compaction is ultimately skipped (e.g. direct
/// input without a rehydrated history to separate from the current turn).
/// Returns `None` when there is no config, or the config is valid.
fn reject_invalid_compaction_config(ctx: &HttpFilterContext<'_>) -> Option<FilterAction> {
    let state = ctx.extensions.get::<ResponsesState>()?;
    match extract_compaction_config(&state.context_management) {
        Ok(_) => None,
        Err(msg) => Some(FilterAction::Reject(responses_error_rejection(
            400,
            "invalid_request_error",
            &msg,
        ))),
    }
}

/// Check whether the given state qualifies for reactive compaction.
///
/// Returns `true` only when rehydrated history is present. Direct
/// input requests (no `previous_response_id`) are skipped because
/// `state.input == state.messages` - there is no separable "current
/// turn" to preserve after summarization. Use the explicit
/// `POST /v1/responses/compact` endpoint for non-rehydrated history.
///
/// This gate is the single decision point for direct-input handling.
/// `should_compact` still evaluates the threshold for direct input (and
/// unit tests exercise that lower-level contract directly), but the
/// summarization it would trigger is unreachable through the filter while
/// this returns `false` for non-rehydrated state. Threshold *validation*
/// is separate: `reject_invalid_compaction_config` runs before this gate,
/// so an invalid `compact_threshold` is rejected for direct input too.
fn is_compactable(state: Option<&ResponsesState>) -> bool {
    let Some(state) = state else {
        return false;
    };
    state.history_rehydrated
}

/// Check whether compaction should run and return the params + text.
///
/// Returns `None` if there is no compaction config, the encoding is
/// unknown, or the token count is below the threshold.
///
/// When `previous_usage` is available from the rehydrated response,
/// its `total_tokens` is used directly - avoiding the cost of BPE
/// tokenization. Falls back to tiktoken estimation otherwise. The
/// fallback estimate includes instructions and tool definitions in
/// addition to conversation messages, since all three contribute to
/// the rendered context sent to the model.
///
/// The check is reactive: the token count reflects the *previous*
/// turn's usage, not the current one. If the previous turn exceeded
/// the threshold, we compact before sending this turn.
fn should_compact(
    state: &ResponsesState,
    tiktoken_encoding: &str,
) -> Result<Option<(CompactionParams, String)>, String> {
    let Some(params) = extract_compaction_config(&state.context_management)? else {
        return Ok(None);
    };
    // Summarize the full conversation, including the current turn, so the
    // summarizer has complete context. The current turn is not lost from the
    // rehydrated history: `replace_messages` preserves it verbatim after the
    // compaction item via a tail split, so it appears exactly once.
    let history = &state.messages;

    if let Some(token_count) = previous_usage_total(state) {
        if !exceeds_threshold(token_count, &params) {
            return Ok(None);
        }
        return Ok(Some((params, build_conversation_text(history))));
    }

    debug!("previous_usage unavailable, falling back to tiktoken estimation");
    let conversation_text = build_conversation_text(history);
    let overhead = build_context_overhead_text(&state.request_body);
    let full_text = format!("{conversation_text}\n\n{overhead}");
    let Some(token_count) = get_token_count(&full_text, tiktoken_encoding) else {
        return Ok(None);
    };
    if !exceeds_threshold(token_count, &params) {
        return Ok(None);
    }
    Ok(Some((params, conversation_text)))
}

/// Log and return whether `token_count` exceeds the compaction threshold.
fn exceeds_threshold(token_count: u64, params: &CompactionParams) -> bool {
    if token_count <= params.compact_threshold {
        debug!(
            token_count,
            threshold = params.compact_threshold,
            "under threshold, skipping"
        );
        return false;
    }
    debug!(
        token_count,
        threshold = params.compact_threshold,
        "threshold exceeded, compacting"
    );
    true
}

/// Extract `total_tokens` from the previous response's usage object.
fn previous_usage_total(state: &ResponsesState) -> Option<u64> {
    let total = state.previous_usage.as_ref()?.get("total_tokens")?.as_u64()?;
    debug!(
        count = total,
        source = "previous_usage",
        "token count from prior response"
    );
    Some(total)
}

/// Check whether this is an OpenAI Responses API request.
fn is_responses_request(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.filter_metadata.get("openai_responses_request.format") == Some("openai_responses")
}

// -----------------------------------------------------------------------------
// Explicit Compact Endpoint Helpers
// -----------------------------------------------------------------------------

/// Parsed body for `POST /v1/responses/compact`.
struct ExplicitCompactRequest {
    /// Required model for the compaction pass.
    model: String,
    /// Inline conversation items to compact (may be empty).
    input: Vec<Value>,
    /// Optional stored response whose history is loaded and compacted.
    previous_response_id: Option<String>,
    /// Optional instructions to prepend to the summarization prompt.
    instructions: Option<String>,
}

/// Owned inputs for the post-lookup explicit compaction phase.
struct CollectedExplicitCompact {
    /// Owner-scoped destination store.
    store: OwnerScopedResponseStore,
    /// Authenticated owner recorded with the compacted response.
    owner: StateOwner,
    /// Parsed explicit compaction request.
    req: ExplicitCompactRequest,
    /// Stored and inline source messages in conversation order.
    messages: Vec<Value>,
    /// Request-wide allocation budget, when configured.
    budget: Option<SimpleBudget>,
}

/// Parse and validate the `POST /v1/responses/compact` body.
///
/// Fields are validated for type before any summarization callout or store
/// write, so a wrong-typed `input` or `instructions` is rejected with HTTP 400
/// rather than silently dropped to absence/empty (see issue #1403). The scalar
/// fields are moved out of the parsed body (rather than cloned) so the
/// potentially large `input` array is never copied just to own it.
fn parse_compact_request_body(body: &Option<Bytes>) -> Result<ExplicitCompactRequest, FilterAction> {
    let bytes = body
        .as_ref()
        .filter(|b| !b.is_empty())
        .ok_or_else(|| reject_compact(400, "invalid_request_error", "request body is empty"))?;
    let mut parsed = parse_compact_object(bytes)?;
    let model = parsed
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| reject_compact(400, "invalid_request_error", "missing required field: model"))?
        .to_owned();
    let instructions = parse_compact_instructions(parsed.get_mut("instructions").map(Value::take))?;
    let previous_response_id =
        parse_compact_previous_response_id(parsed.get_mut("previous_response_id").map(Value::take))?;
    let input = parse_compact_input(parsed.get_mut("input").map(Value::take))?;
    Ok(ExplicitCompactRequest {
        model,
        input,
        previous_response_id,
        instructions,
    })
}

/// Parse a compact body, refusing a repeated top-level `model`.
///
/// Compact owns its parse, including the budgeted handoff where the request
/// filter releases before its duplicate-model check. Refuse a repeat here rather
/// than collapsing it to the last occurrence. A non-object cannot carry the
/// required `model`, so it maps to [`Value::Null`] and the caller reports the
/// field as missing.
fn parse_compact_object(bytes: &[u8]) -> Result<Value, FilterAction> {
    match model_field::parse_object(bytes) {
        Ok(object) => Ok(Value::Object(object)),
        Err(ParseError::DuplicateModel) => Err(reject_compact(400, "invalid_request_error", DUPLICATE_MODEL_MESSAGE)),
        Err(ParseError::Json(error)) => {
            debug!(error = %error, "compact request body parse failed");
            Err(reject_compact(400, "invalid_request_error", "invalid JSON body"))
        },
        Err(ParseError::NotObject) => Ok(Value::Null),
    }
}

/// Validate and own the optional `instructions` field.
///
/// Absent or explicit `null` yields `None` (legitimate omission). A string is
/// kept as-is. Any other JSON type is a wrong-typed field and is rejected with
/// HTTP 400 rather than silently treated as absent (issue #1403).
fn parse_compact_instructions(instructions: Option<Value>) -> Result<Option<String>, FilterAction> {
    match instructions {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(reject_compact(
            400,
            "invalid_request_error",
            "instructions must be a string",
        )),
    }
}

/// Validate and own the optional `previous_response_id` field.
///
/// Absent, explicit `null`, or an empty string yields `None`. A non-empty
/// string is kept. Any other JSON type is rejected with HTTP 400. In the
/// recommended pipeline `rehydrate` already rejects a wrong-typed prior id
/// ahead of compact; this is defense-in-depth for chains without it.
fn parse_compact_previous_response_id(previous_response_id: Option<Value>) -> Result<Option<String>, FilterAction> {
    match previous_response_id {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok((!s.is_empty()).then_some(s)),
        Some(_) => Err(reject_compact(
            400,
            "invalid_request_error",
            "previous_response_id must be a string",
        )),
    }
}

/// Normalize and validate the `input` field into a list of conversation items.
///
/// Accepts:
/// - absent or explicit `null`: an empty list (a request may legitimately carry no conversation; an empty collected
///   conversation is compacted as a no-op, issue #1139),
/// - a non-empty string: coerced into a single `user` message (an empty string contributes no content, matching the
///   prior behavior),
/// - an array: each item must be a JSON object whose consumed fields are well-typed (see
///   [`validate_compact_input_item`]).
///
/// Any other JSON type (number, bool, object) is rejected with HTTP 400, and a
/// malformed array item (e.g. `[123]`, or a message whose `content` is a number)
/// is rejected rather than accepted into the list where it would be silently
/// formatted into empty text and summarized/stored anyway (issue #1403).
/// Schema-valid emptiness is not rejected: a request whose collected
/// conversation is empty compacts to a no-op (issue #1139).
fn parse_compact_input(input: Option<Value>) -> Result<Vec<Value>, FilterAction> {
    match input {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => {
            if s.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![serde_json::json!({"role": "user", "content": s})])
            }
        },
        Some(Value::Array(arr)) => {
            for (idx, item) in arr.iter().enumerate() {
                validate_compact_input_item(idx, item)?;
            }
            Ok(arr)
        },
        Some(_) => Err(reject_compact(
            400,
            "invalid_request_error",
            "input must be a string or an array of items",
        )),
    }
}

/// Validate the fields that [`append_item`] consumes from one inline `input`
/// item, so a wrong-typed field is rejected with HTTP 400 rather than silently
/// formatted into empty text and summarized/stored anyway (issue #1403).
///
/// The discriminant mirrors [`append_item`] exactly: a `function_call`,
/// `function_call_output`, or `compaction` item consumes its own named fields,
/// and every other kind — an explicit or untyped `message`, an `item_reference`,
/// or any unrecognized type — reaches the catch-all arm that reads `role` and
/// `content` (see [`validate_compact_message_like`]). A message's `content` and
/// a function output's `output` are required `string | content-list` values, so
/// absent/null/scalar values are rejected; an empty string or empty array is
/// schema-valid emptiness and is accepted, contributing to a conversation that
/// may compact to a no-op (issue #1139). The
/// schema-required string fields are required here too, since the formatter would
/// otherwise silently default them: `name`/`arguments` on a function call,
/// `encrypted_content` on a compaction, and `role` on a message. The optional
/// item `type`, when present, must be a concrete string, except that a null
/// `type` is tolerated for a reference-shaped item (see
/// [`validate_item_type_field`]).
fn validate_compact_input_item(idx: usize, item: &Value) -> Result<(), FilterAction> {
    if !item.is_object() {
        return Err(reject_compact(
            400,
            "invalid_request_error",
            &format!("input[{idx}] must be an object"),
        ));
    }
    // A non-string `type` would be ignored by `append_item` and the item
    // silently reinterpreted as a message, so reject it up front. A `null` is
    // tolerated only for a reference-shaped item (see `validate_item_type_field`).
    validate_item_type_field(idx, item)?;
    match item.get("type").and_then(Value::as_str) {
        Some("function_call") => {
            // `name` and `arguments` are required strings in the Responses schema;
            // `append_item` would otherwise silently default them ("unknown"/""),
            // losing the call identity, so require a well-typed value (issue #1403).
            require_string_item_field(idx, item, "name")?;
            require_string_item_field(idx, item, "arguments")?;
        },
        Some("function_call_output") => {
            // `output` is a required `string | content-list` in the Responses
            // API; a missing, null, or scalar value would be summarized as empty
            // text, so require a well-typed value here.
            validate_required_text_field(idx, "output", item.get("output"))?;
        },
        Some("compaction") => {
            // `encrypted_content` is a required string in the Responses compaction
            // item; a missing or null value would be summarized as empty text and
            // persisted as an empty compaction, so require it (issue #1403).
            require_string_item_field(idx, item, "encrypted_content")?;
        },
        // Every other item — an explicit `message`, an untyped message, an
        // `item_reference`, or any unrecognized type — is formatted by
        // `append_item`'s catch-all arm, which reads `role` and `content`. Validate
        // those consumed fields so a malformed value is rejected rather than
        // silently dropped into an empty summary (issue #1403).
        _ => validate_compact_message_like(idx, item)?,
    }
    Ok(())
}

/// Validate the `role`/`content` fields that [`append_item`]'s catch-all arm
/// consumes for every item that is not a function call, function-call output, or
/// compaction.
///
/// A genuine message — an explicit `type: "message"` or the untyped
/// `EasyInputMessage` shorthand (no `type`, but a `role`) — requires a string
/// `role` and a `string | content-list` `content`; a missing, null, or
/// wrong-typed value for either would otherwise be silently defaulted (`role` to
/// "unknown", `content` to empty text) and summarized/stored (issue #1403). An
/// explicitly typed non-message item (`additional_tools`, `item_reference`,
/// reasoning, …) is NOT a message even when it carries a `role`: it has no
/// required `content`, and `append_item` emits nothing for it when `content` is
/// empty, so it passes through. A `content` field present on any such item must
/// still be well-typed, since `append_item` would drop a malformed value just the
/// same.
fn validate_compact_message_like(idx: usize, item: &Value) -> Result<(), FilterAction> {
    let type_str = item.get("type").and_then(Value::as_str);
    let is_message = matches!(type_str, Some("message")) || (type_str.is_none() && item.get("role").is_some());
    if is_message {
        // A message's `role` is a required string; `append_item` would otherwise
        // default it to "unknown", losing the speaker (issue #1403).
        require_string_item_field(idx, item, "role")?;
    }
    match item.get("content") {
        Some(content) => validate_text_field_value(idx, "content", content),
        None if is_message => Err(reject_compact(
            400,
            "invalid_request_error",
            &format!("input[{idx}].content must be a string or an array"),
        )),
        None => Ok(()),
    }
}

/// Validate the item-level `type` discriminator against the two shapes the
/// Responses schema allows it to be absent or null for. A non-string, non-null
/// value is always rejected. An absent `type` is the untyped-message /
/// item-reference shorthand and is tolerated. A `null` `type` is tolerated only
/// for a reference-shaped item: one that carries a string `id` and neither
/// `role` nor `content` (`ItemReferenceParam` requires a string `id` and allows
/// `type` to be `anyOf: [enum "item_reference", null]`). A null `type` on
/// anything else — a message-shaped item (one with a `role` or `content`) or an
/// item with no `id` — is rejected, since the message type must be a string when
/// present and `append_item` would otherwise read the null as absent and
/// silently reinterpret the item as a defaulted, empty message (issue #1403).
fn validate_item_type_field(idx: usize, item: &Value) -> Result<(), FilterAction> {
    match item.get("type") {
        None | Some(Value::String(_)) => Ok(()),
        Some(Value::Null)
            if item.get("id").and_then(Value::as_str).is_some()
                && item.get("role").is_none()
                && item.get("content").is_none() =>
        {
            Ok(())
        },
        Some(_) => Err(reject_compact(
            400,
            "invalid_request_error",
            &format!("input[{idx}].type must be a string"),
        )),
    }
}

/// Reject with HTTP 400 unless `field` is present on `item` as a string. Unlike
/// [`validate_item_type_field`], which tolerates an absent (and, for a reference
/// shape, null) `type`, a missing or null value is also rejected here, for a
/// field the Responses schema requires and that `append_item` would otherwise
/// silently replace with a default (issue #1403).
fn require_string_item_field(idx: usize, item: &Value, field: &str) -> Result<(), FilterAction> {
    match item.get(field) {
        Some(Value::String(_)) => Ok(()),
        _ => Err(reject_compact(
            400,
            "invalid_request_error",
            &format!("input[{idx}].{field} must be a string"),
        )),
    }
}

/// Validate a required `content`/`output` field against what the formatter
/// reads: it must be present and be a string or a content-list (array of part
/// objects), never absent or null. Both fields are required `string |
/// content-list` in the Responses schema, so a missing or null value would
/// otherwise be silently formatted into empty text and summarized/stored
/// (issue #1403). An empty string or empty array is schema-valid emptiness and
/// is accepted; a request whose collected conversation is empty compacts to a
/// no-op (issue #1139).
fn validate_required_text_field(idx: usize, field: &str, value: Option<&Value>) -> Result<(), FilterAction> {
    match value {
        Some(value) => validate_text_field_value(idx, field, value),
        None => Err(reject_compact(
            400,
            "invalid_request_error",
            &format!("input[{idx}].{field} must be a string or an array"),
        )),
    }
}

/// Validate that a present `content`/`output` value is a string or a content-list
/// (array of part objects). An explicit `null` or any scalar is rejected, since
/// `append_item` would otherwise collapse it to empty text (issue #1403).
fn validate_text_field_value(idx: usize, field: &str, value: &Value) -> Result<(), FilterAction> {
    match value {
        Value::String(_) => Ok(()),
        Value::Array(parts) => validate_content_parts(idx, field, parts),
        _ => Err(reject_compact(
            400,
            "invalid_request_error",
            &format!("input[{idx}].{field} must be a string or an array"),
        )),
    }
}

/// Validate the parts of a `content`/`output` array: each part must be an object,
/// and a text part (`input_text` / `output_text` / `text`) must carry a string `text`,
/// since the Responses schema requires it and `append_item` would otherwise
/// silently drop a missing, null, or wrong-typed value to empty (issue #1403). A
/// part of any other kind (image, file, refusal) carries no `text` and is left
/// alone, matching the formatter; a stray `text` on such a part must still be a
/// string if present.
fn validate_content_parts(idx: usize, field: &str, parts: &[Value]) -> Result<(), FilterAction> {
    for (part_idx, part) in parts.iter().enumerate() {
        validate_content_part(idx, field, part_idx, part)?;
    }
    Ok(())
}

/// Validate a single content/output part. See [`validate_content_parts`].
fn validate_content_part(idx: usize, field: &str, part_idx: usize, part: &Value) -> Result<(), FilterAction> {
    if !part.is_object() {
        return Err(reject_compact(
            400,
            "invalid_request_error",
            &format!("input[{idx}].{field}[{part_idx}] must be an object"),
        ));
    }
    // A content part's `type` discriminator is required and must be a concrete
    // string. Without it (absent, null, or non-string) a text part's required
    // `text` escapes validation and is silently dropped, and the translator would
    // fail the part closed anyway (issue #1403).
    if !matches!(part.get("type"), Some(Value::String(_))) {
        return Err(reject_compact(
            400,
            "invalid_request_error",
            &format!("input[{idx}].{field}[{part_idx}].type must be a string"),
        ));
    }
    validate_part_text(idx, field, part_idx, part)
}

/// Validate a content part's `text` against its kind: the text kinds the
/// translator collapses (`input_text` / `output_text` / `text`) require a string,
/// other kinds may omit it, and a present non-string is always malformed
/// (issue #1403). Keep the text-kind set in sync with
/// `ConvertedContentParts::push` in the Chat translator.
fn validate_part_text(idx: usize, field: &str, part_idx: usize, part: &Value) -> Result<(), FilterAction> {
    let text_required = matches!(
        part.get("type").and_then(Value::as_str),
        Some("input_text" | "output_text" | "text")
    );
    let text_ok = match part.get("text") {
        Some(Value::String(_)) => true,
        None | Some(Value::Null) => !text_required,
        Some(_) => false,
    };
    if text_ok {
        Ok(())
    } else {
        Err(reject_compact(
            400,
            "invalid_request_error",
            &format!("input[{idx}].{field}[{part_idx}].text must be a string"),
        ))
    }
}

/// Look up the store and immutable owner from the request context.
fn resolve_store_and_owner(
    ctx: &HttpFilterContext<'_>,
) -> Result<(OwnerScopedResponseStore, StateOwner), FilterAction> {
    let owner = require_state_owner(ctx)?.clone();
    let store = ctx
        .extensions
        .get::<ResponseStoreRegistry>()
        .and_then(|r| r.get_scoped("default", &owner))
        .ok_or_else(|| reject_compact(500, "server_error", "response store not available"))?;
    Ok((store, owner))
}

/// Assemble the conversation to compact from stored history and inline input.
///
/// When `previous_response_id` is set, its stored messages are loaded
/// first and the inline `input` items are appended after. The result may be
/// empty — `model` is the only required field, so a schema-valid request can
/// carry no conversation at all — and an empty conversation is compacted as a
/// no-op by the caller (issue #1139).
async fn collect_compact_messages(
    store: &OwnerScopedResponseStore,
    req: &mut ExplicitCompactRequest,
    budget: &mut Option<SimpleBudget>,
) -> Result<Vec<Value>, FilterAction> {
    let mut messages = Vec::new();
    if let Some(prev) = req.previous_response_id.as_deref() {
        let record = fetch_response(store, prev, budget).await?;
        messages.extend(stored_message_array(record.messages));
    }
    messages.append(&mut req.input);
    Ok(messages)
}

/// Fetch a stored response by id.
#[expect(
    clippy::too_many_lines,
    reason = "bounded Store lookup and post-read charge form one admission step"
)]
async fn fetch_response(
    store: &OwnerScopedResponseStore,
    response_id: &str,
    budget: &mut Option<SimpleBudget>,
) -> Result<ResponseRecord, FilterAction> {
    let result = match budget {
        Some(budget) => {
            let remaining = budget.remaining_bytes().unwrap_or(0);
            store
                .get_response_bounded(response_id, remaining / COMPACTION_STORE_MULTIPLIER)
                .await
        },
        None => store.get_response(response_id).await,
    };
    match result {
        Ok(Some(r)) => {
            if let Some(budget) = budget.as_mut() {
                let bytes = count_json_bytes(&r.response_object)
                    .and_then(|size| size.checked_add(count_json_bytes(&r.input)?))
                    .and_then(|size| size.checked_add(count_json_bytes(&r.messages)?))
                    .and_then(|size| size.checked_add(r.model.len()))
                    .and_then(|size| size.checked_add(r.id.len()))
                    .ok_or_else(reject_compaction_budget)?;
                reserve_compact_bytes(budget, bytes, COMPACTION_STORE_MULTIPLIER)?;
            }
            Ok(r)
        },
        Ok(None) => Err(reject_compact(
            404,
            "invalid_request_error",
            &response_not_found_message(response_id),
        )),
        Err(StoreError::PayloadTooLarge) if budget.is_some() => Err(reject_compaction_budget()),
        Err(e) => {
            warn!(error = %e, "failed to fetch response for compact");
            Err(reject_compact(500, "server_error", "failed to fetch response"))
        },
    }
}

/// Extract a stored record's messages as an array, or an empty list.
fn stored_message_array(messages: Value) -> Vec<Value> {
    match messages {
        Value::Array(arr) => arr,
        _ => Vec::new(),
    }
}

/// Reject source items the text-only summarizer cannot safely represent.
///
/// Syntax validation deliberately accepts all Responses content kinds. This
/// separate check runs only once compaction will replace the source, preventing
/// images, files, audio, and other non-text items from being silently discarded.
/// Reasoning items have explicit handling below: safe summaries are rendered,
/// while raw reasoning text is deliberately omitted and encrypted state fails closed.
/// Client-owned typed tool items (custom, shell, tool-search) are accepted
/// because [`append_item`] renders them as text via the function-call format;
/// a `shell_call` additionally requires a string-array `action.commands`, which
/// is the only part of the call the summary text can carry.
fn validate_compaction_source<I>(messages: I) -> Result<(), FilterAction>
where
    I: IntoIterator,
    I::Item: std::ops::Deref<Target = Value>,
{
    for (idx, item) in messages.into_iter().enumerate() {
        let item = &*item;
        match item.get("type").and_then(Value::as_str) {
            Some(
                "function_call" | "custom_tool_call" | "shell_call_output" | "tool_search_call" | "tool_search_output",
            ) => {},
            Some("shell_call") => validate_shell_call_action(idx, item)?,
            Some("compaction") if decode_compaction_summary(item).is_some() => {},
            Some("compaction") => return Err(reject_unrepresentable_item(idx, "compaction")),
            Some("function_call_output" | "custom_tool_call_output") => {
                validate_representable_text_field(idx, "output", item.get("output"))?;
            },
            Some("reasoning") => validate_compactable_reasoning_item(idx, item)?,
            Some("message") => {
                validate_representable_text_field(idx, "content", item.get("content"))?;
            },
            None if item.get("role").is_some() => {
                validate_representable_text_field(idx, "content", item.get("content"))?;
            },
            Some(kind) => return Err(reject_unrepresentable_item(idx, kind)),
            None if item.get("id").is_some() => return Err(reject_unrepresentable_item(idx, "item_reference")),
            None => return Err(reject_unrepresentable_item(idx, "untyped non-message")),
        }
    }
    Ok(())
}

/// A `shell_call` renders only its `action.commands` into the summary text (see
/// [`append_item`]), so the action must carry a string-array `commands`; a
/// missing or scalar value would silently summarize an empty `shell()` call.
fn validate_shell_call_action(item_idx: usize, item: &Value) -> Result<(), FilterAction> {
    let commands = item.get("action").and_then(|action| action.get("commands"));
    let is_string_array = commands.is_some_and(|commands| {
        commands
            .as_array()
            .is_some_and(|cmds| cmds.iter().all(Value::is_string))
    });
    if !is_string_array {
        return Err(reject_compact(
            400,
            "invalid_request_error",
            &format!(
                "compaction cannot replace source item {item_idx}: shell_call.action.commands must be an array of \
                 strings"
            ),
        ));
    }
    Ok(())
}

/// Reject explicit compaction while a typed tool call is still awaiting its result.
///
/// Explicit compaction replaces the whole collected source (stored history plus
/// inline input) with the summary. A typed tool call (`custom_tool_call`,
/// `shell_call`, `tool_search_call`) whose `status` is `in_progress` has not
/// received its matching output yet, so compacting would drop the call and
/// orphan the output a later continuation submits: the raw `*_output` would
/// reach the backend with no call to answer and fail translation. Fail closed
/// with an actionable 400 instead — the client submits the tool result, then
/// compacts. A pending call whose matching output is part of the same source
/// already completes the pair and stays compactable.
fn validate_no_pending_tool_calls(messages: &[Value]) -> Result<(), FilterAction> {
    let answered: HashSet<&str> = messages
        .iter()
        .filter_map(|item| match item.get("type").and_then(Value::as_str) {
            Some("custom_tool_call_output" | "shell_call_output" | "tool_search_output") => {
                item.get("call_id").and_then(Value::as_str)
            },
            _ => None,
        })
        .collect();
    for (idx, item) in messages.iter().enumerate() {
        if !matches!(
            item.get("type").and_then(Value::as_str),
            Some("custom_tool_call" | "shell_call" | "tool_search_call")
        ) {
            continue;
        }
        let Some(call_id) = item.get("call_id").and_then(Value::as_str).filter(|id| !id.is_empty()) else {
            // A pending call without a `call_id` can never be answered, so
            // dropping it under compaction orphans nothing.
            continue;
        };
        if item.get("status").and_then(Value::as_str) == Some("in_progress") && !answered.contains(call_id) {
            return Err(reject_pending_tool_call(idx, call_id));
        }
    }
    Ok(())
}

/// Build the fail-closed rejection for compacting over a pending typed tool call.
fn reject_pending_tool_call(item_idx: usize, call_id: &str) -> FilterAction {
    reject_compact(
        400,
        "invalid_request_error",
        &format!(
            "compaction cannot replace source item {item_idx}: the typed tool call '{call_id}' is still in \
             progress; submit its matching output before compacting"
        ),
    )
}

/// Validate the reasoning fields that compaction can safely retain.
///
/// A reasoning item's `summary` is safe text and is included in the
/// summarization prompt. Raw `reasoning_text` is intentionally omitted and is
/// discarded with the compacted source, so chain-of-thought is not sent to the
/// summarizer. Provider-encrypted reasoning is opaque and cannot be represented
/// by the text-only compaction item, so it remains fail-closed.
fn validate_compactable_reasoning_item(item_idx: usize, item: &Value) -> Result<(), FilterAction> {
    validate_reasoning_item_fields(item_idx, item)?;
    validate_reasoning_item_metadata(item_idx, item)?;
    validate_reasoning_summary(item_idx, item)?;
    validate_reasoning_content(item_idx, item)
}

/// Reject reasoning fields that the compaction prompt cannot represent.
fn validate_reasoning_item_fields(item_idx: usize, item: &Value) -> Result<(), FilterAction> {
    const ALLOWED_FIELDS: &[&str] = &["type", "id", "status", "summary", "content", "encrypted_content"];

    if let Some(object) = item.as_object() {
        for key in object.keys() {
            if !ALLOWED_FIELDS.contains(&key.as_str()) {
                return Err(reject_reasoning_compaction(
                    item_idx,
                    &format!("reasoning.{key} cannot be represented in the summary"),
                ));
            }
        }
    }
    Ok(())
}

/// Validate reasoning identifiers, status, and opaque provider state.
fn validate_reasoning_item_metadata(item_idx: usize, item: &Value) -> Result<(), FilterAction> {
    if item.get("encrypted_content").is_some_and(|value| !value.is_null()) {
        return Err(reject_reasoning_compaction(
            item_idx,
            "encrypted reasoning cannot be represented in the summary",
        ));
    }
    if !item.get("id").is_some_and(Value::is_string) {
        return Err(reject_reasoning_compaction(item_idx, "reasoning.id must be a string"));
    }
    if let Some(status) = item.get("status")
        && !status.is_null()
        && !matches!(status.as_str(), Some("in_progress" | "completed" | "incomplete"))
    {
        return Err(reject_reasoning_compaction(
            item_idx,
            "reasoning.status is not representable",
        ));
    }
    Ok(())
}

/// Require the reasoning summary to contain only plain summary text.
fn validate_reasoning_summary(item_idx: usize, item: &Value) -> Result<(), FilterAction> {
    let Some(Value::Array(summary)) = item.get("summary") else {
        return Err(reject_reasoning_compaction(
            item_idx,
            "reasoning.summary must be an array",
        ));
    };
    for (part_idx, part) in summary.iter().enumerate() {
        if !is_reasoning_text_part(part, "summary_text") {
            return Err(reject_reasoning_compaction(
                item_idx,
                &format!("reasoning.summary[{part_idx}] is not representable"),
            ));
        }
    }
    Ok(())
}

/// Validate optional raw reasoning content without including it in compaction.
fn validate_reasoning_content(item_idx: usize, item: &Value) -> Result<(), FilterAction> {
    let Some(content) = item.get("content") else {
        return Ok(());
    };
    let Value::Array(parts) = content else {
        return Err(reject_reasoning_compaction(
            item_idx,
            "reasoning.content must be an array",
        ));
    };
    for (part_idx, part) in parts.iter().enumerate() {
        if !is_reasoning_text_part(part, "reasoning_text") {
            return Err(reject_reasoning_compaction(
                item_idx,
                &format!("reasoning.content[{part_idx}] is not representable"),
            ));
        }
    }
    Ok(())
}

/// Check that a reasoning part contains only its expected type and text fields.
fn is_reasoning_text_part(part: &Value, expected_type: &str) -> bool {
    part.get("type").and_then(Value::as_str) == Some(expected_type)
        && part.get("text").is_some_and(Value::is_string)
        && part.as_object().is_some_and(|object| object.len() == 2)
}

/// Build a fail-closed rejection for a reasoning item that cannot be compacted.
fn reject_reasoning_compaction(item_idx: usize, detail: &str) -> FilterAction {
    reject_compact(
        400,
        "invalid_request_error",
        &format!("compaction cannot replace source item {item_idx}: {detail}"),
    )
}

/// Validate only the prefix that [`replace_messages`] will discard.
fn validate_reactive_compaction_source(state: &ResponsesState) -> Result<(), FilterAction> {
    let replaced_len = state.messages.len().saturating_sub(state.input.len());
    validate_compaction_source(state.messages.iter().take(replaced_len))
}

/// Charge the explicit endpoint for retaining its validated source history.
fn reserve_explicit_compact_source(budget: Option<&mut SimpleBudget>, messages: &[Value]) -> Result<(), FilterAction> {
    if let Some(budget) = budget {
        reserve_compact_json(budget, &messages, COMPACTION_SOURCE_MULTIPLIER)?;
    }
    Ok(())
}

/// A compaction text field is representable only when every part is textual.
fn validate_representable_text_field(item_idx: usize, field: &str, value: Option<&Value>) -> Result<(), FilterAction> {
    match value {
        Some(Value::String(_)) => Ok(()),
        Some(Value::Array(parts)) => {
            for (part_idx, part) in parts.iter().enumerate() {
                let kind = part.get("type").and_then(Value::as_str).unwrap_or("unknown");
                if !matches!(kind, "input_text" | "output_text" | "text")
                    || !matches!(part.get("text"), Some(Value::String(_)))
                {
                    return Err(reject_compact(
                        400,
                        "invalid_request_error",
                        &format!(
                            "compaction cannot replace source item {item_idx}: {field}[{part_idx}] has non-text type `{kind}` that cannot be represented in the summary"
                        ),
                    ));
                }
                validate_text_part_metadata(item_idx, field, part_idx, kind, part)?;
            }
            Ok(())
        },
        _ => Err(reject_compact(
            400,
            "invalid_request_error",
            &format!("compaction cannot replace source item {item_idx}: {field} cannot be represented in the summary"),
        )),
    }
}

/// Reject text-part fields that the summary renderer would silently omit.
///
/// OpenAI output text commonly carries empty `annotations` and `logprobs`
/// arrays, which contain no information and remain safe to collapse to text.
/// Non-empty values and unknown extension fields are semantic metadata and
/// therefore make the source unrepresentable.
fn validate_text_part_metadata(
    item_idx: usize,
    field: &str,
    part_idx: usize,
    kind: &str,
    part: &Value,
) -> Result<(), FilterAction> {
    let Some(object) = part.as_object() else {
        return Err(reject_unrepresentable_part_metadata(
            item_idx,
            field,
            part_idx,
            "non-object part",
        ));
    };
    for (key, value) in object {
        let represented = matches!(key.as_str(), "type" | "text");
        let empty_output_metadata = kind == "output_text"
            && matches!(key.as_str(), "annotations" | "logprobs")
            && (value.is_null() || value.as_array().is_some_and(Vec::is_empty));
        if !represented && !empty_output_metadata {
            return Err(reject_unrepresentable_part_metadata(item_idx, field, part_idx, key));
        }
    }
    Ok(())
}

/// Build a rejection for semantic content-part metadata omitted by rendering.
fn reject_unrepresentable_part_metadata(item_idx: usize, field: &str, part_idx: usize, key: &str) -> FilterAction {
    reject_compact(
        400,
        "invalid_request_error",
        &format!(
            "compaction cannot replace source item {item_idx}: {field}[{part_idx}].{key} cannot be represented in the summary"
        ),
    )
}

/// Build the fail-closed rejection for a non-text conversation item.
fn reject_unrepresentable_item(item_idx: usize, kind: &str) -> FilterAction {
    reject_compact(
        400,
        "invalid_request_error",
        &format!(
            "compaction cannot replace source item {item_idx}: item type `{kind}` cannot be represented in the summary"
        ),
    )
}

/// Borrows everything needed to build and persist an explicit compaction
/// result, so the persist paths read as methods rather than long argument lists.
struct CompactionWriter<'a> {
    /// Filter config (summary prefix, tiktoken encoding).
    filter: &'a CompactFilter,
    /// Request context, used for id and timestamp generation.
    ctx: &'a HttpFilterContext<'a>,
    /// Responses store the compaction record is persisted through.
    store: &'a OwnerScopedResponseStore,
    /// Immutable owner the record is scoped to.
    owner: &'a StateOwner,
    /// The parsed explicit compact request (supplies the response model).
    req: &'a ExplicitCompactRequest,
    /// The conversation being compacted.
    messages: &'a [Value],
}

impl CompactionWriter<'_> {
    /// Persist the compaction result for a successful summarization. The
    /// response `output` and the persisted history are the same single
    /// compaction item.
    async fn persist_compacted(
        &self,
        summary: &Summarization,
        budget: &mut Option<SimpleBudget>,
    ) -> Result<Value, FilterAction> {
        if let Some(budget) = budget.as_mut() {
            let size = summary
                .content
                .len()
                .checked_add(self.filter.config.summary_prefix.len())
                .and_then(|size| size.checked_add(1_024))
                .ok_or_else(reject_compaction_budget)?;
            reserve_compact_bytes(budget, size, COMPACTION_PERSIST_MULTIPLIER)?;
        }
        let compaction_id = format!("compact_{}", self.ctx.id_generator.generate(self.ctx.time_source));
        let item = build_compaction_item(&compaction_id, &summary.content, &self.filter.config.summary_prefix);
        let stored_item = mark_local_compaction_item(&item);
        let usage = build_compaction_usage(self.messages, Some(summary), &self.filter.config.tiktoken_encoding);
        self.persist_response(Value::Array(vec![item]), Value::Array(vec![stored_item]), usage, budget)
            .await
    }

    /// Persist an uncompacted no-op: either the summarization callout failed
    /// under `on_failure: open`, or the collected conversation is schema-valid
    /// but empty (issue #1139), in which case there was nothing to summarize.
    ///
    /// The response `output` is an empty array: there is no summary, so no
    /// `compaction` item is emitted, and its absence is the caller's no-op
    /// signal. Returning the raw `{role, content}` messages instead would
    /// violate the Responses output schema (items require `type`/`id`/`status`).
    /// The intact conversation is still persisted as the record's history so a
    /// follow-up request referencing this response id rehydrates it in full
    /// (an empty conversation persists an empty history).
    async fn persist_uncompacted(&self, budget: &mut Option<SimpleBudget>) -> Result<Value, FilterAction> {
        if let Some(budget) = budget.as_mut() {
            reserve_compact_json(budget, &self.messages, COMPACTION_PERSIST_MULTIPLIER)?;
        }
        let usage = build_compaction_usage(self.messages, None, &self.filter.config.tiktoken_encoding);
        self.persist_response(
            Value::Array(Vec::new()),
            Value::Array(self.messages.to_vec()),
            usage,
            budget,
        )
        .await
    }

    /// Assemble the `response.compaction` object, persist the record, and return
    /// the object. `output` is the API-facing output array; `stored_messages` is
    /// the history persisted for rehydration continuity (the two differ on
    /// fail-open).
    #[expect(
        clippy::too_many_lines,
        reason = "response assembly and Store persistence share one reserved projection"
    )]
    async fn persist_response(
        &self,
        output: Value,
        stored_messages: Value,
        usage: Value,
        budget: &mut Option<SimpleBudget>,
    ) -> Result<Value, FilterAction> {
        if let Some(budget) = budget.as_mut() {
            let bytes = count_json_bytes(&output)
                .and_then(|size| size.checked_add(count_json_bytes(&stored_messages)?))
                .and_then(|size| size.checked_add(count_json_bytes(&usage)?))
                .and_then(|size| size.checked_add(self.req.model.len()))
                .and_then(|size| size.checked_add(1_024))
                .ok_or_else(reject_compaction_budget)?;
            reserve_compact_bytes(budget, bytes, COMPACTION_PERSIST_MULTIPLIER)?;
        }
        let resp_id = format!("resp_{}", self.ctx.id_generator.generate(self.ctx.time_source));
        let created_at = i64::try_from(self.ctx.time_source.now().as_secs()).unwrap_or(i64::MAX);
        let response_object = serde_json::json!({
            "id": resp_id,
            "object": "response.compaction",
            "created_at": created_at,
            "status": "completed",
            "output": output,
            "usage": usage,
        });

        let record = ResponseRecord {
            id: resp_id,
            owner: self.owner.clone(),
            created_at,
            model: self.req.model.clone(),
            response_object: response_object.clone(),
            input: stored_messages.clone(),
            messages: stored_messages,
        };
        self.store.upsert_response(&record).await.map_err(|e| {
            warn!(error = %e, "failed to persist explicit compaction response");
            reject_compact(500, "server_error", "failed to persist compaction response")
        })?;
        Ok(response_object)
    }
}

/// Build a `ResponseUsage` object for the compaction pass.
///
/// Prefers the token counts the summarization callout itself reported,
/// mapping the Chat Completions `usage` to the Responses shape. When the
/// backend omits usage (or on a fail-open pass-through), falls back to a
/// tiktoken estimate of the source conversation and produced summary.
fn build_compaction_usage(messages: &[Value], summary: Option<&Summarization>, tiktoken_encoding: &str) -> Value {
    if let Some(usage) = summary.and_then(|s| s.usage.as_ref()) {
        return map_chat_usage(usage);
    }
    let conversation_text = build_conversation_text(messages);
    let input_tokens = get_token_count(&conversation_text, tiktoken_encoding).unwrap_or(0);
    let output_tokens = summary
        .and_then(|s| get_token_count(&s.content, tiktoken_encoding))
        .unwrap_or(0);
    build_usage(input_tokens, 0, output_tokens, 0)
}

/// Map a Chat Completions `usage` object to the Responses `ResponseUsage` shape.
fn map_chat_usage(usage: &Value) -> Value {
    let field = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
    let input_tokens = field("prompt_tokens");
    let output_tokens = field("completion_tokens");
    let cached_tokens = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write_tokens = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cache_write_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = usage
        .get("completion_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total = usage
        .get("total_tokens")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| input_tokens.saturating_add(output_tokens));
    serde_json::json!({
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens, "cache_write_tokens": cache_write_tokens},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        "total_tokens": total,
    })
}

/// Assemble a `ResponseUsage` object from raw token counts.
fn build_usage(input_tokens: u64, cached_tokens: u64, output_tokens: u64, reasoning_tokens: u64) -> Value {
    serde_json::json!({
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens, "cache_write_tokens": 0},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        "total_tokens": input_tokens.saturating_add(output_tokens),
    })
}

/// Build a `FilterAction::Reject` for an explicit compact error.
fn reject_compact(status: u16, code: &str, message: &str) -> FilterAction {
    FilterAction::Reject(responses_error_rejection(status, code, message))
}

/// Parse the `context_management` JSON to find a compaction config.
///
/// The `context_management` field is an array like:
/// `[{"type": "compaction", "compact_threshold": 50000}]`
///
/// Returns:
/// - `Ok(None)` if `context_management` is absent, `null`, or an array with no compaction entry.
/// - `Ok(Some(params))` if a valid compaction entry is present.
/// - `Err(msg)` if `context_management` is present but not an array, or a compaction entry has an invalid
///   `compact_threshold` or `compaction_model`.
fn extract_compaction_config(context_management: &Option<Value>) -> Result<Option<CompactionParams>, String> {
    // Absent or explicit null: OpenAI treats both as "no context management".
    let Some(value) = context_management.as_ref().filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(array) = value.as_array() else {
        return Err("context_management must be an array".to_owned());
    };
    for entry in array {
        if entry.get("type").and_then(Value::as_str) == Some("compaction") {
            return parse_compaction_entry(entry).map(Some);
        }
    }
    Ok(None)
}

/// Parse a single `{"type": "compaction", ...}` entry into [`CompactionParams`].
fn parse_compaction_entry(entry: &Value) -> Result<CompactionParams, String> {
    let err_msg = "compact_threshold must be an integer of at least 1000";
    let raw_threshold = entry.get("compact_threshold").ok_or_else(|| err_msg.to_owned())?;
    let compact_threshold = raw_threshold.as_u64().ok_or_else(|| err_msg.to_owned())?;
    if compact_threshold < MIN_COMPACT_THRESHOLD {
        return Err(err_msg.to_owned());
    }
    let compaction_model = match entry.get("compaction_model") {
        Some(m) => Some(
            m.as_str()
                .ok_or_else(|| "compaction_model must be a string".to_owned())?
                .to_owned(),
        ),
        None => None,
    };
    Ok(CompactionParams {
        compact_threshold,
        compaction_model,
    })
}

/// Resolve the tiktoken singleton for the given encoding name.
fn resolve_tiktoken(encoding: &str) -> Option<&'static tiktoken_rs::CoreBPE> {
    match encoding {
        "cl100k_base" => Some(tiktoken_rs::cl100k_base_singleton()),
        "o200k_base" => Some(tiktoken_rs::o200k_base_singleton()),
        other => {
            warn!(encoding = other, "unknown tiktoken encoding, cannot estimate tokens");
            None
        },
    }
}

/// Pre-load the tiktoken BPE singleton at pipeline build time so the
/// first request does not pay the ~100ms merge-rule loading cost.
fn eager_init_tiktoken(encoding: &str) {
    resolve_tiktoken(encoding);
}

/// Estimate the token count for the given messages using tiktoken.
///
/// Uses the configured encoding (e.g. `cl100k_base`, `o200k_base`)
/// to tokenize the serialized conversation text. Runs inside
/// `block_in_place` because BPE tokenization is CPU-bound.
///
/// Returns `None` if the encoding name is not recognized.
fn get_token_count(conversation_text: &str, tiktoken_encoding: &str) -> Option<u64> {
    let bpe = resolve_tiktoken(tiktoken_encoding)?;
    let count = tokio::task::block_in_place(|| bpe.count_ordinary(conversation_text)) as u64;
    debug!(
        count,
        source = "tiktoken",
        encoding = tiktoken_encoding,
        "token count estimated"
    );
    Some(count)
}

/// Build a Chat Completions request for summarization.
///
/// The request body has this shape:
/// ```json
/// {
///   "model": "<model>",
///   "messages": [
///     {"role": "system", "content": "<system prompt + instructions>"},
///     {"role": "user", "content": "<conversation text>"}
///   ]
/// }
/// ```
fn build_summarization_request(conversation_text: &str, instructions: Option<&str>, model: &str) -> SubRequest {
    let system_content = match instructions {
        Some(inst) => format!("{inst}\n\n{SUMMARIZATION_SYSTEM_PROMPT}"),
        None => SUMMARIZATION_SYSTEM_PROMPT.to_owned(),
    };

    let body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": conversation_text}
        ]
    });

    let body_bytes = Bytes::from(serde_json::to_vec(&body).unwrap_or_default());

    let mut headers = http::HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    headers.insert(http::header::ACCEPT, http::HeaderValue::from_static("application/json"));

    SubRequest {
        method: http::Method::POST,
        uri: http::Uri::default(),
        headers,
        body: body_bytes,
    }
}

/// Parse the Chat Completions response, extracting the summary text and
/// the callout's own token usage.
///
/// Expected shape:
/// `{"choices": [{"message": {"content": "..."}}], "usage": {...}}`
fn parse_summarization_response(body: &[u8]) -> Result<Summarization, String> {
    let body: Value =
        serde_json::from_slice(body).map_err(|err| format!("failed to parse Chat Completions response JSON: {err}"))?;
    let content = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|msg| msg.get("content"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .ok_or_else(|| "Chat Completions response missing choices[0].message.content".to_owned())?;
    Ok(Summarization {
        content,
        usage: body.get("usage").cloned(),
    })
}

/// Build the compaction output item.
///
/// Returns: `{"type": "compaction", "id": "<id>", "encrypted_content": "<base64>"}`
/// with an optional `"summary_prefix"` when it differs from the default.
///
/// The summary is base64-encoded into `encrypted_content` to match the
/// OpenAI Responses API compaction item shape and make the content opaque
/// to clients.
fn build_compaction_item(id: &str, summary: &str, summary_prefix: &str) -> Value {
    let encrypted_content = base64::engine::general_purpose::STANDARD.encode(summary);
    let mut item = serde_json::json!({
        "type": "compaction",
        "id": id,
        "encrypted_content": encrypted_content
    });
    if summary_prefix != DEFAULT_SUMMARY_PREFIX
        && let Some(obj) = item.as_object_mut()
    {
        obj.insert("summary_prefix".to_owned(), Value::String(summary_prefix.to_owned()));
    }
    item
}

/// Replace conversation history with the compaction item.
///
/// After replacement:
/// - `state.messages` = `[compaction_item, ...current_turn]`
/// - `state.persisted_messages` = `[compaction_item, ...current_turn]`
///
/// The compaction item is `{"type": "compaction", "encrypted_content": "<base64>"}`.
/// The current turn is the tail of each message list whose length
/// matches `state.input`. File resolution and document extraction
/// rewrite that tail in place and leave `state.input` as the original
/// client payload, so compaction must not rebuild from `state.input`.
fn replace_messages(state: &mut ResponsesState, compaction_item: &Value) {
    let input_len = state.input.len();
    let mut message_tail = split_current_turn(&mut state.messages, input_len);
    let persisted_tail = state
        .persisted_messages_mut()
        .map(|persisted_messages| split_current_turn(persisted_messages, input_len));
    // The replay view carries the unmarked compaction item while the persisted
    // copy is marked, so the two views genuinely differ and cannot share one
    // payload. Rehydration strips the marker from the replay projection.
    let persisted_compaction_item = state
        .captures_persistence_history()
        .then(|| mark_local_compaction_item(compaction_item));

    state.messages.clear();
    state.messages.push(compaction_item.clone());
    state.messages.append(&mut message_tail);
    state.sync_current_input_start();

    if let (Some(persisted_messages), Some(mut persisted_tail), Some(persisted_compaction_item)) = (
        state.persisted_messages_mut(),
        persisted_tail,
        persisted_compaction_item,
    ) {
        persisted_messages.clear();
        persisted_messages.push(persisted_compaction_item);
        persisted_messages.append(&mut persisted_tail);
    }
}

/// Move the current-turn tail off `items`, leaving history behind to drop.
fn split_current_turn(items: &mut MessageHistory, input_len: usize) -> MessageHistory {
    let start = items.len().saturating_sub(input_len);
    items.split_off(start)
}

/// Build a text representation of instructions and tool definitions for token counting.
///
/// Returns an empty string when neither field is present. The result is
/// concatenated with conversation text so tiktoken counts the full context
/// window overhead, matching the behavior of `previous_usage.total_tokens`.
fn build_context_overhead_text(request_body: &Value) -> String {
    let mut buf = String::new();
    if let Some(instructions) = request_body.get("instructions").and_then(Value::as_str)
        && !instructions.is_empty()
    {
        append_line(&mut buf, "instructions", instructions);
    }
    if let Some(tools) = request_body.get("tools").and_then(Value::as_array)
        && !tools.is_empty()
    {
        let serialized = serde_json::to_string(tools).unwrap_or_default();
        append_line(&mut buf, "tools", &serialized);
    }
    buf
}

/// Format a message array as readable text for the summarization prompt.
///
/// Each message becomes `<label>: <text>`, separated by blank lines.
/// Handles regular messages, function/custom/shell/tool-search calls and
/// outputs, reasoning summaries, and prior compaction items.
fn build_conversation_text<'a>(messages: impl IntoIterator<Item = &'a Value> + 'a) -> String {
    let messages = messages.into_iter();
    let mut buf = String::with_capacity(messages.size_hint().0 * 100);
    for msg in messages {
        append_item(&mut buf, msg);
    }
    buf
}

/// Append a single conversation item to the text buffer.
#[expect(
    clippy::too_many_lines,
    reason = "flat match dispatch; splitting arms obscures the parallel structure"
)]
fn append_item(buf: &mut String, msg: &Value) {
    match msg.get("type").and_then(Value::as_str) {
        Some("compaction") => append_compaction_summary(buf, msg),
        Some("reasoning") => append_reasoning_summary(buf, msg),
        Some("function_call") => {
            let name = msg.get("name").and_then(Value::as_str).unwrap_or("unknown");
            let args = msg.get("arguments").and_then(Value::as_str).unwrap_or("");
            append_function_call(buf, name, args);
        },
        Some("function_call_output") => {
            // `output` is `string | content-list`; join the parts' text the same
            // way message content is handled so an array output is not dropped.
            let output = extract_text_parts(msg.get("output"));
            if !output.is_empty() {
                append_line(buf, "function_call_output", &output);
            }
        },
        Some("custom_tool_call") => {
            let name = msg.get("name").and_then(Value::as_str).unwrap_or("unknown");
            let input = msg.get("input").and_then(Value::as_str).unwrap_or("");
            append_function_call(buf, name, input);
        },
        Some("custom_tool_call_output") => {
            let output = extract_text_parts(msg.get("output"));
            if !output.is_empty() {
                append_line(buf, "function_call_output", &output);
            }
        },
        Some("shell_call") => {
            let commands = msg
                .get("action")
                .and_then(|a| a.get("commands"))
                .and_then(Value::as_array)
                .map(|cmds| cmds.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("; "))
                .unwrap_or_default();
            append_function_call(buf, "shell", &commands);
        },
        Some("shell_call_output") => {
            let mut parts = Vec::new();
            if let Some(entries) = msg.get("output").and_then(Value::as_array) {
                for entry in entries {
                    if let Some(stdout) = entry.get("stdout").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        parts.push(format!("stdout: {stdout}"));
                    }
                    if let Some(stderr) = entry.get("stderr").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        parts.push(format!("stderr: {stderr}"));
                    }
                    if let Some(outcome) = entry.get("outcome") {
                        if let Some(exit_code) = outcome.get("exit_code").and_then(Value::as_i64).filter(|&c| c != 0) {
                            parts.push(format!("exit_code: {exit_code}"));
                        }
                        if outcome.get("type").and_then(Value::as_str) == Some("timeout") {
                            parts.push("timeout".to_owned());
                        }
                    }
                }
            }
            if !parts.is_empty() {
                append_line(buf, "function_call_output", &parts.join("\n"));
            }
        },
        Some("tool_search_call") => {
            let args = msg
                .get("arguments")
                .map(|a| serde_json::to_string(a).unwrap_or_default())
                .unwrap_or_default();
            append_function_call(buf, "tool_search", &args);
        },
        Some("tool_search_output") => {
            let tools = msg.get("tools").and_then(Value::as_array);
            let rendered = match tools {
                Some(tools) if !tools.is_empty() => {
                    let defs: Vec<String> = tools
                        .iter()
                        .filter_map(|t| {
                            let name = t.get("name").and_then(Value::as_str)?;
                            let desc = t.get("description").and_then(Value::as_str).unwrap_or("");
                            let params = t
                                .get("parameters")
                                .map(|p| serde_json::to_string(p).unwrap_or_default());
                            Some(match params {
                                Some(p) => format!("{name}: {desc} ({p})"),
                                None => format!("{name}: {desc}"),
                            })
                        })
                        .collect();
                    format!("[{} tools found: {}]", defs.len(), defs.join("; "))
                },
                _ => "[0 tools found]".to_owned(),
            };
            append_line(buf, "function_call_output", &rendered);
        },
        _ => {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("unknown");
            let content = extract_content(msg);
            if !content.is_empty() {
                append_line(buf, role, &content);
            }
        },
    }
}

/// Append only the safe summary from a reasoning item, never raw reasoning text.
fn append_reasoning_summary(buf: &mut String, msg: &Value) {
    let Some(parts) = msg.get("summary").and_then(Value::as_array) else {
        return;
    };
    let mut summary = String::new();
    for part in parts {
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            summary.push_str(text);
        }
    }
    if !summary.is_empty() {
        append_line(buf, "assistant reasoning summary", &summary);
    }
}

/// Append `"<label>: <text>"` to `buf`, preceded by a blank line if not empty.
fn append_line(buf: &mut String, label: &str, text: &str) {
    if !buf.is_empty() {
        buf.push_str("\n\n");
    }
    buf.push_str(label);
    buf.push_str(": ");
    buf.push_str(text);
}

/// Decode a non-empty UTF-8 compaction summary from `encrypted_content`.
///
/// `String::from_utf8` reuses the decoded byte allocation, so validation and
/// rendering share one definition of representability without another copy.
fn decode_compaction_summary(msg: &Value) -> Option<String> {
    let encoded = msg.get("encrypted_content").and_then(Value::as_str)?;
    let decoded = base64::engine::general_purpose::STANDARD.decode(encoded).ok()?;
    String::from_utf8(decoded).ok().filter(|summary| !summary.is_empty())
}

/// Append a representable compaction item's summary to the buffer.
fn append_compaction_summary(buf: &mut String, msg: &Value) {
    if let Some(summary) = decode_compaction_summary(msg) {
        append_line(buf, "[previous context summary]", &summary);
    }
}

/// Append a function call entry without a temporary allocation.
fn append_function_call(buf: &mut String, name: &str, args: &str) {
    if !buf.is_empty() {
        buf.push_str("\n\n");
    }
    buf.push_str("function_call: ");
    buf.push_str(name);
    buf.push('(');
    buf.push_str(args);
    buf.push(')');
}

/// Extract text content from a message's `content` field.
fn extract_content(msg: &Value) -> Cow<'_, str> {
    extract_text_parts(msg.get("content"))
}

/// Extract text from a `content` or `output` field value.
///
/// The value can be a plain string, an array of content parts
/// (each with a `"text"` field), or absent/null.
///
/// Returns `Cow::Borrowed` for plain strings (zero-copy) and `Cow::Owned` for
/// array content that must be joined. Adjacent text parts are concatenated with
/// no separator, matching how the Responses-to-Chat translation joins text
/// (`convert_function_call_output` and the text-only content collapse, both
/// joined with no separator), so `"pass"` + `"word"` reads as `"password"` just
/// as the backend would see it. The renderer itself remains text-only; callers
/// must validate every item they will replace and may omit non-text content only
/// from a current-turn tail that remains preserved verbatim.
fn extract_text_parts(value: Option<&Value>) -> Cow<'_, str> {
    let Some(value) = value else {
        return Cow::Borrowed("");
    };
    if let Some(s) = value.as_str() {
        return Cow::Borrowed(s);
    }
    if let Some(arr) = value.as_array() {
        let mut joined = String::new();
        for part in arr {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                joined.push_str(text);
            }
        }
        if !joined.is_empty() {
            return Cow::Owned(joined);
        }
        return Cow::Borrowed("");
    }
    Cow::Borrowed("")
}
