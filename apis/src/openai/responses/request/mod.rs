// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Request-body fact owner for body-bearing Responses operations.
//!
//! Operation identity is consumed from the typed `AiOperationMatch` that the
//! `ai_operation` classifier publishes from the request head, so the body is
//! never inspected to decide whether this filter applies and the identity is not
//! re-derived here. `ai_operation` classifies in core's request-head phase
//! (praxis-proxy/praxis#1142), which runs once before any filter's buffered body
//! pre-read, so its match is available even under the pre-read this filter
//! triggers. A matched request is then deserialized once, and that one parsed value produces
//! every downstream fact: the classification metadata, the promoted routing
//! headers and filter results, the proxy-owned identifiers, and [`ResponsesState`].
//!
//! The filter runs in one of two roles, chosen by `initialize_state`:
//!
//! - A pre-routing fact publisher (`initialize_state: false`) classifies the body and promotes the model, stream,
//!   store, and stateful/stateless mode facts the router needs. It mints no identifiers and enforces no managed-path
//!   policy, so provider-owned traffic the router may still bind to a direct upstream keeps its fields intact. It
//!   caches its one parse in request extensions for a later managed pass to reuse; on a chain with no managed owner
//!   that cache is released, unconsumed, when the request ends.
//! - The managed owner (`initialize_state: true`, the default) rejects `code_interpreter`, `background=true`, and
//!   non-null `prompt` — which Praxis does not implement on gateway-managed paths — and builds [`ResponsesState`]. When
//!   a pre-routing pass cached its parse, the managed pass reuses it rather than deserializing the body a second time.
//!
//! Classification metadata is published under this filter's `openai_responses_request`
//! namespace, which downstream filters read. Filter results are published under
//! this filter's own name, since a branch condition must name the filter it is
//! attached to.
//!
//! # YAML
//!
//! ```yaml
//! filter: openai_responses_request
//! on_invalid: reject
//! headers:
//!   format: x-praxis-ai-format
//!   model: x-praxis-ai-model
//!   stream: x-praxis-ai-stream
//! ```

#[cfg(test)]
mod tests;

use async_trait::async_trait;
use bytes::Bytes;
use praxis_filter::{
    BoundUpstreamBodyOutcome, FilterAction, FilterError, HttpFilter, HttpFilterContext,
    body::{BodyAccess, BodyMode},
    parse_filter_config,
};
use tracing::{debug, trace};

use super::{
    bound_body_outcome,
    config::{ResponsesClassificationConfig, ResponsesRequestConfig, build_config},
    error::{responses_error_rejection, responses_error_rejection_with_code, responses_error_rejection_with_param},
    extract_conversation_id,
    routes::{self as responses_routes, ResponsesOperation},
    state::ResponsesState,
};
use crate::{
    RecordAiMetadata as _,
    classifier::{AiRequestFormat, ClassifiedRequest, classify_object, empty_result},
    json_body::MAX_JSON_BODY_BYTES,
    model_field::{self, DUPLICATE_MODEL_MESSAGE, ParseError},
    operation::RequestBody,
    operation_classifier::AiOperationMatch,
};

/// Filter name as configured in a pipeline.
const FILTER_NAME: &str = "openai_responses_request";

/// Request member naming vLLM's caller-supplied history extension.
const PREVIOUS_INPUT_MESSAGES: &str = "previous_input_messages";

/// Processes a Responses request body once and initializes state.
///
/// Enable Cargo feature `openai-responses` to compile and register this
/// experimental filter. Default and `full` builds exclude it.
///
/// The operation is recognized from the request head, and the registry decides
/// which operations carry a body worth parsing: create, compact, and input
/// token counts. Bodyless operations — fetch, delete, cancel, list input items,
/// and the `WebSocket` handshake — are released untouched, as is Conversations
/// API traffic. `on_invalid` governs only bodies that fail to parse. A body
/// that repeats its top-level `model` is refused with a 400 on every entry,
/// before any routing fact is published, because no single model exists for
/// routing to act on.
///
/// On managed paths, rejects `code_interpreter`, `background=true`, and non-null
/// `prompt` with a 400 because the gateway does not implement them. The
/// pre-routing fact publisher leaves these fields intact for direct upstreams.
/// A non-null `prompt` is the
/// deprecated OpenAI reusable prompt object (`{ id, version, variables }`);
/// OpenAI retires reusable prompts and `v1/prompts` on 2026-11-30, so clients
/// should move its content into `input` rather than rely on the gateway to
/// resolve the saved object. Prefer `input` over top-level `instructions`,
/// which managed-path content-policy extraction does not screen.
///
/// On managed Responses creates, omit `previous_input_messages` or set it to
/// `null` or `[]`, including on the first turn and with `store: false`. Any
/// other value returns HTTP 400. To supply earlier messages yourself, include
/// them in `input`. To resume stored history, use either `previous_response_id`
/// or `conversation`. Provider-owned routes forward `previous_input_messages`
/// unchanged.
///
/// Promotes `openai_responses_request.*` metadata, publishes filter results
/// under `openai_responses_request`, and generates
/// `responses.response_id` (`resp_` + 32 hex chars, CSPRNG),
/// `responses.conversation_id`, `responses.store`, `responses.background`, and
/// `responses.stream`.
/// Structured image/audio input is published as `modality` metadata and a
/// branch result; it is never promoted to an HTTP header.
pub struct OpenaiResponsesRequestFilter {
    /// Classification, promotion, and state configuration.
    config: ResponsesRequestConfig,
}

impl OpenaiResponsesRequestFilter {
    /// Create the filter from parsed YAML configuration.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] when configuration is invalid.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: ResponsesRequestConfig = parse_filter_config(FILTER_NAME, config)?;
        let shared = build_config(FILTER_NAME, cfg.shared)?;
        Ok(Box::new(Self {
            config: ResponsesRequestConfig { shared, ..cfg },
        }))
    }

    /// Enforce the managed-path policy and initialize state from one parse.
    ///
    /// Runs on the managed owner, either directly from its own parse or from the
    /// parse a pre-routing pass cached. Provider-owned fields that gateway-managed
    /// create requests cannot honor are rejected before any state is built.
    #[expect(
        clippy::too_many_lines,
        reason = "field-rejection, budget preflight, and state construction form one managed-create path"
    )]
    fn finish_managed_request(&self, ctx: &mut HttpFilterContext<'_>, cached: CachedRequestParse) -> FilterAction {
        let CachedRequestParse {
            parsed,
            classified,
            operation,
            // The parse matches the body in flight (confirmed at consume), so these
            // raw bytes are the authoritative size for the retained-payload budget.
            raw,
        } = cached;

        if let Some(action) = reject_unsupported_managed_fields(&classified, &parsed) {
            return action;
        }
        if operation == ResponsesOperation::CreateResponse
            && let Some(action) = reject_unsupported_responses_tools(&parsed)
        {
            return action;
        }
        if let Some(action) = reject_conflicting_history_selectors(&parsed) {
            return action;
        }
        if operation == ResponsesOperation::CreateResponse
            && let Some(action) = reject_caller_supplied_history(&parsed)
        {
            return action;
        }

        if let Some(reason) = state_skip_reason(&classified, &self.config, operation) {
            trace!(reason, "leaving Responses state uninitialized");
            return FilterAction::Release;
        }

        // A budgeted create carries its retained-payload accounting into state; any
        // other request, and any chain without the policy, carries none.
        let budget =
            if operation == ResponsesOperation::CreateResponse && classified.format == AiRequestFormat::Responses {
                match super::plain_agentic_budget(ctx, &parsed, &raw) {
                    Ok(budget) => budget,
                    Err(action) => return action,
                }
            } else {
                None
            };

        let response_id = format!("resp_{}", ctx.id_generator.generate(ctx.time_source));
        let conversation_id = resolve_conversation_id(ctx, &parsed);

        enrich_context(ctx, &classified, &response_id, &conversation_id);
        // Must follow `enrich_context`: the owner is bound to the canonical
        // conversation ID that call publishes, and the Conversations response path
        // reads this immutable owner when appending the completed turn.
        #[cfg(feature = "openai-conversations")]
        crate::openai::conversations::capture_validated_append_owner(ctx);
        insert_responses_state(ctx, parsed, &response_id, budget);

        debug!(
            response_id = %response_id,
            conversation_id = %conversation_id,
            "managed create request processed and state initialized"
        );

        FilterAction::Release
    }

    /// Parse, classify, and publish routing facts for an entry with no cached parse.
    ///
    /// A pre-routing fact publisher hands its parse to a later managed pass; a
    /// managed owner with no earlier pass finishes the request from this one parse.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] when publishing classification facts fails.
    fn classify_fresh_request(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &Option<Bytes>,
        operation: ResponsesOperation,
    ) -> Result<FilterAction, FilterError> {
        // A body that cannot be classified follows `on_invalid` instead.
        let (parsed, classified) = match parse_and_classify_create_body(body) {
            Ok(pair) => pair,
            Err(Unclassifiable::Format(format)) => return handle_unclassifiable(ctx, format, &self.config.shared),
            Err(Unclassifiable::DuplicateModel) => {
                debug!("refusing Responses request with a repeated top-level model");
                return Ok(FilterAction::Reject(responses_error_rejection(
                    400,
                    "invalid_request_error",
                    DUPLICATE_MODEL_MESSAGE,
                )));
            },
        };

        // Routing facts are published for every entry, in whichever phase it
        // runs, so the router and downstream consumers read the same
        // classification whether or not a managed pass follows.
        let mode = super::compute_mode(&classified);
        publish_classification(ctx, &classified, &self.config.shared, mode)?;

        let cached = CachedRequestParse {
            parsed,
            classified,
            operation,
            // Cloning `Bytes` bumps a refcount; it does not copy the body, which is
            // alive in the pipeline regardless. Held so the owner can detect a body
            // rewrite between this pass and its own.
            raw: body.clone().unwrap_or_default(),
        };

        if !self.config.initialize_state {
            // A pre-routing fact publisher mints no identifiers and enforces no
            // managed-path policy, so provider-owned traffic the router may still
            // bind to a direct upstream keeps its fields intact.
            //
            // Its single parse is cached in request extensions for a later managed
            // pass to reuse, so a managed create body is deserialized exactly once
            // across both phases. On a chain with no managed owner nothing consumes
            // it and the request-scoped extension is released when the request ends.
            ctx.extensions.insert(cached);
            return Ok(FilterAction::Release);
        }

        // A managed owner with no earlier pass does both jobs from this one parse.
        Ok(self.finish_managed_request(ctx, cached))
    }
}

#[async_trait]
impl HttpFilter for OpenaiResponsesRequestFilter {
    fn name(&self) -> &'static str {
        "openai_responses_request"
    }

    /// Both roles read the request body at the pre-read phase: the fact publisher
    /// to classify and cache, the managed owner to classify when no pre-routing
    /// pass ran.
    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    }

    /// The managed owner also offers the bound-upstream phase, so a chain can
    /// defer its policy enforcement until the router has selected a logical
    /// provider.
    ///
    /// Declaring both hooks is what lets the operator choose with a
    /// `bound_upstream` condition: core schedules the bound-upstream hook when
    /// that condition is present and the pre-read hook otherwise, never both.
    /// Deferring matters for mixed chains, where provider-owned traffic must
    /// reach its upstream with its own fields intact while gateway-managed
    /// requests are still held to the managed-path policy.
    ///
    /// A pure fact publisher (`initialize_state: false`) enforces no managed-path
    /// policy, so it has nothing to defer: it offers the pre-read hook only, like
    /// the classifier it replaces. Declaring the bound-upstream hook anyway would
    /// make a facts-only entry a bound-upstream participant and, in a chain with
    /// an iterative request router, promote the router to a binding publisher it
    /// never needed to be.
    fn bound_upstream_request_body_access(&self) -> BodyAccess {
        if self.config.initialize_state {
            BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer {
            max_bytes: Some(MAX_JSON_BODY_BYTES),
        }
    }

    /// Only the managed owner offers the response path, and only for
    /// end-of-stream teardown of the per-request MCP sessions it mints.
    ///
    /// A pure fact publisher (`initialize_state: false`) mints no sessions, so it
    /// has nothing to tear down and declines response-body access entirely. This
    /// mirrors [`Self::bound_upstream_request_body_access`]: were a facts-only
    /// entry to declare access, it would join the response body as a `Stream`
    /// participant and could downgrade a co-located store filter's buffered
    /// accumulation, breaking streamed-response persistence.
    fn response_body_access(&self) -> BodyAccess {
        if self.config.initialize_state {
            BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    /// Streamed, because the response body is never buffered here.
    ///
    /// The response path exists only for end-of-stream teardown.
    fn response_body_mode(&self) -> BodyMode {
        BodyMode::Stream
    }

    /// All work happens in the body phases; the header phase is a no-op.
    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "classification and budget admission share one body pass"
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

        // Compact owns its parse and retained-payload ledger, so the managed
        // owner must not mint a second unmetered request state for it. Its parse
        // also refuses a repeated top-level model, so releasing before the
        // duplicate check below cannot bypass that rule. Only the state-building
        // instance short-circuits here; the facts-only classifier
        // (`initialize_state: false`) must still classify compact so it promotes
        // the routing format header the binding router needs.
        if self.config.initialize_state
            && ctx.extensions.get::<super::AgenticBudgetPolicy>().is_some()
            && ctx.request.method == http::Method::POST
            && ctx.request.uri.path().trim_end_matches('/') == "/v1/responses/compact"
        {
            return Ok(
                super::initial_agentic_budget_rejection(ctx, body.as_deref().unwrap_or_default())
                    .unwrap_or(FilterAction::Release),
            );
        }

        let Some(matched) = matched_responses_operation(ctx) else {
            trace!(
                method = %ctx.request.method,
                path = ctx.request.uri.path(),
                "not a Responses operation"
            );
            return Ok(FilterAction::Release);
        };

        // A bodyless operation (fetch, delete, cancel, list input items, or the
        // WebSocket handshake), or an operation whose body the specification
        // marks optional that arrived without one, is a valid Responses request
        // with nothing to classify. The endpoint is authoritative, so the format
        // fact is still promoted for header-based routing — a fetch or delete
        // reaches the managed store exactly as it did under the former
        // classifier — but no body-derived facts, routing mode, or state are
        // produced, and an absent optional body is not an invalid body that must
        // reach `on_invalid`.
        if !matched.body.is_present() || (!matched.body.is_required() && body.as_deref().is_none_or(<[u8]>::is_empty)) {
            trace!(
                path = ctx.request.uri.path(),
                "bodyless Responses operation, publishing operation identity only"
            );
            return publish_bodyless_operation(ctx, &self.config.shared);
        }

        // Preflight the raw body against the request-wide retained budget before
        // the first parser allocates, on both the cache-reuse and fresh paths.
        if let Some(action) = super::initial_agentic_budget_rejection(ctx, body.as_deref().unwrap_or_default()) {
            return Ok(action);
        }

        // A managed owner reuses the parse a pre-routing pass cached, so a managed
        // create body is deserialized exactly once across both phases — under two
        // guards.
        //
        // Only a managed owner may consume it. Consuming the cache runs the managed
        // finish, which applies the create-field rejections and initializes state; a
        // facts-only instance (`initialize_state: false`) reusing it would enforce
        // managed-path policy it must not — rejecting `background: true` or minting
        // `ResponsesState` on a pure classification pass. A facts-only instance
        // therefore leaves the cache in place and classifies fresh below.
        //
        // And only while the body is unchanged. A request filter between the caching
        // pass and this owner may rewrite the body (model remap, document
        // extraction, file inlining); the cached parse is then stale, so the owner
        // re-parses the current bytes rather than rebuild state — and the translated
        // request — from a body no longer being sent.
        // The short-circuit keeps a facts-only instance from even removing the
        // cache: `remove` runs only once `initialize_state` has held.
        if self.config.initialize_state
            && let Some(cached) = ctx.extensions.remove::<CachedRequestParse>()
        {
            if cached.matches_body(body) {
                return Ok(self.finish_managed_request(ctx, cached));
            }
            trace!("cached parse is stale after an intervening body rewrite; re-parsing");
        }

        // No reusable cache: parse, classify, and publish facts from this phase.
        self.classify_fresh_request(ctx, body, matched.operation)
    }

    /// Same processing, deferred until a logical provider is bound.
    ///
    /// Shares one implementation with the pre-read hook so the two phases
    /// cannot diverge, and so state is initialized exactly once however the
    /// chain scheduled this filter.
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

    /// Release per-request MCP sessions once the outer response is finished.
    ///
    /// This filter runs outside the iterative request/response loop, so its
    /// terminal response-body hook sees extensions restored after every finite
    /// or streamed agentic round — unlike a response-header hook, which precedes
    /// streamed body execution. Draining here gives every warm session its final
    /// opportunity for reuse before bounded graceful shutdown.
    async fn on_response_body(
        &self,
        #[cfg_attr(
            not(feature = "openai-mcp-tools"),
            expect(unused_variables, reason = "the response context only carries the MCP session pool")
        )]
        ctx: &mut HttpFilterContext<'_>,
        _body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if end_of_stream {
            #[cfg(feature = "openai-mcp-tools")]
            if let Some(pool) = ctx.extensions.remove::<crate::mcp_client::McpSessionPool>() {
                pool.drain_in_background();
            }
        }
        Ok(FilterAction::Continue)
    }
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Reject provider-owned fields that gateway-managed create requests cannot honor.
fn reject_unsupported_managed_fields(
    classified: &ClassifiedRequest,
    parsed: &serde_json::Value,
) -> Option<FilterAction> {
    super::handle_unsupported_background(classified).or_else(|| {
        (classified.format == AiRequestFormat::Responses)
            .then(|| super::reject_prompt_template(parsed))
            .flatten()
    })
}

/// One deserialization carried from the pre-routing pass to the managed pass.
///
/// Publishing routing facts requires parsing the body before the router runs, and
/// the managed owner needs the same parse after binding. The pre-routing publisher
/// holds the parse here, keyed in request extensions, so a managed create body is
/// deserialized exactly once across both phases rather than re-parsed per entry.
/// On a chain with no managed owner nothing consumes it and the request-scoped
/// extension is released when the request ends.
struct CachedRequestParse {
    /// The parsed request body, moved into state initialization.
    parsed: serde_json::Value,
    /// Its classification, derived from the same parse.
    classified: ClassifiedRequest,
    /// The operation the request head resolved to.
    operation: ResponsesOperation,
    /// The raw body the parse was taken from, held to detect an intervening
    /// rewrite. Cloning [`Bytes`] bumps a refcount rather than copying the body,
    /// and the buffer is alive in the pipeline regardless, so this adds no
    /// allocation.
    raw: Bytes,
}

impl CachedRequestParse {
    /// Whether the body now in flight is still the one this parse was taken from.
    ///
    /// A request filter placed between the caching pass and the managed owner may
    /// rewrite the body — `openai_responses_model_rewrite` remapping the model,
    /// `openai_doc_extract` converting `input_file` parts to `input_text`,
    /// `openai_file_resolve` inlining `file_data`. The cached parse is then stale,
    /// so the owner must re-parse the current bytes rather than rebuild state, and
    /// the translated upstream request, from a body no longer being sent. Comparing
    /// the bytes keeps the cache correct under any such mutation without each
    /// rewriting filter having to know the cache exists.
    fn matches_body(&self, body: &Option<Bytes>) -> bool {
        body.as_deref().unwrap_or_default() == self.raw.as_ref()
    }
}

/// Drop any cached pre-routing parse after an intervening body rewrite.
///
/// The pre-routing fact publisher hands its parse to the managed owner through
/// [`CachedRequestParse`]. That parse is taken from the body as received.
///
/// Correctness against a body rewrite does not rest here: the owner compares the
/// cached body against the one in flight ([`CachedRequestParse::matches_body`]) and
/// re-parses on a mismatch, so a stale parse is never consumed even if nothing
/// invalidated it. `openai_responses_model_rewrite` still calls this right after it
/// remaps the model, as an early free of a parse known to be stale rather than the
/// sole safeguard — without it the owner would detect the mismatch and re-parse
/// anyway.
pub(crate) fn invalidate_cached_request_parse(ctx: &mut HttpFilterContext<'_>) {
    if ctx.extensions.remove::<CachedRequestParse>().is_some() {
        trace!("dropped cached request parse");
    }
}

/// A matched Responses operation and its declared request-body shape.
struct MatchedOperation {
    /// Which Responses operation the request head resolved to.
    operation: ResponsesOperation,
    /// The body shape the registry declares for it.
    body: RequestBody,
}

/// Why this request should not receive `ResponsesState`, if it should not.
///
/// `ResponsesState` describes a response being created: it carries the
/// conversation, the generated identifier, and the MCP approval state the
/// agentic loop acts on.
///
/// Returns `None` when state belongs, and otherwise the reason it does not, so
/// the caller logs one line rather than repeating a guard per case.
fn state_skip_reason(
    classified: &ClassifiedRequest,
    config: &ResponsesRequestConfig,
    operation: ResponsesOperation,
) -> Option<&'static str> {
    if classified.format != AiRequestFormat::Responses {
        // Another protocol keeps its own identity. Giving it Responses state
        // would let state-driven filters pick up traffic the validation stage
        // this replaces released untouched.
        return Some("body is classified as another protocol");
    }
    if !config.initialize_state {
        // The chain consumes no state. Classification is still published, so
        // routing and branching are unaffected.
        return Some("initialize_state is disabled for this chain");
    }
    if operation != ResponsesOperation::CreateResponse {
        // Compact and input-token-count are not creating a response, and
        // giving them create state lets a token count read as an approval.
        return Some("operation does not create a response");
    }
    None
}

/// Publish the classification facts for one body.
///
/// Shared by the classified path and the unclassifiable one so both publish the
/// same keys, as the standalone classifier did for every body it saw.
///
/// # Errors
///
/// Returns [`FilterError`] when a filter result cannot be published.
fn publish_classification(
    ctx: &mut HttpFilterContext<'_>,
    classified: &ClassifiedRequest,
    config: &ResponsesClassificationConfig,
    mode: Option<&'static str>,
) -> Result<(), FilterError> {
    super::install_error_formatter(ctx, classified.format);
    super::write_metadata(ctx, classified, mode);
    super::promote_headers(ctx, classified, config, mode);
    super::promote_filter_results(ctx, FILTER_NAME, classified, mode)
}

/// Apply `on_invalid` to a body that could not be classified.
///
/// `reject` and `error` return the configured rejection. `continue` forwards
/// the request, but still publishes the `invalid_json` or `non_json` facts, so
/// a chain that routes or branches on those keys behaves as it did before this
/// filter replaced the classifier and validator pair.
///
/// # Errors
///
/// Returns [`FilterError`] when a filter result cannot be published.
fn handle_unclassifiable(
    ctx: &mut HttpFilterContext<'_>,
    format: AiRequestFormat,
    config: &ResponsesClassificationConfig,
) -> Result<FilterAction, FilterError> {
    if let Some(action) = super::handle_invalid_format(format, config) {
        debug!(format = format.as_str(), "rejecting unclassifiable create body");
        return Ok(action);
    }

    let classified = empty_result(format);
    let mode = super::compute_mode(&classified);
    publish_classification(ctx, &classified, config, mode)?;

    debug!(
        format = format.as_str(),
        "forwarding unclassifiable create body under on_invalid: continue"
    );
    Ok(FilterAction::Release)
}

/// Classify a body on an operation `ai_operation` already identified as Responses.
///
/// The consumed [`AiOperationMatch`] is authoritative over body heuristics, so the
/// format is `openai_responses` regardless of the body's shape. A valid create
/// body may omit every discriminator the heuristics look for — `{"model":"gpt-5"}`
/// is a legitimate create request — and a body whose keys resemble Chat
/// Completions or Anthropic Messages is still a Responses request on
/// `POST /v1/responses`. Deriving the format from the body instead would let one
/// request's JSON shape override the operation identity: the router would miss the
/// Responses cluster, downstream Responses filters would skip the request, and
/// `background: true` would slip past a rejection that keys off the published
/// format.
///
/// The remaining facts — model, stream, store, and the stateful markers — are
/// still read from the body, since routing and state depend on them; only the
/// protocol identity is fixed by the matched operation.
fn classify_matched_operation(obj: &serde_json::Map<String, serde_json::Value>) -> ClassifiedRequest {
    classify_object(obj, AiRequestFormat::Responses)
}

/// The Responses operation the request head resolves to, with its declared
/// request-body shape.
///
/// Consumed from the typed [`AiOperationMatch`] that `ai_operation` publishes
/// from the request head, so operation identity, protocol, and body shape all
/// come from the one head classification rather than a second route lookup here.
/// `ai_operation` classifies in core's request-head phase, which runs once
/// before any filter's buffered body pre-read, so its match is in
/// `ctx.extensions` even under the pre-read this filter's `BodyMode::StreamBuffer`
/// triggers.
///
/// Only a match whose protocol is Responses is returned; another protocol's
/// match (Chat Completions, Anthropic, Conversations), or no match at all, yields
/// `None` and the request is released untouched. The request-head phase
/// (praxis-proxy/praxis#1142) is guaranteed ahead of every pre-read step, so the
/// identity is published before this filter's pre-read — and before an oversized
/// body could be rejected with a 413.
///
/// Every matched Responses operation is returned, body-bearing or not: the
/// endpoint is authoritative that the request is Responses even when there is no
/// body to classify. Bodyless operations — fetch, delete, cancel, list input
/// items, and the `WebSocket` handshake — still need their format fact promoted
/// so header-based routing reaches the managed path; the caller inspects
/// [`MatchedOperation::body`] to decide between publishing operation identity
/// only and parsing a create body.
fn matched_responses_operation(ctx: &HttpFilterContext<'_>) -> Option<MatchedOperation> {
    let matched = ctx.extensions.get::<AiOperationMatch>()?;
    if matched.application_protocol != responses_routes::APPLICATION_PROTOCOL {
        return None;
    }
    let operation = responses_routes::operation_for_id(matched.operation_id)?;
    Some(MatchedOperation {
        operation,
        body: matched.request_body,
    })
}

/// Publish the operation's identity when it carries no body to parse.
///
/// The endpoint is authoritative that this is a Responses request even with
/// nothing to classify, so the configured format header is still promoted and
/// header-based routing can see the request. There are no body-derived facts,
/// no routing mode, and no state.
///
/// # Errors
///
/// Returns [`FilterError`] when a filter result cannot be published.
fn publish_bodyless_operation(
    ctx: &mut HttpFilterContext<'_>,
    config: &ResponsesClassificationConfig,
) -> Result<FilterAction, FilterError> {
    let classified = empty_result(AiRequestFormat::Responses);
    publish_classification(ctx, &classified, config, None)?;
    Ok(FilterAction::Release)
}

/// Why a create body produced no classification.
enum Unclassifiable {
    /// The body is not a JSON object; `on_invalid` decides with this format.
    Format(AiRequestFormat),
    /// The object repeats its top-level `model`; always refused.
    DuplicateModel,
}

/// Parse a create body once and extract its routing facts.
///
/// Returns the parsed value alongside its classification so the caller holds
/// both from a single deserialization. A missing body is an empty slice rather
/// than an error, and a top-level value that is not an object is
/// `invalid_json`, both matching the classifier this filter replaces.
///
/// # Errors
///
/// Returns why the body cannot be classified: the format to publish, or a
/// repeated top-level `model`.
fn parse_and_classify_create_body(
    body: &Option<Bytes>,
) -> Result<(serde_json::Value, ClassifiedRequest), Unclassifiable> {
    let bytes: &[u8] = body.as_deref().unwrap_or(&[]);
    let object = model_field::parse_object(bytes).map_err(|error| match error {
        ParseError::DuplicateModel => Unclassifiable::DuplicateModel,
        ParseError::Json(_) if bytes.is_empty() => Unclassifiable::Format(AiRequestFormat::NonJson),
        ParseError::Json(_) | ParseError::NotObject => Unclassifiable::Format(AiRequestFormat::InvalidJson),
    })?;
    let classified = classify_matched_operation(&object);
    Ok((serde_json::Value::Object(object), classified))
}

/// Reject requests that select both supported sources of conversation history.
fn reject_conflicting_history_selectors(body: &serde_json::Value) -> Option<FilterAction> {
    let conflicts = body.get("previous_response_id").is_some_and(|value| !value.is_null())
        && body.get("conversation").is_some_and(|value| !value.is_null());
    conflicts.then(|| {
        FilterAction::Reject(responses_error_rejection_with_code(
            400,
            "invalid_request_error",
            "mutually_exclusive_parameters",
            "Mutually exclusive parameters. Ensure you are only providing one of: 'previous_response_id' or 'conversation'.",
        ))
    })
}

/// Reject a non-empty vLLM `previous_input_messages` extension on managed paths.
///
/// Praxis owns the history sent to inference on managed routes: it rehydrates
/// stored turns into `input`. On its Harmony rendering path (gpt-oss models),
/// vLLM places `previous_input_messages` in front of that history. vLLM rejects
/// the field alongside `previous_response_id`, but Praxis strips that selector
/// before forwarding, so the guard never fires and the model could see messages
/// Praxis never persisted. Praxis cannot tell which rendering path a backend
/// uses, so it rejects the field on every managed route. Absent, `null`, and
/// `[]` carry no history and are accepted; any other value is rejected before
/// inference. The pre-routing fact publisher never reaches this check, so
/// provider-owned passthrough keeps the field intact.
fn reject_caller_supplied_history(body: &serde_json::Value) -> Option<FilterAction> {
    let supplied = body
        .get(PREVIOUS_INPUT_MESSAGES)
        .is_some_and(|value| !value.is_null() && value.as_array().is_none_or(|items| !items.is_empty()));
    supplied.then(|| {
        FilterAction::Reject(responses_error_rejection_with_param(
            400,
            "invalid_request_error",
            "unsupported_parameter",
            Some(PREVIOUS_INPUT_MESSAGES),
            "previous_input_messages is not supported on gateway-managed routes; \
             include earlier messages in input, or resume stored history with \
             previous_response_id or conversation.",
        ))
    })
}

/// Reject Responses hosted tools the gateway cannot execute on managed paths.
fn reject_unsupported_responses_tools(body: &serde_json::Value) -> Option<FilterAction> {
    let has_code_interpreter = body
        .get("tools")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|tools| {
            tools
                .iter()
                .any(|tool| tool.get("type").and_then(serde_json::Value::as_str) == Some("code_interpreter"))
        });

    has_code_interpreter.then(|| {
        FilterAction::Reject(responses_error_rejection(
            400,
            "invalid_request_error",
            "The code_interpreter tool is not supported by this gateway.",
        ))
    })
}

/// Extract or generate a conversation ID for the request.
fn resolve_conversation_id(ctx: &HttpFilterContext<'_>, body: &serde_json::Value) -> String {
    if let Some(id) = extract_conversation_id(body) {
        trace!(conversation_id = %id, "conversation ID extracted from request");
        id
    } else {
        let id = format!("conv_{}", ctx.id_generator.generate(ctx.time_source));
        trace!(conversation_id = %id, "conversation ID generated");
        id
    }
}

/// Publish validated request facts for downstream filters.
///
/// Reads the parsed classification directly rather than round-tripping through
/// classifier metadata, so these values cannot disagree with the body they came
/// from. Spec defaults apply: `store` defaults to true, the others to false.
fn enrich_context(
    ctx: &mut HttpFilterContext<'_>,
    classified: &ClassifiedRequest,
    response_id: &str,
    conversation_id: &str,
) {
    ctx.record_ai_metadata("responses.response_id", response_id);
    ctx.record_ai_metadata("responses.conversation_id", conversation_id);

    let store = classified.store.unwrap_or(true);
    let background = classified.background.unwrap_or(false);
    let stream = classified.stream.unwrap_or(false);

    ctx.record_ai_metadata("responses.store", if store { "true" } else { "false" });
    ctx.record_ai_metadata("responses.background", if background { "true" } else { "false" });
    ctx.record_ai_metadata("responses.stream", if stream { "true" } else { "false" });

    trace!(store, background, stream, "request facts published");
}

/// Initialize canonical request state, including metadata that must survive IRR steps.
fn insert_responses_state(
    ctx: &mut HttpFilterContext<'_>,
    parsed: serde_json::Value,
    response_id: &str,
    budget: Option<super::agentic_loop::budget::SimpleBudget>,
) {
    let mut state = ResponsesState::from_managed_request_body(parsed);
    state.response_id = Some(response_id.to_owned());
    state.simple_budget = budget;
    ctx.extensions.insert(state);
}
