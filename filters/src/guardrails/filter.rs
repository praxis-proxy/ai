// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! [`AiGuardrailsFilter`] implementation and `HttpFilter` trait impl.

use std::{sync::Arc, time::Instant};

use async_trait::async_trait;
use bytes::Bytes;
#[cfg(feature = "openai-responses")]
use praxis_ai_apis::openai::{local_tool_guardrail_messages, record_local_tool_guardrail_failure};
use praxis_ai_apis::{
    guardrail_messages::{GuardrailMessageDirection, GuardrailTextLocations, extract_with_locations},
    json_body::MAX_JSON_BODY_BYTES,
    operation_classifier::AiOperationMatch,
};
use praxis_core::{config::InsecureOptions, subrequest::SubRequestClient};
#[cfg(test)]
use praxis_filter::parse_filter_config;
use praxis_filter::{
    BodyAccess, BodyMode, FilterAction, FilterError, FilterPipeline, HttpFilter, HttpFilterContext, IterationState,
    Rejection, SubrequestRuntime,
};

use super::{
    body_redaction::apply_redactions_or_fail,
    config::{AiGuardrailsConfig, DEFAULT_MAX_BODY_BYTES, PhaseConfig, ProviderType},
    http_checks::{
        ResponseScreening, STREAMING_RESPONSE_GUARDRAIL_ERROR, callout_deadline, clear_response_content_length,
        current_callout_depth, is_chat_completions_request, is_screenable_model_response,
        reject_streaming_for_request_phase, reject_streaming_for_response_only, replace_body_with_error_json,
        request_asks_for_structured_json, response_is_encoded, response_is_event_stream, response_screening,
    },
    providers::{GuardCalloutRuntime, GuardPhase, GuardResult, nemo},
};

// -----------------------------------------------------------------------------
// AiGuardrailsFilter
// -----------------------------------------------------------------------------

/// Calls an external AI guardrail provider to evaluate request and
/// response bodies. The provider determines whether content should
/// be passed, blocked, or redacted.
///
/// Registered as a security filter. Pipeline validation rejects
/// `failure_mode: open` unless `insecure_options.allow_open_security_filters`
/// is set. `insecure_options.skip_pipeline_validation` also bypasses this
/// check. With `failure_mode: open` enabled, a provider timeout or error
/// during request screening can forward an unscreened request.
///
/// Request `conditions:` are rejected for the same reason: a security filter
/// must not be skipped for non-matching requests. Body hooks do not run
/// inside a branch, so a router branch is not a substitute. A guarded
/// pipeline must run `ai_operation` before this filter. The operation match
/// selects the protocol-specific extractor for request and response bodies;
/// guardrails never classifies arbitrary JSON itself. A missing match,
/// unsupported operation, or malformed body fails closed.
///
/// Every provider callout runs through Praxis's filtered-subrequest executor.
/// The optional `outbound_chain` adds destination-bound authentication,
/// authorization, audit, and static service credentials; when omitted it
/// defaults to an empty pass-through chain. Parent and child contexts stay
/// isolated; user-scoped credential projection is handled separately in #880.
///
/// Because this filter reads the request body before the header-phase
/// security filters on the main chain run, operators should treat the
/// pre-read body as untrusted input and configure an outbound chain whenever
/// the provider requires destination-bound policy enforcement.
///
/// **Wire format:** client request/response evaluation dispatches from the
/// authoritative `ai_operation` match. Chat Completions, selected OpenAI
/// Responses operations, and selected Anthropic Messages text content are
/// supported by the shared extractor. MCP requires its protocol filter to
/// publish `mcp_jsonrpc` identity before it can be extracted (see ai#1043).
/// `phase.tool_results` separately evaluates canonical local Responses tool
/// results inside an IRR step.
/// For `phase.tool_results`, a provider verdict that modifies text fails closed
/// with `502 guardrail_error`; sanitized text is not forwarded because it cannot
/// yet be safely mapped back to the canonical tool-result items. Only a
/// `passed` verdict permits model re-entry.
///
/// In non-streaming responses, each readable Responses reasoning summary or
/// content part and each non-empty Anthropic thinking block gets an assistant
/// output check. Anthropic thinking blocks require a non-empty signature.
/// Encrypted state, signatures and signed empty thinking are preserved.
/// A response containing only opaque state fails closed.
/// A Responses output with a reasoning text or summary part and a
/// `function_call` returns `evaluation_failed` before any `NeMo` check.
///
/// Readable reasoning parts and answer checks share
/// `provider.max_message_checks`, which defaults to 32. A response above the
/// limit fails closed before any checks are sent. Opaque state uses no checks.
///
/// If a required check times out or errors while screening a response with
/// reasoning, Praxis replaces the whole body with an `evaluation_failed`
/// error, even with `failure_mode: open`. A completed block takes precedence.
/// Praxis uses fixed diagnostics for provider errors and verdict reasons on
/// responses containing reasoning, including opaque state.
///
/// Reasoning checks require a `NeMo` service that honors output-only rail
/// selection for mixed-role payloads (verified with released `NeMo` 0.24.0).
/// The call prepends an empty user entry and labels the original assistant text
/// with the protocol and content kind in `guardrails.context.praxis_guardrails`.
/// The kinds are `reasoning_summary`, `reasoning_text`, and `anthropic_thinking`.
/// Patterns split across reasoning blocks may escape detection. The empty entry
/// appears only in the guardrail call.
///
/// Request checks retain the conversation prefix through each user turn.
/// Response checks send each extracted assistant output separately, retaining
/// its original index when combining verdicts and applying redaction.
/// A `modified` verdict whose content exactly equals the checked string is
/// treated as passed because no rewrite is needed. Blocked verdicts and
/// actual text changes keep their normal enforcement.
///
/// Redaction supports native Chat Completions, Responses, and Anthropic
/// Messages text. For Responses and Anthropic, a user or assistant message
/// must have an unambiguous answer or input text field for masking. Multiple
/// answer blocks cannot share one replacement. A single answer text block can
/// be masked after reasoning. Changing reasoning itself or an answer before
/// retained reasoning rejects the entire response. Native
/// output annotations, log probabilities, citations, and Anthropic refusal
/// explanations associated with rewritten content are cleared. When a Responses
/// output is rewritten, annotations and log probabilities on unmodified blocks,
/// including empty-text siblings, must be absent, null, or empty arrays;
/// otherwise the entire response is replaced with an `evaluation_failed` error.
/// All-passed and unchanged-modified responses retain their metadata. Metadata
/// is not screened by `NeMo`. Unknown fields on a rewritten message fail closed.
/// Structured text output cannot be safely rewritten. Responses refusals can
/// still be rewritten when every replacement targets a refusal block. Responses
/// function-call responses cannot be safely rewritten. A request rewrite failure returns HTTP 502. A response
/// rewrite failure replaces the body with an `evaluation_failed` document at
/// the original response status. Response framing uses the new body length.
///
/// When `phase.response` is enabled, Chat Completions requests with
/// `"stream": true` are rejected with HTTP 422 until incremental SSE
/// response evaluation is supported (see #1108).
///
/// The response phase screens only 2xx responses to requests that carried a
/// body. Responses to bodyless requests (for example `GET /v1/models`) and
/// non-2xx responses are forwarded unevaluated, with their original status
/// and body, so upstream errors and management endpoints sharing the
/// listener still reach the client.
/// For response screening, the upstream request asks for identity encoding.
/// An encoded model response is rejected with HTTP 502 before its body is read.
///
/// For `NeMo`, `provider.guardrails.config_ids` selects deployed guardrail
/// configurations. When `provider.guardrails` is omitted, the request omits
/// `config_ids` so the service can use its default configuration. Omit
/// `provider.model` to leave the selected configuration's models unchanged;
/// a non-empty value replaces or adds its main model.
///
/// In production, set `provider.endpoint` to `https://`. Set
/// `provider.tls.ca_file` to the PEM bundle that signed the `NeMo` server
/// certificate. That bundle is this peer's trust store, and hostname
/// verification stays enabled. Without it, the call uses the trust store
/// loaded for the Praxis process.
///
/// `provider.token_file` is optional. When set, Praxis reads that Kubernetes
/// service account token at startup and sends it on the call to this `NeMo`
/// address. The token is not on the request the outbound chain sees. Praxis
/// adds `Authorization` after that chain runs, so a filter there cannot
/// remove or replace it. An `http` endpoint is refused unless its host is
/// loopback. A file that is missing, empty, or not a valid header value
/// refuses to start. If the file later becomes unreadable, the `NeMo` call is
/// refused and handled as a provider error.
///
/// # YAML configuration
///
/// ```yaml
/// filters:
///   # Required: publishes the trusted protocol and operation identity.
///   - filter: ai_operation
///
///   - filter: ai_guardrails
///     outbound_chain: nemo-outbound # optional
///     provider:
///       type: nemo
///       endpoint: "https://nemo.default.svc:8443/v1/checks"
///       guardrails:
///         config_ids: ["your-config"]
///       tls:
///         ca_file: /var/run/secrets/nemo/ca.crt
///       timeout_ms: 5000
///     phase:
///       request: true
///       response: true
///       tool_results: false
/// ```
pub struct AiGuardrailsFilter {
    /// Guard provider instance.
    provider: nemo::NemoProvider,
    /// Which phases to evaluate.
    phase: PhaseConfig,
    /// Prebuilt outbound filter chain for provider callouts.
    outbound: Arc<FilterPipeline>,
    /// Per-callout deadline derived from the provider configuration.
    callout_timeout: std::time::Duration,
    /// Chosen verdict for tests that must not call `NeMo`.
    #[cfg(test)]
    scripted_verdict: Option<GuardResult>,
}

impl AiGuardrailsFilter {
    /// Build a filter from parsed config, a bound outbound chain, and a
    /// shared sub-request client.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if config parsing or provider validation fails.
    pub(crate) fn build(
        config: AiGuardrailsConfig,
        outbound: Arc<FilterPipeline>,
        client: SubRequestClient,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        #[cfg(not(feature = "openai-responses"))]
        if config.phase.tool_results {
            return Err("ai_guardrails: phase.tool_results requires the openai-responses feature".into());
        }

        let (provider, callout_timeout) = match config.provider.provider_type {
            ProviderType::Nemo => {
                let provider = nemo::NemoProvider::from_config(&config.provider.config, client)?;
                let timeout = provider.callout_timeout();
                (provider, timeout)
            },
        };

        Ok(Box::new(Self {
            provider,
            phase: config.phase,
            outbound,
            callout_timeout,
            #[cfg(test)]
            scripted_verdict: None,
        }))
    }

    /// Create a filter from parsed YAML config.
    ///
    /// Production pipelines register `ai_guardrails` through
    /// [`register_chain_binding_with_class`](praxis_filter::FilterRegistry::register_chain_binding_with_class)
    /// as a security filter, so the outbound chain is resolved at construction
    /// time. This constructor exists for tests and builds a permissive outbound
    /// test pipeline directly.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if config parsing or validation fails.
    #[cfg(test)]
    pub(crate) fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let client = crate::isolated_subrequest_client(4);
        Self::from_config_with_client(config, client)
    }

    /// Create a filter using the shared [`SubRequestClient`].
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if config parsing or validation fails.
    #[cfg(test)]
    pub(crate) fn from_config_with_client(
        config: &serde_yaml::Value,
        client: SubRequestClient,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: AiGuardrailsConfig = parse_filter_config("ai_guardrails", config)?;
        let outbound = test_outbound_chain()?;
        Self::build(cfg, outbound, client)
    }

    /// Test-only constructor so fail-closed redaction can be exercised
    /// without a live `NeMo` call. `NeMo` skips `/v1/checks` when there
    /// is no phase-target message, which would otherwise never produce
    /// [`GuardResult::Redact`].
    #[cfg(test)]
    pub(super) fn with_verdict(verdict: GuardResult, phase: PhaseConfig) -> Result<Self, FilterError> {
        let client = crate::isolated_subrequest_client(4);
        let config = serde_yaml::from_str("endpoint: \"http://127.0.0.1:9/v1/checks\"")
            .map_err(|error| -> FilterError { format!("ai_guardrails (nemo): {error}").into() })?;
        Ok(Self {
            provider: nemo::NemoProvider::from_config(&config, client)?,
            phase,
            outbound: test_outbound_chain()?,
            callout_timeout: std::time::Duration::from_secs(5),
            scripted_verdict: Some(verdict),
        })
    }

    /// Capture downstream identity, nesting, deadline, and the bound chain for a callout.
    fn callout_runtime(&self, ctx: &HttpFilterContext<'_>) -> GuardCalloutRuntime<'_> {
        let now = Instant::now();
        let deadline = callout_deadline(
            now,
            self.callout_timeout,
            ctx.extensions.get::<IterationState>().map(IterationState::deadline),
        );

        GuardCalloutRuntime {
            downstream: SubrequestRuntime::from_context(ctx),
            depth: current_callout_depth(ctx),
            deadline,
            outbound: &self.outbound,
        }
    }

    /// Apply a scripted test verdict, or call the configured `NeMo` provider.
    async fn evaluate(
        &self,
        messages: Vec<serde_json::Value>,
        phase: GuardPhase,
        runtime: &GuardCalloutRuntime<'_>,
        native: Option<&GuardrailTextLocations>,
    ) -> Result<GuardResult, FilterError> {
        #[cfg(test)]
        if let Some(verdict) = &self.scripted_verdict {
            return Ok(verdict.clone());
        }
        self.provider.evaluate(messages, phase, runtime, native).await
    }

    /// Evaluate the local result suffix and leave terminal response ownership
    /// with `openai_agentic_loop`.
    #[cfg(feature = "openai-responses")]
    async fn evaluate_local_tool_results(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        messages: Vec<serde_json::Value>,
    ) -> Result<FilterAction, FilterError> {
        let runtime = self.callout_runtime(ctx);
        match self.evaluate(messages, GuardPhase::Request, &runtime, None).await {
            Ok(result) => record_local_tool_verdict(ctx, result),
            Err(error) => {
                tracing::error!(%error, phase = "tool_results", "ai_guardrails: evaluation failed");
                record_local_tool_evaluation_failure(ctx, &error.to_string())
            },
        }
    }
}

#[cfg(test)]
/// Build a permissive, minimal outbound pipeline for direct unit tests.
fn test_outbound_chain() -> Result<Arc<FilterPipeline>, FilterError> {
    use praxis_core::config::FilterEntry;
    use praxis_filter::FilterRegistry;

    let registry = FilterRegistry::with_builtins();
    let mut entries: Vec<FilterEntry> = serde_yaml::from_str("- filter: request_id\n")
        .map_err(|error| -> FilterError { format!("ai_guardrails: {error}").into() })?;
    let mut pipeline = FilterPipeline::build(&mut entries, &registry)?;
    pipeline.set_allow_private_upstreams(true);
    Ok(Arc::new(pipeline))
}

#[expect(clippy::too_many_lines, reason = "implements the complete filter lifecycle")]
#[async_trait]
impl HttpFilter for AiGuardrailsFilter {
    fn name(&self) -> &'static str {
        "ai_guardrails"
    }

    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        if let Some(pipeline) = Arc::get_mut(&mut self.outbound) {
            visitor(pipeline);
        } else {
            debug_assert!(false, "outbound pipeline must be uniquely owned during configuration");
        }
    }

    fn referenced_files(&self) -> Vec<std::path::PathBuf> {
        self.outbound.referenced_files()
    }

    fn apply_insecure_options(&self, options: &InsecureOptions) {
        self.outbound.apply_insecure_options(options);
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if self.phase.response {
            ctx.request_headers_to_set.push((
                http::header::ACCEPT_ENCODING,
                http::HeaderValue::from_static("identity"),
            ));
        }
        Ok(FilterAction::Continue)
    }

    async fn on_response(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if !self.phase.response {
            return Ok(FilterAction::Continue);
        }

        if !is_screenable_model_response(ctx) {
            ctx.insert_filter_state(ResponseScreening::Skip);
            return Ok(FilterAction::Continue);
        }

        if response_is_encoded(ctx) {
            return Ok(FilterAction::Reject(
                Rejection::status(502).with_body("ai_guardrails: encoded responses cannot be screened"),
            ));
        }

        if response_is_event_stream(ctx) {
            return Ok(FilterAction::Reject(
                Rejection::status(502).with_body(STREAMING_RESPONSE_GUARDRAIL_ERROR),
            ));
        }

        clear_response_content_length(ctx);
        ctx.set_response_body_mode(BodyMode::StreamBuffer {
            max_bytes: Some(DEFAULT_MAX_BODY_BYTES),
        });
        Ok(FilterAction::Continue)
    }

    fn request_body_access(&self) -> BodyAccess {
        if self.phase.request {
            BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
        } else if self.phase.response || self.phase.tool_results {
            BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    fn request_body_mode(&self) -> BodyMode {
        if self.phase.request {
            BodyMode::StreamBuffer {
                max_bytes: Some(DEFAULT_MAX_BODY_BYTES),
            }
        } else if self.phase.response {
            // Response-only guardrails buffer every request up to `MAX_JSON_BODY_BYTES`
            // before forwarding to inspect `stream`. They do not deserialize request messages.
            BodyMode::StreamBuffer {
                max_bytes: Some(MAX_JSON_BODY_BYTES),
            }
        } else {
            // Tool-result evaluation reads canonical Responses state at EOS;
            // it must not impose the Chat request body's 1 MiB buffer cap on
            // the surrounding IRR step.
            BodyMode::Stream
        }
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

        if self.phase.response && body.as_ref().is_some_and(|bytes| !bytes.is_empty()) {
            ctx.insert_filter_state(ResponseScreening::Screen);
        }

        // Local tool-result checks can return early, so record the response
        // format before evaluating that path. Chat redaction does not use it.
        if self.phase.response
            && !is_chat_completions_request(ctx)
            && body.as_ref().is_some_and(request_asks_for_structured_json)
        {
            ctx.insert_filter_state(ResponseScreening::ScreenStructured);
        }

        #[cfg(feature = "openai-responses")]
        if self.phase.tool_results {
            match local_tool_guardrail_messages(&ctx.extensions, DEFAULT_MAX_BODY_BYTES) {
                Ok(messages) if !messages.is_empty() => {
                    return self.evaluate_local_tool_results(ctx, messages).await;
                },
                Err(error) => {
                    return record_local_tool_evaluation_failure(ctx, &error.to_string());
                },
                Ok(_) => {},
            }
        }
        let Some(bytes) = body.as_ref() else {
            return Ok(FilterAction::Continue);
        };

        if bytes.is_empty() {
            return Ok(FilterAction::Continue);
        }

        if !self.phase.request {
            if self.phase.response
                && let Some(action) = reject_streaming_for_response_only(bytes)
            {
                return Ok(action);
            }
            return Ok(FilterAction::Continue);
        }

        if let Some(action) = reject_streaming_for_request_phase(bytes, self.phase.response)? {
            return Ok(action);
        }

        let operation = ctx
            .extensions
            .get::<AiOperationMatch>()
            .copied()
            .ok_or_else(|| -> FilterError {
                "ai_guardrails: request extraction requires an ai_operation match".into()
            })?;
        let (messages, locations) = extract_with_locations(operation, GuardrailMessageDirection::Request, bytes)
            .map_err(|error| -> FilterError { format!("ai_guardrails: {error}").into() })?;
        let runtime = self.callout_runtime(ctx);
        let result = self
            .evaluate(
                messages,
                GuardPhase::Request,
                &runtime,
                (!is_chat_completions_request(ctx)).then_some(&locations),
            )
            .await?;
        record_verdict(ctx, body, result, GuardPhase::Request, &locations)
    }

    fn response_body_access(&self) -> BodyAccess {
        if self.phase.response {
            BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    fn response_body_mode(&self) -> BodyMode {
        BodyMode::Stream
    }

    #[expect(
        clippy::too_many_lines,
        reason = "keeps response evaluation and fail-closed mapping together"
    )]
    fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream || !self.phase.response {
            return Ok(FilterAction::Continue);
        }

        if response_screening(ctx) == Some(ResponseScreening::Skip) {
            return Ok(FilterAction::Continue);
        }

        // Only evaluate when the body was fully buffered (StreamBuffer).
        // SSE / streaming responses stay in Stream mode and are not evaluated.
        if !matches!(ctx.response_body_mode, BodyMode::StreamBuffer { .. }) {
            tracing::debug!("ai_guardrails: skipping response-phase evaluation (body not buffered)");
            return Ok(FilterAction::Continue);
        }

        let Some(bytes) = body.as_ref() else {
            return Ok(FilterAction::Continue);
        };

        if bytes.is_empty() {
            return Ok(FilterAction::Continue);
        }

        let evaluation = ctx
            .extensions
            .get::<AiOperationMatch>()
            .copied()
            .ok_or_else(|| -> FilterError {
                "ai_guardrails: response extraction requires an ai_operation match".into()
            })
            .and_then(|operation| {
                extract_with_locations(operation, GuardrailMessageDirection::Response, bytes)
                    .map_err(|error| -> FilterError { format!("ai_guardrails: {error}").into() })
            })
            .and_then(|(messages, locations)| {
                let handle = tokio::runtime::Handle::current();
                let runtime = self.callout_runtime(ctx);
                // `on_response_body` is sync (Pingora constraint); use `block_in_place`
                // to bridge into async. See #51 for the plan to make this truly async.
                tokio::task::block_in_place(|| {
                    handle.block_on(self.evaluate(
                        messages,
                        GuardPhase::Response,
                        &runtime,
                        (!is_chat_completions_request(ctx)).then_some(&locations),
                    ))
                })
                .map(|result| (result, locations))
            });

        match evaluation {
            Ok((result, locations)) => record_verdict(ctx, body, result, GuardPhase::Response, &locations),
            Err(e) => {
                tracing::error!(error = %e, "ai_guardrails: response-phase evaluation failed");
                replace_body_with_error_json(
                    body,
                    &format!("Guardrail evaluation failed: {e}"),
                    "guardrail_error",
                    "evaluation_failed",
                );
                Ok(FilterAction::Continue)
            },
        }
    }
}

/// Record one completed local tool-result verdict.
#[cfg(feature = "openai-responses")]
pub(super) fn record_local_tool_verdict(
    ctx: &mut HttpFilterContext<'_>,
    result: GuardResult,
) -> Result<FilterAction, FilterError> {
    match result {
        GuardResult::Pass => {
            set_verdict(ctx, "passed")?;
            tracing::debug!(phase = "tool_results", "ai_guardrails: verdict passed");
        },
        GuardResult::Block { reason } => {
            set_verdict(ctx, "blocked")?;
            let message = format!("Tool result blocked by guardrails: {reason}");
            tracing::warn!(phase = "tool_results", %reason, "ai_guardrails: verdict blocked");
            if !record_local_tool_guardrail_failure(&mut ctx.extensions, 403, "content_blocked", message.clone()) {
                return Ok(FilterAction::Reject(Rejection::status(403).with_body(message)));
            }
        },
        GuardResult::Redact { reason, .. } => {
            set_verdict(ctx, "redacted")?;
            let message = format!(
                "Tool result was modified by guardrails but sanitized content cannot be safely applied: {reason}"
            );
            tracing::error!(phase = "tool_results", %reason, "ai_guardrails: modified result rejected");
            if !record_local_tool_guardrail_failure(&mut ctx.extensions, 502, "guardrail_error", message.clone()) {
                return Ok(FilterAction::Reject(Rejection::status(502).with_body(message)));
            }
        },
    }
    Ok(FilterAction::Continue)
}

/// Fail closed through the Responses loop owner when tool-result evaluation
/// cannot complete.
#[cfg(feature = "openai-responses")]
fn record_local_tool_evaluation_failure(
    ctx: &mut HttpFilterContext<'_>,
    reason: &str,
) -> Result<FilterAction, FilterError> {
    let message = format!("Tool-result guardrail evaluation failed: {reason}");
    if record_local_tool_guardrail_failure(&mut ctx.extensions, 502, "guardrail_error", message.clone()) {
        return Ok(FilterAction::Continue);
    }
    Err(message.into())
}

// -----------------------------------------------------------------------------
// Private Utilities
// -----------------------------------------------------------------------------

/// Record the provider verdict in `ctx.filter_results` and map it to
/// the corresponding [`FilterAction`].
fn record_verdict(
    ctx: &mut HttpFilterContext<'_>,
    body: &mut Option<Bytes>,
    result: GuardResult,
    phase: GuardPhase,
    locations: &GuardrailTextLocations,
) -> Result<FilterAction, FilterError> {
    let verdict = result.status_label();
    let phase_label = phase.label();
    set_verdict(ctx, verdict)?;

    match result {
        GuardResult::Pass => {
            tracing::debug!(verdict, phase = phase_label, "ai_guardrails: verdict");
            Ok(FilterAction::Continue)
        },
        GuardResult::Block { reason } => Ok(enforce_block(body, reason, phase, verdict)),
        GuardResult::Redact { replacements, reason } => {
            tracing::warn!(verdict, phase = phase_label, %reason, "ai_guardrails: verdict");
            match apply_redactions_or_fail(ctx, body, replacements, phase, locations) {
                Ok(()) => Ok(FilterAction::Continue),
                Err(action) => Ok(action),
            }
        },
    }
}

/// Publish the guardrail verdict for routing and observability.
fn set_verdict(ctx: &mut HttpFilterContext<'_>, verdict: &'static str) -> Result<(), FilterError> {
    ctx.filter_results
        .entry("ai_guardrails")
        .or_default()
        .set("status", verdict)?;
    Ok(())
}

/// Enforce a `Block` verdict for the given phase.
fn enforce_block(body: &mut Option<Bytes>, reason: String, phase: GuardPhase, verdict: &str) -> FilterAction {
    let phase_label = phase.label();
    match phase {
        GuardPhase::Request => {
            tracing::warn!(verdict, phase = phase_label, %reason, "ai_guardrails: verdict");
            FilterAction::Reject(Rejection::status(403).with_body(reason))
        },
        GuardPhase::Response => {
            tracing::warn!(verdict, phase = phase_label, %reason, "ai_guardrails: verdict - replacing body");
            replace_body_with_error_json(
                body,
                &format!("Response blocked by guardrails: {reason}"),
                "guardrail_violation",
                "content_blocked",
            );
            FilterAction::Continue
        },
    }
}
