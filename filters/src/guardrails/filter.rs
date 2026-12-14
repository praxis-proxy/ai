// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! [`AiGuardrailsFilter`] implementation and `HttpFilter` trait impl.

#[cfg(test)]
use std::collections::HashMap;
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use bytes::Bytes;
#[cfg(feature = "openai-responses")]
use praxis_ai_apis::openai::{local_tool_guardrail_messages, record_local_tool_guardrail_failure};
use praxis_ai_apis::{
    guardrail_messages::{
        GuardrailMessageDirection, GuardrailMessageExtractError, GuardrailTextLocations, extract_with_locations,
        is_supported_guardrail_operation,
    },
    json_body::MAX_JSON_BODY_BYTES,
    operation_classifier::AiOperationMatch,
};
use praxis_core::{config::InsecureOptions, subrequest::SubRequestClient};
#[cfg(test)]
use praxis_filter::parse_filter_config;
use praxis_filter::{
    BodyAccess, BodyMode, ChainBindingContext, FilterAction, FilterError, FilterPipeline, HttpFilter,
    HttpFilterContext, IterationState, Rejection, SubrequestRuntime,
};

#[cfg(test)]
use super::check_catalog::CatalogCheck;
#[cfg(test)]
use super::config::PhaseConfig;
#[cfg(test)]
use super::providers::nemo;
use super::{
    body_redaction::apply_redactions_or_fail,
    check_catalog::{
        CheckCatalog, CheckToRun, ConfiguredProvider, RequestCheckPlan, SelectedChecks, apply_block_decision,
        mark_no_checks_selected, record_final_phase_status, record_guardrail_status, replace_response_with_error,
        save_request_check_plan, unsupported_operation_rejection,
    },
    config::{AiGuardrailsConfig, DEFAULT_MAX_BODY_BYTES, SelectionMode},
    http_checks::{
        ResponseScreening, STREAMING_RESPONSE_GUARDRAIL_ERROR, callout_deadline, clear_response_content_length,
        current_callout_depth, is_chat_completions_request, is_screenable_model_response,
        reject_streaming_for_request_phase, reject_streaming_for_response_only, replace_body_with_error_json,
        response_is_encoded, response_is_event_stream, response_screening,
    },
    providers::{CheckOptions, GuardCalloutRuntime, GuardPhase, GuardResult},
};

/// Extracted messages paired with where their text came from in the original JSON.
type ExtractedMessages = (Vec<serde_json::Value>, GuardrailTextLocations);

/// Result of running one guardrail check against local tool results.
#[cfg(feature = "openai-responses")]
enum ToolCheckResult {
    /// Check passed; keep running any remaining tool-result checks.
    Passed,
    /// Check blocked, modified, or errored; stop running further checks and
    /// return this action (which may be [`FilterAction::Continue`] when
    /// `openai_agentic_loop` handles the error response).
    Stopped(FilterAction),
}

/// Result of checking whether the request's detected API operation can be screened.
enum OperationCheck {
    /// Allowed to proceed with the detected operation (if any).
    Allowed(Option<AiOperationMatch>),
    /// Reject immediately (for example, `422` when an operation is not supported).
    Rejected(Rejection),
}

/// Result of running one sequential request or response guardrail check.
enum SingleCheckResult {
    /// Check passed; keep the extracted messages for the next check.
    Passed,
    /// Check rewrote the body with redacted text; re-extract before the next check.
    BodyRewritten,
    /// Check blocked or failed; stop running further checks and return this action.
    Stopped(FilterAction),
}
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
    /// Configured providers and checks (static for single-provider configs,
    /// dynamic for multi-check catalogs).
    catalog: CheckCatalog,
    /// Fixed verdict used by unit tests that must not call `NeMo`.
    #[cfg(test)]
    scripted_verdict: Option<GuardResult>,
}

impl AiGuardrailsFilter {
    /// Build a filter from parsed config, resolving every provider's outbound
    /// chain through `binding_ctx` and sharing `client`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if config, provider, or chain binding validation fails.
    pub(crate) fn build_with_binding(
        config: AiGuardrailsConfig,
        binding_ctx: &ChainBindingContext<'_>,
        client: &SubRequestClient,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let catalog = CheckCatalog::build(
            config,
            |chain_ref| binding_ctx.bind_chain(chain_ref).map(Arc::new),
            client,
        )?;
        Ok(Box::new(Self {
            catalog,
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
        Self::from_config_with_client(config, &client)
    }

    /// Create a filter using the shared [`SubRequestClient`].
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if config parsing or validation fails.
    #[cfg(test)]
    pub(crate) fn from_config_with_client(
        config: &serde_yaml::Value,
        client: &SubRequestClient,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: AiGuardrailsConfig = parse_filter_config("ai_guardrails", config)?;
        let catalog = CheckCatalog::build(cfg, |_| test_outbound_chain(), client)?;
        Ok(Box::new(Self {
            catalog,
            scripted_verdict: None,
        }))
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
        let any_request_phase = phase.request;
        let any_response_phase = phase.response;
        let any_tool_results_phase = phase.tool_results;
        let mut check_index = HashMap::new();
        check_index.insert("default".to_owned(), 0);
        Ok(Self {
            catalog: CheckCatalog {
                selection_mode: SelectionMode::Static,
                providers: vec![ConfiguredProvider {
                    provider: nemo::NemoProvider::from_config(&config, client)?,
                    outbound: test_outbound_chain()?,
                    default_timeout: Duration::from_secs(5),
                }],
                checks: vec![CatalogCheck::Enabled {
                    provider_index: 0,
                    config_ids: None,
                    phase,
                    timeout: None,
                }],
                check_index,
                any_request_phase,
                any_response_phase,
                any_tool_results_phase,
            },
            scripted_verdict: Some(verdict),
        })
    }

    /// Collect the downstream metadata, callout depth, deadline, and outbound chain
    /// needed to make one guardrail provider call.
    fn callout_runtime<'a>(
        ctx: &HttpFilterContext<'_>,
        provider: &'a ConfiguredProvider,
        timeout_override: Option<Duration>,
    ) -> GuardCalloutRuntime<'a> {
        let now = Instant::now();
        let timeout = timeout_override.unwrap_or(provider.default_timeout);
        let deadline = callout_deadline(
            now,
            timeout,
            ctx.extensions.get::<IterationState>().map(IterationState::deadline),
        );

        GuardCalloutRuntime {
            downstream: SubrequestRuntime::from_context(ctx),
            depth: current_callout_depth(ctx),
            deadline,
            outbound: &provider.outbound,
        }
    }

    /// Return the fixed test verdict if set, or call the configured `NeMo` provider.
    async fn evaluate_provider(
        &self,
        provider: &ConfiguredProvider,
        messages: &[serde_json::Value],
        runtime: &GuardCalloutRuntime<'_>,
        options: CheckOptions<'_>,
    ) -> Result<GuardResult, FilterError> {
        #[cfg(test)]
        if let Some(verdict) = &self.scripted_verdict {
            return Ok(verdict.clone());
        }
        provider
            .provider
            .evaluate_with_options(messages, runtime, options)
            .await
    }

    /// Screen newly appended local tool results when present, returning `Some(action)`
    /// to finish request handling early.
    #[cfg(feature = "openai-responses")]
    async fn run_tool_result_phase(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        check_indices: &[usize],
    ) -> Result<Option<FilterAction>, FilterError> {
        match local_tool_guardrail_messages(&ctx.extensions, DEFAULT_MAX_BODY_BYTES) {
            Ok(messages) if !messages.is_empty() => {
                Ok(Some(self.run_tool_result_checks(ctx, check_indices, &messages).await?))
            },
            Err(error) => Ok(Some(fail_tool_result_evaluation(ctx, &error.to_string())?)),
            Ok(_) => Ok(None),
        }
    }

    /// Run all selected local tool-result checks in YAML declaration order,
    /// stopping immediately on the first block, modification, or error—even when
    /// `openai_agentic_loop` absorbs the rejection into its own response.
    #[cfg(feature = "openai-responses")]
    async fn run_tool_result_checks(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        check_indices: &[usize],
        messages: &[serde_json::Value],
    ) -> Result<FilterAction, FilterError> {
        for &idx in check_indices {
            let Some(check) = self.catalog.check_for_phase(idx, |p| p.tool_results)? else {
                continue;
            };
            let options = CheckOptions {
                phase: GuardPhase::Request,
                native: None,
                config_ids: check.config_ids,
                timeout: check.timeout,
            };
            if let ToolCheckResult::Stopped(action) = self
                .run_one_tool_result_check(ctx, check.provider, messages, options)
                .await?
            {
                return Ok(action);
            }
        }
        Ok(FilterAction::Continue)
    }

    /// Run a single tool-result check and let `openai_agentic_loop` own the final
    /// error response when active.
    #[cfg(feature = "openai-responses")]
    async fn run_one_tool_result_check(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        provider: &ConfiguredProvider,
        messages: &[serde_json::Value],
        options: CheckOptions<'_>,
    ) -> Result<ToolCheckResult, FilterError> {
        let runtime = Self::callout_runtime(ctx, provider, options.timeout);
        match self.evaluate_provider(provider, messages, &runtime, options).await {
            Ok(result) => handle_tool_result_verdict(ctx, result),
            Err(error) => {
                tracing::error!(%error, phase = "tool_results", "ai_guardrails: evaluation failed");
                Ok(ToolCheckResult::Stopped(fail_tool_result_evaluation(
                    ctx,
                    &error.to_string(),
                )?))
            },
        }
    }

    /// Check that the detected `ai_operation` is supported by guardrails, returning
    /// HTTP 422 in dynamic catalog mode if it is not.
    fn check_request_operation(&self, ctx: &mut HttpFilterContext<'_>) -> Result<OperationCheck, FilterError> {
        match self.catalog.selection_mode {
            SelectionMode::Dynamic => match ctx.extensions.get::<AiOperationMatch>().copied() {
                Some(op) if is_supported_guardrail_operation(op) => Ok(OperationCheck::Allowed(Some(op))),
                _ => {
                    tracing::warn!("ai_guardrails: selected guardrails cannot screen unsupported API operation");
                    record_guardrail_status(ctx, "unsupported_operation")?;
                    Ok(OperationCheck::Rejected(unsupported_operation_rejection()))
                },
            },
            SelectionMode::Static => Ok(OperationCheck::Allowed(
                ctx.extensions.get::<AiOperationMatch>().copied(),
            )),
        }
    }

    /// Select applicable guardrail checks and run request-side screening.
    async fn screen_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        let check_indices = match self.catalog.select_checks_for_request(ctx)? {
            SelectedChecks::Selected(indices) => indices,
            SelectedChecks::Rejected(rejection) => return Ok(FilterAction::Reject(rejection)),
        };
        if check_indices.is_empty() {
            mark_no_checks_selected(ctx, self.catalog.selection_mode);
            return Ok(FilterAction::Continue);
        }

        let phases = self.catalog.enabled_phases_for(&check_indices);
        let non_empty_body = body.as_ref().filter(|bytes| !bytes.is_empty());
        save_request_check_plan(ctx, &check_indices, phases.response, non_empty_body);

        #[cfg(feature = "openai-responses")]
        if phases.tool_results
            && let Some(action) = self.run_tool_result_phase(ctx, &check_indices).await?
        {
            return Ok(action);
        }

        let Some(bytes) = non_empty_body else {
            return Ok(FilterAction::Continue);
        };
        let operation = match self.validate_request_before_screening(ctx, bytes, phases.request, phases.response)? {
            Ok(operation) => operation,
            Err(action) => return Ok(action),
        };
        self.run_request_checks(ctx, body, &check_indices, operation).await
    }

    /// Verify the API operation and reject streaming requests when response checks
    /// are enabled, before running request checks.
    fn validate_request_before_screening(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        bytes: &Bytes,
        has_request_check: bool,
        has_response_check: bool,
    ) -> Result<Result<AiOperationMatch, FilterAction>, FilterError> {
        let operation = match self.check_request_operation(ctx)? {
            OperationCheck::Allowed(op) => op,
            OperationCheck::Rejected(rejection) => return Ok(Err(FilterAction::Reject(rejection))),
        };
        if !has_request_check {
            if has_response_check && let Some(action) = reject_streaming_for_response_only(bytes) {
                return Ok(Err(action));
            }
            return Ok(Err(FilterAction::Continue));
        }
        if let Some(action) = reject_streaming_for_request_phase(bytes, has_response_check)? {
            return Ok(Err(action));
        }
        operation
            .ok_or_else(|| "ai_guardrails: request extraction requires an ai_operation match".into())
            .map(Ok)
    }

    /// Run selected request checks in YAML declaration order, stopping on the first
    /// block or error and feeding redacted text into subsequent checks.
    async fn run_request_checks(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        check_indices: &[usize],
        operation: AiOperationMatch,
    ) -> Result<FilterAction, FilterError> {
        let mut cached_extract: Option<ExtractedMessages> = None;
        let mut any_redacted = false;

        for &idx in check_indices {
            let Some(check) = self.catalog.check_for_phase(idx, |p| p.request)? else {
                continue;
            };
            let extracted = match get_or_extract_request_messages(
                &mut cached_extract,
                operation,
                body,
                self.catalog.selection_mode,
            )? {
                Ok(extracted) => extracted,
                Err(rejection) => {
                    record_guardrail_status(ctx, "unsupported_operation")?;
                    return Ok(FilterAction::Reject(rejection));
                },
            };
            match self.run_one_request_check(ctx, body, check, extracted).await? {
                SingleCheckResult::Passed => {},
                SingleCheckResult::BodyRewritten => {
                    any_redacted = true;
                    cached_extract = None;
                },
                SingleCheckResult::Stopped(action) => return Ok(action),
            }
        }

        record_final_phase_status(ctx, GuardPhase::Request, any_redacted)
    }

    /// Run a single request check and apply its pass/block/redact verdict.
    async fn run_one_request_check(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        check: CheckToRun<'_>,
        extracted: &ExtractedMessages,
    ) -> Result<SingleCheckResult, FilterError> {
        let runtime = Self::callout_runtime(ctx, check.provider, check.timeout);
        let options = CheckOptions {
            phase: GuardPhase::Request,
            native: (!is_chat_completions_request(ctx)).then_some(&extracted.1),
            config_ids: check.config_ids,
            timeout: check.timeout,
        };
        let result = Box::pin(self.evaluate_provider(check.provider, &extracted.0, &runtime, options)).await?;
        handle_check_verdict(ctx, body, result, GuardPhase::Request, &extracted.1)
    }

    /// Return the check positions that should screen the buffered response,
    /// or `None` if response screening should be skipped.
    fn response_checks_for_request(&self, ctx: &HttpFilterContext<'_>) -> Option<Vec<usize>> {
        if let Some(plan) = ctx.get_filter_state::<RequestCheckPlan>().cloned() {
            if !plan.screens_response || plan.response_mode == ResponseScreening::Skip {
                return None;
            }
            return Some(plan.check_indices);
        }
        if self.catalog.selection_mode == SelectionMode::Static && self.catalog.any_response_phase {
            if response_screening(ctx) == Some(ResponseScreening::Skip) {
                return None;
            }
            return Some(vec![0]);
        }
        None
    }

    /// Screen the fully buffered model response before forwarding it to the client.
    fn screen_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        let Some(check_indices) = self.response_checks_for_request(ctx) else {
            return Ok(FilterAction::Continue);
        };
        if !matches!(ctx.response_body_mode, BodyMode::StreamBuffer { .. }) {
            tracing::debug!("ai_guardrails: skipping response-phase evaluation (body not buffered)");
            return Ok(FilterAction::Continue);
        }
        if body.as_ref().is_none_or(Bytes::is_empty) {
            return Ok(FilterAction::Continue);
        }
        let Some(operation) = ctx.extensions.get::<AiOperationMatch>().copied() else {
            tracing::error!("ai_guardrails: response extraction requires an ai_operation match");
            replace_body_with_error_json(
                body,
                "Guardrail evaluation failed: missing operation identity",
                "guardrail_error",
                "evaluation_failed",
            );
            return Ok(FilterAction::Continue);
        };
        self.run_response_checks(ctx, body, &check_indices, operation)
    }

    /// Run selected response checks in YAML declaration order, stopping on the
    /// first block or error and feeding redacted text into subsequent checks.
    fn run_response_checks(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        check_indices: &[usize],
        operation: AiOperationMatch,
    ) -> Result<FilterAction, FilterError> {
        let mut cached_extract: Option<ExtractedMessages> = None;
        let mut any_redacted = false;

        for &idx in check_indices {
            let check = match self.catalog.check_for_phase(idx, |p| p.response) {
                Ok(Some(check)) => check,
                Ok(None) => continue,
                Err(_) => {
                    return Ok(replace_response_with_error(
                        body,
                        "Guardrail evaluation failed: invalid provider configuration",
                    ));
                },
            };
            let extracted = match get_or_extract_response_messages(&mut cached_extract, operation, body) {
                Ok(extracted) => extracted,
                Err(message) => return Ok(replace_response_with_error(body, &message)),
            };
            match self.run_one_response_check(ctx, body, check, extracted)? {
                SingleCheckResult::Passed => {},
                SingleCheckResult::BodyRewritten => {
                    any_redacted = true;
                    cached_extract = None;
                },
                SingleCheckResult::Stopped(action) => return Ok(action),
            }
        }

        record_final_phase_status(ctx, GuardPhase::Response, any_redacted)
    }

    /// Run a single response check and apply its pass/block/redact verdict.
    fn run_one_response_check(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        check: CheckToRun<'_>,
        extracted: &ExtractedMessages,
    ) -> Result<SingleCheckResult, FilterError> {
        let runtime = Self::callout_runtime(ctx, check.provider, check.timeout);
        let options = CheckOptions {
            phase: GuardPhase::Response,
            native: (!is_chat_completions_request(ctx)).then_some(&extracted.1),
            config_ids: check.config_ids,
            timeout: check.timeout,
        };
        let handle = tokio::runtime::Handle::current();
        let result = tokio::task::block_in_place(|| {
            handle.block_on(self.evaluate_provider(check.provider, &extracted.0, &runtime, options))
        });
        match result {
            Ok(verdict) => handle_check_verdict(ctx, body, verdict, GuardPhase::Response, &extracted.1),
            Err(error) => {
                tracing::error!(%error, "ai_guardrails: response-phase evaluation failed");
                Ok(SingleCheckResult::Stopped(replace_response_with_error(
                    body,
                    &format!("Guardrail evaluation failed: {error}"),
                )))
            },
        }
    }

    /// Return true if response screening is enabled for this request.
    fn response_phase_active(&self, ctx: &HttpFilterContext<'_>) -> bool {
        match self.catalog.selection_mode {
            SelectionMode::Static => self.catalog.any_response_phase,
            SelectionMode::Dynamic => ctx
                .get_filter_state::<RequestCheckPlan>()
                .is_some_and(|plan| plan.screens_response),
        }
    }
}

#[cfg(test)]
/// Build a permissive, minimal outbound pipeline for direct unit tests.
pub(super) fn test_outbound_chain() -> Result<Arc<FilterPipeline>, FilterError> {
    use praxis_core::config::FilterEntry;
    use praxis_filter::FilterRegistry;

    let registry = FilterRegistry::with_builtins();
    let mut entries: Vec<FilterEntry> = serde_yaml::from_str("- filter: request_id\n")
        .map_err(|error| -> FilterError { format!("ai_guardrails: {error}").into() })?;
    let mut pipeline = FilterPipeline::build(&mut entries, &registry)?;
    pipeline.set_allow_private_upstreams(true);
    Ok(Arc::new(pipeline))
}

#[async_trait]
impl HttpFilter for AiGuardrailsFilter {
    fn name(&self) -> &'static str {
        "ai_guardrails"
    }

    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        self.catalog.visit_nested_pipelines(visitor);
    }

    fn referenced_files(&self) -> Vec<PathBuf> {
        self.catalog.referenced_files()
    }

    fn apply_insecure_options(&self, options: &InsecureOptions) {
        self.catalog.apply_insecure_options(options);
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if self.response_phase_active(ctx) {
            ctx.request_headers_to_set.push((
                http::header::ACCEPT_ENCODING,
                http::HeaderValue::from_static("identity"),
            ));
        }
        Ok(FilterAction::Continue)
    }

    async fn on_response(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if !self.response_phase_active(ctx) {
            return Ok(FilterAction::Continue);
        }

        if !is_screenable_model_response(ctx) {
            if let Some(plan) = ctx.get_filter_state_mut::<RequestCheckPlan>() {
                plan.response_mode = ResponseScreening::Skip;
            } else {
                ctx.insert_filter_state(ResponseScreening::Skip);
            }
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
        if self.catalog.any_request_phase {
            BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
        } else if self.catalog.any_response_phase
            || self.catalog.any_tool_results_phase
            || self.catalog.selection_mode == SelectionMode::Dynamic
        {
            // Dynamic catalog mode always runs on_request_body so GuardrailSelection
            // is validated even when all checks are response-only or unavailable.
            BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    fn request_body_mode(&self) -> BodyMode {
        if self.catalog.any_request_phase {
            BodyMode::StreamBuffer {
                max_bytes: Some(DEFAULT_MAX_BODY_BYTES),
            }
        } else if self.catalog.any_response_phase {
            // Response-only guardrails buffer every request up to `MAX_JSON_BODY_BYTES`
            // before forwarding so they can check the JSON "stream" field.
            BodyMode::StreamBuffer {
                max_bytes: Some(MAX_JSON_BODY_BYTES),
            }
        } else if self.catalog.any_tool_results_phase {
            // Tool-result screening reads canonical Responses state at end of stream;
            // it must not impose the 1 MiB Chat body limit on the surrounding loop step.
            BodyMode::Stream
        } else if self.catalog.selection_mode == SelectionMode::Dynamic {
            BodyMode::StreamBuffer {
                max_bytes: Some(DEFAULT_MAX_BODY_BYTES),
            }
        } else {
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
        self.screen_request_body(ctx, body).await
    }

    fn response_body_access(&self) -> BodyAccess {
        if self.catalog.any_response_phase {
            BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    fn response_body_mode(&self) -> BodyMode {
        BodyMode::Stream
    }

    fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }
        self.screen_response_body(ctx, body)
    }
}

/// Apply one local tool-result verdict and tell the caller whether to keep
/// running remaining tool-result checks.
#[cfg(feature = "openai-responses")]
fn handle_tool_result_verdict(
    ctx: &mut HttpFilterContext<'_>,
    result: GuardResult,
) -> Result<ToolCheckResult, FilterError> {
    match result {
        GuardResult::Pass => {
            record_guardrail_status(ctx, "passed")?;
            tracing::debug!(phase = "tool_results", "ai_guardrails: verdict passed");
            Ok(ToolCheckResult::Passed)
        },
        GuardResult::Block { reason } => {
            tracing::warn!(phase = "tool_results", %reason, "ai_guardrails: verdict blocked");
            let message = format!("Tool result blocked by guardrails: {reason}");
            stop_on_tool_result_failure(ctx, "blocked", 403, "content_blocked", message)
        },
        GuardResult::Redact { reason, .. } => {
            tracing::error!(phase = "tool_results", %reason, "ai_guardrails: modified result rejected");
            let message = format!(
                "Tool result was modified by guardrails but sanitized content cannot be safely applied: {reason}"
            );
            stop_on_tool_result_failure(ctx, "redacted", 502, "guardrail_error", message)
        },
    }
}

/// Record a failed local tool-result verdict and hand error handling to
/// `openai_agentic_loop` when active.
#[cfg(feature = "openai-responses")]
fn stop_on_tool_result_failure(
    ctx: &mut HttpFilterContext<'_>,
    status: &'static str,
    http_status: u16,
    code: &'static str,
    message: String,
) -> Result<ToolCheckResult, FilterError> {
    record_guardrail_status(ctx, status)?;
    let action = if record_local_tool_guardrail_failure(&mut ctx.extensions, http_status, code, message.clone()) {
        FilterAction::Continue
    } else {
        FilterAction::Reject(Rejection::status(http_status).with_body(message))
    };
    Ok(ToolCheckResult::Stopped(action))
}

/// Record one completed local tool-result verdict (used by unit tests).
#[cfg(all(test, feature = "openai-responses"))]
pub(super) fn record_local_tool_verdict(
    ctx: &mut HttpFilterContext<'_>,
    result: GuardResult,
) -> Result<FilterAction, FilterError> {
    match handle_tool_result_verdict(ctx, result)? {
        ToolCheckResult::Passed => Ok(FilterAction::Continue),
        ToolCheckResult::Stopped(action) => Ok(action),
    }
}

/// Fail closed when tool-result screening cannot finish, delegating to
/// `openai_agentic_loop` if active.
#[cfg(feature = "openai-responses")]
fn fail_tool_result_evaluation(ctx: &mut HttpFilterContext<'_>, reason: &str) -> Result<FilterAction, FilterError> {
    let message = format!("Tool-result guardrail evaluation failed: {reason}");
    if record_local_tool_guardrail_failure(&mut ctx.extensions, 502, "guardrail_error", message.clone()) {
        return Ok(FilterAction::Continue);
    }
    Err(message.into())
}

// -----------------------------------------------------------------------------
// Private Utilities
// -----------------------------------------------------------------------------

/// Handle one provider verdict (`Pass`, `Block`, or `Redact`) for a request or response check.
fn handle_check_verdict(
    ctx: &mut HttpFilterContext<'_>,
    body: &mut Option<Bytes>,
    result: GuardResult,
    phase: GuardPhase,
    locations: &GuardrailTextLocations,
) -> Result<SingleCheckResult, FilterError> {
    match result {
        GuardResult::Pass => Ok(SingleCheckResult::Passed),
        GuardResult::Block { reason } => {
            record_guardrail_status(ctx, "blocked")?;
            Ok(SingleCheckResult::Stopped(apply_block_decision(
                body, reason, phase, "blocked",
            )))
        },
        GuardResult::Redact { replacements, reason } => {
            tracing::warn!(verdict = "redacted", phase = phase.label(), %reason, "ai_guardrails: verdict");
            if let Err(action) = apply_redactions_or_fail(ctx, body, replacements, phase, locations) {
                record_guardrail_status(ctx, "redacted")?;
                return Ok(SingleCheckResult::Stopped(action));
            }
            Ok(SingleCheckResult::BodyRewritten)
        },
    }
}

/// Return cached request messages or extract them from `body`.
fn get_or_extract_request_messages<'a>(
    cached: &'a mut Option<ExtractedMessages>,
    operation: AiOperationMatch,
    body: &Option<Bytes>,
    selection_mode: SelectionMode,
) -> Result<Result<&'a ExtractedMessages, Rejection>, FilterError> {
    if cached.is_none() {
        let current_bytes = body
            .as_ref()
            .ok_or_else(|| -> FilterError { "ai_guardrails: missing request body".into() })?;
        match extract_with_locations(operation, GuardrailMessageDirection::Request, current_bytes) {
            Ok(extracted) => *cached = Some(extracted),
            Err(GuardrailMessageExtractError::UnsupportedOperation { .. })
                if selection_mode == SelectionMode::Dynamic =>
            {
                return Ok(Err(unsupported_operation_rejection()));
            },
            Err(error) => return Err(format!("ai_guardrails: {error}").into()),
        }
    }
    cached
        .as_ref()
        .ok_or_else(|| "ai_guardrails: missing extracted request messages".into())
        .map(Ok)
}

/// Return cached response messages or extract them from `body`.
fn get_or_extract_response_messages<'a>(
    cached: &'a mut Option<ExtractedMessages>,
    operation: AiOperationMatch,
    body: &Option<Bytes>,
) -> Result<&'a ExtractedMessages, String> {
    if cached.is_none() {
        let Some(current_bytes) = body.as_ref() else {
            return Err("Guardrail evaluation failed: missing response body".to_owned());
        };
        let extracted =
            extract_with_locations(operation, GuardrailMessageDirection::Response, current_bytes).map_err(|error| {
                tracing::error!(%error, "ai_guardrails: response-phase extraction failed");
                format!("Guardrail evaluation failed: ai_guardrails: {error}")
            })?;
        *cached = Some(extracted);
    }
    cached
        .as_ref()
        .ok_or_else(|| "Guardrail evaluation failed: missing extracted response messages".to_owned())
}
