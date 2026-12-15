// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Admin-controlled client-model intent, before model-aware policy and pool routing.

use std::{borrow::Cow, sync::Arc};

use async_trait::async_trait;
use bytes::Bytes;
use http::HeaderName;
use praxis_ai_apis::{RecordAiMetadata as _, json_body::SerializedJson, model_field, promotion::is_promotable_value};
use praxis_filter::{
    BodyAccess, BodyMode, BodyRequirement, FilterAction, FilterError, HttpFilter, HttpFilterContext, Rejection,
    TrustedHeaderMutation, parse_filter_config,
};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::{
    semantic_classification::{ClassificationOutcome, ClassifiedEvidence},
    semantic_degradation::{DegradeReason, SemanticDecision, SemanticDegradationPolicy, SemanticPolicyConfig},
};

/// Metadata containing the effective public model, before backend name translation.
pub const EFFECTIVE_MODEL: &str = "model_selection.effective_model";

/// Auto-route body ownership split between semantic input and client intent.
struct ModelRequest {
    /// Body object with its top-level model removed.
    request: Map<String, Value>,
    /// Validated original model, if the client supplied one.
    original: Option<String>,
}

/// Administrator-selected model intent; never inferred from request contents.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum SelectionMode {
    /// Preserve explicit client intent without invoking semantic selection.
    #[default]
    RespectClient,
    /// Obtain an effective model from the platform selector.
    AutoRoute,
}

/// Configuration for the model intent boundary.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelSelectionConfig {
    /// `respect_client` (default) or `auto_route`. Set on the inference filter chain.
    #[serde(default)]
    mode: SelectionMode,
    /// Trusted routing header. Defaults to `X-Gateway-Model-Name`.
    #[serde(default = "default_header")]
    header: String,
    /// Canonical evidence and degradation policy. Required in auto-route mode.
    semantic_policy: Option<SemanticPolicyConfig>,
}

/// Default BBR model stamp shared with the pool router.
fn default_header() -> String {
    "X-Gateway-Model-Name".to_owned()
}

/// Integration boundary for normal and fallback Policy Map resolution.
///
/// Implementations map validated evidence or resolve one explicitly configured
/// fallback reference. Returning `None` from `select_fallback` means that the
/// Policy Map did not permit that reference. Implementations must not log request
/// content. The supplied JSON object has no `model` member, so client intent cannot
/// bias selection.
/// This auto-route boundary uses `serde_json::Value`: its input must fit that
/// representation's numeric range. Respect-client does not impose this constraint.
/// Selection runs during request-body pre-read, before ordinary `on_request`
/// hooks. Use the context for correlation and identity established before pre-read,
/// for example during request-head processing. An earlier `basic_auth` filter's
/// `on_request` identity is not yet available. The producer publishes
/// [`ClassificationOutcome`] in request extensions before this filter runs.
/// Implementations may publish Policy Map metadata for downstream authorization
/// and observability.
/// This filter owns the final body model and routing stamp.
#[async_trait]
pub trait SemanticModelSelector: Send + Sync {
    /// Apply normal Policy Map mapping to valid, sufficient-margin evidence.
    async fn select_model(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        request: &Map<String, Value>,
        evidence: &ClassifiedEvidence,
    ) -> Result<String, Rejection>;

    /// Resolve an explicitly configured fallback through the Policy Map.
    async fn select_fallback(
        &self,
        _ctx: &mut HttpFilterContext<'_>,
        _request: &Map<String, Value>,
        _reference: &str,
        _reason: DegradeReason,
    ) -> Result<Option<String>, Rejection> {
        Ok(None)
    }
}

/// Enforces client-model intent before model-aware policy and pool routing.
///
/// Use on an incoming JSON inference chain, before API validation requiring a
/// model, aliases/defaults, authorization/quota, guardrails, and routing. Body
/// hooks must run in the main chain, not a conditional branch subchain. Pipeline
/// body limits bound inspection; response bodies (including SSE) are untouched.
/// A later `openai_responses_model_rewrite` can change the provider body model
/// while selection's header keeps the public effective identity. In respect mode,
/// rewriting `codex-mini` through a `codex-*` alias to `llama-3.3-70b` leaves the
/// selection header as `codex-mini`. Routes using that header must match allowed
/// public aliases, not rewritten backend names. When adapting alias-routing chains,
/// change only Chat Completions routes to selection's header and public alias values.
/// Keep `/v1/responses` routes on the rewriter's promotion header (for example,
/// `x-praxis-ai-effective-model`), since selection bypasses Responses. Selection's
/// header name must differ from the rewriter's promotion header. Keep unknown chat
/// aliases unmatched, including by catch-all routes.
/// For `token_rate_limit` rules that match or key on the model header, use this
/// filter's configured header and fixed reservations for every rule in that limiter
/// (`reserved_tokens` or `estimation.strategy: fixed`). A body-dependent rule makes
/// that limiter run during pre-read, before the selected header is applied.
/// `key: model` reads `X-Model`, so configure selection's `header: X-Model` for that
/// key; when keeping the default `X-Gateway-Model-Name`, explicitly use that header
/// in the limiter's header matcher/key instead. Never use an untrusted client header
/// as a separate model quota identity.
/// On responses to chat requests that published an effective model, the configured
/// model header is replaced with that identity. Other responses retain the upstream header.
/// Only `POST /v1/chat/completions` is supported initially. All other operations
/// bypass selection. The example rejects non-POST requests to the chat path with
/// 405 and `Allow: POST` before selection or routing. Add equivalent method admission
/// when composing a chain that routes by this header, since bypassed requests retain
/// untrusted client values. Configure `conditions: [{when: {methods: [POST], path:
/// /v1/chat/completions}}]` as in the example: the pinned Core revision excludes
/// nonmatching method/path conditions before pre-reading. Without those
/// conditions the endpoint guard still skips selection, but this filter retains
/// its buffering requirement. Other applicable filters may require buffering.
/// Matching chat requests wait for the complete JSON so late duplicate model
/// members and malformed tails are rejected before forwarding. Additional
/// protocols need their own agreed semantic contract.
///
/// Bypassed requests retain client-supplied routing-header values, including
/// `X-Gateway-Model-Name` with the default configuration. On bypassed requests,
/// either remove or overwrite the configured header in a separate step, or ensure
/// the router's routes do not match it; otherwise clients can choose routes by
/// supplying the header.
/// Model-keyed quota has the same trust boundary: with `header: X-Model` and
/// `key: model`, bypassed requests can choose and rotate their quota bucket.
/// Scope the limiter to requests processed by selection using the same filter-level
/// `conditions`. Requests outside those conditions consume no quota from that
/// limiter. If bypassed operations still need quota, use a separate limiter for
/// them, or keep the shared limiter and remove or overwrite the model header
/// before the limiter runs.
/// Per-rule `match:` supports header values, not method/path conditions. Excluding
/// a header from routing alone does not protect quota identity.
///
/// Respect mode preserves body bytes.
/// The subsequent fail-closed model router owns catalog validation (unknown = 404).
/// Auto mode allows an omitted model, removes any supplied model from selector
/// input, and writes its selected model into both body and routing header.
/// A configured Policy Map selector and `semantic_policy` are required for auto
/// mode; their absence is a pipeline-build error.
/// Its typed JSON input requires numbers representable by `serde_json::Value`.
/// Respect mode borrows the model and leaves unrelated numeric values uninterpreted.
///
/// Model identities must be strings of 1-256 ASCII bytes without control characters
/// or surrounding whitespace. ASCII is required by downstream trusted-header readers.
/// The validation contract is:
///
/// - Repeated top-level `model` members return 400 before selection in either mode.
///
/// - Missing `model` returns 400 in respect mode and invokes the selector in auto mode.
///
/// - A supplied null, non-string, empty, non-ASCII, padded, control-containing, or over-256-byte model returns 400
///   before selection in either mode.
///
/// - A valid unknown model reaches the fail-closed router's 404 in respect mode; auto mode ignores the client
///   preference and selects independently.
///
/// - A missing selector or evidence contract is a pipeline-build error. An invalid selected identity returns 503 before
///   publication or forwarding. Invalid client identities use the `invalid_model` error code.
///
/// - Classifier overload returns 503 without fallback. Other unusable outcomes use only the configured Policy Map
///   fallback or an OpenAI-shaped 503, without rewriting the request or selecting a pool.
///
/// Unlike `model_to_header` (permissive field promotion) and `openai_responses_model_rewrite`
/// (static aliases/defaults), this filter owns the decision to invoke semantic
/// selection. Do not run another writer of the same routing header after it.
///
/// # YAML configuration
///
/// ```yaml
/// filter: model_selection
/// conditions:
///   - when:
///       methods: [POST]
///       path: /v1/chat/completions
/// mode: respect_client # optional; auto_route requires a wired semantic selector
/// header: X-Gateway-Model-Name # optional; match the downstream model router
/// # auto_route also requires semantic_policy.margin, not_attempted, and
/// # optional per-condition fallback references.
/// ```
pub struct ModelSelectionFilter {
    /// Immutable administrative policy for this pipeline snapshot.
    mode: SelectionMode,
    /// Single owned routing identity carrier.
    header: HeaderName,
    /// Shared implementation supplied by the semantic-routing integration.
    selector: Option<Arc<dyn SemanticModelSelector>>,
    /// Canonical outcome degradation policy, present only in auto-route mode.
    semantic_policy: Option<SemanticDegradationPolicy>,
}

impl ModelSelectionFilter {
    /// Build from YAML without a semantic selector (respect mode works standalone).
    ///
    /// # Errors
    /// Returns an error for unknown fields/modes or an unsafe promotion header.
    ///
    /// ```
    /// use praxis_ai_filters::ModelSelectionFilter;
    /// let filter = ModelSelectionFilter::from_config(&serde_yaml::Value::Null)?;
    /// assert_eq!(filter.name(), "model_selection");
    /// # Ok::<(), praxis_filter::FilterError>(())
    /// ```
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        Self::build(config, None)
    }

    /// Build with the semantic-routing implementation; respect mode never calls it.
    ///
    /// The semantic-routing registration factory can capture this shared selector.
    /// This filter supplies neither classifier transport nor a label-to-model map.
    ///
    /// # Errors
    /// Returns an error for unknown fields/modes or an unsafe promotion header.
    pub fn from_config_with_selector(
        config: &serde_yaml::Value,
        selector: Arc<dyn SemanticModelSelector>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        Self::build(config, Some(selector))
    }

    /// Validate the configuration once, rather than on the request path.
    #[expect(
        clippy::too_many_lines,
        reason = "construction validates header, mode, Policy Map, and evidence contract together"
    )]
    fn build(
        config: &serde_yaml::Value,
        selector: Option<Arc<dyn SemanticModelSelector>>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: ModelSelectionConfig = parse_filter_config("model_selection", config)?;
        let header =
            praxis_ai_apis::promotion::parse_dedicated_promotion_header("model_selection", "header", &cfg.header, &[])?;
        if header == http::header::CONTENT_ENCODING || praxis_core::reserved_headers::is_reserved(header.as_str()) {
            return Err("model_selection: 'header' cannot be Content-Encoding or a reserved name".into());
        }
        let semantic_policy = cfg
            .semantic_policy
            .map(SemanticDegradationPolicy::new)
            .transpose()
            .map_err(FilterError::from)?;
        match cfg.mode {
            SelectionMode::RespectClient if semantic_policy.is_some() => {
                return Err("model_selection: semantic_policy is only valid in auto_route mode".into());
            },
            SelectionMode::AutoRoute if selector.is_none() => {
                return Err("model_selection: auto_route requires a configured semantic Policy Map selector".into());
            },
            SelectionMode::AutoRoute if semantic_policy.is_none() => {
                return Err(
                    "model_selection: auto_route requires semantic_policy with an explicit evidence contract".into(),
                );
            },
            SelectionMode::RespectClient | SelectionMode::AutoRoute => {},
        }
        Ok(Box::new(Self {
            mode: cfg.mode,
            header,
            selector,
            semantic_policy,
        }))
    }

    /// Apply degradation, then invoke only the appropriate Policy Map operation.
    #[expect(
        clippy::too_many_lines,
        reason = "selection keeps outcome ownership, decision, observation, and handoff restoration together"
    )]
    async fn select(&self, ctx: &mut HttpFilterContext<'_>, request: &Map<String, Value>) -> Result<String, Rejection> {
        let (Some(selector), Some(policy)) = (&self.selector, &self.semantic_policy) else {
            return Err(degradation_error(DegradeReason::Unavailable));
        };
        let request_budget_remains = request_budget_remains(ctx);
        // Move the typed handoff out while the Policy Map receives mutable request
        // context. Restore it afterward for observation consumers without cloning
        // the complete ranking.
        let outcome = ctx.extensions.remove::<ClassificationOutcome>();
        let decision = policy.decide(outcome.as_ref(), request_budget_remains);
        let result = match decision {
            SemanticDecision::Normal(evidence) => selector.select_model(ctx, request, evidence).await,
            SemanticDecision::Fallback {
                reference,
                reason,
                cause,
            } => {
                record_degradation(ctx, reason, cause);
                match selector.select_fallback(ctx, request, reference, reason).await {
                    Ok(Some(model)) => Ok(model),
                    Ok(None) => Err(degradation_error(reason)),
                    Err(rejection) => Err(rejection),
                }
            },
            SemanticDecision::Reject { reason, cause } => {
                record_degradation(ctx, reason, cause);
                Err(degradation_error(reason))
            },
        };
        if let Some(outcome) = outcome {
            ctx.extensions.insert(outcome);
        }
        let model = result?;
        if !valid_model(&model) {
            return Err(error(
                503,
                "semantic_unavailable",
                "No valid model selection is available. Ask your administrator to repair automatic model selection.",
            ));
        }
        Ok(model)
    }

    /// Inspect client intent without interpreting unrelated backend-owned values.
    fn respect_client(&self, ctx: &mut HttpFilterContext<'_>, raw: &[u8]) -> Result<FilterAction, FilterError> {
        let model = match client_model(raw) {
            Ok(Some(model)) => model.into_owned(),
            Ok(None) => {
                return Ok(FilterAction::Reject(error(
                    400,
                    "missing_model",
                    "Model is required in respect-client mode.",
                )));
            },
            Err(rejection) => return Ok(FilterAction::Reject(rejection)),
        };
        // Metadata owns both the original and effective identities; the body remains borrowed.
        self.publish(ctx, model.clone(), Some(model))?;
        Ok(FilterAction::Continue)
    }

    /// Publish a single trusted model stamp and public identity for downstream readers.
    fn publish(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        model: String,
        original: Option<String>,
    ) -> Result<(), FilterError> {
        self.stamp(ctx, &model)?;
        // Response headers and metrics require this identity; it cannot be best-effort.
        ctx.filter_metadata.insert(EFFECTIVE_MODEL, model)?;
        if let Some(original) = original {
            ctx.record_ai_metadata("model_selection.original_model", original);
        }
        let mode = match self.mode {
            SelectionMode::RespectClient => "respect_client",
            SelectionMode::AutoRoute => "auto_route",
        };
        ctx.record_ai_metadata("model_selection.mode", mode);
        Ok(())
    }

    /// Use core's active mutation mechanism; mixing logs and queues drops mutations.
    fn stamp(&self, ctx: &mut HttpFilterContext<'_>, model: &str) -> Result<(), FilterError> {
        ctx.extra_request_headers
            .retain(|(name, _)| !name.eq_ignore_ascii_case(self.header.as_str()));
        ctx.request_headers_to_set.retain(|(name, _)| name != self.header);
        let value = model.parse()?;
        if ctx.pre_read_mutations.is_empty() {
            if !ctx.request_headers_to_remove.contains(&self.header) {
                ctx.request_headers_to_remove.push(self.header.clone());
            }
            ctx.request_headers_to_set.push((self.header.clone(), value));
        } else {
            ctx.pre_read_mutations
                .push(TrustedHeaderMutation::Set(self.header.clone(), value));
        }
        Ok(())
    }
}

#[async_trait]
impl HttpFilter for ModelSelectionFilter {
    fn name(&self) -> &'static str {
        "model_selection"
    }

    async fn on_request(&self, _: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    async fn on_response(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        // Studio can show the effective public identity even when a provider
        // returns its own deployment name in response.model. SSE stays streaming.
        if let (Some(model), Some(response)) = (
            ctx.filter_metadata.get(EFFECTIVE_MODEL),
            ctx.response_header.as_deref_mut(),
        ) {
            response.headers.insert(self.header.clone(), model.parse()?);
            ctx.response_headers_modified = true;
        }
        Ok(FilterAction::Continue)
    }

    fn request_body_access(&self) -> BodyAccess {
        match self.mode {
            SelectionMode::RespectClient => BodyAccess::ReadOnly(BodyRequirement::Required),
            SelectionMode::AutoRoute => BodyAccess::ReadWrite(BodyRequirement::Required),
        }
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer { max_bytes: None }
    }

    fn needs_request_context(&self) -> bool {
        true
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream || !is_chat_completion(ctx.request) {
            return Ok(FilterAction::Continue);
        }
        let raw = body.as_deref().unwrap_or_default();
        if self.mode == SelectionMode::RespectClient {
            return self.respect_client(ctx, raw);
        }
        let ModelRequest { request, original } = match parse_selector_request(raw) {
            Ok(parsed) => parsed,
            Err(rejection) => return Ok(FilterAction::Reject(rejection)),
        };
        let model = match self.select(ctx, &request).await {
            Ok(model) => model,
            Err(rejection) => return Ok(FilterAction::Reject(rejection)),
        };
        let object_is_empty = request.is_empty();
        drop(request);
        if original.as_deref() != Some(model.as_str()) {
            replace_model(body, &model, object_is_empty)?;
        }
        self.publish(ctx, model, original)?;
        Ok(FilterAction::Continue)
    }
}

/// Endpoint guard for direct use outside a conditioned pipeline.
fn is_chat_completion(request: &praxis_filter::Request) -> bool {
    request.method == http::Method::POST && request.uri.path() == "/v1/chat/completions"
}

/// Validate JSON syntax and borrow only the model; unrelated values are backend-owned.
fn client_model(raw: &[u8]) -> Result<Option<Cow<'_, str>>, Rejection> {
    if std::str::from_utf8(raw).is_err() {
        return Err(error(400, "invalid_request", "Expected a JSON object."));
    }
    let scan = model_field::scan(raw);
    match &scan {
        model_field::ModelScan::Invalid => Err(error(400, "invalid_request", "Expected a JSON object.")),
        model_field::ModelScan::Duplicate => Err(error(400, "invalid_model", model_field::DUPLICATE_MODEL_MESSAGE)),
        model_field::ModelScan::Absent => Ok(None),
        model_field::ModelScan::One(_) => scan
            .as_str()
            .filter(|model| valid_model(model))
            .map(Some)
            .ok_or_else(invalid_model),
    }
}

/// Materialize only auto-route's typed selector input; the forwarded body stays raw.
fn parse_selector_request(raw: &[u8]) -> Result<ModelRequest, Rejection> {
    let mut request = model_field::parse_object(raw).map_err(|err| match err {
        model_field::ParseError::DuplicateModel => error(400, "invalid_model", model_field::DUPLICATE_MODEL_MESSAGE),
        model_field::ParseError::Json(_) | model_field::ParseError::NotObject => error(
            400,
            "invalid_request",
            "Expected a JSON object supported by automatic model selection.",
        ),
    })?;
    // Remove client intent only from the selector's view; rewrite the original bytes later.
    let original = match request.shift_remove("model") {
        Some(Value::String(model)) if valid_model(&model) => Some(model),
        None => None,
        Some(_) => return Err(invalid_model()),
    };
    Ok(ModelRequest { request, original })
}

/// Consistent client-model rejection shared by borrowed and typed inspection.
fn invalid_model() -> Rejection {
    error(
        400,
        "invalid_model",
        "Model must be a string of 1-256 ASCII bytes without control characters or surrounding whitespace.",
    )
}

/// Replace only the model value, retaining every other input byte, including number tokens.
/// The caller has already validated the complete object and rejected duplicate model members.
fn replace_model(body: &mut Option<Bytes>, model: &str, object_is_empty: bool) -> Result<(), FilterError> {
    let raw = body.as_deref().unwrap_or_default();
    let (start, len, append) = match model_field::scan(raw) {
        model_field::ModelScan::One(value) => {
            // RawValue borrows this exact input; the span includes the value's quotes/escapes.
            let start = value.get().as_ptr() as usize - raw.as_ptr() as usize;
            (start, value.get().len(), false)
        },
        model_field::ModelScan::Absent => (raw.trim_ascii_end().len() - 1, 0, true),
        model_field::ModelScan::Invalid | model_field::ModelScan::Duplicate => {
            return Err("Validated model-selection body could not be located.".into());
        },
    };
    let (prefix, remainder) = raw.split_at(start);
    let (_, suffix) = remainder.split_at(len);
    // A valid model can double in size when JSON quotes/backslashes are escaped.
    let mut output = Vec::with_capacity(raw.len() + 2 * model.len() + 11);
    output.extend_from_slice(prefix);
    if append {
        if !object_is_empty {
            output.push(b',');
        }
        output.extend_from_slice(b"\"model\":");
    }
    serde_json::to_writer(&mut output, model)?;
    output.extend_from_slice(suffix);
    SerializedJson::from_bytes(output).commit(body, "model_selection", "model");
    Ok(())
}

/// Keep published identities readable by Core's ASCII trusted-header consumers.
fn valid_model(model: &str) -> bool {
    !model.is_empty()
        && model.is_ascii()
        && is_promotable_value(model)
        && model.trim() == model
        && !model.chars().any(char::is_control)
}

/// Whether any framework-owned caller budget known at this phase remains.
/// Absence means the caller supplied no finite shared deadline.
fn request_budget_remains(ctx: &HttpFilterContext<'_>) -> bool {
    if ctx
        .extensions
        .get::<praxis_core::grpc::GrpcDeadline>()
        .is_some_and(|deadline| deadline.is_expired())
    {
        return false;
    }
    ctx.extensions
        .get::<praxis_filter::IterationState>()
        .is_none_or(|iteration| std::time::Instant::now() < iteration.deadline())
}

/// Reuse bounded AI metadata until the shared observation owner supplies a
/// richer emitter. Raw classifier errors and request content never enter it.
fn record_degradation(ctx: &mut HttpFilterContext<'_>, reason: DegradeReason, cause: Option<&'static str>) {
    ctx.record_ai_metadata("model_selection.degrade_reason", reason.as_str());
    if let Some(cause) = cause {
        ctx.record_ai_metadata("model_selection.classifier_cause", cause);
    }
}

/// Client-safe pre-stream rejection selected by the canonical condition.
fn degradation_error(reason: DegradeReason) -> Rejection {
    let (code, message) = match reason {
        DegradeReason::Unavailable => (
            "semantic_unavailable",
            "Automatic model selection is unavailable. Ask your administrator to configure a permitted fallback.",
        ),
        DegradeReason::Overload => (
            "semantic_overload",
            "Automatic model selection is temporarily overloaded. Try again later.",
        ),
        DegradeReason::Timeout => (
            "semantic_timeout",
            "Automatic model selection did not finish within the request budget.",
        ),
        DegradeReason::Abstain | DegradeReason::LowMargin => (
            "semantic_abstain",
            "Automatic model selection does not have enough evidence. Ask your administrator to configure a permitted fallback.",
        ),
        DegradeReason::InvalidEvidence => (
            "semantic_invalid_evidence",
            "Automatic model selection evidence is unusable. Ask your administrator to repair the classifier integration or configure a permitted fallback.",
        ),
    };
    error(503, code, message)
}

/// Client-safe pre-stream OpenAI error envelope; never includes request content.
fn error(status: u16, code: &str, message: &str) -> Rejection {
    let error_type = if status == 400 {
        "invalid_request_error"
    } else {
        "server_error"
    };
    Rejection::status(status)
        .with_header("content-type", "application/json")
        .with_body(Bytes::from(
            serde_json::json!({"error": {"message": message, "type": error_type, "param": null, "code": code}})
                .to_string(),
        ))
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "test assertion conveniences")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "tests"
)]
mod tests;
