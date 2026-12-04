// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Admin-controlled client-model intent, before model-aware policy and pool routing.

use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use http::HeaderName;
use praxis_ai_apis::{
    RecordAiMetadata as _, json_body::replace_json_body, model_field, promotion::is_promotable_value,
};
use praxis_filter::{
    BodyAccess, BodyMode, BodyRequirement, FilterAction, FilterError, HttpFilter, HttpFilterContext, Rejection,
    TrustedHeaderMutation, parse_filter_config,
};
use serde::Deserialize;
use serde_json::{Map, Value};

/// Metadata containing the effective public model, before backend name translation.
pub const EFFECTIVE_MODEL: &str = "model_selection.effective_model";

/// Parsed body ownership split between semantic input and client intent.
struct ModelRequest {
    /// Body object with its top-level model removed.
    request: Map<String, Value>,
    /// Validated original model, if the client supplied one.
    original: Option<String>,
    /// Original model member index, or the insertion point at the object's end.
    model_index: usize,
}

/// Administrator-selected model intent; never inferred from request contents.
#[derive(Debug, Default, Deserialize, PartialEq, Eq)]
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
}

/// Default BBR model stamp shared with the pool router.
fn default_header() -> String {
    "X-Gateway-Model-Name".to_owned()
}

/// Integration boundary for semantic classification, policy mapping, and degradation.
///
/// Implementations return a published model accepted by the pool router, including
/// any explicitly configured fallback, or a client-safe rejection from the degrade
/// policy. They own timeouts/cancellation and must not log request content. The
/// supplied JSON object has no `model` member, so client intent cannot bias selection.
/// The context supplies correlation and trusted identity; implementations may
/// publish classification/degradation metadata for downstream policy/observability.
/// This filter owns the final body model and routing stamp.
#[async_trait]
pub trait SemanticModelSelector: Send + Sync {
    /// Select the effective public model, or reject before model-aware policy runs.
    async fn select_model(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        request: &Map<String, Value>,
    ) -> Result<String, Rejection>;
}

/// Enforces client-model intent before model-aware policy and pool routing.
///
/// Use on an incoming JSON inference chain, before API validation requiring a
/// model, aliases/defaults, authorization/quota, guardrails, and routing. Body
/// hooks must run in the main chain, not a conditional branch subchain. Pipeline
/// body limits bound inspection; response bodies (including SSE) are untouched.
/// The configured model header on responses exposes the effective public model.
/// Only `POST /v1/chat/completions` is supported initially. All other operations
/// bypass selection. Configure `conditions: [{when: {methods: [POST], path:
/// /v1/chat/completions}}]` as in the example: the pinned Core revision excludes
/// nonmatching method/path conditions before pre-reading. Without those
/// conditions the endpoint guard still skips selection, but this filter retains
/// its buffering requirement. Other applicable filters may require buffering.
/// Matching chat requests wait for the complete JSON so late duplicate model
/// members and malformed tails are rejected before forwarding. Additional
/// protocols need their own agreed semantic contract.
///
/// Respect mode requires a nonempty, header-safe model and preserves body bytes.
/// The subsequent fail-closed model router owns catalog validation (unknown = 404).
/// Auto mode allows an omitted model, removes any supplied model from selector
/// input, and writes its selected model into both body and routing header.
/// A configured selector is required for auto mode; absence returns 503.
///
/// Unlike `model_to_header` (permissive field promotion) and `model_rewrite`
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
/// ```
pub struct ModelSelectionFilter {
    /// Immutable administrative policy for this pipeline snapshot.
    mode: SelectionMode,
    /// Single owned routing identity carrier.
    header: HeaderName,
    /// Shared implementation supplied by the semantic-routing integration.
    selector: Option<Arc<dyn SemanticModelSelector>>,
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
    fn build(
        config: &serde_yaml::Value,
        selector: Option<Arc<dyn SemanticModelSelector>>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: ModelSelectionConfig = parse_filter_config("model_selection", config)?;
        let header =
            praxis_ai_apis::promotion::parse_dedicated_promotion_header("model_selection", "header", &cfg.header, &[])?;
        Ok(Box::new(Self {
            mode: cfg.mode,
            header,
            selector,
        }))
    }

    /// Invoke only the auto-route integration, keeping infrastructure errors private.
    async fn select(&self, ctx: &mut HttpFilterContext<'_>, request: &Map<String, Value>) -> Result<String, Rejection> {
        let Some(selector) = &self.selector else {
            return Err(error(
                503,
                "semantic_unavailable",
                "Semantic model selection is unavailable.",
            ));
        };
        let model = selector.select_model(ctx, request).await?;
        if !valid_model(&model) {
            return Err(error(
                503,
                "semantic_unavailable",
                "No valid model selection is available.",
            ));
        }
        Ok(model)
    }

    /// Resolve intent before committing any request-body or routing mutation.
    async fn resolve(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        request: &Map<String, Value>,
        original: Option<&str>,
    ) -> Result<String, Rejection> {
        if self.mode == SelectionMode::RespectClient {
            return original
                .map(str::to_owned)
                .ok_or_else(|| error(400, "missing_model", "Model is required in respect-client mode."));
        }
        self.select(ctx, request).await
    }

    /// Publish a single trusted model stamp and public identity for downstream readers.
    fn publish(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        model: String,
        original: Option<String>,
    ) -> Result<(), FilterError> {
        self.stamp(ctx, &model)?;
        ctx.record_ai_metadata(EFFECTIVE_MODEL, model);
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
        let ModelRequest {
            mut request,
            original,
            model_index,
        } = match parse_request(body.as_deref().unwrap_or_default()) {
            Ok(parsed) => parsed,
            Err(rejection) => return Ok(FilterAction::Reject(rejection)),
        };
        let model = match self.resolve(ctx, &request, original.as_deref()).await {
            Ok(model) => model,
            Err(rejection) => return Ok(FilterAction::Reject(rejection)),
        };
        if self.mode == SelectionMode::AutoRoute {
            // Only model was removed; the selector borrows the map, so this index remains valid.
            request.shift_insert(model_index, "model".to_owned(), Value::String(model.clone()));
            replace_json_body(body, &Value::Object(request), "model_selection", "model")?;
        }
        self.publish(ctx, model, original)?;
        Ok(FilterAction::Continue)
    }
}

/// Endpoint guard for direct use outside a conditioned pipeline.
fn is_chat_completion(request: &praxis_filter::Request) -> bool {
    request.method == http::Method::POST && request.uri.path() == "/v1/chat/completions"
}

/// Parse once and separate client intent from semantic input, without copying messages.
fn parse_request(raw: &[u8]) -> Result<ModelRequest, Rejection> {
    let mut request = model_field::parse_object(raw).map_err(|err| match err {
        model_field::ParseError::DuplicateModel => error(400, "invalid_model", model_field::DUPLICATE_MODEL_MESSAGE),
        model_field::ParseError::Json(_) | model_field::ParseError::NotObject => {
            error(400, "invalid_request", "Expected a JSON object.")
        },
    })?;
    let model_index = request.keys().position(|key| key == "model").unwrap_or(request.len());
    // Shifting retains the other members; auto-route restores model at its saved index.
    let original = match request.shift_remove("model") {
        Some(Value::String(model)) if valid_model(&model) => Some(model),
        None => None,
        Some(_) => {
            return Err(error(
                400,
                "invalid_model",
                "Model must be a nonempty, header-safe string of at most 256 bytes.",
            ));
        },
    };
    Ok(ModelRequest {
        request,
        original,
        model_index,
    })
}

/// Reject unsafe header bytes and unbounded identity values before promotion.
fn valid_model(model: &str) -> bool {
    !model.trim().is_empty() && is_promotable_value(model)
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
