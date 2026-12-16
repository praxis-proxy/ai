// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Azure OpenAI to Chat Completions-compatible transformation filter.
//!
//! Azure OpenAI speaks the Chat Completions wire format with minor
//! differences: deployment-based paths, `api-version` query parameter,
//! `api-key` authentication header, and extra content-filter fields in
//! responses. This filter normalizes those differences so that standard
//! Chat Completions clients work transparently.
//!
//! Streaming (SSE) responses are parsed per-chunk through the shared
//! [`SseFrameParser`]; each completed frame's `data:` payload is parsed
//! once, stripped of Azure-specific fields when present (or kept when
//! `preserve_content_filter_metadata` is set), and re-emitted as standard
//! SSE.

mod config;
pub(crate) mod request;
pub(crate) mod response;

use async_trait::async_trait;
use bytes::Bytes;
use praxis_filter::{
    BodyAccess, BodyMode, FilterAction, FilterError, HttpFilter, HttpFilterContext, parse_filter_config,
};
use tracing::debug;

use self::config::{ChatCompletionsToAzureaiChatCompletionsConfig, build_config};
use crate::{
    azure::wire,
    openai::sse::{SseFrame, SseFrameParser},
};

/// OpenAI Chat Completions SSE sentinel that marks logical stream completion.
const DONE_SENTINEL: &[u8] = b"[DONE]";

/// How this filter translates one response body, chosen from the response
/// headers and kept in `filter_state` until the body ends.
enum ResponseTranslation {
    /// A JSON success body, stripped of Azure content-filter fields.
    Success,
    /// An Azure error body, normalized under the upstream status.
    Error(http::StatusCode),
    /// An SSE stream, re-framed and stripped frame by frame.
    Sse(SseFrameParser),
}

impl ResponseTranslation {
    /// Select the translation while response headers are available.
    fn for_response(ctx: &HttpFilterContext<'_>, max_body_bytes: usize) -> Self {
        let status = ctx.response_header.as_ref().map(|r| r.status);
        let is_sse = ctx
            .response_header
            .as_ref()
            .and_then(|r| r.headers.get(http::header::CONTENT_TYPE))
            .and_then(|v| v.to_str().ok())
            .is_some_and(crate::is_event_stream_content_type);

        match status {
            Some(status) if status.is_client_error() || status.is_server_error() => Self::Error(status),
            _ if is_sse => Self::Sse(SseFrameParser::new(max_body_bytes)),
            _ => Self::Success,
        }
    }
}

/// Transforms requests targeting Azure OpenAI deployments into standard
/// Chat Completions-compatible form and normalizes responses back.
///
/// The filter sets the Azure `api-version` query parameter and rebuilds
/// upstream errors using the shared OpenAI error envelope. It corrects
/// content headers so clients can decode the JSON error body.
///
/// By default it strips Azure content-filter metadata from responses:
/// `prompt_filter_results`, and per-choice `content_filter_results`,
/// `content_filter_offsets`, and `content_filter_raw`. It drops Azure
/// async-filter annotation SSE chunks with no Chat payload or metadata,
/// and keeps usage and metadata from annotation chunks in chunks with
/// empty choices.
///
/// Set `preserve_content_filter_metadata: true` to keep that metadata in
/// both JSON and SSE responses. Annotation chunks are then
/// forwarded, not dropped, and a choice carrying annotations without a
/// `delta` gains an empty `delta` object so OpenAI SDKs can parse it.
/// Clients read the Azure fields as extra, non-standard fields.
///
/// # YAML
///
/// ```yaml
/// filter: openai_chat_completions_to_azureai_chat_completions
/// ```
///
/// # Full YAML
///
/// ```yaml
/// filter: openai_chat_completions_to_azureai_chat_completions
/// api_version: "2024-10-21"
/// max_body_bytes: 1048576
/// preserve_content_filter_metadata: false
/// ```
pub struct ChatCompletionsToAzureaiChatCompletionsFilter {
    /// Parsed and validated configuration.
    config: ChatCompletionsToAzureaiChatCompletionsConfig,
}

impl ChatCompletionsToAzureaiChatCompletionsFilter {
    /// Create a filter from parsed YAML config.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is invalid.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: ChatCompletionsToAzureaiChatCompletionsConfig =
            parse_filter_config("openai_chat_completions_to_azureai_chat_completions", config)?;
        let validated = build_config(cfg)?;
        Ok(Box::new(ChatCompletionsToAzureaiChatCompletionsFilter {
            config: validated,
        }))
    }
}

#[async_trait]
impl HttpFilter for ChatCompletionsToAzureaiChatCompletionsFilter {
    fn name(&self) -> &'static str {
        "openai_chat_completions_to_azureai_chat_completions"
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

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        inject_api_version_query(ctx, &self.config.api_version);

        ctx.request_headers_to_remove.push(http::header::ACCEPT_ENCODING);

        Ok(FilterAction::Continue)
    }

    async fn on_request_body(
        &self,
        _ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }

        let Some(bytes) = body.as_ref() else {
            return Ok(FilterAction::Continue);
        };

        if bytes.is_empty() {
            return Ok(FilterAction::Continue);
        }

        if let Some(transformed) = request::strip_ignored_fields(bytes) {
            debug!(
                original_len = bytes.len(),
                transformed_len = transformed.len(),
                "stripped model field from Azure OpenAI request"
            );
            *body = Some(Bytes::from(transformed));
        }

        Ok(FilterAction::Continue)
    }

    async fn on_response(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        let translation = ResponseTranslation::for_response(ctx, self.config.max_body_bytes);
        if self.config.preserve_content_filter_metadata && matches!(translation, ResponseTranslation::Success) {
            // The JSON body is forwarded unchanged, so it is neither buffered nor resized.
            return Ok(FilterAction::Continue);
        }

        if matches!(translation, ResponseTranslation::Error(_)) {
            normalize_error_content_headers(ctx);
        }
        if !matches!(translation, ResponseTranslation::Sse(_)) {
            ctx.set_response_body_mode(BodyMode::StreamBuffer {
                max_bytes: Some(self.config.max_body_bytes),
            });
        }
        ctx.insert_filter_state(translation);
        remove_stale_content_length(ctx);

        Ok(FilterAction::Continue)
    }

    async fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        let Some(translation) = ctx.get_filter_state_mut::<ResponseTranslation>() else {
            return Ok(FilterAction::Continue);
        };
        let translated = match translation {
            ResponseTranslation::Sse(parser) => strip_sse_chunk(
                parser,
                body,
                end_of_stream,
                self.config.preserve_content_filter_metadata,
            ),
            ResponseTranslation::Error(status) if end_of_stream => {
                transform_error_body(*status, body);
                Ok(())
            },
            ResponseTranslation::Success if end_of_stream => {
                transform_success_body(body);
                Ok(())
            },
            ResponseTranslation::Error(_) | ResponseTranslation::Success => Ok(()),
        };
        // A failed stream is not resumed; its later chunks pass through.
        if end_of_stream || translated.is_err() {
            ctx.remove_filter_state::<ResponseTranslation>();
        }
        translated?;
        Ok(FilterAction::Continue)
    }
}

// -----------------------------------------------------------------------------
// Request Helpers
// -----------------------------------------------------------------------------

/// Set or replace `api-version` on the request URI query string.
///
/// Reads from `ctx.rewritten_path` when present so this filter
/// composes correctly after `path_rewrite`. If the URI already
/// contains an `api-version` parameter, it is replaced rather than
/// duplicated.
fn inject_api_version_query(ctx: &mut HttpFilterContext<'_>, api_version: &str) {
    let base = ctx.rewritten_path.as_deref().unwrap_or_else(|| {
        ctx.request
            .uri
            .path_and_query()
            .map_or_else(|| ctx.request.uri.path(), |pq| pq.as_str())
    });

    // Strip any existing api-version to avoid duplicates.
    let (path, existing_query) = match base.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (base, None),
    };

    let filtered_query: String = existing_query
        .unwrap_or("")
        .split('&')
        .filter(|param| !param.is_empty() && param.split_once('=').map_or(*param, |(k, _)| k) != "api-version")
        .collect::<Vec<_>>()
        .join("&");

    let new_pq = if filtered_query.is_empty() {
        format!("{path}?api-version={api_version}")
    } else {
        format!("{path}?{filtered_query}&api-version={api_version}")
    };

    ctx.rewritten_path = Some(new_pq);
}

// -----------------------------------------------------------------------------
// Response Helpers
// -----------------------------------------------------------------------------

/// Remove stale `Content-Length` so the proxy recomputes it after body
/// transformation.
fn remove_stale_content_length(ctx: &mut HttpFilterContext<'_>) {
    if let Some(resp) = &mut ctx.response_header {
        resp.headers.remove(http::header::CONTENT_LENGTH);
        ctx.response_headers_modified = true;
    }
}

/// Correct the response content headers before the error body is rebuilt.
///
/// The rebuilt envelope is plain JSON regardless of what Azure sent, so any
/// non-JSON content type — Azure's erroneous `text/event-stream` or an
/// HTML error page — is replaced with `application/json`, and a stale
/// `Content-Encoding` (for example a gzipped gateway 502) is removed so
/// clients decode the rebuilt envelope instead of a compressed body.
fn normalize_error_content_headers(ctx: &mut HttpFilterContext<'_>) {
    if let Some(response) = &mut ctx.response_header {
        let stale_encoding = response.headers.remove(http::header::CONTENT_ENCODING).is_some();
        let is_json = response
            .headers
            .get(http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| {
                value
                    .split(';')
                    .next()
                    .is_some_and(|media| media.trim().eq_ignore_ascii_case("application/json"))
            });
        if !is_json {
            response.headers.insert(
                http::header::CONTENT_TYPE,
                http::HeaderValue::from_static("application/json"),
            );
        }
        if stale_encoding || !is_json {
            ctx.response_headers_modified = true;
        }
    }
}

/// Rebuild an Azure error response body under the shared OpenAI envelope.
///
/// Always replaces the body: Azure-native codes, `innererror`, and any
/// missing members are normalized away by construction. Empty bodies keep
/// their status-derived fallback inside the rebuilt envelope.
fn transform_error_body(status: http::StatusCode, body: &mut Option<Bytes>) {
    let bytes = body.as_deref().unwrap_or(&[]);
    let normalized = wire::normalize_error_response(bytes, status);
    debug!(
        original_len = bytes.len(),
        normalized_len = normalized.len(),
        "rebuilt Azure error response under the shared OpenAI envelope"
    );
    *body = Some(Bytes::from(normalized));
}

/// Strip Azure content-filter fields from a buffered JSON response body.
fn transform_success_body(body: &mut Option<Bytes>) {
    if let Some(bytes) = body.as_ref().filter(|b| !b.is_empty())
        && let Some(stripped) = response::strip_azure_fields(bytes)
    {
        debug!(
            original_len = bytes.len(),
            stripped_len = stripped.len(),
            "stripped Azure content-filter fields from response"
        );
        *body = Some(Bytes::from(stripped));
    }
}

// -----------------------------------------------------------------------------
// SSE Helpers
// -----------------------------------------------------------------------------

/// Process an SSE chunk: parse frames via [`SseFrameParser`], strip or
/// preserve Azure-specific fields in each frame's data, and re-emit as SSE.
fn strip_sse_chunk(
    parser: &mut SseFrameParser,
    body: &mut Option<Bytes>,
    end_of_stream: bool,
    preserve_metadata: bool,
) -> Result<(), FilterError> {
    let frames = match body.as_ref() {
        Some(bytes) => match parser.parse_chunk(bytes) {
            Ok(frames) => frames,
            Err(e) => {
                debug!(error = %e, "SSE parse error in azureai_translation");
                return Err(FilterError::from(format!("azureai_translation: SSE parse error: {e}")));
            },
        },
        None => Vec::new(),
    };

    if end_of_stream && parser.has_incomplete_frame() {
        debug!("incomplete SSE frame at end of stream in azureai_translation");
        return Err(FilterError::from(
            "azureai_translation: incomplete SSE frame at end of stream",
        ));
    }

    if body.is_some() || end_of_stream {
        *body = Some(Bytes::from(rebuild_sse_frames(&frames, preserve_metadata)));
    }

    Ok(())
}

/// Serialize parsed [`SseFrame`]s back to SSE wire format, stripping or
/// preserving Azure-specific fields in each data payload.
fn rebuild_sse_frames(frames: &[SseFrame], preserve_metadata: bool) -> Vec<u8> {
    let mut output = Vec::new();
    for frame in frames {
        append_sse_frame(&mut output, frame, preserve_metadata);
    }
    output
}

/// Append one SSE frame.
///
/// When stripping, filter-only payloads drop the whole frame, including its
/// event type. When preserving, every frame is forwarded.
fn append_sse_frame(output: &mut Vec<u8>, frame: &SseFrame, preserve_metadata: bool) {
    if frame.data.starts_with(DONE_SENTINEL) {
        output.extend_from_slice(b"data: [DONE]\n\n");
        return;
    }

    let payload = if preserve_metadata {
        response::preserve_sse_payload(&frame.data)
    } else {
        response::normalize_sse_payload(&frame.data)
    };
    if matches!(payload, response::SsePayloadAction::Drop) {
        debug!("dropping Azure async-filter annotation SSE chunk");
        return;
    }

    if let Some(event) = &frame.event_type {
        output.extend_from_slice(b"event: ");
        output.extend_from_slice(event.as_bytes());
        output.extend_from_slice(b"\n");
    }

    match payload {
        response::SsePayloadAction::Drop => {},
        response::SsePayloadAction::ForwardOriginal(data) => {
            append_sse_data(output, data);
        },
        response::SsePayloadAction::ForwardRewritten(data) => {
            append_sse_data(output, &data);
        },
    }
}

/// Append a `data:` field for each logical payload line, terminated by a blank line.
///
/// SSE joins multiple `data:` fields with LF when dispatching an event. A
/// parsed payload may therefore contain embedded newlines and must be emitted
/// as multiple `data:` fields again; putting one prefix in front of the whole
/// payload would make every subsequent line an invalid SSE field.
fn append_sse_data(output: &mut Vec<u8>, data: &[u8]) {
    for line in data.split(|byte| *byte == b'\n') {
        output.extend_from_slice(b"data: ");
        output.extend_from_slice(line);
        output.push(b'\n');
    }
    output.push(b'\n');
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use bytes::Bytes;
    use http::{Method, StatusCode};

    use super::*;
    use crate::test_utils::{make_filter_context, make_request, make_response};

    #[test]
    fn default_config_parses() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();

        assert_eq!(filter.name(), "openai_chat_completions_to_azureai_chat_completions");
    }

    #[test]
    fn explicit_config_parses() {
        let yaml: serde_yaml::Value =
            serde_yaml::from_str("api_version: \"2025-01-01\"\nmax_body_bytes: 2097152").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();

        assert_eq!(filter.name(), "openai_chat_completions_to_azureai_chat_completions");
    }

    #[test]
    fn unknown_config_field_rejected() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("unknown_field: true").unwrap();
        let result = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml);

        assert!(result.is_err());
    }

    #[test]
    fn empty_api_version_rejected() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("api_version: \"\"").unwrap();
        let result = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml);

        assert!(result.is_err());
    }

    #[test]
    fn zero_max_body_bytes_rejected() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("max_body_bytes: 0").unwrap();
        let result = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml);

        assert!(result.is_err());
    }

    #[tokio::test]
    async fn on_request_removes_accept_encoding() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/openai/deployments/gpt4o/chat/completions");
        let mut ctx = make_filter_context(&request);

        drop(filter.on_request(&mut ctx).await.unwrap());

        assert!(ctx.request_headers_to_remove.contains(&http::header::ACCEPT_ENCODING));
    }

    #[tokio::test]
    async fn on_request_injects_api_version() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/openai/deployments/gpt4o/chat/completions");
        let mut ctx = make_filter_context(&request);

        drop(filter.on_request(&mut ctx).await.unwrap());

        let rewritten = ctx.rewritten_path.as_ref().unwrap();
        assert!(
            rewritten.contains("api-version=2024-10-21"),
            "default api-version should be injected, got: {rewritten}"
        );
    }

    #[tokio::test]
    async fn on_request_injects_api_version_with_existing_query() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("api_version: \"2025-03-01\"").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/openai/deployments/gpt4o/chat/completions?foo=bar");
        let mut ctx = make_filter_context(&request);

        drop(filter.on_request(&mut ctx).await.unwrap());

        let rewritten = ctx.rewritten_path.as_ref().unwrap();
        assert!(
            rewritten.contains("foo=bar&api-version=2025-03-01"),
            "api-version should append to existing query, got: {rewritten}"
        );
    }

    #[tokio::test]
    async fn on_request_reads_rewritten_path_from_prior_filter() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&request);

        // Simulate path_rewrite running before this filter.
        ctx.rewritten_path = Some("/openai/deployments/gpt-4o/chat/completions".to_owned());

        drop(filter.on_request(&mut ctx).await.unwrap());

        let rewritten = ctx.rewritten_path.as_ref().unwrap();
        assert_eq!(
            rewritten, "/openai/deployments/gpt-4o/chat/completions?api-version=2024-10-21",
            "should append api-version to the already-rewritten deployment path"
        );
    }

    #[tokio::test]
    async fn on_request_preserves_query_on_rewritten_path() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.rewritten_path = Some("/openai/deployments/gpt-4o/chat/completions?foo=bar".to_owned());

        drop(filter.on_request(&mut ctx).await.unwrap());

        assert_eq!(
            ctx.rewritten_path.as_deref(),
            Some("/openai/deployments/gpt-4o/chat/completions?foo=bar&api-version=2024-10-21"),
        );
    }

    #[tokio::test]
    async fn on_request_replaces_existing_api_version() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("api_version: \"2025-03-01\"").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(
            Method::POST,
            "/openai/deployments/gpt4o/chat/completions?api-version=2023-01-01&foo=bar",
        );
        let mut ctx = make_filter_context(&request);

        drop(filter.on_request(&mut ctx).await.unwrap());

        let rewritten = ctx.rewritten_path.as_ref().unwrap();
        assert!(
            rewritten.contains("api-version=2025-03-01"),
            "configured api-version should replace existing, got: {rewritten}"
        );
        assert!(
            !rewritten.contains("2023-01-01"),
            "old api-version should be removed, got: {rewritten}"
        );
        assert!(
            rewritten.contains("foo=bar"),
            "other query params should be preserved, got: {rewritten}"
        );
    }

    #[tokio::test]
    async fn on_request_body_strips_model() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/openai/deployments/gpt4o/chat/completions");
        let mut ctx = make_filter_context(&request);
        let mut body = Some(Bytes::from(
            br#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
        ));

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        let parsed: serde_json::Value = serde_json::from_slice(body.unwrap().as_ref()).unwrap();
        assert!(parsed.get("model").is_none(), "model field should be stripped");
        assert_eq!(parsed["messages"][0]["role"], "user");
    }

    #[tokio::test]
    async fn on_request_body_preserves_body_without_model() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/openai/deployments/gpt4o/chat/completions");
        let mut ctx = make_filter_context(&request);
        let original = Bytes::from(br#"{"messages":[{"role":"user","content":"hi"}]}"#.to_vec());
        let mut body = Some(original.clone());

        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(body, Some(original), "body without model should pass through");
    }

    #[test]
    fn response_transform_success_for_json() {
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        let mut response = make_response();
        ctx.response_header = Some(&mut response);

        assert!(matches!(
            ResponseTranslation::for_response(&ctx, 64),
            ResponseTranslation::Success
        ));
    }

    #[test]
    fn response_transform_error_for_4xx() {
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        let mut response = make_response();
        response.status = StatusCode::BAD_REQUEST;
        ctx.response_header = Some(&mut response);

        assert!(matches!(
            ResponseTranslation::for_response(&ctx, 64),
            ResponseTranslation::Error(StatusCode::BAD_REQUEST)
        ));
    }

    #[test]
    fn response_transform_sse_for_event_stream() {
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        let mut response = make_response();
        response.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        ctx.response_header = Some(&mut response);

        assert!(matches!(
            ResponseTranslation::for_response(&ctx, 64),
            ResponseTranslation::Sse(_)
        ));
    }

    #[test]
    fn response_transform_error_for_4xx_event_stream() {
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        let mut response = make_response();
        response.status = StatusCode::BAD_REQUEST;
        response.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        ctx.response_header = Some(&mut response);

        assert!(matches!(
            ResponseTranslation::for_response(&ctx, 64),
            ResponseTranslation::Error(StatusCode::BAD_REQUEST)
        ));
    }

    async fn run_error_response_headers(
        content_type: Option<&'static str>,
        content_encoding: Option<&'static str>,
    ) -> (http::HeaderMap, bool) {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.current_filter_id = Some(0);
        let mut response = make_response();
        response.status = StatusCode::BAD_GATEWAY;
        if let Some(media) = content_type {
            response
                .headers
                .insert(http::header::CONTENT_TYPE, http::HeaderValue::from_static(media));
        }
        if let Some(encoding) = content_encoding {
            response
                .headers
                .insert(http::header::CONTENT_ENCODING, http::HeaderValue::from_static(encoding));
        }
        ctx.response_header = Some(&mut response);
        drop(filter.on_response(&mut ctx).await.unwrap());
        let headers = ctx.response_header.as_ref().unwrap().headers.clone();
        (headers, ctx.response_headers_modified)
    }

    #[tokio::test]
    async fn on_response_error_replaces_content_type_and_removes_content_encoding() {
        let (headers, modified) = run_error_response_headers(Some("text/html"), Some("gzip")).await;
        assert_eq!(
            headers.get(http::header::CONTENT_TYPE).unwrap(),
            "application/json",
            "an HTML error page must be relabeled application/json"
        );
        assert!(
            !headers.contains_key(http::header::CONTENT_ENCODING),
            "a stale gzip label must not survive the plain-JSON rebuild"
        );
        assert!(modified);
    }

    #[tokio::test]
    async fn on_response_error_keeps_json_content_type_and_removes_content_encoding() {
        let (headers, modified) = run_error_response_headers(Some("application/json"), Some("gzip")).await;
        assert_eq!(headers.get(http::header::CONTENT_TYPE).unwrap(), "application/json");
        assert!(
            !headers.contains_key(http::header::CONTENT_ENCODING),
            "a stale gzip label must not survive the plain-JSON rebuild"
        );
        assert!(modified);
    }

    #[tokio::test]
    async fn on_response_body_strips_azure_fields() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.current_filter_id = Some(0);
        ctx.insert_filter_state(ResponseTranslation::Success);

        let azure_response = serde_json::json!({
            "id": "chatcmpl-abc",
            "choices": [{
                "message": {"role": "assistant", "content": "Paris"},
                "finish_reason": "stop",
                "content_filter_results": {"hate": {"filtered": false}}
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            "prompt_filter_results": [{"prompt_index": 0}]
        });
        let mut body = Some(Bytes::from(azure_response.to_string()));

        let action = filter.on_response_body(&mut ctx, &mut body, true).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        let parsed: serde_json::Value = serde_json::from_slice(body.unwrap().as_ref()).unwrap();
        assert!(parsed.get("prompt_filter_results").is_none());
        assert!(parsed["choices"][0].get("content_filter_results").is_none());
        assert_eq!(parsed["choices"][0]["message"]["content"], "Paris");
    }

    #[test]
    fn rebuild_sse_frames_strips_content_filter() {
        let frames = vec![SseFrame {
            event_type: None,
            data: br#"{"id":"chatcmpl-abc","choices":[{"delta":{"content":"Hi"},"content_filter_results":{"hate":{"filtered":false}}}]}"#.to_vec(),
        }];
        let rebuilt = rebuild_sse_frames(&frames, false);
        let output = std::str::from_utf8(&rebuilt).unwrap();

        assert!(output.starts_with("data: "));
        let json_str = output.trim_start_matches("data: ").trim();
        let parsed: serde_json::Value = serde_json::from_str(json_str).unwrap();
        assert!(parsed["choices"][0].get("content_filter_results").is_none());
        assert_eq!(parsed["choices"][0]["delta"]["content"], "Hi");
    }

    #[test]
    fn rebuild_sse_frames_preserves_done_sentinel() {
        let frames = vec![SseFrame {
            event_type: None,
            data: b"[DONE]".to_vec(),
        }];
        let output = rebuild_sse_frames(&frames, false);
        assert_eq!(output, b"data: [DONE]\n\n");
    }

    #[test]
    fn rebuild_sse_frames_preserves_done_sentinel_with_event_type() {
        let frames = vec![SseFrame {
            event_type: Some("message".to_owned()),
            data: b"[DONE]".to_vec(),
        }];
        let output = rebuild_sse_frames(&frames, false);
        assert_eq!(
            output, b"data: [DONE]\n\n",
            "[DONE] must ignore event: and emit the same bytes as a bare sentinel"
        );
    }

    #[test]
    fn rebuild_sse_frames_preserves_clean_event() {
        let data = br#"{"id":"chatcmpl-abc","choices":[{"delta":{"content":"Hi"}}]}"#;
        let frames = vec![SseFrame {
            event_type: None,
            data: data.to_vec(),
        }];
        let rebuilt = rebuild_sse_frames(&frames, false);
        let output = std::str::from_utf8(&rebuilt).unwrap();

        assert!(output.starts_with("data: "));
        let json_str = output.trim_start_matches("data: ").trim();
        assert_eq!(json_str.as_bytes(), data, "clean event should pass through unchanged");
    }

    #[test]
    fn rebuild_sse_frames_preserves_event_type() {
        let data = br#"{"id":"chatcmpl-abc","choices":[{"delta":{"content":"Hi"}}]}"#;
        let frames = vec![SseFrame {
            event_type: Some("message".to_owned()),
            data: data.to_vec(),
        }];
        let rebuilt = rebuild_sse_frames(&frames, false);
        let output = std::str::from_utf8(&rebuilt).unwrap();

        assert!(
            output.starts_with("event: message\ndata: "),
            "event type should be re-emitted, got: {output}"
        );
    }

    #[test]
    fn rebuild_sse_frames_forwards_malformed_payload() {
        let data = b"not json {";
        let frames = vec![SseFrame {
            event_type: None,
            data: data.to_vec(),
        }];
        let rebuilt = rebuild_sse_frames(&frames, false);
        assert_eq!(
            rebuilt, b"data: not json {\n\n",
            "malformed JSON must be forwarded unchanged"
        );
    }

    #[test]
    fn rebuild_sse_frames_preserves_event_type_on_rewritten_payload() {
        let data = br#"{"choices":[{"delta":{"content":"Hi"},"content_filter_results":{}}]}"#;
        let frames = vec![SseFrame {
            event_type: Some("message".to_owned()),
            data: data.to_vec(),
        }];
        let rebuilt = rebuild_sse_frames(&frames, false);
        let output = std::str::from_utf8(&rebuilt).unwrap();
        assert!(
            output.starts_with("event: message\ndata: "),
            "event type should be re-emitted on rewritten payloads, got: {output}"
        );
        assert!(
            !output.contains("content_filter_results"),
            "Azure filter fields must still be stripped on named events"
        );
    }

    #[test]
    fn rebuild_sse_frames_named_event_filter_only_chunk_drops_entire_frame() {
        let data = br#"{"choices":[{"finish_reason":null,"content_filter_results":{}}]}"#;
        let frames = vec![SseFrame {
            event_type: Some("message".to_owned()),
            data: data.to_vec(),
        }];
        let rebuilt = rebuild_sse_frames(&frames, false);
        assert_eq!(rebuilt, b"", "filter-only named events must emit no bytes");
    }

    #[test]
    fn rebuild_sse_frames_filter_only_without_event_is_empty() {
        let data = br#"{"choices":[{"finish_reason":null,"content_filter_results":{}}]}"#;
        let frames = vec![SseFrame {
            event_type: None,
            data: data.to_vec(),
        }];
        let rebuilt = rebuild_sse_frames(&frames, false);
        assert_eq!(rebuilt, b"", "filter-only chunks without event: must emit no bytes");
    }

    #[test]
    fn rebuild_sse_frames_named_event_filter_only_then_clean_keeps_clean_frame() {
        let filter_only = br#"{"choices":[{"finish_reason":null,"content_filter_results":{}}]}"#;
        let content = br#"{"id":"chatcmpl-abc","choices":[{"delta":{"content":"Hi"}}]}"#;
        let frames = vec![
            SseFrame {
                event_type: Some("message".to_owned()),
                data: filter_only.to_vec(),
            },
            SseFrame {
                event_type: None,
                data: content.to_vec(),
            },
        ];
        let rebuilt = rebuild_sse_frames(&frames, false);
        let mut expected = Vec::new();
        expected.extend_from_slice(b"data: ");
        expected.extend_from_slice(content);
        expected.extend_from_slice(b"\n\n");
        assert_eq!(
            rebuilt, expected,
            "dropping an annotation must not change the next event"
        );
    }

    #[test]
    fn rebuild_sse_frames_reprefixes_multiline_data() {
        let data = b"{\n  \"message\": \"hello\"\n}";
        let frames = vec![SseFrame {
            event_type: None,
            data: data.to_vec(),
        }];

        assert_eq!(
            rebuild_sse_frames(&frames, false),
            b"data: {\ndata:   \"message\": \"hello\"\ndata: }\n\n",
            "every logical SSE data line needs its own data prefix"
        );
    }

    #[test]
    fn strip_sse_chunk_processes_multi_event_chunk() {
        let mut parser = SseFrameParser::new(65_536);

        let chunk = b"data: {\"choices\":[{\"delta\":{\"content\":\"A\"},\"content_filter_results\":{}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"B\"},\"content_filter_results\":{}}]}\n\n";
        let mut body = Some(Bytes::from(chunk.to_vec()));

        strip_sse_chunk(&mut parser, &mut body, false, false).unwrap();

        let bytes = body.unwrap();
        let output = std::str::from_utf8(bytes.as_ref()).unwrap();
        assert!(
            !output.contains("content_filter_results"),
            "both events should be stripped"
        );
        assert!(output.contains("\"content\":\"A\""));
        assert!(output.contains("\"content\":\"B\""));
    }

    #[tokio::test]
    async fn strip_sse_chunk_buffers_partial_line() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.current_filter_id = Some(0);
        ctx.insert_filter_state(ResponseTranslation::Sse(SseFrameParser::new(65_536)));

        let chunk1 = b"data: {\"choices\":[{\"delta\":{\"con";
        let mut body1 = Some(Bytes::from(chunk1.to_vec()));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        assert!(
            ctx.get_filter_state::<ResponseTranslation>().is_some(),
            "parser should be retained in filter state"
        );
        assert!(
            body1.unwrap().is_empty(),
            "no complete frame yet — output should be empty"
        );

        let chunk2 = b"tent\":\"Hi\"},\"content_filter_results\":{}}]}\n\n";
        let mut body2 = Some(Bytes::from(chunk2.to_vec()));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let bytes2 = body2.unwrap();
        let output = std::str::from_utf8(bytes2.as_ref()).unwrap();
        assert!(!output.contains("content_filter_results"));
        assert!(output.contains("\"content\":\"Hi\""));
    }

    #[tokio::test]
    async fn strip_sse_chunk_returns_error_on_parse_error() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.current_filter_id = Some(0);
        // Tiny limit so a normal Azure SSE frame overflows the parser.
        ctx.insert_filter_state(ResponseTranslation::Sse(SseFrameParser::new(8)));

        let chunk = b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"content_filter_results\":{\"hate\":{\"filtered\":false}}}]}\n\n";
        let mut body = Some(Bytes::from(chunk.to_vec()));

        let err = filter.on_response_body(&mut ctx, &mut body, false).await.unwrap_err();
        assert!(
            err.to_string().contains("SSE parse error"),
            "parse error should be returned as FilterError, got: {err}"
        );
        assert!(
            ctx.get_filter_state::<ResponseTranslation>().is_none(),
            "parser should NOT be retained after a parse error"
        );
    }

    #[test]
    fn strip_sse_chunk_returns_error_on_incomplete_frame_at_eof() {
        let mut parser = SseFrameParser::new(65_536);

        let chunk = b"data: {\"choices\":[{\"delta\":{\"con";
        let mut body = Some(Bytes::from(chunk.to_vec()));
        strip_sse_chunk(&mut parser, &mut body, false, false).unwrap();

        let mut eof_body = None;
        let err = strip_sse_chunk(&mut parser, &mut eof_body, true, false).unwrap_err();
        assert!(
            err.to_string().contains("incomplete SSE frame at end of stream"),
            "incomplete trailing frame at EOF should return FilterError, got: {err}"
        );
    }

    #[test]
    fn strip_sse_chunk_preserves_multibyte_utf8_across_boundary() {
        let mut parser = SseFrameParser::new(65_536);

        let full_line = "data: {\"choices\":[{\"delta\":{\"content\":\"שלום\"},\"content_filter_results\":{}}]}\n\n";
        let full_bytes = full_line.as_bytes();
        let split_at = full_bytes.len() / 2;

        let mut body1 = Some(Bytes::from(full_bytes[..split_at].to_vec()));
        strip_sse_chunk(&mut parser, &mut body1, false, false).unwrap();

        let mut body2 = Some(Bytes::from(full_bytes[split_at..].to_vec()));
        strip_sse_chunk(&mut parser, &mut body2, false, false).unwrap();

        let bytes2 = body2.unwrap();
        let output = std::str::from_utf8(bytes2.as_ref()).unwrap();
        assert!(
            output.contains("שלום"),
            "multi-byte UTF-8 should survive chunk boundary"
        );
        assert!(!output.contains("content_filter_results"));
    }

    #[test]
    fn strip_sse_chunk_drops_async_filter_only_annotations() {
        let mut parser = SseFrameParser::new(65_536);

        // Mix of normal chunk + async filter-only annotation (no delta).
        let chunk = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"content_filter_results\":{}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"finish_reason\":null,\"content_filter_results\":{\"hate\":{\"filtered\":false}},\"content_filter_offsets\":{\"check_offset\":44,\"start_offset\":0,\"end_offset\":44}}]}\n\n",
        );
        let mut body = Some(Bytes::from(chunk.as_bytes().to_vec()));

        strip_sse_chunk(&mut parser, &mut body, false, false).unwrap();

        let output_bytes = body.unwrap();
        let output = std::str::from_utf8(output_bytes.as_ref()).unwrap();
        assert!(
            output.contains("\"content\":\"Hi\""),
            "normal content chunk should be preserved"
        );
        assert!(
            !output.contains("content_filter_offsets"),
            "filter-only annotation chunk should be dropped entirely"
        );
        assert!(
            !output.contains("content_filter_results"),
            "content_filter_results should be stripped"
        );
    }

    #[test]
    fn strip_sse_chunk_keeps_finish_reason_with_filter_metadata() {
        let mut parser = SseFrameParser::new(65_536);

        let chunk = "data: {\"choices\":[{\"index\":0,\"finish_reason\":\"stop\",\"content_filter_results\":{\"hate\":{\"filtered\":false}}}]}\n\n";
        let mut body = Some(Bytes::from(chunk.as_bytes().to_vec()));

        strip_sse_chunk(&mut parser, &mut body, false, false).unwrap();

        let output_bytes = body.unwrap();
        let output = std::str::from_utf8(output_bytes.as_ref()).unwrap();
        assert!(
            output.contains("\"finish_reason\":\"stop\""),
            "finish_reason chunk must be forwarded, got: {output}"
        );
        assert!(!output.contains("content_filter_results"));
    }

    // -------------------------------------------------------------------------
    // preserve_content_filter_metadata
    // -------------------------------------------------------------------------

    #[test]
    fn preserve_content_filter_metadata_defaults_to_false_and_parses() {
        let default_cfg: ChatCompletionsToAzureaiChatCompletionsConfig = serde_yaml::from_str("{}").unwrap();
        assert!(!default_cfg.preserve_content_filter_metadata);

        let cfg: ChatCompletionsToAzureaiChatCompletionsConfig =
            serde_yaml::from_str("preserve_content_filter_metadata: true").unwrap();
        assert!(cfg.preserve_content_filter_metadata);
    }

    #[tokio::test]
    async fn preserve_mode_forwards_json_success_body_unchanged() {
        let filter = preserving_filter();
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.current_filter_id = Some(0);
        let mut response = make_response();
        response
            .headers
            .insert(http::header::CONTENT_LENGTH, http::HeaderValue::from_static("128"));
        ctx.response_header = Some(&mut response);

        let action = filter.on_response(&mut ctx).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        assert!(
            ctx.get_filter_state::<ResponseTranslation>().is_none(),
            "an unchanged JSON body needs no translation state"
        );
        assert!(
            ctx.response_header
                .as_ref()
                .unwrap()
                .headers
                .contains_key(http::header::CONTENT_LENGTH),
            "Content-Length stays valid for an unchanged body"
        );

        let original = azure_success_body();
        let mut body = Some(original.clone());
        let action = filter.on_response_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(body, Some(original), "Azure metadata must reach the client unchanged");
    }

    #[tokio::test]
    async fn preserve_mode_still_normalizes_error_bodies() {
        let filter = preserving_filter();
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.current_filter_id = Some(0);
        let mut response = make_response();
        response.status = StatusCode::NOT_FOUND;
        ctx.response_header = Some(&mut response);

        let action = filter.on_response(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        let mut body = Some(Bytes::from_static(
            br#"{"error":{"message":"missing","type":null,"code":"DeploymentNotFound"}}"#,
        ));
        let action = filter.on_response_body(&mut ctx, &mut body, true).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));

        let parsed: serde_json::Value = serde_json::from_slice(body.unwrap().as_ref()).unwrap();
        assert!(parsed["error"]["type"].is_string(), "error type must still be filled");
    }

    #[test]
    fn preserve_mode_forwards_annotation_only_frames_with_empty_delta() {
        let mut parser = SseFrameParser::new(65_536);
        let chunk = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"content_filter_results\":{}}],\"prompt_filter_results\":[{\"prompt_index\":0}]}\n\n",
            "event: annotation\n",
            "data: {\"choices\":[{\"index\":0,\"finish_reason\":null,\"content_filter_results\":{\"hate\":{\"filtered\":false}},\"content_filter_offsets\":{\"check_offset\":2,\"start_offset\":0,\"end_offset\":2}}]}\n\n",
            "data: [DONE]\n\n",
        );
        let mut body = Some(Bytes::from_static(chunk.as_bytes()));

        strip_sse_chunk(&mut parser, &mut body, true, true).unwrap();

        let output_bytes = body.unwrap();
        let output = std::str::from_utf8(output_bytes.as_ref()).unwrap();
        let mut frames = output.split("\n\n").filter(|frame| !frame.is_empty());
        assert_eq!(
            frames.next().unwrap(),
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"content_filter_results\":{}}],\"prompt_filter_results\":[{\"prompt_index\":0}]}",
            "a content frame with metadata must be forwarded byte for byte"
        );
        let annotation = frames.next().unwrap();
        let data = annotation.strip_prefix("event: annotation\ndata: ").unwrap();
        let parsed: serde_json::Value = serde_json::from_str(data).unwrap();
        assert_eq!(parsed["choices"][0]["delta"], serde_json::json!({}));
        assert_eq!(
            parsed["choices"][0]["content_filter_results"]["hate"]["filtered"],
            false
        );
        assert_eq!(parsed["choices"][0]["content_filter_offsets"]["end_offset"], 2);
        assert_eq!(frames.next().unwrap(), "data: [DONE]");
        assert!(frames.next().is_none());
    }

    #[test]
    fn preserve_mode_emits_split_annotation_before_eof() {
        let mut parser = SseFrameParser::new(65_536);
        let mut first = Some(Bytes::from_static(
            b"data: {\"choices\":[{\"index\":0,\"finish_reason\":null,\"content_fil",
        ));
        strip_sse_chunk(&mut parser, &mut first, false, true).unwrap();
        assert_eq!(first.unwrap(), Bytes::new(), "an incomplete frame is held back");

        let mut second = Some(Bytes::from_static(b"ter_results\":{}}]}\n\n"));
        strip_sse_chunk(&mut parser, &mut second, false, true).unwrap();
        let output_bytes = second.unwrap();
        let output = std::str::from_utf8(output_bytes.as_ref()).unwrap();
        let parsed: serde_json::Value =
            serde_json::from_str(output.strip_prefix("data: ").unwrap().trim_end()).unwrap();
        assert_eq!(parsed["choices"][0]["content_filter_results"], serde_json::json!({}));
        assert_eq!(parsed["choices"][0]["delta"], serde_json::json!({}));

        let mut last = Some(Bytes::from_static(b"data: [DONE]\n\n"));
        strip_sse_chunk(&mut parser, &mut last, true, true).unwrap();
        assert_eq!(last.unwrap(), Bytes::from_static(b"data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn on_response_error_status_types_the_normalized_body() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.current_filter_id = Some(0);
        let mut response = make_response();
        response.status = StatusCode::NOT_FOUND;
        ctx.response_header = Some(&mut response);
        drop(filter.on_response(&mut ctx).await.unwrap());
        ctx.response_header = None;

        let azure_error = br#"{"error":{"message":"deployment not found","type":null,"code":"DeploymentNotFound"}}"#;
        let mut body = Some(Bytes::from_static(azure_error));
        drop(filter.on_response_body(&mut ctx, &mut body, true).await.unwrap());

        let parsed: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
        let members = parsed["error"].as_object().unwrap();
        let mut keys: Vec<_> = members.keys().collect();
        keys.sort();
        assert_eq!(keys, ["code", "message", "param", "type"]);
        assert!(parsed["error"]["param"].is_null());
        assert_eq!(
            parsed["error"]["type"], "invalid_request_error",
            "the 404 seen with the headers types the error body"
        );
        assert_eq!(parsed["error"]["code"], "model_not_found");
    }

    #[tokio::test]
    async fn on_response_body_normalizes_error_type() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.current_filter_id = Some(0);
        ctx.insert_filter_state(ResponseTranslation::Error(StatusCode::NOT_FOUND));

        let azure_error = br#"{"error":{"message":"deployment not found","type":null,"code":"DeploymentNotFound"}}"#;
        let mut body = Some(Bytes::from(azure_error.to_vec()));

        let action = filter.on_response_body(&mut ctx, &mut body, true).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        let parsed: serde_json::Value = serde_json::from_slice(body.unwrap().as_ref()).unwrap();
        let members = parsed["error"].as_object().unwrap();
        let mut keys: Vec<_> = members.keys().collect();
        keys.sort();
        assert_eq!(keys, ["code", "message", "param", "type"]);
        assert!(parsed["error"]["param"].is_null());
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["message"], "deployment not found");
        assert_eq!(parsed["error"]["code"], "model_not_found");
    }

    #[tokio::test]
    async fn on_response_body_rebuilds_unparseable_error_body() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap();
        let request = make_request(Method::POST, "/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.current_filter_id = Some(0);
        ctx.insert_filter_state(ResponseTranslation::Error(StatusCode::BAD_REQUEST));

        let mut body = Some(Bytes::from_static(b"<html>bad request</html>"));

        let action = filter.on_response_body(&mut ctx, &mut body, true).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        let parsed: serde_json::Value = serde_json::from_slice(body.unwrap().as_ref()).unwrap();
        assert_eq!(parsed["error"]["message"], "Azure returned HTTP 400 Bad Request");
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["code"], "invalid_request");
        assert!(parsed["error"]["param"].is_null());
    }

    // -------------------------------------------------------------------------
    // Test Utilities
    // -------------------------------------------------------------------------

    /// Build a filter that forwards Azure content-filter metadata.
    fn preserving_filter() -> Box<dyn HttpFilter> {
        let yaml: serde_yaml::Value = serde_yaml::from_str("preserve_content_filter_metadata: true").unwrap();
        ChatCompletionsToAzureaiChatCompletionsFilter::from_config(&yaml).unwrap()
    }

    /// Azure JSON success body carrying prompt and choice content-filter metadata.
    fn azure_success_body() -> Bytes {
        Bytes::from(
            serde_json::json!({
                "id": "chatcmpl-abc",
                "choices": [{
                    "message": {"role": "assistant", "content": "Paris"},
                    "finish_reason": "stop",
                    "content_filter_results": {"hate": {"filtered": false, "severity": "safe"}}
                }],
                "prompt_filter_results": [{"prompt_index": 0, "content_filter_results": {}}]
            })
            .to_string(),
        )
    }
}
