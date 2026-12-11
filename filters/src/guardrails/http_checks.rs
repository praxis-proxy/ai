// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! HTTP request and response header, streaming, encoding, and callout-deadline
//! checks for `ai_guardrails`.

use std::time::{Duration, Instant};

use bytes::Bytes;
use praxis_ai_apis::{
    openai::{ChatCompletionsOperation, chat_completions_operation_specs},
    operation::Transport,
    operation_classifier::AiOperationMatch,
};
use praxis_core::subrequest::DEPTH_HEADER;
use praxis_filter::{FilterAction, FilterError, HttpFilterContext, IterationState, Rejection};
use serde::Deserialize;

use super::check_catalog::RequestCheckPlan;

/// Rejection message returned when a client requests a streamed response while
/// response guardrails are active.
pub(super) const STREAMING_RESPONSE_GUARDRAIL_ERROR: &str =
    "ai_guardrails: streaming responses are not supported while a response guardrail is active";

/// Per-request response-phase decision, kept in filter state so it survives
/// `ExtProc` phase boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResponseScreening {
    /// The request carried a body, so a 2xx response is model output.
    Screen,
    /// The request asks for structured model output.
    ScreenStructured,
    /// The response is not model output and is forwarded unevaluated.
    Skip,
}

/// Read the saved [`ResponseScreening`] decision from per-request filter state.
pub(super) fn response_screening(ctx: &HttpFilterContext<'_>) -> Option<ResponseScreening> {
    if let Some(screening) = ctx.get_filter_state::<ResponseScreening>() {
        return Some(*screening);
    }
    ctx.get_filter_state::<RequestCheckPlan>()
        .map(|plan| plan.response_mode)
}

/// Return true when `ai_operation` identified this request as an HTTP
/// Chat Completions call (`CreateChatCompletion`).
pub(super) fn is_chat_completions_request(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.extensions.get::<AiOperationMatch>().is_some_and(|operation| {
        operation.transport == Transport::Http
            && chat_completions_operation_specs().iter().any(|spec| {
                spec.operation == ChatCompletionsOperation::CreateChatCompletion
                    && spec.application_protocol() == operation.application_protocol
                    && spec.operation_id() == operation.operation_id
            })
    })
}

/// Minimal request body wrapper used to read the JSON `"stream"` field.
#[derive(Deserialize)]
struct StreamFlagRequest {
    /// Whether the client asked the model backend to stream its response.
    #[serde(default)]
    stream: Option<serde_json::Value>,
}

/// Reject a request that asks for streaming (`"stream": true`) when response
/// screening is active and request screening is disabled.
///
/// Malformed JSON fails closed with HTTP 400 because request-phase parsing does
/// not run on this path.
pub(super) fn reject_streaming_for_response_only(bytes: &Bytes) -> Option<FilterAction> {
    match request_asks_for_streaming(bytes) {
        Ok(true) => Some(FilterAction::Reject(
            Rejection::status(422).with_body(STREAMING_RESPONSE_GUARDRAIL_ERROR),
        )),
        Ok(false) => None,
        Err(_) => Some(FilterAction::Reject(Rejection::status(400))),
    }
}

/// Validate request JSON and reject `"stream": true` when response screening is
/// also active alongside request screening.
pub(super) fn reject_streaming_for_request_phase(
    bytes: &Bytes,
    has_response_check: bool,
) -> Result<Option<FilterAction>, FilterError> {
    let request = parse_stream_flag(bytes)?;
    if has_response_check && is_stream_true(request.stream.as_ref()) {
        return Ok(Some(FilterAction::Reject(
            Rejection::status(422).with_body(STREAMING_RESPONSE_GUARDRAIL_ERROR),
        )));
    }
    Ok(None)
}

/// Return true if the request asks for structured JSON output (for example
/// `json_schema` or `json_object`) in Responses or Anthropic format.
pub(super) fn request_asks_for_structured_json(body: &Bytes) -> bool {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .is_some_and(|json| {
            ["/text/format/type", "/output_config/format/type", "/output_format/type"]
                .iter()
                .filter_map(|path| json.pointer(path).and_then(serde_json::Value::as_str))
                .any(|kind| kind == "json_schema" || kind == "json_object")
        })
}

/// Remove `Content-Length` from the response headers so the proxy recalculates
/// the length after buffering or modifying the response body.
pub(super) fn clear_response_content_length(ctx: &mut HttpFilterContext<'_>) {
    if let Some(response) = &mut ctx.response_header {
        response.headers.remove(http::header::CONTENT_LENGTH);
        ctx.response_headers_modified = true;
    }
}

/// Return true if the upstream response is model output that response guardrails
/// should check: a 2xx response to a request that carried a body.
///
/// Bodyless requests (such as `GET /v1/models`) and error responses are passed
/// through untouched.
pub(super) fn is_screenable_model_response(ctx: &HttpFilterContext<'_>) -> bool {
    let request_had_body = matches!(
        response_screening(ctx),
        Some(ResponseScreening::Screen | ResponseScreening::ScreenStructured)
    );
    let is_success = ctx
        .response_header
        .as_ref()
        .is_some_and(|response| response.status.is_success());
    request_had_body && is_success
}

/// Return true if the response declares any `Content-Encoding` other than
/// `identity` (such as `gzip` or `br`), meaning the body cannot be inspected as
/// plain JSON.
pub(super) fn response_is_encoded(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.response_header.as_ref().is_some_and(|response| {
        response
            .headers
            .get_all(http::header::CONTENT_ENCODING)
            .iter()
            .any(|value| {
                !value
                    .to_str()
                    .is_ok_and(|encoding| encoding.trim().eq_ignore_ascii_case("identity"))
            })
    })
}

/// Return true if the response `Content-Type` is `text/event-stream` (SSE).
pub(super) fn response_is_event_stream(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.response_header
        .as_ref()
        .and_then(|r| r.headers.get("content-type"))
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| {
            ct.split(';')
                .next()
                .is_some_and(|media| media.trim().eq_ignore_ascii_case("text/event-stream"))
        })
}

/// Return true when the parsed `"stream"` JSON value is boolean `true`.
fn is_stream_true(stream: Option<&serde_json::Value>) -> bool {
    stream.and_then(serde_json::Value::as_bool).unwrap_or(false)
}

/// Parse the request body and return whether `"stream": true` is set.
fn request_asks_for_streaming(body: &Bytes) -> Result<bool, FilterError> {
    let request = parse_stream_flag(body)?;
    Ok(is_stream_true(request.stream.as_ref()))
}

/// Deserialize just the `"stream"` field from a JSON request body.
fn parse_stream_flag(body: &Bytes) -> Result<StreamFlagRequest, FilterError> {
    serde_json::from_slice(body).map_err(|error| request_body_parse_error(&error))
}

/// Build a JSON parse error that reports line and column without echoing user content.
fn request_body_parse_error(error: &serde_json::Error) -> FilterError {
    format!(
        "ai_guardrails: could not parse request body at line {} column {}",
        error.line(),
        error.column()
    )
    .into()
}

/// Return the current sub-request nesting depth for outgoing guardrail calls.
pub(super) fn current_callout_depth(ctx: &HttpFilterContext<'_>) -> u8 {
    resolve_callout_depth(
        ctx.extensions.get::<IterationState>().map(IterationState::depth),
        &ctx.request.headers,
    )
}

/// Resolve nesting depth, preferring agentic-loop state over the proxy depth header.
fn resolve_callout_depth(iteration_state_depth: Option<u8>, headers: &http::HeaderMap) -> u8 {
    iteration_state_depth.unwrap_or_else(|| {
        headers
            .get(DEPTH_HEADER)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<u8>().ok())
            .unwrap_or(0)
    })
}

/// Compute the deadline for a guardrail call, capped by the enclosing loop
/// deadline when one is active.
pub(super) fn callout_deadline(now: Instant, timeout: Duration, enclosing_deadline: Option<Instant>) -> Instant {
    let provider_deadline = now.checked_add(timeout).unwrap_or(now);
    enclosing_deadline.map_or(provider_deadline, |deadline| provider_deadline.min(deadline))
}

/// Replace the response body with an OpenAI-style JSON error document.
pub(super) fn replace_body_with_error_json(body: &mut Option<Bytes>, message: &str, error_type: &str, code: &str) {
    *body = Some(Bytes::from(build_error_json(message, error_type, code)));
}

/// Format an OpenAI-style error JSON object containing `message`, `type`, and `code`.
pub(super) fn build_error_json(message: &str, error_type: &str, code: &str) -> String {
    serde_json::json!({
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
        }
    })
    .to_string()
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod streaming_tests {
    use bytes::Bytes;

    use super::{is_stream_true, parse_stream_flag, request_asks_for_streaming};

    #[test]
    fn stream_true_is_detected() {
        let body = Bytes::from_static(br#"{"model":"m","messages":[],"stream":true}"#);
        assert!(
            request_asks_for_streaming(&body).unwrap(),
            "stream=true should request streaming"
        );
    }

    #[test]
    fn stream_false_is_not_streaming() {
        let body = Bytes::from_static(br#"{"model":"m","messages":[],"stream":false}"#);
        assert!(
            !request_asks_for_streaming(&body).unwrap(),
            "stream=false should not request streaming"
        );
    }

    #[test]
    fn absent_stream_is_not_streaming() {
        let body = Bytes::from_static(br#"{"model":"m","messages":[]}"#);
        assert!(
            !request_asks_for_streaming(&body).unwrap(),
            "an absent stream field should not request streaming"
        );
    }

    #[test]
    fn malformed_body_fails_closed() {
        let body = Bytes::from_static(b"not json");
        assert!(
            request_asks_for_streaming(&body).is_err(),
            "malformed JSON should return an error"
        );
    }

    #[test]
    fn request_parse_errors_do_not_include_body_content() {
        let body = Bytes::from_static(br#""unique-request-secret""#);

        let streaming_error = request_asks_for_streaming(&body).unwrap_err();
        let request_error = parse_stream_flag(&body).err().unwrap();
        for error in [streaming_error, request_error] {
            let error = error.to_string();
            assert!(
                error.contains("line 1 column"),
                "error should include the parse location: {error}"
            );
            assert!(
                !error.contains("unique-request-secret"),
                "error must not include request body content: {error}"
            );
        }
    }

    #[test]
    fn request_phase_parses_stream() {
        let body = Bytes::from_static(br#"{"model":"m","stream":true}"#);
        let request = parse_stream_flag(&body).unwrap();

        assert!(
            is_stream_true(request.stream.as_ref()),
            "stream=true should request streaming"
        );
    }
}

#[cfg(test)]
mod depth_tests {
    use std::time::{Duration, Instant};

    use http::{HeaderMap, HeaderValue};

    use super::{DEPTH_HEADER, callout_deadline, resolve_callout_depth};

    #[test]
    fn depth_prefers_iteration_state_over_header() {
        let mut headers = HeaderMap::new();
        headers.insert(DEPTH_HEADER, HeaderValue::from_static("7"));
        assert_eq!(resolve_callout_depth(Some(3), &headers), 3);
    }

    #[test]
    fn depth_falls_back_to_framework_header() {
        let mut headers = HeaderMap::new();
        headers.insert(DEPTH_HEADER, HeaderValue::from_static("4"));
        assert_eq!(resolve_callout_depth(None, &headers), 4);
    }

    #[test]
    fn depth_defaults_to_zero_without_trusted_state() {
        assert_eq!(resolve_callout_depth(None, &HeaderMap::new()), 0);
    }

    #[test]
    fn callout_deadline_uses_provider_timeout_without_iteration() {
        let now = Instant::now();
        assert_eq!(
            callout_deadline(now, Duration::from_secs(5), None),
            now + Duration::from_secs(5)
        );
    }

    #[test]
    fn callout_deadline_is_capped_by_iteration() {
        let now = Instant::now();
        let iteration_deadline = now + Duration::from_secs(2);
        assert_eq!(
            callout_deadline(now, Duration::from_secs(5), Some(iteration_deadline)),
            iteration_deadline
        );
    }
}
