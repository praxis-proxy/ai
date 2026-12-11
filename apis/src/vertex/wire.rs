// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Shared Vertex AI wire-format utilities.
//!
//! Normalizes Vertex AI error responses into the OpenAI Chat Completions
//! error envelope so that clients see a consistent shape regardless of
//! whether the upstream is native OpenAI or a Vertex AI deployment.

use http::StatusCode;
use serde::Deserialize;

/// Serialize the OpenAI Chat Completions error envelope.
///
/// Re-export of the one shared envelope builder; kept under this path so the
/// Gemini filter's call sites refer to their provider's wire module.
pub(crate) use crate::openai::error_envelope::build_error_body as build_openai_error_body;
use crate::openai::error_envelope::error_mapping_for_status;

// -----------------------------------------------------------------------------
// Vertex Error Deserialization
// -----------------------------------------------------------------------------

/// Minimal upstream Vertex AI error structure used for normalization.
///
/// Vertex returns errors in the Google Cloud REST format:
///
/// ```json
/// {
///   "error": {
///     "code": 400,
///     "message": "Request contains an invalid argument.",
///     "status": "INVALID_ARGUMENT"
///   }
/// }
/// ```
///
/// Only the message is deserialized — `type` and `code` in the translated
/// envelope come from the shared HTTP-status table, so the gRPC `status`
/// string is intentionally ignored. Unknown fields are silently ignored.
#[derive(Deserialize)]
struct VertexError {
    /// Nested error object, when present.
    error: Option<VertexErrorDetail>,
}

/// Inner `error` object from Vertex AI responses.
#[derive(Deserialize)]
struct VertexErrorDetail {
    /// Human-readable error description.
    message: Option<String>,
}

// -----------------------------------------------------------------------------
// Error Normalization
// -----------------------------------------------------------------------------

/// Normalize a Vertex AI error body into the OpenAI Chat Completions
/// error envelope.
///
/// Extracts the message from the Vertex error JSON and serializes the shared
/// envelope with the shared HTTP-status mapping; the upstream message text is
/// preserved verbatim. Falls back to a status-derived message when the Vertex
/// body is absent, unparseable, or carries no message.
///
/// # Output format
///
/// ```json
/// {
///   "error": {
///     "message": "...",
///     "type": "invalid_request_error",
///     "param": null,
///     "code": "invalid_request"
///   }
/// }
/// ```
pub(crate) fn normalize_error_response(body: &[u8], status: StatusCode) -> Vec<u8> {
    let message = serde_json::from_slice::<VertexError>(body)
        .ok()
        .and_then(|parsed| parsed.error)
        .and_then(|detail| detail.message)
        .filter(|message| !message.is_empty())
        .unwrap_or_else(|| format!("Vertex returned HTTP {status}"));

    let (error_type, code) = error_mapping_for_status(status);
    build_openai_error_body(&message, error_type, code)
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use super::*;

    /// Assert the full shared member set, including the present-and-null
    /// `param`.
    fn assert_envelope(parsed: &serde_json::Value) {
        let error = parsed["error"].as_object().unwrap();
        let mut members: Vec<_> = error.keys().collect();
        members.sort();
        assert_eq!(members, ["code", "message", "param", "type"]);
        assert!(parsed["error"]["param"].is_null());
    }

    // -------------------------------------------------------------------------
    // normalize_error_response: message extraction under the unified codes
    // -------------------------------------------------------------------------

    #[test]
    fn vertex_error_maps_to_the_unified_table() {
        let body = br#"{"error":{"code":400,"message":"Invalid value","status":"INVALID_ARGUMENT"}}"#;
        let output = normalize_error_response(body, StatusCode::BAD_REQUEST);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["message"], "Invalid value");
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["code"], "invalid_request");
    }

    #[test]
    fn vertex_permission_denied_maps_to_unified_code() {
        let body =
            br#"{"error":{"code":403,"message":"Caller does not have permission","status":"PERMISSION_DENIED"}}"#;
        let output = normalize_error_response(body, StatusCode::FORBIDDEN);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["type"], "permission_error");
        assert_eq!(parsed["error"]["code"], "permission_denied");
    }

    #[test]
    fn vertex_resource_exhausted_maps_to_rate_limit() {
        let body = br#"{"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED"}}"#;
        let output = normalize_error_response(body, StatusCode::TOO_MANY_REQUESTS);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["type"], "rate_limit_error");
        assert_eq!(parsed["error"]["code"], "rate_limit_exceeded");
    }

    #[test]
    fn vertex_not_found_maps_to_model_not_found() {
        let body = br#"{"error":{"code":404,"message":"Model not found","status":"NOT_FOUND"}}"#;
        let output = normalize_error_response(body, StatusCode::NOT_FOUND);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["code"], "model_not_found");
    }

    #[test]
    fn vertex_unauthenticated_maps_to_auth_error() {
        let body =
            br#"{"error":{"code":401,"message":"Request had invalid authentication","status":"UNAUTHENTICATED"}}"#;
        let output = normalize_error_response(body, StatusCode::UNAUTHORIZED);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["type"], "authentication_error");
        assert_eq!(parsed["error"]["code"], "authentication_error");
    }

    #[test]
    fn vertex_internal_maps_to_server_error() {
        let body = br#"{"error":{"code":500,"message":"Internal error","status":"INTERNAL"}}"#;
        let output = normalize_error_response(body, StatusCode::INTERNAL_SERVER_ERROR);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["type"], "server_error");
        assert_eq!(parsed["error"]["code"], "internal_error");
    }

    #[test]
    fn unknown_vertex_status_maps_by_http_status() {
        // The gRPC status string no longer selects the code; the HTTP status
        // is the single mapping input.
        let body = br#"{"error":{"code":500,"message":"Something new","status":"FUTURE_STATUS"}}"#;
        let output = normalize_error_response(body, StatusCode::INTERNAL_SERVER_ERROR);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["message"], "Something new");
        assert_eq!(parsed["error"]["type"], "server_error");
        assert_eq!(parsed["error"]["code"], "internal_error");
    }

    // -------------------------------------------------------------------------
    // Fallbacks
    // -------------------------------------------------------------------------

    #[test]
    fn missing_vertex_status_falls_back_to_http_status() {
        let body = br#"{"error":{"code":400,"message":"Bad request"}}"#;
        let output = normalize_error_response(body, StatusCode::BAD_REQUEST);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["code"], "invalid_request");
        assert_eq!(parsed["error"]["message"], "Bad request");
    }

    #[test]
    fn http_429_without_vertex_status_maps_to_rate_limit() {
        let body = br#"{"error":{"message":"Too many requests"}}"#;
        let output = normalize_error_response(body, StatusCode::TOO_MANY_REQUESTS);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["type"], "rate_limit_error");
        assert_eq!(parsed["error"]["code"], "rate_limit_exceeded");
    }

    #[test]
    fn empty_body_uses_fallback_message() {
        let output = normalize_error_response(b"", StatusCode::BAD_GATEWAY);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["message"], "Vertex returned HTTP 502 Bad Gateway");
        assert_eq!(parsed["error"]["type"], "server_error");
    }

    #[test]
    fn html_body_uses_fallback_message() {
        let output = normalize_error_response(b"<html>service unavailable</html>", StatusCode::SERVICE_UNAVAILABLE);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(
            parsed["error"]["message"],
            "Vertex returned HTTP 503 Service Unavailable"
        );
        assert_eq!(parsed["error"]["type"], "server_error");
    }

    #[test]
    fn json_array_body_uses_fallback_message() {
        let output = normalize_error_response(b"[1,2,3]", StatusCode::INTERNAL_SERVER_ERROR);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(
            parsed["error"]["message"],
            "Vertex returned HTTP 500 Internal Server Error"
        );
    }

    #[test]
    fn empty_message_uses_fallback_message() {
        let output = normalize_error_response(br#"{"error":{"message":""}}"#, StatusCode::BAD_REQUEST);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["message"], "Vertex returned HTTP 400 Bad Request");
    }

    // -------------------------------------------------------------------------
    // Message preservation
    // -------------------------------------------------------------------------

    #[test]
    fn special_characters_in_message_are_json_safe() {
        let body = br#"{"error":{"code":400,"message":"bad \"model\"\nvalue","status":"INVALID_ARGUMENT"}}"#;
        let output = normalize_error_response(body, StatusCode::BAD_REQUEST);
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(parsed["error"]["message"], "bad \"model\"\nvalue");
    }

    #[test]
    fn shared_builder_reexport_builds_the_shared_envelope() {
        let output = build_openai_error_body("msg", "server_error", "internal_error");
        let parsed: serde_json::Value = serde_json::from_slice(&output).unwrap();

        assert_envelope(&parsed);
        assert_eq!(parsed["error"]["message"], "msg");
        assert_eq!(parsed["error"]["type"], "server_error");
        assert_eq!(parsed["error"]["code"], "internal_error");
    }
}
