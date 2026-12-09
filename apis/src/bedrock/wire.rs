// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Bedrock error normalization to the OpenAI Chat Completions error envelope.
//!
//! Bedrock returns errors as a simple JSON object:
//!
//! ```json
//! {"message": "The model is not ready to serve inference requests."}
//! ```
//!
//! This module extracts that message (falling back to a status-derived one
//! when the body is unparseable or empty) and serializes the shared OpenAI
//! Chat Completions error envelope:
//!
//! ```json
//! {
//!   "error": {
//!     "message": "The model is not ready to serve inference requests.",
//!     "type": "server_error",
//!     "param": null,
//!     "code": "model_error"
//!   }
//! }
//! ```
//!
//! The `type` and `code` members come from the shared status mapping because
//! Bedrock error bodies carry only a `message` field — the specific exception
//! type (e.g. `ValidationException`, `ThrottlingException`) is signalled by
//! the HTTP status code, not by a field in the body.

use http::StatusCode;
use serde::Deserialize;

use crate::openai::error_envelope::{build_error_body, error_mapping_for_status};

// -----------------------------------------------------------------------------
// Bedrock Error Shape
// -----------------------------------------------------------------------------

/// Bedrock error response body.
///
/// Bedrock returns a flat `{"message": "..."}` for all error types.
#[derive(Deserialize)]
struct BedrockError {
    /// Human-readable diagnostic from the upstream service.
    #[serde(default)]
    message: String,
}

// -----------------------------------------------------------------------------
// Error Normalization
// -----------------------------------------------------------------------------

/// Normalize a Bedrock error response into the OpenAI Chat Completions
/// error envelope.
///
/// Extracts the `message` from the Bedrock JSON body (or falls back to
/// a generic message) and maps the HTTP status code to the shared OpenAI
/// `type` and `code` pair.
pub(crate) fn normalize_error_response(body: &[u8], status: StatusCode) -> Vec<u8> {
    let message = serde_json::from_slice::<BedrockError>(body)
        .map(|e| e.message)
        .unwrap_or_default();

    let message = if message.is_empty() {
        format!("Bedrock returned HTTP {status}")
    } else {
        message
    };

    let (error_type, code) = error_mapping_for_status(status);
    build_error_body(&message, error_type, code)
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use super::*;

    /// Assert the full member set of the shared envelope on one output.
    fn assert_envelope(result: &[u8]) -> serde_json::Value {
        let parsed: serde_json::Value = serde_json::from_slice(result).unwrap();
        let error = parsed["error"].as_object().unwrap();
        let mut members: Vec<_> = error.keys().collect();
        members.sort();
        assert_eq!(
            members,
            ["code", "message", "param", "type"],
            "the shared envelope member set is required by the pinned schema, got: {parsed}"
        );
        assert!(parsed["error"]["param"].is_null());
        parsed
    }

    // --- normalize_error_response: status table ---

    #[test]
    fn normalize_validation_error() {
        let body = br#"{"message":"The input fails to satisfy the constraints"}"#;
        let result = normalize_error_response(body, StatusCode::BAD_REQUEST);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["message"], "The input fails to satisfy the constraints");
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["code"], "invalid_request");
    }

    #[test]
    fn normalize_unauthorized_error() {
        let body = br#"{"message":"Missing credentials"}"#;
        let result = normalize_error_response(body, StatusCode::UNAUTHORIZED);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "authentication_error");
        assert_eq!(parsed["error"]["code"], "authentication_error");
    }

    #[test]
    fn normalize_access_denied() {
        let body = br#"{"message":"Access denied for model"}"#;
        let result = normalize_error_response(body, StatusCode::FORBIDDEN);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "permission_error");
        assert_eq!(parsed["error"]["code"], "permission_denied");
    }

    #[test]
    fn normalize_model_not_found() {
        let body = br#"{"message":"Could not resolve the foundation model"}"#;
        let result = normalize_error_response(body, StatusCode::NOT_FOUND);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["code"], "model_not_found");
    }

    #[test]
    fn normalize_timeout() {
        let body = br#"{"message":"Request timed out"}"#;
        let result = normalize_error_response(body, StatusCode::REQUEST_TIMEOUT);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "server_error");
        assert_eq!(parsed["error"]["code"], "timeout");
    }

    #[test]
    fn normalize_model_error_424() {
        let body = br#"{"message":"Model processing failed"}"#;
        let result = normalize_error_response(body, StatusCode::from_u16(424).unwrap());
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "server_error");
        assert_eq!(parsed["error"]["code"], "model_error");
    }

    #[test]
    fn normalize_throttling_error() {
        let body = br#"{"message":"Too many requests"}"#;
        let result = normalize_error_response(body, StatusCode::TOO_MANY_REQUESTS);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "rate_limit_error");
        assert_eq!(parsed["error"]["code"], "rate_limit_exceeded");
    }

    #[test]
    fn normalize_internal_server_error() {
        let body = br#"{"message":"Internal failure"}"#;
        let result = normalize_error_response(body, StatusCode::INTERNAL_SERVER_ERROR);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "server_error");
        assert_eq!(parsed["error"]["code"], "internal_error");
    }

    #[test]
    fn normalize_service_unavailable() {
        let body = br#"{"message":"Service unavailable"}"#;
        let result = normalize_error_response(body, StatusCode::SERVICE_UNAVAILABLE);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "server_error");
        assert_eq!(parsed["error"]["code"], "service_unavailable");
    }

    // --- normalize_error_response: fallbacks ---

    #[test]
    fn normalize_unparseable_body_uses_status_fallback() {
        let body = b"not json at all";
        let result = normalize_error_response(body, StatusCode::BAD_REQUEST);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["message"], "Bedrock returned HTTP 400 Bad Request");
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
    }

    #[test]
    fn normalize_empty_message_uses_status_fallback() {
        let body = br#"{"message":""}"#;
        let result = normalize_error_response(body, StatusCode::FORBIDDEN);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["message"], "Bedrock returned HTTP 403 Forbidden");
        assert_eq!(parsed["error"]["code"], "permission_denied");
    }

    #[test]
    fn normalize_empty_body_uses_status_fallback() {
        let result = normalize_error_response(b"", StatusCode::TOO_MANY_REQUESTS);
        let parsed = assert_envelope(&result);

        assert_eq!(
            parsed["error"]["message"],
            "Bedrock returned HTTP 429 Too Many Requests"
        );
    }

    #[test]
    fn special_characters_in_message_are_json_safe() {
        let body = br#"{"message":"bad \"model\"\nnewline"}"#;
        let result = normalize_error_response(body, StatusCode::BAD_REQUEST);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["message"], "bad \"model\"\nnewline");
    }

    // --- unknown statuses hit the shared catch-alls ---

    #[test]
    fn unknown_4xx_maps_to_invalid_request() {
        let result = normalize_error_response(br#"{"message":"gone"}"#, StatusCode::GONE);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["code"], "invalid_request");
    }

    #[test]
    fn unknown_5xx_maps_to_server_error() {
        let result = normalize_error_response(br#"{"message":"bad gateway"}"#, StatusCode::BAD_GATEWAY);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "server_error");
        assert_eq!(parsed["error"]["code"], "internal_error");
    }
}
