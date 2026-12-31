// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Shared Azure OpenAI wire types.
//!
//! Azure OpenAI uses the Chat Completions error envelope with Azure-specific
//! additions (`innererror`, Azure-native `code` values such as
//! `DeploymentNotFound`, and a null `type`). These helpers rebuild every
//! error response through the one shared envelope so a Chat Completions
//! client always parses the same member set.

use crate::openai::error_envelope::{build_error_body, error_mapping_for_status};

/// Rebuild an Azure OpenAI error response in the shared Chat Completions
/// form.
///
/// The upstream `error.message` is preserved verbatim; the `type` and `code`
/// members are derived from the HTTP status through the shared table, so
/// Azure-native codes and `innererror` disappear by construction. A
/// status-derived message replaces an absent or non-string upstream message.
pub(crate) fn normalize_error_response(body: &[u8], status: http::StatusCode) -> Vec<u8> {
    // The parsed value stays in scope so the message is borrowed, not copied.
    let parsed = serde_json::from_slice::<serde_json::Value>(body).ok();
    let fallback = format!("Azure returned HTTP {status}");
    let message = parsed
        .as_ref()
        .and_then(|value| value.pointer("/error/message"))
        .and_then(serde_json::Value::as_str)
        .filter(|message| !message.is_empty())
        .unwrap_or(fallback.as_str());

    let (error_type, code) = error_mapping_for_status(status);
    build_error_body(message, error_type, code)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use super::*;

    /// Assert the full shared member set on one output.
    fn assert_envelope(result: &[u8]) -> serde_json::Value {
        let parsed: serde_json::Value = serde_json::from_slice(result).unwrap();
        let error = parsed["error"].as_object().unwrap();
        let mut members: Vec<_> = error.keys().collect();
        members.sort();
        assert_eq!(members, ["code", "message", "param", "type"]);
        assert!(parsed["error"]["param"].is_null());
        parsed
    }

    #[test]
    fn normalize_rebuilds_null_type_from_status() {
        let azure_error = br#"{"error":{"message":"deployment not found","type":null,"code":"DeploymentNotFound","innererror":{"code":"DeploymentNotFound"}}}"#;
        let result = normalize_error_response(azure_error, http::StatusCode::NOT_FOUND);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["message"], "deployment not found");
        assert_eq!(parsed["error"]["code"], "model_not_found");
        assert!(
            parsed["error"].get("innererror").is_none(),
            "innererror disappears from the rebuilt envelope"
        );
    }

    #[test]
    fn normalize_replaces_azure_codes_even_when_type_present() {
        let error =
            br#"{"error":{"message":"bad","type":"invalid_request_error","code":"BadRequest","innererror":{"code":"bad"}}}"#;
        let result = normalize_error_response(error, http::StatusCode::BAD_REQUEST);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["code"], "invalid_request");
        assert!(parsed["error"].get("innererror").is_none());
    }

    #[test]
    fn normalize_rebuilds_already_valid_envelopes() {
        let openai_error =
            br#"{"error":{"message":"Rate limit exceeded","type":"rate_limit_error","code":"rate_limit_exceeded"}}"#;
        let result = normalize_error_response(openai_error, http::StatusCode::TOO_MANY_REQUESTS);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["message"], "Rate limit exceeded");
        assert_eq!(parsed["error"]["type"], "rate_limit_error");
        assert_eq!(parsed["error"]["code"], "rate_limit_exceeded");
    }

    #[test]
    fn normalize_rebuilds_non_json_with_fallback_message() {
        let result = normalize_error_response(b"not json", http::StatusCode::BAD_REQUEST);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["message"], "Azure returned HTTP 400 Bad Request");
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
    }

    #[test]
    fn normalize_rebuilds_unauthorized_with_shared_row() {
        let error = br#"{"error":{"message":"bad key","code":"apiKeyInvalid"}}"#;
        let result = normalize_error_response(error, http::StatusCode::UNAUTHORIZED);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["type"], "authentication_error");
        assert_eq!(parsed["error"]["code"], "authentication_error");
        assert_eq!(parsed["error"]["message"], "bad key");
    }

    #[test]
    fn normalize_rebuilds_empty_message_with_fallback() {
        let error = br#"{"error":{"message":"","type":null,"code":"BadRequest"}}"#;
        let result = normalize_error_response(error, http::StatusCode::BAD_REQUEST);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["message"], "Azure returned HTTP 400 Bad Request");
    }

    #[test]
    fn normalize_rebuilds_innererror_only_body_with_fallback() {
        let error = br#"{"error":{"innererror":{"code":"DeploymentNotFound"},"code":"DeploymentNotFound"}}"#;
        let result = normalize_error_response(error, http::StatusCode::NOT_FOUND);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["message"], "Azure returned HTTP 404 Not Found");
        assert_eq!(parsed["error"]["code"], "model_not_found");
        assert!(parsed["error"].get("innererror").is_none());
    }

    #[test]
    fn normalize_rebuilds_null_message_with_fallback() {
        let error = br#"{"error":{"message":null}}"#;
        let result = normalize_error_response(error, http::StatusCode::FORBIDDEN);
        let parsed = assert_envelope(&result);

        assert_eq!(parsed["error"]["message"], "Azure returned HTTP 403 Forbidden");
        assert_eq!(parsed["error"]["type"], "permission_error");
        assert_eq!(parsed["error"]["code"], "permission_denied");
    }
}
