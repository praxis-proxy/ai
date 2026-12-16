// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! The one OpenAI Chat Completions error envelope.
//!
//! Every translator that produces OpenAI errors serializes through
//! [`build_error_body`] and classifies upstream failures through
//! [`error_mapping_for_status`], so a client error handler written against
//! one surface works unchanged against all of them.
//!
//! The member set is exactly the pinned Chat Completions error contract
//! (`docs/conformance/specs/openai-openapi.yaml`, schema `Error` under
//! `ErrorResponse`): `message`, `type`, `param: null`, `code`. `param` is
//! always present and always null because no translator currently derives a
//! offending-parameter name from an upstream failure.

use http::StatusCode;
use serde::Serialize;

/// Hardcoded envelope used if serialization ever fails.
///
/// `serde_json` cannot fail on a value built from `&str` slices, but the
/// fallback guarantees a schema-valid body regardless.
const FALLBACK_BODY: &[u8] =
    br#"{"error":{"message":"internal error","type":"server_error","param":null,"code":"internal_error"}}"#;

/// The shared error envelope, borrowing its fields so serialization makes no
/// intermediate copies of the message or codes.
#[derive(Serialize)]
struct Envelope<'a> {
    /// The single member: the error object.
    error: Body<'a>,
}

/// The error member set required by the pinned Chat Completions contract.
#[derive(Serialize)]
struct Body<'a> {
    /// Human-readable error message.
    message: &'a str,
    /// OpenAI error category.
    #[serde(rename = "type")]
    error_type: &'a str,
    /// Request parameter implicated in the error; no translator derives one.
    param: Option<&'a str>,
    /// Machine-readable error code.
    code: &'a str,
}

/// Serialize the one OpenAI Chat Completions error envelope.
///
/// The member set is exactly `{message, type, param, code}`; `param` is always
/// null. Falls back to a hardcoded valid body if serialization ever fails.
pub(crate) fn build_error_body(message: &str, error_type: &str, code: &str) -> Vec<u8> {
    serde_json::to_vec(&Envelope {
        error: Body {
            message,
            error_type,
            param: None,
            code,
        },
    })
    .unwrap_or_else(|_| FALLBACK_BODY.to_vec())
}

/// The single status -> (`error.type`, `error.code`) mapping shared by every
/// translator that produces OpenAI errors.
///
/// Base is the Bedrock HTTP-status table, extended with the 401/403/404/413/422
/// rows merged from Vertex and the fatal formatter conventions. Upstream
/// message text is preserved verbatim by the callers, so provider detail stays
/// visible even though provider-semantic codes do not survive.
///
/// | HTTP | `error.type`         | `error.code`           |
/// |------|----------------------|------------------------|
/// | 400  | `invalid_request_error` | `invalid_request`   |
/// | 401  | `authentication_error`  | `authentication_error` |
/// | 403  | `permission_error`      | `permission_denied` |
/// | 404  | `invalid_request_error` | `model_not_found`   |
/// | 408  | `server_error`          | `timeout`           |
/// | 413  | `invalid_request_error` | `request_too_large` |
/// | 422  | `invalid_request_error` | `invalid_request`   |
/// | 424  | `server_error`          | `model_error`       |
/// | 429  | `rate_limit_error`      | `rate_limit_exceeded` |
/// | 500  | `server_error`          | `internal_error`    |
/// | 503  | `server_error`          | `service_unavailable` |
/// | other 4xx | `invalid_request_error` | `invalid_request` |
/// | other 5xx | `server_error`          | `internal_error`   |
pub(crate) fn error_mapping_for_status(status: StatusCode) -> (&'static str, &'static str) {
    match status.as_u16() {
        400 | 422 => ("invalid_request_error", "invalid_request"),
        401 => ("authentication_error", "authentication_error"),
        403 => ("permission_error", "permission_denied"),
        404 => ("invalid_request_error", "model_not_found"),
        408 => ("server_error", "timeout"),
        413 => ("invalid_request_error", "request_too_large"),
        424 => ("server_error", "model_error"),
        429 => ("rate_limit_error", "rate_limit_exceeded"),
        500 => ("server_error", "internal_error"),
        503 => ("server_error", "service_unavailable"),
        // All other 4xx → invalid_request_error, everything else → server_error.
        s if (400..500).contains(&s) => ("invalid_request_error", "invalid_request"),
        _ => ("server_error", "internal_error"),
    }
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use serde_json::Value;

    use super::*;

    #[test]
    fn member_set_is_exactly_message_type_param_code() {
        let body = build_error_body("bad model", "invalid_request_error", "model_not_found");
        let parsed: Value = serde_json::from_slice(&body).unwrap();

        let root = parsed.as_object().unwrap();
        assert_eq!(root.len(), 1, "the top level must carry only error, got: {body:?}");
        let error = parsed["error"].as_object().unwrap();
        let mut members: Vec<_> = error.keys().collect();
        members.sort();
        assert_eq!(
            members,
            ["code", "message", "param", "type"],
            "the error member set is the pinned contract, got: {body:?}"
        );
    }

    #[test]
    fn param_is_present_and_null() {
        let body = build_error_body("msg", "server_error", "internal_error");
        let parsed: Value = serde_json::from_slice(&body).unwrap();

        let error = parsed["error"].as_object().unwrap();
        assert!(
            error.contains_key("param"),
            "param must be present, not missing, got: {body:?}"
        );
        assert!(parsed["error"]["param"].is_null());
    }

    #[test]
    fn values_are_carried_verbatim() {
        let body = build_error_body("the message", "the_type", "the_code");
        let parsed: Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(parsed["error"]["message"], "the message");
        assert_eq!(parsed["error"]["type"], "the_type");
        assert_eq!(parsed["error"]["code"], "the_code");
    }

    #[test]
    fn escapes_special_characters() {
        let body = build_error_body(
            "bad \"model\"\nnewline\ttab\\slash",
            "invalid_request_error",
            "invalid_request",
        );
        let parsed: Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(parsed["error"]["message"], "bad \"model\"\nnewline\ttab\\slash");
    }

    #[test]
    fn preserves_unicode_verbatim() {
        let body = build_error_body(
            "Connection to サーバー failed 🔥 (مرحبا)",
            "server_error",
            "internal_error",
        );
        let parsed: Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(parsed["error"]["message"], "Connection to サーバー failed 🔥 (مرحبا)");
        assert!(std::str::from_utf8(&body).is_ok());
    }

    #[test]
    fn fallback_body_is_a_valid_envelope() {
        // Serialization of string-only values cannot fail, so the fallback is
        // asserted directly: it must stay a schema-conformant envelope.
        let parsed: Value = serde_json::from_slice(FALLBACK_BODY).unwrap();
        let error = parsed["error"].as_object().unwrap();
        let mut members: Vec<_> = error.keys().collect();
        members.sort();
        assert_eq!(members, ["code", "message", "param", "type"]);
        assert_eq!(parsed["error"]["message"], "internal error");
        assert_eq!(parsed["error"]["type"], "server_error");
        assert!(parsed["error"]["param"].is_null());
        assert_eq!(parsed["error"]["code"], "internal_error");
    }

    #[test]
    fn status_table_covers_every_documented_row() {
        let cases = [
            (400_u16, "invalid_request_error", "invalid_request"),
            (401, "authentication_error", "authentication_error"),
            (403, "permission_error", "permission_denied"),
            (404, "invalid_request_error", "model_not_found"),
            (408, "server_error", "timeout"),
            (413, "invalid_request_error", "request_too_large"),
            (422, "invalid_request_error", "invalid_request"),
            (424, "server_error", "model_error"),
            (429, "rate_limit_error", "rate_limit_exceeded"),
            (500, "server_error", "internal_error"),
            (503, "server_error", "service_unavailable"),
        ];

        for (status, expected_type, expected_code) in cases {
            let (actual_type, actual_code) = error_mapping_for_status(StatusCode::from_u16(status).unwrap());
            assert_eq!(actual_type, expected_type, "type mapping for {status}");
            assert_eq!(actual_code, expected_code, "code mapping for {status}");
        }
    }

    #[test]
    fn boundary_statuses_hit_the_catch_all_rows() {
        // 399 is neither a client nor a server error and falls to the
        // server-error catch-all, matching the previous per-surface behavior.
        let (error_type, code) = error_mapping_for_status(StatusCode::from_u16(399).unwrap());
        assert_eq!((error_type, code), ("server_error", "internal_error"));

        for status in [418_u16, 451] {
            let (error_type, code) = error_mapping_for_status(StatusCode::from_u16(status).unwrap());
            assert_eq!(
                (error_type, code),
                ("invalid_request_error", "invalid_request"),
                "uncatalogued 4xx {status} must hit the client-error catch-all"
            );
        }

        let (error_type, code) = error_mapping_for_status(StatusCode::from_u16(599).unwrap());
        assert_eq!(
            (error_type, code),
            ("server_error", "internal_error"),
            "uncatalogued 5xx must hit the server-error catch-all"
        );
    }
}
