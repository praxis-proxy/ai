// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Shared Anthropic wire response types.

use bytes::Bytes;
use praxis_filter::Rejection;
use serde::Serialize;
use serde_json::{Map, Value};

/// Fallback error body used only if Serde serialization fails.
const ERROR_SERIALIZATION_FALLBACK: &[u8] = br#"{"type":"error","error":{"type":"api_error","message":"failed to serialize error response"},"request_id":null}"#;

/// Error types allowed by the pinned Anthropic `ErrorType` schema.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ErrorType {
    /// Wire value: `invalid_request_error`.
    InvalidRequest,
    /// Wire value: `authentication_error`.
    Authentication,
    /// Wire value: `permission_error`.
    Permission,
    /// Wire value: `not_found_error`.
    NotFound,
    /// Wire value: `rate_limit_error`.
    RateLimit,
    /// Wire value: `timeout_error`.
    Timeout,
    /// Wire value: `overloaded_error`.
    Overloaded,
    /// Wire value: `api_error`.
    Api,
    /// Wire value: `billing_error`.
    Billing,
}

impl ErrorType {
    /// Map the error type to its Anthropic wire representation.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request_error",
            Self::Authentication => "authentication_error",
            Self::Permission => "permission_error",
            Self::NotFound => "not_found_error",
            Self::RateLimit => "rate_limit_error",
            Self::Timeout => "timeout_error",
            Self::Overloaded => "overloaded_error",
            Self::Api => "api_error",
            Self::Billing => "billing_error",
        }
    }

    /// Map an HTTP status to the nearest pinned Anthropic error type.
    ///
    /// Status-specific names such as `conflict_error` and `request_too_large`
    /// are not part of the pinned Anthropic schema and therefore use the
    /// generic invalid-request category.
    pub(crate) const fn from_status(status: u16) -> Self {
        match status {
            401 => Self::Authentication,
            402 => Self::Billing,
            403 => Self::Permission,
            404 => Self::NotFound,
            429 => Self::RateLimit,
            504 => Self::Timeout,
            529 => Self::Overloaded,
            500..=599 => Self::Api,
            _ => Self::InvalidRequest,
        }
    }

    /// Parse a pinned Anthropic error type, rejecting future or provider-specific values.
    pub(crate) fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "invalid_request_error" => Self::InvalidRequest,
            "authentication_error" => Self::Authentication,
            "permission_error" => Self::Permission,
            "not_found_error" => Self::NotFound,
            "rate_limit_error" => Self::RateLimit,
            "timeout_error" => Self::Timeout,
            "overloaded_error" => Self::Overloaded,
            "api_error" => Self::Api,
            "billing_error" => Self::Billing,
            _ => return None,
        })
    }
}

/// Return whether an Anthropic tool-use identifier satisfies the wire schema.
pub(crate) fn is_valid_tool_use_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

/// Complete Anthropic Messages response.
#[derive(Serialize)]
pub(crate) struct MessageResponse<'a> {
    /// Ordered response content blocks.
    pub content: Vec<ContentBlock<'a>>,
    /// Container information, when available.
    pub container: Option<Value>,
    /// Message identifier.
    pub id: String,
    /// Model that generated the response.
    pub model: &'a str,
    /// Message author role.
    pub role: &'static str,
    /// Extended stop information, when available.
    pub stop_details: Option<Value>,
    /// Reason generation stopped.
    pub stop_reason: String,
    /// Matched stop sequence, when available.
    pub stop_sequence: Option<&'a str>,
    /// Response discriminator.
    pub r#type: &'static str,
    /// Token and service usage.
    pub usage: MessageUsage,
}

/// Anthropic response content block.
#[derive(Serialize)]
#[serde(rename_all = "snake_case", tag = "type")]
pub(crate) enum ContentBlock<'a> {
    /// Extended-thinking output.
    ///
    /// Surfaces upstream reasoning translated from a Chat Completions
    /// `reasoning`/`reasoning_content` field. The upstream protocol carries no
    /// Anthropic signature, so `signature` is empty: the block preserves the
    /// reasoning the backend produced and billed, but it cannot be replayed to
    /// a native Anthropic API, whose signature verification would reject it.
    Thinking {
        /// Opaque signing payload. Always empty for translated reasoning.
        signature: &'a str,
        /// The reasoning text.
        thinking: &'a str,
    },
    /// Assistant-generated text.
    Text {
        /// Source citations, when available.
        citations: Option<Value>,
        /// Generated text.
        text: &'a str,
    },
    /// Assistant-requested tool invocation.
    ToolUse {
        /// Execution context that produced the tool call.
        caller: DirectCaller,
        /// Tool call identifier.
        id: &'a str,
        /// Parsed tool arguments.
        input: Map<String, Value>,
        /// Tool name.
        name: &'a str,
    },
}

impl<'a> ContentBlock<'a> {
    /// Create an extended-thinking block from translated upstream reasoning.
    ///
    /// The signature is empty: the Chat Completions protocol a translated
    /// thinking block came from has nothing to sign with.
    pub(crate) fn thinking(thinking: &'a str) -> Self {
        Self::Thinking {
            signature: "",
            thinking,
        }
    }

    /// Create an assistant-generated text block.
    pub(crate) fn text(text: &'a str) -> Self {
        Self::Text { citations: None, text }
    }

    /// Create a directly requested tool-use block.
    pub(crate) fn tool_use(id: &'a str, input: Map<String, Value>, name: &'a str) -> Self {
        Self::ToolUse {
            caller: DirectCaller::new(),
            id,
            input,
            name,
        }
    }
}

/// Direct tool invocation caller.
#[derive(Serialize)]
pub(crate) struct DirectCaller {
    /// Caller discriminator.
    r#type: &'static str,
}

impl DirectCaller {
    /// Create a direct invocation caller.
    pub(crate) fn new() -> Self {
        Self { r#type: "direct" }
    }
}

/// Prompt-cache counters read from Chat Completions `prompt_tokens_details`.
///
/// `cached_tokens` is the cache-read count; `cache_write_tokens` is the
/// cache-write count that translators such as Bedrock Converse report. Both
/// are subsets of Chat Completions `prompt_tokens`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct CacheTokens {
    /// Tokens read from the prompt cache (`cached_tokens`).
    pub read: Option<u64>,
    /// Tokens written to the prompt cache (`cache_write_tokens`).
    pub write: Option<u64>,
}

impl CacheTokens {
    /// Read both cache counters from a Chat Completions `usage` object.
    pub(crate) fn from_usage(usage: &Value) -> Self {
        let details = usage.get("prompt_tokens_details");
        let counter = |key: &str| details.and_then(|d| d.get(key)).and_then(Value::as_u64);
        Self {
            read: counter("cached_tokens"),
            write: counter("cache_write_tokens"),
        }
    }

    /// Replace a counter reported by an earlier event and absent now with an
    /// explicit zero.
    ///
    /// SDK accumulation treats an omitted delta count as "the `message_start`
    /// value survives", so null would leave a stale opening count in the
    /// client's final message.
    pub(crate) fn zero_cleared(self, earlier: Self) -> Self {
        Self {
            read: self.read.or_else(|| earlier.read.map(|_| 0)),
            write: self.write.or_else(|| earlier.write.map(|_| 0)),
        }
    }
}

/// Derive Anthropic non-cached input tokens from Chat Completions counts.
///
/// Anthropic's `input_tokens` excludes cache reads and cache writes (they are
/// reported separately via `cache_read_input_tokens` and
/// `cache_creation_input_tokens`), whereas Chat Completions' `prompt_tokens`
/// includes them. The subtraction saturates so cache counts larger than the
/// prompt count cannot underflow.
pub(crate) fn non_cached_input_tokens(prompt_tokens: Option<u64>, cache: CacheTokens) -> Option<u64> {
    prompt_tokens.map(|pt| {
        pt.saturating_sub(cache.read.unwrap_or(0))
            .saturating_sub(cache.write.unwrap_or(0))
    })
}

/// Complete Anthropic Messages usage object.
#[derive(Serialize)]
pub(crate) struct MessageUsage {
    /// Cache creation details, when available.
    pub cache_creation: Option<Value>,
    /// Tokens used to create cache entries.
    pub cache_creation_input_tokens: Option<u64>,
    /// Tokens read from cache.
    pub cache_read_input_tokens: Option<u64>,
    /// Inference geography, when reported.
    pub inference_geo: Option<String>,
    /// Non-cached input tokens.
    pub input_tokens: u64,
    /// Generated output tokens.
    pub output_tokens: u64,
    /// Breakdown of output tokens by category, when available.
    pub output_tokens_details: Option<Value>,
    /// Server tool usage, when reported.
    pub server_tool_use: Option<Value>,
    /// Service tier, when reported.
    pub service_tier: Option<String>,
}

impl MessageUsage {
    /// Create usage from token values available in Chat Completions.
    pub(crate) fn new(input_tokens: u64, output_tokens: u64, cache: CacheTokens) -> Self {
        Self {
            cache_creation: None,
            cache_creation_input_tokens: cache.write,
            cache_read_input_tokens: cache.read,
            inference_geo: None,
            input_tokens,
            output_tokens,
            output_tokens_details: None,
            server_tool_use: None,
            service_tier: None,
        }
    }
}

/// Anthropic terminal streaming delta usage object.
#[derive(Serialize)]
pub(crate) struct MessageDeltaUsage {
    /// Tokens used to create cache entries.
    pub cache_creation_input_tokens: Option<u64>,
    /// Tokens read from cache.
    pub cache_read_input_tokens: Option<u64>,
    /// Input tokens, when reported in the terminal delta.
    pub input_tokens: Option<u64>,
    /// Cumulative generated output tokens.
    pub output_tokens: u64,
    /// Breakdown of output tokens by category, when available.
    pub output_tokens_details: Option<Value>,
    /// Server tool usage, when reported.
    pub server_tool_use: Option<Value>,
}

impl MessageDeltaUsage {
    /// Create terminal delta usage with token counts.
    pub(crate) fn new(output_tokens: u64, input_tokens: Option<u64>, cache: CacheTokens) -> Self {
        Self {
            cache_creation_input_tokens: cache.write,
            cache_read_input_tokens: cache.read,
            input_tokens,
            output_tokens,
            output_tokens_details: None,
            server_tool_use: None,
        }
    }
}

/// Anthropic error response envelope.
#[derive(Serialize)]
struct ErrorResponse<'a> {
    /// Structured error details.
    error: ErrorDetail<'a>,
    /// Anthropic request identifier, when supplied upstream.
    request_id: Option<&'a str>,
    /// Top-level response discriminator.
    r#type: &'static str,
}

/// Anthropic structured error details.
#[derive(Serialize)]
struct ErrorDetail<'a> {
    /// Human-readable diagnostic.
    message: &'a str,
    /// Anthropic error category.
    r#type: &'static str,
}

/// Serialize a schema-complete Anthropic error response.
pub(crate) fn error_body(error_type: ErrorType, message: &str, request_id: Option<&str>) -> Vec<u8> {
    serde_json::to_vec(&ErrorResponse {
        error: ErrorDetail {
            message,
            r#type: error_type.as_str(),
        },
        request_id,
        r#type: "error",
    })
    .unwrap_or_else(|_| ERROR_SERIALIZATION_FALLBACK.to_vec())
}

/// Build a schema-complete Anthropic error rejection with an explicit status.
pub(crate) fn error_rejection(status: u16, error_type: ErrorType, message: &str) -> Rejection {
    Rejection::status(status)
        .with_header("content-type", "application/json")
        .with_body(Bytes::from(error_body(error_type, message, None)))
}

/// Build a schema-complete Anthropic invalid-request rejection.
pub(crate) fn invalid_request_rejection(message: &str) -> Rejection {
    error_rejection(400, ErrorType::InvalidRequest, message)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use serde_json::Value;

    use super::*;

    #[test]
    fn error_body_is_schema_complete_and_json_safe() {
        let body = error_body(ErrorType::InvalidRequest, "bad \"model\"\nvalue", None);
        let parsed: Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(parsed["type"], "error");
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["message"], "bad \"model\"\nvalue");
        assert!(parsed.get("request_id").is_some());
        assert!(parsed["request_id"].is_null());
    }

    #[test]
    fn error_body_preserves_request_id() {
        let body = error_body(ErrorType::RateLimit, "rate limited", Some("req_01"));
        let parsed: Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(parsed["request_id"], "req_01");
    }

    #[test]
    fn invalid_request_rejection_uses_error_envelope() {
        let rejection = invalid_request_rejection("bad request");
        let parsed: Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();

        assert_eq!(rejection.status, 400);
        assert_eq!(parsed["type"], "error");
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["message"], "bad request");
        assert!(parsed["request_id"].is_null());
    }
}
