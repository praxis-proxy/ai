// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Detection and refusal of Anthropic's server-side auto-mode classifier
//! review.
//!
//! Claude Code asks for the review with the `safeguards` body field paired
//! with a `dangerous-tool-use-*` `anthropic-beta` value, and expects the
//! verdict in the response's `safeguard_results` field. Only Anthropic's API
//! performs the review, so a backend that cannot return `safeguard_results`
//! must refuse the pair rather than accept it and answer without a verdict.
//!
//! The refusal names the field and the beta value and carries a
//! `capability_rejected: beta_header:` token, which Claude Code recognizes and
//! retries without the pair. See
//! <https://code.claude.com/docs/en/llm-gateway-protocol#beta-header-and-body-field-pairs>.
//! Whether the client then classifies actions itself depends on the client:
//! Claude Code 2.1.337 with feature-flag fetching off denies every action that
//! needs the review instead, so operators set `CLAUDE_CODE_AUTO_MODE_SERVER=0`.

use http::HeaderMap;
use praxis_filter::{HttpFilterContext, IterationState};
use serde_json::{Map, Value};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Request body field that asks for the server-side classifier review.
pub(crate) const SAFEGUARDS_FIELD: &str = "safeguards";

/// `anthropic-beta` value prefix that pairs with [`SAFEGUARDS_FIELD`].
const SAFEGUARDS_BETA_PREFIX: &str = "dangerous-tool-use-";

/// The paired `anthropic-beta` value Claude Code currently sends.
///
/// Named in the refusal when the request carried the field without the
/// header, for example on an iterative request that started from a fresh
/// header map.
const SAFEGUARDS_BETA_CURRENT: &str = "dangerous-tool-use-2026-09-03";

/// `anthropic-beta` header name.
const ANTHROPIC_BETA_HEADER: &str = "anthropic-beta";

// -----------------------------------------------------------------------------
// Served Review
// -----------------------------------------------------------------------------

/// Request extension set when `anthropic_classifier_review` takes the review
/// off the request and will return `safeguard_results` itself.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReviewServed;

/// Whether a filter in this pipeline serves the review, so the backend's
/// inability to return `safeguard_results` no longer matters.
pub(crate) fn review_served(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.extensions.get::<ReviewServed>().is_some()
}

// -----------------------------------------------------------------------------
// Detection
// -----------------------------------------------------------------------------

/// Whether the body asks for the classifier review.
///
/// A JSON `null` configures nothing and does not count. Any other value
/// signals intent; the review's owner validates its shape.
pub(crate) fn body_requests_review(body: &Map<String, Value>) -> bool {
    body.get(SAFEGUARDS_FIELD).is_some_and(|value| !value.is_null())
}

/// Whether one `anthropic-beta` token asks for the review.
pub(crate) fn is_review_beta(token: &str) -> bool {
    token.starts_with(SAFEGUARDS_BETA_PREFIX)
}

/// The `dangerous-tool-use-*` value in the request's `anthropic-beta`
/// headers, if any.
pub(crate) fn beta_value(headers: &HeaderMap) -> Option<&str> {
    headers
        .get_all(ANTHROPIC_BETA_HEADER)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(str::trim)
        .find(|token| is_review_beta(token))
}

/// The `dangerous-tool-use-*` value this request carries, including one an
/// iterative step restores from the caller's original request.
///
/// Each transitioned `iterative_request_router` step starts with an empty
/// header map, and `anthropic_messages_protocol` restores the caller's
/// `anthropic-beta` value from [`IterationState`] only when the step carries
/// no `anthropic-beta` header of its own. The original headers count under
/// the same condition, so the check matches what is forwarded.
pub(crate) fn requested_beta<'a>(ctx: &'a HttpFilterContext<'_>) -> Option<&'a str> {
    if ctx.request.headers.contains_key(ANTHROPIC_BETA_HEADER) {
        return beta_value(&ctx.request.headers);
    }
    ctx.extensions
        .get::<IterationState>()
        .and_then(|state| beta_value(&state.original_request.headers))
}

// -----------------------------------------------------------------------------
// Refusal
// -----------------------------------------------------------------------------

/// Client-facing refusal naming the field, the beta value, and the
/// `capability_rejected:` token Claude Code recognizes.
///
/// `beta` is the value the caller sent; [`SAFEGUARDS_BETA_CURRENT`] stands in
/// when the request carried only the body field.
pub(crate) fn rejection_message(beta: Option<&str>) -> String {
    let beta = beta.unwrap_or(SAFEGUARDS_BETA_CURRENT);
    format!(
        "server-side classifier review (the `{SAFEGUARDS_FIELD}` field and the `{beta}` anthropic-beta value) is not \
         supported by the selected backend, which cannot return `safeguard_results`. Send the request without \
         `{SAFEGUARDS_FIELD}` and `{beta}`. In Claude Code, set CLAUDE_CODE_AUTO_MODE_SERVER=0 so auto mode \
         classifies actions with its own model requests. \
         capability_rejected: beta_header:{beta}"
    )
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use serde_json::json;

    use super::*;

    fn object(value: Value) -> Map<String, Value> {
        let Value::Object(map) = value else {
            unreachable!("test bodies are objects")
        };
        map
    }

    #[test]
    fn body_detection_ignores_absent_and_null() {
        assert!(!body_requests_review(&object(json!({"model": "m"}))));
        assert!(!body_requests_review(&object(json!({"safeguards": null}))));
        assert!(body_requests_review(&object(json!({"safeguards": {}}))));
        assert!(body_requests_review(&object(json!({"safeguards": "malformed"}))));
    }

    #[test]
    fn beta_value_found_among_tokens_and_repeated_headers() {
        let mut headers = HeaderMap::new();
        assert_eq!(beta_value(&headers), None);

        headers.append(ANTHROPIC_BETA_HEADER, "effort-2025-11-24".parse().unwrap());
        assert_eq!(beta_value(&headers), None);

        headers.append(
            ANTHROPIC_BETA_HEADER,
            "context-management-2025-06-27, dangerous-tool-use-2026-09-03"
                .parse()
                .unwrap(),
        );
        assert_eq!(beta_value(&headers), Some("dangerous-tool-use-2026-09-03"));
    }

    #[test]
    fn rejection_names_field_beta_and_token() {
        let message = rejection_message(Some("dangerous-tool-use-2027-01-01"));
        assert!(message.contains("`safeguards`"), "{message}");
        assert!(message.contains("`dangerous-tool-use-2027-01-01`"), "{message}");
        assert!(message.contains("safeguard_results"), "{message}");
        assert!(message.contains("CLAUDE_CODE_AUTO_MODE_SERVER=0"), "{message}");
        assert!(
            message.ends_with("capability_rejected: beta_header:dangerous-tool-use-2027-01-01"),
            "{message}"
        );

        let fallback = rejection_message(None);
        assert!(
            fallback.ends_with("capability_rejected: beta_header:dangerous-tool-use-2026-09-03"),
            "{fallback}"
        );
    }
}
