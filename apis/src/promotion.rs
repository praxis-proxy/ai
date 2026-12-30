// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! A shared helper for body-derived data promotion.

use http::HeaderName;
use praxis_filter::{FilterError, builtins::http::payload_processing::config_validation::validate_header_name};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Longest value that may be promoted to a header, metadata key, or filter result.
pub const MAX_PROMOTED_VALUE_LEN: usize = 256;

// -----------------------------------------------------------------------------
// Header Value Safety
// -----------------------------------------------------------------------------

/// Returns `true` if `s` is safe to promote to an HTTP header value.
///
/// Matches `HeaderValue::from_bytes(s.as_bytes())` without allocating a header.
/// This accepts tabs, spaces, visible ASCII, and opaque bytes, and rejects DEL
/// and all other ASCII control bytes.
pub fn is_safe_promoted_value(s: &str) -> bool {
    s.bytes().all(|b| b == b'\t' || (b >= 0x20 && b != 0x7F))
}

/// Returns `true` if `s` is unsafe to promote to headers or metadata.
pub fn contains_control_chars(s: &str) -> bool {
    !is_safe_promoted_value(s)
}

// -----------------------------------------------------------------------------
// is_promotable_value
// -----------------------------------------------------------------------------

/// Returns `true` iff `val` is within the length limit and safe for HTTP header use.
pub fn is_promotable_value(val: &str) -> bool {
    val.len() <= MAX_PROMOTED_VALUE_LEN && is_safe_promoted_value(val)
}

/// Namespaces that classification filters may overwrite when the call
/// site does not pin a single dedicated header.
const AI_FACT_PREFIXES: &[&str] = &["x-praxis-ai-", "x-praxis-responses-"];

/// Dedicated model-identity headers that model rewrite may overwrite.
const MODEL_IDENTITY_HEADERS: &[&str] = &["x-praxis-ai-effective-model", "x-praxis-ai-original-model"];

/// Hop-by-hop, framing, Host, and proxy-auth names that must not be
/// used as promotion-header targets.
///
/// Composes [`crate::http_hop::is_hop_by_hop`] with the names that are
/// transport-controlled but not hop-by-hop: `Host`, `Content-Length`,
/// `Content-Type`, and `Expect`.
pub fn is_transport_controlled_header(name: &str) -> bool {
    is_transport_controlled_header_lowercase(&name.to_ascii_lowercase())
}

/// Like [`is_transport_controlled_header`], but `name` must already be a
/// lowercase HTTP field name, as produced by
/// [`http::HeaderName::as_str`].
///
/// `Content-Type` tells the upstream how to interpret the body and
/// `Expect` governs whether the body is sent at all, so overwriting either
/// corrupts the exchange rather than routing it, exactly as the framing
/// names do.
#[must_use]
pub fn is_transport_controlled_header_lowercase(name: &str) -> bool {
    matches!(name, "content-length" | "content-type" | "expect" | "host") || crate::http_hop::is_hop_by_hop(name)
}

/// Whether `name` is known to carry credentials or provider API keys.
///
/// Shared with inference-fixture sanitization so promotion targets and
/// recorded-header stripping cannot drift.
pub fn is_credential_header(name: &str) -> bool {
    is_credential_header_lowercase(&name.to_ascii_lowercase())
}

/// Like [`is_credential_header`], but `name` must already be lowercase.
fn is_credential_header_lowercase(name: &str) -> bool {
    matches!(
        name,
        "authorization"
            | "proxy-authorization"
            | "cookie"
            | "set-cookie"
            | "www-authenticate"
            | "x-api-key"
            | "api-key"
            | "x-goog-api-key"
            | "x-mcp-authorized"
    )
}

/// Whether `name` is unsafe as a body-derived promotion-header target.
///
/// Blocks transport-controlled names, request credentials (including
/// provider API-key headers), internal `x-praxis-*` headers outside
/// the AI fact namespaces (`x-praxis-ai-*`, `x-praxis-responses-*`),
/// and reserved protocol prefixes (`x-mcp-*`, `x-a2a-*`, `x-ext-*`).
pub fn is_unsafe_promotion_header(name: &str) -> bool {
    is_unsafe_promotion_target(name, &[], AI_FACT_PREFIXES)
}

/// Whether `name` is unsafe as a client-derived model-identity promotion target.
///
/// In addition to transport and credential names, this rejects other
/// Praxis classification and routing facts such as `x-praxis-ai-format`.
pub fn is_unsafe_model_identity_promotion_header(name: &str) -> bool {
    is_unsafe_promotion_target(name, MODEL_IDENTITY_HEADERS, &[])
}

/// Validate syntax and reject unsafe promotion-header targets.
///
/// Allows dedicated AI fact namespaces (`x-praxis-ai-*`,
/// `x-praxis-responses-*`) and custom headers outside reserved
/// prefixes (`x-praxis-*`, `x-mcp-*`, `x-a2a-*`, `x-ext-*`).
///
/// # Errors
///
/// Returns [`FilterError`] when the name is empty, not a valid HTTP
/// header name, or an unsafe promotion target.
pub fn validate_promotion_header(filter: &str, field: &str, name: Option<&str>) -> Result<(), FilterError> {
    validate_header_name(filter, field, name)?;
    reject_unsafe_promotion_target(filter, field, name, &[], AI_FACT_PREFIXES)
}

/// Validate a header that will receive a client-derived model string.
///
/// # Errors
///
/// Returns [`FilterError`] when the name is empty, not a valid HTTP
/// header name, or would overwrite transport, credential, or other
/// Praxis routing state.
pub fn validate_model_identity_promotion_header(
    filter: &str,
    field: &str,
    name: Option<&str>,
) -> Result<(), FilterError> {
    validate_dedicated_promotion_header(filter, field, name, MODEL_IDENTITY_HEADERS)
}

/// Validate a header that may overwrite only `dedicated` internal names.
///
/// Custom headers outside reserved prefixes (`x-praxis-*`, `x-mcp-*`,
/// `x-a2a-*`, `x-ext-*`) remain allowed. Any reserved name not in
/// `dedicated` is rejected.
///
/// Pass an empty `dedicated` slice when the filter has no reserved
/// internal header (for example `model_to_header`'s default `X-Model`).
///
/// # Errors
///
/// Returns [`FilterError`] when the name is empty, not a valid HTTP
/// header name, or an unsafe promotion target.
pub fn validate_dedicated_promotion_header(
    filter: &str,
    field: &str,
    name: Option<&str>,
    dedicated: &[&str],
) -> Result<(), FilterError> {
    validate_header_name(filter, field, name)?;
    reject_unsafe_promotion_target(filter, field, name, dedicated, &[])
}

/// Like [`validate_dedicated_promotion_header`], but also allows names
/// under `owned_prefixes` (e.g. `&["x-mcp-"]` for the MCP filter).
///
/// Use this when the calling filter owns a reserved namespace and needs
/// to accept operator-configured headers within it.
///
/// # Errors
///
/// Returns [`FilterError`] when the name is empty, not a valid HTTP
/// header name, or an unsafe promotion target outside the allowed
/// `dedicated` names and `owned_prefixes`.
pub fn validate_owned_promotion_header(
    filter: &str,
    field: &str,
    name: Option<&str>,
    dedicated: &[&str],
    owned_prefixes: &[&str],
) -> Result<(), FilterError> {
    validate_header_name(filter, field, name)?;
    reject_unsafe_promotion_target(filter, field, name, dedicated, owned_prefixes)
}

/// Validate and parse a dedicated promotion-header target in one step.
///
/// Like [`validate_dedicated_promotion_header`], but for callers that must
/// retain the header at runtime: it parses the name into a [`HeaderName`]
/// once and applies the safety policy to that parsed value, so the syntax
/// is not validated twice. Unlike the `Option`-based validators, `name` is
/// required because the caller wants the resulting header.
///
/// # Errors
///
/// Returns [`FilterError`] when the name is empty, not a valid HTTP header
/// name, or an unsafe promotion target (transport, credential, or internal
/// `x-praxis-*` header outside `dedicated`).
pub fn parse_dedicated_promotion_header(
    filter: &str,
    field: &str,
    name: &str,
    dedicated: &[&str],
) -> Result<HeaderName, FilterError> {
    if name.is_empty() {
        return Err(format!("{filter}: {field} header name must not be empty").into());
    }
    let header = name.parse::<HeaderName>().map_err(|e| -> FilterError {
        format!("{filter}: {field} header name is not a valid HTTP header name: {e}").into()
    })?;
    reject_unsafe_promotion_target(filter, field, Some(header.as_str()), dedicated, &[])?;
    Ok(header)
}

/// Reject two configured promotion fields that resolve to the same header.
///
/// `None` entries are skipped. Comparison is ASCII case-insensitive.
///
/// # Errors
///
/// Returns [`FilterError`] when two named fields share a header.
pub fn reject_duplicate_promotion_fields(filter: &str, fields: &[(&str, Option<&str>)]) -> Result<(), FilterError> {
    let mut seen: Vec<(&str, String)> = Vec::new();
    for &(field, name) in fields {
        let Some(raw) = name else {
            continue;
        };
        let normalized = raw.to_ascii_lowercase();
        if let Some(&(other, _)) = seen.iter().find(|(_, existing)| existing == &normalized) {
            return Err(format!("{filter}: '{field}' and '{other}' must not use the same header name").into());
        }
        seen.push((field, normalized));
    }
    Ok(())
}

/// Whether `name` is unsafe for the given dedicated names and prefixes.
fn is_unsafe_promotion_target(name: &str, dedicated: &[&str], prefixes: &[&str]) -> bool {
    is_unsafe_promotion_target_lowercase(&name.to_ascii_lowercase(), dedicated, prefixes)
}

/// Like [`is_unsafe_promotion_target`], but `name` must already be lowercase.
fn is_unsafe_promotion_target_lowercase(name: &str, dedicated: &[&str], prefixes: &[&str]) -> bool {
    if is_transport_controlled_header_lowercase(name) || is_credential_header_lowercase(name) {
        return true;
    }
    if dedicated.iter().any(|allowed| allowed.eq_ignore_ascii_case(name)) {
        return false;
    }
    if prefixes.iter().any(|prefix| name.starts_with(prefix)) {
        return false;
    }
    name.starts_with("x-praxis-")
        || name.starts_with("x-mcp-")
        || name.starts_with("x-a2a-")
        || name.starts_with("x-ext-")
}

/// Reject a promotion target that would overwrite transport or routing state.
fn reject_unsafe_promotion_target(
    filter: &str,
    field: &str,
    name: Option<&str>,
    dedicated: &[&str],
    prefixes: &[&str],
) -> Result<(), FilterError> {
    let Some(raw) = name else {
        return Ok(());
    };
    let normalized = raw.to_ascii_lowercase();
    if is_unsafe_promotion_target_lowercase(&normalized, dedicated, prefixes) {
        return Err(format!(
            "{filter}: '{field}' must not use transport, credential, or internal header '{normalized}'"
        )
        .into());
    }
    Ok(())
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests")]
mod tests {
    use super::*;

    /// Checks field-value byte acceptance against HTTP's rule in RFC 9110 §5.5.
    #[test]
    fn byte_scan_matches_header_value_parse_for_every_byte() {
        for byte in 0_u8..=255 {
            let Ok(s) = std::str::from_utf8(std::slice::from_ref(&byte)) else {
                continue;
            };
            assert_eq!(
                is_safe_promoted_value(s),
                http::HeaderValue::from_bytes(s.as_bytes()).is_ok(),
                "byte 0x{byte:02x} must classify exactly like HeaderValue::from_bytes"
            );
        }
        for s in ["caf\u{e9}", "\u{1F600}", "mixed caf\u{e9}\ttab", "nul\u{0}"] {
            assert_eq!(
                is_safe_promoted_value(s),
                http::HeaderValue::from_bytes(s.as_bytes()).is_ok(),
                "multi-byte sample {s:?} must classify exactly like HeaderValue::from_bytes"
            );
        }
    }

    #[test]
    fn control_chars_is_the_negation() {
        for s in ["", "gpt-4.1", "tab\there", "cr\r", "del\u{7f}", "nul\u{0}"] {
            assert_eq!(
                contains_control_chars(s),
                !is_safe_promoted_value(s),
                "{s:?} must be unsafe exactly when it is not safe"
            );
        }
    }

    #[test]
    fn accepts_normal_model() {
        assert!(
            is_promotable_value("gpt-4.1"),
            "short ASCII model name should be promotable"
        );
    }

    #[test]
    fn rejects_oversized_value() {
        let long = "x".repeat(257);
        assert!(!is_promotable_value(&long), "257-byte value should be rejected");
    }

    #[test]
    fn accepts_value_at_limit() {
        let exact = "x".repeat(256);
        assert!(is_promotable_value(&exact), "256-byte value should be accepted");
    }

    #[test]
    fn rejects_newline() {
        assert!(!is_promotable_value("bad\nmodel"), "newline should be rejected");
    }

    #[test]
    fn accepts_empty_string() {
        assert!(is_promotable_value(""), "empty string should be accepted");
    }

    #[test]
    fn transport_controlled_headers_are_blocked() {
        for name in [
            "content-length",
            "Content-Length",
            "host",
            "transfer-encoding",
            "proxy-authorization",
            "connection",
        ] {
            assert!(
                is_transport_controlled_header(name),
                "transport header '{name}' should be blocked"
            );
        }
    }

    #[test]
    fn representation_and_expectation_headers_are_transport_controlled() {
        for name in ["content-type", "Content-Type", "expect", "Expect"] {
            assert!(
                is_transport_controlled_header(name),
                "'{name}' governs how or whether the body is sent and must not be a promotion target"
            );
        }
    }

    #[test]
    fn promotion_defaults_are_not_transport_controlled() {
        assert!(
            !is_transport_controlled_header("x-praxis-ai-effective-model"),
            "default promotion header must remain allowed"
        );
    }

    #[test]
    fn unsafe_promotion_blocks_authorization_and_unrelated_internal() {
        for name in ["authorization", "Authorization", "cookie", "x-praxis-route"] {
            assert!(
                is_unsafe_promotion_header(name),
                "promotion header '{name}' should be blocked"
            );
        }
    }

    #[test]
    fn unsafe_promotion_blocks_provider_api_key_headers() {
        for name in ["x-api-key", "X-Api-Key", "api-key", "x-goog-api-key"] {
            assert!(
                is_unsafe_promotion_header(name),
                "credential header '{name}' should be blocked"
            );
        }
    }

    #[test]
    fn unsafe_promotion_blocks_reserved_protocol_headers() {
        for name in [
            "x-mcp-method",
            "x-mcp-session",
            "x-mcp-servername",
            "X-MCP-Method",
            "x-a2a-family",
            "x-a2a-task",
            "X-A2A-Task",
            "x-ext-route",
            "X-Ext-Route",
        ] {
            assert!(
                is_unsafe_promotion_header(name),
                "reserved protocol header '{name}' should be blocked"
            );
        }
    }

    #[test]
    fn unsafe_promotion_allows_ai_fact_namespaces() {
        for name in [
            "x-praxis-ai-effective-model",
            "x-praxis-ai-model",
            "x-praxis-ai-format",
            "x-praxis-responses-mode",
            "x-custom-model",
        ] {
            assert!(
                !is_unsafe_promotion_header(name),
                "promotion header '{name}' should remain allowed"
            );
        }
    }

    #[test]
    fn model_identity_promotion_blocks_cross_purpose_routing_headers() {
        for name in [
            "x-praxis-ai-format",
            "x-praxis-ai-model",
            "x-praxis-ai-stream",
            "x-praxis-responses-mode",
            "x-praxis-route",
        ] {
            assert!(
                is_unsafe_model_identity_promotion_header(name),
                "model-identity promotion must not overwrite '{name}'"
            );
        }
    }

    #[test]
    fn model_identity_promotion_allows_dedicated_and_custom_headers() {
        for name in [
            "x-praxis-ai-effective-model",
            "x-praxis-ai-original-model",
            "x-custom-model",
        ] {
            assert!(
                !is_unsafe_model_identity_promotion_header(name),
                "model-identity promotion header '{name}' should remain allowed"
            );
        }
    }

    #[test]
    fn validate_promotion_header_rejects_authorization() {
        let err = validate_promotion_header("test", "model", Some("authorization")).unwrap_err();
        assert!(
            err.to_string().contains("transport, credential, or internal header"),
            "authorization should be rejected: {err}"
        );
    }

    #[test]
    fn validate_promotion_header_rejects_x_api_key() {
        let err = validate_promotion_header("test", "model", Some("x-api-key")).unwrap_err();
        assert!(
            err.to_string().contains("x-api-key"),
            "x-api-key should be rejected: {err}"
        );
    }

    #[test]
    fn validate_promotion_header_rejects_mcp_prefix() {
        let err = validate_promotion_header("test", "model", Some("x-mcp-method")).unwrap_err();
        assert!(
            err.to_string().contains("x-mcp-method"),
            "x-mcp-* should be rejected: {err}"
        );
    }

    #[test]
    fn validate_promotion_header_rejects_a2a_prefix() {
        let err = validate_promotion_header("test", "format", Some("x-a2a-family")).unwrap_err();
        assert!(
            err.to_string().contains("x-a2a-family"),
            "x-a2a-* should be rejected: {err}"
        );
    }

    #[test]
    fn validate_dedicated_header_rejects_mcp_target() {
        let err = validate_dedicated_promotion_header(
            "anthropic_messages_request",
            "model",
            Some("x-mcp-method"),
            &["x-praxis-ai-model"],
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("x-mcp-method"),
            "x-mcp-* target should be rejected even with an unrelated dedicated header: {err}"
        );
    }

    #[test]
    fn validate_dedicated_header_rejects_a2a_target() {
        let err = validate_dedicated_promotion_header(
            "anthropic_messages_request",
            "format",
            Some("x-a2a-family"),
            &["x-praxis-ai-format"],
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("x-a2a-family"),
            "x-a2a-* target should be rejected even with an unrelated dedicated header: {err}"
        );
    }

    #[test]
    fn validate_dedicated_header_rejects_ext_target() {
        let err = validate_dedicated_promotion_header(
            "test",
            "header",
            Some("x-ext-route"),
            &["x-praxis-ai-model"],
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("x-ext-route"),
            "x-ext-* target should be rejected: {err}"
        );
    }

    #[test]
    fn validate_model_identity_header_rejects_format_routing_fact() {
        let err = validate_model_identity_promotion_header("test", "effective_model", Some("x-praxis-ai-format"))
            .unwrap_err();
        assert!(
            err.to_string().contains("x-praxis-ai-format"),
            "x-praxis-ai-format should be rejected as a model-identity target: {err}"
        );
    }

    #[test]
    fn validate_model_identity_header_accepts_dedicated_default() {
        assert!(
            validate_model_identity_promotion_header("test", "effective_model", Some("x-praxis-ai-effective-model"))
                .is_ok(),
            "dedicated effective-model header should remain allowed"
        );
    }

    #[test]
    fn validate_dedicated_header_rejects_other_ai_facts() {
        let err =
            validate_dedicated_promotion_header("test", "model", Some("x-praxis-ai-format"), &["x-praxis-ai-model"])
                .unwrap_err();
        assert!(
            err.to_string().contains("x-praxis-ai-format"),
            "format routing header should be rejected for a model fact: {err}"
        );
    }

    #[test]
    fn validate_dedicated_header_accepts_its_own_default() {
        assert!(
            validate_dedicated_promotion_header("test", "model", Some("X-Praxis-Ai-Model"), &["x-praxis-ai-model"])
                .is_ok(),
            "dedicated model header should remain allowed case-insensitively"
        );
    }

    #[test]
    fn validate_dedicated_header_with_empty_allowlist_rejects_internal_names() {
        let err = validate_dedicated_promotion_header("test", "header", Some("x-praxis-ai-model"), &[]).unwrap_err();
        assert!(
            err.to_string().contains("x-praxis-ai-model"),
            "empty dedicated allowlist must not overwrite AI facts: {err}"
        );
    }

    #[test]
    fn validate_dedicated_header_with_empty_allowlist_accepts_custom() {
        assert!(
            validate_dedicated_promotion_header("test", "header", Some("X-Model"), &[]).is_ok(),
            "custom non-internal header should remain allowed"
        );
    }

    #[test]
    fn credential_header_classification_matches_fixture_policy() {
        for name in [
            "authorization",
            "Authorization",
            "x-api-key",
            "api-key",
            "x-goog-api-key",
            "x-mcp-authorized",
            "www-authenticate",
        ] {
            assert!(
                is_credential_header(name),
                "credential header '{name}' should be classified"
            );
        }
        assert!(
            !is_credential_header("x-custom-model"),
            "custom headers are not credentials"
        );
    }

    #[test]
    fn transport_controlled_lowercase_requires_normalized_input() {
        assert!(
            is_transport_controlled_header_lowercase("content-length"),
            "lowercase transport names must match without allocating"
        );
        assert!(
            !is_transport_controlled_header_lowercase("Content-Length"),
            "mixed-case input is the caller's responsibility"
        );
        assert!(
            is_transport_controlled_header("Content-Length"),
            "the allocating wrapper must still accept mixed case"
        );
    }

    #[test]
    fn parse_dedicated_header_returns_normalized_header() {
        let header = parse_dedicated_promotion_header("test", "header", "X-Model", &[]).unwrap();
        assert_eq!(
            header.as_str(),
            "x-model",
            "parsed header should be returned in normalized form"
        );
    }

    #[test]
    fn parse_dedicated_header_rejects_empty() {
        let err = parse_dedicated_promotion_header("test", "header", "", &[]).unwrap_err();
        assert!(
            err.to_string().contains("must not be empty"),
            "empty header name should be rejected: {err}"
        );
    }

    #[test]
    fn parse_dedicated_header_rejects_invalid_syntax() {
        let err = parse_dedicated_promotion_header("test", "header", "bad header", &[]).unwrap_err();
        assert!(
            err.to_string().contains("not a valid HTTP header name"),
            "syntactically invalid header name should be rejected: {err}"
        );
    }

    #[test]
    fn parse_dedicated_header_rejects_unsafe_target() {
        let err = parse_dedicated_promotion_header("test", "header", "authorization", &[]).unwrap_err();
        assert!(
            err.to_string().contains("transport, credential, or internal header"),
            "credential header must be rejected as a promotion target: {err}"
        );
    }

    #[test]
    fn parse_dedicated_header_accepts_its_own_dedicated_name() {
        let header =
            parse_dedicated_promotion_header("test", "model", "X-Praxis-Ai-Model", &["x-praxis-ai-model"]).unwrap();
        assert_eq!(
            header.as_str(),
            "x-praxis-ai-model",
            "dedicated internal header should be allowed and normalized"
        );
    }

    #[test]
    fn reject_duplicate_promotion_fields_is_case_insensitive() {
        let err = reject_duplicate_promotion_fields("test", &[("format", Some("x-foo")), ("model", Some("X-Foo"))])
            .unwrap_err();
        assert!(
            err.to_string().contains("same header name"),
            "duplicate promotion fields should be rejected: {err}"
        );
    }

    #[test]
    fn reject_duplicate_promotion_fields_skips_none() {
        assert!(
            reject_duplicate_promotion_fields("test", &[("format", Some("x-foo")), ("model", None)]).is_ok(),
            "disabled fields must not collide with configured names"
        );
    }
}
