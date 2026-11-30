// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Preserve Response `created_at` JSON tokens across buffered store decode.
//!
//! Default `serde_json` parses non-integers as `f64`, so a provider spelling
//! such as `1719900000.999999999` becomes `1719900001` before
//! [`super::build_record`] runs. The helpers here keep the raw token for the
//! store index and for public GET serialization without enabling workspace-wide
//! `arbitrary_precision` (which turns numbers into maps and breaks other
//! visitors).

use serde_json::Value;

use crate::store::ResponseRecord;

/// Store-only key holding the provider `created_at` JSON token.
///
/// Stripped before public GET, matching `_praxis_file_search_citation_files`.
pub(crate) const CREATED_AT_TOKEN_KEY: &str = "_praxis_created_at_token";

/// Largest absolute Unix-seconds magnitude accepted from a JSON number token.
///
/// Stays inside the exact-integer range of `f64` (2^53 − 1).
const MAX_UNIX_SECS: i64 = 9_007_199_254_740_991;

/// Whole-second Unix index from a Response `created_at` JSON number in a
/// decoded [`Value`].
///
/// Prefer an exact integer parse, then truncate the number's Display form
/// toward zero. High-precision provider spellings that `f64` already rounded
/// must be recovered from the raw body via
/// [`extract_top_level_created_at_token`] instead.
pub(crate) fn created_at_unix_secs(value: &Value) -> Option<i64> {
    let number = value.as_number()?;
    if let Some(secs) = number.as_i64() {
        return Some(secs);
    }
    unix_secs_from_json_number_token(&number.to_string())
}

/// Truncate a JSON number token toward zero into a bounded Unix-seconds index.
pub(crate) fn unix_secs_from_json_number_token(token: &str) -> Option<i64> {
    if is_non_finite_json_number_token(token) {
        return None;
    }
    if token.as_bytes().iter().any(|byte| matches!(byte, b'e' | b'E')) {
        return unix_secs_from_scientific_token(token);
    }
    unix_secs_from_decimal_token(token)
}

/// Borrow the top-level `"created_at"` number token from a JSON object body.
#[expect(
    clippy::too_many_lines,
    reason = "top-level object scan keeps key/value ranges local"
)]
pub(crate) fn extract_top_level_created_at_token(bytes: &[u8]) -> Option<&str> {
    let mut cursor = skip_json_whitespace(bytes, 0);
    if bytes.get(cursor) != Some(&b'{') {
        return None;
    }
    cursor = skip_json_whitespace(bytes, cursor + 1);
    if bytes.get(cursor) == Some(&b'}') {
        return None;
    }
    loop {
        let key_start = cursor;
        let key_end = scan_json_string(bytes, cursor).ok()?;
        let key_bytes = bytes.get(key_start..key_end)?;
        let is_created_at = serde_json::from_slice::<String>(key_bytes).ok()?.as_str() == "created_at";
        cursor = skip_json_whitespace(bytes, key_end);
        if bytes.get(cursor) != Some(&b':') {
            return None;
        }
        let value_start = skip_json_whitespace(bytes, cursor + 1);
        let value_end = scan_json_value(bytes, value_start).ok()?;
        if is_created_at {
            let token = bytes.get(value_start..value_end)?;
            if token
                .first()
                .is_some_and(|byte| byte.is_ascii_digit() || *byte == b'-' || *byte == b'+')
            {
                return std::str::from_utf8(token).ok();
            }
            return None;
        }
        cursor = skip_json_whitespace(bytes, value_end);
        if bytes.get(cursor) != Some(&b',') {
            return None;
        }
        cursor = skip_json_whitespace(bytes, cursor + 1);
    }
}

/// Remove any upstream/store-private `created_at` token key.
pub(crate) fn strip_created_at_token_key(response_object: &mut Value) {
    if let Some(object) = response_object.as_object_mut() {
        object.remove(CREATED_AT_TOKEN_KEY);
    }
}

/// Override the store index from `token` and retain it for public GET when needed.
///
/// The private token is stored only when default `f64` decode would change the
/// provider spelling (for example `1719900000.999999999` → `1719900001`).
/// Any pre-existing private key is stripped first so upstream cannot forge GET
/// spelling.
pub(crate) fn apply_raw_created_at_token(record: &mut ResponseRecord, token: &str) -> bool {
    let Some(secs) = unix_secs_from_json_number_token(token) else {
        return false;
    };
    strip_created_at_token_key(&mut record.response_object);
    record.created_at = secs;
    let decoded_spelling = record
        .response_object
        .get("created_at")
        .and_then(Value::as_number)
        .map(ToString::to_string);
    if decoded_spelling.as_deref() == Some(token) {
        return true;
    }
    let Some(object) = record.response_object.as_object_mut() else {
        return false;
    };
    object.insert(CREATED_AT_TOKEN_KEY.to_owned(), Value::String(token.to_owned()));
    true
}

/// Serialize a stored response object for public GET, restoring the raw token.
pub(crate) fn render_stored_response_json(mut response_object: Value) -> Vec<u8> {
    let token = response_object
        .as_object_mut()
        .and_then(|object| object.remove(CREATED_AT_TOKEN_KEY))
        .and_then(|value| match value {
            Value::String(token) => Some(token),
            _ => None,
        })
        .filter(|token| unix_secs_from_json_number_token(token).is_some());
    let body = serde_json::to_vec(&response_object).unwrap_or_default();
    match token {
        Some(token) => replace_top_level_created_at_number(&body, &token).unwrap_or(body),
        None => body,
    }
}

/// Whether `token` is a non-finite JSON number literal.
fn is_non_finite_json_number_token(token: &str) -> bool {
    token.eq_ignore_ascii_case("nan")
        || token.eq_ignore_ascii_case("infinity")
        || token.eq_ignore_ascii_case("+infinity")
        || token.eq_ignore_ascii_case("-infinity")
}

/// Whole-second index from a scientific-notation JSON number token.
fn unix_secs_from_scientific_token(token: &str) -> Option<i64> {
    let float: f64 = token.parse().ok()?;
    if !float.is_finite() {
        return None;
    }
    let truncated = float.trunc();
    #[expect(
        clippy::cast_precision_loss,
        reason = "MAX_UNIX_SECS is within the exact f64 integer range"
    )]
    let max = MAX_UNIX_SECS as f64;
    if !(-max..=max).contains(&truncated) {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "truncated float is range-checked into exact i64 whole seconds"
    )]
    Some(truncated as i64)
}

/// Whole-second index from a plain decimal JSON number token.
fn unix_secs_from_decimal_token(token: &str) -> Option<i64> {
    let (negative, digits) = match token.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, token.strip_prefix('+').unwrap_or(token)),
    };
    let int_digits = digits.split('.').next()?;
    if int_digits.is_empty() {
        return Some(0);
    }
    let magnitude: i64 = int_digits.parse().ok()?;
    let secs = if negative { magnitude.checked_neg()? } else { magnitude };
    (-MAX_UNIX_SECS..=MAX_UNIX_SECS).contains(&secs).then_some(secs)
}

/// Replace the top-level `"created_at"` number with `token`.
fn replace_top_level_created_at_number(body: &[u8], token: &str) -> Option<Vec<u8>> {
    let (value_start, value_end) = top_level_created_at_value_range(body)?;
    let mut out = Vec::with_capacity(body.len() - (value_end - value_start) + token.len());
    out.extend_from_slice(body.get(..value_start)?);
    out.extend_from_slice(token.as_bytes());
    out.extend_from_slice(body.get(value_end..)?);
    Some(out)
}

/// Byte range of the top-level `created_at` number value, if present.
fn top_level_created_at_value_range(bytes: &[u8]) -> Option<(usize, usize)> {
    let mut cursor = skip_json_whitespace(bytes, 0);
    if bytes.get(cursor) != Some(&b'{') {
        return None;
    }
    cursor = skip_json_whitespace(bytes, cursor + 1);
    if bytes.get(cursor) == Some(&b'}') {
        return None;
    }
    loop {
        let key_start = cursor;
        let key_end = scan_json_string(bytes, cursor).ok()?;
        let key_bytes = bytes.get(key_start..key_end)?;
        let is_created_at = serde_json::from_slice::<String>(key_bytes).ok()?.as_str() == "created_at";
        cursor = skip_json_whitespace(bytes, key_end);
        if bytes.get(cursor) != Some(&b':') {
            return None;
        }
        let value_start = skip_json_whitespace(bytes, cursor + 1);
        let value_end = scan_json_value(bytes, value_start).ok()?;
        if is_created_at {
            return Some((value_start, value_end));
        }
        cursor = skip_json_whitespace(bytes, value_end);
        if bytes.get(cursor) != Some(&b',') {
            return None;
        }
        cursor = skip_json_whitespace(bytes, cursor + 1);
    }
}

/// Skip JSON whitespace from `cursor`.
fn skip_json_whitespace(body: &[u8], mut cursor: usize) -> usize {
    while body.get(cursor).is_some_and(u8::is_ascii_whitespace) {
        cursor += 1;
    }
    cursor
}

/// Return the exclusive end of a JSON string.
fn scan_json_string(body: &[u8], start: usize) -> Result<usize, &'static str> {
    if body.get(start) != Some(&b'"') {
        return Err("expected a JSON string");
    }
    let mut cursor = start + 1;
    let mut escaped = false;
    while let Some(byte) = body.get(cursor).copied() {
        cursor += 1;
        if escaped {
            escaped = false;
        } else if byte == b'\\' {
            escaped = true;
        } else if byte == b'"' {
            return Ok(cursor);
        }
    }
    Err("unterminated JSON string")
}

/// Return the exclusive end of one JSON value.
#[expect(clippy::too_many_lines, reason = "scanner handles nested JSON delimiters explicitly")]
fn scan_json_value(body: &[u8], start: usize) -> Result<usize, &'static str> {
    match body.get(start).copied() {
        Some(b'"') => scan_json_string(body, start),
        Some(b'{' | b'[') => {
            let opening = body.get(start).copied().ok_or("missing JSON value")?;
            let closing = if opening == b'{' { b'}' } else { b']' };
            let mut cursor = start + 1;
            let mut depth = 1_usize;
            while cursor < body.len() {
                match body.get(cursor).copied().ok_or("unterminated JSON value")? {
                    b'"' => cursor = scan_json_string(body, cursor)?,
                    b'{' | b'[' => {
                        depth += 1;
                        cursor += 1;
                    },
                    b'}' | b']' => {
                        depth = depth.checked_sub(1).ok_or("unbalanced JSON value")?;
                        cursor += 1;
                        if depth == 0 {
                            if body.get(cursor - 1).copied() != Some(closing) {
                                return Err("mismatched JSON delimiters");
                            }
                            return Ok(cursor);
                        }
                    },
                    _ => cursor += 1,
                }
            }
            Err("unterminated JSON value")
        },
        Some(_) => {
            let mut cursor = start;
            while let Some(byte) = body.get(cursor) {
                if matches!(byte, b',' | b'}' | b']') || byte.is_ascii_whitespace() {
                    break;
                }
                cursor += 1;
            }
            (cursor > start).then_some(cursor).ok_or("empty JSON value")
        },
        None => Err("missing JSON value"),
    }
}
