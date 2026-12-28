// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Bounded, lossless-for-supported-text `chat-text-v1` serialization.

use serde_json::Value;

use crate::inference::complexity_policy::NotAttemptedReason;

/// Classifier-text cap, independent of Core's HTTP body admission ceiling.
const MAX_BYTES: usize = 16_384;

/// Bound synchronous JSON parsing before constructing the object tree.
/// This leaves room for JSON escaping and envelope fields around supported text.
pub(super) const MAX_BODY_BYTES: usize = 128 * 1024;

/// Extract the whole supported conversation without silently dropping content.
pub(super) fn extract(raw: &[u8]) -> Result<String, NotAttemptedReason> {
    if raw.len() > MAX_BODY_BYTES {
        return Err(NotAttemptedReason::InputLimit);
    }
    let object =
        praxis_ai_apis::model_field::parse_object(raw).map_err(|_invalid_json| NotAttemptedReason::UnsupportedInput)?;
    if object.contains_key("tools") || object.contains_key("functions") {
        return Err(NotAttemptedReason::UnsupportedInput);
    }
    let messages = object
        .get("messages")
        .and_then(Value::as_array)
        .filter(|v| !v.is_empty())
        .ok_or(NotAttemptedReason::UnsupportedInput)?;
    let bare =
        messages.len() == 1 && messages.first().and_then(|m| m.get("role")).and_then(Value::as_str) == Some("user");
    let mut output = String::new();
    if !messages.iter().any(has_text) {
        return Err(NotAttemptedReason::UnsupportedInput);
    }
    for message in messages {
        append_message(&mut output, message, bare)?;
    }
    if bare {
        let leading = output.len() - output.trim_start().len();
        output.truncate(output.trim_end().len());
        drop(output.drain(..leading));
    }
    Ok(output)
}

/// Append one supported message, bounding allocation before every append.
fn append_message(output: &mut String, message: &Value, bare: bool) -> Result<(), NotAttemptedReason> {
    if message.as_object().is_none_or(|object| {
        object
            .keys()
            .any(|key| !matches!(key.as_str(), "role" | "content" | "name"))
    }) {
        return Err(NotAttemptedReason::UnsupportedInput);
    }
    if message.get("name").is_some_and(|name| !name.is_string()) {
        return Err(NotAttemptedReason::UnsupportedInput);
    }
    let role = message
        .get("role")
        .and_then(Value::as_str)
        .filter(|r| matches!(*r, "system" | "developer" | "user" | "assistant"))
        .ok_or(NotAttemptedReason::UnsupportedInput)?;
    if !output.is_empty() {
        append(output, "\n\n")?;
    }
    if !bare {
        append(output, role)?;
        append(output, ": ")?;
    }
    match message.get("content") {
        Some(Value::String(text)) => append(output, text),
        Some(Value::Array(parts)) => append_parts(output, parts),
        _ => Err(NotAttemptedReason::UnsupportedInput),
    }
}

/// Content arrays support text only; any unsupported part declines the whole input.
fn append_parts(output: &mut String, parts: &[Value]) -> Result<(), NotAttemptedReason> {
    for (index, part) in parts.iter().enumerate() {
        if part.get("type").and_then(Value::as_str) != Some("text") {
            return Err(NotAttemptedReason::UnsupportedInput);
        }
        let text = part
            .get("text")
            .and_then(Value::as_str)
            .ok_or(NotAttemptedReason::UnsupportedInput)?;
        if index != 0 {
            append(output, "\n")?;
        }
        append(output, text)?;
    }
    Ok(())
}

/// Refuse excess input before allocating or copying it.
fn append(output: &mut String, text: &str) -> Result<(), NotAttemptedReason> {
    if text.len() > MAX_BYTES.saturating_sub(output.len()) {
        return Err(NotAttemptedReason::InputLimit);
    }
    output.push_str(text);
    Ok(())
}

/// Ignore role separators when deciding whether any meaningful text exists.
fn has_text(message: &Value) -> bool {
    match message.get("content") {
        Some(Value::String(text)) => !text.trim().is_empty(),
        Some(Value::Array(parts)) => parts.iter().any(|part| {
            part.get("text")
                .and_then(Value::as_str)
                .is_some_and(|text| !text.trim().is_empty())
        }),
        _ => false,
    }
}
