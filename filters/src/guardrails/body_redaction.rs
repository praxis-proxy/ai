// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Rewrites redacted text back into Chat Completions, OpenAI Responses, and
//! Anthropic Messages JSON bodies, failing closed whenever a safe rewrite is
//! not possible.

use bytes::Bytes;
use praxis_ai_apis::{
    guardrail_messages::{GuardrailTextLocations, redact_native_body},
    json_body::{replace_json_body, serialize_json_body_capped},
};
use praxis_filter::{FilterAction, FilterError, HttpFilterContext, Rejection};

use super::{
    config::DEFAULT_MAX_BODY_BYTES,
    http_checks::{ResponseScreening, is_chat_completions_request, replace_body_with_error_json, response_screening},
    providers::{GuardPhase, MessageRedaction},
};

/// Apply text replacements to `body`, failing closed if the body cannot be
/// safely rewritten.
///
/// Returns `Err(action)` on rewrite failure — distinguishing a failed rewrite
/// (including response-phase failures that replace the body with an error
/// document and return `FilterAction::Continue`) from a successful rewrite.
pub(super) fn apply_redactions_or_fail(
    ctx: &HttpFilterContext<'_>,
    body: &mut Option<Bytes>,
    replacements: Vec<MessageRedaction>,
    phase: GuardPhase,
    locations: &GuardrailTextLocations,
) -> Result<(), FilterAction> {
    if is_chat_completions_request(ctx) {
        return apply_chat_completions_redactions(body, replacements, phase);
    }
    apply_protocol_native_redactions(ctx, body, replacements, phase, locations)
}

/// Apply text replacements to a Chat Completions request (`messages[]`) or
/// response (`choices[]`).
///
/// Request-phase framing is repaired by core via `mutated_request_body_len`.
/// A request rewrite failure returns `Err(FilterAction::Reject(502))` rather
/// than a `FilterError` so a `failure_mode: open` policy cannot forward the
/// original unmasked text. A response rewrite failure replaces the body with an
/// `evaluation_failed` JSON document at its natural size (relying on
/// `on_response` having cleared `Content-Length`) and returns
/// `Err(FilterAction::Continue)`.
fn apply_chat_completions_redactions(
    body: &mut Option<Bytes>,
    replacements: Vec<MessageRedaction>,
    phase: GuardPhase,
) -> Result<(), FilterAction> {
    match phase {
        GuardPhase::Request => {
            if let Err(error) = redact_chat_request_messages(body, replacements) {
                tracing::error!(%error, "ai_guardrails: request-phase redaction failed");
                return Err(FilterAction::Reject(
                    Rejection::status(502).with_body(format!("Guardrail redaction failed: {error}")),
                ));
            }
            Ok(())
        },
        GuardPhase::Response => {
            if let Err(error) = redact_chat_response_choices(body, replacements) {
                tracing::error!(%error, "ai_guardrails: response-phase redaction failed");
                replace_body_with_error_json(
                    body,
                    &format!("Guardrail redaction failed: {error}"),
                    "guardrail_error",
                    "evaluation_failed",
                );
                return Err(FilterAction::Continue);
            }
            Ok(())
        },
    }
}

/// Apply text replacements to a Responses or Anthropic JSON body using the
/// recorded text locations, failing closed if the body cannot be safely rewritten.
fn apply_protocol_native_redactions(
    ctx: &HttpFilterContext<'_>,
    body: &mut Option<Bytes>,
    replacements: Vec<MessageRedaction>,
    phase: GuardPhase,
    locations: &GuardrailTextLocations,
) -> Result<(), FilterAction> {
    if cannot_rewrite_structured_response(ctx, phase, &replacements, locations) {
        return Err(fail_unrewritable_body(body, phase));
    }

    let rewritten = body.as_ref().ok_or("missing body").and_then(|bytes| {
        redact_native_body(
            bytes,
            locations,
            replacements.into_iter().map(|r| (r.index, r.modified_text)),
        )
    });
    match rewritten {
        Ok(value) => save_rewritten_json_body(body, &value, phase),
        Err(error) => {
            tracing::error!(phase = phase.label(), %error, "ai_guardrails: native rewrite failed");
            Err(fail_unrewritable_body(body, phase))
        },
    }
}

/// Structured JSON responses cannot be safely rewritten unless every replacement
/// only touches a refusal block.
fn cannot_rewrite_structured_response(
    ctx: &HttpFilterContext<'_>,
    phase: GuardPhase,
    replacements: &[MessageRedaction],
    locations: &GuardrailTextLocations,
) -> bool {
    phase == GuardPhase::Response
        && response_screening(ctx) == Some(ResponseScreening::ScreenStructured)
        && replacements
            .iter()
            .any(|replacement| !locations.is_refusal(replacement.index))
}

/// Serialize a rewritten JSON body (within the 1 MiB body cap) and write it into `body`.
fn save_rewritten_json_body(
    body: &mut Option<Bytes>,
    value: &serde_json::Value,
    phase: GuardPhase,
) -> Result<(), FilterAction> {
    let Ok(serialized) = serialize_json_body_capped(value, DEFAULT_MAX_BODY_BYTES) else {
        return Err(fail_unrewritable_body(body, phase));
    };
    if phase == GuardPhase::Request {
        serialized.commit(body, "ai_guardrails", "content");
    } else {
        *body = Some(serialized.as_bytes().clone());
    }
    Ok(())
}

/// Fail closed when a body cannot be safely rewritten.
///
/// Rejects explicitly (or replaces the response body with an error document)
/// rather than returning a `FilterError`, so a `failure_mode: open` policy
/// cannot forward the original unmasked text.
fn fail_unrewritable_body(body: &mut Option<Bytes>, phase: GuardPhase) -> FilterAction {
    let message = "Guardrail redaction failed: native text cannot be safely rewritten";
    match phase {
        GuardPhase::Request => FilterAction::Reject(Rejection::status(502).with_body(message)),
        GuardPhase::Response => {
            replace_body_with_error_json(body, message, "guardrail_error", "evaluation_failed");
            FilterAction::Continue
        },
    }
}

/// Replace each redacted user message's `content` field in a Chat Completions request.
fn redact_chat_request_messages(
    body: &mut Option<Bytes>,
    replacements: Vec<MessageRedaction>,
) -> Result<(), FilterError> {
    if replacements.is_empty() {
        return Err("ai_guardrails: cannot redact: no message replacements".into());
    }
    let mut value = parse_json_body(body, "request")?;
    let Some(messages) = value.get_mut("messages").and_then(serde_json::Value::as_array_mut) else {
        return Err("ai_guardrails: request body does not contain recognizable messages".into());
    };
    replace_message_contents(messages, replacements, "user")?;
    replace_json_body(body, &value, "ai_guardrails", "messages")
        .map_err(|e| -> FilterError { format!("ai_guardrails: failed to serialize redacted body: {e}").into() })?;
    Ok(())
}

/// Replace each redacted choice in a Chat Completions response with a rebuilt
/// object containing only safe fields (`index`, `finish_reason`, `message.role`,
/// and the masked `message.content`).
fn redact_chat_response_choices(
    body: &mut Option<Bytes>,
    replacements: Vec<MessageRedaction>,
) -> Result<(), FilterError> {
    if replacements.is_empty() {
        return Err("ai_guardrails: cannot redact: no message replacements".into());
    }
    let mut value = parse_json_body(body, "response")?;
    let Some(choices) = value.get_mut("choices").and_then(serde_json::Value::as_array_mut) else {
        return Err("ai_guardrails: response body does not contain recognizable choices".into());
    };
    for replacement in replacements {
        let index = replacement.index;
        let Some(choice) = choices.get_mut(index) else {
            return Err(format!("ai_guardrails: cannot redact: choice index {index} has no message").into());
        };
        redact_single_choice(choice, replacement)?;
    }
    let serialized = serde_json::to_string(&value)
        .map_err(|e| -> FilterError { format!("ai_guardrails: failed to serialize redacted body: {e}").into() })?;
    *body = Some(Bytes::from(serialized));
    Ok(())
}

/// Rebuild one response choice with only `index`, `finish_reason`, `role`, and
/// the masked `content`.
///
/// Fields like `logprobs`, `token_ids`, and `message.reasoning` can repeat the
/// unmasked text, so they are dropped rather than forwarded.
fn redact_single_choice(choice: &mut serde_json::Value, replacement: MessageRedaction) -> Result<(), FilterError> {
    validate_choice_can_be_redacted(choice, replacement.index)?;
    rebuild_choice_with_safe_fields(choice, replacement.modified_text)
}

/// Verify that `choice` is a JSON object whose `message` has plain text `content`,
/// a string `role`, and no tool call fields (`tool_calls` or `function_call`).
///
/// Tool calls cannot be safely kept or dropped during redaction, so any choice
/// containing them fails closed.
fn validate_choice_can_be_redacted(choice: &serde_json::Value, index: usize) -> Result<(), FilterError> {
    let Some(choice_object) = choice.as_object() else {
        return Err("ai_guardrails: choice is not a JSON object".into());
    };
    let Some(message) = choice_object.get("message") else {
        return Err(format!("ai_guardrails: cannot redact: choice index {index} has no message").into());
    };
    ensure_text_content(message)?;
    if message_has_tool_invocation(message) {
        return Err("ai_guardrails: cannot redact: message includes a tool invocation".into());
    }
    if message.get("role").is_some_and(serde_json::Value::is_string) {
        return Ok(());
    }
    Err("ai_guardrails: cannot redact: message role is not a string".into())
}

/// Return true if `message` includes a non-null `tool_calls` or `function_call` field.
fn message_has_tool_invocation(message: &serde_json::Value) -> bool {
    let Some(object) = message.as_object() else {
        return false;
    };
    object.get("tool_calls").is_some_and(|value| !value.is_null())
        || object.get("function_call").is_some_and(|value| !value.is_null())
}

/// Safe metadata fields preserved when rebuilding a redacted response choice.
struct SafeChoiceFields {
    /// Choice `index`, if present.
    index: Option<serde_json::Value>,
    /// Choice `finish_reason`, if present.
    finish_reason: Option<serde_json::Value>,
    /// Message `role`.
    role: serde_json::Value,
}

/// Replace `choice` with an object containing only its safe fields and masked text.
fn rebuild_choice_with_safe_fields(choice: &mut serde_json::Value, modified_text: String) -> Result<(), FilterError> {
    let fields = extract_safe_choice_fields(choice)?;
    let mut message = serde_json::Map::new();
    message.insert("role".to_owned(), fields.role);
    message.insert("content".to_owned(), serde_json::Value::String(modified_text));

    let mut rebuilt = serde_json::Map::new();
    if let Some(index) = fields.index {
        rebuilt.insert("index".to_owned(), index);
    }
    rebuilt.insert("message".to_owned(), serde_json::Value::Object(message));
    if let Some(finish_reason) = fields.finish_reason {
        rebuilt.insert("finish_reason".to_owned(), finish_reason);
    }
    *choice = serde_json::Value::Object(rebuilt);
    Ok(())
}

/// Pull out `index`, `finish_reason`, and `message.role` from `choice`.
fn extract_safe_choice_fields(choice: &mut serde_json::Value) -> Result<SafeChoiceFields, FilterError> {
    let Some(choice_object) = choice.as_object_mut() else {
        return Err("ai_guardrails: choice is not a JSON object".into());
    };
    let index = choice_object.remove("index");
    let finish_reason = choice_object.remove("finish_reason");
    let Some(role) = choice_object
        .get_mut("message")
        .and_then(serde_json::Value::as_object_mut)
        .and_then(|message| message.remove("role"))
    else {
        return Err("ai_guardrails: cannot redact: message role is not a string".into());
    };
    Ok(SafeChoiceFields {
        index,
        finish_reason,
        role,
    })
}

/// Update `messages[index].content` for each replacement, verifying the message
/// has `expected_role`.
fn replace_message_contents(
    messages: &mut [serde_json::Value],
    replacements: Vec<MessageRedaction>,
    expected_role: &str,
) -> Result<(), FilterError> {
    for replacement in replacements {
        let Some(message) = messages.get_mut(replacement.index) else {
            return Err(format!(
                "ai_guardrails: cannot redact: message index {} is out of range",
                replacement.index
            )
            .into());
        };
        if message.get("role").and_then(serde_json::Value::as_str) != Some(expected_role) {
            return Err(format!(
                "ai_guardrails: cannot redact: message {} is not a {expected_role} turn",
                replacement.index
            )
            .into());
        }
        set_message_content(message, replacement.modified_text)?;
    }
    Ok(())
}

/// Parse a buffered request or response JSON body, labeling errors with `kind`.
fn parse_json_body(body: &Option<Bytes>, kind: &str) -> Result<serde_json::Value, FilterError> {
    let Some(raw) = body.as_ref() else {
        return Err(format!("ai_guardrails: cannot redact a missing {kind} body").into());
    };
    serde_json::from_slice(raw)
        .map_err(|e| -> FilterError { format!("ai_guardrails: {kind} body is not valid JSON: {e}").into() })
}

/// Set a chat message's `content` field to `modified_text`.
fn set_message_content(message: &mut serde_json::Value, modified_text: String) -> Result<(), FilterError> {
    ensure_text_content(message)?;
    let Some(object) = message.as_object_mut() else {
        return Err("ai_guardrails: message is not a JSON object".into());
    };
    object.insert("content".to_owned(), serde_json::Value::String(modified_text));
    Ok(())
}

/// Reject message `content` that is present and neither a string nor null.
fn ensure_text_content(message: &serde_json::Value) -> Result<(), FilterError> {
    let Some(object) = message.as_object() else {
        return Err("ai_guardrails: message is not a JSON object".into());
    };
    if object
        .get("content")
        .is_some_and(|content| !content.is_string() && !content.is_null())
    {
        return Err("ai_guardrails: cannot redact: message content is not a string".into());
    }
    Ok(())
}
