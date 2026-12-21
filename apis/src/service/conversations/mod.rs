// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Conversation item-record assembly and validation shared by the HTTP handlers.
//!
//! Store operations use the already owner-scoped handle resolved by each caller.

use std::collections::HashSet;

use serde_json::{Map, Value};

use crate::{
    openai::conversations::{contracts::MAX_ITEMS_PER_REQUEST, item_schema::validate_output_item},
    state_owner::StateOwner,
    store::{ConversationItemRecord, StoreError},
};

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests;

// -----------------------------------------------------------------------------
// Item-record assembly
// -----------------------------------------------------------------------------

/// Reject a create request whose item count exceeds the shared bound.
///
/// # Errors
///
/// Returns [`StoreError::InvalidInput`] when `item_count` is over the limit.
pub(crate) fn validate_item_count(item_count: usize) -> Result<(), StoreError> {
    if item_count > MAX_ITEMS_PER_REQUEST {
        return Err(StoreError::InvalidInput(format!(
            "items may contain at most {MAX_ITEMS_PER_REQUEST} entries"
        )));
    }
    Ok(())
}

/// Return the first duplicate item ID in a create request.
#[must_use]
pub(crate) fn duplicate_item_id(items: &[ConversationItemRecord]) -> Option<&str> {
    let mut seen = HashSet::new();
    for item in items {
        if !seen.insert(item.item_id.as_str()) {
            return Some(item.item_id.as_str());
        }
    }
    None
}

/// Build store records for conversation item JSON values.
///
/// `created_at` and `generate_item_id` are supplied by the caller so this stays
/// transport-neutral: `generate_item_id` mints an ID for an item that carries
/// none.
///
/// # Errors
///
/// Returns [`StoreError::InvalidInput`] when an item is malformed.
#[expect(clippy::too_many_arguments, reason = "factoring into a struct would add indirection")]
pub(crate) fn build_item_records(
    owner: &StateOwner,
    conversation_id: &str,
    created_at: i64,
    start_position: i64,
    items: impl IntoIterator<Item = Value>,
    mut generate_item_id: impl FnMut() -> String,
) -> Result<Vec<ConversationItemRecord>, StoreError> {
    items
        .into_iter()
        .enumerate()
        .map(|(index, item)| {
            let (item_id, item_data) = normalize_item(item, &mut generate_item_id)?;
            let offset = i64::try_from(index).unwrap_or(i64::MAX);
            Ok(ConversationItemRecord {
                item_id,
                owner: owner.clone(),
                conversation_id: conversation_id.to_owned(),
                item_data,
                created_at,
                position: start_position.saturating_add(offset),
            })
        })
        .collect()
}

/// Ensure an item is an object and has a usable ID.
fn normalize_item(item: Value, generate_item_id: &mut impl FnMut() -> String) -> Result<(String, Value), StoreError> {
    let Value::Object(mut map) = item else {
        return Err(invalid("each item must be a JSON object"));
    };
    let item_id = match map.get("id") {
        Some(Value::String(id)) if !id.is_empty() => id.clone(),
        Some(Value::String(_)) => return Err(invalid("item id must not be empty")),
        Some(Value::Null) | None => generate_item_id(),
        Some(_) => return Err(invalid("item id must be a string")),
    };
    map.insert("id".to_owned(), Value::String(item_id.clone()));
    normalize_message_item(&mut map)?;
    strip_known_nullable_nulls(&mut map);
    normalize_optional_resource_fields(&mut map);
    normalize_legacy_mcp_error(&mut map);
    default_item_status(&mut map);
    if matches!(
        map.get("type").and_then(Value::as_str),
        Some("tool_search_call" | "tool_search_output")
    ) && !map.contains_key("call_id")
    {
        // Tool-search input permits omission, but the resource requires a nullable call_id.
        map.insert("call_id".to_owned(), Value::Null);
    }
    let item = Value::Object(map);
    validate_output_item(&item).map_err(StoreError::InvalidInput)?;
    Ok((item_id, item))
}

/// Remove nullable input values that their output contracts represent by omission.
fn strip_known_nullable_nulls(map: &mut Map<String, Value>) {
    match map.get("type").and_then(Value::as_str) {
        Some("function_call_output") => {
            for key in ["call_id", "name", "namespace"] {
                if map.get(key).is_some_and(Value::is_null) {
                    map.remove(key);
                }
            }
        },
        // The input contract accepts null, while the returned resource accepts
        // only an array when this optional field is present.
        Some("computer_call_output") if map.get("acknowledged_safety_checks").is_some_and(Value::is_null) => {
            map.remove("acknowledged_safety_checks");
        },
        _ => {},
    }
}

/// Supply resource fields that the input contract makes optional.
///
/// Input and resource schemas intentionally differ for several fields. Keep
/// these defaults at the shared storage boundary so create and append return
/// the same normalized item, while output validation remains strict.
fn normalize_optional_resource_fields(map: &mut Map<String, Value>) {
    match map.get("type").and_then(Value::as_str) {
        Some("function_call_output") => normalize_function_output_images(map),
        // The shell execution environment is optional on input and nullable on
        // output, but required by the returned resource schema.
        Some("shell_call") => {
            map.entry("environment".to_owned()).or_insert(Value::Null);
            if let Some(action) = map.get_mut("action").and_then(Value::as_object_mut) {
                // These limits are optional on input but required (and nullable) on output.
                for key in ["timeout_ms", "max_output_length"] {
                    action.entry(key.to_owned()).or_insert(Value::Null);
                }
            }
        },
        // These values are optional on input but required by their resource
        // schemas. Tool search without an explicit execution mode is the
        // server-executed form.
        Some("shell_call_output") => {
            map.entry("max_output_length".to_owned()).or_insert(Value::Null);
        },
        Some("tool_search_call" | "tool_search_output") => {
            map.entry("execution".to_owned())
                .or_insert_with(|| Value::String("server".to_owned()));
        },
        _ => {},
    }
}

/// Default optional image detail in function tool output content to `auto`.
fn normalize_function_output_images(map: &mut Map<String, Value>) {
    let Some(Value::Array(contents)) = map.get_mut("output") else {
        return;
    };
    for content in contents {
        let Some(content) = content.as_object_mut() else {
            continue;
        };
        if content.get("type").and_then(Value::as_str) != Some("input_image") {
            continue;
        }
        if content.get("detail").is_none() || content.get("detail").is_some_and(Value::is_null) {
            content.insert("detail".to_owned(), Value::String("auto".to_owned()));
        }
        if content.get("prompt_cache_breakpoint").is_some_and(Value::is_null) {
            content.remove("prompt_cache_breakpoint");
        }
    }
}

/// Historical records predate the tagged MCP error contract. Move legacy
/// string content into that shape before validation so append-back output and
/// response projection agree on the current schema.
pub(crate) fn normalize_legacy_mcp_error(map: &mut Map<String, Value>) {
    if map.get("type").and_then(Value::as_str) != Some("mcp_call") {
        return;
    }
    let Some(error) = map.get_mut("error").filter(|error| error.is_string()) else {
        return;
    };
    let mut tagged = Map::new();
    tagged.insert("type".to_owned(), Value::String("mcp_tool_execution_error".to_owned()));
    tagged.insert("content".to_owned(), std::mem::take(error));
    map.insert("error".to_owned(), Value::Object(tagged));
}

/// Default a missing or `null` item `status` to `completed`.
///
/// Some backends emit `status: null` (or omit it) on output items such as
/// reasoning; treat a present-but-null status the same as absent so append-back
/// does not fail closed on schema validation.
fn default_item_status(map: &mut Map<String, Value>) {
    if map.get("status").is_none_or(Value::is_null) {
        map.insert("status".to_owned(), Value::String("completed".to_owned()));
    }
}

/// Normalize easy SDK message inputs into conversation message response objects.
fn normalize_message_item(map: &mut Map<String, Value>) -> Result<(), StoreError> {
    // Responses accepts an easy input message without `type`, but persisted
    // Conversation items require the explicit message discriminator.
    if !map.contains_key("type") && map.contains_key("role") && map.contains_key("content") {
        map.insert("type".to_owned(), Value::String("message".to_owned()));
    }
    if map.get("type").and_then(Value::as_str) != Some("message") {
        return Ok(());
    }

    let role = match map.get("role") {
        Some(Value::String(role)) if !role.is_empty() => role.clone(),
        Some(Value::String(_)) => return Err(invalid("message role must not be empty")),
        Some(_) => return Err(invalid("message role must be a string")),
        None => return Err(invalid("message role is required")),
    };

    let content = map
        .remove("content")
        .ok_or_else(|| invalid("message content is required"))?;
    map.insert("content".to_owned(), normalize_message_content(&role, content)?);
    map.entry("status".to_owned())
        .or_insert_with(|| Value::String("completed".to_owned()));

    Ok(())
}

/// Convert string message content to the list-form content returned by the API.
fn normalize_message_content(role: &str, content: Value) -> Result<Value, StoreError> {
    match content {
        Value::String(text) => {
            let content_item = if role == "assistant" {
                serde_json::json!({
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                    "logprobs": [],
                })
            } else {
                serde_json::json!({
                    "type": "input_text",
                    "text": text,
                })
            };
            Ok(Value::Array(vec![content_item]))
        },
        Value::Array(mut parts) => {
            if role == "assistant" {
                normalize_assistant_content_parts(&mut parts);
            }
            Ok(Value::Array(parts))
        },
        _ => Err(invalid("message content must be a string or array")),
    }
}

/// Fill in the optional `annotations` and `logprobs` fields that some backends
/// omit or send as `null` on assistant `output_text` parts.
fn normalize_assistant_content_parts(parts: &mut [Value]) {
    for part in parts {
        let Some(part) = part.as_object_mut() else {
            continue;
        };
        if part.get("type").and_then(Value::as_str) != Some("output_text") {
            continue;
        }
        if part.get("annotations").is_none_or(Value::is_null) {
            part.insert("annotations".to_owned(), Value::Array(Vec::new()));
        }
        if part.get("logprobs").is_none_or(Value::is_null) {
            part.insert("logprobs".to_owned(), Value::Array(Vec::new()));
        }
    }
}

/// Build an invalid-input store error from a client-facing message.
fn invalid(message: &str) -> StoreError {
    StoreError::InvalidInput(message.to_owned())
}
