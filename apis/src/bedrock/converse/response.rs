// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Response translation: AWS Bedrock Converse → OpenAI Chat Completions.
//!
//! Handles two distinct paths:
//!
//! ## Non-streaming (`transform_response`)
//!
//! Translates the full `POST /model/{id}/converse` JSON body:
//!
//! ```text
//! Bedrock                            OpenAI Chat Completions
//! ──────────────────────────────     ────────────────────────────────────────
//! output.message.content[].text  →  choices[0].message.content
//! output.message.content[].toolUse → choices[0].message.tool_calls[]
//! output.message.content[].reasoningContent → choices[0].message.reasoning
//! stopReason                     →  choices[0].finish_reason
//! usage.inputTokens              →  usage.prompt_tokens
//! usage.cacheReadInputTokens     →  usage.prompt_tokens (added)
//!                                   usage.prompt_tokens_details.cached_tokens
//! usage.cacheWriteInputTokens    →  usage.prompt_tokens (added)
//!                                   usage.prompt_tokens_details.cache_write_tokens
//! usage.outputTokens             →  usage.completion_tokens
//! usage.totalTokens              →  usage.total_tokens
//! ```
//!
//! ## Streaming (`transform_stream_event`)
//!
//! Translates individual [`EventStreamMessage`]s from
//! `POST /model/{id}/converse-stream`.  Each call returns the JSON bytes
//! for one SSE `data:` frame (without the `data: ` prefix or `\n\n`
//! terminator — the filter in `mod.rs` wraps those).
//!
//! The event sequence Bedrock emits:
//!
//! ```text
//! messageStart       → delta with role:"assistant"
//! contentBlockStart  → ignored (signals start of a block, no text yet)
//! contentBlockDelta  → delta with content text, reasoning text, OR partial
//!                      tool arguments
//! contentBlockStop   → ignored (block is complete)
//! messageStop        → delta with finish_reason
//! metadata           → usage chunk
//! ```
//!
//! ## Reasoning and unrepresentable content
//!
//! Both paths surface reasoning text in the vLLM `reasoning` field. Reasoning
//! signatures and redacted reasoning are continuation metadata with no Chat
//! Completions field, so both paths omit them. Citations, tool results, and
//! images fail the response on both paths.

use serde::Serialize;
use serde_json::Value;
use tracing::debug;

use crate::bedrock::eventstream::EventStreamMessage;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Synthetic response ID used when Bedrock returns no identifier.
pub(crate) const FALLBACK_ID: &str = "chatcmpl-bedrock";

// -----------------------------------------------------------------------------
// stop-reason mapping
// -----------------------------------------------------------------------------

/// Map a Bedrock `stopReason` value to an OpenAI `finish_reason` string.
///
/// | Bedrock `stopReason`              | OpenAI `finish_reason` |
/// |-----------------------------------|------------------------|
/// | `end_turn`                        | `stop`                 |
/// | `tool_use`                        | `tool_calls`           |
/// | `max_tokens`                      | `length`               |
/// | `stop_sequence`                   | `stop`                 |
/// | `content_filtered`                | `content_filter`       |
/// | `guardrail_intervened`            | `content_filter`       |
/// | `model_context_window_exceeded`   | `length`               |
/// | anything else                     | `stop`                 |
fn map_stop_reason(reason: &str) -> &'static str {
    match reason {
        "tool_use" => "tool_calls",
        "max_tokens" | "model_context_window_exceeded" => "length",
        "content_filtered" | "guardrail_intervened" => "content_filter",
        _ => "stop",
    }
}

/// Reject new Bedrock terminal states until they have an explicit Chat mapping.
fn validate_stop_reason(reason: &str) -> Result<(), String> {
    if matches!(
        reason,
        "end_turn"
            | "stop_sequence"
            | "tool_use"
            | "max_tokens"
            | "model_context_window_exceeded"
            | "content_filtered"
            | "guardrail_intervened"
    ) {
        Ok(())
    } else {
        Err(format!("unsupported Bedrock stopReason `{reason}`"))
    }
}

// -----------------------------------------------------------------------------
// Non-streaming response translation
// -----------------------------------------------------------------------------

/// Translate a complete Bedrock Converse JSON response body into an OpenAI
/// Chat Completions response.
///
/// Returns the JSON bytes of the translated response, or an error message.
#[expect(
    clippy::too_many_lines,
    reason = "linear translation of several Bedrock fields; extracting further helpers would obscure the mapping"
)]
pub(crate) fn transform_response(body: &[u8], model: &str, id: &str) -> Result<Vec<u8>, String> {
    let root: Value = serde_json::from_slice(body).map_err(|e| format!("invalid JSON: {e}"))?;
    let obj = root.as_object().ok_or("response body is not a JSON object")?;

    // --- Message content ---
    let message = obj
        .get("output")
        .and_then(|o| o.get("message"))
        .ok_or("missing required field `output.message`")?;

    let MessageContent {
        content,
        reasoning,
        tool_calls,
    } = extract_message_content(message)?;

    // --- Finish reason ---
    let stop_reason = obj
        .get("stopReason")
        .and_then(Value::as_str)
        .ok_or("missing string `stopReason`")?;
    validate_stop_reason(stop_reason)?;
    let finish_reason = map_stop_reason(stop_reason);

    // --- Usage ---
    let usage = extract_usage(obj.get("usage"));

    // --- Build choices[0].message ---
    let mut message_obj = serde_json::json!({
        "role": "assistant",
        "content": content,
        "refusal": null
    });
    if let Some(obj) = message_obj.as_object_mut() {
        if let Some(reasoning) = reasoning {
            obj.insert("reasoning".to_owned(), Value::String(reasoning));
        }
        if !tool_calls.is_empty() {
            obj.insert("tool_calls".to_owned(), Value::Array(tool_calls));
        }
    }

    let response = serde_json::json!({
        "id": id,
        "object": "chat.completion",
        "created": created_timestamp(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message_obj,
            "logprobs": null,
            "finish_reason": finish_reason
        }],
        "usage": usage
    });

    serde_json::to_vec(&response).map_err(|e| format!("serialization failed: {e}"))
}

/// Chat Completions message fields projected from a Bedrock `output.message`.
struct MessageContent {
    /// Concatenated text blocks, or `null` when the message has none.
    content: Value,
    /// Concatenated reasoning text, when the message carries any.
    reasoning: Option<String>,
    /// One `tool_call` entry per toolUse block.
    tool_calls: Vec<Value>,
}

/// Collected borrowed parts while walking Bedrock content blocks.
#[derive(Default)]
struct ContentParts<'a> {
    /// Text block strings in response order.
    text: Vec<&'a str>,
    /// Reasoning text strings in response order.
    reasoning: Vec<&'a str>,
    /// Translated tool calls in response order.
    tool_calls: Vec<Value>,
}

/// Extract the text `content`, `reasoning`, and `tool_calls` from a Bedrock
/// `output.message` object.
///
/// A single Bedrock message may contain multiple content blocks of mixed
/// types; text blocks are concatenated, reasoning text is concatenated into
/// the vLLM `reasoning` field, and toolUse blocks become individual
/// `tool_call` objects.
fn extract_message_content(message: &Value) -> Result<MessageContent, String> {
    let content_arr = message
        .get("content")
        .and_then(Value::as_array)
        .ok_or("missing required field `output.message.content`")?;

    let mut parts = ContentParts::default();
    for block in content_arr {
        extract_content_block(block, &mut parts)?;
    }

    let content = if parts.text.is_empty() {
        Value::Null
    } else {
        Value::String(parts.text.join(""))
    };
    let reasoning = (!parts.reasoning.is_empty()).then(|| parts.reasoning.join(""));

    Ok(MessageContent {
        content,
        reasoning,
        tool_calls: parts.tool_calls,
    })
}

/// Validate and project one Bedrock content-block union variant.
fn extract_content_block<'a>(block: &'a Value, parts: &mut ContentParts<'a>) -> Result<(), String> {
    let block = block
        .as_object()
        .ok_or("Bedrock response content block must be an object")?;
    if block.len() != 1 {
        return Err("Bedrock response content block must contain exactly one union variant".to_owned());
    }

    match block.iter().next() {
        Some((variant, Value::String(text))) if variant == "text" => parts.text.push(text),
        Some((variant, tool_use)) if variant == "toolUse" => {
            parts.tool_calls.push(translate_tool_use_block(tool_use)?);
        },
        Some((variant, reasoning)) if variant == "reasoningContent" => {
            if let Some(text) = extract_reasoning_block(reasoning)? {
                parts.reasoning.push(text);
            }
        },
        Some(_) | None => return Err("unsupported Bedrock response content block".to_owned()),
    }
    Ok(())
}

/// Validate one finite `reasoningContent` union and return its reasoning text.
///
/// `reasoningText.signature` and `redactedContent` are continuation metadata
/// with no Chat Completions field, so they are omitted.
fn extract_reasoning_block(reasoning: &Value) -> Result<Option<&str>, String> {
    let reasoning = reasoning
        .as_object()
        .ok_or("Bedrock reasoningContent block must be an object")?;
    if reasoning.len() != 1 {
        return Err("Bedrock reasoningContent block must contain exactly one union variant".to_owned());
    }

    match reasoning.iter().next() {
        Some((variant, Value::Object(block))) if variant == "reasoningText" => {
            let text = block
                .get("text")
                .and_then(Value::as_str)
                .ok_or("Bedrock reasoningText block is missing string `text`")?;
            if block.contains_key("signature") {
                debug!("omitting Bedrock reasoning signature from finite Chat Completions response");
            }
            Ok(Some(text))
        },
        Some((variant, Value::String(_))) if variant == "redactedContent" => {
            debug!("omitting Bedrock redacted reasoning from finite Chat Completions response");
            Ok(None)
        },
        Some(_) | None => Err("unsupported Bedrock reasoningContent variant".to_owned()),
    }
}

/// Convert a Bedrock `toolUse` content block to an OpenAI `tool_calls` entry.
fn translate_tool_use_block(tool_use: &Value) -> Result<Value, String> {
    let id = tool_use
        .get("toolUseId")
        .and_then(Value::as_str)
        .ok_or("Bedrock toolUse block is missing `toolUseId`")?;
    let name = tool_use
        .get("name")
        .and_then(Value::as_str)
        .ok_or("Bedrock toolUse block is missing `name`")?;
    let args = tool_use.get("input").map_or_else(
        || "{}".to_owned(),
        |v| serde_json::to_string(v).unwrap_or_else(|_| "{}".to_owned()),
    );

    Ok(serde_json::json!({
        "id": id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": args
        }
    }))
}

/// Build the OpenAI `usage` object from Bedrock `usage` fields.
///
/// Bedrock reports cache reads and writes separately from `inputTokens`, so
/// both are folded into `prompt_tokens`, matching the Anthropic translator
/// and the `token_usage` filter. Chat Completions has no cache-write counter;
/// cache writes use the `cache_write_tokens` detail that the Responses
/// translator reads. The details object carries only the counters Bedrock
/// reported.
fn extract_usage(usage: Option<&Value>) -> Value {
    let counter = |key: &str| usage.and_then(|u| u.get(key)).and_then(Value::as_u64);
    let cache_read = counter("cacheReadInputTokens");
    let cache_write = counter("cacheWriteInputTokens");
    let prompt = counter("inputTokens")
        .unwrap_or(0)
        .saturating_add(cache_read.unwrap_or(0))
        .saturating_add(cache_write.unwrap_or(0));
    let completion = counter("outputTokens").unwrap_or(0);
    let total = counter("totalTokens").unwrap_or_else(|| prompt.saturating_add(completion));

    let mut openai = serde_json::Map::from_iter([
        ("prompt_tokens".to_owned(), Value::from(prompt)),
        ("completion_tokens".to_owned(), Value::from(completion)),
        ("total_tokens".to_owned(), Value::from(total)),
    ]);
    if cache_read.is_some() || cache_write.is_some() {
        let mut details = serde_json::Map::new();
        if let Some(read) = cache_read {
            details.insert("cached_tokens".to_owned(), Value::from(read));
        }
        if let Some(write) = cache_write {
            details.insert("cache_write_tokens".to_owned(), Value::from(write));
        }
        openai.insert("prompt_tokens_details".to_owned(), Value::Object(details));
    }
    Value::Object(openai)
}

/// Current Unix timestamp in seconds (falls back to 0 on error).
fn created_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// -----------------------------------------------------------------------------
// Streaming event translation
// -----------------------------------------------------------------------------

/// Per-event streaming state passed through `on_response_body` calls.
///
/// Stored in `HttpFilterContext` filter state so it persists across chunks.
#[derive(Debug)]
pub(crate) struct StreamState {
    /// Index of the next tool call being streamed.
    pub tool_call_index: u32,
    /// Whether the first `messageStart` frame has been processed.
    pub role_emitted: bool,
    /// Accumulated finish reason from `messageStop`.
    pub finish_reason: Option<String>,
    /// Response creation timestamp shared by every emitted chunk.
    pub created: u64,
}

impl Default for StreamState {
    fn default() -> Self {
        Self {
            tool_call_index: 0,
            role_emitted: false,
            finish_reason: None,
            created: created_timestamp(),
        }
    }
}

/// Translate a single decoded [`EventStreamMessage`] into OpenAI SSE
/// `data:` payload bytes.
///
/// Returns `Ok(None)` when the event type produces no client-visible output
/// (e.g. `contentBlockStart`, `contentBlockStop`).
///
/// The caller (`mod.rs`) wraps the returned bytes with `data: ` + `\n\n`.
pub(crate) fn transform_stream_event(
    msg: &EventStreamMessage,
    model: &str,
    id: &str,
    state: &mut StreamState,
) -> Result<Option<Vec<u8>>, String> {
    if msg.is_exception() {
        return translate_exception_event(msg, model, id, state.created);
    }

    let event_type = msg.event_type().ok_or("Bedrock event is missing `:event-type`")?;

    match event_type {
        "messageStart" => translate_message_start(model, id, state),
        "contentBlockStart" => translate_content_block_start(msg, model, id, state),
        "contentBlockDelta" => translate_content_block_delta(msg, model, id, state),
        "contentBlockStop" => Ok(None), // no client output for block-stop
        "messageStop" => translate_message_stop(msg, model, id, state),
        "metadata" => translate_metadata_event(msg, model, id, state),
        other => {
            debug!(event_type = other, "ignoring unknown Bedrock event type");
            Ok(None)
        },
    }
}

// -----------------------------------------------------------------------------
// Per-event translators
// -----------------------------------------------------------------------------

/// `messageStart` → emit role delta on the first event.
fn translate_message_start(model: &str, id: &str, state: &mut StreamState) -> Result<Option<Vec<u8>>, String> {
    state.role_emitted = true;
    chunk_bytes(
        ChunkContext {
            created: state.created,
            id,
            model,
        },
        serde_json::json!({
            "role": "assistant",
            "content": ""
        }),
        None,
    )
}

/// `contentBlockStart` → emit `tool_call` header if this is a `toolUse` block.
#[expect(
    clippy::too_many_lines,
    reason = "validates one Bedrock event shape before emitting its corresponding OpenAI tool-call chunk"
)]
fn translate_content_block_start(
    msg: &EventStreamMessage,
    model: &str,
    id: &str,
    state: &mut StreamState,
) -> Result<Option<Vec<u8>>, String> {
    let payload: Value =
        serde_json::from_slice(&msg.payload).map_err(|error| format!("invalid contentBlockStart payload: {error}"))?;
    let start = payload
        .get("start")
        .and_then(Value::as_object)
        .ok_or("contentBlockStart payload is missing object `start`")?;
    let Some(tool_use) = start.get("toolUse") else {
        return Ok(None);
    };

    let tool_use_id = tool_use
        .get("toolUseId")
        .and_then(Value::as_str)
        .ok_or("contentBlockStart toolUse is missing `toolUseId`")?;
    let name = tool_use
        .get("name")
        .and_then(Value::as_str)
        .ok_or("contentBlockStart toolUse is missing `name`")?;
    let index = state.tool_call_index;
    state.tool_call_index += 1;

    chunk_bytes(
        ChunkContext {
            created: state.created,
            id,
            model,
        },
        serde_json::json!({
            "tool_calls": [{
                "index":    index,
                "id":       tool_use_id,
                "type":     "function",
                "function": {"name": name, "arguments": ""}
            }]
        }),
        None,
    )
}

/// `contentBlockDelta` → emit text, reasoning, or tool-call argument deltas.
#[expect(
    clippy::too_many_lines,
    reason = "validates the Bedrock delta union and translates or rejects each variant"
)]
fn translate_content_block_delta(
    msg: &EventStreamMessage,
    model: &str,
    id: &str,
    state: &StreamState,
) -> Result<Option<Vec<u8>>, String> {
    let payload: Value =
        serde_json::from_slice(&msg.payload).map_err(|error| format!("invalid contentBlockDelta payload: {error}"))?;
    let delta = payload
        .get("delta")
        .and_then(Value::as_object)
        .ok_or("contentBlockDelta payload is missing object `delta`")?;
    if delta.len() != 1 {
        return Err("contentBlockDelta delta must contain exactly one union variant".to_owned());
    }
    let context = ChunkContext {
        created: state.created,
        id,
        model,
    };

    match delta.iter().next() {
        Some((variant, Value::String(text))) if variant == "text" => {
            chunk_bytes(context, ContentDelta { content: text }, None)
        },
        Some((variant, tool_input)) if variant == "toolUse" => {
            let partial_args = tool_input
                .get("input")
                .and_then(Value::as_str)
                .ok_or("contentBlockDelta toolUse is missing string `input`")?;

            // The index of the in-progress tool call is one before the counter
            // (it was incremented in contentBlockStart).
            let index = state.tool_call_index.saturating_sub(1);

            chunk_bytes(
                context,
                ToolArgumentsDelta {
                    tool_calls: [ToolArgumentsCall {
                        index,
                        function: ToolArguments {
                            arguments: partial_args,
                        },
                    }],
                },
                None,
            )
        },
        Some((variant, reasoning)) if variant == "reasoningContent" => {
            let Some(text) = extract_reasoning_delta(reasoning)? else {
                return Ok(None);
            };
            chunk_bytes(context, ReasoningDelta { reasoning: text }, None)
        },
        Some((variant, _)) if ["citation", "toolResult", "image"].contains(&variant.as_str()) => Err(format!(
            "contentBlockDelta variant `{variant}` has no Chat Completions representation"
        )),
        Some(_) | None => Err("contentBlockDelta payload contains no supported delta".to_owned()),
    }
}

/// Validate one streaming `reasoningContent` delta union and return its text.
///
/// `signature` and `redactedContent` deltas are continuation metadata with no
/// Chat Completions field, so they produce no client output.
fn extract_reasoning_delta(reasoning: &Value) -> Result<Option<&str>, String> {
    let reasoning = reasoning
        .as_object()
        .ok_or("contentBlockDelta reasoningContent must be an object")?;
    if reasoning.len() != 1 {
        return Err("contentBlockDelta reasoningContent must contain exactly one union variant".to_owned());
    }

    match reasoning.iter().next() {
        Some((variant, Value::String(text))) if variant == "text" => Ok(Some(text)),
        Some((variant, Value::String(_))) if variant == "signature" || variant == "redactedContent" => {
            debug!(
                variant = variant.as_str(),
                "omitting Bedrock reasoning metadata from streaming Chat Completions response"
            );
            Ok(None)
        },
        Some(_) | None => Err("unsupported Bedrock reasoningContent delta variant".to_owned()),
    }
}

/// `messageStop` → emit `finish_reason` chunk.
fn translate_message_stop(
    msg: &EventStreamMessage,
    model: &str,
    id: &str,
    state: &mut StreamState,
) -> Result<Option<Vec<u8>>, String> {
    let payload: Value =
        serde_json::from_slice(&msg.payload).map_err(|error| format!("invalid messageStop payload: {error}"))?;
    let stop_reason = payload
        .get("stopReason")
        .and_then(Value::as_str)
        .ok_or("messageStop payload is missing string `stopReason`")?;
    validate_stop_reason(stop_reason)?;
    let finish_reason = map_stop_reason(stop_reason);

    state.finish_reason = Some(finish_reason.to_owned());

    chunk_bytes(
        ChunkContext {
            created: state.created,
            id,
            model,
        },
        serde_json::json!({}),
        Some(finish_reason),
    )
}

/// `metadata` → emit usage chunk (may be sent as an additional SSE frame).
fn translate_metadata_event(
    msg: &EventStreamMessage,
    model: &str,
    id: &str,
    state: &StreamState,
) -> Result<Option<Vec<u8>>, String> {
    let payload: Value =
        serde_json::from_slice(&msg.payload).map_err(|error| format!("invalid metadata payload: {error}"))?;
    let usage = payload
        .get("usage")
        .filter(|usage| usage.is_object())
        .ok_or("metadata payload is missing object `usage`")?;
    let usage = extract_usage(Some(usage));

    let chunk = serde_json::json!({
        "id":     id,
        "object": "chat.completion.chunk",
        "created": state.created,
        "model":  model,
        "choices": [],
        "usage":  usage
    });

    serde_json::to_vec(&chunk)
        .map(Some)
        .map_err(|error| format!("stream chunk serialization failed: {error}"))
}

/// Exception frame → emit an error-shaped SSE chunk so clients see the error.
fn translate_exception_event(
    msg: &EventStreamMessage,
    model: &str,
    id: &str,
    created: u64,
) -> Result<Option<Vec<u8>>, String> {
    let error_message = serde_json::from_slice::<Value>(&msg.payload)
        .ok()
        .and_then(|v| v.get("message").and_then(Value::as_str).map(ToOwned::to_owned))
        .unwrap_or_else(|| "upstream exception".to_owned());

    let exception_type = msg.header_str(":exception-type").unwrap_or("unknownException");

    debug!(exception_type, error_message, "Bedrock stream exception");

    // Emit an error SSE frame in OpenAI error envelope so SDK clients
    // surface a structured error rather than a silent stream end.
    let chunk = serde_json::json!({
        "id":     id,
        "object": "chat.completion.chunk",
        "created": created,
        "model":  model,
        "choices": [{
            "index": 0,
            "delta": {},
            "logprobs": null,
            "finish_reason": "stop"
        }],
        "error": {
            "message": error_message,
            "type":    "server_error",
            "param":   null,
            "code":    exception_type
        }
    });

    serde_json::to_vec(&chunk)
        .map(Some)
        .map_err(|error| format!("stream exception serialization failed: {error}"))
}

// -----------------------------------------------------------------------------
// Chunk builder helper
// -----------------------------------------------------------------------------

/// Response-scoped fields shared by every streaming chunk.
#[derive(Clone, Copy)]
struct ChunkContext<'a> {
    /// Response creation timestamp.
    created: u64,
    /// Synthetic OpenAI response identifier.
    id: &'a str,
    /// Requested Bedrock model identifier.
    model: &'a str,
}

/// One `chat.completion.chunk` frame, serialized from borrowed fields so
/// streamed text is copied only into the output buffer.
#[derive(Serialize)]
struct ChatCompletionChunk<'a, D> {
    /// Synthetic OpenAI response identifier.
    id: &'a str,
    /// Always `chat.completion.chunk`.
    object: &'static str,
    /// Response creation timestamp.
    created: u64,
    /// Requested Bedrock model identifier.
    model: &'a str,
    /// The single choice this translator emits.
    choices: [ChunkChoice<'a, D>; 1],
}

/// `choices[0]` of a streaming chunk.
#[derive(Serialize)]
struct ChunkChoice<'a, D> {
    /// Always `0`.
    index: u32,
    /// The `choices[0].delta` object.
    delta: D,
    /// Always `null`; Bedrock returns no log probabilities.
    logprobs: Option<()>,
    /// Set on the final chunk only.
    finish_reason: Option<&'a str>,
}

/// Text content delta.
#[derive(Serialize)]
struct ContentDelta<'a> {
    /// Borrowed Bedrock text fragment.
    content: &'a str,
}

/// Reasoning text delta, in the vLLM `reasoning` field.
#[derive(Serialize)]
struct ReasoningDelta<'a> {
    /// Borrowed Bedrock reasoning fragment.
    reasoning: &'a str,
}

/// Tool-call argument delta for the in-progress tool call.
#[derive(Serialize)]
struct ToolArgumentsDelta<'a> {
    /// The single tool call this fragment extends.
    tool_calls: [ToolArgumentsCall<'a>; 1],
}

/// One `tool_calls[]` entry carrying an argument fragment.
#[derive(Serialize)]
struct ToolArgumentsCall<'a> {
    /// Index of the tool call within the response.
    index: u32,
    /// Function argument fragment.
    function: ToolArguments<'a>,
}

/// `tool_calls[].function` carrying an argument fragment.
#[derive(Serialize)]
struct ToolArguments<'a> {
    /// Borrowed partial JSON arguments.
    arguments: &'a str,
}

/// Serialize a `chat.completion.chunk` with the given `choices[0].delta`.
///
/// `finish_reason` is `Some(reason)` for the final chunk, `None` otherwise.
fn chunk_bytes(
    context: ChunkContext<'_>,
    delta: impl Serialize,
    finish_reason: Option<&str>,
) -> Result<Option<Vec<u8>>, String> {
    let chunk = ChatCompletionChunk {
        id: context.id,
        object: "chat.completion.chunk",
        created: context.created,
        model: context.model,
        choices: [ChunkChoice {
            index: 0,
            delta,
            logprobs: None,
            finish_reason,
        }],
    };

    serde_json::to_vec(&chunk)
        .map(Some)
        .map_err(|error| format!("stream chunk serialization failed: {error}"))
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use super::*;
    use crate::bedrock::eventstream::build_frame;

    const MODEL: &str = "anthropic.claude-3-sonnet-20240229-v1:0";
    const ID: &str = "chatcmpl-test";

    fn decoded_msg(event_type: &str, payload: &[u8]) -> EventStreamMessage {
        use crate::bedrock::eventstream::EventStreamDecoder;
        let raw = build_frame(&[(":message-type", "event"), (":event-type", event_type)], payload);
        let mut dec = EventStreamDecoder::new();
        dec.push(&raw);
        dec.decode().unwrap().unwrap()
    }

    fn decoded_exception(exception_type: &str, payload: &[u8]) -> EventStreamMessage {
        use crate::bedrock::eventstream::EventStreamDecoder;
        let raw = build_frame(
            &[(":message-type", "exception"), (":exception-type", exception_type)],
            payload,
        );
        let mut dec = EventStreamDecoder::new();
        dec.push(&raw);
        dec.decode().unwrap().unwrap()
    }

    // ── Non-streaming response ─────────────────────────────────────────────

    #[test]
    fn transform_response_basic_text() {
        let bedrock = serde_json::json!({
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "Paris is the capital of France."}]
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 20, "outputTokens": 8, "totalTokens": 28}
        });

        let body = serde_json::to_vec(&bedrock).unwrap();
        let result: Value = serde_json::from_slice(&transform_response(&body, MODEL, ID).unwrap()).unwrap();

        assert_eq!(result["id"], ID);
        assert_eq!(result["object"], "chat.completion");
        assert_eq!(result["model"], MODEL);
        assert_eq!(result["choices"][0]["message"]["role"], "assistant");
        assert_eq!(
            result["choices"][0]["message"]["content"],
            "Paris is the capital of France."
        );
        assert_eq!(result["choices"][0]["finish_reason"], "stop");
        assert!(result["choices"][0]["logprobs"].is_null());
        assert_eq!(result["usage"]["prompt_tokens"], 20);
        assert_eq!(result["usage"]["completion_tokens"], 8);
        assert_eq!(result["usage"]["total_tokens"], 28);
    }

    #[test]
    fn transform_response_surfaces_reasoning_beside_text() {
        let bedrock = serde_json::json!({
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"reasoningContent": {"reasoningText": {"text": "Thinking"}}},
                        {"text": "2"}
                    ]
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 5, "outputTokens": 10, "totalTokens": 15}
        });

        let body = serde_json::to_vec(&bedrock).unwrap();
        let result: Value = serde_json::from_slice(&transform_response(&body, MODEL, ID).unwrap()).unwrap();

        assert_eq!(result["choices"][0]["message"]["content"], "2");
        assert_eq!(
            result["choices"][0]["message"]["reasoning"], "Thinking",
            "reasoning text must surface in the vLLM reasoning field"
        );
        assert_eq!(result["choices"][0]["finish_reason"], "stop");
        assert_eq!(result["usage"]["total_tokens"], 15);
    }

    #[test]
    fn transform_response_surfaces_signed_reasoning_without_signature() {
        let bedrock = serde_json::json!({
            "output": {
                "message": {
                    "content": [
                        {"text": "Before "},
                        {"reasoningContent": {
                            "reasoningText": {"text": "First. ", "signature": "opaque-signature"}
                        }},
                        {"text": "after."},
                        {"reasoningContent": {"reasoningText": {"text": "Second."}}},
                        {"toolUse": {"toolUseId": "tc1", "name": "lookup", "input": {}}}
                    ]
                }
            },
            "stopReason": "tool_use"
        });

        let body = transform_response(bedrock.to_string().as_bytes(), MODEL, ID).unwrap();
        let result: Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(result["choices"][0]["message"]["content"], "Before after.");
        assert_eq!(
            result["choices"][0]["message"]["reasoning"], "First. Second.",
            "reasoning blocks must concatenate in response order"
        );
        assert_eq!(result["choices"][0]["message"]["tool_calls"][0]["id"], "tc1");
        assert!(
            !String::from_utf8(body).unwrap().contains("opaque-signature"),
            "Chat Completions has no field for the reasoning signature"
        );
    }

    #[test]
    fn transform_response_omits_redacted_reasoning() {
        let bedrock = serde_json::json!({
            "output": {"message": {"content": [
                {"reasoningContent": {"redactedContent": "b3BhcXVl"}},
                {"text": "visible answer"}
            ]}},
            "stopReason": "end_turn"
        });

        let result: Value =
            serde_json::from_slice(&transform_response(bedrock.to_string().as_bytes(), MODEL, ID).unwrap()).unwrap();
        assert_eq!(result["choices"][0]["message"]["content"], "visible answer");
        assert!(
            result["choices"][0]["message"].get("reasoning").is_none(),
            "redacted reasoning carries no readable text"
        );
    }

    #[test]
    fn transform_response_allows_reasoning_only_completion() {
        let bedrock = serde_json::json!({
            "output": {"message": {"content": [
                {"reasoningContent": {"reasoningText": {"text": "Thinking"}}}
            ]}},
            "stopReason": "end_turn"
        });

        let result: Value =
            serde_json::from_slice(&transform_response(bedrock.to_string().as_bytes(), MODEL, ID).unwrap()).unwrap();

        assert!(result["choices"][0]["message"]["content"].is_null());
        assert_eq!(result["choices"][0]["message"]["reasoning"], "Thinking");
        assert!(result["choices"][0]["message"].get("tool_calls").is_none());
    }

    #[test]
    fn transform_response_rejects_unsupported_reasoning_variants() {
        let unsupported = "unsupported Bedrock reasoningContent variant";
        let missing_text = "Bedrock reasoningText block is missing string `text`";
        for (reasoning, expected) in [
            (serde_json::json!({"reasoningText": "future shape"}), unsupported),
            (serde_json::json!({"futureVariant": {"opaque": true}}), unsupported),
            (serde_json::json!({"redactedContent": 7}), unsupported),
            (serde_json::json!({"reasoningText": {"text": 7}}), missing_text),
            (
                serde_json::json!({"reasoningText": {"signature": "opaque"}}),
                missing_text,
            ),
        ] {
            let bedrock = serde_json::json!({
                "output": {"message": {"content": [
                    {"reasoningContent": reasoning},
                    {"text": "must not survive unrepresented reasoning"}
                ]}},
                "stopReason": "end_turn"
            });

            let error = transform_response(bedrock.to_string().as_bytes(), MODEL, ID).unwrap_err();
            assert_eq!(error, expected, "unexpected error for {reasoning}");
        }
    }

    #[test]
    fn transform_response_rejects_unrepresentable_content_blocks() {
        for block in [
            serde_json::json!({"citationsContent": {"content": [], "citations": []}}),
            serde_json::json!({"toolResult": {"toolUseId": "tc1", "content": []}}),
            serde_json::json!({"image": {"format": "png", "source": {"bytes": "AA=="}}}),
        ] {
            let bedrock = serde_json::json!({
                "output": {"message": {"content": [block, {"text": "must not survive"}]}},
                "stopReason": "end_turn"
            });

            let error = transform_response(bedrock.to_string().as_bytes(), MODEL, ID).unwrap_err();
            assert_eq!(error, "unsupported Bedrock response content block");
        }
    }

    #[cfg(any(feature = "openai-responses", feature = "mcp-client"))]
    #[test]
    fn transform_response_reasoning_omission_logs_no_content() {
        let marker = "PRAXIS-REASONING-MARKER-4c1e";
        let bedrock = serde_json::json!({
            "output": {"message": {"content": [
                {"reasoningContent": {"reasoningText": {"text": marker, "signature": marker}}},
                {"reasoningContent": {"redactedContent": marker}},
                {"text": "answer"}
            ]}},
            "stopReason": "end_turn"
        });

        let logs = crate::test_utils::capture_log_output(|| {
            transform_response(bedrock.to_string().as_bytes(), MODEL, ID).unwrap();
        });

        assert!(
            logs.contains("signature"),
            "signature omission should be logged: {logs}"
        );
        assert!(!logs.contains(marker), "reasoning content must not reach logs: {logs}");
    }

    #[test]
    fn transform_response_rejects_empty_or_mixed_reasoning_union() {
        for reasoning in [
            serde_json::json!({}),
            serde_json::json!({
                "reasoningText": {"text": "ambiguous"},
                "redactedContent": "b3BhcXVl"
            }),
        ] {
            let bedrock = serde_json::json!({
                "output": {"message": {"content": [
                    {"reasoningContent": reasoning},
                    {"text": "must not survive an invalid union"}
                ]}},
                "stopReason": "end_turn"
            });

            let error = transform_response(bedrock.to_string().as_bytes(), MODEL, ID).unwrap_err();
            assert_eq!(
                error,
                "Bedrock reasoningContent block must contain exactly one union variant"
            );
        }
    }

    #[test]
    fn transform_response_rejects_every_mixed_outer_union_regardless_of_key_order() {
        for mixed in [
            serde_json::json!({
                "text": "must not survive",
                "reasoningContent": {"reasoningText": {"text": "Thinking"}}
            }),
            serde_json::json!({
                "reasoningContent": {"reasoningText": {"text": "Thinking"}},
                "image": {}
            }),
        ] {
            let bedrock = serde_json::json!({
                "output": {"message": {"content": [mixed]}},
                "stopReason": "end_turn"
            });

            let error = transform_response(bedrock.to_string().as_bytes(), MODEL, ID).unwrap_err();
            assert_eq!(
                error,
                "Bedrock response content block must contain exactly one union variant"
            );
        }
    }

    #[test]
    fn transform_response_rejects_non_object_reasoning_content() {
        let bedrock = serde_json::json!({
            "output": {"message": {"content": [
                {"reasoningContent": "not an object"},
                {"text": "must not survive a malformed response"}
            ]}},
            "stopReason": "end_turn"
        });

        let error = transform_response(bedrock.to_string().as_bytes(), MODEL, ID).unwrap_err();
        assert_eq!(error, "Bedrock reasoningContent block must be an object");
    }

    #[test]
    fn transform_response_tool_call() {
        let bedrock = serde_json::json!({
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{
                        "toolUse": {
                            "toolUseId": "call_abc",
                            "name": "get_weather",
                            "input": {"city": "Paris"}
                        }
                    }]
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}
        });

        let body = serde_json::to_vec(&bedrock).unwrap();
        let result: Value = serde_json::from_slice(&transform_response(&body, MODEL, ID).unwrap()).unwrap();

        assert_eq!(result["choices"][0]["finish_reason"], "tool_calls");
        let tc = &result["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["id"], "call_abc");
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "get_weather");
        // arguments should be a JSON string
        let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["city"], "Paris");
    }

    #[test]
    fn transform_response_text_and_tool_call() {
        let bedrock = serde_json::json!({
            "output": {
                "message": {
                    "content": [
                        {"text": "Let me check."},
                        {"toolUse": {"toolUseId": "tc1", "name": "lookup", "input": {}}}
                    ]
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 5, "outputTokens": 5, "totalTokens": 10}
        });

        let body = serde_json::to_vec(&bedrock).unwrap();
        let result: Value = serde_json::from_slice(&transform_response(&body, MODEL, ID).unwrap()).unwrap();

        assert_eq!(result["choices"][0]["message"]["content"], "Let me check.");
        assert_eq!(
            result["choices"][0]["message"]["tool_calls"].as_array().unwrap().len(),
            1
        );
    }

    #[test]
    fn transform_response_stop_reasons_mapped() {
        for (bedrock_reason, expected) in [
            ("end_turn", "stop"),
            ("stop_sequence", "stop"),
            ("tool_use", "tool_calls"),
            ("max_tokens", "length"),
            ("content_filtered", "content_filter"),
            ("guardrail_intervened", "content_filter"),
            ("model_context_window_exceeded", "length"),
        ] {
            let bedrock = serde_json::json!({
                "output": {"message": {"content": [{"text": "hi"}]}},
                "stopReason": bedrock_reason,
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}
            });
            let body = serde_json::to_vec(&bedrock).unwrap();
            let result: Value = serde_json::from_slice(&transform_response(&body, MODEL, ID).unwrap()).unwrap();
            assert_eq!(
                result["choices"][0]["finish_reason"], expected,
                "stopReason={bedrock_reason}"
            );
        }
        let body = serde_json::json!({
            "output": {"message": {"content": [{"text": "hi"}]}},
            "stopReason": "unknown_future_reason"
        });
        let error = transform_response(body.to_string().as_bytes(), MODEL, ID).unwrap_err();
        assert!(error.contains("unknown_future_reason"), "{error}");
    }

    #[test]
    fn transform_response_missing_output_is_rejected() {
        let bedrock = serde_json::json!({
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}
        });
        let body = serde_json::to_vec(&bedrock).unwrap();
        let error = transform_response(&body, MODEL, ID).unwrap_err();
        assert!(error.contains("output.message"));
    }

    #[test]
    fn transform_response_invalid_json_errors() {
        assert!(transform_response(b"not json", MODEL, ID).is_err());
    }

    fn cached_usage_response(usage: &str) -> Value {
        let body = format!(
            r#"{{"output":{{"message":{{"role":"assistant","content":[{{"text":"Hi"}}]}}}},"stopReason":"end_turn","usage":{usage}}}"#
        );
        serde_json::from_slice(&transform_response(body.as_bytes(), MODEL, ID).unwrap()).unwrap()
    }

    #[test]
    fn transform_response_maps_cache_counters() {
        let result = cached_usage_response(
            r#"{"inputTokens":10,"outputTokens":20,"cacheReadInputTokens":200,"cacheWriteInputTokens":100,"totalTokens":330}"#,
        );

        assert_eq!(
            result["usage"]["prompt_tokens"], 310,
            "uncached 10 + read 200 + write 100"
        );
        assert_eq!(result["usage"]["completion_tokens"], 20);
        assert_eq!(result["usage"]["total_tokens"], 330);
        assert_eq!(result["usage"]["prompt_tokens_details"]["cached_tokens"], 200);
        assert_eq!(result["usage"]["prompt_tokens_details"]["cache_write_tokens"], 100);
    }

    #[test]
    fn transform_response_carries_only_reported_cache_counters() {
        let result = cached_usage_response(
            r#"{"inputTokens":9,"outputTokens":214,"cacheReadInputTokens":1066,"totalTokens":1289}"#,
        );

        assert_eq!(result["usage"]["prompt_tokens"], 1075);
        assert_eq!(
            result["usage"]["prompt_tokens_details"],
            serde_json::json!({"cached_tokens": 1066})
        );

        let result = cached_usage_response(r#"{"inputTokens":9,"outputTokens":1,"cacheWriteInputTokens":50}"#);

        assert_eq!(result["usage"]["prompt_tokens"], 59);
        assert_eq!(
            result["usage"]["total_tokens"], 60,
            "fallback total includes cache writes"
        );
        assert_eq!(
            result["usage"]["prompt_tokens_details"],
            serde_json::json!({"cache_write_tokens": 50})
        );
    }

    #[test]
    fn transform_response_without_cache_counters_omits_details() {
        let result = cached_usage_response(r#"{"inputTokens":7,"outputTokens":2,"totalTokens":9}"#);

        assert_eq!(result["usage"]["prompt_tokens"], 7);
        assert!(result["usage"].get("prompt_tokens_details").is_none());
    }

    // ── Streaming: messageStart ────────────────────────────────────────────

    #[test]
    fn stream_message_start_emits_role_delta() {
        let msg = decoded_msg("messageStart", br#"{"role":"assistant"}"#);
        let mut state = StreamState::default();
        let bytes = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap().unwrap();
        let chunk: Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["created"], state.created);
        assert_eq!(chunk["choices"][0]["delta"]["role"], "assistant");
        assert!(chunk["choices"][0]["logprobs"].is_null());
        assert!(state.role_emitted);
    }

    // ── Streaming: contentBlockDelta (text) ───────────────────────────────

    #[test]
    fn stream_text_delta_emits_content() {
        let payload = br#"{"contentBlockIndex":0,"delta":{"text":"Hello!"}}"#;
        let msg = decoded_msg("contentBlockDelta", payload);
        let mut state = StreamState::default();
        let bytes = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap().unwrap();
        let chunk: Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(chunk["choices"][0]["delta"]["content"], "Hello!");
        assert!(chunk["choices"][0]["finish_reason"].is_null());
    }

    // ── Streaming: contentBlockStart (toolUse) ────────────────────────────

    #[test]
    fn stream_tool_block_start_emits_tool_call_header() {
        let payload = br#"{"contentBlockIndex":1,"start":{"toolUse":{"toolUseId":"tc1","name":"lookup"}}}"#;
        let msg = decoded_msg("contentBlockStart", payload);
        let mut state = StreamState::default();
        let bytes = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap().unwrap();
        let chunk: Value = serde_json::from_slice(&bytes).unwrap();

        let tc = &chunk["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc["id"], "tc1");
        assert_eq!(tc["function"]["name"], "lookup");
        assert_eq!(state.tool_call_index, 1);
    }

    // ── Streaming: contentBlockDelta (toolUse arguments) ──────────────────

    #[test]
    fn stream_tool_delta_emits_partial_arguments() {
        let payload = br#"{"contentBlockIndex":1,"delta":{"toolUse":{"input":"{\"city\":"}}}"#;
        let msg = decoded_msg("contentBlockDelta", payload);
        let mut state = StreamState {
            tool_call_index: 1,
            ..Default::default()
        };
        let bytes = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap().unwrap();
        let chunk: Value = serde_json::from_slice(&bytes).unwrap();

        let tc = &chunk["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc["index"], 0); // saturating_sub(1)
        assert_eq!(tc["function"]["arguments"], "{\"city\":");
    }

    // ── Streaming: contentBlockStop ───────────────────────────────────────

    #[test]
    fn stream_content_block_stop_produces_no_output() {
        let msg = decoded_msg("contentBlockStop", br#"{"contentBlockIndex":0}"#);
        let mut state = StreamState::default();
        let result = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap();
        assert!(result.is_none());
    }

    // ── Streaming: messageStop ────────────────────────────────────────────

    #[test]
    fn stream_message_stop_emits_finish_reason() {
        let payload = br#"{"stopReason":"end_turn","additionalModelResponseFields":null}"#;
        let msg = decoded_msg("messageStop", payload);
        let mut state = StreamState::default();
        let bytes = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap().unwrap();
        let chunk: Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(chunk["choices"][0]["finish_reason"], "stop");
        assert_eq!(state.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn stream_message_stop_tool_use_finish_reason() {
        let msg = decoded_msg("messageStop", br#"{"stopReason":"tool_use"}"#);
        let mut state = StreamState::default();
        let bytes = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap().unwrap();
        let chunk: Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(chunk["choices"][0]["finish_reason"], "tool_calls");
    }

    // ── Streaming: metadata ───────────────────────────────────────────────

    #[test]
    fn stream_metadata_emits_usage_chunk() {
        let payload = br#"{"usage":{"inputTokens":10,"outputTokens":5,"totalTokens":15},"metrics":{"latencyMs":200}}"#;
        let msg = decoded_msg("metadata", payload);
        let mut state = StreamState::default();
        let bytes = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap().unwrap();
        let chunk: Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(chunk["created"], state.created);
        assert_eq!(chunk["usage"]["prompt_tokens"], 10);
        assert_eq!(chunk["usage"]["completion_tokens"], 5);
        assert_eq!(chunk["usage"]["total_tokens"], 15);
        assert!(chunk["choices"].as_array().unwrap().is_empty());
    }

    #[test]
    fn stream_metadata_maps_cache_counters() {
        let payload = br#"{"usage":{"inputTokens":10,"outputTokens":5,"cacheReadInputTokens":200,"cacheWriteInputTokens":100,"totalTokens":315},"metrics":{"latencyMs":200}}"#;
        let msg = decoded_msg("metadata", payload);
        let mut state = StreamState::default();
        let bytes = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap().unwrap();
        let chunk: Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(chunk["usage"]["prompt_tokens"], 310);
        assert_eq!(chunk["usage"]["completion_tokens"], 5);
        assert_eq!(chunk["usage"]["total_tokens"], 315);
        assert_eq!(chunk["usage"]["prompt_tokens_details"]["cached_tokens"], 200);
        assert_eq!(chunk["usage"]["prompt_tokens_details"]["cache_write_tokens"], 100);
    }

    // ── Streaming: exception frame ────────────────────────────────────────

    #[test]
    fn stream_exception_emits_error_chunk() {
        let msg = decoded_exception("throttlingException", br#"{"message":"Too many requests"}"#);
        let mut state = StreamState::default();
        let bytes = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap().unwrap();
        let chunk: Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(chunk["created"], state.created);
        assert!(chunk["choices"][0]["logprobs"].is_null());
        assert_eq!(chunk["error"]["message"], "Too many requests");
        assert_eq!(chunk["error"]["code"], "throttlingException");
    }

    // ── Streaming: unknown event type ─────────────────────────────────────

    #[test]
    fn stream_unknown_event_produces_no_output() {
        let msg = decoded_msg("someFutureEvent", b"{}");
        let mut state = StreamState::default();
        let result = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap();
        assert!(result.is_none());
    }

    // ── Streaming: contentBlockDelta (reasoning and unrepresentable) ──────

    #[test]
    fn stream_reasoning_delta_emits_reasoning() {
        let msg = decoded_msg(
            "contentBlockDelta",
            br#"{"contentBlockIndex":0,"delta":{"reasoningContent":{"text":"Thinking"}}}"#,
        );
        let mut state = StreamState::default();
        let bytes = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap().unwrap();
        let chunk: Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(
            chunk["choices"][0]["delta"]["reasoning"], "Thinking",
            "reasoning text must surface in the vLLM reasoning delta field"
        );
        assert!(chunk["choices"][0]["delta"].get("content").is_none());
        assert!(chunk["choices"][0]["finish_reason"].is_null());
    }

    #[test]
    fn stream_reasoning_metadata_deltas_produce_no_output() {
        for payload in [
            br#"{"contentBlockIndex":0,"delta":{"reasoningContent":{"signature":"opaque"}}}"#.as_slice(),
            br#"{"contentBlockIndex":0,"delta":{"reasoningContent":{"redactedContent":"b3BhcXVl"}}}"#,
        ] {
            let msg = decoded_msg("contentBlockDelta", payload);
            let mut state = StreamState::default();
            let result = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap();
            assert!(result.is_none(), "continuation metadata has no Chat Completions field");
        }
    }

    #[test]
    fn stream_unrepresentable_deltas_are_rejected() {
        for (variant, payload) in [
            (
                "citation",
                br#"{"contentBlockIndex":0,"delta":{"citation":{"title":"doc","location":{}}}}"#.as_slice(),
            ),
            (
                "toolResult",
                br#"{"contentBlockIndex":0,"delta":{"toolResult":[{"text":"result"}]}}"#,
            ),
            ("image", br#"{"contentBlockIndex":0,"delta":{"image":{}}}"#),
        ] {
            let msg = decoded_msg("contentBlockDelta", payload);
            let mut state = StreamState::default();
            let error = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap_err();
            assert_eq!(
                error,
                format!("contentBlockDelta variant `{variant}` has no Chat Completions representation")
            );
        }
    }

    #[test]
    fn stream_malformed_reasoning_deltas_are_rejected() {
        for (payload, expected) in [
            (
                br#"{"delta":{"reasoningContent":"Thinking"}}"#.as_slice(),
                "contentBlockDelta reasoningContent must be an object",
            ),
            (
                br#"{"delta":{"reasoningContent":{}}}"#,
                "contentBlockDelta reasoningContent must contain exactly one union variant",
            ),
            (
                br#"{"delta":{"reasoningContent":{"text":"a","signature":"b"}}}"#,
                "contentBlockDelta reasoningContent must contain exactly one union variant",
            ),
            (
                br#"{"delta":{"reasoningContent":{"text":7}}}"#,
                "unsupported Bedrock reasoningContent delta variant",
            ),
            (
                br#"{"delta":{"reasoningContent":{"futureVariant":"opaque"}}}"#,
                "unsupported Bedrock reasoningContent delta variant",
            ),
        ] {
            let msg = decoded_msg("contentBlockDelta", payload);
            let mut state = StreamState::default();
            let error = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap_err();
            assert_eq!(error, expected);
        }
    }

    #[test]
    fn stream_delta_must_contain_one_union_variant() {
        for payload in [
            br#"{"delta":{}}"#.as_slice(),
            br#"{"delta":{"text":"Hello","reasoningContent":{"text":"Thinking"}}}"#,
        ] {
            let msg = decoded_msg("contentBlockDelta", payload);
            let mut state = StreamState::default();
            let error = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap_err();
            assert_eq!(error, "contentBlockDelta delta must contain exactly one union variant");
        }
    }

    #[test]
    fn finite_and_streaming_reasoning_agree() {
        let finite = serde_json::json!({
            "output": {"message": {"content": [
                {"reasoningContent": {"reasoningText": {"text": "Thinking", "signature": "opaque"}}},
                {"text": "Paris"}
            ]}},
            "stopReason": "end_turn"
        });
        let finite: Value =
            serde_json::from_slice(&transform_response(finite.to_string().as_bytes(), MODEL, ID).unwrap()).unwrap();

        let mut state = StreamState::default();
        let mut streamed_reasoning = String::new();
        for payload in [
            br#"{"delta":{"reasoningContent":{"text":"Think"}}}"#.as_slice(),
            br#"{"delta":{"reasoningContent":{"text":"ing"}}}"#,
            br#"{"delta":{"reasoningContent":{"signature":"opaque"}}}"#,
        ] {
            let msg = decoded_msg("contentBlockDelta", payload);
            if let Some(bytes) = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap() {
                let chunk: Value = serde_json::from_slice(&bytes).unwrap();
                streamed_reasoning.push_str(chunk["choices"][0]["delta"]["reasoning"].as_str().unwrap());
            }
        }

        assert_eq!(
            finite["choices"][0]["message"]["reasoning"], streamed_reasoning,
            "finite and streaming paths must surface the same reasoning"
        );
    }

    #[cfg(any(feature = "openai-responses", feature = "mcp-client"))]
    #[test]
    fn stream_reasoning_metadata_logs_no_content() {
        let marker = "PRAXIS-REASONING-MARKER-9b2d";
        let payload = format!(r#"{{"delta":{{"reasoningContent":{{"signature":"{marker}"}}}}}}"#);
        let msg = decoded_msg("contentBlockDelta", payload.as_bytes());
        let mut state = StreamState::default();

        let logs = crate::test_utils::capture_log_output(|| {
            assert!(transform_stream_event(&msg, MODEL, ID, &mut state).unwrap().is_none());
        });

        assert!(
            logs.contains("variant=\"signature\""),
            "omitted variant should be logged: {logs}"
        );
        assert!(!logs.contains(marker), "reasoning content must not reach logs: {logs}");
    }

    #[test]
    fn malformed_stream_event_payloads_are_rejected() {
        for event_type in ["contentBlockStart", "contentBlockDelta", "messageStop", "metadata"] {
            let msg = decoded_msg(event_type, b"not-json");
            let mut state = StreamState::default();
            let error = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap_err();
            assert!(error.contains(event_type), "unexpected error for {event_type}: {error}");
        }
    }

    #[test]
    fn message_stop_without_reason_is_rejected() {
        let msg = decoded_msg("messageStop", b"{}");
        let mut state = StreamState::default();
        let error = transform_stream_event(&msg, MODEL, ID, &mut state).unwrap_err();
        assert!(error.contains("stopReason"));
        assert!(state.finish_reason.is_none());
    }

    // ── map_stop_reason exhaustive ────────────────────────────────────────

    #[test]
    fn stop_reason_mapping_complete() {
        assert_eq!(map_stop_reason("end_turn"), "stop");
        assert_eq!(map_stop_reason("stop_sequence"), "stop");
        assert_eq!(map_stop_reason("tool_use"), "tool_calls");
        assert_eq!(map_stop_reason("max_tokens"), "length");
        assert_eq!(map_stop_reason("model_context_window_exceeded"), "length");
        assert_eq!(map_stop_reason("content_filtered"), "content_filter");
        assert_eq!(map_stop_reason("guardrail_intervened"), "content_filter");
        assert_eq!(map_stop_reason("malformed_tool_use"), "stop");
        assert_eq!(map_stop_reason(""), "stop");
    }
}
