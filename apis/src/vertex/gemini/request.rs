// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! OpenAI Chat Completions to Vertex AI Gemini request transformation.
//!
//! Translates the full request body: messages → contents, role mapping,
//! parameter nesting under `generationConfig`, tool definitions, and
//! `stream` flag extraction for URL path selection.

use std::{borrow::Cow, collections::HashMap};

use serde_json::{Map, Value};

// -----------------------------------------------------------------------------
// Public Entry Point
// -----------------------------------------------------------------------------

/// Result of a request transformation.
#[derive(Debug)]
pub(crate) struct TransformResult {
    /// Transformed request body bytes in Gemini `generateContent` format.
    pub body: Vec<u8>,
    /// The model name extracted from the original request, used for URL
    /// path construction.
    pub model: String,
    /// Whether the client requested streaming (`stream: true`).
    pub stream: bool,
    /// OpenAI `stream_options.include_usage`. Vertex has no equivalent;
    /// the response path emits a trailing usage chunk when this is set.
    pub include_usage: bool,
    /// Number of candidates expected in a successful response.
    ///
    /// The streaming response path uses this to reject an EOF where only a
    /// subset of the requested candidates reached a terminal finish reason.
    pub candidate_count: u64,
}

/// Transform an OpenAI Chat Completions request body into Vertex AI
/// Gemini `generateContent` format.
///
/// Returns the transformed body, the extracted model name, and the
/// streaming flag. The caller uses `model` and `stream` to construct
/// the Vertex AI endpoint path.
///
/// # Errors
///
/// Returns a human-readable error string when the body is not valid
/// JSON or is missing required fields.
pub(crate) fn transform_request(
    body: &[u8],
    allow_lossy_features: &[super::lossy_feature::LossyFeature],
) -> Result<TransformResult, String> {
    let mut value: Value = serde_json::from_slice(body).map_err(|e| format!("invalid JSON: {e}"))?;

    let Some(obj) = value.as_object_mut() else {
        return Err("request body is not a JSON object".to_owned());
    };
    validate_request_fields(obj, allow_lossy_features)?;

    let (model, stream, include_usage, candidate_count) = extract_request_options(obj)?;

    let mut gemini = Map::new();

    // Messages → contents + systemInstruction
    let (contents, system_instruction) = convert_messages(obj)?;
    gemini.insert("contents".to_owned(), Value::Array(contents));
    if let Some(instruction) = system_instruction {
        gemini.insert("systemInstruction".to_owned(), instruction);
    }

    // Parameters → generationConfig
    let gen_config = build_generation_config(obj);
    if !gen_config.is_empty() {
        gemini.insert("generationConfig".to_owned(), Value::Object(gen_config));
    }

    // Tools → tools
    if let Some(tools) = convert_tools(obj)? {
        gemini.insert("tools".to_owned(), tools);
    }

    // Tool choice → toolConfig
    if let Some(tool_config) = convert_tool_choice(obj)? {
        gemini.insert("toolConfig".to_owned(), tool_config);
    }

    let body = serde_json::to_vec(&Value::Object(gemini)).map_err(|e| format!("serialization failed: {e}"))?;

    Ok(TransformResult {
        body,
        model,
        stream,
        include_usage,
        candidate_count,
    })
}

/// Reject fields this full-body adapter would otherwise silently discard.
#[expect(clippy::too_many_lines, reason = "sequential validation of request fields")]
fn validate_request_fields(
    obj: &Map<String, Value>,
    allow_lossy_features: &[super::lossy_feature::LossyFeature],
) -> Result<(), String> {
    for (field, value) in obj {
        if matches!(
            field.as_str(),
            "model"
                | "messages"
                | "stream"
                | "stream_options"
                | "max_tokens"
                | "max_completion_tokens"
                | "temperature"
                | "top_p"
                | "stop"
                | "presence_penalty"
                | "frequency_penalty"
                | "seed"
                | "n"
                | "top_logprobs"
                | "logprobs"
                | "response_format"
                | "tools"
                | "tool_choice"
        ) || value.is_null()
            || matches!(
                (field.as_str(), value),
                ("parallel_tool_calls", Value::Bool(true)) | ("store", Value::Bool(false))
            )
        {
            continue;
        }
        return Err(format!(
            "`{field}` cannot be translated to Vertex Gemini. Omit `{field}` from the request."
        ));
    }
    if let Some(stop) = obj.get("stop").filter(|value| !value.is_null())
        && !stop.is_string()
        && !stop
            .as_array()
            .is_some_and(|values| values.iter().all(Value::is_string))
    {
        return Err("`stop` must be a string or array of strings".to_owned());
    }
    if let Some(logprobs) = obj.get("logprobs").filter(|value| !value.is_null())
        && !logprobs.is_boolean()
    {
        return Err("`logprobs` must be a boolean".to_owned());
    }
    if let Some(format) = obj.get("response_format").filter(|value| !value.is_null()) {
        let format = format.as_object().ok_or("`response_format` must be an object")?;
        match format.get("type").and_then(Value::as_str) {
            Some("text" | "json_object") => {},
            Some("json_schema") => {
                let schema = format
                    .get("json_schema")
                    .and_then(Value::as_object)
                    .filter(|schema| schema.contains_key("schema"))
                    .ok_or("Provide `response_format.json_schema.schema` for JSON Schema output.")?;
                let strict = match schema.get("strict") {
                    None | Some(Value::Null) => false,
                    Some(Value::Bool(strict)) => *strict,
                    _ => return Err("Set `response_format.json_schema.strict` to a boolean or omit it.".to_owned()),
                };
                if strict {
                    crate::lossy_translation::require_opt_in(
                        allow_lossy_features,
                        &super::lossy_feature::LossyFeature::StrictJsonSchema,
                        "`response_format.json_schema.strict` cannot be preserved by Vertex Gemini translation. Ask your administrator to enable lossy translation for this feature.",
                    )?;
                }
            },
            _ => return Err("unsupported `response_format` for Vertex Gemini translation. Use `text`, `json_object`, or `json_schema` with `json_schema.schema`.".to_owned()),
        }
    }
    if let Some(options) = obj.get("stream_options").filter(|value| !value.is_null()) {
        let options = options.as_object().ok_or("`stream_options` must be an object")?;
        if let Some(field) = options.keys().find(|key| *key != "include_usage") {
            return Err(format!(
                "Omit `stream_options.{field}`. Vertex Gemini translation only supports `stream_options.include_usage`."
            ));
        }
    }
    Ok(())
}

/// Extract fields that control upstream routing and streaming lifecycle.
fn extract_request_options(obj: &Map<String, Value>) -> Result<(String, bool, bool, u64), String> {
    let model = extract_model(obj)?;
    let stream = extract_stream_flag(obj)?;
    let include_usage = include_usage_requested(obj, stream)?;
    Ok((model, stream, include_usage, expected_candidate_count(obj)))
}

/// Extract and validate the `model` field from the request body.
///
/// The model name is interpolated into the Vertex AI URL path, so it must
/// not contain characters that could produce a malformed or traversable URL.
fn extract_model(obj: &Map<String, Value>) -> Result<String, String> {
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| "request body must contain a \"model\" field".to_owned())?;

    let trimmed = model.trim();

    if trimmed.is_empty() {
        return Err("model name must not be empty or whitespace-only".to_owned());
    }

    if trimmed
        .bytes()
        .any(|b| !b.is_ascii_alphanumeric() && b != b'-' && b != b'.' && b != b'_')
    {
        return Err("model name must contain only alphanumeric, '-', '.', or '_' characters".to_owned());
    }

    Ok(trimmed.to_owned())
}

/// Extract and validate the `stream` field from the request body.
///
/// `stream` is proxy-critical: it determines which Vertex endpoint is
/// called and whether the response is SSE. A non-boolean value (e.g.
/// `"stream": "true"`) silently becoming `false` would give the client
/// a full JSON blob instead of the expected SSE stream, which is a hard
/// to debug contract violation. Absent or `null` both mean `false` per
/// the OpenAI specification.
fn extract_stream_flag(obj: &Map<String, Value>) -> Result<bool, String> {
    match obj.get("stream") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err("\"stream\" must be a boolean or null".to_owned()),
    }
}

/// Extract `stream_options.include_usage` from the request.
///
/// Returns `Err` when `stream_options` is used without streaming, is not an
/// object, or contains a non-boolean `include_usage` value.
fn include_usage_requested(obj: &Map<String, Value>, stream: bool) -> Result<bool, String> {
    let stream_options = match obj.get("stream_options") {
        None | Some(Value::Null) => return Ok(false),
        Some(Value::Object(options)) => options,
        Some(_) => return Err("\"stream_options\" must be an object or null".to_owned()),
    };
    if !stream {
        return Err("\"stream_options\" requires \"stream\": true".to_owned());
    }
    let Some(include_usage) = stream_options.get("include_usage") else {
        return Ok(false);
    };
    match include_usage {
        Value::Bool(b) => Ok(*b),
        Value::Null => Ok(false),
        other => {
            let kind = match other {
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
                Value::Bool(_) | Value::Null => unreachable!("handled above"),
            };
            Err(format!(
                "\"stream_options.include_usage\" must be a boolean, got {kind}"
            ))
        },
    }
}

/// Return the number of terminal candidates expected from a successful stream.
fn expected_candidate_count(obj: &Map<String, Value>) -> u64 {
    obj.get("n")
        .and_then(Value::as_u64)
        .filter(|count| *count > 0)
        .unwrap_or(1)
}

// -----------------------------------------------------------------------------
// Message Conversion
// -----------------------------------------------------------------------------

/// Convert OpenAI `messages` array into Gemini `contents` and an
/// optional `systemInstruction`.
///
/// Returns `(contents, system_instruction)`.
///
/// Role mapping:
/// - `system` / `developer` → extracted into `systemInstruction`
/// - `user` → `role: "user"`
/// - `assistant` → `role: "model"`
/// - `tool` / `function` → `role: "user"` with `functionResponse` part
fn convert_messages(obj: &mut Map<String, Value>) -> Result<(Vec<Value>, Option<Value>), String> {
    let Some(Value::Array(mut messages)) = obj.remove("messages") else {
        return Err("`messages` must be an array".to_owned());
    };

    let mut contents = Vec::new();
    let mut system_parts = Vec::new();
    // Request-local: populated while traversing assistant tool calls so each
    // tool result resolves its function name with one lookup instead of
    // rescanning history per result.
    let mut tool_call_names = ToolCallNameIndex::new();

    for i in 0..messages.len() {
        let (prior, current_and_rest) = messages.split_at_mut(i);
        let Some(msg) = current_and_rest.first_mut() else {
            continue;
        };
        convert_one_message(&mut contents, &mut system_parts, &mut tool_call_names, prior, msg)?;
    }

    let system_instruction = if system_parts.is_empty() {
        None
    } else {
        // Move the collected parts into their wrapper. `json!` would serialize
        // the value and re-parse it, copying every system string.
        let mut instruction = Map::new();
        instruction.insert("parts".to_owned(), Value::Array(system_parts));
        Some(Value::Object(instruction))
    };

    Ok((contents, system_instruction))
}

/// Translate a single OpenAI message into `contents` or `system_parts`.
///
/// `tool_call_names` accumulates the tool-call declarations seen so far; it
/// is only ever updated by the `assistant` arm and read by the
/// `tool`/`function` arm, so results can only resolve against preceding
/// declarations.
fn convert_one_message(
    contents: &mut Vec<Value>,
    system_parts: &mut Vec<Value>,
    tool_call_names: &mut ToolCallNameIndex,
    prior: &[Value],
    msg: &mut Value,
) -> Result<(), String> {
    let role = msg
        .get("role")
        .and_then(Value::as_str)
        .ok_or("message is missing a string `role`")?;
    validate_message_fields(msg, role)?;
    match role {
        "system" | "developer" => collect_system_parts(system_parts, msg)?,
        "user" => convert_user_message(contents, msg)?,
        "assistant" => convert_assistant_message(contents, tool_call_names, msg)?,
        "tool" | "function" => {
            let is_continuation = is_tool_result_continuation(prior);
            convert_tool_result(contents, tool_call_names, msg, is_continuation)?;
        },
        _ => {
            return Err(format!(
                "unsupported message role `{role}`. Use `system`, `developer`, `user`, `assistant`, `tool`, or `function`."
            ));
        },
    }
    Ok(())
}

/// Reject message fields that the role-specific Gemini conversion would drop.
fn validate_message_fields(msg: &Value, role: &str) -> Result<(), String> {
    let Some(fields) = msg.as_object() else {
        return Err("message must be an object".to_owned());
    };
    let allowed: &[&str] = match role {
        "system" | "developer" | "user" => &["role", "content"],
        "assistant" => &["role", "content", "tool_calls"],
        "tool" => &["role", "content", "tool_call_id", "name"],
        "function" => &["role", "content", "name"],
        _ => return Ok(()),
    };
    if let Some((field, _)) = fields
        .iter()
        .find(|(key, value)| !allowed.contains(&key.as_str()) && !value.is_null())
    {
        return Err(format!(
            "unsupported `{role}` message field `{field}` for Vertex Gemini translation. Omit it from `messages`."
        ));
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// System Messages
// -----------------------------------------------------------------------------

/// Collect system/developer message content into `systemInstruction` parts.
fn collect_system_parts(parts: &mut Vec<Value>, msg: &mut Value) -> Result<(), String> {
    match msg.get_mut("content") {
        Some(Value::String(text)) => {
            if !text.is_empty() {
                let mut part = Map::new();
                part.insert("text".to_owned(), Value::String(std::mem::take(text)));
                parts.push(Value::Object(part));
            }
        },
        Some(Value::Array(content_parts)) => {
            for part in content_parts.iter_mut() {
                if part.get("type").and_then(Value::as_str) != Some("text") {
                    return Err("unsupported system content part. Use text parts in system messages.".to_owned());
                }
                let text = part.get_mut("text").ok_or("system text part is missing `text`")?;
                // A non-string `text` is malformed, not empty: reject it rather
                // than silently dropping the part from the instruction.
                if !text.is_string() {
                    return Err("system text part is missing `text`".to_owned());
                }
                if text.as_str().is_some_and(|s| !s.is_empty()) {
                    let mut map = Map::new();
                    map.insert("text".to_owned(), text.take());
                    parts.push(Value::Object(map));
                }
            }
        },
        _ => return Err("system message `content` must be a string or array".to_owned()),
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// User Messages
// -----------------------------------------------------------------------------

/// Convert a `user` role message to a Gemini content entry.
fn convert_user_message(contents: &mut Vec<Value>, msg: &mut Value) -> Result<(), String> {
    let parts = match msg.get_mut("content") {
        Some(Value::String(text)) => {
            let mut part = Map::new();
            part.insert("text".to_owned(), Value::String(std::mem::take(text)));
            vec![Value::Object(part)]
        },
        Some(Value::Array(content_parts)) => convert_multipart_content(content_parts)?,
        _ => return Err("user message `content` must be a string or array".to_owned()),
    };

    if !parts.is_empty() {
        let mut map = Map::new();
        map.insert("role".to_owned(), Value::String("user".to_owned()));
        map.insert("parts".to_owned(), Value::Array(parts));
        contents.push(Value::Object(map));
    }
    Ok(())
}

/// Allocation-free discriminator for OpenAI content-part `type` values.
///
/// Reading the discriminator as a borrowed `&str` would keep `part`
/// immutably borrowed across the `match`, blocking the `get_mut` calls each
/// arm needs. Copying the small string just to select an arm allocates per
/// content part, so classify into this `Copy` enum instead and re-read the
/// raw string only on the error path.
#[derive(Clone, Copy, PartialEq, Eq)]
enum UserPartKind {
    /// A `text` part.
    Text,
    /// An `image_url` part.
    ImageUrl,
}

impl UserPartKind {
    /// Classify a content part, or return its raw `type` for the error message.
    fn classify(part: &Value) -> Result<Self, String> {
        match part.get("type").and_then(Value::as_str) {
            Some("text") => Ok(Self::Text),
            Some("image_url") => Ok(Self::ImageUrl),
            other => Err(format!(
                "unsupported user content part type `{}`. Use `text` or `image_url` parts.",
                other.unwrap_or("<missing>")
            )),
        }
    }
}

/// Convert OpenAI multipart content array to Gemini parts.
///
/// Handles `text`, `image_url` (both URLs and base64 data URIs).
fn convert_multipart_content(content_parts: &mut [Value]) -> Result<Vec<Value>, String> {
    let mut parts = Vec::new();

    for part in content_parts.iter_mut() {
        match UserPartKind::classify(part)? {
            UserPartKind::Text => {
                let text = part
                    .get_mut("text")
                    .ok_or("text content part is missing `text`")?
                    .take();
                if !text.is_string() {
                    return Err("text content part is missing `text`".to_owned());
                }
                let mut map = Map::new();
                map.insert("text".to_owned(), text);
                parts.push(Value::Object(map));
            },
            UserPartKind::ImageUrl => {
                if part
                    .get("image_url")
                    .and_then(|image| image.get("detail"))
                    .is_some_and(|detail| !detail.is_null() && detail != "auto")
                {
                    return Err(
                        "image_url detail cannot be translated to Vertex Gemini. Omit `image_url.detail`.".to_owned(),
                    );
                }
                parts.push(convert_image_url(part.take()).ok_or(INVALID_IMAGE_URL)?);
            },
        }
    }

    Ok(parts)
}

/// Client guidance for a missing URL string or malformed inline image URL.
const INVALID_IMAGE_URL: &str =
    "Set `image_url.url` to a URL string, or use `data:<mime>;base64,<data>` for an inline image.";

/// Convert an OpenAI `image_url` content part to a Gemini `inlineData`
/// or `fileData` part.
///
/// - `data:{mime};base64,{data}` → `inlineData` with `mimeType` + `data`
/// - `https://...` → `fileData` with `mimeType` guessed + `fileUri`
fn convert_image_url(part: Value) -> Option<Value> {
    let Value::Object(mut part) = part else {
        return None;
    };
    let Some(Value::Object(mut image_url)) = part.remove("image_url") else {
        return None;
    };
    let Some(Value::String(mut url)) = image_url.remove("url") else {
        return None;
    };

    if let Some(rest) = url.strip_prefix("data:") {
        let delimiter = ";base64,";
        let (mime, data) = rest.split_once(delimiter)?;
        let mime = mime.to_owned();
        let data_start = url.len() - data.len();
        url.drain(..data_start);

        let mut inline_data = Map::new();
        inline_data.insert("mimeType".to_owned(), Value::String(mime));
        inline_data.insert("data".to_owned(), Value::String(url));
        let mut part = Map::new();
        part.insert("inlineData".to_owned(), Value::Object(inline_data));
        Some(Value::Object(part))
    } else {
        let mime = guess_mime_type(&url).to_owned();
        let mut file_data = Map::new();
        file_data.insert("mimeType".to_owned(), Value::String(mime));
        file_data.insert("fileUri".to_owned(), Value::String(url));
        let mut part = Map::new();
        part.insert("fileData".to_owned(), Value::Object(file_data));
        Some(Value::Object(part))
    }
}

/// Best-effort MIME type guess from a URL extension.
fn guess_mime_type(url: &str) -> &'static str {
    let path = url.split('?').next().unwrap_or(url);
    if path.ends_with(".png") {
        "image/png"
    } else if path.ends_with(".gif") {
        "image/gif"
    } else if path.ends_with(".webp") {
        "image/webp"
    } else {
        "image/jpeg"
    }
}

// -----------------------------------------------------------------------------
// Assistant Messages
// -----------------------------------------------------------------------------

/// Convert an `assistant` role message to a Gemini `model` content entry.
///
/// Handles plain text, tool calls (`functionCall` parts), and any
/// `thoughtSignature` stashed on the tool call as `extra_content`.
///
/// Valid tool-call declarations are also recorded into `tool_call_names` so
/// later tool results can resolve their function names without rescanning
/// history.
fn convert_assistant_message(
    contents: &mut Vec<Value>,
    tool_call_names: &mut ToolCallNameIndex,
    msg: &mut Value,
) -> Result<(), String> {
    let mut parts = Vec::new();

    collect_assistant_content(&mut parts, msg.get_mut("content"))?;

    if let Some(tool_calls) = msg.get_mut("tool_calls").filter(|calls| !calls.is_null()) {
        let tool_calls = tool_calls
            .as_array_mut()
            .ok_or("assistant `tool_calls` must be an array")?;
        tool_call_names.record(tool_calls);
        for tc in tool_calls {
            parts.push(convert_tool_call(tc)?);
        }
    }

    if !parts.is_empty() {
        let mut map = Map::new();
        map.insert("role".to_owned(), Value::String("model".to_owned()));
        map.insert("parts".to_owned(), Value::Array(parts));
        contents.push(Value::Object(map));
    }

    Ok(())
}

/// Reject assistant content parts that Gemini cannot represent.
///
/// Kept separate from the mutation loop so the `type` discriminator is only
/// borrowed for the check and never copied per part.
fn validate_assistant_part(part: &Value) -> Result<(), String> {
    match part.get("type").and_then(Value::as_str) {
        Some("text") => Ok(()),
        Some("refusal") => Err("assistant refusal cannot be translated to Vertex Gemini. Remove the `refusal` part from the assistant message.".to_owned()),
        other => Err(format!(
            "unsupported assistant content part type `{}`. Use text parts in assistant messages.",
            other.unwrap_or("<missing>")
        )),
    }
}

/// Convert string or array-form assistant content into Gemini text parts.
#[expect(clippy::needless_pass_by_value, reason = "requires moving Option fields")]
fn collect_assistant_content(parts: &mut Vec<Value>, content: Option<&mut Value>) -> Result<(), String> {
    match content {
        Some(Value::String(text)) => {
            if !text.is_empty() {
                let mut map = Map::new();
                map.insert("text".to_owned(), Value::String(std::mem::take(text)));
                parts.push(Value::Object(map));
            }
        },
        Some(Value::Array(content_parts)) => {
            for part in content_parts.iter_mut() {
                validate_assistant_part(part)?;
                let text = part.get_mut("text").ok_or("assistant text part is missing `text`")?;
                // Reject malformed text instead of silently dropping the part.
                if !text.is_string() {
                    return Err("assistant text part is missing `text`".to_owned());
                }
                if text.as_str().is_some_and(|s| !s.is_empty()) {
                    let mut map = Map::new();
                    map.insert("text".to_owned(), text.take());
                    parts.push(Value::Object(map));
                }
            }
        },
        None | Some(Value::Null) => {},
        _ => return Err("assistant `content` must be a string, array, or null".to_owned()),
    }
    Ok(())
}

/// Convert a single OpenAI tool call to a Gemini `functionCall` part.
///
/// Copies `extra_content.google.thought_signature` onto the Part when present
/// (required by Gemini 3 for tool continuations). Returns `Err` when
/// `function.arguments` is absent, not valid JSON, or not a JSON object.
#[expect(
    clippy::too_many_lines,
    reason = "tool-call validation and construction share one boundary"
)]
fn convert_tool_call(tc: &mut Value) -> Result<Value, String> {
    if tc.get("type").and_then(Value::as_str) != Some("function") {
        return Err("only function tool calls can be translated to Vertex Gemini. Remove non-function calls from `messages[].tool_calls`.".to_owned());
    }

    // Take the function object out so its owned fields can be moved into the
    // generated `functionCall` instead of being serialized by `json!`.
    let Some(Value::Object(mut function)) = tc.get_mut("function").map(Value::take) else {
        return Err("tool call is missing required field function.name".to_owned());
    };
    let Some(Value::String(name)) = function.remove("name") else {
        return Err("tool call is missing required field function.name".to_owned());
    };

    let Some(Value::String(args_str)) = function.remove("arguments") else {
        return Err("tool call is missing required field function.arguments".to_owned());
    };

    let args: Value =
        serde_json::from_str(&args_str).map_err(|e| format!("tool call arguments are not valid JSON: {e}"))?;

    if !args.is_object() {
        return Err(format!(
            "tool call arguments must be a JSON object, got {kind}",
            kind = json_kind(&args),
        ));
    }

    let mut function_call = Map::new();
    function_call.insert("name".to_owned(), Value::String(name));
    function_call.insert("args".to_owned(), args);

    let mut part = Map::new();
    part.insert("functionCall".to_owned(), Value::Object(function_call));

    // Move any nested signature out of the disposable tool call.
    if let Some(sig) = tc
        .pointer_mut("/extra_content/google/thought_signature")
        .filter(|sig| !sig.is_null())
    {
        part.insert("thoughtSignature".to_owned(), sig.take());
    }

    Ok(Value::Object(part))
}

/// Return the JSON type name of a value for error messages.
fn json_kind(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

// -----------------------------------------------------------------------------
// Tool Result Messages
// -----------------------------------------------------------------------------

/// Returns `true` when `messages[index - 1]` is also a `tool`/`function` result.
fn is_tool_result_continuation(prior: &[Value]) -> bool {
    prior
        .last()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        .is_some_and(|r| r == "tool" || r == "function")
}

/// Convert a `tool` or `function` role message to a Gemini
/// `functionResponse` part.
///
/// Resolves the function name in order of preference:
/// 1. `msg["name"]` — present on deprecated `function` messages and some clients that add it to `tool` messages for
///    convenience
/// 2. `tool_call_id` → the nearest preceding assistant `tool_calls` entry with that id (via `tool_call_names`)
/// 3. Reject when neither source identifies the function.
///
/// When `append_to_last` is `true`, the part is appended to the last `contents`
/// entry rather than opening a new `user` turn (required for parallel tool calls).
fn convert_tool_result(
    contents: &mut Vec<Value>,
    tool_call_names: &ToolCallNameIndex,
    msg: &mut Value,
    append_to_last: bool,
) -> Result<(), String> {
    // Resolve the name first: it reads sibling fields of `content`, which is
    // moved out below.
    let name = resolve_tool_function_name(tool_call_names, msg)?;
    let content = tool_result_content(msg)?;

    let response: Value = if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&content) {
        Value::Object(map)
    } else {
        let mut wrapper = Map::new();
        wrapper.insert("result".to_owned(), Value::String(content.into_owned()));
        Value::Object(wrapper)
    };

    let mut function_response = Map::new();
    function_response.insert("name".to_owned(), Value::String(name));
    function_response.insert("response".to_owned(), response);

    let mut part_map = Map::new();
    part_map.insert("functionResponse".to_owned(), Value::Object(function_response));
    let part = Value::Object(part_map);

    if append_to_last
        && let Some(last) = contents.last_mut()
        && let Some(Value::Array(parts)) = last.get_mut("parts")
    {
        parts.push(part);
        return Ok(());
    }

    let mut turn = Map::new();
    turn.insert("role".to_owned(), Value::String("user".to_owned()));
    turn.insert("parts".to_owned(), Value::Array(vec![part]));
    contents.push(Value::Object(turn));

    Ok(())
}

/// Flatten an OpenAI tool-result into the text Gemini can carry.
///
/// The common single-string form is *moved* out of the disposable message
/// with [`std::mem::take`], so a large tool result is never copied. The
/// array form still has to join its parts, which is one unavoidable
/// allocation; a borrow of that joined text cannot outlive the local.
fn tool_result_content(msg: &mut Value) -> Result<Cow<'static, str>, String> {
    match msg.get_mut("content") {
        Some(Value::String(text)) => Ok(Cow::Owned(std::mem::take(text))),
        Some(Value::Array(parts)) => {
            let mut text_parts = Vec::with_capacity(parts.len());
            for part in parts.iter() {
                if part.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(
                        "unsupported tool result content part. Send the tool message content as text.".to_owned(),
                    );
                }
                text_parts.push(
                    part.get("text")
                        .and_then(Value::as_str)
                        .ok_or("tool result text part is missing `text`")?,
                );
            }
            Ok(Cow::Owned(text_parts.join("\n")))
        },
        _ => Err("tool result `content` must be a string or array of text parts".to_owned()),
    }
}

/// Resolve the function name for a tool/function result message.
///
/// Tries `msg["name"]` first (always present on deprecated `function`
/// messages, sometimes present on `tool` messages). Falls back to
/// `tool_call_names`, which holds the nearest preceding declaration for
/// the `tool_call_id`, so a reused id from a later round cannot steal an
/// earlier result.
fn resolve_tool_function_name(tool_call_names: &ToolCallNameIndex, msg: &mut Value) -> Result<String, String> {
    if let Some(Value::String(name)) = msg.get_mut("name")
        && !name.is_empty()
    {
        return Ok(std::mem::take(name));
    }

    let Some(tool_call_id) = msg.get("tool_call_id").and_then(Value::as_str) else {
        return Err("tool message requires `name` or `tool_call_id`".to_owned());
    };

    tool_call_names
        .resolve(tool_call_id)
        .map(str::to_owned)
        .ok_or_else(|| format!("tool message `tool_call_id` `{tool_call_id}` has no matching function call"))
}

/// Request-local index from tool-call IDs to declared function names.
///
/// Built during the forward traversal in [`convert_messages`]: each
/// assistant message's `tool_calls` entries are recorded in order, so a
/// later valid declaration overwrites an earlier one and lookups resolve to
/// the nearest preceding valid name — the same result the previous
/// per-result reverse scan produced, without rescanning history for every
/// tool result.
///
/// Keys and values are owned copies of the short tool-call id and function
/// name. They are copied rather than borrowed so the traversal can consume
/// the parsed message fields (large payloads are moved, never cloned); two
/// short strings per tool call is the bounded cost of that. The index only
/// ever holds declarations from messages traversed so far: a tool result
/// cannot be satisfied by an assistant call that appears later in the request.
struct ToolCallNameIndex {
    /// Tool-call ID → nearest preceding non-empty `function.name`.
    names: HashMap<String, String>,
}

impl ToolCallNameIndex {
    /// Create an empty index for one request translation.
    fn new() -> Self {
        Self { names: HashMap::new() }
    }

    /// Record one assistant message's `tool_calls` declarations in order.
    ///
    /// Skips entries without a string `id` or a non-empty string
    /// `function.name`, mirroring the previous reverse scan: a declaration
    /// with a missing or empty name never satisfies a lookup and never
    /// overwrites an earlier valid declaration for the same id. Recording
    /// runs on the raw array before per-call conversion; a conversion error
    /// aborts the whole translation, so partial recording is unobservable.
    fn record(&mut self, tool_calls: &mut [Value]) {
        for tc in tool_calls {
            // The function name still has to be copied: `function` stays in the
            // tool call for `convert_tool_call`, so it cannot be moved here.
            let Some(name) = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
            else {
                continue;
            };
            // `convert_tool_call` never reads the id, so move it into the index.
            let Some(Value::String(id)) = tc.as_object_mut().and_then(|map| map.remove("id")) else {
                continue;
            };
            self.names.insert(id, name);
        }
    }

    /// Resolve the function name declared by the nearest preceding tool
    /// call with this ID, if any.
    fn resolve(&self, tool_call_id: &str) -> Option<&str> {
        self.names.get(tool_call_id).map(String::as_str)
    }
}

// -----------------------------------------------------------------------------
// Generation Config
// -----------------------------------------------------------------------------

/// Build the Gemini `generationConfig` object from OpenAI parameters.
///
/// Maps:
/// - `max_tokens` / `max_completion_tokens` → `maxOutputTokens`
/// - `temperature` → `temperature`
/// - `top_p` → `topP`
/// - `stop` → `stopSequences`
/// - `presence_penalty` → `presencePenalty`
/// - `frequency_penalty` → `frequencyPenalty`
/// - `seed` → `seed`
/// - `response_format` → `responseMimeType` and optionally `responseJsonSchema`
fn build_generation_config(obj: &mut Map<String, Value>) -> Map<String, Value> {
    let mut config = Map::new();

    if let Some(v) = obj
        .remove("max_completion_tokens")
        .filter(|v| !v.is_null())
        .or_else(|| obj.remove("max_tokens").filter(|v| !v.is_null()))
    {
        config.insert("maxOutputTokens".to_owned(), v);
    }

    copy_generation_params(&mut config, obj);
    copy_stop_sequences(&mut config, obj);
    convert_response_format(&mut config, obj);

    config
}

/// Copy simple 1:1 generation parameters from OpenAI to Gemini names.
fn copy_generation_params(config: &mut Map<String, Value>, obj: &mut Map<String, Value>) {
    const MAPPINGS: &[(&str, &str)] = &[
        ("temperature", "temperature"),
        ("top_p", "topP"),
        ("presence_penalty", "presencePenalty"),
        ("frequency_penalty", "frequencyPenalty"),
        ("seed", "seed"),
        ("n", "candidateCount"),
        ("top_logprobs", "logprobs"),
    ];
    for &(openai, gemini) in MAPPINGS {
        if let Some(v) = obj.remove(openai) {
            config.insert(gemini.to_owned(), v);
        }
    }
    if obj.remove("logprobs") == Some(Value::Bool(true)) {
        config.insert("responseLogprobs".to_owned(), Value::Bool(true));
    }
}

/// Map `stop` (string or array) to Gemini `stopSequences`.
fn copy_stop_sequences(config: &mut Map<String, Value>, obj: &mut Map<String, Value>) {
    match obj.remove("stop") {
        Some(Value::Array(stops)) => {
            config.insert("stopSequences".to_owned(), Value::Array(stops));
        },
        Some(Value::String(s)) => {
            config.insert("stopSequences".to_owned(), Value::Array(vec![Value::String(s)]));
        },
        _ => {},
    }
}

/// Convert OpenAI `response_format` to Vertex generation configuration fields.
///
/// - `{"type": "json_object"}` → `responseMimeType`
/// - `{"type": "json_schema", "json_schema": {"schema": ...}}` → `responseMimeType` + `responseJsonSchema`
/// - `{"type": "text"}` → no-op (Gemini default)
fn convert_response_format(config: &mut Map<String, Value>, obj: &mut Map<String, Value>) {
    let Some(Value::Object(mut rf)) = obj.remove("response_format") else {
        return;
    };

    // `rf.remove("type")` moves the discriminator out, so selecting the arm
    // never allocates a copy of a request string.
    match rf.remove("type").as_ref().and_then(Value::as_str) {
        Some("json_object") => {
            config.insert(
                "responseMimeType".to_owned(),
                Value::String("application/json".to_owned()),
            );
        },
        Some("json_schema") => {
            if let Some(Value::Object(mut js)) = rf.remove("json_schema")
                && let Some(schema) = js.remove("schema")
            {
                config.insert(
                    "responseMimeType".to_owned(),
                    Value::String("application/json".to_owned()),
                );
                config.insert("responseJsonSchema".to_owned(), schema);
            }
        },
        _ => {},
    }
}

// -----------------------------------------------------------------------------
// Tool Definitions
// -----------------------------------------------------------------------------

/// Convert OpenAI `tools` array to Gemini `tools` with
/// `functionDeclarations`.
///
/// OpenAI wraps each tool in `{"type": "function", "function": {...}}`.
/// Gemini groups all functions under a single `tools` entry with
/// `functionDeclarations`.
#[expect(
    clippy::too_many_lines,
    reason = "validates and maps each tool declaration in one pass"
)]
fn convert_tools(obj: &mut Map<String, Value>) -> Result<Option<Value>, String> {
    let Some(mut tools_val) = obj.remove("tools") else {
        return Ok(None);
    };
    if tools_val.is_null() {
        return Ok(None);
    }
    let tools = tools_val.as_array_mut().ok_or("`tools` must be an array")?;

    let mut declarations = Vec::new();

    for tool in tools {
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            return Err(
                "unsupported tool type for Vertex Gemini translation. Use only `function` tools in `tools`.".to_owned(),
            );
        }

        let Some(Value::Object(mut function)) = tool.get_mut("function").map(Value::take) else {
            return Err("function tool requires a `function` object".to_owned());
        };

        let mut decl = Map::new();

        if let Some(name) = function.remove("name") {
            decl.insert("name".to_owned(), name);
        }

        if let Some(desc) = function.remove("description") {
            decl.insert("description".to_owned(), desc);
        }

        if let Some(params) = function.remove("parameters") {
            decl.insert("parametersJsonSchema".to_owned(), params);
        }

        if let Some((field, value)) = function.iter().find(|(key, value)| {
            !(matches!(key.as_str(), "name" | "description" | "parameters")
                || value.is_null()
                || (key.as_str() == "strict" && value.as_bool() == Some(false)))
        }) {
            if field == "strict" && value.as_bool() == Some(true) {
                return Err("Vertex Gemini translation cannot preserve strict tool schemas. Omit `tools[].function.strict` if strict enforcement is optional. If you need strict enforcement, ask your platform administrator to route the request to a backend that supports it.".to_owned());
            }
            return Err(format!(
                "Unsupported function tool field `{field}` for Vertex Gemini translation. Omit `tools[].function.{field}` from the request."
            ));
        }

        if !decl.get("name").is_some_and(Value::is_string) {
            return Err("function tool requires a string `name`".to_owned());
        }
        declarations.push(Value::Object(decl));
    }

    if declarations.is_empty() {
        return Ok(None);
    }

    let mut decl_map = Map::new();
    decl_map.insert("functionDeclarations".to_owned(), Value::Array(declarations));
    Ok(Some(Value::Array(vec![Value::Object(decl_map)])))
}

// -----------------------------------------------------------------------------
// Tool Choice
// -----------------------------------------------------------------------------

/// Convert OpenAI `tool_choice` to Gemini `toolConfig`.
///
/// - `"auto"` → omitted (Gemini default, no need to send explicitly)
/// - `"required"` → `ANY` (must call a function)
/// - `"none"` → `NONE` (no function calls)
/// - `{"type": "function", "function": {"name": "..."}}` → `ANY` with `allowedFunctionNames`
fn convert_tool_choice(obj: &mut Map<String, Value>) -> Result<Option<Value>, String> {
    let Some(mut tool_choice) = obj.remove("tool_choice") else {
        return Ok(None);
    };
    if tool_choice.is_null() {
        return Ok(None);
    }

    let converted = match &mut tool_choice {
        Value::String(s) => match s.as_str() {
            "none" => Some(function_calling_tool_config("NONE", None)),
            "required" => Some(function_calling_tool_config("ANY", None)),
            // "auto" is the Gemini default — no need to send toolConfig.
            "auto" => None,
            _ => return Err(format!("unsupported tool_choice `{s}`. Use `auto`, `none`, `required`, or a named function.")),
        },
        Value::Object(tc) if tc.get("type").and_then(Value::as_str) == Some("function") => {
            let name = match tc.get_mut("function") {
                Some(Value::Object(function)) => match function.remove("name") {
                    Some(Value::String(name)) => name,
                    _ => return Err("function tool_choice requires a string `function.name`".to_owned()),
                },
                _ => return Err("function tool_choice requires a string `function.name`".to_owned()),
            };
            Some(function_calling_tool_config("ANY", Some(name)))
        },
        _ => return Err("unsupported tool_choice for Vertex Gemini translation. Use `auto`, `none`, `required`, or a function object with `function.name`.".to_owned()),
    };
    Ok(converted)
}

/// Build the small function-calling configuration without cloning owned names.
fn function_calling_tool_config(mode: &str, name: Option<String>) -> Value {
    let mut config = Map::new();
    config.insert("mode".to_owned(), Value::String(mode.to_owned()));
    if let Some(name) = name {
        config.insert(
            "allowedFunctionNames".to_owned(),
            Value::Array(vec![Value::String(name)]),
        );
    }
    let mut root = Map::new();
    root.insert("functionCallingConfig".to_owned(), Value::Object(config));
    Value::Object(root)
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use serde_json::json;

    use super::*;

    fn transform_request(body: &[u8]) -> Result<TransformResult, String> {
        super::transform_request(body, &[])
    }

    // -------------------------------------------------------------------------
    // Basic request transformation
    // -------------------------------------------------------------------------

    #[test]
    fn basic_text_request() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[{"role":"user","content":"Hello"}]}"#;
        let result = transform_request(body).unwrap();

        assert_eq!(result.model, "gemini-1.5-pro");
        assert!(!result.stream);

        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        assert_eq!(parsed["contents"][0]["role"], "user");
        assert_eq!(parsed["contents"][0]["parts"][0]["text"], "Hello");
        assert!(parsed.get("systemInstruction").is_none());
    }

    #[test]
    fn stream_flag_extracted() {
        let body = br#"{"model":"gemini-1.5-flash","stream":true,"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        assert!(result.stream);
    }

    #[test]
    fn stream_string_true_rejected() {
        // "stream":"true" (string) must be rejected — the client clearly
        // intended SSE but would silently receive a JSON blob if we coerce
        // it to false. Return a 400 so the caller can fix the request.
        let body = br#"{"model":"gemini-1.5-flash","stream":"true","messages":[{"role":"user","content":"Hi"}]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(err.contains("boolean"), "error should mention boolean: {err}");
    }

    #[test]
    fn stream_number_rejected() {
        let body = br#"{"model":"gemini-1.5-flash","stream":1,"messages":[{"role":"user","content":"Hi"}]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(err.contains("boolean"), "error should mention boolean: {err}");
    }

    #[test]
    fn stream_null_becomes_false() {
        // null is explicitly allowed by the OpenAI spec and means false.
        let body = br#"{"model":"gemini-1.5-flash","stream":null,"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        assert!(!result.stream);
    }

    #[test]
    fn missing_model_fails() {
        let body = br#"{"messages":[{"role":"user","content":"Hi"}]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(err.contains("model"), "error should mention model: {err}");
    }

    #[test]
    fn non_json_body_fails() {
        let err = transform_request(b"not json").unwrap_err();
        assert!(err.contains("invalid JSON"), "error: {err}");
    }

    #[test]
    fn json_array_body_fails() {
        let err = transform_request(b"[1,2]").unwrap_err();
        assert!(err.contains("not a JSON object"), "error: {err}");
    }

    // -------------------------------------------------------------------------
    // Role mapping
    // -------------------------------------------------------------------------

    #[test]
    fn non_string_text_parts_are_rejected_for_system_developer_and_assistant() {
        for role in ["system", "developer", "assistant"] {
            for invalid in [json!(null), json!(false), json!(7), json!([]), json!({})] {
                let request = json!({
                    "model": "gemini-1.5-pro",
                    "messages": [
                        {"role": role, "content": [{"type": "text", "text": invalid}]},
                        {"role": "user", "content": "continue"}
                    ]
                });
                let error = transform_request(&serde_json::to_vec(&request).unwrap()).unwrap_err();
                let expected = if role == "assistant" {
                    "assistant text part is missing `text`"
                } else {
                    "system text part is missing `text`"
                };
                assert_eq!(error, expected, "role={role}, invalid={invalid}");
            }
        }
    }

    #[test]
    fn empty_system_and_assistant_text_parts_are_omitted() {
        let request = json!({
            "model": "gemini-1.5-pro",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": ""}]},
                {"role": "assistant", "content": [{"type": "text", "text": ""}]},
                {"role": "user", "content": "continue"}
            ]
        });
        let result = transform_request(&serde_json::to_vec(&request).unwrap()).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        assert!(parsed.get("systemInstruction").is_none());
        assert_eq!(
            parsed["contents"],
            json!([{"role": "user", "parts": [{"text": "continue"}]}])
        );
    }

    #[test]
    fn system_instruction_reuses_owned_text_allocation() {
        let mut request = json!({"messages": [{"role": "system", "content": "s".repeat(256 * 1024)}]});
        let before = request["messages"][0]["content"].as_str().unwrap().as_ptr();
        let (_, instruction) = convert_messages(request.as_object_mut().unwrap()).unwrap();
        let instruction = instruction.unwrap();
        let after = instruction["parts"][0]["text"].as_str().unwrap().as_ptr();
        assert_eq!(before, after, "system text should be moved into its final wrapper");
    }

    #[test]
    fn system_message_becomes_system_instruction() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"system","content":"Be helpful"},
            {"role":"user","content":"Hi"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(
            parsed["systemInstruction"]["parts"][0]["text"], "Be helpful",
            "system message should become systemInstruction"
        );
        assert_eq!(parsed["contents"].as_array().unwrap().len(), 1, "only user in contents");
        assert_eq!(parsed["contents"][0]["role"], "user");
    }

    #[test]
    fn developer_message_becomes_system_instruction() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"developer","content":"You are a coding assistant"},
            {"role":"user","content":"Hi"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(
            parsed["systemInstruction"]["parts"][0]["text"], "You are a coding assistant",
            "developer role should map to systemInstruction"
        );
    }

    #[test]
    fn multiple_system_messages_merged() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"system","content":"Part 1"},
            {"role":"developer","content":"Part 2"},
            {"role":"user","content":"Hi"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let parts = parsed["systemInstruction"]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["text"], "Part 1");
        assert_eq!(parts[1]["text"], "Part 2");
    }

    #[test]
    fn assistant_role_becomes_model() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"Hello"},
            {"role":"assistant","content":"Hi there!"},
            {"role":"user","content":"How are you?"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(parsed["contents"][0]["role"], "user");
        assert_eq!(parsed["contents"][1]["role"], "model", "assistant → model");
        assert_eq!(parsed["contents"][1]["parts"][0]["text"], "Hi there!");
        assert_eq!(parsed["contents"][2]["role"], "user");
    }

    #[test]
    fn assistant_refusal_part_is_rejected() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"assistant","content":[
                {"type":"text","text":"First"},
                {"type":"refusal","refusal":"Cannot do that"},
                {"type":"text","text":"Second"}
            ]}
        ]}"#;
        let error = transform_request(body).unwrap_err();
        assert!(error.contains("refusal"), "{error}");
    }

    #[test]
    fn empty_assistant_content_with_tool_call_is_accepted() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"assistant","content":"","tool_calls":[
                {"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}
            ]}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        assert_eq!(parsed["contents"][0]["parts"][0]["functionCall"]["name"], "lookup");
        assert_eq!(parsed["contents"][0]["parts"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn tool_result_with_name_field() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"tool","name":"get_weather","content":"{\"temp\":72}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let part = &parsed["contents"][0]["parts"][0];
        assert_eq!(part["functionResponse"]["name"], "get_weather");
        assert_eq!(part["functionResponse"]["response"]["temp"], 72);
    }

    #[test]
    fn tool_result_resolved_via_tool_call_id() {
        // Standard OpenAI flow: assistant emits tool_calls with id,
        // then tool message references the id via tool_call_id.
        // No `name` field on the tool message.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"What is the weather?"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_abc123","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"NYC\"}"}}
            ]},
            {"role":"tool","tool_call_id":"call_abc123","content":"{\"temp\":72}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        // The tool result should be in contents[2] (user, model, user+functionResponse)
        let tool_content = &parsed["contents"][2]["parts"][0];
        assert_eq!(
            tool_content["functionResponse"]["name"], "get_weather",
            "function name should be resolved from assistant tool_calls via tool_call_id"
        );
        assert_eq!(tool_content["functionResponse"]["response"]["temp"], 72);
    }

    #[test]
    fn colliding_tool_call_ids_resolve_to_nearest_preceding_name() {
        // A history-wide HashMap last-wins would bind both results to get_calendar.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"weather then calendar"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_vertex_0","type":"function","function":{"name":"get_weather","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"call_vertex_0","content":"{\"temp\":72}"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_vertex_0","type":"function","function":{"name":"get_calendar","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"call_vertex_0","content":"{\"event\":\"standup\"}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let weather = &parsed["contents"][2]["parts"][0]["functionResponse"];
        let calendar = &parsed["contents"][4]["parts"][0]["functionResponse"];
        assert_eq!(weather["name"], "get_weather");
        assert_eq!(weather["response"]["temp"], 72);
        assert_eq!(calendar["name"], "get_calendar");
        assert_eq!(calendar["response"]["event"], "standup");
    }

    #[test]
    fn duplicate_ids_within_one_assistant_message_resolve_to_last_valid() {
        // Forward index insert must overwrite, matching the reverse scan's
        // "first valid match from the end" within a single tool_calls array.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"run"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"dup","type":"function","function":{"name":"first","arguments":"{}"}},
                {"id":"dup","type":"function","function":{"name":"second","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"dup","content":"{}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        assert_eq!(parsed["contents"][2]["parts"][0]["functionResponse"]["name"], "second");

        // An empty nearer name is skipped, so the earlier valid name wins.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"run"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"dup","type":"function","function":{"name":"third","arguments":"{}"}},
                {"id":"dup","type":"function","function":{"name":"","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"dup","content":"{}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        assert_eq!(parsed["contents"][2]["parts"][0]["functionResponse"]["name"], "third");
    }

    #[test]
    fn empty_name_declaration_does_not_shadow_earlier_valid_declaration() {
        // The nearest preceding declaration for the id has an empty name.
        // The reverse scan skipped it and kept scanning; the index must not
        // let it overwrite the earlier valid declaration either.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"run"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_x","type":"function","function":{"name":"valid_name","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"call_x","content":"{}"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_x","type":"function","function":{"name":"","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"call_x","content":"{}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        assert_eq!(
            parsed["contents"][4]["parts"][0]["functionResponse"]["name"],
            "valid_name"
        );
    }

    #[test]
    fn empty_name_only_declaration_is_rejected() {
        // The id's only declaration carries an empty `function.name`, so
        // nothing can satisfy the lookup: the reverse scan kept scanning and
        // rejected, and the index must reject the same way rather than emit
        // a `functionResponse` with an empty name.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"run"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_e","type":"function","function":{"name":"","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"call_e","content":"{}"}
        ]}"#;
        let error = transform_request(body).unwrap_err();
        assert!(error.contains("no matching function call"), "{error}");
    }

    #[test]
    fn future_declaration_cannot_satisfy_earlier_result() {
        // The assistant call appears AFTER the result that references its id.
        // Nearest-preceding semantics: the index must not see forward
        // declarations, so this stays a rejection.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"run"},
            {"role":"tool","tool_call_id":"call_future","content":"{}"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_future","type":"function","function":{"name":"too_late","arguments":"{}"}}
            ]}
        ]}"#;
        let error = transform_request(body).unwrap_err();
        assert!(error.contains("no matching function call"), "{error}");
    }

    #[test]
    fn explicit_name_takes_precedence_over_matching_tool_call_id() {
        // A non-empty explicit name wins over an id-declared name; an empty
        // explicit name falls through to the id lookup.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"run"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_a","type":"function","function":{"name":"declared","arguments":"{}"}}
            ]},
            {"role":"tool","name":"explicit","tool_call_id":"call_a","content":"{}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        assert_eq!(
            parsed["contents"][2]["parts"][0]["functionResponse"]["name"],
            "explicit"
        );

        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"run"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_a","type":"function","function":{"name":"declared","arguments":"{}"}}
            ]},
            {"role":"tool","name":"","tool_call_id":"call_a","content":"{}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        assert_eq!(
            parsed["contents"][2]["parts"][0]["functionResponse"]["name"],
            "declared"
        );
    }

    #[test]
    fn unknown_id_after_resolved_round_is_rejected() {
        // Index entries from earlier results must not leak into later ones:
        // the second round's unmatched id is still a rejection.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"run"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_known","type":"function","function":{"name":"known","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"call_known","content":"{}"},
            {"role":"tool","tool_call_id":"call_unknown","content":"{}"}
        ]}"#;
        let error = transform_request(body).unwrap_err();
        assert!(error.contains("no matching function call"), "{error}");
    }

    #[test]
    fn empty_tool_call_id_matches_empty_id_declaration() {
        // The old scan compared id strings with ==, so "" matched "".
        // The index keys by the raw string and must keep that behavior.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"run"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"","type":"function","function":{"name":"empty_id_fn","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"","content":"{}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        assert_eq!(
            parsed["contents"][2]["parts"][0]["functionResponse"]["name"],
            "empty_id_fn"
        );
    }

    #[test]
    fn legacy_function_message_resolves_by_name() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"user","content":"run"},
            {"role":"function","name":"legacy_fn","content":"{\"ok\":true}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        let fr = &parsed["contents"][1]["parts"][0]["functionResponse"];
        assert_eq!(fr["name"], "legacy_fn");
        assert_eq!(fr["response"]["ok"], true);
    }

    #[test]
    fn translated_output_matches_explicit_names_byte_for_byte() {
        // The issue's probe compared whole-request translation via call-ID
        // lookup against equivalent explicit result names and required
        // byte-equal output. Encoded here as a regression test.
        let via_lookup = transform_request(&paired_body(24, false)).unwrap();
        let via_explicit = transform_request(&paired_body(24, true)).unwrap();
        assert_eq!(via_lookup.body, via_explicit.body);
    }

    /// Build a request with `pairs` assistant tool calls followed by `pairs`
    /// of tool results that reference each function either by `tool_call_id`
    /// or by an explicit `name` (the lookup-bypass equivalent form).
    fn paired_body(pairs: usize, explicit_names: bool) -> Vec<u8> {
        let mut messages = vec![json!({"role": "user", "content": "run all tools"})];
        let calls: Vec<Value> = (0..pairs)
            .map(|i| {
                json!({
                    "id": format!("call_{i}"),
                    "type": "function",
                    "function": {"name": format!("tool_{i}"), "arguments": "{}"}
                })
            })
            .collect();
        messages.push(json!({
            "role": "assistant",
            "content": null,
            "tool_calls": calls
        }));
        for i in 0..pairs {
            messages.push(if explicit_names {
                json!({"role": "tool", "name": format!("tool_{i}"), "content": "{}"})
            } else {
                json!({"role": "tool", "tool_call_id": format!("call_{i}"), "content": "{}"})
            });
        }
        serde_json::to_vec(&json!({"model": "gemini-1.5-pro", "messages": messages})).unwrap()
    }

    #[test]
    fn parallel_tool_results_grouped_into_one_user_turn() {
        // Google requires all parallel function responses from a single
        // assistant turn to be sent inside one `user` content block with
        // multiple `functionResponse` parts.  Emitting separate blocks
        // triggers a 400 from the Gemini API.
        let body = br#"{"model":"gemini-2.0-flash","messages":[
            {"role":"user","content":"What is the weather and time?"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_w","type":"function","function":{"name":"get_weather","arguments":"{}"}},
                {"id":"call_t","type":"function","function":{"name":"get_time","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"call_w","content":"{\"temp\":72}"},
            {"role":"tool","tool_call_id":"call_t","content":"{\"time\":\"14:00\"}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let contents = parsed["contents"].as_array().unwrap();
        // user(1) + model(1) + user-with-both-responses(1) = 3 total
        assert_eq!(
            contents.len(),
            3,
            "parallel tool results must be merged into a single user turn, got: {contents:?}"
        );

        let tool_turn = &contents[2];
        assert_eq!(tool_turn["role"], "user");
        let parts = tool_turn["parts"].as_array().unwrap();
        assert_eq!(
            parts.len(),
            2,
            "both functionResponse parts must live in the same user content block"
        );
        assert_eq!(parts[0]["functionResponse"]["name"], "get_weather");
        assert_eq!(parts[0]["functionResponse"]["response"]["temp"], 72);
        assert_eq!(parts[1]["functionResponse"]["name"], "get_time");
        assert_eq!(parts[1]["functionResponse"]["response"]["time"], "14:00");
    }

    #[test]
    fn sequential_tool_rounds_are_not_merged() {
        // Two separate assistant→tool round-trips must NOT be merged: each
        // set of responses belongs to a different assistant turn.
        let body = br#"{"model":"gemini-2.0-flash","messages":[
            {"role":"user","content":"first"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_a","type":"function","function":{"name":"fn_a","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"call_a","content":"{\"a\":1}"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_b","type":"function","function":{"name":"fn_b","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"call_b","content":"{\"b\":2}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let contents = parsed["contents"].as_array().unwrap();
        // user + model + user(tool_a) + model + user(tool_b) = 5
        assert_eq!(
            contents.len(),
            5,
            "sequential tool rounds must produce separate user turns, got: {contents:?}"
        );
        assert_eq!(contents[2]["parts"][0]["functionResponse"]["name"], "fn_a");
        assert_eq!(contents[4]["parts"][0]["functionResponse"]["name"], "fn_b");
    }

    #[test]
    fn tool_result_json_non_object_content_wrapped() {
        // Valid non-object JSON (array, number, etc.) must be wrapped in
        // {"result": ...} — Gemini functionResponse.response requires a Struct.
        for (content, label) in [("[1,2,3]", "array"), ("42", "number"), ("true", "boolean")] {
            let body = format!(
                r#"{{"model":"gemini-1.5-pro","messages":[{{"role":"tool","name":"f","content":"{content}"}}]}}"#
            );
            let result = transform_request(body.as_bytes()).unwrap();
            let parsed: Value = serde_json::from_slice(&result.body).unwrap();
            let resp = &parsed["contents"][0]["parts"][0]["functionResponse"]["response"];
            assert!(
                resp.is_object(),
                "{label} tool content must produce an object response, got: {resp}"
            );
            assert_eq!(
                resp["result"].as_str().unwrap_or(""),
                content,
                "{label} content should be preserved as the 'result' string"
            );
        }
    }

    #[test]
    fn tool_result_unresolvable_is_rejected() {
        // No name and no matching tool_call_id cannot become a faithful function response.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"tool","tool_call_id":"call_orphan","content":"data"}
        ]}"#;
        let error = transform_request(body).unwrap_err();
        assert!(error.contains("no matching function call"), "{error}");
    }

    #[test]
    fn tool_result_non_json_content_wrapped() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"tool","name":"search","content":"no results found"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(
            parsed["contents"][0]["parts"][0]["functionResponse"]["response"]["result"], "no results found",
            "non-JSON tool content should be wrapped in {{\"result\": ...}}"
        );
    }

    #[test]
    fn tool_result_array_content_preserves_text_parts() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"tool","name":"search","content":[
                {"type":"text","text":"first result"},
                {"type":"text","text":"second result"}
            ]}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(
            parsed["contents"][0]["parts"][0]["functionResponse"]["response"]["result"],
            "first result\nsecond result"
        );
    }

    #[test]
    fn tool_result_array_content_preserves_json_object() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"tool","name":"get_weather","content":[
                {"type":"text","text":"{\"temp\":72}"}
            ]}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(
            parsed["contents"][0]["parts"][0]["functionResponse"]["response"]["temp"],
            72
        );
    }

    #[test]
    fn unknown_role_rejected() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"custom_role","content":"ignored"},
            {"role":"user","content":"Hi"}
        ]}"#;
        let error = transform_request(body).unwrap_err();
        assert!(error.contains("custom_role"), "{error}");
    }

    #[test]
    fn message_without_role_rejected() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[{"content":"Hi"}]}"#;
        let error = transform_request(body).unwrap_err();
        assert!(error.contains("role"), "{error}");
    }

    #[test]
    fn untranslatable_content_and_controls_are_rejected() {
        for (field, request) in [
            (
                "Set `image_url.url`",
                json!({"model": "gemini-1.5-pro", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]}),
            ),
            (
                "audio",
                json!({"model": "gemini-1.5-pro", "messages": [{"role": "user", "content": [{"type": "audio", "data": "abc"}]}]}),
            ),
            (
                "tool result",
                json!({"model": "gemini-1.5-pro", "messages": [{"role": "tool", "name": "lookup", "content": [{"type": "image_url", "image_url": {}}]}]}),
            ),
            (
                "tool",
                json!({"model": "gemini-1.5-pro", "messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "web_search"}]}),
            ),
            (
                "`response_format`",
                json!({"model": "gemini-1.5-pro", "messages": [{"role": "user", "content": "Hi"}], "response_format": {"type": "unknown"}, "temperature": 0.7}),
            ),
        ] {
            let error = transform_request(request.to_string().as_bytes()).unwrap_err();
            assert!(error.contains(field), "{error}");
        }
    }

    // -------------------------------------------------------------------------
    // Assistant tool calls
    // -------------------------------------------------------------------------

    #[test]
    fn thought_signature_reuses_owned_nested_string_allocation() {
        let mut call = json!({
            "id": "call_1", "type": "function",
            "function": {"name": "lookup", "arguments": "{}"},
            "extra_content": {"google": {"thought_signature": {"nested": "s".repeat(256 * 1024)}}}
        });
        let before = call
            .pointer("/extra_content/google/thought_signature/nested")
            .unwrap()
            .as_str()
            .unwrap()
            .as_ptr();
        let part = convert_tool_call(&mut call).unwrap();
        let after = part
            .pointer("/thoughtSignature/nested")
            .unwrap()
            .as_str()
            .unwrap()
            .as_ptr();
        assert_eq!(before, after, "nested signature should move into its final wrapper");
    }

    #[test]
    fn parsed_tool_call_arguments_are_moved_not_reserialized() {
        // `arguments` arrives as a JSON string, so one parse allocation is
        // unavoidable and has no `Value` pointer to compare. What must not
        // happen is a second payload-sized copy from wrapping the parsed tree
        // in `json!` (serialize + re-parse).
        use std::hint::black_box;

        use allocation_counter::measure;

        const PAYLOAD: usize = 256 * 1024;
        let arguments = json!({ "payload": "a".repeat(PAYLOAD) }).to_string();
        let mut call = json!({
            "id": "call_args", "type": "function",
            "function": {"name": "lookup", "arguments": arguments}
        });

        let info = measure(|| {
            black_box(convert_tool_call(&mut call).unwrap());
        });

        // One parsed payload copy plus small wrapper maps. A reserialization
        // would add roughly another payload-sized allocation.
        let budget = (PAYLOAD + 8 * 1024) as u64;
        assert!(
            info.bytes_total <= budget,
            "parsed arguments must move into functionCall.args without a second copy: {info:?}"
        );
    }

    #[test]
    fn tool_call_index_reuses_owned_id_allocation() {
        let mut calls = vec![json!({
            "id": "i".repeat(256 * 1024), "type": "function",
            "function": {"name": "lookup", "arguments": "{}"}
        })];
        let before = calls[0]["id"].as_str().unwrap().as_ptr();
        let mut index = ToolCallNameIndex::new();
        index.record(&mut calls);
        let after = index.names.keys().next().unwrap().as_ptr();
        assert_eq!(before, after, "tool call ID should move into the index");
    }

    #[test]
    fn explicit_tool_result_name_reuses_owned_allocation() {
        let mut message = json!({"role": "tool", "name": "n".repeat(256 * 1024), "content": "{}"});
        let before = message["name"].as_str().unwrap().as_ptr();
        let mut contents = Vec::new();
        convert_tool_result(&mut contents, &ToolCallNameIndex::new(), &mut message, false).unwrap();
        let after = contents[0]["parts"][0]["functionResponse"]["name"]
            .as_str()
            .unwrap()
            .as_ptr();
        assert_eq!(before, after, "explicit name should move into the response");
    }

    #[test]
    fn assistant_tool_calls_become_function_call_parts() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"NYC\"}"}}
            ]}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let part = &parsed["contents"][0]["parts"][0];
        assert_eq!(parsed["contents"][0]["role"], "model");
        assert_eq!(part["functionCall"]["name"], "get_weather");
        assert_eq!(part["functionCall"]["args"]["city"], "NYC");
        assert!(
            part["functionCall"].get("id").is_none(),
            "Vertex native REST rejects functionCall.id; OpenAI tool_calls[].id stays client-side"
        );
    }

    #[test]
    fn assistant_tool_call_thought_signature_round_trips() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"assistant","content":null,"tool_calls":[
                {
                    "id":"call_1",
                    "type":"function",
                    "function":{"name":"get_weather","arguments":"{\"city\":\"NYC\"}"},
                    "extra_content":{"google":{"thought_signature":"sig-abc"}}
                }
            ]}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        let part = &parsed["contents"][0]["parts"][0];

        assert_eq!(part["thoughtSignature"], "sig-abc");
        assert_eq!(part["functionCall"]["name"], "get_weather");
        assert!(
            part["functionCall"].get("thoughtSignature").is_none(),
            "signature belongs on the Part, not inside functionCall"
        );
        assert!(
            part["functionCall"].get("id").is_none(),
            "do not echo OpenAI/Google call ids on Vertex native functionCall"
        );
    }

    #[test]
    fn assistant_tool_call_google_id_not_sent_on_function_call() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"adk-call-123","type":"function","function":{"name":"get_weather","arguments":"{}"}}
            ]}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        let part = &parsed["contents"][0]["parts"][0];

        assert_eq!(part["functionCall"]["name"], "get_weather");
        assert!(part["functionCall"].get("id").is_none());
    }

    #[test]
    fn tool_result_does_not_send_function_response_id() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"adk-call-123","type":"function","function":{"name":"get_weather","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"adk-call-123","content":"{\"temp\":72}"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();
        let fr = &parsed["contents"][1]["parts"][0]["functionResponse"];

        assert_eq!(fr["name"], "get_weather");
        assert!(fr.get("id").is_none());
    }

    #[test]
    fn assistant_tool_call_invalid_json_args_rejected() {
        // arguments is not valid JSON — must be rejected with a clear error.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"not-json"}}
            ]}
        ]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(
            err.contains("not valid JSON"),
            "error should mention invalid JSON: {err}"
        );
    }

    #[test]
    fn assistant_tool_call_non_object_args_rejected() {
        // arguments is valid JSON but not an object — must be rejected.
        for bad in [r#""[1,2,3]""#, r#""42""#, r#""true""#, r#""\"a string\"""#] {
            let body = format!(
                r#"{{"model":"gemini-1.5-pro","messages":[{{"role":"assistant","content":null,"tool_calls":[{{"id":"c","type":"function","function":{{"name":"f","arguments":{bad}}}}}]}}]}}"#
            );
            let err = transform_request(body.as_bytes()).unwrap_err();
            assert!(
                err.contains("JSON object"),
                "expected object type error for arguments={bad}, got: {err}"
            );
        }
    }

    #[test]
    fn assistant_tool_call_missing_arguments_rejected() {
        // function.arguments is absent entirely — must be rejected, not defaulted to {}.
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"call_1","type":"function","function":{"name":"get_weather"}}
            ]}
        ]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(
            err.contains("function.arguments"),
            "error should mention function.arguments for missing field: {err}"
        );
    }

    #[test]
    fn assistant_text_and_tool_calls_combined() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"assistant","content":"Let me check","tool_calls":[
                {"id":"call_1","type":"function","function":{"name":"search","arguments":"{}"}}
            ]}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let parts = parsed["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 2, "text + functionCall");
        assert_eq!(parts[0]["text"], "Let me check");
        assert_eq!(parts[1]["functionCall"]["name"], "search");
    }

    // -------------------------------------------------------------------------
    // Multipart content (images)
    // -------------------------------------------------------------------------

    #[test]
    fn base64_image_becomes_inline_data() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"data:image/png;base64,abc123"}},
            {"type":"text","text":"What is this?"}
        ]}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let parts = parsed["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts[0]["inlineData"]["mimeType"], "image/png");
        assert_eq!(parts[0]["inlineData"]["data"], "abc123");
        assert_eq!(parts[1]["text"], "What is this?");
    }

    #[test]
    fn url_image_becomes_file_data() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"https://example.com/photo.png"}}
        ]}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(
            parsed["contents"][0]["parts"][0]["fileData"]["fileUri"],
            "https://example.com/photo.png"
        );
        assert_eq!(parsed["contents"][0]["parts"][0]["fileData"]["mimeType"], "image/png");
    }

    // -------------------------------------------------------------------------
    // Generation config
    // -------------------------------------------------------------------------

    #[test]
    fn parameters_nested_in_generation_config() {
        let body = br#"{"model":"gemini-1.5-pro","temperature":0.7,"top_p":0.9,"max_tokens":1024,"stop":["\n\n"],"seed":42,"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let gc = &parsed["generationConfig"];
        assert_eq!(gc["temperature"], 0.7);
        assert_eq!(gc["topP"], 0.9);
        assert_eq!(gc["maxOutputTokens"], 1024);
        assert_eq!(gc["stopSequences"][0], "\n\n");
        assert_eq!(gc["seed"], 42);
    }

    #[test]
    fn max_completion_tokens_takes_precedence() {
        let body = br#"{"model":"gemini-1.5-pro","max_tokens":500,"max_completion_tokens":1000,"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(
            parsed["generationConfig"]["maxOutputTokens"], 1000,
            "max_completion_tokens should take precedence"
        );
    }

    #[test]
    fn null_max_completion_tokens_falls_back_to_max_tokens() {
        let body = br#"{"model":"gemini-1.5-pro","max_tokens":500,"max_completion_tokens":null,"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(
            parsed["generationConfig"]["maxOutputTokens"], 500,
            "explicit null max_completion_tokens must not mask max_tokens"
        );
    }

    #[test]
    fn both_token_limits_null_omits_generation_config() {
        let body = br#"{"model":"gemini-1.5-pro","max_tokens":null,"max_completion_tokens":null,"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert!(
            parsed.get("generationConfig").is_none(),
            "null token limits should be treated as absent, emitting no cap"
        );
    }

    #[test]
    fn null_max_completion_tokens_only_omits_generation_config() {
        let body =
            br#"{"model":"gemini-1.5-pro","max_completion_tokens":null,"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert!(
            parsed.get("generationConfig").is_none(),
            "explicit null max_completion_tokens should be treated as absent"
        );
    }

    #[test]
    fn null_max_tokens_only_omits_generation_config() {
        let body = br#"{"model":"gemini-1.5-pro","max_tokens":null,"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert!(
            parsed.get("generationConfig").is_none(),
            "explicit null max_tokens should be treated as absent"
        );
    }

    #[test]
    fn no_parameters_omits_generation_config() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert!(
            parsed.get("generationConfig").is_none(),
            "empty config should be omitted"
        );
    }

    #[test]
    fn response_format_json_object() {
        let body = br#"{"model":"gemini-1.5-pro","response_format":{"type":"json_object"},"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(parsed["generationConfig"]["responseMimeType"], "application/json");
    }

    #[test]
    fn response_format_json_schema() {
        let body = br#"{"model":"gemini-1.5-pro","response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"name":{"type":"string"}}}}},"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(parsed["generationConfig"]["responseMimeType"], "application/json");
        assert_eq!(parsed["generationConfig"]["responseJsonSchema"]["type"], "object");
        assert!(parsed["generationConfig"].get("responseSchema").is_none());
        assert!(parsed["generationConfig"].get("responseFormat").is_none());

        let mut explicit_false: Value = serde_json::from_slice(body).unwrap();
        explicit_false["response_format"]["json_schema"]["strict"] = Value::Bool(false);
        let result = transform_request(explicit_false.to_string().as_bytes()).unwrap();
        let with_false: Value = serde_json::from_slice(&result.body).unwrap();
        assert_eq!(with_false, parsed, "strict false must match an omitted strict flag");
    }

    #[test]
    fn response_format_preserves_nullable_and_composed_json_schema() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": {"type": ["string", "null"]},
                "value": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
            }
        });

        let body = json!({
            "model": "gemini-2.0-flash",
            "messages": [{"role": "user", "content": "Return JSON."}],
            "response_format": {"type": "json_schema", "json_schema": {"schema": schema}}
        });
        let translated = transform_request(body.to_string().as_bytes()).unwrap();
        let parsed: Value = serde_json::from_slice(&translated.body).unwrap();

        assert_eq!(parsed["generationConfig"]["responseJsonSchema"], schema);
    }

    #[test]
    fn response_format_strict_requires_opt_in_and_rejects_non_booleans() {
        use super::super::lossy_feature::LossyFeature;

        let mut request = serde_json::json!({
            "model": "gemini-2.0-flash",
            "messages": [{"role": "user", "content": "Return JSON."}],
            "response_format": {"type": "json_schema", "json_schema": {
                "strict": true, "schema": {"type": "object"}
            }}
        });
        let allowed = [LossyFeature::StrictJsonSchema];
        let body = request.to_string();
        let rejection = transform_request(body.as_bytes()).unwrap_err();
        assert!(rejection.contains("Ask your administrator to enable lossy translation"));

        let translated = super::transform_request(body.as_bytes(), &allowed).unwrap();
        request["response_format"]["json_schema"]["strict"] = Value::Bool(false);
        assert_eq!(
            translated.body,
            transform_request(request.to_string().as_bytes()).unwrap().body
        );

        for malformed in [serde_json::json!("true"), serde_json::json!(1), serde_json::json!({})] {
            request["response_format"]["json_schema"]["strict"] = malformed;
            let body = request.to_string();
            for policy in [&[][..], &allowed[..]] {
                let error = super::transform_request(body.as_bytes(), policy).unwrap_err();
                assert!(error.contains("to a boolean or omit it"));
            }
        }
    }

    // -------------------------------------------------------------------------
    // Tool definitions
    // -------------------------------------------------------------------------

    #[test]
    fn tools_converted_to_function_declarations() {
        let body = br#"{"model":"gemini-1.5-pro","tools":[
            {"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}
        ],"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let decl = &parsed["tools"][0]["functionDeclarations"][0];
        assert_eq!(decl["name"], "get_weather");
        assert_eq!(decl["description"], "Get weather");
        assert_eq!(decl["parametersJsonSchema"]["type"], "object");
    }

    #[test]
    fn non_function_tools_rejected() {
        let body = br#"{"model":"gemini-1.5-pro","tools":[
            {"type":"code_interpreter"},
            {"type":"function","function":{"name":"search","description":"Search"}}
        ],"messages":[{"role":"user","content":"Hi"}]}"#;
        let error = transform_request(body).unwrap_err();
        assert!(error.contains("unsupported tool type"), "{error}");
    }

    #[test]
    fn default_false_function_strict_is_accepted_but_true_is_rejected() {
        let body = json!({
            "model": "gemini-1.5-pro",
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type": "function", "function": {
                "name": "lookup", "parameters": {"type": "object"}, "strict": false
            }}]
        });
        let translated = transform_request(body.to_string().as_bytes()).unwrap();
        let parsed: Value = serde_json::from_slice(&translated.body).unwrap();
        assert_eq!(parsed["tools"][0]["functionDeclarations"][0]["name"], "lookup");
        assert!(parsed["tools"][0]["functionDeclarations"][0].get("strict").is_none());

        let mut strict = body;
        strict["tools"][0]["function"]["strict"] = Value::Bool(true);
        let error = transform_request(strict.to_string().as_bytes()).unwrap_err();
        assert!(error.contains("Omit `tools[].function.strict`"), "{error}");
        assert!(
            error.contains("route the request to a backend that supports it"),
            "{error}"
        );
    }

    // -------------------------------------------------------------------------
    // Tool choice
    // -------------------------------------------------------------------------

    #[test]
    fn tool_choice_auto_omits_tool_config() {
        let body = br#"{"model":"gemini-1.5-pro","tool_choice":"auto","messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert!(
            parsed.get("toolConfig").is_none(),
            "auto is the Gemini default — toolConfig should be omitted"
        );
    }

    #[test]
    fn tool_choice_none() {
        let body = br#"{"model":"gemini-1.5-pro","tool_choice":"none","messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(parsed["toolConfig"]["functionCallingConfig"]["mode"], "NONE");
    }

    #[test]
    fn tool_choice_required() {
        let body =
            br#"{"model":"gemini-1.5-pro","tool_choice":"required","messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(parsed["toolConfig"]["functionCallingConfig"]["mode"], "ANY");
    }

    #[test]
    fn tool_choice_specific_function() {
        let body = br#"{"model":"gemini-1.5-pro","tool_choice":{"type":"function","function":{"name":"get_weather"}},"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(parsed["toolConfig"]["functionCallingConfig"]["mode"], "ANY");
        assert_eq!(
            parsed["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"][0],
            "get_weather"
        );
    }

    // -------------------------------------------------------------------------
    // Edge cases
    // -------------------------------------------------------------------------

    #[test]
    fn empty_system_content_omitted() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"system","content":""},
            {"role":"user","content":"Hi"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert!(
            parsed.get("systemInstruction").is_none(),
            "empty system content should be omitted"
        );
    }

    #[test]
    fn model_with_path_traversal_rejected() {
        let body = br#"{"model":"../../other-model","messages":[{"role":"user","content":"Hi"}]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(err.contains("alphanumeric"), "{err}");
    }

    #[test]
    fn empty_model_rejected() {
        let body = br#"{"model":"","messages":[{"role":"user","content":"Hi"}]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(err.contains("empty"), "error should mention empty: {err}");
    }

    #[test]
    fn whitespace_only_model_rejected() {
        // "   ".is_empty() is false — trimming must happen before the empty check.
        let body = br#"{"model":"   ","messages":[{"role":"user","content":"Hi"}]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(err.contains("empty"), "whitespace-only model must be rejected: {err}");
    }

    #[test]
    fn whitespace_padded_model_is_trimmed() {
        let body = br#"{"model":"  gemini-2.0-flash  ","messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        assert_eq!(
            result.model, "gemini-2.0-flash",
            "whitespace must be stripped from model"
        );
    }

    #[test]
    fn model_with_url_unsafe_chars_rejected() {
        for bad in ["gemini@2.0", "model[1]", "my%model", "my model", "gemini:2.0"] {
            let body = format!(r#"{{"model":"{bad}","messages":[{{"role":"user","content":"Hi"}}]}}"#);
            let err = transform_request(body.as_bytes()).unwrap_err();
            assert!(err.contains("alphanumeric"), "'{bad}' should be rejected, got: {err}");
        }
    }

    #[test]
    fn empty_messages_array() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert!(parsed["contents"].as_array().unwrap().is_empty());
    }

    #[test]
    fn system_multipart_text_blocks() {
        let body = br#"{"model":"gemini-1.5-pro","messages":[
            {"role":"system","content":[{"type":"text","text":"Rule 1"},{"type":"text","text":"Rule 2"}]},
            {"role":"user","content":"Hi"}
        ]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let parts = parsed["systemInstruction"]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["text"], "Rule 1");
        assert_eq!(parts[1]["text"], "Rule 2");
    }

    #[test]
    fn stop_string_wrapped_in_array() {
        let body = br#"{"model":"gemini-1.5-pro","stop":"\n","messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        let stops = parsed["generationConfig"]["stopSequences"].as_array().unwrap();
        assert_eq!(stops.len(), 1);
        assert_eq!(
            stops[0], "\n",
            "string stop should be wrapped in a single-element array"
        );
    }

    #[test]
    fn penalty_parameters_mapped() {
        let body = br#"{"model":"gemini-1.5-pro","presence_penalty":0.5,"frequency_penalty":0.3,"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(parsed["generationConfig"]["presencePenalty"], 0.5);
        assert_eq!(parsed["generationConfig"]["frequencyPenalty"], 0.3);
    }

    #[test]
    fn streaming_include_usage_is_extracted_not_forwarded() {
        let body = br#"{"model":"gemini-2.0-flash","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert!(result.include_usage);
        assert!(result.stream);
        assert!(
            parsed.get("stream_options").is_none(),
            "Gemini has no stream_options; must not be forwarded"
        );
    }

    #[test]
    fn include_usage_false_is_accepted() {
        let body = br#"{"model":"gemini-2.0-flash","stream":true,"stream_options":{"include_usage":false},"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        assert!(!result.include_usage);
    }

    #[test]
    fn include_usage_null_is_accepted() {
        let body = br#"{"model":"gemini-2.0-flash","stream":true,"stream_options":{"include_usage":null},"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        assert!(!result.include_usage);
    }

    #[test]
    fn include_usage_string_true_rejected() {
        // Non-boolean must be rejected with a clear error, not silently ignored.
        let body = br#"{"model":"gemini-2.0-flash","stream":true,"stream_options":{"include_usage":"true"},"messages":[{"role":"user","content":"Hi"}]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(
            err.contains("stream_options.include_usage") && err.contains("boolean"),
            "expected boolean type error, got: {err}"
        );
    }

    #[test]
    fn include_usage_number_rejected() {
        let body = br#"{"model":"gemini-2.0-flash","stream":true,"stream_options":{"include_usage":1},"messages":[{"role":"user","content":"Hi"}]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(
            err.contains("stream_options.include_usage") && err.contains("boolean"),
            "expected boolean type error, got: {err}"
        );
    }

    #[test]
    fn include_usage_without_stream_is_rejected() {
        let body = br#"{"model":"gemini-2.0-flash","stream":false,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"Hi"}]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(
            err.contains("stream_options") && err.contains("stream"),
            "stream_options without streaming must be rejected: {err}"
        );
    }

    #[test]
    fn non_object_stream_options_is_rejected() {
        let body = br#"{"model":"gemini-2.0-flash","stream":true,"stream_options":"invalid","messages":[{"role":"user","content":"Hi"}]}"#;
        let err = transform_request(body).unwrap_err();
        assert!(
            err.contains("stream_options") && err.contains("object"),
            "invalid stream_options container must be rejected: {err}"
        );
    }

    #[test]
    fn n_mapped_to_candidate_count() {
        let body = br#"{"model":"gemini-2.0-flash","n":3,"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(parsed["generationConfig"]["candidateCount"], 3);
        assert_eq!(result.candidate_count, 3);
    }

    #[test]
    fn logprobs_mapped() {
        let body = br#"{"model":"gemini-2.0-flash","logprobs":true,"top_logprobs":5,"messages":[{"role":"user","content":"Hi"}]}"#;
        let result = transform_request(body).unwrap();
        let parsed: Value = serde_json::from_slice(&result.body).unwrap();

        assert_eq!(parsed["generationConfig"]["responseLogprobs"], true);
        assert_eq!(parsed["generationConfig"]["logprobs"], 5);
    }
}
