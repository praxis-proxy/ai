// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Vertex AI Gemini response to OpenAI Chat Completions translation.
//!
//! Converts `generateContent` responses: `candidates` → `choices`,
//! `usageMetadata` → `usage`, `finishReason` mapping, and
//! `functionCall` parts → `tool_calls`.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::atomic::{AtomicU64, Ordering},
};

use openssl::rand::rand_bytes;
use serde_json::{Map, Value, json};
use tracing::warn;

// -----------------------------------------------------------------------------
// Tool-call Slots & Bounds
// -----------------------------------------------------------------------------

/// Maximum candidate choices allowed in a single stream.
pub(crate) const MAX_STREAM_CANDIDATES: u64 = 64;

/// Maximum byte length of an upstream `responseId` retained in a client response.
const MAX_RESPONSE_ID_BYTES: usize = 256;

/// Maximum tool-call slots allowed per candidate in a single stream.
pub(crate) const MAX_STREAM_TOOL_CALL_SLOTS: usize = 128;

/// Disambiguator mixed into minted OpenAI `tool_calls[].id` values.
///
/// Not used as the id itself: a process-global counter restarts per
/// replica and would collide across pods. Combined with pid + time it
/// only breaks ties within one process.
static TOOL_CALL_ID_SEQ: AtomicU64 = AtomicU64::new(1);

/// Per-stream translation state. Lives in filter `StreamState` so tool-call
/// slots and the OpenAI completion `id` survive across SSE frames.
#[derive(Debug)]
pub(crate) struct StreamTranslateState {
    /// Unix timestamp fixed at stream start.
    pub(crate) created: u64,
    /// OpenAI chunk `id`, locked on the first frame and never swapped.
    completion_id: Option<String>,
    /// Tool-call slots per candidate (`index` is the inner vec position).
    slots_by_candidate: BTreeMap<u64, Vec<ToolCallSlot>>,
    /// Candidate indices that have already emitted at least one delta.
    started_candidates: BTreeSet<u64>,
    /// Client asked for `stream_options.include_usage`.
    include_usage: bool,
    /// Latest Vertex `usageMetadata`, converted to OpenAI `usage`.
    ///
    /// Vertex sends cumulative counts on the last frame (often together
    /// with `finishReason`). OpenAI wants them on a *separate* trailing
    /// chunk with `choices: []`, so this is stashed rather than emitted
    /// inline.
    usage: Option<Value>,
    /// Candidate indices that have carried a non-null `finishReason`.
    finished_candidates: BTreeSet<u64>,
    /// Candidate indices observed anywhere in the stream.
    seen_candidates: BTreeSet<u64>,
    /// Number of candidates requested through OpenAI's `n` parameter.
    expected_candidate_count: u64,
}

/// One OpenAI `tool_calls[]` entry assembled across Gemini SSE frames.
#[derive(Debug)]
struct ToolCallSlot {
    /// Id sent to the Chat Completions client (`functionCall.id` or minted).
    openai_id: String,
    /// Vertex `functionCall.id` used to match later SSE frames of this call.
    google_id: Option<String>,
    /// Function name, filled when Gemini first sends it.
    name: String,
    /// `true` after the first delta that carried `id` / `type`.
    started: bool,
    /// `true` after `function.name` has been sent on a delta.
    name_emitted: bool,
    /// `Some` after `extra_content.google.thought_signature` was sent.
    thought_sent: Option<()>,
    /// Serialized Gemini `args` already sent as OpenAI `arguments`.
    ///
    /// OpenAI clients concatenate argument strings; Gemini often sends a
    /// complete JSON object per frame. Emit arguments once.
    emitted_args: Option<String>,
}

impl StreamTranslateState {
    /// Create state for a new SSE response.
    pub(crate) fn new() -> Self {
        Self {
            created: created_timestamp(),
            completion_id: None,
            slots_by_candidate: BTreeMap::new(),
            started_candidates: BTreeSet::new(),
            include_usage: false,
            usage: None,
            finished_candidates: BTreeSet::new(),
            seen_candidates: BTreeSet::new(),
            expected_candidate_count: 1,
        }
    }

    /// Return whether every observed and requested candidate finished.
    ///
    /// When Vertex caps the candidate count below the requested `n`, the
    /// stream is treated as truncated and the client receives an error.
    /// This is intentional: a partial response with no explicit Vertex
    /// acknowledgement is indistinguishable from a truncated connection.
    pub(crate) fn is_complete(&self) -> bool {
        !self.seen_candidates.is_empty()
            && self.seen_candidates.is_subset(&self.finished_candidates)
            && self.finished_candidates.len() as u64 >= self.expected_candidate_count
    }

    /// Set the number of terminal candidates required before EOF is successful.
    pub(crate) fn set_expected_candidate_count(&mut self, count: u64) {
        self.expected_candidate_count = count.max(1);
    }

    /// Return the maximum candidate count allowed for admission.
    pub(crate) fn allowed_candidate_count(&self) -> u64 {
        self.expected_candidate_count.min(MAX_STREAM_CANDIDATES)
    }

    /// Enable the OpenAI trailing usage chunk for this stream.
    pub(crate) fn set_include_usage(&mut self, include_usage: bool) {
        self.include_usage = include_usage;
    }

    /// Record Vertex `usageMetadata` from this frame. Later frames
    /// overwrite earlier ones; Vertex counts are cumulative.
    ///
    /// No-op when `include_usage` is `false` — the allocation is
    /// skipped entirely since the stash will never be read.
    fn capture_usage(&mut self, obj: Option<&Map<String, Value>>) {
        if !self.include_usage {
            return;
        }
        if let Some(usage) = obj.and_then(|o| o.get("usageMetadata")) {
            self.usage = Some(convert_usage(usage));
        }
    }

    /// Set the OpenAI completion id once when an emitted chunk first needs it:
    /// use Vertex `responseId` when present, otherwise generate a fallback.
    /// Later frames cannot change it (a late `responseId` must not rewrite
    /// earlier chunk ids).
    fn ensure_completion_id(&mut self, response_id: Option<&str>) -> Result<(), String> {
        if self.completion_id.is_none() {
            self.completion_id = Some(response_id_or_minted_fallback(response_id)?);
        }
        Ok(())
    }
}

/// Preserve a bounded, usable Vertex response ID, or mint an OpenAI-shaped fallback.
///
/// A blank or oversized identifier is not useful to clients, so it follows the
/// same path as an omitted one. The generated ID is opaque and unique across
/// requests; stream state keeps it stable across all chunks for one response.
fn response_id_or_minted_fallback(response_id: Option<&str>) -> Result<String, String> {
    response_id
        .map(str::trim)
        .filter(|id| !id.is_empty() && id.len() <= MAX_RESPONSE_ID_BYTES)
        .map_or_else(mint_fallback_completion_id, |id| Ok(id.to_owned()))
}

/// Mint an OpenAI-shaped completion ID from 128 bits of OpenSSL randomness.
fn mint_fallback_completion_id() -> Result<String, String> {
    let mut random = [0_u8; 16];
    rand_bytes(&mut random).map_err(|error| format!("failed to generate fallback completion id: {error}"))?;
    Ok(format!(
        "{}{:032x}",
        super::FALLBACK_RESPONSE_ID_PREFIX,
        u128::from_be_bytes(random)
    ))
}

// -----------------------------------------------------------------------------
// Public Entry Point
// -----------------------------------------------------------------------------

/// Why a finite Gemini success body could not translate to Chat Completions.
#[derive(Debug)]
pub(crate) enum TransformResponseError {
    /// `promptFeedback` carried a `blockReason` and no candidates were
    /// generated — Vertex's documented prompt-block shape.
    PromptBlocked(PromptBlock),

    /// Any other translation failure: invalid JSON, a malformed candidate
    /// structure, or a Vertex error envelope inside an HTTP 200.
    Untranslatable(String),
}

impl std::fmt::Display for TransformResponseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PromptBlocked(block) => write!(f, "prompt blocked: {}", block.message),
            Self::Untranslatable(msg) => f.write_str(msg),
        }
    }
}

impl From<String> for TransformResponseError {
    fn from(msg: String) -> Self {
        Self::Untranslatable(msg)
    }
}

/// A provider prompt block reported through `promptFeedback`.
#[derive(Debug)]
pub(crate) struct PromptBlock {
    /// The provider's `blockReason`, for example `SAFETY` or `OTHER`.
    pub(crate) reason: String,

    /// The provider's `blockReasonMessage`, or a generic fallback.
    pub(crate) message: String,
}

/// A borrowed view of a provider prompt block.
///
/// Inspectors that only classify or format discard the fields, so they read
/// the view without copying provider-controlled, response-sized strings;
/// the finite converter takes ownership only when it builds its owned error.
struct PromptBlockView<'a> {
    /// The provider's `blockReason`.
    reason: &'a str,

    /// The provider's `blockReasonMessage`, or a generic fallback.
    message: &'a str,
}

impl From<PromptBlockView<'_>> for PromptBlock {
    fn from(view: PromptBlockView<'_>) -> Self {
        Self {
            reason: view.reason.to_owned(),
            message: view.message.to_owned(),
        }
    }
}

impl PromptBlock {
    /// Bounded classification of `blockReason` for structured logs.
    ///
    /// The parser accepts any string, so the raw value is provider-controlled
    /// and response-sized; logs carry this classification, while the
    /// client-facing error text keeps the provider's exact reason.
    pub(crate) fn classified_reason(&self) -> &'static str {
        classify_block_reason(&self.reason)
    }
}

/// Map a provider `blockReason` to a bounded classification for logs.
///
/// Known Gemini block reasons pass through; anything else collapses to
/// `other` so a response-sized provider string never reaches a log field.
fn classify_block_reason(reason: &str) -> &'static str {
    match reason {
        "SAFETY" => "SAFETY",
        "RECITATION" => "RECITATION",
        "BLOCKLIST" => "BLOCKLIST",
        "PROHIBITED_CONTENT" => "PROHIBITED_CONTENT",
        "IMAGE_SAFETY" => "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT" => "IMAGE_PROHIBITED_CONTENT",
        "LANGUAGE" => "LANGUAGE",
        "SEXUALLY_EXPLICIT" => "SEXUALLY_EXPLICIT",
        "SPII" => "SPII",
        "OTHER" => "OTHER",
        _ => "other",
    }
}

/// Detect a `promptFeedback` prompt block, the only documented body that
/// carries a `blockReason` and no candidates. Returns a borrowed view: the
/// caller decides whether to classify in place or take ownership.
fn prompt_block<'a>(obj: Option<&'a Map<String, Value>>) -> Option<PromptBlockView<'a>> {
    let feedback = obj?.get("promptFeedback")?;
    let reason = feedback.get("blockReason").and_then(Value::as_str)?;
    let message = feedback
        .get("blockReasonMessage")
        .and_then(Value::as_str)
        .unwrap_or("prompt blocked by content filter");
    Some(PromptBlockView { reason, message })
}

/// A Vertex error envelope's message, when the body carries one.
fn vertex_error_message(obj: Option<&Map<String, Value>>) -> Option<&str> {
    let error = obj?.get("error")?;
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("upstream returned an error frame");
    Some(message)
}

/// Classify a Gemini 200 body that contained no candidates.
///
/// Precedence mirrors the SSE frame gate ([`reject_upstream_error_frame`]): a
/// Vertex error envelope outranks a prompt block when both are present.
fn classify_body_without_candidates(obj: Option<&Map<String, Value>>) -> TransformResponseError {
    if vertex_error_message(obj).is_some() {
        // The provider's message is response-sized and can echo user input,
        // and this classification is logged verbatim downstream of
        // `transform_response`, so carry bounded metadata only.
        return TransformResponseError::Untranslatable("Vertex error in response frame".to_owned());
    }
    prompt_block(obj).map_or_else(
        || TransformResponseError::Untranslatable("Vertex response contained no candidates".to_owned()),
        |block| TransformResponseError::PromptBlocked(PromptBlock::from(block)),
    )
}

/// Transform a Gemini `generateContent` response body into an OpenAI
/// Chat Completions response.
///
/// `model` is the model name extracted from the original request
/// (Gemini responses carry `modelVersion` which may differ from what
/// the client sent).
///
/// # Errors
///
/// Returns a typed classification when the body cannot be translated: a
/// provider prompt block stays distinguishable from malformed or error
/// envelopes so the client-facing rejection can name the cause.
pub(crate) fn transform_response(body: &[u8], model: &str) -> Result<Vec<u8>, TransformResponseError> {
    let value: Value = serde_json::from_slice(body).map_err(|e| format!("invalid JSON: {e}"))?;

    let obj = value.as_object();

    let id = response_id_or_minted_fallback(obj.and_then(|o| o.get("responseId")).and_then(Value::as_str))?;

    let candidates = obj.and_then(|o| o.get("candidates")).and_then(Value::as_array);

    // ProtoJSON treats an omitted field and an explicit empty array as the
    // same absent value, so an empty `candidates` array classifies through
    // the no-candidates gate like the SSE frame path does. Otherwise the
    // same blocked prompt would get a 500 envelope when Vertex omits the
    // field and a 200 with empty `choices` when it sends `[]`.
    let Some(candidates) = candidates.filter(|candidates| !candidates.is_empty()) else {
        return Err(classify_body_without_candidates(obj));
    };

    let choices = convert_candidates(candidates)?;

    let mut response = json!({
        "id": id,
        "object": "chat.completion",
        "created": created_timestamp(),
        "model": model,
        "choices": choices,
    });

    if let Some(usage) = obj
        .and_then(|o| o.get("usageMetadata"))
        .filter(|usage| usage.is_object())
        && let Some(response) = response.as_object_mut()
    {
        response.insert("usage".to_owned(), convert_usage(usage));
    }

    Ok(serde_json::to_vec(&response).map_err(|e| format!("serialization failed: {e}"))?)
}

// -----------------------------------------------------------------------------
// Candidates → Choices
// -----------------------------------------------------------------------------

/// Convert Gemini `candidates` array to OpenAI `choices`.
fn convert_candidates(candidates: &[Value]) -> Result<Vec<Value>, String> {
    candidates
        .iter()
        .enumerate()
        .map(|(i, c)| convert_candidate(c, i))
        .collect()
}

/// Convert a single Gemini candidate to an OpenAI choice.
fn convert_candidate(candidate: &Value, default_index: usize) -> Result<Value, String> {
    let index = candidate
        .get("index")
        .and_then(Value::as_u64)
        .unwrap_or(default_index as u64);
    let parts = candidate
        .get("content")
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array);
    let (content, tool_calls) = extract_content_and_tool_calls(parts)?;
    let has_tool_calls = !tool_calls.is_empty();

    let raw_finish_reason = candidate.get("finishReason").and_then(Value::as_str);
    validate_finish_reason(raw_finish_reason)?;
    let finish_reason = convert_finish_reason(raw_finish_reason, has_tool_calls);

    let message = convert_message(content, tool_calls);

    let mut choice = json!({
        "index": index,
        "message": message,
        "finish_reason": finish_reason,
        "logprobs": null,
    });

    if let Some(logprobs) = candidate.get("logprobsResult").and_then(convert_logprobs_result)
        && let Some(obj) = choice.as_object_mut()
    {
        obj.insert("logprobs".to_owned(), logprobs);
    }

    Ok(choice)
}

/// Build the schema-complete assistant message for one finite choice.
fn convert_message(content: Value, tool_calls: Vec<Value>) -> Value {
    let mut message = Map::from_iter([
        ("role".to_owned(), Value::String("assistant".to_owned())),
        ("content".to_owned(), content),
        ("refusal".to_owned(), Value::Null),
    ]);
    if !tool_calls.is_empty() {
        message.insert("tool_calls".to_owned(), Value::Array(tool_calls));
    }
    Value::Object(message)
}

// -----------------------------------------------------------------------------
// Parts → content + tool_calls
// -----------------------------------------------------------------------------

/// Extract text content and tool calls from Gemini response parts.
///
/// - `text` parts → concatenated into a single string (or `null` if none)
/// - signature-only parts → ignored because they have no Chat text or tool call
/// - `functionCall` parts → converted to OpenAI `tool_calls` entries
/// - `thoughtSignature` on a function-call part is copied onto the tool call as
///   `extra_content.google.thought_signature` so the client can send it back on the next turn (Gemini 3 rejects
///   continuations without it)
///
/// Each `functionCall` becomes its own OpenAI tool call. Prefer Vertex's
/// `functionCall.id` when present; otherwise mint a unique id. Do not derive
/// the id from `responseId` or the function name — those collide across rounds
/// or parallel same-name calls.
#[expect(
    clippy::too_many_lines,
    reason = "validates and accumulates each Gemini response part"
)]
fn extract_content_and_tool_calls(parts: Option<&Vec<Value>>) -> Result<(Value, Vec<Value>), String> {
    let Some(parts) = parts else {
        return Ok((Value::Null, Vec::new()));
    };

    let mut text_segments = Vec::new();
    let mut tool_calls = Vec::new();

    for part in parts {
        validate_response_part(part)?;
        let has_text = part.get("text").is_some();
        let has_function_call = part.get("functionCall").is_some();
        let has_signature = part.get("thoughtSignature").is_some_and(Value::is_string);
        if has_text && !part.get("text").is_some_and(Value::is_string) {
            return Err("Gemini response text part must contain a string".to_owned());
        }
        if has_function_call && !part.get("functionCall").is_some_and(Value::is_object) {
            return Err("Gemini response functionCall part must be an object".to_owned());
        }
        if !has_text && !has_function_call && !has_signature {
            return Err("unsupported Gemini response content part".to_owned());
        }
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            text_segments.push(text);
        }

        if let Some(fc) = part.get("functionCall").and_then(Value::as_object) {
            tool_calls.push(convert_function_call_to_tool_call(part, fc)?);
        }
    }

    let content = if text_segments.is_empty() {
        Value::Null
    } else {
        Value::String(text_segments.join(""))
    };

    Ok((content, tool_calls))
}

/// Refuse provider response fields that would be silently discarded.
fn validate_response_part(part: &Value) -> Result<(), String> {
    let fields = part
        .as_object()
        .ok_or("Gemini response content part must be an object")?;
    if fields
        .keys()
        .any(|key| !matches!(key.as_str(), "text" | "functionCall" | "thought" | "thoughtSignature"))
        || fields
            .get("thought")
            .is_some_and(|value| !value.is_null() && value != &Value::Bool(false))
    {
        return Err("unsupported Gemini response content part".to_owned());
    }
    // A text Part or a metadata-only Part may carry a thought signature.
    // Gemini does not require that signature on a later non-function-call
    // turn, and Chat Completions has no corresponding text-content field.
    Ok(())
}

/// Convert a Gemini `functionCall` part to an OpenAI `tool_calls` entry.
///
/// `thoughtSignature` lives on the Gemini `Part` (sibling of
/// `functionCall`), not inside the call object. Chat Completions has no
/// native field for it; Google's OpenAI-compatible shim stashes the
/// value at `extra_content.google.thought_signature`.
fn convert_function_call_to_tool_call(part: &Value, fc: &Map<String, Value>) -> Result<Value, String> {
    let name = fc.get("name").and_then(Value::as_str).unwrap_or("");
    let args = serialize_function_args(fc)?;

    let mut call = json!({
        "id": openai_tool_call_id(fc),
        "type": "function",
        "function": {
            "name": name,
            "arguments": args,
        }
    });

    if let Some(sig) = thought_signature(part, fc)
        && let Some(obj) = call.as_object_mut()
    {
        obj.insert(
            "extra_content".to_owned(),
            json!({ "google": { "thought_signature": sig } }),
        );
    }

    Ok(call)
}

/// Gemini REST puts `thoughtSignature` on the Part; some payloads nest
/// it inside `functionCall`. Either form is copied through unchanged.
fn thought_signature(part: &Value, fc: &Map<String, Value>) -> Option<Value> {
    part.get("thoughtSignature")
        .or_else(|| fc.get("thoughtSignature"))
        .filter(|v| !v.is_null())
        .cloned()
}

/// OpenAI `tool_calls[].id`: Vertex's `functionCall.id` when it is a
/// non-empty string, otherwise a minted unique value.
fn openai_tool_call_id(fc: &Map<String, Value>) -> String {
    google_function_call_id(fc).map_or_else(mint_tool_call_id, ToOwned::to_owned)
}

/// Non-empty Vertex `functionCall.id`, if present.
fn google_function_call_id(fc: &Map<String, Value>) -> Option<&str> {
    fc.get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Serialize Gemini `functionCall.args` to the OpenAI arguments string.
///
/// Returns `Ok("{}")` when `args` is absent (no-argument call).
/// Returns `Err` when `args` is present but is not a JSON object.
fn serialize_function_args(fc: &Map<String, Value>) -> Result<String, String> {
    let Some(args) = fc.get("args") else {
        return Ok("{}".to_owned());
    };
    let Value::Object(map) = args else {
        return Err(format!(
            "functionCall.args must be a JSON object, got {kind}",
            kind = json_kind(args),
        ));
    };
    serde_json::to_string(map).map_err(|e| format!("failed to serialize functionCall.args: {e}"))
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

/// Mint an OpenAI-shaped tool-call id that is unique across rounds and
/// replicas without embedding `responseId` (that field can arrive on a
/// later SSE frame and must not rewrite ids already streamed).
fn mint_tool_call_id() -> String {
    let seq = TOOL_CALL_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!("call_{:x}{nanos:x}{seq:x}", std::process::id())
}

// -----------------------------------------------------------------------------
// Finish Reason
// -----------------------------------------------------------------------------

/// Map Gemini `finishReason` to OpenAI `finish_reason`.
///
/// Explicit Gemini finish reasons take precedence over tool-call detection.
/// `MAX_TOKENS` → `length`, safety/blocking reasons → `content_filter`,
/// `MALFORMED_FUNCTION_CALL` → `stop`, and otherwise function calls → `tool_calls`.
fn convert_finish_reason(reason: Option<&str>, has_tool_calls: bool) -> &'static str {
    match reason {
        Some("MAX_TOKENS") => "length",
        // Blocked/safety reasons always win — never report a blocked call as
        // a successfully executable "tool_calls".
        Some(
            "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" | "IMAGE_SAFETY" | "LANGUAGE"
            | "OTHER" | "MODEL_ARMOR",
        ) => "content_filter",
        // MALFORMED_FUNCTION_CALL means the model attempted a tool call but
        // produced invalid function call. It is not a content safety block, so
        // it maps to "stop" rather than "content_filter". It still wins over
        // has_tool_calls so the client is never told to execute a bad call.
        Some("MALFORMED_FUNCTION_CALL") => "stop",
        // Only promote to "tool_calls" when the completion was not blocked.
        // Gemini uses STOP for both normal text and function-call completions.
        _ if has_tool_calls => "tool_calls",
        _ => "stop",
    }
}

/// Unknown provider terminal reasons must not be reported as a clean stop.
fn validate_finish_reason(reason: Option<&str>) -> Result<(), String> {
    if matches!(
        reason,
        None | Some(
            "STOP"
                | "MAX_TOKENS"
                | "SAFETY"
                | "RECITATION"
                | "BLOCKLIST"
                | "PROHIBITED_CONTENT"
                | "SPII"
                | "IMAGE_SAFETY"
                | "LANGUAGE"
                | "OTHER"
                | "MODEL_ARMOR"
                | "MALFORMED_FUNCTION_CALL"
        )
    ) {
        Ok(())
    } else {
        Err(format!(
            "unsupported Gemini finishReason `{}`",
            reason.unwrap_or_default()
        ))
    }
}

// -----------------------------------------------------------------------------
// Usage
// -----------------------------------------------------------------------------

/// Convert Gemini `usageMetadata` to OpenAI `usage`.
///
/// `cachedContentTokenCount` is a subset of `promptTokenCount`, matching
/// OpenAI's `prompt_tokens_details.cached_tokens` inclusion in
/// `prompt_tokens`, so it maps without adjusting the prompt total. The
/// details object is emitted only when Vertex reports a cached count.
///
/// `thoughtsTokenCount` is separate from `candidatesTokenCount`, while
/// OpenAI counts `completion_tokens_details.reasoning_tokens` inside
/// `completion_tokens`, so thoughts are added to the completion total.
/// The details object is emitted only when Vertex reports a thought
/// count. `totalTokenCount` already includes thoughts and is kept as-is.
fn convert_usage(usage: &Value) -> Value {
    let prompt = usage.get("promptTokenCount").and_then(Value::as_u64).unwrap_or(0);
    let candidates = usage.get("candidatesTokenCount").and_then(Value::as_u64).unwrap_or(0);
    let thoughts = usage.get("thoughtsTokenCount").and_then(Value::as_u64);
    let completion = candidates.saturating_add(thoughts.unwrap_or(0));
    let total = usage
        .get("totalTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| prompt.saturating_add(completion));

    let mut converted = Map::with_capacity(5);
    converted.insert("prompt_tokens".to_owned(), Value::from(prompt));
    converted.insert("completion_tokens".to_owned(), Value::from(completion));
    converted.insert("total_tokens".to_owned(), Value::from(total));
    if let Some(cached) = usage.get("cachedContentTokenCount").and_then(Value::as_u64) {
        converted.insert("prompt_tokens_details".to_owned(), json!({"cached_tokens": cached}));
    }
    if let Some(reasoning) = thoughts {
        converted.insert(
            "completion_tokens_details".to_owned(),
            json!({"reasoning_tokens": reasoning}),
        );
    }
    Value::Object(converted)
}

// -----------------------------------------------------------------------------
// Logprobs
// -----------------------------------------------------------------------------

/// Convert Gemini `logprobsResult` to OpenAI `logprobs`.
///
/// Gemini returns two parallel arrays: `chosenCandidates` (the selected
/// token at each decoding step) and `topCandidates` (ranked alternatives
/// at each step). OpenAI merges these into a single `content` array
/// where each entry carries the chosen token plus a nested `top_logprobs`
/// with alternatives.
///
/// Returns `None` when there is nothing to convert.
fn convert_logprobs_result(logprobs_result: &Value) -> Option<Value> {
    let chosen = logprobs_result.get("chosenCandidates").and_then(Value::as_array)?;
    if chosen.is_empty() {
        return None;
    }
    let top = logprobs_result.get("topCandidates").and_then(Value::as_array);
    let content: Vec<Value> = chosen
        .iter()
        .enumerate()
        .map(|(i, chosen_token)| convert_chosen_logprob(chosen_token, top.and_then(|entries| entries.get(i))))
        .collect();

    Some(json!({
        "content": content,
        "refusal": null,
    }))
}

/// Merge one chosen Gemini token with the alternatives at the same step.
fn convert_chosen_logprob(chosen_token: &Value, top: Option<&Value>) -> Value {
    let token = chosen_token.get("token").and_then(Value::as_str).unwrap_or("");
    let logprob = chosen_token
        .get("logProbability")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let top_logprobs: Vec<Value> = top
        .and_then(|entry| entry.get("candidates"))
        .and_then(Value::as_array)
        .map(|candidates| candidates.iter().map(convert_logprob_entry).collect())
        .unwrap_or_default();

    json!({
        "token": token,
        "logprob": logprob,
        "bytes": token_utf8_bytes(token),
        "top_logprobs": top_logprobs,
    })
}

/// Convert a single Gemini token candidate to an OpenAI `top_logprobs` entry.
fn convert_logprob_entry(entry: &Value) -> Value {
    let token = entry.get("token").and_then(Value::as_str).unwrap_or("");
    json!({
        "token": token,
        "logprob": entry.get("logProbability").and_then(Value::as_f64).unwrap_or(0.0),
        "bytes": token_utf8_bytes(token),
    })
}

/// OpenAI `bytes` field: UTF-8 byte representation of the token.
fn token_utf8_bytes(token: &str) -> Value {
    Value::Array(token.bytes().map(|b| Value::Number(b.into())).collect())
}

// -----------------------------------------------------------------------------
// Streaming Chunk Translation
// -----------------------------------------------------------------------------

/// Transform a single Gemini SSE chunk into an OpenAI
/// `chat.completion.chunk` JSON string.
///
/// Gemini `streamGenerateContent` emits SSE `data:` lines where each
/// payload is a partial `GenerateContentResponse`. This converts one
/// such payload into the OpenAI streaming shape (`delta` instead of
/// `message`, `object: "chat.completion.chunk"`).
///
/// `state` holds the sticky completion id and tool-call slots so a
/// `functionCall` that arrives across frames keeps the same OpenAI `id`
/// and `index`. First-delta state is tracked per candidate so a candidate
/// that first appears in a later frame still includes `delta.role`.
///
/// Returns `Ok(None)` for frames with no `candidates` that are not
/// errors (usage-only / empty JSON). Vertex often sends `usageMetadata`
/// on such a frame, or on the last candidate frame; it is stashed for
/// [`take_stream_usage_chunk`].
pub(crate) fn transform_stream_chunk(
    data: &[u8],
    model: &str,
    state: &mut StreamTranslateState,
) -> Result<Option<Vec<u8>>, String> {
    let value: Value = serde_json::from_slice(data).map_err(|e| format!("invalid JSON: {e}"))?;
    let obj = value.as_object();

    state.capture_usage(obj);

    // Detect upstream errors and content blocks that arrive as valid JSON
    // but carry no candidates. Without this check these frames silently
    // produce empty deltas that look like successful completions.
    let Some(candidates) = obj
        .and_then(|o| o.get("candidates"))
        .and_then(Value::as_array)
        .filter(|candidates| !candidates.is_empty())
    else {
        reject_upstream_error_frame(obj)?;
        return Ok(None);
    };
    let choices = build_stream_choices(candidates, state)?;
    if choices.is_empty() {
        return Ok(None);
    }

    state.ensure_completion_id(obj.and_then(|o| o.get("responseId")).and_then(Value::as_str))?;
    serialize_stream_chunk(choices, model, state)
}

/// Serialize one OpenAI content chunk, including the usage placeholder.
fn serialize_stream_chunk(
    choices: Vec<Value>,
    model: &str,
    state: &StreamTranslateState,
) -> Result<Option<Vec<u8>>, String> {
    let completion_id = state
        .completion_id
        .as_deref()
        .ok_or("stream completion id was not initialized")?;
    let mut chunk = json!({
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": state.created,
        "model": model,
    });
    let Some(obj) = chunk.as_object_mut() else {
        return Err("failed to build stream chunk object".to_owned());
    };
    obj.insert("choices".to_owned(), Value::Array(choices));
    // OpenAI: when include_usage is set, every content chunk carries
    // `usage: null`; the populated object is a later, separate chunk.
    if state.include_usage {
        obj.insert("usage".to_owned(), Value::Null);
    }

    serde_json::to_vec(&chunk)
        .map(Some)
        .map_err(|e| format!("serialization failed: {e}"))
}

/// Build all non-empty choices from one Gemini stream frame.
fn build_stream_choices(candidates: &[Value], state: &mut StreamTranslateState) -> Result<Vec<Value>, String> {
    let candidate_indices = resolve_stream_candidate_indices(candidates)?;
    candidates
        .iter()
        .zip(candidate_indices)
        .map(|(candidate, candidate_index)| build_stream_choice(candidate, candidate_index, state))
        .collect::<Result<Vec<_>, _>>()
        .map(|choices| choices.into_iter().flatten().collect())
}

/// Build the trailing OpenAI usage chunk (`choices: []`) if the client
/// asked for `include_usage` and Vertex sent `usageMetadata`.
///
/// Call once at `end_of_stream`, immediately before `[DONE]`. Do not
/// call after a stream error — OpenAI omits the usage chunk when the
/// stream is interrupted.
pub(crate) fn take_stream_usage_chunk(state: &mut StreamTranslateState, model: &str) -> Option<Vec<u8>> {
    if !state.include_usage {
        return None;
    }
    state.usage.as_ref()?;
    if let Err(error) = state.ensure_completion_id(None) {
        warn!(%error, "failed to generate completion id for trailing usage chunk");
        return None;
    }
    let usage = state.usage.take()?;
    let completion_id = state.completion_id.as_deref()?;
    let chunk = json!({
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": state.created,
        "model": model,
        "choices": [],
        "usage": usage,
    });
    serde_json::to_vec(&chunk)
        .map_err(|e| warn!(error = %e, "failed to serialize streaming usage chunk"))
        .ok()
}

/// Resolve stable candidate identities before mutating stream state.
///
/// Gemini omits protobuf-default index zero for a single candidate. In a
/// multi-candidate frame, however, a missing index is ambiguous and must not
/// be guessed from the candidate's transient array position.
fn resolve_stream_candidate_indices(candidates: &[Value]) -> Result<Vec<u64>, String> {
    let require_explicit_indices = candidates.len() > 1;
    let mut indices = Vec::with_capacity(candidates.len());
    let mut frame_indices = BTreeSet::new();

    for candidate in candidates {
        let index = match candidate.get("index") {
            Some(Value::Number(index)) => index
                .as_u64()
                .ok_or_else(|| "candidate index must be a non-negative integer".to_owned())?,
            None | Some(Value::Null) if !require_explicit_indices => 0,
            None | Some(Value::Null) => {
                return Err("multi-candidate stream frame contains a candidate without an explicit index".to_owned());
            },
            Some(_) => return Err("candidate index must be a non-negative integer".to_owned()),
        };

        if !frame_indices.insert(index) {
            return Err(format!(
                "multi-candidate stream frame contains duplicate candidate index {index}"
            ));
        }
        indices.push(index);
    }

    Ok(indices)
}

/// Build a single OpenAI streaming choice from a Gemini candidate.
#[expect(
    clippy::too_many_lines,
    reason = "builds streaming choice delta and extracts logprobs and tool calls"
)]
fn build_stream_choice(
    candidate: &Value,
    candidate_index: u64,
    state: &mut StreamTranslateState,
) -> Result<Option<Value>, String> {
    if should_ignore_finished_candidate(candidate, candidate_index, state)? {
        return Ok(None);
    }
    let max_allowed = state.allowed_candidate_count();
    if candidate_index >= max_allowed {
        return Err(format!(
            "candidate index {candidate_index} exceeds allowed candidate count ({max_allowed})"
        ));
    }
    state.seen_candidates.insert(candidate_index);
    let parts = candidate
        .get("content")
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array);

    let finish_reason = candidate.get("finishReason").and_then(Value::as_str);
    validate_finish_reason(finish_reason)?;
    if finish_reason.is_some() {
        state.finished_candidates.insert(candidate_index);
    }
    let is_first_delta = state.started_candidates.insert(candidate_index);
    let slots = state.slots_by_candidate.entry(candidate_index).or_default();
    let (content, mut tool_calls) = extract_stream_content_and_tool_calls(parts, slots)?;
    let has_tool_calls = !tool_calls.is_empty() || !slots.is_empty();
    let translated_finish_reason = finish_reason.map(|reason| convert_finish_reason(Some(reason), has_tool_calls));
    if translated_finish_reason == Some("tool_calls") {
        finalize_stream_tool_call_arguments(slots, &mut tool_calls)?;
    }
    let delta = build_stream_delta(is_first_delta, content, tool_calls);
    let finish = translated_finish_reason.map_or(Value::Null, |reason| Value::String(reason.to_owned()));

    let logprobs = candidate
        .get("logprobsResult")
        .and_then(convert_logprobs_result)
        .unwrap_or(Value::Null);

    Ok(Some(
        json!({ "index": candidate_index, "delta": delta, "logprobs": logprobs, "finish_reason": finish }),
    ))
}

/// Ignore metadata-only terminal repeats and reject all other post-finish data.
fn should_ignore_finished_candidate(
    candidate: &Value,
    candidate_index: u64,
    state: &StreamTranslateState,
) -> Result<bool, String> {
    if !state.finished_candidates.contains(&candidate_index) {
        return Ok(false);
    }
    if is_empty_duplicate_terminal(candidate) {
        return Ok(true);
    }
    Err(format!(
        "candidate {candidate_index} emitted data after its finishReason"
    ))
}

/// Return whether a post-finish candidate repeats only terminal metadata.
fn is_empty_duplicate_terminal(candidate: &Value) -> bool {
    let has_finish_reason = candidate.get("finishReason").and_then(Value::as_str).is_some();
    let has_no_parts = match candidate.get("content").and_then(|content| content.get("parts")) {
        None => true,
        Some(Value::Array(parts)) => parts.is_empty(),
        Some(_) => false,
    };
    let has_no_logprobs = candidate.get("logprobsResult").is_none_or(Value::is_null);

    has_finish_reason && has_no_parts && has_no_logprobs
}

/// Reject SSE frames that carry an upstream error or prompt-level content block.
///
/// Vertex can send these on an already-established `text/event-stream`
/// connection (HTTP 200). Without this check the frame silently becomes
/// an empty `chat.completion.chunk` delta followed by `[DONE]`, hiding
/// the failure from the client.
///
/// Only frames **without** `candidates` are rejected. A `finishReason: SAFETY`
/// on an actual candidate is translated normally (`content_filter`).
/// Usage-only frames (`usageMetadata` without `candidates` or `error`) are
/// legitimate and pass through.
fn reject_upstream_error_frame(obj: Option<&Map<String, Value>>) -> Result<(), String> {
    // Vertex error: {"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED"}}
    if let Some(message) = vertex_error_message(obj) {
        return Err(format!("Vertex error in SSE frame: {message}"));
    }

    // Prompt blocked: {"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"..."}}
    // Sent only in the first stream chunk when no candidates are generated.
    if let Some(block) = prompt_block(obj) {
        return Err(format!("prompt blocked: {}", block.message));
    }

    Ok(())
}

/// Extract text and streaming tool-call deltas from one Gemini frame.
///
/// Tool-call `index` is the slot position and is set on every delta —
/// this repo's Chat Completions stream consumer fails closed when
/// `index` is missing and would otherwise merge parallel calls.
#[expect(
    clippy::too_many_lines,
    reason = "validates and accumulates each streamed response part"
)]
fn extract_stream_content_and_tool_calls(
    parts: Option<&Vec<Value>>,
    slots: &mut Vec<ToolCallSlot>,
) -> Result<(Value, Vec<Value>), String> {
    let Some(parts) = parts else {
        return Ok((Value::Null, Vec::new()));
    };

    let mut text_segments = Vec::new();
    let mut tool_calls = Vec::new();

    for part in parts {
        validate_response_part(part)?;
        let has_text = part.get("text").is_some();
        let has_function_call = part.get("functionCall").is_some();
        let has_signature = part.get("thoughtSignature").is_some_and(Value::is_string);
        if has_text && !part.get("text").is_some_and(Value::is_string) {
            return Err("Gemini response text part must contain a string".to_owned());
        }
        if has_function_call && !part.get("functionCall").is_some_and(Value::is_object) {
            return Err("Gemini response functionCall part must be an object".to_owned());
        }
        if !has_text && !has_function_call && !has_signature {
            return Err("unsupported Gemini response content part".to_owned());
        }
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            text_segments.push(text);
        }

        if let Some(fc) = part.get("functionCall").and_then(Value::as_object)
            && let Some(delta) = stream_tool_call_delta(part, fc, slots)?
        {
            tool_calls.push(delta);
        }
    }

    let content = if text_segments.is_empty() {
        Value::Null
    } else {
        Value::String(text_segments.join(""))
    };

    Ok((content, tool_calls))
}

/// Resolve a Gemini `functionCall` onto a stream slot and emit one OpenAI
/// `tool_calls` delta.
///
/// Matching order:
/// 1. Existing slot with the same Vertex `functionCall.id`
/// 2. Nameless / args-only part → the most recently opened slot
/// 3. Otherwise a new slot (Google id if present, else minted)
fn stream_tool_call_delta(
    part: &Value,
    fc: &Map<String, Value>,
    slots: &mut Vec<ToolCallSlot>,
) -> Result<Option<Value>, String> {
    let index = resolve_stream_slot(fc, slots)?;
    #[expect(
        clippy::indexing_slicing,
        reason = "resolve_stream_slot returns an existing index or the slot just pushed"
    )]
    let slot = &mut slots[index];
    let first = !slot.started;
    slot.started = true;
    apply_function_call_to_slot(slot, fc);
    let function = take_stream_function_delta(slot, fc)?;
    let thought = take_stream_thought_signature(slot, part, fc);
    if !first && function.is_empty() && thought.is_none() {
        return Ok(None);
    }
    Ok(Some(assemble_stream_tool_call(index, slot, first, function, thought)))
}

/// Finish executable tool calls whose optional arguments never arrived.
///
/// Gemini can finish a valid no-parameter call without sending `args`. OpenAI
/// clients concatenate argument deltas, so an empty JSON object must be sent
/// before the `tool_calls` finish reason. Existing deltas are updated in place;
/// slots from earlier frames receive a continuation delta on the terminal
/// frame. Non-executable finish reasons deliberately do not call this helper.
fn finalize_stream_tool_call_arguments(slots: &mut [ToolCallSlot], tool_calls: &mut Vec<Value>) -> Result<(), String> {
    for (index, slot) in slots.iter_mut().enumerate() {
        if slot.emitted_args.is_some() {
            continue;
        }

        let index_value = json!(index);
        if let Some(delta) = tool_calls
            .iter_mut()
            .rfind(|call| call.get("index") == Some(&index_value))
        {
            let delta = delta
                .as_object_mut()
                .ok_or_else(|| "internal Vertex tool-call delta must be an object".to_owned())?;
            let function = delta.entry("function").or_insert_with(|| Value::Object(Map::new()));
            let function = function
                .as_object_mut()
                .ok_or_else(|| "internal Vertex tool-call function delta must be an object".to_owned())?;
            function.insert("arguments".to_owned(), Value::String("{}".to_owned()));
        } else {
            let mut function = Map::new();
            function.insert("arguments".to_owned(), Value::String("{}".to_owned()));
            tool_calls.push(assemble_stream_tool_call(index, slot, false, function, None));
        }
        slot.emitted_args = Some("{}".to_owned());
    }
    Ok(())
}

/// Build one OpenAI streaming `tool_calls[]` object from slot fields.
fn assemble_stream_tool_call(
    index: usize,
    slot: &ToolCallSlot,
    first: bool,
    function: Map<String, Value>,
    thought: Option<Value>,
) -> Value {
    let mut call = Map::new();
    call.insert("index".to_owned(), json!(index));
    if first {
        attach_first_stream_tool_call_fields(&mut call, slot);
    }
    if let Some(sig) = thought {
        call.insert(
            "extra_content".to_owned(),
            json!({ "google": { "thought_signature": sig } }),
        );
    }
    if !function.is_empty() {
        call.insert("function".to_owned(), Value::Object(function));
    }
    Value::Object(call)
}

/// Copy name from this Gemini part onto the slot when present.
fn apply_function_call_to_slot(slot: &mut ToolCallSlot, fc: &Map<String, Value>) {
    if let Some(name) = fc.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()) {
        name.clone_into(&mut slot.name);
    }
}

/// Fields for `delta.tool_calls[].function` that have not been sent yet.
fn take_stream_function_delta(slot: &mut ToolCallSlot, fc: &Map<String, Value>) -> Result<Map<String, Value>, String> {
    let mut function = Map::new();
    if !slot.name_emitted && !slot.name.is_empty() {
        function.insert("name".to_owned(), Value::String(slot.name.clone()));
        slot.name_emitted = true;
    }
    if slot.emitted_args.is_none() && fc.get("args").is_some() {
        let args = serialize_function_args(fc)?;
        function.insert("arguments".to_owned(), Value::String(args.clone()));
        slot.emitted_args = Some(args);
    }
    Ok(function)
}

/// Copy `thoughtSignature` the first time it appears on this slot, including
/// a later SSE frame of the same `functionCall.id`.
fn take_stream_thought_signature(slot: &mut ToolCallSlot, part: &Value, fc: &Map<String, Value>) -> Option<Value> {
    if slot.thought_sent.is_some() {
        return None;
    }
    let sig = thought_signature(part, fc)?;
    slot.thought_sent = Some(());
    Some(sig)
}

/// `id` and `type` belong only on the first delta of a slot.
fn attach_first_stream_tool_call_fields(call: &mut Map<String, Value>, slot: &ToolCallSlot) {
    call.insert("id".to_owned(), Value::String(slot.openai_id.clone()));
    call.insert("type".to_owned(), Value::String("function".to_owned()));
}

/// Find or create the slot for this `functionCall`.
fn resolve_stream_slot(fc: &Map<String, Value>, slots: &mut Vec<ToolCallSlot>) -> Result<usize, String> {
    if let Some(gid) = google_function_call_id(fc)
        && let Some(index) = slots.iter().position(|s| s.google_id.as_deref() == Some(gid))
    {
        return Ok(index);
    }

    let name = fc.get("name").and_then(Value::as_str).unwrap_or("");
    if name.is_empty() && google_function_call_id(fc).is_none() && !slots.is_empty() {
        return Ok(slots.len() - 1);
    }

    if slots.len() >= MAX_STREAM_TOOL_CALL_SLOTS {
        return Err(format!(
            "exceeded maximum tool-call slots per candidate ({MAX_STREAM_TOOL_CALL_SLOTS})"
        ));
    }

    let google_id = google_function_call_id(fc).map(ToOwned::to_owned);
    let openai_id = google_id.clone().unwrap_or_else(mint_tool_call_id);
    slots.push(ToolCallSlot {
        openai_id,
        google_id,
        name: name.to_owned(),
        started: false,
        name_emitted: false,
        thought_sent: None,
        emitted_args: None,
    });
    Ok(slots.len() - 1)
}

/// Build the `delta` object for a streaming chunk.
fn build_stream_delta(is_first: bool, content: Value, tool_calls: Vec<Value>) -> Map<String, Value> {
    let mut delta = Map::new();
    if is_first {
        delta.insert("role".to_owned(), Value::String("assistant".to_owned()));
    }
    if !content.is_null() {
        delta.insert("content".to_owned(), content);
    }
    if !tool_calls.is_empty() {
        delta.insert("tool_calls".to_owned(), Value::Array(tool_calls));
    }
    delta
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Current Unix timestamp (seconds since epoch).
pub(crate) fn created_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic, reason = "tests")]
mod tests {
    use super::*;

    #[test]
    fn unsupported_response_parts_fail_in_finite_and_stream_modes() {
        for part in [
            json!({"inlineData": {"mimeType": "image/png", "data": "AA=="}}),
            json!({"text": "caption", "inlineData": {"mimeType": "image/png", "data": "AA=="}}),
            json!({"text": "internal reasoning", "thought": true}),
        ] {
            let parts = vec![part];
            assert!(extract_content_and_tool_calls(Some(&parts)).is_err());
            assert!(extract_stream_content_and_tool_calls(Some(&parts), &mut Vec::new()).is_err());
        }
        assert!(validate_finish_reason(Some("FUTURE_REASON")).is_err());
    }

    fn new_stream_state(created: u64) -> StreamTranslateState {
        let mut state = StreamTranslateState::new();
        state.created = created;
        state
    }

    fn translate_stream(state: &mut StreamTranslateState, data: &[u8]) -> Value {
        let output = transform_stream_chunk(data, "gemini-1.5-pro", state).unwrap().unwrap();
        serde_json::from_slice(&output).unwrap()
    }

    #[test]
    fn basic_text_response() {
        let body = br#"{
            "candidates": [{
                "content": {"parts": [{"text": "Hello!"}]},
                "finishReason": "STOP",
                "index": 0
            }],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7}
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(parsed["object"], "chat.completion");
        assert_eq!(parsed["model"], "gemini-1.5-pro");
        assert_eq!(parsed["choices"][0]["message"]["role"], "assistant");
        assert_eq!(parsed["choices"][0]["message"]["content"], "Hello!");
        assert!(parsed["choices"][0]["message"]["refusal"].is_null());
        assert_eq!(parsed["choices"][0]["finish_reason"], "stop");
        assert_eq!(parsed["choices"][0]["index"], 0);
        assert!(parsed["choices"][0]["logprobs"].is_null());
        assert_eq!(parsed["usage"]["prompt_tokens"], 5);
        assert_eq!(parsed["usage"]["completion_tokens"], 2);
        assert_eq!(parsed["usage"]["total_tokens"], 7);
        assert!(
            parsed["usage"].get("prompt_tokens_details").is_none(),
            "no cached count means no prompt_tokens_details"
        );
        assert!(
            parsed["usage"].get("completion_tokens_details").is_none(),
            "no thought count means no completion_tokens_details"
        );
    }

    #[test]
    fn cached_content_token_count_maps_to_cached_tokens() {
        let body = br#"{
            "candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 100, "cachedContentTokenCount": 80, "candidatesTokenCount": 5, "totalTokenCount": 105}
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(
            parsed["usage"]["prompt_tokens"], 100,
            "cached tokens stay inside prompt_tokens"
        );
        assert_eq!(parsed["usage"]["completion_tokens"], 5);
        assert_eq!(parsed["usage"]["total_tokens"], 105);
        assert_eq!(parsed["usage"]["prompt_tokens_details"], json!({"cached_tokens": 80}));
    }

    #[test]
    fn zero_cached_content_token_count_is_preserved() {
        let body = br#"{
            "candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 4, "cachedContentTokenCount": 0, "candidatesTokenCount": 1, "totalTokenCount": 5}
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(parsed["usage"]["prompt_tokens_details"], json!({"cached_tokens": 0}));
    }

    #[test]
    fn thoughts_token_count_counts_inside_completion_tokens() {
        let body = br#"{
            "candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 80, "thoughtsTokenCount": 200, "totalTokenCount": 330}
        }"#;
        let output = transform_response(body, "gemini-2.5-flash").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(parsed["usage"]["prompt_tokens"], 50);
        assert_eq!(
            parsed["usage"]["completion_tokens"], 280,
            "thought tokens count inside completion_tokens"
        );
        assert_eq!(parsed["usage"]["total_tokens"], 330, "provider total is retained");
        assert_eq!(
            parsed["usage"]["completion_tokens_details"],
            json!({"reasoning_tokens": 200})
        );
    }

    #[test]
    fn missing_total_falls_back_to_prompt_plus_completion_with_thoughts() {
        let body = br#"{
            "candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 80, "thoughtsTokenCount": 200}
        }"#;
        let output = transform_response(body, "gemini-2.5-flash").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(parsed["usage"]["completion_tokens"], 280);
        assert_eq!(parsed["usage"]["total_tokens"], 330);
    }

    #[test]
    fn zero_thoughts_token_count_is_preserved() {
        let body = br#"{
            "candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 1, "thoughtsTokenCount": 0, "totalTokenCount": 5}
        }"#;
        let output = transform_response(body, "gemini-2.5-flash").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(parsed["usage"]["completion_tokens"], 1);
        assert_eq!(
            parsed["usage"]["completion_tokens_details"],
            json!({"reasoning_tokens": 0})
        );
    }

    #[test]
    fn text_part_with_default_thought_and_signature_translates() {
        let body = br#"{"candidates":[{"content":{"parts":[
            {"text":"Hello", "thought":false},
            {"text":" world", "thoughtSignature":"sig-text"}
        ]},"finishReason":"STOP"}]}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(parsed["choices"][0]["message"]["content"], "Hello world");
        assert_eq!(parsed["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn signature_only_part_after_text_translates() {
        let body = br#"{"candidates":[{"content":{"parts":[
            {"text":"Hello"},
            {"thoughtSignature":"sig-only"}
        ]},"finishReason":"STOP"}]}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(parsed["choices"][0]["message"]["content"], "Hello");
        assert_eq!(parsed["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn response_id_used() {
        let body = br#"{
            "responseId": "resp_abc123",
            "candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}]
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(parsed["id"], "resp_abc123");
    }

    #[test]
    fn response_id_trims_whitespace() {
        let body = br#"{
            "responseId": "  resp-padded  ",
            "candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}]
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(parsed["id"], "resp-padded");
    }

    #[test]
    fn oversized_response_id_mints_fallback() {
        let accepted = "a".repeat(MAX_RESPONSE_ID_BYTES);
        let fallback = "a".repeat(MAX_RESPONSE_ID_BYTES + 1);

        assert_eq!(response_id_or_minted_fallback(Some(&accepted)).unwrap(), accepted);
        assert!(
            response_id_or_minted_fallback(Some(&fallback))
                .unwrap()
                .starts_with("chatcmpl-vertex-")
        );
    }

    #[test]
    fn missing_response_id_mints_unique_fallback_per_response() {
        let body = br#"{"candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}]}"#;
        let first: Value = serde_json::from_slice(&transform_response(body, "gemini-1.5-pro").unwrap()).unwrap();
        let second: Value = serde_json::from_slice(&transform_response(body, "gemini-1.5-pro").unwrap()).unwrap();

        let first_id = first["id"].as_str().unwrap();
        let second_id = second["id"].as_str().unwrap();
        assert!(first_id.starts_with("chatcmpl-vertex-"));
        assert!(second_id.starts_with("chatcmpl-vertex-"));
        assert_ne!(first_id, second_id);
    }

    #[test]
    fn blank_response_id_mints_fallback() {
        let body =
            br#"{"responseId":"   ","candidates":[{"content":{"parts":[{"text":"Hi"}]},"finishReason":"STOP"}]}"#;
        let parsed: Value = serde_json::from_slice(&transform_response(body, "gemini-1.5-pro").unwrap()).unwrap();

        assert!(parsed["id"].as_str().unwrap().starts_with("chatcmpl-vertex-"));
    }

    #[test]
    fn function_call_response() {
        let body = br#"{
            "candidates": [{
                "content": {"parts": [{"functionCall": {"name": "get_weather", "args": {"city": "NYC"}}}]},
                "finishReason": "STOP"
            }]
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(
            parsed["choices"][0]["finish_reason"], "tool_calls",
            "functionCall should override finish_reason to tool_calls"
        );
        assert!(parsed["choices"][0]["message"]["content"].is_null());

        let tc = &parsed["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "get_weather");
        assert!(tc.get("index").is_none(), "non-stream tool_calls have no index");
        let id = tc["id"].as_str().unwrap();
        assert!(id.starts_with("call_"), "minted ids should look OpenAI-shaped: {id}");
        assert_ne!(id, "get_weather", "function name must not be used as tool_call id");
        assert!(!id.contains("sig"), "thought signatures must not be stuffed into id");

        let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["city"], "NYC");
    }

    #[test]
    fn function_call_prefers_google_id() {
        let body = br#"{
            "responseId": "resp-aaa",
            "candidates": [{
                "content": {"parts": [{"functionCall": {
                    "id": "adk-call-123",
                    "name": "get_weather",
                    "args": {}
                }}]},
                "finishReason": "STOP"
            }]
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();
        let id = parsed["choices"][0]["message"]["tool_calls"][0]["id"].as_str().unwrap();
        assert_eq!(id, "adk-call-123");
        assert!(
            !id.contains("resp-aaa"),
            "OpenAI tool_call id must not embed responseId"
        );
    }

    #[test]
    fn function_call_blank_google_id_is_minted() {
        let body = br#"{
            "candidates": [{
                "content": {"parts": [{"functionCall": {"id": "  ", "name": "get_weather", "args": {}}}]},
                "finishReason": "STOP"
            }]
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();
        let id = parsed["choices"][0]["message"]["tool_calls"][0]["id"].as_str().unwrap();
        assert_ne!(id.trim(), "");
        assert_ne!(id, "  ");
        assert!(id.starts_with("call_"));
    }

    #[test]
    fn function_call_ids_differ_across_rounds() {
        let round = |response_id: &str, name: &str| {
            let body = json!({
                "responseId": response_id,
                "candidates": [{
                    "content": {
                        "parts": [{ "functionCall": { "name": name, "args": {} } }]
                    }
                }]
            });
            let output = transform_response(&serde_json::to_vec(&body).unwrap(), "gemini-1.5-pro").unwrap();
            let parsed: Value = serde_json::from_slice(&output).unwrap();
            parsed["choices"][0]["message"]["tool_calls"][0]["id"]
                .as_str()
                .unwrap()
                .to_owned()
        };

        let first = round("resp-round1", "get_weather");
        let second = round("resp-round2", "get_calendar");
        assert_ne!(first, second, "tool-call ids must not restart at call_vertex_0");
        assert!(!first.contains("resp-round1"));
        assert!(!second.contains("resp-round2"));
    }

    #[test]
    fn function_call_ids_differ_when_response_id_is_absent() {
        let body = br#"{
            "candidates": [{
                "content": {"parts": [{"functionCall": {"name": "get_weather", "args": {}}}]},
                "finishReason": "STOP"
            }]
        }"#;
        let first = transform_response(body, "gemini-1.5-pro").unwrap();
        let second = transform_response(body, "gemini-1.5-pro").unwrap();
        let first_id = serde_json::from_slice::<Value>(&first).unwrap()["choices"][0]["message"]["tool_calls"][0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let second_id =
            serde_json::from_slice::<Value>(&second).unwrap()["choices"][0]["message"]["tool_calls"][0]["id"]
                .as_str()
                .unwrap()
                .to_owned();
        assert_ne!(first_id, second_id);
    }

    #[test]
    fn parallel_function_calls_get_distinct_ids() {
        let body = br#"{
            "responseId": "resp-p",
            "candidates": [{
                "content": {"parts": [
                    {"functionCall": {"name": "get_weather", "args": {}}},
                    {"functionCall": {"name": "get_calendar", "args": {}}}
                ]},
                "finishReason": "STOP"
            }]
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();
        let calls = parsed["choices"][0]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0]["id"], calls[1]["id"]);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[1]["function"]["name"], "get_calendar");
    }

    #[test]
    fn parallel_same_name_calls_get_distinct_ids() {
        let body = br#"{
            "candidates": [{
                "content": {"parts": [
                    {"functionCall": {"name": "get_weather", "args": {"city": "NYC"}}},
                    {"functionCall": {"name": "get_weather", "args": {"city": "SFO"}}}
                ]},
                "finishReason": "STOP"
            }]
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();
        let calls = parsed["choices"][0]["message"]["tool_calls"].as_array().unwrap();
        assert_ne!(calls[0]["id"], calls[1]["id"]);
    }

    #[test]
    fn function_call_id_not_thought_signature() {
        let body = br#"{
            "candidates": [{
                "content": {"parts": [{
                    "functionCall": {"id": "google-fc-1", "name": "get_weather", "args": {}},
                    "thoughtSignature": "sig-abc"
                }]},
                "finishReason": "STOP"
            }]
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();
        let tc = &parsed["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["id"], "google-fc-1");
        assert_eq!(tc["extra_content"]["google"]["thought_signature"], "sig-abc");
        assert!(!tc["id"].as_str().unwrap().contains("sig-abc"));
    }

    #[test]
    fn nested_thought_signature_inside_function_call() {
        let body = br#"{
            "candidates": [{
                "content": {"parts": [{
                    "functionCall": {
                        "name": "get_weather",
                        "args": {},
                        "thoughtSignature": "nested-sig"
                    }
                }]},
                "finishReason": "STOP"
            }]
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();
        let tc = &parsed["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["extra_content"]["google"]["thought_signature"], "nested-sig");
        assert!(!tc["id"].as_str().unwrap().contains("nested-sig"));
    }

    #[test]
    fn function_call_preserves_thought_signature() {
        let body = br#"{
            "candidates": [{
                "content": {"parts": [{
                    "functionCall": {"name": "get_weather", "args": {"city": "NYC"}},
                    "thoughtSignature": "sig-abc"
                }]},
                "finishReason": "STOP"
            }]
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();
        let tc = &parsed["choices"][0]["message"]["tool_calls"][0];

        assert_eq!(tc["extra_content"]["google"]["thought_signature"], "sig-abc");
        assert_eq!(tc["function"]["name"], "get_weather");
    }

    #[test]
    fn text_and_function_call_combined() {
        let body = br#"{
            "candidates": [{
                "content": {"parts": [
                    {"text": "Let me check."},
                    {"functionCall": {"name": "search", "args": {"q": "rust"}}}
                ]},
                "finishReason": "STOP"
            }]
        }"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(parsed["choices"][0]["message"]["content"], "Let me check.");
        assert_eq!(
            parsed["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "search"
        );
        assert_eq!(parsed["choices"][0]["finish_reason"], "tool_calls");
    }

    #[test]
    fn max_tokens_finish_reason() {
        let body = br#"{"candidates": [{"content": {"parts": [{"text": "partial"}]}, "finishReason": "MAX_TOKENS"}]}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(parsed["choices"][0]["finish_reason"], "length");
    }

    #[test]
    fn safety_finish_reason() {
        let body = br#"{"candidates": [{"content": {"parts": []}, "finishReason": "SAFETY"}]}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(parsed["choices"][0]["finish_reason"], "content_filter");
    }

    #[test]
    fn language_and_other_finish_reasons_are_content_filter() {
        for reason in ["LANGUAGE", "OTHER"] {
            let body = format!(r#"{{"candidates": [{{"content": {{"parts": []}}, "finishReason": "{reason}"}}]}}"#);
            let output = transform_response(body.as_bytes(), "gemini-1.5-pro").unwrap();
            let parsed: Value = serde_json::from_slice(&output).unwrap();

            assert_eq!(
                parsed["choices"][0]["finish_reason"], "content_filter",
                "{reason} should map to content_filter"
            );
        }
    }

    #[test]
    fn model_armor_finish_reason_maps_to_content_filter() {
        // MODEL_ARMOR means the response was blocked by Google's Model Armor
        // enterprise safety layer. It must NOT silently map to "stop" — that
        // would misreport a blocked response as a normal completion.
        let body = br#"{"candidates": [{"content": {"parts": []}, "finishReason": "MODEL_ARMOR"}]}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(
            parsed["choices"][0]["finish_reason"], "content_filter",
            "MODEL_ARMOR must map to content_filter, not stop"
        );
    }

    #[test]
    fn malformed_function_call_maps_to_stop() {
        // MALFORMED_FUNCTION_CALL is not a content safety block — map to "stop",
        // not "content_filter".
        let body = br#"{"candidates": [{"content": {"parts": []}, "finishReason": "MALFORMED_FUNCTION_CALL"}]}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(
            parsed["choices"][0]["finish_reason"], "stop",
            "MALFORMED_FUNCTION_CALL must map to stop, not content_filter"
        );
    }

    #[test]
    fn blocked_finish_reason_beats_tool_call_parts() {
        // A blocked or malformed finish reason must win over has_tool_calls.
        // Returning "tool_calls" here would tell the client to execute a call
        // that Gemini itself considered invalid or unsafe.
        let body = br#"{"candidates": [{
            "content": {"parts": [{"functionCall": {"name": "get_weather", "args": {"city": "NYC"}}}]},
            "finishReason": "MALFORMED_FUNCTION_CALL"
        }]}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(
            parsed["choices"][0]["finish_reason"], "stop",
            "MALFORMED_FUNCTION_CALL must not be promoted to tool_calls"
        );
    }

    #[test]
    fn function_call_absent_args_becomes_empty_object() {
        // args absent → valid no-argument call, arguments must be "{}".
        let body = br#"{"candidates": [{"content": {"parts": [{"functionCall": {"name": "get_time"}}]}, "finishReason": "STOP"}]}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(
            parsed["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            "{}"
        );
    }

    #[test]
    fn function_call_non_object_args_returns_error() {
        // args is a string, not an object — must be rejected, not silently {}
        for bad_args in [r#""a string""#, "42", "true", r#"["a","b"]"#] {
            let body = format!(
                r#"{{"candidates": [{{"content": {{"parts": [{{"functionCall": {{"name": "f", "args": {bad_args}}}}}]}}, "finishReason": "STOP"}}]}}"#
            );
            let err = transform_response(body.as_bytes(), "gemini-1.5-pro").unwrap_err();
            assert!(
                err.to_string().contains("functionCall.args must be a JSON object"),
                "expected args type error for {bad_args}, got: {err}"
            );
        }
    }

    #[test]
    fn stream_function_call_non_object_args_returns_error() {
        // Same validation must fire on the streaming path.
        let data = br#"{"candidates": [{"content": {"parts": [{"functionCall": {"name": "f", "args": "bad"}}]}, "finishReason": "STOP"}]}"#;
        let mut state = StreamTranslateState::new();
        let err = transform_stream_chunk(data, "gemini-1.5-pro", &mut state).unwrap_err();
        assert!(
            err.contains("functionCall.args must be a JSON object"),
            "expected args type error, got: {err}"
        );
    }

    #[test]
    fn missing_usage_is_omitted() {
        let body = br#"{"candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}]}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert!(parsed.get("usage").is_none());
    }

    #[test]
    fn null_usage_is_omitted() {
        let body = br#"{"candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}], "usageMetadata": null}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert!(parsed.get("usage").is_none());
    }

    #[test]
    fn logprobs_translated_from_gemini_format() {
        let body = br#"{
            "candidates": [{
                "content": {"parts": [{"text": "Hi"}]},
                "finishReason": "STOP",
                "logprobsResult": {
                    "chosenCandidates": [
                        {"token": "Hi", "tokenId": 1, "logProbability": -0.05}
                    ],
                    "topCandidates": [
                        {"candidates": [
                            {"token": "Hi", "tokenId": 1, "logProbability": -0.05},
                            {"token": "Hello", "tokenId": 2, "logProbability": -1.2}
                        ]}
                    ]
                }
            }]
        }"#;
        let output = transform_response(body, "gemini-2.0-flash").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();
        let lp = &parsed["choices"][0]["logprobs"]["content"][0];

        assert_eq!(lp["token"], "Hi");
        assert_eq!(lp["logprob"], -0.05);
        assert_eq!(lp["bytes"], json!([72, 105]));
        assert_eq!(lp["top_logprobs"].as_array().unwrap().len(), 2);
        assert_eq!(lp["top_logprobs"][1]["token"], "Hello");
        assert!(parsed["choices"][0]["logprobs"]["refusal"].is_null());
    }

    #[test]
    fn logprobs_is_null_when_not_requested() {
        let body = br#"{"candidates": [{"content": {"parts": [{"text": "Hi"}]}, "finishReason": "STOP"}]}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert!(parsed["choices"][0]["logprobs"].is_null());
    }

    #[test]
    fn empty_candidates_is_untranslatable() {
        let body = br#"{"candidates": []}"#;
        let err = transform_response(body, "gemini-1.5-pro").unwrap_err();
        assert!(err.to_string().contains("no candidates"));
    }

    #[test]
    fn no_content_parts_returns_null_content() {
        let body = br#"{"candidates": [{"finishReason": "SAFETY"}]}"#;
        let output = transform_response(body, "gemini-1.5-pro").unwrap();
        let parsed: Value = serde_json::from_slice(&output).unwrap();

        assert!(parsed["choices"][0]["message"]["content"].is_null());
    }

    #[test]
    fn invalid_json_fails() {
        let err = transform_response(b"not json", "gemini-1.5-pro").unwrap_err();
        assert!(err.to_string().contains("invalid JSON"));
    }

    #[test]
    fn prompt_blocked_without_candidates_is_typed_prompt_block() {
        let body = br#"{"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"prompt violates policy"}}"#;
        match transform_response(body, "gemini-2.0-flash").unwrap_err() {
            TransformResponseError::PromptBlocked(block) => {
                assert_eq!(block.reason, "SAFETY");
                assert_eq!(block.message, "prompt violates policy");
            },
            TransformResponseError::Untranslatable(msg) => panic!("expected PromptBlocked, got: {msg}"),
        }
    }

    #[test]
    fn prompt_block_reason_classification_is_bounded() {
        let oversized = "X".repeat(64 * 1024);
        for (raw, classified) in [
            ("SAFETY", "SAFETY"),
            ("OTHER", "OTHER"),
            ("not-a-documented-reason", "other"),
            (oversized.as_str(), "other"),
            ("", "other"),
        ] {
            let body = format!(r#"{{"promptFeedback":{{"blockReason":"{raw}"}}}}"#);
            match transform_response(body.as_bytes(), "gemini-2.0-flash").unwrap_err() {
                TransformResponseError::PromptBlocked(block) => {
                    assert_eq!(block.classified_reason(), classified, "raw: `{raw}`");
                },
                TransformResponseError::Untranslatable(msg) => {
                    panic!("expected PromptBlocked, got: {msg}")
                },
            }
        }
    }

    #[test]
    fn prompt_block_without_message_falls_back_to_generic_text() {
        // The issue #2185 fixture: blockReason only, no blockReasonMessage.
        let body = br#"{"promptFeedback":{"blockReason":"OTHER"}}"#;
        match transform_response(body, "gemini-2.0-flash").unwrap_err() {
            TransformResponseError::PromptBlocked(block) => {
                assert_eq!(block.reason, "OTHER");
                assert!(!block.message.is_empty(), "fallback message must not be empty");
            },
            TransformResponseError::Untranslatable(msg) => panic!("expected PromptBlocked, got: {msg}"),
        }
    }

    #[test]
    fn empty_candidates_array_with_prompt_block_is_typed_prompt_block() {
        // ProtoJSON presence: an explicit empty array is the same absence
        // as an omitted field, so both representations get the envelope.
        let body = br#"{"candidates":[],"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"prompt violates policy"}}"#;
        match transform_response(body, "gemini-2.0-flash").unwrap_err() {
            TransformResponseError::PromptBlocked(block) => {
                assert_eq!(block.reason, "SAFETY");
                assert_eq!(block.message, "prompt violates policy");
            },
            TransformResponseError::Untranslatable(msg) => panic!("expected PromptBlocked, got: {msg}"),
        }
    }

    #[test]
    fn vertex_error_outranks_prompt_block_with_empty_candidates() {
        let body =
            br#"{"candidates":[],"error":{"message":"Quota exceeded"},"promptFeedback":{"blockReason":"SAFETY"}}"#;
        match transform_response(body, "gemini-2.0-flash").unwrap_err() {
            TransformResponseError::Untranslatable(msg) => {
                assert!(msg.contains("Vertex error in response frame"), "{msg}");
            },
            TransformResponseError::PromptBlocked(block) => {
                panic!("expected Untranslatable, got a prompt block: {}", block.reason)
            },
        }
    }

    #[test]
    fn vertex_error_outranks_prompt_block_in_classification() {
        // A malformed body carrying both must not report a prompt block.
        let body = br#"{"error":{"message":"Quota exceeded"},"promptFeedback":{"blockReason":"SAFETY"}}"#;
        match transform_response(body, "gemini-2.0-flash").unwrap_err() {
            TransformResponseError::Untranslatable(msg) => {
                assert!(msg.contains("Vertex error in response frame"), "{msg}");
            },
            TransformResponseError::PromptBlocked(block) => {
                panic!("expected Untranslatable, got a prompt block: {}", block.reason)
            },
        }
    }

    #[test]
    fn vertex_error_in_200_returns_error() {
        let body = br#"{"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED"}}"#;
        let err = transform_response(body, "gemini-2.0-flash").unwrap_err();
        assert!(err.to_string().contains("Vertex error in response frame"), "{err}");
    }

    // -------------------------------------------------------------------------
    // Streaming chunks
    // -------------------------------------------------------------------------

    #[test]
    fn stream_chunk_first_includes_role() {
        let mut state = new_stream_state(1_700_000_000);
        let parsed = translate_stream(&mut state, br#"{"candidates":[{"content":{"parts":[{"text":"Hi"}]}}]}"#);

        assert_eq!(parsed["object"], "chat.completion.chunk");
        assert_eq!(parsed["created"], 1_700_000_000);
        assert!(parsed["id"].as_str().unwrap().starts_with("chatcmpl-vertex-"));
        assert_eq!(parsed["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(parsed["choices"][0]["delta"]["content"], "Hi");
        assert!(parsed["choices"][0]["finish_reason"].is_null());
    }

    #[test]
    fn stream_text_part_with_default_thought_and_signature_translates() {
        let mut state = new_stream_state(1_700_000_000);
        let first = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"Hello", "thought":false}]}}]}"#,
        );
        let last = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"", "thoughtSignature":"sig-text"}]},"finishReason":"STOP"}]}"#,
        );
        assert_eq!(first["choices"][0]["delta"]["content"], "Hello");
        assert_eq!(last["choices"][0]["delta"]["content"], "");
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
        assert!(state.is_complete());
    }

    #[test]
    fn stream_signature_only_terminal_part_translates() {
        let mut state = new_stream_state(1_700_000_000);
        let first = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}"#,
        );
        let last = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"thoughtSignature":"sig-only"}]},"finishReason":"STOP"}]}"#,
        );
        assert_eq!(first["choices"][0]["delta"]["content"], "Hello");
        assert!(last["choices"][0]["delta"]["content"].is_null());
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
        assert!(state.is_complete());
    }

    #[test]
    fn stream_chunk_subsequent_omits_role() {
        let mut state = new_stream_state(1_700_000_000);
        drop(translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"Hi"}]}}]}"#,
        ));
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":" world"}]}}]}"#,
        );

        assert!(parsed["choices"][0]["delta"].get("role").is_none());
        assert_eq!(parsed["choices"][0]["delta"]["content"], " world");
    }

    #[test]
    fn stream_chunk_finish_reason() {
        let mut state = new_stream_state(1_700_000_000);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":""}]},"finishReason":"STOP"}]}"#,
        );

        assert_eq!(parsed["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn stream_chunk_logprobs_translated() {
        let mut state = new_stream_state(1);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"Hi"}]},"logprobsResult":{"chosenCandidates":[{"token":"Hi","logProbability":-0.1}],"topCandidates":[{"candidates":[{"token":"Hi","logProbability":-0.1}]}]}}]}"#,
        );

        let lp = &parsed["choices"][0]["logprobs"]["content"][0];
        assert_eq!(lp["token"], "Hi");
        assert_eq!(lp["logprob"], -0.1);
        assert!(lp["bytes"].is_array());
    }

    #[test]
    fn stream_chunk_logprobs_null_when_absent() {
        let mut state = new_stream_state(1);
        let parsed = translate_stream(&mut state, br#"{"candidates":[{"content":{"parts":[{"text":"Hi"}]}}]}"#);

        assert!(parsed["choices"][0]["logprobs"].is_null());
    }

    #[test]
    fn stream_function_call_sets_index_and_does_not_embed_response_id() {
        let mut state = new_stream_state(1);
        let parsed = translate_stream(
            &mut state,
            br#"{"responseId":"resp-s","candidates":[{"content":{"parts":[{"functionCall":{"name":"search","args":{}}}]}}]}"#,
        );

        assert_eq!(parsed["id"], "resp-s");
        let tc = &parsed["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc["index"], 0);
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "search");
        let id = tc["id"].as_str().unwrap();
        assert_ne!(id, "search");
        assert!(!id.contains("resp-s"));
        assert_eq!(tc["function"]["arguments"], "{}");
    }

    #[test]
    fn stream_no_argument_function_call_is_finalized_on_same_frame() {
        let mut state = new_stream_state(1_700_000_000);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"name":"get_time"}}]},"finishReason":"STOP"}]}"#,
        );

        let choice = &parsed["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["delta"]["tool_calls"][0]["function"]["name"], "get_time");
        assert_eq!(choice["delta"]["tool_calls"][0]["function"]["arguments"], "{}");
    }

    #[test]
    fn stream_no_argument_function_call_follows_late_name_fragment() {
        let mut state = new_stream_state(1_700_000_000);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-time"}},{"functionCall":{"id":"fc-time","name":"get_time"}}]},"finishReason":"STOP"}]}"#,
        );

        let choice = &parsed["choices"][0];
        let tool_calls = choice["delta"]["tool_calls"].as_array().unwrap();
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(tool_calls.len(), 2);
        assert!(tool_calls[0].get("function").is_none());
        assert_eq!(tool_calls[1]["function"]["name"], "get_time");
        assert_eq!(tool_calls[1]["function"]["arguments"], "{}");
    }

    #[test]
    fn stream_no_argument_function_call_is_finalized_on_later_terminal_frame() {
        let mut state = new_stream_state(1_700_000_000);
        let first = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-time","name":"get_time"}}]}}]}"#,
        );
        assert!(
            first["choices"][0]["delta"]["tool_calls"][0]["function"]
                .get("arguments")
                .is_none()
        );

        let terminal = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[]},"finishReason":"STOP"}]}"#,
        );
        let choice = &terminal["choices"][0];
        let call = &choice["delta"]["tool_calls"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(call["index"], 0);
        assert!(
            call.get("id").is_none(),
            "continuation must not repeat the tool-call id"
        );
        assert_eq!(call["function"]["arguments"], "{}");
    }

    #[test]
    fn stream_delayed_arguments_are_preserved_on_terminal_frame() {
        let mut state = new_stream_state(1_700_000_000);
        drop(translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-search","name":"search"}}]}}]}"#,
        ));

        let terminal = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-search","args":{"q":"praxis"}}}]},"finishReason":"STOP"}]}"#,
        );
        let choice = &terminal["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(
            choice["delta"]["tool_calls"][0]["function"]["arguments"],
            r#"{"q":"praxis"}"#
        );
    }

    #[test]
    fn stream_truncated_function_call_does_not_get_empty_arguments() {
        let mut state = new_stream_state(1_700_000_000);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"name":"search"}}]},"finishReason":"MAX_TOKENS"}]}"#,
        );

        let choice = &parsed["choices"][0];
        assert_eq!(choice["finish_reason"], "length");
        assert!(choice["delta"]["tool_calls"][0]["function"].get("arguments").is_none());
    }

    #[test]
    fn stream_function_call_prefers_google_id() {
        let mut state = new_stream_state(1);
        let parsed = translate_stream(
            &mut state,
            br#"{"responseId":"resp-s","candidates":[{"content":{"parts":[{"functionCall":{"id":"vertex-fc-9","name":"search","args":{"q":"rust"}}}]}}]}"#,
        );
        let tc = &parsed["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc["id"], "vertex-fc-9");
        assert_eq!(tc["index"], 0);
    }

    #[test]
    fn stream_parallel_function_calls_in_one_frame_get_distinct_indices() {
        let mut state = new_stream_state(1);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[
                {"functionCall":{"name":"get_weather","args":{}}},
                {"functionCall":{"name":"get_calendar","args":{}}}
            ]}}]}"#,
        );
        let calls = parsed["choices"][0]["delta"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls[0]["index"], 0);
        assert_eq!(calls[1]["index"], 1);
        assert_ne!(calls[0]["id"], calls[1]["id"]);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[1]["function"]["name"], "get_calendar");
    }

    #[test]
    fn stream_two_frames_keep_stable_ids_and_indices() {
        let mut state = new_stream_state(1);
        let first = translate_stream(
            &mut state,
            br#"{"responseId":"resp-s","candidates":[{"content":{"parts":[{"functionCall":{"name":"get_weather","args":{"city":"NYC"}}}]}}]}"#,
        );
        let second = translate_stream(
            &mut state,
            br#"{"responseId":"resp-s","candidates":[{"content":{"parts":[{"functionCall":{"name":"get_calendar","args":{}}}]}}]}"#,
        );

        let weather = &first["choices"][0]["delta"]["tool_calls"][0];
        let calendar = &second["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(weather["index"], 0);
        assert_eq!(calendar["index"], 1);
        assert_ne!(weather["id"], calendar["id"]);
        assert_eq!(weather["function"]["name"], "get_weather");
        assert_eq!(calendar["function"]["name"], "get_calendar");
        assert_eq!(first["id"], second["id"]);
        assert_eq!(first["id"], "resp-s");
    }

    #[test]
    fn stream_same_google_id_across_frames_reuses_slot() {
        let mut state = new_stream_state(1);
        let first = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-1","name":"search"}}]}}]}"#,
        );
        let second = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-1","args":{"q":"rust"}}}]}}]}"#,
        );

        let start = &first["choices"][0]["delta"]["tool_calls"][0];
        let cont = &second["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(start["id"], "fc-1");
        assert_eq!(start["index"], 0);
        assert_eq!(start["function"]["name"], "search");
        assert!(start["function"].get("arguments").is_none());
        assert_eq!(cont["index"], 0);
        assert!(cont.get("id").is_none(), "continuation omits id");
        assert_eq!(cont["function"]["arguments"], r#"{"q":"rust"}"#);
    }

    #[test]
    fn stream_args_only_frame_attaches_to_last_slot() {
        let mut state = new_stream_state(1);
        let first = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"name":"search"}}]}}]}"#,
        );
        let second = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"args":{"q":"praxis"}}}]}}]}"#,
        );

        let start = &first["choices"][0]["delta"]["tool_calls"][0];
        let cont = &second["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(start["index"], 0);
        assert_eq!(cont["index"], 0);
        assert!(cont.get("id").is_none(), "args-only continuation omits id");
        assert_eq!(cont["function"]["arguments"], r#"{"q":"praxis"}"#);
    }

    #[test]
    fn stream_duplicate_complete_call_does_not_emit_second_delta() {
        let mut state = new_stream_state(1);
        let first = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-dup","name":"search","args":{"q":"a"}}}]}}]}"#,
        );
        let second = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-dup","name":"search","args":{"q":"a"}}}]}}]}"#,
        );

        assert_eq!(first["choices"][0]["delta"]["tool_calls"][0]["id"], "fc-dup");
        assert!(
            second["choices"][0]["delta"].get("tool_calls").is_none(),
            "identical follow-up must not concatenate a second JSON args blob"
        );
    }

    #[test]
    fn stream_completion_id_is_sticky_when_response_id_arrives_late() {
        let mut state = new_stream_state(1);
        let first = translate_stream(&mut state, br#"{"candidates":[{"content":{"parts":[{"text":"Hi"}]}}]}"#);
        let second = translate_stream(
            &mut state,
            br#"{"responseId":"resp-late","candidates":[{"content":{"parts":[{"text":"!"}]}}]}"#,
        );

        assert!(first["id"].as_str().unwrap().starts_with("chatcmpl-vertex-"));
        assert_eq!(first["id"], second["id"]);
        assert_ne!(second["id"], "resp-late");
    }

    #[test]
    fn stream_completion_id_trims_upstream_response_id() {
        let mut state = new_stream_state(1);
        let parsed = translate_stream(
            &mut state,
            br#"{"responseId":"  resp-padded  ","candidates":[{"content":{"parts":[{"text":"Hi"}]}}]}"#,
        );

        assert_eq!(parsed["id"], "resp-padded");
    }

    #[test]
    fn missing_response_id_mints_unique_fallback_per_stream() {
        let data = br#"{"candidates":[{"content":{"parts":[{"text":"Hi"}]}}]}"#;
        let mut first_state = new_stream_state(1);
        let mut second_state = new_stream_state(1);

        let first = translate_stream(&mut first_state, data);
        let second = translate_stream(&mut second_state, data);
        let first_id = first["id"].as_str().unwrap();
        let second_id = second["id"].as_str().unwrap();

        assert!(first_id.starts_with("chatcmpl-vertex-"));
        assert!(second_id.starts_with("chatcmpl-vertex-"));
        assert_ne!(first_id, second_id);
    }

    #[test]
    fn stream_finish_after_tool_call_maps_to_tool_calls() {
        let mut state = new_stream_state(1);
        drop(translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"name":"search","args":{}}}]}}]}"#,
        ));
        let done = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[]},"finishReason":"STOP"}]}"#,
        );

        assert_eq!(done["choices"][0]["finish_reason"], "tool_calls");
    }

    #[test]
    fn stream_thought_signature_on_first_delta_only() {
        let mut state = new_stream_state(1);
        let first = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{
                "functionCall":{"id":"fc-sig","name":"search"},
                "thoughtSignature":"sig-abc"
            }]}}]}"#,
        );
        let second = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-sig","args":{"q":"x"}}}]}}]}"#,
        );

        let start = &first["choices"][0]["delta"]["tool_calls"][0];
        let cont = &second["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(start["extra_content"]["google"]["thought_signature"], "sig-abc");
        assert!(!start["id"].as_str().unwrap().contains("sig-abc"));
        assert!(cont.get("extra_content").is_none());
    }

    #[test]
    fn stream_thought_signature_on_later_frame() {
        let mut state = new_stream_state(1);
        let first = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-sig","name":"search"}}]}}]}"#,
        );
        let second = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{
                "functionCall":{"id":"fc-sig","args":{"q":"x"}},
                "thoughtSignature":"sig-late"
            }]}}]}"#,
        );

        let start = &first["choices"][0]["delta"]["tool_calls"][0];
        let cont = &second["choices"][0]["delta"]["tool_calls"][0];
        assert!(start.get("extra_content").is_none());
        assert_eq!(cont["index"], 0);
        assert_eq!(cont["extra_content"]["google"]["thought_signature"], "sig-late");
        assert_eq!(cont["function"]["arguments"], r#"{"q":"x"}"#);
        assert!(cont.get("id").is_none());
    }

    #[test]
    fn stream_thought_signature_alone_on_later_frame() {
        let mut state = new_stream_state(1);
        drop(translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-sig","name":"search","args":{}}}]}}]}"#,
        ));
        let second = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{
                "functionCall":{"id":"fc-sig"},
                "thoughtSignature":"sig-late"
            }]}}]}"#,
        );

        let cont = &second["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(cont["index"], 0);
        assert_eq!(cont["extra_content"]["google"]["thought_signature"], "sig-late");
        assert!(cont.get("function").is_none());
        assert!(cont.get("id").is_none());
    }

    // -------------------------------------------------------------------------
    // Upstream error and content block detection
    // -------------------------------------------------------------------------

    #[test]
    fn stream_vertex_error_frame_rejected() {
        let mut state = new_stream_state(1);
        let err = transform_stream_chunk(
            br#"{"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED"}}"#,
            "gemini-2.0-flash",
            &mut state,
        )
        .unwrap_err();
        assert!(err.contains("Quota exceeded"), "error message should propagate: {err}");
    }

    #[test]
    fn stream_vertex_error_frame_missing_message() {
        let mut state = new_stream_state(1);
        let err = transform_stream_chunk(
            br#"{"error":{"code":500,"status":"INTERNAL"}}"#,
            "gemini-2.0-flash",
            &mut state,
        )
        .unwrap_err();
        assert!(err.contains("upstream returned an error frame"), "{err}");
    }

    #[test]
    fn stream_prompt_blocked_frame_rejected() {
        let mut state = new_stream_state(1);
        let err = transform_stream_chunk(
            br#"{"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"prompt violates policy"}}"#,
            "gemini-2.0-flash",
            &mut state,
        )
        .unwrap_err();
        assert!(
            err.contains("prompt violates policy"),
            "block message should propagate: {err}"
        );
    }

    #[test]
    fn stream_prompt_blocked_without_message() {
        let mut state = new_stream_state(1);
        let err = transform_stream_chunk(
            br#"{"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"}}"#,
            "gemini-2.0-flash",
            &mut state,
        )
        .unwrap_err();
        assert!(err.contains("prompt blocked"), "{err}");
    }

    #[test]
    fn stream_include_usage_defers_usage_to_trailing_chunk() {
        let mut state = new_stream_state(1);
        state.set_include_usage(true);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"!"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":1,"totalTokenCount":4}}"#,
        );

        assert!(parsed["usage"].is_null(), "content chunks carry usage: null");
        assert_eq!(parsed["choices"][0]["finish_reason"], "stop");

        let usage_bytes = take_stream_usage_chunk(&mut state, "gemini-1.5-pro").unwrap();
        let usage: Value = serde_json::from_slice(&usage_bytes).unwrap();
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["prompt_tokens"], 3);
        assert_eq!(usage["usage"]["completion_tokens"], 1);
        assert_eq!(usage["usage"]["total_tokens"], 4);
        assert!(usage["usage"].get("prompt_tokens_details").is_none());
        assert!(usage["usage"].get("completion_tokens_details").is_none());
        assert_eq!(usage["id"], parsed["id"]);
    }

    #[test]
    fn stream_trailing_usage_counts_thoughts_from_latest_frame() {
        let mut state = new_stream_state(1);
        state.set_include_usage(true);
        translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"Hel"}]}}],"usageMetadata":{"promptTokenCount":50,"thoughtsTokenCount":200}}"#,
        );
        translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"lo"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":50,"candidatesTokenCount":80,"thoughtsTokenCount":200,"totalTokenCount":330}}"#,
        );

        let usage: Value =
            serde_json::from_slice(&take_stream_usage_chunk(&mut state, "gemini-2.5-flash").unwrap()).unwrap();
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["prompt_tokens"], 50);
        assert_eq!(usage["usage"]["completion_tokens"], 280);
        assert_eq!(usage["usage"]["total_tokens"], 330);
        assert_eq!(
            usage["usage"]["completion_tokens_details"],
            json!({"reasoning_tokens": 200})
        );
    }

    #[test]
    fn stream_trailing_usage_carries_cached_tokens_from_latest_frame() {
        let mut state = new_stream_state(1);
        state.set_include_usage(true);
        translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"Hel"}]}}],"usageMetadata":{"promptTokenCount":100,"cachedContentTokenCount":80}}"#,
        );
        translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"lo"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":100,"cachedContentTokenCount":80,"candidatesTokenCount":2,"totalTokenCount":102}}"#,
        );

        let usage: Value =
            serde_json::from_slice(&take_stream_usage_chunk(&mut state, "gemini-1.5-pro").unwrap()).unwrap();
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["prompt_tokens"], 100);
        assert_eq!(usage["usage"]["completion_tokens"], 2);
        assert_eq!(usage["usage"]["total_tokens"], 102);
        assert_eq!(usage["usage"]["prompt_tokens_details"], json!({"cached_tokens": 80}));
    }

    #[test]
    fn stream_preserves_all_candidates_and_their_indices() {
        let mut state = new_stream_state(1);
        state.set_expected_candidate_count(2);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"index":0,"content":{"parts":[{"text":"first"}]}},{"index":1,"content":{"parts":[{"text":"second"}]},"finishReason":"STOP"}]}"#,
        );

        assert_eq!(parsed["choices"].as_array().unwrap().len(), 2);
        assert_eq!(parsed["choices"][0]["index"], 0);
        assert_eq!(parsed["choices"][0]["delta"]["content"], "first");
        assert_eq!(parsed["choices"][1]["index"], 1);
        assert_eq!(parsed["choices"][1]["delta"]["content"], "second");
        assert_eq!(parsed["choices"][1]["finish_reason"], "stop");
    }

    #[test]
    fn stream_single_candidate_without_index_defaults_to_zero() {
        let mut state = new_stream_state(1);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"first"}]}}]}"#,
        );

        assert_eq!(parsed["choices"][0]["index"], 0);
    }

    #[test]
    fn stream_multi_candidate_frame_requires_explicit_indices() {
        let mut state = new_stream_state(1);
        state.set_expected_candidate_count(2);
        let err = transform_stream_chunk(
            br#"{"candidates":[{"index":1,"content":{"parts":[{"text":"second"}]}},{"content":{"parts":[{"text":"first"}]}}]}"#,
            "gemini-1.5-pro",
            &mut state,
        )
        .unwrap_err();

        assert!(err.contains("without an explicit index"), "unexpected error: {err}");
    }

    #[test]
    fn stream_multi_candidate_frame_rejects_duplicate_indices() {
        let mut state = new_stream_state(1);
        state.set_expected_candidate_count(2);
        let err = transform_stream_chunk(
            br#"{"candidates":[{"index":1,"content":{"parts":[{"text":"one"}]}},{"index":1,"content":{"parts":[{"text":"two"}]}}]}"#,
            "gemini-1.5-pro",
            &mut state,
        )
        .unwrap_err();

        assert!(err.contains("duplicate candidate index 1"), "unexpected error: {err}");
    }

    #[test]
    fn stream_late_single_candidate_uses_explicit_index() {
        let mut state = new_stream_state(1);
        state.set_expected_candidate_count(2);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"index":1,"content":{"parts":[{"text":"continued"}]}}]}"#,
        );

        assert_eq!(parsed["choices"][0]["index"], 1);
    }

    #[test]
    fn stream_ignores_empty_duplicate_terminal_and_keeps_usage() {
        let mut state = new_stream_state(1);
        state.set_include_usage(true);
        drop(translate_stream(
            &mut state,
            br#"{"candidates":[{"index":0,"content":{"parts":[]},"finishReason":"STOP"}]}"#,
        ));

        let duplicate = transform_stream_chunk(
            br#"{"candidates":[{"index":0,"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":1,"totalTokenCount":4}}"#,
            "gemini-1.5-pro",
            &mut state,
        )
        .unwrap();
        assert!(duplicate.is_none());

        let usage: Value =
            serde_json::from_slice(&take_stream_usage_chunk(&mut state, "gemini-1.5-pro").unwrap()).unwrap();
        assert_eq!(usage["usage"]["total_tokens"], 4);
    }

    #[test]
    fn stream_rejects_nonempty_frame_after_candidate_finished() {
        let mut state = new_stream_state(1);
        drop(translate_stream(
            &mut state,
            br#"{"candidates":[{"index":0,"content":{"parts":[]},"finishReason":"STOP"}]}"#,
        ));

        let err = transform_stream_chunk(
            br#"{"candidates":[{"index":0,"content":{"parts":[{"text":"late"}]},"finishReason":"STOP"}]}"#,
            "gemini-1.5-pro",
            &mut state,
        )
        .unwrap_err();
        assert!(
            err.contains("emitted data after its finishReason"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn stream_tracks_first_delta_and_tool_slots_per_candidate() {
        let mut state = new_stream_state(1);
        state.set_expected_candidate_count(2);
        let first = translate_stream(
            &mut state,
            br#"{"candidates":[{"index":0,"content":{"parts":[{"functionCall":{"name":"search","args":{"q":"first"}}}]}}]}"#,
        );
        let second = translate_stream(
            &mut state,
            br#"{"candidates":[{"index":0,"content":{"parts":[{"text":"continued"}]}},{"index":1,"content":{"parts":[{"functionCall":{"name":"search","args":{"q":"second"}}}]}}]}"#,
        );

        assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
        assert!(second["choices"][0]["delta"].get("role").is_none());
        assert_eq!(second["choices"][1]["delta"]["role"], "assistant");
        assert_eq!(first["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
        assert_eq!(second["choices"][1]["delta"]["tool_calls"][0]["index"], 0);
        assert_ne!(
            first["choices"][0]["delta"]["tool_calls"][0]["id"], second["choices"][1]["delta"]["tool_calls"][0]["id"],
            "each candidate must maintain independent tool-call identity"
        );
    }

    /// When the client requests `include_usage` but Vertex never sends
    /// `usageMetadata`, content chunks still carry `usage: null` and no
    /// trailing usage chunk is produced.  The `[DONE]` sentinel follows
    /// immediately.  This is intentional: the proxy cannot fabricate
    /// counts it did not receive.
    #[test]
    fn stream_include_usage_without_metadata_emits_no_trailing_chunk() {
        let mut state = new_stream_state(1);
        state.set_include_usage(true);
        // Frame has candidates but NO usageMetadata.
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"!"}]},"finishReason":"STOP"}]}"#,
        );

        assert!(parsed["usage"].is_null(), "content chunk still carries usage: null");
        assert!(
            take_stream_usage_chunk(&mut state, "gemini-2.0-flash").is_none(),
            "no usageMetadata received → no trailing usage chunk"
        );
    }

    #[test]
    fn stream_without_include_usage_omits_usage_field() {
        let mut state = new_stream_state(1);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[{"text":"!"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":1,"totalTokenCount":4}}"#,
        );

        assert!(
            parsed.get("usage").is_none(),
            "OpenAI omits usage unless include_usage is set"
        );
        assert!(take_stream_usage_chunk(&mut state, "gemini-1.5-pro").is_none());
    }

    #[test]
    fn stream_usage_only_frame_is_not_an_error() {
        let mut state = new_stream_state(1);
        let result = transform_stream_chunk(
            br#"{"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15}}"#,
            "gemini-2.0-flash",
            &mut state,
        );
        assert!(
            matches!(result, Ok(None)),
            "usage-only frame should be skipped, not error: {result:?}"
        );
    }

    #[test]
    fn stream_usage_only_frame_feeds_trailing_chunk() {
        let mut state = new_stream_state(1);
        state.set_include_usage(true);
        assert!(
            transform_stream_chunk(
                br#"{"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15}}"#,
                "gemini-2.0-flash",
                &mut state,
            )
            .unwrap()
            .is_none()
        );

        let usage: Value =
            serde_json::from_slice(&take_stream_usage_chunk(&mut state, "gemini-2.0-flash").unwrap()).unwrap();
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["total_tokens"], 15);
        assert!(usage["id"].as_str().unwrap().starts_with("chatcmpl-vertex-"));
    }

    #[test]
    fn stream_metadata_first_preserves_later_response_id() {
        let mut state = new_stream_state(1);
        state.set_include_usage(true);
        assert!(
            transform_stream_chunk(
                br#"{"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15}}"#,
                "gemini-2.0-flash",
                &mut state,
            )
            .unwrap()
            .is_none()
        );
        assert!(state.completion_id.is_none());

        let content = translate_stream(
            &mut state,
            br#"{"responseId":"resp-after-metadata","candidates":[{"content":{"parts":[{"text":"Hi"}]},"finishReason":"STOP"}]}"#,
        );
        assert_eq!(content["id"], "resp-after-metadata");

        let usage: Value =
            serde_json::from_slice(&take_stream_usage_chunk(&mut state, "gemini-2.0-flash").unwrap()).unwrap();
        assert_eq!(usage["id"], "resp-after-metadata");
        assert_eq!(usage["usage"]["total_tokens"], 15);
    }

    #[test]
    fn stream_empty_json_is_not_an_error() {
        let mut state = new_stream_state(1);
        let result = transform_stream_chunk(b"{}", "gemini-2.0-flash", &mut state);
        assert!(
            matches!(result, Ok(None)),
            "empty JSON should be skipped, not error: {result:?}"
        );
    }

    #[test]
    fn stream_prompt_feedback_without_block_reason_is_not_an_error() {
        // promptFeedback can carry safetyRatings without blockReason.
        let mut state = new_stream_state(1);
        let result = transform_stream_chunk(
            br#"{"promptFeedback":{"safetyRatings":[{"category":"HARM_CATEGORY_HATE_SPEECH","probability":"NEGLIGIBLE"}]}}"#,
            "gemini-2.0-flash",
            &mut state,
        );
        assert!(
            result.is_ok(),
            "promptFeedback without blockReason should pass: {result:?}"
        );
    }

    #[test]
    fn stream_candidates_with_safety_finish_reason_translates_normally() {
        // finishReason: SAFETY on an actual candidate is not an error frame;
        // it should translate to content_filter.
        let mut state = new_stream_state(1);
        let parsed = translate_stream(
            &mut state,
            br#"{"candidates":[{"content":{"parts":[]},"finishReason":"SAFETY"}]}"#,
        );
        assert_eq!(parsed["choices"][0]["finish_reason"], "content_filter");
    }

    #[test]
    fn stream_candidate_index_exceeding_expected_count_is_rejected() {
        let mut state = new_stream_state(1); // n: 1 -> expected_candidate_count = 1
        let data = br#"{"candidates":[{"index":1,"content":{"parts":[{"text":"hello"}]}}]}"#;
        let err = transform_stream_chunk(data, "gemini-2.0-flash", &mut state).unwrap_err();
        assert!(
            err.contains("candidate index 1 exceeds allowed candidate count (1)"),
            "expected candidate index error, got: {err}"
        );
    }

    #[test]
    fn stream_candidate_count_above_max_limit_fails_completion() {
        let mut state = new_stream_state(1);
        state.set_expected_candidate_count(65);
        assert_eq!(state.expected_candidate_count, 65);
        assert_eq!(state.allowed_candidate_count(), MAX_STREAM_CANDIDATES);

        for i in 0..MAX_STREAM_CANDIDATES {
            state.seen_candidates.insert(i);
            state.finished_candidates.insert(i);
        }
        assert!(
            !state.is_complete(),
            "64 finished candidates when 65 expected must not be complete"
        );
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "tests tool call slot overflow limit")]
    fn stream_tool_call_slots_exceeding_max_limit_is_rejected() {
        let mut state = new_stream_state(1);
        for i in 0..MAX_STREAM_TOOL_CALL_SLOTS {
            let data = json!({
                "candidates": [{
                    "index": 0,
                    "content": {
                        "parts": [{
                            "functionCall": {
                                "id": format!("id-{i}"),
                                "name": "f",
                                "args": {}
                            }
                        }]
                    }
                }]
            })
            .to_string();
            transform_stream_chunk(data.as_bytes(), "gemini-2.0-flash", &mut state).unwrap();
        }

        let overflow_data = json!({
            "candidates": [{
                "index": 0,
                "content": {
                    "parts": [{
                        "functionCall": {
                            "id": "id-overflow",
                            "name": "f",
                            "args": {}
                        }
                    }]
                }
            }]
        })
        .to_string();
        let err = transform_stream_chunk(overflow_data.as_bytes(), "gemini-2.0-flash", &mut state).unwrap_err();
        assert!(
            err.contains("exceeded maximum tool-call slots per candidate"),
            "expected slot limit error, got: {err}"
        );
    }
}
