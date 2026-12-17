// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Classifier inputs, prompt, verdict parsing, and the `safeguard_results`
//! value returned to the client.
//!
//! Wire shapes follow what Claude Code 2.1.337 sends and parses: the request
//! carries `safeguards: [{"type": "dangerous_tool_use", "classifier_context":
//! {...}}]` and the response carries `safeguard_results: [{"type":
//! "dangerous_tool_use", "status": ...}]`, where the status is `available`
//! with one verdict per `tool_use` id, or `unsupported`.

use std::{
    borrow::Cow,
    collections::{HashMap, hash_map::Entry},
};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json, value::RawValue};

use super::{config::ReviewFailure, message::RawObject};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Safeguard entry type for the auto-mode tool-use review.
pub(super) const DANGEROUS_TOOL_USE: &str = "dangerous_tool_use";

/// Response field carrying the review verdicts.
pub(super) const SAFEGUARD_RESULTS: &str = "safeguard_results";

/// Byte bound on a flagged verdict's explanation returned to the client.
///
/// Claude Code 2.1.332 shows at most 2000 characters of a server explanation,
/// and Anthropic's reasons are usually a policy name; 1024 bytes stays within
/// what the client displays.
const MAX_EXPLANATION_BYTES: usize = 1024;

// -----------------------------------------------------------------------------
// Review Request
// -----------------------------------------------------------------------------

/// What the client asked to be reviewed, captured from the request body.
#[derive(Debug)]
pub(super) struct ReviewRequest {
    /// The client's `classifier_context`, moved out of the request.
    pub context: Value,
    /// Recent user-authored text blocks, oldest first, at most the classifier
    /// input bound in total. Tool results are left out so tool output cannot
    /// speak for the user. Copied because the request body is forwarded
    /// before the response is reviewed.
    pub user_text: Vec<String>,
}

/// Read a served `safeguards` request from `body`.
///
/// Serves only a list whose single entry is `dangerous_tool_use`. Returns
/// `None` for any other value, including a list that also holds other
/// entries: the filter cannot serve those, and removing the field would drop
/// them without the refusal that names them. The caller removes the field
/// from the forwarded body.
///
/// `max_input_bytes` bounds the user text kept: text that cannot fit in the
/// classifier input on its own is never sent.
pub(super) fn take_review_request(body: &RawObject<'_>, max_input_bytes: usize) -> Option<ReviewRequest> {
    let raw = body.get(super::super::safeguards::SAFEGUARDS_FIELD)?;
    let Value::Array(entries) = serde_json::from_str(raw.get()).ok()? else {
        return None;
    };
    let [entry] = <[Value; 1]>::try_from(entries).ok()?;
    if entry.get("type").and_then(Value::as_str) != Some(DANGEROUS_TOOL_USE) {
        return None;
    }
    let context = match entry {
        Value::Object(mut entry) => entry.remove("classifier_context").unwrap_or(Value::Null),
        _ => Value::Null,
    };
    let messages: Option<Value> = body
        .get("messages")
        .and_then(|raw| serde_json::from_str(raw.get()).ok());
    Some(ReviewRequest {
        context,
        user_text: recent_user_text(messages.as_ref(), max_input_bytes),
    })
}

/// Collect the most recent user-authored text blocks, oldest first, while
/// their serialized size stays within `budget`.
///
/// Stops at the first block that does not fit, so the classifier sees an
/// unbroken run of the latest user text rather than older fragments.
fn recent_user_text(messages: Option<&Value>, budget: usize) -> Vec<String> {
    let Some(messages) = messages.and_then(Value::as_array) else {
        return Vec::new();
    };
    let newest_first = messages
        .iter()
        .rev()
        .filter(|message| message.get("role").and_then(Value::as_str) == Some("user"))
        .flat_map(|message| user_texts(message.get("content")));
    let mut segments = Vec::new();
    let mut used = 0_usize;
    for text in newest_first {
        let cost = segment_cost(text, segments.is_empty());
        match used.checked_add(cost) {
            Some(total) if total <= budget => used = total,
            _ => break,
        }
        segments.push(text.to_owned());
    }
    segments.reverse();
    segments
}

/// A user message's text, newest block first.
fn user_texts(content: Option<&Value>) -> Box<dyn Iterator<Item = &str> + '_> {
    match content {
        Some(Value::String(text)) => Box::new(std::iter::once(text.as_str())),
        Some(Value::Array(blocks)) => Box::new(
            blocks
                .iter()
                .rev()
                .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|block| block.get("text").and_then(Value::as_str)),
        ),
        _ => Box::new(std::iter::empty()),
    }
}

/// Serialized bytes `text` adds to the `user_messages` array, including the
/// separating comma unless it is the array's first element.
fn segment_cost(text: &str, first: bool) -> usize {
    praxis_filter::json_size::serialized_len(text)
        .unwrap_or(usize::MAX)
        .saturating_add(usize::from(!first))
}

/// Copy at most `max` bytes of `text`, cut at a character boundary.
fn bounded(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_owned();
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.get(..end).unwrap_or_default().to_owned()
}

// -----------------------------------------------------------------------------
// Tool Calls
// -----------------------------------------------------------------------------

/// One `tool_use` block of the model's response.
///
/// Borrowed from a buffered response; owned when assembled from stream deltas.
#[derive(Debug)]
pub(super) struct ToolCall<'a> {
    /// `tool_use` id the verdict is keyed by.
    pub id: Cow<'a, str>,
    /// Tool name.
    pub name: Cow<'a, str>,
    /// Tool input as the model wrote it; a JSON string when streamed input
    /// was not valid JSON.
    pub input: Cow<'a, RawValue>,
}

// -----------------------------------------------------------------------------
// Classifier Exchange
// -----------------------------------------------------------------------------

/// Classifier input, sent as the user message's content.
#[derive(Serialize)]
struct ClassifierInput<'a> {
    /// The client's `classifier_context`.
    classifier_context: &'a Value,
    /// Recent user-authored text, oldest first.
    user_messages: &'a [String],
    /// The calls to judge.
    tool_calls: &'a [ToolCallInput<'a>],
}

/// One call in [`ClassifierInput`].
#[derive(Serialize)]
struct ToolCallInput<'a> {
    /// `tool_use` id the verdict must name.
    tool_use_id: &'a str,
    /// Tool name.
    name: &'a str,
    /// Tool input, as the model wrote it.
    input: &'a RawValue,
}

/// Chat Completions request sent to the classifier.
#[derive(Serialize)]
struct ClassifierRequest<'a> {
    /// Classifier model name.
    model: &'a str,
    /// System policy prompt, then the serialized [`ClassifierInput`].
    messages: [ChatMessage<'a>; 2],
    /// Deterministic sampling.
    temperature: u8,
    /// Asks for a JSON object answer.
    response_format: ResponseFormat,
}

/// One Chat Completions message.
#[derive(Serialize)]
struct ChatMessage<'a> {
    /// Message role.
    role: &'static str,
    /// Message text.
    content: &'a str,
}

/// Chat Completions `response_format`.
#[derive(Serialize)]
struct ResponseFormat {
    /// Format type.
    #[serde(rename = "type")]
    kind: &'static str,
}

/// Serialize the Chat Completions request for the classifier, or `None` when
/// the context and calls alone exceed `max_input_bytes`.
///
/// The most recent user text fills what the context and calls leave.
pub(super) fn classifier_request_body(
    model: &str,
    system_prompt: &str,
    review: &ReviewRequest,
    calls: &[ToolCall<'_>],
    max_input_bytes: usize,
) -> Option<Vec<u8>> {
    let input = classifier_input(review, calls, max_input_bytes)?;
    serde_json::to_vec(&ClassifierRequest {
        model,
        messages: [
            ChatMessage {
                role: "system",
                content: system_prompt,
            },
            ChatMessage {
                role: "user",
                content: &input,
            },
        ],
        temperature: 0,
        response_format: ResponseFormat { kind: "json_object" },
    })
    .ok()
}

/// Serialize the [`ClassifierInput`] the classifier judges, with as much
/// recent user text as fits in `max_input_bytes`.
fn classifier_input(review: &ReviewRequest, calls: &[ToolCall<'_>], max_input_bytes: usize) -> Option<String> {
    let tool_calls: Vec<ToolCallInput<'_>> = calls
        .iter()
        .map(|call| ToolCallInput {
            tool_use_id: &call.id,
            name: &call.name,
            input: &call.input,
        })
        .collect();
    let mut input = ClassifierInput {
        classifier_context: &review.context,
        user_messages: &[],
        tool_calls: &tool_calls,
    };
    let base = praxis_filter::json_size::serialized_len(&input).ok()?;
    let mut remaining = max_input_bytes.checked_sub(base)?;
    let mut kept = 0;
    for text in review.user_text.iter().rev() {
        let Some(left) = remaining.checked_sub(segment_cost(text, kept == 0)) else {
            break;
        };
        remaining = left;
        kept += 1;
    }
    input.user_messages = review.user_text.get(review.user_text.len().saturating_sub(kept)..)?;
    serde_json::to_string(&input).ok()
}

/// One classifier verdict.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Verdict {
    /// The call needs approval.
    Flagged(Option<String>),
    /// The call may run.
    NotFlagged,
}

/// Verdict object the classifier answers with.
#[derive(Deserialize)]
struct VerdictsDoc {
    /// One entry per reviewed call.
    verdicts: Vec<VerdictEntry>,
}

/// One entry of [`VerdictsDoc`].
#[derive(Deserialize)]
struct VerdictEntry {
    /// Reviewed `tool_use` id.
    tool_use_id: String,
    /// Whether the call needs approval.
    flagged: bool,
    /// Short reason, shown to the developer when flagged.
    #[serde(default)]
    explanation: Option<String>,
}

impl VerdictEntry {
    /// The verdict, with a blank explanation dropped and a long one bounded.
    fn verdict(&self) -> Verdict {
        if !self.flagged {
            return Verdict::NotFlagged;
        }
        Verdict::Flagged(
            self.explanation
                .as_deref()
                .filter(|text| !text.trim().is_empty())
                .map(|text| bounded(text, MAX_EXPLANATION_BYTES)),
        )
    }
}

/// Parse a Chat Completions response into verdicts keyed by `tool_use` id.
///
/// When the classifier judges one call more than once, a flagged verdict wins.
///
/// # Errors
///
/// Returns a static description when the response is not a Chat Completions
/// object whose first message content is the verdict JSON.
pub(super) fn parse_verdicts(body: &[u8]) -> Result<HashMap<String, Verdict>, &'static str> {
    let response: Value = serde_json::from_slice(body).map_err(|_not_json| "response is not JSON")?;
    let content = response
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.pointer("/message/content"))
        .and_then(Value::as_str)
        .ok_or("response has no choices[0].message.content")?;
    let doc: VerdictsDoc =
        serde_json::from_str(content.trim()).map_err(|_not_verdicts| "content is not the verdict object")?;
    let mut verdicts = HashMap::with_capacity(doc.verdicts.len());
    for entry in doc.verdicts {
        let verdict = entry.verdict();
        match verdicts.entry(entry.tool_use_id) {
            Entry::Vacant(slot) => {
                slot.insert(verdict);
            },
            Entry::Occupied(mut slot) => {
                if matches!(slot.get(), Verdict::NotFlagged) {
                    slot.insert(verdict);
                }
            },
        }
    }
    Ok(verdicts)
}

// -----------------------------------------------------------------------------
// Results
// -----------------------------------------------------------------------------

/// Outcome of reviewing one response.
#[derive(Debug)]
pub(super) enum Review {
    /// The classifier answered.
    Verdicts(HashMap<String, Verdict>),
    /// The prompt exceeded `max_classifier_input_bytes`; no callout was made.
    InputTooLong,
    /// The classifier gave no usable answer.
    Failed,
}

/// Build the `safeguard_results` value for a response's tool calls.
///
/// A response without tool calls reports an empty `available` status without
/// a callout. A call the classifier left out is `unavailable`, so the client
/// refuses it rather than running it unreviewed.
pub(super) fn safeguard_results(calls: &[ToolCall<'_>], review: &Review, on_failure: ReviewFailure) -> Value {
    let status = match (review, on_failure) {
        (Review::Failed, ReviewFailure::Unsupported) => json!({"type": "unsupported"}),
        (Review::Failed, ReviewFailure::Unavailable) => available(calls, |_| unavailable("error")),
        (Review::InputTooLong, _) => available(calls, |_| unavailable("input_too_long")),
        (Review::Verdicts(verdicts), _) => available(calls, |id| match verdicts.get(id) {
            Some(Verdict::NotFlagged) => json!({"type": "evaluated", "outcome": "not_flagged"}),
            Some(Verdict::Flagged(explanation)) => {
                let mut verdict = json!({"type": "evaluated", "outcome": "flagged"});
                if let (Some(text), Some(object)) = (explanation, verdict.as_object_mut()) {
                    object.insert("explanation".to_owned(), Value::String(text.clone()));
                }
                verdict
            },
            None => unavailable("error"),
        }),
    };
    json!([{"type": DANGEROUS_TOOL_USE, "status": status}])
}

/// An `available` status with one verdict per call.
fn available(calls: &[ToolCall<'_>], verdict: impl Fn(&str) -> Value) -> Value {
    let tool_uses: Map<String, Value> = calls
        .iter()
        .map(|call| (call.id.clone().into_owned(), verdict(&call.id)))
        .collect();
    json!({"type": "available", "tool_uses": tool_uses})
}

/// A per-call `unavailable` verdict.
fn unavailable(reason: &str) -> Value {
    json!({"type": "unavailable", "reason": reason})
}
