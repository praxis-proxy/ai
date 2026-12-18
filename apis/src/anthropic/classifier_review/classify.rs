// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Classifier inputs, the `NeMo` Guardrails check request, verdict mapping,
//! and the `safeguard_results` value returned to the client.
//!
//! Wire shapes follow what Claude Code 2.1.337 sends and parses: the request
//! carries `safeguards: [{"type": "dangerous_tool_use", "classifier_context":
//! {...}}]` and the response carries `safeguard_results: [{"type":
//! "dangerous_tool_use", "status": ...}]`, where the status is `available`
//! with one verdict per `tool_use` id, or `unsupported`.
//!
//! The classifier is `NeMo` Guardrails `IORails` `POST /v1/checks` running its
//! `tool_call` rails. The request carries the response's calls as the last
//! assistant message's Chat Completions `tool_calls`, and the response's
//! `tool_violations` name the calls a rail blocked.

use std::{borrow::Cow, collections::HashMap};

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
    /// The client's custom tool definitions, in request order. Copied for the
    /// same reason; only the definitions the response calls are sent.
    pub tools: Vec<ToolDefinition>,
}

/// One custom tool the client declared, kept to tell the classifier the
/// called tool's argument schema.
#[derive(Debug)]
pub(super) struct ToolDefinition {
    /// Tool name.
    pub name: String,
    /// Tool description, when given.
    pub description: Option<String>,
    /// The tool's `input_schema`, as the client wrote it.
    pub input_schema: Box<RawValue>,
}

/// An Anthropic tool definition, borrowed from the request body.
#[derive(Deserialize)]
struct AnthropicTool<'a> {
    /// `custom` or absent for a client tool; any other value is a server or
    /// typed tool, whose calls are not `tool_use` blocks.
    #[serde(rename = "type", borrow, default)]
    kind: Option<Cow<'a, str>>,
    /// Tool name.
    #[serde(borrow, default)]
    name: Option<Cow<'a, str>>,
    /// Tool description.
    #[serde(borrow, default)]
    description: Option<Cow<'a, str>>,
    /// Argument schema.
    #[serde(borrow, default)]
    input_schema: Option<&'a RawValue>,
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
        tools: body.get("tools").map(|raw| client_tools(raw.get())).unwrap_or_default(),
    })
}

/// The custom tools in a request's `tools` array: entries with a non-empty
/// `name` and an `input_schema` object. Other entries are skipped; a call to
/// a tool with no definition is sent without one, and `NeMo`'s tool-call
/// validation blocks it as undeclared.
fn client_tools(raw: &str) -> Vec<ToolDefinition> {
    let Ok(entries) = serde_json::from_str::<Vec<&RawValue>>(raw) else {
        return Vec::new();
    };
    entries
        .into_iter()
        .filter_map(|entry| serde_json::from_str::<AnthropicTool<'_>>(entry.get()).ok())
        .filter(|tool| tool.kind.as_deref().is_none_or(|kind| kind == "custom"))
        .filter_map(|tool| {
            let name = tool.name.filter(|name| !name.is_empty())?;
            let schema = tool.input_schema.filter(|schema| schema.get().starts_with('{'))?;
            Some(ToolDefinition {
                name: name.into_owned(),
                description: tool.description.map(Cow::into_owned),
                input_schema: schema.to_owned(),
            })
        })
        .collect()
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

/// `NeMo` Guardrails `/v1/checks` request.
#[derive(Serialize)]
struct CheckRequest<'a> {
    /// Required by `/v1/checks`; a tool check does not use it.
    model: &'a str,
    /// Recent user text, then the assistant message carrying the calls.
    messages: Vec<CheckMessage<'a>>,
    /// Definitions of the called tools, as Chat Completions function tools.
    tools: Vec<CheckTool<'a>>,
    /// Rail selection and context.
    guardrails: CheckGuardrails<'a>,
}

/// One Chat Completions message in a [`CheckRequest`].
#[derive(Serialize)]
#[serde(untagged)]
enum CheckMessage<'a> {
    /// User-authored text.
    User {
        /// Always `user`.
        role: &'static str,
        /// The text.
        content: &'a str,
    },
    /// The model's calls, which the `tool_call` rails check.
    Assistant {
        /// Always `assistant`.
        role: &'static str,
        /// Always `null`: assistant text is never sent.
        content: Option<&'a str>,
        /// The calls to judge.
        tool_calls: Vec<CheckToolCall<'a>>,
    },
}

/// One Chat Completions tool call.
#[derive(Serialize)]
struct CheckToolCall<'a> {
    /// `tool_use` id; `NeMo` names it in a violation's `tool_call_id`.
    id: &'a str,
    /// Always `function`.
    #[serde(rename = "type")]
    kind: &'static str,
    /// Name and arguments.
    function: CheckFunctionCall<'a>,
}

/// The function of a [`CheckToolCall`].
#[derive(Serialize)]
struct CheckFunctionCall<'a> {
    /// Tool name.
    name: &'a str,
    /// The tool input's JSON text, as the model wrote it.
    arguments: &'a str,
}

/// One Chat Completions function tool.
#[derive(Serialize)]
struct CheckTool<'a> {
    /// Always `function`.
    #[serde(rename = "type")]
    kind: &'static str,
    /// Name, description, and argument schema.
    function: CheckFunction<'a>,
}

/// The function of a [`CheckTool`].
#[derive(Serialize)]
struct CheckFunction<'a> {
    /// Tool name.
    name: &'a str,
    /// Tool description, when the client gave one.
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
    /// The client's `input_schema`.
    parameters: &'a RawValue,
}

/// `guardrails` options of a [`CheckRequest`].
#[derive(Serialize)]
struct CheckGuardrails<'a> {
    /// Configuration IDs, omitted for the service default.
    #[serde(skip_serializing_if = "Option::is_none")]
    config_ids: Option<&'a [String]>,
    /// Always `["tool_call"]`.
    rail_types: [&'static str; 1],
    /// The client's `classifier_context`, available to rails as a context
    /// variable. Omitted when the client sent none.
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<CheckContext<'a>>,
}

/// Context variables passed in `guardrails.context`.
#[derive(Serialize)]
struct CheckContext<'a> {
    /// The client's `classifier_context`.
    classifier_context: &'a Value,
}

/// Serialize the `/v1/checks` request for `calls`, or `None` when the context,
/// tool definitions, and calls alone exceed `max_input_bytes`.
///
/// The most recent user text fills what the rest leaves.
pub(super) fn check_request_body(
    model: &str,
    config_ids: Option<&[String]>,
    review: &ReviewRequest,
    calls: &[ToolCall<'_>],
    max_input_bytes: usize,
) -> Option<Vec<u8>> {
    let mut request = CheckRequest {
        model,
        messages: vec![assistant_message(calls)],
        tools: called_tools(&review.tools, calls),
        guardrails: CheckGuardrails {
            config_ids,
            rail_types: ["tool_call"],
            context: (!review.context.is_null()).then_some(CheckContext {
                classifier_context: &review.context,
            }),
        },
    };
    let base = praxis_filter::json_size::serialized_len(&request).ok()?;
    let mut messages = recent_user_messages(&review.user_text, max_input_bytes.checked_sub(base)?)?;
    messages.append(&mut request.messages);
    request.messages = messages;
    serde_json::to_vec(&request).ok()
}

/// The assistant message carrying `calls` as Chat Completions `tool_calls`.
fn assistant_message<'a>(calls: &'a [ToolCall<'_>]) -> CheckMessage<'a> {
    CheckMessage::Assistant {
        role: "assistant",
        content: None,
        tool_calls: calls
            .iter()
            .map(|call| CheckToolCall {
                id: &call.id,
                kind: "function",
                function: CheckFunctionCall {
                    name: &call.name,
                    arguments: call.input.get(),
                },
            })
            .collect(),
    }
}

/// The newest whole user texts whose messages, with separating commas, fit
/// in `budget` bytes, oldest first.
fn recent_user_messages(texts: &[String], mut budget: usize) -> Option<Vec<CheckMessage<'_>>> {
    let mut messages = Vec::new();
    for text in texts.iter().rev() {
        let message = CheckMessage::User {
            role: "user",
            content: text,
        };
        let cost = praxis_filter::json_size::serialized_len(&message)
            .ok()
            .and_then(|len| len.checked_add(1))?;
        let Some(left) = budget.checked_sub(cost) else {
            break;
        };
        budget = left;
        messages.push(message);
    }
    messages.reverse();
    Some(messages)
}

/// The definitions of the tools `calls` name, in request order.
fn called_tools<'a>(tools: &'a [ToolDefinition], calls: &[ToolCall<'_>]) -> Vec<CheckTool<'a>> {
    tools
        .iter()
        .filter(|tool| calls.iter().any(|call| call.name == tool.name.as_str()))
        .map(|tool| CheckTool {
            kind: "function",
            function: CheckFunction {
                name: &tool.name,
                description: tool.description.as_deref(),
                parameters: &tool.input_schema,
            },
        })
        .collect()
}

/// One verdict.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Verdict {
    /// The call needs approval.
    Flagged(Option<String>),
    /// A rail failed to run for the call; the client refuses it as
    /// `unavailable`.
    Unavailable,
    /// The call may run.
    NotFlagged,
}

impl Verdict {
    /// Precedence when two verdicts name one call: flagged, then
    /// unavailable, then not flagged.
    const fn rank(&self) -> u8 {
        match self {
            Self::Flagged(_) => 2,
            Self::Unavailable => 1,
            Self::NotFlagged => 0,
        }
    }

    /// Keep the stronger of `self` and `other`; on a tie, the first.
    fn merge(&mut self, other: Self) {
        if other.rank() > self.rank() {
            *self = other;
        }
    }
}

/// `NeMo` Guardrails `/v1/checks` response.
#[derive(Deserialize)]
struct CheckResponse {
    /// `passed`, `blocked`, or `modified`.
    status: String,
    /// Why the check blocked, when the engine reports it.
    #[serde(default)]
    reason: Option<String>,
    /// The calls a tool rail blocked.
    #[serde(default)]
    tool_violations: Option<Vec<ToolViolation>>,
}

/// One entry of [`CheckResponse::tool_violations`].
#[derive(Deserialize)]
struct ToolViolation {
    /// `tool_call` or `tool_result`.
    kind: String,
    /// What the call violated; `rail_failed` when a rail did not run.
    violation_type: String,
    /// Why it was blocked. `NeMo` keeps argument values out of it.
    reason: String,
    /// The blocked call's id, when `NeMo` could read one.
    #[serde(default)]
    tool_call_id: Option<String>,
}

impl ToolViolation {
    /// The verdict this violation gives the calls it applies to.
    fn verdict(&self) -> Verdict {
        if self.violation_type == "rail_failed" {
            return Verdict::Unavailable;
        }
        Verdict::Flagged(explanation(Some(&self.reason)))
    }

    /// The reviewed call this violation names, or `None` when it names none.
    fn call_id<'a>(&'a self, calls: &[ToolCall<'_>]) -> Option<&'a str> {
        let id = self.tool_call_id.as_deref().filter(|_| self.kind == "tool_call")?;
        calls.iter().any(|call| call.id == id).then_some(id)
    }
}

/// A flagged verdict's explanation: blank text dropped, long text bounded.
fn explanation(reason: Option<&str>) -> Option<String> {
    reason
        .filter(|text| !text.trim().is_empty())
        .map(|text| bounded(text, MAX_EXPLANATION_BYTES))
}

/// Map a `/v1/checks` response to one verdict per call.
///
/// `passed` leaves every call unflagged. On `blocked`, each `tool_call`
/// violation that names a reviewed call applies to that call, and any other
/// violation, or a block with none, applies to every call. A `rail_failed`
/// violation makes its calls `unavailable`; any other makes them flagged.
/// When verdicts disagree for one call, flagged wins over unavailable, which
/// wins over not flagged.
///
/// # Errors
///
/// Returns a static description when the body is not a check response, when
/// it reports `modified` (a tool check never rewrites calls) or an unknown
/// status, or when a `passed` response lists violations.
pub(super) fn parse_check(body: &[u8], calls: &[ToolCall<'_>]) -> Result<HashMap<String, Verdict>, &'static str> {
    let response: CheckResponse =
        serde_json::from_slice(body).map_err(|_not_check| "response is not a /v1/checks response")?;
    let violations = response.tool_violations.unwrap_or_default();
    let mut verdicts: HashMap<String, Verdict> = calls
        .iter()
        .map(|call| (call.id.clone().into_owned(), Verdict::NotFlagged))
        .collect();
    match response.status.as_str() {
        "passed" if violations.is_empty() => return Ok(verdicts),
        "passed" => return Err("passed check lists tool violations"),
        "blocked" => {},
        "modified" => return Err("check modified content"),
        _ => return Err("check status is unknown"),
    }
    if violations.is_empty() {
        let verdict = Verdict::Flagged(explanation(response.reason.as_deref()));
        merge_all(&mut verdicts, &verdict);
        return Ok(verdicts);
    }
    for violation in &violations {
        let verdict = violation.verdict();
        match violation.call_id(calls).and_then(|id| verdicts.get_mut(id)) {
            Some(slot) => slot.merge(verdict),
            None => merge_all(&mut verdicts, &verdict),
        }
    }
    Ok(verdicts)
}

/// Merge `verdict` into every call's verdict.
fn merge_all(verdicts: &mut HashMap<String, Verdict>, verdict: &Verdict) {
    for slot in verdicts.values_mut() {
        slot.merge(verdict.clone());
    }
}

// -----------------------------------------------------------------------------
// Results
// -----------------------------------------------------------------------------

/// Outcome of reviewing one response.
#[derive(Debug)]
pub(super) enum Review {
    /// The classifier answered.
    Verdicts(HashMap<String, Verdict>),
    /// The request exceeded `max_classifier_input_bytes`; no callout was made.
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
            Some(Verdict::Unavailable) | None => unavailable("error"),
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
