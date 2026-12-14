// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Native response screening targets and their mutation policies.

use serde::Serialize;
use serde_json::{Value, json};

use super::{
    GuardrailMessageExtractError, GuardrailTextLocations, canonical_text_message, extract_responses_text,
    redaction::{TextTarget, content_path},
    required_string,
};

/// Source of a readable, assistant-authored reasoning block.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningKind {
    /// A summary part of a Responses reasoning item.
    ReasoningSummary,
    /// A content part of a Responses reasoning item.
    ReasoningText,
    /// The readable text of a signed Anthropic thinking block.
    AnthropicThinking,
}

impl ReasoningKind {
    /// Native protocol used in the `NeMo` check context.
    pub fn protocol(self) -> &'static str {
        match self {
            Self::ReasoningSummary | Self::ReasoningText => "openai_responses",
            Self::AnthropicThinking => "anthropic_messages",
        }
    }
}

/// Canonical response checks. Record each message and its policy at the same index.
struct OutputChecks<'a> {
    /// Assistant outputs submitted independently to `NeMo`.
    messages: Vec<Value>,
    /// Native origins retained for the aggregate verdict.
    locations: &'a mut GuardrailTextLocations,
}

impl<'a> OutputChecks<'a> {
    /// Begin extracting one complete response.
    fn new(locations: &'a mut GuardrailTextLocations) -> Self {
        Self {
            messages: Vec::new(),
            locations,
        }
    }

    /// Append the canonical message and its corresponding native policy together.
    fn push(&mut self, message: Value, target: TextTarget) {
        self.messages.push(message);
        self.locations.targets.push(target);
    }

    /// Move a required reasoning string from the parsed document into its screen-only check.
    fn take_reasoning(&mut self, block: &mut Value, kind: ReasoningKind) -> Result<(), GuardrailMessageExtractError> {
        let (field, label) = match kind {
            ReasoningKind::ReasoningSummary | ReasoningKind::ReasoningText => ("text", RESPONSES_REASONING),
            ReasoningKind::AnthropicThinking => ("thinking", "Anthropic thinking"),
        };
        let Some(Value::String(text)) = block.get_mut(field).map(Value::take) else {
            return Err(GuardrailMessageExtractError::InvalidShape(label));
        };
        if !text.is_empty() {
            self.push(
                canonical_text_message("assistant".to_owned(), text),
                TextTarget::Reasoning(kind),
            );
        }
        Ok(())
    }

    /// Text blocks in an answer retain their existing aggregate semantics.
    fn answer(&mut self, text: String, path: Option<String>) {
        if !text.is_empty() {
            self.push(
                canonical_text_message("assistant".to_owned(), text),
                TextTarget::Answer(path),
            );
        }
    }

    /// A response needs at least one checkable target.
    fn finish(self, label: &'static str) -> Result<Vec<Value>, GuardrailMessageExtractError> {
        if self.messages.is_empty() {
            return Err(GuardrailMessageExtractError::InvalidShape(label));
        }
        Ok(self.messages)
    }
}

/// Extract native answers, reasoning, and legacy function-call messages.
pub(super) fn extract_responses_response(
    json: &mut Value,
    locations: &mut GuardrailTextLocations,
) -> Result<Vec<Value>, GuardrailMessageExtractError> {
    use GuardrailMessageExtractError::{InvalidShape, UnsupportedContent};

    let Some(Value::Array(output)) = json.get_mut("output") else {
        return Err(InvalidShape("OpenAI Responses response output"));
    };
    let last_reasoning = output
        .iter()
        .rposition(|item| item.get("type").and_then(Value::as_str) == Some("reasoning"));
    locations.contains_reasoning = last_reasoning.is_some();
    let mut checks = OutputChecks::new(locations);
    let mut has_function = false;
    let mut has_reasoning_parts = false;
    for (index, item) in output.iter_mut().enumerate() {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => collect_responses_answer(item, index, last_reasoning, &mut checks)?,
            Some("reasoning") => has_reasoning_parts |= collect_responses_reasoning(item, &mut checks)?,
            Some("function_call") => {
                has_function = true;
                checks.push(function_call_message(item)?, TextTarget::Answer(None));
            },
            _ => return Err(UnsupportedContent("OpenAI Responses output")),
        }
    }
    if has_function && has_reasoning_parts {
        return Err(UnsupportedContent("reasoning with a function call"));
    }
    checks.finish("OpenAI Responses response text output")
}

/// Only an answer following the last retained reasoning item can be rewritten.
fn collect_responses_answer(
    item: &Value,
    index: usize,
    last_reasoning: Option<usize>,
    checks: &mut OutputChecks<'_>,
) -> Result<(), GuardrailMessageExtractError> {
    if required_string(item, "role", "OpenAI Responses output message role")? != "assistant" {
        return Err(GuardrailMessageExtractError::InvalidShape(
            "OpenAI Responses output message role",
        ));
    }
    let content = item.get("content");
    let text = extract_responses_text(content)?;
    let path = if last_reasoning.is_some_and(|last| index < last) {
        None
    } else {
        content_path(content, &format!("/output/{index}/content"), false)
    };
    checks.answer(text, path);
    Ok(())
}

/// Preserve the existing canonical representation for a Responses function call.
fn function_call_message(item: &Value) -> Result<Value, GuardrailMessageExtractError> {
    let label = "OpenAI Responses function call";
    let call_id = required_string(item, "call_id", label)?;
    let name = required_string(item, "name", label)?;
    let arguments = required_string(item, "arguments", label)?;
    Ok(json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
    }))
}

/// Accept only reviewed reasoning shapes so a new visible field cannot bypass screening.
fn validate_fields(value: &Value, fields: &[&str], label: &'static str) -> Result<(), GuardrailMessageExtractError> {
    let object = value
        .as_object()
        .ok_or(GuardrailMessageExtractError::InvalidShape(label))?;
    if object.keys().any(|key| !fields.contains(&key.as_str())) {
        return Err(GuardrailMessageExtractError::UnsupportedContent(label));
    }
    Ok(())
}

/// Error label for native Responses reasoning fields.
const RESPONSES_REASONING: &str = "OpenAI Responses reasoning";

/// Preserve optional opaque state and provider metadata without interpreting it.
fn validate_responses_reasoning_state(item: &Value) -> Result<(), GuardrailMessageExtractError> {
    validate_fields(
        item,
        &["id", "type", "status", "summary", "content", "encrypted_content"],
        RESPONSES_REASONING,
    )?;
    for field in ["id", "status", "encrypted_content"] {
        if item
            .get(field)
            .is_some_and(|value| !value.is_null() && !value.is_string())
        {
            return Err(GuardrailMessageExtractError::InvalidShape(RESPONSES_REASONING));
        }
    }
    Ok(())
}

/// Return whether the item carried reasoning parts, including an empty text part.
fn collect_responses_reasoning(
    item: &mut Value,
    checks: &mut OutputChecks<'_>,
) -> Result<bool, GuardrailMessageExtractError> {
    validate_responses_reasoning_state(item)?;
    let mut has_parts = false;
    for (field, expected, kind) in [
        ("summary", "summary_text", ReasoningKind::ReasoningSummary),
        ("content", "reasoning_text", ReasoningKind::ReasoningText),
    ] {
        let Some(value) = item.get_mut(field).filter(|value| !value.is_null()) else {
            continue;
        };
        let parts = value
            .as_array_mut()
            .ok_or(GuardrailMessageExtractError::InvalidShape(RESPONSES_REASONING))?;
        has_parts |= !parts.is_empty();
        for part in parts {
            validate_fields(part, &["type", "text"], RESPONSES_REASONING)?;
            if required_string(part, "type", RESPONSES_REASONING)? != expected {
                return Err(GuardrailMessageExtractError::UnsupportedContent(RESPONSES_REASONING));
            }
            checks.take_reasoning(part, kind)?;
        }
    }
    Ok(has_parts)
}

/// Collect each thinking block separately and retain the existing aggregate text-answer check.
pub(super) fn extract_anthropic_response(
    json: &mut Value,
    locations: &mut GuardrailTextLocations,
) -> Result<Vec<Value>, GuardrailMessageExtractError> {
    let label = "Anthropic response content";
    if required_string(json, "role", "Anthropic response role")? != "assistant" {
        return Err(GuardrailMessageExtractError::InvalidShape("Anthropic response role"));
    }
    let content = json
        .get_mut("content")
        .ok_or(GuardrailMessageExtractError::InvalidShape(label))?;
    let mut checks = OutputChecks::new(locations);
    if let Some(text) = content.as_str() {
        checks.answer(text.to_owned(), None);
    } else {
        let blocks = content
            .as_array_mut()
            .ok_or(GuardrailMessageExtractError::InvalidShape(label))?;
        collect_anthropic_blocks(blocks, &mut checks)?;
    }
    checks.finish(label)
}

/// A single answer after all retained thinking has one safe rewrite location.
fn collect_anthropic_blocks(
    blocks: &mut [Value],
    checks: &mut OutputChecks<'_>,
) -> Result<(), GuardrailMessageExtractError> {
    let mut answer = String::new();
    let mut answer_index = None;
    let mut saw_answer = false;
    for (index, block) in blocks.iter_mut().enumerate() {
        match required_string(block, "type", "Anthropic content block")? {
            "text" => {
                answer.push_str(required_string(block, "text", "Anthropic text block")?);
                answer_index = (!saw_answer).then_some(index);
                saw_answer = true;
            },
            "thinking" => {
                validate_thinking_state(block, &["type", "signature", "thinking"], "signature")?;
                checks.locations.contains_reasoning = true;
                checks.take_reasoning(block, ReasoningKind::AnthropicThinking)?;
                answer_index = None;
            },
            "redacted_thinking" => {
                validate_thinking_state(block, &["type", "data"], "data")?;
                checks.locations.contains_reasoning = true;
                answer_index = None;
            },
            _ => return Err(GuardrailMessageExtractError::UnsupportedContent("Anthropic message")),
        }
    }
    checks.answer(answer, answer_index.map(|i| format!("/content/{i}/text")));
    Ok(())
}

/// Signed and encrypted thinking both require a non-empty opaque string.
fn validate_thinking_state(
    block: &Value,
    fields: &[&str],
    opaque_field: &'static str,
) -> Result<(), GuardrailMessageExtractError> {
    let label = "Anthropic thinking";
    validate_fields(block, fields, label)?;
    if required_string(block, opaque_field, label)?.is_empty() {
        return Err(GuardrailMessageExtractError::InvalidShape(label));
    }
    Ok(())
}
