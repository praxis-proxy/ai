// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Reasoning translation between Responses and Chat Completions.

use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::chat_completions::{TranslationError, json_type_name};
use crate::lossy_translation::require_opt_in;

/// Maximum size limit for raw reasoning.
const DEFAULT_MAX_REASONING_BYTES: usize = 65_536;

/// The reasoning item content part type carrying raw chain-of-thought.
const REASONING_TEXT_PART_TYPE: &str = "reasoning_text";

/// Provider fields supported by both finite and streaming reasoning extraction.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RawReasoningField {
    /// Preferred vLLM field.
    Reasoning,
    /// Deprecated vLLM alias.
    ReasoningContent,
}

impl RawReasoningField {
    /// JSON key used by finite Chat Completions messages.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Reasoning => "reasoning",
            Self::ReasoningContent => "reasoning_content",
        }
    }
}

/// Backend specific named reasoning dialect.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ReasoningDialect {
    /// Portable Chat Completions fields only, reasoning.summary unsupported.
    #[default]
    None,
    /// Supports `reasoning` on messages and deltas, falling back to the deprecated `reasoning_content`.
    Vllm,
}

/// Reasoning controls the Responses-to-Chat adapter may explicitly discard.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ReasoningLossyFeature {
    /// Drops an explicitly requested non-default `reasoning.mode` value.
    ReasoningMode,
    /// Drops a replay policy the configured dialect cannot honor.
    ReasoningContext,
}

impl ReasoningDialect {
    /// Raw reasoning fields in preference order, shared by finite and streaming extraction.
    pub(crate) const fn raw_fields(self) -> &'static [RawReasoningField] {
        match self {
            Self::None => &[],
            Self::Vllm => &[RawReasoningField::Reasoning, RawReasoningField::ReasoningContent],
        }
    }

    /// Whether the dialect exposes safe summaries.
    const fn supports_safe_summary(self) -> bool {
        // Generating a summary through an additional inference call is out of scope.
        match self {
            Self::None | Self::Vllm => false,
        }
    }

    /// Whether a backend reasoning contract is active.
    pub(crate) const fn is_enabled(self) -> bool {
        match self {
            Self::None => false,
            Self::Vllm => true,
        }
    }
}

/// Resolved backend-specific reasoning configuration.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct ReasoningOptions {
    /// Selected backend reasoning contract.
    pub(crate) dialect: ReasoningDialect,
    /// Maximum raw reasoning size preserved per response.
    pub(crate) max_reasoning_bytes: usize,
}

impl Default for ReasoningOptions {
    fn default() -> Self {
        Self {
            dialect: ReasoningDialect::None,
            max_reasoning_bytes: DEFAULT_MAX_REASONING_BYTES,
        }
    }
}

/// Reasoning behavior and explicit exceptions used while translating a request.
#[derive(Clone, Copy)]
pub(crate) struct ReasoningTranslationOptions<'a> {
    /// Backend dialect and raw reasoning limits.
    pub(crate) reasoning: &'a ReasoningOptions,
    /// Named reasoning losses the operator explicitly permits.
    pub(crate) allow_lossy_features: &'a [ReasoningLossyFeature],
}

impl<'a> ReasoningTranslationOptions<'a> {
    /// Build request translation options with the configured loss exceptions.
    pub(crate) const fn new(
        reasoning: &'a ReasoningOptions,
        allow_lossy_features: &'a [ReasoningLossyFeature],
    ) -> Self {
        Self {
            reasoning,
            allow_lossy_features,
        }
    }

    /// Build request translation options that reject every lossy control.
    pub(crate) const fn strict(reasoning: &'a ReasoningOptions) -> Self {
        Self::new(reasoning, &[])
    }
}

/// Prior-turn reasoning buffered for replay onto the assistant turn it precedes,
/// paired with the dialect options that govern extraction and size limits.
pub(crate) struct ReplayBuffer<'a> {
    /// Raw chain-of-thought awaiting an assistant turn, if any.
    pending: Option<String>,
    /// Dialect options governing extraction and the byte ceiling.
    options: &'a ReasoningOptions,
}

impl<'a> ReplayBuffer<'a> {
    /// Create an empty buffer bound to the active reasoning options.
    pub(crate) fn new(options: &'a ReasoningOptions) -> Self {
        Self { pending: None, options }
    }

    /// Move buffered reasoning into the dialect's assistant field, preserving content.
    pub(crate) fn attach(&mut self, message: &mut Value) -> Result<(), TranslationError> {
        if self.pending.is_none() {
            return Ok(());
        }

        match self.options.dialect {
            ReasoningDialect::Vllm => {
                if let Some(text) = self.pending.take() {
                    message["reasoning"] = Value::String(text);
                }
                Ok(())
            },
            ReasoningDialect::None => Err(TranslationError::UnsupportedReasoningInput(
                "a reasoning dialect must be configured",
            )),
        }
    }

    /// Buffer a rehydrated reasoning item's raw text for replay onto the assistant
    /// turn it precedes, concatenating consecutive reasoning items.
    pub(crate) fn buffer(&mut self, obj: &Map<String, Value>) -> Result<(), TranslationError> {
        let text = reasoning_input_text(obj, self.options)?;
        match &mut self.pending {
            Some(existing) => {
                // Each item is bounded individually, but consecutive items
                // concatenate (with a newline separator), so the running total
                // must still respect the ceiling.
                let total = existing.len().saturating_add(1).saturating_add(text.len());
                enforce_reasoning_limit(total, self.options.max_reasoning_bytes)?;
                existing.push('\n');
                existing.push_str(&text);
            },
            None => self.pending = Some(text),
        }
        Ok(())
    }

    /// Preserve reasoning-only output as an assistant turn at input boundaries.
    pub(crate) fn flush_standalone(&mut self, messages: &mut Vec<Value>) -> Result<(), TranslationError> {
        if self.pending.is_some() {
            let mut message = json!({"role": "assistant", "content": null});
            self.attach(&mut message)?;
            messages.push(message);
        }
        Ok(())
    }
}

/// Resolve the requested reasoning summary from a `reasoning` block,
/// treating the deprecated `generate_summary` as an alias of `summary`.
/// Conflicting non-null string values are rejected.
pub(crate) fn requested_summary(reasoning: &Map<String, Value>) -> Result<Option<&str>, TranslationError> {
    let summary = summary_control(reasoning, "summary")?;
    let generate = summary_control(reasoning, "generate_summary")?;
    match (summary, generate) {
        (Some(summary), Some(generate)) if summary != generate => Err(TranslationError::ConflictingReasoningSummary),
        (Some(summary), _) | (_, Some(summary)) => Ok(Some(summary)),
        (None, None) => Ok(None),
    }
}

/// Read a summary control field, failing closed on non-string, non-null values.
fn summary_control<'a>(
    reasoning: &'a Map<String, Value>,
    field: &'static str,
) -> Result<Option<&'a str>, TranslationError> {
    match reasoning.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(summary)) => Ok(Some(summary)),
        Some(other) => Err(TranslationError::MalformedReasoningSummary {
            field,
            actual: json_type_name(other).to_owned(),
        }),
    }
}

/// Validate that a requested reasoning summary is compatible with the dialect.
/// `auto` is a best-effort request the translation satisfies by producing no
/// summary items, so it is accepted on every dialect. An explicit summary
/// value (`concise`, `detailed`, ...) against a dialect without a safe-summary
/// contract is rejected so the capability gap stays loud.
pub(crate) fn validate_requested_reasoning(
    request: &Map<String, Value>,
    options: ReasoningTranslationOptions<'_>,
) -> Result<(), TranslationError> {
    let reasoning = match request.get("reasoning") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Object(reasoning)) => reasoning,
        Some(other) => {
            return Err(TranslationError::MalformedReasoningBlock(
                json_type_name(other).to_owned(),
            ));
        },
    };

    if let Some(summary) = requested_summary(reasoning)?
        && summary != "auto"
        && !options.reasoning.dialect.supports_safe_summary()
    {
        return Err(TranslationError::UnsupportedReasoningSummary);
    }

    validate_reasoning_mode(reasoning, options.allow_lossy_features)?;
    validate_reasoning_context(reasoning, options.reasoning, options.allow_lossy_features)?;

    Ok(())
}

/// Reject or explicitly allow dropping an execution mode the adapter cannot set.
fn validate_reasoning_mode(
    reasoning: &Map<String, Value>,
    allow_lossy_features: &[ReasoningLossyFeature],
) -> Result<(), TranslationError> {
    match reasoning.get("mode") {
        None | Some(Value::Null) => Ok(()),
        // Treat the standard control as a request for ordinary backend behavior.
        // Chat does not confirm an effective mode, so neither response path echoes it.
        Some(Value::String(mode)) if mode == "standard" => Ok(()),
        Some(Value::String(mode)) => require_opt_in(
            allow_lossy_features,
            &ReasoningLossyFeature::ReasoningMode,
            "Omit the mode or ask your platform administrator to route the request to a backend that supports it.",
        )
        .map_err(|guidance| {
            let (preview, rest) = mode.split_at(mode.floor_char_boundary(128));
            let suffix = if rest.is_empty() { "" } else { "…" };
            TranslationError::UnsupportedReasoningMode(format!(
                "This endpoint cannot honor an explicit `reasoning.mode` {preview:?}{suffix}. {guidance}"
            ))
        }),
        Some(other) => Err(TranslationError::MalformedReasoningControl {
            field: "mode",
            actual: json_type_name(other).to_owned(),
        }),
    }
}

/// Reject or explicitly allow dropping a reasoning replay policy.
fn validate_reasoning_context(
    reasoning: &Map<String, Value>,
    options: &ReasoningOptions,
    allow_lossy_features: &[ReasoningLossyFeature],
) -> Result<(), TranslationError> {
    match reasoning.get("context") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(context)) if context == "auto" => Ok(()),
        Some(Value::String(context)) if context == "all_turns" && options.dialect.is_enabled() => Ok(()),
        Some(Value::String(context)) if matches!(context.as_str(), "current_turn" | "all_turns") => {
            require_opt_in(
                allow_lossy_features,
                &ReasoningLossyFeature::ReasoningContext,
                "This endpoint cannot honor the requested Responses reasoning replay policy. Omit the context control or ask your platform administrator to route the request to a backend that supports it.",
            )
            .map_err(TranslationError::UnsupportedReasoningContext)
        },
        Some(Value::String(_)) => Err(TranslationError::InvalidReasoningContext),
        Some(other) => Err(TranslationError::MalformedReasoningControl {
            field: "context",
            actual: json_type_name(other).to_owned(),
        }),
    }
}

/// Report the adapter's replay policy when the caller asked about context.
pub(crate) fn effective_reasoning_context(
    reasoning: &Map<String, Value>,
    dialect: ReasoningDialect,
) -> Option<&'static str> {
    match (dialect, reasoning.get("context").and_then(Value::as_str)) {
        (ReasoningDialect::Vllm, Some("auto" | "all_turns" | "current_turn")) => Some("all_turns"),
        _ => None,
    }
}

/// Build a reasoning output item id that stays unique across agentic rounds.
pub(crate) fn reasoning_item_id(response_id: &str, chat_completion_id: Option<&str>) -> String {
    match chat_completion_id.filter(|id| !id.is_empty()) {
        Some(chat_id) => format!("rs_{response_id}_{chat_id}"),
        None => format!("rs_{response_id}"),
    }
}

/// Build a `Responses` reasoning output item from a Chat Completions message.
pub(crate) fn extract_reasoning_item(
    message: Option<&Value>,
    reasoning_item_id: String,
    status: &str,
    options: &ReasoningOptions,
) -> Result<Option<Value>, TranslationError> {
    let Some(message) = message.and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(text) = resolve_raw_reasoning(message, options.dialect)? else {
        return Ok(None);
    };
    enforce_reasoning_limit(text.len(), options.max_reasoning_bytes)?;
    Ok(Some(reasoning_item(reasoning_item_id, status, text)))
}

/// Report whether a Chat Completions message carries extractable raw reasoning
/// for the configured dialect.
pub(crate) fn message_has_reasoning(
    message: Option<&Value>,
    options: &ReasoningOptions,
) -> Result<bool, TranslationError> {
    let Some(message) = message.and_then(Value::as_object) else {
        return Ok(false);
    };
    Ok(resolve_raw_reasoning(message, options.dialect)?.is_some())
}

/// Extract replayable raw reasoning text from a `Responses` reasoning item.
fn reasoning_input_text(item: &Map<String, Value>, options: &ReasoningOptions) -> Result<String, TranslationError> {
    if !options.dialect.is_enabled() {
        return Err(TranslationError::UnsupportedReasoningInput(
            "a reasoning dialect must be configured",
        ));
    }
    if item.get("encrypted_content").is_some_and(|value| !value.is_null()) {
        return Err(TranslationError::UnsupportedReasoningInput(
            "encrypted_content cannot be replayed",
        ));
    }
    let parts = item
        .get("content")
        .and_then(Value::as_array)
        .ok_or(TranslationError::UnsupportedReasoningInput(
            "content must contain raw reasoning_text parts",
        ))?;
    let text = concat_reasoning_text_parts(parts, options.max_reasoning_bytes)?;
    if text.is_empty() {
        return Err(TranslationError::UnsupportedReasoningInput(
            "content must contain non-empty raw reasoning text",
        ));
    }
    Ok(text)
}

/// Validate and concatenate raw reasoning parts within the configured byte limit.
fn concat_reasoning_text_parts(parts: &[Value], max_bytes: usize) -> Result<String, TranslationError> {
    let mut text = String::new();
    for part in parts {
        if part.get("type").and_then(Value::as_str) != Some(REASONING_TEXT_PART_TYPE) {
            return Err(TranslationError::UnsupportedReasoningInput(
                "content must contain only reasoning_text parts",
            ));
        }
        let chunk = part.get("text").and_then(Value::as_str).ok_or_else(|| {
            TranslationError::MalformedReasoningInput(
                json_type_name(part.get("text").unwrap_or(&Value::Null)).to_owned(),
            )
        })?;
        enforce_reasoning_limit(text.len().saturating_add(chunk.len()), max_bytes)?;
        text.push_str(chunk);
    }
    Ok(text)
}

/// Fail closed when a raw reasoning byte count exceeds the configured ceiling.
fn enforce_reasoning_limit(bytes: usize, max_reasoning_bytes: usize) -> Result<(), TranslationError> {
    if bytes > max_reasoning_bytes {
        return Err(TranslationError::ReasoningTooLarge {
            bytes,
            max_bytes: max_reasoning_bytes,
        });
    }
    Ok(())
}

/// Resolve raw reasoning text from a Chat Completions message for a dialect.
///
/// Each dialect owns where and how its backend encodes raw reasoning, so the
/// per-dialect resolvers keep that contract in one place. Dialects without a
/// raw-reasoning contract yield `None` and no extraction occurs. The match is
/// exhaustive: a new dialect must declare its extraction here to compile.
fn resolve_raw_reasoning(
    message: &Map<String, Value>,
    dialect: ReasoningDialect,
) -> Result<Option<&str>, TranslationError> {
    for field in dialect.raw_fields() {
        match message.get(field.as_str()) {
            // A null, empty, or absent field is not a payload; try the next name.
            None | Some(Value::Null) => {},
            Some(Value::String(text)) if text.is_empty() => {},
            Some(Value::String(text)) => return Ok(Some(text)),
            Some(other) => return Err(TranslationError::MalformedReasoning(json_type_name(other).to_owned())),
        }
    }
    Ok(None)
}

/// Build a schema-complete `Responses` reasoning item carrying raw reasoning.
fn reasoning_item(id: String, status: &str, text: &str) -> Value {
    json!({
        "id": Value::String(id),
        "type": "reasoning",
        "status": status,
        "summary": [],
        "content": [{
            "type": REASONING_TEXT_PART_TYPE,
            "text": text
        }]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_replay_dialect_preserves_pending_reasoning_and_messages() {
        let options = ReasoningOptions::default();
        let mut replay = ReplayBuffer {
            pending: Some("prior thought".to_owned()),
            options: &options,
        };
        let mut message = json!({"role": "assistant", "content": "answer"});

        assert!(matches!(
            replay.attach(&mut message),
            Err(TranslationError::UnsupportedReasoningInput(_))
        ));
        assert_eq!(message, json!({"role": "assistant", "content": "answer"}));
        assert_eq!(replay.pending.as_deref(), Some("prior thought"));

        let mut messages = Vec::new();
        assert!(matches!(
            replay.flush_standalone(&mut messages),
            Err(TranslationError::UnsupportedReasoningInput(_))
        ));
        assert!(messages.is_empty(), "unsupported replay must not append a message");
        assert_eq!(replay.pending.as_deref(), Some("prior thought"));
    }

    #[test]
    fn empty_replay_is_a_noop_without_a_dialect() {
        let options = ReasoningOptions::default();
        let mut replay = ReplayBuffer::new(&options);
        let mut message = json!({"role": "assistant", "content": "answer"});

        assert!(replay.attach(&mut message).is_ok(), "empty replay needs no dialect");
        assert_eq!(message, json!({"role": "assistant", "content": "answer"}));
        let mut messages = Vec::new();
        assert!(
            replay.flush_standalone(&mut messages).is_ok(),
            "empty replay emits no turn"
        );
        assert!(messages.is_empty());
    }
}
