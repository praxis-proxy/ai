// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Borrowed deserialization of Chat Completions streaming chunks.
//!
//! Fields that may contain JSON escapes use [`Cow`] so serde borrows from the
//! frame buffer when possible and only allocates when unescaping is required.
//! Unknown provider fields are ignored; only fields the translation needs are
//! modeled.
//!
//! Plain `Option<Cow<'_, str>>` with `#[serde(borrow)]` still allocates: serde
//! does not forward borrowing through that combination. Optional string fields
//! therefore deserialize through [`option_cow_str`], which wraps a borrowed
//! newtype the same way the reasoning decoder already does for bare [`Cow`].

use std::borrow::Cow;

use serde::{Deserialize, Deserializer, de::IgnoredAny};
use serde_json::{Value, value::RawValue};

use crate::openai::translation::reasoning::{RawReasoningField, ReasoningDialect};

/// Deserialize `Option<Cow<'_, str>>` so unescaped strings borrow the input.
///
/// Serde's derived `Option<Cow>` path always owns; a transparent newtype with
/// `#[serde(borrow)]` restores borrow-when-possible for optional fields.
fn option_cow_str<'de, D>(deserializer: D) -> Result<Option<Cow<'de, str>>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(transparent)]
    struct CowStr<'a>(#[serde(borrow)] Cow<'a, str>);

    Ok(Option::<CowStr<'_>>::deserialize(deserializer)?.map(|CowStr(text)| text))
}

/// One Chat Completions streaming chunk (`chat.completion.chunk`).
#[derive(Debug, Deserialize)]
pub(super) struct ChatChunk<'a> {
    /// Stable completion id, when present.
    #[serde(default, borrow, deserialize_with = "option_cow_str")]
    pub id: Option<Cow<'a, str>>,
    /// Object discriminator, expected to be `chat.completion.chunk`.
    #[serde(default, borrow, deserialize_with = "option_cow_str")]
    pub object: Option<Cow<'a, str>>,
    /// Provider model name, when present.
    #[serde(default, borrow, deserialize_with = "option_cow_str")]
    pub model: Option<Cow<'a, str>>,
    /// Provider service tier, when present.
    #[serde(default, borrow, deserialize_with = "option_cow_str")]
    pub service_tier: Option<Cow<'a, str>>,
    /// Response choices; only index `0` is supported by the translation.
    #[serde(default)]
    pub choices: Vec<ChatChoice<'a>>,
    /// Token usage, present only on the final usage-bearing chunk.
    #[serde(default)]
    pub usage: Option<Value>,
}

/// One Chat Completions choice fragment.
#[derive(Debug, Deserialize)]
pub(super) struct ChatChoice<'a> {
    /// Choice index; the translation only accepts `0`.
    #[serde(default)]
    pub index: Option<u64>,
    /// Incremental delta for this choice.
    #[serde(default, borrow)]
    pub delta: Option<ChatDelta<'a>>,
    /// Terminal finish reason, present on the final content chunk.
    #[serde(default, borrow, deserialize_with = "option_cow_str")]
    pub finish_reason: Option<Cow<'a, str>>,
    /// Token logprobs for this choice, when requested.
    #[serde(default)]
    pub logprobs: Option<Value>,
}

/// The incremental delta payload of a Chat Completions choice.
#[derive(Debug, Deserialize)]
pub(super) struct ChatDelta<'a> {
    /// Defer decoding provider-specific fields so a disabled dialect ignores even malformed values.
    #[serde(default, borrow)]
    pub reasoning: Option<&'a RawValue>,
    /// Deprecated vLLM alias, decoded only if the preferred field has no text.
    #[serde(default, borrow)]
    pub reasoning_content: Option<&'a RawValue>,
    /// Audio payload presence, used only to distinguish it from text output.
    #[serde(default)]
    pub audio: Option<IgnoredAny>,
    /// Message role, when the provider repeats it in a delta.
    #[serde(default, borrow, deserialize_with = "option_cow_str")]
    pub role: Option<Cow<'a, str>>,
    /// Incremental assistant text.
    #[serde(default, borrow, deserialize_with = "option_cow_str")]
    pub content: Option<Cow<'a, str>>,
    /// Incremental refusal text.
    #[serde(default, borrow, deserialize_with = "option_cow_str")]
    pub refusal: Option<Cow<'a, str>>,
    /// Citation annotations attached to streamed assistant text.
    #[serde(default)]
    pub annotations: Option<Value>,
    /// Incremental tool-call fragments keyed by their own index.
    #[serde(default)]
    pub tool_calls: Vec<ChatToolCallFragment<'a>>,
    /// Presence marker for the deprecated singular `function_call` field. The
    /// converter does not translate legacy function calling; capturing only its
    /// presence (never its payload, so nothing is allocated) lets the translation
    /// fail closed instead of silently dropping the call.
    #[serde(default)]
    pub function_call: Option<IgnoredAny>,
}

impl ChatDelta<'_> {
    /// Detect payloads that make choice-level logprobs ambiguous, regardless of dialect.
    pub(super) fn has_non_text_output(&self) -> bool {
        self.audio.is_some()
            || self.reasoning.is_some_and(|raw| raw.get() != "\"\"")
            || self.reasoning_content.is_some_and(|raw| raw.get() != "\"\"")
            || self.refusal.as_deref().is_some_and(|text| !text.is_empty())
            || !self.tool_calls.is_empty()
            || self.function_call.is_some()
    }

    /// Borrow unescaped reasoning text and allocate only when JSON unescaping requires it.
    pub(super) fn raw_reasoning(&self, dialect: ReasoningDialect) -> Result<Option<Cow<'_, str>>, serde_json::Error> {
        #[derive(Deserialize)]
        struct Text<'a>(#[serde(borrow)] Cow<'a, str>);

        for field in dialect.raw_fields() {
            let raw = match *field {
                RawReasoningField::Reasoning => self.reasoning,
                RawReasoningField::ReasoningContent => self.reasoning_content,
            };
            if let Some(raw) = raw {
                let Text(text) = serde_json::from_str(raw.get())?;
                if !text.is_empty() {
                    return Ok(Some(text));
                }
            }
        }
        Ok(None)
    }
}

/// One incremental tool-call fragment.
#[derive(Debug, Deserialize)]
pub(super) struct ChatToolCallFragment<'a> {
    /// Tool-call index, stable across fragments of the same call. Absent when
    /// the provider omits it; the translation fails closed rather than
    /// defaulting to `0` and merging distinct calls.
    #[serde(default)]
    pub index: Option<u64>,
    /// Tool discriminator, required to be `function` across the assembled call.
    #[serde(default, borrow, rename = "type", deserialize_with = "option_cow_str")]
    pub tool_type: Option<Cow<'a, str>>,
    /// Tool-call id fragment, typically present on the first fragment.
    #[serde(default, borrow, deserialize_with = "option_cow_str")]
    pub id: Option<Cow<'a, str>>,
    /// Function name and argument fragments.
    #[serde(default, borrow)]
    pub function: Option<ChatFunctionFragment<'a>>,
}

/// A function name and/or argument fragment.
#[derive(Debug, Deserialize)]
pub(super) struct ChatFunctionFragment<'a> {
    /// Function name fragment.
    #[serde(default, borrow, deserialize_with = "option_cow_str")]
    pub name: Option<Cow<'a, str>>,
    /// Function argument fragment.
    #[serde(default, borrow, deserialize_with = "option_cow_str")]
    pub arguments: Option<Cow<'a, str>>,
}

/// Extract the `logprobs.content` array from a choice logprobs value.
pub(super) fn logprobs_content(logprobs: Option<&Value>) -> Value {
    logprobs
        .and_then(|value| value.get("content"))
        .filter(|content| content.is_array())
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()))
}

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
mod tests {
    use super::*;

    #[test]
    fn parses_text_delta_chunk() {
        let raw = br#"{"id":"chatcmpl_1","object":"chat.completion.chunk","model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Hel"}}]}"#;
        let chunk: ChatChunk<'_> = serde_json::from_slice(raw).unwrap();
        assert_eq!(chunk.id.as_deref(), Some("chatcmpl_1"));
        assert_eq!(chunk.object.as_deref(), Some("chat.completion.chunk"));
        assert_eq!(chunk.choices.len(), 1);
        assert_eq!(chunk.choices[0].index, Some(0));
        assert_eq!(chunk.choices[0].delta.as_ref().unwrap().content.as_deref(), Some("Hel"));
    }

    #[test]
    fn unescaped_optional_fields_borrow_from_frame() {
        let raw = br#"{"id":"chatcmpl_fixture","object":"chat.completion.chunk","model":"fixture","choices":[{"index":0,"delta":{"role":"assistant","content":"hello"},"finish_reason":null}]}"#;
        let chunk: ChatChunk<'_> = serde_json::from_slice(raw).unwrap();
        let delta = chunk.choices[0].delta.as_ref().unwrap();
        assert!(matches!(chunk.id, Some(Cow::Borrowed("chatcmpl_fixture"))));
        assert!(matches!(chunk.object, Some(Cow::Borrowed("chat.completion.chunk"))));
        assert!(matches!(chunk.model, Some(Cow::Borrowed("fixture"))));
        assert!(matches!(delta.role, Some(Cow::Borrowed("assistant"))));
        assert!(matches!(delta.content, Some(Cow::Borrowed("hello"))));
        assert!(chunk.choices[0].finish_reason.is_none());
    }

    #[test]
    fn optional_string_null_and_absent_stay_none() {
        let absent: ChatChunk<'_> = serde_json::from_slice(br#"{"choices":[]}"#).unwrap();
        assert!(absent.id.is_none());
        assert!(absent.model.is_none());

        let nulls: ChatChunk<'_> =
            serde_json::from_slice(br#"{"id":null,"model":null,"choices":[{"index":0,"delta":{"content":null}}]}"#)
                .unwrap();
        assert!(nulls.id.is_none());
        assert!(nulls.model.is_none());
        assert!(nulls.choices[0].delta.as_ref().unwrap().content.is_none());
    }

    #[test]
    fn borrows_escaped_content_by_allocating() {
        let raw = br#"{"choices":[{"index":0,"delta":{"content":"line\n\"quoted\""}}]}"#;
        let chunk: ChatChunk<'_> = serde_json::from_slice(raw).unwrap();
        let content = chunk.choices[0].delta.as_ref().unwrap().content.as_ref();
        assert_eq!(
            content.map(Cow::as_ref),
            Some("line\n\"quoted\""),
            "escaped content should be unescaped correctly"
        );
        assert!(matches!(content, Some(Cow::Owned(_))), "escaped content must allocate");
    }

    #[test]
    fn parses_tool_call_fragment() {
        let raw = br#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather"}}]}}]}"#;
        let chunk: ChatChunk<'_> = serde_json::from_slice(raw).unwrap();
        let call = &chunk.choices[0].delta.as_ref().unwrap().tool_calls[0];
        assert_eq!(call.index, Some(0));
        assert_eq!(call.tool_type.as_deref(), Some("function"));
        assert_eq!(call.id.as_deref(), Some("call_1"));
        assert_eq!(call.function.as_ref().unwrap().name.as_deref(), Some("get_weather"));
        assert!(matches!(call.tool_type, Some(Cow::Borrowed("function"))));
        assert!(matches!(call.id, Some(Cow::Borrowed("call_1"))));
        assert!(matches!(
            call.function.as_ref().unwrap().name,
            Some(Cow::Borrowed("get_weather"))
        ));
    }

    #[test]
    fn ignores_unknown_fields() {
        let raw = br#"{"id":"x","system_fingerprint":"fp","choices":[{"index":0,"delta":{},"provider_extra":true}]}"#;
        let chunk: ChatChunk<'_> = serde_json::from_slice(raw).unwrap();
        assert_eq!(chunk.id.as_deref(), Some("x"));
        assert!(matches!(chunk.id, Some(Cow::Borrowed("x"))));
    }

    #[test]
    fn logprobs_content_defaults_to_empty_array() {
        assert_eq!(logprobs_content(None), Value::Array(Vec::new()));
        assert_eq!(
            logprobs_content(Some(&serde_json::json!({"content": [{"token": "a"}]}))),
            serde_json::json!([{"token": "a"}])
        );
    }

    #[test]
    fn raw_reasoning_borrows_unescaped_text() -> Result<(), serde_json::Error> {
        let delta: ChatDelta<'_> = serde_json::from_str(r#"{"reasoning":"thought"}"#)?;
        assert!(matches!(
            delta.raw_reasoning(ReasoningDialect::Vllm)?,
            Some(Cow::Borrowed("thought"))
        ));
        let escaped: ChatDelta<'_> = serde_json::from_str(r#"{"reasoning":"line\nbreak"}"#)?;
        assert!(matches!(
            escaped.raw_reasoning(ReasoningDialect::Vllm)?,
            Some(Cow::Owned(_))
        ));
        Ok(())
    }
}
