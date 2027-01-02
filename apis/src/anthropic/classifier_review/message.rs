// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! JSON objects read and rewritten without re-encoding their values.
//!
//! Top-level members are borrowed as raw JSON, so tool inputs and other
//! values reach the backend, the classifier, and the client as written,
//! including numbers `serde_json` cannot hold exactly. Only the member being
//! removed or replaced changes.

use std::{borrow::Cow, fmt};

use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor},
};
use serde_json::{Value, value::RawValue};

use super::classify::{SAFEGUARD_RESULTS, ToolCall};

/// A JSON object key, borrowed unless it contains escapes.
#[derive(Deserialize)]
struct Key<'a>(#[serde(borrow)] Cow<'a, str>);

/// A JSON object, its top-level members borrowed in order.
pub(super) struct RawObject<'a> {
    /// Members in body order, including duplicates.
    members: Vec<(Cow<'a, str>, &'a RawValue)>,
    /// Length of the original text.
    len: usize,
}

impl<'a> RawObject<'a> {
    /// Borrow the members of the JSON object in `bytes`, or `None` when
    /// `bytes` is not a JSON object.
    pub(super) fn parse(bytes: &'a [u8]) -> Option<Self> {
        let Members(members) = serde_json::from_slice(bytes).ok()?;
        Some(Self {
            members,
            len: bytes.len(),
        })
    }

    /// The value for `key`. With duplicate keys the last one counts, as for
    /// JavaScript's `JSON.parse`.
    pub(super) fn get(&self, key: &str) -> Option<&'a RawValue> {
        self.members
            .iter()
            .rev()
            .find(|(name, _)| name == key)
            .map(|(_, value)| *value)
    }

    /// The string value for `key`, or `None` when it is absent or not a string.
    pub(super) fn str(&self, key: &str) -> Option<Cow<'a, str>> {
        serde_json::from_str::<Key<'a>>(self.get(key)?.get())
            .ok()
            .map(|key| key.0)
    }

    /// The object value for `key`, or `None` when it is absent or not an object.
    pub(super) fn object(&self, key: &str) -> Option<Self> {
        Self::parse(self.get(key)?.get().as_bytes())
    }

    /// Serialize the object with every `key` member removed and, when `value`
    /// is given, `value` written raw in place of the first one, or appended.
    pub(super) fn write_with(&self, key: &str, value: Option<&[u8]>) -> Option<Vec<u8>> {
        let mut output = Vec::with_capacity(self.len.saturating_add(value.map_or(0, <[u8]>::len)));
        output.push(b'{');
        let mut pending = value;
        for (name, raw) in &self.members {
            let raw = if name == key {
                match pending.take() {
                    Some(replacement) => replacement,
                    None => continue,
                }
            } else {
                raw.get().as_bytes()
            };
            write_member(&mut output, name, raw)?;
        }
        if let Some(appended) = pending {
            write_member(&mut output, key, appended)?;
        }
        output.push(b'}');
        Some(output)
    }
}

/// Append `"name":raw`, preceded by a comma unless it is the first member.
fn write_member(output: &mut Vec<u8>, name: &str, raw: &[u8]) -> Option<()> {
    if output.len() > 1 {
        output.push(b',');
    }
    serde_json::to_writer(&mut *output, name).ok()?;
    output.push(b':');
    output.extend_from_slice(raw);
    Some(())
}

/// One `content` block, with only the fields the review reads.
#[derive(Deserialize)]
struct Block<'a> {
    /// Block type.
    #[serde(rename = "type", borrow)]
    kind: Cow<'a, str>,
    /// `tool_use` id.
    #[serde(default, borrow)]
    id: Option<Cow<'a, str>>,
    /// Tool name.
    #[serde(default, borrow)]
    name: Option<Cow<'a, str>>,
    /// Tool input, as the model wrote it.
    #[serde(default, borrow)]
    input: Option<&'a RawValue>,
}

/// A buffered Messages response.
pub(super) struct Message<'a>(RawObject<'a>);

impl<'a> Message<'a> {
    /// Borrow a Messages response from `bytes`.
    ///
    /// Returns `None` unless `bytes` is a JSON object whose `type` is
    /// `message`.
    pub(super) fn parse(bytes: &'a [u8]) -> Option<Self> {
        let object = RawObject::parse(bytes)?;
        (object.str("type")? == "message").then_some(Self(object))
    }

    /// The `tool_use` blocks of `content`, in order.
    ///
    /// Returns `None` when `content` is not an array of block objects.
    pub(super) fn tool_calls(&self) -> Option<Vec<ToolCall<'a>>> {
        let Some(content) = self.0.get("content") else {
            return Some(Vec::new());
        };
        let blocks: Vec<Block<'a>> = serde_json::from_str(content.get()).ok()?;
        Some(
            blocks
                .into_iter()
                .filter(|block| block.kind == "tool_use")
                .filter_map(|block| {
                    Some(ToolCall {
                        id: block.id?,
                        name: block.name.unwrap_or_default(),
                        input: Cow::Borrowed(block.input.unwrap_or(RawValue::NULL)),
                    })
                })
                .collect(),
        )
    }

    /// Serialize the message with `safeguard_results` set to `results`.
    ///
    /// Every other member keeps its raw value. A `safeguard_results` the
    /// backend sent is replaced in place, once, since the backend never
    /// received the review; otherwise the field is appended.
    pub(super) fn with_safeguard_results(&self, results: &Value) -> Option<Vec<u8>> {
        let results = serde_json::to_vec(results).ok()?;
        self.0.write_with(SAFEGUARD_RESULTS, Some(&results))
    }
}

/// Top-level members of a JSON object, in order.
struct Members<'a>(Vec<(Cow<'a, str>, &'a RawValue)>);

impl<'de> Deserialize<'de> for Members<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// Collects borrowed members.
        struct MembersVisitor;

        impl<'de> Visitor<'de> for MembersVisitor {
            type Value = Members<'de>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut members = Vec::with_capacity(map.size_hint().unwrap_or(8));
                while let Some((Key(key), value)) = map.next_entry::<Key<'de>, &'de RawValue>()? {
                    members.push((key, value));
                }
                Ok(Members(members))
            }
        }

        deserializer.deserialize_map(MembersVisitor)
    }
}
