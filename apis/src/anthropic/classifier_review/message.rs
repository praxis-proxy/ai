// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Buffered Messages responses, read and rewritten without re-encoding their
//! values.
//!
//! The top-level members are borrowed as raw JSON, so tool inputs reach both
//! the classifier and the client as the model wrote them, including numbers
//! `serde_json` cannot hold exactly. Only `safeguard_results` is written.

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

/// A buffered Messages response, its top-level members borrowed in order.
pub(super) struct Message<'a> {
    /// Members in body order, including duplicates.
    members: Vec<(Cow<'a, str>, &'a RawValue)>,
    /// Length of the original body.
    len: usize,
}

impl<'a> Message<'a> {
    /// Borrow a Messages response from `bytes`.
    ///
    /// Returns `None` unless `bytes` is a JSON object whose `type` is
    /// `message`. With duplicate keys the last one counts, as for JavaScript's
    /// `JSON.parse`.
    pub(super) fn parse(bytes: &'a [u8]) -> Option<Self> {
        let Members(members) = serde_json::from_slice(bytes).ok()?;
        let message = Self {
            members,
            len: bytes.len(),
        };
        let kind: Cow<'_, str> = serde_json::from_str::<Key<'_>>(message.last("type")?.get()).ok()?.0;
        (kind == "message").then_some(message)
    }

    /// The last value for `key`.
    fn last(&self, key: &str) -> Option<&'a RawValue> {
        self.members
            .iter()
            .rev()
            .find(|(name, _)| name == key)
            .map(|(_, value)| *value)
    }

    /// The `tool_use` blocks of `content`, in order.
    ///
    /// Returns `None` when `content` is not an array of block objects.
    pub(super) fn tool_calls(&self) -> Option<Vec<ToolCall<'a>>> {
        let Some(content) = self.last("content") else {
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
        let mut output = Vec::with_capacity(self.len.saturating_add(256));
        output.push(b'{');
        let mut written = false;
        for (key, value) in &self.members {
            let replaced = key == SAFEGUARD_RESULTS;
            if replaced && written {
                continue;
            }
            if output.len() > 1 {
                output.push(b',');
            }
            serde_json::to_writer(&mut output, key).ok()?;
            output.push(b':');
            if replaced {
                serde_json::to_writer(&mut output, results).ok()?;
                written = true;
            } else {
                output.extend_from_slice(value.get().as_bytes());
            }
        }
        if !written {
            if output.len() > 1 {
                output.push(b',');
            }
            serde_json::to_writer(&mut output, SAFEGUARD_RESULTS).ok()?;
            output.push(b':');
            serde_json::to_writer(&mut output, results).ok()?;
        }
        output.push(b'}');
        Some(output)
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
