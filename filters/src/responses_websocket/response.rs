// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Correlate events on one persistent, single-turn-at-a-time provider socket.
//! Provider IDs stay local to this socket and never become metric labels.

use std::collections::HashSet;

use anyhow::{Result, bail, ensure};
use serde_json::Value;

// Bound replay tracking on long-lived connections. Independent text turns have
// no continuation state, so a full history can retire with its socket.
/// Retire the socket before its replay history can grow further.
const MAX_IDS: usize = 8192;
/// Bound retained provider response identifiers.
const MAX_ID_BYTES: usize = 128;

/// Only one provider response may be active at a time.
#[derive(Default)]
pub(crate) struct Responses {
    /// Retired response identifiers on this connection.
    seen: HashSet<String>,
    /// Response identifier expected on the next event.
    active: Option<String>,
    /// Standard Responses text events use an item ID and output index.
    item: Option<(String, u64)>,
    /// Reject reuse of a prior item across independent turns on the same wire.
    retired_items: HashSet<String>,
}

/// Validated event type used by the streaming relay.
#[derive(Debug, PartialEq)]
pub(crate) enum Event {
    /// A new, unique response has started.
    Created,
    /// A correlated text fragment.
    Delta,
    /// Validated lifecycle event without token consumption.
    Progress,
    /// A correlated final response with a bounded outcome.
    Terminal(&'static str),
}

impl Responses {
    /// Whether the connection must be retired before the next request.
    pub fn full(&self) -> bool {
        self.seen.len() >= MAX_IDS || self.retired_items.len() >= MAX_IDS
    }

    /// Reject conflicting identifiers, unexpected models and unbounded IDs.
    fn response_id<'a>(event: &'a Value, model: &str, kind: &Event) -> Result<&'a str> {
        let nested = event.pointer("/response/id");
        let top = event.get("response_id");
        let id = match kind {
            Event::Delta => top,
            // A bare error can identify the response at the top level.
            // A response object carrying usage must provide its own ID.
            Event::Terminal(_) if event["type"] == "error" && event.get("response").is_none() => top,
            _ => nested,
        }
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("missing upstream response ID"))?;

        ensure!(
            !id.trim().is_empty() && id.len() <= MAX_ID_BYTES && !id.chars().any(char::is_control),
            "invalid upstream response ID"
        );
        ensure!(
            [nested, top].into_iter().flatten().all(|value| value == id),
            "conflicting upstream response IDs"
        );
        ensure!(
            event.pointer("/response/model").is_none_or(|value| value == model),
            "unexpected upstream model"
        );
        Ok(id)
    }

    /// Associate an output item with a live response. Reject unbound data
    /// even when the provider omits the optional response ID on deltas.
    fn item_event(&mut self, event: &Value, kind: &str) -> Result<Event> {
        let active = self
            .active
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("no active turn"))?;
        ensure!(event.get("response_id").is_none_or(|id| id == active) && event.get("response").is_none());
        let (id, index) = Self::item_key(event)?;
        if kind == "response.output_item.added" {
            ensure!(self.item.is_none() && !self.full() && !self.retired_items.contains(id));
            ensure!(event.pointer("/item/type").and_then(Value::as_str) == Some("message"));
            ensure!(!id.trim().is_empty() && id.len() <= MAX_ID_BYTES && !id.chars().any(char::is_control));
            self.item = Some((id.to_owned(), index));
        } else {
            ensure!(
                self.item
                    .as_ref()
                    .is_some_and(|(name, idx)| name == id && *idx == index)
            );
            if kind == "response.output_item.done" {
                self.retire_item();
            }
        }
        Ok(if kind == "response.output_text.delta" {
            Event::Delta
        } else {
            Event::Progress
        })
    }

    /// Extract an unambiguous key from either supported item shape.
    fn item_key(event: &Value) -> Result<(&str, u64)> {
        let index = event
            .get("output_index")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow::anyhow!("missing output index"))?;
        let id = event
            .pointer("/item/id")
            .or_else(|| event.get("item_id"))
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("missing item ID"))?;
        ensure!(event.get("item_id").is_none_or(|value| value == id));
        Ok((id, index))
    }

    /// Retain only a bounded identifier, never the output text.
    fn retire_item(&mut self) {
        if let Some((id, _)) = self.item.take() {
            self.retired_items.insert(id);
        }
    }

    /// Correlate provider IDs before releasing any data to the client.
    pub fn accept(&mut self, event: &Value, model: &str) -> Result<Event> {
        let kind = match event["type"].as_str() {
            Some("response.created") => Event::Created,
            Some("response.queued" | "response.in_progress") => Event::Progress,
            Some("response.output_text.delta") if event.get("item_id").is_none() && self.item.is_none() => Event::Delta,
            Some(
                name @ ("response.output_item.added"
                | "response.output_item.done"
                | "response.output_text.delta"
                | "response.output_text.done"
                | "response.content_part.added"
                | "response.content_part.done"),
            ) => return self.item_event(event, name),
            Some("response.completed") => Event::Terminal("completed"),
            Some("response.incomplete") => Event::Terminal("incomplete"),
            Some("response.failed" | "error") => Event::Terminal("failed"),
            _ => bail!("unsupported upstream event"),
        };
        let id = Self::response_id(event, model, &kind)?;
        self.transition(id, &kind)?;
        Ok(kind)
    }

    /// Enforce the single active response invariant while streaming.
    fn transition(&mut self, id: &str, kind: &Event) -> Result<()> {
        match kind {
            Event::Created => {
                ensure!(
                    self.active.is_none() && !self.full() && !self.seen.contains(id),
                    "duplicate upstream response"
                );
                self.active = Some(id.to_owned());
            },
            Event::Delta | Event::Progress => ensure!(self.active.as_deref() == Some(id), "unexpected upstream delta"),
            Event::Terminal(_) => {
                ensure!(self.active.as_deref() == Some(id), "unexpected upstream completion");
                self.retire_item();
                if let Some(completed) = self.active.take() {
                    self.seen.insert(completed);
                }
            },
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "assertions on controlled test fixtures")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "fixture assertions and complete lifecycle tests"
)]
mod tests {
    use serde_json::json;

    use super::*;

    fn created(id: &str) -> Value {
        json!({"type":"response.created","response":{"id":id,"model":"example"}})
    }

    #[test]
    fn item_scoped_deltas_must_belong_to_the_current_response() -> Result<()> {
        let mut responses = Responses::default();
        let start =
            json!({"type":"response.output_item.added","item":{"id":"item1","type":"message"},"output_index":0});
        let delta = json!({"type":"response.output_text.delta","item_id":"item1","output_index":0,"delta":"hello"});
        responses.accept(&created("r1"), "example")?;
        assert!(responses.accept(&delta, "example").is_err());
        responses.accept(&start, "example")?;
        assert_eq!(responses.accept(&delta, "example")?, Event::Delta);
        let wrong = json!({"type":"response.output_text.delta","item_id":"item1","output_index":1,"delta":"x"});
        assert!(responses.accept(&wrong, "example").is_err());
        responses.accept(&json!({"type":"response.completed","response":{"id":"r1"}}), "example")?;
        responses.accept(&created("r2"), "example")?;
        assert!(responses.accept(&start, "example").is_err());
        assert!(responses.accept(&delta, "example").is_err());
        Ok(())
    }

    #[test]
    fn requires_one_creation_and_validates_every_delta() {
        let mut responses = Responses::default();
        let delta = |id: &str| json!({"type":"response.output_text.delta","response_id":id,"delta":"a"});
        assert!(responses.accept(&delta("a"), "example").is_err());
        for id in ["", "  ", "a\n", &"a".repeat(MAX_ID_BYTES + 1)] {
            assert!(responses.accept(&created(id), "example").is_err());
        }
        assert!(responses.accept(&created("a"), "different-model").is_err());
        assert_eq!(responses.accept(&created("a"), "example").unwrap(), Event::Created);
        assert!(responses.accept(&created("b"), "example").is_err());
        assert!(responses.accept(&delta("b"), "example").is_err());
        assert!(
            responses
                .accept(&json!({"type":"response.output_text.delta"}), "example")
                .is_err()
        );
        assert_eq!(responses.accept(&delta("a"), "example").unwrap(), Event::Delta);
    }

    #[test]
    fn bare_errors_require_an_explicit_match_and_cannot_smuggle_uncorrelated_usage() {
        let mut responses = Responses::default();
        responses.accept(&created("a"), "example").unwrap();
        for invalid in [
            json!({"type":"error"}),
            json!({"type":"error", "response_id":"b"}),
            json!({"type":"error", "response_id":"a", "response":{"usage":{"total_tokens":99}}}),
        ] {
            assert!(responses.accept(&invalid, "example").is_err());
        }
        let matching = json!({"type":"error","response_id":"a"});
        assert_eq!(
            responses.accept(&matching, "example").unwrap(),
            Event::Terminal("failed")
        );
    }

    #[test]
    fn replay_history_is_bounded_per_connection() {
        let mut responses = Responses::default();
        for n in 0..MAX_IDS {
            let id = format!("id-{n}");
            responses.accept(&created(&id), "example").unwrap();
            let terminal = json!({"type":"response.completed","response":{"id":id}});
            responses.accept(&terminal, "example").unwrap();
        }
        assert!(responses.full());
        assert!(responses.accept(&created("next"), "example").is_err());
        assert!(Responses::default().accept(&created("next"), "example").is_ok());
    }

    #[test]
    fn only_the_active_response_can_complete_or_supply_usage() {
        for (kind, outcome) in [
            ("response.completed", "completed"),
            ("response.failed", "failed"),
            ("response.incomplete", "incomplete"),
            ("error", "failed"),
        ] {
            let mut responses = Responses::default();
            let terminal = |id: &str| json!({"type":kind,"response":{"id":id,"usage":{"total_tokens":6}}});
            assert!(responses.accept(&terminal("a"), "example").is_err());
            responses.accept(&created("a"), "example").unwrap();
            assert!(responses.accept(&json!({"type":kind}), "example").is_err());
            assert!(responses.accept(&terminal("stale"), "example").is_err());
            let mut conflict = terminal("a");
            conflict["response_id"] = json!("b");
            assert!(responses.accept(&conflict, "example").is_err());
            assert_eq!(
                responses.accept(&terminal("a"), "example").unwrap(),
                Event::Terminal(outcome)
            );
            assert!(responses.accept(&terminal("a"), "example").is_err());
            assert!(responses.accept(&created("a"), "example").is_err());
            responses.accept(&created("b"), "example").unwrap();
            assert!(responses.accept(&terminal("a"), "example").is_err());
            assert_eq!(
                responses.accept(&terminal("b"), "example").unwrap(),
                Event::Terminal(outcome)
            );
        }
    }
}
