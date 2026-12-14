// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Incremental review of a streamed Messages response.
//!
//! Every event is forwarded as it completes. `tool_use` blocks are assembled
//! from their deltas; the `message_delta` that carries the stop reason is held
//! only while the classifier runs, then forwarded with `safeguard_results`
//! added to its `delta`, where Claude Code reads the verdicts.

use std::{borrow::Cow, collections::HashMap};

use serde_json::Value;

use super::{
    super::tool_stream::{SseParser, StreamError},
    classify::{SAFEGUARD_RESULTS, ToolCall},
};

/// A `tool_use` block whose input is still streaming.
struct OpenCall {
    /// `tool_use` id.
    id: String,
    /// Tool name.
    name: String,
    /// Input given in `content_block_start`, used when no delta follows.
    initial: Value,
    /// Concatenated `input_json_delta` fragments.
    partial: String,
}

/// What the review callback is asked to judge.
pub(super) struct ReviewInput<'a> {
    /// Complete tool calls of the response, in stream order.
    pub calls: &'a [ToolCall<'static>],
    /// The calls' input exceeded the configured bound, so they cannot be
    /// reviewed.
    pub too_long: bool,
}

/// Per-response streaming review state, kept in the filter's private state.
#[derive(Default)]
pub(super) struct StreamReview {
    /// Incremental SSE parser.
    parser: SseParser,
    /// Open `tool_use` blocks keyed by content block index.
    open: HashMap<u64, OpenCall>,
    /// Completed tool calls.
    calls: Vec<ToolCall<'static>>,
    /// Bytes of tool input accumulated so far.
    input_bytes: usize,
    /// Tool input exceeded the bound; inputs are no longer retained.
    too_long: bool,
    /// Progress through the response.
    phase: Phase,
}

/// Progress of a streaming review.
#[derive(Clone, Copy, Default, Eq, PartialEq)]
enum Phase {
    /// Tool calls are being collected.
    #[default]
    Observing,
    /// Verdicts were attached; later events pass through unexamined.
    Reviewed,
    /// A malformed stream ended processing; later bytes are dropped.
    Failed,
}

impl StreamReview {
    /// Whether the verdicts were attached to the stream.
    pub(super) fn reviewed(&self) -> bool {
        self.phase == Phase::Reviewed
    }

    /// Feed one response chunk and return the bytes to forward.
    ///
    /// `limit` bounds one SSE event and the response's accumulated tool input.
    /// `review` runs once, on the terminal `message_delta`, and returns the
    /// `safeguard_results` value.
    pub(super) fn push(
        &mut self,
        chunk: &[u8],
        end_of_stream: bool,
        limit: usize,
        review: &mut dyn FnMut(ReviewInput<'_>) -> Value,
    ) -> Vec<u8> {
        if self.phase == Phase::Failed {
            return Vec::new();
        }
        let events = match self.parser.push(chunk, end_of_stream, limit) {
            Ok(events) => events,
            Err(error) => {
                self.phase = Phase::Failed;
                self.release();
                return error_event(&error);
            },
        };
        let mut output = Vec::with_capacity(chunk.len());
        for event in events {
            let mut data = event.data;
            if self.phase == Phase::Observing {
                self.observe(&mut data, limit, review);
            }
            write_event(&mut output, &data);
        }
        if end_of_stream {
            self.release();
        }
        output
    }

    /// Track tool calls and attach verdicts to the terminal `message_delta`.
    fn observe(&mut self, data: &mut Value, limit: usize, review: &mut dyn FnMut(ReviewInput<'_>) -> Value) {
        match data.get("type").and_then(Value::as_str) {
            Some("content_block_start") => self.open_block(data, limit),
            Some("content_block_delta") => self.append_delta(data, limit),
            Some("content_block_stop") => {
                if let Some(index) = data.get("index").and_then(Value::as_u64) {
                    self.close_block(index);
                }
            },
            Some("message_delta") if data.pointer("/delta/stop_reason").is_some_and(Value::is_string) => {
                self.attach_verdicts(data, review);
            },
            _ => {},
        }
    }

    /// Close any open blocks, review the calls, and add the verdicts to the
    /// terminal `message_delta`.
    fn attach_verdicts(&mut self, data: &mut Value, review: &mut dyn FnMut(ReviewInput<'_>) -> Value) {
        let mut open: Vec<u64> = self.open.keys().copied().collect();
        open.sort_unstable();
        for index in open {
            self.close_block(index);
        }
        let results = review(ReviewInput {
            calls: &self.calls,
            too_long: self.too_long,
        });
        if let Some(delta) = data.get_mut("delta").and_then(Value::as_object_mut) {
            delta.insert(SAFEGUARD_RESULTS.to_owned(), results);
        }
        self.phase = Phase::Reviewed;
        self.release();
    }

    /// Record a `tool_use` block start.
    fn open_block(&mut self, data: &Value, limit: usize) {
        let (Some(index), Some(block)) = (data.get("index").and_then(Value::as_u64), data.get("content_block")) else {
            return;
        };
        if block.get("type").and_then(Value::as_str) != Some("tool_use") {
            return;
        }
        let Some(id) = block.get("id").and_then(Value::as_str) else {
            return;
        };
        // The event is forwarded unchanged, so the review keeps its own copy.
        let initial = block.get("input").cloned().unwrap_or(Value::Null);
        let size = praxis_filter::json_size::serialized_len(&initial).unwrap_or(usize::MAX);
        // Over the bound the call is still recorded, so it gets an
        // `input_too_long` verdict; only its input is dropped.
        let initial = if self.charge(id.len().saturating_add(size), limit) {
            initial
        } else {
            Value::Null
        };
        self.open.insert(
            index,
            OpenCall {
                id: id.to_owned(),
                name: block.get("name").and_then(Value::as_str).unwrap_or_default().to_owned(),
                initial,
                partial: String::new(),
            },
        );
    }

    /// Append an `input_json_delta` fragment to its open block.
    fn append_delta(&mut self, data: &Value, limit: usize) {
        let Some(index) = data.get("index").and_then(Value::as_u64) else {
            return;
        };
        let Some(fragment) = data
            .get("delta")
            .filter(|delta| delta.get("type").and_then(Value::as_str) == Some("input_json_delta"))
            .and_then(|delta| delta.get("partial_json"))
            .and_then(Value::as_str)
        else {
            return;
        };
        if !self.charge(fragment.len(), limit) {
            return;
        }
        if let Some(call) = self.open.get_mut(&index) {
            call.partial.push_str(fragment);
        }
    }

    /// Account `bytes` of retained tool input; past `limit`, drop all inputs.
    fn charge(&mut self, bytes: usize, limit: usize) -> bool {
        if self.too_long {
            return false;
        }
        self.input_bytes = self.input_bytes.saturating_add(bytes);
        if self.input_bytes > limit {
            self.too_long = true;
            for call in self.open.values_mut() {
                call.partial = String::new();
                call.initial = Value::Null;
            }
            for call in &mut self.calls {
                call.input = Cow::Owned(Value::Null);
            }
            return false;
        }
        true
    }

    /// Move a finished block to the completed calls.
    fn close_block(&mut self, index: u64) {
        let Some(call) = self.open.remove(&index) else {
            return;
        };
        let input = if call.partial.is_empty() {
            call.initial
        } else {
            serde_json::from_str(&call.partial).unwrap_or(Value::String(call.partial))
        };
        self.calls.push(ToolCall {
            id: Cow::Owned(call.id),
            name: Cow::Owned(call.name),
            input: Cow::Owned(input),
        });
    }

    /// Release retained tool input once it can no longer be reviewed.
    fn release(&mut self) {
        self.open = HashMap::new();
        self.calls = Vec::new();
    }
}

/// Append one SSE event, named after its `type`.
fn write_event(output: &mut Vec<u8>, data: &Value) {
    if let Some(kind) = data.get("type").and_then(Value::as_str) {
        output.extend_from_slice(b"event: ");
        output.extend_from_slice(kind.as_bytes());
        output.push(b'\n');
    }
    output.extend_from_slice(b"data: ");
    // Serializing a `Value` into a `Vec` cannot fail.
    if serde_json::to_writer(&mut *output, data).is_err() {
        output.extend_from_slice(b"null");
    }
    output.extend_from_slice(b"\n\n");
}

/// Terminal Anthropic `error` event for a stream that cannot be reviewed.
fn error_event(error: &StreamError) -> Vec<u8> {
    let message = format!(
        "the response stream could not be reviewed by the auto-mode classifier ({})",
        stream_error_label(error)
    );
    let mut output = Vec::new();
    write_event(
        &mut output,
        &serde_json::json!({"type": "error", "error": {"type": "api_error", "message": message}}),
    );
    output
}

/// Bounded classification of a stream failure.
fn stream_error_label(error: &StreamError) -> &'static str {
    match error {
        StreamError::MalformedUtf8 => "malformed UTF-8",
        StreamError::OversizedPartialEvent => "an event exceeds a size limit set by the platform administrator",
        _ => "malformed event",
    }
}
