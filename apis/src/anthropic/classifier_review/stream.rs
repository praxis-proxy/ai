// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Incremental review of a streamed Messages response.
//!
//! Every event is forwarded as it completes. `tool_use` blocks are assembled
//! from their deltas. [`StreamReview::push`] stops at the `message_delta` that
//! carries the stop reason and returns it as a [`PendingReview`]; the filter
//! awaits the classifier, and [`StreamReview::finish`] forwards that event with
//! `safeguard_results` added to its `delta`, where Claude Code reads the
//! verdicts, followed by the events after it.

use std::{borrow::Cow, collections::HashMap};

use serde_json::{Map, Value, value::RawValue};

use super::{
    super::tool_stream::{SseEvent, SseParser, StreamError},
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

/// What the classifier is asked to judge.
pub(super) struct ReviewInput<'a> {
    /// Complete tool calls of the response, in stream order.
    pub calls: &'a [ToolCall<'static>],
    /// The calls' input exceeded the configured bound, so they cannot be
    /// reviewed.
    pub too_long: bool,
}

/// Bytes to forward from one chunk, and the terminal event waiting for
/// verdicts when the chunk reached it.
pub(super) struct Pushed {
    /// Events completed before the terminal `message_delta`.
    pub output: Vec<u8>,
    /// The terminal `message_delta` and the events after it in the same chunk.
    pub pending: Option<PendingReview>,
}

/// The terminal `message_delta`, held while the classifier runs.
pub(super) struct PendingReview {
    /// The terminal event's `delta` object, where the verdicts go.
    event: Value,
    /// Events of the same chunk that followed it.
    rest: std::vec::IntoIter<SseEvent>,
    /// Whether the chunk ended the stream.
    end_of_stream: bool,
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

    /// The calls to judge, once [`Self::push`] returned a [`PendingReview`].
    pub(super) fn input(&self) -> ReviewInput<'_> {
        ReviewInput {
            calls: &self.calls,
            too_long: self.too_long,
        }
    }

    /// Feed one response chunk.
    ///
    /// `limit` bounds one SSE event and the response's accumulated tool input.
    /// Returns the bytes to forward now and, when the chunk reached the
    /// terminal `message_delta`, the [`PendingReview`] to pass to
    /// [`Self::finish`] with the verdicts.
    pub(super) fn push(&mut self, chunk: &[u8], end_of_stream: bool, limit: usize) -> Pushed {
        if self.phase == Phase::Failed {
            return Pushed {
                output: Vec::new(),
                pending: None,
            };
        }
        let events = match self.parser.push(chunk, end_of_stream, limit) {
            Ok(events) => events,
            Err(error) => {
                self.phase = Phase::Failed;
                self.release();
                return Pushed {
                    output: error_event(&error),
                    pending: None,
                };
            },
        };
        let mut output = Vec::with_capacity(chunk.len());
        let pending = self.forward(events.into_iter(), end_of_stream, limit, &mut output);
        if pending.is_none() && end_of_stream {
            self.release();
        }
        Pushed { output, pending }
    }

    /// Write `events` to `output` up to the terminal `message_delta`, which is
    /// returned with the events after it.
    fn forward(
        &mut self,
        mut events: std::vec::IntoIter<SseEvent>,
        end_of_stream: bool,
        limit: usize,
        output: &mut Vec<u8>,
    ) -> Option<PendingReview> {
        while let Some(event) = events.next() {
            if self.phase == Phase::Observing && self.observe(&event.data, limit) {
                return Some(PendingReview {
                    event: event.data,
                    rest: events,
                    end_of_stream,
                });
            }
            write_event(output, &event.data);
        }
        None
    }

    /// Forward the held terminal event with `results` added to its `delta`,
    /// then the events that followed it.
    pub(super) fn finish(&mut self, pending: PendingReview, results: Value) -> Vec<u8> {
        let PendingReview {
            mut event,
            rest,
            end_of_stream,
        } = pending;
        // `observe` holds only an event whose `delta` is an object.
        if let Some(delta) = event.get_mut("delta").and_then(Value::as_object_mut) {
            delta.insert(SAFEGUARD_RESULTS.to_owned(), results);
        }
        self.phase = Phase::Reviewed;
        self.release();
        let mut output = Vec::new();
        write_event(&mut output, &event);
        for event in rest {
            write_event(&mut output, &event.data);
        }
        if end_of_stream {
            self.release();
        }
        output
    }

    /// Track tool calls. Returns `true` for the terminal `message_delta`,
    /// after closing any open blocks so every call is ready for review.
    fn observe(&mut self, data: &Value, limit: usize) -> bool {
        match data.get("type").and_then(Value::as_str) {
            Some("content_block_start") => self.open_block(data, limit),
            Some("content_block_delta") => self.append_delta(data, limit),
            Some("content_block_stop") => {
                if let Some(index) = data.get("index").and_then(Value::as_u64) {
                    self.close_block(index);
                }
            },
            Some("message_delta") if is_terminal_delta(data) => {
                let mut open: Vec<u64> = self.open.keys().copied().collect();
                open.sort_unstable();
                for index in open {
                    self.close_block(index);
                }
                return true;
            },
            _ => {},
        }
        false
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
                call.input = Cow::Borrowed(RawValue::NULL);
            }
            return false;
        }
        true
    }

    /// Move a finished block to the completed calls.
    ///
    /// Streamed input is kept as the model wrote it, so the classifier judges
    /// the same text the client parses, including numbers `serde_json` cannot
    /// hold exactly. Input that is not valid JSON is sent as a JSON string.
    fn close_block(&mut self, index: u64) {
        let Some(call) = self.open.remove(&index) else {
            return;
        };
        let input = if call.partial.is_empty() {
            serde_json::value::to_raw_value(&call.initial)
        } else if serde_json::from_str::<&RawValue>(&call.partial).is_ok() {
            RawValue::from_string(call.partial)
        } else {
            serde_json::value::to_raw_value(&call.partial)
        };
        self.calls.push(ToolCall {
            id: Cow::Owned(call.id),
            name: Cow::Owned(call.name),
            input: input.map_or(Cow::Borrowed(RawValue::NULL), Cow::Owned),
        });
    }

    /// Release retained tool input once it can no longer be reviewed.
    fn release(&mut self) {
        self.open = HashMap::new();
        self.calls = Vec::new();
    }
}

/// Whether `data` is the `message_delta` that carries the stop reason, with
/// the `delta` object the verdicts are added to.
fn is_terminal_delta(data: &Value) -> bool {
    data.get("delta")
        .and_then(Value::as_object)
        .and_then(|delta: &Map<String, Value>| delta.get("stop_reason"))
        .is_some_and(Value::is_string)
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
