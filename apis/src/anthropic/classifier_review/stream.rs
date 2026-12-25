// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Incremental review of a streamed Messages response.
//!
//! Every event block is forwarded as it completes, byte for byte, including
//! comment-only keep-alives. `tool_use` blocks are assembled from their
//! deltas. [`StreamReview::push`] stops at the `message_delta` that carries
//! the stop reason and returns it as a [`PendingReview`]; the filter awaits
//! the classifier, and [`StreamReview::finish`] forwards that event with
//! `safeguard_results` added to its `delta`, where Claude Code reads the
//! verdicts, followed by the events after it.

use std::{borrow::Cow, collections::HashMap};

use serde_json::{Value, value::RawValue};

use super::{
    super::tool_stream::{SseParser, StreamError, collect_data_field},
    classify::{SAFEGUARD_RESULTS, ToolCall},
    message::RawObject,
};

/// Bytes charged per tool call, besides its id, against the retained call
/// records: an upper bound on the serialized size of its `unavailable`
/// verdict, `"<id>":{"type":"unavailable","reason":"input_too_long"},`.
const CALL_RECORD_BYTES: usize = 64;

/// A `tool_use` block whose input is still streaming.
struct OpenCall {
    /// `tool_use` id.
    id: String,
    /// Tool name; empty once the input bound is exceeded.
    name: String,
    /// Input given in `content_block_start`, as written, used when no delta
    /// follows.
    initial: Option<Box<RawValue>>,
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
    /// The terminal event block, where the verdicts go.
    block: String,
    /// Event blocks of the same chunk that followed it.
    rest: std::vec::IntoIter<String>,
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
    /// Bytes of call records (ids and their verdict slots) retained so far.
    record_bytes: usize,
    /// Tool input exceeded the bound; only call ids are retained.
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
    /// Verdicts were attached; later events are forwarded unexamined.
    Reviewed,
    /// A malformed or oversized stream ended processing; later bytes are
    /// dropped.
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
    /// `limit` bounds one SSE event, the response's accumulated tool input,
    /// and its retained call records. Returns the bytes to forward now and,
    /// when the chunk reached the terminal `message_delta`, the
    /// [`PendingReview`] to pass to [`Self::finish`] with the verdicts.
    pub(super) fn push(&mut self, chunk: &[u8], end_of_stream: bool, limit: usize) -> Pushed {
        if self.phase == Phase::Failed {
            return Pushed {
                output: Vec::new(),
                pending: None,
            };
        }
        let blocks = match self.parser.push_raw(chunk, end_of_stream, limit) {
            Ok(blocks) => blocks,
            Err(error) => {
                return Pushed {
                    output: self.fail(&error),
                    pending: None,
                };
            },
        };
        let mut output = Vec::with_capacity(chunk.len());
        let pending = match self.forward(blocks.into_iter(), end_of_stream, limit, &mut output) {
            Ok(pending) => pending,
            Err(error) => {
                output.extend_from_slice(&self.fail(&error));
                None
            },
        };
        if pending.is_none() && end_of_stream {
            self.release();
        }
        Pushed { output, pending }
    }

    /// Write `blocks` to `output` up to the terminal `message_delta`, which is
    /// returned with the blocks after it.
    fn forward(
        &mut self,
        mut blocks: std::vec::IntoIter<String>,
        end_of_stream: bool,
        limit: usize,
        output: &mut Vec<u8>,
    ) -> Result<Option<PendingReview>, StreamError> {
        while let Some(block) = blocks.next() {
            if self.inspect(&block, limit)? {
                return Ok(Some(PendingReview {
                    block,
                    rest: blocks,
                    end_of_stream,
                }));
            }
            write_block(output, &block);
        }
        Ok(None)
    }

    /// Forward the held terminal event with `results` added to its `delta`,
    /// then the events that followed it.
    pub(super) fn finish(&mut self, pending: PendingReview, results: &Value) -> Vec<u8> {
        let PendingReview {
            block,
            rest,
            end_of_stream,
        } = pending;
        self.phase = Phase::Reviewed;
        self.release();
        let mut output = Vec::new();
        // `inspect` holds only an event whose `delta` is an object.
        match collect_data_field(&block).and_then(|data| with_delta_results(&data, results)) {
            Some(data) => write_block_with_data(&mut output, &block, &data),
            None => write_block(&mut output, &block),
        }
        for block in rest {
            write_block(&mut output, &block);
        }
        if end_of_stream {
            self.release();
        }
        output
    }

    /// End processing with a terminal `error` event.
    fn fail(&mut self, error: &StreamError) -> Vec<u8> {
        self.phase = Phase::Failed;
        self.release();
        error_event(error)
    }

    /// Validate one event block and, while observing, track tool calls.
    /// Returns `true` for the terminal `message_delta`, after closing any
    /// open blocks so every call is ready for review.
    fn inspect(&mut self, block: &str, limit: usize) -> Result<bool, StreamError> {
        // A block without `data`, such as a comment keep-alive, carries no event.
        let Some(data) = collect_data_field(block) else {
            return Ok(false);
        };
        let event = RawObject::parse(data.as_bytes()).ok_or(StreamError::MalformedEvent)?;
        let kind = event.str("type").ok_or(StreamError::MalformedEvent)?;
        if self.phase != Phase::Observing {
            return Ok(false);
        }
        match &*kind {
            "content_block_start" => self.open_block(&event, limit)?,
            "content_block_delta" => self.append_delta(&event, limit),
            "content_block_stop" => {
                if let Some(index) = block_index(&event) {
                    self.close_block(index);
                }
            },
            "message_delta" if is_terminal_delta(&event) => {
                let mut open: Vec<u64> = self.open.keys().copied().collect();
                open.sort_unstable();
                for index in open {
                    self.close_block(index);
                }
                return Ok(true);
            },
            _ => {},
        }
        Ok(false)
    }

    /// Record a `tool_use` block start.
    ///
    /// # Errors
    ///
    /// Returns [`StreamError::Oversized`] when the response's call records no
    /// longer fit in `limit`.
    fn open_block(&mut self, event: &RawObject<'_>, limit: usize) -> Result<(), StreamError> {
        let (Some(index), Some(block)) = (block_index(event), event.object("content_block")) else {
            return Ok(());
        };
        if block.str("type").as_deref() != Some("tool_use") {
            return Ok(());
        }
        let Some(id) = block.str("id") else {
            return Ok(());
        };
        self.charge_record(id.len(), limit)?;
        let (initial, name) = self.retain(&block, id.len(), limit);
        self.open.insert(
            index,
            OpenCall {
                id: id.into_owned(),
                name,
                initial,
                partial: String::new(),
            },
        );
        Ok(())
    }

    /// The initial input and name the review keeps for a `tool_use` block.
    ///
    /// The event is forwarded unchanged, so the review keeps its own copy.
    /// Over the bound the call is still recorded, so it gets an
    /// `input_too_long` verdict; only its id is kept.
    fn retain(&mut self, block: &RawObject<'_>, id_len: usize, limit: usize) -> (Option<Box<RawValue>>, String) {
        let input = block.get("input");
        let size = input.map_or(0, |raw| raw.get().len());
        let initial = if self.charge(id_len.saturating_add(size), limit) {
            input.map(ToOwned::to_owned)
        } else {
            None
        };
        let name = if self.too_long {
            String::new()
        } else {
            block.str("name").unwrap_or_default().into_owned()
        };
        (initial, name)
    }

    /// Account one call record. Every call keeps its id for a verdict, even
    /// past the input bound, so the ids themselves are bounded.
    ///
    /// # Errors
    ///
    /// Returns [`StreamError::Oversized`] when the records exceed `limit`.
    fn charge_record(&mut self, id_len: usize, limit: usize) -> Result<(), StreamError> {
        self.record_bytes = self
            .record_bytes
            .saturating_add(id_len)
            .saturating_add(CALL_RECORD_BYTES);
        if self.record_bytes > limit {
            return Err(StreamError::Oversized);
        }
        Ok(())
    }

    /// Append an `input_json_delta` fragment to its open block.
    fn append_delta(&mut self, event: &RawObject<'_>, limit: usize) {
        let Some(index) = block_index(event) else {
            return;
        };
        let Some(fragment) = event
            .object("delta")
            .filter(|delta| delta.str("type").as_deref() == Some("input_json_delta"))
            .and_then(|delta| delta.str("partial_json"))
        else {
            return;
        };
        if !self.charge(fragment.len(), limit) {
            return;
        }
        if let Some(call) = self.open.get_mut(&index) {
            call.partial.push_str(&fragment);
        }
    }

    /// Account `bytes` of retained tool input; past `limit`, drop every input
    /// and name, keeping only the ids the verdicts need.
    fn charge(&mut self, bytes: usize, limit: usize) -> bool {
        if self.too_long {
            return false;
        }
        self.input_bytes = self.input_bytes.saturating_add(bytes);
        if self.input_bytes > limit {
            self.too_long = true;
            for call in self.open.values_mut() {
                call.partial = String::new();
                call.initial = None;
                call.name = String::new();
            }
            for call in &mut self.calls {
                call.input = Cow::Borrowed(RawValue::NULL);
                call.name = Cow::Borrowed("");
            }
            return false;
        }
        true
    }

    /// Move a finished block to the completed calls.
    ///
    /// Input is kept as the model wrote it, so the classifier judges the same
    /// text the client parses, including numbers `serde_json` cannot hold
    /// exactly. Streamed input that is not valid JSON is sent as a JSON
    /// string.
    fn close_block(&mut self, index: u64) {
        let Some(call) = self.open.remove(&index) else {
            return;
        };
        let input = if call.partial.is_empty() {
            call.initial.map_or(Cow::Borrowed(RawValue::NULL), Cow::Owned)
        } else if serde_json::from_str::<&RawValue>(&call.partial).is_ok() {
            RawValue::from_string(call.partial).map_or(Cow::Borrowed(RawValue::NULL), Cow::Owned)
        } else {
            serde_json::value::to_raw_value(&call.partial).map_or(Cow::Borrowed(RawValue::NULL), Cow::Owned)
        };
        self.calls.push(ToolCall {
            id: Cow::Owned(call.id),
            name: Cow::Owned(call.name),
            input,
        });
    }

    /// Release retained tool calls once they can no longer be reviewed.
    fn release(&mut self) {
        self.open = HashMap::new();
        self.calls = Vec::new();
    }
}

/// The event's content block index.
fn block_index(event: &RawObject<'_>) -> Option<u64> {
    serde_json::from_str(event.get("index")?.get()).ok()
}

/// Whether `event` is the `message_delta` that carries the stop reason, with
/// the `delta` object the verdicts are added to.
fn is_terminal_delta(event: &RawObject<'_>) -> bool {
    event
        .object("delta")
        .and_then(|delta| delta.get("stop_reason"))
        .is_some_and(|reason| reason.get().starts_with('"'))
}

/// The terminal event's `data` with `results` set as `delta.safeguard_results`,
/// every other value kept as written.
fn with_delta_results(data: &str, results: &Value) -> Option<Vec<u8>> {
    let event = RawObject::parse(data.as_bytes())?;
    let results = serde_json::to_vec(results).ok()?;
    let delta = event.object("delta")?.write_with(SAFEGUARD_RESULTS, Some(&results))?;
    event.write_with("delta", Some(&delta))
}

/// Append one event block as received, with the blank line that ends it.
fn write_block(output: &mut Vec<u8>, block: &str) {
    output.extend_from_slice(block.as_bytes());
    output.extend_from_slice(b"\n\n");
}

/// Append `block` with its `data` field replaced by `data`, keeping its other
/// fields in order.
fn write_block_with_data(output: &mut Vec<u8>, block: &str, data: &[u8]) {
    let mut written = false;
    for line in block.split('\n') {
        if line == "data" || line.starts_with("data:") {
            if !written {
                // JSON holds a raw newline only as whitespace, so each line
                // becomes its own `data` field and rejoins to the same value.
                for part in data.split(|byte| *byte == b'\n') {
                    output.extend_from_slice(b"data: ");
                    output.extend_from_slice(part);
                    output.push(b'\n');
                }
                written = true;
            }
            continue;
        }
        output.extend_from_slice(line.as_bytes());
        output.push(b'\n');
    }
    output.push(b'\n');
}

/// Terminal Anthropic `error` event for a stream that cannot be reviewed.
fn error_event(error: &StreamError) -> Vec<u8> {
    let message = format!(
        "the response stream could not be reviewed by the auto-mode classifier ({})",
        stream_error_label(error)
    );
    let data = serde_json::json!({"type": "error", "error": {"type": "api_error", "message": message}});
    let mut output = b"event: error\ndata: ".to_vec();
    // Serializing a `Value` into a `Vec` cannot fail.
    if serde_json::to_writer(&mut output, &data).is_err() {
        output.extend_from_slice(b"null");
    }
    output.extend_from_slice(b"\n\n");
    output
}

/// Bounded classification of a stream failure.
fn stream_error_label(error: &StreamError) -> &'static str {
    match error {
        StreamError::MalformedUtf8 => "malformed UTF-8",
        StreamError::OversizedPartialEvent => "an event exceeds a size limit set by the platform administrator",
        StreamError::Oversized => "its tool calls exceed a size limit set by the platform administrator",
        _ => "malformed event",
    }
}
