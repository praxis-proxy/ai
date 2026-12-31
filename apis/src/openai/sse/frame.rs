// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Byte-level SSE frame reassembly.

use std::{fmt, time::Duration};

/// UTF-8 byte order mark permitted once at the start of an SSE stream.
const UTF8_BOM: &[u8; 3] = b"\xEF\xBB\xBF";

/// Recognition state for the optional leading UTF-8 BOM.
#[derive(Clone, Copy)]
enum StreamStart {
    /// The stream may still begin with a BOM, with this many bytes matched.
    CheckingBom(u8),
    /// At least one non-BOM byte or a complete leading BOM has been consumed.
    Past,
}

/// A completed SSE frame: one event boundary's worth of data.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SseFrame {
    /// Value from the `event:` field, if present.
    pub event_type: Option<String>,
    /// Joined `data:` field values, separated by `\n`.
    pub data: Vec<u8>,
}

/// Incremental SSE frame parser.
///
/// Buffers partial lines across chunk boundaries and yields
/// complete [`SseFrame`] values on each blank-line event boundary.
pub(crate) struct SseFrameParser {
    /// Recognition state for a possible BOM at the start of the byte stream.
    stream_start: StreamStart,
    /// Accumulates the current line being parsed.
    line_buf: Vec<u8>,
    /// The `event:` value for the current frame, if any.
    event_type: Option<String>,
    /// Joined `data:` field values for the current frame.
    data_buf: Vec<u8>,
    /// Whether at least one `data:` field has been seen.
    has_data: bool,
    /// Whether the previous chunk ended with a bare `\r`.
    prev_cr: bool,
    /// Current total buffered bytes retained across chunks.
    scratch_bytes: usize,
    /// Maximum allowed buffered bytes.
    max_buffer_bytes: usize,
}

impl SseFrameParser {
    /// Create a new parser with the given buffer byte limit.
    pub fn new(max_buffer_bytes: usize) -> Self {
        Self {
            stream_start: StreamStart::CheckingBom(0),
            line_buf: Vec::new(),
            event_type: None,
            data_buf: Vec::new(),
            has_data: false,
            prev_cr: false,
            scratch_bytes: 0,
            max_buffer_bytes,
        }
    }

    /// Feed a chunk of bytes, returning any complete SSE frames.
    pub fn parse_chunk(&mut self, chunk: &[u8]) -> Result<Vec<SseFrame>, SseParseError> {
        self.parse_chunk_inner(chunk, None, |_| true)
    }

    /// Feed a chunk and stop before emitting more frames than the event budget allows.
    pub fn parse_chunk_with_event_limit(
        &mut self,
        chunk: &[u8],
        current_events: usize,
        max_events: usize,
    ) -> Result<Vec<SseFrame>, SseParseError> {
        self.parse_chunk_with_counted_event_limit(chunk, current_events, max_events, |_| true)
    }

    /// Feed a chunk and count only selected frames against the event budget.
    pub fn parse_chunk_with_counted_event_limit(
        &mut self,
        chunk: &[u8],
        current_events: usize,
        max_events: usize,
        count_frame: impl FnMut(&SseFrame) -> bool,
    ) -> Result<Vec<SseFrame>, SseParseError> {
        self.parse_chunk_inner(chunk, Some((current_events, max_events)), count_frame)
    }

    /// Feed a chunk with optional event-budget enforcement.
    #[expect(clippy::too_many_lines, reason = "linear byte-processing loop")]
    fn parse_chunk_inner(
        &mut self,
        chunk: &[u8],
        event_limit: Option<(usize, usize)>,
        mut count_frame: impl FnMut(&SseFrame) -> bool,
    ) -> Result<Vec<SseFrame>, SseParseError> {
        if chunk.is_empty() {
            self.scratch_bytes = self.buffered_bytes();
            return Ok(Vec::new());
        }

        let mut frames = Vec::new();
        let mut counted_in_chunk = 0;
        let mut i = 0;

        if self.prev_cr && chunk.first() == Some(&b'\n') {
            i = 1;
        }
        self.prev_cr = false;

        while let Some(&b) = chunk.get(i) {
            if let StreamStart::CheckingBom(matched) = self.stream_start {
                let prefix_len = usize::from(matched);
                if UTF8_BOM.get(prefix_len) == Some(&b) {
                    let matched = matched.saturating_add(1);
                    self.stream_start = if usize::from(matched) == UTF8_BOM.len() {
                        StreamStart::Past
                    } else {
                        StreamStart::CheckingBom(matched)
                    };
                    i += 1;
                    self.scratch_bytes = self.buffered_bytes();
                    self.check_buffer_limit()?;
                    continue;
                }

                self.stream_start = StreamStart::Past;
                self.line_buf
                    .extend_from_slice(UTF8_BOM.get(..prefix_len).unwrap_or_default());
                self.scratch_bytes = self.buffered_bytes();
            }

            if b == b'\n' || b == b'\r' {
                if let Some(frame) = self.process_line() {
                    if count_frame(&frame) {
                        Self::check_event_limit(event_limit, counted_in_chunk)?;
                        counted_in_chunk = counted_in_chunk.saturating_add(1);
                    }
                    frames.push(frame);
                }
                self.line_buf.clear();
                self.scratch_bytes = self.buffered_bytes();

                if b == b'\r' {
                    if let Some(&next) = chunk.get(i + 1) {
                        if next == b'\n' {
                            i += 1;
                        }
                    } else {
                        self.prev_cr = true;
                    }
                }
            } else {
                self.line_buf.push(b);
                self.scratch_bytes = self.scratch_bytes.saturating_add(1);
            }

            self.check_buffer_limit()?;

            i += 1;
        }

        self.scratch_bytes = self.buffered_bytes();
        Ok(frames)
    }

    /// Return whether unterminated frame bytes remain buffered at end of stream.
    ///
    /// A clean end of stream leaves no pending line, accumulated data, or event
    /// type; anything else indicates a frame that was cut off mid-flight. A
    /// dangling `prev_cr` is not incompleteness: a lone trailing CR is a valid
    /// line terminator (the parser resolves it at the next push or treats it as
    /// the final line ending), so it does not signal a truncated frame.
    pub fn has_incomplete_frame(&self) -> bool {
        self.bom_prefix_len() != 0 || !self.line_buf.is_empty() || self.has_data || self.event_type.is_some()
    }

    /// Return the number of retained bytes matching the start of a possible BOM.
    fn bom_prefix_len(&self) -> usize {
        match self.stream_start {
            StreamStart::CheckingBom(matched) => usize::from(matched),
            StreamStart::Past => 0,
        }
    }

    /// Return the number of bytes currently retained by the parser.
    pub(crate) fn buffered_bytes(&self) -> usize {
        self.bom_prefix_len()
            .saturating_add(self.line_buf.len())
            .saturating_add(self.data_buf.len())
            .saturating_add(self.event_type.as_ref().map_or(0, String::len))
    }

    /// Allocated backing storage retained across stream callbacks.
    pub(crate) fn retained_capacity_bytes(&self) -> usize {
        self.line_buf
            .capacity()
            .saturating_add(self.data_buf.capacity())
            .saturating_add(self.event_type.as_ref().map_or(0, String::capacity))
    }

    /// Check whether the current retained byte count exceeds the buffer limit.
    fn check_buffer_limit(&self) -> Result<(), SseParseError> {
        if self.scratch_bytes > self.max_buffer_bytes {
            return Err(SseParseError::BufferOverflow {
                buffered_bytes: self.scratch_bytes,
                limit: self.max_buffer_bytes,
            });
        }

        Ok(())
    }

    /// Check whether another completed frame would exceed the event budget.
    fn check_event_limit(event_limit: Option<(usize, usize)>, parsed_in_chunk: usize) -> Result<(), SseParseError> {
        let Some((current_events, max_events)) = event_limit else {
            return Ok(());
        };

        let count = current_events.saturating_add(parsed_in_chunk).saturating_add(1);
        if count > max_events {
            return Err(SseParseError::EventLimitExceeded {
                count,
                limit: max_events,
            });
        }

        Ok(())
    }

    /// Process a completed line, emitting a frame on blank lines.
    #[expect(clippy::indexing_slicing, reason = "colon_pos from position() guarantees bounds")]
    #[expect(clippy::too_many_lines, reason = "linear SSE field processing")]
    fn process_line(&mut self) -> Option<SseFrame> {
        if self.line_buf.is_empty() {
            let frame = self.has_data.then(|| {
                self.has_data = false;
                SseFrame {
                    event_type: self.event_type.take(),
                    data: std::mem::take(&mut self.data_buf),
                }
            });

            self.event_type = None;
            return frame;
        }

        if self.line_buf.first() == Some(&b':') {
            return None;
        }

        // A colonless line names a field with an empty value (WHATWG SSE).
        let colon_pos = self
            .line_buf
            .iter()
            .position(|&b| b == b':')
            .unwrap_or(self.line_buf.len());

        let field = &self.line_buf[..colon_pos];
        let value_start = if self.line_buf.get(colon_pos + 1) == Some(&b' ') {
            colon_pos + 2
        } else {
            colon_pos + 1
        };
        let value = self.line_buf.get(value_start..).unwrap_or_default();

        if field == b"data" {
            if self.has_data {
                self.data_buf.push(b'\n');
            }
            self.has_data = true;
            self.data_buf.extend_from_slice(value);
        } else if field == b"event" {
            self.event_type = Some(String::from_utf8_lossy(value).into_owned());
        }

        None
    }
}

/// Errors from SSE parsing, shared across frame and event layers.
#[derive(Debug)]
pub(crate) enum SseParseError {
    /// Buffered bytes exceeded the configured limit.
    BufferOverflow {
        /// The number of bytes currently buffered.
        buffered_bytes: usize,
        /// The maximum allowed buffered bytes.
        limit: usize,
    },

    /// A `data:` payload was not valid JSON.
    MalformedJson {
        /// The SSE event type that had invalid JSON.
        event_type: String,
        /// The JSON parsing error description.
        err: String,
    },

    /// A required event type field was missing or not a string.
    MissingEventType {
        /// Missing field name.
        field: &'static str,
        /// Event type observed in the other event location.
        event_type: String,
    },

    /// A decoded event type contains an SSE line delimiter.
    InvalidEventType,

    /// The SSE `event:` field did not match the JSON payload `type`.
    EventTypeMismatch {
        /// Event type from the SSE `event:` field.
        sse_event_type: String,
        /// Event type from the JSON payload `type` field.
        data_event_type: String,
    },

    /// The number of parsed events exceeded the configured limit.
    EventLimitExceeded {
        /// The actual event count.
        count: usize,
        /// The maximum allowed events.
        limit: usize,
    },

    /// The stream exceeded the configured timeout.
    Timeout {
        /// The elapsed time since stream start.
        elapsed: Duration,
        /// The maximum allowed time.
        limit: Duration,
    },

    /// Stream ended without a terminal event.
    MissingTerminalEvent,

    /// A non-error event arrived after stream termination.
    EventAfterTerminal {
        /// Event type observed after termination.
        event_type: String,
    },

    /// Accumulated streaming state exceeded an aggregate budget dimension.
    AccumulationLimitExceeded {
        /// Which budget dimension tripped (e.g. `accumulated_bytes`).
        dimension: &'static str,
        /// The observed value for that dimension.
        value: usize,
        /// The configured limit for that dimension.
        limit: usize,
    },

    /// Request-wide retained payload cannot admit the next SSE chunk before
    /// frame assembly or event parsing.
    RetainedPayloadLimitExceeded,

    /// Provider text and content-part closeouts disagree about citation cleanup.
    #[cfg(feature = "openai-responses")]
    InconsistentCitationCloseout,

    /// A lowered client tool could not be restored to its canonical typed item
    /// on the streaming Responses path (#1159): malformed arguments envelope,
    /// missing completion artifact, out-of-order lifecycle, or a lossy retype.
    /// Fails the whole logical stream closed so a private lowered shape never
    /// reaches the client.
    ClientToolRestore {
        /// Stable key identifying the offending call (or `"terminal"` /
        /// `"response-snapshot"` for whole-snapshot failures). Never a private name.
        key: String,
        /// Client-safe description of why the restore failed. Never a private name.
        reason: String,
    },

    /// A prior chunk already failed the logical stream (#1159 C1). Every
    /// remaining chunk is dropped closed so a post-failure terminal or lowered
    /// event cannot emit on a poisoned stream. Carries no per-event detail: the
    /// original failure already recorded the diagnostic error.
    StreamPoisoned,
}

impl fmt::Display for SseParseError {
    #[expect(
        clippy::too_many_lines,
        reason = "one linear write! arm per error variant; splitting would obscure the format table"
    )]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferOverflow { buffered_bytes, limit } => write!(
                f,
                "SSE buffer overflow: {buffered_bytes} bytes exceeds {limit} byte limit"
            ),
            Self::MalformedJson { event_type, err } => {
                write!(f, "malformed JSON in SSE event '{event_type}': {err}")
            },
            Self::MissingEventType { field, event_type } => {
                write!(f, "missing string SSE event type field '{field}' near '{event_type}'")
            },
            Self::InvalidEventType => write!(f, "SSE event type contains a carriage return or newline"),
            Self::EventTypeMismatch {
                sse_event_type,
                data_event_type,
            } => write!(
                f,
                "SSE event type '{sse_event_type}' does not match JSON payload type '{data_event_type}'"
            ),
            Self::EventLimitExceeded { count, limit } => {
                write!(f, "SSE event limit exceeded: {count} events exceeds {limit} limit")
            },
            Self::Timeout { elapsed, limit } => {
                write!(f, "SSE stream timeout: {elapsed:?} exceeds {limit:?} limit")
            },
            Self::MissingTerminalEvent => write!(f, "SSE stream ended without terminal event"),
            Self::EventAfterTerminal { event_type } => {
                write!(f, "SSE event '{event_type}' arrived after terminal event")
            },
            Self::AccumulationLimitExceeded {
                dimension,
                value,
                limit,
            } => write!(
                f,
                "SSE accumulation limit exceeded: {dimension} {value} exceeds {limit} limit"
            ),
            Self::RetainedPayloadLimitExceeded => {
                write!(
                    f,
                    "The request exceeds a processing limit set by the platform administrator."
                )
            },
            #[cfg(feature = "openai-responses")]
            Self::InconsistentCitationCloseout => write!(f, "upstream SSE text and content-part closeouts disagree"),
            Self::ClientToolRestore { key, reason } => {
                write!(f, "client tool restoration failed for {key}: {reason}")
            },
            Self::StreamPoisoned => {
                write!(f, "SSE stream already failed; dropping remaining chunks closed")
            },
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
#[expect(clippy::indexing_slicing, reason = "tests")]
mod tests {
    use super::*;

    const MAX_BUF: usize = 65_536;

    #[test]
    fn client_tool_restore_display_names_key_and_reason() {
        let err = SseParseError::ClientToolRestore {
            key: "item:fc_1".to_owned(),
            reason: "malformed input envelope".to_owned(),
        };
        assert_eq!(
            err.to_string(),
            "client tool restoration failed for item:fc_1: malformed input envelope"
        );
    }

    #[test]
    fn single_frame_yields_one_result() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data: hello\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 1, "single complete frame should dispatch");
        assert_eq!(frames[0].data, b"hello", "frame data should match");
        assert_eq!(frames[0].event_type, None, "frame should not have event type");
    }

    #[test]
    fn leading_utf8_bom_is_ignored() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let frames = parser.parse_chunk(b"\xEF\xBB\xBFdata: hello\n\n").unwrap();

        assert_eq!(frames.len(), 1, "a leading UTF-8 BOM must not hide the first frame");
        assert_eq!(frames[0].data, b"hello", "data after a leading BOM should be preserved");
    }

    #[test]
    fn leading_utf8_bom_split_across_chunks_is_ignored() {
        let mut parser = SseFrameParser::new(MAX_BUF);

        assert!(
            parser.parse_chunk(b"\xEF").unwrap().is_empty(),
            "the first BOM byte must wait for the remaining prefix"
        );
        assert!(
            parser.parse_chunk(b"").unwrap().is_empty(),
            "an empty chunk must preserve partial BOM recognition"
        );
        assert!(
            parser.parse_chunk(b"\xBB").unwrap().is_empty(),
            "the second BOM byte must wait for the final prefix byte"
        );
        let frames = parser.parse_chunk(b"\xBFdata: hello\n\n").unwrap();

        assert_eq!(
            frames.len(),
            1,
            "a chunk-split leading BOM must not hide the first frame"
        );
        assert_eq!(frames[0].data, b"hello", "data after a split BOM should be preserved");
    }

    #[test]
    fn split_utf8_bom_prefix_respects_buffer_limit() {
        let mut parser = SseFrameParser::new(1);

        assert!(
            parser.parse_chunk(b"\xEF").unwrap().is_empty(),
            "one retained BOM-prefix byte should fit the configured limit"
        );
        let result = parser.parse_chunk(b"\xBB");

        assert!(
            matches!(
                result,
                Err(SseParseError::BufferOverflow {
                    buffered_bytes: 2,
                    limit: 1
                })
            ),
            "a matching split BOM prefix must not bypass the retained-byte limit"
        );
    }

    #[test]
    fn malformed_leading_utf8_bom_prefix_is_preserved() {
        let mut parser = SseFrameParser::new(MAX_BUF);

        assert!(
            parser.parse_chunk(b"\xEF\xBB").unwrap().is_empty(),
            "a partial BOM prefix must wait for the next byte"
        );
        let frames = parser.parse_chunk(b"Xdata: hidden\n\ndata: visible\n\n").unwrap();

        assert_eq!(
            frames.len(),
            1,
            "a malformed BOM prefix must not expose the prefixed data field"
        );
        assert_eq!(
            frames[0].data, b"visible",
            "parsing must continue with the subsequent valid frame"
        );
    }

    #[test]
    fn only_one_leading_utf8_bom_is_ignored() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let frames = parser
            .parse_chunk(b"\xEF\xBB\xBF\xEF\xBB\xBFdata: hidden\n\ndata: visible\n\n")
            .unwrap();

        assert_eq!(
            frames.len(),
            1,
            "a second leading BOM must remain part of the first field name"
        );
        assert_eq!(frames[0].data, b"visible", "later valid frames should still be parsed");
    }

    #[test]
    fn non_leading_utf8_bom_is_not_ignored() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let frames = parser
            .parse_chunk(b"data: first\n\n\xEF\xBB\xBFdata: hidden\n\ndata: third\n\n")
            .unwrap();

        assert_eq!(
            frames.len(),
            2,
            "a BOM after stream start must not make an invalid field valid"
        );
        assert_eq!(frames[0].data, b"first", "the first frame should be preserved");
        assert_eq!(
            frames[1].data, b"third",
            "parsing should continue after a non-leading BOM"
        );
    }

    #[test]
    fn event_type_captured() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"event: response.created\ndata: {\"id\":\"r1\"}\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 1, "single event frame should dispatch");
        assert_eq!(
            frames[0].event_type.as_deref(),
            Some("response.created"),
            "event type should be captured"
        );
        assert_eq!(frames[0].data, b"{\"id\":\"r1\"}", "event data should match");
    }

    #[test]
    fn event_type_resets_between_frames() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"event: first\ndata: a\n\ndata: b\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 2, "two frames should dispatch");
        assert_eq!(
            frames[0].event_type.as_deref(),
            Some("first"),
            "first event type should be captured"
        );
        assert_eq!(frames[1].event_type, None, "event type should reset between frames");
    }

    #[test]
    fn multiple_frames_in_one_chunk() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data: first\n\ndata: second\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 2, "two frames should dispatch from one chunk");
        assert_eq!(frames[0].data, b"first", "first frame data should match");
        assert_eq!(frames[1].data, b"second", "second frame data should match");
    }

    #[test]
    fn frame_split_across_chunks() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let frames1 = parser.parse_chunk(b"data: hel").unwrap();
        assert!(frames1.is_empty(), "partial frame should not dispatch");
        let frames2 = parser.parse_chunk(b"lo\n\n").unwrap();
        assert_eq!(frames2.len(), 1, "completed split frame should dispatch");
        assert_eq!(frames2[0].data, b"hello", "joined frame data should match");
    }

    #[test]
    fn blank_line_split_across_chunks() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let frames1 = parser.parse_chunk(b"data: hello\n").unwrap();
        assert!(frames1.is_empty(), "line ending alone should not dispatch");
        let frames2 = parser.parse_chunk(b"\n").unwrap();
        assert_eq!(frames2.len(), 1, "blank line should dispatch frame");
        assert_eq!(frames2[0].data, b"hello", "frame data should match");
    }

    #[test]
    fn multiline_data_joined_with_newline() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data: line1\ndata: line2\ndata: line3\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 1, "multiline data should dispatch one frame");
        assert_eq!(
            frames[0].data, b"line1\nline2\nline3",
            "data lines should be joined with newlines"
        );
    }

    #[test]
    fn crlf_line_endings() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data: hello\r\n\r\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 1, "CRLF frame should dispatch");
        assert_eq!(frames[0].data, b"hello", "frame data should match");
    }

    #[test]
    fn crlf_split_across_chunks() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let frames1 = parser.parse_chunk(b"data: hello\r").unwrap();
        assert!(frames1.is_empty(), "CR at chunk boundary should wait for LF");
        let frames2 = parser.parse_chunk(b"\n\r\n").unwrap();
        assert_eq!(frames2.len(), 1, "CRLF split across chunks should dispatch");
        assert_eq!(frames2[0].data, b"hello", "frame data should match");
    }

    #[test]
    fn crlf_split_by_empty_chunk_preserves_event_type() {
        let mut parser = SseFrameParser::new(MAX_BUF);

        let frames1 = parser.parse_chunk(b"event: response.completed\r").unwrap();
        assert!(frames1.is_empty(), "event line alone should not dispatch");

        let frames2 = parser.parse_chunk(b"").unwrap();
        assert!(frames2.is_empty(), "empty chunk should not dispatch");

        let frames3 = parser.parse_chunk(b"\ndata: {}\r\n\r\n").unwrap();
        assert_eq!(frames3.len(), 1, "data frame should dispatch after split CRLF");
        assert_eq!(
            frames3[0].event_type.as_deref(),
            Some("response.completed"),
            "empty chunk should preserve pending CRLF state"
        );
    }

    #[test]
    fn bare_cr_line_ending() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data: hello\r\r";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 1, "bare CR frame should dispatch");
        assert_eq!(frames[0].data, b"hello", "frame data should match");
    }

    #[test]
    fn comments_ignored() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b": this is a comment\ndata: hello\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 1, "comment should be ignored");
        assert_eq!(frames[0].data, b"hello", "frame data should match");
    }

    #[test]
    fn unknown_fields_ignored() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"id: 42\nretry: 1000\ndata: hello\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 1, "unknown fields should be ignored");
        assert_eq!(frames[0].data, b"hello", "frame data should match");
    }

    #[test]
    fn empty_frames_ignored() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"\n\ndata: hello\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 1, "empty frames should be ignored");
        assert_eq!(frames[0].data, b"hello", "non-empty frame data should match");
    }

    #[test]
    fn data_without_space_after_colon() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data:nospace\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 1, "data without optional space should dispatch");
        assert_eq!(frames[0].data, b"nospace", "frame data should match");
    }

    #[test]
    fn data_with_empty_value() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data:\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 1, "empty data value should dispatch");
        assert!(frames[0].data.is_empty(), "empty data value should remain empty");
    }

    #[test]
    fn unknown_line_without_colon_ignored() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"justtext\ndata: hello\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(frames.len(), 1, "line without colon should be ignored");
        assert_eq!(frames[0].data, b"hello", "frame data should match");
    }

    /// Assert the multiline record and empty record produced by colonless fields.
    fn assert_colonless_frames(frames: &[SseFrame]) {
        assert_eq!(
            frames.len(),
            2,
            "multiline data and empty data must each dispatch a record"
        );
        assert_eq!(
            frames[0].event_type.as_deref(),
            Some(""),
            "colonless event must reset the type"
        );
        assert_eq!(
            frames[0].data, b"first\n\nlast",
            "colonless data must contribute an empty line"
        );
        assert_eq!(frames[1].event_type, None, "event type must reset between records");
        assert!(
            frames[1].data.is_empty(),
            "a lone colonless data field must dispatch empty data"
        );
    }

    #[test]
    fn colonless_fields_across_chunk_splits_and_line_endings() -> Result<(), SseParseError> {
        for ending in ["\n", "\r", "\r\n"] {
            let wire = [
                "event: old",
                "event",
                "data: first",
                "data",
                "unknown",
                "data: last",
                "",
                "data",
                "",
                "",
            ]
            .join(ending);
            for first in 0..=wire.len() {
                for second in first..=wire.len() {
                    let mut parser = SseFrameParser::new(MAX_BUF);
                    let mut frames = parser.parse_chunk(&wire.as_bytes()[..first])?;
                    frames.extend(parser.parse_chunk(&wire.as_bytes()[first..second])?);
                    frames.extend(parser.parse_chunk(&wire.as_bytes()[second..])?);
                    assert_colonless_frames(&frames);
                    assert!(
                        !parser.has_incomplete_frame(),
                        "complete records must leave no pending frame"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn colonless_data_obeys_frame_and_buffer_limits() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        assert!(
            matches!(
                parser.parse_chunk_with_event_limit(b"data\n\ndata\n\n", 0, 1),
                Err(SseParseError::EventLimitExceeded { count: 2, limit: 1 })
            ),
            "empty colonless data records must count against the event limit"
        );
        let mut parser = SseFrameParser::new(8);
        assert!(
            matches!(
                parser.parse_chunk(b"data: x\ndata\ndata\ndata\ndata\ndata\n"),
                Err(SseParseError::BufferOverflow {
                    buffered_bytes: 9,
                    limit: 8
                })
            ),
            "newlines from empty data fields must count against the buffer limit"
        );
    }

    #[test]
    fn buffer_overflow_returns_error() {
        let mut parser = SseFrameParser::new(10);
        let result = parser.parse_chunk(b"data: this line is way too long for the limit\n\n");
        assert!(result.is_err(), "oversized line should return an error");
    }

    #[test]
    fn overflow_after_completed_frame() {
        let mut parser = SseFrameParser::new(15);
        let chunk = b"data: ok\n\ndata: this-is-way-too-long\n\n";
        let result = parser.parse_chunk(chunk);
        assert!(
            result.is_err(),
            "overflow after a completed frame should return an error"
        );
    }

    #[test]
    fn event_type_counts_toward_buffer_limit() {
        let mut parser = SseFrameParser::new(20);
        let result = parser.parse_chunk(b"event: 1234567890123\ndata: 12345678\n\n");
        assert!(
            matches!(result, Err(SseParseError::BufferOverflow { .. })),
            "retained event type bytes should count toward the buffer limit"
        );
    }

    #[test]
    fn lossy_event_type_expansion_counts_after_line_processing() {
        let mut parser = SseFrameParser::new(11);
        let result = parser.parse_chunk(b"event: \xFF\xFF\xFF\xFF\n");
        assert!(
            matches!(
                result,
                Err(SseParseError::BufferOverflow {
                    buffered_bytes: 12,
                    limit: 11
                })
            ),
            "lossy UTF-8 expansion in event type should be checked after line processing"
        );
    }

    #[test]
    fn event_limit_returns_error_before_extra_frame() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data: one\n\ndata: two\n\n";
        let result = parser.parse_chunk_with_event_limit(chunk, 1, 1);
        assert!(
            matches!(result, Err(SseParseError::EventLimitExceeded { count: 2, limit: 1 })),
            "event limit should stop before emitting another frame"
        );
    }

    #[test]
    fn event_type_with_space_after_colon() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"event: response.completed\ndata: {}\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(
            frames[0].event_type.as_deref(),
            Some("response.completed"),
            "event type with space should be captured"
        );
    }

    #[test]
    fn event_type_without_space_after_colon() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"event:response.completed\ndata: {}\n\n";
        let frames = parser.parse_chunk(chunk).unwrap();
        assert_eq!(
            frames[0].event_type.as_deref(),
            Some("response.completed"),
            "event type without space should be captured"
        );
    }

    #[test]
    fn multiline_data_split_across_chunks() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let frames1 = parser.parse_chunk(b"data: line1\n").unwrap();
        assert!(frames1.is_empty(), "first data line should not dispatch");
        let frames2 = parser.parse_chunk(b"data: line2\n\n").unwrap();
        assert_eq!(frames2.len(), 1, "second data line with blank line should dispatch");
        assert_eq!(frames2[0].data, b"line1\nline2", "split multiline data should match");
    }

    // -------------------------------------------------------------------------
    // SseParseError Display
    // -------------------------------------------------------------------------

    #[test]
    fn display_malformed_json() {
        let err = SseParseError::MalformedJson {
            event_type: "response.created".to_owned(),
            err: "expected value at line 1 column 1".to_owned(),
        };
        let msg = err.to_string();
        assert!(msg.contains("response.created"), "should mention the event type");
        assert!(msg.contains("expected value"), "should include the JSON error");
    }

    #[test]
    fn display_missing_event_type() {
        let err = SseParseError::MissingEventType {
            field: "data.type",
            event_type: "response.created".to_owned(),
        };
        let msg = err.to_string();
        assert!(msg.contains("data.type"), "should mention the missing field");
        assert!(
            msg.contains("response.created"),
            "should mention the observed event type"
        );
    }

    #[test]
    fn display_event_type_mismatch() {
        let err = SseParseError::EventTypeMismatch {
            sse_event_type: "response.completed".to_owned(),
            data_event_type: "response.output_text.delta".to_owned(),
        };
        let msg = err.to_string();
        assert!(msg.contains("response.completed"), "should mention the SSE event type");
        assert!(
            msg.contains("response.output_text.delta"),
            "should mention the payload event type"
        );
    }

    #[test]
    fn display_event_limit_exceeded() {
        let err = SseParseError::EventLimitExceeded { count: 101, limit: 100 };
        let msg = err.to_string();
        assert!(msg.contains("101"), "should mention the count");
        assert!(msg.contains("100"), "should mention the limit");
    }

    #[test]
    fn display_timeout() {
        let err = SseParseError::Timeout {
            elapsed: Duration::from_secs(35),
            limit: Duration::from_secs(30),
        };
        let msg = err.to_string();
        assert!(msg.contains("35"), "should mention elapsed time");
        assert!(msg.contains("30"), "should mention the limit");
    }

    #[test]
    fn display_missing_terminal_event() {
        let err = SseParseError::MissingTerminalEvent;
        let msg = err.to_string();
        assert!(msg.contains("terminal"), "should mention missing terminal event");
    }

    #[test]
    fn display_buffer_overflow() {
        let err = SseParseError::BufferOverflow {
            buffered_bytes: 70_000,
            limit: 65_536,
        };
        let msg = err.to_string();
        assert!(msg.contains("70000"), "should mention buffered bytes");
        assert!(msg.contains("65536"), "should mention the limit");
    }

    #[test]
    fn display_event_after_terminal() {
        let err = SseParseError::EventAfterTerminal {
            event_type: "response.output_text.delta".to_owned(),
        };
        let msg = err.to_string();
        assert!(
            msg.contains("response.output_text.delta"),
            "should mention the event type"
        );
        assert!(msg.contains("terminal"), "should mention terminal context");
    }

    #[test]
    fn display_accumulation_limit_exceeded() {
        let err = SseParseError::AccumulationLimitExceeded {
            dimension: "accumulated_bytes",
            value: 70_000,
            limit: 65_536,
        };
        let msg = err.to_string();
        assert!(msg.contains("accumulated_bytes"), "should mention the dimension");
        assert!(msg.contains("70000"), "should mention the observed value");
        assert!(msg.contains("65536"), "should mention the limit");
    }

    // -------------------------------------------------------------------------
    // parse_chunk_with_event_limit
    // -------------------------------------------------------------------------

    #[test]
    fn event_limit_allows_frames_within_budget() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data: one\n\ndata: two\n\n";
        let frames = parser.parse_chunk_with_event_limit(chunk, 0, 5).unwrap();
        assert_eq!(frames.len(), 2, "both frames should be emitted within budget");
    }

    #[test]
    fn event_limit_exact_boundary_succeeds() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data: one\n\ndata: two\n\n";
        let frames = parser.parse_chunk_with_event_limit(chunk, 0, 2).unwrap();
        assert_eq!(frames.len(), 2, "exactly at limit should succeed");
    }

    #[test]
    fn event_limit_exceeded_at_boundary() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data: one\n\ndata: two\n\ndata: three\n\n";
        let result = parser.parse_chunk_with_event_limit(chunk, 0, 2);
        assert!(
            matches!(result, Err(SseParseError::EventLimitExceeded { count: 3, limit: 2 })),
            "third frame should exceed limit of 2"
        );
    }

    #[test]
    fn event_limit_accounts_for_current_events() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data: one\n\n";
        let result = parser.parse_chunk_with_event_limit(chunk, 5, 5);
        assert!(
            matches!(result, Err(SseParseError::EventLimitExceeded { count: 6, limit: 5 })),
            "current_events at limit should reject the next frame"
        );
    }

    #[test]
    fn has_incomplete_frame_detects_partial_line_at_eof() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        parser.parse_chunk(b"data: hel").unwrap();
        assert!(parser.has_incomplete_frame(), "partial data line should be pending");
    }

    #[test]
    fn has_incomplete_frame_detects_data_without_blank_line() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        parser.parse_chunk(b"data: hello\n").unwrap();
        assert!(
            parser.has_incomplete_frame(),
            "completed data line without a blank line should be pending"
        );
    }

    #[test]
    fn has_incomplete_frame_false_after_complete_frame() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        parser.parse_chunk(b"data: hello\n\n").unwrap();
        assert!(
            !parser.has_incomplete_frame(),
            "a fully terminated frame should leave nothing pending"
        );
    }

    #[test]
    fn has_incomplete_frame_false_after_bare_cr_terminated_frame() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let frames = parser.parse_chunk(b"data: hello\r\r").unwrap();
        assert_eq!(frames.len(), 1, "the CR-terminated frame should dispatch");
        assert!(
            !parser.has_incomplete_frame(),
            "a frame terminated by a bare CR blank line is complete, not partial"
        );
    }

    #[test]
    fn event_limit_no_frames_always_succeeds() {
        let mut parser = SseFrameParser::new(MAX_BUF);
        let chunk = b"data: partial";
        let frames = parser.parse_chunk_with_event_limit(chunk, 100, 100).unwrap();
        assert!(
            frames.is_empty(),
            "no complete frames should succeed regardless of current count"
        );
    }
}
