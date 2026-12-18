// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Anthropic Messages streaming SSE transformation filter.
//!
//! Transforms Chat Completions SSE events into Anthropic Messages SSE
//! events per-chunk while buffering partial events. Any Chat
//! Completions-compatible backend is a valid source, not only OpenAI.
//!
//! Anthropic's documented `ping` keep-alive event is not emitted: this
//! filter is a synchronous chunk-by-chunk transform with no independent
//! timer, and the upstream Chat Completions protocol has no ping concept
//! to forward.

mod config;

use std::{borrow::Cow, sync::Arc};

use async_trait::async_trait;
use bytes::Bytes;
use praxis_filter::{
    BodyAccess, BodyMode, FilterAction, FilterError, HttpFilter, HttpFilterContext, parse_filter_config,
};
use serde_json::Value;
use tracing::{debug, warn};

use self::config::{AnthropicMessagesToChatCompletionsStreamConfig, build_config};
use crate::{
    anthropic::{
        messages_to_chat_completions::client_stop_sequences,
        wire::{CacheTokens, ContentBlock, MessageDeltaUsage, MessageUsage, non_cached_input_tokens},
    },
    is_empty_body_response, is_event_stream_content_type,
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// OpenAI logical stream completion sentinel.
const OPENAI_DONE_SENTINEL: &str = "[DONE]";

// -----------------------------------------------------------------------------
// AnthropicMessagesToChatCompletionsStreamFilter
// -----------------------------------------------------------------------------

/// Transforms streaming SSE responses between the Chat Completions and
/// Anthropic Messages formats, processing each chunk as it arrives.
///
/// Arms automatically when an upstream classifier or transform
/// filter sets `anthropic_messages_request.stream` or
/// `anthropic_messages_to_chat_completions.streaming` metadata to `"true"` and
/// the backend response has `Content-Type: text/event-stream`
/// (with or without parameters such as `charset=utf-8`) and does
/// not carry a `Content-Encoding` header.
/// No `response_conditions` configuration is needed.
///
/// Accepts one leading UTF-8 byte order mark, including when its bytes
/// span chunks. Later U+FEFF characters are preserved.
///
/// # YAML
///
/// ```yaml
/// filter: anthropic_messages_to_chat_completions_stream
/// ```
///
/// # Full YAML
///
/// ```yaml
/// filter: anthropic_messages_to_chat_completions_stream
/// max_partial_event_bytes: 10485760
/// max_tool_blocks: 10000
/// ```
pub struct AnthropicMessagesToChatCompletionsStreamFilter {
    /// Parsed and validated configuration.
    config: AnthropicMessagesToChatCompletionsStreamConfig,
}

impl AnthropicMessagesToChatCompletionsStreamFilter {
    /// Create a filter from parsed YAML config.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is invalid.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: AnthropicMessagesToChatCompletionsStreamConfig =
            parse_filter_config("anthropic_messages_to_chat_completions_stream", config)?;
        let validated = build_config(cfg)?;
        Ok(Box::new(Self { config: validated }))
    }

    /// Decode and transform one response body chunk under the filter's
    /// configured partial-event and tool-block limits.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if a partial SSE event or the retained
    /// tool-call block count exceeds its configured limit, or if a complete
    /// data event is neither the `[DONE]` sentinel nor a valid Chat
    /// Completions JSON object.
    fn process_response_chunk(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        bytes: &Bytes,
        end_of_stream: bool,
    ) -> Result<Option<Bytes>, FilterError> {
        let mut state = ctx.remove_filter_state::<StreamState>().unwrap_or_default();
        state.stop_sequences.get_or_insert_with(|| client_stop_sequences(ctx));
        let result = decode_and_process_chunk(
            &mut state,
            bytes,
            end_of_stream,
            self.config.max_partial_event_bytes,
            self.config.max_tool_blocks,
        );
        if result.is_ok() && !end_of_stream {
            ctx.insert_filter_state(state);
        }
        result
    }
}

#[async_trait]
impl HttpFilter for AnthropicMessagesToChatCompletionsStreamFilter {
    fn name(&self) -> &'static str {
        "anthropic_messages_to_chat_completions_stream"
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::None
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::Stream
    }

    fn response_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn response_body_mode(&self) -> BodyMode {
        BodyMode::Stream
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        ctx.request_headers_to_remove.push(http::header::ACCEPT_ENCODING);
        Ok(FilterAction::Continue)
    }

    async fn on_response(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        ctx.remove_filter_state::<StreamState>();
        if !should_arm(ctx) {
            return Ok(FilterAction::Continue);
        }

        if is_empty_body_response(ctx) {
            return Ok(FilterAction::Reject(crate::anthropic::wire::error_rejection(
                502,
                crate::anthropic::wire::ErrorType::Api,
                "upstream stream ended before delivering any content. Ask your platform administrator to verify that the upstream is configured for Chat Completions-format streaming",
            )));
        }

        ctx.insert_filter_state(StreamState::default());

        if let Some(resp) = &mut ctx.response_header {
            resp.headers.remove(http::header::CONTENT_LENGTH);
            resp.headers.insert(
                http::header::CONTENT_TYPE,
                http::HeaderValue::from_static("text/event-stream"),
            );
            ctx.response_headers_modified = true;
        }
        Ok(FilterAction::Continue)
    }

    async fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !is_armed(ctx) {
            return Ok(FilterAction::Continue);
        }

        if ctx.get_filter_state::<StreamState>().is_some_and(is_stream_terminal) {
            if end_of_stream {
                ctx.remove_filter_state::<StreamState>();
            }
            if body.is_some() {
                *body = Some(Bytes::new());
            }
            return Ok(FilterAction::Continue);
        }

        let Some(bytes) = body.as_ref() else {
            if end_of_stream {
                let output = self
                    .process_response_chunk(ctx, &Bytes::new(), true)?
                    .unwrap_or_default();
                if !output.is_empty() {
                    *body = Some(output);
                }
            }
            return Ok(FilterAction::Continue);
        };

        let Some(output) = self.process_response_chunk(ctx, bytes, end_of_stream)? else {
            *body = Some(Bytes::new());
            return Ok(FilterAction::Continue);
        };

        *body = Some(output);
        Ok(FilterAction::Continue)
    }
}

// -----------------------------------------------------------------------------
// SSE Chunk Processing
// -----------------------------------------------------------------------------

/// Reassemble incomplete UTF-8 bytes from the previous chunk, extract
/// the valid prefix, buffer any trailing incomplete sequence, and
/// run SSE processing on the valid portion.
/// Discards one leading UTF-8 BOM per [SSE section 9.2.6].
///
/// [SSE section 9.2.6]: https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation
fn decode_and_process_chunk(
    state: &mut StreamState,
    bytes: &Bytes,
    end_of_stream: bool,
    max_partial_event_bytes: usize,
    max_tool_blocks: usize,
) -> Result<Option<Bytes>, FilterError> {
    let combined = combine_pending_utf8(state, bytes);
    let chunk_str = decode_valid_utf8_prefix(state, combined.as_slice(), end_of_stream)?;
    let chunk_str = strip_leading_bom(state, chunk_str);
    if chunk_str.is_empty() && !end_of_stream {
        return Ok(None);
    }

    let mut output = process_sse_chunk(
        state,
        chunk_str,
        end_of_stream,
        max_partial_event_bytes,
        max_tool_blocks,
    )?;
    if end_of_stream && !is_stream_terminal(state) {
        let mut buf = output.to_vec();
        emit_missing_done_error(state, &mut buf);
        output = Bytes::from(buf);
    }
    Ok(Some(output))
}

/// Validates the UTF-8 prefix, retaining any incomplete trailing bytes for the
/// next chunk, and returns the valid prefix as a `&str`.
fn decode_valid_utf8_prefix<'a>(
    state: &mut StreamState,
    combined: &'a [u8],
    end_of_stream: bool,
) -> Result<&'a str, FilterError> {
    let Some(valid_up_to) = valid_utf8_prefix_len(state, combined, end_of_stream) else {
        return Err(FilterError::from(
            "anthropic_messages_to_chat_completions_stream: upstream SSE contains malformed UTF-8",
        ));
    };
    Ok(combined
        .get(..valid_up_to)
        .and_then(|b| std::str::from_utf8(b).ok())
        .unwrap_or_default())
}

/// Strips a leading UTF-8 BOM from the first non-empty chunk.
fn strip_leading_bom<'a>(state: &mut StreamState, chunk: &'a str) -> &'a str {
    if matches!(state.bom, BomProgress::Waiting) && !chunk.is_empty() {
        state.bom = BomProgress::Resolved;
        chunk.strip_prefix('\u{feff}').unwrap_or(chunk)
    } else {
        chunk
    }
}

/// Prefix any incomplete UTF-8 bytes retained from the previous chunk.
fn combine_pending_utf8<'a>(state: &mut StreamState, bytes: &'a Bytes) -> CombinedUtf8Chunk<'a> {
    let mut pending = std::mem::take(&mut state.utf8);
    if pending.is_empty() {
        CombinedUtf8Chunk::Borrowed(bytes)
    } else {
        pending.extend_from_slice(bytes);
        CombinedUtf8Chunk::Owned(pending)
    }
}

/// Find the valid UTF-8 prefix and retain only a trailing incomplete suffix.
fn valid_utf8_prefix_len(state: &mut StreamState, combined: &[u8], end_of_stream: bool) -> Option<usize> {
    match std::str::from_utf8(combined) {
        Ok(_) => Some(combined.len()),
        Err(e) if e.error_len().is_none() => {
            if end_of_stream {
                return None;
            }
            let valid = e.valid_up_to();
            let tail = combined.get(valid..)?;
            if tail.len() > 3 {
                return None;
            }
            state.utf8.extend_from_slice(tail);
            Some(valid)
        },
        Err(_) => None,
    }
}

/// Combined UTF-8 chunk data, borrowed unless a pending suffix had to be prefixed.
enum CombinedUtf8Chunk<'a> {
    /// Current chunk borrowed directly from Pingora.
    Borrowed(&'a Bytes),

    /// Current chunk prefixed with bytes buffered from the previous chunk.
    Owned(Vec<u8>),
}

impl CombinedUtf8Chunk<'_> {
    /// View the combined bytes without forcing an allocation.
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes.as_ref(),
            Self::Owned(bytes) => bytes.as_slice(),
        }
    }
}

/// Incremental normalized event buffer. Scanning resumes at the last byte
/// inspected, including one byte of overlap for a split blank line.
#[derive(Default)]
struct EventBuffer {
    /// Normalized partial event text.
    text: String,
    /// Next delimiter search offset, including one byte of overlap.
    scanned: usize,
    /// A trailing CR may belong to a split CRLF pair.
    pending_cr: bool,
    /// A normalized trailing CR still consumes a following LF from the wire.
    emitted_cr: bool,
}

impl EventBuffer {
    /// Find the next blank line without rescanning the retained prefix.
    fn next_event_end(&self) -> Option<usize> {
        self.text
            .as_bytes()
            .get(self.scanned..)?
            .windows(2)
            .position(|pair| pair == b"\n\n")
            .map(|offset| self.scanned + offset)
    }

    /// Consume the LF half of a CRLF whose CR was already emitted.
    fn skip_split_lf<'a>(&mut self, chunk: &'a str) -> &'a str {
        if chunk.is_empty() {
            return chunk;
        }
        if std::mem::take(&mut self.emitted_cr) {
            chunk.strip_prefix('\n').unwrap_or(chunk)
        } else {
            chunk
        }
    }

    /// Append and normalize only incoming text, preserving a split CRLF pair.
    fn append(&mut self, chunk_str: &str, end_of_stream: bool) {
        let mut incoming = chunk_str;
        if self.pending_cr {
            self.text.push('\n');
            incoming = incoming.strip_prefix('\n').unwrap_or(incoming);
        }
        // Two consecutive bare CRs complete a blank line immediately,
        // including when the pair spans chunks.
        let flush_cr_pair = self.pending_cr && chunk_str == "\r";
        let (text, pending_cr) = split_deferred_trailing_cr(incoming, end_of_stream || flush_cr_pair);
        self.emitted_cr = !pending_cr && text.ends_with('\r');
        self.pending_cr = pending_cr;
        self.text.push_str(&normalize_line_endings(text));
    }
}

/// Progress of the client-visible stream.
#[derive(Default)]
enum StreamProgress {
    /// No message start has been emitted.
    #[default]
    Waiting,
    /// A message is in progress.
    Started,
    /// The `[DONE]` sentinel was received; suppress subsequent chunks.
    Completed,
    /// A terminal error was emitted; suppress subsequent chunks.
    Failed,
}

/// Progress of the leading UTF-8 BOM check.
#[derive(Default)]
enum BomProgress {
    /// No decoded character has arrived.
    #[default]
    Waiting,
    /// The stream start has been consumed, with or without a BOM.
    Resolved,
}

/// Private state owned by one pipeline filter instance.
#[derive(Default)]
struct StreamState {
    /// Leading UTF-8 BOM processing.
    bom: BomProgress,
    /// Incremental SSE framing state.
    buffer: EventBuffer,
    /// Client stop sequences used to validate an upstream match.
    stop_sequences: Option<Arc<[String]>>,
    /// Incomplete UTF-8 suffix, at most three bytes.
    utf8: Vec<u8>,
    /// Message and terminal-error progress.
    progress: StreamProgress,
    /// Whether the current text block needs closing.
    text_open: bool,
    /// Whether the current thinking block needs closing.
    thinking_open: bool,
    /// Next Anthropic content block index.
    block_index: u32,
    /// Number of distinct tool blocks opened against the configured limit.
    tool_count: usize,
    /// Upstream tool index to Anthropic index and open flag.
    tools: std::collections::HashMap<String, (u32, bool)>,
    /// Most recently reported upstream finish reason.
    finish_reason: Option<String>,
    /// Matched client-provided stop sequence.
    stop_sequence: Option<String>,
    /// Most recently reported completion token count.
    output_tokens: u64,
    /// Most recently reported prompt token count.
    input_tokens: Option<u64>,
    /// Most recently reported prompt-cache read and write counts.
    cache: CacheTokens,
    /// Prompt-cache counts emitted in the opening `message_start`.
    start_cache: CacheTokens,
}

/// Seed or access instance state in direct-hook tests.
#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "pipeline assigns a filter ID and this filter owns its state slot"
)]
fn state_mut<'a>(state: &'a mut HttpFilterContext<'_>) -> &'a mut StreamState {
    if state.get_filter_state::<StreamState>().is_none() {
        state.insert_filter_state(StreamState::default());
    }
    state
        .get_filter_state_mut::<StreamState>()
        .expect("stream filter requires pipeline instance ID")
}

/// Parse SSE event boundaries from the combined buffer, transform
/// each complete event, and store any leftover partial data.
///
/// Handles `\r\n`, `\r`, and `\n` line endings per the SSE
/// specification. A single trailing `\r` is held back before
/// end-of-stream because it might be the first half of a `\r\n`
/// pair split across chunks.
fn process_sse_chunk(
    state: &mut StreamState,
    chunk_str: &str,
    end_of_stream: bool,
    max_partial_event_bytes: usize,
    max_tool_blocks: usize,
) -> Result<Bytes, FilterError> {
    let chunk_str = state.buffer.skip_split_lf(chunk_str);
    if state.buffer.text.is_empty() && !state.buffer.pending_cr {
        return process_unbuffered_chunk(
            state,
            chunk_str,
            end_of_stream,
            max_partial_event_bytes,
            max_tool_blocks,
        );
    }
    let mut buffer = std::mem::take(&mut state.buffer);
    buffer.append(chunk_str, end_of_stream);
    let mut output = Vec::new();
    let mut consumed = 0;
    while let Some(end) = buffer.next_event_end() {
        let block = buffer.text.get(consumed..end).ok_or("invalid SSE event boundary")?;
        process_event_block(state, block, &mut output, max_tool_blocks)?;
        consumed = end + 2;
        buffer.scanned = consumed;
        if is_stream_terminal(state) {
            return Ok(Bytes::from(output));
        }
    }
    store_event_buffer(state, buffer, consumed, end_of_stream, max_partial_event_bytes)?;
    Ok(Bytes::from(output))
}

/// Borrow complete incoming events and retain only an unfinished tail.
fn process_unbuffered_chunk(
    state: &mut StreamState,
    chunk: &str,
    end_of_stream: bool,
    max_partial_event_bytes: usize,
    max_tool_blocks: usize,
) -> Result<Bytes, FilterError> {
    let (text, pending_cr) = split_deferred_trailing_cr(chunk, end_of_stream);
    let normalized = normalize_line_endings(text);
    let mut remaining = normalized.as_ref();
    let mut output = Vec::new();
    while let Some((block, tail)) = remaining.split_once("\n\n") {
        process_event_block(state, block, &mut output, max_tool_blocks)?;
        if is_stream_terminal(state) {
            return Ok(Bytes::from(output));
        }
        remaining = tail;
    }
    let mut buffer = EventBuffer::default();
    buffer.text.push_str(remaining);
    buffer.pending_cr = pending_cr;
    buffer.emitted_cr = !pending_cr && text.ends_with('\r');
    store_event_buffer(state, buffer, 0, end_of_stream, max_partial_event_bytes)?;
    Ok(Bytes::from(output))
}

/// Compact completed events once, enforce the partial-event limit, and retain
/// the owned buffer until the next chunk or transport EOF.
fn store_event_buffer(
    state: &mut StreamState,
    mut buffer: EventBuffer,
    consumed: usize,
    end_of_stream: bool,
    max_partial_event_bytes: usize,
) -> Result<(), FilterError> {
    if consumed != 0 {
        buffer.text.drain(..consumed);
    }
    buffer.scanned = buffer.text.len().saturating_sub(1);
    if buffer.text.len() + usize::from(buffer.pending_cr) > max_partial_event_bytes {
        return Err(format!(
            "Anthropic Messages stream event exceeds a size limit set by the platform administrator (maximum {max_partial_event_bytes} bytes). Ask your platform administrator to increase the translation event size limit or check why the upstream sends oversized events."
        ).into());
    }
    if !end_of_stream && (!buffer.text.is_empty() || buffer.pending_cr || buffer.emitted_cr) {
        state.buffer = buffer;
    }
    Ok(())
}

/// Prefix the current chunk with any buffered incomplete SSE text.
///
/// Returns borrowed `chunk_str` when there is no leftover prefix.
#[cfg(test)]
fn combine_chunk_with_leftover<'a>(leftover: Option<&str>, chunk_str: &'a str) -> Cow<'a, str> {
    match leftover {
        Some(prefix) if !prefix.is_empty() => {
            let mut combined = String::with_capacity(prefix.len() + chunk_str.len());
            combined.push_str(prefix);
            combined.push_str(chunk_str);
            Cow::Owned(combined)
        },
        _ => Cow::Borrowed(chunk_str),
    }
}

/// Hold back a single trailing CR that may be the first half of a CRLF pair.
fn split_deferred_trailing_cr(combined: &str, end_of_stream: bool) -> (&str, bool) {
    let defer = !end_of_stream && combined.ends_with('\r') && !combined.ends_with("\r\r");
    if !defer {
        return (combined, false);
    }
    combined
        .strip_suffix('\r')
        .map_or((combined, false), |without| (without, true))
}

/// Whether the filter has been armed in the response phase.
fn is_armed(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.get_filter_state::<StreamState>().is_some()
}

/// Whether a terminal error event has already ended the client-visible stream.
fn is_stream_failed(state: &StreamState) -> bool {
    matches!(state.progress, StreamProgress::Failed)
}

/// Whether the stream has reached a terminal state (completed or failed).
fn is_stream_terminal(state: &StreamState) -> bool {
    matches!(state.progress, StreamProgress::Completed | StreamProgress::Failed)
}

/// Whether the filter should arm: streaming request, SSE Content-Type, success status.
fn should_arm(ctx: &HttpFilterContext<'_>) -> bool {
    if !is_streaming_request(ctx) {
        return false;
    }

    let is_sse = ctx
        .response_header
        .as_ref()
        .and_then(|r| r.headers.get(http::header::CONTENT_TYPE))
        .and_then(|v| v.to_str().ok())
        .is_some_and(is_event_stream_content_type);

    if !is_sse {
        debug!("streaming request but non-SSE response; skipping stream transformation");
        return false;
    }

    let is_encoded = ctx
        .response_header
        .as_ref()
        .is_some_and(|response| !super::has_identity_encoding(&response.headers));
    if is_encoded {
        debug!("streaming SSE response is encoded; skipping stream transformation");
        return false;
    }

    let is_success = ctx.response_header.as_ref().is_none_or(|r| r.status.is_success());
    if !is_success {
        debug!("streaming SSE response with non-2xx status; passing through error body");
        return false;
    }

    true
}

/// Whether an upstream filter classified this as a streaming request.
fn is_streaming_request(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.filter_metadata
        .get("anthropic_messages_request.stream")
        .is_some_and(|v| v == "true")
        || ctx
            .filter_metadata
            .get("anthropic_messages_to_chat_completions.streaming")
            .is_some_and(|v| v == "true")
}

/// Process a single SSE event block (lines between double-newlines).
///
/// Collects all `data` fields into one newline-delimited payload before
/// processing it. Accepts bare `data`, `data: value`, and `data:value`
/// per the SSE specification.
///
/// # Errors
///
/// Returns [`FilterError`] if a complete data event is neither the `[DONE]`
/// sentinel nor a valid Chat Completions JSON object, or if transforming the
/// chunk exceeds a configured limit. Such events are failed closed rather than
/// silently discarded, which would erase their content from a stream that still
/// reports success.
fn process_event_block(
    state: &mut StreamState,
    block: &str,
    output: &mut Vec<u8>,
    max_tool_blocks: usize,
) -> Result<(), FilterError> {
    let mut event_data = None::<Cow<'_, str>>;

    for line in block.lines() {
        let data = if line == "data" {
            Some("")
        } else {
            line.strip_prefix("data:").map(|d| d.strip_prefix(' ').unwrap_or(d))
        };

        if let Some(data) = data {
            match &mut event_data {
                Some(event_data) => {
                    let event_data = event_data.to_mut();
                    event_data.push('\n');
                    event_data.push_str(data);
                },
                None => event_data = Some(Cow::Borrowed(data)),
            }
        }
    }

    if let Some(data) = event_data {
        if data == OPENAI_DONE_SENTINEL {
            emit_done(state, output);
        } else {
            transform_data_event(state, &data, output, max_tool_blocks)?;
        }
    }

    Ok(())
}

/// Parse a non-sentinel SSE data event as a Chat Completions chunk and
/// transform it into Anthropic events.
///
/// A chunk carrying a top-level `error` member ends the client-visible stream
/// with a terminal Anthropic error event, because backends report a failed
/// generation in-band instead of closing a 200 response.
///
/// # Errors
///
/// Returns [`FilterError`] when `data` is not valid JSON, is not a JSON object,
/// or when transforming the chunk exceeds a configured limit. Failing closed
/// keeps a malformed event from silently vanishing — dropping it would erase
/// any text, tool call, finish reason, or usage it carried while the
/// transformed stream still reports success.
fn transform_data_event(
    state: &mut StreamState,
    data: &str,
    output: &mut Vec<u8>,
    max_tool_blocks: usize,
) -> Result<(), FilterError> {
    let chunk = serde_json::from_str::<Value>(data).map_err(|err| {
        FilterError::from(format!(
            "anthropic_messages_to_chat_completions_stream: upstream SSE data event is not valid JSON: {err}"
        ))
    })?;
    if !chunk.is_object() {
        return Err(FilterError::from(
            "anthropic_messages_to_chat_completions_stream: upstream SSE data event is not a JSON object",
        ));
    }
    if let Some(error) = chunk.get("error").filter(|error| !error.is_null()) {
        reject_upstream_error(state, error, output);
        return Ok(());
    }
    transform_chunk(state, &chunk, output, max_tool_blocks)
}

// -----------------------------------------------------------------------------
// Per-Chunk Transformation
// -----------------------------------------------------------------------------

/// Transform a single `OpenAI` SSE chunk into Anthropic events.
fn transform_chunk(
    state: &mut StreamState,
    chunk: &Value,
    output: &mut Vec<u8>,
    max_tool_blocks: usize,
) -> Result<(), FilterError> {
    let choice = extract_first_choice(chunk);
    if choice.is_some_and(|choice| reject_untranslatable_choice(state, choice, output)) {
        return Ok(());
    }

    let started = matches!(state.progress, StreamProgress::Started);

    // Retain usage before emitting `message_start` so a prompt token count
    // carried by the first upstream chunk reaches the opening event.
    extract_usage_tokens(state, chunk);

    if !started {
        emit_message_start(state, chunk, output);
    }

    if let Some(choice) = choice {
        if let Some(delta) = choice.get("delta") {
            transform_delta(state, delta, output, max_tool_blocks)?;
            if is_stream_failed(state) {
                return Ok(());
            }
        }
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            state.finish_reason = Some(reason.to_owned());
        }
        // vLLM reports the matched stop string in a choice-level `stop_reason`;
        // only a client-provided sequence may be reported back as one.
        if let Some(matched) = choice.get("stop_reason").and_then(Value::as_str)
            && state
                .stop_sequences
                .as_ref()
                .is_some_and(|sequences| sequences.iter().any(|sequence| sequence == matched))
        {
            state.stop_sequence = Some(matched.to_owned());
        }
    }

    Ok(())
}

/// Terminate the stream with the error object the backend sent in place of a
/// chunk.
///
/// The provider message reaches the client, as it does on the non-streaming
/// path. Only the mapped category is logged, because provider messages echo
/// request content.
fn reject_upstream_error(state: &mut StreamState, error: &Value, output: &mut Vec<u8>) {
    let error_type = upstream_error_type(error);
    warn!(
        error_type = error_type.as_str(),
        "upstream Chat Completions stream sent an error object"
    );
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("upstream request failed");
    let body = crate::anthropic::wire::error_body(error_type, message, None);
    output.extend_from_slice(b"event: error\ndata: ");
    output.extend_from_slice(&body);
    output.extend_from_slice(b"\n\n");
    mark_stream_failed(state);
}

/// Map an upstream error object to the nearest pinned Anthropic category.
///
/// Backends either name a category in `type` or report the HTTP status in
/// `code`. A `code` outside the HTTP error range 400–599 is a
/// provider-specific code such as 1001, not a status, and falls back with
/// everything else to `api_error`.
fn upstream_error_type(error: &Value) -> crate::anthropic::wire::ErrorType {
    use crate::anthropic::wire::ErrorType;

    error
        .get("type")
        .and_then(Value::as_str)
        .and_then(ErrorType::parse)
        .or_else(|| {
            error
                .get("code")
                .and_then(Value::as_u64)
                .and_then(|code| u16::try_from(code).ok())
                .filter(|code| (400..=599).contains(code))
                .map(ErrorType::from_status)
        })
        .unwrap_or(ErrorType::Api)
}

/// Terminate when a valid Chat chunk carries output Anthropic cannot represent.
fn reject_untranslatable_choice(state: &mut StreamState, choice: &Value, output: &mut Vec<u8>) -> bool {
    let has_refusal = choice
        .get("delta")
        .and_then(|delta| delta.get("refusal"))
        .is_some_and(|refusal| !refusal.is_null());
    let was_content_filtered = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .is_some_and(|reason| reason == "content_filter");

    if !has_refusal && !was_content_filtered {
        return false;
    }

    debug!(
        has_refusal,
        was_content_filtered, "untranslatable upstream streaming outcome"
    );
    emit_api_error_event(
        output,
        "upstream response could not be transformed. Ask your platform administrator to check whether the Chat Completions backend returns valid streaming choices and tool calls.",
    );
    mark_stream_failed(state);
    true
}

/// Retain typed token usage from a chunk.
///
/// Each usage object replaces the input-side counts as a unit: a cache
/// detail is only retained alongside the prompt count it arrived with, so a
/// later usage object without `prompt_tokens_details` resets the cache count
/// instead of mixing chunks' counts.
fn extract_usage_tokens(state: &mut StreamState, chunk: &Value) {
    if let Some(usage) = chunk.get("usage") {
        if let Some(ot) = usage.get("completion_tokens").and_then(Value::as_u64) {
            state.output_tokens = ot;
        }
        if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_u64) {
            state.input_tokens = Some(pt);
            state.cache = CacheTokens::from_usage(usage);
        }
    }
}

/// Emit the initial `message_start` event and mark the stream as started.
fn emit_message_start(state: &mut StreamState, chunk: &Value, output: &mut Vec<u8>) {
    let model = chunk.get("model").and_then(Value::as_str).unwrap_or("");
    let usage = message_start_usage(state);

    emit_event(
        output,
        "message_start",
        &serde_json::json!({
            "type": "message_start",
            "message": {
                "id": format!("msg_{:016x}", generate_timestamp_id()),
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "stop_details": null,
                "usage": usage,
                "container": null
            }
        }),
    );
    state.start_cache = state.cache;
    state.progress = StreamProgress::Started;
}

/// Extract the first choice from a Chat Completions streaming chunk.
///
/// Anthropic's response format is structurally single-choice, so only
/// `choices[0]` can be mapped.
fn extract_first_choice(chunk: &Value) -> Option<&Value> {
    chunk.get("choices").and_then(Value::as_array).and_then(|c| c.first())
}

/// Generate a timestamp-based identifier for message IDs.
fn generate_timestamp_id() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
        & 0xFFFF_FFFF_FFFF_FFFF_u128
}

// -----------------------------------------------------------------------------
// Delta Transformation
// -----------------------------------------------------------------------------

/// Transform a delta object from a streaming chunk.
fn transform_delta(
    state: &mut StreamState,
    delta: &Value,
    output: &mut Vec<u8>,
    max_tool_blocks: usize,
) -> Result<(), FilterError> {
    transform_reasoning_delta(state, delta, output);

    if let Some(content) = delta
        .get("content")
        .and_then(Value::as_str)
        .filter(|content| !content.is_empty())
    {
        close_thinking_block_if_open(state, output);
        emit_text_delta(state, content, output);
    }

    if let Some(Value::Array(tool_calls)) = delta.get("tool_calls") {
        close_thinking_block_if_open(state, output);
        close_text_block_if_open(state, output);
        for tc in tool_calls {
            transform_tool_delta(state, tc, output, max_tool_blocks)?;
            if is_stream_failed(state) {
                break;
            }
        }
    }

    Ok(())
}

/// Emit a text content delta, opening a new block if needed.
fn emit_text_delta(state: &mut StreamState, content: &str, output: &mut Vec<u8>) {
    if !is_text_block_open(state) {
        let idx = get_block_index(state);
        let content_block = ContentBlock::text("");
        emit_event(
            output,
            "content_block_start",
            &serde_json::json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": content_block
            }),
        );
        state.text_open = true;
    }

    let idx = get_block_index(state);
    emit_event(
        output,
        "content_block_delta",
        &serde_json::json!({
            "type": "content_block_delta",
            "index": idx,
            "delta": {"type": "text_delta", "text": content}
        }),
    );
}

// -----------------------------------------------------------------------------
// Tool Delta Transformation
// -----------------------------------------------------------------------------

/// Transform one delta's reasoning field, if any.
///
/// A malformed reasoning field is an upstream outcome Anthropic's schema
/// cannot represent, the same treatment a refusal gets: the stream fails
/// closed instead of completing without the reasoning.
fn transform_reasoning_delta(state: &mut StreamState, delta: &Value, output: &mut Vec<u8>) {
    match delta_reasoning(delta) {
        ReasoningDelta::Absent => {},
        ReasoningDelta::Text(reasoning) => {
            close_open_tool_blocks(state, output);
            close_text_block_if_open(state, output);
            emit_thinking_delta(state, reasoning, output);
        },
        ReasoningDelta::Malformed => {
            emit_api_error_event(
                output,
                "upstream response could not be transformed: malformed reasoning content. Ask your platform administrator to check whether the Chat Completions backend returns valid reasoning output.",
            );
            mark_stream_failed(state);
        },
    }
}

/// Transform a tool call delta into Anthropic content block events.
fn transform_tool_delta(
    state: &mut StreamState,
    tc: &Value,
    output: &mut Vec<u8>,
    max_tool_blocks: usize,
) -> Result<(), FilterError> {
    let tool_call_key = tool_call_key(tc);

    if !is_tool_block_open(state, &tool_call_key)
        && !emit_tool_block_start(state, &tool_call_key, tc, output, max_tool_blocks)?
    {
        return Ok(());
    }

    emit_tool_arguments_delta(state, &tool_call_key, tc, output);

    Ok(())
}

/// Close any open text content block and advance the block index.
fn close_text_block_if_open(state: &mut StreamState, output: &mut Vec<u8>) {
    if !is_text_block_open(state) {
        return;
    }

    let idx = get_block_index(state);
    emit_event(
        output,
        "content_block_stop",
        &serde_json::json!({"type": "content_block_stop", "index": idx}),
    );
    increment_block_index(state);
    state.text_open = false;
}

/// Return the stable key used to associate OpenAI tool-call deltas.
fn tool_call_key(tc: &Value) -> String {
    tc.get("index")
        .and_then(Value::as_u64)
        .map_or_else(|| "legacy".to_owned(), |idx| idx.to_string())
}

/// Emit a `content_block_start` for a tool-use block.
///
/// # Errors
///
/// Fails closed with a [`FilterError`] before opening the
/// `max_tool_blocks + 1`th block, bounding the per-response tool-call
/// state that would otherwise grow with every unique upstream index.
fn emit_tool_block_start(
    state: &mut StreamState,
    tool_call_key: &str,
    tc: &Value,
    output: &mut Vec<u8>,
    max_tool_blocks: usize,
) -> Result<bool, FilterError> {
    let opened = get_tool_block_count(state);
    if opened >= max_tool_blocks {
        return Err(format!(
            "Upstream streaming tool call count exceeds the limit set by the platform administrator (maximum {max_tool_blocks}). Ask your platform administrator to increase the streaming tool-call limit."
        )
        .into());
    }

    let idx = get_block_index(state);
    let Some((id, name)) = extract_or_fail_tool_call(state, tc, output) else {
        return Ok(false);
    };
    let content_block = ContentBlock::tool_use(id, serde_json::Map::new(), name);

    emit_event(
        output,
        "content_block_start",
        &serde_json::json!({
            "type": "content_block_start",
            "index": idx,
            "content_block": content_block
        }),
    );
    set_tool_block_index(state, tool_call_key, idx);
    set_tool_block_open(state, tool_call_key, true);
    increment_block_index(state);
    state.tool_count = opened + 1;

    Ok(true)
}

/// Validate an upstream tool call or terminate the client-visible stream.
fn extract_or_fail_tool_call<'a>(
    state: &mut StreamState,
    tc: &'a Value,
    output: &mut Vec<u8>,
) -> Option<(&'a str, &'a str)> {
    match extract_tool_id_and_name(tc) {
        Ok(fields) => Some(fields),
        Err(error) => {
            debug!(%error, "invalid upstream streaming tool call");
            emit_api_error_event(
                output,
                "upstream response could not be transformed. Ask your platform administrator to check whether the Chat Completions backend returns valid streaming choices and tool calls.",
            );
            mark_stream_failed(state);
            None
        },
    }
}

/// Discard parser state and suppress every event after a terminal stream error.
fn mark_stream_failed(state: &mut StreamState) {
    *state = StreamState {
        progress: StreamProgress::Failed,
        ..StreamState::default()
    };
}

/// Extract and validate the tool-call ID and function name from an OpenAI tool-call delta.
fn extract_tool_id_and_name(tc: &Value) -> Result<(&str, &str), FilterError> {
    let id = tc
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            FilterError::from(
                "anthropic_messages_to_chat_completions_stream: tool call missing required non-empty `id`",
            )
        })?;
    if !crate::anthropic::wire::is_valid_tool_use_id(id) {
        return Err(FilterError::from(
            "anthropic_messages_to_chat_completions_stream: tool call `id` must match ^[a-zA-Z0-9_-]+$",
        ));
    }
    let name = tc
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            FilterError::from(
                "anthropic_messages_to_chat_completions_stream: tool call missing required non-empty function `name`",
            )
        })?;
    Ok((id, name))
}

/// Emit an `input_json_delta` if the tool call has non-empty arguments.
fn emit_tool_arguments_delta(state: &StreamState, tool_call_key: &str, tc: &Value, output: &mut Vec<u8>) {
    let Some(args) = tc
        .get("function")
        .and_then(|f| f.get("arguments"))
        .and_then(Value::as_str)
    else {
        return;
    };

    if args.is_empty() {
        return;
    }

    let idx = get_tool_block_index(state, tool_call_key).unwrap_or_else(|| get_block_index(state));
    emit_event(
        output,
        "content_block_delta",
        &serde_json::json!({
            "type": "content_block_delta",
            "index": idx,
            "delta": {"type": "input_json_delta", "partial_json": args}
        }),
    );
}

/// Close a specific open tool content block.
fn close_tool_block(state: &mut StreamState, tool_call_key: &str, output: &mut Vec<u8>) {
    if !is_tool_block_open(state, tool_call_key) {
        return;
    }

    let Some(idx) = get_tool_block_index(state, tool_call_key) else {
        return;
    };

    emit_event(
        output,
        "content_block_stop",
        &serde_json::json!({"type": "content_block_stop", "index": idx}),
    );
    set_tool_block_open(state, tool_call_key, false);
}

// -----------------------------------------------------------------------------
// Stream Completion
// -----------------------------------------------------------------------------

/// Emit final events when `[DONE]` is received.
///
/// If `[DONE]` arrives before any upstream chunk initialized the stream, a
/// `message_start` is synthesized first so the terminal `message_delta` and
/// `message_stop` never appear without the required opening event, yielding a
/// structurally valid (empty) Anthropic stream instead of a malformed one.
fn emit_done(state: &mut StreamState, output: &mut Vec<u8>) {
    if is_stream_failed(state) {
        return;
    }

    let started = matches!(state.progress, StreamProgress::Started);
    if !started {
        emit_message_start(state, &Value::Null, output);
    }

    emit_final_block_stop(state, output);
    emit_message_delta(state, output);
    emit_event(output, "message_stop", &serde_json::json!({"type": "message_stop"}));
    state.progress = StreamProgress::Completed;
    debug!("streaming transformation complete");
}

/// Close any open content block at end of stream.
fn emit_final_block_stop(state: &mut StreamState, output: &mut Vec<u8>) {
    if is_thinking_block_open(state) {
        close_thinking_block_if_open(state, output);
    }
    if is_text_block_open(state) {
        close_text_block_if_open(state, output);
    }
    for (_, tool_call_key) in open_tool_blocks(state) {
        close_tool_block(state, &tool_call_key, output);
    }
}

/// Emit the `message_delta` event with stop reason and usage.
fn emit_message_delta(state: &StreamState, output: &mut Vec<u8>) {
    let stop_sequence = state.stop_sequence.as_ref();
    let has_tool_use = get_tool_block_count(state) > 0;
    let stop_reason = match state.finish_reason.as_deref() {
        Some("stop") if stop_sequence.is_some() => "stop_sequence",
        Some("stop") if has_tool_use => "tool_use",
        Some(reason) => map_stop_reason(reason),
        None => "end_turn",
    };

    let usage = collect_delta_usage(state);

    emit_event(
        output,
        "message_delta",
        &serde_json::json!({
            "type": "message_delta",
            "delta": {
                "container": null,
                "stop_details": null,
                "stop_reason": stop_reason,
                "stop_sequence": stop_sequence
            },
            "usage": usage
        }),
    );
}

/// Build terminal delta usage from the retained typed counts.
///
/// A cache count cleared by the final usage object is emitted as an explicit
/// zero rather than null (see [`CacheTokens::zero_cleared`]).
fn collect_delta_usage(state: &StreamState) -> MessageDeltaUsage {
    MessageDeltaUsage::new(
        state.output_tokens,
        non_cached_input_tokens(state.input_tokens, state.cache),
        state.cache.zero_cleared(state.start_cache),
    )
}

/// Build a schema-complete Anthropic `Message.usage` value for `message_start`.
///
/// The pinned Anthropic schema requires `input_tokens` and `output_tokens` as
/// non-nullable integers, so an unknown count has no representation other than
/// `0`. A prompt token count carried by the first upstream chunk is reported
/// here — with the same non-cached semantics as the terminal delta — instead
/// of asserting a false zero; usage arriving in later chunks, even before the
/// first text delta, can only surface in the final `message_delta` because the
/// opening event has already been emitted. `output_tokens` stays `0`: the
/// authoritative output count arrives in the final `message_delta` usage.
fn message_start_usage(state: &StreamState) -> MessageUsage {
    MessageUsage::new(
        non_cached_input_tokens(state.input_tokens, state.cache).unwrap_or(0),
        0,
        state.cache,
    )
}

/// Map `OpenAI` finish reasons to Anthropic stop reasons.
fn map_stop_reason(reason: &str) -> &str {
    match reason {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Check whether a text content block is currently open.
fn is_text_block_open(state: &StreamState) -> bool {
    state.text_open
}

/// What one upstream delta's reasoning field carries.
enum ReasoningDelta<'a> {
    /// No reasoning field, or an empty string: nothing to emit.
    Absent,
    /// Reasoning text to surface.
    Text(&'a str),
    /// A reasoning field that is neither null nor a string. The finite path
    /// rejects the same shape, so the stream must not silently drop it.
    Malformed,
}

/// Read one upstream delta's reasoning field.
///
/// The field list is shared with the finite translator
/// ([`REASONING_FIELDS`](crate::anthropic::messages_to_chat_completions::response::REASONING_FIELDS))
/// so the two paths cannot drift when an alias is added: vLLM prefers
/// `reasoning` and keeps `reasoning_content` as a deprecated alias, and other
/// backends emit only `reasoning_content`.
fn delta_reasoning(delta: &Value) -> ReasoningDelta<'_> {
    for field in crate::anthropic::messages_to_chat_completions::response::REASONING_FIELDS {
        let Some(value) = delta.get(field) else {
            continue;
        };
        if value.is_null() {
            continue;
        }
        // An empty string falls through to the next alias, like the finite
        // path's field preference does.
        if let Some(reasoning) = value.as_str() {
            if !reasoning.is_empty() {
                return ReasoningDelta::Text(reasoning);
            }
        } else {
            return ReasoningDelta::Malformed;
        }
    }
    ReasoningDelta::Absent
}

/// Close every open tool block, in block order, before other content opens.
///
/// Interleaved thinking arrives after a tool call's arguments; Anthropic
/// permits one open block at a time, so the tool closes first and the
/// thinking follows it.
fn close_open_tool_blocks(state: &mut StreamState, output: &mut Vec<u8>) {
    for (_, tool_call_key) in open_tool_blocks(state) {
        close_tool_block(state, &tool_call_key, output);
    }
}

/// Whether the current thinking block needs closing.
fn is_thinking_block_open(state: &StreamState) -> bool {
    state.thinking_open
}

/// Emit a thinking content delta, opening a new block if needed.
///
/// Mirrors Anthropic's extended-thinking event sequence: the block opens as
/// an empty thinking block, deltas append reasoning, and closing emits an
/// empty `signature_delta` — the upstream Chat Completions protocol has no
/// signature to carry, so the block cannot be replayed to a native Anthropic
/// API, but the reasoning itself is preserved.
fn emit_thinking_delta(state: &mut StreamState, reasoning: &str, output: &mut Vec<u8>) {
    if !is_thinking_block_open(state) {
        let idx = get_block_index(state);
        let content_block = ContentBlock::thinking("");
        emit_event(
            output,
            "content_block_start",
            &serde_json::json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": content_block
            }),
        );
        state.thinking_open = true;
    }

    let idx = get_block_index(state);
    emit_event(
        output,
        "content_block_delta",
        &serde_json::json!({
            "type": "content_block_delta",
            "index": idx,
            "delta": {"type": "thinking_delta", "thinking": reasoning}
        }),
    );
}

/// Close the open thinking block, emitting the empty signature delta.
fn close_thinking_block_if_open(state: &mut StreamState, output: &mut Vec<u8>) {
    if !is_thinking_block_open(state) {
        return;
    }

    let idx = get_block_index(state);
    emit_event(
        output,
        "content_block_delta",
        &serde_json::json!({
            "type": "content_block_delta",
            "index": idx,
            "delta": {"type": "signature_delta", "signature": ""}
        }),
    );
    emit_event(
        output,
        "content_block_stop",
        &serde_json::json!({"type": "content_block_stop", "index": idx}),
    );
    increment_block_index(state);
    state.thinking_open = false;
}

/// Get the current block index.
fn get_block_index(state: &StreamState) -> u32 {
    state.block_index
}

/// Increment the block index.
fn increment_block_index(state: &mut StreamState) {
    let current = get_block_index(state);
    state.block_index = current + 1;
}

/// Return how many tool-call content blocks have opened this response.
fn get_tool_block_count(state: &StreamState) -> usize {
    state.tool_count
}

/// Record the block index assigned to a tool call.
fn set_tool_block_index(state: &mut StreamState, key: &str, idx: u32) {
    state.tools.entry(key.to_owned()).or_default().0 = idx;
}

/// Return the Anthropic index assigned to a tool call.
fn get_tool_block_index(state: &StreamState, key: &str) -> Option<u32> {
    state.tools.get(key).map(|block| block.0)
}

/// Update the open flag of an existing tool block.
fn set_tool_block_open(state: &mut StreamState, key: &str, open: bool) {
    if let Some(block) = state.tools.get_mut(key) {
        block.1 = open;
    }
}

/// Whether an existing tool block is open.
fn is_tool_block_open(state: &StreamState, key: &str) -> bool {
    state.tools.get(key).is_some_and(|block| block.1)
}

/// Return open blocks in Anthropic index order.
fn open_tool_blocks(state: &StreamState) -> Vec<(u32, String)> {
    let mut blocks = state
        .tools
        .iter()
        .filter(|(_, block)| block.1)
        .map(|(key, block)| (block.0, key.to_owned()))
        .collect::<Vec<_>>();
    blocks.sort_by_key(|(idx, _)| *idx);
    blocks
}

/// Write a single SSE event to the output buffer.
///
/// Capacity is not reserved per event: a guessed JSON size would force a
/// realloc on later events in the same chunk once spare capacity drops
/// below that guess.
///
/// If JSON serialization fails after a partial write, the payload is
/// truncated so `data:` is empty, matching `to_string().unwrap_or_default()`.
fn emit_event(output: &mut Vec<u8>, event_type: &str, data: &Value) {
    output.extend_from_slice(b"event: ");
    output.extend_from_slice(event_type.as_bytes());
    output.extend_from_slice(b"\ndata: ");
    let json_start = output.len();
    if serde_json::to_writer(&mut *output, data).is_err() {
        output.truncate(json_start);
    }
    output.extend_from_slice(b"\n\n");
}

/// Emit an `event: error` SSE frame with an Anthropic API error body.
fn emit_api_error_event(output: &mut Vec<u8>, message: &str) {
    let body = crate::anthropic::wire::error_body(crate::anthropic::wire::ErrorType::Api, message, None);
    output.extend_from_slice(b"event: error\ndata: ");
    output.extend_from_slice(&body);
    output.extend_from_slice(b"\n\n");
}

/// Emit a terminal error when the upstream stream closes without a `[DONE]`
/// sentinel. Distinguishes between a stream that delivered content (truncated)
/// and one that never started.
fn emit_missing_done_error(state: &mut StreamState, output: &mut Vec<u8>) {
    let message = if matches!(state.progress, StreamProgress::Started) {
        "upstream stream ended without a terminal event. Ask your platform administrator to verify that the upstream is configured for Chat Completions-format streaming"
    } else {
        "upstream stream ended before delivering any content. Ask your platform administrator to verify that the upstream is configured for Chat Completions-format streaming"
    };
    debug!("upstream stream closed without terminal event");
    emit_api_error_event(output, message);
    mark_stream_failed(state);
}

/// Normalize SSE line endings: `\r\n` → `\n`, standalone `\r` → `\n`.
///
/// LF-only input is returned borrowed.
fn normalize_line_endings(s: &str) -> Cow<'_, str> {
    if s.contains('\r') {
        Cow::Owned(s.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        Cow::Borrowed(s)
    }
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::panic, clippy::unwrap_used, reason = "tests")]
mod tests {
    use std::borrow::Cow;

    use super::*;
    use crate::RecordAiMetadata as _;

    #[test]
    fn empty_chunk_preserves_emitted_cr_marker() {
        let mut buffer = EventBuffer {
            emitted_cr: true,
            ..EventBuffer::default()
        };
        assert_eq!(
            buffer.skip_split_lf(""),
            "",
            "empty chunks leave the wire boundary unresolved"
        );
        assert!(buffer.emitted_cr, "retain the marker until a wire byte arrives");
        assert_eq!(buffer.skip_split_lf("\n"), "", "consume the matching LF");
        assert!(!buffer.emitted_cr, "consume only one LF after an emitted CR");
    }

    #[tokio::test]
    async fn emitted_bare_cr_consumes_split_lf_at_partial_limit() {
        let (filter, mut ctx) = make_filter_and_context_from_yaml("max_partial_event_bytes: 9");
        let mut outputs = Vec::new();
        for chunk in ["data: {}\r", "\r", "", "\ndata: {}\r", "\r\n"] {
            let mut body = Some(Bytes::copy_from_slice(chunk.as_bytes()));
            drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
            outputs.push(String::from_utf8(body.unwrap().to_vec()).unwrap());
        }
        assert!(
            outputs.get(1).unwrap().contains("message_start"),
            "emit the first event before EOF"
        );
        assert!(
            outputs.get(3).unwrap().is_empty(),
            "the split LF must not dispatch an extra event"
        );
        let state = ctx.get_filter_state::<StreamState>().unwrap();
        assert!(
            state.buffer.text.is_empty(),
            "both completed events leave no partial text"
        );
        assert!(!state.buffer.pending_cr, "the final CRLF is complete");
    }

    #[test]
    fn complete_comment_event_borrows_incoming_chunk() {
        let chunk = format!(":{}\n\n", "x".repeat(64 * 1024));
        let mut state = StreamState::default();
        let allocations = allocation_counter::measure(|| {
            let output = process_sse_chunk(&mut state, &chunk, false, 1024, 10).unwrap();
            assert!(output.is_empty(), "comments do not emit translated events");
        });
        assert_eq!(
            allocations.bytes_total, 0,
            "complete LF events must not copy incoming text"
        );
    }

    #[tokio::test]
    async fn split_bare_cr_pair_emits_before_eof_at_partial_limit() {
        for limit in [9, 1024] {
            let (filter, mut ctx) = make_filter_and_context_from_yaml(&format!("max_partial_event_bytes: {limit}"));
            let mut first = Some(Bytes::from_static(b"data: {}\r"));
            drop(filter.on_response_body(&mut ctx, &mut first, false).await.unwrap());
            assert!(first.unwrap().is_empty(), "single trailing CR remains deferred");
            let mut second = Some(Bytes::from_static(b"\r"));
            drop(filter.on_response_body(&mut ctx, &mut second, false).await.unwrap());
            assert!(
                String::from_utf8(second.unwrap().to_vec())
                    .unwrap()
                    .contains("message_start"),
                "the second bare CR must emit the completed event before EOF at limit {limit}"
            );
            assert!(
                state_mut(&mut ctx).buffer.text.is_empty(),
                "completed event must not count toward the partial limit"
            );
        }
    }

    #[tokio::test]
    async fn fragmented_limit_error_releases_instance_state() {
        let (filter, mut ctx) = make_filter_and_context_from_yaml("max_partial_event_bytes: 8");
        for _ in 0..8 {
            let mut body = Some(Bytes::from_static(b"x"));
            drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        }
        let mut body = Some(Bytes::from_static(b"x"));
        assert!(filter.on_response_body(&mut ctx, &mut body, false).await.is_err());
        assert!(ctx.get_filter_state::<StreamState>().is_none());
    }

    #[tokio::test]
    async fn transport_eof_releases_working_state() {
        let (filter, mut ctx) = make_filter_and_context();
        let mut body = Some(Bytes::from_static(b"data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut body, true).await.unwrap());
        assert!(ctx.get_filter_state::<StreamState>().is_none());
    }

    #[tokio::test]
    async fn eof_without_done_after_content_emits_error() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk =
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let mut body2 = Some(Bytes::new());
        drop(filter.on_response_body(&mut ctx, &mut body2, true).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("event: error"),
            "EOF without [DONE] after content should emit error event: {out}"
        );
        assert!(
            out.contains("upstream stream ended without a terminal event"),
            "error message should indicate missing terminal event: {out}"
        );
        assert!(
            !out.contains("message_stop"),
            "no message_stop should follow the error: {out}"
        );
    }

    #[tokio::test]
    async fn eof_without_done_before_content_emits_error() {
        let (filter, mut ctx) = make_filter_and_context();

        let mut body: Option<Bytes> = None;
        drop(filter.on_response_body(&mut ctx, &mut body, true).await.unwrap());

        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("event: error"),
            "EOF without [DONE] before content should emit error event: {out}"
        );
        assert!(
            out.contains("upstream stream ended before delivering any content"),
            "error message should indicate no content delivered: {out}"
        );
    }

    #[tokio::test]
    async fn eof_with_done_unchanged() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let done = "data: [DONE]\n\n";
        let mut body2 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body2, true).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("message_stop"),
            "normal [DONE] at EOF should still emit message_stop: {out}"
        );
        assert!(
            !out.contains("event: error"),
            "normal [DONE] at EOF should not emit error: {out}"
        );
    }

    #[tokio::test]
    async fn eof_without_done_releases_state() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk =
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let mut body2 = Some(Bytes::new());
        drop(filter.on_response_body(&mut ctx, &mut body2, true).await.unwrap());

        assert!(
            ctx.get_filter_state::<StreamState>().is_none(),
            "state should be released after EOF without [DONE]"
        );
    }

    #[tokio::test]
    async fn eof_without_done_after_error_does_not_double_emit() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"refusal\":\"blocked\"},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let out1 = String::from_utf8(body1.unwrap().to_vec()).unwrap();
        assert!(out1.contains("event: error"), "refusal should emit error: {out1}");

        let mut body2 = Some(Bytes::new());
        drop(filter.on_response_body(&mut ctx, &mut body2, true).await.unwrap());

        assert_eq!(
            body2,
            Some(Bytes::new()),
            "EOF after a stream error must not emit a second error"
        );
    }

    #[tokio::test]
    async fn eof_without_done_none_body() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk =
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let mut body2: Option<Bytes> = None;
        drop(filter.on_response_body(&mut ctx, &mut body2, true).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("event: error"),
            "EOF with None body should still emit error: {out}"
        );
        assert!(
            out.contains("upstream stream ended without a terminal event"),
            "error message should indicate missing terminal event: {out}"
        );
    }

    #[tokio::test]
    async fn post_done_data_in_same_chunk_suppressed() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk = concat!(
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
            "data: {\"id\":\"c2\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"extra\"},\"index\":0}]}\n\n",
        );
        let mut body = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body, true).await.unwrap());

        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("message_stop"),
            "normal [DONE] should emit message_stop: {out}"
        );
        assert!(
            !out.contains("extra"),
            "data after [DONE] must not appear in output: {out}"
        );
        assert!(
            !out.contains("event: error"),
            "completed stream should not emit error: {out}"
        );
    }

    #[tokio::test]
    async fn post_done_data_in_next_chunk_suppressed() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = concat!(
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let chunk2 = "data: {\"id\":\"c2\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"extra\"},\"index\":0}]}\n\n";
        let mut body2 = Some(Bytes::from(chunk2));
        drop(filter.on_response_body(&mut ctx, &mut body2, true).await.unwrap());

        let out1 = String::from_utf8(body1.unwrap().to_vec()).unwrap();
        assert!(
            out1.contains("message_stop"),
            "normal [DONE] should emit message_stop: {out1}"
        );
        assert_eq!(
            body2,
            Some(Bytes::new()),
            "data after [DONE] in next chunk must be suppressed"
        );
    }

    #[tokio::test]
    async fn unterminated_done_treated_as_truncation() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk =
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        // [DONE] without terminating blank line — discarded per SSE spec.
        let mut body2 = Some(Bytes::from("data: [DONE]\n"));
        drop(filter.on_response_body(&mut ctx, &mut body2, true).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("event: error"),
            "unterminated [DONE] should be treated as truncation: {out}"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercise every byte split for each SSE line ending"
    )]
    async fn every_byte_boundary_preserves_utf8_and_line_endings() {
        let events = |bytes: &[u8]| {
            std::str::from_utf8(bytes)
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .map(|data| {
                    let mut value: Value = serde_json::from_str(data).unwrap();
                    if let Some(message) = value.get_mut("message").and_then(Value::as_object_mut) {
                        message.remove("id"); // Generated independently for each response.
                    }
                    value
                })
                .collect::<Vec<_>>()
        };
        for ending in ["\n", "\r\n", "\r"] {
            let event = format!(
                "data: {{\"id\":\"fixed\",\"choices\":[{{\"delta\":{{\"content\":\"é🌍\"}}}}]}}{ending}{ending}data: [DONE]{ending}{ending}"
            );
            let (filter, mut reference) = make_filter_and_context();
            let mut whole = Some(Bytes::copy_from_slice(event.as_bytes()));
            drop(filter.on_response_body(&mut reference, &mut whole, true).await.unwrap());
            for split in 0..=event.len() {
                let (filter, mut ctx) = make_filter_and_context();
                let mut first = Some(Bytes::copy_from_slice(event.as_bytes().get(..split).unwrap()));
                drop(filter.on_response_body(&mut ctx, &mut first, false).await.unwrap());
                let mut last = Some(Bytes::copy_from_slice(event.as_bytes().get(split..).unwrap()));
                drop(filter.on_response_body(&mut ctx, &mut last, true).await.unwrap());
                let actual = [first.unwrap().as_ref(), last.unwrap().as_ref()].concat();
                assert_eq!(
                    events(&actual),
                    events(whole.as_ref().unwrap().as_ref()),
                    "split {split}, ending {ending:?}"
                );
                assert!(ctx.get_filter_state::<StreamState>().is_none());
            }
        }
    }

    #[tokio::test]
    async fn leading_bom_preserves_text_at_every_byte_boundary() {
        for ending in ["\n", "\r\n", "\r"] {
            for prefix in ["", "\u{feff}"] {
                let wire = format!(
                    "{prefix}data: {{\"id\":\"fixed\",\"choices\":[{{\"delta\":{{\"content\":\"Firsté🌍\"}}}}]}}{ending}{ending}data: {{\"choices\":[{{\"delta\":{{\"content\":\" Second\"}}}}]}}{ending}{ending}data: [DONE]{ending}{ending}"
                );
                for split in 0..=wire.len() {
                    let events = translate_bom_chunks(&[
                        b"",
                        wire.as_bytes().get(..split).unwrap(),
                        b"",
                        wire.as_bytes().get(split..).unwrap(),
                    ])
                    .await;
                    let text: String = events
                        .iter()
                        .filter_map(|event| event.pointer("/delta/text").and_then(Value::as_str))
                        .collect();
                    assert_eq!(
                        text, "Firsté🌍 Second",
                        "prefix {prefix:?}, split {split}, ending {ending:?}"
                    );
                    assert_eq!(events.first().unwrap()["type"], "message_start");
                    assert_eq!(events.last().unwrap()["type"], "message_stop");
                }
            }
        }
    }

    #[tokio::test]
    async fn leading_bom_is_removed_only_once_at_stream_start() {
        let content = b"data: {\"choices\":[{\"delta\":{\"content\":\"First\"}}]}\n\n";
        let events = translate_bom_chunks(&[
            b"",
            b"\xef",
            b"",
            b"\xbb",
            b"\xbf",
            content,
            b"\xef\xbb\xbfdata: {\"choices\":[{\"delta\":{\"content\":\"lost\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"\u{feff} Second\"}}]}\n\n".as_bytes(),
            b"data: [DONE]\n\n",
        ])
        .await;
        let text: String = events
            .iter()
            .filter_map(|event| event.pointer("/delta/text").and_then(Value::as_str))
            .collect();
        assert_eq!(
            text, "First\u{feff} Second",
            "only the opening BOM is discarded; later fields and text stay literal"
        );

        let events = translate_bom_chunks(&[b"\xef\xbb\xbf\xef\xbb\xbf", content, b"data: [DONE]\n\n"]).await;
        assert!(
            events.iter().all(|event| event.pointer("/delta/text").is_none()),
            "a second consecutive BOM must remain part of the first field name"
        );
    }

    #[tokio::test]
    async fn leading_bom_text_is_delivered_before_upstream_completion() {
        let (filter, mut ctx) = make_filter_and_context();
        for prefix in [b"".as_slice(), b"\xef", b"", b"\xbb", b"\xbf"] {
            let mut body = Some(Bytes::copy_from_slice(prefix));
            drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
            assert!(body.unwrap().is_empty(), "a BOM alone emits no client events");
        }
        let mut body = Some(Bytes::from_static(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"First\"}}]}\n\n",
        ));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let output = std::str::from_utf8(body.as_ref().unwrap()).unwrap();
        assert_first_text_delta(output, "First");
        assert!(
            !output.contains("message_stop"),
            "content must arrive before completion"
        );

        let mut body = Some(Bytes::from_static(b"data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut body, true).await.unwrap());
        assert!(
            std::str::from_utf8(body.as_ref().unwrap())
                .unwrap()
                .contains("message_stop")
        );
        assert!(
            ctx.get_filter_state::<StreamState>().is_none(),
            "EOF releases the per-response BOM state"
        );
    }

    #[tokio::test]
    async fn leading_bom_does_not_consume_the_partial_event_budget() {
        let (filter, mut ctx) = make_filter_and_context_from_yaml("max_partial_event_bytes: 8");
        let mut body = Some(Bytes::from_static(b"\xef\xbb\xbfdata: {"));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        assert!(
            body.unwrap().is_empty(),
            "an incomplete event remains buffered within its limit"
        );

        let mut body = Some(Bytes::from_static(b"}\n\ndata: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut body, true).await.unwrap());
        assert!(
            std::str::from_utf8(body.as_ref().unwrap())
                .unwrap()
                .contains("message_stop")
        );
    }

    #[tokio::test]
    async fn leading_bom_state_is_isolated_per_filter_instance() {
        let (first_filter, mut ctx) = make_filter_and_context();
        let mut body = Some(Bytes::from_static(b"\xef"));
        drop(first_filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        assert!(body.unwrap().is_empty());

        let second_filter = make_filter();
        ctx.current_filter_id = Some(1);
        ctx.insert_filter_state(StreamState::default());
        let mut body = Some(Bytes::from_static(
            b"\xef\xbb\xbfdata: {\"choices\":[{\"delta\":{\"content\":\"Second\"}}]}\n\ndata: [DONE]\n\n",
        ));
        drop(second_filter.on_response_body(&mut ctx, &mut body, true).await.unwrap());
        let output = std::str::from_utf8(body.as_ref().unwrap()).unwrap();
        assert_first_text_delta(output, "Second");

        ctx.current_filter_id = Some(0);
        let mut body = Some(Bytes::from_static(
            b"\xbb\xbfdata: {\"choices\":[{\"delta\":{\"content\":\"First\"}}]}\n\ndata: [DONE]\n\n",
        ));
        drop(first_filter.on_response_body(&mut ctx, &mut body, true).await.unwrap());
        let output = std::str::from_utf8(body.as_ref().unwrap()).unwrap();
        assert_first_text_delta(output, "First");
        assert!(
            ctx.filter_state.is_empty(),
            "both instances release their independent stream state"
        );
    }

    #[tokio::test]
    async fn instances_keep_independent_partial_events() {
        let (filter, mut ctx) = make_filter_and_context();
        let mut partial = Some(Bytes::from_static(b"data: {\"choices\":"));
        drop(filter.on_response_body(&mut ctx, &mut partial, false).await.unwrap());
        let second_filter = make_filter();
        ctx.current_filter_id = Some(1);
        ctx.insert_filter_state(StreamState::default());
        let mut other = Some(Bytes::from_static(b"data: [DONE]\n\n"));
        drop(
            second_filter
                .on_response_body(&mut ctx, &mut other, true)
                .await
                .unwrap(),
        );
        assert!(ctx.get_filter_state::<StreamState>().is_none());
        ctx.current_filter_id = Some(0);
        let mut tail = Some(Bytes::from_static(b"[]}\n\ndata: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut tail, true).await.unwrap());
        assert!(
            String::from_utf8(tail.unwrap().to_vec())
                .unwrap()
                .contains("message_stop")
        );
        assert!(ctx.filter_state.is_empty());
    }

    #[test]
    #[expect(clippy::print_stderr, reason = "report the focused allocation measurement")]
    fn fragmented_large_event_allocation_measurement() {
        let input = format!(":{}", "x".repeat(256 * 1024));
        let chunks = input.as_bytes().chunks(128).collect::<Vec<_>>();
        let mut old = String::new();
        let baseline = allocation_counter::measure(|| {
            for chunk in &chunks {
                let combined = combine_chunk_with_leftover(Some(&old), std::str::from_utf8(chunk).unwrap());
                let normalized = normalize_line_endings(&combined);
                old = normalized
                    .rsplit_once("\n\n")
                    .map_or_else(|| normalized.as_ref(), |(_, tail)| tail)
                    .to_owned();
            }
        });
        let (_, mut ctx) = make_filter_and_context();
        let state = state_mut(&mut ctx);
        let incremental = allocation_counter::measure(|| {
            for chunk in &chunks {
                process_sse_chunk(state, std::str::from_utf8(chunk).unwrap(), false, 1024 * 1024, 10).unwrap();
            }
        });
        eprintln!(
            "fragmented 256KiB / 128B: baseline allocations={} bytes={}; incremental allocations={} bytes={}",
            baseline.count_total, baseline.bytes_total, incremental.count_total, incremental.bytes_total
        );
        assert!(incremental.bytes_total < baseline.bytes_total);
    }

    #[test]
    fn default_config_parses() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        let filter = AnthropicMessagesToChatCompletionsStreamFilter::from_config(&yaml).unwrap();

        assert_eq!(
            filter.name(),
            "anthropic_messages_to_chat_completions_stream",
            "filter name should match"
        );
    }

    #[tokio::test]
    async fn on_request_prevents_upstream_response_encoding() {
        let filter = make_filter();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.current_filter_id = Some(0);

        drop(filter.on_request(&mut ctx).await.unwrap());

        assert!(
            ctx.request_headers_to_remove.contains(&http::header::ACCEPT_ENCODING),
            "stream transformation requires an unencoded upstream representation"
        );
    }

    #[tokio::test]
    async fn incremental_text_chunks_transformed_immediately() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let out1 = String::from_utf8(body1.unwrap().to_vec()).unwrap();
        assert!(
            out1.contains("message_start"),
            "first chunk should emit message_start immediately"
        );

        let chunk2 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"index\":0}]}\n\n";
        let mut body2 = Some(Bytes::from(chunk2));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let out2 = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out2.contains("text_delta"),
            "second chunk should emit text_delta immediately"
        );
        assert!(out2.contains("Hello"), "text content should be forwarded immediately");
        let start = event_data(&out2, "content_block_start");
        assert_eq!(
            start.pointer("/content_block/citations"),
            Some(&Value::Null),
            "streaming text citations should be null"
        );
    }

    #[tokio::test]
    async fn reasoning_deltas_open_a_thinking_block() {
        let (filter, mut ctx) = make_filter_and_context();

        let role = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(role));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let reasoning = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"reasoning_content\":\"let me think\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(reasoning));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();

        let start = event_data(&out, "content_block_start");
        assert_pointer(&start, "/index", &Value::from(0_u64));
        assert_pointer(&start, "/content_block/type", &Value::String("thinking".into()));
        assert_pointer(&start, "/content_block/signature", &Value::String(String::new()));

        let delta = event_data(&out, "content_block_delta");
        assert_pointer(&delta, "/delta/type", &Value::String("thinking_delta".into()));
        assert_pointer(&delta, "/delta/thinking", &Value::String("let me think".into()));
    }

    #[tokio::test]
    async fn text_after_reasoning_closes_the_thinking_block_first() {
        let (filter, mut ctx) = make_filter_and_context();

        let reasoning = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"reasoning_content\":\"let me think\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(reasoning));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let text = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(text));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();

        let signature = event_data(&out, "content_block_delta");
        assert_pointer(&signature, "/delta/type", &Value::String("signature_delta".into()));
        assert_pointer(&signature, "/delta/signature", &Value::String(String::new()));
        assert!(
            out.contains("content_block_stop"),
            "the thinking block must close before text opens"
        );

        let text_start = event_data(&out, "content_block_start");
        assert_pointer(&text_start, "/index", &Value::from(1_u64));
        assert_pointer(&text_start, "/content_block/type", &Value::String("text".into()));
        assert!(out.contains("Hello"));
    }

    #[tokio::test]
    async fn an_empty_leading_content_chunk_does_not_preempt_the_thinking_block() {
        let (filter, mut ctx) = make_filter_and_context();

        // vLLM's usual first chunk carries an empty content string; it must
        // not open an empty text block ahead of the reasoning that follows.
        let first = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(first));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert!(
            !out.contains("content_block_start"),
            "an empty content string must not open a block: {out}"
        );

        let reasoning = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"reasoning_content\":\"let me think\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(reasoning));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();

        let start = event_data(&out, "content_block_start");
        assert_pointer(&start, "/index", &Value::from(0_u64));
        assert_pointer(&start, "/content_block/type", &Value::String("thinking".into()));
    }

    #[tokio::test]
    async fn reasoning_after_tool_calls_closes_the_tool_block_first() {
        let (filter, mut ctx) = make_filter_and_context();

        let tool_delta = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{}\"}}]},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(tool_delta));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let reasoning = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"reasoning_content\":\"between calls\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(reasoning));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();

        assert!(
            out.contains("content_block_stop"),
            "the open tool block must close before thinking opens: {out}"
        );
        let start = event_data(&out, "content_block_start");
        assert_pointer(&start, "/content_block/type", &Value::String("thinking".into()));
        assert_pointer(&start, "/index", &Value::from(1_u64));
    }

    #[tokio::test]
    async fn a_malformed_reasoning_delta_fails_the_stream_closed() {
        let (filter, mut ctx) = make_filter_and_context();

        let role = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(role));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let malformed = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"reasoning_content\":7},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(malformed));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();

        assert!(
            out.contains("error"),
            "a non-string reasoning delta must fail the stream: {out}"
        );
        assert!(
            is_stream_failed(state_mut(&mut ctx)),
            "the stream must be marked failed"
        );

        let mut done = Some(Bytes::from("data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut done, true).await.unwrap());
        let out = String::from_utf8(done.unwrap().to_vec()).unwrap();
        assert!(
            !out.contains("message_stop"),
            "a failed stream must not terminate as a success"
        );
    }

    #[tokio::test]
    async fn a_reasoning_only_stream_closes_the_thinking_block_at_done() {
        let (filter, mut ctx) = make_filter_and_context();

        let role = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(role));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let reasoning = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"reasoning\":\"only thinking\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(reasoning));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let reasoning_out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert!(
            reasoning_out.contains("thinking_delta"),
            "the reasoning field is read too: {reasoning_out}"
        );

        let mut done = Some(Bytes::from("data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut done, true).await.unwrap());
        let out = String::from_utf8(done.unwrap().to_vec()).unwrap();

        assert!(
            out.contains("signature_delta") && out.contains("content_block_stop"),
            "DONE must close the open thinking block: {out}"
        );
        assert!(out.contains("message_stop"), "the stream still terminates");
    }

    #[tokio::test]
    async fn partial_chunk_buffered_until_complete() {
        let (filter, mut ctx) = make_filter_and_context();

        let partial = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"";
        let mut body1 = Some(Bytes::from(partial));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let out1 = body1.unwrap();
        assert!(out1.is_empty(), "partial chunk should produce no output");

        let rest = "},\"index\":0}]}\n\n";
        let mut body2 = Some(Bytes::from(rest));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let out2 = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out2.contains("message_start"),
            "completed chunk should emit message_start"
        );
    }

    #[tokio::test]
    async fn done_emits_final_events() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let done = "data: [DONE]\n\n";
        let mut body2 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(out.contains("message_delta"), "DONE should emit message_delta");
        assert!(out.contains("message_stop"), "DONE should emit message_stop");
        assert!(out.contains("end_turn"), "stop reason should be end_turn");
    }

    #[tokio::test]
    #[expect(clippy::too_many_lines, reason = "covers all refusal/filter combinations")]
    async fn refusal_and_content_filter_emit_terminal_error() {
        for (description, delta, finish_reason) in [
            ("refusal", r#"{"role":"assistant","refusal":"blocked"}"#, "stop"),
            (
                "filtered refusal",
                r#"{"role":"assistant","refusal":"blocked"}"#,
                "content_filter",
            ),
            (
                "filtered content",
                r#"{"role":"assistant","content":"partial"}"#,
                "content_filter",
            ),
        ] {
            let (filter, mut ctx) = make_filter_and_context();
            let chunk = format!(
                "data: {{\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{{\"delta\":{delta},\"index\":0,\"finish_reason\":\"{finish_reason}\"}}]}}\n\n"
            );
            let mut body = Some(Bytes::from(chunk));
            drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

            let output = String::from_utf8(body.unwrap().to_vec()).unwrap();
            assert!(
                output.contains("event: error")
                    && output.contains(r#""type":"api_error""#)
                    && output.contains("upstream response could not be transformed"),
                "{description} should emit a terminal Anthropic error: {output}"
            );
            assert!(
                !output.contains("text_delta"),
                "{description} must not emit lossy content"
            );
            assert!(
                !output.contains("event: message_stop"),
                "{description} must terminate without message_stop: {output}"
            );

            let mut trailing_body = Some(Bytes::from_static(b"data: [DONE]\n\n"));
            drop(
                filter
                    .on_response_body(&mut ctx, &mut trailing_body, true)
                    .await
                    .unwrap(),
            );
            assert_eq!(
                trailing_body,
                Some(Bytes::new()),
                "{description} must suppress events after the terminal error"
            );
        }
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers every upstream error shape one stream passes through"
    )]
    #[expect(clippy::indexing_slicing, reason = "tests index known fixture shapes")]
    async fn mid_stream_error_object_emits_terminal_error() {
        for (description, error, expected_type, expected_message) in [
            (
                "named anthropic category",
                r#"{"message":"slow down","type":"rate_limit_error"}"#,
                "rate_limit_error",
                "slow down",
            ),
            (
                "status code only",
                r#"{"message":"bad request","type":"BadRequestError","code":400}"#,
                "invalid_request_error",
                "bad request",
            ),
            (
                "provider-specific code",
                r#"{"message":"vendor failure","code":1001}"#,
                "api_error",
                "vendor failure",
            ),
            (
                "unknown category",
                r#"{"message":"future failure","type":"some_future_error"}"#,
                "api_error",
                "future failure",
            ),
            ("empty object", "{}", "api_error", "upstream request failed"),
        ] {
            let (filter, mut ctx) = make_filter_and_context();
            let chunk = format!("data: {{\"error\":{error}}}\n\n");
            let mut body = Some(Bytes::from(chunk));
            drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

            let output = String::from_utf8(body.unwrap().to_vec()).unwrap();
            let event = event_data(&output, "error");
            assert_eq!(event["type"], "error", "{description}: {output}");
            assert_eq!(event["error"]["type"], expected_type, "{description}: {output}");
            assert_eq!(event["error"]["message"], expected_message, "{description}: {output}");
            assert!(!output.contains("event: message_start"), "{description}: {output}");
            assert!(!output.contains("event: message_stop"), "{description}: {output}");

            let mut trailing = Some(Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"late\"}}]}\n\ndata: [DONE]\n\n",
            ));
            drop(filter.on_response_body(&mut ctx, &mut trailing, true).await.unwrap());
            assert_eq!(
                trailing,
                Some(Bytes::new()),
                "{description} must suppress events after the terminal error"
            );
        }
    }

    #[tokio::test]
    async fn mid_stream_error_message_is_not_logged() {
        let marker = "marker-7f3a-secret-prompt";
        let chunk = format!("data: {{\"error\":{{\"message\":\"{marker}\",\"type\":\"server_error\"}}}}\n\n");
        let (filter, mut ctx) = make_filter_and_context();
        let mut body = Some(Bytes::from(chunk));
        let (action, logs) =
            crate::test_utils::capture_log_output_async(filter.on_response_body(&mut ctx, &mut body, false)).await;
        drop(action.unwrap());
        let output = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert!(
            output.contains(marker),
            "the client still receives the upstream message"
        );
        assert!(
            logs.contains(r#"error_type="api_error""#),
            "the mapped category is logged: {logs}"
        );
        assert!(!logs.contains(marker), "provider error text must not be logged: {logs}");
    }

    #[tokio::test]
    async fn late_error_object_after_content_terminates_open_message() {
        let (filter, mut ctx) = make_filter_and_context();

        let content = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"partial\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from_static(content.as_bytes()));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let first = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert!(first.contains("message_start"), "{first}");

        let error = "data: {\"error\":{\"message\":\"connection reset\",\"type\":\"server_error\"}}\n\n";
        let mut body = Some(Bytes::from_static(error.as_bytes()));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let second = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert!(second.contains("event: error"), "{second}");
        assert!(!second.contains("message_stop"), "{second}");
    }

    #[tokio::test]
    async fn message_start_usage_matches_anthropic_schema() {
        let (filter, mut ctx) = make_filter_and_context();

        // No usage in the first chunk: the pinned Anthropic schema requires
        // `input_tokens` and `output_tokens` as non-nullable integers, so `0`
        // is the only schema-valid value for an unknown count.
        let chunk = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        let event = event_data(&out, "message_start");
        let message = event.get("message").unwrap();
        let usage = message.get("usage").unwrap();

        assert_null_fields(message, &["stop_details", "container"], "message_start");
        assert_null_fields(
            usage,
            &[
                "cache_creation",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
                "inference_geo",
                "output_tokens_details",
                "server_tool_use",
                "service_tier",
            ],
            "message_start usage",
        );
        assert_u64_field(usage, "input_tokens", 0, "message_start usage");
        assert_u64_field(usage, "output_tokens", 0, "message_start usage");
    }

    #[tokio::test]
    async fn message_start_reports_usage_from_first_chunk() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}],\"usage\":{\"prompt_tokens\":13,\"completion_tokens\":0,\"total_tokens\":13,\"prompt_tokens_details\":{\"cached_tokens\":5}}}\n\n";
        let mut body = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        let event = event_data(&out, "message_start");
        let usage = event.pointer("/message/usage").unwrap();
        assert_u64_field(usage, "input_tokens", 8, "message_start usage");
        assert_u64_field(usage, "cache_read_input_tokens", 5, "message_start usage");
        assert_u64_field(usage, "output_tokens", 0, "message_start usage");
    }

    #[tokio::test]
    async fn message_delta_prefers_final_usage_over_first_chunk() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}],\"usage\":{\"prompt_tokens\":13,\"completion_tokens\":0,\"total_tokens\":13}}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let chunk2 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n";
        let mut body2 = Some(Bytes::from(chunk2));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let final_usage = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[],\"usage\":{\"prompt_tokens\":14,\"completion_tokens\":2}}\n\n";
        let mut body3 = Some(Bytes::from(final_usage));
        drop(filter.on_response_body(&mut ctx, &mut body3, false).await.unwrap());

        let done = "data: [DONE]\n\n";
        let mut body4 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body4, false).await.unwrap());

        let out = String::from_utf8(body4.unwrap().to_vec()).unwrap();
        let event = event_data(&out, "message_delta");
        let usage = event.get("usage").unwrap();
        assert_u64_field(usage, "input_tokens", 14, "message_delta usage");
        assert_u64_field(usage, "output_tokens", 2, "message_delta usage");
    }

    #[tokio::test]
    async fn usage_after_first_chunk_waits_for_message_delta() {
        let (filter, mut ctx) = make_filter_and_context();

        // A role-only first chunk emits `message_start` immediately; prompt
        // usage arriving in a later chunk — even before the first text delta —
        // can only surface in the final `message_delta`.
        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let out1 = String::from_utf8(body1.unwrap().to_vec()).unwrap();
        let start = event_data(&out1, "message_start");
        let start_usage = start.pointer("/message/usage").unwrap();
        assert_u64_field(start_usage, "input_tokens", 0, "message_start usage");

        let chunk2 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[],\"usage\":{\"prompt_tokens\":13,\"completion_tokens\":0,\"total_tokens\":13}}\n\n";
        let mut body2 = Some(Bytes::from(chunk2));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let done = "data: [DONE]\n\n";
        let mut body3 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body3, false).await.unwrap());

        let out3 = String::from_utf8(body3.unwrap().to_vec()).unwrap();
        let delta = event_data(&out3, "message_delta");
        let delta_usage = delta.get("usage").unwrap();
        assert_u64_field(delta_usage, "input_tokens", 13, "message_delta usage");
    }

    #[tokio::test]
    async fn final_usage_without_cache_details_resets_cache_read() {
        let (filter, mut ctx) = make_filter_and_context();

        // The final usage object reports no cached tokens, so the opening
        // chunk's cache count must not be applied to its prompt count: usage
        // state is replaced per usage object, not merged field by field.
        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}],\"usage\":{\"prompt_tokens\":13,\"completion_tokens\":0,\"total_tokens\":13,\"prompt_tokens_details\":{\"cached_tokens\":5}}}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let out1 = String::from_utf8(body1.unwrap().to_vec()).unwrap();
        let start = event_data(&out1, "message_start");
        let start_usage = start.pointer("/message/usage").unwrap();
        assert_u64_field(start_usage, "input_tokens", 8, "message_start usage");
        assert_u64_field(start_usage, "cache_read_input_tokens", 5, "message_start usage");

        let chunk2 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":2,\"total_tokens\":22}}\n\n";
        let mut body2 = Some(Bytes::from(chunk2));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let done = "data: [DONE]\n\n";
        let mut body3 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body3, false).await.unwrap());

        let out3 = String::from_utf8(body3.unwrap().to_vec()).unwrap();
        let delta = event_data(&out3, "message_delta");
        let delta_usage = delta.get("usage").unwrap();
        assert_u64_field(delta_usage, "input_tokens", 20, "message_delta usage");
        assert_u64_field(delta_usage, "cache_read_input_tokens", 0, "message_delta usage");
    }

    #[tokio::test]
    async fn message_delta_reports_matched_stop_sequence() {
        let (filter, mut ctx) = make_filter_and_context();
        ctx.record_ai_metadata(
            crate::anthropic::messages_to_chat_completions::STOP_SEQUENCES_KEY,
            r#"[","]"#,
        );

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Count: 1\"},\"index\":0,\"finish_reason\":\"stop\",\"stop_reason\":\",\"}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());
        let mut body2 = Some(Bytes::from("data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        let event = event_data(&out, "message_delta");
        let delta = event.get("delta").unwrap();
        assert_eq!(
            delta.get("stop_reason").and_then(Value::as_str),
            Some("stop_sequence"),
            "matched stop → stop_sequence"
        );
        assert_eq!(
            delta.get("stop_sequence").and_then(Value::as_str),
            Some(","),
            "matched value is reported"
        );
    }

    #[tokio::test]
    async fn message_delta_preserves_long_matched_stop_sequence() {
        let (filter, mut ctx) = make_filter_and_context();
        let stop_sequence = "s".repeat(300);
        let client_stop_sequences = Arc::<[String]>::from(vec![stop_sequence.clone()]);
        ctx.extensions
            .insert(crate::anthropic::messages_to_chat_completions::ClientStopSequences(
                Arc::clone(&client_stop_sequences),
            ));
        let chunk = serde_json::json!({
            "id": "c1",
            "model": "gpt-4",
            "choices": [{
                "delta": {"content": "partial"},
                "index": 0,
                "finish_reason": "stop",
                "stop_reason": stop_sequence,
            }],
        });
        let mut body = Some(Bytes::from(format!("data: {chunk}\n\ndata: [DONE]\n\n")));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let stream_state = ctx.get_filter_state::<StreamState>().unwrap();
        assert!(
            Arc::ptr_eq(stream_state.stop_sequences.as_ref().unwrap(), &client_stop_sequences),
            "stream state should share the request extension allocation"
        );

        let out = std::str::from_utf8(body.as_deref().unwrap()).unwrap();
        let event = event_data(out, "message_delta");
        let delta = event.get("delta").unwrap();
        assert_stop_sequence_delta(delta, stop_sequence.as_str(), "long matched client stop");
    }

    #[tokio::test]
    async fn message_delta_ignores_stop_reason_outside_client_sequences() {
        let (filter, mut ctx) = make_filter_and_context();
        ctx.record_ai_metadata(
            crate::anthropic::messages_to_chat_completions::STOP_SEQUENCES_KEY,
            r#"[","]"#,
        );

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\",\"stop_reason\":\"</s>\"}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());
        let mut body2 = Some(Bytes::from("data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        let event = event_data(&out, "message_delta");
        let delta = event.get("delta").unwrap();
        assert_eq!(
            delta.get("stop_reason").and_then(Value::as_str),
            Some("end_turn"),
            "server-side stop → end_turn"
        );
        assert_null_fields(delta, &["stop_sequence"], "server-side stop");
    }

    #[tokio::test]
    async fn message_delta_usage_matches_anthropic_schema() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":15,\"completion_tokens\":7}}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let done = "data: [DONE]\n\n";
        let mut body2 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        let event = event_data(&out, "message_delta");
        let delta = event.get("delta").unwrap();
        let usage = event.get("usage").unwrap();

        assert_null_fields(delta, &["container", "stop_details", "stop_sequence"], "message_delta");
        assert_eq!(
            delta.get("stop_reason").and_then(Value::as_str),
            Some("end_turn"),
            "message_delta should include stop_reason"
        );
        assert_null_fields(
            usage,
            &[
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
                "output_tokens_details",
                "server_tool_use",
            ],
            "message_delta usage",
        );
        assert_u64_field(usage, "output_tokens", 7, "message_delta usage");
        assert_u64_field(usage, "input_tokens", 15, "message_delta usage");
    }

    #[tokio::test]
    async fn message_delta_usage_with_cached_tokens() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":80}}}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let done = "data: [DONE]\n\n";
        let mut body2 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        let event = event_data(&out, "message_delta");
        let usage = event.get("usage").unwrap();

        assert_u64_field(usage, "output_tokens", 5, "message_delta usage");
        assert_u64_field(
            usage,
            "input_tokens",
            20,
            "input_tokens should exclude cached (100 - 80)",
        );
        assert_u64_field(usage, "cache_read_input_tokens", 80, "message_delta usage");
    }

    #[tokio::test]
    async fn cache_write_tokens_map_to_cache_creation_on_start_and_delta() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":0,\"prompt_tokens_details\":{\"cached_tokens\":60,\"cache_write_tokens\":30}}}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let out1 = String::from_utf8(body1.unwrap().to_vec()).unwrap();
        let start = event_data(&out1, "message_start");
        let start_usage = start.pointer("/message/usage").unwrap();
        assert_u64_field(start_usage, "input_tokens", 10, "message_start usage");
        assert_u64_field(start_usage, "cache_read_input_tokens", 60, "message_start usage");
        assert_u64_field(start_usage, "cache_creation_input_tokens", 30, "message_start usage");

        let chunk2 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":60,\"cache_write_tokens\":30}}}\n\n";
        let mut body2 = Some(Bytes::from(chunk2));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());
        let mut body3 = Some(Bytes::from("data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut body3, false).await.unwrap());

        let out3 = String::from_utf8(body3.unwrap().to_vec()).unwrap();
        let delta = event_data(&out3, "message_delta");
        let usage = delta.get("usage").unwrap();
        assert_u64_field(usage, "input_tokens", 10, "message_delta usage");
        assert_u64_field(usage, "cache_read_input_tokens", 60, "message_delta usage");
        assert_u64_field(usage, "cache_creation_input_tokens", 30, "message_delta usage");
    }

    #[tokio::test]
    async fn cleared_cache_write_count_is_zeroed_in_delta() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}],\"usage\":{\"prompt_tokens\":13,\"completion_tokens\":0,\"prompt_tokens_details\":{\"cache_write_tokens\":5}}}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let chunk2 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":2}}\n\n";
        let mut body2 = Some(Bytes::from(chunk2));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());
        let mut body3 = Some(Bytes::from("data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut body3, false).await.unwrap());

        let out3 = String::from_utf8(body3.unwrap().to_vec()).unwrap();
        let delta = event_data(&out3, "message_delta");
        let usage = delta.get("usage").unwrap();
        assert_u64_field(usage, "input_tokens", 20, "message_delta usage");
        assert_u64_field(usage, "cache_creation_input_tokens", 0, "stale start count is cleared");
        assert_null_fields(usage, &["cache_read_input_tokens"], "never reported");
    }

    #[tokio::test]
    async fn message_delta_usage_without_usage_chunk() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let done = "data: [DONE]\n\n";
        let mut body2 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        let event = event_data(&out, "message_delta");
        let usage = event.get("usage").unwrap();

        assert_u64_field(usage, "output_tokens", 0, "no usage chunk means zero output_tokens");
        assert_null_fields(
            usage,
            &["input_tokens", "cache_read_input_tokens"],
            "no usage chunk means null input fields",
        );
    }

    #[tokio::test]
    async fn no_full_response_buffering() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunks = vec![
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}]}\n\n",
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"A\"},\"index\":0}]}\n\n",
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"B\"},\"index\":0}]}\n\n",
        ];

        let mut outputs_with_content = 0;
        for chunk in chunks {
            let mut body = Some(Bytes::from(chunk));
            drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
            if !body.unwrap().is_empty() {
                outputs_with_content += 1;
            }
        }

        assert!(
            outputs_with_content >= 3,
            "each chunk should produce output immediately, got {outputs_with_content}/3"
        );
    }

    #[tokio::test]
    async fn on_response_arms_when_streaming_request_and_sse_response() {
        let filter = make_filter();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.current_filter_id = Some(0);
        let mut resp = crate::test_utils::make_response();
        resp.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        ctx.response_header = Some(&mut resp);
        ctx.record_ai_metadata("anthropic_messages_request.stream", "true".to_owned());

        drop(filter.on_response(&mut ctx).await.unwrap());

        assert!(
            is_armed(&ctx),
            "filter should be armed when streaming request meets SSE response"
        );
        assert!(
            ctx.response_headers_modified,
            "response headers should be marked modified"
        );
    }

    #[tokio::test]
    async fn on_response_arms_with_charset_parameter() {
        let filter = make_filter();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.current_filter_id = Some(0);
        let mut resp = crate::test_utils::make_response();
        resp.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        ctx.response_header = Some(&mut resp);
        ctx.record_ai_metadata("anthropic_messages_to_chat_completions.streaming", "true".to_owned());

        drop(filter.on_response(&mut ctx).await.unwrap());

        assert!(
            is_armed(&ctx),
            "filter should arm even with charset parameter in Content-Type"
        );
    }

    #[tokio::test]
    async fn on_response_arms_with_mixed_case_content_type() {
        let filter = make_filter();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.current_filter_id = Some(0);
        let mut resp = crate::test_utils::make_response();
        resp.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("Text/Event-Stream"),
        );
        ctx.response_header = Some(&mut resp);
        ctx.record_ai_metadata("anthropic_messages_to_chat_completions.streaming", "true".to_owned());

        drop(filter.on_response(&mut ctx).await.unwrap());

        assert!(
            is_armed(&ctx),
            "filter should arm with case-insensitive Content-Type matching"
        );
    }

    #[tokio::test]
    async fn on_response_does_not_arm_for_non_streaming_request() {
        let filter = make_filter();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.current_filter_id = Some(0);
        let mut resp = crate::test_utils::make_response();
        resp.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        ctx.response_header = Some(&mut resp);

        drop(filter.on_response(&mut ctx).await.unwrap());

        assert!(!is_armed(&ctx), "filter should not arm without streaming metadata");
        assert!(
            !ctx.response_headers_modified,
            "response headers should not be modified for non-streaming request"
        );
    }

    #[tokio::test]
    async fn on_response_does_not_arm_for_non_sse_response() {
        let filter = make_filter();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.current_filter_id = Some(0);
        let mut resp = crate::test_utils::make_response();
        resp.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("application/json"),
        );
        ctx.response_header = Some(&mut resp);
        ctx.record_ai_metadata("anthropic_messages_to_chat_completions.streaming", "true".to_owned());

        drop(filter.on_response(&mut ctx).await.unwrap());

        let content_type = ctx
            .response_header
            .as_ref()
            .unwrap()
            .headers
            .get(http::header::CONTENT_TYPE);
        assert_eq!(
            content_type,
            Some(&http::HeaderValue::from_static("application/json")),
            "non-SSE response should preserve original content type"
        );
        assert!(!is_armed(&ctx), "filter should not arm for non-SSE response");
    }

    #[tokio::test]
    async fn encoded_sse_response_passes_through_unchanged() {
        let filter = make_filter();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.current_filter_id = Some(0);
        let mut resp = crate::test_utils::make_response();
        resp.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        resp.headers
            .insert(http::header::CONTENT_ENCODING, http::HeaderValue::from_static("gzip"));
        ctx.response_header = Some(&mut resp);
        ctx.record_ai_metadata("anthropic_messages_to_chat_completions.streaming", "true".to_owned());

        drop(filter.on_response(&mut ctx).await.unwrap());

        assert!(!is_armed(&ctx), "filter should not arm for an encoded SSE response");
        assert!(
            !ctx.response_headers_modified,
            "encoded SSE response headers should remain unchanged"
        );

        let encoded = Bytes::from_static(b"\x1f\x8bencoded-sse");
        let mut body = Some(encoded.clone());
        drop(filter.on_response_body(&mut ctx, &mut body, true).await.unwrap());

        assert_eq!(body, Some(encoded), "encoded SSE bytes should pass through unchanged");
    }

    #[tokio::test]
    async fn on_response_arms_via_messages_format_metadata() {
        let filter = make_filter();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.current_filter_id = Some(0);
        let mut resp = crate::test_utils::make_response();
        resp.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        ctx.response_header = Some(&mut resp);
        ctx.record_ai_metadata("anthropic_messages_request.stream", "true".to_owned());

        drop(filter.on_response(&mut ctx).await.unwrap());

        assert!(
            is_armed(&ctx),
            "filter should arm via anthropic_messages_request.stream metadata"
        );
    }

    #[tokio::test]
    async fn on_response_rejects_empty_body_response() {
        let filter = make_filter();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(Box::leak(Box::new(req)));
        ctx.current_filter_id = Some(0);
        let mut resp = crate::test_utils::make_response();
        resp.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        resp.headers
            .insert(http::header::CONTENT_LENGTH, http::HeaderValue::from_static("0"));
        ctx.response_header = Some(&mut resp);
        ctx.record_ai_metadata("anthropic_messages_request.stream", "true".to_owned());

        let action = filter.on_response(&mut ctx).await.unwrap();

        let FilterAction::Reject(rejection) = action else {
            panic!("empty body response should be rejected, got: {action:?}");
        };
        assert_eq!(rejection.status, 502, "status should be 502");
        let body = String::from_utf8(rejection.body.unwrap().to_vec()).unwrap();
        assert!(
            body.contains("upstream stream ended before delivering any content"),
            "rejection body should describe the empty response: {body}"
        );
        assert!(
            !is_armed(&ctx),
            "filter should not be armed after rejecting an empty response"
        );
    }

    #[tokio::test]
    async fn on_response_body_passes_through_when_not_armed() {
        let filter = make_filter();
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(Box::leak(Box::new(req)));
        ctx.current_filter_id = Some(0);

        let chunk =
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert_eq!(out, chunk, "unarmed filter should pass through body unchanged");
    }

    #[tokio::test]
    async fn tool_block_is_closed_at_done() {
        let (filter, mut ctx) = make_filter_and_context();

        let tool_start = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(tool_start));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let done = "data: [DONE]\n\n";
        let mut body2 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("content_block_stop") && out.contains(r#""index":0"#),
            "DONE should close the open tool block"
        );
        assert!(out.contains("message_stop"), "DONE should still emit message_stop");
    }

    #[tokio::test]
    async fn matched_stop_sequence_preserves_open_tool_block_state() {
        let (filter, mut ctx) = make_filter_and_context();
        ctx.extensions
            .insert(crate::anthropic::messages_to_chat_completions::ClientStopSequences(
                vec![",".to_owned()].into(),
            ));

        let tool_start = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(tool_start));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());
        let start_indices = event_indices(
            std::str::from_utf8(body1.as_deref().unwrap()).unwrap(),
            "content_block_start",
        );

        let matched_stop = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{},\"index\":0,\"finish_reason\":\"stop\",\"stop_reason\":\",\"}]}\n\n";
        let mut body2 = Some(Bytes::from(matched_stop));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let mut body3 = Some(Bytes::from("data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut body3, false).await.unwrap());

        let out = std::str::from_utf8(body3.as_deref().unwrap()).unwrap();
        assert_eq!(
            event_indices(out, "content_block_stop"),
            start_indices,
            "DONE should close the tool block retained across the matched stop"
        );
        let event = event_data(out, "message_delta");
        let delta = event.get("delta").unwrap();
        assert_stop_sequence_delta(delta, ",", "matched client stop");
    }

    #[tokio::test]
    async fn tool_call_delta_emits_tool_use_block_and_input_delta() {
        let (filter, mut ctx) = make_filter_and_context();

        let tool_start = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(tool_start));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("content_block_start") && out.contains(r#""type":"tool_use""#),
            "tool delta should start an Anthropic tool_use block"
        );
        assert!(
            out.contains(r#""id":"call_1""#) && out.contains(r#""name":"get_weather""#),
            "tool_use block should preserve id and function name"
        );
        let start = event_data(&out, "content_block_start");
        assert_eq!(
            start
                .get("content_block")
                .and_then(|block| block.get("caller"))
                .and_then(|caller| caller.get("type"))
                .and_then(Value::as_str),
            Some("direct"),
            "streaming tool_use blocks should identify a direct caller"
        );
        assert!(
            out.contains("input_json_delta") && out.contains(r#""partial_json":"{\"city\":"#),
            "tool arguments should stream as input_json_delta"
        );
    }

    /// A streamed named tool call maps an upstream `stop` to `tool_use`.
    #[tokio::test]
    async fn message_delta_reports_tool_use_when_named_tool_stream_finishes_with_stop() {
        let (filter, mut ctx) = make_filter_and_context();

        let tool_start = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(tool_start));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let finish = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n";
        let mut body2 = Some(Bytes::from(finish));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let mut done = Some(Bytes::from("data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut done, false).await.unwrap());

        let out = String::from_utf8(done.unwrap().to_vec()).unwrap();
        let event = event_data(&out, "message_delta");
        let stop_reason = event
            .get("delta")
            .and_then(|delta| delta.get("stop_reason"))
            .and_then(Value::as_str);
        assert_eq!(
            stop_reason,
            Some("tool_use"),
            "a named tool block must not be reported as end_turn when upstream uses stop"
        );
    }

    /// A matched client stop sequence takes precedence over an open tool block.
    #[tokio::test]
    async fn message_delta_prefers_matched_stop_sequence_over_tool_use() {
        let (filter, mut ctx) = make_filter_and_context();
        ctx.record_ai_metadata(
            crate::anthropic::messages_to_chat_completions::STOP_SEQUENCES_KEY,
            r#"[","]"#,
        );

        let tool_start = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{}\"}}]},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(tool_start));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let finish = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{},\"index\":0,\"finish_reason\":\"stop\",\"stop_reason\":\",\"}]}\n\n";
        let mut body2 = Some(Bytes::from(finish));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let mut done = Some(Bytes::from("data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut done, false).await.unwrap());

        let out = String::from_utf8(done.unwrap().to_vec()).unwrap();
        let event = event_data(&out, "message_delta");
        let delta = event.get("delta").unwrap();
        assert_eq!(
            delta.get("stop_reason").and_then(Value::as_str),
            Some("stop_sequence"),
            "a matched client stop must take precedence over tool_use"
        );
        assert_eq!(
            delta.get("stop_sequence").and_then(Value::as_str),
            Some(","),
            "the matched client stop sequence must be reported"
        );
    }

    #[tokio::test]
    async fn many_tool_blocks_keep_all_terminal_stops() {
        let (filter, mut ctx) = make_filter_and_context();
        let tool_calls = (0..64)
            .map(|index| {
                serde_json::json!({
                    "index": index,
                    "id": format!("call_{index}"),
                    "function": {"name": "tool", "arguments": "{}"}
                })
            })
            .collect::<Vec<_>>();
        let chunk = serde_json::json!({
            "id": "c1",
            "model": "gpt-4",
            "choices": [{"delta": {"tool_calls": tool_calls}, "index": 0}]
        });
        let mut body = Some(Bytes::from(format!("data: {chunk}\n\n")));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
        let first_output = body.take().unwrap();
        let first_output = std::str::from_utf8(&first_output).unwrap();
        assert_many_tool_block_indices(first_output, "content_block_start", "start");
        let state = ctx.get_filter_state::<StreamState>().unwrap();
        assert_tool_state_counts(state, 64, "before DONE");

        let mut done = Some(Bytes::from("data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut done, false).await.unwrap());
        let output = done.unwrap();
        let output = std::str::from_utf8(&output).unwrap();
        assert_many_tool_block_indices(output, "content_block_stop", "stop");
        assert_message_stop_follows_blocks(output);
    }

    #[test]
    fn tool_block_state_isolated_between_filter_instances() {
        let (_, mut ctx) = make_filter_and_context();

        ctx.current_filter_id = Some(0);
        let state = ctx.get_filter_state_mut::<StreamState>().unwrap();
        set_tool_block_index(state, "first", 0);
        set_tool_block_open(state, "first", true);
        state.tool_count = 1;

        ctx.current_filter_id = Some(1);
        ctx.insert_filter_state(StreamState::default());
        let state = ctx.get_filter_state_mut::<StreamState>().unwrap();
        assert_tool_state_counts(state, 0, "new filter ID");
        set_tool_block_index(state, "second", 0);
        set_tool_block_open(state, "second", true);
        state.tool_count = 1;

        ctx.current_filter_id = Some(0);
        let state = ctx.get_filter_state::<StreamState>().unwrap();
        assert_single_open_tool(state, "first", "filter ID 0");
        ctx.current_filter_id = Some(1);
        let state = ctx.get_filter_state::<StreamState>().unwrap();
        assert_single_open_tool(state, "second", "filter ID 1");
    }

    const INVALID_TOOL_CALL_CASES: [(&str, &str, &str); 5] = [
        (
            "missing id",
            r#"{"index":0,"function":{"name":"get_weather","arguments":"{}"}}"#,
            "non-empty `id`",
        ),
        (
            "empty id",
            r#"{"index":0,"id":"","function":{"name":"get_weather","arguments":"{}"}}"#,
            "non-empty `id`",
        ),
        (
            "missing name",
            r#"{"index":0,"id":"call_1","function":{"arguments":"{}"}}"#,
            "non-empty function `name`",
        ),
        (
            "empty name",
            r#"{"index":0,"id":"call_1","function":{"name":"","arguments":"{}"}}"#,
            "non-empty function `name`",
        ),
        (
            "invalid id",
            r#"{"index":0,"id":"call.bad","function":{"name":"get_weather","arguments":"{}"}}"#,
            "must match ^[a-zA-Z0-9_-]+$",
        ),
    ];

    #[tokio::test]
    async fn invalid_unopened_tool_call_deltas_emit_one_terminal_error() {
        for (description, tool_call, expected_error) in INVALID_TOOL_CALL_CASES {
            let (filter, mut ctx) = make_filter_and_context();
            let chunk = format!(
                "data: {{\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{{\"delta\":{{\"tool_calls\":[{tool_call}]}},\"index\":0}}]}}\n\n"
            );
            let mut body = Some(Bytes::from(chunk));
            drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());
            let output = String::from_utf8(body.unwrap().to_vec()).unwrap();
            assert!(
                output.contains("event: error")
                    && output.contains(r#""type":"api_error""#)
                    && output.contains("upstream response could not be transformed"),
                "{description} should emit a terminal Anthropic error event: {output}"
            );
            assert!(!output.contains(r#""type":"tool_use""#));
            assert!(!output.contains("event: message_stop"));

            let error = extract_tool_id_and_name(&serde_json::from_str(tool_call).unwrap()).unwrap_err();
            assert!(error.to_string().contains(expected_error));

            let mut trailing_body = Some(Bytes::from_static(b"data: [DONE]\n\n"));
            drop(
                filter
                    .on_response_body(&mut ctx, &mut trailing_body, true)
                    .await
                    .unwrap(),
            );
            assert_eq!(trailing_body, Some(Bytes::new()));
        }
    }

    #[tokio::test]
    async fn interleaved_tool_call_argument_delta_uses_matching_tool_block_index() {
        let (filter, mut ctx) = make_filter_and_context();

        let call_0_start = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",\"function\":{\"name\":\"first\",\"arguments\":\"{\\\"first\\\":\"}}]},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(call_0_start));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let call_1_start = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_1\",\"function\":{\"name\":\"second\",\"arguments\":\"{\\\"second\\\":\"}}]},\"index\":0}]}\n\n";
        let mut body2 = Some(Bytes::from(call_1_start));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let call_0_args = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"value\\\"}\"}}]},\"index\":0}]}\n\n";
        let mut body3 = Some(Bytes::from(call_0_args));
        drop(filter.on_response_body(&mut ctx, &mut body3, false).await.unwrap());

        let out = String::from_utf8(body3.unwrap().to_vec()).unwrap();
        let delta = event_data(&out, "content_block_delta");
        assert_eq!(
            delta.get("index").and_then(Value::as_u64),
            Some(0),
            "id-less argument delta for tool_call index 0 should use call_0's block"
        );
    }

    #[tokio::test]
    async fn done_closes_all_open_tool_blocks() {
        let (filter, mut ctx) = make_filter_and_context();

        let call_0_start = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_0\",\"function\":{\"name\":\"first\",\"arguments\":\"{\\\"first\\\":\"}}]},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(call_0_start));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let call_1_start = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_1\",\"function\":{\"name\":\"second\",\"arguments\":\"{\\\"second\\\":\"}}]},\"index\":0}]}\n\n";
        let mut body2 = Some(Bytes::from(call_1_start));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let done = "data: [DONE]\n\n";
        let mut body3 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body3, false).await.unwrap());

        let out = String::from_utf8(body3.unwrap().to_vec()).unwrap();
        assert_eq!(
            event_indices(&out, "content_block_stop"),
            vec![0, 1],
            "DONE should close every open tool block in block-index order"
        );
    }

    #[tokio::test]
    async fn error_response_passes_through_unchanged() {
        let filter = make_filter();
        let (mut ctx, mut resp) = make_error_context(http::StatusCode::TOO_MANY_REQUESTS);
        resp.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        ctx.response_header = Some(&mut resp);
        ctx.record_ai_metadata("anthropic_messages_to_chat_completions.streaming", "true".to_owned());

        drop(filter.on_response(&mut ctx).await.unwrap());

        assert!(!is_armed(&ctx), "filter should not arm for error response");
        assert!(
            !ctx.response_headers_modified,
            "error response should not modify headers"
        );

        let error_body = r#"{"type":"error","error":{"type":"rate_limit_error","message":"Rate limited"}}"#;
        let mut body = Some(Bytes::from(error_body));
        drop(filter.on_response_body(&mut ctx, &mut body, true).await.unwrap());

        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert_eq!(out, error_body, "error body should pass through unchanged");
    }

    #[test]
    fn unknown_config_field_rejected() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("max_body_bytes: 1048576").unwrap();
        let result = AnthropicMessagesToChatCompletionsStreamFilter::from_config(&yaml);

        assert!(
            result.is_err(),
            "streaming filter should reject unused buffer-size config"
        );
    }

    #[tokio::test]
    async fn split_utf8_character_buffered_across_chunks() {
        let (filter, mut ctx) = make_filter_and_context();

        let mut chunk1 = Vec::new();
        chunk1.extend_from_slice(b"data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"");
        chunk1.extend_from_slice(&[0xE2, 0x82]);
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());
        assert!(
            body1.unwrap().is_empty(),
            "incomplete UTF-8 at chunk boundary should produce no output"
        );

        let mut chunk2 = vec![0xAC];
        chunk2.extend_from_slice(b"\"},\"index\":0}]}\n\n");
        let mut body2 = Some(Bytes::from(chunk2));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());
        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(out.contains("text_delta"), "completed UTF-8 should emit text_delta");
        assert!(out.contains('\u{20ac}'), "Euro sign should appear in the output");
    }

    #[tokio::test]
    async fn invalid_utf8_rejected() {
        let (filter, mut ctx) = make_filter_and_context();

        let mut body1 = Some(Bytes::from(vec![0xFF]));
        let error = filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap_err();
        assert!(
            error.to_string().contains("upstream SSE contains malformed UTF-8"),
            "malformed UTF-8 should fail the transformed stream"
        );
        assert!(
            ctx.get_filter_state::<StreamState>()
                .is_none_or(|state| state.utf8.is_empty()),
            "malformed UTF-8 should not be buffered as incomplete"
        );
    }

    #[tokio::test]
    async fn invalid_utf8_after_stream_start_rejected() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk =
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"ok\"},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());
        assert!(
            body1.unwrap().starts_with(b"event: message_start"),
            "setup chunk should start an Anthropic event stream"
        );

        let mut body2 = Some(Bytes::from(vec![0xFF]));
        let error = filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap_err();
        assert!(
            error.to_string().contains("upstream SSE contains malformed UTF-8"),
            "malformed UTF-8 should fail after transformed events were emitted"
        );
    }

    #[tokio::test]
    async fn truncated_utf8_at_end_of_stream_rejected() {
        let (filter, mut ctx) = make_filter_and_context();

        let mut body = Some(Bytes::from(vec![0xE2, 0x82]));
        let error = filter.on_response_body(&mut ctx, &mut body, true).await.unwrap_err();
        assert!(
            error.to_string().contains("upstream SSE contains malformed UTF-8"),
            "truncated final UTF-8 should fail the transformed stream"
        );
        assert!(
            ctx.get_filter_state::<StreamState>()
                .is_none_or(|state| state.utf8.is_empty()),
            "truncated final UTF-8 should not leave buffered bytes"
        );
    }

    #[tokio::test]
    async fn pending_utf8_rejected_by_none_end_of_stream_body() {
        let (filter, mut ctx) = make_filter_and_context();

        let mut body1 = Some(Bytes::from(vec![0xE2]));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());
        assert!(
            body1.unwrap().is_empty(),
            "incomplete UTF-8 should wait for the next chunk"
        );

        let mut body2 = None;
        let error = filter.on_response_body(&mut ctx, &mut body2, true).await.unwrap_err();
        assert!(
            error.to_string().contains("upstream SSE contains malformed UTF-8"),
            "missing final body should reject pending incomplete UTF-8"
        );
        assert!(
            ctx.get_filter_state::<StreamState>()
                .is_none_or(|state| state.utf8.is_empty()),
            "rejected pending UTF-8 should clear the buffer"
        );
    }

    #[tokio::test]
    async fn malformed_utf8_discards_partial_sse_buffer() {
        let (filter, mut ctx) = make_filter_and_context();

        let mut chunk1 = Vec::new();
        chunk1.extend_from_slice(b"data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"");
        chunk1.extend_from_slice(&[0xE2]);
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());
        assert!(body1.unwrap().is_empty(), "setup chunk should produce no output");
        assert_stream_buffers_present(&ctx, true);

        let mut body2 = Some(Bytes::from(vec![0xFF]));
        let error = filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap_err();
        assert!(
            error.to_string().contains("upstream SSE contains malformed UTF-8"),
            "malformed UTF-8 should fail the transformed stream"
        );
        assert!(
            ctx.get_filter_state::<StreamState>()
                .is_none_or(|state| state.buffer.text.is_empty()),
            "malformed UTF-8 should discard buffered SSE data"
        );
        assert_stream_buffers_present(&ctx, false);
    }

    #[tokio::test]
    async fn crlf_event_boundaries_parsed() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0}]}\r\n\r\n";
        let mut body = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert!(out.contains("message_start"), "CRLF boundaries should be recognized");
        assert!(
            out.contains("text_delta"),
            "event data should parse through CRLF boundaries"
        );
    }

    #[tokio::test]
    async fn crlf_split_across_chunks_not_false_boundary() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"index\":0}]}\r";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());
        assert!(
            body1.unwrap().is_empty(),
            "trailing CR should not prematurely complete an event"
        );

        let chunk2 = "\n\r\n";
        let mut body2 = Some(Bytes::from(chunk2));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());
        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("message_start"),
            "completed CRLF-delimited event should produce output"
        );
    }

    #[tokio::test]
    async fn data_without_space_after_colon_accepted() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk =
            "data:{\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"test\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("text_delta"),
            "data without space after colon should be accepted"
        );
        assert!(
            out.contains("test"),
            "content should be parsed from data: without space"
        );
    }

    #[tokio::test]
    async fn multiline_data_fields_are_joined_before_json_parsing() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\n\
                     data: \"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0}]}\n\n";
        let mut body = Some(Bytes::from(chunk));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("text_delta"),
            "multi-line SSE data should be parsed as one JSON payload"
        );
        assert!(out.contains("Hi"), "joined JSON content should be transformed");
    }

    #[tokio::test]
    async fn done_sentinel_without_space_after_colon() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data:{\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let done = "data:[DONE]\n\n";
        let mut body2 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("message_stop"),
            "DONE without space should complete stream"
        );
    }

    #[tokio::test]
    async fn bare_data_field_before_done_fails_closed() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        // A leading bare `data` line joins as "\n[DONE]", which is neither the
        // sentinel nor valid JSON. It must fail closed rather than be silently
        // discarded or mistaken for the DONE sentinel.
        let done = "data\ndata: [DONE]\n\n";
        let mut body2 = Some(Bytes::from(done));
        let err = filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap_err();
        assert!(
            err.to_string().contains("not valid JSON"),
            "a preceding empty data field should prevent DONE recognition and fail closed, got: {err}"
        );
    }

    #[tokio::test]
    async fn malformed_json_data_event_fails_closed() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 =
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        // A complete data event that is neither [DONE] nor valid JSON must not
        // be silently discarded; any text, tool call, finish reason, or usage
        // it carried would otherwise disappear from a successful stream.
        let mut body2 = Some(Bytes::from("data: not-json\n\n"));
        let err = filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap_err();
        assert!(
            err.to_string().contains("not valid JSON"),
            "malformed JSON data event should fail closed, got: {err}"
        );
    }

    #[tokio::test]
    async fn malformed_first_event_then_done_fails_closed() {
        let (filter, mut ctx) = make_filter_and_context();

        // Reproduction from the finding: a malformed first event followed by
        // [DONE] must fail closed instead of emitting terminal events with no
        // preceding message_start.
        let mut body = Some(Bytes::from("data: not-json\n\ndata: [DONE]\n\n"));
        let err = filter.on_response_body(&mut ctx, &mut body, false).await.unwrap_err();
        assert!(
            err.to_string().contains("not valid JSON"),
            "malformed first event should fail the stream before [DONE], got: {err}"
        );
    }

    #[tokio::test]
    async fn non_object_json_data_event_fails_closed() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 =
            "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        // Valid JSON that is not an object is not a Chat Completions chunk and
        // must fail closed rather than be silently ignored.
        let mut body2 = Some(Bytes::from("data: 123\n\n"));
        let err = filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap_err();
        assert!(
            err.to_string().contains("not a JSON object"),
            "non-object JSON data event should fail closed, got: {err}"
        );
    }

    #[tokio::test]
    async fn lone_done_synthesizes_message_start_before_terminal_events() {
        let (filter, mut ctx) = make_filter_and_context();

        // [DONE] with no preceding chunk must still yield a structurally valid
        // Anthropic stream: message_start precedes message_delta and message_stop.
        let mut body = Some(Bytes::from("data: [DONE]\n\n"));
        drop(filter.on_response_body(&mut ctx, &mut body, false).await.unwrap());

        let out = String::from_utf8(body.unwrap().to_vec()).unwrap();
        let start = out.find("event: message_start");
        let delta = out.find("event: message_delta");
        let stop = out.find("event: message_stop");
        assert!(
            matches!((start, delta, stop), (Some(s), Some(d), Some(t)) if s < d && d < t),
            "message_start must precede message_delta and message_stop, got: {out}"
        );
    }

    #[tokio::test]
    async fn cr_only_done_at_end_of_stream_emits_stop() {
        let (filter, mut ctx) = make_filter_and_context();

        let chunk1 = "data: {\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{\"delta\":{\"content\":\"Hi\"},\"index\":0,\"finish_reason\":\"stop\"}]}\n\n";
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let done = "data:[DONE]\r\r";
        let mut body2 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body2, true).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("message_stop"),
            "CR-only DONE at end of stream should complete stream"
        );
    }

    #[tokio::test]
    async fn deferred_cr_flushed_by_empty_end_of_stream_body() {
        let (filter, mut ctx) = make_filter_and_context();

        let done = "data:[DONE]\r\n\r";
        let mut body1 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());
        assert!(
            body1.unwrap().is_empty(),
            "split CRLF delimiter should wait for final boundary"
        );

        let mut body2 = Some(Bytes::new());
        drop(filter.on_response_body(&mut ctx, &mut body2, true).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("message_stop"),
            "empty end-of-stream body should flush deferred CR delimiter"
        );
    }

    #[tokio::test]
    async fn deferred_cr_flushed_by_none_end_of_stream_body() {
        let (filter, mut ctx) = make_filter_and_context();

        let done = "data:[DONE]\r\n\r";
        let mut body1 = Some(Bytes::from(done));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let mut body2 = None;
        drop(filter.on_response_body(&mut ctx, &mut body2, true).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("message_stop"),
            "missing end-of-stream body should flush deferred CR delimiter"
        );
    }

    #[tokio::test]
    async fn split_event_above_64k_uses_configured_default_limit() {
        let (filter, mut ctx) = make_filter_and_context();
        let content = "x".repeat(70_000);
        let chunk1 =
            format!("data: {{\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{{\"delta\":{{\"content\":\"{content}");
        let mut body1 = Some(Bytes::from(chunk1));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());
        assert!(
            body1.unwrap().is_empty(),
            "large split SSE event should be buffered until its delimiter arrives"
        );

        let chunk2 = "\"},\"index\":0}]}\n\n";
        let mut body2 = Some(Bytes::from(chunk2));
        drop(filter.on_response_body(&mut ctx, &mut body2, false).await.unwrap());

        let out = String::from_utf8(body2.unwrap().to_vec()).unwrap();
        assert!(
            out.contains("text_delta"),
            "valid split SSE event larger than 64 KiB should transform"
        );
    }

    #[tokio::test]
    async fn configured_oversized_partial_event_rejected() {
        let (filter, mut ctx) = make_filter_and_context_from_yaml("max_partial_event_bytes: 32");
        let filler = "x".repeat(33);
        let chunk = format!("data: {filler}");
        let mut body = Some(Bytes::from(chunk));

        let result = filter.on_response_body(&mut ctx, &mut body, false).await;

        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("platform administrator (maximum 32 bytes)"),
            "oversized incomplete SSE event should attribute the configured limit to the platform administrator"
        );
        assert!(
            ctx.get_filter_state::<StreamState>()
                .is_none_or(|state| state.buffer.text.is_empty()),
            "oversized incomplete SSE event should not remain buffered"
        );
    }

    #[test]
    fn normalize_line_endings_rewrites_crlf_and_standalone_cr() {
        assert_eq!(
            normalize_line_endings("a\r\nb\rc\n").as_ref(),
            "a\nb\nc\n",
            "CRLF and standalone CR must become LF"
        );
        assert!(
            matches!(normalize_line_endings("a\r\nb"), Cow::Owned(_)),
            "input containing CR must allocate a normalized String"
        );
    }

    #[test]
    fn combine_chunk_with_leftover_prefixes_current_chunk() {
        let combined = combine_chunk_with_leftover(Some("data: {"), "\"a\":1}\n\n");
        assert_eq!(
            combined.as_ref(),
            "data: {\"a\":1}\n\n",
            "leftover prefix must be prepended to the current chunk"
        );
        assert!(
            matches!(combined, Cow::Owned(_)),
            "non-empty leftover must own the combined buffer"
        );
    }

    #[test]
    fn emit_event_matches_legacy_to_string_format_bytes() {
        let data = serde_json::json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "hello"}
        });
        let mut output = Vec::new();
        emit_event(&mut output, "content_block_delta", &data);
        let data_str = serde_json::to_string(&data).unwrap_or_default();
        let expected = format!("event: content_block_delta\ndata: {data_str}\n\n");
        assert_eq!(
            output,
            expected.as_bytes(),
            "direct Vec writes must match to_string+format! SSE bytes"
        );
    }

    #[test]
    fn normalize_line_endings_lf_path_borrows_input() {
        let input = "data: {\"id\":\"c1\"}\n\n";
        let normalized = normalize_line_endings(input);
        assert!(matches!(normalized, Cow::Borrowed(_)), "LF-only input must be borrowed");
        assert!(
            std::ptr::eq(normalized.as_ptr(), input.as_ptr()),
            "borrowed LF-only input must retain the caller's buffer"
        );
    }

    #[test]
    fn combine_without_leftover_borrows_chunk() {
        let chunk = "data: {\"a\":1}\n\n";
        let combined = combine_chunk_with_leftover(None, chunk);
        assert!(
            matches!(combined, Cow::Borrowed(_)),
            "absent leftover must borrow the current chunk"
        );
        assert!(
            std::ptr::eq(combined.as_ptr(), chunk.as_ptr()),
            "absent leftover must not copy the current chunk"
        );
    }

    // =====================================================================
    // Allocation evidence (allocation-counter)
    // =====================================================================

    /// Pre-optimisation `emit_event` baseline.
    fn emit_event_legacy(output: &mut Vec<u8>, event_type: &str, data: &Value) {
        let data_str = serde_json::to_string(data).unwrap_or_default();
        output.extend_from_slice(format!("event: {event_type}\ndata: {data_str}\n\n").as_bytes());
    }

    /// Pre-optimisation `normalize_line_endings` baseline.
    fn normalize_line_endings_legacy(s: &str) -> String {
        s.replace("\r\n", "\n").replace('\r', "\n")
    }

    /// Pre-optimisation `combine_chunk_with_leftover` baseline.
    fn combine_chunk_with_leftover_legacy(leftover: Option<&str>, chunk_str: &str) -> String {
        match leftover {
            Some(prefix) if !prefix.is_empty() => format!("{prefix}{chunk_str}"),
            _ => chunk_str.to_owned(),
        }
    }

    fn assert_emit_allocates_less(event_type: &str, payload: &Value) {
        let capacity = serde_json::to_vec(payload).unwrap().len() + 64;
        let mut via_writer = Vec::with_capacity(capacity);
        let mut via_string = Vec::with_capacity(capacity);
        let writer = allocation_counter::measure(|| {
            emit_event(&mut via_writer, event_type, payload);
        });
        let string = allocation_counter::measure(|| {
            emit_event_legacy(&mut via_string, event_type, payload);
        });
        assert_eq!(
            via_writer, via_string,
            "{event_type} SSE bytes must stay equivalent while measuring allocations"
        );
        assert!(
            writer.bytes_total < string.bytes_total,
            "{event_type} to_writer must allocate fewer bytes than to_string: writer={} string={}",
            writer.bytes_total,
            string.bytes_total
        );
    }

    #[test]
    fn emit_event_allocates_less_than_legacy_to_string_format() {
        let small = serde_json::json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "hello"}
        });
        assert_emit_allocates_less("content_block_delta", &small);

        let large = serde_json::json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "x".repeat(4096)}
        });
        assert_emit_allocates_less("content_block_delta", &large);
    }

    #[test]
    fn normalize_line_endings_lf_only_allocates_zero() {
        let input = "event: content_block_delta\ndata: {\"index\":0}\n\n";
        let optimized = allocation_counter::measure(|| {
            std::hint::black_box(normalize_line_endings(input));
        });
        let legacy = allocation_counter::measure(|| {
            std::hint::black_box(normalize_line_endings_legacy(input));
        });
        assert_eq!(
            optimized.count_total, 0,
            "LF-only normalize must not allocate at all, got {} allocations",
            optimized.count_total
        );
        assert!(
            legacy.count_total > 0,
            "legacy normalize should allocate even for LF-only input"
        );
    }

    #[test]
    fn combine_chunk_without_leftover_allocates_zero() {
        let chunk = "event: message_start\ndata: {\"type\":\"message\"}\n\n";
        let optimized = allocation_counter::measure(|| {
            std::hint::black_box(combine_chunk_with_leftover(None, chunk));
        });
        let legacy = allocation_counter::measure(|| {
            std::hint::black_box(combine_chunk_with_leftover_legacy(None, chunk));
        });
        assert_eq!(
            optimized.count_total, 0,
            "combine without leftover must not allocate, got {} allocations",
            optimized.count_total
        );
        assert!(
            legacy.count_total > 0,
            "legacy combine should allocate via to_owned even without leftover"
        );
    }

    #[test]
    fn zero_partial_event_limit_rejected() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("max_partial_event_bytes: 0").unwrap();
        let result = AnthropicMessagesToChatCompletionsStreamFilter::from_config(&yaml);

        assert!(
            result.is_err(),
            "streaming filter should reject a zero partial event limit"
        );
    }

    #[test]
    fn exceeds_max_partial_event_limit_rejected() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("max_partial_event_bytes: 67108865").unwrap();
        let result = AnthropicMessagesToChatCompletionsStreamFilter::from_config(&yaml);

        assert!(
            result.is_err(),
            "streaming filter should reject a limit above MAX_JSON_BODY_BYTES"
        );
    }

    #[test]
    fn custom_max_tool_blocks_parses() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("max_tool_blocks: 5").unwrap();
        let result = AnthropicMessagesToChatCompletionsStreamFilter::from_config(&yaml);

        assert!(
            result.is_ok(),
            "streaming filter should accept a custom max_tool_blocks"
        );
    }

    #[test]
    fn zero_max_tool_blocks_rejected() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("max_tool_blocks: 0").unwrap();
        let result = AnthropicMessagesToChatCompletionsStreamFilter::from_config(&yaml);

        assert!(result.is_err(), "streaming filter should reject a zero max_tool_blocks");
    }

    #[tokio::test]
    async fn exceeding_max_tool_blocks_fails_closed() {
        let (filter, mut ctx) = make_filter_and_context_from_yaml("max_tool_blocks: 2");

        let block = |index: u64| {
            format!(
                "data: {{\"id\":\"c1\",\"model\":\"gpt-4\",\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"id\":\"call_{index}\",\"function\":{{\"name\":\"f{index}\",\"arguments\":\"{{}}\"}}}}]}},\"index\":0}}]}}\n\n"
            )
        };

        let mut body0 = Some(Bytes::from(block(0)));
        drop(filter.on_response_body(&mut ctx, &mut body0, false).await.unwrap());

        let mut body1 = Some(Bytes::from(block(1)));
        drop(filter.on_response_body(&mut ctx, &mut body1, false).await.unwrap());

        let mut body2 = Some(Bytes::from(block(2)));
        let result = filter.on_response_body(&mut ctx, &mut body2, false).await;

        let err = result.unwrap_err();
        assert!(
            err.to_string()
                .contains("limit set by the platform administrator (maximum 2)"),
            "exceeding the tool-block cap should identify the administrator-set limit, got: {err}"
        );
    }

    // Test Utilities

    /// Assert the first emitted text fragment without unchecked JSON indexing.
    fn assert_first_text_delta(output: &str, expected: &str) {
        assert_eq!(
            event_data(output, "content_block_delta")
                .pointer("/delta/text")
                .and_then(Value::as_str),
            Some(expected)
        );
    }

    /// Translate upstream fragments and collect the resulting Anthropic events.
    async fn translate_bom_chunks(chunks: &[&[u8]]) -> Vec<Value> {
        let (filter, mut ctx) = make_filter_and_context();
        let mut output = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            let mut body = Some(Bytes::copy_from_slice(chunk));
            drop(
                filter
                    .on_response_body(&mut ctx, &mut body, index == chunks.len().saturating_sub(1))
                    .await
                    .unwrap(),
            );
            output.extend_from_slice(body.as_ref().unwrap());
        }
        assert!(
            ctx.get_filter_state::<StreamState>().is_none(),
            "stream state is released at EOF"
        );
        std::str::from_utf8(&output)
            .unwrap()
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).unwrap())
            .collect()
    }

    fn assert_many_tool_block_indices(output: &str, event_type: &str, action: &str) {
        assert_eq!(
            event_indices(output, event_type),
            (0..64).collect::<Vec<_>>(),
            "all 64 tool blocks should {action} once in block-index order"
        );
    }

    fn assert_message_stop_follows_blocks(output: &str) {
        assert_eq!(
            output.matches("event: message_stop").count(),
            1,
            "DONE should emit exactly one terminal message_stop"
        );
        let last_block_stop = output.rfind("event: content_block_stop");
        let message_stop = output.find("event: message_stop");
        assert!(
            matches!(
                (last_block_stop, message_stop),
                (Some(block_stop_position), Some(message_stop_position))
                    if block_stop_position < message_stop_position
            ),
            "message_stop should follow every content_block_stop"
        );
    }

    fn assert_single_open_tool(state: &StreamState, expected_name: &str, label: &str) {
        assert_eq!(
            get_tool_block_count(state),
            1,
            "{label} should retain its tracked tool block"
        );
        assert_eq!(
            open_tool_blocks(state),
            vec![(0, expected_name.to_owned())],
            "{label} should retain only its own open block"
        );
    }

    fn assert_stop_sequence_delta(delta: &Value, expected: &str, label: &str) {
        assert_eq!(
            delta.get("stop_reason").and_then(Value::as_str),
            Some("stop_sequence"),
            "{label} should report the stop_sequence reason"
        );
        assert_eq!(
            delta.get("stop_sequence").and_then(Value::as_str),
            Some(expected),
            "{label} should remain intact in the terminal delta"
        );
    }

    fn assert_tool_state_counts(state: &StreamState, expected: usize, label: &str) {
        assert_eq!(
            state.tools.len(),
            expected,
            "{label} should have {expected} tracked tool blocks"
        );
        assert_eq!(
            open_tool_blocks(state).len(),
            expected,
            "{label} should have {expected} open tool blocks"
        );
    }

    /// Assert one JSON pointer path in an event's data.
    fn assert_pointer(value: &Value, path: &str, expected: &Value) {
        assert_eq!(value.pointer(path), Some(expected), "at {path}: {value}");
    }

    fn event_data(output: &str, event_type: &str) -> Value {
        let marker = format!("event: {event_type}\n");
        let block = output.split("\n\n").find(|block| block.starts_with(&marker)).unwrap();
        let data = block.lines().find_map(|line| line.strip_prefix("data: ")).unwrap();
        serde_json::from_str(data).unwrap()
    }

    fn event_indices(output: &str, event_type: &str) -> Vec<u64> {
        let marker = format!("event: {event_type}\n");
        output
            .split("\n\n")
            .filter(|block| block.starts_with(&marker))
            .filter_map(|block| block.lines().find_map(|line| line.strip_prefix("data: ")))
            .map(|data| serde_json::from_str::<Value>(data).unwrap())
            .map(|event| event.get("index").and_then(Value::as_u64).unwrap())
            .collect()
    }

    fn assert_null_fields(value: &Value, fields: &[&str], label: &str) {
        for field in fields {
            assert!(
                value.get(*field).is_some_and(Value::is_null),
                "{label} should include null {field}"
            );
        }
    }

    fn assert_u64_field(value: &Value, field: &str, expected: u64, label: &str) {
        assert_eq!(
            value.get(field).and_then(Value::as_u64),
            Some(expected),
            "{label} should include {field}"
        );
    }

    fn assert_stream_buffers_present(ctx: &HttpFilterContext<'_>, expected: bool) {
        assert_eq!(
            ctx.get_filter_state::<StreamState>()
                .is_some_and(|state| !state.buffer.text.is_empty()),
            expected,
            "SSE line buffer presence should be {expected}"
        );
        assert_eq!(
            ctx.get_filter_state::<StreamState>()
                .is_some_and(|state| !state.utf8.is_empty()),
            expected,
            "UTF-8 buffer presence should be {expected}"
        );
    }

    fn make_filter() -> Box<dyn HttpFilter> {
        let yaml: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        AnthropicMessagesToChatCompletionsStreamFilter::from_config(&yaml).unwrap()
    }

    fn make_filter_from_yaml(yaml: &str) -> Box<dyn HttpFilter> {
        let yaml: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        AnthropicMessagesToChatCompletionsStreamFilter::from_config(&yaml).unwrap()
    }

    fn make_error_context(status: http::StatusCode) -> (HttpFilterContext<'static>, praxis_filter::Response) {
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut resp = crate::test_utils::make_response();
        resp.status = status;
        resp.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("application/json"),
        );
        (crate::test_utils::make_filter_context(Box::leak(Box::new(req))), resp)
    }

    fn make_filter_and_context() -> (Box<dyn HttpFilter>, HttpFilterContext<'static>) {
        make_filter_and_context_from_yaml("{}")
    }

    fn make_filter_and_context_from_yaml(yaml: &str) -> (Box<dyn HttpFilter>, HttpFilterContext<'static>) {
        let req = crate::test_utils::make_request(http::Method::POST, "/v1/messages");
        let mut ctx = crate::test_utils::make_filter_context(Box::leak(Box::new(req)));
        ctx.current_filter_id = Some(0);
        ctx.insert_filter_state(StreamState::default());
        (make_filter_from_yaml(yaml), ctx)
    }
}
