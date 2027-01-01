// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Token-bounded, overlapping windows over a stream of parser output.
//!
//! Four absolute byte offsets track progress through the concatenated parser output:
//!
//! - `input.start_byte`: the first byte still retained in memory.
//! - `window.start_byte`: the start of the next chunk, including overlap.
//! - `tokenizer.resume_byte`: where tokenization must restart to preserve context.
//! - `tokenizer.committed_byte`: the first byte not yet charged to the source budget.
//!
//! Token ends, including `committed_byte`, need not be UTF-8 character boundaries.
//! The other three positions must be. Only newly committed tokens are charged;
//! neither overlap nor replay counts twice. Replay can reach into an emitted
//! chunk, so bytes can be discarded only once both consumers have passed them.

mod replay;
mod tokenizer;
mod window;

use self::{
    tokenizer::{MAX_TOKEN_BYTES, StreamingTokenizer},
    window::ChunkWindow,
};
use super::{Chunk, ChunkError, ChunkResult, ChunkSizes, Chunker, DependencyError, TokenizerId};

/// The attachment limit applies to source tokens, not embedded windows.
const SOURCE_TOKEN_LIMIT: usize = 5_000_000;
/// Bound tokenizer work even for a single very large parser part.
const BATCH_BYTES: usize = 8 * 1024;

/// Streaming chunker for `cl100k_base` and `o200k_base` profiles. Document
/// content, including spellings of special tokens, is always ordinary text.
/// Windows and overlap round down to whole UTF-8 characters when necessary.
pub struct DefaultChunker {
    /// Stable source tokens and any replay context.
    tokenizer: StreamingTokenizer,
    /// Output windows, including any retained overlap.
    window: ChunkWindow,
    /// Original bytes still needed for tokenization or the next chunk.
    input: TextBuffer,
    /// Tokens charged before adding any overlap.
    source_tokens: usize,
}

impl Chunker for DefaultChunker {
    fn new(sizes: ChunkSizes, tokenizer: TokenizerId) -> Self {
        Self {
            tokenizer: StreamingTokenizer::new(&tokenizer),
            window: ChunkWindow::new(sizes),
            input: TextBuffer::default(),
            source_tokens: 0,
        }
    }

    fn push(&mut self, mut text: &str) -> ChunkResult<Vec<Chunk>> {
        // Reject unsupported profiles even if no batch becomes ready.
        self.tokenizer.bpe()?;
        let mut chunks = Vec::new();
        while !text.is_empty() {
            let (part, rest) = text.split_at(text.floor_char_boundary(BATCH_BYTES));
            self.input.text.push_str(part);
            text = rest;

            let pending = self.tokenizer.pending_bytes(&self.input);
            if self.should_advance(part, pending)? {
                self.advance(false, &mut chunks)?;
                self.tokenizer.schedule_retry(&self.input, pending);
            }
        }
        Ok(chunks)
    }

    fn finish(mut self) -> ChunkResult<Vec<Chunk>> {
        let mut chunks = Vec::new();
        self.advance(true, &mut chunks)?;
        Ok(chunks)
    }
}

impl DefaultChunker {
    /// A byte contributes at most one token. Normally wait for a possible
    /// full window, but check the budget even if tokenization is stalled.
    fn should_advance(&self, part: &str, pending: usize) -> ChunkResult<bool> {
        let near_limit = self.source_tokens + pending > SOURCE_TOKEN_LIMIT;
        if near_limit {
            self.check_source_limit(pending)?;
        }
        let may_fill = self.window.may_fill(pending);
        self.tokenizer.should_retry(part, pending, may_fill, near_limit)
    }

    /// Process one bounded batch at a time. Only the last batch at EOF can
    /// flush a partial window, even when several batches were deferred.
    fn advance(&mut self, eof: bool, chunks: &mut Vec<Chunk>) -> ChunkResult<()> {
        let bpe = self.tokenizer.bpe()?;
        loop {
            let batch = self.tokenizer.commit_next(&self.input, eof)?;
            self.charge_source_tokens(batch.ends.len())?;
            self.window.append_tokens(batch.ends);

            let flush = eof && !batch.has_more;
            self.window.emit_ready(bpe, &self.input, flush, chunks)?;
            if !batch.has_more {
                break;
            }
        }
        let retain_from = self.tokenizer.resume_byte.min(self.window.start_byte);
        self.input.discard_before(retain_from);
        Ok(())
    }

    /// Charge new source tokens before their ends become available for overlap.
    fn charge_source_tokens(&mut self, count: usize) -> ChunkResult<()> {
        self.source_tokens += count;
        self.check_source_limit(self.tokenizer.pending_bytes(&self.input))
    }

    /// Even when the exact count depends on a future part, every pending
    /// byte must fit into the remaining tokens at their maximum width.
    fn check_source_limit(&self, pending: usize) -> ChunkResult<()> {
        if self.source_tokens + pending.div_ceil(MAX_TOKEN_BYTES) > SOURCE_TOKEN_LIMIT {
            return Err(ChunkError::TokenLimitExceeded);
        }
        Ok(())
    }
}

/// Original parser bytes needed by either the tokenizer or the window.
#[derive(Default)]
struct TextBuffer {
    /// Retained source text, without any synthetic tokenizer context.
    text: String,
    /// Absolute offset of the first retained byte.
    start_byte: usize,
}

impl TextBuffer {
    /// Absolute end of all input received so far.
    fn end_byte(&self) -> usize {
        self.start_byte + self.text.len()
    }

    /// Borrow source text starting at an absolute UTF-8 boundary.
    fn suffix(&self, start_byte: usize) -> &str {
        self.text.split_at(start_byte - self.start_byte).1
    }

    /// Release the prefix no longer needed by either consumer.
    fn discard_before(&mut self, start_byte: usize) {
        self.text.drain(..start_byte - self.start_byte);
        self.start_byte = start_byte;
    }
}

/// Preserve the tokenizer failure without exposing document content.
fn backend(cause: impl Into<DependencyError>) -> ChunkError {
    ChunkError::Backend(cause.into())
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests;
