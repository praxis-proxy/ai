// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Build UTF-8 windows and bound the standalone cost of each chunk and its overlap.

use std::collections::VecDeque;

use tiktoken_rs::{CoreBPE, Rank};

use super::{Chunk, ChunkResult, ChunkSizes, TextBuffer, backend, tokenizer::encode};

/// Committed source tokens available to the next output window.
pub(super) struct ChunkWindow {
    /// Effective, validated limits pinned by the ingestion claim.
    sizes: ChunkSizes,
    /// Absolute token ends, which need not be UTF-8 character boundaries.
    ends: VecDeque<usize>,
    /// Ordinal of the next window.
    ordinal: u32,
    /// Absolute start of the next window, including overlap.
    pub(super) start_byte: usize,
}

impl ChunkWindow {
    /// Start at the beginning of the document.
    pub(super) fn new(sizes: ChunkSizes) -> Self {
        Self {
            sizes,
            ends: VecDeque::new(),
            ordinal: 0,
            start_byte: 0,
        }
    }

    /// Each pending byte can contribute at most one more token.
    pub(super) fn may_fill(&self, pending_bytes: usize) -> bool {
        self.ends.len() + pending_bytes >= self.sizes.max_tokens() as usize
    }

    /// Keep previously committed ends for overlap, then add only new tokens.
    pub(super) fn append_tokens(&mut self, ends: Vec<usize>) {
        self.ends.extend(ends);
    }

    /// Emit full windows as they become available. Only the final flush can
    /// use the end of the input instead of a full window of token ends.
    pub(super) fn emit_ready(
        &mut self,
        bpe: &CoreBPE,
        input: &TextBuffer,
        flush: bool,
        chunks: &mut Vec<Chunk>,
    ) -> ChunkResult<()> {
        while self.ends.len() >= self.sizes.max_tokens() as usize || (flush && self.start_byte < input.end_byte()) {
            chunks.push(self.emit(bpe, input)?);
        }
        Ok(())
    }

    /// Slice the original text, not decoded tokens: a token can straddle a
    /// character at either edge. Keep the overlap and its existing token ends.
    fn emit(&mut self, bpe: &CoreBPE, input: &TextBuffer) -> ChunkResult<Chunk> {
        let window = input.suffix(self.start_byte);
        let max = self.sizes.max_tokens() as usize;
        let end = self.ends.get(max - 1).map_or(window.len(), |end| end - self.start_byte);
        let (mut text, _) = window.split_at(window.floor_char_boundary(end));

        // Removing context can change segmentation. Also enforce the limit
        // on the standalone text which will actually be sent to the embedder.
        let mut tokens = encode(bpe, text)?.tokens;
        while tokens.len() > max {
            let (prefix, _) = tokens.split_at(max);
            let bytes = bpe.decode_bytes(prefix).map_err(backend)?.len();
            (text, _) = text.split_at(text.floor_char_boundary(bytes));
            tokens = encode(bpe, text)?.tokens;
        }
        let advance = if text.len() == window.len() {
            text.len()
        } else {
            overlap_start(bpe, text, &tokens, self.sizes.overlap_tokens() as usize)?
        };
        let chunk = Chunk {
            ordinal: self.ordinal,
            start_byte: self.start_byte as u64,
            text: text.to_owned(),
        };
        self.ordinal += 1;
        self.start_byte += advance;
        self.ends
            .drain(..self.ends.partition_point(|&end| end <= self.start_byte));
        Ok(chunk)
    }
}

/// Start with the requested number of trailing tokens. Removing the prefix
/// or rounding to a UTF-8 boundary can make the suffix cost more on its own.
fn overlap_start(bpe: &CoreBPE, text: &str, tokens: &[Rank], limit: usize) -> ChunkResult<usize> {
    let min_stride = tokens.len().saturating_sub(limit).max(1);
    for stride in min_stride..tokens.len() {
        let (_, tail) = tokens.split_at(stride);
        let bytes = bpe.decode_bytes(tail).map_err(backend)?.len();
        let start = text.ceil_char_boundary(text.len() - bytes);
        let (_, suffix) = text.split_at(start);
        if encode(bpe, suffix)?.tokens.len() <= limit {
            return Ok(start);
        }
    }
    Ok(text.len())
}
