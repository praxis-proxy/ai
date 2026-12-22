// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Commit only source tokens whose boundaries cannot change with more input.

use std::{borrow::Cow, collections::HashSet};

use tiktoken_rs::{CoreBPE, Rank};

use super::{
    BATCH_BYTES, ChunkResult, TextBuffer, TokenizerId, backend,
    replay::{ReplayContext, after_capitals, replay_start},
};

/// Longest ordinary token in either supported vocabulary (a run of spaces).
pub(super) const MAX_TOKEN_BYTES: usize = 128;
/// Room for a token, its left context and its lookahead.
const LONG_RUN_BYTES: usize = 3 * MAX_TOKEN_BYTES;

/// What must change before retrying an unfinished piece.
enum RetryPolicy {
    /// Wait for at least this many uncommitted bytes.
    AfterPendingBytes(usize),
    /// A split before a run of capitals needs a deciding character.
    AfterCapitals,
}

/// Ordinary tokenization, including the extent of the last regex piece.
pub(super) struct Encoding {
    /// All token ranks in the input.
    pub(super) tokens: Vec<Rank>,
    /// Number of tokens in the final regex match.
    last_piece_tokens: usize,
}

impl Encoding {
    /// Token index at which the final regex piece starts.
    fn last_piece_start(&self) -> usize {
        self.tokens.len() - self.last_piece_tokens
    }

    /// Token ranks belonging to that piece alone.
    pub(super) fn last_piece(&self) -> &[Rank] {
        self.tokens.split_at(self.last_piece_start()).1
    }
}

/// The part of an encoding that cannot change when more input arrives.
struct StablePrefix {
    /// Stable tokens, possibly including previously charged context.
    tokens: Vec<Rank>,
    /// Latest restart offset in bytes, relative to the text being encoded.
    resume_by_byte: usize,
}

/// Newly committed tokens from one bounded pass over the input.
pub(super) struct TokenBatch {
    /// Another pass can make progress without waiting for more input.
    pub(super) has_more: bool,
    /// Absolute end offsets, excluding re-encoded context.
    pub(super) ends: Vec<usize>,
}

/// Tokenization state for the concatenated parser output, independent of chunk sizes.
pub(super) struct StreamingTokenizer {
    /// `Chunker::new` is infallible; report an unknown ID on first use.
    bpe: Option<&'static CoreBPE>,
    /// First byte not yet charged to the source budget.
    pub(super) committed_byte: usize,
    /// Absolute UTF-8 boundary at which to replay the unfinished piece.
    pub(super) resume_byte: usize,
    /// Regex state immediately before `resume_byte`.
    context: ReplayContext,
    /// When to retry the unfinished piece.
    retry: RetryPolicy,
}

impl StreamingTokenizer {
    /// Select the encoding pinned by the ingestion claim.
    pub(super) fn new(id: &TokenizerId) -> Self {
        let bpe = match id.0.as_str() {
            "cl100k_base" => Some(tiktoken_rs::cl100k_base_singleton()),
            "o200k_base" => Some(tiktoken_rs::o200k_base_singleton()),
            _ => None,
        };
        Self {
            bpe,
            committed_byte: 0,
            resume_byte: 0,
            context: ReplayContext::None,
            retry: RetryPolicy::AfterPendingBytes(0),
        }
    }

    /// Never substitute a different encoding for a pinned profile.
    pub(super) fn bpe(&self) -> ChunkResult<&'static CoreBPE> {
        self.bpe.ok_or_else(|| backend("unsupported vector store tokenizer"))
    }

    /// Bytes not yet committed, excluding replay and synthetic context.
    pub(super) fn pending_bytes(&self, input: &TextBuffer) -> usize {
        input.end_byte() - self.committed_byte
    }

    /// An urgent count bypasses the batching threshold, but cannot resolve
    /// an ambiguous split. In that case inspect only the newly arrived text.
    pub(super) fn should_retry(&self, part: &str, pending: usize, requested: bool, urgent: bool) -> ChunkResult<bool> {
        match self.retry {
            RetryPolicy::AfterPendingBytes(min) => Ok(urgent || (requested && pending >= min)),
            RetryPolicy::AfterCapitals => Ok(after_capitals(part)?.is_some()),
        }
    }

    /// Only an unresolved split before capitals can stall the long-run fallback.
    pub(super) fn schedule_retry(&mut self, input: &TextBuffer, previous_pending: usize) {
        let pending = self.pending_bytes(input);
        self.retry = if pending >= LONG_RUN_BYTES {
            RetryPolicy::AfterCapitals
        } else if pending == previous_pending {
            // Let an unfinished piece double before re-encoding it,
            // but wait at most one token's worth of new bytes.
            RetryPolicy::AfterPendingBytes(pending + pending.min(MAX_TOKEN_BYTES))
        } else {
            RetryPolicy::AfterPendingBytes(0)
        };
    }

    /// Leave room for a new batch and the previous tail. A deferred run
    /// can be much longer; replay it in bounded passes once resolved.
    pub(super) fn commit_next(&mut self, input: &TextBuffer, eof: bool) -> ChunkResult<TokenBatch> {
        let bpe = self.bpe()?;
        let source = input.suffix(self.resume_byte);
        let (source, rest) = source.split_at(source.floor_char_boundary(2 * BATCH_BYTES));
        let prefix = self.context.prefix();
        let pending = if prefix.is_empty() {
            Cow::Borrowed(source)
        } else {
            Cow::Owned(format!("{prefix}{source}"))
        };
        let stable = stable_tokens(bpe, &pending, rest, eof)?;
        let ends = self.commit_stable(bpe, &pending, prefix.len(), stable)?;
        Ok(TokenBatch {
            has_more: !rest.is_empty() && !ends.is_empty(),
            ends,
        })
    }

    /// Map the stable prefix back to source offsets. Replayed tokens help
    /// find the next restart boundary but are not committed a second time.
    fn commit_stable(
        &mut self,
        bpe: &CoreBPE,
        text: &str,
        prefix_bytes: usize,
        stable: StablePrefix,
    ) -> ChunkResult<Vec<usize>> {
        let mut ends = Vec::with_capacity(stable.tokens.len());
        let mut consumed = 0;
        let mut resume = 0;
        for token in stable.tokens {
            consumed += bpe.decode_bytes(&[token]).map_err(backend)?.len();
            if consumed <= stable.resume_by_byte && text.is_char_boundary(consumed) {
                resume = consumed;
            }
            let end = self.resume_byte + consumed.saturating_sub(prefix_bytes);
            if end > self.committed_byte {
                self.committed_byte = end;
                ends.push(end);
            }
        }
        if resume < consumed {
            resume = replay_start(text, resume, stable.resume_by_byte);
        }
        if resume > prefix_bytes {
            self.context = ReplayContext::at(bpe, text, resume, consumed)?;
            self.resume_byte += resume - prefix_bytes;
        }
        Ok(ends)
    }
}

/// Encode ordinary source text, retaining the tokenizer's last regex-piece length.
pub(super) fn encode(bpe: &CoreBPE, text: &str) -> ChunkResult<Encoding> {
    let (tokens, last_piece_tokens) = bpe.encode(text, &HashSet::new()).map_err(backend)?;
    Ok(Encoding {
        tokens,
        last_piece_tokens,
    })
}

/// In `o200k_base`, a lowercase letter can join trailing capitals to the
/// preceding uncased piece. Leave alphabetic numerals in groups of three.
fn non_lowercase(ch: char) -> bool {
    ch.is_alphabetic() && !ch.is_lowercase() && !ch.is_numeric()
}

/// Set aside whitespace, trailing capitals and unfinished contractions
/// before finding the last regex piece that could still change.
fn trim_lookahead(text: &str) -> &str {
    let trimmed = text.trim_end().trim_end_matches(non_lowercase);
    match trimmed.rsplit_once('\'') {
        Some((prefix, suffix)) if suffix.len() <= 1 => prefix.trim_end(),
        _ => trimmed,
    }
}

/// A following part can extend the last regex piece. Whitespace can regroup
/// around newlines and an unfinished contraction can join the preceding word.
/// Return the tokens to charge and the latest byte at which to resume.
fn stable_tokens(bpe: &CoreBPE, text: &str, rest: &str, eof: bool) -> ChunkResult<StablePrefix> {
    if eof && rest.is_empty() {
        return Ok(StablePrefix {
            tokens: encode(bpe, text)?.tokens,
            resume_by_byte: text.len(),
        });
    }
    let sample = trim_lookahead(text);
    let mut encoding = encode(bpe, sample)?;
    let stable = encoding.last_piece_start();
    let tail_bytes = text.len() - sample.len() + bpe.decode_bytes(encoding.last_piece()).map_err(backend)?.len();
    // Normally we can resume at a regex boundary. A single word, punctuation
    // or whitespace run can be arbitrarily long, though. Once there's room
    // for both lookahead and left context, stream that run too.
    if tail_bytes < LONG_RUN_BYTES {
        encoding.tokens.truncate(stable);
        return Ok(StablePrefix {
            tokens: encoding.tokens,
            resume_by_byte: text.len() - tail_bytes,
        });
    }

    if sample.len() != text.len() {
        encoding = encode(bpe, text)?;
    }
    // Probe only if there is another regex split inside the unfinished tail.
    let split_capitals = encoding.last_piece_start() > stable && text.ends_with(non_lowercase);
    if split_capitals
        && !rest.is_empty()
        && let Some(next) = after_capitals(rest)?
    {
        // The deciding character can be several batches away. Use it as
        // lookahead without feeding the whole run to the tokenizer at once.
        let resolved = format!("{text}{next}");
        return stable_run(bpe, &resolved, encode(bpe, &resolved)?.tokens, false);
    }
    stable_run(bpe, text, encoding.tokens, split_capitals && !eof)
}

/// Bound replay inside a long run without assuming its regex splits are final.
fn stable_run(bpe: &CoreBPE, text: &str, mut tokens: Vec<Rank>, split_capitals: bool) -> ChunkResult<StablePrefix> {
    // Leave a maximum-width token of lookahead. A UTF-8 token boundary
    // inside a regex piece isn't necessarily a valid restart (e.g. an
    // apostrophe after punctuation can become a contraction). Replay a
    // maximum-width token of left context as well, without charging it again.
    let mut retained = 0;
    while retained < MAX_TOKEN_BYTES {
        let token = tokens.pop().ok_or_else(|| backend("missing token bytes"))?;
        retained += bpe.decode_bytes(&[token]).map_err(backend)?.len();
    }
    let mut end = text.len() - retained;
    if split_capitals {
        // A lowercase continuation can remove the split before an arbitrarily
        // long run of capitals. Only charge the prefix both encodings share.
        let continued = encode(bpe, &format!("{text}a"))?.tokens;
        if let Some(changed) = tokens.iter().zip(&continued).position(|(a, b)| a != b) {
            tokens.truncate(changed);
            end = bpe.decode_bytes(&tokens).map_err(backend)?.len();
        }
    }
    Ok(StablePrefix {
        tokens,
        resume_by_byte: end.saturating_sub(MAX_TOKEN_BYTES),
    })
}
