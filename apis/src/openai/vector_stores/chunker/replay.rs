// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Restore tokenizer regex state across batches without changing the source text.

use std::sync::LazyLock;

use regex::Regex;
use tiktoken_rs::CoreBPE;

use super::{
    ChunkResult, backend,
    tokenizer::{MAX_TOKEN_BYTES, encode},
};

/// Regex state immediately before the bytes we replay.
#[derive(Clone, Copy)]
pub(super) enum ReplayContext {
    /// Restart at a piece boundary.
    None,
    /// A preceding word can consume a contraction.
    Word,
    /// Continue a punctuation run rather than starting a word.
    Punctuation,
    /// A newline continues the punctuation suffix.
    PunctuationNewline,
    /// A slash continues the punctuation suffix after a newline.
    PunctuationSlash,
}

impl ReplayContext {
    /// Synthetic tokenizer input only; these bytes never enter the source.
    pub(super) fn prefix(self) -> &'static str {
        // Both vocabularies encode U+0002 only as an individual token. Two
        // force punctuation rather than the optional one-character word prefix.
        match self {
            Self::None => "",
            Self::Word => "a",
            Self::Punctuation => "\x02\x02",
            Self::PunctuationNewline => "\x02",
            Self::PunctuationSlash => "\x02\r", // CR cannot merge with a slash.
        }
    }

    /// A punctuation run can contain arbitrarily many combining marks or
    /// end in arbitrarily many newlines (and slashes in `o200k_base`). A
    /// contraction, by contrast, may need the preceding word. Ask the pinned
    /// tokenizer which context to restore rather than duplicating its regex.
    pub(super) fn at(bpe: &CoreBPE, text: &str, resume: usize, consumed: usize) -> ChunkResult<Self> {
        if resume == consumed {
            // Normal restart at a regex boundary.
            return Ok(Self::None);
        }
        let (prefix, suffix) = text.split_at(resume);
        let probe = |tail: &str| {
            let encoding = encode(bpe, &format!("{prefix}{tail}"))?;
            bpe.decode_bytes(encoding.last_piece()).map_err(backend)
        };
        if suffix.starts_with('\'') {
            // In o200k a contraction is an optional suffix of a word, while
            // cl100k can match it independently. Probe with a complete contraction.
            return Ok(match probe("'s")?.as_slice() {
                b"s" => Self::Punctuation, // The punctuation run absorbed the apostrophe.
                b"'s" => Self::None,       // A new piece starts at the apostrophe.
                _ => Self::Word,           // The preceding word consumed the contraction.
            });
        }

        // A newline joins punctuation but forms a whitespace piece after other runs.
        let bytes = probe("\n")?.len() - 1;
        let (_, piece) = prefix.split_at(prefix.len() - bytes);
        if piece.trim().is_empty() {
            Ok(Self::None)
        } else if !piece.contains(['\r', '\n']) {
            Ok(Self::Punctuation)
        } else if suffix.starts_with('/') {
            Ok(Self::PunctuationSlash)
        } else if suffix.starts_with(['\r', '\n']) {
            Ok(Self::PunctuationNewline)
        } else {
            Ok(Self::None)
        }
    }
}

/// Choose a bounded restart inside a long regex piece.
pub(super) fn replay_start(text: &str, mut resume: usize, resume_by: usize) -> usize {
    // Some scripts have arbitrarily many tokens straddling characters.
    // Bound the replay even when no nearby token ends on a character.
    if resume_by - resume >= MAX_TOKEN_BYTES {
        resume = text.floor_char_boundary(resume_by);
    }
    // A token can end after the apostrophe or the first of two contraction
    // letters. Back up to the apostrophe to replay the entire suffix.
    let (prefix, suffix) = text.split_at(resume);
    if !suffix.starts_with(char::is_alphabetic) {
        return resume;
    }
    match prefix.as_bytes() {
        [.., b'\''] => resume - 1,
        [.., b'\'', first] if first.is_ascii_alphabetic() => resume - 2,
        _ => resume,
    }
}

/// The first character that decides whether `o200k_base` can join the
/// capitals to the preceding piece (uppercase and titlecase both defer it).
pub(super) fn after_capitals(text: &str) -> ChunkResult<Option<&str>> {
    static NEXT: LazyLock<Result<Regex, regex::Error>> = LazyLock::new(|| Regex::new(r"[^\p{Lu}\p{Lt}]"));
    let next = NEXT.as_ref().map_err(|err| backend(err.clone()))?;
    Ok(next.find(text).map(|m| m.as_str()))
}
