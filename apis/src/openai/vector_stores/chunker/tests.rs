// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Streaming token windows over the concatenated parser output.

use tiktoken_rs::CoreBPE;

use super::{
    BATCH_BYTES, Chunk, ChunkError, ChunkSizes, Chunker as _, DefaultChunker, MAX_TOKEN_BYTES, SOURCE_TOKEN_LIMIT,
    TokenizerId,
};

/// Independent whole-text tokenizers for both supported profiles.
fn tokenizers() -> [(&'static str, &'static CoreBPE); 2] {
    [
        ("cl100k_base", tiktoken_rs::cl100k_base_singleton()),
        ("o200k_base", tiktoken_rs::o200k_base_singleton()),
    ]
}

/// Collect both incremental output and the EOF flush.
fn chunks(sizes: ChunkSizes, encoding: &str, parts: impl IntoIterator<Item = impl AsRef<str>>) -> Vec<Chunk> {
    let mut chunker = DefaultChunker::new(sizes, TokenizerId(encoding.into()));
    let mut chunks = Vec::new();
    for part in parts {
        chunks.extend(chunker.push(part.as_ref()).unwrap());
    }
    chunks.extend(chunker.finish().unwrap());
    chunks
}

#[test]
fn empty_input_and_empty_parts_do_not_add_content() {
    let empty = DefaultChunker::new(ChunkSizes::AUTO, TokenizerId("cl100k_base".into()));
    assert!(empty.finish().unwrap().is_empty());
    assert!(chunks(ChunkSizes::AUTO, "cl100k_base", ["", ""]).is_empty());
    let parts = [" \t", "caf", "", "é", "\r", "\n\n "];
    assert_eq!(
        chunks(ChunkSizes::AUTO, "cl100k_base", parts),
        [Chunk {
            ordinal: 0,
            start_byte: 0,
            text: parts.concat(),
        }]
    );
}

#[test]
fn streams_full_windows_and_does_not_flush_just_overlap() {
    // Each " a" is one token. Three windows at stride 75 cover exactly 250 tokens.
    let sizes = ChunkSizes::new(100, 25).unwrap();
    let mut chunker = DefaultChunker::new(sizes, TokenizerId("cl100k_base".into()));
    let mut chunks = chunker.push(&" a".repeat(210)).unwrap();
    assert_eq!(chunks.len(), 2);
    chunks.extend(chunker.push(&" a".repeat(40)).unwrap());
    chunks.extend(chunker.finish().unwrap());
    assert_eq!(chunks.len(), 3);
    for (i, chunk) in chunks.iter().enumerate() {
        assert_eq!(chunk.ordinal, u32::try_from(i).unwrap());
        assert_eq!(chunk.start_byte, u64::from(chunk.ordinal) * 150);
        assert_eq!(chunk.text, " a".repeat(100));
    }
}

#[test]
fn replay_and_overlap_can_each_hold_back_input_discard() {
    // Eight 'a's per token. Commit exactly one full window with a token's
    // worth of lookahead and replay the preceding context on the next pass.
    let text = "a".repeat(100 * 8 + MAX_TOKEN_BYTES);
    let bpe = tiktoken_rs::cl100k_base_singleton();
    for overlap in [0, 25] {
        let sizes = ChunkSizes::new(100, overlap).unwrap();
        let mut chunker = DefaultChunker::new(sizes, TokenizerId("cl100k_base".into()));
        let mut windows = chunker.push(&text).unwrap();
        assert_eq!(windows.len(), 1);
        assert_eq!(chunker.source_tokens, 100);
        assert_eq!(chunker.tokenizer.committed_byte, windows[0].text.len());

        let resume = chunker.tokenizer.resume_byte;
        let start = chunker.window.start_byte;
        if overlap == 0 {
            assert!(resume < start);
            assert_eq!(chunker.input.start_byte, resume);
        } else {
            assert!(start < resume);
            assert_eq!(chunker.input.start_byte, start);
        }
        chunker.advance(true, &mut windows).unwrap();
        assert_eq!(chunker.source_tokens, bpe.count_ordinary(&text));
        assert_eq!(windows[1].text, text.get(start..).unwrap());
    }
}

#[test]
fn tiny_parts_accumulate_after_a_stalled_word() {
    let sizes = ChunkSizes::new(100, 0).unwrap();
    let mut chunker = DefaultChunker::new(sizes, TokenizerId("cl100k_base".into()));
    let word = "a".repeat(100);
    assert!(chunker.push(&word).unwrap().is_empty());

    // Starting another word makes the first one stable. An immediate
    // retry would charge it, even though no window is ready yet.
    assert!(chunker.push(" ").unwrap().is_empty());
    for _ in 0..32 {
        assert!(chunker.push("a").unwrap().is_empty());
    }
    assert_eq!(chunker.tokenizer.committed_byte, 0);

    let mut windows = Vec::new();
    for _ in 32..2048 {
        windows.extend(chunker.push("a").unwrap());
    }
    assert!(!windows.is_empty());
    windows.extend(chunker.finish().unwrap());
    let text = format!("{word} {}", "a".repeat(2048));
    assert_eq!(windows, chunks(sizes, "cl100k_base", [text]));
}

#[test]
fn tokenizer_and_utf8_boundaries_control_chunk_ends_and_overlap() {
    // 🙂 spans two cl100k tokens but only one o200k token. Neither the end
    // nor the overlap can cut it in half, even with odd token counts.
    let text = "🙂".repeat(110);
    let sizes = ChunkSizes::new(101, 3).unwrap();
    let cl = chunks(sizes, "cl100k_base", [text.as_str()]);
    assert_eq!(cl.len(), 3);
    assert_eq!(cl[0].text, "🙂".repeat(50));
    assert_eq!(cl[1].start_byte, 49 * 4);
    assert_eq!(cl[1].text, "🙂".repeat(50));
    assert_eq!(cl[2].start_byte, 98 * 4);
    assert_eq!(cl[2].text, "🙂".repeat(12));
    let o = chunks(sizes, "o200k_base", [text.as_str()]);
    assert_eq!(o.len(), 2);
    assert_eq!(o[0].text, "🙂".repeat(101));
    assert_eq!(o[1].start_byte, 98 * 4);
    assert_eq!(o[1].text, "🙂".repeat(12));
}

#[test]
fn overlap_limit_applies_to_the_standalone_suffix() {
    // After a backtick, the apostrophe and "should" are two tokens. On its
    // own, "'should" is three: "'s", "h", "ould".
    let text = format!("{}`'should'`", " a".repeat(97));
    let sizes = ChunkSizes::new(100, 2).unwrap();
    for (name, bpe) in tokenizers() {
        let windows = chunks(sizes, name, [&text]);
        assert_eq!(windows.len(), 2);
        assert!(windows[0].text.ends_with("`'should"));
        let start = usize::try_from(windows[1].start_byte).unwrap();
        let shared = windows[0].text.get(start..).unwrap();
        assert!(!shared.is_empty());
        assert!(bpe.count_ordinary(shared) <= 2, "{name}: {shared:?}");
        assert_eq!(windows[1].text, text.get(start..).unwrap());
    }
}

#[test]
fn parser_splits_do_not_change_boundaries_or_source_bytes() {
    let text = " It's 1234 café\r\n  \n👋世界e\u{301} <|endoftext|>\t".repeat(240);
    for (name, bpe) in tokenizers() {
        for overlap in [0, 50] {
            let sizes = ChunkSizes::new(100, overlap).unwrap();
            let whole = chunks(sizes, name, [text.as_str()]);
            let parts = text.chars().map(String::from);
            assert_eq!(chunks(sizes, name, parts), whole);
            let mut covered = 0;
            for (i, chunk) in whole.iter().enumerate() {
                let start = usize::try_from(chunk.start_byte).unwrap();
                assert_eq!(chunk.ordinal, u32::try_from(i).unwrap());
                assert!(start <= covered);
                assert!(bpe.count_ordinary(text.get(start..covered).unwrap()) <= overlap as usize);
                assert!(start + chunk.text.len() > covered);
                assert!(text.get(start..).unwrap().starts_with(&chunk.text));
                assert!(bpe.count_ordinary(&chunk.text) <= 100);
                covered = start + chunk.text.len();
            }
            assert_eq!(covered, text.len());
        }
    }
}

#[test]
fn o200k_parser_splits_preserve_tokens_and_windows_when_regex_pieces_merge() {
    // Without the lowercase 'b', the uncased letters and "AV" are separate
    // regex pieces. With it, one token spans both pieces.
    let text = format!("{} 亚洲AVb a", " a".repeat(98));
    let sizes = ChunkSizes::new(100, 0).unwrap();
    let bpe = tiktoken_rs::o200k_base_singleton();
    let tokens = bpe.encode_ordinary(&text);
    let (head, tail) = tokens.split_at(sizes.max_tokens() as usize);
    let head = bpe.decode(head).unwrap();
    let start_byte = head.len() as u64;
    let expected = [
        Chunk {
            ordinal: 0,
            start_byte: 0,
            text: head,
        },
        Chunk {
            ordinal: 1,
            start_byte,
            text: bpe.decode(tail).unwrap(),
        },
    ];
    for (split, _) in text.char_indices() {
        let (first, second) = text.split_at(split);
        let mut chunker = DefaultChunker::new(sizes, TokenizerId("o200k_base".into()));
        let mut windows = chunker.push(first).unwrap();
        windows.extend(chunker.push(second).unwrap());
        chunker.advance(true, &mut windows).unwrap();
        assert_eq!(chunker.source_tokens, tokens.len(), "split at byte {split}");
        assert_eq!(windows, expected, "split at byte {split}");
    }
}

#[test]
fn o200k_regrouping_at_a_parser_split_fits_the_exact_source_limit() {
    // The lowercase 'b' can join the capitals to the preceding piece even
    // when the split is well beyond a maximum-width token of lookahead.
    let sizes = ChunkSizes::new(100, 0).unwrap();
    let bpe = tiktoken_rs::o200k_base_singleton();
    for first in [
        format!("{} 亚洲AV", " a".repeat(97)),
        format!("{} 亚洲AV{}", " a".repeat(48), "A".repeat(384)),
    ] {
        let text = format!("{first}b a");
        let count = bpe.count_ordinary(&text);
        assert_eq!(count, 100);
        for prior in [0, SOURCE_TOKEN_LIMIT - count] {
            let mut chunker = DefaultChunker::new(sizes, TokenizerId("o200k_base".into()));
            chunker.source_tokens = prior;
            let mut windows = chunker.push(&first).unwrap();
            windows.extend(chunker.push("b a").unwrap());
            chunker.advance(true, &mut windows).unwrap();
            assert_eq!(chunker.source_tokens, prior + count);
            assert_eq!(windows.len(), 1);
            assert_eq!(windows[0].text, text);
        }
    }
}

#[test]
fn o200k_capitals_can_remain_unresolved_across_batches() {
    let bpe = tiktoken_rs::o200k_base_singleton();
    let sizes = ChunkSizes::new(100, 0).unwrap();
    let prefix = " a".repeat(99);
    let first = format!("{prefix} 亚洲AV{}", "A".repeat(3 * BATCH_BYTES));
    // Titlecase U+01C5 also keeps the split open until the following 'b'.
    for last in ["b a", "\u{01c5}b a", " a", ""] {
        let mut chunker = DefaultChunker::new(sizes, TokenizerId("o200k_base".into()));
        // The 100th token depends on what follows the capitals.
        assert!(chunker.push(&first).unwrap().is_empty());
        let mut windows = chunker.push(last).unwrap();
        assert_eq!(windows.is_empty(), last.is_empty());
        chunker.advance(true, &mut windows).unwrap();

        let text = format!("{first}{last}");
        assert_eq!(chunker.source_tokens, bpe.count_ordinary(&text));
        // Without the following lowercase letter, 亚洲AV costs two tokens
        // in the standalone window even if the source token spans both.
        assert_eq!(windows[0].text, format!("{prefix} 亚洲"));
        assert_eq!(
            windows.iter().map(|chunk| chunk.text.as_str()).collect::<String>(),
            text
        );
    }
}

#[test]
fn unresolved_capitals_cannot_outgrow_the_remaining_source_budget() {
    let mut chunker = DefaultChunker::new(ChunkSizes::AUTO, TokenizerId("o200k_base".into()));
    let first = format!(" 亚洲AV{}", "A".repeat(3 * MAX_TOKEN_BYTES));
    // Give the unresolved run just enough room at maximum token width.
    chunker.source_tokens = SOURCE_TOKEN_LIMIT - first.len().div_ceil(MAX_TOKEN_BYTES);
    assert!(chunker.push(&first).unwrap().is_empty());
    assert!(matches!(
        chunker.push(&"A".repeat(MAX_TOKEN_BYTES)),
        Err(ChunkError::TokenLimitExceeded)
    ));
}

#[test]
fn alphabetic_numerals_preserve_number_groups_across_parser_splits() {
    // Treating Roman numerals as a long word can restart tokenization
    // inside a group of three, shifting the following ASCII digit groups.
    let sizes = ChunkSizes::new(100, 0).unwrap();
    let numerals = "Ⅰ".repeat(130);
    let digits = "12345".repeat(100);
    let text = format!("{numerals}{digits}");
    for (name, bpe) in tokenizers() {
        let mut chunker = DefaultChunker::new(sizes, TokenizerId(name.into()));
        let mut windows = chunker.push(&numerals).unwrap();
        windows.extend(chunker.push(&digits).unwrap());
        chunker.advance(true, &mut windows).unwrap();
        assert_eq!(chunker.source_tokens, bpe.count_ordinary(&text), "{name}");
        assert_eq!(windows, chunks(sizes, name, [&text]), "{name}");
    }
}

#[test]
fn unsupported_tokenizer_fails_even_without_input() {
    let new = || DefaultChunker::new(ChunkSizes::AUTO, TokenizerId("unknown".into()));
    assert!(matches!(new().push(""), Err(ChunkError::Backend(_))));
    assert!(matches!(new().push("input"), Err(ChunkError::Backend(_))));
    assert!(matches!(new().finish(), Err(ChunkError::Backend(_))));
}

#[test]
fn long_unbroken_runs_stream_even_when_tokens_straddle_characters() {
    // In cl100k the middle tokens in this run each contain the last byte
    // of one Khmer letter and the first two bytes of the next letter.
    // Even a full 64 KiB batch has no interior UTF-8 token boundary.
    let letter = "ធ";
    let count = 21_846;
    let text = letter.repeat(count);
    assert_eq!(text.len(), 65_538);
    let bpe = tiktoken_rs::cl100k_base_singleton();
    let sizes = ChunkSizes::new(100, 0).unwrap();
    let mut chunker = DefaultChunker::new(sizes, TokenizerId("cl100k_base".into()));
    let mut windows = chunker.push(&text).unwrap();
    assert!(!windows.is_empty());
    assert_eq!(windows[0].text, letter.repeat(99));
    chunker.advance(true, &mut windows).unwrap();
    assert_eq!(chunker.source_tokens, bpe.count_ordinary(&text));
    assert_eq!(
        windows,
        chunks(sizes, "cl100k_base", std::iter::repeat_n(letter, count))
    );
    assert_eq!(
        windows.iter().map(|chunk| chunk.text.as_str()).collect::<String>(),
        text
    );
}

#[test]
fn counting_across_unaligned_tokens_preserves_word_context() {
    // The first two Georgian letters merge differently at the start of a
    // word. Restarting at a partial character would undercount this run.
    let text = "რუ".repeat(93);
    let bpe = tiktoken_rs::o200k_base_singleton();
    let sizes = ChunkSizes::new(101, 23).unwrap();
    let mut chunker = DefaultChunker::new(sizes, TokenizerId("o200k_base".into()));
    let mut windows = Vec::new();
    for ch in text.chars() {
        windows.extend(chunker.push(ch.encode_utf8(&mut [0; 4])).unwrap());
    }
    chunker.advance(true, &mut windows).unwrap();
    assert_eq!(chunker.source_tokens, bpe.count_ordinary(&text));
    assert_eq!(windows, chunks(sizes, "o200k_base", [&text]));
}

#[test]
fn source_accounting_matches_whole_document_tokenization_across_batches() {
    let sizes = ChunkSizes::new(100, 50).unwrap();
    for (name, bpe) in tokenizers() {
        for pattern in [" café!\twe'll meet\r\n<|endoftext|> ", "😀", " ", "A"] {
            let text = pattern.repeat(2 * BATCH_BYTES / pattern.len() + 1);
            let mut chunker = DefaultChunker::new(sizes, TokenizerId(name.into()));
            let mut windows = chunker.push(&text).unwrap();
            assert!(
                text.len() - chunker.tokenizer.committed_byte < BATCH_BYTES,
                "{name}: {pattern:?}"
            );
            chunker.advance(true, &mut windows).unwrap();
            assert_eq!(chunker.source_tokens, bpe.count_ordinary(&text), "{name}: {pattern:?}");
        }
    }
}

/// Compare one push and a split just before the last byte with the full encoding.
fn assert_single_window_replay(text: &str, max_tokens: u32) {
    let sizes = ChunkSizes::new(max_tokens, 0).unwrap();
    let (first, last) = text.split_at(text.len() - 1);
    for (name, bpe) in tokenizers() {
        let tokens = bpe.encode_ordinary(text);
        assert_eq!(tokens.len(), max_tokens as usize, "{name}");
        let expected = [Chunk {
            ordinal: 0,
            start_byte: 0,
            text: bpe.decode(&tokens).unwrap(),
        }];
        for parts in [&[first, last][..], &[text]] {
            let mut chunker = DefaultChunker::new(sizes, TokenizerId(name.into()));
            let mut windows = Vec::new();
            for part in parts {
                windows.extend(chunker.push(part).unwrap());
            }
            // Flush as in finish(), keeping the chunker to inspect its source count.
            chunker.advance(true, &mut windows).unwrap();
            assert_eq!(chunker.source_tokens, tokens.len(), "{name}: parts={}", parts.len());
            assert_eq!(windows, expected, "{name}: parts={}", parts.len());
        }
    }
}

#[test]
fn replay_before_a_contraction_preserves_word_context() {
    // At 384 bytes replay starts at the apostrophe. In o200k the word
    // consumes "'T"; losing it shifts every subsequent "TT" token.
    let text = format!("{}'{}", "a".repeat(128), "T".repeat(255));
    assert_single_window_replay(&text, 144);
}

#[test]
fn replay_inside_a_contraction_keeps_the_apostrophe() {
    // The apostrophe and "VE" are separate tokens in one regex piece.
    let text = format!("{}'VE{}", "a".repeat(127), "T".repeat(254));
    assert_single_window_replay(&text, 146);
}

#[test]
fn replay_before_an_apostrophe_preserves_punctuation_context() {
    // Here the apostrophe belongs to the periods, not to a contraction.
    let text = format!("{}'VE{}", ".".repeat(128), "T".repeat(253));
    assert_single_window_replay(&text, 131);
}

#[test]
fn long_runs_preserve_regex_context_at_token_boundaries() {
    // The apostrophe belongs to the punctuation run. Restarting at it
    // would turn two tokens into the single contraction "'s".
    let text = format!("{}'s{}", ".".repeat(256), " ".repeat(126));
    let sizes = ChunkSizes::new(100, 0).unwrap();
    for (name, bpe) in tokenizers() {
        let count = bpe.count_ordinary(&text);
        assert_eq!(count, 8, "{name}");
        let mut chunker = DefaultChunker::new(sizes, TokenizerId(name.into()));
        let mut windows = chunker.push(&text).unwrap();
        chunker.advance(true, &mut windows).unwrap();
        assert_eq!(chunker.source_tokens, count, "{name}");

        // Fill a window through the periods so the next one starts at
        // the apostrophe, with no overlap to supply the missing context.
        let prefix = " a".repeat(96);
        let mut over = DefaultChunker::new(sizes, TokenizerId(name.into()));
        over.source_tokens = SOURCE_TOKEN_LIMIT - bpe.count_ordinary(&prefix) - count + 1;
        over.push(&prefix).unwrap();
        assert_eq!(over.push(&text).unwrap().len(), 1, "{name}");
        assert!(matches!(over.finish(), Err(ChunkError::TokenLimitExceeded)), "{name}");
    }
}

#[test]
fn punctuation_context_can_outlast_the_replay_buffer() {
    // Starting inside these runs can treat newlines as whitespace, slashes
    // as fresh punctuation, or combining marks as part of a word.
    let sizes = ChunkSizes::new(100, 0).unwrap();
    for (first, last) in [
        (format!("!!{}", "\n".repeat(257)), format!(" \n{}", " ".repeat(123))),
        (format!("<\n{}", "/".repeat(385)), "...".into()),
        (format!("..{}", "\u{301}".repeat(254)), "'s".into()),
    ] {
        let text = format!("{first}{last}");
        for (name, bpe) in tokenizers() {
            let mut chunker = DefaultChunker::new(sizes, TokenizerId(name.into()));
            let mut windows = chunker.push(&first).unwrap();
            windows.extend(chunker.push(&last).unwrap());
            chunker.advance(true, &mut windows).unwrap();
            assert_eq!(chunker.source_tokens, bpe.count_ordinary(&text), "{name}: {last:?}");
            let joined = windows.iter().map(|chunk| chunk.text.as_str()).collect::<String>();
            assert_eq!(joined, text, "{name}: {last:?}");
        }
    }
}

#[test]
fn a_partial_word_can_shrink_to_fit_the_remaining_budget() {
    // "javascrip" costs four tokens, but "javascript" costs just one.
    let partial = || {
        let mut chunker = DefaultChunker::new(ChunkSizes::AUTO, TokenizerId("cl100k_base".into()));
        chunker.source_tokens = SOURCE_TOKEN_LIMIT - 1;
        assert!(chunker.push("javascrip").unwrap().is_empty());
        chunker
    };
    assert!(matches!(partial().finish(), Err(ChunkError::TokenLimitExceeded)));
    assert!(matches!(partial().push(" a"), Err(ChunkError::TokenLimitExceeded)));

    let mut completed = partial();
    assert!(completed.push("t").unwrap().is_empty());
    assert_eq!(completed.finish().unwrap()[0].text, "javascript");
}

#[test]
fn source_limit_counts_the_unsplit_document_not_overlap() {
    let sizes = ChunkSizes::new(100, 50).unwrap();
    // Start near the real limit without tokenizing five million test tokens.
    let near_limit = || {
        let mut chunker = DefaultChunker::new(sizes, TokenizerId("cl100k_base".into()));
        chunker.source_tokens = 5_000_000 - 250;
        chunker
    };
    let mut exact = near_limit();
    let mut windows = exact.push(&" a".repeat(200)).unwrap();
    windows.extend(exact.push(&" a".repeat(50)).unwrap());
    windows.extend(exact.finish().unwrap());
    assert_eq!(windows.len(), 4);

    let mut over = near_limit();
    over.push(&" a".repeat(200)).unwrap();
    assert!(matches!(
        over.push(&" a".repeat(51)),
        Err(ChunkError::TokenLimitExceeded)
    ));

    // The final regex piece may have multiple tokens which cannot be charged
    // until EOF. The emoji alone is two tokens with this encoding.
    let mut trailing = near_limit();
    trailing.push(&" a".repeat(249)).unwrap();
    trailing.push("🙂").unwrap();
    assert!(matches!(trailing.finish(), Err(ChunkError::TokenLimitExceeded)));
}
