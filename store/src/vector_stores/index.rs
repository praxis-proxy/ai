// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Generation-scoped chunk storage and retrieval.

use std::cmp::Ordering;

use async_trait::async_trait;
use futures_core::stream::BoxStream;

use super::{CatalogError, DependencyError, GenerationKey, GenerationSource, Score};

/// An owned, backpressured stream that may fail after opening.
pub type Stream<T, E> = BoxStream<'static, Result<T, E>>;

/// An exact UTF-8 slice of the concatenated parser output.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Chunk {
    /// Consecutive position within the generation, starting at zero.
    pub ordinal: u32,
    /// Zero-based UTF-8 byte offset in parsed text.
    pub start_byte: u64,
    /// Full chunk text, including overlap.
    pub text: String,
}

/// One embedding with finite components in the profile's dimension order.
pub type EmbeddingVector = Vec<f32>;

/// Text and its embedding at the same position in an ingestion batch.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddedChunk {
    /// Original chunk with its ordinal and byte offset.
    pub chunk: Chunk,
    /// Embedding for this chunk.
    pub vector: EmbeddingVector,
}

/// Usage returned by sealing a generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexedUsage {
    /// Total bytes for indexed text and embeddings.
    pub bytes: u64,
}

/// A scored chunk identified by generation and ordinal.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// Eligible generation returned by the catalog.
    pub generation: GenerationKey,
    /// Retrieved chunk, including any overlap.
    pub chunk: Chunk,
    /// Similarity or reranking score.
    pub score: Score,
}

impl Candidate {
    /// Sort highest scores first, breaking ties by generation and chunk ordinal
    /// both across index batches and after merging multiple queries.
    #[must_use]
    pub fn rank_order(&self, other: &Self) -> Ordering {
        other
            .score
            .get()
            .total_cmp(&self.score.get())
            .then_with(|| self.generation.cmp(&other.generation))
            .then_with(|| self.chunk.ordinal.cmp(&other.chunk.ordinal))
    }
}

/// Result of an index operation.
pub type IndexResult<T> = Result<T, IndexError>;

/// Index failures, including errors delivered by an open reader.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum IndexError {
    /// The index snapshot lacks the generation or its seal.
    /// For content reads, recheck catalog visibility.
    #[error("generation not found")]
    GenerationMissing,
    /// A write conflicts with a previous write, seal or discard.
    #[error("generation conflict")]
    Conflict,
    /// Opening or reading the catalog's generation stream failed.
    #[error("vector search eligibility check failed")]
    Eligibility(#[from] CatalogError),
    /// Temporary failure that can be retried within the job budget.
    #[error("vector index temporarily unavailable")]
    Transient(#[source] DependencyError),
    /// A permanent storage or read failure.
    #[error("vector index failed")]
    Backend(#[source] DependencyError),
}

/// Storage for immutable published chunks and their embeddings. Sealing
/// makes a generation durable. The catalog controls when it becomes visible.
#[async_trait]
pub trait VectorIndex: Send + Sync {
    /// Write a bounded batch. Replays at an ordinal must match the offset,
    /// text and embedding exactly.
    ///
    /// # Errors
    ///
    /// Reject conflicting writes, sealed or discarded generations and storage failures.
    async fn put_chunks(&self, generation: &GenerationKey, chunks: Vec<EmbeddedChunk>) -> IndexResult<()>;

    /// Finish the generation for both ordered reads and similarity search.
    /// Repeating a seal returns the original usage.
    ///
    /// # Errors
    ///
    /// Fails on a discarded generation or storage error.
    async fn seal(&self, generation: &GenerationKey) -> IndexResult<IndexedUsage>;

    /// Open all chunks once in ordinal order, without loading embeddings.
    /// An empty sealed generation yields a clean, empty stream.
    ///
    /// # Errors
    ///
    /// Report [missing generations](IndexError::GenerationMissing) before open.
    /// After open, concurrent discard must preserve the reader's view or
    /// yield an error. Truncation must never produce a clean EOF.
    async fn open_chunks(&self, generation: &GenerationKey) -> IndexResult<Stream<Chunk, IndexError>>;

    /// Open the [generation stream](GenerationSource::open) for this query.
    /// Restrict ranking to those generations before applying `limit`.
    /// Empty seals and concurrent discards contribute no candidates.
    ///
    /// # Errors
    ///
    /// Fail on an invalid query, a [missing or unsealed generation](IndexError::GenerationMissing),
    /// a retrieval error or any error opening or reading the stream. Never
    /// return partial results.
    async fn nearest(
        &self,
        source: &GenerationSource,
        query: &EmbeddingVector,
        limit: u32,
    ) -> IndexResult<Vec<Candidate>>;

    /// Idempotently discard a retired generation and fence future writes
    /// and seals, even if no chunks have arrived yet.
    ///
    /// # Errors
    ///
    /// Fails if the generation cannot be discarded or fenced.
    async fn discard(&self, generation: &GenerationKey) -> IndexResult<()>;
}
