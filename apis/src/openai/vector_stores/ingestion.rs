// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Streaming ingestion and parsed content contracts.

use std::sync::Arc;

use async_trait::async_trait;

use super::{
    Chunk, ChunkSizes, ContentManifest, DependencyError, DownloadError, EmbeddingProfile, EmbeddingVector,
    FilesHttpClient, IndexError, ServiceError, SourceStream, Stream, TextPart, TokenizerId, VectorIndex,
    VectorStoreCatalog,
};

/// Result of opening or advancing a parser.
pub type ParseResult<T> = Result<T, ParseError>;

/// Failures before or during text extraction.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ParseError {
    /// Preserve the download error even if extraction already produced text.
    #[error("source download failed")]
    Download(#[source] DownloadError),
    /// The document format is unsupported.
    #[error("unsupported file format")]
    UnsupportedFile,
    /// The document is malformed.
    #[error("invalid file")]
    InvalidFile,
    /// Parser failure eligible for retry within the job budget.
    #[error("file parser temporarily unavailable")]
    Transient(#[source] DependencyError),
    /// Permanent dependency failure.
    #[error("file parser failed")]
    Backend(#[source] DependencyError),
}

/// Streaming source-to-text conversion.
#[async_trait]
pub trait FileParser: Send + Sync {
    /// Use the filename from the ingestion claim as a format hint when the
    /// same bytes could represent different formats, such as plain text and HTML.
    /// Emit text in document order and preserve whitespace. A successful stream
    /// must consume the source through clean EOF, even if extraction finishes earlier.
    ///
    /// # Errors
    ///
    /// Return parser and download failures at open or as stream items.
    async fn parse(&self, filename: &str, source: SourceStream) -> ParseResult<Stream<TextPart, ParseError>>;
}

/// Result of advancing or flushing a chunker.
pub type ChunkResult<T> = Result<T, ChunkError>;

/// Failure splitting the parsed text into token-bounded chunks.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ChunkError {
    /// The source exceeded 5,000,000 tokens before counting overlap.
    #[error("source token limit exceeded")]
    TokenLimitExceeded,
    /// The selected tokenizer or chunking operation failed.
    #[error("chunking failed")]
    Backend(#[source] DependencyError),
}

/// One stateful chunker per ingestion claim. Ordinals and UTF-8 byte offsets
/// start at zero and span parser part boundaries. Chunks cover the complete
/// text with byte-identical overlap and no gaps.
pub trait Chunker: Send {
    /// Start a fresh document using the pinned sizes and tokenizer.
    fn new(sizes: ChunkSizes, tokenizer: TokenizerId) -> Self
    where
        Self: Sized;

    /// Supply the next part without inserting a separator.
    ///
    /// # Errors
    ///
    /// Reports tokenization errors or the source token limit.
    fn push(&mut self, text: &str) -> ChunkResult<Vec<Chunk>>;

    /// Flush the final chunks after successful parser and source EOF.
    ///
    /// # Errors
    ///
    /// Reports errors processing the remaining text.
    fn finish(self) -> ChunkResult<Vec<Chunk>>;
}

/// Result of embedding a batch of texts.
pub type EmbeddingResult<T> = Result<T, EmbeddingError>;

/// Failures shared by query and document embedding.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EmbeddingError {
    /// Wrong vector count, dimension or a non-finite component.
    #[error("invalid embedding response")]
    InvalidResponse,
    /// Temporary dependency failure.
    #[error("embedder temporarily unavailable")]
    Transient(#[source] DependencyError),
    /// Permanent dependency failure.
    #[error("embedding failed")]
    Backend(#[source] DependencyError),
}

/// Shared embedding provider for ingestion and search.
#[async_trait]
pub trait Embedder: Send + Sync {
    /// Produce one finite vector of the profile's dimension per input, in order.
    ///
    /// # Errors
    ///
    /// Reports provider failures or invalid output.
    async fn embed(&self, profile: &EmbeddingProfile, texts: &[&str]) -> EmbeddingResult<Vec<EmbeddingVector>>;
}

/// Reconstruct parsed text on demand, emitting only the unseen suffix of
/// each chunk. No previously emitted text needs to be retained.
pub trait ContentAssembler: Send + Sync {
    /// Check ordinal continuity, byte arithmetic, coverage and UTF-8 slice
    /// boundaries. Verify both manifest counts at EOF. Surface any mismatch
    /// or index read failure as a backend error in the returned stream.
    fn assemble(&self, chunks: Stream<Chunk, IndexError>, manifest: ContentManifest) -> Stream<TextPart, ServiceError>;
}

/// Shared dependencies of the worker that ingests claimed attachments.
/// Download directly with [`FilesHttpClient::get_content`]. A download 404
/// is terminal, as are other permanent or exhausted download failures. Skip
/// sealing and report `server_error` for a still-live attachment.
pub struct IngestionWorker {
    /// Claims, lease renewals and publication.
    pub catalog: Arc<dyn VectorStoreCatalog>,
    /// Source download using the claim's trusted owner.
    pub files: Arc<dyn FilesHttpClient>,
    /// Streaming text extraction using the claim's filename.
    pub parser: Arc<dyn FileParser>,
    /// Batch embedding with the pinned profile.
    pub embedder: Arc<dyn Embedder>,
    /// Generation writes and sealing.
    pub index: Arc<dyn VectorIndex>,
}
