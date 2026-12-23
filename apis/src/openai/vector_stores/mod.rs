// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! OpenAI Vector Stores API family. With `openai-vector-stores`, the public
//! contracts describe the service, search and ingestion boundaries. Routes
//! remain passthrough until a local implementation is supplied.

pub(crate) mod routes;

#[cfg(feature = "openai-vector-stores")]
mod chunker;
#[cfg(feature = "openai-vector-stores")]
pub(crate) mod contracts;
#[cfg(feature = "openai-vector-stores")]
mod error;
#[cfg(feature = "openai-vector-stores")]
mod files_client;
#[cfg(feature = "openai-vector-stores")]
mod ingestion;
#[cfg(feature = "openai-vector-stores")]
mod model;
#[cfg(feature = "openai-vector-stores")]
mod openapi;
#[cfg(feature = "openai-vector-stores")]
mod reaper;
#[cfg(feature = "openai-vector-stores")]
mod search;
#[cfg(feature = "openai-vector-stores")]
mod service;
#[cfg(test)]
#[cfg(feature = "openai-vector-stores")]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::print_stdout,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests;

#[cfg(feature = "openai-vector-stores")]
pub use chunker::DefaultChunker;
#[cfg(feature = "openai-vector-stores")]
pub use error::{FieldPath, Operation, ServiceError, ServiceResult, ValidationProblem};
#[cfg(feature = "openai-vector-stores")]
pub use files_client::{DownloadError, FileLookupError, FilesHttpClient, SourceFile, SourceStream};
#[cfg(feature = "openai-vector-stores")]
pub use ingestion::{
    ChunkError, ChunkResult, Chunker, ContentAssembler, Embedder, EmbeddingError, EmbeddingResult, FileParser,
    IngestionWorker, ParseError, ParseResult,
};
#[cfg(feature = "openai-vector-stores")]
pub use model::{
    AttachFile, AttachmentInfo, ContentPage, CreateStore, ListFiles, ListPage, RequestedChunking, StoreInfo, TextPart,
    UpdateStore,
};
#[cfg(feature = "openai-vector-stores")]
pub use openapi::implementation_openapi_json;
#[cfg(feature = "openai-vector-stores")]
pub use praxis_ai_store::{
    SortDirection,
    vector_stores::{
        AttachmentKey, AttachmentState, AttributeFilter, AttributeValue, Attributes, Candidate, CatalogError, Change,
        Chunk, ChunkSizes, ComparisonOp, ContentManifest, CursorSide, DependencyError, EmbeddedChunk, EmbeddingProfile,
        EmbeddingVector, ExpirationPolicy, FileCounts, FileId, FileStatus, GenerationKey, IndexError, IndexResult,
        IndexedUsage, IngestionFailure, IngestionFailureCode, IntegerIn, LimitKind, ListOptions, MembershipOp,
        MembershipValue, Metadata, ModelId, NewAttachment, PositiveSeconds, ProfileId, ReportedChunking,
        SafeClientMessage, Score, SearchFileInfo, SearchScope, StoreStatus, Stream, TokenizerId, VectorIndex,
        VectorStoreCatalog, VectorStoreId,
    },
};
#[cfg(feature = "openai-vector-stores")]
pub use reaper::Reaper;
#[cfg(feature = "openai-vector-stores")]
pub use search::{
    DefaultSearcher, NonEmptyList, Ranker, RerankError, RerankResult, Reranker, RewriteError, RewriteResult, Rewriter,
    SearchMatch, SearchPage, SearchRequest, Searcher,
};
#[cfg(feature = "openai-vector-stores")]
pub use service::VectorStoreService;
