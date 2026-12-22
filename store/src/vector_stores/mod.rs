// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Vector store persistence contracts. For each search attempt the catalog
//! supplies a generation source for the index and a finalizer for the searcher.
//! Only the catalog can publish a generation or authorize its cleanup.

mod catalog;
mod error;
mod index;
mod records;
mod search;
#[cfg(test)]
mod tests;
mod types;

pub use catalog::VectorStoreCatalog;
pub use error::{
    CatalogError, CatalogResult, CursorSide, DependencyError, IngestionFailure, IngestionFailureCode, LimitKind,
    PositiveSeconds, SafeClientMessage,
};
pub use index::{
    Candidate, Chunk, EmbeddedChunk, EmbeddingVector, IndexError, IndexResult, IndexedUsage, Stream, VectorIndex,
};
pub use records::{
    AttachmentListQuery, AttachmentRecord, CleanupClaim, ContentManifest, IngestionClaim, IngestionInput,
    IngestionOutcome, NewAttachment, NewStoreSettings, PublishedContent, RecordPage, StoreChanges, StoreListQuery,
    StoreRecord,
};
pub use search::{
    AttributeFilter, ComparisonOp, EmbeddingProfile, GenerationSource, GenerationStream, MembershipOp, MembershipValue,
    ModelId, OnRevisionChange, PreparedSearch, ProfileId, Score, SearchFileInfo, SearchFiles, TokenizerId,
};
pub use types::{
    AttachmentKey, AttachmentPolicy, AttachmentState, AttributeValue, Attributes, Change, ChunkSizes, ExpirationPolicy,
    FileCounts, FileId, FileStatus, GenerationKey, IntegerIn, LeaseToken, ListOptions, Metadata, ReportedChunking,
    StoreStatus, VectorStoreId,
};
