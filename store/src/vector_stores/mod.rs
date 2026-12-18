// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Vector store persistence contracts. The catalog and its compatible index
//! share generation keys and search scopes. Only the catalog can publish a
//! generation or authorize its cleanup.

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
    IngestionOutcome, NewAttachment, NewStoreSettings, OnRevisionChange, PreparedSearch, PublishedContent, RecordPage,
    StoreChanges, StoreListQuery, StoreRecord,
};
pub use search::{
    AttributeFilter, ComparisonOp, EmbeddingProfile, MembershipOp, MembershipValue, ModelId, ProfileId, Score,
    SearchFileInfo, TokenizerId,
};
pub use types::{
    AttachmentKey, AttachmentPolicy, AttachmentState, AttributeValue, Attributes, Change, ChunkSizes, ExpirationPolicy,
    FileCounts, FileId, FileStatus, GenerationKey, IntegerIn, LeaseToken, ListOptions, Metadata, ReportedChunking,
    SearchScope, StoreStatus, VectorStoreId,
};
