// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Records exchanged with the [vector store catalog](super::VectorStoreCatalog).
//! The catalog assigns all timestamps in Unix seconds.

use std::time::Duration;

use super::{
    AttachmentKey, AttachmentState, Attributes, Change, ChunkSizes, EmbeddingProfile, ExpirationPolicy, FileCounts,
    FileId, FileStatus, GenerationKey, IngestionFailure, LeaseToken, ListOptions, Metadata, ReportedChunking,
    SearchScope, StoreStatus, VectorStoreId,
};
use crate::StateOwner;

/// Initial settings after resolving the store name.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NewStoreSettings {
    /// Empty when omitted on creation.
    pub name: String,
    /// Optional description supplied at creation.
    pub description: Option<String>,
    /// Store metadata.
    pub metadata: Option<Metadata>,
    /// Initially anchored at creation time.
    pub expiration: Option<ExpirationPolicy>,
}

/// Settings that can change after creation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StoreChanges {
    /// Clearing sets the name to the empty string.
    pub name: Change<String>,
    /// Replace or clear all metadata, or leave it unchanged.
    pub metadata: Change<Metadata>,
    /// Changing the policy preserves the activity anchor.
    pub expiration: Change<ExpirationPolicy>,
}

/// Visible store and aggregates from the same catalog snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoreRecord {
    /// Public store identifier.
    pub id: VectorStoreId,
    /// Resolved store name.
    pub name: String,
    /// Description supplied at creation.
    pub description: Option<String>,
    /// Current store metadata.
    pub metadata: Option<Metadata>,
    /// Policy used to compute the deadline.
    pub expiration: Option<ExpirationPolicy>,
    /// Creation time.
    pub created_at: i64,
    /// Last successful search, if any.
    pub last_active_at: Option<i64>,
    /// Expiry deadline, absent without a policy.
    pub expires_at: Option<i64>,
    /// Effective status, including expiry before the sweep.
    pub status: StoreStatus,
    /// Counts of visible attachments by state.
    pub file_counts: FileCounts,
    /// Sum of published bytes for visible attachments.
    pub usage_bytes: u64,
}

/// Inputs to admission after the service verifies access through the Files API.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NewAttachment {
    /// Public identifier of the source file.
    pub file_id: FileId,
    /// Filename returned by Files, saved with this membership for ingestion and search.
    pub filename: String,
    /// Initial filterable attributes.
    pub attributes: Option<Attributes>,
    /// Effective chunk sizes pinned for ingestion.
    pub chunking: ChunkSizes,
}

/// Visible membership and its ingestion state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttachmentRecord {
    /// Store and source file identifiers.
    pub key: AttachmentKey,
    /// Time of attachment.
    pub created_at: i64,
    /// Current filterable attributes.
    pub attributes: Option<Attributes>,
    /// Effective strategy, possibly absent on legacy attachments.
    pub chunking: Option<ReportedChunking>,
    /// Ingestion state with any published usage or terminal failure.
    pub state: AttachmentState,
}

/// A page request with tenant-scoped store cursors.
pub type StoreListQuery = ListOptions<VectorStoreId>;

/// A page request with file cursors scoped to one store.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttachmentListQuery {
    /// Ordering, cursors and page size.
    pub page: ListOptions<FileId>,
    /// Restrict results to this ingestion status when supplied.
    pub status: Option<FileStatus>,
}

/// A page of visible catalog records.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordPage<T> {
    /// Records in the requested order.
    pub items: Vec<T>,
    /// Whether more records are available.
    pub has_more: bool,
}

/// Trusted inputs retained across retries of an ingestion job.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IngestionInput {
    /// Trusted owner for the Files download. Jobs retain no client headers or credentials.
    pub owner: StateOwner,
    /// Membership being indexed.
    pub key: AttachmentKey,
    /// Filename saved at admission, used as a format hint on every attempt.
    pub filename: String,
    /// Chunk sizes resolved at admission.
    pub chunking: ChunkSizes,
    /// Store profile used for both ingestion and search.
    pub profile: EmbeddingProfile,
}

/// Lease for a single ingestion attempt.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IngestionClaim {
    /// Fresh generation reserved for this attempt.
    pub generation: GenerationKey,
    /// Token required for renewal and completion.
    pub lease: LeaseToken,
    /// Inputs pinned to the job.
    pub input: IngestionInput,
}

/// Totals used to verify that a parsed content stream ended cleanly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ContentManifest {
    /// Number of chunks, including the final flush, counted once each.
    pub chunk_count: u32,
    /// UTF-8 length of parsed text before chunk overlap.
    pub parsed_text_bytes: u64,
}

/// Disposition of a claimed generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IngestionOutcome {
    /// Publish the sealed generation for content and search together.
    Publish {
        /// Indexed text and embedding bytes reported by the index.
        usage_bytes: u64,
        /// Totals measured by the worker during ingestion.
        manifest: ContentManifest,
    },
    /// Retire this generation and retry after the delay without extending the ingestion deadline.
    RetryAfter(Duration),
    /// Retire this generation, record the terminal failure and start failure retention.
    Fail(IngestionFailure),
}

/// A published generation and its matching manifest, read atomically.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublishedContent {
    /// Sealed generation to open.
    pub generation: GenerationKey,
    /// Expected totals for this generation.
    pub manifest: ContentManifest,
}

/// Inputs for one search attempt.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedSearch {
    /// Binds the tenant, store, filter and search revision.
    pub scope: SearchScope,
    /// Profile to use when embedding the queries.
    pub profile: EmbeddingProfile,
}

/// How to finalize hits when the search revision has changed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OnRevisionChange {
    /// Report the revision change so the caller can prepare a fresh scope.
    Retry,
    /// On the second attempt, keep only hits that remain eligible.
    ReturnCurrentlyEligible,
}

/// Lease to discard one retired generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CleanupClaim {
    /// Retired generation to discard and fence against further writes.
    pub generation: GenerationKey,
    /// Token required to acknowledge this cleanup.
    pub lease: LeaseToken,
}
