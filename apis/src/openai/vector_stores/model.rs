// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Transport-neutral requests and results for the Vector Stores service.
//! Timestamps are Unix seconds.

use super::{
    AttachmentKey, AttachmentState, Attributes, Change, ChunkSizes, ExpirationPolicy, FileCounts, FileId, FileStatus,
    ListOptions, Metadata, ReportedChunking, ServiceError, StoreStatus, Stream, VectorStoreId,
};

/// Strategy requested when admitting files.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RequestedChunking {
    /// Resolve [automatic sizes](ChunkSizes::AUTO) at admission.
    #[default]
    Auto,
    /// Pin the supplied sizes.
    Static(ChunkSizes),
}

/// Create a store and optionally admit initial files as one operation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CreateStore {
    /// Omission resolves to an empty name.
    pub name: Option<String>,
    /// Description retained for the lifetime of the store.
    pub description: Option<String>,
    /// Initial store metadata.
    pub metadata: Option<Metadata>,
    /// Policy initially anchored at creation.
    pub expiration: Option<ExpirationPolicy>,
    /// Up to 500 source files, in request order for field errors.
    pub file_ids: Vec<FileId>,
    /// Applies only to the initial files.
    pub chunking: RequestedChunking,
}

/// Changes to a store. Omitted fields remain unchanged.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct UpdateStore {
    /// Clearing resolves to an empty name.
    pub name: Change<String>,
    /// Replace or clear the whole metadata map.
    pub metadata: Change<Metadata>,
    /// Set or remove the policy without recording activity.
    pub expiration: Change<ExpirationPolicy>,
}

/// Admit a single source for background ingestion.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttachFile {
    /// Source file in the caller's tenant.
    pub file_id: FileId,
    /// Filterable attributes specific to this attachment.
    pub attributes: Option<Attributes>,
    /// Strategy for this attachment.
    pub chunking: RequestedChunking,
}

/// Store information visible to a handler, including effective expiry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StoreInfo {
    /// Public store identifier.
    pub id: VectorStoreId,
    /// Resolved display name.
    pub name: String,
    /// Description supplied on creation.
    pub description: Option<String>,
    /// Current store metadata.
    pub metadata: Option<Metadata>,
    /// Active expiration policy, if configured.
    pub expiration: Option<ExpirationPolicy>,
    /// Creation time.
    pub created_at: i64,
    /// Time of the last successful search.
    pub last_active_at: Option<i64>,
    /// Deadline computed from the current activity anchor.
    pub expires_at: Option<i64>,
    /// Effective lifecycle status.
    pub status: StoreStatus,
    /// Counts of visible memberships.
    pub file_counts: FileCounts,
    /// Published indexed bytes across visible memberships.
    pub usage_bytes: u64,
}

/// One visible membership of a file in a store.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttachmentInfo {
    /// Store and file identifiers.
    pub key: AttachmentKey,
    /// Attachment time.
    pub created_at: i64,
    /// Current filterable attributes.
    pub attributes: Option<Attributes>,
    /// Effective strategy when known, or a legacy strategy.
    pub chunking: Option<ReportedChunking>,
    /// Status and any corresponding usage or failure.
    pub state: AttachmentState,
}

/// File listing within a single store.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ListFiles {
    /// File cursors, order and page size.
    pub page: ListOptions<FileId>,
    /// Optional status from the `filter` query parameter.
    pub status: Option<FileStatus>,
}

/// A page whose first and last IDs are derived from its items.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ListPage<T> {
    /// Visible results in the requested order.
    pub items: Vec<T>,
    /// Whether another page is available.
    pub has_more: bool,
}

/// One text item, preserving the original whitespace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TextPart {
    /// UTF-8 text with no implicit separator between parts.
    pub text: String,
}

/// All parsed content from an already opened publication.
pub struct ContentPage {
    /// Ordered non-overlapping parts. A late error aborts the response body.
    pub parts: Stream<TextPart, ServiceError>,
}
