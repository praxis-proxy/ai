// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Catalog errors and client-visible ingestion failures.

use std::{error::Error, num::NonZeroU64};

use super::FileStatus;

/// Internal cause retained for diagnostics. Never expose this to a client.
pub type DependencyError = Box<dyn Error + Send + Sync>;

/// A finite duration in whole seconds, always greater than zero.
pub type PositiveSeconds = NonZeroU64;

/// Which cursor failed to resolve.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CursorSide {
    /// The preceding-page cursor.
    Before,
    /// The following-page cursor.
    After,
}

/// Resource whose capacity would be exceeded by admission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LimitKind {
    /// Initial file IDs in a single creation request.
    InitialFiles,
    /// Live file memberships in one store.
    StoreFiles,
}

/// Result of one catalog operation.
pub type CatalogResult<T> = Result<T, CatalogError>;

/// Failures at the durable vector store boundary.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CatalogError {
    /// Store missing or inaccessible to the tenant.
    #[error("vector store not found")]
    StoreMissing,
    /// Membership missing or hidden.
    #[error("attachment not found")]
    AttachmentMissing,
    /// A cursor did not resolve in the requested scope.
    #[error("invalid vector store list cursor")]
    InvalidCursor(CursorSide),
    /// A store name or description contains a NUL character.
    #[error("vector store names and descriptions must not contain U+0000")]
    InvalidSettings,
    /// An attachment attribute key or text value contains a NUL character.
    #[error("attribute keys and text values must not contain U+0000")]
    InvalidAttributes,
    /// A filter contains a NUL character or exceeds the catalog's depth or parameter limit.
    #[error("search filter contains U+0000 or exceeds the nesting or parameter limit")]
    InvalidFilter,
    /// Store expiry is committed or the deadline has been reached.
    #[error("vector store expired")]
    StoreExpired,
    /// No generation is published for this attachment.
    #[error("content not ready")]
    ContentNotReady(FileStatus),
    /// Admission would exceed capacity.
    #[error("vector store limit exceeded")]
    LimitExceeded(LimitKind),
    /// A conflicting operation prevented the transition.
    #[error("vector store conflict")]
    Conflict {
        /// Suggested delay when supplied by a migration.
        retry_after: Option<PositiveSeconds>,
    },
    /// Eligibility changed since preparation. Prepare a new search for the retry.
    #[error("search revision changed")]
    SearchRevisionChanged,
    /// An ingestion or cleanup claim is stale.
    #[error("lease lost")]
    LeaseLost,
    /// The metadata backend failed.
    #[error("vector store catalog failed")]
    Backend(#[source] DependencyError),
}

/// Stable failure code persisted on a failed attachment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub enum IngestionFailureCode {
    /// Unsupported document format.
    UnsupportedFile,
    /// Malformed document or source token limit exceeded.
    InvalidFile,
    /// Ingestion timed out or a dependency failed permanently or exhausted retries.
    ServerError,
}

/// A controlled client message. Static text keeps runtime dependency details
/// and downloaded error bodies out of the persisted failure. A catalog
/// restores stored messages from the same vocabulary of approved text.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub struct SafeClientMessage(pub &'static str);

/// The public failure retained after ingestion ends permanently.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub struct IngestionFailure {
    /// Public failure category.
    pub code: IngestionFailureCode,
    /// Controlled explanation suitable for the attachment's `last_error`.
    pub message: SafeClientMessage,
}

impl IngestionFailure {
    /// Failure recorded by the catalog when a pending attachment reaches its ingestion deadline.
    pub const TIMEOUT: Self = Self {
        code: IngestionFailureCode::ServerError,
        message: SafeClientMessage("Ingestion timed out."),
    };
}
