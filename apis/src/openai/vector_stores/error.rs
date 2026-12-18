// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Errors at the handler-facing service boundary.

use super::{CursorSide, DependencyError, FileLookupError, FileStatus, LimitKind, PositiveSeconds};

/// Operation associated with an internal failure.
pub type Operation = super::routes::VectorStoresOperation;

/// Wire field path for `error.param`, such as `file_ids[3]` or `ranking_options.ranker`.
pub type FieldPath = String;

/// Reason a request field was rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ValidationProblem {
    /// A required field was omitted.
    Missing,
    /// An empty collection was supplied where at least one item is required.
    Empty,
    /// A collection exceeds its item limit.
    TooManyItems,
    /// A string exceeds its character limit.
    TooLong,
    /// A numeric value is non-finite or outside its permitted range.
    OutOfRange,
    /// The value is incompatible with this field or another request setting.
    InvalidValue,
}

/// Result returned to the Vector Stores handler.
pub type ServiceResult<T> = Result<T, ServiceError>;

/// Failures exposed by the Vector Stores service. The handler chooses the
/// public status and message in the context of the current operation.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ServiceError {
    /// A request field failed validation.
    #[error("invalid vector store request field")]
    InvalidField {
        /// Offending request parameter.
        field: FieldPath,
        /// Validation failure.
        problem: ValidationProblem,
    },
    /// An optional capability is unavailable in this deployment.
    #[error("unsupported vector store option")]
    UnsupportedOption {
        /// Option requiring the missing capability.
        field: FieldPath,
    },
    /// No store is visible to the owner.
    #[error("vector store not found")]
    StoreNotFound,
    /// No attachment is visible at this key.
    #[error("vector store file not found")]
    AttachmentNotFound,
    /// Missing or inaccessible initial file on store creation (404).
    /// A missing source on single-file attach is [`Self::InvalidField`] (400).
    #[error("source file not found")]
    SourceFileNotFound {
        /// Original zero-based request path, e.g. `file_ids[3]`.
        field: FieldPath,
    },
    /// A cursor is invalid in the requested scope.
    #[error("invalid list cursor")]
    InvalidCursor {
        /// Which cursor failed.
        side: CursorSide,
    },
    /// The operation requires a live store.
    #[error("vector store expired")]
    StoreExpired,
    /// The attachment has no published content.
    #[error("content not ready")]
    ContentNotReady {
        /// Current ingestion status.
        status: FileStatus,
    },
    /// Admission would exceed capacity.
    #[error("vector store limit exceeded")]
    LimitExceeded {
        /// Resource at capacity.
        resource: LimitKind,
    },
    /// A conflicting operation prevented the change.
    #[error("vector store conflict")]
    Conflict {
        /// Positive `Retry-After` delay when provided.
        retry_after: Option<PositiveSeconds>,
    },
    /// Store listing is temporarily unavailable.
    #[error("vector stores temporarily unavailable")]
    Unavailable,
    /// Internal failure. Keep diagnostic details out of the response.
    #[error("vector store operation failed")]
    Backend {
        /// Operation that encountered the failure.
        operation: Operation,
        /// Original cause for internal diagnostics.
        #[source]
        cause: DependencyError,
    },
}

impl FileLookupError {
    /// Map an initial file lookup failure using its request index, not completion order.
    #[must_use]
    pub fn into_create_error(self, index: usize) -> ServiceError {
        match self {
            Self::NotFound => ServiceError::SourceFileNotFound {
                field: format!("file_ids[{index}]"),
            },
            Self::Backend(cause) => ServiceError::Backend {
                operation: Operation::CreateVectorStore,
                cause,
            },
        }
    }

    /// Map a single-file lookup failure without conflating a missing source with a missing store.
    #[must_use]
    pub fn into_attach_error(self) -> ServiceError {
        match self {
            Self::NotFound => ServiceError::InvalidField {
                field: "file_id".to_owned(),
                problem: ValidationProblem::InvalidValue,
            },
            Self::Backend(cause) => ServiceError::Backend {
                operation: Operation::CreateVectorStoreFile,
                cause,
            },
        }
    }
}
