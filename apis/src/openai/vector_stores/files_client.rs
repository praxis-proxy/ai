// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Files API boundary shared by admission and background ingestion.

use async_trait::async_trait;
use bytes::Bytes;
use http::StatusCode;
use praxis_ai_store::StateOwner;

use super::{Attributes, ChunkSizes, DependencyError, FileId, NewAttachment, RequestedChunking, Stream};

/// Metadata returned by Files after verifying access for the caller.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceFile {
    /// Public identifier matching the requested file.
    pub id: FileId,
    /// Filename to retain on the membership for ingestion and search.
    pub filename: String,
}

impl SourceFile {
    /// Combine verified metadata with request settings for catalog admission.
    #[must_use]
    pub fn into_attachment(self, attributes: Option<Attributes>, chunking: RequestedChunking) -> NewAttachment {
        NewAttachment {
            file_id: self.id,
            filename: self.filename,
            attributes,
            chunking: match chunking {
                RequestedChunking::Auto => ChunkSizes::AUTO,
                RequestedChunking::Static(sizes) => sizes,
            },
        }
    }
}

/// Failure verifying a source before admission. Never retain HTTP error bodies.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum FileLookupError {
    /// Files returned 404, including for inaccessible, unready or expired files.
    #[error("source file not found")]
    NotFound,
    /// Timeout, transport error, unexpected status or invalid metadata.
    #[error("source file lookup failed")]
    Backend(#[source] DependencyError),
}

/// Raw bytes from a successful Files content request.
pub type SourceStream = Stream<Bytes, DownloadError>;

/// Failure opening or consuming a Files download. No HTTP error body is retained.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DownloadError {
    /// The request or stream timed out.
    #[error("file download timed out")]
    Timeout,
    /// The body ended before a clean EOF.
    #[error("file download interrupted")]
    Interrupted(#[source] DependencyError),
    /// Non-200 response. Only 429 and 5xx are retryable within the job budget.
    #[error("file download returned {0}")]
    Status(StatusCode),
    /// Other failure issuing the subrequest.
    #[error("file download failed")]
    Backend(#[source] DependencyError),
}

impl DownloadError {
    /// Whether to start a fresh attempt if the ingestion budget allows it.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Timeout | Self::Interrupted(_) => true,
            Self::Status(status) => *status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error(),
            Self::Backend(_) => false,
        }
    }
}

/// Both calls use `FilteredSubrequestExecutor` with the configured Files
/// cluster and a fresh context containing only the trusted request or claim
/// owner, not client headers or credentials. Encode the file ID as one path
/// segment, never follow redirects and discard HTTP error bodies.
#[async_trait]
pub trait FilesHttpClient: Send + Sync {
    /// `GET /v1/files/{file_id}` for admission. Only a 200 file object with
    /// the requested ID and a filename confirms access. Dropping the future
    /// cancels the lookup.
    ///
    /// # Errors
    ///
    /// Map 404 to [`FileLookupError::NotFound`]. All other failures, including
    /// malformed or mismatched responses, are [`FileLookupError::Backend`].
    async fn get_file(&self, owner: &StateOwner, file_id: &FileId) -> Result<SourceFile, FileLookupError>;

    /// Stream `GET /v1/files/{file_id}/content` directly using the claim's
    /// owner, without repeating the admission lookup.
    ///
    /// # Errors
    ///
    /// Only a 200 opens the stream. Propagate subsequent body errors through
    /// the stream, including when the response has no content length.
    async fn get_content(&self, owner: &StateOwner, file_id: &FileId) -> Result<SourceStream, DownloadError>;
}
