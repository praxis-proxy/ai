// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Streaming uploads and their durable quota reservations.

use std::{
    future::{Future, poll_fn},
    pin::pin,
    sync::Arc,
    task::Poll,
    time::Duration,
};

use async_trait::async_trait;
use bytes::Bytes;
use praxis_ai_store::{CatalogError, FileCatalog, FileCompletion, FileRecord, NewFile, StateOwner};
use tokio::time::{Instant, timeout_at};

use super::DefaultFileService;
use crate::{
    hash::{hex, random_bytes},
    openai::files::{
        FileInfo, FileServiceError, FileStoreWriter, FileUploadMetadata, FileUploadSession, UploadPurpose,
        contracts::{MAX_EXPIRATION_SECONDS, validate_expiration_seconds},
    },
};

/// State retained from reservation until completion or abandonment.
pub(super) struct Upload {
    /// Catalog that owns the pending entry.
    catalog: Arc<dyn FileCatalog>,
    /// Tenant scope of the entry.
    owner: StateOwner,
    /// Public identifier of the pending entry.
    id: String,
    /// Writer, taken when the upload closes.
    writer: Option<Box<dyn FileStoreWriter>>,
    /// Whether a chunk write started without completing successfully.
    write_incomplete: bool,
    /// Whether discarding the upload still needs to mark the catalog row failed.
    needs_catalog_cleanup: bool,
    /// Capacity requested from the catalog.
    ask: u64,
    /// Capacity granted by the catalog and passed to the writer.
    reserved: u64,
    /// Bytes successfully handed to the writer.
    written: u64,
    /// Deadline for reservation, byte writes, publication and normal catalog completion.
    deadline: Instant,
    /// Deadline for catalog recovery or cleanup, shortened when cleanup starts.
    reconciliation_deadline: Instant,
    /// Time allowed to stop the writer and record an upload failure.
    reconciliation_timeout: Duration,
}

impl Upload {
    /// Reserve tenant capacity before opening the writer.
    pub(super) async fn begin(
        service: &DefaultFileService,
        owner: &StateOwner,
        filename: String,
        size_hint: Option<u64>,
    ) -> Result<Self, FileServiceError> {
        let started = Instant::now();
        let deadline = deadline_after(started, service.limits.upload_timeout)?;
        let reconciliation_deadline = deadline_after(started, service.max_upload_duration())?;
        let ask = size_hint
            .unwrap_or(service.limits.max_file_bytes)
            .min(service.limits.max_file_bytes);
        let pending = new_file(owner, filename, ask)?;
        let (reserved, writer) = reserve_and_open(service, &pending, deadline, reconciliation_deadline).await?;
        Ok(Self {
            catalog: Arc::clone(&service.catalog),
            owner: pending.owner,
            id: pending.id,
            writer: Some(writer),
            write_incomplete: false,
            needs_catalog_cleanup: true,
            ask,
            reserved,
            written: 0,
            deadline,
            reconciliation_deadline,
            reconciliation_timeout: service.limits.reconciliation_timeout,
        })
    }

    /// Stop any remaining byte writes and make the catalog entry eligible for cleanup.
    fn discard(&mut self) -> impl Future<Output = Result<(), FileServiceError>> + Send + '_ {
        // Close the session even if the cleanup future is dropped before polling.
        let writer = self.writer.take();
        self.reconciliation_deadline = cleanup_deadline(self.reconciliation_deadline, self.reconciliation_timeout);
        async move {
            if !self.needs_catalog_cleanup {
                return Ok(());
            }
            before_deadline(self.reconciliation_deadline, async {
                let aborted = match writer {
                    Some(writer) => writer.abort().await.map_err(FileServiceError::from),
                    None => Ok(()),
                };
                let marked = self
                    .catalog
                    .fail_upload(&self.owner, &self.id)
                    .await
                    .map_err(Into::into);
                self.needs_catalog_cleanup = marked.is_err();
                aborted.and(marked)
            })
            .await
        }
    }

    /// Validate a chunk before giving it to the writer.
    async fn append(&mut self, chunk: Bytes) -> Result<(), FileServiceError> {
        let written = u64::try_from(chunk.len())
            .ok()
            .and_then(|size| self.written.checked_add(size))
            .filter(|&total| total <= self.reserved)
            .ok_or_else(|| {
                if self.reserved < self.ask {
                    FileServiceError::QuotaExceeded
                } else {
                    FileServiceError::UploadTooLarge
                }
            })?;
        let writer = self.writer.as_deref_mut().ok_or_else(closed)?;
        before_deadline(self.deadline, writer.write_chunk(chunk)).await?;
        self.written = written;
        Ok(())
    }

    /// Publish the object before making its catalog row visible.
    async fn commit(
        &mut self,
        purpose: UploadPurpose,
        expires_after: Option<Duration>,
    ) -> Result<FileRecord, FileServiceError> {
        let bytes = before_deadline(self.deadline, async {
            // Take the writer only after the deadline check so cleanup can still abort it.
            let writer = self.writer.take().ok_or_else(closed)?;
            writer.finish().await.map_err(FileServiceError::from)
        })
        .await?;
        let complete = |deadline| {
            let completion = FileCompletion {
                bytes,
                purpose: purpose.as_str().to_owned(),
                expires_after,
            };
            before_deadline(
                deadline,
                self.catalog.complete_upload(&self.owner, &self.id, completion),
            )
        };
        let result = match complete(self.deadline).await {
            // A failed response can hide a committed transition. The same
            // completion fields make this retry idempotent.
            Err(FileServiceError::Catalog(CatalogError::Backend(_))) => complete(self.deadline).await,
            result => result,
        };
        if matches!(result, Err(FileServiceError::UploadTimedOut)) {
            // The catalog may have committed before we stopped waiting for its reply.
            // Preserve the timeout on failure so the reaper handles any pending row.
            return complete(self.reconciliation_deadline).await.or(result);
        }
        result
    }
}

#[async_trait]
impl FileUploadSession for Upload {
    async fn write_chunk(&mut self, chunk: Bytes) -> Result<(), FileServiceError> {
        if self.write_incomplete {
            if self.writer.is_some() {
                log_cleanup_result(&self.discard().await);
            }
            return Err(closed());
        }
        // Cancellation leaves the session closed for writes and the writer
        // available for abort.
        self.write_incomplete = true;
        let result = self.append(chunk).await;
        if result.is_ok() {
            self.write_incomplete = false;
        } else {
            log_cleanup_result(&self.discard().await);
        }
        result
    }

    async fn finish(mut self: Box<Self>, metadata: FileUploadMetadata) -> Result<FileInfo, FileServiceError> {
        let expires_after = match expiration(metadata) {
            Ok(expires_after) => expires_after,
            Err(error) => {
                log_cleanup_result(&self.discard().await);
                return Err(error);
            },
        };
        if self.writer.is_none() {
            return Err(closed());
        }
        if self.write_incomplete {
            log_cleanup_result(&self.discard().await);
            return Err(closed());
        }
        let result = self.commit(metadata.purpose, expires_after).await;
        // Once publication starts, a timeout can leave publication or catalog
        // completion uncertain. The abandonment sweep can reclaim a pending row.
        if self.writer.is_some()
            || result
                .as_ref()
                .is_err_and(|error| !matches!(error, FileServiceError::UploadTimedOut))
        {
            log_cleanup_result(&self.discard().await);
        }
        Ok(FileInfo::try_from(result?)?)
    }

    async fn abort(mut self: Box<Self>) -> Result<(), FileServiceError> {
        self.discard().await
    }
}

/// Reserve quota and open the writer, scheduling cleanup if either operation fails after a possible commit.
async fn reserve_and_open(
    service: &DefaultFileService,
    pending: &NewFile,
    deadline: Instant,
    reconciliation_deadline: Instant,
) -> Result<(u64, Box<dyn FileStoreWriter>), FileServiceError> {
    let opened = match before_deadline(deadline, service.catalog.create_pending(pending)).await {
        Ok(reserved) => before_deadline(deadline, service.store.begin_write(&pending.storage_key, reserved))
            .await
            .map(|writer| (reserved, writer)),
        // A timeout or backend error can hide a committed reservation.
        Err(error @ (FileServiceError::UploadTimedOut | FileServiceError::Catalog(CatalogError::Backend(_)))) => {
            Err(error)
        },
        Err(error) => return Err(error),
    };
    if opened.is_err() {
        let deadline = cleanup_deadline(reconciliation_deadline, service.limits.reconciliation_timeout);
        let cleanup = service.catalog.fail_upload(&pending.owner, &pending.id);
        log_cleanup_result(&before_deadline(deadline, cleanup).await);
    }
    opened
}

/// Validate the filename and allocate independent identifiers.
fn new_file(owner: &StateOwner, filename: String, max_bytes: u64) -> Result<NewFile, FileServiceError> {
    if filename.is_empty() || filename.contains('\0') {
        return Err(FileServiceError::InvalidInput(
            "file must have a nonempty filename without NUL characters".to_owned(),
        ));
    }
    Ok(NewFile {
        id: format!("file-{}", random_key()?),
        owner: owner.clone(),
        storage_key: format!("files/{}", random_key()?),
        filename,
        max_bytes,
    })
}

/// Generate a fresh 128-bit name for either the public ID or the private key.
fn random_key() -> Result<String, FileServiceError> {
    let mut bytes = [0; 16];
    random_bytes(&mut bytes).map_err(FileServiceError::IdGeneration)?;
    Ok(hex(&bytes))
}

/// Turn the API expiration policy into a catalog interval.
fn expiration(metadata: FileUploadMetadata) -> Result<Option<Duration>, FileServiceError> {
    if let Some(expiration) = metadata.expires_after {
        validate_expiration_seconds(expiration.seconds)
            .map_err(|error| FileServiceError::InvalidInput(error.to_string()))?;
        Ok(Some(Duration::from_secs(u64::from(expiration.seconds))))
    } else if metadata.purpose == UploadPurpose::Batch {
        Ok(Some(Duration::from_secs(u64::from(MAX_EXPIRATION_SECONDS))))
    } else {
        Ok(None)
    }
}

/// Compute a deadline without overflowing the monotonic clock.
fn deadline_after(started: Instant, timeout: Duration) -> Result<Instant, FileServiceError> {
    started.checked_add(timeout).ok_or(FileServiceError::UploadTimedOut)
}

/// Enforce a single deadline, including time between body callbacks.
async fn before_deadline<T, E: Into<FileServiceError>>(
    deadline: Instant,
    operation: impl Future<Output = Result<T, E>>,
) -> Result<T, FileServiceError> {
    let mut operation = pin!(operation);
    let guarded = poll_fn(|cx| {
        // Tokio polls the operation before checking its timer.
        if Instant::now() >= deadline {
            return Poll::Ready(Err(FileServiceError::UploadTimedOut));
        }
        operation.as_mut().poll(cx).map(|result| result.map_err(Into::into))
    });
    timeout_at(deadline, guarded)
        .await
        .map_err(|_elapsed| FileServiceError::UploadTimedOut)?
}

/// Cap cleanup at the existing deadline, including when retrying cleanup.
fn cleanup_deadline(existing: Instant, timeout: Duration) -> Instant {
    Instant::now()
        .checked_add(timeout)
        .map_or(existing, |deadline| existing.min(deadline))
}

/// Error returned when a caller tries to continue a failed upload.
fn closed() -> FileServiceError {
    FileServiceError::InvalidInput("file upload session is closed".to_owned())
}

/// Keep cleanup failures visible without logging the file or backend details.
fn log_cleanup_result(result: &Result<(), FileServiceError>) {
    if result.is_err() {
        tracing::warn!("failed to schedule file upload cleanup");
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unimplemented, clippy::unwrap_used, reason = "tests")]
mod tests;
