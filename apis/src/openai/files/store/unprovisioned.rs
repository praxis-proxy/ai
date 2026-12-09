// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Placeholder byte store used until the filter provisions a real one (#504).

use async_trait::async_trait;

use super::{FileStore, FileStoreError, FileStoreWriter};
use crate::openai::files::FileStream;

/// A byte store whose every operation fails.
///
/// Retrieve, list and delete never call the store, so the filter can serve them
/// with this placeholder. Remove it when the filter provisions its byte store.
pub(crate) struct UnprovisionedStore;

/// Error returned by every [`UnprovisionedStore`] operation.
#[derive(Debug, thiserror::Error)]
#[error("file byte store is not provisioned")]
struct Unprovisioned;

impl UnprovisionedStore {
    /// The failure every operation reports.
    fn error() -> FileStoreError {
        FileStoreError::Backend(Box::new(Unprovisioned))
    }
}

#[async_trait]
impl FileStore for UnprovisionedStore {
    async fn begin_write(&self, _key: &str, _reserved_bytes: u64) -> Result<Box<dyn FileStoreWriter>, FileStoreError> {
        Err(Self::error())
    }

    async fn read(&self, _key: &str) -> Result<FileStream<FileStoreError>, FileStoreError> {
        Err(Self::error())
    }

    async fn delete(&self, _key: &str) -> Result<(), FileStoreError> {
        Err(Self::error())
    }
}
