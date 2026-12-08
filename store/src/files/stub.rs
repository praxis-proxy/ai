// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! A scripted [`FileCatalog`] for tests that need a catalog handle but not a database.

use std::time::Duration;

use async_trait::async_trait;

use super::{
    CatalogError, CleanupClaim, FileCatalog, FileCompletion, FileListQuery, FileRecord, FileRecordPage, NewFile,
    StoredFile,
};
use crate::owner::StateOwner;

/// What the read-side operations (`get_ready`, `list_ready`, `mark_for_deletion`) answer.
enum Reads {
    /// One ready file exists.
    Found(StoredFile),
    /// No file exists.
    Missing,
    /// Every operation fails with the error this function builds.
    Failing(fn() -> CatalogError),
}

/// A [`FileCatalog`] with scripted read answers.
///
/// Operations outside the read side fail with [`CatalogError::Conflict`].
/// Tests that need call recording or fault injection keep their own catalog.
pub struct StubCatalog(Reads);

impl StubCatalog {
    /// A catalog where every operation fails with [`CatalogError::Conflict`].
    #[must_use]
    pub fn failing() -> Self {
        Self::failing_with(|| CatalogError::Conflict)
    }

    /// A catalog where every operation fails with the error `error` builds.
    #[must_use]
    pub fn failing_with(error: fn() -> CatalogError) -> Self {
        Self(Reads::Failing(error))
    }

    /// A catalog holding exactly `file` as ready.
    #[must_use]
    pub fn found(file: StoredFile) -> Self {
        Self(Reads::Found(file))
    }

    /// A catalog holding no files.
    #[must_use]
    pub fn missing() -> Self {
        Self(Reads::Missing)
    }

    /// The failure every operation returns, or `Ok` for a scripted read.
    fn reads(&self) -> Result<&Reads, CatalogError> {
        match &self.0 {
            Reads::Failing(error) => Err(error()),
            reads => Ok(reads),
        }
    }
}

#[async_trait]
impl FileCatalog for StubCatalog {
    async fn create_pending(&self, _file: &NewFile) -> Result<u64, CatalogError> {
        self.reads()?;
        Err(CatalogError::Conflict)
    }

    async fn complete_upload(
        &self,
        _owner: &StateOwner,
        _id: &str,
        _completion: FileCompletion,
    ) -> Result<FileRecord, CatalogError> {
        self.reads()?;
        Err(CatalogError::Conflict)
    }

    async fn fail_upload(&self, _owner: &StateOwner, _id: &str) -> Result<(), CatalogError> {
        self.reads()?;
        Err(CatalogError::Conflict)
    }

    async fn get_ready(&self, _owner: &StateOwner, _id: &str) -> Result<Option<StoredFile>, CatalogError> {
        Ok(match self.reads()? {
            Reads::Found(file) => Some(file.clone()),
            _ => None,
        })
    }

    async fn list_ready(&self, _owner: &StateOwner, _query: &FileListQuery) -> Result<FileRecordPage, CatalogError> {
        Ok(FileRecordPage {
            data: match self.reads()? {
                Reads::Found(file) => vec![file.record.clone()],
                _ => Vec::new(),
            },
            has_more: false,
        })
    }

    async fn mark_for_deletion(&self, _owner: &StateOwner, _id: &str) -> Result<bool, CatalogError> {
        Ok(matches!(self.reads()?, Reads::Found(_)))
    }

    async fn mark_expired_for_deletion(&self, _limit: u32) -> Result<u32, CatalogError> {
        self.reads()?;
        Err(CatalogError::Conflict)
    }

    async fn fail_abandoned_uploads(&self, _abandon_after: Duration, _limit: u32) -> Result<u32, CatalogError> {
        self.reads()?;
        Err(CatalogError::Conflict)
    }

    async fn claim_cleanup(&self, _lease: Duration, _limit: u32) -> Result<Vec<CleanupClaim>, CatalogError> {
        self.reads()?;
        Err(CatalogError::Conflict)
    }

    async fn complete_cleanup(&self, _claim: &CleanupClaim) -> Result<bool, CatalogError> {
        self.reads()?;
        Err(CatalogError::Conflict)
    }
}
