// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! A scripted [`FileCatalog`] for tests that need a catalog handle but not a database.

use std::{
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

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

/// What a [`StubCatalog::sweeping`] catalog answers on the cleanup side.
#[derive(Default)]
struct Sweep {
    /// The claim the next `claim_cleanup` hands out, if armed.
    claim: Mutex<Option<CleanupClaim>>,
    /// Number of `complete_cleanup` calls.
    completed: AtomicUsize,
}

/// A [`FileCatalog`] with scripted read answers.
///
/// Operations outside the read side fail with [`CatalogError::Conflict`],
/// except on a [`sweeping`](Self::sweeping) catalog, which answers the cleanup
/// side. Tests that need other call recording or fault injection keep their
/// own catalog.
pub struct StubCatalog {
    /// Scripted answers for the read side.
    reads: Reads,
    /// Cleanup-side answers; `None` unless built with [`sweeping`](Self::sweeping).
    sweep: Option<Sweep>,
}

impl StubCatalog {
    /// A catalog where every operation fails with [`CatalogError::Conflict`].
    #[must_use]
    pub fn failing() -> Self {
        Self::failing_with(|| CatalogError::Conflict)
    }

    /// A catalog where every operation fails with the error `error` builds.
    #[must_use]
    pub fn failing_with(error: fn() -> CatalogError) -> Self {
        Self {
            reads: Reads::Failing(error),
            sweep: None,
        }
    }

    /// A catalog holding exactly `file` as ready.
    #[must_use]
    pub fn found(file: StoredFile) -> Self {
        Self {
            reads: Reads::Found(file),
            sweep: None,
        }
    }

    /// A catalog holding no files.
    #[must_use]
    pub fn missing() -> Self {
        Self {
            reads: Reads::Missing,
            sweep: None,
        }
    }

    /// A catalog for tests of the cleanup sweep: the read side fails with
    /// [`CatalogError::Conflict`], marking and failing find nothing, and
    /// `claim_cleanup` hands out the claim given to [`arm`](Self::arm), once.
    #[must_use]
    pub fn sweeping() -> Self {
        Self {
            sweep: Some(Sweep::default()),
            ..Self::failing()
        }
    }

    /// Make the next `claim_cleanup` return `claim`. Does nothing unless the
    /// catalog is [`sweeping`](Self::sweeping).
    pub fn arm(&self, claim: CleanupClaim) {
        if let Some(sweep) = &self.sweep {
            *sweep.claim.lock().unwrap_or_else(PoisonError::into_inner) = Some(claim);
        }
    }

    /// How many claims have been completed (purged).
    #[must_use]
    pub fn completed(&self) -> usize {
        self.sweep
            .as_ref()
            .map_or(0, |sweep| sweep.completed.load(Ordering::SeqCst))
    }

    /// The failure every operation returns, or `Ok` for a scripted read.
    fn reads(&self) -> Result<&Reads, CatalogError> {
        match &self.reads {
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
        if self.sweep.is_some() {
            return Ok(0);
        }
        self.reads()?;
        Err(CatalogError::Conflict)
    }

    async fn fail_abandoned_uploads(&self, _abandon_after: Duration, _limit: u32) -> Result<u32, CatalogError> {
        if self.sweep.is_some() {
            return Ok(0);
        }
        self.reads()?;
        Err(CatalogError::Conflict)
    }

    async fn claim_cleanup(&self, _lease: Duration, _limit: u32) -> Result<Vec<CleanupClaim>, CatalogError> {
        if let Some(sweep) = &self.sweep {
            let claim = sweep.claim.lock().unwrap_or_else(PoisonError::into_inner).take();
            return Ok(claim.into_iter().collect());
        }
        self.reads()?;
        Err(CatalogError::Conflict)
    }

    async fn complete_cleanup(&self, _claim: &CleanupClaim) -> Result<bool, CatalogError> {
        if let Some(sweep) = &self.sweep {
            sweep.completed.fetch_add(1, Ordering::SeqCst);
            return Ok(true);
        }
        self.reads()?;
        Err(CatalogError::Conflict)
    }
}
