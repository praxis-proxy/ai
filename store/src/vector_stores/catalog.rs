// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Durable vector store membership, publication and lifecycle operations.

use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

use async_trait::async_trait;

use super::{
    AttachmentKey, AttachmentListQuery, AttachmentRecord, AttributeFilter, Attributes, CatalogResult, CleanupClaim,
    EmbeddingProfile, GenerationKey, IngestionClaim, IngestionOutcome, NewAttachment, NewStoreSettings,
    OnRevisionChange, PreparedSearch, PublishedContent, RecordPage, SearchFileInfo, SearchScope, StoreChanges,
    StoreListQuery, StoreRecord, VectorStoreId,
};
use crate::StateOwner;

/// Tenant-scoped vector store catalog. The catalog records the full creating
/// owner for audit. Resources in another tenant appear missing. Workers claim
/// jobs and sweep expired stores across tenants.
///
/// Admission serializes with [source deletion and expiry](crate::FileCatalog).
/// Lock source rows in ascending file ID order before the store, then recheck
/// readiness, deadlines, uniqueness and capacity for the whole request.
/// Reads and publication require a ready, unexpired source.
///
/// The catalog clock determines expiry, even before the sweep. Check the store
/// deadline before attachment lookup and recheck it under lock before writes.
/// Expiry removes memberships, cancels ingestion, revokes leases, retires
/// generations and advances the search revision in one transaction. Expired
/// stores remain readable and deletable with zero counts and usage.
///
/// All operations can return [backend errors](super::CatalogError::Backend).
#[async_trait]
pub trait VectorStoreCatalog: Send + Sync {
    /// Atomically create the store, admit all initial files and enqueue their
    /// ingestion jobs. The first deadline is anchored at creation.
    ///
    /// # Errors
    ///
    /// A missing source, capacity limit or conflict aborts the entire create.
    #[expect(
        clippy::too_many_arguments,
        reason = "admit the store, pinned profile and initial files in one operation"
    )]
    async fn create_with_files(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        settings: NewStoreSettings,
        profile: EmbeddingProfile,
        files: Vec<NewAttachment>,
    ) -> CatalogResult<StoreRecord>;

    /// Read a visible store and its attachment aggregates.
    ///
    /// # Errors
    ///
    /// Returns `StoreMissing` if the store is absent or hidden.
    async fn get_store(&self, owner: &StateOwner, store: &VectorStoreId) -> CatalogResult<StoreRecord>;

    /// List stores by `(created_at, id)`. A `before` cursor selects the
    /// adjacent preceding page in the requested order.
    ///
    /// # Errors
    ///
    /// Returns `InvalidCursor` if the cursor cannot be resolved in this tenant.
    async fn list_stores(&self, owner: &StateOwner, query: StoreListQuery) -> CatalogResult<RecordPage<StoreRecord>>;

    /// Apply changes without recording activity. If the new policy makes a
    /// live store immediately due, commit expiry and return the expired record.
    ///
    /// # Errors
    ///
    /// Returns `StoreMissing` for an invisible store. If already due, commit
    /// expiry without applying changes and return `StoreExpired`.
    async fn update_store(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        changes: StoreChanges,
    ) -> CatalogResult<StoreRecord>;

    /// Commit the removal of the store and all memberships from view, retiring
    /// generations for separate cleanup. Source files are preserved.
    ///
    /// # Errors
    ///
    /// Returns `StoreMissing` if the store is absent or already hidden.
    async fn hide_store(&self, owner: &StateOwner, store: &VectorStoreId) -> CatalogResult<()>;

    /// Admit one file and enqueue ingestion with the store's pinned profile.
    ///
    /// # Errors
    ///
    /// Rejects missing or expired stores, unavailable sources, duplicate
    /// memberships and capacity violations.
    async fn attach_pending(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        file: NewAttachment,
    ) -> CatalogResult<AttachmentRecord>;

    /// Read a visible attachment and its ingestion state.
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store or missing attachment.
    async fn get_attachment(&self, owner: &StateOwner, key: &AttachmentKey) -> CatalogResult<AttachmentRecord>;

    /// List visible memberships by `(created_at, file_id)` with the requested
    /// status filter and the same paging rules as [stores](Self::list_stores).
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store or an invalid cursor in this store.
    async fn list_attachments(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        query: AttachmentListQuery,
    ) -> CatalogResult<RecordPage<AttachmentRecord>>;

    /// Replace the entire attribute map or clear it with `None`. A change
    /// advances the search revision without triggering re-embedding.
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store or missing attachment.
    async fn replace_attributes(
        &self,
        owner: &StateOwner,
        key: &AttachmentKey,
        value: Option<Attributes>,
    ) -> CatalogResult<AttachmentRecord>;

    /// Hide one membership, retire its generations and update aggregates
    /// and the search revision atomically. Preserve other memberships.
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store or missing attachment.
    async fn hide_attachment(&self, owner: &StateOwner, key: &AttachmentKey) -> CatalogResult<()>;

    /// Reserve a fresh generation and lease, retiring any previous attempt
    /// in the same transaction. Return `None` when no job is due.
    ///
    /// # Errors
    ///
    /// Returns a backend error if the reservation fails.
    async fn claim_ingestion(&self, lease_for: Duration) -> CatalogResult<Option<IngestionClaim>>;

    /// Extend a current, unexpired ingestion lease.
    ///
    /// # Errors
    ///
    /// Returns `LeaseLost` for an expired or superseded claim.
    async fn renew_ingestion(&self, claim: &IngestionClaim, lease_for: Duration) -> CatalogResult<()>;

    /// Record the outcome once. Publication requires a live membership and
    /// commits the generation, manifest, counts, usage and revision together.
    /// Retry and failure retire the attempt. An exact replay succeeds even
    /// after the lease has been released.
    ///
    /// # Errors
    ///
    /// A stale claim without an accepted outcome returns `LeaseLost`.
    /// Conflicting replays must preserve the original outcome.
    async fn finish_ingestion(&self, claim: &IngestionClaim, outcome: IngestionOutcome) -> CatalogResult<()>;

    /// Read the current publication and its manifest in one snapshot.
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store or missing attachment. Returns
    /// `ContentNotReady` with the current status for an unpublished attachment.
    async fn published_content(&self, owner: &StateOwner, key: &AttachmentKey) -> CatalogResult<PublishedContent>;

    /// Bind a scope to the current store revision and filter without recording
    /// activity or enumerating every eligible generation.
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store.
    async fn prepare_search(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        filter: Option<&AttributeFilter>,
    ) -> CatalogResult<PreparedSearch>;

    /// Recheck publication, source visibility and the scope's filter for the
    /// supplied hits. Return current file metadata for eligible hits. Only a
    /// successful finish records activity and resets the deadline, even for
    /// zero hits. Activity alone leaves the search revision unchanged.
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store. On a revision mismatch,
    /// [retry mode](OnRevisionChange::Retry) returns `SearchRevisionChanged`.
    async fn finish_search(
        &self,
        owner: &StateOwner,
        scope: &SearchScope,
        hits: HashSet<GenerationKey>,
        on_change: OnRevisionChange,
    ) -> CatalogResult<HashMap<GenerationKey, SearchFileInfo>>;

    /// Recheck deadlines under lock and expire up to `limit` due stores.
    /// Return the number newly expired.
    ///
    /// # Errors
    ///
    /// Returns a backend error if the sweep fails.
    async fn expire_due_stores(&self, limit: u32) -> CatalogResult<u32>;

    /// Lease a retired generation for discard, or return `None` if none is due.
    ///
    /// # Errors
    ///
    /// Returns a backend error if the lease cannot be recorded.
    async fn claim_cleanup(&self, lease_for: Duration) -> CatalogResult<Option<CleanupClaim>>;

    /// Acknowledge a discard after the index has fenced further writes and seals.
    ///
    /// # Errors
    ///
    /// Returns `LeaseLost` if the cleanup token no longer matches.
    async fn finish_cleanup(&self, claim: &CleanupClaim) -> CatalogResult<()>;
}
