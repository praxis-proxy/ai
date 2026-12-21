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
/// jobs and sweep stores and attachments across tenants.
///
/// The service verifies access through the Files API before admission. This
/// catalog never consults Files or its tables, including during publication,
/// content reads and search. Source deletion or expiry alone does not hide a
/// membership or its indexed content; Files requests detach over HTTP.
///
/// Admission inserts or locks the store, then checks liveness, capacity for
/// the whole request and uniqueness per (tenant, store, file). In the same
/// transaction, save each filename and enqueue ingestion with the resolved
/// chunk sizes, trusted owner and store profile. Set `ingestion_deadline` to
/// the attachment's `created_at` plus the configured
/// [maximum ingestion lifetime](super::AttachmentPolicy::max_ingestion_lifetime).
/// Queueing, retries and backoff all count toward this deadline.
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
    /// ingestion jobs. Store expiry is initially anchored at creation.
    ///
    /// # Errors
    ///
    /// Returns `InvalidSettings` for a name or description containing U+0000.
    /// Invalid attributes, a capacity violation or a conflict also abort the entire create.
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
    /// Returns `InvalidSettings` for a name containing U+0000 or `StoreMissing` for an
    /// invisible store. If already due, commit expiry without applying changes and return `StoreExpired`.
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

    /// Lock the existing store and admit one verified file with its pending job.
    ///
    /// # Errors
    ///
    /// Rejects missing or expired stores, invalid attributes, duplicate memberships and capacity violations.
    /// Failed attachments count toward capacity until detached.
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
    /// advances the search revision without triggering re-embedding. Numerically
    /// equal values such as `1` and `1.0` are not a change.
    ///
    /// # Errors
    ///
    /// Fails for invalid attributes, a missing or expired store or a missing attachment.
    async fn replace_attributes(
        &self,
        owner: &StateOwner,
        key: &AttachmentKey,
        value: Option<Attributes>,
    ) -> CatalogResult<AttachmentRecord>;

    /// Atomically hide one membership, cancel pending ingestion, revoke its
    /// lease, retire its generations and update aggregates and the search
    /// revision. Preserve the source file and other memberships.
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store or missing attachment.
    async fn hide_attachment(&self, owner: &StateOwner, key: &AttachmentKey) -> CatalogResult<()>;

    /// Reserve a fresh generation and lease, retiring any previous attempt
    /// in the same transaction. Only claim before the ingestion deadline and
    /// cap the lease at that deadline. Return `None` when no job is due.
    ///
    /// # Errors
    ///
    /// Returns a backend error if the reservation fails.
    async fn claim_ingestion(&self, lease_for: Duration) -> CatalogResult<Option<IngestionClaim>>;

    /// Extend a current, unexpired ingestion lease up to the ingestion deadline.
    ///
    /// # Errors
    ///
    /// Returns `LeaseLost` for an expired or superseded claim.
    async fn renew_ingestion(&self, claim: &IngestionClaim, lease_for: Duration) -> CatalogResult<()>;

    /// Record the outcome once. Require the current lease and live attachment
    /// instance. Neither retry nor publication is allowed at or after the store
    /// or ingestion deadline, even before a sweep. Publication commits the
    /// generation, manifest, counts, usage and revision together.
    ///
    /// Retry retires the attempt. Any terminal failure, including a timeout,
    /// atomically ends the job, revokes the lease, retires the generation,
    /// updates counts and records `last_error` and `detach_at` (failure time
    /// plus [retention](super::AttachmentPolicy::failed_attachment_retention)).
    /// An exact replay succeeds even after the lease has been released and
    /// never resets retention.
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
    /// Fails for an invalid filter or a missing or expired store.
    async fn prepare_search(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        filter: Option<&AttributeFilter>,
    ) -> CatalogResult<PreparedSearch>;

    /// Recheck membership, publication and the scope's filter for the supplied
    /// hits. Return the saved filename and current attributes for eligible hits.
    /// Only a successful finish records activity and resets the deadline, even
    /// for zero hits. Activity alone leaves the search revision unchanged.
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

    /// Process due attachments earliest deadline first, returning the number
    /// of transitions up to `limit`. Under the store lock, recheck that the
    /// store is live and the same attachment instance is still due in the
    /// expected state. Never fail a completed job or detach a replacement.
    ///
    /// At or after `ingestion_deadline`, fail pending jobs (even unclaimed
    /// ones) with [the timeout failure](super::IngestionFailure::TIMEOUT).
    /// Retention starts at this transition, not at the missed deadline.
    /// Failed attachments stay visible in counts and occupy capacity until
    /// `detach_at` is reached and the sweep applies [detach](Self::hide_attachment).
    ///
    /// # Errors
    ///
    /// Returns a backend error if the sweep fails.
    async fn sweep_due_attachments(&self, limit: u32) -> CatalogResult<u32>;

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
