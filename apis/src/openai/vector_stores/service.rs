// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Handler-facing operations for stores, memberships and search.

use async_trait::async_trait;
use praxis_ai_store::StateOwner;

use super::{
    AttachFile, AttachmentInfo, AttachmentKey, Attributes, ContentPage, CreateStore, ListFiles, ListOptions, ListPage,
    SearchPage, SearchRequest, ServiceResult, StoreInfo, UpdateStore, VectorStoreId,
};

/// Local Vector Stores operations. Each call takes the trusted owner supplied
/// by the handler. Resources outside the tenant appear missing. All operations
/// can report [dependency failures](super::ServiceError::Backend).
#[async_trait]
pub trait VectorStoreService: Send + Sync {
    /// Create the store and admit all initial files atomically.
    ///
    /// # Errors
    ///
    /// A rejected source identifies the corresponding `file_ids` element.
    async fn create(&self, owner: &StateOwner, request: CreateStore) -> ServiceResult<StoreInfo>;

    /// Retrieve a visible store, including an expired one.
    ///
    /// # Errors
    ///
    /// Returns `StoreNotFound` when no store is visible.
    async fn get(&self, owner: &StateOwner, id: &VectorStoreId) -> ServiceResult<StoreInfo>;

    /// List visible stores ordered by creation time and ID.
    ///
    /// # Errors
    ///
    /// Reports an invalid cursor or temporary list unavailability.
    async fn list(&self, owner: &StateOwner, options: ListOptions<VectorStoreId>)
    -> ServiceResult<ListPage<StoreInfo>>;

    /// Apply changes to a live store. A new policy may immediately expire it.
    ///
    /// # Errors
    ///
    /// A missing or already expired store rejects all changes.
    async fn update(&self, owner: &StateOwner, id: &VectorStoreId, changes: UpdateStore) -> ServiceResult<StoreInfo>;

    /// Return once the store and all memberships are hidden. Cleanup is asynchronous.
    ///
    /// # Errors
    ///
    /// Reports a missing store or a failed visibility change.
    async fn delete(&self, owner: &StateOwner, id: &VectorStoreId) -> ServiceResult<()>;

    /// Admit a file and return its pending membership.
    ///
    /// # Errors
    ///
    /// Reports a missing or expired store, an invalid source on `file_id`,
    /// a capacity limit or a conflict.
    async fn attach(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        request: AttachFile,
    ) -> ServiceResult<AttachmentInfo>;

    /// Retrieve the membership and its current ingestion state.
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store or a missing attachment.
    async fn get_file(&self, owner: &StateOwner, key: &AttachmentKey) -> ServiceResult<AttachmentInfo>;

    /// List visible memberships, optionally filtered by status.
    ///
    /// # Errors
    ///
    /// Reports an unavailable store or a cursor outside this store.
    async fn list_files(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        options: ListFiles,
    ) -> ServiceResult<ListPage<AttachmentInfo>>;

    /// Replace all filterable attributes. `None` clears them and an empty map
    /// replaces them with an empty map.
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store or a missing attachment.
    async fn replace_attributes(
        &self,
        owner: &StateOwner,
        key: &AttachmentKey,
        value: Option<Attributes>,
    ) -> ServiceResult<AttachmentInfo>;

    /// Hide one membership, preserving the source and all other memberships.
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store or a missing attachment.
    async fn detach(&self, owner: &StateOwner, key: &AttachmentKey) -> ServiceResult<()>;

    /// Open the published generation before returning its streaming page.
    /// If cleanup wins the race to open, resolve the publication again.
    ///
    /// # Errors
    ///
    /// Reports visibility, expiry or readiness errors. A missing generation
    /// that is still published is a backend failure.
    async fn content(&self, owner: &StateOwner, key: &AttachmentKey) -> ServiceResult<ContentPage>;

    /// Delegate the normalized request and owner to the [searcher](super::Searcher).
    ///
    /// # Errors
    ///
    /// Reports search failures, including unsupported options and store expiry.
    async fn search(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        request: SearchRequest,
    ) -> ServiceResult<SearchPage>;
}
