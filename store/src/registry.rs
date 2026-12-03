// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Unified, transport-free registry of persisted-state backends.
//!
//! The registry holds a combined [`PersistedStateBackend`] handle, so a resolved
//! backend provably implements both the response and conversation-item halves.
//! Request-driven consumers take an [`OwnerScopedStore`] bound to one validated
//! owner rather than the raw backend, so a later operation cannot substitute an
//! arbitrary tenant or principal.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use dashmap::{DashMap, mapref::entry::Entry};

use crate::{
    factory::BackendHandle,
    files::FileCatalog,
    owner::StateOwner,
    traits::{PersistedStateBackend, ResponseStore},
    types::{
        BudgetedRecord, ConversationItemRecord, ConversationRecord, ConversationSnapshot, EventLogStatus,
        PendingApprovalRecord, ResponseCasOutcome, ResponseEventRecord, ResponseRecord, StoreError,
    },
};

/// Thread-safe registry of named persisted-state backends.
///
/// Each listener owns a registry populated at startup. The registry carries no
/// transport dependency; the pipeline binding lives in the transport layer.
#[derive(Clone)]
pub struct StoreRegistry {
    /// Named combined backends.
    stores: Arc<DashMap<Arc<str>, BackendHandle>>,
    /// Set only after every backend required by this listener is registered.
    ready: Arc<AtomicBool>,
}

/// Backend handle permanently bound to one validated owner.
///
/// Request-driven consumers obtain this facade from [`StoreRegistry::get_scoped`]
/// instead of the raw backend, so a later operation cannot substitute an
/// arbitrary owner. The facade exposes both persisted-state capabilities: the
/// Responses surface and the conversation-lifecycle and item surface, each
/// bound to the same validated owner.
#[derive(Clone)]
pub struct OwnerScopedStore {
    /// Shared combined backend hidden behind the owner-bound facade.
    store: Arc<dyn PersistedStateBackend>,
    /// Immutable scope applied to every operation.
    owner: StateOwner,
}

impl OwnerScopedStore {
    /// The validated owner every operation on this handle is bound to.
    ///
    /// Server-set at [`StoreRegistry::get_scoped`]; exposed read-only so a caller
    /// can stamp records with the bound scope rather than passing an owner that
    /// the write path would then have to re-check.
    #[must_use]
    pub fn owner(&self) -> &StateOwner {
        &self.owner
    }

    /// Retrieve a response visible to this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend query fails.
    pub async fn get_response(&self, id: &str) -> Result<Option<ResponseRecord>, StoreError> {
        self.store.get_response(&self.owner, id).await
    }

    /// Replace a response's stored object while it still matches
    /// `expected_response_object`, for this owner.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] if serialization or the database operation fails.
    pub async fn compare_and_swap_response_object(
        &self,
        id: &str,
        expected_response_object: &serde_json::Value,
        response_object: &serde_json::Value,
    ) -> Result<ResponseCasOutcome, StoreError> {
        self.store
            .compare_and_swap_response_object(&self.owner, id, expected_response_object, response_object)
            .await
    }

    /// Fetch a response within a caller-supplied payload ceiling.
    ///
    /// # Errors
    ///
    /// Returns the backend's read or size error.
    pub async fn get_response_bounded(&self, id: &str, max_bytes: usize) -> Result<Option<ResponseRecord>, StoreError> {
        self.store.get_response_bounded(&self.owner, id, max_bytes).await
    }

    /// Fetch a response after measuring its retained payload against a charge allowance.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::PayloadTooLarge`] when the measured record exceeds
    /// `max_charge_bytes`, or the backend's read error.
    pub async fn get_response_budgeted(
        &self,
        id: &str,
        max_charge_bytes: usize,
    ) -> Result<Option<BudgetedRecord<ResponseRecord>>, StoreError> {
        self.store
            .get_response_budgeted(&self.owner, id, max_charge_bytes)
            .await
    }

    /// Delete a response visible to this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend mutation fails.
    pub async fn delete_response(&self, id: &str) -> Result<bool, StoreError> {
        self.store.delete_response(&self.owner, id).await
    }

    /// Retrieve a conversation visible to this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend query fails.
    pub async fn get_conversation(&self, id: &str) -> Result<Option<ConversationRecord>, StoreError> {
        // Both trait halves expose get_conversation; the facade uses the
        // ResponseStore read-only view. Upcast to disambiguate.
        let store: &dyn ResponseStore = self.store.as_ref();
        store.get_conversation(&self.owner, id).await
    }

    /// Fetch a conversation within a caller-supplied payload ceiling.
    ///
    /// # Errors
    ///
    /// Returns the backend's read or size error.
    pub async fn get_conversation_bounded(
        &self,
        id: &str,
        max_bytes: usize,
    ) -> Result<Option<ConversationRecord>, StoreError> {
        let store: &dyn ResponseStore = self.store.as_ref();
        store.get_conversation_bounded(&self.owner, id, max_bytes).await
    }

    /// Fetch reconstructed history after measuring it against a charge allowance.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::PayloadTooLarge`] when the measured history exceeds
    /// `max_charge_bytes`, or the backend's read error.
    pub async fn get_conversation_budgeted(
        &self,
        id: &str,
        max_charge_bytes: usize,
    ) -> Result<Option<BudgetedRecord<ConversationRecord>>, StoreError> {
        let store: &dyn ResponseStore = self.store.as_ref();
        store.get_conversation_budgeted(&self.owner, id, max_charge_bytes).await
    }

    /// Persist a response only when its immutable owner matches this handle.
    ///
    /// # Errors
    ///
    /// Returns an invalid-input error for an owner mismatch or the backend
    /// error from persistence.
    pub async fn upsert_response(&self, record: &ResponseRecord) -> Result<(), StoreError> {
        self.require_matching_owner(&record.owner)?;
        self.store.upsert_response(record).await
    }

    /// Persist a response and the pending approvals it issued, only when the
    /// record's immutable owner matches this handle. The backend commits both in
    /// one transaction so a concurrent delete cannot orphan an approval.
    ///
    /// # Errors
    ///
    /// Returns an invalid-input error for an owner mismatch or the backend
    /// error from persistence.
    pub async fn persist_response_with_pending_approvals(
        &self,
        record: &ResponseRecord,
        pending_approvals: &[PendingApprovalRecord],
    ) -> Result<(), StoreError> {
        self.require_matching_owner(&record.owner)?;
        self.store
            .persist_response_with_pending_approvals(record, pending_approvals)
            .await
    }

    /// Atomically insert this owner's response and approvals without replacing
    /// an existing response with the same ID.
    ///
    /// # Errors
    ///
    /// Returns a store error when owner validation or the backend write fails.
    pub async fn persist_response_with_pending_approvals_if_absent(
        &self,
        record: &ResponseRecord,
        pending_approvals: &[PendingApprovalRecord],
    ) -> Result<bool, StoreError> {
        self.require_matching_owner(&record.owner)?;
        self.store
            .persist_response_with_pending_approvals_if_absent(record, pending_approvals)
            .await
    }

    /// Retrieve pending approvals issued to this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend query fails.
    pub async fn get_pending_approvals(
        &self,
        response_id: &str,
        approval_ids: &[&str],
    ) -> Result<Vec<PendingApprovalRecord>, StoreError> {
        self.store
            .get_pending_approvals(&self.owner, response_id, approval_ids)
            .await
    }

    /// Size matching pending approvals before fetching their payload columns.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend query fails.
    pub async fn pending_approval_payload_bytes(
        &self,
        response_id: &str,
        approval_ids: &[&str],
    ) -> Result<usize, StoreError> {
        self.store
            .pending_approval_payload_bytes(&self.owner, response_id, approval_ids)
            .await
    }

    /// Atomically consume approvals issued to this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend mutation fails.
    pub async fn consume_approvals(
        &self,
        response_id: &str,
        approval_ids: &[&str],
        consumed_at: i64,
    ) -> Result<Option<usize>, StoreError> {
        self.store
            .consume_approvals(&self.owner, response_id, approval_ids, consumed_at)
            .await
    }

    /// Append normalized SSE events to a response's durable log, scoped to this
    /// owner. Each record must carry this handle's owner.
    ///
    /// # Errors
    ///
    /// Returns an invalid-input error for an owner mismatch or the backend
    /// error from persistence.
    pub async fn append_events(&self, response_id: &str, events: &[ResponseEventRecord]) -> Result<(), StoreError> {
        for event in events {
            self.require_matching_owner(&event.owner)?;
        }
        self.store.append_events(&self.owner, response_id, events).await
    }

    /// List a response's event-log rows with `sequence_number > after`, scoped to
    /// this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend query fails.
    pub async fn list_events_after(
        &self,
        response_id: &str,
        after: Option<u64>,
        limit: u32,
    ) -> Result<Vec<ResponseEventRecord>, StoreError> {
        self.store
            .list_events_after(&self.owner, response_id, after, limit)
            .await
    }

    /// Summarize a response's event log for the replay gate, scoped to this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend query fails.
    pub async fn event_log_status(&self, response_id: &str) -> Result<EventLogStatus, StoreError> {
        self.store.event_log_status(&self.owner, response_id).await
    }

    /// Persist a conversation only when its immutable owner matches this handle.
    ///
    /// # Errors
    ///
    /// Returns an invalid-input error for an owner mismatch or the backend
    /// error from persistence.
    pub async fn upsert_conversation(&self, record: &ConversationRecord) -> Result<(), StoreError> {
        self.require_matching_owner(&record.owner)?;
        self.store.upsert_conversation(record).await
    }

    /// Atomically create a conversation and items within this owner's scope.
    ///
    /// # Errors
    ///
    /// Returns an owner mismatch or the backend persistence error.
    pub async fn create_conversation_with_items(
        &self,
        record: &ConversationRecord,
        items: &[ConversationItemRecord],
    ) -> Result<(), StoreError> {
        self.require_matching_owner(&record.owner)?;
        for item in items {
            self.require_matching_owner(&item.owner)?;
        }
        self.store.create_conversation_with_items(record, items).await
    }

    /// Update only this owner's conversation message cache.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend mutation fails.
    pub async fn update_conversation_messages(
        &self,
        conversation_id: &str,
        messages: &serde_json::Value,
    ) -> Result<bool, StoreError> {
        self.store
            .update_conversation_messages(&self.owner, conversation_id, messages)
            .await
    }

    /// Update only this owner's conversation metadata.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend mutation fails.
    pub async fn update_conversation_metadata(
        &self,
        conversation_id: &str,
        metadata: &serde_json::Value,
    ) -> Result<bool, StoreError> {
        self.store
            .update_conversation_metadata(&self.owner, conversation_id, metadata)
            .await
    }

    /// Compare-and-swap this owner's conversation message cache.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend mutation fails.
    pub async fn compare_and_swap_conversation_messages(
        &self,
        conversation_id: &str,
        expected_messages: &serde_json::Value,
        messages: &serde_json::Value,
    ) -> Result<bool, StoreError> {
        self.store
            .compare_and_swap_conversation_messages(&self.owner, conversation_id, expected_messages, messages)
            .await
    }

    /// Delete a conversation visible to this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend mutation fails.
    pub async fn delete_conversation(&self, conversation_id: &str) -> Result<bool, StoreError> {
        self.store.delete_conversation(&self.owner, conversation_id).await
    }

    /// Insert conversation items, each of which must carry this owner.
    ///
    /// # Errors
    ///
    /// Returns an invalid-input error for an owner mismatch or the backend
    /// error from persistence.
    pub async fn create_conversation_items(&self, items: &[ConversationItemRecord]) -> Result<(), StoreError> {
        for item in items {
            self.require_matching_owner(&item.owner)?;
        }
        self.store.create_conversation_items(items).await
    }

    /// List a conversation's items visible to this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend query fails.
    pub async fn list_conversation_items(
        &self,
        conversation_id: &str,
        after_item_id: Option<&str>,
        limit: u32,
        ascending: bool,
    ) -> Result<Vec<ConversationItemRecord>, StoreError> {
        self.store
            .list_conversation_items(&self.owner, conversation_id, after_item_id, limit, ascending)
            .await
    }

    /// Read complete ordered history from an owner-scoped snapshot. SQL
    /// backends decode item rows incrementally, without loading the retired cache
    /// unless the conversation has only legacy cache data.
    ///
    /// # Errors
    ///
    /// Returns a store error when reading or decoding the history fails.
    pub async fn conversation_history(
        &self,
        conversation_id: &str,
    ) -> Result<Option<Vec<serde_json::Value>>, StoreError> {
        self.store.conversation_history(&self.owner, conversation_id).await
    }

    /// Return the subset of `item_ids` already present for this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend query fails.
    pub async fn get_existing_conversation_item_ids(
        &self,
        conversation_id: &str,
        item_ids: &[&str],
    ) -> Result<Vec<String>, StoreError> {
        self.store
            .get_existing_conversation_item_ids(&self.owner, conversation_id, item_ids)
            .await
    }

    /// Retrieve a single conversation item visible to this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend query fails.
    pub async fn get_conversation_item(
        &self,
        conversation_id: &str,
        item_id: &str,
    ) -> Result<Option<ConversationItemRecord>, StoreError> {
        self.store
            .get_conversation_item(&self.owner, conversation_id, item_id)
            .await
    }

    /// Delete a single conversation item visible to this owner.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend mutation fails.
    pub async fn delete_conversation_item(&self, conversation_id: &str, item_id: &str) -> Result<bool, StoreError> {
        self.store
            .delete_conversation_item(&self.owner, conversation_id, item_id)
            .await
    }

    /// Look up an item's position within this owner's conversation.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend query fails.
    pub async fn conversation_item_position(
        &self,
        conversation_id: &str,
        item_id: &str,
    ) -> Result<Option<i64>, StoreError> {
        self.store
            .conversation_item_position(&self.owner, conversation_id, item_id)
            .await
    }

    /// Return the maximum item position in this owner's conversation.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend query fails.
    pub async fn max_item_position(&self, conversation_id: &str) -> Result<i64, StoreError> {
        self.store.max_item_position(&self.owner, conversation_id).await
    }

    /// Atomically insert items and invalidate this owner's retired message cache.
    ///
    /// # Errors
    ///
    /// Returns an invalid-input error for an owner mismatch or the backend
    /// error from persistence.
    pub async fn create_items_and_sync_messages(
        &self,
        conversation_id: &str,
        items: &[ConversationItemRecord],
    ) -> Result<(), StoreError> {
        for item in items {
            self.require_matching_owner(&item.owner)?;
        }
        self.store
            .create_items_and_sync_messages(&self.owner, conversation_id, items)
            .await
    }

    /// Append items only if the new write and any legacy-prefix migration fit the budget.
    ///
    /// # Errors
    ///
    /// Returns an owner mismatch, budget overflow, or backend error.
    pub async fn create_items_and_sync_messages_bounded(
        &self,
        conversation_id: &str,
        items: &[ConversationItemRecord],
        max_append_charge_bytes: usize,
    ) -> Result<(), StoreError> {
        for item in items {
            self.require_matching_owner(&item.owner)?;
        }
        self.store
            .create_items_and_sync_messages_bounded(&self.owner, conversation_id, items, max_append_charge_bytes)
            .await
    }

    /// Delete an item and return the conversation snapshot under the same lock.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend mutation fails.
    pub async fn delete_item_and_get_conversation(
        &self,
        conversation_id: &str,
        item_id: &str,
    ) -> Result<Option<ConversationSnapshot>, StoreError> {
        self.store
            .delete_item_and_get_conversation(&self.owner, conversation_id, item_id)
            .await
    }

    /// Atomically delete an item and invalidate this owner's retired message cache.
    ///
    /// # Errors
    ///
    /// Returns a store error when the backend mutation fails.
    pub async fn delete_item_and_sync_messages(
        &self,
        conversation_id: &str,
        item_id: &str,
    ) -> Result<bool, StoreError> {
        self.store
            .delete_item_and_sync_messages(&self.owner, conversation_id, item_id)
            .await
    }

    /// Reject records built under a different owner scope.
    fn require_matching_owner(&self, owner: &StateOwner) -> Result<(), StoreError> {
        if owner == &self.owner {
            Ok(())
        } else {
            Err(StoreError::InvalidInput(
                "record owner does not match owner-scoped store".to_owned(),
            ))
        }
    }
}

impl StoreRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stores: Arc::new(DashMap::new()),
            ready: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Register a named combined backend.
    ///
    /// # Errors
    ///
    /// Returns `StoreError::Unavailable` if a store with the same name is
    /// already registered.
    pub fn register(&self, name: &Arc<str>, store: Arc<dyn PersistedStateBackend>) -> Result<(), StoreError> {
        self.register_handle(name, BackendHandle::persisted_state(store))
    }

    /// Register a named backend of any kind.
    ///
    /// # Errors
    ///
    /// Returns `StoreError::Unavailable` if a backend with the same name is
    /// already registered.
    pub fn register_handle(&self, name: &Arc<str>, handle: BackendHandle) -> Result<(), StoreError> {
        match self.stores.entry(Arc::clone(name)) {
            Entry::Vacant(entry) => {
                entry.insert(handle);
                Ok(())
            },
            Entry::Occupied(_) => Err(StoreError::Unavailable(format!(
                "persisted-state store '{name}' is already registered"
            ))),
        }
    }

    /// Remove a named backend, rolling back a partially provisioned attempt so a
    /// later reference's failure does not leave earlier entries registered.
    pub fn deregister(&self, name: &str) {
        self.stores.remove(name);
    }

    /// Look up a backend by name and bind all request-driven access to `owner`.
    #[must_use]
    pub fn get_scoped(&self, name: &str, owner: &StateOwner) -> Option<OwnerScopedStore> {
        self.get_backend(name).map(|store| OwnerScopedStore {
            store,
            owner: owner.clone(),
        })
    }

    /// Return whether a named backend is already registered.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.stores.contains_key(name)
    }

    /// Look up the raw combined backend handle by name.
    ///
    /// Returned for process-wide maintenance that runs outside any single
    /// request, such as the TTL reaper, which deletes expired rows un-scoped by
    /// owner. Request-path code must use [`Self::get_scoped`] instead so every
    /// query stays bound to one tenant.
    #[must_use]
    pub fn backend(&self, name: &str) -> Option<Arc<dyn PersistedStateBackend>> {
        self.get_backend(name)
    }

    /// Look up a file catalog by name.
    ///
    /// Returns `None` when the name is unregistered or holds a different kind
    /// of backend. Clones the handle's `Arc`s only.
    #[must_use]
    pub fn file_catalog(&self, name: &str) -> Option<Arc<dyn FileCatalog>> {
        self.get_file_catalog(name)
    }

    /// Mark this listener's complete store set ready for request traffic.
    pub fn mark_ready(&self) {
        self.ready.store(true, Ordering::Release);
    }

    /// Return whether every configured backend for this listener is registered.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    /// Internal lookup of the registered handle of any kind.
    fn get_handle(&self, name: &str) -> Option<BackendHandle> {
        self.stores.get(name).map(|r| r.value().clone())
    }

    /// Internal raw lookup used only to construct a constrained facade.
    fn get_backend(&self, name: &str) -> Option<Arc<dyn PersistedStateBackend>> {
        match self.get_handle(name)? {
            BackendHandle::PersistedState(backend) => Some(backend),
            BackendHandle::FileCatalog(_) => None,
        }
    }

    /// Internal lookup of a file catalog by name.
    fn get_file_catalog(&self, name: &str) -> Option<Arc<dyn FileCatalog>> {
        match self.get_handle(name)? {
            BackendHandle::FileCatalog(catalog) => Some(catalog),
            BackendHandle::PersistedState(_) => None,
        }
    }

    /// Return whether two registry handles share the same backing storage.
    #[must_use]
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.stores, &other.stores) && Arc::ptr_eq(&self.ready, &other.ready)
    }
}

impl Default for StoreRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[cfg(feature = "test-support")]
mod tests {
    #![expect(clippy::expect_used, reason = "test fixtures")]

    use std::time::Duration;

    use async_trait::async_trait;

    use super::*;
    use crate::{
        files::{
            CatalogError, CleanupClaim, FileCatalog, FileCompletion, FileListQuery, FileRecord, FileRecordPage,
            NewFile, StoredFile,
        },
        memory::InMemoryStore,
    };

    /// Catalog whose every operation fails; the tests only compare handles.
    struct StubCatalog;

    fn stub_err<T>() -> Result<T, CatalogError> {
        Err(CatalogError::Conflict)
    }

    #[async_trait]
    impl FileCatalog for StubCatalog {
        async fn create_pending(&self, _file: &NewFile) -> Result<u64, CatalogError> {
            stub_err()
        }

        async fn complete_upload(
            &self,
            _owner: &StateOwner,
            _id: &str,
            _completion: FileCompletion,
        ) -> Result<FileRecord, CatalogError> {
            stub_err()
        }

        async fn fail_upload(&self, _owner: &StateOwner, _id: &str) -> Result<(), CatalogError> {
            stub_err()
        }

        async fn get_ready(&self, _owner: &StateOwner, _id: &str) -> Result<Option<StoredFile>, CatalogError> {
            stub_err()
        }

        async fn list_ready(
            &self,
            _owner: &StateOwner,
            _query: &FileListQuery,
        ) -> Result<FileRecordPage, CatalogError> {
            stub_err()
        }

        async fn mark_for_deletion(&self, _owner: &StateOwner, _id: &str) -> Result<bool, CatalogError> {
            stub_err()
        }

        async fn mark_expired_for_deletion(&self, _limit: u32) -> Result<u32, CatalogError> {
            stub_err()
        }

        async fn fail_abandoned_uploads(&self, _abandon_after: Duration, _limit: u32) -> Result<u32, CatalogError> {
            stub_err()
        }

        async fn claim_cleanup(&self, _lease: Duration, _limit: u32) -> Result<Vec<CleanupClaim>, CatalogError> {
            stub_err()
        }

        async fn complete_cleanup(&self, _claim: &CleanupClaim) -> Result<bool, CatalogError> {
            stub_err()
        }
    }

    fn files_handle() -> BackendHandle {
        BackendHandle::file_catalog(Arc::new(StubCatalog))
    }

    fn persisted_handle() -> BackendHandle {
        BackendHandle::persisted_state(Arc::new(InMemoryStore::new()))
    }

    #[test]
    fn kind_mismatch_lookups_return_none() {
        let registry = StoreRegistry::new();
        let files: Arc<str> = Arc::from("files");
        let state: Arc<str> = Arc::from("state");
        registry
            .register_handle(&files, files_handle())
            .expect("register files");
        registry
            .register_handle(&state, persisted_handle())
            .expect("register state");

        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").expect("owner");
        assert!(
            registry.backend("files").is_none(),
            "files handle is not persisted state"
        );
        assert!(registry.get_scoped("files", &owner).is_none());
        assert!(registry.file_catalog("state").is_none(), "persisted state is not files");
        assert!(registry.file_catalog("missing").is_none());
        assert!(registry.backend("state").is_some());
        assert!(registry.file_catalog("files").is_some());
        assert!(registry.contains("files"), "contains is kind-agnostic");
    }

    #[test]
    fn register_handle_rejects_duplicates_across_kinds() {
        let registry = StoreRegistry::new();
        let name: Arc<str> = Arc::from("files");
        registry.register_handle(&name, files_handle()).expect("first");
        assert!(registry.register_handle(&name, files_handle()).is_err());
        assert!(registry.register_handle(&name, persisted_handle()).is_err());
        assert!(registry.register(&name, Arc::new(InMemoryStore::new())).is_err());
    }
}
