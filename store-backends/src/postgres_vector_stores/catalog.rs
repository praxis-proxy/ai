// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Vector store catalog dispatch. Only the durable outcome receipt makes
//! ingestion completion safe to repeat after an ambiguous commit.

use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

use async_trait::async_trait;

use praxis_ai_store::{
    StateOwner,
    vector_stores::{
        AttachmentKey, AttachmentListQuery, AttachmentRecord, AttributeFilter, Attributes, CatalogError, CatalogResult,
        Change, CleanupClaim, EmbeddingProfile, GenerationKey, IngestionClaim, IngestionOutcome, NewAttachment,
        NewStoreSettings, OnRevisionChange, PreparedSearch, PublishedContent, RecordPage, SearchFileInfo, SearchScope,
        StoreChanges, StoreListQuery, StoreRecord, VectorStoreCatalog, VectorStoreId,
    },
};

use super::{PostgresVectorStoreCatalog, attachments, ingestion, lifecycle, search, stores, valid_text};
use crate::postgres_retry::with_retry;

#[async_trait]
impl VectorStoreCatalog for PostgresVectorStoreCatalog {
    async fn create_with_files(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        settings: NewStoreSettings,
        profile: EmbeddingProfile,
        files: Vec<NewAttachment>,
    ) -> CatalogResult<StoreRecord> {
        if !valid_text(&settings.name) || settings.description.as_deref().is_some_and(|text| !valid_text(text)) {
            return Err(CatalogError::InvalidSettings);
        }
        self.finish(stores::create(self, owner, store.as_str(), settings, profile, files).await)
    }

    async fn get_store(&self, owner: &StateOwner, store: &VectorStoreId) -> CatalogResult<StoreRecord> {
        self.finish(stores::get(self, owner.tenant_id(), store.as_str()).await)
    }

    async fn list_stores(&self, owner: &StateOwner, query: StoreListQuery) -> CatalogResult<RecordPage<StoreRecord>> {
        self.finish(stores::list(self, owner.tenant_id(), query).await)
    }

    async fn update_store(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        changes: StoreChanges,
    ) -> CatalogResult<StoreRecord> {
        if matches!(&changes.name, Change::Set(name) if !valid_text(name)) {
            return Err(CatalogError::InvalidSettings);
        }
        self.finish(stores::update(self, owner.tenant_id(), store.as_str(), changes).await)
    }

    async fn hide_store(&self, owner: &StateOwner, store: &VectorStoreId) -> CatalogResult<()> {
        self.finish(stores::hide(self, owner.tenant_id(), store.as_str()).await)
    }

    async fn attach_pending(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        file: NewAttachment,
    ) -> CatalogResult<AttachmentRecord> {
        self.finish(attachments::attach(self, owner, store, file).await)
    }

    async fn get_attachment(&self, owner: &StateOwner, key: &AttachmentKey) -> CatalogResult<AttachmentRecord> {
        self.finish(attachments::get(self, owner.tenant_id(), key).await)
    }

    async fn list_attachments(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        query: AttachmentListQuery,
    ) -> CatalogResult<RecordPage<AttachmentRecord>> {
        self.finish(attachments::list(self, owner.tenant_id(), store.as_str(), query).await)
    }

    async fn replace_attributes(
        &self,
        owner: &StateOwner,
        key: &AttachmentKey,
        value: Option<Attributes>,
    ) -> CatalogResult<AttachmentRecord> {
        self.finish(attachments::replace(self, owner.tenant_id(), key, value).await)
    }

    async fn hide_attachment(&self, owner: &StateOwner, key: &AttachmentKey) -> CatalogResult<()> {
        self.finish(attachments::hide(self, owner.tenant_id(), key).await)
    }

    async fn claim_ingestion(&self, lease_for: Duration) -> CatalogResult<Option<IngestionClaim>> {
        self.finish(ingestion::claim(self, lease_for).await)
    }

    async fn renew_ingestion(&self, claim: &IngestionClaim, lease_for: Duration) -> CatalogResult<()> {
        self.finish(ingestion::renew(self, claim, lease_for).await)
    }

    async fn finish_ingestion(&self, claim: &IngestionClaim, outcome: IngestionOutcome) -> CatalogResult<()> {
        with_retry(|| async { self.attempt(ingestion::finish(self, claim, &outcome).await) })
            .await
            .map_err(|e| CatalogError::Backend(Box::new(e)))?
    }

    async fn published_content(&self, owner: &StateOwner, key: &AttachmentKey) -> CatalogResult<PublishedContent> {
        self.finish(attachments::content(self, owner.tenant_id(), key).await)
    }

    async fn prepare_search(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        filter: Option<&AttributeFilter>,
    ) -> CatalogResult<PreparedSearch> {
        self.finish(search::prepare(self, owner.tenant_id(), store.as_str(), filter).await)
    }

    async fn finish_search(
        &self,
        owner: &StateOwner,
        scope: &SearchScope,
        hits: HashSet<GenerationKey>,
        on_change: OnRevisionChange,
    ) -> CatalogResult<HashMap<GenerationKey, SearchFileInfo>> {
        self.finish(search::finish(self, owner.tenant_id(), scope, hits, on_change).await)
    }

    async fn expire_due_stores(&self, limit: u32) -> CatalogResult<u32> {
        self.finish(lifecycle::expire_due(self, limit).await)
    }

    async fn sweep_due_attachments(&self, limit: u32) -> CatalogResult<u32> {
        self.finish(lifecycle::sweep(self, limit).await)
    }

    async fn claim_cleanup(&self, lease_for: Duration) -> CatalogResult<Option<CleanupClaim>> {
        self.finish(lifecycle::claim(self, lease_for).await)
    }

    async fn finish_cleanup(&self, claim: &CleanupClaim) -> CatalogResult<()> {
        self.finish(lifecycle::finish(self, claim).await)
    }
}
