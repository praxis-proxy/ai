// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Response store persistence layer for AI API filters.
//!
//! The persistence contracts (traits, records, owner, registry, in-memory
//! backend) live in the SQL-free `praxis-ai-store` crate and are re-exported
//! here at their original paths. This module keeps the SQL backends and the
//! transport-bound registry wrapper.

mod discovery;
pub mod plan;

// The SQL backends live in the praxis-ai-store-backends crate (#1260). The
// concrete stores, the `to_pg_ssl_mode` helper, and the provisioning factory are
// re-exported below at their original `crate::store::*` paths for the
// serving-runtime provisioning bridge and the crate's store test suites. The
// responses and conversations filters reach the backend URL, TLS, and table
// identifier helpers directly from praxis-ai-store-backends.

#[cfg(test)]
#[cfg(all(feature = "_store-postgres", feature = "store-sqlite"))]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests;

use std::sync::Arc;

#[cfg(feature = "openai-files")]
pub use praxis_ai_store::FilesBackendFactory;
use praxis_ai_store::StoreRegistry;
// The persistence contracts moved to praxis-ai-store; re-exported at their old
// paths so existing `crate::store::*` references keep compiling. OwnerScopedStore
// keeps its former name here.
pub use praxis_ai_store::{
    BudgetedRecord, ConversationItemRecord, ConversationItemStore, ConversationRecord, EventLogStatus, FilesBackend,
    OwnerScopedStore as OwnerScopedResponseStore, PendingApprovalRecord, PersistedStateBackend, ResponseCasOutcome,
    ResponseEventRecord, ResponseRecord, ResponseStore, StoreError, json_payload_charge, json_values_charge,
    json_values_fit,
};
// TLS mode and compression config live in the SQL-free contract crate,
// re-exported here at their old paths.
pub use praxis_ai_store::{CompressionAlgorithm, SslMode, StoreCompressionConfig};
#[cfg(feature = "store-sqlite")]
pub use praxis_ai_store_backends::SqliteResponseStore;
#[cfg(any(feature = "store-sqlite", feature = "_store-postgres"))]
pub use praxis_ai_store_backends::store_backend_factories;
#[cfg(feature = "_store-postgres")]
pub use praxis_ai_store_backends::to_pg_ssl_mode;
#[cfg(feature = "_store-postgres")]
pub use praxis_ai_store_backends::{PgTlsConfig, PostgresResponseStore};

use crate::StateOwner;

/// Build the files combinator factory with every compiled-in catalog backend.
///
/// Without `_store-postgres` there is no catalog backend, so any files config
/// fails validation with an unknown-catalog-backend error.
#[cfg(feature = "openai-files")]
#[must_use]
pub fn files_backend_factory() -> Arc<dyn praxis_ai_store::StoreBackendFactory> {
    #[cfg(feature = "_store-postgres")]
    let catalogs = praxis_ai_store_backends::file_catalog_factories();
    #[cfg(not(feature = "_store-postgres"))]
    let catalogs = Vec::new();
    Arc::new(FilesBackendFactory::new(catalogs))
}

// -----------------------------------------------------------------------------
// ResponseStoreRegistry
// -----------------------------------------------------------------------------

/// Transport-bound wrapper over the SQL-free [`StoreRegistry`].
///
/// The registry itself carries no transport dependency; this wrapper adds the
/// [`praxis_filter::PipelineExtension`] binding so a listener can install it and
/// filters can resolve it from the request context. Filters look up stores by
/// name at request time and take an owner-scoped handle.
#[derive(Clone, Default)]
pub struct ResponseStoreRegistry {
    /// The underlying transport-free registry.
    inner: StoreRegistry,
}

impl ResponseStoreRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: StoreRegistry::new(),
        }
    }

    /// Register a named combined backend.
    ///
    /// # Errors
    ///
    /// Returns `StoreError::Unavailable` if a store with the same name is
    /// already registered.
    pub fn register(&self, name: &Arc<str>, store: Arc<dyn PersistedStateBackend>) -> Result<(), StoreError> {
        self.inner.register(name, store)
    }

    /// Look up a Files backend by name.
    #[must_use]
    pub fn files(&self, name: &str) -> Option<FilesBackend> {
        self.inner.files(name)
    }

    /// Look up a backend by name and bind all request-driven access to `owner`.
    #[must_use]
    pub fn get_scoped(&self, name: &str, owner: &StateOwner) -> Option<OwnerScopedResponseStore> {
        self.inner.get_scoped(name, owner)
    }

    /// Return whether a named backend is already registered.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.inner.contains(name)
    }

    /// Mark every store required by this listener ready for request traffic.
    pub fn mark_ready(&self) {
        self.inner.mark_ready();
    }

    /// Return whether every configured store for this listener is registered.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.inner.is_ready()
    }

    /// Return whether two registry handles share the same backing storage.
    #[must_use]
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        self.inner.shares_storage_with(&other.inner)
    }
}

impl praxis_filter::PipelineExtension for ResponseStoreRegistry {
    fn prepare(&self, extensions: &mut praxis_filter::RequestExtensions) {
        extensions.insert(self.clone());
    }
}

impl From<StoreRegistry> for ResponseStoreRegistry {
    /// Wrap a registry, sharing its backing storage.
    ///
    /// The serving-runtime provisioner installs an empty registry into a pipeline
    /// and later registers backends into the same map through a clone, so the
    /// pipeline observes the backends once provisioning completes.
    fn from(inner: StoreRegistry) -> Self {
        Self { inner }
    }
}

/// Registry name of the process-default response store.
#[cfg(feature = "openai-conversations")]
pub use crate::openai::conversations::{CONVERSATIONS_STORE_NAME, store_ref_config as conversations_store_ref_config};
/// Registry name of the files backend, and the helper that builds its store
/// ref config from a filter entry.
#[cfg(feature = "openai-files")]
pub use crate::openai::files::{FILES_BACKEND_NAME, FILES_FILTER_NAME, store_ref_config as files_store_ref_config};
pub use crate::openai::responses::DEFAULT_STORE_NAME;

/// Filter type that configures the response store. The serving runtime scans
/// filter chains for this type to provision the backends the store filter reads.
pub const RESPONSE_STORE_FILTER_NAME: &str = "openai_responses_store";

/// Filter type that configures the conversations store. The serving runtime
/// scans filter chains for this type to provision the conversations backend the
/// conversations filter reads.
pub const CONVERSATIONS_STORE_FILTER_NAME: &str = "openai_conversations";
