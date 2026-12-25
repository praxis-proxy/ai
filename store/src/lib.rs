// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Internal, unstable persisted-state contracts for praxis-ai.
//!
//! SQL-free and transport-free: the persistence traits, record types, the owner
//! identity, a unified backend registry, and an in-memory backend. This crate
//! is an unpublished (`publish = false`), first-party workspace implementation
//! detail with no external API and no semver promise.

mod backend_config;
#[cfg(feature = "compression")]
pub mod compression;
mod factory;
mod files;
mod owner;
mod reaper_config;
mod registry;
mod retained_payload;
mod schema_objects;
mod size;
mod traits;
mod types;
pub mod vector_stores;

#[cfg(feature = "test-support")]
pub mod memory;

#[cfg(feature = "test-support")]
pub mod contract_tests;

pub use backend_config::{
    DEFAULT_ACQUIRE_TIMEOUT_SECS, DEFAULT_IDLE_TIMEOUT_SECS, DEFAULT_MAX_CONNECTIONS, DEFAULT_MIN_CONNECTIONS,
    MAX_IDENTIFIER_LEN, PoolConfig, SslMode, validate_table_identifier,
};
#[cfg(feature = "compression")]
pub use compression::{CompressionAlgorithm, StoreCompressionConfig};
pub use factory::{
    BackendError, BackendHandle, BackendNamespaceKey, EffectiveConfigKey, ProvisionedBackend, RetireBackend,
    StoreBackendFactory,
};
#[cfg(feature = "test-support")]
pub use files::StubCatalog;
pub use files::{
    CatalogError, CleanupClaim, CleanupState, FileCatalog, FileCompletion, FileListQuery, FileRecord, FileRecordPage,
    NewFile, POSTGRES_FILE_CATALOG_BACKEND_ID, SortDirection, StoredFile,
};
pub use owner::{StateOwner, StateOwnerError, validate_component};
pub use reaper_config::{DEFAULT_SWEEP_BATCH_SIZE, DEFAULT_SWEEP_INTERVAL_SECS, ReaperConfig, ReaperPolicy};
pub use registry::{OwnerScopedStore, StoreRegistry};
pub use retained_payload::{
    RETAINED_JSON_BYTE_MULTIPLIER, RETAINED_JSON_NODE_BYTES, json_payload_charge, json_values_charge, retained_charge,
};
pub use schema_objects::{SchemaObject, responses_schema_objects, responses_schema_objects_from_config};
pub use size::json_values_fit;
pub use traits::{ConversationItemStore, PersistedStateBackend, ResponseStore};
pub use types::{
    BudgetedRecord, ConversationItemRecord, ConversationRecord, ConversationSnapshot, EventLogStatus,
    PendingApprovalRecord, ResponseCasOutcome, ResponseEventRecord, ResponseRecord, StoreError, SweepStats,
};
pub use vector_stores::{VectorIndex, VectorStoreCatalog};
