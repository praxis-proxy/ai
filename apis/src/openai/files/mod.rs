// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! OpenAI Files API family.
//!
//! With `openai-files`, this module also exposes the service, metadata
//! catalog, and byte-store contracts for a local implementation. The default
//! service implements upload, retrieval, listing, download, and deletion.
//! The `openai_files` filter serves metadata and deletion locally, plus
//! downloads when supplied with a Files service. Production registration
//! and S3 transport are tracked in #504.

#[cfg(feature = "openai-files")]
mod build;
#[cfg(feature = "openai-files")]
mod cleanup;
#[cfg(feature = "openai-files")]
mod config;

/// Registry name the file catalog is provisioned under.
#[cfg(feature = "openai-files")]
pub const FILE_CATALOG_NAME: &str = "file_catalog";
#[cfg(feature = "openai-files")]
pub(crate) mod contracts;
#[cfg(feature = "openai-files")]
mod filter;
#[cfg(feature = "openai-files")]
mod handlers;
#[cfg(feature = "openai-files")]
mod mapping;
#[cfg(feature = "openai-files")]
mod model;
#[cfg(feature = "openai-files")]
mod openapi;
pub(crate) mod routes;
#[cfg(feature = "openai-files")]
mod service;
#[cfg(feature = "openai-files")]
mod store;

#[cfg(feature = "openai-files")]
pub use build::build_cleanup_store;
#[cfg(feature = "openai-files")]
pub use cleanup::{CleanupStats, FileCleanupPolicy, cleanup_policy_from_files, run_cleanup_pass};
#[cfg(feature = "openai-files")]
pub use config::{FILES_FILTER_NAME, catalog_backend_id, store_ref_config};
#[cfg(feature = "openai-files")]
pub use contracts::{FilePurpose, InvalidField, ListOrder as FileListOrder, UploadPurpose};
#[cfg(feature = "openai-files")]
pub use filter::OpenaiFilesFilter;
#[cfg(feature = "openai-files")]
pub use model::{FileExpiration, FileInfo, FileList, FilePage, FileStream, FileUploadMetadata};
#[cfg(feature = "openai-files")]
pub use openapi::implementation_openapi_json;
#[cfg(feature = "openai-files")]
pub use praxis_ai_store::{CatalogError, FileCatalog};
#[cfg(feature = "openai-files")]
pub use service::{
    DefaultFileService, FileDownload, FileService, FileServiceConfigError, FileServiceError, FileServiceLimits,
    FileUploadSession,
};
#[cfg(feature = "openai-files-s3")]
pub use store::S3FileStore;
#[cfg(feature = "openai-files")]
pub use store::{FileStore, FileStoreError, FileStoreWriter};

#[cfg(test)]
#[cfg(feature = "openai-files")]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::print_stdout,
    reason = "tests"
)]
mod tests;
