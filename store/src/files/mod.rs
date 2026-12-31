// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! The [`FileCatalog`] contract: durable file metadata, lifecycle state,
//! tenant quota and cleanup claims for the Files API.
//!
//! SQL-free, like the rest of this crate. Backends live in
//! `praxis-ai-store-backends`.

mod catalog;
mod error;
#[cfg(feature = "test-support")]
mod stub;
mod types;

/// Backend id of the Postgres file catalog factory.
///
/// Lives in this SQL-free crate so both `apis` and `store-backends` can name it.
pub const POSTGRES_FILE_CATALOG_BACKEND_ID: &str = "postgres_file_catalog";

pub use catalog::FileCatalog;
pub use error::CatalogError;
#[cfg(feature = "test-support")]
pub use stub::StubCatalog;
pub use types::{
    CleanupClaim, CleanupState, FileCompletion, FileListQuery, FileRecord, FileRecordPage, NewFile, SortDirection,
    StoredFile,
};
