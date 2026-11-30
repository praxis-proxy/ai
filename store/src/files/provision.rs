// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Provisioned Files backend: what the Files service takes from provisioning.

use std::sync::Arc;

use super::FileCatalog;

/// Everything the Files service needs from provisioning, bound together.
///
/// Cloning copies `Arc`s only.
#[derive(Clone)]
pub struct FilesBackend {
    /// Durable file metadata, quota and cleanup state.
    pub catalog: Arc<dyn FileCatalog>,
}
