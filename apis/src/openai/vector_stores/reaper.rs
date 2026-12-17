// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Scheduled vector store expiry and retired generation cleanup.

use std::sync::Arc;

use super::{VectorIndex, VectorStoreCatalog};

/// Scheduled expiry and cleanup dependencies. Expiry runs on every tick,
/// independently of whether any cleanup claims are available.
///
/// ```
/// use std::sync::Arc;
///
/// use praxis_ai_apis::openai::vector_stores::{Reaper, VectorIndex, VectorStoreCatalog};
///
/// fn build_reaper(catalog: Arc<dyn VectorStoreCatalog>, index: Arc<dyn VectorIndex>) -> Reaper {
///     Reaper { catalog, index }
/// }
/// ```
pub struct Reaper {
    /// Store expiry, cleanup leases and acknowledgements.
    pub catalog: Arc<dyn VectorStoreCatalog>,
    /// Discard and fence retired generations before acknowledging cleanup.
    pub index: Arc<dyn VectorIndex>,
}
