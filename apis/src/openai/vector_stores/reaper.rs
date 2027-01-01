// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Scheduled store expiry, attachment sweeps and retired generation cleanup.

use std::sync::Arc;

use super::{VectorIndex, VectorStoreCatalog};

/// On every scheduled tick, call [`VectorStoreCatalog::expire_due_stores`]
/// then [`VectorStoreCatalog::sweep_due_attachments`], even when no retired
/// generations await cleanup. Claim and discard retired generations separately.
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
    /// Store expiry, attachment deadlines, cleanup leases and acknowledgements.
    pub catalog: Arc<dyn VectorStoreCatalog>,
    /// Discard and fence retired generations before acknowledging cleanup.
    pub index: Arc<dyn VectorIndex>,
}
