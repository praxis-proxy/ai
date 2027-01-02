// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Typed in-process guardrail selection carrier.
//!
//! **Planned:** a trusted selection producer (such as `maas_guardrail_select`)
//! will publish a [`GuardrailSelection`] into
//! [`praxis_filter::HttpFilterContext::extensions`] during request processing.
//! `ai_guardrails` in catalog mode will consume that extension to determine
//! which catalog checks apply to the current request.
//!
//! The planned catalog-mode contract distinguishes presence in `ctx.extensions`
//! from absence:
//! - **Absent (`None`)**: selection did not run or failed to publish; catalog mode fails closed (`500`).
//! - **Present and empty (`GuardrailSelection::empty()`)**: selection ran and explicitly chose zero checks; catalog
//!   mode skips body inspection and forwards the request/response without buffering.
//! - **Present and non-empty**: catalog mode validates every ID against its configured catalog allowlist and runs
//!   matching checks in forward catalog order.

use std::collections::BTreeSet;

/// Verified set of guardrail policy/check IDs selected for a single request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardrailSelection {
    /// Deterministic ordered set of selected guardrail check IDs.
    check_ids: BTreeSet<String>,
}

impl GuardrailSelection {
    /// Construct an explicit empty selection (zero guardrail checks active).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            check_ids: BTreeSet::new(),
        }
    }

    /// Construct a selection from an iterator of guardrail check IDs.
    #[must_use]
    pub fn new<I, S>(ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            check_ids: ids.into_iter().map(Into::into).collect(),
        }
    }

    /// Return the verified check IDs selected for this request.
    #[must_use]
    pub fn check_ids(&self) -> &BTreeSet<String> {
        &self.check_ids
    }

    /// Whether zero guardrail checks were selected.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.check_ids.is_empty()
    }

    /// Number of selected guardrail check IDs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.check_ids.len()
    }

    /// Whether `id` is present in this selection.
    #[must_use]
    pub fn contains(&self, id: &str) -> bool {
        self.check_ids.contains(id)
    }
}

#[cfg(test)]
mod tests {
    use super::GuardrailSelection;

    #[test]
    fn empty_selection_is_empty() {
        let selection = GuardrailSelection::empty();
        assert!(selection.is_empty());
        assert_eq!(selection.len(), 0);
        assert!(!selection.contains("check-a"));
    }

    #[test]
    fn new_deduplicates_and_orders_ids() {
        let selection = GuardrailSelection::new(["check-b", "check-a", "check-b"]);
        assert!(!selection.is_empty());
        assert_eq!(selection.len(), 2);
        assert!(selection.contains("check-a"));
        assert!(selection.contains("check-b"));
        let collected: Vec<&str> = selection.check_ids().iter().map(String::as_str).collect();
        assert_eq!(collected, vec!["check-a", "check-b"]);
    }
}
