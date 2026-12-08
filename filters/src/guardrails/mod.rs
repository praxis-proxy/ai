// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! AI guardrails filter: calls external content safety providers
//! (e.g. `NeMo` Guardrails) to evaluate request and response bodies.

pub(crate) mod config;
mod filter;
mod metrics;
pub(crate) mod providers;

pub use metrics::seed_guardrail_callout_metrics;

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::needless_raw_strings,
    clippy::needless_raw_string_hashes,
    reason = "tests"
)]
mod tests;

pub use filter::AiGuardrailsFilter;
