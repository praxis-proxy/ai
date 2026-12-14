// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Managed Responses WebSocket sessions with per-turn token quotas and metering.
//!
//! Enable `responses-websocket-filter` on the AI server. Use a verified
//! subject established before upgrade. For durable budgets, select a storage
//! driver separately and configure the policy's identity mapping.
//!
//! ```
//! let registry = praxis_ai_filters::build_ai_registry();
//! assert!(registry.is_security_filter("responses_websocket"));
//! ```

mod accounting;
mod ceiling;
mod config;
pub mod metering;
mod provider;
mod proxy;
mod quota;
mod response;
mod settlement;

use praxis_core::subrequest::SubRequestClient;
use praxis_filter::FilterRegistry;
pub use proxy::register_with_exporter;

/// Maximum complete application message accepted on a provider connection.
const MAX_MESSAGE: usize = 64 * 1024;

/// Install the built-in factory through the AI filter registry.
#[expect(clippy::panic, reason = "duplicate names are a registry construction error")]
pub(crate) fn register(registry: &mut FilterRegistry, client: Option<&SubRequestClient>) {
    register_with_exporter(registry, client, None)
        .unwrap_or_else(|_| panic!("duplicate filter name: responses_websocket"));
}
