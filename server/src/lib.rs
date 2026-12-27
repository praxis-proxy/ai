// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Server bootstrap for Praxis AI.

mod fd_limit;
#[cfg(any(feature = "openai-mcp-tools", feature = "anthropic-mcp-connector-filter"))]
mod mcp_request_named;
#[cfg(feature = "complexity-policy")]
pub mod modelcar;
mod modelcar_deployment;
pub(crate) mod pipelines;
#[cfg(feature = "_store-backend")]
pub mod readiness;
#[cfg(feature = "_store-backend")]
pub(crate) mod reaper;
pub(crate) mod reload;
mod server;
#[cfg(feature = "_store-backend")]
pub mod store_provision;
mod subrequest;
pub(crate) mod watcher;
pub use modelcar_deployment::validate_modelcar_deployment;
#[cfg(feature = "complexity-policy")]
pub use pipelines::validate_complexity_policy_pipeline;
#[cfg(feature = "_store-backend")]
pub use pipelines::validate_pipelines_with_store_wiring;
#[cfg(feature = "openai-responses")]
pub use pipelines::{agentic_request_body_cap, prepare_agentic_budget_entries};
pub use pipelines::{build_listener_pipeline, resolve_pipelines};
pub use praxis_ai_filters::{InFlightRegistry, install_pipeline_extensions, seed_guardrail_callout_metrics};
pub use praxis_core::logging::init_tracing;
pub use server::{
    check_root_privilege, fatal, fips_blocker, install_crypto_provider, resolve_config_path, run_server,
    run_server_with_registry,
};
pub use subrequest::create_subrequest_client;

/// Per-listener response-store registries threaded through serve, reload, and
/// pipeline resolution.
#[cfg(feature = "store")]
pub(crate) type StoreRegistries = std::collections::HashMap<String, praxis_ai_apis::store::ResponseStoreRegistry>;

/// Serving-runtime command handle used to provision store generations during
/// config reload. Backend-free builds carry a placeholder because they have no
/// concrete factory or pool lifecycle to drive.
#[cfg(feature = "_store-backend")]
pub(crate) type StoreReloadHandle = store_provision::StoreReloadHandle;
/// Feature-off placeholder for [`StoreReloadHandle`].
#[cfg(not(feature = "_store-backend"))]
#[derive(Clone, Default)]
pub(crate) struct StoreReloadHandle(std::marker::PhantomData<()>);

/// A shared, swappable handle to the current cluster health registry. Reload
/// stores a freshly built registry here so the readiness endpoint reads current
/// cluster health rather than the snapshot captured at startup.
pub(crate) type SharedHealthRegistry = std::sync::Arc<std::sync::Mutex<praxis_core::health::HealthRegistry>>;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Built-in fallback configuration branded for praxis-ai.
const DEFAULT_CONFIG: &str = include_str!("default.yaml");

// -----------------------------------------------------------------------------
// Configuration Loading
// -----------------------------------------------------------------------------

/// Load configuration from an explicit path, falling back to
/// `praxis.yaml` in the working directory, then the praxis-ai
/// built-in default.
///
/// # Errors
///
/// Returns [`ProxyError::Config`] if the resolved config source
/// cannot be loaded or is invalid.
///
/// [`ProxyError::Config`]: praxis_core::errors::ProxyError::Config
pub fn load_config(
    explicit_path: Option<&str>,
) -> Result<praxis_core::config::Config, praxis_core::errors::ProxyError> {
    praxis_core::config::Config::load(explicit_path, DEFAULT_CONFIG)
}

// -----------------------------------------------------------------------------
// External Filter Discovery
// -----------------------------------------------------------------------------

// Provides: fn register_external_filters(&mut FilterRegistry)
include!(concat!(env!("OUT_DIR"), "/external_filters.rs"));

/// Build a [`FilterRegistry`] with core builtins, AI filters,
/// optional `llm-d` `ext_proc`, and auto-discovered external filters.
///
/// When the `llmd-ext-proc` feature is enabled, the
/// `ext_proc` filter is registered for `llm-d` integration.
///
/// The shared [`SubRequestClient`] is captured by filters that make
/// HTTP callouts so they share the server-level connection pool
/// instead of creating isolated per-filter connectors.
///
/// [`FilterRegistry`]: praxis_filter::FilterRegistry
/// [`SubRequestClient`]: praxis_core::subrequest::SubRequestClient
#[must_use]
pub fn build_full_registry(
    subrequest_client: &praxis_core::subrequest::SubRequestClient,
) -> praxis_filter::FilterRegistry {
    let mut registry = praxis_filter::FilterRegistry::with_builtins();
    // Hand the shared sub-request connector to the registry's `policy` filters so
    // their outbound calls share this runtime's keepalive pool and admission
    // limit (praxis 0.7.4 moved this off a process-global onto the registry).
    registry.set_policy_connector(subrequest_client.connector());
    praxis_ai_filters::register_ai_filters(&mut registry, Some(subrequest_client));
    register_llmd_ext_proc(&mut registry);
    register_external_filters(&mut registry);
    registry
}

/// Register the `llm-d` `ext_proc` compatibility filter.
///
/// Only available when the `llmd-ext-proc` feature is enabled.
/// This is a compatibility layer for `llm-d`'s current EPP
/// protocol, not a general-purpose `ext_proc` extension point.
/// Native Praxis filters are preferred for general extension work.
#[cfg(feature = "llmd-ext-proc")]
#[expect(clippy::panic, reason = "duplicate filter registration is a fatal configuration bug")]
fn register_llmd_ext_proc(registry: &mut praxis_filter::FilterRegistry) {
    registry
        .register_chain_binding(
            "ext_proc",
            std::sync::Arc::new(praxis_ai_llmd_ext_proc::ExtProcFilter::from_config),
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: ext_proc"));
}

/// No-op when `llmd-ext-proc` is disabled.
#[cfg(not(feature = "llmd-ext-proc"))]
fn register_llmd_ext_proc(_registry: &mut praxis_filter::FilterRegistry) {}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::unwrap_used,
    reason = "tests"
)]
mod tests {
    use praxis_core::config::Config;

    use super::*;

    #[cfg(feature = "llmd-semantic-classifier")]
    #[test]
    fn native_classifier_feature_enables_server_policy_validation() {
        const {
            assert!(
                cfg!(feature = "complexity-policy"),
                "native-only builds must retain pipeline validation"
            );
        }
    }

    fn test_subrequest_client() -> praxis_core::subrequest::SubRequestClient {
        praxis_tls::provider::install();
        praxis_core::subrequest::SubRequestClient::new(praxis_core::subrequest::SubRequestConnector::new(8, None))
    }

    #[test]
    fn default_config_parses_successfully() {
        let config = Config::from_yaml(DEFAULT_CONFIG).expect("DEFAULT_CONFIG should parse");
        assert!(
            !config.listeners.is_empty(),
            "default config should define at least one listener"
        );
    }

    #[test]
    fn default_config_brands_praxis_ai() {
        let config = Config::from_yaml(DEFAULT_CONFIG).expect("DEFAULT_CONFIG should parse");
        let body = config.filter_chains[0].filters[0].config["body"]
            .as_str()
            .expect("AI default static response should define a string body");
        assert_eq!(
            body, r#"{"status": "ok", "server": "praxis-ai"}"#,
            "default config should use the AI-branded response body"
        );
    }

    #[test]
    fn load_config_none_succeeds() {
        let config = load_config(None).expect("load_config(None) should succeed");
        assert!(
            !config.listeners.is_empty(),
            "loaded config should define at least one listener"
        );
    }

    #[test]
    fn routing_filters_are_registered_exactly_once() {
        let registry = build_full_registry(&test_subrequest_client());
        let names = registry.available_filters();
        for expected in ["intelligent_route", "provider_route", "credential_inject"] {
            assert_eq!(
                names.iter().filter(|name| **name == expected).count(),
                1,
                "{expected} must be registered exactly once"
            );
        }
        assert!(!registry.is_security_filter("intelligent_route"));
        assert!(registry.is_security_filter("provider_route"));
        assert!(registry.is_security_filter("credential_inject"));
    }

    #[test]
    fn provider_pipeline_filters_construct_from_registry() {
        let registry = build_full_registry(&test_subrequest_client());
        let peer_config = serde_yaml::from_str(
            "trusted_peers:\n\
             \x20 - cert_digest: 0000000000000000000000000000000000000000000000000000000000000000\n\
             \x20   organization: ai-grid\n",
        )
        .expect("peer config");
        let provider_route_config = serde_yaml::from_str(
            "provider_id: site-a\n\
             routes:\n\
             \x20 - candidate_id: candidate-a\n\
             \x20   cluster: backend\n\
             \x20   model: model-a\n\
             \x20   paths: [/v1/chat/completions]\n",
        )
        .expect("provider route config");
        let credential_config = serde_yaml::from_str(
            "credentials:\n\
             \x20 - name: provider-token\n\
             \x20   namespace: grid-system\n\
             \x20   key: token\n\
             \x20   value: test-only-token\n",
        )
        .expect("credential config");

        for (name, config) in [
            ("peer_identity_trust", &peer_config),
            ("provider_route", &provider_route_config),
            ("credential_inject", &credential_config),
        ] {
            registry
                .create(name, config)
                .unwrap_or_else(|error| panic!("{name} must construct from the full registry: {error}"));
        }
    }
}
