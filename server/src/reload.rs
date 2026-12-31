// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024 Praxis Contributors

//! Hot config reload: validate, build, and atomically swap filter pipelines.
//!
//! AI temporarily carries over endpoint health locally because the Core helper
//! is private. [Praxis #1985](https://github.com/praxis-proxy/praxis/issues/1985)
//! tracks delegating AI reloads to Core through `ServerComposition`.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use praxis_core::{
    config::{Cluster, Config},
    health::{ClusterHealthEntry, HealthRegistry, build_health_registry},
    server::{LifecycleHandle, LifecyclePhase},
};
use praxis_filter::FilterRegistry;
use praxis_protocol::{ListenerPipelines, http::health::ListenerMetaStore};
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

#[cfg(feature = "_store-backend")]
use crate::pipelines::resolve_pipelines_with_stores;

// -----------------------------------------------------------------------------
// Reload
// -----------------------------------------------------------------------------

/// Validate a new config, rebuild pipelines, and atomically swap them
/// into the running server.
///
/// On success, cancels old health check tasks and spawns replacements.
/// A rejected candidate leaves the serving pipelines and probes in place.
///
/// # Errors
///
/// Returns an error if the new config fails validation or pipeline
/// construction, or if the server starts draining before publication.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "orchestration function"
)]
#[expect(
    clippy::allow_attributes,
    reason = "the lint only fires with some tracing feature sets"
)]
#[allow(
    clippy::cognitive_complexity,
    reason = "orchestration function; tracing macro expansion varies with enabled features"
)]
pub(crate) fn reload_pipelines(
    new_config: &Config,
    old_config: &Config,
    registry: &FilterRegistry,
    live: &ListenerPipelines,
    health_shutdown: &Arc<Mutex<CancellationToken>>,
    kv_stores: &praxis_core::kv::KvStoreRegistry,
    inflight_registry: &praxis_ai_filters::InFlightRegistry,
    subrequest_client: &praxis_core::subrequest::SubRequestClient,
    store_reload: &crate::StoreReloadHandle,
    health_slot: &crate::SharedHealthRegistry,
    lifecycle: &LifecycleHandle,
    listener_meta: &ListenerMetaStore,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    check_reload_active(lifecycle.phase())?;
    #[cfg(not(feature = "_store-backend"))]
    let _ = store_reload;
    info!("building new pipelines from reloaded config");
    for listener in &new_config.listeners {
        if live
            .protocol(&listener.name)
            .is_some_and(|bound| bound != listener.protocol)
        {
            return Err(format!("listener '{}' protocol changed; requires restart", listener.name).into());
        }
        if live
            .http1_only(&listener.name)
            .is_some_and(|bound| bound != listener.http1_only)
        {
            return Err(format!("listener '{}' http1_only changed; requires restart", listener.name).into());
        }
    }

    if let Err(e) = praxis_core::logging::validate_log_overrides(new_config) {
        error!(error = %e, "config reload failed: invalid log_overrides");
        return Err(e.into());
    }

    let health_registry = build_health_registry(&new_config.clusters);

    let new_ceiling = crate::subrequest::buffered_response_limit(new_config);
    let updated_client = praxis_core::subrequest::SubRequestClient::with_max_response_bytes(
        subrequest_client.connector().clone(),
        new_ceiling,
    );

    // Validate the complete candidate pipeline before provisioning touches a
    // database. Factory validation alone cannot cover cross-filter contracts or
    // every filter-owned security check, such as SQLite path traversal.
    #[cfg(feature = "_store-backend")]
    let prepared_stores = if crate::store_provision::config_uses_store(new_config)
        || crate::store_provision::config_uses_store(old_config)
    {
        let (validation_registries, _service, _reload, _readiness) =
            crate::store_provision::build_store_wiring(new_config)?;
        resolve_pipelines_with_stores(
            new_config,
            registry,
            &health_registry,
            kv_stores,
            inflight_registry,
            &updated_client,
            &validation_registries,
        )?;
        check_reload_active(lifecycle.phase())?;
        Some(store_reload.prepare(new_config)?)
    } else {
        None
    };

    #[cfg(feature = "_store-backend")]
    let empty_store_registries = crate::StoreRegistries::default();
    #[cfg(feature = "_store-backend")]
    let build = resolve_pipelines_with_stores(
        new_config,
        registry,
        &health_registry,
        kv_stores,
        inflight_registry,
        &updated_client,
        prepared_stores
            .as_ref()
            .map_or(&empty_store_registries, |prepared| &prepared.registries),
    );
    #[cfg(all(feature = "store", not(feature = "_store-backend")))]
    let build = crate::pipelines::resolve_pipelines_with_stores(
        new_config,
        registry,
        &health_registry,
        kv_stores,
        inflight_registry,
        &updated_client,
        &crate::StoreRegistries::default(),
    );
    #[cfg(not(feature = "store"))]
    let build = crate::pipelines::resolve_pipelines(
        new_config,
        registry,
        &health_registry,
        kv_stores,
        inflight_registry,
        &updated_client,
    );
    #[cfg(feature = "_store-backend")]
    let old_pipelines = crate::store_provision::store_listener_names(old_config)
        .into_iter()
        .filter_map(|name| live.get(&name).map(|slot| (name, Arc::downgrade(&slot.load_full()))))
        .collect();

    let mut replacements = Vec::new();
    let mut swapped = Vec::new();
    let mut skipped = Vec::new();
    let plan = build.and_then(|pipelines| {
        check_reload_active(lifecycle.phase())?;
        for listener in &new_config.listeners {
            let name = listener.name.as_str();
            let Some(slot) = live.get(name) else {
                skipped.push(name);
                continue;
            };
            let candidate = pipelines
                .get(name)
                .ok_or("missing candidate listener pipeline")?
                .load_full();
            praxis_protocol::http::validate_managed_websocket_support(name, live.protocol(name), &candidate)?;
            replacements.push((slot, candidate));
            swapped.push(name);
        }
        Ok(())
    });
    if let Err(e) = plan {
        #[cfg(feature = "_store-backend")]
        if let Some(prepared) = prepared_stores
            && let Err(abort_error) = store_reload.abort(prepared)
        {
            error!(error = %abort_error, "failed to release rejected store reload generation");
        }
        error!(error = %e, "config reload failed: pipeline build error");
        return Err(e);
    }

    log_restart_required_changes(old_config, new_config);
    warn_stateful_filter_reset(new_config);

    // Bound sockets keep their startup transport. Only configured membership and
    // the chains of listeners whose pipeline was replaced change on reload.
    let mut meta = (**listener_meta.load()).clone();
    for bound in meta.values_mut() {
        bound.configured_in_current_generation = false;
    }
    for listener in &new_config.listeners {
        if let Some(bound) = meta.get_mut(&listener.name) {
            bound.configured_in_current_generation = true;
            bound.chain_names.clone_from(&listener.filter_chains);
        }
    }

    let mut retired = Vec::with_capacity(replacements.len());
    let publish = || {
        // Store retention may wait for an outstanding batch. Read the serving
        // health verdicts after that wait and immediately before the swap.
        let previous_health = Arc::clone(&health_slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        carry_over_health_state(old_config, new_config, &previous_health, &health_registry);
        let phases = lifecycle.subscribe();
        let phase = phases.borrow();
        check_reload_active(*phase)?;
        retired.extend(replacements.into_iter().map(|(slot, candidate)| slot.swap(candidate)));
        *health_slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::clone(&health_registry);
        listener_meta.store(Arc::new(meta));
        drop(phase);
        Ok::<(), String>(())
    };
    #[cfg(feature = "_store-backend")]
    match prepared_stores {
        Some(prepared) => store_reload.commit(prepared, old_pipelines, publish)?,
        None => publish()?,
    }
    #[cfg(not(feature = "_store-backend"))]
    publish()?;
    respawn_health_checks(new_config, &health_registry, health_shutdown);
    drop(retired);

    info!(
        swapped = ?swapped,
        skipped = ?skipped,
        "config reload complete"
    );

    Ok(())
}

/// Stop work on a candidate when the serving runtime begins to drain.
fn check_reload_active(phase: LifecyclePhase) -> Result<(), &'static str> {
    if matches!(phase, LifecyclePhase::Draining | LifecyclePhase::Stopped) {
        return Err("gateway is shutting down");
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Health Check Lifecycle
// -----------------------------------------------------------------------------

/// Preserve known-down endpoints across a reload with the same probe settings.
/// Mirrors Praxis Core's `carry_over_health_state`, which is private to its server.
fn carry_over_health_state(
    old_config: &Config,
    new_config: &Config,
    old_registry: &HealthRegistry,
    new_registry: &HealthRegistry,
) {
    let old_checks: HashMap<_, _> = old_config
        .clusters
        .iter()
        .filter_map(|cluster| Some((cluster.name.as_ref(), cluster.health_check.as_ref()?)))
        .collect();

    for cluster in &new_config.clusters {
        let name = cluster.name.as_ref();
        let (Some(old_check), Some(new_check), Some(old), Some(new)) = (
            old_checks.get(name),
            &cluster.health_check,
            old_registry.get(name),
            new_registry.get(name),
        ) else {
            continue;
        };
        // Compare serialized configs as Core does, including all probe fields.
        let unchanged = serde_yaml::to_value(old_check)
            .is_ok_and(|previous| serde_yaml::to_value(new_check).is_ok_and(|candidate| previous == candidate));
        if unchanged {
            carry_unhealthy_endpoints(cluster, old, new);
        }
    }
}

/// Match endpoints by address so a reordered list retains the right verdicts.
fn carry_unhealthy_endpoints(cluster: &Cluster, old: &ClusterHealthEntry, new: &ClusterHealthEntry) {
    for endpoint in &cluster.endpoints {
        let address = endpoint.address();
        let old_endpoint = old.endpoint_index(address).and_then(|index| old.endpoints().get(index));
        let new_endpoint = new.endpoint_index(address).and_then(|index| new.endpoints().get(index));
        if let (Some(old_endpoint), Some(new_endpoint)) = (old_endpoint, new_endpoint)
            && !old_endpoint.is_healthy()
        {
            new_endpoint.mark_unhealthy();
        }
    }
}

/// Cancel old health check tasks and spawn new ones from the
/// updated config.
#[expect(clippy::expect_used, reason = "poisoned mutex is unrecoverable")]
fn respawn_health_checks(
    config: &Config,
    health_registry: &HealthRegistry,
    health_shutdown: &Arc<Mutex<CancellationToken>>,
) {
    let old_token = {
        let mut guard = health_shutdown.lock().expect("health shutdown lock poisoned");
        let old = guard.clone();
        *guard = CancellationToken::new();
        old
    };
    old_token.cancel();

    if health_registry.is_empty() {
        return;
    }

    let clusters = config.clusters.clone();
    let registry = Arc::clone(health_registry);
    let new_token = health_shutdown.lock().expect("health shutdown lock poisoned").clone();

    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("health check runtime");
        rt.block_on(async {
            praxis_protocol::http::pingora::health::runner::spawn_health_checks(&clusters, &registry, &new_token);
            new_token.cancelled().await;
        });
    });
}

// -----------------------------------------------------------------------------
// Restart-Required Detection
// -----------------------------------------------------------------------------

/// Compare old and new configs, logging warnings for changes that
/// require a process restart to take effect.
fn log_restart_required_changes(old: &Config, new: &Config) {
    detect_listener_topology_changes(old, new);
    detect_protocol_changes(old, new);
    detect_compression_additions(old, new);
    detect_tls_toggles(old, new);
    detect_listener_setting_changes(old, new);
    detect_subrequest_connector_changes(old, new);
    detect_process_limit_changes(old, new);
    if old.admin.readiness != new.admin.readiness {
        warn!("admin.readiness changed, restart required to apply");
    }
}

/// Detect listener additions, removals, and address rebinds.
#[expect(
    clippy::allow_attributes,
    reason = "the lint only fires with some tracing feature sets"
)]
#[allow(
    clippy::cognitive_complexity,
    reason = "pre-existing complexity above threshold; tracing macro expansion varies with enabled features"
)]
fn detect_listener_topology_changes(old: &Config, new: &Config) {
    let old_names: std::collections::HashSet<&str> = old.listeners.iter().map(|l| l.name.as_str()).collect();
    let new_names: std::collections::HashSet<&str> = new.listeners.iter().map(|l| l.name.as_str()).collect();

    for name in new_names.difference(&old_names) {
        warn!(
            listener = %name,
            "listener added in config; requires restart to bind"
        );
    }
    for name in old_names.difference(&new_names) {
        warn!(
            listener = %name,
            "listener removed in config; requires restart to unbind"
        );
    }

    for new_l in &new.listeners {
        if let Some(old_l) = old.listeners.iter().find(|l| l.name == new_l.name)
            && old_l.address != new_l.address
        {
            warn!(
                listener = %new_l.name,
                old_address = %old_l.address,
                new_address = %new_l.address,
                "listener address changed; requires restart to rebind"
            );
        }
    }
}

/// Detect protocol changes (e.g. HTTP to TCP).
fn detect_protocol_changes(old: &Config, new: &Config) {
    for new_l in &new.listeners {
        if let Some(old_l) = old.listeners.iter().find(|l| l.name == new_l.name)
            && old_l.protocol != new_l.protocol
        {
            warn!(
                listener = %new_l.name,
                old_protocol = ?old_l.protocol,
                new_protocol = ?new_l.protocol,
                "protocol changed; requires restart"
            );
        }
    }
}

/// Detect compression being added to a previously uncompressed listener.
fn detect_compression_additions(old: &Config, new: &Config) {
    let old_chains_with_compression = find_chains_with_compression(old);
    let new_chains_with_compression = find_chains_with_compression(new);

    for new_l in &new.listeners {
        if let Some(old_l) = old.listeners.iter().find(|l| l.name == new_l.name) {
            let old_had_compression = old_l
                .filter_chains
                .iter()
                .any(|c| old_chains_with_compression.contains(c.as_str()));

            let new_has_compression = new_l
                .filter_chains
                .iter()
                .any(|c| new_chains_with_compression.contains(c.as_str()));

            if !old_had_compression && new_has_compression {
                warn!(
                    listener = %new_l.name,
                    "compression added; requires restart (module registration is one-shot)"
                );
            }
        }
    }
}

/// Collect chain names that contain a compression filter.
fn find_chains_with_compression(config: &Config) -> std::collections::HashSet<&str> {
    config
        .filter_chains
        .iter()
        .filter(|c| c.filters.iter().any(|f| f.filter_type == "compression"))
        .map(|c| c.name.as_str())
        .collect()
}

/// Detect TLS enable/disable toggles.
fn detect_tls_toggles(old: &Config, new: &Config) {
    for new_l in &new.listeners {
        if let Some(old_l) = old.listeners.iter().find(|l| l.name == new_l.name) {
            match (&old_l.tls, &new_l.tls) {
                (None, Some(_)) => {
                    warn!(
                        listener = %new_l.name,
                        "TLS enabled; requires restart"
                    );
                },
                (Some(_), None) => {
                    warn!(
                        listener = %new_l.name,
                        "TLS disabled; requires restart"
                    );
                },
                _ => {},
            }
        }
    }
}

/// Detect changes to listener settings the HTTP handler captures once at
/// startup: protocol negotiation, connection limits and downstream timeouts.
fn detect_listener_setting_changes(old: &Config, new: &Config) {
    for new_l in &new.listeners {
        let Some(old_l) = old.listeners.iter().find(|l| l.name == new_l.name) else {
            continue;
        };
        for (field, changed) in [
            ("http1_only", old_l.http1_only != new_l.http1_only),
            ("max_connections", old_l.max_connections != new_l.max_connections),
            (
                "downstream_keepalive_timeout_ms",
                old_l.downstream_keepalive_timeout_ms != new_l.downstream_keepalive_timeout_ms,
            ),
            (
                "downstream_read_timeout_ms",
                old_l.downstream_read_timeout_ms != new_l.downstream_read_timeout_ms,
            ),
        ] {
            if changed {
                warn!(
                    listener = %new_l.name,
                    field,
                    "listener setting changed; requires restart (applied when the listener starts)"
                );
            }
        }
    }
}

/// Detect changes to sub-request connector parameters.
fn detect_subrequest_connector_changes(old: &Config, new: &Config) {
    if old.runtime.subrequest_pool_size != new.runtime.subrequest_pool_size {
        warn!(
            old_pool_size = ?old.runtime.subrequest_pool_size,
            new_pool_size = ?new.runtime.subrequest_pool_size,
            "subrequest pool size changed; requires restart"
        );
    }
    if old.runtime.subrequest_max_connections != new.runtime.subrequest_max_connections {
        warn!(
            old_max = ?old.runtime.subrequest_max_connections,
            new_max = ?new.runtime.subrequest_max_connections,
            "subrequest max connections changed; requires restart"
        );
    }
    detect_subrequest_circuit_breaker_change(old, new);
}

/// Detect changes to process limits applied once at startup.
fn detect_process_limit_changes(old: &Config, new: &Config) {
    if old.runtime.max_open_files != new.runtime.max_open_files {
        warn!(
            old = ?old.runtime.max_open_files,
            new = ?new.runtime.max_open_files,
            "runtime.max_open_files changed; requires restart (the open file limit is set once at startup)"
        );
    }
    if old.runtime.shed_on_fd_pressure != new.runtime.shed_on_fd_pressure {
        warn!(
            old = old.runtime.shed_on_fd_pressure,
            new = new.runtime.shed_on_fd_pressure,
            "runtime.shed_on_fd_pressure changed; requires restart (the descriptor monitor starts once)"
        );
    }
}

/// Detect `runtime.subrequest_circuit_breaker` changes that require a restart.
fn detect_subrequest_circuit_breaker_change(old: &Config, new: &Config) {
    let old_cb = &old.runtime.subrequest_circuit_breaker;
    let new_cb = &new.runtime.subrequest_circuit_breaker;
    let changed = match (old_cb, new_cb) {
        (None, None) => false,
        (None, Some(_)) | (Some(_), None) => true,
        (Some(a), Some(b)) => {
            a.consecutive_failures != b.consecutive_failures
                || a.recovery_window_secs != b.recovery_window_secs
                || a.half_open_timeout_secs != b.half_open_timeout_secs
        },
    };
    if changed {
        warn!(
            old = ?old_cb.as_ref().map(|c| format!(
                "failures={}, recovery={}s, half_open={}s",
                c.consecutive_failures, c.recovery_window_secs, c.half_open_timeout_secs
            )),
            new = ?new_cb.as_ref().map(|c| format!(
                "failures={}, recovery={}s, half_open={}s",
                c.consecutive_failures, c.recovery_window_secs, c.half_open_timeout_secs
            )),
            "runtime.subrequest_circuit_breaker changed; requires restart \
             (circuit breaker registry is bound to the connector)"
        );
    }
}

// -----------------------------------------------------------------------------
// Stateful Filter Warnings
// -----------------------------------------------------------------------------

/// Log a warning when the new config contains stateful filters
/// whose state will reset on reload (e.g. rate limiters).
fn warn_stateful_filter_reset(config: &Config) {
    let has_rate_limiter = config.filter_chains.iter().any(|c| {
        c.filters
            .iter()
            .any(|f| f.filter_type == "rate_limit" || f.filter_type == "circuit_breaker")
    });

    if has_rate_limiter {
        warn!(
            "stateful filters (rate_limit, circuit_breaker) have been \
             reset; in-flight requests retain old state via Arc guard"
        );
    }
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests {
    use std::{
        collections::HashMap,
        sync::{Arc, Mutex},
    };

    use praxis_core::{config::Config, health::HealthRegistry};
    use praxis_filter::FilterRegistry;
    use tokio_util::sync::CancellationToken;
    use tracing_subscriber::layer::SubscriberExt as _;

    use super::*;
    use crate::pipelines::resolve_pipelines;

    #[test]
    fn valid_reload_swaps_pipeline() {
        let (live, old_config, registry, shutdown) = setup_live_pipelines();
        let old_ptr = Arc::as_ptr(&live.get("web").unwrap().load());

        let new_config = valid_config();
        let result = reload_pipelines(
            &new_config,
            &old_config,
            &registry,
            &live,
            &shutdown,
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
            &crate::StoreReloadHandle::default(),
            &crate::SharedHealthRegistry::default(),
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        );

        assert!(result.is_ok(), "valid reload should succeed");
        let new_ptr = Arc::as_ptr(&live.get("web").unwrap().load());
        assert_ne!(old_ptr, new_ptr, "pipeline pointer should change after reload");
    }

    #[test]
    fn changing_bound_http1_only_rejects_the_candidate() {
        let (live, old_config, registry, shutdown) = setup_live_pipelines();
        let slot = live.get("web").unwrap();
        let installed = slot.load_full();
        let mut candidate = old_config.clone();
        candidate.listeners[0].http1_only = true;

        let error = reload_pipelines(
            &candidate,
            &old_config,
            &registry,
            &live,
            &shutdown,
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
            &crate::StoreReloadHandle::default(),
            &crate::SharedHealthRegistry::default(),
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect_err("a bound listener cannot change its HTTP protocol support");
        assert!(error.to_string().contains("http1_only changed"));
        assert!(Arc::ptr_eq(&slot.load_full(), &installed));
        assert!(!shutdown.lock().unwrap().is_cancelled());
    }

    #[test]
    fn cancelled_reload_keeps_the_old_pipeline() {
        let (live, old_config, registry, health_shutdown) = setup_live_pipelines();
        let slot = live.get("web").unwrap();
        let installed = slot.load_full();
        let lifecycle = LifecycleHandle::new();
        lifecycle.begin_drain();

        let result = reload_pipelines(
            &valid_config(),
            &old_config,
            &registry,
            &live,
            &health_shutdown,
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
            &crate::StoreReloadHandle::default(),
            &crate::SharedHealthRegistry::default(),
            &lifecycle,
            &ListenerMetaStore::default(),
        );

        assert!(result.is_err(), "draining must reject a new generation");
        assert!(
            Arc::ptr_eq(&slot.load_full(), &installed),
            "draining must retain the serving pipeline"
        );
        assert!(
            !health_shutdown.lock().unwrap().is_cancelled(),
            "a rejected candidate must preserve health probes"
        );
    }

    #[test]
    fn drain_after_candidate_build_keeps_the_old_pipeline() {
        struct DrainOnWarning(LifecycleHandle);

        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for DrainOnWarning {
            fn on_event(&self, event: &tracing::Event<'_>, _ctx: tracing_subscriber::layer::Context<'_, S>) {
                let mut message = MessageVisitor(String::new());
                event.record(&mut message);
                if message.0 == "admin.readiness changed, restart required to apply" {
                    self.0.begin_drain();
                }
            }
        }

        let (live, old_config, registry, health_shutdown) = setup_live_pipelines();
        let mut candidate = valid_config();
        candidate.admin.readiness = praxis_core::config::ReadinessMode::Upstreams;
        let slot = live.get("web").unwrap();
        let installed = slot.load_full();
        let lifecycle = LifecycleHandle::new();
        let active_probes = health_shutdown.lock().unwrap().clone();
        let health_slot = crate::SharedHealthRegistry::default();
        let installed_health = Arc::clone(&health_slot.lock().unwrap());
        let subscriber = tracing_subscriber::registry().with(DrainOnWarning(lifecycle.clone()));
        let result = tracing::subscriber::with_default(subscriber, || {
            reload_pipelines(
                &candidate,
                &old_config,
                &registry,
                &live,
                &health_shutdown,
                &empty_kv_stores(),
                &empty_inflight_registry(),
                &test_client(),
                &crate::StoreReloadHandle::default(),
                &health_slot,
                &lifecycle,
                &ListenerMetaStore::default(),
            )
        });

        assert_eq!(lifecycle.phase(), LifecyclePhase::Draining);
        assert!(Arc::ptr_eq(&slot.load_full(), &installed), "published while draining");
        assert_eq!(result.unwrap_err().to_string(), "gateway is shutting down");
        assert!(Arc::ptr_eq(&health_slot.lock().unwrap(), &installed_health));
        assert!(!active_probes.is_cancelled());
    }

    #[test]
    fn reload_updates_buffer_bounds_without_changing_inflight_pipeline() {
        let (live, mut old_config, mut registry, shutdown) = setup_live_pipelines();
        let client = test_client();
        praxis_ai_filters::register_ai_filters(&mut registry, Some(&client));
        let original = live.get("web").unwrap().load_full();
        for (request_cap, cap) in [(2048, 1024), (1024, 1024), (2048, 4096)] {
            let mut config = old_config.clone();
            config.body_limits.max_buffer_bytes = cap.try_into().unwrap();
            config.body_limits.max_request_bytes = Some(request_cap);
            config.body_limits.max_response_bytes = None;
            config.insecure_options.allow_unbounded_body = true;
            config.filter_chains[0].filters =
                serde_yaml::from_str("- filter: model_to_header\n- filter: static_response\n  status: 200").unwrap();
            let result = reload_pipelines(
                &config,
                &old_config,
                &registry,
                &live,
                &shutdown,
                &empty_kv_stores(),
                &empty_inflight_registry(),
                &client,
                &crate::StoreReloadHandle::default(),
                &crate::SharedHealthRegistry::default(),
                &LifecycleHandle::new(),
                &ListenerMetaStore::default(),
            );
            if request_cap > cap {
                let error = result.expect_err("reload must reject incompatible buffered limits");
                assert!(
                    error.to_string().contains("exceeds body_limits.max_buffer_bytes"),
                    "{error}"
                );
                assert!(Arc::ptr_eq(&live.get("web").unwrap().load_full(), &original));
                continue;
            }
            result.unwrap();
            let current = live.get("web").unwrap().load();
            assert_eq!(current.buffer_cap(), cap, "reload must apply the new buffer cap");
            assert_eq!(
                current.body_capabilities().request_body_mode,
                praxis_filter::BodyMode::StreamBuffer {
                    max_bytes: Some(request_cap)
                },
                "reload must retain the independent request limit"
            );
            assert_eq!(current.subrequest_client().unwrap().max_response_bytes(), cap);
            assert_eq!(
                original.buffer_cap(),
                67_108_864,
                "inflight snapshot must retain its cap"
            );
            assert_eq!(original.subrequest_client().unwrap().max_response_bytes(), 67_108_864);
            old_config = config;
        }
    }

    #[test]
    fn reload_updates_max_buffer_bytes_and_subrequest_ceiling() {
        let (live, mut old_config, registry, shutdown) = setup_live_pipelines();
        for (buffer_cap, response_cap, expected) in [
            (4096, Some(8192), 4096),
            (134_217_728, None, 134_217_728),
            (8192, Some(4096), 4096),
        ] {
            let mut new_config = valid_config();
            new_config.body_limits.max_buffer_bytes = buffer_cap.try_into().unwrap();
            new_config.body_limits.max_response_bytes = response_cap;
            new_config.insecure_options.allow_unbounded_body = response_cap.is_none();
            reload_pipelines(
                &new_config,
                &old_config,
                &registry,
                &live,
                &shutdown,
                &empty_kv_stores(),
                &empty_inflight_registry(),
                &test_client(),
                &crate::StoreReloadHandle::default(),
                &crate::SharedHealthRegistry::default(),
                &LifecycleHandle::new(),
                &ListenerMetaStore::default(),
            )
            .unwrap();
            let pipeline = live.get("web").unwrap().load();
            assert_eq!(
                pipeline.buffer_cap(),
                buffer_cap,
                "reload must update the buffering cap"
            );
            assert_eq!(
                pipeline.subrequest_client().unwrap().max_response_bytes(),
                expected,
                "reloaded callouts must respect both response and buffering caps"
            );
            old_config = new_config;
        }
    }

    #[test]
    fn invalid_filter_returns_err_old_pipeline_untouched() {
        let (live, old_config, registry, shutdown) = setup_live_pipelines();
        let old_ptr = Arc::as_ptr(&live.get("web").unwrap().load());

        let bad_config = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: nonexistent_filter_xyz
"#,
        )
        .unwrap();

        let result = reload_pipelines(
            &bad_config,
            &old_config,
            &registry,
            &live,
            &shutdown,
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
            &crate::StoreReloadHandle::default(),
            &crate::SharedHealthRegistry::default(),
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        );
        assert!(result.is_err(), "invalid filter should return Err");

        let current_ptr = Arc::as_ptr(&live.get("web").unwrap().load());
        assert_eq!(old_ptr, current_ptr, "pipeline should be untouched after failure");
    }

    #[cfg(all(feature = "store-sqlite", feature = "openai-conversations"))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn omit_listener_then_restore_combined_requires_restart() {
        use pingora_core::services::background::BackgroundService as _;
        use tokio::sync::watch;

        use crate::store_provision::StoreReadiness;

        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let health_registry: HealthRegistry = Arc::new(HashMap::new());
        let kv_stores = empty_kv_stores();
        let inflight_registry = empty_inflight_registry();
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let health_slot = crate::SharedHealthRegistry::default();

        let initial = Config::from_yaml(
            r#"
listeners:
  - name: left
    address: "127.0.0.1:18081"
    filter_chains: [responses]
filter_chains:
  - name: responses
    filters:
      - filter: openai_responses_store
        backend: sqlite
        database_url: "sqlite::memory:"
        responses_table: responses
        conversations_table: conversations
"#,
        )
        .expect("initial responses-only config");
        let (store_registries, provisioner, store_reload, mut readiness) =
            crate::store_provision::build_store_wiring(&initial).expect("store wiring");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn(async move { provisioner.start(shutdown_rx).await });
        readiness.wait_ready().await;
        assert_eq!(
            readiness.current(),
            StoreReadiness::Ready,
            "initial store generation should become ready"
        );

        let live = resolve_pipelines_with_stores(
            &initial,
            &registry,
            &health_registry,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_registries,
        )
        .expect("initial live pipelines");
        let left_before = live.get("left").expect("left listener").load_full();

        let omitted = Config::from_yaml(
            r#"
listeners:
  - name: other
    address: "127.0.0.1:18082"
    filter_chains: [passthrough]
filter_chains:
  - name: passthrough
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .expect("omit config");
        reload_pipelines(
            &omitted,
            &initial,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("omitting the store listener should reload");
        assert!(
            Arc::ptr_eq(&live.get("left").expect("left stays bound").load_full(), &left_before),
            "omitted listener must keep its live pipeline slot"
        );

        let restored = Config::from_yaml(
            r#"
listeners:
  - name: left
    address: "127.0.0.1:18081"
    filter_chains: [responses, conversations]
filter_chains:
  - name: responses
    filters:
      - filter: openai_responses_store
        backend: sqlite
        database_url: "sqlite::memory:"
        responses_table: responses
        conversations_table: conversations
  - name: conversations
    filters:
      - filter: openai_conversations
        backend: sqlite
        database_url: "sqlite::memory:"
        conversations_table: conversations
        items_table: items
"#,
        )
        .expect("restore combined config");
        for _ in 0..2 {
            let error = reload_pipelines(
                &restored,
                &omitted,
                &registry,
                &live,
                &health_shutdown,
                &kv_stores,
                &inflight_registry,
                &client,
                &store_reload,
                &health_slot,
                &LifecycleHandle::new(),
                &ListenerMetaStore::default(),
            )
            .expect_err("restore with Conversations must require a restart")
            .to_string();
            assert!(error.contains("requires a restart"), "{error}");
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }

        shutdown_tx.send(true).expect("provisioner should receive shutdown");
        running.await.expect("provisioner task should stop");
    }

    /// Omit Conversations-only, then restore with both. Without an omit-scoped
    /// lease record this opens a new empty private DB.
    #[cfg(all(feature = "store-sqlite", feature = "openai-conversations"))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn omit_conversations_only_then_restore_combined_requires_restart() {
        use pingora_core::services::background::BackgroundService as _;
        use tokio::sync::watch;

        use crate::store_provision::StoreReadiness;

        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let health_registry: HealthRegistry = Arc::new(HashMap::new());
        let kv_stores = empty_kv_stores();
        let inflight_registry = empty_inflight_registry();
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let health_slot = crate::SharedHealthRegistry::default();

        let initial = Config::from_yaml(
            r#"
listeners:
  - name: left
    address: "127.0.0.1:18085"
    filter_chains: [conversations]
filter_chains:
  - name: conversations
    filters:
      - filter: openai_conversations
        backend: sqlite
        database_url: "sqlite::memory:"
        conversations_table: conversations
        items_table: items
"#,
        )
        .expect("initial Conversations-only config");
        let (store_registries, provisioner, store_reload, mut readiness) =
            crate::store_provision::build_store_wiring(&initial).expect("store wiring");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn(async move { provisioner.start(shutdown_rx).await });
        readiness.wait_ready().await;
        assert_eq!(readiness.current(), StoreReadiness::Ready);

        let live = resolve_pipelines_with_stores(
            &initial,
            &registry,
            &health_registry,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_registries,
        )
        .expect("initial live pipelines");

        let omitted = Config::from_yaml(
            r#"
listeners:
  - name: other
    address: "127.0.0.1:18086"
    filter_chains: [passthrough]
filter_chains:
  - name: passthrough
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .expect("omit config");
        reload_pipelines(
            &omitted,
            &initial,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("omitting the Conversations listener should reload");

        let restored = Config::from_yaml(
            r#"
listeners:
  - name: left
    address: "127.0.0.1:18085"
    filter_chains: [responses, conversations]
filter_chains:
  - name: responses
    filters:
      - filter: openai_responses_store
        backend: sqlite
        database_url: "sqlite::memory:"
        responses_table: responses
        conversations_table: conversations
  - name: conversations
    filters:
      - filter: openai_conversations
        backend: sqlite
        database_url: "sqlite::memory:"
        conversations_table: conversations
        items_table: items
"#,
        )
        .expect("restore combined config");
        let error = reload_pipelines(
            &restored,
            &omitted,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect_err("Conversations-only omit then combined restore must require a restart")
        .to_string();
        assert!(error.contains("requires a restart"), "{error}");

        shutdown_tx.send(true).expect("provisioner should receive shutdown");
        running.await.expect("provisioner task should stop");
    }

    /// Omit a combined listener, then restore Responses-only. The omitted
    /// lease keeps the private pool, so restore reuses it instead of opening
    /// an empty database.
    #[cfg(all(feature = "store-sqlite", feature = "openai-conversations"))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn omit_combined_then_restore_responses_only_reuses_pool() {
        use pingora_core::services::background::BackgroundService as _;
        use praxis_ai_store::{ConversationRecord, StateOwner};
        use serde_json::json;
        use tokio::sync::watch;

        use crate::store_provision::StoreReadiness;

        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let health_registry: HealthRegistry = Arc::new(HashMap::new());
        let kv_stores = empty_kv_stores();
        let inflight_registry = empty_inflight_registry();
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let health_slot = crate::SharedHealthRegistry::default();

        let initial = Config::from_yaml(
            r#"
listeners:
  - name: left
    address: "127.0.0.1:18087"
    filter_chains: [responses, conversations]
filter_chains:
  - name: responses
    filters:
      - filter: openai_responses_store
        backend: sqlite
        database_url: "sqlite::memory:"
        responses_table: responses
        conversations_table: conversations
  - name: conversations
    filters:
      - filter: openai_conversations
        backend: sqlite
        database_url: "sqlite::memory:"
        conversations_table: conversations
        items_table: items
"#,
        )
        .expect("initial combined config");
        let (store_registries, provisioner, store_reload, mut readiness) =
            crate::store_provision::build_store_wiring(&initial).expect("store wiring");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn(async move { provisioner.start(shutdown_rx).await });
        readiness.wait_ready().await;
        assert_eq!(readiness.current(), StoreReadiness::Ready);

        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").expect("owner");
        store_registries
            .get("left")
            .expect("left registry")
            .get_scoped(praxis_ai_apis::store::CONVERSATIONS_STORE_NAME, &owner)
            .expect("Conversations store")
            .upsert_conversation(&ConversationRecord {
                conversation_id: "conv_omit_restore".to_owned(),
                owner: owner.clone(),
                created_at: 1,
                metadata: json!({}),
                messages: json!([{"role": "user", "content": "keep me"}]),
            })
            .await
            .expect("seed conversation before omit");

        let live = resolve_pipelines_with_stores(
            &initial,
            &registry,
            &health_registry,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_registries,
        )
        .expect("initial live pipelines");

        let omitted = Config::from_yaml(
            r#"
listeners:
  - name: other
    address: "127.0.0.1:18088"
    filter_chains: [passthrough]
filter_chains:
  - name: passthrough
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .expect("omit config");
        reload_pipelines(
            &omitted,
            &initial,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("omitting the combined listener should reload");

        let restored = Config::from_yaml(
            r#"
listeners:
  - name: left
    address: "127.0.0.1:18087"
    filter_chains: [responses]
filter_chains:
  - name: responses
    filters:
      - filter: openai_responses_store
        backend: sqlite
        database_url: "sqlite::memory:"
        responses_table: responses
        conversations_table: conversations
"#,
        )
        .expect("restore Responses-only config");
        reload_pipelines(
            &restored,
            &omitted,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("combined omit then Responses-only restore must reuse the leased pool");

        let prepared = store_reload
            .prepare(&restored)
            .expect("unchanged restore generation should prepare");
        let conversation = prepared
            .registries
            .get("left")
            .expect("restored left registry")
            .get_scoped(praxis_ai_apis::store::DEFAULT_STORE_NAME, &owner)
            .expect("Responses store")
            .get_conversation("conv_omit_restore")
            .await
            .expect("read conversation through restored Responses")
            .expect("restored Responses must see the pre-omit conversation");
        assert_eq!(conversation.messages, json!([{"role": "user", "content": "keep me"}]));
        store_reload.abort(prepared).expect("release probe generation");

        shutdown_tx.send(true).expect("provisioner should receive shutdown");
        running.await.expect("provisioner task should stop");
    }

    /// Omit a combined listener, then restore Conversations-only. Same
    /// orphaned-lease reuse as Responses-only.
    #[cfg(all(feature = "store-sqlite", feature = "openai-conversations"))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn omit_combined_then_restore_conversations_only_reuses_pool() {
        use pingora_core::services::background::BackgroundService as _;
        use praxis_ai_store::{ConversationRecord, StateOwner};
        use serde_json::json;
        use tokio::sync::watch;

        use crate::store_provision::StoreReadiness;

        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let health_registry: HealthRegistry = Arc::new(HashMap::new());
        let kv_stores = empty_kv_stores();
        let inflight_registry = empty_inflight_registry();
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let health_slot = crate::SharedHealthRegistry::default();

        let initial = Config::from_yaml(
            r#"
listeners:
  - name: left
    address: "127.0.0.1:18089"
    filter_chains: [responses, conversations]
filter_chains:
  - name: responses
    filters:
      - filter: openai_responses_store
        backend: sqlite
        database_url: "sqlite::memory:"
        responses_table: responses
        conversations_table: conversations
  - name: conversations
    filters:
      - filter: openai_conversations
        backend: sqlite
        database_url: "sqlite::memory:"
        conversations_table: conversations
        items_table: items
"#,
        )
        .expect("initial combined config");
        let (store_registries, provisioner, store_reload, mut readiness) =
            crate::store_provision::build_store_wiring(&initial).expect("store wiring");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn(async move { provisioner.start(shutdown_rx).await });
        readiness.wait_ready().await;
        assert_eq!(readiness.current(), StoreReadiness::Ready);

        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").expect("owner");
        store_registries
            .get("left")
            .expect("left registry")
            .get_scoped(praxis_ai_apis::store::CONVERSATIONS_STORE_NAME, &owner)
            .expect("Conversations store")
            .upsert_conversation(&ConversationRecord {
                conversation_id: "conv_omit_conv_only".to_owned(),
                owner: owner.clone(),
                created_at: 1,
                metadata: json!({}),
                messages: json!([{"role": "user", "content": "keep me too"}]),
            })
            .await
            .expect("seed conversation before omit");

        let live = resolve_pipelines_with_stores(
            &initial,
            &registry,
            &health_registry,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_registries,
        )
        .expect("initial live pipelines");

        let omitted = Config::from_yaml(
            r#"
listeners:
  - name: other
    address: "127.0.0.1:18090"
    filter_chains: [passthrough]
filter_chains:
  - name: passthrough
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .expect("omit config");
        reload_pipelines(
            &omitted,
            &initial,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("omitting the combined listener should reload");

        let restored = Config::from_yaml(
            r#"
listeners:
  - name: left
    address: "127.0.0.1:18089"
    filter_chains: [conversations]
filter_chains:
  - name: conversations
    filters:
      - filter: openai_conversations
        backend: sqlite
        database_url: "sqlite::memory:"
        conversations_table: conversations
        items_table: items
"#,
        )
        .expect("restore Conversations-only config");
        reload_pipelines(
            &restored,
            &omitted,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("combined omit then Conversations-only restore must reuse the leased pool");

        let prepared = store_reload
            .prepare(&restored)
            .expect("unchanged restore generation should prepare");
        let conversation = prepared
            .registries
            .get("left")
            .expect("restored left registry")
            .get_scoped(praxis_ai_apis::store::CONVERSATIONS_STORE_NAME, &owner)
            .expect("Conversations store")
            .get_conversation("conv_omit_conv_only")
            .await
            .expect("read conversation through restored Conversations")
            .expect("restored Conversations must see the pre-omit conversation");
        assert_eq!(
            conversation.messages,
            json!([{"role": "user", "content": "keep me too"}])
        );
        store_reload.abort(prepared).expect("release probe generation");

        shutdown_tx.send(true).expect("provisioner should receive shutdown");
        running.await.expect("provisioner task should stop");
    }

    /// Listener stays configured while its store is removed, then a combined
    /// store is restored while an in-flight Arc still holds the old pipeline.
    #[cfg(all(feature = "store-sqlite", feature = "openai-conversations"))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn remove_store_then_restore_combined_succeeds_while_draining() {
        use pingora_core::services::background::BackgroundService as _;
        use tokio::sync::watch;

        use crate::store_provision::StoreReadiness;

        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let health_registry: HealthRegistry = Arc::new(HashMap::new());
        let kv_stores = empty_kv_stores();
        let inflight_registry = empty_inflight_registry();
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let health_slot = crate::SharedHealthRegistry::default();

        let initial = Config::from_yaml(
            r#"
listeners:
  - name: left
    address: "127.0.0.1:18083"
    filter_chains: [responses]
filter_chains:
  - name: responses
    filters:
      - filter: openai_responses_store
        backend: sqlite
        database_url: "sqlite::memory:"
        responses_table: responses
        conversations_table: conversations
"#,
        )
        .expect("initial responses-only config");
        let (store_registries, provisioner, store_reload, mut readiness) =
            crate::store_provision::build_store_wiring(&initial).expect("store wiring");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn(async move { provisioner.start(shutdown_rx).await });
        readiness.wait_ready().await;
        assert_eq!(
            readiness.current(),
            StoreReadiness::Ready,
            "initial store generation should become ready"
        );

        let live = resolve_pipelines_with_stores(
            &initial,
            &registry,
            &health_registry,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_registries,
        )
        .expect("initial live pipelines");
        // Hold the pre-storeless pipeline across both reloads so restore is
        // proven while the old generation is still draining.
        let inflight = live.get("left").expect("left listener").load_full();

        let storeless = Config::from_yaml(
            r#"
listeners:
  - name: left
    address: "127.0.0.1:18083"
    filter_chains: [passthrough]
filter_chains:
  - name: passthrough
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .expect("storeless config");
        reload_pipelines(
            &storeless,
            &initial,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("removing store filters should reload");

        let restored = Config::from_yaml(
            r#"
listeners:
  - name: left
    address: "127.0.0.1:18083"
    filter_chains: [responses, conversations]
filter_chains:
  - name: responses
    filters:
      - filter: openai_responses_store
        backend: sqlite
        database_url: "sqlite::memory:"
        responses_table: responses
        conversations_table: conversations
  - name: conversations
    filters:
      - filter: openai_conversations
        backend: sqlite
        database_url: "sqlite::memory:"
        conversations_table: conversations
        items_table: items
"#,
        )
        .expect("restore combined config");
        // Listener stayed configured: omit-scoped orphans do not apply, so a
        // combined restore must succeed even while `inflight` keeps the old
        // pipeline alive.
        reload_pipelines(
            &restored,
            &storeless,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("combined restore while the removed-store pipeline drains should succeed");

        drop(inflight);
        shutdown_tx.send(true).expect("provisioner should receive shutdown");
        running.await.expect("provisioner task should stop");
    }

    /// Build a two-listener or single-listener SQLite response-store config for
    /// omitted-listener reaper tests.
    #[cfg(feature = "store-sqlite")]
    fn shared_reaper_test_config(
        database_url: &str,
        left_store: Option<(&str, Option<&str>)>,
        right_store: (&str, Option<&str>),
        left_passthrough: bool,
    ) -> Config {
        let retention = |ttl: Option<&str>| {
            ttl.map_or_else(String::new, |ttl| {
                format!("\n        ttl: {ttl}\n        sweep_interval: 50ms")
            })
        };
        let left_listener = if left_passthrough {
            "  - name: left\n    address: \"127.0.0.1:18091\"\n    filter_chains: [passthrough]\n"
        } else if left_store.is_some() {
            "  - name: left\n    address: \"127.0.0.1:18091\"\n    filter_chains: [left-store]\n"
        } else {
            ""
        };
        let left_chain = left_store.map_or_else(String::new, |(table, ttl)| {
            let left_retention = retention(ttl);
            format!(
                "  - name: left-store\n    filters:\n      - filter: openai_responses_store\n        backend: sqlite\n        database_url: \"{database_url}\"\n        responses_table: {table}\n        conversations_table: conversations{left_retention}\n"
            )
        });
        let (right_responses_table, right_ttl) = right_store;
        let right_retention = retention(right_ttl);
        Config::from_yaml(&format!(
            "listeners:\n{left_listener}  - name: right\n    address: \"127.0.0.1:18092\"\n    filter_chains: [right-store]\nfilter_chains:\n{left_chain}  - name: right-store\n    filters:\n      - filter: openai_responses_store\n        backend: sqlite\n        database_url: \"{database_url}\"\n        responses_table: {right_responses_table}\n        conversations_table: conversations{right_retention}\n  - name: passthrough\n    filters:\n      - filter: static_response\n        status: 200\n"
        ))
        .expect("reaper omit test config")
    }

    /// Omitting one listener while enabling `ttl` on a peer sharing the same
    /// SQLite store (in-memory or file-backed) must reject the reload so the
    /// reaper cannot delete rows still served by the omitted live listener.
    #[cfg(feature = "store-sqlite")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn omit_listener_blocks_reaper_ttl_on_shared_sqlite_store() {
        use pingora_core::services::background::BackgroundService as _;
        use praxis_ai_store::{ConversationRecord, StateOwner};
        use serde_json::json;
        use tokio::sync::watch;

        use crate::store_provision::StoreReadiness;

        let dir = tempfile::tempdir().expect("tempdir");
        let shared_file_url = format!("sqlite://{}?mode=rwc", dir.path().join("shared.db").display());
        let overlap_file_url = format!("sqlite://{}?mode=rwc", dir.path().join("overlap.db").display());
        let cases = [
            ("in-memory", "sqlite::memory:", "responses", "responses", "in-memory"),
            (
                "file-backed",
                shared_file_url.as_str(),
                "responses",
                "responses",
                "responses",
            ),
            (
                "file-backed-shared-table",
                overlap_file_url.as_str(),
                "responses_a",
                "responses_b",
                "conversations",
            ),
        ];

        for (label, database_url, left_table, right_table, expected_target) in cases {
            let client = test_client();
            let registry = crate::build_full_registry(&client);
            let health_registry: HealthRegistry = HashMap::new().into();
            let kv_stores = empty_kv_stores();
            let inflight_registry = empty_inflight_registry();
            let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
            let health_slot = crate::SharedHealthRegistry::default();

            let initial = shared_reaper_test_config(database_url, Some((left_table, None)), (left_table, None), false);
            let (store_registries, provisioner, store_reload, mut readiness) =
                crate::store_provision::build_store_wiring(&initial).expect("store wiring");
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let running = tokio::spawn(async move { provisioner.start(shutdown_rx).await });
            readiness.wait_ready().await;
            assert_eq!(readiness.current(), StoreReadiness::Ready, "{label}: initial ready");

            let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").expect("owner");
            let left_store = store_registries
                .get("left")
                .expect("left registry")
                .get_scoped(praxis_ai_apis::store::DEFAULT_STORE_NAME, &owner)
                .expect("left store");
            left_store
                .upsert_conversation(&ConversationRecord {
                    conversation_id: format!("conv_{label}"),
                    owner: owner.clone(),
                    created_at: 1,
                    metadata: json!({}),
                    messages: json!([{"role": "user", "content": "keep me"}]),
                })
                .await
                .expect("seed old conversation");

            let live = resolve_pipelines_with_stores(
                &initial,
                &registry,
                &health_registry,
                &kv_stores,
                &inflight_registry,
                &client,
                &store_registries,
            )
            .expect("initial live pipelines");

            let omit_and_enable_ttl = shared_reaper_test_config(database_url, None, (right_table, Some("1s")), false);
            let error = reload_pipelines(
                &omit_and_enable_ttl,
                &initial,
                &registry,
                &live,
                &health_shutdown,
                &kv_stores,
                &inflight_registry,
                &client,
                &store_reload,
                &health_slot,
                &LifecycleHandle::new(),
                &ListenerMetaStore::default(),
            )
            .expect_err("omitting left while enabling ttl on shared store must reject")
            .to_string();
            assert!(
                error.contains("must retain its rows") && error.contains(expected_target),
                "{label}: unexpected error: {error}"
            );

            tokio::time::sleep(std::time::Duration::from_millis(120)).await;
            assert!(
                left_store
                    .get_conversation(&format!("conv_{label}"))
                    .await
                    .expect("read seeded conversation")
                    .is_some(),
                "{label}: omitted listener's row must survive rejected reload"
            );

            shutdown_tx.send(true).expect("provisioner should receive shutdown");
            running.await.expect("provisioner task should stop");
        }
    }

    /// A listener omitted in an earlier reload stays live in `orphaned_live_refs`
    /// and must still block a later reload from enabling `ttl` on the shared store,
    /// until the listener is configured again (including as a storeless chain).
    #[cfg(feature = "store-sqlite")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn omit_listener_across_reloads_still_blocks_later_reaper_ttl() {
        use pingora_core::services::background::BackgroundService as _;
        use tokio::sync::watch;

        use crate::store_provision::StoreReadiness;

        let dir = tempfile::tempdir().expect("tempdir");
        let database_url = format!("sqlite://{}?mode=rwc", dir.path().join("two_step.db").display());
        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let health_registry: HealthRegistry = HashMap::new().into();
        let kv_stores = empty_kv_stores();
        let inflight_registry = empty_inflight_registry();
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let health_slot = crate::SharedHealthRegistry::default();

        let initial = shared_reaper_test_config(&database_url, Some(("responses", None)), ("responses", None), false);
        let (store_registries, provisioner, store_reload, mut readiness) =
            crate::store_provision::build_store_wiring(&initial).expect("store wiring");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn(async move { provisioner.start(shutdown_rx).await });
        readiness.wait_ready().await;
        assert_eq!(readiness.current(), StoreReadiness::Ready, "initial ready");

        let live = resolve_pipelines_with_stores(
            &initial,
            &registry,
            &health_registry,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_registries,
        )
        .expect("initial live pipelines");

        // Reload 1: omit `left` without changing retention on `right`.
        let omitted = shared_reaper_test_config(&database_url, None, ("responses", None), false);
        reload_pipelines(
            &omitted,
            &initial,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("omitting left with matching no-ttl policy should succeed");

        // Reload 2: `left` is still omitted; enabling `ttl` on `right` must reject.
        let later_ttl = shared_reaper_test_config(&database_url, None, ("responses", Some("1s")), false);
        let error = reload_pipelines(
            &later_ttl,
            &omitted,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect_err("previously omitted live listener must still block enabling ttl")
        .to_string();
        assert!(
            error.contains("must retain its rows"),
            "unexpected error for previously omitted listener: {error}"
        );

        // Reload 3: configuring `left` as storeless swaps its pipeline, so `right` can enable `ttl`.
        let left_storeless = shared_reaper_test_config(&database_url, None, ("responses", Some("1s")), true);
        reload_pipelines(
            &left_storeless,
            &omitted,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("replacing left with a storeless chain should allow enabling ttl on right");

        shutdown_tx.send(true).expect("provisioner should receive shutdown");
        running.await.expect("provisioner task should stop");
    }

    /// Omitting a TTL-enabled listener rejects conflicting or unset `ttl` on a
    /// shared store while allowing a matching `ttl` or a storeless replacement.
    #[cfg(feature = "store-sqlite")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn omit_ttl_listener_rejects_mismatch_and_allows_matching_policy() {
        use pingora_core::services::background::BackgroundService as _;
        use tokio::sync::watch;

        use crate::store_provision::StoreReadiness;

        let dir = tempfile::tempdir().expect("tempdir");
        let database_url = format!("sqlite://{}?mode=rwc", dir.path().join("mismatch.db").display());
        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let health_registry: HealthRegistry = HashMap::new().into();
        let kv_stores = empty_kv_stores();
        let inflight_registry = empty_inflight_registry();
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let health_slot = crate::SharedHealthRegistry::default();

        let initial = shared_reaper_test_config(
            &database_url,
            Some(("responses", Some("2h"))),
            ("responses", Some("2h")),
            false,
        );
        let (store_registries, provisioner, store_reload, mut readiness) =
            crate::store_provision::build_store_wiring(&initial).expect("store wiring");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn(async move { provisioner.start(shutdown_rx).await });
        readiness.wait_ready().await;
        assert_eq!(readiness.current(), StoreReadiness::Ready, "initial ready");

        let live = resolve_pipelines_with_stores(
            &initial,
            &registry,
            &health_registry,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_registries,
        )
        .expect("initial live pipelines");

        let shorter_ttl = shared_reaper_test_config(&database_url, None, ("responses", Some("1h")), false);
        let mismatch_err = reload_pipelines(
            &shorter_ttl,
            &initial,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect_err("omitting 2h listener while changing peer to 1h must reject")
        .to_string();
        assert!(
            mismatch_err.contains("conflicting reaper policies"),
            "unexpected mismatch error: {mismatch_err}"
        );

        let unset_ttl = shared_reaper_test_config(&database_url, None, ("responses", None), false);
        let unset_err = reload_pipelines(
            &unset_ttl,
            &initial,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect_err("omitting 2h listener while clearing peer ttl must reject")
        .to_string();
        assert!(
            unset_err.contains("must retain its rows"),
            "unexpected unset error: {unset_err}"
        );

        let matching_ttl = shared_reaper_test_config(&database_url, None, ("responses", Some("2h")), false);
        reload_pipelines(
            &matching_ttl,
            &initial,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("omitting 2h listener while keeping matching 2h ttl should succeed");

        shutdown_tx.send(true).expect("provisioner should receive shutdown");
        running.await.expect("provisioner task should stop");
    }

    /// A listener added only on a reload never acquired a bound slot; removing
    /// it in a later reload must not block enabling `ttl` on the shared store.
    #[cfg(feature = "store-sqlite")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn removing_unbound_listener_does_not_block_reaper_ttl() {
        use pingora_core::services::background::BackgroundService as _;
        use tokio::sync::watch;

        use crate::store_provision::StoreReadiness;

        let dir = tempfile::tempdir().expect("tempdir");
        let database_url = format!("sqlite://{}?mode=rwc", dir.path().join("unbound.db").display());
        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let health_registry: HealthRegistry = HashMap::new().into();
        let kv_stores = empty_kv_stores();
        let inflight_registry = empty_inflight_registry();
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let health_slot = crate::SharedHealthRegistry::default();

        // Startup binds only `right`.
        let initial = shared_reaper_test_config(&database_url, None, ("responses", None), false);
        let (store_registries, provisioner, store_reload, mut readiness) =
            crate::store_provision::build_store_wiring(&initial).expect("store wiring");
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn(async move { provisioner.start(shutdown_rx).await });
        readiness.wait_ready().await;
        assert_eq!(readiness.current(), StoreReadiness::Ready, "initial ready");

        let live = resolve_pipelines_with_stores(
            &initial,
            &registry,
            &health_registry,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_registries,
        )
        .expect("initial live pipelines");

        // Reload 1 adds an unbound `left` sharing `right`'s store without `ttl`.
        let with_unbound_left =
            shared_reaper_test_config(&database_url, Some(("responses", None)), ("responses", None), false);
        reload_pipelines(
            &with_unbound_left,
            &initial,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("adding an unbound listener with matching policy should succeed");

        // Reload 2 removes unbound `left` and enables `ttl` on `right`.
        let right_with_ttl = shared_reaper_test_config(&database_url, None, ("responses", Some("1h")), false);
        reload_pipelines(
            &right_with_ttl,
            &with_unbound_left,
            &registry,
            &live,
            &health_shutdown,
            &kv_stores,
            &inflight_registry,
            &client,
            &store_reload,
            &health_slot,
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .expect("removing a never-bound listener must not block enabling ttl on right");

        shutdown_tx.send(true).expect("provisioner should receive shutdown");
        running.await.expect("provisioner task should stop");
    }

    #[cfg(feature = "store-sqlite")]
    #[test]
    fn invalid_store_candidate_is_rejected_before_provisioning() {
        let old_config = valid_config();
        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let health_registry: HealthRegistry = Arc::new(HashMap::new());
        let kv_stores = empty_kv_stores();
        let inflight_registry = empty_inflight_registry();
        let live = resolve_pipelines(
            &old_config,
            &registry,
            &health_registry,
            &kv_stores,
            &inflight_registry,
            &client,
        )
        .expect("initial pipelines");
        let temp = tempfile::tempdir().expect("tempdir");
        let outside = temp.path().join("outside.db");
        let database_url = format!("sqlite://{}/allowed/../outside.db?mode=rwc", temp.path().display());
        let new_config = Config::from_yaml(&format!(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: openai_responses_store
        backend: sqlite
        database_url: "{database_url}"
        responses_table: responses
        conversations_table: conversations
"#,
        ))
        .expect("candidate config");

        let result = reload_pipelines(
            &new_config,
            &old_config,
            &registry,
            &live,
            &Arc::new(Mutex::new(CancellationToken::new())),
            &kv_stores,
            &inflight_registry,
            &client,
            &crate::StoreReloadHandle::default(),
            &crate::SharedHealthRegistry::default(),
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        );

        let error = result
            .expect_err("path traversal must reject the candidate")
            .to_string();
        assert!(
            error.contains("must not contain '..' path traversal"),
            "unexpected error: {error}"
        );
        assert!(!outside.exists(), "rejected reload must not create its SQLite database");
    }

    #[test]
    fn old_cancellation_token_cancelled_on_success() {
        let (live, old_config, registry, shutdown) = setup_live_pipelines();
        let old_token = shutdown.lock().unwrap().clone();

        let new_config = valid_config();
        reload_pipelines(
            &new_config,
            &old_config,
            &registry,
            &live,
            &shutdown,
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
            &crate::StoreReloadHandle::default(),
            &crate::SharedHealthRegistry::default(),
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .unwrap();

        assert!(
            old_token.is_cancelled(),
            "old token should be cancelled after successful reload"
        );
    }

    #[test]
    fn new_cancellation_token_created_on_success() {
        let (live, old_config, registry, shutdown) = setup_live_pipelines();
        let old_token = shutdown.lock().unwrap().clone();

        let new_config = valid_config();
        reload_pipelines(
            &new_config,
            &old_config,
            &registry,
            &live,
            &shutdown,
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
            &crate::StoreReloadHandle::default(),
            &crate::SharedHealthRegistry::default(),
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        )
        .unwrap();

        let new_token = shutdown.lock().unwrap().clone();
        assert!(
            !new_token.is_cancelled(),
            "new token should not be cancelled after successful reload"
        );
        assert!(old_token.is_cancelled(), "old token should be cancelled");
    }

    #[test]
    fn health_checks_not_cancelled_on_failure() {
        let (live, old_config, registry, shutdown) = setup_live_pipelines();
        let old_token = shutdown.lock().unwrap().clone();

        let bad_config = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: nonexistent_filter_xyz
"#,
        )
        .unwrap();

        let _err = reload_pipelines(
            &bad_config,
            &old_config,
            &registry,
            &live,
            &shutdown,
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
            &crate::StoreReloadHandle::default(),
            &crate::SharedHealthRegistry::default(),
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        );
        assert!(
            !old_token.is_cancelled(),
            "health check token should not be cancelled on validation failure"
        );
    }

    #[test]
    fn new_listener_in_config_is_skipped() {
        let (live, old_config, registry, shutdown) = setup_live_pipelines();

        let new_config = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
  - name: new_listener
    address: "127.0.0.1:9090"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .unwrap();

        let result = reload_pipelines(
            &new_config,
            &old_config,
            &registry,
            &live,
            &shutdown,
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
            &crate::StoreReloadHandle::default(),
            &crate::SharedHealthRegistry::default(),
            &LifecycleHandle::new(),
            &ListenerMetaStore::default(),
        );
        assert!(result.is_ok(), "reload with new listener should succeed");
        assert!(
            live.get("new_listener").is_none(),
            "new listener should not appear in live pipelines"
        );
    }

    #[test]
    fn listener_added_detected() {
        let old = valid_config();
        let new = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
  - name: api
    address: "127.0.0.1:9090"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .unwrap();

        log_restart_required_changes(&old, &new);
    }

    #[test]
    fn listener_removed_detected() {
        let old = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
  - name: api
    address: "127.0.0.1:9090"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .unwrap();
        let new = valid_config();

        log_restart_required_changes(&old, &new);
    }

    #[test]
    fn listener_address_changed_detected() {
        let old = valid_config();
        let new = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:9999"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .unwrap();

        log_restart_required_changes(&old, &new);
    }

    #[test]
    fn protocol_changed_detected() {
        let old = valid_config();
        let new = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    protocol: tcp
    upstream: "10.0.0.1:80"
filter_chains:
  - name: main
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .unwrap();

        log_restart_required_changes(&old, &new);
    }

    #[test]
    fn tls_toggle_detected() {
        let old = valid_config();
        let new = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
    tls:
      certificates:
        - cert_path: "/tmp/cert.pem"
          key_path: "/tmp/key.pem"
filter_chains:
  - name: main
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .unwrap();

        log_restart_required_changes(&old, &new);
    }

    #[test]
    fn no_restart_required_no_warnings() {
        let old = valid_config();
        let new = valid_config();
        log_restart_required_changes(&old, &new);
    }

    #[test]
    fn subrequest_connector_change_detected() {
        let old = valid_config();
        let mut new = valid_config();
        new.runtime.subrequest_pool_size = Some(32);
        new.runtime.subrequest_max_connections = Some(256);

        log_restart_required_changes(&old, &new);
    }

    #[test]
    fn circuit_breaker_added_warns() {
        let old = valid_config();
        let new = config_with_circuit_breaker(Some(5));
        let warnings = capture_warnings(|| detect_subrequest_circuit_breaker_change(&old, &new));
        assert_eq!(warnings.len(), 1, "adding breaker should produce one warning");
        assert!(
            warnings[0].contains("subrequest_circuit_breaker"),
            "warning should mention circuit breaker: {:?}",
            warnings[0]
        );
    }

    #[test]
    fn circuit_breaker_removed_warns() {
        let old = config_with_circuit_breaker(Some(5));
        let new = valid_config();
        let warnings = capture_warnings(|| detect_subrequest_circuit_breaker_change(&old, &new));
        assert_eq!(warnings.len(), 1, "removing breaker should produce one warning");
    }

    #[test]
    fn circuit_breaker_threshold_changed_warns() {
        let old = config_with_circuit_breaker(Some(3));
        let new = config_with_circuit_breaker(Some(5));
        let warnings = capture_warnings(|| detect_subrequest_circuit_breaker_change(&old, &new));
        assert_eq!(warnings.len(), 1, "changed threshold should produce one warning");
    }

    #[test]
    fn changing_http1_only_warns_in_both_directions() {
        let default = config_with_listener_line("");
        let http1 = config_with_listener_line("    http1_only: true\n");
        for (old, new) in [(&default, &http1), (&http1, &default)] {
            let warnings = capture_warnings(|| detect_listener_setting_changes(old, new));
            assert_eq!(warnings.len(), 1);
            assert!(warnings[0].contains("requires restart"));
        }
    }

    #[test]
    fn listener_keepalive_timeout_change_warns() {
        let old = config_with_listener_line("");
        let new = config_with_listener_line("    downstream_keepalive_timeout_ms: 5000\n");
        let warnings = capture_warnings(|| detect_listener_setting_changes(&old, &new));
        assert_eq!(
            warnings.len(),
            1,
            "one changed listener setting, one warning: {warnings:?}"
        );
        assert!(
            warnings[0].contains("requires restart"),
            "the timeout is applied when the listener starts: {:?}",
            warnings[0]
        );
    }

    #[test]
    fn listener_limit_and_read_timeout_changes_warn() {
        let old = config_with_listener_line("");
        let new = config_with_listener_line("    max_connections: 10\n    downstream_read_timeout_ms: 5000\n");
        let warnings = capture_warnings(|| detect_listener_setting_changes(&old, &new));
        assert_eq!(warnings.len(), 2, "each changed setting warns: {warnings:?}");
    }

    #[test]
    fn unchanged_listener_settings_do_not_warn() {
        let config = config_with_listener_line("    downstream_keepalive_timeout_ms: 5000\n");
        let warnings = capture_warnings(|| detect_listener_setting_changes(&config, &config));
        assert!(warnings.is_empty(), "nothing changed: {warnings:?}");
    }

    #[test]
    fn max_open_files_change_warns() {
        let old = config_with_runtime_line("threads: 1");
        let new = config_with_runtime_line("max_open_files: 4096");
        let warnings = capture_warnings(|| detect_process_limit_changes(&old, &new));
        assert_eq!(warnings.len(), 1, "one changed limit, one warning: {warnings:?}");
        assert!(
            warnings[0].contains("requires restart"),
            "the open file limit is set once at startup: {:?}",
            warnings[0]
        );
    }

    #[test]
    fn shed_on_fd_pressure_change_warns() {
        let old = config_with_runtime_line("threads: 1");
        let new = config_with_runtime_line("shed_on_fd_pressure: false");
        let warnings = capture_warnings(|| detect_process_limit_changes(&old, &new));
        assert_eq!(warnings.len(), 1, "one changed setting, one warning: {warnings:?}");
        assert!(
            warnings[0].contains("requires restart"),
            "the descriptor monitor starts once: {:?}",
            warnings[0]
        );
    }

    #[test]
    fn unchanged_process_limits_do_not_warn() {
        let config = config_with_runtime_line("max_open_files: 4096");
        let warnings = capture_warnings(|| detect_process_limit_changes(&config, &config));
        assert!(warnings.is_empty(), "nothing changed: {warnings:?}");
    }

    #[test]
    fn circuit_breaker_unchanged_no_warning() {
        let config = config_with_circuit_breaker(Some(5));
        let warnings = capture_warnings(|| detect_subrequest_circuit_breaker_change(&config, &config));
        assert!(warnings.is_empty(), "unchanged config should produce no warnings");
    }

    #[test]
    fn circuit_breaker_both_none_no_warning() {
        let config = valid_config();
        let warnings = capture_warnings(|| detect_subrequest_circuit_breaker_change(&config, &config));
        assert!(warnings.is_empty(), "both-absent should produce no warnings");
    }

    // -------------------------------------------------------------------------
    // Test Utilities
    // -------------------------------------------------------------------------

    /// Minimal valid config for reload tests.
    fn valid_config() -> Config {
        Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: static_response
        status: 200
"#,
        )
        .unwrap()
    }

    /// Set up live pipelines, registry, and shutdown token for reload tests.
    fn setup_live_pipelines() -> (ListenerPipelines, Config, FilterRegistry, Arc<Mutex<CancellationToken>>) {
        let config = valid_config();
        let registry = FilterRegistry::with_builtins();
        let health_registry: HealthRegistry = Arc::new(HashMap::new());
        let pipelines = resolve_pipelines(
            &config,
            &registry,
            &health_registry,
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        )
        .unwrap();
        let shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        (pipelines, config, registry, shutdown)
    }

    /// Empty KV store registry for tests without KV stores.
    fn empty_kv_stores() -> praxis_core::kv::KvStoreRegistry {
        praxis_core::kv::KvStoreRegistry::new()
    }

    /// Throwaway in-flight registry for tests that don't exercise it.
    fn empty_inflight_registry() -> praxis_ai_filters::InFlightRegistry {
        praxis_ai_filters::InFlightRegistry::new()
    }

    /// Minimal sub-request client for tests. The connector builds a rustls
    /// config, which needs the process-wide crypto provider first (the binary
    /// installs it at startup; a no-op after the first call).
    fn test_client() -> praxis_core::subrequest::SubRequestClient {
        praxis_tls::provider::install();
        praxis_core::subrequest::SubRequestClient::new(praxis_core::subrequest::SubRequestConnector::new(8, None))
    }

    fn config_with_listener_line(line: &str) -> Config {
        Config::from_yaml(&format!(
            "listeners:\n  - name: web\n    address: \"127.0.0.1:8080\"\n{line}    \
             filter_chains: [main]\nfilter_chains:\n  - name: main\n    \
             filters:\n      - filter: static_response\n        status: 200\n"
        ))
        .unwrap()
    }

    fn config_with_runtime_line(line: &str) -> Config {
        Config::from_yaml(&format!(
            "listeners:\n  - name: web\n    address: \"127.0.0.1:8080\"\n    \
             filter_chains: [main]\nruntime:\n  {line}\nfilter_chains:\n  - name: main\n    \
             filters:\n      - filter: static_response\n        status: 200\n"
        ))
        .unwrap()
    }

    fn config_with_circuit_breaker(failures: Option<u32>) -> Config {
        let cb = failures.map_or_else(String::new, |n| {
            format!(
                "runtime:\n  subrequest_circuit_breaker:\n    \
                 consecutive_failures: {n}\n    recovery_window_secs: 30\n"
            )
        });
        Config::from_yaml(&format!(
            "listeners:\n  - name: web\n    address: \"127.0.0.1:8080\"\n    \
             filter_chains: [main]\n{cb}filter_chains:\n  - name: main\n    \
             filters:\n      - filter: static_response\n        status: 200\n"
        ))
        .unwrap()
    }

    fn capture_warnings<F: FnOnce()>(f: F) -> Vec<String> {
        let messages = Arc::new(Mutex::new(Vec::<String>::new()));
        let capture = WarningCapture(Arc::clone(&messages));
        let subscriber = tracing_subscriber::registry().with(capture);
        tracing::subscriber::with_default(subscriber, f);
        std::mem::take(&mut *messages.lock().unwrap())
    }

    struct WarningCapture(Arc<Mutex<Vec<String>>>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for WarningCapture {
        fn on_event(&self, event: &tracing::Event<'_>, _ctx: tracing_subscriber::layer::Context<'_, S>) {
            if *event.metadata().level() == tracing::Level::WARN {
                let mut visitor = MessageVisitor(String::new());
                event.record(&mut visitor);
                self.0.lock().unwrap().push(visitor.0);
            }
        }
    }

    struct MessageVisitor(String);

    impl tracing::field::Visit for MessageVisitor {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.0 = format!("{value:?}");
            }
        }
    }
}
