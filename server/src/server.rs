// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024 Praxis Contributors

//! Server bootstrap: protocol registration and startup.

use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use praxis_core::{
    PingoraServerRuntime, ServerRuntime as _,
    config::{Config, ProtocolKind},
    health::{HealthRegistry, build_health_registry},
};
use praxis_filter::FilterRegistry;
use praxis_protocol::{
    CertWatcherShutdowns, ListenerPipelines, Protocol as _,
    http::{
        PingoraHttp,
        pingora::health::{ListenerMetaStore, listener_meta_from_config, new_listener_meta_store},
    },
    tcp::PingoraTcp,
};
use tokio_util::sync::CancellationToken;
use tracing::info;

use crate::subrequest::{create_subrequest_client, spawn_circuit_eviction_if_configured};

// -----------------------------------------------------------------------------
// Config Path Resolution
// -----------------------------------------------------------------------------

/// Resolve the config file path without loading the config.
///
/// Returns `Some` if an explicit path was given or `praxis.yaml`
/// exists in the working directory. Returns `None` when using the
/// built-in default (no file to watch).
///
/// ```
/// let path = praxis_ai::resolve_config_path(None);
/// // Returns None if ./praxis.yaml doesn't exist.
/// ```
pub fn resolve_config_path(explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return Some(PathBuf::from(path));
    }
    let default_path = PathBuf::from("praxis.yaml");
    default_path.exists().then_some(default_path)
}

// -----------------------------------------------------------------------------
// Server
// -----------------------------------------------------------------------------

/// Build filter pipelines using built-in and auto-discovered external filters, register
/// protocols and run the server.
///
/// # Security: Root Check
///
/// On Unix, this function refuses to start if the effective UID is 0 (root). Set
/// `insecure_options.allow_root: true` in the configuration to override. Prefer
/// `CAP_NET_BIND_SERVICE` or a reverse proxy for low-port binding.
///
/// Config is owned for the server's lifetime (never returns).
#[expect(clippy::allow_attributes, reason = "lint is platform/config-dependent")]
#[allow(clippy::needless_pass_by_value, reason = "server owns config")]
pub fn run_server(config: Config, config_path: Option<PathBuf>) -> ! {
    let subrequest_client = create_subrequest_client(&config);
    let registry = crate::build_full_registry(&subrequest_client);
    boot_server(config, registry, subrequest_client, config_path)
}

/// Build filter pipelines from the given registry, register protocols and run the server.
///
/// Use this variant when you need custom filters beyond the built-ins (e.g. via [`register_filters!`]).
///
/// Assumes tracing is already initialized. Blocks until the process is terminated; never returns.
///
/// Config is owned for the server's lifetime (never returns).
///
/// [`register_filters!`]: praxis_filter::register_filters
#[expect(clippy::allow_attributes, reason = "lint is platform/config-dependent")]
#[allow(clippy::needless_pass_by_value, reason = "server owns config")]
pub fn run_server_with_registry(config: Config, registry: FilterRegistry, config_path: Option<PathBuf>) -> ! {
    let subrequest_client = create_subrequest_client(&config);
    boot_server(config, registry, subrequest_client, config_path)
}

/// Common server startup: install the crypto provider (a no-op when the entry
/// point already did, but tracing is up now, so this is where its status gets
/// logged), enforce checks, build pipelines, register protocols, spawn the
/// config watcher, and run.
#[expect(clippy::allow_attributes, reason = "lint is platform/config-dependent")]
#[allow(clippy::needless_pass_by_value, reason = "server owns config")]
#[expect(clippy::too_many_lines, reason = "store provisioning and readiness registration")]
fn boot_server(
    config: Config,
    registry: FilterRegistry,
    subrequest_client: praxis_core::subrequest::SubRequestClient,
    config_path: Option<PathBuf>,
) -> ! {
    install_crypto_provider();
    if praxis_tls::provider::required()
        && let Some(reason) = fips_blocker(&registry)
    {
        fatal(&reason);
    }
    enforce_root_check(&config);
    warn_insecure_options(&config);
    init_runtime_limits(&config.runtime);
    if let Some(limit) = crate::fd_limit::apply(&config) {
        praxis_core::fd::init(limit, config.runtime.shed_on_fd_pressure);
        spawn_fd_sampler();
    }
    warn_insecure_key_permissions(&config);

    let modelcar = crate::modelcar_deployment::ModelCarDeployment::prepare(&config, config_path.as_deref())
        .unwrap_or_else(|error| fatal(&error));
    let health_registry = build_health_registry(&config.clusters);
    #[cfg_attr(
        not(feature = "_store-backend"),
        expect(unused_mut, reason = "store_service is taken only with a store backend")
    )]
    let mut state = build_server_state(&config, &registry, &health_registry, subrequest_client, modelcar);

    info!("initializing server");
    let mut server = PingoraServerRuntime::new(&config);
    let _cert_shutdowns = register_protocols(&mut server, &config, &state.pipelines);
    register_admin_endpoints(&mut server, &config, health_registry, &state);
    state.modelcar.record_active_release();
    // Seed after the Prometheus recorder is installed so zero-valued attempt
    // series appear on `/metrics` before any NeMo traffic.
    praxis_ai_filters::seed_guardrail_callout_metrics();

    // Provision response-store backends as a serving-runtime startup service.
    // The service holds Pingora's ready notifier until every initial pool is
    // open and exits startup on a terminal failure.
    #[cfg(feature = "_store-backend")]
    if let Some(service) = state.store_service.take() {
        server
            .server_mut()
            .add_service(pingora_core::services::background::background_service(
                "store-provision",
                service,
            ));
    }
    #[cfg(feature = "_store-backend")]
    register_store_readiness_endpoint(
        &mut server,
        state.store_readiness.clone(),
        Arc::clone(&state.health_slot),
        config.admin.readiness,
    );

    let _watcher = spawn_watcher(&mut server, config_path, config, registry, state);

    info!("starting server");
    server.run()
}

// -----------------------------------------------------------------------------
// Server State
// -----------------------------------------------------------------------------

/// State built during server initialization and shared with the
/// file watcher for hot reload.
struct ServerState {
    /// Resolved filter pipelines per listener.
    pipelines: Arc<ListenerPipelines>,
    /// Verified `ModelCar` inputs fixed for the lifetime of the process.
    modelcar: crate::modelcar_deployment::ModelCarDeployment,
    /// Which bound listeners participate in readiness for this generation.
    listener_meta: ListenerMetaStore,
    /// KV store registry.
    kv_stores: praxis_core::kv::KvStoreRegistry,
    /// In-flight per-model request tracker, preserved across reloads.
    inflight_registry: praxis_ai_filters::InFlightRegistry,
    /// Shared sub-request client for filters and `iterative_request_router` step chains.
    subrequest_client: praxis_core::subrequest::SubRequestClient,
    /// Health check cancellation token.
    health_shutdown: Arc<Mutex<CancellationToken>>,
    /// Command handle that provisions replacement generations on the serving
    /// runtime before the watcher swaps pipelines.
    store_reload: crate::StoreReloadHandle,
    /// Shared handle to the current cluster health registry, updated on reload so
    /// the readiness endpoint never reads a stale startup snapshot.
    health_slot: crate::SharedHealthRegistry,
    /// Serving-runtime store provisioner, taken by `boot_server` and registered
    /// as a Pingora background service before the server runs.
    #[cfg(feature = "_store-backend")]
    store_service: Option<crate::store_provision::StoreProvisionService>,
    /// Readiness handle the store provisioner drives, read by the readiness
    /// endpoint.
    #[cfg(feature = "_store-backend")]
    store_readiness: crate::store_provision::StoreReadinessHandle,
}

/// Build filter pipelines, health checks, and registries.
#[expect(
    clippy::too_many_lines,
    reason = "store wiring adds registry, provisioner, and readiness"
)]
fn build_server_state(
    config: &Config,
    registry: &FilterRegistry,
    health_registry: &HealthRegistry,
    subrequest_client: praxis_core::subrequest::SubRequestClient,
    modelcar: crate::modelcar_deployment::ModelCarDeployment,
) -> ServerState {
    info!("building filter pipelines");
    let kv_stores = praxis_core::kv::KvStoreRegistry::new();
    let inflight_registry = praxis_ai_filters::InFlightRegistry::new();

    #[cfg(feature = "_store-backend")]
    let (store_registries, store_service, store_reload, store_readiness) =
        crate::store_provision::build_store_wiring(config).unwrap_or_else(|e| fatal(&e));
    #[cfg(all(feature = "store", not(feature = "_store-backend")))]
    let store_registries = crate::StoreRegistries::default();
    #[cfg(not(feature = "_store-backend"))]
    let store_reload = crate::StoreReloadHandle::default();

    #[cfg(feature = "store")]
    let pipelines = crate::pipelines::resolve_pipelines_with_stores(
        config,
        registry,
        health_registry,
        &kv_stores,
        &inflight_registry,
        &subrequest_client,
        &store_registries,
    )
    .unwrap_or_else(|e| fatal(&e));
    #[cfg(not(feature = "store"))]
    let pipelines = crate::pipelines::resolve_pipelines(
        config,
        registry,
        health_registry,
        &kv_stores,
        &inflight_registry,
        &subrequest_client,
    )
    .unwrap_or_else(|e| fatal(&e));

    let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
    spawn_health_check_tasks(config, Arc::clone(health_registry), &health_shutdown);
    // Dedicated token: `health_shutdown` is cancelled on every reload, but
    // circuit-breaker config is restart-required and eviction must keep running.
    let circuit_eviction_shutdown = CancellationToken::new();
    let _circuit_eviction =
        spawn_circuit_eviction_if_configured(config, &subrequest_client, &circuit_eviction_shutdown);

    let health_slot = Arc::new(Mutex::new(Arc::clone(health_registry)));

    ServerState {
        pipelines: Arc::new(pipelines),
        modelcar,
        listener_meta: new_listener_meta_store(listener_meta_from_config(config)),
        kv_stores,
        inflight_registry,
        subrequest_client,
        health_shutdown,
        store_reload,
        health_slot,
        #[cfg(feature = "_store-backend")]
        store_service: Some(store_service),
        #[cfg(feature = "_store-backend")]
        store_readiness,
    }
}

// -----------------------------------------------------------------------------
// Protocol Registration
// -----------------------------------------------------------------------------

/// Register HTTP and TCP protocol handlers with the Pingora server.
fn register_protocols(
    server: &mut PingoraServerRuntime,
    config: &Config,
    pipelines: &ListenerPipelines,
) -> CertWatcherShutdowns {
    let mut all_shutdowns = Vec::new();

    if config.listeners.iter().any(|l| l.protocol == ProtocolKind::Http) {
        let shutdowns = Box::new(PingoraHttp)
            .register(server, config, pipelines)
            .unwrap_or_else(|e| fatal(&e));
        all_shutdowns.extend(shutdowns);
    }

    if config.listeners.iter().any(|l| l.protocol == ProtocolKind::Tcp) {
        let shutdowns = Box::new(PingoraTcp)
            .register(server, config, pipelines)
            .unwrap_or_else(|e| fatal(&e));
        all_shutdowns.extend(shutdowns);
    }

    CertWatcherShutdowns::new(all_shutdowns)
}

/// Spawn the config file watcher if a config path is available.
fn spawn_watcher(
    server: &mut PingoraServerRuntime,
    config_path: Option<PathBuf>,
    config: Config,
    registry: FilterRegistry,
    state: ServerState,
) -> Option<std::thread::JoinHandle<()>> {
    let path = config_path?;
    let shutdown = CancellationToken::new();
    let lifecycle = server.lifecycle();
    let drain = crate::watcher::WatcherDrain::new(lifecycle.clone(), shutdown.clone());
    server
        .server_mut()
        .add_service(pingora_core::services::background::background_service(
            "config-watcher-drain",
            drain,
        ));
    let handle = crate::watcher::spawn_config_watcher(crate::watcher::WatcherParams {
        config_path: path,
        modelcar: state.modelcar,
        health_shutdown: state.health_shutdown,
        initial_config: config,
        kv_stores: state.kv_stores,
        inflight_registry: state.inflight_registry,
        pipelines: state.pipelines,
        listener_meta: state.listener_meta,
        registry: Arc::new(registry),
        shutdown,
        lifecycle,
        subrequest_client: state.subrequest_client,
        store_reload: state.store_reload,
        health_slot: state.health_slot,
    });
    Some(handle)
}

// -----------------------------------------------------------------------------
// Admin
// -----------------------------------------------------------------------------

/// Register admin/health endpoints with the Pingora server.
#[expect(clippy::too_many_lines, reason = "bind the two admin listeners and one recorder")]
fn register_admin_endpoints(
    server: &mut PingoraServerRuntime,
    config: &Config,
    health_registry: HealthRegistry,
    state: &ServerState,
) {
    use praxis_protocol::http::pingora::health;

    // praxis 0.7.4 splits the admin API (`/api/*`) from the health/metrics
    // listener (`/healthy`, `/ready`, `/metrics`), each bound to its own
    // address. Install the Prometheus recorder once when either listener is
    // configured, then register its upkeep and bind the two services.
    let prometheus_recorder = (config.admin.address.is_some() || config.admin.metrics_address.is_some())
        .then(health::install_prometheus_admin_recorder);

    if let Some(admin_addr) = &config.admin.address {
        health::add_admin_api_to_pingora_server(
            server.server_mut(),
            admin_addr,
            health::AdminEndpointOptions {
                health_registry: Some(Arc::clone(&health_registry)),
                kv_registry: Some(state.kv_stores.clone()),
                pipelines: None,
                log_level: None,
                stats: None,
                verbose: config.admin.verbose,
            },
        );
    }

    if let Some(recorder) = prometheus_recorder {
        health::add_prometheus_upkeep_to_pingora_server(server.server_mut(), recorder);
    }

    if let Some(metrics_addr) = &config.admin.metrics_address {
        let lifecycle = server.lifecycle();
        health::add_health_endpoint_with_pipelines_and_policy(
            server,
            metrics_addr,
            Some(health_registry),
            config.admin.verbose,
            Some((Arc::clone(&state.pipelines), Arc::clone(&state.listener_meta))),
            config.admin.readiness,
            Some(lifecycle),
        );
    }
}

/// Register the store-readiness endpoint on its own listener when its address is
/// configured (via the readiness env var).
///
/// It runs on a separate port because the protocol admin service owns its route
/// set. It reads the provisioning readiness handle and composes it with cluster
/// health, so an orchestrator probe gates traffic on store provisioning.
#[cfg(feature = "_store-backend")]
fn register_store_readiness_endpoint(
    server: &mut PingoraServerRuntime,
    readiness: crate::store_provision::StoreReadinessHandle,
    health: crate::SharedHealthRegistry,
    mode: praxis_core::config::ReadinessMode,
) {
    if std::env::var(crate::readiness::READINESS_ADDR_ENV).is_err() {
        return;
    }
    let addr = crate::readiness::readiness_addr();
    let app = crate::readiness::StoreReadinessService::new(readiness, health)
        .with_readiness(mode)
        .with_lifecycle(server.lifecycle());
    let mut service = pingora_core::services::listening::Service::new("store-readiness".to_owned(), app);
    service.add_tcp(&addr);
    info!(address = %addr, path = crate::readiness::READINESS_PATH, "store readiness endpoint enabled");
    server.server_mut().add_service(service);
}

// -----------------------------------------------------------------------------
// Runtime Limits
// -----------------------------------------------------------------------------

/// Initialize global connection and memory limits from runtime config.
fn init_runtime_limits(runtime: &praxis_core::config::RuntimeConfig) {
    if let Some(max) = runtime.max_connections {
        praxis_protocol::connections::init_global_limit(max as usize);
        info!(max_connections = max, "global connection limit enabled");
    }
    if let Some(threshold) = runtime.max_memory_bytes {
        praxis_core::memory::init(threshold);
        info!(
            threshold_mib = threshold / 1_048_576,
            "memory pressure monitoring enabled"
        );
    }
}

// -----------------------------------------------------------------------------
// Insecure Options Warnings
// -----------------------------------------------------------------------------

/// Emit startup warnings for every active insecure option.
fn warn_insecure_options(config: &Config) {
    let o = &config.insecure_options;
    insecure_warn(
        o.allow_unbounded_body,
        "allow_unbounded_body: body size ceiling relaxed",
    );
    insecure_warn(
        o.allow_open_security_filters,
        "allow_open_security_filters: open failure_mode allowed",
    );
    insecure_warn(
        o.allow_public_admin,
        "allow_public_admin: admin may bind all interfaces",
    );
    insecure_warn(
        o.allow_tls_without_sni,
        "allow_tls_without_sni: TLS hostname verification weakened",
    );
    insecure_warn(
        o.allow_private_health_checks,
        "allow_private_health_checks: loopback health checks allowed",
    );
    insecure_warn(o.csrf_log_only, "csrf_log_only: CSRF violations logged, not rejected");
    insecure_warn(
        o.skip_pipeline_validation,
        "skip_pipeline_validation: pipeline errors demoted to warnings",
    );
}

/// Log a warning if an insecure option is active.
fn insecure_warn(active: bool, msg: &str) {
    if active {
        tracing::warn!("insecure_options.{msg}");
    }
}

// -----------------------------------------------------------------------------
// Root Privilege Check
// -----------------------------------------------------------------------------

/// Refuse to start when running as root (UID 0) unless `allow_root` is set.
///
/// # Errors
///
/// Returns an error message when the effective UID is 0 and `allow_root` is `false`.
///
/// ```
/// let msg = praxis_ai::check_root_privilege(false, 0);
/// assert!(msg.is_some(), "root without override should be rejected");
///
/// let msg = praxis_ai::check_root_privilege(true, 0);
/// assert!(msg.is_none(), "root override should be accepted");
///
/// let msg = praxis_ai::check_root_privilege(false, 1000);
/// assert!(msg.is_none(), "non-root user should be accepted");
/// ```
pub fn check_root_privilege(allow_root: bool, euid: u32) -> Option<String> {
    if euid != 0 {
        return None;
    }

    if allow_root {
        tracing::warn!("running as root (UID 0) with insecure_options.allow_root override; this is not recommended");
        return None;
    }

    Some(
        "Praxis refuses to run as root (UID 0). Running a proxy as root is a security risk.\n\
         Use one of these alternatives:\n  \
         - Run as a non-root user with CAP_NET_BIND_SERVICE for low ports\n  \
         - Use a reverse proxy or socket activation\n  \
         - Set insecure_options.allow_root: true in config to override (not recommended)"
            .to_owned(),
    )
}

/// Enforce the root privilege check on Unix, using the real effective UID.
#[cfg(unix)]
fn enforce_root_check(config: &Config) {
    let euid = nix::unistd::geteuid().as_raw();
    if let Some(msg) = check_root_privilege(config.insecure_options.allow_root, euid) {
        fatal(&msg);
    }
}

/// No-op on non-Unix platforms.
#[cfg(not(unix))]
fn enforce_root_check(_config: &Config) {}

// -----------------------------------------------------------------------------
// TLS Key Permission Checks
// -----------------------------------------------------------------------------

/// Warn if any TLS private key file has group or world read/write permissions.
///
/// This check is intentionally advisory-only (warning, not error) because
/// Kubernetes secret volume mounts often use permissions that would fail a
/// strict check (e.g. `0644`). The warning gives operators visibility without
/// blocking legitimate deployments.
#[cfg(unix)]
fn warn_insecure_key_permissions(config: &Config) {
    use std::os::unix::fs::PermissionsExt as _;

    for listener in &config.listeners {
        if let Some(tls) = &listener.tls {
            for cert in &tls.certificates {
                let key_path = &cert.key_path;
                if let Ok(meta) = std::fs::metadata(key_path) {
                    let mode = meta.permissions().mode();
                    if mode & 0o077 != 0 {
                        tracing::warn!(
                            listener = %listener.name,
                            path = %key_path,
                            mode = format!("{:04o}", mode & 0o7777),
                            "TLS private key file has overly permissive \
                             permissions; recommend chmod 0600"
                        );
                    }
                } else {
                    tracing::trace!(
                        listener = %listener.name,
                        path = %key_path,
                        "skipped permission check: could not read file metadata"
                    );
                }
            }
        }
    }
}

/// No-op on non-Unix platforms.
#[cfg(not(unix))]
fn warn_insecure_key_permissions(_config: &Config) {}

// -----------------------------------------------------------------------------
// File Descriptor Sampling
// -----------------------------------------------------------------------------

/// Keep the file descriptor sample current and publish it as the
/// `praxis_process_open_fds` and `praxis_process_max_fds` gauges, on a
/// dedicated thread so sampling never runs on a request worker. Nothing is
/// spawned where descriptors are not tracked. Mirrors praxis 0.7.2's private
/// `fd_sampler_loop`.
fn spawn_fd_sampler() {
    if praxis_core::fd::usage().is_none() {
        return;
    }
    std::thread::spawn(|| {
        let rt = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
            Ok(rt) => rt,
            Err(err) => {
                tracing::error!(error = %err, "failed to start the file descriptor sampler");
                return;
            },
        };
        rt.block_on(async {
            loop {
                praxis_core::fd::refresh();
                if let Some(usage) = praxis_core::fd::usage() {
                    praxis_protocol::http::pingora::metrics::set_process_fd_gauges(usage);
                }
                tokio::time::sleep(praxis_core::fd::sample_interval()).await;
            }
        });
    });
}

// -----------------------------------------------------------------------------
// Health Check Tasks
// -----------------------------------------------------------------------------

/// Spawn background health check tasks on a dedicated tokio runtime.
///
/// The spawned thread listens for `ctrl_c` and cancels the
/// [`CancellationToken`] so that every health check loop exits
/// cleanly via `shutdown.cancelled()` before the thread returns.
///
/// Pingora's `server.run()` installs its own signal handlers and may
/// terminate the process before this thread receives `ctrl_c`. This is
/// acceptable: the OS reaps the thread on process exit, so the graceful
/// shutdown path here is best-effort.
///
/// [`CancellationToken`]: tokio_util::sync::CancellationToken
#[expect(clippy::expect_used, reason = "fatal")]
fn spawn_health_check_tasks(
    config: &Config,
    registry: HealthRegistry,
    health_shutdown: &Arc<Mutex<CancellationToken>>,
) {
    if registry.is_empty() {
        return;
    }

    let shutdown = health_shutdown.lock().expect("health shutdown lock").clone();
    let clusters = config.clusters.clone();

    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("health check runtime");
        rt.block_on(async {
            praxis_protocol::http::pingora::health::runner::spawn_health_checks(&clusters, &registry, &shutdown);
            shutdown.cancelled().await;
        });
    });
}

// -----------------------------------------------------------------------------
// Utility Functions
// -----------------------------------------------------------------------------

/// Whether the compiled response-store profile has had every cryptographic
/// operation outside the system `OpenSSL` removed.
///
/// Cargo features are additive, so the certificate-authentication profile is
/// safe only when none of the general-purpose backends or store-backed groups
/// are also present. Those profiles either restore `SQLx` password
/// authentication or have not yet had their additional dependency boundaries
/// cleared for the FIPS build.
///
/// `openai-conversations` is safe with `store-postgres-cert-auth`: it pulls
/// only non-cryptographic dependencies (`jsonschema`, `utoipa`) and uses the
/// same certificate-only `SQLx` profile the Responses store does.
const FIPS_SAFE_STORE_PROFILE: bool = cfg!(all(
    feature = "store-postgres-cert-auth",
    not(any(
        feature = "store-postgres",
        feature = "store-sqlite",
        feature = "openai-compact",
        feature = "openai-mcp-tools"
    ))
));

/// Registered filter names whose dependencies do their own cryptography
/// outside the system OpenSSL, so a binary that registers one cannot honor
/// `PRAXIS_REQUIRE_FIPS` whatever the provider reports.
///
/// - `policy`: the Praxis Policy Engine's JWT verification runs on aws-lc-rs (through jsonwebtoken) and its OAuth and
///   Valkey plugins use the pure-Rust `hmac` and `sha2` crates.
/// - `openai_responses_store`: registered exactly when the `store` feature is compiled in. The general-purpose profiles
///   bring cryptography outside the system `OpenSSL`; the isolated `store-postgres-cert-auth` profile does not, so
///   [`fips_blocker`] excludes this name only for that exact profile.
const NON_FIPS_FILTERS: &[&str] = &["policy", "openai_responses_store"];

/// Why this binary cannot honor `PRAXIS_REQUIRE_FIPS`, if it cannot.
///
/// The provider and kernel checks cover rustls only; a filter on
/// `NON_FIPS_FILTERS` carries its own cryptography. Checked against the
/// registry rather than the config so a hot reload cannot add the filter
/// later.
#[must_use]
pub fn fips_blocker(registry: &FilterRegistry) -> Option<String> {
    let available = registry.available_filters();
    let registered: Vec<String> = NON_FIPS_FILTERS
        .iter()
        .copied()
        .filter(|name| *name != "openai_responses_store" || !FIPS_SAFE_STORE_PROFILE)
        .filter(|name| available.contains(name))
        .map(|name| format!("`{name}` filter"))
        .collect();

    (!registered.is_empty()).then(|| {
        format!(
            "{} is set but this binary registers the {}, whose dependencies do their own cryptography outside the \
             system OpenSSL; run the FIPS build",
            praxis_tls::provider::REQUIRE_FIPS_ENV,
            registered.join(" and ")
        )
    })
}

/// Install the process-wide rustls crypto provider, the one backed by the
/// system OpenSSL, and log the FIPS status it reports.
///
/// Call it before anything that might build a TLS configuration, including
/// `--validate` and `--dump`. With `PRAXIS_REQUIRE_FIPS` set the process
/// refuses to start unless FIPS mode is in effect (the provider reports
/// FIPS-approved algorithms, the kernel flag is on, and the system crypto
/// policy is FIPS), naming each missing signal. It is a check, never a
/// switch: FIPS mode comes from the host, and praxis-ai never enables a
/// provider on its own.
pub fn install_crypto_provider() {
    praxis_tls::provider::install();

    if !praxis_tls::provider::installed() {
        fatal(&format!(
            "failed to install the {} crypto provider; refusing to start",
            praxis_tls::provider::name()
        ));
    }

    let status = praxis_tls::provider::status();
    info!(
        provider = status.name,
        provider_fips = status.provider_fips,
        kernel_fips = ?status.kernel_fips,
        crypto_policy = ?status.crypto_policy,
        fips_required = praxis_tls::provider::required(),
        "installed rustls crypto provider"
    );

    if praxis_tls::provider::required() {
        let unmet = status.unmet();
        if !unmet.is_empty() {
            fatal(&format!(
                "{} is set but FIPS mode is not in effect: {}",
                praxis_tls::provider::REQUIRE_FIPS_ENV,
                unmet.join("; ")
            ));
        }
    }
}

/// Print a fatal error to stderr and exit the process.
#[expect(
    clippy::print_stderr,
    clippy::exit,
    reason = "fatal error output before runtime is available"
)]
pub fn fatal(err: &dyn std::fmt::Display) -> ! {
    eprintln!("fatal: {err}");
    std::process::exit(1)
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
    use super::check_root_privilege;

    #[test]
    fn root_uid_without_override_returns_error() {
        let result = check_root_privilege(false, 0);
        assert!(result.is_some(), "UID 0 without allow_root should return an error");
        let msg = result.unwrap();
        assert!(
            msg.contains("refuses to run as root"),
            "error message should explain the refusal"
        );
    }

    #[test]
    fn root_uid_with_override_returns_none() {
        let result = check_root_privilege(true, 0);
        assert!(result.is_none(), "UID 0 with allow_root should be allowed");
    }

    #[test]
    fn non_root_uid_returns_none() {
        let result = check_root_privilege(false, 1000);
        assert!(result.is_none(), "non-root UID should always be allowed");
    }

    #[test]
    fn non_root_uid_with_override_returns_none() {
        let result = check_root_privilege(true, 1000);
        assert!(result.is_none(), "non-root UID with allow_root should be allowed");
    }

    #[test]
    fn error_message_suggests_alternatives() {
        let msg = check_root_privilege(false, 0).unwrap();
        assert!(
            msg.contains("CAP_NET_BIND_SERVICE"),
            "should suggest CAP_NET_BIND_SERVICE"
        );
        assert!(
            msg.contains("insecure_options.allow_root: true"),
            "should mention the config override"
        );
    }

    #[test]
    fn resolve_config_path_explicit() {
        let path = super::resolve_config_path(Some("/tmp/test.yaml"));
        assert_eq!(
            path,
            Some(std::path::PathBuf::from("/tmp/test.yaml")),
            "explicit path should be returned as-is"
        );
    }

    #[test]
    fn resolve_config_path_none_no_file() {
        let path = super::resolve_config_path(None);
        if !std::path::Path::new("praxis.yaml").exists() {
            assert!(path.is_none(), "should return None when praxis.yaml does not exist");
        }
    }

    // -------------------------------------------------------------------------
    // Crypto provider
    // -------------------------------------------------------------------------

    #[test]
    fn install_crypto_provider_installs_the_system_openssl_provider() {
        super::install_crypto_provider();
        let status = praxis_tls::provider::status();
        assert!(status.installed, "a process-wide provider is installed");
        assert_eq!(
            status.name, "openssl",
            "the only compiled-in provider is the OpenSSL one"
        );
        super::install_crypto_provider();
        assert!(praxis_tls::provider::installed(), "installing again is harmless");
    }

    #[test]
    fn the_fips_blocker_names_exactly_the_registered_non_fips_filters() {
        praxis_tls::provider::install();
        let client =
            praxis_core::subrequest::SubRequestClient::new(praxis_core::subrequest::SubRequestConnector::new(1, None));
        let registry = crate::build_full_registry(&client);
        let blocker = super::fips_blocker(&registry);
        let store_is_blocked = cfg!(feature = "store") && !super::FIPS_SAFE_STORE_PROFILE;
        if cfg!(feature = "policy-engine") || store_is_blocked {
            let reason = blocker.expect("a binary with non-FIPS filters is blocked");
            assert!(reason.contains("PRAXIS_REQUIRE_FIPS"), "{reason}");
            if cfg!(feature = "policy-engine") {
                assert!(reason.contains("`policy` filter"), "{reason}");
            }
            if store_is_blocked {
                assert!(reason.contains("`openai_responses_store` filter"), "{reason}");
            } else {
                assert!(!reason.contains("`openai_responses_store` filter"), "{reason}");
            }
        } else {
            assert_eq!(blocker, None, "the FIPS feature set registers no blocked filter");
        }
    }
}
