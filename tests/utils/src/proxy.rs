// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024 Praxis Contributors

//! Proxy startup and configuration test utilities for integration tests.

#[cfg(feature = "openai-responses")]
use std::collections::HashMap;
use std::{
    fmt,
    io::ErrorKind,
    net::TcpListener,
    path::PathBuf,
    sync::{Arc, mpsc},
    thread::JoinHandle,
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use pingora_core::server::{RunArgs, ShutdownSignal, ShutdownSignalWatch};
use praxis_core::{
    config::{BodyLimitsConfig, Config, ExpandedFilterChains, Listener},
    server::RuntimeOptions,
};
use praxis_filter::{FilterFactory, FilterPipeline, FilterRegistry, HttpFilter};
use praxis_protocol::http::load_http_handler;
use thiserror::Error;
use tokio::sync::Notify;

// -----------------------------------------------------------------------------
// Shared Test Client
// -----------------------------------------------------------------------------

/// Default sub-request client for registry-only tests without a config.
///
/// The connector builds a rustls client config, which needs the process-wide
/// crypto provider first: the binary installs it at startup, and the harness
/// does the same here (a no-op after the first call). Tests that build a
/// registry themselves must take their client from here for the same reason.
/// The install goes through [`crate::ensure_crypto_provider`], which fails
/// closed on a declared FIPS host that is not in FIPS mode.
pub fn test_subrequest_client() -> praxis_core::subrequest::SubRequestClient {
    crate::net::tls::ensure_crypto_provider();
    praxis_core::subrequest::SubRequestClient::new(praxis_core::subrequest::SubRequestConnector::new(8, None))
}

/// Shared client honoring runtime connector settings, including the circuit breaker.
fn configured_subrequest_client(config: &Config) -> praxis_core::subrequest::SubRequestClient {
    crate::net::tls::ensure_crypto_provider();
    praxis_ai::create_subrequest_client(config)
}

// -----------------------------------------------------------------------------
// Binary Location
// -----------------------------------------------------------------------------

/// Environment variable naming the `praxis-ai` binary subprocess tests spawn.
///
/// `make test-integration-fips` points it at the FIPS build so the binary
/// under test is the FIPS one, not whatever the harness would build.
pub const PRAXIS_AI_BIN_ENV: &str = "PRAXIS_AI_BIN";

/// Path to the `praxis-ai` binary for subprocess integration tests.
///
/// Uses [`PRAXIS_AI_BIN_ENV`] when set, then `CARGO_BIN_EXE_praxis-ai`;
/// otherwise resolves under `CARGO_TARGET_DIR` (including llvm-cov's
/// alternate target dir). Never builds it: an in-test `cargo build`
/// inherits whatever instrumentation and target-dir locks the outer run
/// holds, and under coverage that turns a missing binary into a
/// many-minute rebuild that times the job out. The Makefile targets that
/// run this suite build the binary first and name it through
/// [`PRAXIS_AI_BIN_ENV`].
///
/// # Panics
///
/// Panics if [`PRAXIS_AI_BIN_ENV`] names a file that does not exist, or if
/// no binary is present at the resolved path.
pub fn praxis_ai_bin() -> PathBuf {
    if let Some(explicit) = std::env::var_os(PRAXIS_AI_BIN_ENV) {
        let path = PathBuf::from(explicit);
        assert!(
            path.is_file(),
            "{PRAXIS_AI_BIN_ENV} names {} but there is no such file",
            path.display()
        );
        return path;
    }

    let path = resolve_praxis_ai_bin_path();
    assert!(
        path.exists(),
        "no praxis-ai binary at {}; build it first (cargo build -p praxis-ai-proxy --bin praxis-ai) \
         or point {PRAXIS_AI_BIN_ENV} at one, as the make targets do",
        path.display()
    );
    path
}

/// The path cargo puts the `praxis-ai` binary at, without building it.
fn resolve_praxis_ai_bin_path() -> PathBuf {
    std::env::var_os("CARGO_BIN_EXE_praxis-ai").map_or_else(
        || {
            let target = std::env::var_os("CARGO_TARGET_DIR").map_or_else(
                || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target"),
                PathBuf::from,
            );
            let profile = std::env::var("PROFILE").unwrap_or_else(|_| "debug".into());
            target.join(profile).join("praxis-ai")
        },
        PathBuf::from,
    )
}

// -----------------------------------------------------------------------------
// Pipeline Building
// -----------------------------------------------------------------------------

/// Resolve a listener's filter chains into a [`FilterPipeline`].
///
/// Collects all [`FilterEntry`] items from the named chains
/// referenced by the listener, then builds the pipeline via
/// the provided registry.
///
/// [`FilterPipeline`]: praxis_filter::FilterPipeline
/// [`FilterEntry`]: praxis_core::config::FilterEntry
#[expect(
    clippy::too_many_lines,
    reason = "test pipeline mirrors server body caps and extension wiring"
)]
fn resolve_listener_pipeline(
    config: &Config,
    listener: &Listener,
    registry: &FilterRegistry,
    client: &praxis_core::subrequest::SubRequestClient,
    #[cfg(feature = "store")] store_registry: praxis_ai_apis::store::ResponseStoreRegistry,
) -> Arc<FilterPipeline> {
    // Mirror the server: fold each chain's inherited `conditions:` into its
    // filters before composition so chain-level gates apply to every filter in
    // the chain (chain gate AND filter gate). `as_slices()` borrows the expanded
    // entries for branch/outbound chain resolution; `for_listener()` concatenates
    // the listener's referenced chains with the same inherited conditions folded in.
    let expanded_chains = ExpandedFilterChains::new(&config.filter_chains);
    let chains = expanded_chains.as_slices();

    let mut entries = expanded_chains
        .for_listener(listener)
        .unwrap_or_else(|err| panic!("{err}"));

    // Inject the retained-payload budget caps into the expanded listener entries
    // and a per-listener owned copy of the expanded branch chains, so the
    // inherited chain conditions folded in by `ExpandedFilterChains` survive the
    // rewrite. `chains` shadows the borrowed expanded slices with the
    // budget-adjusted owned copies for this listener's build.
    #[cfg(feature = "openai-responses")]
    let mut owned_chains: HashMap<String, Vec<praxis_core::config::FilterEntry>> = chains
        .iter()
        .map(|(name, filters)| ((*name).to_owned(), filters.to_vec()))
        .collect();
    #[cfg(feature = "openai-responses")]
    let budget_policy = praxis_ai::prepare_agentic_budget_entries(&mut entries, &mut owned_chains)
        .unwrap_or_else(|error| panic!("invalid agentic budget pipeline: {error}"));
    #[cfg(feature = "openai-responses")]
    let chains: HashMap<&str, &[_]> = owned_chains
        .iter()
        .map(|(name, filters)| (name.as_str(), filters.as_slice()))
        .collect();

    #[cfg(feature = "complexity-policy")]
    praxis_ai::validate_complexity_policy_pipeline(&entries, &chains, &listener.name)
        .unwrap_or_else(|error| panic!("invalid complexity policy pipeline: {error}"));
    let mut pipeline = FilterPipeline::build_with_chains(
        &mut entries,
        registry,
        &chains,
        &config.insecure_options,
        &config.clusters,
    )
    .unwrap();
    pipeline.set_upgrade_policy(listener.upgrade_policy.clone());
    #[cfg(feature = "openai-responses")]
    let request_body_limit = praxis_ai::agentic_request_body_cap(config.body_limits.max_request_bytes, budget_policy);
    #[cfg(not(feature = "openai-responses"))]
    let request_body_limit = config.body_limits.max_request_bytes;
    let limits = BodyLimitsConfig {
        max_buffer_bytes: config.body_limits.max_buffer_bytes,
        max_request_bytes: request_body_limit,
        max_response_bytes: config.body_limits.max_response_bytes,
    };
    pipeline
        .configure_body_limits(&limits, config.insecure_options.allow_unbounded_body)
        .unwrap();
    pipeline.set_allow_private_upstreams(config.insecure_options.allow_private_upstreams);
    pipeline.set_subrequest_client(client.clone());
    // Mirror the server: propagate the private-upstream override into the
    // pipeline and its nested callout chains (e.g. `openai_file_resolve`'s
    // outbound chain) so their runtime SSRF checks read the configured value.
    pipeline.set_allow_private_upstreams(config.insecure_options.allow_private_upstreams);
    praxis_ai::install_pipeline_extensions(&mut pipeline, &praxis_ai::InFlightRegistry::new());
    #[cfg(feature = "openai-responses")]
    if let Some(policy) = budget_policy {
        pipeline.add_pipeline_extension(Box::new(policy));
    }
    // Share the registry the store provisioner populates, so store-filter
    // requests through the harness resolve a provisioned backend.
    #[cfg(feature = "store")]
    pipeline.add_pipeline_extension(Box::new(store_registry));
    pipeline.set_allow_private_upstreams(config.insecure_options.allow_private_upstreams);
    pipeline.apply_insecure_options(&config.insecure_options);
    Arc::new(pipeline)
}

/// Build the filter pipeline from the config using the
/// full AI registry (uses first listener). Resolves branch
/// chains via [`build_with_chains`].
///
/// # Panics
///
/// Panics if `config.listeners` is empty.
///
/// [`build_with_chains`]: FilterPipeline::build_with_chains
pub fn build_pipeline(config: &Config) -> FilterPipeline {
    let client = configured_subrequest_client(config);
    let registry = praxis_ai::build_full_registry(&client);
    let listener = config
        .listeners
        .first()
        .expect("config must have at least one listener");

    Arc::try_unwrap(resolve_listener_pipeline(
        config,
        listener,
        &registry,
        &client,
        #[cfg(feature = "store")]
        praxis_ai_apis::store::ResponseStoreRegistry::new(),
    ))
    .unwrap_or_else(|_| panic!("pipeline Arc should have single owner"))
}

// -----------------------------------------------------------------------------
// Proxy Guard
// -----------------------------------------------------------------------------

/// Signals a Pingora server to shut down when notified.
struct NotifyShutdownWatch {
    /// Fires when the corresponding [`ProxyGuard`] is dropped.
    notify: Arc<Notify>,
}

#[async_trait::async_trait]
impl ShutdownSignalWatch for NotifyShutdownWatch {
    async fn recv(&self) -> ShutdownSignal {
        self.notify.notified().await;
        ShutdownSignal::FastShutdown
    }
}

/// Maximum time to wait for the proxy server thread to join, and its
/// listener to close, on [`ProxyGuard`] shutdown before giving up.
///
/// [`ProxyGuard`]: ProxyGuard
const JOIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Interval between checks that the proxy server thread has exited.
const JOIN_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Deadline for a configured store to finish background provisioning before the
/// harness serves requests. Generous enough for a Postgres pool (and its TLS
/// handshake) to open under coverage instrumentation. A permanent provisioning
/// failure falls through so the test's own assertion reports it.
#[cfg(feature = "_store-backend")]
const STORE_READY_TIMEOUT: Duration = Duration::from_secs(30);

/// Interval between store-readiness polls.
#[cfg(feature = "_store-backend")]
const STORE_READY_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Harness store-provisioning readiness waiter.
///
/// Wraps the provisioning readiness handle under store features and is a no-op
/// otherwise, so the start helpers can await readiness unconditionally.
#[derive(Clone, Default)]
struct HarnessStoreReadiness {
    /// Readiness handle shared with the provisioning background service.
    #[cfg(feature = "_store-backend")]
    handle: Option<praxis_ai::store_provision::StoreReadinessHandle>,
}

impl HarnessStoreReadiness {
    /// Block until every configured store is provisioned, or the deadline
    /// elapses. Polls the shared readiness value to observe the provisioner
    /// without a timing assumption. A no-op when no store is configured.
    #[cfg_attr(
        not(feature = "_store-backend"),
        expect(
            clippy::unused_self,
            reason = "the feature-off waiter preserves the same readiness interface"
        )
    )]
    fn wait(&self) {
        #[cfg(feature = "_store-backend")]
        if let Some(handle) = &self.handle {
            use praxis_ai::store_provision::StoreReadiness;
            let deadline = Instant::now() + STORE_READY_TIMEOUT;
            while handle.current() != StoreReadiness::Ready && Instant::now() < deadline {
                std::thread::sleep(STORE_READY_POLL_INTERVAL);
            }
        }
    }
}

/// Failure to stop and join a proxy server thread within its
/// bounded shutdown deadline.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProxyShutdownError {
    /// The producer did not finish before the shutdown deadline.
    #[error("proxy shutdown timed out")]
    Timeout,
    /// The producer exited without sending its normal completion signal.
    #[error("proxy shutdown completion channel disconnected")]
    CompletionDisconnected,
    /// The producer thread panicked.
    #[error("proxy server thread panicked during shutdown")]
    ThreadPanicked,
    /// The producer exited but its listen address stayed bound.
    #[error("proxy listener still bound after the server thread exited")]
    ListenerStillBound,
}

/// RAII guard that shuts down a Pingora proxy server when
/// dropped. Returned by [`start_proxy_with_registry`] and
/// related helpers so that test threads do not leak.
pub struct ProxyGuard {
    /// The address the proxy is listening on.
    addr: String,
    /// Handle to the spawned server thread, joined on drop.
    handle: Option<JoinHandle<()>>,
    /// Fires the shutdown signal on drop.
    notify: Arc<Notify>,
    /// Reports that the server returned normally from its producer thread.
    completion: mpsc::Receiver<()>,
    /// Whether the normal completion signal has already been received.
    completion_observed: bool,
    /// Whether the completion sender disconnected without sending.
    completion_disconnected: bool,
    /// Maximum duration for one shutdown attempt.
    join_timeout: Duration,
    /// Store-provisioning readiness, awaited before the first request.
    store_readiness: HarnessStoreReadiness,
}

impl ProxyGuard {
    /// The proxy's listen address (e.g. `"127.0.0.1:12345"`).
    pub fn addr(&self) -> &str {
        &self.addr
    }

    /// Block until every configured store is provisioned, polling the shared
    /// readiness value. A no-op when no store is configured.
    pub fn wait_for_store_ready(&self) {
        self.store_readiness.wait();
    }

    /// Signal the proxy to stop and wait, within a bounded deadline,
    /// for its producer thread to exit and its listen address to be
    /// free again.
    ///
    /// A timeout retains the thread handle so a later call or the
    /// guard's drop fallback can make another bounded join attempt.
    ///
    /// # Errors
    ///
    /// Returns an error if the producer does not finish before the
    /// deadline, disconnects its completion channel, or panics, or if
    /// its listener is still bound when the deadline passes.
    pub fn shutdown(&mut self) -> Result<(), ProxyShutdownError> {
        let deadline = Instant::now() + self.join_timeout;
        self.notify.notify_one();

        if self.handle.is_none() {
            return Ok(());
        }

        self.observe_completion(deadline)?;
        self.join_producer(deadline)
    }

    /// Waits for the normal producer completion signal once.
    fn observe_completion(&mut self, deadline: Instant) -> Result<(), ProxyShutdownError> {
        if !self.completion_observed && !self.completion_disconnected {
            match self.completion.recv_timeout(remaining_until(deadline)) {
                Ok(()) => self.completion_observed = true,
                Err(mpsc::RecvTimeoutError::Timeout) => return Err(ProxyShutdownError::Timeout),
                Err(mpsc::RecvTimeoutError::Disconnected) => self.completion_disconnected = true,
            }
        }
        Ok(())
    }

    /// Polls for thread completion and listener release within the shared
    /// deadline, then joins the thread.
    fn join_producer(&mut self, deadline: Instant) -> Result<(), ProxyShutdownError> {
        while self.handle.as_ref().is_some_and(|handle| !handle.is_finished()) {
            let remaining = remaining_until(deadline);
            if remaining.is_zero() {
                return Err(if self.completion_disconnected {
                    ProxyShutdownError::CompletionDisconnected
                } else {
                    ProxyShutdownError::Timeout
                });
            }
            std::thread::sleep(JOIN_POLL_INTERVAL.min(remaining));
        }
        if self.handle.is_some() {
            self.await_listener_release(deadline)?;
        }

        let Some(handle) = self.handle.take() else {
            return Ok(());
        };
        if handle.join().is_err() {
            return Err(ProxyShutdownError::ThreadPanicked);
        }
        if self.completion_disconnected {
            return Err(ProxyShutdownError::CompletionDisconnected);
        }
        Ok(())
    }

    /// Polls until the proxy's listen address can be bound again.
    ///
    /// The producer exiting does not mean its listener is closed: on a fast
    /// shutdown Pingora stops the service runtimes without waiting for their
    /// worker threads, and those drop the accept loops, and with them the
    /// listening socket, after the producer has already returned. Only
    /// `AddrInUse` counts as still bound, so an address this probe cannot bind
    /// for other reasons never holds up shutdown.
    fn await_listener_release(&self, deadline: Instant) -> Result<(), ProxyShutdownError> {
        while TcpListener::bind(&self.addr).is_err_and(|error| error.kind() == ErrorKind::AddrInUse) {
            let remaining = remaining_until(deadline);
            if remaining.is_zero() {
                return Err(ProxyShutdownError::ListenerStillBound);
            }
            std::thread::sleep(JOIN_POLL_INTERVAL.min(remaining));
        }
        Ok(())
    }
}

/// Return the time remaining before `deadline` without underflow.
fn remaining_until(deadline: Instant) -> Duration {
    deadline.saturating_duration_since(Instant::now())
}

/// Builds a producer that cannot complete until the test releases it.
#[cfg(test)]
pub(crate) fn blocked_proxy_guard_for_test(join_timeout: Duration) -> (ProxyGuard, mpsc::Sender<()>) {
    let (release_tx, release_rx) = mpsc::channel();
    let (completion_tx, completion) = mpsc::sync_channel(1);
    let handle = std::thread::spawn(move || {
        release_rx.recv().expect("test should release blocked producer");
        let _sent = completion_tx.send(());
    });
    let guard = ProxyGuard {
        addr: "127.0.0.1:0".to_owned(),
        handle: Some(handle),
        notify: Arc::new(Notify::new()),
        completion,
        completion_observed: false,
        completion_disconnected: false,
        join_timeout,
        store_readiness: HarnessStoreReadiness::default(),
    };
    (guard, release_tx)
}

impl fmt::Display for ProxyGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.addr)
    }
}

impl Drop for ProxyGuard {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            tracing::warn!(
                addr = %self.addr,
                error = %error,
                timeout_secs = self.join_timeout.as_secs_f64(),
                "server thread did not shut down cleanly",
            );
        }
    }
}

/// Build a Pingora [`Server`] configured with all listeners
/// and the optional admin endpoint.
///
/// [`Server`]: pingora_core::server::Server
#[expect(
    clippy::too_many_lines,
    reason = "listener wiring and optional store provisioning mirror boot_server"
)]
fn build_pingora_server(
    config: &Config,
    registry: &FilterRegistry,
    client: &praxis_core::subrequest::SubRequestClient,
) -> (pingora_core::server::Server, HarnessStoreReadiness) {
    use praxis_protocol::http::pingora::health;

    // Mirror production's split admin API and health/metrics listeners. Install
    // the recorder before building pipelines so startup instrumentation is kept.
    let prometheus_recorder = (config.admin.address.is_some() || config.admin.metrics_address.is_some())
        .then(health::install_prometheus_admin_recorder);
    let mut server = praxis_core::server::build_http_server(config.shutdown_timeout_secs, &RuntimeOptions::default());

    // Provision the response store on this server's runtime, mirroring boot_server:
    // build the per-listener registries plus the background service, install the
    // shared registries into the pipelines, and register the service so
    // store-filter requests through the harness resolve a provisioned backend.
    #[cfg(feature = "_store-backend")]
    let (store_registries, store_service, _store_reload, store_readiness) =
        praxis_ai::store_provision::build_store_wiring(config).expect("harness store config should be valid");
    #[cfg(all(feature = "store", not(feature = "_store-backend")))]
    let store_registries: HashMap<String, praxis_ai_apis::store::ResponseStoreRegistry> = HashMap::new();

    #[cfg(feature = "_store-backend")]
    let readiness = HarnessStoreReadiness {
        handle: Some(store_readiness),
    };
    #[cfg(not(feature = "_store-backend"))]
    let readiness = HarnessStoreReadiness::default();

    let mut cert_shutdowns = Vec::new();
    for listener in &config.listeners {
        #[cfg(feature = "store")]
        let store_registry = store_registries.get(&listener.name).cloned().unwrap_or_default();
        let pipeline = Arc::new(ArcSwap::from(resolve_listener_pipeline(
            config,
            listener,
            registry,
            client,
            #[cfg(feature = "store")]
            store_registry,
        )));
        load_http_handler(&mut server, listener, pipeline, &mut cert_shutdowns).unwrap();
    }
    drop(cert_shutdowns);

    if let Some(admin_addr) = &config.admin.address {
        health::add_admin_api_to_pingora_server(
            &mut server,
            admin_addr,
            health::AdminEndpointOptions {
                verbose: config.admin.verbose,
                ..Default::default()
            },
        );
    }

    if let Some(recorder) = prometheus_recorder {
        health::add_prometheus_upkeep_to_pingora_server(&mut server, recorder);
        // Mirror boot_server: seed after the recorder is installed so zero
        // attempt series appear before any NeMo traffic.
        praxis_ai::seed_guardrail_callout_metrics();
    }

    if let Some(metrics_addr) = &config.admin.metrics_address {
        health::add_health_endpoint_to_pingora_server_with_pipelines(
            &mut server,
            metrics_addr,
            None,
            config.admin.verbose,
            None,
        );
    }

    #[cfg(feature = "_store-backend")]
    server.add_service(pingora_core::services::background::background_service(
        "store-provision",
        store_service,
    ));

    (server, readiness)
}

/// Build a [`ProxyGuard`] by spawning a Pingora server that
/// shuts down when the guard is dropped.
fn spawn_proxy_server(
    config: &Config,
    registry: &FilterRegistry,
    client: &praxis_core::subrequest::SubRequestClient,
) -> ProxyGuard {
    let addr = config
        .listeners
        .first()
        .expect("config must have at least one listener")
        .address
        .clone();
    let (server, store_readiness) = build_pingora_server(config, registry, client);

    let notify = Arc::new(Notify::new());
    let watch_notify = Arc::clone(&notify);
    let (completion_tx, completion) = mpsc::sync_channel(1);

    let handle = std::thread::spawn(move || {
        server.run(RunArgs {
            shutdown_signal: Box::new(NotifyShutdownWatch { notify: watch_notify }),
        });
        let _sent = completion_tx.send(());
    });

    ProxyGuard {
        addr,
        handle: Some(handle),
        notify,
        completion,
        completion_observed: false,
        completion_disconnected: false,
        join_timeout: JOIN_TIMEOUT,
        store_readiness,
    }
}

// -----------------------------------------------------------------------------
// Proxy Startup
// -----------------------------------------------------------------------------

/// Start the proxy server in a background thread.
///
/// Returns a [`ProxyGuard`] that shuts down the server when
/// dropped. Use [`ProxyGuard::addr()`] to obtain the listen
/// address.
///
/// # Panics
///
/// Panics if `config.listeners` is empty.
pub fn start_proxy(config: &Config) -> ProxyGuard {
    let client = configured_subrequest_client(config);
    let registry = praxis_ai::build_full_registry(&client);
    let guard = spawn_proxy_server(config, &registry, &client);
    // TCP-only readiness: the listener pipeline is built before `server.run`,
    // so an accepted connection means the pipeline is installed. An HTTP probe
    // would send a `GET /` that the operation-aware classifier releases to the
    // backend, polluting request-count assertions, so avoid issuing one.
    crate::net::wait::wait_for_tcp(&guard.addr);
    guard.wait_for_store_ready();
    guard
}

/// Start the proxy server without issuing an HTTP readiness request.
///
/// Returns a [`ProxyGuard`] immediately after spawning the server thread. The
/// caller must perform a readiness check appropriate for its trust boundary.
///
/// # Panics
///
/// Panics if `config.listeners` is empty.
pub fn start_proxy_no_wait(config: &Config) -> ProxyGuard {
    let client = configured_subrequest_client(config);
    let registry = praxis_ai::build_full_registry(&client);
    spawn_proxy_server(config, &registry, &client)
}

/// Start the proxy with a custom filter registry.
///
/// Returns a [`ProxyGuard`] that shuts down the server when
/// dropped.
///
/// # Panics
///
/// Panics if `config.listeners` is empty.
pub fn start_proxy_with_registry(config: &Config, registry: &FilterRegistry) -> ProxyGuard {
    let client = configured_subrequest_client(config);
    let guard = spawn_proxy_server(config, registry, &client);
    // TCP-only readiness; see `start_proxy` for why no HTTP probe is issued.
    crate::net::wait::wait_for_tcp(&guard.addr);
    guard.wait_for_store_ready();
    guard
}

/// Start a full proxy server (HTTP + TCP protocols) in a background thread.
pub fn start_full_proxy(config: Config) {
    let mut config = config;
    crate::allow_root_on_config(&mut config);
    std::thread::spawn(move || {
        praxis_ai::run_server(config, None);
    });
}

// -----------------------------------------------------------------------------
// Reloadable Proxy Guard
// -----------------------------------------------------------------------------

/// RAII guard for a proxy server with hot reload enabled.
///
/// Holds the temp config file so the watcher can detect
/// changes. The server thread runs until the process exits
/// (no clean shutdown; tests rely on process teardown).
pub struct ReloadableProxyGuard {
    /// The address the proxy is listening on.
    addr: String,

    /// Path to the config file (for mutation by tests).
    config_path: PathBuf,

    /// Keeps the temp file alive for the server's lifetime.
    _temp_file: tempfile::NamedTempFile,
}

impl ReloadableProxyGuard {
    /// The proxy's listen address.
    pub fn addr(&self) -> &str {
        &self.addr
    }

    /// Path to the config file for in-test mutation.
    pub fn config_path(&self) -> &std::path::Path {
        &self.config_path
    }

    /// Rewrite the config file with new YAML content.
    ///
    /// Injects `allow_root` when the harness is root so a reload cannot put
    /// an unpatched config back on disk under UID 0.
    ///
    /// # Panics
    ///
    /// Panics if the file cannot be written.
    pub fn write_config(&self, yaml: &str) {
        let yaml = crate::allow_root_for_test_harness(yaml);
        std::fs::write(&self.config_path, yaml.as_ref()).expect("failed to write config file");
    }

    /// Rewrite config and allow a fixed settling interval for the watcher.
    /// This does not acknowledge a generation swap; callers must wait for their
    /// expected observable behavior when reload completion matters.
    pub fn reload(&self, yaml: &str) {
        self.write_config(yaml);
        std::thread::sleep(RELOAD_SETTLE);
    }
}

/// Time to wait after writing a config file for the watcher
/// to debounce (500ms) and start applying the reload; not a completion signal.
const RELOAD_SETTLE: Duration = Duration::from_millis(1500);

/// Start a proxy with hot reload enabled by writing config
/// to a temp file and passing the path to the server.
///
/// Returns a guard with the listen address and config path.
/// Use [`ReloadableProxyGuard::write_config`] to mutate the config, then wait
/// for the expected observable behavior. `reload` only adds a fixed settling delay.
///
/// # Panics
///
/// Panics if the config cannot be parsed or the server fails
/// to start.
///
/// [`ReloadableProxyGuard::reload`]: ReloadableProxyGuard::reload
pub fn start_reloadable_proxy(yaml: &str) -> ReloadableProxyGuard {
    let yaml = crate::allow_root_for_test_harness(yaml);
    let config = Config::from_yaml(yaml.as_ref()).expect("test config should parse");
    let addr = config
        .listeners
        .first()
        .expect("config must have at least one listener")
        .address
        .clone();

    let mut temp_file = tempfile::NamedTempFile::new().expect("failed to create temp config file");
    std::io::Write::write_all(&mut temp_file, yaml.as_bytes()).expect("failed to write temp config");
    let config_path = temp_file.path().to_path_buf();

    let path_for_server = config_path.clone();
    std::thread::spawn(move || {
        praxis_ai::run_server(config, Some(path_for_server));
    });

    crate::net::wait::wait_for_http(&addr);

    ReloadableProxyGuard {
        addr,
        config_path,
        _temp_file: temp_file,
    }
}

/// Start an HTTP proxy with a TLS listener, waiting for HTTPS readiness before returning.
///
/// Uses the same server construction as [`start_proxy`] but
/// waits for TLS readiness instead of plain HTTP readiness.
///
/// Returns a [`ProxyGuard`] that shuts down the server when
/// dropped.
///
/// # Panics
///
/// Panics if `config.listeners` is empty.
pub fn start_tls_proxy(config: &Config, client_config: &Arc<rustls::ClientConfig>) -> ProxyGuard {
    let client = configured_subrequest_client(config);
    let registry = praxis_ai::build_full_registry(&client);
    let guard = spawn_proxy_server(config, &registry, &client);
    crate::net::tls::wait_for_https(&guard.addr, client_config);
    guard.wait_for_store_ready();
    guard
}

/// Start an HTTP proxy with a TLS listener without waiting for readiness.
///
/// Returns a [`ProxyGuard`] that shuts down the server when
/// dropped. The caller must wait for the proxy to become ready
/// using an appropriate readiness check.
///
/// # Panics
///
/// Panics if `config.listeners` is empty.
pub fn start_tls_proxy_no_wait(config: &Config) -> ProxyGuard {
    let client = configured_subrequest_client(config);
    let registry = praxis_ai::build_full_registry(&client);
    spawn_proxy_server(config, &registry, &client)
}

// -----------------------------------------------------------------------------
// YAML Config Test Utilities
// -----------------------------------------------------------------------------

/// Filter chain YAML: one listener, catch-all route, one backend.
pub fn simple_proxy_yaml(proxy_port: u16, backend_port: u16) -> String {
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: "backend"
      - filter: load_balancer
        clusters:
          - name: "backend"
            endpoints:
              - "127.0.0.1:{backend_port}"
insecure_options:
  allow_private_endpoints: true
"#
    )
}

/// Filter chain YAML: one listener, a custom filter first,
/// then router + `load_balancer`.
pub fn custom_filter_yaml(proxy_port: u16, backend_port: u16, filter_name: &str) -> String {
    format!(
        r#"
listeners:
  - name: default
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: {filter_name}
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: "backend"
      - filter: load_balancer
        clusters:
          - name: "backend"
            endpoints:
              - "127.0.0.1:{backend_port}"
insecure_options:
  allow_private_endpoints: true
"#
    )
}

// -----------------------------------------------------------------------------
// Registry Test Utilities
// -----------------------------------------------------------------------------

/// Build a [`FilterRegistry`] with the full AI registry plus
/// one custom test filter.
///
/// # Panics
///
/// Panics if the filter name conflicts with a builtin.
///
/// [`FilterRegistry`]: praxis_filter::FilterRegistry
pub fn registry_with(name: &str, make: fn() -> Box<dyn HttpFilter>) -> FilterRegistry {
    let mut registry = praxis_ai::build_full_registry(&test_subrequest_client());
    registry
        .register(name, FilterFactory::Http(Arc::new(move |_| Ok(make()))))
        .expect("duplicate filter name in test registry");
    registry
}

#[cfg(test)]
mod tests {
    use std::{
        net::TcpListener,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread::JoinHandle,
        time::Duration,
    };

    use praxis_core::config::Config;
    use tokio::sync::Notify;

    use super::{ProxyGuard, ProxyShutdownError, simple_proxy_yaml, start_proxy};
    use crate::{free_port_guard, http_get};

    #[test]
    fn max_buffer_bytes_rejects_oversized_buffered_requests() {
        let proxy_port = free_port_guard().release();
        let backend = crate::Backend::fixed("ok").start_with_shutdown();
        let mut config =
            Config::from_yaml(&simple_proxy_yaml(proxy_port, backend.port())).expect("test config should parse");
        config.body_limits.max_buffer_bytes = 64.try_into().expect("buffer cap should be valid");
        config.body_limits.max_request_bytes = None;
        config.insecure_options.allow_unbounded_body = true;
        config.filter_chains[0].filters.insert(
            0,
            serde_yaml::from_str("filter: json_body\nrequest_remove: [/secret]")
                .expect("buffering filter should parse"),
        );
        let _proxy = start_proxy(&config);
        let address = format!("127.0.0.1:{proxy_port}");
        assert_eq!(crate::http_post(&address, "/", r#"{"secret":"small"}"#).0, 200);
        let oversized = format!(r#"{{"secret":"{}"}}"#, "x".repeat(128));
        assert_eq!(
            crate::http_post(&address, "/", &oversized).0,
            413,
            "the buffering cap must reject oversized bodies without a transfer ceiling"
        );
    }

    #[test]
    fn metrics_listener_records_counters_without_admin_api() {
        let proxy_port = free_port_guard().release();
        let backend_port = free_port_guard().release();
        let metrics_address = format!("127.0.0.1:{}", free_port_guard().release());
        let mut config =
            Config::from_yaml(&simple_proxy_yaml(proxy_port, backend_port)).expect("test proxy config should parse");
        config.admin.metrics_address = Some(metrics_address.clone());
        let _proxy = start_proxy(&config);

        metrics::counter!("praxis_test_harness_metrics_total", "listener" => "metrics_only").increment(1);
        let (status, body) = http_get(&metrics_address, "/metrics", None);
        assert_eq!(status, 200, "metrics-only config must expose /metrics: {body}");
        assert!(
            body.contains("praxis_test_harness_metrics_total{listener=\"metrics_only\"} 1"),
            "the harness must install a recorder before counters are emitted: {body}"
        );
        assert_eq!(http_get(&metrics_address, "/healthy", None).0, 200);
        assert_eq!(http_get(&metrics_address, "/ready", None).0, 200);
    }

    #[test]
    fn admin_and_metrics_listeners_serve_separate_routes() {
        let proxy_port = free_port_guard().release();
        let backend_port = free_port_guard().release();
        let admin_address = format!("127.0.0.1:{}", free_port_guard().release());
        let metrics_address = format!("127.0.0.1:{}", free_port_guard().release());
        let mut config =
            Config::from_yaml(&simple_proxy_yaml(proxy_port, backend_port)).expect("test proxy config should parse");
        config.admin.address = Some(admin_address.clone());
        config.admin.metrics_address = Some(metrics_address.clone());
        let _proxy = start_proxy(&config);

        for path in ["/metrics", "/healthy", "/ready"] {
            assert_eq!(
                http_get(&admin_address, path, None).0,
                404,
                "{path} belongs on the metrics listener"
            );
            assert_eq!(http_get(&metrics_address, path, None).0, 200);
        }
    }

    #[test]
    fn explicit_shutdown_joins_real_proxy_and_releases_listener() {
        let proxy_port = free_port_guard().release();
        let backend_port = free_port_guard().release();
        let config =
            Config::from_yaml(&simple_proxy_yaml(proxy_port, backend_port)).expect("test proxy config should parse");
        let mut proxy = start_proxy(&config);

        proxy
            .shutdown()
            .expect("explicit shutdown should join the proxy thread");

        let rebound = TcpListener::bind(("127.0.0.1", proxy_port))
            .expect("joined proxy must release its listener before success");
        assert_eq!(rebound.local_addr().unwrap().port(), proxy_port);
        proxy
            .shutdown()
            .expect("explicit shutdown should be idempotent after join");
    }

    #[test]
    fn drop_fallback_joins_real_proxy_and_releases_listener() {
        let proxy_port = free_port_guard().release();
        let backend_port = free_port_guard().release();
        let config =
            Config::from_yaml(&simple_proxy_yaml(proxy_port, backend_port)).expect("test proxy config should parse");
        let proxy = start_proxy(&config);

        drop(proxy);

        let rebound = TcpListener::bind(("127.0.0.1", proxy_port))
            .expect("drop fallback must release its listener before returning");
        assert_eq!(rebound.local_addr().unwrap().port(), proxy_port);
    }

    #[test]
    fn explicit_shutdown_timeout_never_reports_an_unjoined_thread_as_success() {
        let exited = Arc::new(AtomicBool::new(false));
        let thread_exited = Arc::clone(&exited);
        let (release_tx, release_rx) = mpsc::channel();
        let (completion_tx, completion_rx) = mpsc::sync_channel(1);
        let handle = std::thread::spawn(move || {
            release_rx.recv().expect("test should release blocked producer");
            thread_exited.store(true, Ordering::Release);
            let _sent = completion_tx.send(());
        });
        let mut proxy = test_proxy_guard(handle, completion_rx, Duration::from_millis(20));

        let error = proxy.shutdown().expect_err("blocked producer must time out");

        assert_eq!(error, ProxyShutdownError::Timeout);
        assert!(
            !exited.load(Ordering::Acquire),
            "timeout must not claim the thread joined"
        );
        release_tx.send(()).unwrap();
        proxy
            .shutdown()
            .expect("a later bounded retry should join after release");
        assert!(exited.load(Ordering::Acquire));
    }

    #[test]
    fn explicit_shutdown_reports_completion_disconnect() {
        let (completion_tx, completion_rx) = mpsc::sync_channel(1);
        drop(completion_tx);
        let handle = std::thread::spawn(|| {});
        let mut proxy = test_proxy_guard(handle, completion_rx, Duration::from_secs(1));

        let error = proxy
            .shutdown()
            .expect_err("missing completion signal must be an error");

        assert_eq!(error, ProxyShutdownError::CompletionDisconnected);
    }

    #[test]
    fn explicit_shutdown_reports_producer_panic() {
        let (completion_tx, completion_rx) = mpsc::sync_channel(1);
        let handle = std::thread::spawn(move || {
            let _completion_tx = completion_tx;
            panic!("injected proxy thread panic");
        });
        let mut proxy = test_proxy_guard(handle, completion_rx, Duration::from_secs(1));

        let error = proxy.shutdown().expect_err("producer panic must be an error");

        assert_eq!(error, ProxyShutdownError::ThreadPanicked);
    }

    #[test]
    fn explicit_shutdown_reports_a_lingering_listener_then_retries() {
        let lingering = TcpListener::bind("127.0.0.1:0").expect("lingering listener should bind");
        let addr = lingering
            .local_addr()
            .expect("lingering listener should have an address");
        let (completion_tx, completion_rx) = mpsc::sync_channel(1);
        let handle = std::thread::spawn(move || {
            let _sent = completion_tx.send(());
        });
        let mut proxy = test_proxy_guard(handle, completion_rx, Duration::from_millis(100));
        proxy.addr = addr.to_string();

        let error = proxy
            .shutdown()
            .expect_err("a still-bound listener must not report success");
        assert_eq!(error, ProxyShutdownError::ListenerStillBound);

        drop(lingering);
        proxy
            .shutdown()
            .expect("a retry should succeed once the listener is released");
    }

    fn test_proxy_guard(handle: JoinHandle<()>, completion: mpsc::Receiver<()>, join_timeout: Duration) -> ProxyGuard {
        ProxyGuard {
            addr: "127.0.0.1:0".to_owned(),
            handle: Some(handle),
            notify: Arc::new(Notify::new()),
            completion,
            completion_observed: false,
            completion_disconnected: false,
            join_timeout,
            store_readiness: super::HarnessStoreReadiness::default(),
        }
    }
}
