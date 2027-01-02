// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024 Praxis Contributors

//! File watcher for hot config reload.
//!
//! Monitors the config file for changes, debounces filesystem
//! events, and triggers [`reload_pipelines`] on each valid change.
//!
//! [`reload_pipelines`]: crate::reload::reload_pipelines

use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};

use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher as _};
use pingora_core::{server::ShutdownWatch, services::background::BackgroundService};
use praxis_core::{
    config::Config,
    server::{LifecycleHandle, LifecyclePhase},
};
use praxis_filter::FilterRegistry;
use praxis_protocol::{ListenerPipelines, http::pingora::health::ListenerMetaStore};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{error, info};

use crate::reload::reload_pipelines;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Debounce window for filesystem events.
const DEBOUNCE_MS: u64 = 500;

/// Test-only startup wait for the background notify watcher.
#[cfg(test)]
const WATCHER_STARTUP_MS: u64 = 750;

// -----------------------------------------------------------------------------
// WatcherParams
// -----------------------------------------------------------------------------

/// Bundled parameters for the config file watcher.
pub(crate) struct WatcherParams {
    /// Path to the config file to watch.
    pub(crate) config_path: PathBuf,

    /// Mounted release shared by the live and candidate classifier pipelines.
    pub(crate) modelcar: crate::modelcar_deployment::ModelCarDeployment,

    /// Health check shutdown token, swapped on each reload.
    pub(crate) health_shutdown: Arc<Mutex<CancellationToken>>,

    /// Initial config for diffing against reloaded versions.
    pub(crate) initial_config: Config,

    /// KV store registry, preserved across reloads.
    pub(crate) kv_stores: praxis_core::kv::KvStoreRegistry,

    /// In-flight per-model request tracker, preserved across reloads so a
    /// reload does not reset counts for requests the old pipeline still has
    /// in flight.
    pub(crate) inflight_registry: praxis_ai_filters::InFlightRegistry,

    /// Live pipeline storage, swapped atomically on reload.
    pub(crate) pipelines: Arc<ListenerPipelines>,

    /// Current bound listeners used by the admin health service.
    pub(crate) listener_meta: ListenerMetaStore,

    /// Filter registry for building new pipelines.
    pub(crate) registry: Arc<FilterRegistry>,

    /// Token for clean watcher shutdown.
    pub(crate) shutdown: CancellationToken,

    /// Server phase used to prevent publication after drain begins.
    pub(crate) lifecycle: LifecycleHandle,

    /// Shared sub-request client, preserved across reloads.
    pub(crate) subrequest_client: praxis_core::subrequest::SubRequestClient,

    /// Handle that provisions replacement store generations on the serving
    /// runtime before a reload swaps pipelines.
    pub(crate) store_reload: crate::StoreReloadHandle,

    /// Shared cluster-health registry, updated on reload so the readiness
    /// endpoint reads current health rather than the startup snapshot.
    pub(crate) health_slot: crate::SharedHealthRegistry,
}

// -----------------------------------------------------------------------------
// Watcher
// -----------------------------------------------------------------------------

/// Cancel the watcher from the serving runtime even during a candidate build.
pub(crate) struct WatcherDrain {
    /// The server lifecycle that also drives gateway readiness.
    lifecycle: LifecycleHandle,
    /// The reload cancellation token.
    shutdown: CancellationToken,
}

impl WatcherDrain {
    /// Connect the watcher's cancellation to this server.
    pub(crate) fn new(lifecycle: LifecycleHandle, shutdown: CancellationToken) -> Self {
        Self { lifecycle, shutdown }
    }
}

#[async_trait::async_trait]
impl BackgroundService for WatcherDrain {
    async fn start(&self, mut shutdown: ShutdownWatch) {
        let mut phases = self.lifecycle.subscribe();
        tokio::select! {
            _ = phases.wait_for(|phase| matches!(phase, LifecyclePhase::Draining | LifecyclePhase::Stopped)) => {}
            _ = shutdown.wait_for(|stopping| *stopping) => { self.lifecycle.begin_drain(); }
        }
        self.shutdown.cancel();
    }
}

/// Spawn a background thread that watches the config file and
/// triggers pipeline reloads on changes.
///
/// The thread runs until the `shutdown` token is cancelled or
/// the process exits.
///
/// # Panics
///
/// Panics if the tokio runtime cannot be created.
#[expect(clippy::expect_used, reason = "fatal if tokio runtime cannot start")]
pub(crate) fn spawn_config_watcher(params: WatcherParams) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("config watcher tokio runtime");
        rt.block_on(watch_loop(params));
    })
}

/// Core watch loop: set up the notify watcher, debounce events,
/// and trigger reloads.
async fn watch_loop(params: WatcherParams) {
    let (tx, mut rx) = mpsc::channel::<()>(16);

    let watch_dir = watch_dir_for_path(&params.config_path);

    let _watcher = match setup_watcher(tx, &watch_dir, &params.config_path) {
        Ok(w) => w,
        Err(e) => {
            error!(error = %e, "failed to start config file watcher");
            return;
        },
    };

    info!(path = %params.config_path.display(), "config file watcher started");
    run_event_loop(&mut rx, &params).await;
}

/// Process filesystem events until shutdown is requested.
async fn run_event_loop(rx: &mut mpsc::Receiver<()>, params: &WatcherParams) {
    let mut current_config = params.initial_config.clone();
    while !params.shutdown.is_cancelled() {
        tokio::select! {
            Some(()) = rx.recv() => {
                tracing::debug!(debounce_ms = DEBOUNCE_MS, "config file change detected, debouncing");
                if params.shutdown.run_until_cancelled(drain_and_debounce(rx)).await.is_none() {
                    break;
                }
                handle_reload(params, &mut current_config);
            }
            () = params.shutdown.cancelled() => break,
        }
    }
    info!("config file watcher shutting down");
}

/// Read and parse the candidate configuration.
fn read_candidate(config_path: &PathBuf) -> Option<Config> {
    let content = match std::fs::read_to_string(config_path) {
        Ok(c) => c,
        Err(e) => {
            error!(
                path = %config_path.display(),
                error = %e,
                "failed to read config file for reload"
            );
            return None;
        },
    };

    match Config::from_yaml(&content) {
        Ok(c) => Some(c),
        Err(e) => {
            error!(
                path = %config_path.display(),
                error = %e,
                "config reload failed: invalid config"
            );
            None
        },
    }
}

/// Read the config file, parse it, and attempt a reload.
fn handle_reload(params: &WatcherParams, current_config: &mut Config) {
    let Some(new_config) = read_candidate(&params.config_path) else {
        return;
    };
    if let Err(error) = params.modelcar.validate_reload(&new_config, &params.pipelines) {
        error!(%error, "config reload failed: incompatible ModelCar deployment");
        return;
    }

    match reload_pipelines(
        &new_config,
        current_config,
        &params.registry,
        &params.pipelines,
        &params.health_shutdown,
        &params.kv_stores,
        &params.inflight_registry,
        &params.subrequest_client,
        &params.store_reload,
        &params.health_slot,
        &params.lifecycle,
        &params.listener_meta,
    ) {
        Ok(()) => *current_config = new_config,
        Err(e) => {
            error!(error = %e, "config reload failed");
        },
    }
}

/// Set up a [`RecommendedWatcher`] that sends to the given channel
/// on relevant filesystem events for the config file.
///
/// [`RecommendedWatcher`]: notify::RecommendedWatcher
fn setup_watcher(
    tx: mpsc::Sender<()>,
    watch_dir: &std::path::Path,
    config_path: &std::path::Path,
) -> Result<RecommendedWatcher, notify::Error> {
    let config_path = config_path.to_path_buf();
    let mut watcher = notify::recommended_watcher(move |res: Result<notify::Event, notify::Error>| match res {
        Ok(event) if should_trigger(&event, &config_path) && tx.try_send(()).is_err() => {
            tracing::trace!("config watcher channel full, event coalesced by debounce");
        },
        Err(e) => {
            tracing::warn!(error = %e, "config file watcher error");
        },
        _ => {},
    })?;

    watcher.watch(watch_dir, RecursiveMode::NonRecursive)?;
    Ok(watcher)
}

/// Drain pending events and sleep for the debounce window.
async fn drain_and_debounce(rx: &mut mpsc::Receiver<()>) {
    tokio::time::sleep(Duration::from_millis(DEBOUNCE_MS)).await;
    while rx.try_recv().is_ok() {}
}

/// Whether a notify event should trigger a reload.
///
/// The watch covers the config's whole directory, so only events naming the
/// config file count. A symlinked config (such as a Kubernetes `ConfigMap`
/// mount) changes by swapping links with unpredictable names, so every event
/// counts while the config path is a symlink; this is checked per event because
/// the config can become a symlink after startup. A rescan carries no paths and
/// may hide a config edit, so it always counts.
fn should_trigger(event: &notify::Event, config_path: &std::path::Path) -> bool {
    let config_name = config_path.file_name();
    event.need_rescan()
        || (is_relevant_event(event.kind)
            && (event.paths.iter().any(|path| path.file_name() == config_name)
                || config_path.symlink_metadata().is_ok_and(|meta| meta.is_symlink())))
}

/// Whether a notify event kind is relevant for config reload.
fn is_relevant_event(kind: EventKind) -> bool {
    matches!(kind, EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_))
}

/// Resolve the directory to watch for a given config path.
///
/// Falls back to `.` when the path has no non-empty parent, covering
/// bare filenames like `praxis.yaml` where [`std::path::Path::parent`] returns
/// `Some("")` rather than `None`.
fn watch_dir_for_path(path: &std::path::Path) -> PathBuf {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."))
        .to_path_buf()
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::unwrap_used,
    reason = "tests"
)]
mod tests {
    use praxis_protocol::http::health::listener_meta_from_config;

    use super::*;
    use crate::modelcar_deployment::ModelCarDeployment;

    #[test]
    fn is_relevant_event_create() {
        assert!(
            is_relevant_event(EventKind::Create(notify::event::CreateKind::File)),
            "Create events should be relevant"
        );
    }

    #[test]
    fn is_relevant_event_modify() {
        assert!(
            is_relevant_event(EventKind::Modify(notify::event::ModifyKind::Data(
                notify::event::DataChange::Content
            ))),
            "Modify events should be relevant"
        );
    }

    #[test]
    fn is_relevant_event_access_not_relevant() {
        assert!(
            !is_relevant_event(EventKind::Access(notify::event::AccessKind::Read)),
            "Access events should not be relevant"
        );
    }

    #[test]
    fn is_relevant_event_remove() {
        assert!(
            is_relevant_event(EventKind::Remove(notify::event::RemoveKind::File)),
            "remove events should be relevant"
        );
    }

    #[cfg(unix)]
    #[test]
    fn should_trigger_only_for_config_file() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("praxis.yaml");
        let config = modify_event(config_path.clone());
        let unrelated = modify_event(dir.path().join("praxis.log"));
        assert!(should_trigger(&config, &config_path), "config edits should trigger");
        assert!(
            !should_trigger(&unrelated, &config_path),
            "other files in the directory should not trigger"
        );

        std::os::unix::fs::symlink("praxis.log", &config_path).unwrap();
        assert!(
            should_trigger(&unrelated, &config_path),
            "a config that became a symlink should accept every event"
        );
    }

    #[test]
    fn should_trigger_on_rescan() {
        let event = notify::Event::new(EventKind::Other).set_flag(notify::event::Flag::Rescan);
        assert!(
            should_trigger(&event, std::path::Path::new("praxis.yaml")),
            "a rescan may hide a config edit"
        );
    }

    #[test]
    fn watcher_exits_on_cancellation() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("praxis.yaml");
        std::fs::write(&config_path, VALID_YAML).unwrap();

        let config = Config::from_yaml(VALID_YAML).unwrap();
        let registry = Arc::new(FilterRegistry::with_builtins());
        let health_registry = Arc::new(std::collections::HashMap::new());
        let kv_stores = praxis_core::kv::KvStoreRegistry::new();
        let pipelines = Arc::new(
            crate::pipelines::resolve_pipelines(
                &config,
                &registry,
                &health_registry,
                &kv_stores,
                &empty_inflight_registry(),
                &test_client(),
            )
            .unwrap(),
        );
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let shutdown = CancellationToken::new();

        let handle = spawn_config_watcher(WatcherParams {
            config_path,
            modelcar: ModelCarDeployment::default(),
            health_shutdown,
            listener_meta: praxis_protocol::http::pingora::health::new_listener_meta_store(listener_meta_from_config(
                &config,
            )),
            initial_config: config,
            kv_stores: praxis_core::kv::KvStoreRegistry::new(),
            inflight_registry: empty_inflight_registry(),
            pipelines,
            registry,
            shutdown: shutdown.clone(),
            lifecycle: LifecycleHandle::new(),
            subrequest_client: test_client(),
            store_reload: crate::StoreReloadHandle::default(),
            health_slot: crate::SharedHealthRegistry::default(),
        });

        std::thread::sleep(Duration::from_millis(100));
        shutdown.cancel();
        let result = handle.join();
        assert!(result.is_ok(), "watcher thread should exit cleanly on cancel");
    }

    #[cfg(feature = "llmd-ext-proc")]
    #[tokio::test]
    async fn reload_enables_endpoint_picker_without_work_stealing() {
        const STARTUP: &str = r#"
runtime:
  work_stealing: false
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: static_response
        status: 200
"#;
        const ENABLES_ENDPOINT_PICKER: &str = r#"
runtime:
  work_stealing: false
clusters: [{name: picker, endpoints: ['picker.example:50051'], http: {version: h2}}]
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: ext_proc
        cluster: picker
        endpoint_picker_protocol: true
        processing_mode:
          request_body_mode: full_duplex_streamed
          response_header_mode: send
          response_body_mode: full_duplex_streamed
      - filter: static_response
        status: 200
"#;
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("praxis.yaml");

        let startup = Config::from_yaml(STARTUP).unwrap();
        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let kv_stores = praxis_core::kv::KvStoreRegistry::new();
        let pipelines = crate::pipelines::resolve_pipelines(
            &startup,
            &registry,
            &Arc::new(std::collections::HashMap::new()),
            &kv_stores,
            &empty_inflight_registry(),
            &client,
        )
        .unwrap();
        let old_ptr = Arc::as_ptr(&pipelines.get("web").unwrap().load());
        let mut current_config = startup.clone();

        let pipelines = Arc::new(pipelines);
        let params = WatcherParams {
            config_path,
            modelcar: ModelCarDeployment::default(),
            listener_meta: praxis_protocol::http::pingora::health::new_listener_meta_store(listener_meta_from_config(
                &startup,
            )),
            initial_config: startup,
            registry: Arc::new(registry),
            pipelines: Arc::clone(&pipelines),
            health_shutdown: Arc::new(Mutex::new(CancellationToken::new())),
            kv_stores,
            inflight_registry: empty_inflight_registry(),
            shutdown: CancellationToken::new(),
            lifecycle: LifecycleHandle::new(),
            subrequest_client: client,
            store_reload: crate::StoreReloadHandle::default(),
            health_slot: crate::SharedHealthRegistry::default(),
        };
        let reload = |current_config: &mut Config, contents: &str| {
            std::fs::write(&params.config_path, contents).unwrap();
            handle_reload(&params, current_config);
        };
        reload(
            &mut current_config,
            &ENABLES_ENDPOINT_PICKER.replace("cluster: picker", "cluster: absent"),
        );
        assert_eq!(Arc::as_ptr(&pipelines.get("web").unwrap().load()), old_ptr);
        assert_eq!(
            current_config.filter_chains[0].filters[0].filter_type,
            "static_response"
        );
        reload(&mut current_config, ENABLES_ENDPOINT_PICKER);
        assert_ne!(
            Arc::as_ptr(&pipelines.get("web").unwrap().load()),
            old_ptr,
            "reload should install the endpoint picker pipeline"
        );
        assert_eq!(current_config.filter_chains[0].filters[0].filter_type, "ext_proc");
    }

    #[test]
    fn watcher_reloads_on_file_change() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("praxis.yaml");
        let mut config = Config::from_yaml(VALID_YAML).unwrap();
        let mut retained = config.listeners[0].clone();
        retained.name = "retained".into();
        retained.address = "127.0.0.1:8081".into();
        config.listeners.push(retained);
        std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();

        let registry = Arc::new(FilterRegistry::with_builtins());
        let health_registry = Arc::new(std::collections::HashMap::new());
        let kv_stores = praxis_core::kv::KvStoreRegistry::new();
        let pipelines = Arc::new(
            crate::pipelines::resolve_pipelines(
                &config,
                &registry,
                &health_registry,
                &kv_stores,
                &empty_inflight_registry(),
                &test_client(),
            )
            .unwrap(),
        );
        let old_ptr = Arc::as_ptr(&pipelines.get("web").unwrap().load());
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let shutdown = CancellationToken::new();

        let meta = praxis_protocol::http::pingora::health::new_listener_meta_store(listener_meta_from_config(&config));
        let _handle = spawn_config_watcher(WatcherParams {
            config_path: config_path.clone(),
            modelcar: ModelCarDeployment::default(),
            health_shutdown,
            listener_meta: Arc::clone(&meta),
            initial_config: config,
            kv_stores: praxis_core::kv::KvStoreRegistry::new(),
            inflight_registry: empty_inflight_registry(),
            pipelines: Arc::clone(&pipelines),
            registry: Arc::clone(&registry),
            shutdown: shutdown.clone(),
            lifecycle: LifecycleHandle::new(),
            subrequest_client: test_client(),
            store_reload: crate::StoreReloadHandle::default(),
            health_slot: crate::SharedHealthRegistry::default(),
        });

        std::thread::sleep(Duration::from_millis(WATCHER_STARTUP_MS));

        let mut candidate = Config::from_yaml(VALID_YAML_CHANGED).unwrap();
        let listener = &mut candidate.listeners[0];
        listener.address = "127.0.0.1:9080".into();
        listener.tls = Some(serde_yaml::from_str("certificates: [{cert_path: cert.pem, key_path: key.pem}]").unwrap());
        listener.filter_chains = vec!["updated".into()];
        candidate.filter_chains[0].name = "updated".into();
        std::fs::write(&config_path, serde_yaml::to_string(&candidate).unwrap()).unwrap();

        poll_until(Duration::from_secs(5), || {
            Arc::as_ptr(&pipelines.get("web").unwrap().load()) != old_ptr
        });

        let new_ptr = Arc::as_ptr(&pipelines.get("web").unwrap().load());
        assert_ne!(old_ptr, new_ptr, "pipeline should be swapped after config file change");

        poll_until(Duration::from_secs(2), || meta.load()["web"].chain_names == ["updated"]);
        let installed = meta.load();
        assert_eq!(installed["web"].chain_names, ["updated"]);
        assert_eq!(installed["web"].address, "127.0.0.1:8080");
        assert!(!installed["web"].tls);
        assert_eq!(installed["web"].protocol, praxis_core::config::ProtocolKind::Http);
        assert!(installed["web"].configured_in_current_generation);
        assert!(!installed["retained"].configured_in_current_generation);
        assert_eq!(installed["retained"].chain_names, ["main"]);
        shutdown.cancel();
    }

    #[test]
    fn watcher_survives_invalid_config() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("praxis.yaml");
        std::fs::write(&config_path, VALID_YAML).unwrap();

        let config = Config::from_yaml(VALID_YAML).unwrap();
        let registry = Arc::new(FilterRegistry::with_builtins());
        let health_registry = Arc::new(std::collections::HashMap::new());
        let kv_stores = praxis_core::kv::KvStoreRegistry::new();
        let pipelines = Arc::new(
            crate::pipelines::resolve_pipelines(
                &config,
                &registry,
                &health_registry,
                &kv_stores,
                &empty_inflight_registry(),
                &test_client(),
            )
            .unwrap(),
        );
        let old_ptr = Arc::as_ptr(&pipelines.get("web").unwrap().load());
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let shutdown = CancellationToken::new();

        let _handle = spawn_config_watcher(WatcherParams {
            config_path: config_path.clone(),
            modelcar: ModelCarDeployment::default(),
            health_shutdown,
            listener_meta: praxis_protocol::http::pingora::health::new_listener_meta_store(listener_meta_from_config(
                &config,
            )),
            initial_config: config,
            kv_stores: praxis_core::kv::KvStoreRegistry::new(),
            inflight_registry: empty_inflight_registry(),
            pipelines: Arc::clone(&pipelines),
            registry: Arc::clone(&registry),
            shutdown: shutdown.clone(),
            lifecycle: LifecycleHandle::new(),
            subrequest_client: test_client(),
            store_reload: crate::StoreReloadHandle::default(),
            health_slot: crate::SharedHealthRegistry::default(),
        });

        std::thread::sleep(Duration::from_millis(WATCHER_STARTUP_MS));

        std::fs::write(&config_path, "invalid: [[[yaml").unwrap();

        std::thread::sleep(Duration::from_millis(DEBOUNCE_MS + 200));

        let current_ptr = Arc::as_ptr(&pipelines.get("web").unwrap().load());
        assert_eq!(
            old_ptr, current_ptr,
            "pipeline should be untouched after invalid config"
        );

        std::fs::write(&config_path, VALID_YAML_CHANGED).unwrap();

        poll_until(Duration::from_secs(5), || {
            Arc::as_ptr(&pipelines.get("web").unwrap().load()) != old_ptr
        });

        let new_ptr = Arc::as_ptr(&pipelines.get("web").unwrap().load());
        assert_ne!(old_ptr, new_ptr, "pipeline should recover after valid config");

        shutdown.cancel();
    }

    #[cfg(unix)]
    #[test]
    fn watcher_follows_config_replaced_by_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("praxis.yaml");
        std::fs::write(&config_path, VALID_YAML).unwrap();

        let config = Config::from_yaml(VALID_YAML).unwrap();
        let registry = Arc::new(FilterRegistry::with_builtins());
        let health_registry = Arc::new(std::collections::HashMap::new());
        let kv_stores = praxis_core::kv::KvStoreRegistry::new();
        let pipelines = Arc::new(
            crate::pipelines::resolve_pipelines(
                &config,
                &registry,
                &health_registry,
                &kv_stores,
                &empty_inflight_registry(),
                &test_client(),
            )
            .unwrap(),
        );
        let old_ptr = Arc::as_ptr(&pipelines.get("web").unwrap().load());
        let shutdown = CancellationToken::new();

        let _handle = spawn_config_watcher(WatcherParams {
            config_path: config_path.clone(),
            health_shutdown: Arc::new(Mutex::new(CancellationToken::new())),
            initial_config: config,
            kv_stores: praxis_core::kv::KvStoreRegistry::new(),
            inflight_registry: empty_inflight_registry(),
            pipelines: Arc::clone(&pipelines),
            registry: Arc::clone(&registry),
            shutdown: shutdown.clone(),
            subrequest_client: test_client(),
            store_reload: crate::StoreReloadHandle::default(),
            health_slot: crate::SharedHealthRegistry::default(),
        });

        std::thread::sleep(Duration::from_millis(WATCHER_STARTUP_MS));

        // An invalid target makes the swap's own reload fail, so only the target edit can reload.
        let target = dir.path().join("active.yaml");
        std::fs::write(&target, "invalid: [[[yaml").unwrap();
        std::fs::remove_file(&config_path).unwrap();
        std::os::unix::fs::symlink(&target, &config_path).unwrap();
        std::thread::sleep(Duration::from_millis(DEBOUNCE_MS + 200));
        assert_eq!(
            Arc::as_ptr(&pipelines.get("web").unwrap().load()),
            old_ptr,
            "an invalid symlink target should not replace the pipeline"
        );

        std::fs::write(&target, VALID_YAML_CHANGED).unwrap();

        poll_until(Duration::from_secs(5), || {
            Arc::as_ptr(&pipelines.get("web").unwrap().load()) != old_ptr
        });

        assert_ne!(
            Arc::as_ptr(&pipelines.get("web").unwrap().load()),
            old_ptr,
            "editing the symlink target should reload"
        );

        shutdown.cancel();
    }

    #[test]
    fn watch_dir_for_path_bare_filename() {
        assert_eq!(
            watch_dir_for_path(std::path::Path::new("praxis.yaml")),
            PathBuf::from("."),
            "bare filename should resolve to current directory"
        );
    }

    #[test]
    fn watch_dir_for_path_with_directory() {
        assert_eq!(
            watch_dir_for_path(std::path::Path::new("/etc/praxis/praxis.yaml")),
            PathBuf::from("/etc/praxis"),
            "absolute path should use its parent directory"
        );
    }

    #[test]
    fn watcher_starts_with_bare_filename() {
        let _lock = CWD_MUTEX.get_or_init(Mutex::default).lock().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let _cwd = CwdGuard::new(dir.path());

        std::fs::write("praxis.yaml", VALID_YAML).unwrap();

        let config = Config::from_yaml(VALID_YAML).unwrap();
        let registry = Arc::new(FilterRegistry::with_builtins());
        let health_registry = Arc::new(std::collections::HashMap::new());
        let kv_stores = praxis_core::kv::KvStoreRegistry::new();
        let inflight_registry = empty_inflight_registry();
        let pipelines = Arc::new(
            crate::pipelines::resolve_pipelines(
                &config,
                &registry,
                &health_registry,
                &kv_stores,
                &inflight_registry,
                &test_client(),
            )
            .unwrap(),
        );
        let health_shutdown = Arc::new(Mutex::new(CancellationToken::new()));
        let shutdown = CancellationToken::new();

        let handle = spawn_config_watcher(WatcherParams {
            config_path: PathBuf::from("praxis.yaml"),
            modelcar: ModelCarDeployment::default(),
            health_shutdown,
            listener_meta: praxis_protocol::http::pingora::health::new_listener_meta_store(listener_meta_from_config(
                &config,
            )),
            initial_config: config,
            kv_stores,
            inflight_registry,
            pipelines,
            registry,
            shutdown: shutdown.clone(),
            lifecycle: LifecycleHandle::new(),
            subrequest_client: test_client(),
            store_reload: crate::StoreReloadHandle::default(),
            health_slot: crate::SharedHealthRegistry::default(),
        });

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
            assert!(
                !handle.is_finished(),
                "watcher exited early: bare filename caused empty-path notify error"
            );
        }
        shutdown.cancel();
        handle.join().unwrap();
    }

    // -------------------------------------------------------------------------
    // Test Utilities
    // -------------------------------------------------------------------------

    /// Content-modify event for one path.
    fn modify_event(path: PathBuf) -> notify::Event {
        notify::Event::new(EventKind::Modify(notify::event::ModifyKind::Data(
            notify::event::DataChange::Content,
        )))
        .add_path(path)
    }

    /// Poll `predicate` every 20ms until it returns `true` or `timeout` elapses.
    fn poll_until(timeout: Duration, predicate: impl Fn() -> bool) {
        let deadline = std::time::Instant::now() + timeout;
        while std::time::Instant::now() < deadline {
            if predicate() {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Serializes tests that mutate the process working directory.
    static CWD_MUTEX: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();

    /// RAII guard that restores the process working directory on drop.
    struct CwdGuard(PathBuf);

    impl CwdGuard {
        /// Change to `path` and capture the original directory for restore.
        fn new(path: &std::path::Path) -> Self {
            let original = std::env::current_dir().unwrap();
            std::env::set_current_dir(path).unwrap();
            Self(original)
        }
    }

    impl Drop for CwdGuard {
        fn drop(&mut self) {
            std::env::set_current_dir(&self.0).expect("failed to restore working directory");
        }
    }

    /// Minimal sub-request client for tests. The connector builds a rustls
    /// config, which needs the process-wide crypto provider first (the binary
    /// installs it at startup; a no-op after the first call).
    fn test_client() -> praxis_core::subrequest::SubRequestClient {
        praxis_tls::provider::install();
        praxis_core::subrequest::SubRequestClient::new(praxis_core::subrequest::SubRequestConnector::new(8, None))
    }

    /// Throwaway in-flight registry for tests that don't exercise it.
    fn empty_inflight_registry() -> praxis_ai_filters::InFlightRegistry {
        praxis_ai_filters::InFlightRegistry::new()
    }

    /// Valid YAML config for watcher tests.
    const VALID_YAML: &str = r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: static_response
        status: 200
"#;

    /// Modified valid YAML (different status) for watcher tests.
    const VALID_YAML_CHANGED: &str = r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: static_response
        status: 201
"#;
}
