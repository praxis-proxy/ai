// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Shared sub-request client construction from runtime configuration.

use std::{sync::Arc, thread::JoinHandle, time::Duration};

use praxis_core::{
    circuit::CircuitBreakerConfig,
    config::Config,
    subrequest::{SubRequestClient, SubRequestConnector, SubRequestConnectorOptions},
};
use praxis_tls::{CachedCaCerts, TlsError};
use tokio_util::sync::CancellationToken;
use tracing::debug;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// How often the sub-request circuit breaker eviction loop runs.
const CIRCUIT_EVICTION_INTERVAL: Duration = Duration::from_secs(300); // 5 min

/// How long a healthy breaker must sit idle before eviction.
const CIRCUIT_IDLE_THRESHOLD: Duration = Duration::from_secs(600); // 10 min

// -----------------------------------------------------------------------------
// Construction
// -----------------------------------------------------------------------------

/// Build the process-wide [`SubRequestClient`] from runtime and body-limit config.
///
/// Maps `subrequest_pool_size`, `subrequest_max_connections`, and
/// `subrequest_circuit_breaker` through one [`SubRequestConnectorOptions`]
/// path so startup and `--validate`/`--dump` cannot drift. Absent circuit-breaker
/// configuration leaves isolation disabled, matching [`SubRequestConnector::new`].
///
/// # Errors
/// Returns an error if `runtime.upstream_ca_file` cannot be read or loaded as a CA bundle.
///
/// [`SubRequestClient`]: praxis_core::subrequest::SubRequestClient
/// [`SubRequestConnectorOptions`]: praxis_core::subrequest::SubRequestConnectorOptions
/// [`SubRequestConnector::new`]: praxis_core::subrequest::SubRequestConnector::new
pub fn create_subrequest_client(config: &Config) -> Result<SubRequestClient, TlsError> {
    // Constructing the connector builds a rustls client configuration. Keep
    // provider installation at this boundary so library callers and test
    // executables are safe even when they do not enter through `main`.
    crate::install_crypto_provider();

    let pool_size = config
        .runtime
        .subrequest_pool_size
        .unwrap_or(praxis_core::config::DEFAULT_SUBREQUEST_POOL_SIZE);
    let connector = SubRequestConnector::with_options(SubRequestConnectorOptions {
        keepalive_pool_size: pool_size,
        max_connections: config.runtime.subrequest_max_connections,
        circuit_breaker: config
            .runtime
            .subrequest_circuit_breaker
            .as_ref()
            .map(|cb| CircuitBreakerConfig {
                threshold: cb.consecutive_failures,
                recovery_window: Duration::from_secs(cb.recovery_window_secs),
                half_open_timeout: Duration::from_secs(cb.half_open_timeout_secs),
            }),
    });
    let mut client = SubRequestClient::with_max_response_bytes(connector, buffered_response_limit(config));
    if let Some(path) = config.runtime.upstream_ca_file.as_deref() {
        client = client.with_upstream_ca(Arc::new(CachedCaCerts::from_pem_file(path)?));
    }
    Ok(client)
}

/// Buffered callout responses must satisfy both the transfer and memory bounds.
/// `max_response_bytes: null` removes the transfer limit, but buffered responses
/// remain bounded by `body_limits.max_buffer_bytes`.
pub(crate) fn buffered_response_limit(config: &Config) -> usize {
    config
        .body_limits
        .max_response_bytes
        .unwrap_or(usize::MAX)
        .min(config.body_limits.max_buffer_bytes.get())
}

/// Spawn idle-circuit eviction when `runtime.subrequest_circuit_breaker` is set.
///
/// Interval and idle threshold match the Praxis server so AI and core
/// bound circuit state the same way. Returns `None` when the breaker is
/// absent. The loop exits when `shutdown` is cancelled so the thread can
/// participate in graceful process teardown; Pingora may still reap the
/// process first, matching health-check background tasks.
#[expect(clippy::expect_used, reason = "fatal if the eviction runtime cannot start")]
pub(crate) fn spawn_circuit_eviction_if_configured(
    config: &Config,
    client: &SubRequestClient,
    shutdown: &CancellationToken,
) -> Option<JoinHandle<()>> {
    if config.runtime.subrequest_circuit_breaker.is_some() {
        let client = client.clone();
        let shutdown = shutdown.clone();
        return Some(std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("circuit breaker eviction runtime");
            rt.block_on(run_circuit_eviction_loop(
                client,
                shutdown,
                CIRCUIT_EVICTION_INTERVAL,
                CIRCUIT_IDLE_THRESHOLD,
            ));
        }));
    }
    None
}

/// Tick idle-circuit eviction until `shutdown` is cancelled.
async fn run_circuit_eviction_loop(
    client: SubRequestClient,
    shutdown: CancellationToken,
    period: Duration,
    idle_threshold: Duration,
) {
    let mut interval = tokio::time::interval(period);
    interval.tick().await;
    loop {
        tokio::select! {
            _ = interval.tick() => {
                let evicted = client.evict_idle_circuits(idle_threshold);
                if evicted > 0 {
                    debug!(evicted, "circuit breaker: evicted idle entries");
                }
            }
            () = shutdown.cancelled() => {
                debug!("circuit breaker eviction shutting down");
                return;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests")]
mod tests {
    use bytes::Bytes;
    use http::HeaderMap;
    use praxis_core::{
        egress::PeerSpec,
        subrequest::{SubRequest, SubRequestError, SubResponse},
    };

    use super::*;

    #[test]
    fn invalid_upstream_ca_rejects_client_construction() {
        let empty_ca_file = tempfile::NamedTempFile::new().unwrap();
        let mut config = minimal_config("");
        config.runtime.upstream_ca_file = Some(empty_ca_file.path().to_str().unwrap().to_owned());

        assert!(matches!(
            create_subrequest_client(&config),
            Err(TlsError::FileLoadError { .. })
        ));
    }

    #[test]
    fn buffered_callouts_inherit_both_response_limits() {
        for (limits, expected) in [
            ("", 10_485_760),
            ("max_buffer_bytes: 1024", 1024),
            ("max_response_bytes: 512, max_buffer_bytes: 1024", 512),
            ("max_response_bytes: null, max_buffer_bytes: 1024", 1024),
            (
                "max_response_bytes: 134217728, max_buffer_bytes: 134217728",
                134_217_728,
            ),
        ] {
            let config = minimal_config(&format!(
                "body_limits: {{ {limits} }}\ninsecure_options: {{ allow_unbounded_body: true }}"
            ));
            let client = create_subrequest_client(&config).unwrap();
            assert_eq!(client.max_response_bytes(), expected, "callout ceiling for {limits}");
        }
    }

    #[test]
    fn client_response_ceiling_respects_max_buffer_bytes() {
        for (buffer_cap, response_cap, expected) in [
            (4096, Some(8192), 4096),
            (8192, Some(4096), 4096),
            (4096, None, 4096),
            (134_217_728, None, 134_217_728),
        ] {
            let mut config = minimal_config("");
            config.body_limits.max_buffer_bytes = buffer_cap.try_into().unwrap();
            config.body_limits.max_response_bytes = response_cap;
            let client = create_subrequest_client(&config).unwrap();
            assert_eq!(
                client.max_response_bytes(),
                expected,
                "buffered callouts must respect both response and buffering caps"
            );
        }
    }

    #[test]
    fn absent_circuit_breaker_leaves_isolation_disabled() {
        let client = create_subrequest_client(&minimal_config("")).unwrap();
        let debug = format!("{client:?}");
        assert!(
            debug.contains("circuit_breakers: false"),
            "absent runtime.subrequest_circuit_breaker should not install a registry; got {debug}"
        );
        assert_eq!(
            client.evict_idle_circuits(Duration::from_secs(1)),
            0,
            "idle eviction is a no-op without a circuit registry"
        );
    }

    #[test]
    fn configured_circuit_breaker_enables_shared_connector() {
        let client = create_subrequest_client(&minimal_config(
            "
runtime:
  subrequest_pool_size: 16
  subrequest_max_connections: 32
  subrequest_circuit_breaker:
    consecutive_failures: 3
    recovery_window_secs: 30
    half_open_timeout_secs: 15
",
        ))
        .unwrap();
        let debug = format!("{client:?}");
        assert!(
            debug.contains("circuit_breakers: true"),
            "configured breaker should install the connector registry; got {debug}"
        );
        assert!(
            debug.contains("max_connections: Some(32)"),
            "max_connections should still be applied alongside the breaker; got {debug}"
        );
    }

    #[cfg(feature = "openai-responses")]
    #[test]
    fn client_aware_factories_accept_configured_client() {
        use std::collections::HashMap;

        use praxis_core::config::{FilterEntry, InsecureOptions};
        use praxis_filter::FilterPipeline;

        let config = minimal_config(
            "
runtime:
  subrequest_circuit_breaker:
    consecutive_failures: 3
    recovery_window_secs: 30
",
        );
        let client = create_subrequest_client(&config).unwrap();
        let registry = crate::build_full_registry(&client);
        // The file-search filter binds an outbound chain at construction, so it
        // must be built through `build_with_chains` (which supplies the
        // `ChainBindingContext`) rather than the plain `create` path. `outbound_chain`
        // is optional: omitting it defaults to an empty inline chain, which still
        // binds through the same path — so this also exercises the default. A DNS
        // target passes config-time URL validation; the factory captures the shared
        // client without dialing.
        let mut entries: Vec<FilterEntry> = serde_yaml::from_str(
            "
- filter: openai_file_search_dispatch
  vector_store_url: http://vector-store.test
  on_failure: closed
",
        )
        .unwrap();
        let chains: HashMap<&str, &[FilterEntry]> = HashMap::new();
        FilterPipeline::build_with_chains(&mut entries, &registry, &chains, &InsecureOptions::default(), &[])
            .expect("file-search factory should build against the shared client");
    }

    #[tokio::test]
    async fn configured_breaker_trips_on_connect_failure() {
        let client = create_subrequest_client(&minimal_config(
            "
runtime:
  subrequest_circuit_breaker:
    consecutive_failures: 1
    recovery_window_secs: 30
    half_open_timeout_secs: 30
",
        ))
        .unwrap();
        let peer_addr = closed_loopback_addr();
        let first = execute_against(&client, &peer_addr).await;
        assert!(
            matches!(first, Err(SubRequestError::Connect(_))),
            "first refusal should be a connect error that records the failure; got {first:?}"
        );
        let second = execute_against(&client, &peer_addr).await;
        assert!(
            matches!(second, Err(SubRequestError::CircuitOpen { .. })),
            "threshold 1 must fail-fast as CircuitOpen before recovery; got {second:?}"
        );
    }

    #[tokio::test]
    async fn absent_breaker_does_not_fail_fast_as_circuit_open() {
        let client = create_subrequest_client(&minimal_config("")).unwrap();
        let peer_addr = closed_loopback_addr();
        let first = execute_against(&client, &peer_addr).await;
        assert!(
            matches!(first, Err(SubRequestError::Connect(_))),
            "absent breaker should still surface the connect error; got {first:?}"
        );
        let second = execute_against(&client, &peer_addr).await;
        assert!(
            matches!(second, Err(SubRequestError::Connect(_))),
            "absent breaker must not fail-fast as CircuitOpen; got {second:?}"
        );
    }

    #[test]
    fn eviction_spawn_is_noop_when_breaker_absent() {
        let config = minimal_config("");
        let client = create_subrequest_client(&config).unwrap();
        let shutdown = CancellationToken::new();
        assert!(
            spawn_circuit_eviction_if_configured(&config, &client, &shutdown).is_none(),
            "absent breaker must not spawn an eviction thread"
        );
    }

    #[test]
    fn eviction_spawn_exits_when_shutdown_cancelled() {
        let config = minimal_config(
            "
runtime:
  subrequest_circuit_breaker:
    consecutive_failures: 5
    recovery_window_secs: 30
",
        );
        let client = create_subrequest_client(&config).unwrap();
        let shutdown = CancellationToken::new();
        let handle = spawn_circuit_eviction_if_configured(&config, &client, &shutdown)
            .expect("configured breaker should spawn eviction");
        shutdown.cancel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            handle.join().expect("eviction thread should not panic");
            done_tx.send(()).expect("join notifier should still have a receiver");
        });
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("eviction thread should exit after shutdown cancel");
    }

    #[tokio::test]
    async fn eviction_loop_ticks_then_exits_on_shutdown() {
        let client = create_subrequest_client(&minimal_config(
            "
runtime:
  subrequest_circuit_breaker:
    consecutive_failures: 5
    recovery_window_secs: 30
",
        ))
        .unwrap();
        let shutdown = CancellationToken::new();
        let loop_shutdown = shutdown.clone();
        let task = tokio::spawn(async move {
            run_circuit_eviction_loop(
                client,
                loop_shutdown,
                Duration::from_millis(10),
                Duration::from_millis(1),
            )
            .await;
        });
        tokio::time::sleep(Duration::from_millis(35)).await;
        shutdown.cancel();
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("eviction loop should finish after shutdown")
            .expect("eviction loop should not panic");
    }

    // -------------------------------------------------------------------------
    // Test Utilities
    // -------------------------------------------------------------------------

    fn minimal_config(runtime: &str) -> Config {
        Config::from_yaml(&format!(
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
{runtime}
"#
        ))
        .unwrap()
    }

    fn closed_loopback_addr() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        addr.to_string()
    }

    async fn execute_against(client: &SubRequestClient, peer_addr: &str) -> Result<SubResponse, SubRequestError> {
        let peer = PeerSpec::plain(peer_addr.parse().unwrap());
        let request = SubRequest {
            method: http::Method::GET,
            uri: "/".parse().unwrap(),
            headers: HeaderMap::new(),
            body: Bytes::new(),
        };
        Box::pin(client.execute(&peer, &request, 1024, Duration::from_secs(2), None)).await
    }
}
