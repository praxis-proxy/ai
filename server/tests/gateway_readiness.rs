// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Readiness and liveness through the real gateway listeners.

#![cfg(unix)]
#![expect(clippy::expect_used, reason = "integration test fixtures")]

#[cfg(test)]
mod tests {
    use std::{
        fmt::Write as _,
        fs,
        io::{self, BufRead as _, BufReader, Read as _, Write as _},
        net::{SocketAddr, TcpListener, TcpStream},
        process::{Child, Command},
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        thread,
        time::{Duration, Instant},
    };

    const POLL: Duration = Duration::from_millis(25);

    #[cfg(feature = "llmd-semantic-classifier")]
    const BUILD_CLASSIFIER_REVISION: Option<&str> = option_env!("PRAXIS_BUILD_CLASSIFIER_REVISION");

    #[test]
    fn managed_modelcar_without_classifier_refuses_to_start() {
        let mut gateway = Gateway::start_with_env(
            "serving",
            &[
                ("PRAXIS_MODELCAR_DIGEST", format!("sha256:{}", "a".repeat(64))),
                ("PRAXIS_MODELCAR_MANIFEST_SHA256", format!("sha256:{}", "b".repeat(64))),
            ],
        );
        let child = gateway.child.as_mut().expect("started gateway");
        let deadline = Instant::now() + Duration::from_secs(10);
        let status = loop {
            if let Some(status) = child.try_wait().expect("poll gateway startup") {
                break status;
            }
            assert!(
                Instant::now() < deadline,
                "gateway accepted config without a classifier"
            );
            thread::park_timeout(POLL);
        };
        assert_eq!(status.code(), Some(1));
        assert_eq!(gateway.ready(), None);
        let reason = if cfg!(feature = "llmd-semantic-classifier") {
            "requires semantic_classifier before the complexity policy"
        } else if cfg!(feature = "complexity-policy") {
            "requires the gateway llmd-semantic-classifier feature"
        } else {
            "requires a gateway built with complexity-policy"
        };
        assert!(gateway.log().contains(reason));
    }

    #[cfg(feature = "llmd-semantic-classifier")]
    #[test]
    fn managed_modelcar_rejects_incompatible_classifier_revision() {
        check_managed_revision(
            Some("incompatible-taxonomy"),
            BUILD_CLASSIFIER_REVISION
                .filter(|revision| !revision.is_empty())
                .unwrap_or(&"0".repeat(40)),
            "ModelCar revisions differ from the embedded classifier's qualified release",
        );
    }

    #[cfg(feature = "llmd-semantic-classifier")]
    #[test]
    fn managed_modelcar_requires_a_matching_implementation_revision() {
        let error = if BUILD_CLASSIFIER_REVISION.is_some_and(|revision| !revision.is_empty()) {
            "ModelCar implementation revision differs from the gateway build"
        } else {
            "Managed ModelCar verification requires a gateway built with a resolved llm-d-sc Git commit"
        };
        check_managed_revision(None, &"0".repeat(40), error);
    }

    #[cfg(all(feature = "complexity-policy", not(feature = "llmd-semantic-classifier")))]
    #[test]
    fn managed_modelcar_requires_the_server_classifier_feature() {
        check_managed_revision(
            None,
            &"0".repeat(40),
            "ModelCar deployment requires the gateway llmd-semantic-classifier feature",
        );
    }

    #[cfg(feature = "complexity-policy")]
    fn stage_model_files(model: &std::path::Path) -> [serde_json::Value; 5] {
        use praxis_ai_apis::hash::{Sha256, hex};
        use serde_json::json;

        fs::create_dir_all(model.join("1_Pooling")).expect("create model directory");
        let file_hash = format!("sha256:{}", hex(&Sha256::digest(b"abc")));
        [
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "modules.json",
            "1_Pooling/config.json",
        ]
        .map(|path| {
            fs::write(model.join(path), b"abc").expect("stage fixture");
            json!({"path": path, "bytes": 3, "sha256": file_hash})
        })
    }

    #[cfg(feature = "complexity-policy")]
    #[expect(clippy::indexing_slicing, reason = "known example config structure")]
    fn write_managed_config(
        path: &std::path::Path,
        model: &std::path::Path,
        taxonomy: Option<&str>,
    ) -> (serde_json::Value, String) {
        let mut config: serde_yaml::Value =
            serde_yaml::from_str(include_str!("../../examples/configs/embedded-classifier.yaml"))
                .expect("parse example");
        config["insecure_options"]["allow_root"] = nix::unistd::geteuid().is_root().into();
        let filters = config["filter_chains"][0]["filters"]
            .as_sequence_mut()
            .expect("source filters");
        let mut digest = None;
        let mut classifier = None;
        for filter in filters {
            match filter["filter"].as_str() {
                Some("semantic_classifier") => {
                    filter["model_dir"] = model.to_str().expect("model directory").into();
                    digest = filter["expected_digest"].as_str().map(str::to_owned);
                },
                Some("model_selection") => {
                    let policy = &mut filter["complexity_policy"]["classifier"];
                    if let Some(taxonomy) = taxonomy {
                        policy["taxonomy_revision"] = taxonomy.into();
                    }
                    classifier = Some(serde_json::to_value(policy).expect("serializable policy"));
                },
                _ => {},
            }
        }
        fs::write(path, serde_yaml::to_string(&config).expect("serialize config")).expect("write config");
        (classifier.expect("classifier tuple"), digest.expect("qualified digest"))
    }

    #[cfg(feature = "complexity-policy")]
    fn check_managed_revision(taxonomy: Option<&str>, implementation: &str, expected_error: &str) {
        use praxis_ai_apis::hash::{Sha256, hex};

        let release = tempfile::tempdir().expect("temporary release");
        let model = release.path().join("model");
        let config_path = release.path().join("praxis.yaml");
        let (classifier, digest) = write_managed_config(&config_path, &model, taxonomy);
        let manifest = serde_json::to_vec(&serde_json::json!({
            "schema_version": 1, "classifier": classifier, "implementation_revision": implementation,
            "expected_digest": digest, "max_payload_bytes": 15, "files": stage_model_files(&model),
        }))
        .expect("serialize manifest");
        let manifest_pin = format!("sha256:{}", hex(&Sha256::digest(&manifest)));
        fs::write(release.path().join("delivery.json"), manifest).expect("write manifest");
        for args in [["--validate"].as_slice(), &[]] {
            let output = Command::new(env!("CARGO_BIN_EXE_praxis-ai"))
                .args(args)
                .arg("--config")
                .arg(&config_path)
                .env("PRAXIS_MODELCAR_DIGEST", format!("sha256:{}", "a".repeat(64)))
                .env("PRAXIS_MODELCAR_MANIFEST_SHA256", &manifest_pin)
                .output()
                .expect("run gateway");
            assert_eq!(output.status.code(), Some(1));
            let diagnostics = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(diagnostics.contains(expected_error), "{diagnostics}");
        }
    }

    #[test]
    fn incompatible_bound_listener_rejects_the_entire_reload() {
        for (setting, error) in [
            ("protocol: tcp", "protocol changed"),
            ("http1_only: true", "http1_only changed"),
        ] {
            let gateway = Gateway::start("upstreams");
            gateway.wait_for(|| gateway.ready() == Some(503) && gateway.log().contains("config file watcher started"));
            let candidate = gateway
                .config(202, true)
                .replace("name: removed", &format!("name: removed\n    {setting}"));
            gateway.reload(&candidate);
            gateway.wait_for(|| {
                gateway.log().contains("config reload failed") || status(gateway.ingress, "/") == Some(202)
            });
            assert_eq!(status(gateway.ingress, "/"), Some(201));
            assert_eq!(status(gateway.removed, "/"), Some(201));
            assert!(gateway.log().contains(error), "{}", gateway.log());
            assert_eq!(gateway.ready(), Some(503));
            gateway.upstream_healthy.store(true, Ordering::Relaxed);
            gateway.wait_for(|| gateway.ready() == Some(200));
            gateway.reload(&gateway.config(203, true));
            gateway.wait_for(|| status(gateway.ingress, "/") == Some(203));
        }
    }

    #[test]
    fn upstream_readiness_tracks_the_serving_pipeline() {
        let gateway = Gateway::start("upstreams");
        gateway.wait_for(|| gateway.probes.load(Ordering::Relaxed) > 0 && gateway.health() == Some(200));
        gateway.wait_for(|| gateway.ready() == Some(503));
        #[cfg(feature = "_store-backend")]
        gateway.wait_for(|| status(gateway.store, "/ready") == Some(503));

        gateway.upstream_healthy.store(true, Ordering::Relaxed);
        gateway.wait_for(|| gateway.ready() == Some(200));
        gateway.upstream_healthy.store(false, Ordering::Relaxed);
        gateway.wait_for(|| gateway.ready() == Some(503));

        gateway.reload(
            &gateway
                .config(202, false)
                .replace("filter: static_response", "filter: unknown_test_filter"),
        );
        gateway.wait_for(|| gateway.log().contains("config reload failed: pipeline build error"));
        assert_eq!(gateway.ready(), Some(503));
        assert_eq!(status(gateway.ingress, "/"), Some(201));

        // The removed listener stays bound with its old generation. Its checked
        // cluster must no longer determine readiness for the configured listener.
        gateway.reload(&gateway.config(202, false));
        gateway.wait_for(|| status(gateway.ingress, "/") == Some(202) && gateway.ready() == Some(200));
        assert_eq!(status(gateway.removed, "/"), Some(201));
        #[cfg(feature = "_store-backend")]
        gateway.wait_for(|| status(gateway.store, "/ready") == Some(200));
        gateway.shutdown();
        gateway.wait_for(|| gateway.ready() != Some(200));
        gateway.wait_for(|| gateway.log().contains("config file watcher shutting down"));
    }

    #[test]
    fn upstream_readiness_preserves_known_failure_across_reload() {
        let gateway = Gateway::start("upstreams");
        let config = |status| {
            gateway.config(status, true).replace(
                "interval_ms: 1000\n      timeout_ms: 250\n      unhealthy_threshold: 1",
                "interval_ms: 2000\n      timeout_ms: 250\n      unhealthy_threshold: 2",
            )
        };
        // Allow the initial probe configuration to be installed first. With two
        // failures required, a reset would report healthy after the first probe.
        gateway.wait_for(|| gateway.log().contains("config file watcher started") && gateway.ready() == Some(503));
        gateway.reload(&config(202));
        gateway.wait_for(|| status(gateway.ingress, "/") == Some(202) && gateway.ready() == Some(503));

        gateway.reload(&config(203));
        gateway.wait_for(|| {
            status(gateway.ingress, "/") == Some(203) && gateway.log().matches("config reload complete").count() >= 2
        });
        assert_eq!(gateway.ready(), Some(503));
        #[cfg(feature = "_store-backend")]
        gateway.wait_for(|| {
            status(gateway.store, "/ready").is_some_and(|code| {
                assert_eq!(code, 503);
                true
            })
        });

        gateway.upstream_healthy.store(true, Ordering::Relaxed);
        gateway.wait_for(|| gateway.ready() == Some(200));
    }

    #[test]
    fn serving_readiness_ignores_upstream_failure() {
        let gateway = Gateway::start("serving");
        gateway.wait_for(|| gateway.probes.load(Ordering::Relaxed) >= 2 && gateway.ready() == Some(200));
        assert_eq!(gateway.health(), Some(200));
        #[cfg(feature = "_store-backend")]
        assert_eq!(status(gateway.store, "/ready"), Some(200));
        gateway.shutdown();
        gateway.wait_for(|| gateway.ready() != Some(200));
    }

    #[cfg(feature = "_store-backend")]
    #[test]
    fn store_readiness_rejects_during_shutdown_drain() {
        let gateway = Gateway::start_with_env_and_drain_delay("serving", &[], 15);
        gateway.wait_for(|| gateway.ready() == Some(200) && status(gateway.store, "/ready") == Some(200));

        gateway.shutdown();
        gateway.wait_for(|| gateway.ready() == Some(503));
        assert_eq!(
            gateway.health(),
            Some(200),
            "the gateway must still serve health probes"
        );
        assert_eq!(
            status(gateway.store, "/ready"),
            Some(503),
            "store readiness must reject traffic while the gateway is draining"
        );
    }

    struct Gateway {
        dir: tempfile::TempDir,
        // Keep process output outside the watched configuration directory.
        log: tempfile::NamedTempFile,
        child: Option<Child>,
        ingress: SocketAddr,
        removed: SocketAddr,
        metrics: SocketAddr,
        #[cfg(feature = "_store-backend")]
        store: SocketAddr,
        upstream: SocketAddr,
        upstream_healthy: Arc<AtomicBool>,
        probes: Arc<AtomicUsize>,
        mode: &'static str,
    }

    impl Gateway {
        fn start(mode: &'static str) -> Self {
            Self::start_with_env(mode, &[])
        }

        fn start_with_env(mode: &'static str, environment: &[(&str, String)]) -> Self {
            Self::start_with_env_and_drain_delay(mode, environment, 0)
        }

        #[expect(clippy::too_many_lines, reason = "sets up and starts the gateway process fixture")]
        fn start_with_env_and_drain_delay(
            mode: &'static str,
            environment: &[(&str, String)],
            shutdown_drain_delay_secs: u64,
        ) -> Self {
            let upstream = bind();
            let ingress = bind();
            let removed = bind();
            let metrics = bind();
            #[cfg(feature = "_store-backend")]
            let store = bind();
            let mut gateway = Self {
                dir: tempfile::tempdir().expect("temporary directory"),
                log: tempfile::NamedTempFile::new().expect("gateway log file"),
                child: None,
                ingress: address(&ingress),
                removed: address(&removed),
                metrics: address(&metrics),
                #[cfg(feature = "_store-backend")]
                store: address(&store),
                upstream: address(&upstream),
                upstream_healthy: Arc::new(AtomicBool::new(false)),
                probes: Arc::new(AtomicUsize::new(0)),
                mode,
            };
            gateway.spawn_probe_server(upstream);
            let config = gateway.config(201, true);
            let config = if shutdown_drain_delay_secs == 0 {
                config
            } else {
                format!("shutdown_drain_delay_secs: {shutdown_drain_delay_secs}\n{config}")
            };
            gateway.reload(&config);
            let log = gateway.log.as_file();
            let mut command = Command::new(env!("CARGO_BIN_EXE_praxis-ai"));
            command
                .arg("--config")
                .arg(gateway.dir.path().join("praxis.yaml"))
                .stdout(log.try_clone().expect("duplicate log file"))
                .stderr(log.try_clone().expect("duplicate log file"))
                .env("RUST_LOG", "info")
                .env_remove("PRAXIS_STORE_READINESS_ADDR")
                .env_remove("PRAXIS_MODELCAR_DIGEST")
                .env_remove("PRAXIS_MODELCAR_MANIFEST_SHA256")
                .envs(environment.iter().map(|(key, value)| (key, value)));
            #[cfg(feature = "_store-backend")]
            {
                command.env("PRAXIS_STORE_READINESS_ADDR", gateway.store.to_string());
                drop(store);
            }
            drop((ingress, removed, metrics));
            gateway.child = Some(command.spawn().expect("start gateway"));
            gateway
        }

        #[expect(clippy::disallowed_methods, reason = "synchronous test upstream thread")]
        fn spawn_probe_server(&self, upstream: TcpListener) {
            let probes = Arc::clone(&self.probes);
            let owner = Arc::downgrade(&self.upstream_healthy);
            upstream.set_nonblocking(true).expect("nonblocking upstream");
            thread::spawn(move || {
                while let Some(healthy) = owner.upgrade() {
                    if let Err(error) = serve_probe(&upstream, &healthy, &probes) {
                        assert_eq!(error.kind(), io::ErrorKind::WouldBlock, "{error}");
                        drop(healthy);
                        thread::sleep(POLL);
                    }
                }
            });
        }

        #[expect(clippy::too_many_lines, reason = "readable multi-line YAML fixture")]
        fn config(&self, status: u16, checked: bool) -> String {
            let root = nix::unistd::geteuid().is_root();
            let mut config = format!(
                "\
insecure_options:
  allow_root: {root}
  allow_private_endpoints: true
  allow_private_health_checks: true
admin:
  metrics_address: {}
  readiness: {}
listeners:
  - name: web
    address: {}
    filter_chains: [main]
",
                self.metrics, self.mode, self.ingress,
            );
            if checked {
                write!(
                    config,
                    "  - name: removed
    address: {}
    filter_chains: [main]
clusters:
  - name: checked
    endpoints: ['{}']
    health_check:
      type: http
      path: /probe
      expected_status: 200
      interval_ms: 1000
      timeout_ms: 250
      unhealthy_threshold: 1
      healthy_threshold: 1
",
                    self.removed, self.upstream,
                )
                .expect("append checked cluster");
            }
            writeln!(
            config,
            "filter_chains:\n  - name: main\n    filters:\n      - filter: static_response\n        status: {status}"
        ).expect("append fixture chain");
            config
        }

        fn reload(&self, config: &str) {
            let candidate = self.dir.path().join("candidate.yaml");
            fs::write(&candidate, config).expect("write candidate config");
            fs::rename(candidate, self.dir.path().join("praxis.yaml")).expect("replace config");
        }

        fn health(&self) -> Option<u16> {
            status(self.metrics, "/healthy")
        }

        fn ready(&self) -> Option<u16> {
            status(self.metrics, "/ready")
        }

        fn log(&self) -> String {
            fs::read_to_string(self.log.path()).expect("read gateway log")
        }

        #[track_caller]
        #[expect(
            clippy::disallowed_methods,
            reason = "polling a child process from a synchronous test"
        )]
        fn wait_for(&self, condition: impl Fn() -> bool) {
            let deadline = Instant::now() + Duration::from_secs(10);
            while !condition() {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for gateway\n{}",
                    self.log()
                );
                thread::sleep(POLL);
            }
        }

        fn shutdown(&self) {
            let child = self.child.as_ref().expect("started gateway");
            let pid = nix::unistd::Pid::from_raw(i32::try_from(child.id()).expect("process id fits pid_t"));
            nix::sys::signal::kill(pid, nix::sys::signal::Signal::SIGTERM).expect("signal gateway");
        }
    }

    impl Drop for Gateway {
        fn drop(&mut self) {
            if let Some(child) = &mut self.child {
                drop(child.kill());
                drop(child.wait());
            }
        }
    }

    fn bind() -> TcpListener {
        TcpListener::bind("127.0.0.1:0").expect("bind ephemeral socket")
    }

    fn address(listener: &TcpListener) -> SocketAddr {
        listener.local_addr().expect("bound address")
    }

    fn status(addr: SocketAddr, path: &str) -> Option<u16> {
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(1)).ok()?;
        stream.set_read_timeout(Some(Duration::from_secs(1))).ok()?;
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
        )
        .ok()?;
        let mut response = String::new();
        stream.read_to_string(&mut response).ok()?;
        response.split_whitespace().nth(1)?.parse().ok()
    }

    fn serve_probe(listener: &TcpListener, healthy: &AtomicBool, probes: &AtomicUsize) -> io::Result<()> {
        let (mut stream, _) = listener.accept()?;
        stream.set_read_timeout(Some(Duration::from_millis(250)))?;
        let mut request_line = String::new();
        BufReader::new(&stream).read_line(&mut request_line)?;
        assert!(
            request_line.starts_with("GET /probe HTTP/1."),
            "unexpected probe request"
        );
        let verdict = if healthy.load(Ordering::Relaxed) {
            "200 OK"
        } else {
            "503 Service Unavailable"
        };
        write!(
            stream,
            "HTTP/1.1 {verdict}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
        )?;
        probes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}
