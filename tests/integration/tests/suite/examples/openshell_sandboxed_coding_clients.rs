// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the OpenShell sandboxed-coding-clients example config.
//!
//! `openshell/sandboxed-coding-clients.yaml` is the host-side gateway that
//! coding harnesses inside NVIDIA OpenShell sandboxes reach through
//! `host.openshell.internal`. The always-on tests assert the properties the
//! sandbox guide depends on:
//!
//! 1. Both listeners bind a non-loopback address, because OpenShell never authorizes sandbox egress to loopback.
//! 2. Both listeners require the shared gateway Basic credential.
//! 3. Claude Code, OpenCode/pi, and Codex bodies reach vLLM natively, with the gateway credential stripped and the
//!    server-owned vLLM Bearer injected, including inside the Codex chain's iterative-router step.
//!
//! The env-gated container test (`pinned_codex_edits_and_verifies_file_inside_openshell_sandbox`)
//! exercises the same example config against a real NVIDIA OpenShell sandbox
//! running the pinned Codex CLI:
//!
//! ```console
//! PRAXIS_TEST_OPENSHELL_BIN=/path/to/openshell \
//!   cargo test -p praxis-tests-integration --features openai-all,store-sqlite \
//!   --test suite \
//!   examples::openshell_sandboxed_coding_clients::pinned_codex_edits_and_verifies_file_inside_openshell_sandbox \
//!   -- --exact --nocapture
//! ```
//!
//! Optional overrides: `PRAXIS_TEST_OPENSHELL_IMAGE` (default
//! `localhost/praxis-harness:local`), `PRAXIS_TEST_OPENSHELL_GATEWAY` (default
//! active gateway), and `PRAXIS_TEST_OPENSHELL_RESPONSES_PORT` (default `8081`,
//! matching `examples/openshell/praxis-gateway-profile.yaml`).
//!
//! As in `anthropic_messages_native_vllm.rs`, the gateway password is inlined
//! and `VLLM_API_KEY` is repointed to `CARGO_PKG_NAME`, because both are
//! resolved at pipeline build time and `std::env::set_var` is `unsafe`.

use std::{
    collections::HashMap,
    ffi::OsString,
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, Instant},
};

use praxis_core::config::Config;
use praxis_test_utils::{
    CapturedHttpRequest, HttpBackendEvent, HttpBackendGuard, HttpServerAction, StatefulCapturingBackend, TempSqlite,
    basic_auth_header, build_pipeline, example_config_path, free_port, http_send, json_post_with_header, parse_body,
    parse_status, start_capturing_backend, start_header_echo_backend, start_proxy, start_scripted_http_backend_turns,
    wait_for_tcp,
};
use tokio::io::AsyncReadExt as _;

use crate::{codex_http::CODEX_APPLY_PATCH_MODEL, harness::CODEX_PINNED_VERSION};

const CONFIG: &str = "openshell/sandboxed-coding-clients.yaml";

/// Environment variable that enables the real OpenShell container tests.
///
/// Mirrors `PRAXIS_TEST_CODEX_BIN`: unset skips cleanly so plain `cargo test`
/// stays green without OpenShell; set must point to a working `openshell` CLI
/// and fails loudly if the environment is misconfigured.
const OPENSHELL_BIN_ENV: &str = "PRAXIS_TEST_OPENSHELL_BIN";

/// Optional sandbox image override (defaults to the Podman tag in the guide).
const OPENSHELL_IMAGE_ENV: &str = "PRAXIS_TEST_OPENSHELL_IMAGE";

/// Optional OpenShell gateway name override (`openshell -g <name>`).
const OPENSHELL_GATEWAY_ENV: &str = "PRAXIS_TEST_OPENSHELL_GATEWAY";

/// Optional Codex listener port override (defaults to `8081` from the profile).
const OPENSHELL_RESPONSES_PORT_ENV: &str = "PRAXIS_TEST_OPENSHELL_RESPONSES_PORT";

/// Default sandbox image tag built by `examples/openshell/Containerfile.harnesses`.
const DEFAULT_OPENSHELL_IMAGE: &str = "localhost/praxis-harness:local";

/// Default Codex Responses port declared in `examples/openshell/praxis-gateway-profile.yaml`.
const DEFAULT_OPENSHELL_RESPONSES_PORT: u16 = 8081;

/// Maximum time allowed for one OpenShell sandbox run (image start + Codex turns).
///
/// A warm gateway finishes the whole run in a few seconds. The budget leaves
/// room for a first run that has to pull the supervisor image, which is the one
/// step here with no local cache.
const OPENSHELL_SANDBOX_TIMEOUT: Duration = Duration::from_secs(300);

/// Deadline for one best-effort cleanup command run from a guard's `Drop`.
const CLEANUP_TIMEOUT: Duration = Duration::from_secs(15);

/// How often a bounded cleanup command is re-checked for exit.
const CLEANUP_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Maximum retained bytes per output pipe from a sandbox child process.
const MAX_SANDBOX_OUTPUT_BYTES: usize = 4_194_304; // 4 MiB

/// Deterministic file content written by Codex inside the OpenShell sandbox.
const OPENSHELL_EDIT_MARKER: &str = "openshell-edit-verified-2121";

/// Deterministic stdout marker printed by `./verify.sh` inside the sandbox.
const OPENSHELL_VERIFY_MARKER: &str = "OPENSHELL_VERIFY_OK";

/// Post-run sentinel confirming the file and verifier both pass inside the sandbox.
const OPENSHELL_POST_CHECK_MARKER: &str = "SANDBOX_POST_CHECK_OK";

/// Tool call ID for the scripted `apply_patch` turn.
const OPENSHELL_PATCH_CALL_ID: &str = "call_openshell_patch_1";

/// Tool call ID for the scripted `exec_command` verification turn.
const OPENSHELL_VERIFY_CALL_ID: &str = "call_openshell_verify_1";

/// Responses rounds the scripted backend must observe (patch, verify, summary).
const OPENSHELL_REQUIRED_TURNS: usize = 3;

/// Responses rounds the scripted backend can serve, including one spare for a
/// client retry, so an observed round outside `REQUIRED..=SCRIPTED` is a defect.
const OPENSHELL_SCRIPTED_TURNS: usize = 4;

/// The gateway `basic_auth` username the example config configures.
const GATEWAY_USER: &str = "gateway";

/// The Codex listener address in the unpatched example.
const CODEX_LISTENER: &str = "0.0.0.0:8081";

/// The gateway password these tests inject in place of `GATEWAY_AUTH_PASSWORD`.
///
/// Drawn once per test process from the OS RNG so it is a throwaway secret
/// scoped to this run.
fn gateway_password() -> &'static str {
    static PASSWORD: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    PASSWORD.get_or_init(|| {
        rand::random::<[u8; 16]>()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    })
}

/// The unpatched example YAML.
fn example_yaml() -> String {
    let path = example_config_path(CONFIG);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

/// Build the example with both listeners and the vLLM backend repointed, the
/// response store moved to `db_url`, and both secrets resolvable without
/// mutating the environment.
fn sandboxed_config(messages_port: u16, codex_port: u16, backend_port: u16, db_url: &str) -> Config {
    let yaml = example_yaml().replace("sqlite://responses.db?mode=rwc", db_url);
    let patched = praxis_test_utils::patch_yaml(
        &yaml,
        messages_port,
        &HashMap::from([(CODEX_LISTENER, codex_port), ("127.0.0.1:8000", backend_port)]),
    );
    let patched = patched.replace("env_var: VLLM_API_KEY", "env_var: CARGO_PKG_NAME");
    let patched = patched.replace(
        "env_var: GATEWAY_AUTH_PASSWORD",
        &format!("password: {}", gateway_password()),
    );
    Config::from_yaml(&patched).unwrap_or_else(|e| panic!("parse {CONFIG}: {e}"))
}

/// The `Authorization` header line a sandboxed harness presents once the
/// OpenShell proxy has substituted the real password.
fn gateway_auth_line() -> String {
    format!("Authorization: {}", basic_auth_header(GATEWAY_USER, gateway_password()))
}

/// The Base64 payload of the gateway credential, which must never reach vLLM.
fn gateway_secret() -> String {
    basic_auth_header(GATEWAY_USER, gateway_password())
        .trim_start_matches("Basic ")
        .to_owned()
}

/// The Bearer token `credential_injection` adds toward vLLM in these tests.
fn injected_bearer() -> String {
    let key = std::env::var("CARGO_PKG_NAME").expect("CARGO_PKG_NAME is always set by cargo test");
    format!("Bearer {key}")
}

/// A Claude Code create-message body.
fn claude_code_body() -> serde_json::Value {
    serde_json::json!({
        "model": "qwen3-8b",
        "max_tokens": 1024,
        "system": "You are a coding assistant.",
        "messages": [{"role": "user", "content": "Hello"}],
    })
}

/// An OpenCode or pi Chat Completions body.
fn chat_body() -> serde_json::Value {
    serde_json::json!({
        "model": "qwen3-8b",
        "messages": [{"role": "user", "content": "List the files here."}],
    })
}

// -----------------------------------------------------------------------------
// Config shape
// -----------------------------------------------------------------------------

#[test]
fn sandboxed_config_builds_pipeline() {
    let db = TempSqlite::new("openshell_sandboxed_build");
    let config = sandboxed_config(free_port(), free_port(), 19961, db.url());
    let _pipeline = build_pipeline(&config);
}

#[test]
fn sandboxed_listeners_bind_a_non_loopback_address() {
    // Checked on the unpatched YAML: the test loader rewrites every listener to
    // loopback, which would hide a regression here.
    let config = Config::from_yaml(&example_yaml()).expect("example config should parse");
    assert_eq!(
        config.listeners.len(),
        2,
        "one listener for messages/chat, one for Codex"
    );
    for listener in &config.listeners {
        assert!(
            !listener.address.starts_with("127.") && !listener.address.starts_with("[::1]"),
            "listener {} binds {}; sandboxes reach the host through host.openshell.internal, \
             and OpenShell never authorizes egress to loopback",
            listener.name,
            listener.address
        );
    }
}

// -----------------------------------------------------------------------------
// Messages and Chat Completions listener (Claude Code, OpenCode, pi)
// -----------------------------------------------------------------------------

#[test]
fn messages_listener_rejects_unauthenticated_request() {
    let backend = start_header_echo_backend();
    let db = TempSqlite::new("openshell_sandboxed_messages_401");
    let config = sandboxed_config(free_port(), free_port(), backend.port(), db.url());
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post_with_header("/v1/messages", &claude_code_body().to_string(), "X-Unused: 1"),
    );

    assert_eq!(
        parse_status(&raw),
        401,
        "a sandboxed client without the gateway credential must be rejected"
    );
}

#[test]
fn messages_listener_forwards_claude_code_body_unchanged() {
    let backend = start_capturing_backend(r#"{"type":"message","role":"assistant","content":[]}"#);
    let db = TempSqlite::new("openshell_sandboxed_messages_body");
    let config = sandboxed_config(free_port(), free_port(), backend.port(), db.url());
    let proxy = start_proxy(&config);

    let request = claude_code_body();
    let raw = http_send(
        proxy.addr(),
        &json_post_with_header("/v1/messages", &request.to_string(), &gateway_auth_line()),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "authenticated Claude Code request should return 200"
    );
    let forwarded: serde_json::Value =
        serde_json::from_str(&backend.body()).expect("captured backend body should be JSON");
    assert_eq!(forwarded, request, "vLLM must receive the Anthropic body unchanged");
}

#[test]
fn messages_listener_swaps_gateway_credential_for_vllm_bearer() {
    let backend = start_header_echo_backend();
    let db = TempSqlite::new("openshell_sandboxed_messages_creds");
    let config = sandboxed_config(free_port(), free_port(), backend.port(), db.url());
    let proxy = start_proxy(&config);

    for (path, body) in [
        ("/v1/messages", claude_code_body()),
        ("/v1/chat/completions", chat_body()),
    ] {
        let raw = http_send(
            proxy.addr(),
            &json_post_with_header(path, &body.to_string(), &gateway_auth_line()),
        );
        let echoed = parse_body(&raw);

        assert_eq!(parse_status(&raw), 200, "{path} should return 200: {raw}");
        assert!(
            !echoed.contains(&gateway_secret()),
            "{path}: the gateway credential must be stripped before vLLM: {echoed}"
        );
        assert!(
            echoed.contains(&injected_bearer()),
            "{path}: vLLM must receive the server-owned Bearer token: {echoed}"
        );
    }
}

// -----------------------------------------------------------------------------
// Codex listener
// -----------------------------------------------------------------------------

#[test]
fn codex_listener_rejects_unauthenticated_request() {
    let backend = start_header_echo_backend();
    let codex_port = free_port();
    let db = TempSqlite::new("openshell_sandboxed_codex_401");
    let config = sandboxed_config(free_port(), codex_port, backend.port(), db.url());
    let _proxy = start_proxy(&config);
    let codex_addr = format!("127.0.0.1:{codex_port}");
    wait_for_tcp(&codex_addr);

    let body = serde_json::json!({"model": "qwen3-8b", "input": "Hi"});
    let raw = http_send(
        &codex_addr,
        &json_post_with_header("/v1/responses", &body.to_string(), "X-Unused: 1"),
    );

    assert_eq!(
        parse_status(&raw),
        401,
        "the Codex listener must require the same gateway credential"
    );
}

#[test]
fn codex_listener_injects_vllm_bearer_inside_the_iterative_router() {
    // `basic_auth` strips the caller's `Authorization` at the head of the
    // chain, so the inference sub-request carries the vLLM key only because the
    // IRR step injects it. Without that step keyed vLLM answers 401.
    let backend_response = serde_json::json!({
        "id": "resp_sandboxed",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "OK", "annotations": []}]
        }]
    });
    let model = StatefulCapturingBackend::new(vec![(200, backend_response.to_string())]).start_with_shutdown();
    let codex_port = free_port();
    let db = TempSqlite::new("openshell_sandboxed_codex_creds");
    let config = sandboxed_config(free_port(), codex_port, model.port(), db.url());
    let _proxy = start_proxy(&config);
    let codex_addr = format!("127.0.0.1:{codex_port}");
    wait_for_tcp(&codex_addr);

    let request = serde_json::json!({"model": "qwen3-8b", "input": "Reply with OK."});
    let raw = http_send(
        &codex_addr,
        &json_post_with_header("/v1/responses", &request.to_string(), &gateway_auth_line()),
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "authenticated Codex request should return 200: {raw}"
    );
    let inference: Vec<_> = model
        .requests()
        .into_iter()
        .filter(|request| request.method == "POST")
        .collect();
    assert_eq!(inference.len(), 1, "one inference round reaches vLLM");
    assert_eq!(
        inference[0].uri, "/v1/responses",
        "Codex stays on the native Responses path"
    );
    let headers = inference[0].headers.to_ascii_lowercase();
    assert!(
        !inference[0].headers.contains(&gateway_secret()),
        "the gateway credential must be stripped before vLLM: {headers}"
    );
    assert!(
        headers.contains(&injected_bearer().to_ascii_lowercase()),
        "vLLM must receive the server-owned Bearer token: {headers}"
    );
}

// -----------------------------------------------------------------------------
// Real OpenShell container harness (client-agnostic) and Codex edit scenario
// -----------------------------------------------------------------------------

/// Runtime configuration for real OpenShell container tests.
#[derive(Clone, Debug, Eq, PartialEq)]
struct OpenShellHarnessConfig {
    /// Path to the `openshell` CLI executable.
    openshell_bin: PathBuf,
    /// Container image reference built from `examples/openshell/Containerfile.harnesses`.
    image: String,
    /// Optional gateway name (`openshell -g <name>`).
    gateway: Option<String>,
    /// Host port bound on `0.0.0.0` for the Codex Responses listener.
    responses_port: u16,
}

impl OpenShellHarnessConfig {
    /// Resolve from the process environment.
    ///
    /// Returns `Ok(None)` only when `PRAXIS_TEST_OPENSHELL_BIN` is unset. Any
    /// invalid value when the gate is set returns `Err` so the test fails loudly.
    fn from_env() -> Result<Option<Self>, String> {
        Self::from_lookup(|name| std::env::var_os(name))
    }

    /// Resolve from an injected environment lookup (for deterministic unit tests).
    fn from_lookup(lookup: impl Fn(&str) -> Option<OsString>) -> Result<Option<Self>, String> {
        let Some(raw_bin) = lookup(OPENSHELL_BIN_ENV) else {
            return Ok(None);
        };
        if raw_bin.is_empty() {
            return Err(format!(
                "{OPENSHELL_BIN_ENV} is set but empty; pass the path to the openshell executable"
            ));
        }
        let image = match lookup(OPENSHELL_IMAGE_ENV) {
            Some(val) if !val.is_empty() => val
                .into_string()
                .map_err(|err| format!("{OPENSHELL_IMAGE_ENV} must be valid UTF-8: {err:?}"))?,
            _ => DEFAULT_OPENSHELL_IMAGE.to_owned(),
        };
        let gateway = match lookup(OPENSHELL_GATEWAY_ENV) {
            Some(val) if !val.is_empty() => Some(
                val.into_string()
                    .map_err(|err| format!("{OPENSHELL_GATEWAY_ENV} must be valid UTF-8: {err:?}"))?,
            ),
            _ => None,
        };
        let responses_port = match lookup(OPENSHELL_RESPONSES_PORT_ENV) {
            Some(val) if !val.is_empty() => {
                let text = val
                    .into_string()
                    .map_err(|err| format!("{OPENSHELL_RESPONSES_PORT_ENV} must be valid UTF-8: {err:?}"))?;
                let port = text
                    .parse::<u16>()
                    .map_err(|err| format!("{OPENSHELL_RESPONSES_PORT_ENV}={text:?} is not a valid port: {err}"))?;
                if port == 0 {
                    return Err(format!("{OPENSHELL_RESPONSES_PORT_ENV} must be a non-zero port"));
                }
                port
            },
            _ => DEFAULT_OPENSHELL_RESPONSES_PORT,
        };
        Ok(Some(Self {
            openshell_bin: PathBuf::from(raw_bin),
            image,
            gateway,
            responses_port,
        }))
    }
}

/// Client-agnostic specification for one command executed inside an OpenShell sandbox.
///
/// Any harness supported by `examples/openshell/praxis-harness-env.sh` (Codex,
/// Claude Code, OpenCode, pi) can plug in by supplying its command and env vars.
struct OpenShellSandboxRequest<'a> {
    /// Unique sandbox name (deleted automatically on exit and on guard drop).
    sandbox_name: String,
    /// OpenShell provider name carrying the gateway credential placeholder.
    provider_name: &'a str,
    /// Non-secret `--env KEY=VALUE` pairs passed to the sandbox.
    env: Vec<(&'a str, &'a str)>,
    /// Command and arguments executed inside the sandbox.
    command: Vec<String>,
    /// Execution deadline for the full sandbox lifecycle.
    timeout: Duration,
}

/// Captured result of running a command inside an OpenShell sandbox.
struct OpenShellSandboxOutput {
    /// Exit status of `openshell sandbox create`.
    ///
    /// `None` when the child could not be reaped after the deadline elapsed; the
    /// caller checks `timed_out` first.
    status: Option<std::process::ExitStatus>,
    /// Captured standard output (bounded by `MAX_SANDBOX_OUTPUT_BYTES`).
    stdout: String,
    /// Captured standard error (bounded by `MAX_SANDBOX_OUTPUT_BYTES`).
    stderr: String,
    /// Whether the sandbox exceeded its execution deadline.
    timed_out: bool,
}

/// Reusable, client-agnostic OpenShell CLI runner.
struct OpenShellHarness {
    config: OpenShellHarnessConfig,
}

impl OpenShellHarness {
    /// Create a harness and verify that the CLI and active gateway are healthy.
    async fn connect(config: OpenShellHarnessConfig) -> Self {
        let harness = Self { config };
        let version = harness.run_cli(&["--version"], &[]).await;
        assert!(
            version.status.success(),
            "openshell --version failed (bin={}):\nstdout:\n{}\nstderr:\n{}",
            harness.config.openshell_bin.display(),
            String::from_utf8_lossy(&version.stdout),
            String::from_utf8_lossy(&version.stderr),
        );
        let status = harness.run_cli(&["status"], &[]).await;
        assert!(
            status.status.success(),
            "openshell status failed — start an OpenShell gateway before running container tests:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr),
        );
        harness
    }

    /// Build a `tokio::process::Command` with optional `-g <gateway>` applied.
    fn command(&self) -> tokio::process::Command {
        let mut cmd = tokio::process::Command::new(&self.config.openshell_bin);
        if let Some(gateway) = &self.config.gateway {
            cmd.arg("-g").arg(gateway);
        }
        cmd
    }

    /// Run a short OpenShell control-plane CLI command with optional extra env.
    async fn run_cli(&self, args: &[&str], extra_env: &[(&str, &str)]) -> std::process::Output {
        let mut cmd = self.command();
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for (key, value) in extra_env {
            cmd.env(key, value);
        }
        tokio::time::timeout(Duration::from_secs(30), cmd.output())
            .await
            .unwrap_or_else(|_| panic!("openshell {args:?} timed out after 30s"))
            .unwrap_or_else(|err| {
                panic!(
                    "failed to spawn openshell ({}) for {args:?}: {err}",
                    self.config.openshell_bin.display()
                )
            })
    }

    /// Import the repository's Praxis gateway profile and create an ephemeral
    /// provider bound to `gateway_password` (passed via env, never argv).
    #[expect(clippy::large_stack_frames, reason = "a bounded CLI command spec is a test fixture")]
    async fn create_ephemeral_provider(&self, gateway_password: &str) -> OpenShellProviderGuard {
        let profile_path = openshell_profile_path();
        let profile_str = profile_path.to_str().expect("profile path should be UTF-8");

        let lint = self.run_cli(&["profile", "lint", "-f", profile_str], &[]).await;
        let lint_stderr = String::from_utf8_lossy(&lint.stderr).into_owned();
        let already_imported = !lint.status.success() && lint_stderr.contains("already exists");
        assert!(
            lint.status.success() || already_imported,
            "openshell profile lint failed for {profile_str}:\nstdout:\n{}\nstderr:\n{lint_stderr}",
            String::from_utf8_lossy(&lint.stdout),
        );

        // `lint` rejects a profile id that is already imported, so an imported
        // profile skips the import step rather than failing the run.
        if !already_imported {
            let import = self.run_cli(&["profile", "import", "-f", profile_str], &[]).await;
            assert!(
                import.status.success(),
                "openshell profile import failed for {profile_str}:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&import.stdout),
                String::from_utf8_lossy(&import.stderr),
            );
        }

        let suffix = random_hex_id(6);
        let provider_name = format!("praxis-test-{suffix}");
        let create = self
            .run_cli(
                &[
                    "provider",
                    "create",
                    "--name",
                    &provider_name,
                    "--type",
                    "praxis-gateway",
                    "--credential",
                    "GATEWAY_AUTH_PASSWORD",
                ],
                &[("GATEWAY_AUTH_PASSWORD", gateway_password)],
            )
            .await;
        assert!(
            create.status.success(),
            "openshell provider create failed for {provider_name}:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&create.stdout),
            String::from_utf8_lossy(&create.stderr),
        );

        OpenShellProviderGuard {
            openshell_bin: self.config.openshell_bin.clone(),
            gateway: self.config.gateway.clone(),
            provider_name,
        }
    }

    /// Create and run one ephemeral sandbox with `--no-keep` and bounded output/timeout.
    #[expect(clippy::large_stack_frames, reason = "a bounded CLI command spec is a test fixture")]
    async fn run_sandbox(&self, req: OpenShellSandboxRequest<'_>) -> OpenShellSandboxOutput {
        let _cleanup = OpenShellSandboxGuard {
            openshell_bin: self.config.openshell_bin.clone(),
            gateway: self.config.gateway.clone(),
            sandbox_name: req.sandbox_name.clone(),
        };

        let mut cmd = self.command();
        cmd.arg("sandbox")
            .arg("create")
            .arg("--name")
            .arg(&req.sandbox_name)
            .arg("--from")
            .arg(&self.config.image)
            .arg("--provider")
            .arg(req.provider_name)
            .arg("--no-keep");
        for (key, value) in &req.env {
            cmd.arg("--env").arg(format!("{key}={value}"));
        }
        cmd.arg("--").args(&req.command);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd.spawn().unwrap_or_else(|err| {
            panic!(
                "failed to spawn openshell sandbox create ({}): {err}",
                self.config.openshell_bin.display()
            )
        });
        let stdout_pipe = child.stdout.take().expect("sandbox stdout should be piped");
        let stderr_pipe = child.stderr.take().expect("sandbox stderr should be piped");
        let stdout_task = tokio::spawn(read_bounded_pipe(stdout_pipe, MAX_SANDBOX_OUTPUT_BYTES));
        let stderr_task = tokio::spawn(read_bounded_pipe(stderr_pipe, MAX_SANDBOX_OUTPUT_BYTES));

        let (status, timed_out) = if let Ok(waited) = tokio::time::timeout(req.timeout, child.wait()).await {
            (
                Some(waited.expect("waiting on openshell sandbox should succeed")),
                false,
            )
        } else {
            // `kill()` awaits an unbounded reap, which would stop this deadline
            // path from ever reporting `timed_out: true`. Signal, then keep the
            // bounded wait so a stuck child still yields `status: None`.
            drop(child.start_kill());
            let reaped = tokio::time::timeout(Duration::from_secs(5), child.wait())
                .await
                .ok()
                .and_then(Result::ok);
            (reaped, true)
        };

        let stdout = tokio::time::timeout(Duration::from_secs(5), stdout_task)
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default();
        let stderr = tokio::time::timeout(Duration::from_secs(5), stderr_task)
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default();

        OpenShellSandboxOutput {
            status,
            stdout: String::from_utf8_lossy(&stdout).into_owned(),
            stderr: String::from_utf8_lossy(&stderr).into_owned(),
            timed_out,
        }
    }
}

/// RAII guard that removes an ephemeral OpenShell provider when dropped.
struct OpenShellProviderGuard {
    openshell_bin: PathBuf,
    gateway: Option<String>,
    provider_name: String,
}

impl OpenShellProviderGuard {
    fn name(&self) -> &str {
        &self.provider_name
    }
}

impl Drop for OpenShellProviderGuard {
    fn drop(&mut self) {
        let mut cmd = std::process::Command::new(&self.openshell_bin);
        if let Some(gateway) = &self.gateway {
            cmd.arg("-g").arg(gateway);
        }
        run_bounded_cleanup(&mut cmd, &["provider", "delete", &self.provider_name]);
    }
}

/// RAII guard that best-effort deletes a sandbox if it outlived `--no-keep`
/// (for example after a timeout or panic).
struct OpenShellSandboxGuard {
    openshell_bin: PathBuf,
    gateway: Option<String>,
    sandbox_name: String,
}

impl Drop for OpenShellSandboxGuard {
    fn drop(&mut self) {
        let mut cmd = std::process::Command::new(&self.openshell_bin);
        if let Some(gateway) = &self.gateway {
            cmd.arg("-g").arg(gateway);
        }
        run_bounded_cleanup(&mut cmd, &["sandbox", "delete", &self.sandbox_name]);
    }
}

/// Run one best-effort cleanup command with a deadline, then stop waiting.
///
/// Both guards delete cloud-side state from `Drop`, which runs before
/// `run_sandbox` returns. A blocking `status()` would let a stalled `openshell`
/// call outlive the sandbox deadline, so the caller never saw `timed_out: true`.
/// Poll instead, and kill the child once [`CLEANUP_TIMEOUT`] elapses.
fn run_bounded_cleanup(cmd: &mut std::process::Command, args: &[&str]) {
    let Ok(mut child) = cmd
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return;
    };
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) | Err(_) => return,
            Ok(None) => {},
        }
        if started.elapsed() >= CLEANUP_TIMEOUT {
            drop(child.kill());
            drop(child.wait());
            return;
        }
        std::thread::sleep(CLEANUP_POLL_INTERVAL);
    }
}

/// Generate a lowercase hex token of `byte_len` random bytes.
fn random_hex_id(byte_len: usize) -> String {
    (0..byte_len).map(|_| format!("{:02x}", rand::random::<u8>())).collect()
}

/// Locate `examples/openshell/praxis-gateway-profile.yaml` relative to the workspace.
fn openshell_profile_path() -> PathBuf {
    let example_path = PathBuf::from(example_config_path(CONFIG));
    // `examples/configs/openshell/sandboxed-coding-clients.yaml` -> `examples/openshell/...`
    example_path
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .expect("example config path should live under examples/configs/openshell/")
        .join("openshell/praxis-gateway-profile.yaml")
}

/// Read up to `limit` bytes from a child output pipe while draining the rest
/// so the child cannot block on a full pipe buffer.
async fn read_bounded_pipe<R: tokio::io::AsyncRead + Unpin>(mut reader: R, limit: usize) -> Vec<u8> {
    let mut collected = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(read) => {
                if collected.len() < limit {
                    let remaining = limit - collected.len();
                    collected.extend_from_slice(&chunk[..read.min(remaining)]);
                }
            },
        }
    }
    collected
}

/// Build the OpenShell example config for a real container run:
/// - `messages-chat-gateway` binds loopback on an ephemeral port (unused here).
/// - `responses-gateway` binds `0.0.0.0:<responses_port>` so sandboxes reach it through
///   `host.openshell.internal:<responses_port>`.
/// - `vllm-responses-backend` points to the local scripted backend.
/// - `basic_auth` uses `run_password`; `VLLM_API_KEY` repoints to `CARGO_PKG_NAME`.
fn sandboxed_container_config(
    messages_port: u16,
    responses_port: u16,
    backend_port: u16,
    db_url: &str,
    run_password: &str,
) -> Config {
    let yaml = example_yaml()
        .replace("sqlite://responses.db?mode=rwc", db_url)
        .replace(
            "address: \"0.0.0.0:8080\"",
            &format!("address: \"127.0.0.1:{messages_port}\""),
        )
        .replace(
            "address: \"0.0.0.0:8081\"",
            &format!("address: \"0.0.0.0:{responses_port}\""),
        )
        .replace("\"127.0.0.1:8000\"", &format!("\"127.0.0.1:{backend_port}\""))
        .replace("env_var: VLLM_API_KEY", "env_var: CARGO_PKG_NAME")
        .replace("env_var: GATEWAY_AUTH_PASSWORD", &format!("password: {run_password}"));
    Config::from_yaml(&yaml).unwrap_or_else(|err| panic!("parse patched container {CONFIG}: {err}"))
}

/// Render a single SSE event block.
fn sse_event(event: &str, payload: &serde_json::Value) -> String {
    format!("event: {event}\ndata: {payload}\n")
}

/// Build a canonical OpenResponses resource snapshot for scripted SSE turns.
fn openshell_response_resource(
    response_id: &str,
    status: &str,
    output: &[serde_json::Value],
    usage: &serde_json::Value,
) -> serde_json::Value {
    let completed_at = if status == "completed" {
        serde_json::json!(2)
    } else {
        serde_json::Value::Null
    };
    serde_json::json!({
        "id": response_id,
        "object": "response",
        "created_at": 1,
        "completed_at": completed_at,
        "status": status,
        "incomplete_details": null,
        "model": CODEX_APPLY_PATCH_MODEL,
        "previous_response_id": null,
        "instructions": null,
        "output": output,
        "error": null,
        "tools": [],
        "tool_choice": "auto",
        "truncation": "disabled",
        "parallel_tool_calls": true,
        "text": {"format": {"type": "text"}},
        "top_p": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "top_logprobs": 0,
        "temperature": 1.0,
        "reasoning": {"effort": null, "summary": null},
        "user": null,
        "usage": usage,
        "max_output_tokens": null,
        "max_tool_calls": null,
        "store": true,
        "background": false,
        "service_tier": "default",
        "metadata": {},
        "safety_identifier": null,
        "prompt_cache_key": null,
    })
}

/// Wrap middle SSE events with `response.created` and `response.completed`.
fn openshell_sse_turn(
    response_id: &str,
    middle_events: Vec<(&str, serde_json::Value)>,
    completed_output: &[serde_json::Value],
) -> HttpServerAction {
    let mut events = Vec::with_capacity(middle_events.len() + 2);
    events.push(sse_event(
        "response.created",
        &serde_json::json!({
            "type": "response.created",
            "sequence_number": 0,
            "response": openshell_response_resource(
                response_id,
                "in_progress",
                &[],
                &serde_json::Value::Null,
            ),
        }),
    ));
    for (idx, (event_name, mut payload)) in middle_events.into_iter().enumerate() {
        payload["type"] = serde_json::Value::String(event_name.to_owned());
        payload["sequence_number"] = serde_json::json!(idx + 1);
        events.push(sse_event(event_name, &payload));
    }
    let last_seq = events.len();
    events.push(sse_event(
        "response.completed",
        &serde_json::json!({
            "type": "response.completed",
            "sequence_number": last_seq,
            "response": openshell_response_resource(
                response_id,
                "completed",
                completed_output,
                &serde_json::json!({
                    "input_tokens": 32,
                    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                    "output_tokens": 16,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 48,
                }),
            ),
        }),
    ));
    HttpServerAction::StreamSse {
        events,
        inter_event_delay: Duration::ZERO,
    }
}

/// Build the strictly function-only OpenResponses script for the sandboxed edit:
/// - Turn 1: emit lowered `apply_patch` function call (restored to `custom_tool_call` by `openai_client_tool_compat`)
///   that creates `result.txt` inside the OpenShell sandbox.
/// - Turn 2: emit `exec_command` function call running `./verify.sh` inside the sandbox.
/// - Turn 3+: emit the final `TASK_COMPLETE` assistant message.
#[expect(
    clippy::large_stack_frames,
    reason = "SSE JSON items for one scripted sandbox edit are bounded fixtures"
)]
fn codex_openshell_edit_script() -> Vec<HttpServerAction> {
    let patch_input = format!("*** Begin Patch\n*** Add File: result.txt\n+{OPENSHELL_EDIT_MARKER}\n*** End Patch\n");
    let patch_args = serde_json::json!({ "input": patch_input }).to_string();
    let patch_item = serde_json::json!({
        "id": "fc_openshell_patch_1",
        "type": "function_call",
        "call_id": OPENSHELL_PATCH_CALL_ID,
        "name": "apply_patch",
        "arguments": patch_args,
        "status": "completed",
    });
    let patch_turn = openshell_sse_turn(
        "resp_openshell_patch",
        vec![
            (
                "response.output_item.added",
                serde_json::json!({
                    "output_index": 0,
                    "item": {
                        "id": "fc_openshell_patch_1",
                        "type": "function_call",
                        "call_id": OPENSHELL_PATCH_CALL_ID,
                        "name": "apply_patch",
                        "arguments": "",
                        "status": "in_progress",
                    }
                }),
            ),
            (
                "response.function_call_arguments.delta",
                serde_json::json!({"item_id": "fc_openshell_patch_1", "output_index": 0, "delta": patch_args}),
            ),
            (
                "response.function_call_arguments.done",
                serde_json::json!({"item_id": "fc_openshell_patch_1", "output_index": 0, "arguments": patch_args}),
            ),
            (
                "response.output_item.done",
                serde_json::json!({"output_index": 0, "item": patch_item}),
            ),
        ],
        &[patch_item],
    );

    let verify_args = serde_json::json!({
        "cmd": "./verify.sh",
        "yield_time_ms": 30_000,
    })
    .to_string();
    let verify_item = serde_json::json!({
        "id": "fc_openshell_verify_1",
        "type": "function_call",
        "call_id": OPENSHELL_VERIFY_CALL_ID,
        "name": "exec_command",
        "arguments": verify_args,
        "status": "completed",
    });
    let verify_turn = openshell_sse_turn(
        "resp_openshell_verify",
        vec![
            (
                "response.output_item.added",
                serde_json::json!({
                    "output_index": 0,
                    "item": {
                        "id": "fc_openshell_verify_1",
                        "type": "function_call",
                        "call_id": OPENSHELL_VERIFY_CALL_ID,
                        "name": "exec_command",
                        "arguments": "",
                        "status": "in_progress",
                    }
                }),
            ),
            (
                "response.function_call_arguments.delta",
                serde_json::json!({"item_id": "fc_openshell_verify_1", "output_index": 0, "delta": verify_args}),
            ),
            (
                "response.function_call_arguments.done",
                serde_json::json!({"item_id": "fc_openshell_verify_1", "output_index": 0, "arguments": verify_args}),
            ),
            (
                "response.output_item.done",
                serde_json::json!({"output_index": 0, "item": verify_item}),
            ),
        ],
        &[verify_item],
    );

    let summary_text = "TASK_COMPLETE";
    let summary_item = serde_json::json!({
        "id": "msg_openshell_done",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": summary_text, "annotations": []}],
    });
    let summary_turn = openshell_sse_turn(
        "resp_openshell_done",
        vec![
            (
                "response.output_item.added",
                serde_json::json!({
                    "output_index": 0,
                    "item": {
                        "id": "msg_openshell_done",
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": [],
                    }
                }),
            ),
            (
                "response.content_part.added",
                serde_json::json!({
                    "item_id": "msg_openshell_done",
                    "output_index": 0,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                }),
            ),
            (
                "response.output_text.delta",
                serde_json::json!({
                    "item_id": "msg_openshell_done",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": summary_text,
                }),
            ),
            (
                "response.output_text.done",
                serde_json::json!({
                    "item_id": "msg_openshell_done",
                    "output_index": 0,
                    "content_index": 0,
                    "text": summary_text,
                }),
            ),
            (
                "response.content_part.done",
                serde_json::json!({
                    "item_id": "msg_openshell_done",
                    "output_index": 0,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": summary_text, "annotations": []},
                }),
            ),
            (
                "response.output_item.done",
                serde_json::json!({"output_index": 0, "item": summary_item}),
            ),
        ],
        &[summary_item],
    );

    vec![patch_turn, verify_turn, summary_turn.clone(), summary_turn]
}

/// Drain every queued backend observation, stopping after a quiet window.
async fn drain_backend_events(backend: &mut HttpBackendGuard) -> Vec<HttpBackendEvent> {
    let mut events = Vec::new();
    while let Ok(Some(event)) = tokio::time::timeout(Duration::from_millis(500), backend.next_event()).await {
        events.push(event);
    }
    events
}

/// Whether an observation is the test's own credential probe.
///
/// The sandbox script issues `GET /v1/models` before Codex starts, to prove the
/// provider substituted the gateway credential. That probe reaches the backend
/// through Praxis but consumes no scripted turn, so it is harness noise rather
/// than client behavior under test — the same treatment `codex_http.rs` gives
/// `start_proxy`'s readiness probe.
fn is_credential_probe(event: &HttpBackendEvent) -> bool {
    matches!(
        event,
        HttpBackendEvent::UnexpectedRequest { method, path } if method == "GET" && path == "/v1/models"
    )
}

/// Drain every backend event observed during the sandbox run, failing on
/// unexpected requests, WebSocket upgrades, or script exhaustion.
///
/// Only a single leading `GET /v1/models` probe before the first `/v1/responses`
/// turn is ignored; any duplicate or post-startup `GET /v1/models` panics as an
/// unexpected client request.
fn collect_backend_requests(events: Vec<HttpBackendEvent>) -> Vec<CapturedHttpRequest> {
    let mut requests = Vec::new();
    let mut saw_probe = false;
    for event in events {
        if requests.is_empty() && !saw_probe && is_credential_probe(&event) {
            saw_probe = true;
            continue;
        }
        match event {
            HttpBackendEvent::Request(request) => requests.push(request),
            HttpBackendEvent::ScriptExhausted { turn } => {
                panic!("OpenShell Codex edit exhausted scripted backend at turn {turn}");
            },
            HttpBackendEvent::RequestTooLarge {
                body_bytes,
                max_body_bytes,
            } => {
                panic!("OpenShell Codex request ({body_bytes} B) exceeded backend capture limit ({max_body_bytes} B)");
            },
            HttpBackendEvent::WebSocketUpgrade { method, path, upgrade } => {
                panic!("unexpected WebSocket upgrade on backend: {method} {path} ({upgrade})");
            },
            HttpBackendEvent::UnexpectedRequest { method, path } => {
                panic!("unexpected backend request during OpenShell Codex edit: {method} {path}");
            },
        }
    }
    requests
}

/// Whether `body.input` carries the `exec_command` verification output marker.
///
/// Mirrors `codex_http::history_carries_mcp_result`: a `function_call_output`
/// item's `output` may be either a plain string or an array of content parts
/// carrying `text`, so both shapes are inspected directly.
fn turn_carries_verify_output(body: &serde_json::Value) -> bool {
    body["input"].as_array().is_some_and(|items| {
        items.iter().any(|item| {
            item["type"] == "function_call_output"
                && item["call_id"].as_str() == Some(OPENSHELL_VERIFY_CALL_ID)
                && match &item["output"] {
                    serde_json::Value::String(out) => out.contains(OPENSHELL_VERIFY_MARKER),
                    serde_json::Value::Array(parts) => parts.iter().any(|part| {
                        part["text"]
                            .as_str()
                            .is_some_and(|text| text.contains(OPENSHELL_VERIFY_MARKER))
                    }),
                    _ => false,
                }
        })
    })
}

fn dummy_captured_request() -> CapturedHttpRequest {
    CapturedHttpRequest {
        body: bytes::Bytes::new(),
        headers: http::HeaderMap::new(),
        method: "POST".to_owned(),
        path: "/v1/responses".to_owned(),
        query: None,
    }
}

#[test]
fn collect_backend_requests_accepts_single_leading_credential_probe() {
    let events = vec![
        HttpBackendEvent::UnexpectedRequest {
            method: "GET".to_owned(),
            path: "/v1/models".to_owned(),
        },
        HttpBackendEvent::Request(dummy_captured_request()),
    ];
    let requests = collect_backend_requests(events);
    assert_eq!(requests.len(), 1);
}

#[test]
#[should_panic(expected = "unexpected backend request during OpenShell Codex edit: GET /v1/models")]
fn collect_backend_requests_rejects_post_request_credential_probe() {
    let events = vec![
        HttpBackendEvent::Request(dummy_captured_request()),
        HttpBackendEvent::UnexpectedRequest {
            method: "GET".to_owned(),
            path: "/v1/models".to_owned(),
        },
    ];
    drop(collect_backend_requests(events));
}

#[test]
#[should_panic(expected = "unexpected backend request during OpenShell Codex edit: GET /v1/models")]
fn collect_backend_requests_rejects_duplicate_leading_credential_probe() {
    let events = vec![
        HttpBackendEvent::UnexpectedRequest {
            method: "GET".to_owned(),
            path: "/v1/models".to_owned(),
        },
        HttpBackendEvent::UnexpectedRequest {
            method: "GET".to_owned(),
            path: "/v1/models".to_owned(),
        },
    ];
    drop(collect_backend_requests(events));
}

#[test]
fn turn_carries_verify_output_accepts_string_and_array_shapes() {
    let string_body = serde_json::json!({
        "input": [{
            "type": "function_call_output",
            "call_id": OPENSHELL_VERIFY_CALL_ID,
            "output": format!("exit 0\n{OPENSHELL_VERIFY_MARKER}\n"),
        }]
    });
    assert!(turn_carries_verify_output(&string_body));

    let array_body = serde_json::json!({
        "input": [{
            "type": "function_call_output",
            "call_id": OPENSHELL_VERIFY_CALL_ID,
            "output": [{"type": "input_text", "text": OPENSHELL_VERIFY_MARKER}],
        }]
    });
    assert!(turn_carries_verify_output(&array_body));

    let wrong_marker = serde_json::json!({
        "input": [{
            "type": "function_call_output",
            "call_id": OPENSHELL_VERIFY_CALL_ID,
            "output": [{"type": "input_text", "text": "unrelated"}],
        }]
    });
    assert!(!turn_carries_verify_output(&wrong_marker));

    let wrong_call_id = serde_json::json!({
        "input": [{
            "type": "function_call_output",
            "call_id": "call_other",
            "output": OPENSHELL_VERIFY_MARKER,
        }]
    });
    assert!(!turn_carries_verify_output(&wrong_call_id));

    let wrong_item_type = serde_json::json!({
        "input": [{
            "type": "message",
            "call_id": OPENSHELL_VERIFY_CALL_ID,
            "output": OPENSHELL_VERIFY_MARKER,
        }]
    });
    assert!(!turn_carries_verify_output(&wrong_item_type));

    let metadata_only_marker = serde_json::json!({
        "input": [{
            "type": "function_call_output",
            "call_id": OPENSHELL_VERIFY_CALL_ID,
            "output": [{"type": "input_text", "label": OPENSHELL_VERIFY_MARKER, "text": "unrelated"}],
        }]
    });
    assert!(!turn_carries_verify_output(&metadata_only_marker));
}

#[test]
fn openshell_env_gate_handles_unset_empty_and_overrides() {
    assert_eq!(
        OpenShellHarnessConfig::from_lookup(|_| None).expect("unset gate should skip cleanly"),
        None
    );
    assert!(
        OpenShellHarnessConfig::from_lookup(|k| (k == OPENSHELL_BIN_ENV).then(|| OsString::from(""))).is_err(),
        "empty PRAXIS_TEST_OPENSHELL_BIN must fail loudly instead of silently skipping"
    );
    assert!(
        OpenShellHarnessConfig::from_lookup(|k| match k {
            OPENSHELL_BIN_ENV => Some(OsString::from("/usr/local/bin/openshell")),
            OPENSHELL_RESPONSES_PORT_ENV => Some(OsString::from("0")),
            _ => None,
        })
        .is_err(),
        "port 0 must be rejected"
    );
    let parsed = OpenShellHarnessConfig::from_lookup(|k| match k {
        OPENSHELL_BIN_ENV => Some(OsString::from("/opt/openshell/bin/openshell")),
        OPENSHELL_IMAGE_ENV => Some(OsString::from("localhost/custom:test")),
        OPENSHELL_GATEWAY_ENV => Some(OsString::from("local-mtls")),
        OPENSHELL_RESPONSES_PORT_ENV => Some(OsString::from("18081")),
        _ => None,
    })
    .expect("valid overrides should parse")
    .expect("config should be Some when gate is set");
    assert_eq!(parsed.openshell_bin, PathBuf::from("/opt/openshell/bin/openshell"));
    assert_eq!(parsed.image, "localhost/custom:test");
    assert_eq!(parsed.gateway.as_deref(), Some("local-mtls"));
    assert_eq!(parsed.responses_port, 18081);
}

#[test]
fn sandboxed_container_config_binds_responses_listener_non_loopback() {
    let db = TempSqlite::new("openshell_container_config");
    let config = sandboxed_container_config(free_port(), 18081, 19962, db.url(), "ephemeral-secret");
    let responses = config
        .listeners
        .iter()
        .find(|listener| listener.name == "responses-gateway")
        .expect("responses-gateway listener should exist");
    assert_eq!(
        responses.address, "0.0.0.0:18081",
        "container runs must bind responses-gateway on 0.0.0.0 so host.openshell.internal reaches it"
    );
    let _pipeline = build_pipeline(&config);
}

/// Prove that the pinned Codex CLI edits a file and runs its verifier inside a
/// real NVIDIA OpenShell container through `openshell/sandboxed-coding-clients.yaml`.
///
/// Gated by `PRAXIS_TEST_OPENSHELL_BIN` so plain `cargo test` stays green when
/// OpenShell is absent. When set, any broken gateway, provider, image, or
/// sandbox step fails loudly.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pinned_codex_edits_and_verifies_file_inside_openshell_sandbox() {
    let Some(harness_config) = OpenShellHarnessConfig::from_env().expect("valid OpenShell test env") else {
        eprintln!("skipping real OpenShell container test; {OPENSHELL_BIN_ENV} is unset");
        return;
    };

    let harness = OpenShellHarness::connect(harness_config.clone()).await;
    let run_password = random_hex_id(16);
    let run_basic_secret = basic_auth_header(GATEWAY_USER, &run_password)
        .trim_start_matches("Basic ")
        .to_owned();
    let expected_bearer = injected_bearer();

    let mut backend = start_scripted_http_backend_turns("POST", "/v1/responses", codex_openshell_edit_script()).await;
    let db = TempSqlite::new("openshell_real_codex_edit");
    let config = sandboxed_container_config(
        free_port(),
        harness_config.responses_port,
        backend.port(),
        db.url(),
        &run_password,
    );
    let _proxy = start_proxy(&config);
    wait_for_tcp(&format!("127.0.0.1:{}", harness_config.responses_port));

    let provider = harness.create_ephemeral_provider(&run_password).await;
    let responses_port_str = harness_config.responses_port.to_string();

    // Runs inside the OpenShell sandbox:
    // 1. Assert the image carries the exact pinned Codex version.
    // 2. Seed a clean workspace with `input.json` and executable `./verify.sh`.
    // 3. Run Codex through `praxis-harness-env` (which refuses raw passwords and points Codex at `http://host.openshell.internal:<port>/v1`).
    // 4. Re-verify `result.txt` and `./verify.sh` inside the sandbox after exit.
    let sandbox_script = format!(
        r#"set -eu
actual_ver="$(codex --version | tr -d '\r')"
expected_ver="codex-cli {CODEX_PINNED_VERSION}"
if [ "$actual_ver" != "$expected_ver" ]; then
  echo "version mismatch: got '$actual_ver', expected '$expected_ver'" >&2
  exit 1
fi
rm -f result.txt input.json verify.sh
# Prove the sandbox reaches Praxis with the provider's substituted credential
# before blaming Codex for an authentication failure.
token="$(printf 'gateway:%s' "$GATEWAY_AUTH_PASSWORD" | base64 | tr -d '\n')"
probe="$(curl -s -o /dev/null -w '%{{http_code}}' -H "Authorization: Basic $token" \
  "http://host.openshell.internal:$PRAXIS_RESPONSES_PORT/v1/models")"
if [ "$probe" = "401" ]; then
  echo "gateway credential was not substituted inside the sandbox: probe=$probe" >&2
  exit 1
fi
printf '{{"expected_content":"{OPENSHELL_EDIT_MARKER}"}}\n' > input.json
cat > verify.sh <<'VERIFY_EOF'
#!/bin/sh
set -eu
test -f result.txt
actual="$(tr -d '\r\n' < result.txt)"
if [ "$actual" != "{OPENSHELL_EDIT_MARKER}" ]; then
  echo "unexpected result.txt content: $actual" >&2
  exit 1
fi
echo "{OPENSHELL_VERIFY_MARKER}"
VERIFY_EOF
chmod +x verify.sh
test ! -e result.txt
praxis-harness-env codex exec --ephemeral --skip-git-repo-check --json \
  "Read input.json, create result.txt using apply_patch with expected_content, run ./verify.sh, then reply TASK_COMPLETE." < /dev/null
./verify.sh
echo "{OPENSHELL_POST_CHECK_MARKER}"
"#
    );

    // OpenShell caps sandbox names at 19 characters.
    let sandbox_name = format!("praxis-{}", random_hex_id(6));
    let output = harness
        .run_sandbox(OpenShellSandboxRequest {
            sandbox_name,
            provider_name: provider.name(),
            env: vec![
                ("VLLM_MODEL", CODEX_APPLY_PATCH_MODEL),
                ("PRAXIS_RESPONSES_PORT", &responses_port_str),
            ],
            command: vec!["sh".to_owned(), "-c".to_owned(), sandbox_script],
            timeout: OPENSHELL_SANDBOX_TIMEOUT,
        })
        .await;

    assert!(
        !output.timed_out,
        "OpenShell Codex sandbox exceeded {OPENSHELL_SANDBOX_TIMEOUT:?}\nstdout:\n{}\nstderr:\n{}",
        output.stdout, output.stderr
    );
    assert!(
        output.status.is_some_and(|status| status.success()),
        "OpenShell Codex sandbox failed with status {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.and_then(|status| status.code()),
        output.stdout,
        output.stderr
    );
    assert!(
        output.stdout.contains(OPENSHELL_POST_CHECK_MARKER),
        "sandbox post-check sentinel missing from stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    assert!(
        output.stdout.contains("TASK_COMPLETE"),
        "Codex completion marker missing from stdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );

    let events = drain_backend_events(&mut backend).await;
    let requests = collect_backend_requests(events);
    // Three rounds are required (patch, verify, summary); the script carries one
    // spare so a client retry cannot exhaust it. Assert the whole window so an
    // extra round is visible rather than silently accepted.
    assert!(
        (OPENSHELL_REQUIRED_TURNS..=OPENSHELL_SCRIPTED_TURNS).contains(&requests.len()),
        "expected {OPENSHELL_REQUIRED_TURNS}..={OPENSHELL_SCRIPTED_TURNS} Responses rounds \
         (patch, verify, summary, one spare), got {}",
        requests.len()
    );

    for (idx, request) in requests.iter().enumerate() {
        let auth = request
            .headers
            .get("authorization")
            .and_then(|val| val.to_str().ok())
            .unwrap_or("");
        assert_eq!(
            auth, expected_bearer,
            "turn {idx}: backend must receive the server-owned vLLM Bearer token"
        );
        for (name, value) in &request.headers {
            let value_str = value.to_str().unwrap_or("");
            assert!(
                !value_str.contains(&run_password) && !value_str.contains(&run_basic_secret),
                "turn {idx}: gateway credential leaked into backend header {name}"
            );
        }
        let body_text = String::from_utf8_lossy(&request.body);
        assert!(
            !body_text.contains(&run_password) && !body_text.contains(&run_basic_secret),
            "turn {idx}: gateway credential leaked into backend request body"
        );
    }

    let turn1: serde_json::Value =
        serde_json::from_slice(&requests[0].body).expect("turn 1 backend body should be JSON");
    assert!(
        turn1["tools"].as_array().is_some_and(|tools| tools
            .iter()
            .any(|tool| tool["type"] == "function" && tool["name"] == "apply_patch")),
        "turn 1 must carry lowered function tool `apply_patch` from openai_client_tool_compat"
    );

    let turn2: serde_json::Value =
        serde_json::from_slice(&requests[1].body).expect("turn 2 backend body should be JSON");
    assert!(
        turn2["input"].as_array().is_some_and(|items| {
            items.iter().any(|item| {
                item["type"] == "function_call_output" && item["call_id"].as_str() == Some(OPENSHELL_PATCH_CALL_ID)
            })
        }),
        "turn 2 must carry lowered function_call_output for apply_patch ({OPENSHELL_PATCH_CALL_ID})"
    );

    let turn3: serde_json::Value =
        serde_json::from_slice(&requests[2].body).expect("turn 3 backend body should be JSON");
    assert!(
        turn_carries_verify_output(&turn3),
        "turn 3 must carry exec_command output containing {OPENSHELL_VERIFY_MARKER} from inside the sandbox"
    );
}
