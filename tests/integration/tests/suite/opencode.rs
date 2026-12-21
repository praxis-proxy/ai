// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Black-box acceptance tests for the pinned OpenCode CLI executable.
//!
//! OpenCode is the third coding client documented in
//! `docs/developing/cli-vllm-through-praxis.md`, and the only one that speaks
//! OpenAI Chat Completions:
//!
//! ```text
//! OpenCode ─► Praxis (anthropic/messages-native-vllm.yaml) ─► /v1/chat/completions
//! ```
//!
//! Nothing on that path translates a body, so these tests deliberately do NOT
//! re-prove wire fidelity — that is covered deterministically, and far more
//! precisely, in `suite/examples/anthropic_messages_native_vllm.rs`. What a
//! real executable proves and a synthetic request cannot is that the two
//! credential recipes the guide publishes actually work against the pinned
//! client, end to end, through the shipped example config.
//!
//! Three lanes: the two documented recipes, plus an inversion of the primary
//! one.
//!
//! * **options-headers** — the primary lane: `provider.<id>.options.headers.Authorization` carries the gateway Basic
//!   credential, read from the environment at config-load time through `{env:PRAXIS_GATEWAY_AUTH}` substitution. The
//!   lane runs exactly the recipe the guide publishes, so it proves both the provider-options pass-through and the
//!   environment substitution end to end.
//! * **options-headers-without-env** — the same configuration with `PRAXIS_GATEWAY_AUTH` withheld, so the substitution
//!   must resolve to an empty string and the gateway must reject the turn.
//! * **headers** — the schema-native per-model `headers` map carries the same thing declaratively.
//!
//! # The credential is asserted on every request
//!
//! The lanes assert the gateway credential on EVERY captured request rather
//! than only checking the exit status: a client sub-session that silently fell
//! back to another provider would leave the first, correct request in place
//! and pass a single-request check.
//!
//! The inversion scenario
//! ([`pinned_opencode_missing_env_substitution_is_rejected`]) withholds
//! `PRAXIS_GATEWAY_AUTH` so the substitution resolves to an empty string; the
//! gateway must then reject the turn, proving the credential really comes from
//! the environment through the documented substitution and from nowhere else.
//!
//! # Running locally
//!
//! ```console
//! PRAXIS_TEST_OPENCODE_BIN="$HOME/.opencode/bin/opencode" \
//!   cargo test -p praxis-tests-integration --features store-all --test suite opencode::
//! ```
//!
//! Absent that variable the executable-backed tests return early; the offline
//! tests below still run and still catch pin, fixture, and config drift.

use std::{
    collections::HashMap,
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
    process::Stdio,
    sync::OnceLock,
    time::Duration,
};

use praxis_core::config::Config;
use praxis_test_utils::{
    CapturedChildOutput, StatefulCapturingBackend, basic_auth_header, capture_child_output,
    configure_isolated_process_group, example_config_path, free_port, patch_yaml, start_proxy,
};
use serde_json::{Value, json};
use tempfile::TempDir;

use super::harness::OPENCODE_PINNED_VERSION;

// -----------------------------------------------------------------------------
// Pins and constants
// -----------------------------------------------------------------------------

/// Environment variable holding the path to the pinned OpenCode executable.
const OPENCODE_BIN_ENV: &str = "PRAXIS_TEST_OPENCODE_BIN";
/// Shipped example config the documented OpenCode path rides.
pub(super) const EXAMPLE_CONFIG: &str = "anthropic/messages-native-vllm.yaml";
/// Pin manifest, relative to this crate's `fixtures/` directory.
pub(super) const PIN_MANIFEST: &str = "opencode-cli/pin.toml";
/// Environment variable the documented `{env:PRAXIS_GATEWAY_AUTH}`
/// substitution reads at config-load time.
pub(super) const GATEWAY_AUTH_ENV: &str = "PRAXIS_GATEWAY_AUTH";
/// The literal `{env:...}` token the documented recipe places in the config.
pub(super) const GATEWAY_AUTH_SUBSTITUTION: &str = "{env:PRAXIS_GATEWAY_AUTH}";
/// Gateway `basic_auth` username the example config configures.
pub(super) const GATEWAY_USER: &str = "gateway";
/// Provider id the OpenCode configuration declares.
pub(super) const PROVIDER_ID: &str = "praxis";
/// Served model name, addressed by the client as `<provider>/<model>`.
pub(super) const MODEL_ID: &str = "qwen3-8b";
/// Chat Completions path every request must take.
pub(super) const CHAT_PATH: &str = "/v1/chat/completions";
/// Fixed prompt. Tool use is suppressed so one scripted reply ends the turn.
pub(super) const PROMPT: &str = "Reply with exactly PONG. Do not call any tools.";
/// Text the scripted backend streams back.
pub(super) const REPLY: &str = "PONG";
/// Bound on one child run. The client is a Bun binary with a slow cold start.
pub(super) const CHILD_TIMEOUT: Duration = Duration::from_secs(90);
/// Scripted responses to queue. A trivial prompt costs two turns (a toolless
/// title turn and the main turn); the surplus absorbs any extra client chatter
/// so an exhausted script never masquerades as a protocol failure.
const SCRIPTED_RESPONSES: usize = 24;

/// Keys the pinned schema accepts on a provider model object.
///
/// The object is `additionalProperties: false`, so a key outside this set is a
/// hard startup error rather than a silently ignored setting. Mirrors
/// `[opencode.auth.headers] model_keys` in the pin manifest.
const MODEL_OBJECT_KEYS: &[&str] = &[
    "id",
    "name",
    "family",
    "release_date",
    "attachment",
    "reasoning",
    "temperature",
    "tool_call",
    "interleaved",
    "cost",
    "limit",
    "modalities",
    "experimental",
    "status",
    "provider",
    "options",
    "headers",
    "variants",
];

/// Which documented credential recipe a run exercises, including the
/// missing-credential inversion of the primary one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum AuthLane {
    /// `provider.options.headers.Authorization` carries the credential via the
    /// `{env:PRAXIS_GATEWAY_AUTH}` substitution the guide documents.
    OptionsHeaders,
    /// The options-headers recipe with [`GATEWAY_AUTH_ENV`] withheld, so the
    /// `{env:...}` substitution resolves to an empty string and no gateway
    /// credential exists: the inversion scenario proving the credential
    /// comes from the environment and nowhere else.
    OptionsHeadersWithoutEnv,
    /// A per-model `headers` map carries it declaratively.
    ModelHeaders,
}

impl AuthLane {
    /// Whether a gateway credential is expected to reach the backend.
    const fn expects_credential(self) -> bool {
        matches!(self, Self::OptionsHeaders | Self::ModelHeaders)
    }
}

// -----------------------------------------------------------------------------
// Paths, secrets, and the gateway config
// -----------------------------------------------------------------------------

/// Absolute path to a file under this crate's `fixtures/` directory.
pub(super) fn fixture_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures").join(relative)
}

/// Absolute path to the repository root.
pub(super) fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .canonicalize()
        .expect("repository root should resolve")
}

/// The text of job `job` in a GitHub Actions workflow, from its `  job:` key
/// line up to the next line indented less than the job's body.
///
/// A plain text scan is enough because the workflows keep the standard
/// two-space job keys; it scopes a pin check to one job so another job's
/// assignment cannot satisfy it.
pub(super) fn workflow_job(yaml: &str, job: &str) -> String {
    let header = format!("  {job}:");
    let mut lines = yaml.lines().skip_while(|line| line.trim_end() != header);
    let first = lines
        .next()
        .unwrap_or_else(|| panic!("workflow should define job `{job}`"));
    let body = lines.take_while(|line| line.trim_end().is_empty() || line.starts_with("    "));
    std::iter::once(first).chain(body).collect::<Vec<_>>().join("\n")
}

/// The text of the `on:` trigger `trigger` in a GitHub Actions workflow,
/// from its `  trigger:` line up to the next line indented less than the
/// trigger's body.
///
/// The same plain-text scan as [`workflow_job`]; it scopes a check to one
/// event so an identical path list under another trigger (`push:`) cannot
/// satisfy it.
pub(super) fn workflow_trigger(yaml: &str, trigger: &str) -> String {
    let header = format!("  {trigger}:");
    let mut lines = yaml.lines().skip_while(|line| line.trim_end() != header);
    let first = lines
        .next()
        .unwrap_or_else(|| panic!("workflow should define trigger `{trigger}`"));
    let body = lines.take_while(|line| line.trim_end().is_empty() || line.starts_with("    "));
    std::iter::once(first).chain(body).collect::<Vec<_>>().join("\n")
}

/// The gateway password these tests inject in place of `GATEWAY_AUTH_PASSWORD`.
///
/// Drawn once per test process from the OS RNG rather than a source literal, so
/// it is a throwaway secret scoped to this run; the config and the client read
/// the same value so they agree within a run.
pub(super) fn gateway_password() -> &'static str {
    static PASSWORD: OnceLock<String> = OnceLock::new();
    PASSWORD.get_or_init(|| {
        rand::random::<[u8; 16]>()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    })
}

/// The `Authorization` header value a trusted caller presents to the gateway.
pub(super) fn gateway_credential() -> String {
    basic_auth_header(GATEWAY_USER, gateway_password())
}

/// Replace `from` exactly once, failing loudly if the example config drifts.
///
/// A silent no-op here would build an unpatched config that still parses and
/// still serves, so the test would exercise the wrong thing rather than fail.
pub(super) fn replace_once(haystack: &str, from: &str, to: &str, what: &str) -> String {
    let count = haystack.matches(from).count();
    assert_eq!(
        count, 1,
        "{EXAMPLE_CONFIG} should contain exactly one {what} anchor ({from:?}), found {count}; \
         the example drifted and this patch no longer applies"
    );
    haystack.replace(from, to)
}

/// Build the shipped example config with ports, gateway password, and backend
/// credential patched for an in-process run.
///
/// Both secrets resolve at pipeline-build time. `std::env::set_var` is `unsafe`
/// and `unsafe_code` is denied workspace-wide, so the password is inlined and
/// `VLLM_API_KEY` is repointed at `CARGO_PKG_NAME`, which Cargo always sets for
/// a test binary. Mirrors `examples/anthropic_messages_native_vllm.rs`.
pub(super) fn gateway_config(proxy_port: u16, backend_port: u16) -> Config {
    let path = example_config_path(EXAMPLE_CONFIG);
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path}: {error}"));
    let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:8000", backend_port)]));
    let patched = replace_once(
        &patched,
        "env_var: VLLM_API_KEY",
        "env_var: CARGO_PKG_NAME",
        "backend credential",
    );
    let patched = replace_once(
        &patched,
        "env_var: GATEWAY_AUTH_PASSWORD",
        &format!("password: {}", gateway_password()),
        "gateway password",
    );
    Config::from_yaml(&patched).unwrap_or_else(|error| panic!("parse patched {EXAMPLE_CONFIG}: {error}"))
}

// -----------------------------------------------------------------------------
// Scripted Chat Completions backend
// -----------------------------------------------------------------------------

/// One scripted streaming reply.
///
/// A body beginning with `data: ` is served as `text/event-stream` and split on
/// blank lines into incremental chunks, so this exercises the streaming path the
/// client actually uses.
fn pong_sse() -> String {
    let role = json!({
        "id": "chatcmpl-opencode",
        "object": "chat.completion.chunk",
        "created": 1_677_652_288_u64,
        "model": MODEL_ID,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": REPLY}, "finish_reason": null}],
    });
    let stop = json!({
        "id": "chatcmpl-opencode",
        "object": "chat.completion.chunk",
        "created": 1_677_652_288_u64,
        "model": MODEL_ID,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
    });
    format!("data: {role}\n\ndata: {stop}\n\ndata: [DONE]\n\n")
}

/// A backend queued with enough identical replies to outlast client chatter.
pub(super) fn scripted_backend() -> StatefulCapturingBackend {
    StatefulCapturingBackend::new((0..SCRIPTED_RESPONSES).map(|_| (200, pong_sse())).collect())
}

// -----------------------------------------------------------------------------
// Client configuration
// -----------------------------------------------------------------------------

/// The provider model object, optionally carrying a `headers` map.
fn model_object(headers: Option<Value>) -> Value {
    let mut model = json!({
        "name": "Qwen3 8B",
        "limit": {"context": 32_768, "output": 8_192},
    });
    if let Some(headers) = headers {
        model["headers"] = headers;
    }
    model
}

/// The full client configuration for a lane.
///
/// The primary lane mirrors the guide exactly: the credential rides
/// `provider.<id>.options.headers.Authorization` as the literal
/// `{env:PRAXIS_GATEWAY_AUTH}` token, which OpenCode substitutes from the
/// child's environment at config-load time, so the secret never has to be
/// written into the file. Its inversion keeps the identical configuration —
/// including the substitution token — and withholds the variable at launch.
/// The per-model `headers` map is the schema-declared alternative and carries
/// the literal credential instead.
pub(super) fn client_config(base_url: &str, model: &str, lane: AuthLane) -> Value {
    let mut options = json!({"baseURL": base_url});
    if matches!(lane, AuthLane::OptionsHeaders | AuthLane::OptionsHeadersWithoutEnv) {
        options["headers"] = json!({"Authorization": GATEWAY_AUTH_SUBSTITUTION});
    }
    let headers = (lane == AuthLane::ModelHeaders).then(|| json!({"Authorization": gateway_credential()}));
    json!({
        "$schema": "https://opencode.ai/config.json",
        "autoupdate": false,
        "provider": {
            PROVIDER_ID: {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Praxis",
                "options": options,
                "models": {model: model_object(headers)},
            },
        },
    })
}

/// Seed `dir` as the client's configuration directory for `lane`.
pub(super) fn seed_config_dir(dir: &Path, base_url: &str, model: &str, lane: AuthLane) {
    std::fs::create_dir_all(dir).expect("client configuration directory should be creatable");
    let config =
        serde_json::to_string_pretty(&client_config(base_url, model, lane)).expect("client config should serialize");
    std::fs::write(dir.join("opencode.jsonc"), config).expect("client configuration should be writable");
}

/// Arguments for one headless run.
///
/// The prompt is POSITIONAL and is placed after `--`. On `run`, `-p`/
/// `--password` is the OpenCode *server* Basic-auth password, so passing the
/// prompt that way would silently send it as a credential and leave the model
/// with an empty turn. [`opencode_run_uses_positional_prompt_not_dash_p`]
/// guards this.
pub(super) fn run_args(model: &str, prompt: &str) -> Vec<String> {
    vec![
        "run".to_owned(),
        "--model".to_owned(),
        format!("{PROVIDER_ID}/{model}"),
        "--format".to_owned(),
        "json".to_owned(),
        // Diagnostics hygiene: failures are far easier to diagnose with the
        // client's own stderr log available.
        "--print-logs".to_owned(),
        "--log-level".to_owned(),
        "ERROR".to_owned(),
        "--".to_owned(),
        prompt.to_owned(),
    ]
}

// -----------------------------------------------------------------------------
// Launch
// -----------------------------------------------------------------------------

/// Launch the pinned client against `base_url` and capture its output.
/// Everything one headless run needs.
///
/// Grouped rather than passed positionally because the two lanes differ in
/// four of these fields, and a bare argument list of this width invites the
/// kind of transposition that would silently test the wrong thing.
pub(super) struct LaunchSpec<'a> {
    /// The pinned executable.
    pub(super) bin: &'a OsStr,
    /// Temporary HOME; also roots the XDG directories and the config dir.
    pub(super) home: &'a Path,
    /// Working directory for the run.
    pub(super) workspace: &'a Path,
    /// Praxis base URL, including the `/v1` suffix.
    pub(super) base_url: &'a str,
    /// Served model name, addressed as `<provider>/<model>`.
    pub(super) model: &'a str,
    /// Which credential recipe to exercise.
    pub(super) lane: AuthLane,
    /// The positional prompt.
    pub(super) prompt: &'a str,
    /// Bound on the child.
    pub(super) timeout: Duration,
}

pub(super) async fn launch(spec: LaunchSpec<'_>) -> CapturedChildOutput {
    let LaunchSpec {
        bin,
        home,
        workspace,
        base_url,
        model,
        lane,
        prompt,
        timeout,
    } = spec;
    let config_home = home.join(".config");
    seed_config_dir(&config_home.join("opencode"), base_url, model, lane);

    let mut command = tokio::process::Command::new(bin);
    command
        .args(run_args(model, prompt))
        .current_dir(workspace)
        .env_clear()
        .env("HOME", home)
        // Set the XDG roots explicitly rather than relying on HOME-derived
        // defaults, so a stray real credential store can never be reached.
        .env("XDG_CONFIG_HOME", &config_home)
        .env("XDG_DATA_HOME", home.join(".local").join("share"))
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .env("CI", "1")
        .env("TERM", "dumb")
        .env("NO_COLOR", "1")
        // Suppress the catalog, update, share, and LSP-download probes. These
        // are latency hygiene, not correctness: the client completes with no
        // egress at all, verified by running this flow in a loopback-only
        // network namespace with none of them set.
        .env("OPENCODE_DISABLE_MODELS_FETCH", "1")
        .env("OPENCODE_DISABLE_AUTOUPDATE", "1")
        .env("OPENCODE_DISABLE_SHARE", "1")
        .env("OPENCODE_DISABLE_LSP_DOWNLOAD", "1")
        // Deliberately NOT setting HTTP_PROXY/HTTPS_PROXY/ALL_PROXY to a dead
        // port, which is how `claude_code.rs` fences its client in. The CI
        // lane gets real isolation from a network namespace with no default
        // route, which is a hard guarantee rather than an advisory one, and a
        // dead proxy would only add connection-setup latency to a run that
        // needs no egress beyond the loopback backend.
        //
        // STDIN MUST BE NULL. With stdin open the client logs `init` and then
        // blocks forever, before issuing a single request, even though the
        // prompt was supplied as an argument.
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    if lane == AuthLane::OptionsHeaders {
        // Read at config-load time by the documented `{env:...}`
        // substitution. Withheld on the OptionsHeadersWithoutEnv lane, it
        // resolves to an empty string and the gateway rejects the turn with
        // a bare 401 — the inversion scenario relies on exactly that.
        command.env(GATEWAY_AUTH_ENV, gateway_credential());
    }
    configure_isolated_process_group(&mut command);

    let child = command.spawn().expect("pinned OpenCode executable should start");
    capture_child_output(child, timeout).await
}

/// Assert the child finished within its bound, surfacing both pipes on failure.
pub(super) fn assert_not_timed_out(output: &CapturedChildOutput, scenario: &str) {
    assert!(
        !output.timed_out,
        "{scenario}: OpenCode exceeded {CHILD_TIMEOUT:?}. If no request reached the backend, \
         check that stdin is /dev/null — the client blocks indefinitely otherwise.\n\
         STDOUT:\n{}\nSTDERR:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

// -----------------------------------------------------------------------------
// Client event trace
// -----------------------------------------------------------------------------

/// The client's `--format json` event stream.
///
/// Deliberately lenient: it keeps only lines that parse as JSON objects and
/// asserts nothing about the schema beyond the `type` discriminant. Hard
/// assertions on event shape break on every client release and would make this
/// suite a liability rather than a guard.
pub(super) struct OpenCodeTrace {
    events: Vec<Value>,
}

impl OpenCodeTrace {
    /// Parse the event stream, discarding any non-JSON preamble.
    pub(super) fn parse(stdout: &str) -> Self {
        let events = stdout
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line.trim()).ok())
            .filter(|value| value.is_object())
            .collect();
        Self { events }
    }

    /// Every `type` discriminant, in order.
    pub(super) fn event_types(&self) -> Vec<&str> {
        self.events.iter().filter_map(|event| event["type"].as_str()).collect()
    }

    /// Raw events in the order emitted by the client.
    pub(super) fn events(&self) -> &[Value] {
        &self.events
    }

    /// Concatenated assistant text across all `text` events.
    pub(super) fn assistant_text(&self) -> String {
        self.events
            .iter()
            .filter(|event| event["type"].as_str() == Some("text"))
            .filter_map(|event| event["part"]["text"].as_str())
            .collect()
    }

    /// Error events, which the client emits with an `APIError` payload.
    pub(super) fn errors(&self) -> Vec<&Value> {
        self.events
            .iter()
            .filter(|event| event["type"].as_str() == Some("error"))
            .collect()
    }
}

// -----------------------------------------------------------------------------
// Wire assertions
// -----------------------------------------------------------------------------

/// Look up one header value from a captured newline-separated header block.
pub(super) fn header_value<'a>(headers: &'a str, name: &str) -> Option<&'a str> {
    headers.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

// -----------------------------------------------------------------------------
// Executable-backed acceptance tests
// -----------------------------------------------------------------------------

/// Resolve the pinned executable, or `None` when the lane is not configured.
fn opencode_bin() -> Option<OsString> {
    match std::env::var_os(OPENCODE_BIN_ENV) {
        Some(bin) if !bin.is_empty() => Some(bin),
        _ => {
            eprintln!("skipping pinned OpenCode acceptance test; {OPENCODE_BIN_ENV} is unset");
            None
        },
    }
}

#[test]
fn pinned_opencode_version_check() {
    let Some(bin) = opencode_bin() else { return };

    let output = std::process::Command::new(&bin)
        .arg("--version")
        .output()
        .expect("pinned OpenCode executable should run --version");

    assert!(
        output.status.success(),
        "opencode --version should exit 0, got {:?}",
        output.status.code()
    );
    // The client prints the bare version with no product prefix, so this is an
    // equality check rather than a substring search.
    let reported = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    assert_eq!(
        reported, OPENCODE_PINNED_VERSION,
        "pinned OpenCode version mismatch; update OPENCODE_PINNED_VERSION, \
         fixtures/{PIN_MANIFEST}, and the CI job together"
    );
}

/// Drive one lane end to end and return the captured output and requests.
async fn run_lane(lane: AuthLane, bin: &OsStr) -> (CapturedChildOutput, Vec<praxis_test_utils::CapturedRequest>) {
    let backend = scripted_backend().start_with_shutdown();
    let proxy_port = free_port();
    let config = gateway_config(proxy_port, backend.port());
    let proxy = start_proxy(&config);

    let home = TempDir::new().expect("temporary HOME should be creatable");
    let workspace = TempDir::new().expect("temporary workspace should be creatable");
    let base_url = format!("http://{}/v1", proxy.addr());

    let output = launch(LaunchSpec {
        bin,
        home: home.path(),
        workspace: workspace.path(),
        base_url: &base_url,
        model: MODEL_ID,
        lane,
        prompt: PROMPT,
        timeout: CHILD_TIMEOUT,
    })
    .await;
    (output, backend.requests())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pinned_opencode_completes_turn_with_options_headers_auth() {
    let Some(bin) = opencode_bin() else { return };
    let (output, requests) = run_lane(AuthLane::OptionsHeaders, &bin).await;

    assert_not_timed_out(&output, "options-headers lane");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let trace = OpenCodeTrace::parse(&stdout);

    // Diagnose from the trace before the exit status: a turn that failed for a
    // protocol reason is far more informative than a bare non-zero code.
    assert!(
        trace.errors().is_empty(),
        "options-headers lane should not surface a client error event: {:?}\nSTDERR:\n{stderr}",
        trace.errors()
    );
    assert!(
        output.status.success(),
        "options-headers lane should exit 0, got {:?}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}",
        output.status.code()
    );
    assert!(
        trace.assistant_text().contains(REPLY),
        "assistant text should carry the scripted reply, got {:?} (events: {:?})",
        trace.assistant_text(),
        trace.event_types()
    );

    assert_requests_authenticated(&requests, AuthLane::OptionsHeaders);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pinned_opencode_completes_turn_with_model_headers_auth() {
    let Some(bin) = opencode_bin() else { return };
    let (output, requests) = run_lane(AuthLane::ModelHeaders, &bin).await;

    assert_not_timed_out(&output, "model-headers lane");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let trace = OpenCodeTrace::parse(&stdout);

    assert!(
        trace.errors().is_empty(),
        "model-headers lane should not surface a client error event: {:?}\nSTDERR:\n{stderr}",
        trace.errors()
    );
    assert!(
        output.status.success(),
        "model-headers lane should exit 0, got {:?}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}",
        output.status.code()
    );
    assert!(
        trace.assistant_text().contains(REPLY),
        "assistant text should carry the scripted reply, got {:?}",
        trace.assistant_text()
    );

    assert_requests_authenticated(&requests, AuthLane::ModelHeaders);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pinned_opencode_missing_env_substitution_is_rejected() {
    // The config still references `{env:PRAXIS_GATEWAY_AUTH}`, but the
    // variable is withheld, so the substitution resolves to an empty string
    // and the request carries an empty `Authorization` header. Inverting the
    // options-headers lane this way proves the credential comes from the
    // environment through the documented substitution, rather than from
    // something else in the environment happening to authenticate the run.
    let Some(bin) = opencode_bin() else { return };
    let (output, requests) = run_lane(AuthLane::OptionsHeadersWithoutEnv, &bin).await;

    assert_not_timed_out(&output, "missing-env lane");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let trace = OpenCodeTrace::parse(&stdout);

    // `basic_auth` runs before routing, so the unauthenticated turn is rejected
    // at the gateway and never reaches the backend at all. Zero captured
    // requests is the proof that the credential really was absent — a request
    // that got through would mean something other than the substituted
    // environment variable supplied it.
    assert!(
        requests.is_empty(),
        "the empty substitution must not authenticate, so the gateway must reject before the backend sees anything; \
         backend captured {} request(s): {:?}",
        requests.len(),
        requests.iter().map(|request| &request.uri).collect::<Vec<_>>()
    );

    // The client must surface the rejection rather than reporting success.
    let errors = trace.errors();
    assert_eq!(
        errors.len(),
        1,
        "an unauthenticated turn should surface exactly one client error event, got {:?}",
        trace.event_types()
    );
    assert_eq!(
        errors[0]["error"]["data"]["statusCode"].as_u64(),
        Some(401),
        "the gateway should reject the unauthenticated turn with 401: {}",
        errors[0]
    );
    // Confirms the 401 came from this gateway's `basic_auth` realm rather than
    // from some other hop that happened to answer 401.
    let challenge = errors[0]["error"]["data"]["responseHeaders"]["www-authenticate"]
        .as_str()
        .unwrap_or_default();
    assert!(
        challenge.contains("praxis-native-vllm-gateway"),
        "the 401 should carry the example config's basic_auth realm, got {challenge:?}"
    );
}

/// Assert the gateway credential reached the backend on every captured request.
///
/// Checks EVERY request, not one: a client sub-session that fell back to a
/// different provider would still leave the first, correct request in place and
/// a single-request assertion would miss it.
fn assert_requests_authenticated(requests: &[praxis_test_utils::CapturedRequest], lane: AuthLane) {
    assert!(
        lane.expects_credential(),
        "only credential-bearing lanes should be checked here"
    );
    assert_requests_carry_injected_credential(requests, &format!("{lane:?}"));
}

/// Assert every captured request was authenticated at the gateway and reached
/// the backend carrying only the injected server-owned credential.
///
/// Shared with the 2.x lane in [`super::opencode_v2`]: the gateway contract is
/// the same for both client majors, only the client-side recipe differs.
pub(super) fn assert_requests_carry_injected_credential(requests: &[praxis_test_utils::CapturedRequest], lane: &str) {
    assert!(
        !requests.is_empty(),
        "{lane} lane: the backend should have received at least one request"
    );

    let injected = std::env::var("CARGO_PKG_NAME").expect("CARGO_PKG_NAME is always set by cargo test");
    for (index, request) in requests.iter().enumerate() {
        assert_eq!(
            request.method, "POST",
            "{lane} lane request #{index} should be a POST, got {}",
            request.method
        );
        assert!(
            request.uri.starts_with(CHAT_PATH),
            "{lane} lane request #{index} should target {CHAT_PATH}, got {}",
            request.uri
        );
        // The gateway credential is verified and stripped; only the injected
        // server-owned backend token may reach the backend.
        assert_eq!(
            header_value(&request.headers, "authorization"),
            Some(format!("Bearer {injected}").as_str()),
            "{lane} lane request #{index} should carry the injected backend credential: {}",
            request.headers
        );
        assert!(
            !request.headers.contains(gateway_password()),
            "{lane} lane request #{index} must not leak the gateway password upstream"
        );
        // `anthropic_messages_protocol` is scoped to /v1/messages, so an
        // Anthropic protocol header has no business on this path.
        assert!(
            header_value(&request.headers, "anthropic-version").is_none(),
            "{lane} lane request #{index} should not carry anthropic-version: {}",
            request.headers
        );
    }
}

// -----------------------------------------------------------------------------
// Offline tests
//
// These run on every PR with no executable present, so pin, fixture, schema,
// and CI drift is caught even when the acceptance lane is skipped.
// -----------------------------------------------------------------------------

/// Read one scalar value from the pin manifest.
///
/// A line-oriented reader rather than a TOML parser: this crate has no `toml`
/// dependency, and the handful of pins asserted here are all top-level scalars
/// written one per line.
pub(super) fn pin_value(key: &str) -> String {
    pin_value_in(PIN_MANIFEST, key)
}

/// Read one scalar value from the pin manifest at `manifest`, relative to this
/// crate's `fixtures/` directory. Returns the first line declaring `key`.
pub(super) fn pin_value_in(manifest: &str, key: &str) -> String {
    let manifest = std::fs::read_to_string(fixture_path(manifest)).expect("pin manifest should be readable");
    let needle = format!("{key} =");
    let line = manifest
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with(&needle))
        .unwrap_or_else(|| panic!("pin manifest should declare {key}"));
    line.split_once('=')
        .expect("a pin line should contain =")
        .1
        .trim()
        .trim_matches('"')
        .to_owned()
}

/// Read one string array from the pin manifest at `manifest`, relative to this
/// crate's `fixtures/` directory. The array may span several lines; returns the
/// first declaration of `key` at the start of a line.
pub(super) fn pin_array_in(manifest: &str, key: &str) -> Vec<String> {
    let manifest = std::fs::read_to_string(fixture_path(manifest)).expect("pin manifest should be readable");
    let needle = format!("{key} = [");
    let mut lines = manifest.lines().skip_while(|line| !line.starts_with(&needle));
    let first = lines
        .next()
        .and_then(|line| line.strip_prefix(&needle))
        .unwrap_or_else(|| panic!("pin manifest should declare {key}"));
    let mut items = String::new();
    let mut closed = false;
    for line in std::iter::once(first).chain(lines) {
        if let Some((last, _)) = line.split_once(']') {
            items.push_str(last);
            closed = true;
            break;
        }
        items.push_str(line);
        items.push(',');
    }
    assert!(closed, "pin array {key} should close with ]");
    items
        .split(',')
        .map(|item| item.trim().trim_matches('"'))
        .filter(|item| !item.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The client guide every OpenCode lane validates, relative to the repo root.
pub(super) const GUIDE: &str = "docs/developing/cli-vllm-through-praxis.md";
/// Heading that opens the guide's OpenCode 1.x setup.
pub(super) const GUIDE_V1_HEADING: &str = "\n### OpenCode 1.x\n";
/// Heading that opens the guide's OpenCode 2.x setup, and closes the 1.x one.
pub(super) const GUIDE_V2_HEADING: &str = "\n### OpenCode 2.x\n";
/// Heading that opens the guide's pi setup, and closes the OpenCode 2.x one.
pub(super) const GUIDE_PI_HEADING: &str = "\n## 6. Connect pi\n";

/// The guide text from `start` up to (not including) `end`.
///
/// Each client major publishes its own credential recipe blocks, so the
/// byte-equality assertions are scoped to one section; a whole-document search
/// would match the other major's block. Panics if either heading is missing or
/// out of order, so a restructured guide fails here rather than silently
/// matching nothing.
pub(super) fn guide_section(start: &str, end: &str) -> String {
    let doc = std::fs::read_to_string(repo_root().join(GUIDE)).expect("client guide should be readable");
    let (_, rest) = doc
        .split_once(start)
        .unwrap_or_else(|| panic!("{GUIDE} should contain the heading {start:?}"));
    let (section, _) = rest
        .split_once(end)
        .unwrap_or_else(|| panic!("{GUIDE} should contain {end:?} after {start:?}"));
    format!("{start}{section}")
}

/// Every fenced code block tagged `lang` in `text`, without its fences.
pub(super) fn fenced_blocks<'a>(text: &'a str, lang: &str) -> Vec<&'a str> {
    text.split(&format!("```{lang}\n"))
        .skip(1)
        .filter_map(|rest| rest.split_once("```").map(|(block, _)| block))
        .collect()
}

#[test]
fn pin_toml_version_matches_harness_const() {
    assert_eq!(
        pin_value("version"),
        OPENCODE_PINNED_VERSION,
        "the pin manifest and OPENCODE_PINNED_VERSION must agree; a bump must update both"
    );
}

#[test]
fn pinned_opencode_version_is_a_one_x_release() {
    // OpenCode 2.x replaces the `provider` configuration key and the
    // `{env:...}` substitution contract these lanes drive, so crossing the
    // major boundary needs a rewritten suite, not a version bump.
    let major = OPENCODE_PINNED_VERSION
        .split('.')
        .next()
        .expect("version should be dotted");
    assert_eq!(
        major, "1",
        "pinned OpenCode must stay on the 1.x provider configuration; 2.x requires new lanes"
    );
    assert_eq!(
        pin_value("major_series"),
        "1",
        "the pin manifest's major_series tripwire must agree with the pinned version"
    );
}

#[test]
fn checksum_fixture_names_the_pinned_platform_tarball() {
    // The GPU lane verifies the downloaded platform tarball against this file,
    // so a version bump that forgets it fails here rather than as a checksum
    // mismatch on the nightly.
    let platform = pin_value("platform");
    let relative = format!("opencode-cli/{OPENCODE_PINNED_VERSION}-{platform}.sha256");
    let line = std::fs::read_to_string(fixture_path(&relative))
        .unwrap_or_else(|error| panic!("fixtures/{relative} should exist for the pinned version: {error}"));
    let (digest, file) = line
        .trim()
        .split_once("  ")
        .expect("the checksum fixture should be in `sha256sum` format");
    assert_eq!(digest.len(), 64, "the checksum should be a sha256 hex digest: {digest}");
    assert!(
        digest.chars().all(|c| c.is_ascii_hexdigit()),
        "the checksum should be hex: {digest}"
    );
    assert_eq!(
        file,
        format!("opencode-{platform}-{OPENCODE_PINNED_VERSION}.tgz"),
        "the checksum should name the platform tarball the GPU lane downloads"
    );
}

#[test]
fn options_headers_lane_matches_the_documented_recipe() {
    // The acceptance lane builds its configuration from `client_config`, so
    // without this assertion the suite would validate its own private recipe
    // rather than the one the guide tells users to create.
    let section = guide_section(GUIDE_V1_HEADING, GUIDE_V2_HEADING);

    assert!(
        section.contains(&format!("\"Authorization\": \"{GATEWAY_AUTH_SUBSTITUTION}\"")),
        "the guide's OpenCode 1.x section should publish the {{env:...}} substitution the options-headers lane exercises"
    );

    let config = client_config("http://127.0.0.1:8080/v1", MODEL_ID, AuthLane::OptionsHeaders);
    assert_eq!(
        config["provider"][PROVIDER_ID]["options"]["headers"]["Authorization"].as_str(),
        Some(GATEWAY_AUTH_SUBSTITUTION),
        "the options-headers lane must carry the documented substitution token, not a literal credential"
    );
    assert!(
        config["provider"][PROVIDER_ID]["models"][MODEL_ID]["headers"].is_null(),
        "the options-headers lane must rely on the provider option alone, with no per-model header"
    );
    assert!(config["plugin"].is_null(), "the documented recipe declares no plugin");
}

#[test]
fn schema_allowlist_matches_the_manifest() {
    assert_eq!(
        pin_array_in(PIN_MANIFEST, "model_keys"),
        MODEL_OBJECT_KEYS,
        "MODEL_OBJECT_KEYS must mirror [opencode.auth.headers] model_keys"
    );
}

#[test]
fn model_headers_config_is_schema_key_safe() {
    // The model object is `additionalProperties: false`, so an unknown key is a
    // hard startup error. Catching it here beats discovering it in a lane that
    // only runs when the executable is present.
    let config = client_config("http://127.0.0.1:8080/v1", MODEL_ID, AuthLane::ModelHeaders);
    let model = &config["provider"][PROVIDER_ID]["models"][MODEL_ID];
    let keys: Vec<&String> = model
        .as_object()
        .expect("model entry should be an object")
        .keys()
        .collect();

    for key in &keys {
        assert!(
            MODEL_OBJECT_KEYS.contains(&key.as_str()),
            "model object key {key:?} is not in the pinned schema allowlist {MODEL_OBJECT_KEYS:?}"
        );
    }
    let limit = &model["limit"];
    assert!(
        limit["context"].is_number() && limit["output"].is_number(),
        "the schema requires both limit.context and limit.output: {limit}"
    );
}

#[test]
fn model_headers_config_carries_the_gateway_credential() {
    let config = client_config("http://127.0.0.1:8080/v1", MODEL_ID, AuthLane::ModelHeaders);
    let model = &config["provider"][PROVIDER_ID]["models"][MODEL_ID];

    assert_eq!(
        model["headers"]["Authorization"].as_str(),
        Some(gateway_credential().as_str()),
        "the model-headers lane must carry the gateway Basic credential"
    );
    // The per-model lane must stay isolated from the provider-option recipe:
    // both present would make a passing lane prove nothing about either.
    assert!(
        config["provider"][PROVIDER_ID]["options"]["headers"].is_null(),
        "the credential must live on the model, not on provider.options, in this lane"
    );
}

#[test]
fn opencode_run_uses_positional_prompt_not_dash_p() {
    // On `run`, -p/--password is the OpenCode SERVER Basic-auth password. A
    // `claude -p "<prompt>"` habit would send the prompt as a credential and
    // leave the model with an empty turn, which is both a silent test failure
    // and a credential leak into process arguments.
    let args = run_args(MODEL_ID, PROMPT);

    assert!(
        !args.iter().any(|arg| arg == "-p" || arg == "--password"),
        "the prompt must never be passed via -p/--password: {args:?}"
    );
    let separator = args
        .iter()
        .position(|arg| arg == "--")
        .expect("the prompt should be separated from flags by --");
    assert_eq!(
        args.get(separator + 1).map(String::as_str),
        Some(PROMPT),
        "the prompt must be the positional argument after --: {args:?}"
    );
    assert_eq!(
        separator + 2,
        args.len(),
        "the prompt must be the final argument: {args:?}"
    );
    assert_eq!(
        args.first().map(String::as_str),
        Some("run"),
        "subcommand should be run"
    );
    assert!(
        args.iter().any(|arg| arg == "--print-logs"),
        "--print-logs keeps client diagnostics on stderr: {args:?}"
    );
}

#[test]
fn gateway_config_patches_the_shipped_example() {
    // Exercises both `replace_once` anchors against the real file on disk, so
    // the example drifting out from under this suite fails here rather than in
    // a lane that only runs when the executable is present.
    let config = gateway_config(29_930, 29_931);
    let chain = &config.filter_chains[0];

    let router = chain
        .filters
        .iter()
        .find(|filter| filter.filter_type == "router")
        .expect("example chain should contain a router");
    let routes = router.config["routes"]
        .as_sequence()
        .expect("router should declare routes");
    assert!(
        routes.iter().any(|route| route["path"].as_str() == Some(CHAT_PATH)),
        "the example must declare an explicit {CHAT_PATH} route for OpenCode"
    );
    assert_eq!(
        pin_value("example_config"),
        EXAMPLE_CONFIG,
        "the pin manifest should name the example config this suite drives"
    );
}

#[test]
fn trace_parser_tolerates_noise_and_finds_errors() {
    let trace = OpenCodeTrace::parse(concat!(
        "not json at all\n",
        "{\"type\":\"step_start\"}\n",
        "\n",
        "{\"type\":\"text\",\"part\":{\"text\":\"PO\"}}\n",
        "{\"type\":\"text\",\"part\":{\"text\":\"NG\"}}\n",
        "{\"type\":\"step_finish\"}\n",
    ));
    assert_eq!(trace.event_types(), ["step_start", "text", "text", "step_finish"]);
    assert_eq!(trace.assistant_text(), "PONG");
    assert!(trace.errors().is_empty(), "a clean run has no error events");

    let failed =
        OpenCodeTrace::parse("{\"type\":\"error\",\"error\":{\"name\":\"APIError\",\"data\":{\"statusCode\":401}}}\n");
    assert_eq!(failed.errors().len(), 1, "a 401 turn surfaces one error event");

    assert!(
        OpenCodeTrace::parse("").events.is_empty(),
        "an empty stream parses to no events"
    );
}

#[test]
fn header_lookup_is_case_insensitive_and_absent_safe() {
    let headers = "Host: localhost\nAuthorization: Bearer token\nContent-Type: application/json";
    assert_eq!(header_value(headers, "authorization"), Some("Bearer token"));
    assert_eq!(header_value(headers, "AUTHORIZATION"), Some("Bearer token"));
    assert_eq!(header_value(headers, "anthropic-version"), None);
}

#[test]
fn opencode_lane_is_wired_in_ci() {
    let workflow = repo_root().join(".github/workflows/integration.yaml");
    let yaml = std::fs::read_to_string(&workflow).expect("integration workflow should be readable");
    let job = workflow_job(&yaml, "opencode-cpu");
    for needle in [
        OPENCODE_BIN_ENV,
        OPENCODE_PINNED_VERSION,
        "--no-run --message-format=json-render-diagnostics",
        "PRAXIS_OPENCODE_SUITE_BIN",
        "working-directory: tests/integration",
        "CARGO_PKG_NAME=praxis-tests-integration",
        r#""$suite_bin" opencode:: --nocapture"#,
    ] {
        assert!(job.contains(needle), "OpenCode CPU job must contain {needle:?}");
    }
    assert_eq!(
        job.matches("cargo test ").count(),
        1,
        "OpenCode CPU job must compile once and execute the suite without rebuilding"
    );
}
