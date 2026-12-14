// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Pinned Codex CLI turn termination, provider errors, and usage accounting.
//!
//! Each scenario drives the pinned `codex exec --json` client through the
//! native-route Codex configuration (`client-tool-compat.yaml`) against a
//! scripted Responses backend, then checks three outcomes:
//!
//! - what the CLI shows: exit status, terminal JSONL event, and message;
//! - whether the provider error code survives Praxis, observed through the CLI's code-specific handling and the absence
//!   of retries;
//! - what Praxis meters: `praxis_ai_tokens_total` on the admin `/metrics` endpoint, compared with the usage the
//!   scripted provider reported.
//!
//! Run locally with:
//!
//! ```console
//! PRAXIS_TEST_CODEX_BIN=/absolute/path/to/codex \
//!   cargo test -p praxis-tests-integration --features openai-all,store-sqlite --test suite \
//!   codex_faults::
//! ```

use std::{collections::HashMap, ffi::OsStr, net::Ipv4Addr, time::Duration};

use async_trait::async_trait;
use praxis_filter::{FilterAction, FilterError, HttpFilter, HttpFilterContext};
use praxis_test_utils::{
    HttpBackendEvent, HttpServerAction, example_config_path, free_port, http_get, http_send, json_post, parse_body,
    parse_status, patch_yaml, registry_with, start_proxy_with_registry, start_scripted_http_backend_turns,
    wait_for_http,
};
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _},
    net::{TcpListener, TcpStream},
};

use super::codex_http::{
    CODEX_APPLY_PATCH_MODEL, CODEX_WEB_SEARCH, CodexOutput, CodexRunOptions, SpawnedCodex, assert_codex_jsonl,
    assert_pinned_codex_version, capture_child_output, http_response_resource, http_response_script, run_codex,
    spawn_codex, sse_event,
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Qualified native-route Codex configuration the scenarios run through.
const NATIVE_EXAMPLE: &str = "openai/responses/client-tool-compat.yaml";
/// Prompt for every scenario; the scripted backend ignores it.
const PROMPT: &str = "Reply with exactly PONG. Do not call tools.";
/// Upper bound for one failing or completing Codex run.
///
/// The retrying 5xx scenario spends about 25 seconds of its own retry budget,
/// so the bound leaves headroom for a slower runner without hiding a hang.
const CODEX_TIMEOUT: Duration = Duration::from_secs(60);
/// Maximum time Codex may take to exit after SIGINT.
const INTERRUPT_EXIT_BOUND: Duration = Duration::from_secs(5);
/// How long the stalled backend withholds the rest of its stream.
const STALL: Duration = Duration::from_secs(60);
/// How long to wait for Praxis to finish metering after Codex exits.
const METERING_SETTLE: Duration = Duration::from_secs(5);
/// Token counter emitted by `token_usage_metrics`.
const TOKENS_METRIC: &str = "praxis_ai_tokens_total";
/// Metadata key the test tenant filter populates for `token_usage_metrics`.
const TENANT_METADATA_KEY: &str = "codex-fault-tenant";

/// Message the pinned CLI shows only for provider code `context_length_exceeded`.
const CONTEXT_WINDOW_MESSAGE: &str =
    "Codex ran out of room in the model's context window. Start a new thread or clear earlier history before retrying.";
/// Message the pinned CLI shows only for provider code `insufficient_quota`.
const QUOTA_MESSAGE: &str = "Quota exceeded. Check your plan and billing details.";
/// Provider message for `model_not_found`, which the pinned CLI shows verbatim.
const MISSING_MODEL_MESSAGE: &str = "The model `missing-model` does not exist.";
/// Provider status used by the pre-stream 5xx scenario.
const PROVIDER_5XX_STATUS: u16 = 503;
/// Provider message for the 5xx scenario, kept distinct so it can be traced.
const PROVIDER_5XX_MESSAGE: &str = "synthetic provider outage";
/// Provider error code for the 5xx scenario.
const PROVIDER_5XX_CODE: &str = "provider_unavailable";
/// `openai_stream_events` `timeout_secs` the idle-stream scenario configures.
const STREAM_TIMEOUT_SECS: u64 = 1;
/// Wall-clock bound for the idle-stream turn. Strictly below `STALL` so the
/// test cannot pass by waiting out the backend stall, while leaving headroom
/// for Codex's six timed-out attempts.
const IDLE_EXIT_BOUND: Duration = Duration::from_secs(30);
/// `openai_stream_events` filter line in the native example, with its indent.
const STREAM_EVENTS_FILTER: &str = "              - filter: openai_stream_events\n";
/// Scripted turns for a fault scenario. Above the largest observed request
/// count, so a script-exhaustion failure means the retry count moved.
const FAULT_TURNS: usize = 40;
/// Requests one 5xx turn sends: six stream attempts (the initial one plus the
/// CLI's five reconnects), each retried five times at the request layer.
const PROVIDER_5XX_REQUESTS: usize = 30;
/// Requests one terminated-stream turn sends: the initial attempt plus the
/// CLI's five reconnects, with no request-layer retries.
const STREAM_RETRY_REQUESTS: usize = 6;
/// Message the pinned CLI shows when the provider body ends mid-stream.
const TRUNCATED_STREAM_CLI_MESSAGE: &str =
    "stream disconnected before completion: Transport error: network error: error decoding response body";
/// Message the pinned CLI shows when a stream stops without `response.completed`.
const IDLE_STREAM_CLI_MESSAGE: &str = "stream disconnected before completion: stream closed before response.completed";

// -----------------------------------------------------------------------------
// Completed turn
// -----------------------------------------------------------------------------

/// A completed turn ends successfully, and Praxis meters the provider usage.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_completed_turn_meters_provider_usage() {
    let Some(codex_bin) = codex_bin().await else {
        return;
    };
    let (mut fixture, _proxy) = FaultFixture::start(
        http_response_script(),
        registry_with(TENANT_FILTER, || tenant("completed")),
    )
    .await;

    let output = fixture.run(&codex_bin).await;

    assert!(output.status.success(), "{}", describe(&output));
    assert_codex_jsonl(&output.stdout);
    assert_eq!(
        turn_usage(&output.stdout),
        Some((16, 8, 5)),
        "Codex should report the provider usage on turn.completed\n{}",
        describe(&output)
    );
    assert_eq!(fixture.drain_requests().await, 1, "a completed turn needs one request");
    assert_eq!(
        fixture.wait_for_metered("completed").await,
        HashMap::from([("input", 16), ("output", 8), ("total", 24)]),
        "Praxis should meter exactly the usage on response.completed"
    );
}

// -----------------------------------------------------------------------------
// Failed turns: HTTP provider errors before the stream
// -----------------------------------------------------------------------------

/// A 400 `context_length_exceeded` reaches Codex as its context-window error.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_context_length_error_fails_turn_without_metering() {
    assert_http_error_turn(HttpErrorCase {
        label: "context-length",
        status: 400,
        message: "This model's maximum context length is 16384 tokens.",
        error_type: "invalid_request_error",
        code: "context_length_exceeded",
        cli_message: CONTEXT_WINDOW_MESSAGE,
        tenant: || tenant("context-length"),
    })
    .await;
}

/// A 404 `model_not_found` reaches Codex with the provider's message.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_unavailable_model_error_fails_turn_without_metering() {
    assert_http_error_turn(HttpErrorCase {
        label: "missing-model",
        status: 404,
        message: MISSING_MODEL_MESSAGE,
        error_type: "invalid_request_error",
        code: "model_not_found",
        cli_message: MISSING_MODEL_MESSAGE,
        tenant: || tenant("missing-model"),
    })
    .await;
}

/// A 429 `insufficient_quota` reaches Codex as its quota error, not a rate limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_quota_error_fails_turn_without_metering() {
    assert_http_error_turn(HttpErrorCase {
        label: "quota",
        status: 429,
        message: "You exceeded your current quota.",
        error_type: "insufficient_quota",
        code: "insufficient_quota",
        cli_message: QUOTA_MESSAGE,
        tenant: || tenant("quota"),
    })
    .await;
}

/// One provider error returned before any stream bytes.
struct HttpErrorCase {
    /// Scenario label selecting the metered tenant.
    label: &'static str,
    /// Provider HTTP status.
    status: u16,
    /// Provider `error.message`.
    message: &'static str,
    /// Provider `error.type`.
    error_type: &'static str,
    /// Provider `error.code`.
    code: &'static str,
    /// Message Codex must show on `turn.failed`.
    cli_message: &'static str,
    /// Tenant filter for this scenario.
    tenant: fn() -> Box<dyn HttpFilter>,
}

/// Drive one HTTP provider error and assert the client and metering outcome.
///
/// The CLI retries a 429 or 404 it cannot classify, so a single upstream
/// request also proves the provider code reached the client intact.
async fn assert_http_error_turn(case: HttpErrorCase) {
    let Some(codex_bin) = codex_bin().await else {
        return;
    };
    let HttpErrorCase {
        label,
        status,
        message,
        error_type,
        code,
        cli_message,
        tenant,
    } = case;
    let body = serde_json::json!({
        "error": {"message": message, "type": error_type, "param": null, "code": code}
    });
    let script = vec![HttpServerAction::Json {
        body: body.to_string(),
        status,
    }];
    let (mut fixture, _proxy) = FaultFixture::start(script, registry_with(TENANT_FILTER, tenant)).await;

    let output = fixture.run(&codex_bin).await;

    assert_failed_turn(&output, cli_message);
    assert_eq!(
        fixture.drain_requests().await,
        1,
        "Codex must not retry provider code {code}\n{}",
        describe(&output)
    );
    fixture.assert_nothing_metered(label).await;
}

// -----------------------------------------------------------------------------
// Failed turns: provider fault before the stream, and terminated streams
// -----------------------------------------------------------------------------

/// A 5xx provider response reaches Codex, which spends six stream attempts of
/// five request attempts each (30 requests total) before failing the turn;
/// Praxis meters nothing because no usage was reported.
///
/// The terminal `turn.failed` message carries the provider's HTTP 503 status
/// and error message. Because Codex prints the same message and makes 30
/// requests even if `error.code` is stripped, the test also replays Codex's
/// captured request directly through Praxis and asserts the forwarded 503 JSON
/// body preserves `error.code == "provider_unavailable"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_provider_5xx_retries_then_fails_turn_without_metering() {
    let Some(codex_bin) = codex_bin().await else {
        return;
    };
    let body = serde_json::json!({
        "error": {
            "message": PROVIDER_5XX_MESSAGE,
            "type": "server_error",
            "param": null,
            "code": PROVIDER_5XX_CODE
        }
    });
    let action = HttpServerAction::Json {
        body: body.to_string(),
        status: PROVIDER_5XX_STATUS,
    };
    let (mut fixture, _proxy) = FaultFixture::start(
        vec![action; FAULT_TURNS],
        registry_with(TENANT_FILTER, || tenant("provider-5xx")),
    )
    .await;

    let output = fixture.run(&codex_bin).await;

    assert_failed_turn_containing(
        &output,
        &format!("{PROVIDER_5XX_STATUS} Service Unavailable: {PROVIDER_5XX_MESSAGE}"),
    );
    let (requests, first_body) = fixture.drain_requests_with_first_body().await;
    assert_eq!(
        requests,
        PROVIDER_5XX_REQUESTS,
        "a 503 should cost six stream attempts of five request attempts each\n{}",
        describe(&output)
    );

    // Codex prints the same message and makes 30 requests even when `error.code`
    // is missing, so replay its request through Praxis to verify the wire body.
    let first_body = first_body.expect("backend should have captured Codex's request body");
    let proxy_addr = format!("127.0.0.1:{}", fixture.port());
    let raw = tokio::task::spawn_blocking(move || {
        let probe_body = std::str::from_utf8(&first_body).expect("Codex request body should be UTF-8");
        http_send(&proxy_addr, &json_post("/v1/responses", probe_body))
    })
    .await
    .expect("503 body probe task should complete");
    assert_eq!(
        parse_status(&raw),
        PROVIDER_5XX_STATUS,
        "Praxis should forward the provider 503 status\n{raw}"
    );
    let forwarded: serde_json::Value =
        serde_json::from_str(&parse_body(&raw)).expect("Praxis 503 response body should be JSON");
    assert_eq!(
        forwarded["error"]["code"], PROVIDER_5XX_CODE,
        "Praxis should preserve error.code on forwarded 503 responses: {forwarded}"
    );
    assert_eq!(forwarded, body, "Praxis should forward the provider 503 body intact");
    assert_eq!(
        fixture.drain_requests().await,
        1,
        "direct 503 body probe should reach the backend once"
    );

    fixture.assert_nothing_metered("provider-5xx").await;
}

/// A stream that stops before its terminal event fails the turn and meters
/// nothing, because the provider never reported usage.
///
/// The truncated chunked framing ends the downstream body, so the CLI reports
/// its own transport error rather than the terminal message
/// `openai_stream_events` records for an incomplete stream.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_truncated_stream_fails_turn_without_metering() {
    let Some(codex_bin) = codex_bin().await else {
        return;
    };
    let action = HttpServerAction::TruncatedSse {
        events: vec![created_event()],
    };
    let (mut fixture, _proxy) = FaultFixture::start(
        vec![action; FAULT_TURNS],
        registry_with(TENANT_FILTER, || tenant("truncated")),
    )
    .await;

    let output = fixture.run(&codex_bin).await;

    assert_failed_turn(&output, TRUNCATED_STREAM_CLI_MESSAGE);
    assert_eq!(
        fixture.drain_requests().await,
        STREAM_RETRY_REQUESTS,
        "Codex should retry a truncated stream five times before failing the turn\n{}",
        describe(&output)
    );
    fixture.assert_nothing_metered("truncated").await;
}

/// A stream that stalls after a non-terminal event is cut off by the
/// configured `openai_stream_events` timeout instead of hanging.
///
/// The timeout ends the stream cleanly but without `response.completed`, so the
/// CLI reports a disconnect and spends its retry budget before failing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_idle_stream_times_out_without_metering() {
    let Some(codex_bin) = codex_bin().await else {
        return;
    };
    // `inter_event_delay` follows every non-final event, so the stream stalls
    // after `response.created` and never reaches its terminal event.
    let action = HttpServerAction::StreamSse {
        events: vec![created_event(), created_event()],
        inter_event_delay: STALL,
    };
    let (mut fixture, _proxy) = FaultFixture::start_with(
        vec![action; FAULT_TURNS],
        registry_with(TENANT_FILTER, || tenant("idle")),
        FaultPipeline {
            stream_timeout_secs: Some(STREAM_TIMEOUT_SECS),
        },
    )
    .await;

    let started_at = std::time::Instant::now();
    let output = fixture.run_with(&codex_bin, IDLE_EXIT_BOUND).await;
    let elapsed = started_at.elapsed();

    assert_failed_turn(&output, IDLE_STREAM_CLI_MESSAGE);
    assert_eq!(
        fixture.drain_requests().await,
        STREAM_RETRY_REQUESTS,
        "Codex should retry a timed-out stream five times before failing the turn\n{}",
        describe(&output)
    );
    let min_elapsed =
        Duration::from_secs(STREAM_TIMEOUT_SECS) * u32::try_from(STREAM_RETRY_REQUESTS).expect("retry count fits");
    assert!(
        elapsed >= min_elapsed,
        "idle-stream turn finished in {elapsed:?}, before six {STREAM_TIMEOUT_SECS}s timeouts could fire\n{}",
        describe(&output)
    );
    fixture.assert_nothing_metered("idle").await;
}

// -----------------------------------------------------------------------------
// Failed turn: provider failure inside the stream
// -----------------------------------------------------------------------------

/// A `response.failed` event fails the turn, and Praxis meters its usage.
///
/// The provider reported input tokens it consumed before failing, so the
/// gateway charges them even though the client saw no answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_stream_failure_fails_turn_and_meters_reported_usage() {
    let Some(codex_bin) = codex_bin().await else {
        return;
    };
    let usage = serde_json::json!({
        "input_tokens": 16,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 16
    });
    let mut failed = http_response_resource("failed", Vec::new(), usage);
    failed["error"] = serde_json::json!({
        "code": "context_length_exceeded",
        "message": "This model's maximum context length is 16384 tokens."
    });
    let script = vec![HttpServerAction::StreamSse {
        events: vec![
            created_event(),
            sse_event(
                "response.failed",
                &serde_json::json!({"type": "response.failed", "sequence_number": 1, "response": failed}),
            ),
        ],
        inter_event_delay: Duration::ZERO,
    }];
    let (mut fixture, _proxy) =
        FaultFixture::start(script, registry_with(TENANT_FILTER, || tenant("stream-failed"))).await;

    let output = fixture.run(&codex_bin).await;

    assert_failed_turn(&output, CONTEXT_WINDOW_MESSAGE);
    assert_eq!(
        fixture.drain_requests().await,
        1,
        "Codex must not retry a context-length stream failure"
    );
    assert_eq!(
        fixture.wait_for_metered("stream-failed").await,
        HashMap::from([("input", 16), ("output", 0), ("total", 16)]),
        "Praxis should meter the usage on response.failed"
    );
}

// -----------------------------------------------------------------------------
// Cancelled turn
// -----------------------------------------------------------------------------

/// Interrupting Codex mid-stream ends the turn promptly; nothing is metered.
///
/// The provider never reported usage for the abandoned response, so the
/// gateway records no tokens for it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_interrupted_turn_exits_promptly_without_metering() {
    let Some(codex_bin) = codex_bin().await else {
        return;
    };
    // `inter_event_delay` follows every non-final event, so the stream stalls
    // after `response.created` and never reaches its terminal event.
    let script = vec![HttpServerAction::StreamSse {
        events: vec![created_event(), created_event()],
        inter_event_delay: STALL,
    }];
    let (mut fixture, _proxy) =
        FaultFixture::start(script, registry_with(TENANT_FILTER, || tenant("interrupted"))).await;
    let mut observer = StreamingObserver::start(fixture.port()).await;

    let workspace = tempfile::tempdir().expect("temporary working directory should be created");
    let base_url = observer.base_url();
    let SpawnedCodex {
        child,
        codex_home: _home,
    } = spawn_codex(&codex_bin, codex_options(&base_url, workspace.path()), None);
    assert_eq!(
        fixture.drain_requests().await,
        1,
        "Codex should open one streaming request before the interrupt"
    );
    // Codex emits `turn.started` before it sends the model request, so that
    // event alone does not prove the stream began. Wait until the provider's
    // `response.created` reaches Codex, so SIGINT lands mid-stream.
    observer.wait_for_response_created().await;
    interrupt(&child);
    let interrupted_at = std::time::Instant::now();
    let captured = capture_child_output(child, INTERRUPT_EXIT_BOUND).await;
    let output = CodexOutput {
        status: captured.status,
        stderr: String::from_utf8_lossy(&captured.stderr).into_owned(),
        stdout: String::from_utf8_lossy(&captured.stdout).into_owned(),
        timed_out: captured.timed_out,
    };

    assert!(
        !output.timed_out,
        "Codex should exit within {INTERRUPT_EXIT_BOUND:?} of SIGINT\n{}",
        describe(&output)
    );
    assert!(
        interrupted_at.elapsed() < INTERRUPT_EXIT_BOUND,
        "Codex exit after SIGINT exceeded the bound"
    );
    assert_eq!(output.status.code(), Some(1), "{}", describe(&output));
    assert!(
        terminal_events(&output.stdout).is_empty(),
        "an interrupted turn should emit no terminal turn event\n{}",
        describe(&output)
    );
    assert!(
        has_event(&output.stdout, "turn.started"),
        "the turn should have started before the interrupt\n{}",
        describe(&output)
    );
    // Shutdown must not restart the abandoned turn.
    match tokio::time::timeout(Duration::from_millis(500), fixture.backend.next_event()).await {
        Err(_) => {},
        Ok(Some(event)) => panic!("interrupted turn emitted another backend event: {event:?}"),
        Ok(None) => panic!("backend event channel should remain open"),
    }
    fixture.assert_nothing_metered("interrupted").await;
}

// -----------------------------------------------------------------------------
// Fixture
// -----------------------------------------------------------------------------

/// Name of the test-only tenant filter.
const TENANT_FILTER: &str = "codex_fault_tenant";

/// Test stand-in for an authentication filter: production deployments derive
/// the tenant from verified credentials, never from client input.
struct FaultTenant(&'static str);

#[async_trait]
impl HttpFilter for FaultTenant {
    fn name(&self) -> &'static str {
        TENANT_FILTER
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        ctx.filter_metadata
            .insert(TENANT_METADATA_KEY, self.0)
            .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
        Ok(FilterAction::Continue)
    }
}

/// Build the tenant filter for one scenario label.
fn tenant(label: &'static str) -> Box<dyn HttpFilter> {
    Box::new(FaultTenant(tenant_label(label)))
}

/// Map a scenario label to its distinct Prometheus tenant label.
///
/// Metrics are process-global, so each scenario meters under its own tenant.
fn tenant_label(label: &str) -> &'static str {
    match label {
        "completed" => "codex-fault-completed",
        "context-length" => "codex-fault-context-length",
        "missing-model" => "codex-fault-missing-model",
        "quota" => "codex-fault-quota",
        "stream-failed" => "codex-fault-stream-failed",
        "interrupted" => "codex-fault-interrupted",
        "provider-5xx" => "codex-fault-provider-5xx",
        "truncated" => "codex-fault-truncated",
        "idle" => "codex-fault-idle",
        other => panic!("unknown Codex fault scenario {other}"),
    }
}

/// Fault-pipeline knobs the scenarios vary on top of the native example.
#[derive(Clone, Copy, Default)]
struct FaultPipeline {
    /// `openai_stream_events` `timeout_secs`; `None` keeps the example default.
    stream_timeout_secs: Option<u64>,
}

/// Scripted backend and admin endpoint of a metered native-route proxy.
///
/// The proxy guard is returned separately from [`FaultFixture::start`]
/// because it is not `Sync`, and the fixture is borrowed across awaits.
struct FaultFixture {
    /// Admin listener serving `/metrics`.
    admin_address: String,
    /// Scripted Responses backend.
    backend: praxis_test_utils::HttpBackendGuard,
    /// Proxy listener port.
    proxy_port: u16,
    /// Directory holding the response-store database.
    _store: tempfile::TempDir,
}

impl FaultFixture {
    /// Start the backend and the metered native-route proxy.
    async fn start(
        script: Vec<HttpServerAction>,
        registry: praxis_filter::FilterRegistry,
    ) -> (Self, praxis_test_utils::ProxyGuard) {
        Self::start_with(script, registry, FaultPipeline::default()).await
    }

    /// Start the fixture with an explicit fault-pipeline configuration.
    async fn start_with(
        script: Vec<HttpServerAction>,
        registry: praxis_filter::FilterRegistry,
        pipeline: FaultPipeline,
    ) -> (Self, praxis_test_utils::ProxyGuard) {
        let backend = start_scripted_http_backend_turns("POST", "/v1/responses", script).await;
        let store = tempfile::tempdir().expect("temporary store directory should be created");
        let proxy_port = free_port();
        let admin_address = format!("127.0.0.1:{}", free_port());
        let yaml = metered_native_config(proxy_port, backend.port(), &store, &admin_address, pipeline);
        let config = praxis_core::config::Config::from_yaml(&yaml).expect("metered Codex config should parse");
        let proxy = start_proxy_with_registry(&config, &registry);
        wait_for_http(&admin_address);
        let fixture = Self {
            admin_address,
            backend,
            proxy_port,
            _store: store,
        };
        (fixture, proxy)
    }

    /// Base URL Codex uses, without `/v1`.
    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.proxy_port)
    }

    /// Proxy listener port.
    fn port(&self) -> u16 {
        self.proxy_port
    }

    /// Run Codex to completion against this fixture.
    async fn run(&self, codex_bin: &OsStr) -> CodexOutput {
        self.run_with(codex_bin, CODEX_TIMEOUT).await
    }

    /// Run Codex against this fixture with an explicit wall-clock bound.
    ///
    /// A run that exceeds `execution_timeout` panics through
    /// [`run_codex`], so the bound is the test's bounded-termination assertion.
    async fn run_with(&self, codex_bin: &OsStr, execution_timeout: Duration) -> CodexOutput {
        let workspace = tempfile::tempdir().expect("temporary working directory should be created");
        let base_url = self.base_url();
        run_codex(
            codex_bin,
            CodexRunOptions {
                execution_timeout,
                ..codex_options(&base_url, workspace.path())
            },
        )
        .await
    }

    /// Count the Responses requests the backend received, failing on any
    /// other traffic or an exhausted script.
    async fn drain_requests(&mut self) -> usize {
        self.drain_requests_with_first_body().await.0
    }

    /// Count the Responses requests the backend received and return the first
    /// captured request body, failing on any other traffic or an exhausted
    /// script.
    async fn drain_requests_with_first_body(&mut self) -> (usize, Option<bytes::Bytes>) {
        let mut requests = 0;
        let mut first_body = None;
        let mut wait = Duration::from_secs(10);
        while let Ok(event) = tokio::time::timeout(wait, self.backend.next_event()).await {
            match event.expect("backend event channel should remain open") {
                HttpBackendEvent::Request(request) => {
                    let body: serde_json::Value =
                        serde_json::from_slice(&request.body).expect("Codex request should be JSON");
                    assert_eq!(body["stream"], true, "Codex should request a streamed response");
                    if first_body.is_none() {
                        first_body = Some(request.body);
                    }
                    requests += 1;
                },
                HttpBackendEvent::ScriptExhausted { turn } => {
                    panic!("Codex retried past the scripted provider response at turn {turn}")
                },
                other => panic!("unexpected backend observation: {other:?}"),
            }
            wait = Duration::from_millis(500);
        }
        (requests, first_body)
    }

    /// Wait for Praxis to meter usage for `label` and return it by kind.
    async fn wait_for_metered(&self, label: &str) -> HashMap<&'static str, u64> {
        let deadline = std::time::Instant::now() + METERING_SETTLE;
        loop {
            let metered = self.metered(label);
            if metered.len() == 3 || std::time::Instant::now() >= deadline {
                return metered;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Assert that Praxis records no tokens for `label` once the request ends.
    async fn assert_nothing_metered(&self, label: &str) {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let metered = self.metered(label);
        assert!(metered.is_empty(), "Praxis metered tokens for {label}: {metered:?}");
    }

    /// Read the tenant's token counters from the admin `/metrics` endpoint.
    fn metered(&self, label: &str) -> HashMap<&'static str, u64> {
        let (status, body) = http_get(&self.admin_address, "/metrics", None);
        assert_eq!(status, 200, "admin /metrics should be served\n{body}");
        parse_token_samples(&body, tenant_label(label))
    }
}

/// Front-door observer that forwards Codex traffic to Praxis and signals when
/// the provider's `response.created` reaches the client.
///
/// Codex emits `turn.started` before it sends the model request, so it cannot
/// prove the stream began. These tests see that boundary on the wire instead.
struct StreamingObserver {
    /// Port exposed to Codex.
    port: u16,
    /// Listener shutdown signal.
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    /// Set once `response.created` crosses the upstream-to-client direction.
    response_created: tokio::sync::watch::Receiver<bool>,
}

impl StreamingObserver {
    /// Bind a front door that forwards all connections to Praxis.
    async fn start(upstream_port: u16) -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("streaming observer should bind");
        let port = listener
            .local_addr()
            .expect("streaming observer should have an address")
            .port();
        let (created_tx, created_rx) = tokio::sync::watch::channel(false);
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => break,
                    accepted = listener.accept() => {
                        let Ok((client, _peer)) = accepted else {
                            break;
                        };
                        tokio::spawn(forward_until_response_created(
                            client,
                            upstream_port,
                            created_tx.clone(),
                        ));
                    },
                }
            }
        });
        Self {
            port,
            shutdown: Some(shutdown_tx),
            response_created: created_rx,
        }
    }

    /// Base URL Codex uses, without `/v1`.
    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// Wait until `response.created` has been written to the Codex connection.
    async fn wait_for_response_created(&mut self) {
        let wait = async {
            loop {
                if *self.response_created.borrow_and_update() {
                    return;
                }
                self.response_created
                    .changed()
                    .await
                    .expect("streaming observer should stay alive until the response starts");
            }
        };
        tokio::time::timeout(INTERRUPT_EXIT_BOUND, wait)
            .await
            .expect("Codex should receive response.created before the interrupt");
    }
}

impl Drop for StreamingObserver {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _stopped = shutdown.send(());
        }
    }
}

/// Marker the provider writes before any other stream event.
const RESPONSE_CREATED_EVENT: &[u8] = b"response.created";

/// Forward one Codex connection to Praxis, flagging the first upstream
/// `response.created`.
async fn forward_until_response_created(
    client: TcpStream,
    upstream_port: u16,
    created: tokio::sync::watch::Sender<bool>,
) {
    let upstream = TcpStream::connect((Ipv4Addr::LOCALHOST, upstream_port))
        .await
        .expect("streaming observer should connect to Praxis");
    let (mut client_rd, mut client_wr) = client.into_split();
    let (mut upstream_rd, mut upstream_wr) = upstream.into_split();

    let client_to_upstream = async {
        let _copy = tokio::io::copy(&mut client_rd, &mut upstream_wr).await;
        let _shutdown = upstream_wr.shutdown().await;
    };
    let upstream_to_client = async {
        let mut carry = Vec::new();
        let mut chunk = vec![0_u8; 8192];
        loop {
            let read = match upstream_rd.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(read) => read,
            };
            if !*created.borrow() {
                // Keep the tail so a marker split across reads is still seen.
                let mut window = std::mem::take(&mut carry);
                window.extend_from_slice(&chunk[..read]);
                if window
                    .windows(RESPONSE_CREATED_EVENT.len())
                    .any(|candidate| candidate == RESPONSE_CREATED_EVENT)
                {
                    let _flagged = created.send(true);
                }
                let keep = window
                    .len()
                    .saturating_sub(RESPONSE_CREATED_EVENT.len().saturating_sub(1));
                carry = window[keep..].to_vec();
            }
            if client_wr.write_all(&chunk[..read]).await.is_err() {
                break;
            }
        }
        let _shutdown = client_wr.shutdown().await;
    };
    tokio::join!(client_to_upstream, upstream_to_client);
}

/// Insert tenant metadata, token counting, and per-tenant metrics into the
/// qualified native Codex configuration.
fn metered_native_config(
    proxy_port: u16,
    backend_port: u16,
    store: &tempfile::TempDir,
    admin_address: &str,
    pipeline: FaultPipeline,
) -> String {
    const IRR: &str = "      - filter: iterative_request_router\n";
    const DATABASE: &str = "database_url: \"sqlite://responses.db?mode=rwc\"";

    let yaml = std::fs::read_to_string(example_config_path(NATIVE_EXAMPLE)).expect("native Codex example should exist");
    assert!(
        yaml.contains(IRR) && yaml.contains(DATABASE) && yaml.matches(STREAM_EVENTS_FILTER).count() == 1,
        "{NATIVE_EXAMPLE} layout changed"
    );
    let database = store.path().join("responses.db");
    let metering = format!(
        "      - filter: {TENANT_FILTER}\n      - filter: token_usage_metrics\n        tenant_metadata_key: {TENANT_METADATA_KEY}\n        allowed_tenants: [{tenants}]\n        allowed_models: [{CODEX_APPLY_PATCH_MODEL}]\n      - filter: token_count\n        provider: openai\n{IRR}",
        tenants = [
            "completed",
            "context-length",
            "missing-model",
            "quota",
            "stream-failed",
            "interrupted",
            "provider-5xx",
            "truncated",
            "idle"
        ]
        .map(tenant_label)
        .join(", "),
    );
    let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", backend_port)]))
        .replacen(IRR, &metering, 1)
        .replace(
            DATABASE,
            &format!("database_url: \"sqlite://{}?mode=rwc\"", database.display()),
        );
    let patched = match pipeline.stream_timeout_secs {
        Some(secs) => patched.replacen(
            STREAM_EVENTS_FILTER,
            &format!("{STREAM_EVENTS_FILTER}                timeout_secs: {secs}\n"),
            1,
        ),
        None => patched,
    };
    format!("{patched}\nadmin:\n  metrics_address: \"{admin_address}\"\n")
}

// -----------------------------------------------------------------------------
// Utilities
// -----------------------------------------------------------------------------

/// Codex options shared by every scenario.
fn codex_options<'a>(base_url: &'a str, working_dir: &'a std::path::Path) -> CodexRunOptions<'a> {
    CodexRunOptions {
        web_search: CODEX_WEB_SEARCH,
        proxy_base_url: base_url,
        model: CODEX_APPLY_PATCH_MODEL,
        working_dir,
        prompt: PROMPT,
        sandbox: "read-only",
        execution_timeout: CODEX_TIMEOUT,
        no_proxy: "127.0.0.1,localhost",
        netns: None,
        reasoning_effort: None,
        tolerate_timeout: false,
        compaction_limits: None,
        mcp_servers: &[],
    }
}

/// Return the pinned Codex binary, or `None` to skip when it is not configured.
async fn codex_bin() -> Option<std::ffi::OsString> {
    let Some(codex_bin) = std::env::var_os("PRAXIS_TEST_CODEX_BIN") else {
        eprintln!("skipping pinned Codex fault test; PRAXIS_TEST_CODEX_BIN is unset");
        return None;
    };
    assert_pinned_codex_version(&codex_bin).await;
    Some(codex_bin)
}

/// `response.created` for an in-progress response.
fn created_event() -> String {
    sse_event(
        "response.created",
        &serde_json::json!({
            "type": "response.created",
            "sequence_number": 0,
            "response": http_response_resource("in_progress", Vec::new(), serde_json::Value::Null)
        }),
    )
}

/// Assert a non-zero exit whose only terminal event is a failed turn whose
/// message contains `needle`, and that Codex emits a matching `error` event.
///
/// Use this when the CLI embeds request-scoped values, such as the backend URL,
/// in the message it reports.
fn assert_failed_turn_containing(output: &CodexOutput, needle: &str) {
    assert_eq!(output.status.code(), Some(1), "{}", describe(output));
    let terminal = terminal_events(&output.stdout);
    assert_eq!(terminal.len(), 1, "expected one terminal event\n{}", describe(output));
    assert_eq!(terminal[0]["type"], "turn.failed", "{}", describe(output));
    let message = terminal[0]["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains(needle),
        "terminal message {message:?} should contain {needle:?}\n{}",
        describe(output)
    );
    assert!(
        events(&output.stdout).any(|event| event["type"] == "error" && event["message"] == message),
        "Codex should report the terminal failure as an error event\n{}",
        describe(output)
    );
}

/// Assert a non-zero exit whose only terminal event is a failed turn carrying
/// `message`, and that Codex shows the same message as an error event.
fn assert_failed_turn(output: &CodexOutput, message: &str) {
    assert_eq!(output.status.code(), Some(1), "{}", describe(output));
    let terminal = terminal_events(&output.stdout);
    assert_eq!(terminal.len(), 1, "expected one terminal event\n{}", describe(output));
    assert_eq!(terminal[0]["type"], "turn.failed", "{}", describe(output));
    assert_eq!(terminal[0]["error"]["message"], message, "{}", describe(output));
    assert!(
        events(&output.stdout).any(|event| event["type"] == "error" && event["message"] == message),
        "Codex should report the provider failure as an error event\n{}",
        describe(output)
    );
}

/// Parse Codex JSONL events.
fn events(stdout: &str) -> impl Iterator<Item = serde_json::Value> + '_ {
    stdout
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("Codex --json output should be JSONL"))
}

/// Whether Codex emitted an event of `kind`.
fn has_event(stdout: &str, kind: &str) -> bool {
    events(stdout).any(|event| event["type"] == kind)
}

/// Completed or failed turn events.
fn terminal_events(stdout: &str) -> Vec<serde_json::Value> {
    events(stdout)
        .filter(|event| event["type"] == "turn.completed" || event["type"] == "turn.failed")
        .collect()
}

/// Input, output, and reasoning tokens Codex reported on `turn.completed`.
fn turn_usage(stdout: &str) -> Option<(u64, u64, u64)> {
    events(stdout)
        .find(|event| event["type"] == "turn.completed")
        .map(|event| {
            let count = |field: &str| event["usage"][field].as_u64().unwrap_or_default();
            (
                count("input_tokens"),
                count("output_tokens"),
                count("reasoning_output_tokens"),
            )
        })
}

/// Token counters for one tenant and model, keyed by `kind`.
fn parse_token_samples(metrics: &str, tenant: &str) -> HashMap<&'static str, u64> {
    const KINDS: [&str; 3] = ["input", "output", "total"];
    let tenant_label = format!("tenant=\"{tenant}\"");
    let model_label = format!("model=\"{CODEX_APPLY_PATCH_MODEL}\"");
    let mut samples = HashMap::new();
    for line in metrics.lines().filter(|line| {
        line.starts_with(&format!("{TOKENS_METRIC}{{")) && line.contains(&tenant_label) && line.contains(&model_label)
    }) {
        let Some(kind) = KINDS
            .into_iter()
            .find(|kind| line.contains(&format!("kind=\"{kind}\"")))
        else {
            continue;
        };
        let value = line
            .rsplit_once(' ')
            .unwrap_or_else(|| panic!("token sample line should end with a value: {line}"))
            .1
            .parse::<f64>()
            .unwrap_or_else(|error| panic!("token sample value should be a float: {error}"));
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "Prometheus renders integral counters as floats"
        )]
        let value = value as u64;
        assert!(
            samples.insert(kind, value).is_none(),
            "duplicate {kind} token sample for tenant {tenant} and model {CODEX_APPLY_PATCH_MODEL}"
        );
    }
    samples
}

/// Send SIGINT to the Codex process group, as a terminal Ctrl-C would.
fn interrupt(child: &tokio::process::Child) {
    let pid = child.id().expect("Codex should still be running");
    #[expect(clippy::cast_possible_wrap, reason = "process IDs fit in pid_t")]
    let pid = pid as i32;
    // `spawn_codex` puts the child in its own process group, so the negative
    // PID reaches the whole group, including any process Codex started.
    nix::sys::signal::kill(nix::unistd::Pid::from_raw(-pid), nix::sys::signal::Signal::SIGINT)
        .expect("SIGINT should reach Codex");
}

/// Render Codex output for assertion messages.
fn describe(output: &CodexOutput) -> String {
    format!(
        "status: {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        output.stdout,
        output.stderr
    )
}

#[test]
fn token_samples_select_one_tenant_by_kind() {
    let metrics = "\
praxis_ai_tokens_total{tenant=\"codex-fault-quota\",model=\"gpt-5.5\",kind=\"input\"} 3
praxis_ai_tokens_total{tenant=\"codex-fault-completed\",model=\"gpt-5.5\",kind=\"input\"} 16
praxis_ai_tokens_total{tenant=\"codex-fault-completed\",model=\"unknown\",kind=\"input\"} 5
praxis_ai_tokens_total{tenant=\"codex-fault-completed\",model=\"gpt-5.5\",kind=\"output\"} 8
praxis_ai_tokens_total{tenant=\"codex-fault-completed\",model=\"gpt-5.5\",kind=\"total\"} 24
praxis_ai_prompt_tokens_total{tenant=\"codex-fault-completed\"} 99
";
    assert_eq!(
        parse_token_samples(metrics, "codex-fault-completed"),
        HashMap::from([("input", 16), ("output", 8), ("total", 24)])
    );
    assert!(parse_token_samples(metrics, "codex-fault-interrupted").is_empty());
}

#[test]
#[should_panic(expected = "duplicate input token sample")]
fn token_samples_reject_duplicate_kinds() {
    let metrics = "\
praxis_ai_tokens_total{tenant=\"codex-fault-completed\",model=\"gpt-5.5\",kind=\"input\"} 16
praxis_ai_tokens_total{tenant=\"codex-fault-completed\",model=\"gpt-5.5\",kind=\"input\"} 16
";
    parse_token_samples(metrics, "codex-fault-completed");
}
