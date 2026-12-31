// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Black-box Codex CLI acceptance tests for Responses HTTP.
//!
//! Run the pinned compatibility test locally with:
//!
//! ```console
//! PRAXIS_TEST_CODEX_BIN=/absolute/path/to/codex \
//!   cargo test -p praxis-tests-integration --features openai-all --test suite \
//!   codex_http::pinned_codex_completes_chat_backend_coding_workflow_over_http -- --exact
//! ```
//!
//! Required Linux CI runs the passthrough, translated, and stored-response
//! isolation HTTP tests in a loopback-only network namespace with
//! `store-sqlite` enabled. The isolation test,
//! `codex_http::pinned_codex_isolates_stored_responses_by_api_key`, compiles
//! only with `store-sqlite`.
//!
//! The executable must report the version in [`CODEX_PINNED_VERSION`], which
//! `tests/integration/fixtures/codex-cli/pin.toml` single-sources together
//! with the checksum fixture and the CI `CODEX_VERSION` env (see
//! `codex_pin`). Run both pinned HTTP and WebSocket tests with the
//! checksum-verified replacement binary before committing a bump.

use std::{
    collections::HashMap,
    ffi::{OsStr, OsString},
    net::{IpAddr, Ipv4Addr},
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        Arc, LazyLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use jsonschema::{Draft, Validator};
#[cfg(unix)]
use nix::{
    errno::Errno,
    sys::signal::{Signal, kill},
    unistd::Pid,
};
use praxis_test_utils::{
    CapturedHttpRequest, HttpBackendEvent, HttpServerAction, build_pipeline, example_config_path, free_port, http_send,
    json_post, parse_body, parse_status, patch_yaml, start_proxy, start_scripted_http_backend,
    start_scripted_http_backend_turns, start_uri_echo_backend,
};
#[cfg(feature = "store-sqlite")]
use praxis_test_utils::{McpMockConfig, McpToolFixture, start_mcp_mock_server_with_config};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

use super::{
    harness::{CODEX_PINNED_VERSION, CodexCompactionWorkspace, TempWorkspace, child_path},
    live_vllm::acceptance_filter_chain,
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Maximum time allowed for process and pipe cleanup after termination.
const CHILD_CLEANUP_TIMEOUT: Duration = Duration::from_secs(2);
/// Maximum retained bytes from each child output pipe.
const MAX_CHILD_OUTPUT_BYTES: usize = 4_194_304; // 4 MiB
/// Synthetic credential that must reach the test backend.
const TEST_API_KEY: &str = "praxis-http-test-key";
/// Synthetic provider credential that replaces the client credential.
const TEST_PROVIDER_API_KEY: &str = "synthetic-provider-key";
/// Fixed prompt shared by the fixture and child process.
const PROMPT: &str = "Reply with exactly PONG over HTTP. Do not call tools.";

/// Environment variable holding the real vLLM base URL for live acceptance.
const LIVE_VLLM_BASE_URL_ENV: &str = "PRAXIS_TEST_CODEX_VLLM_BASE_URL";
/// Environment variable holding the exact model name served by live vLLM.
const LIVE_VLLM_MODEL_ENV: &str = "PRAXIS_TEST_CODEX_VLLM_MODEL";
/// Environment variable holding the ephemeral bearer Praxis injects upstream.
const LIVE_BACKEND_TOKEN_ENV: &str = "CODEX_BACKEND_TOKEN";
/// Environment variable holding the PostgreSQL response-store URL.
const LIVE_DATABASE_URL_ENV: &str = "PRAXIS_TEST_CODEX_DATABASE_URL";
/// Optional Linux network namespace in which the Codex child must run.
const LIVE_NETNS_ENV: &str = "PRAXIS_TEST_CODEX_NETNS";
/// Address exposed to the isolated Codex namespace by the HTTP observer.
const LIVE_LISTEN_ADDRESS_ENV: &str = "PRAXIS_TEST_CODEX_LISTEN_ADDRESS";
/// Demands a real live run instead of allowing the test to skip.
const REQUIRE_LIVE_ENV: &str = "PRAXIS_TEST_CODEX_REQUIRE_LIVE";
/// Demands that the Codex child run inside an egress-blocked namespace.
const REQUIRE_EGRESS_ISOLATION_ENV: &str = "PRAXIS_TEST_REQUIRE_EGRESS_ISOLATION";
/// Live-model turns include inference and tool execution, so allow more time.
const LIVE_CHILD_TIMEOUT: Duration = Duration::from_secs(300);
/// Shorter deadline for the compaction lane when it runs on the known-limited
/// Qwen3-8B model. Real self-compaction fires within the first minute (the
/// lowered window forces it after the early reads), so this is ample to capture
/// the wire compaction proof while bounding the time wasted when the 8B model
/// then loops re-reading ballast instead of finishing the downstream write. The
/// unfinished write is treated as an expected (XFAIL) model limitation — see
/// [`run_live_codex_compaction_workflow`].
const COMPACTION_XFAIL_CHILD_TIMEOUT: Duration = Duration::from_secs(180);

/// Model identifier (case-insensitive substring) whose self-compaction is proven
/// but whose downstream task completion is an accepted XFAIL. Qwen3-8B reliably
/// self-compacts through Praxis but cannot reliably finish the post-compaction
/// marker write: it falls into a re-read loop and exhausts the deadline, or drops
/// the high-entropy marker across its own lossy summary. The wire compaction
/// proof stays a hard assertion; only task completion is downgraded on this model.
/// See docs/developing/gpu-nightly-suite.md.
const COMPACTION_XFAIL_MODEL: &str = "qwen3-8b";

/// Model identifier whose live web-search turn may skip the final exact-citation
/// assertion. Everything up to the citation is hard on every model: the pinned
/// Codex client completed a clean turn through Praxis, and the relay observed at
/// least one real, correctly credentialed Tavily exchange returning absolute
/// URLs. Qwen3-8B receives those results but does not reliably copy a returned
/// source URL into its own final answer — it cites a URL of its own or none at
/// all — the same documented limitation as the Claude Code lane's server-side
/// web search. Mirrors [`allows_compaction_xfail`]: a candidate dispatch never
/// uses this fallback. See docs/developing/gpu-nightly-suite.md.
const WEB_SEARCH_XFAIL_MODEL: &str = "qwen3-8b";

/// Codex 0.167.0 catalog entry that enables grammar-based `apply_patch`.
/// The older gpt-5.4 entry was removed and falls back to metadata without it.
/// The live test rewrites this client-facing slug to the configured vLLM model.
pub(super) const CODEX_APPLY_PATCH_MODEL: &str = "gpt-5.5";

const CODEX_EDIT_SANDBOX: &str = "danger-full-access";
pub(super) const CODEX_WEB_SEARCH: &str = "disabled";

/// Codex output item types that would indicate an attempted tool call.
const TOOL_ITEM_TYPES: &[&str] = &["command_execution", "file_change", "mcp_tool_call", "web_search"];

/// Marker the local mock MCP server returns for the developer-configured tool.
///
/// Nothing else in the run can produce it, so finding it at the backend and in
/// the client's final answer proves the MCP result traversed the whole loop.
#[cfg(feature = "store-sqlite")]
const CODEX_MCP_MARKER: &str = "CODEX_MCP_ROUNDTRIP_9f3c1a7e";
/// Developer-configured MCP server name the pinned client declares.
#[cfg(feature = "store-sqlite")]
const CODEX_MCP_SERVER: &str = "praxis_probe";
/// The tool the local mock MCP server advertises.
#[cfg(feature = "store-sqlite")]
const CODEX_MCP_TOOL: &str = "ping";
/// Fixed private function name `openai_client_tool_compat` lowers a
/// client-executed `tool_search` to.
#[cfg(feature = "store-sqlite")]
const CODEX_TOOL_SEARCH_FUNCTION: &str = "tool_search";
/// Correlating `call_id` for the scripted `tool_search` turn.
#[cfg(feature = "store-sqlite")]
const CODEX_MCP_SEARCH_CALL_ID: &str = "call_search_1";
/// Correlating `call_id` for the scripted lowered MCP tool call.
#[cfg(feature = "store-sqlite")]
const CODEX_MCP_TOOL_CALL_ID: &str = "call_mcp_1";
/// Query argument the scripted backend sends to the MCP tool.
#[cfg(feature = "store-sqlite")]
const CODEX_MCP_QUERY_ARG: &str = "marker";
/// Flat private function name `openai_client_tool_compat` derives for the
/// discovered `mcp__{server}` namespace member.
///
/// The hashed branch is the documented outcome for a Codex MCP namespace: the
/// namespace embeds the `__` flattening delimiter, so the verbatim name would
/// re-split ambiguously.
#[cfg(feature = "store-sqlite")]
const CODEX_MCP_LOWERED_FUNCTION: &str = "agentic_ns__mcp__praxis_probe__ping___9f13413658d81e67";

// -----------------------------------------------------------------------------
// Compaction acceptance constants
// -----------------------------------------------------------------------------
//
// Pinned Codex (verified 0.144.1 through 0.167.0) against a provider named
// `praxis` does not qualify for remote compaction (`supports_remote_compaction()` is false unless the provider is
// `openai`/Azure), and the `token_budget` window-reset feature ships disabled by
// default. Auto-compaction therefore takes the local inline path
// (`run_inline_auto_compact_task`), which POSTs the summarization prompt to
// `/v1/responses` through Praxis and then replays a `SUMMARY_PREFIX`-headed
// compacted history on the following turn. Neither event surfaces in the
// `codex exec --json` stream, so the definite compaction signal is captured from
// the client->upstream wire by [`HttpTransportObserver`], not inferred from token
// counts or a successful final answer.

/// First line of Codex's `SUMMARIZATION_PROMPT`. Its presence in client->upstream
/// traffic proves Codex issued an inline auto-compaction request through Praxis.
/// The fragment is pure ASCII with no JSON-escaped characters, so it appears
/// verbatim inside the serialized Responses request body.
const CODEX_SUMMARIZATION_PROMPT_NEEDLE: &[u8] = b"You are performing a CONTEXT CHECKPOINT COMPACTION.";
/// First sentence of Codex's `SUMMARY_PREFIX`. It exists only in post-compaction
/// history, so seeing it on the wire proves a request carrying the compacted
/// summary traversed Praxis after compaction.
const CODEX_SUMMARY_PREFIX_NEEDLE: &[u8] =
    b"Another language model started to solve this problem and produced a summary of its thinking process.";
/// Custom-tool result Codex sends back after its local `apply_patch` handler runs.
const CODEX_APPLY_PATCH_OUTPUT_NEEDLE: &[u8] = b"custom_tool_call_output";

/// Advertised context window for the compaction run, kept under the Codex GPU
/// job's vLLM `--max-model-len 16384` so real requests are never rejected.
///
/// Tunable: the effective auto-compaction trigger is
/// `min(model_auto_compact_token_limit, 0.9 * model_context_window)` in the
/// default `Total` scope. May need one GPU-job pass to land mid-task compaction
/// against live Qwen3-8B.
const CODEX_COMPACTION_CONTEXT_WINDOW: i64 = 16_000;
/// Explicit auto-compaction token limit, set low enough that accumulated tool
/// results cross it after the early marker read but well before the backend
/// window, forcing compaction mid-task rather than rejecting an oversized turn.
const CODEX_COMPACTION_AUTO_COMPACT_LIMIT: i64 = 8_000;
/// Number of ballast chapters seeded to grow context across accepted turns.
const CODEX_COMPACTION_BALLAST_CHAPTERS: usize = 10;
/// Approximate bytes per ballast chapter (~1.5k tokens of natural-language text).
const CODEX_COMPACTION_BALLAST_BYTES: usize = 6_000;

/// Prove the pinned Codex client completes an offline turn over HTTP.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pinned_codex_uses_responses_http_through_full_flow() {
    let Some(codex_bin) = std::env::var_os("PRAXIS_TEST_CODEX_BIN") else {
        eprintln!("skipping pinned Codex HTTP acceptance test; PRAXIS_TEST_CODEX_BIN is unset");
        return;
    };
    assert_pinned_codex_version(&codex_bin).await;

    let mut backend = start_scripted_http_backend_turns("POST", "/v1/responses", http_response_script()).await;
    let proxy_port = free_port();
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/http-passthrough.yaml"))
        .expect("http-passthrough example should exist");
    let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let _proxy = start_proxy(&config);
    let observer = HttpTransportObserver::start(proxy_port).await;

    let working_dir = tempfile::tempdir().expect("temporary working directory should be created");
    let proxy_base_url = format!("http://127.0.0.1:{}", observer.port());
    let output = run_codex(
        &codex_bin,
        CodexRunOptions {
            web_search: CODEX_WEB_SEARCH,
            proxy_base_url: &proxy_base_url,
            model: CODEX_APPLY_PATCH_MODEL,
            working_dir: working_dir.path(),
            prompt: PROMPT,
            sandbox: "read-only",
            execution_timeout: Duration::from_secs(30),
            no_proxy: "127.0.0.1,localhost",
            netns: None,
            reasoning_effort: Some("medium"),
            tolerate_timeout: false,
            compaction_limits: None,
            mcp_servers: &[],
        },
    )
    .await;
    assert!(
        output.status.success(),
        "Codex failed with status {status:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        status = output.status.code(),
        stdout = output.stdout,
        stderr = output.stderr
    );
    assert_codex_jsonl(&output.stdout);
    assert!(output.stdout.lines().any(|line| {
        let event = serde_json::from_str(line).expect("Codex --json output should be JSONL");
        codex_turn_has_reasoning_usage(&event)
    }));

    let requests = observe_codex_requests(&mut backend).await;
    assert!(
        !requests.is_empty(),
        "Codex should send at least one HTTP request; got none"
    );
    // Exercise the same catalog entry as GPU acceptance. A client pin bump can
    // remove a model's metadata and silently omit apply_patch before inference.
    let request: serde_json::Value = serde_json::from_slice(&requests[0].body).expect("Codex request should parse");
    assert!(
        request["tools"]
            .as_array()
            .is_some_and(|tools| tools.iter().any(|tool| {
                tool["name"] == "apply_patch"
                    && tool["type"] == "custom"
                    && tool.pointer("/format/type").and_then(serde_json::Value::as_str) == Some("grammar")
            })),
        "pinned Codex must declare grammar-based apply_patch for {CODEX_APPLY_PATCH_MODEL}"
    );
    for request in requests {
        let body: serde_json::Value = serde_json::from_slice(&request.body).expect("Codex request should parse");
        assert_eq!(body["reasoning"]["effort"], "medium");
    }
    assert_no_websocket_upgrades(&mut backend).await;
    assert_no_unexpected_methods(&mut backend).await;
    observer.assert_http_only();
}

/// A streamed Codex turn is stored for its authenticated owner, not for other keys.
#[cfg(feature = "store-sqlite")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pinned_codex_isolates_stored_responses_by_api_key() {
    use serde_json::{Value, json};

    use super::harness::response_isolation::{
        ORIGINAL_STORE_HEADER, RESPONSES_PATH, StoredResponses, TestOwner, assert_no_extra_inference, next_inference,
    };

    let Some(codex_bin) = std::env::var_os("PRAXIS_TEST_CODEX_BIN") else {
        eprintln!("skipping pinned Codex response isolation test; PRAXIS_TEST_CODEX_BIN is unset");
        return;
    };
    assert_pinned_codex_version(&codex_bin).await;

    const CONTINUATION_ID: &str = "resp_owner_a_continued";
    const CONTINUATION_INPUT: &str = "Continue owner A's prior turn.";
    const OWNER_B_ID: &str = "resp_owner_b";
    const OWNER_B_INPUT: &str = "Start owner B's independent turn.";
    let reply = |id, text| {
        let output = json!({
            "type": "message", "id": "msg_stored", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]
        });
        let mut response = http_response_resource("completed", vec![output], Value::Null);
        response["id"] = json!(id);
        HttpServerAction::Json {
            status: 200,
            body: response.to_string(),
        }
    };
    let mut backend = start_scripted_http_backend_turns(
        "POST",
        RESPONSES_PATH,
        vec![
            http_response_turn(),
            reply(CONTINUATION_ID, "Owner A continued."),
            reply(OWNER_B_ID, "Owner B only."),
        ],
    )
    .await;
    let owned = StoredResponses::start(backend.port(), true);
    let port = owned
        .addr()
        .parse::<std::net::SocketAddr>()
        .expect("proxy listen address")
        .port();
    let observer = HttpTransportObserver::start(port).await;

    let working_dir = tempfile::tempdir().expect("temporary Codex workspace");
    let proxy_base_url = format!("http://127.0.0.1:{}", observer.port());
    let output = run_codex_with_client(
        &codex_bin,
        CodexRunOptions {
            web_search: CODEX_WEB_SEARCH,
            proxy_base_url: &proxy_base_url,
            model: CODEX_APPLY_PATCH_MODEL,
            working_dir: working_dir.path(),
            prompt: PROMPT,
            sandbox: "read-only",
            execution_timeout: Duration::from_secs(30),
            no_proxy: "127.0.0.1,localhost",
            netns: None,
            reasoning_effort: Some("medium"),
            tolerate_timeout: false,
            compaction_limits: None,
            mcp_servers: &[],
        },
        Some(TestOwner::A.fixture_value()),
    )
    .await;
    assert!(
        output.status.success(),
        "Codex failed: {status:?}\n{stdout}\n{stderr}",
        status = output.status,
        stdout = output.stdout,
        stderr = output.stderr,
    );
    assert_codex_jsonl(&output.stdout);
    observer.assert_http_only();

    let initial = next_inference(&mut backend).await;
    let initial_body: Value = serde_json::from_slice(&initial.body).expect("Codex request should be JSON");
    assert_eq!(initial_body["stream"], true, "Codex should request a stream");
    assert_eq!(
        initial_body["store"], true,
        "the fixture should opt the turn into storage"
    );
    // The pin opts out on the wire; only the local fixture opts back in.
    assert_eq!(
        initial
            .headers
            .get(ORIGINAL_STORE_HEADER)
            .and_then(|header| header.to_str().ok()),
        Some("false"),
        "the pinned client must send store:false before the fixture rewrite"
    );

    // Codex exec drives the initial turn, but does not expose the resource
    // lifecycle methods or accept an arbitrary previous_response_id. Exercise
    // those APIs as the two clients on the same authenticated listener.
    tokio::task::block_in_place(|| {
        let (status, stored_a) = owned.get(TestOwner::A, HTTP_RESPONSE_ID);
        assert_eq!(status, 200, "A should retrieve the stored Codex response: {stored_a}");
        assert_eq!(stored_a["id"], HTTP_RESPONSE_ID);
        assert_eq!(
            stored_a.pointer("/output/1/content/0/text").and_then(Value::as_str),
            Some("PONG")
        );

        let (status, continued) = owned.create(
            TestOwner::A,
            &json!({
                "model": CODEX_APPLY_PATCH_MODEL,
                "input": CONTINUATION_INPUT,
                "store": true,
                "previous_response_id": HTTP_RESPONSE_ID
            }),
        );
        assert_eq!(
            status, 200,
            "A should be able to continue its own response: {continued}"
        );
        assert_eq!(continued["id"], CONTINUATION_ID);
        assert_eq!(continued["previous_response_id"], HTTP_RESPONSE_ID);

        let (status, created_b) = owned.create(
            TestOwner::B,
            &json!({"model": CODEX_APPLY_PATCH_MODEL, "input": OWNER_B_INPUT, "store": true}),
        );
        assert_eq!(status, 200, "B should be authenticated for its own turn: {created_b}");
        let (status, stored_b) = owned.get(TestOwner::B, OWNER_B_ID);
        assert_eq!(status, 200, "B should retrieve its own response: {stored_b}");
        assert_eq!(stored_b["id"], OWNER_B_ID);
        assert_eq!(
            stored_b.pointer("/output/0/content/0/text").and_then(Value::as_str),
            Some("Owner B only.")
        );

        owned.assert_foreign_response_hidden(
            TestOwner::B,
            CODEX_APPLY_PATCH_MODEL,
            HTTP_RESPONSE_ID,
            &[PROMPT, HTTP_REASONING_MARKER, "PONG"],
        );
        assert_eq!(owned.get(TestOwner::A, HTTP_RESPONSE_ID), (200, stored_a));
    });

    let continued = next_inference(&mut backend).await;
    let independent = next_inference(&mut backend).await;
    assert_no_extra_inference(&mut backend).await;
    let continued: Value = serde_json::from_slice(&continued.body).expect("continuation request should be JSON");
    assert!(
        continued.get("previous_response_id").is_none(),
        "Praxis should resolve the ID locally"
    );
    let history = continued["input"]
        .as_array()
        .expect("rehydrated input should be an array");
    // The rehydrated Codex turns use text parts, while the new input stays a string.
    let position = |role: &str, text: &str| {
        history
            .iter()
            .position(|item| {
                let content = &item["content"];
                item["role"] == role
                    && (content.as_str() == Some(text)
                        || content
                            .as_array()
                            .is_some_and(|parts| parts.iter().any(|part| part["text"] == text)))
            })
            .unwrap_or_else(|| panic!("inference should see the {role} turn with {text:?}"))
    };
    let user = position("user", PROMPT);
    let assistant = position("assistant", "PONG");
    let follow_up = position("user", CONTINUATION_INPUT);
    assert!(
        user < assistant && assistant < follow_up,
        "inference should receive the Codex prompt, answer, and new input in order"
    );
    let independent: Value = serde_json::from_slice(&independent.body).expect("B's request should be JSON");
    assert_eq!(independent["input"], OWNER_B_INPUT);
}

/// Prove the pinned client completes a translated, multi-turn coding workflow.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pinned_codex_completes_chat_backend_coding_workflow_over_http() {
    let Some(codex_bin) = std::env::var_os("PRAXIS_TEST_CODEX_BIN") else {
        eprintln!("skipping pinned Codex HTTP acceptance test; PRAXIS_TEST_CODEX_BIN is unset");
        return;
    };
    assert_pinned_codex_version(&codex_bin).await;

    let workspace = TempWorkspace::new().expect("temporary coding workspace should be created");
    let mut backend =
        start_scripted_http_backend_turns("POST", "/v1/chat/completions", chat_coding_response_script()).await;
    let proxy_port = free_port();
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/codex-http-chat-translation.yaml"))
        .expect("Codex translated-provider example should exist");
    let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let _proxy = start_proxy(&config);
    let observer = HttpTransportObserver::start(proxy_port).await;

    let prompt = "Inspect input.json, copy its expected_content value into result.txt, run ./verify.sh, then summarize with exactly TASK_COMPLETE.";
    let proxy_base_url = format!("http://127.0.0.1:{}", observer.port());
    let output = run_codex(
        &codex_bin,
        CodexRunOptions {
            web_search: CODEX_WEB_SEARCH,
            proxy_base_url: &proxy_base_url,
            model: "test-model",
            working_dir: workspace.path(),
            prompt,
            sandbox: CODEX_EDIT_SANDBOX,
            execution_timeout: Duration::from_secs(30),
            no_proxy: "127.0.0.1,localhost",
            netns: None,
            reasoning_effort: None,
            tolerate_timeout: false,
            compaction_limits: None,
            mcp_servers: &[],
        },
    )
    .await;
    assert!(
        output.status.success(),
        "Codex failed with status {status:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        status = output.status.code(),
        stdout = output.stdout,
        stderr = output.stderr
    );
    workspace.assert_successful_completion();

    let requests = observe_translated_chat_requests(&mut backend).await;
    assert_translated_tool_turns(&requests);
    observer.assert_http_only();
    assert_coding_codex_jsonl(&output.stdout);
}

/// Prove pinned Codex completes a developer-configured MCP tool round trip.
///
/// Codex declares a `[mcp_servers.<name>]` Streamable HTTP server and offers its
/// tools to the model through the client-executed `tool_search` tool. The
/// round trip has four legs, each asserted on its own surface:
///
/// 1. The client declares a client-executed `tool_search` and discovers the MCP tool as a `mcp__{server}` `namespace`
///    member in its own `tool_search_output` history.
/// 2. `openai_client_tool_compat` lowers that discovered namespace to one flat `function` tool for the function-only
///    backend, and no `namespace` declaration ever reaches it.
/// 3. The backend's call for the lowered function is restored to the client as a namespaced call, and Codex invokes the
///    real local MCP server.
/// 4. The MCP result marker comes back through Praxis to the backend and into a completed client turn.
///
/// The backend is scripted and the MCP server is local, so no model or external
/// network is involved. Real OpenShell container execution is not covered here
/// and is tracked separately.
#[cfg(feature = "store-sqlite")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pinned_codex_completes_developer_mcp_tool_round_trip_over_http() {
    let Some(codex_bin) = std::env::var_os("PRAXIS_TEST_CODEX_BIN") else {
        eprintln!("skipping pinned Codex developer MCP acceptance test; PRAXIS_TEST_CODEX_BIN is unset");
        return;
    };
    assert_pinned_codex_version(&codex_bin).await;

    // A local Streamable HTTP MCP server keeps the client's tool call offline and
    // deterministic: its tool returns a marker nothing else in the run invents.
    let mcp = start_mcp_mock_server_with_config(McpMockConfig {
        tools: vec![
            McpToolFixture::new(CODEX_MCP_TOOL)
                .with_description("Return the Praxis verification marker.")
                .with_input_schema(serde_json::json!({
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                }))
                .with_result_text(CODEX_MCP_MARKER),
        ],
        ..McpMockConfig::default()
    });

    let mut backend = start_scripted_http_backend_turns("POST", "/v1/responses", developer_mcp_response_script()).await;
    let proxy_port = free_port();
    let example = "openai/responses/client-tool-compat.yaml";
    let yaml = std::fs::read_to_string(example_config_path(example)).expect("client-tool-compat example should exist");
    // Keep the example's SQLite response store inside a temporary directory so the
    // run leaves the worktree untouched and cannot read another test's state.
    let store_dir = tempfile::tempdir().expect("temporary response store directory should be created");
    let database_url = format!("sqlite://{}/responses.db?mode=rwc", store_dir.path().display());
    let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]))
        .replace("sqlite://responses.db?mode=rwc", &database_url);
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let _proxy = start_proxy(&config);
    let observer = HttpTransportObserver::start(proxy_port).await;

    let working_dir = tempfile::tempdir().expect("temporary working directory should be created");
    let proxy_base_url = format!("http://127.0.0.1:{}", observer.port());
    let mcp_url = format!("http://{}{}", mcp.endpoint(), mcp.path());
    let options = CodexRunOptions {
        web_search: CODEX_WEB_SEARCH,
        proxy_base_url: &proxy_base_url,
        model: CODEX_APPLY_PATCH_MODEL,
        working_dir: working_dir.path(),
        prompt: "Call the praxis_probe MCP tool once, then answer with the marker it returns.",
        sandbox: "read-only",
        execution_timeout: Duration::from_secs(60),
        no_proxy: "127.0.0.1,localhost",
        netns: None,
        reasoning_effort: None,
        tolerate_timeout: false,
        compaction_limits: None,
        mcp_servers: &[CodexMcpServer {
            name: CODEX_MCP_SERVER,
            url: &mcp_url,
        }],
    };
    let output = run_codex(&codex_bin, options).await;
    assert!(
        output.status.success(),
        "Codex failed with status {status:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        status = output.status.code(),
        stdout = output.stdout,
        stderr = output.stderr
    );

    let requests = observe_codex_requests(&mut backend).await;
    assert!(
        requests.len() >= 3,
        "the round trip needs a search turn, a call turn and an answer turn; got {} request(s)",
        requests.len()
    );
    let bodies: Vec<serde_json::Value> = requests
        .iter()
        .map(|request| serde_json::from_slice(&request.body).expect("Codex request should parse"))
        .collect();

    assert!(
        bodies[0]["tools"].as_array().is_some_and(|tools| tools
            .iter()
            .any(|tool| tool["type"] == "function" && tool["name"] == CODEX_TOOL_SEARCH_FUNCTION)),
        "the lowered client-executed tool_search function should lead the first backend request; saw tools: {tools}",
        tools = serde_json::to_string(&bodies[0]["tools"]).unwrap_or_default()
    );
    assert!(
        !declares_lowered_mcp_function(&bodies[0]),
        "the lowered MCP member must not be declared before the client's tool_search runs"
    );
    assert!(
        bodies.iter().all(|body| !declares_rich_mcp_or_search_tool(body)),
        "no raw namespace or tool_search declaration may reach a function-only backend"
    );
    let hoisted = bodies
        .iter()
        .position(declares_lowered_mcp_function)
        .unwrap_or_else(|| {
            panic!(
                "no request declared the lowered MCP member function {CODEX_MCP_LOWERED_FUNCTION}; saw tools: {tools}",
                tools =
                    serde_json::to_string(&bodies.iter().map(|b| &b["tools"]).collect::<Vec<_>>()).unwrap_or_default()
            )
        });
    assert!(
        hoisted >= 1,
        "the lowered member appears only after the client's own tool search"
    );
    assert!(
        history_carries_mcp_discovery(&bodies[hoisted], CODEX_MCP_SEARCH_CALL_ID),
        "the client's mcp__{CODEX_MCP_SERVER} discovery result for {CODEX_MCP_SEARCH_CALL_ID} should cross Praxis into the hoisting request"
    );
    let result_turn = bodies
        .iter()
        .position(|body| history_carries_mcp_result(body, CODEX_MCP_TOOL_CALL_ID))
        .unwrap_or_else(|| {
            panic!("the MCP result {CODEX_MCP_MARKER} for {CODEX_MCP_TOOL_CALL_ID} never returned to the backend")
        });
    assert!(
        result_turn > hoisted,
        "the MCP result turn ({result_turn}) must strictly follow the hoisting turn ({hoisted})"
    );
    assert!(
        history_carries_lowered_mcp_call(&bodies[result_turn], CODEX_MCP_TOOL_CALL_ID),
        "the restored namespaced call for {CODEX_MCP_TOOL_CALL_ID} should come back as its lowered function on the result turn"
    );

    assert!(
        mcp.method_count("initialize") >= 1,
        "Codex should initialize the MCP server before calling its tools"
    );
    assert_eq!(
        mcp.tool_call_count(CODEX_MCP_TOOL),
        1,
        "Codex should call the developer MCP tool exactly once"
    );
    let recorded_tool_call = mcp
        .received_requests()
        .into_iter()
        .find(|req| req.json_rpc_method.as_deref() == Some("tools/call"))
        .expect("MCP mock should have recorded the tools/call request");
    let recorded_body: serde_json::Value =
        serde_json::from_str(&recorded_tool_call.body).expect("recorded MCP tools/call body should be JSON");
    assert_eq!(
        recorded_body["params"]["arguments"]["query"].as_str(),
        Some(CODEX_MCP_QUERY_ARG),
        "the MCP server must receive the argument emitted by the backend"
    );
    assert_developer_mcp_codex_jsonl(&output.stdout);
    let transport = observer.assert_http_only();
    assert_no_websocket_upgrades(&mut backend).await;
    assert_no_unexpected_methods(&mut backend).await;
    record_codex_capabilities(
        example,
        &options,
        transport,
        &acceptance_filter_chain(&config),
        &[("developer-configured MCP tool round-trip", "passed")],
    );
}

/// Prove pinned Codex applies a patch through Praxis and vLLM's native
/// Responses endpoint on the GPU runner.
///
/// Codex declares `apply_patch` as a grammar-constrained custom tool. The
/// client-tool compatibility filter lowers it to a private function for vLLM,
/// then restores the canonical tool lifecycle before Codex sees it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_completes_native_vllm_apply_patch_workflow_over_http() {
    let Some(live) = CodexLiveConfig::from_env() else {
        return;
    };
    assert_pinned_codex_version(&live.codex_bin).await;
    live.require_egress_isolation_if_demanded();

    let proxy_port = free_port();
    let example = "openai/responses/client-tool-compat.yaml";
    let yaml =
        std::fs::read_to_string(example_config_path(example)).expect("Codex native Responses example should exist");
    let patched = patch_live_native_codex_config(
        &yaml,
        proxy_port,
        &live.vllm_authority,
        &live.backend_token,
        live.database_url
            .as_deref()
            .unwrap_or_else(|| panic!("{LIVE_DATABASE_URL_ENV} must be set for the native vLLM acceptance test")),
    );
    let patched = patch_live_apply_patch_model_alias(&patched, &live.model);
    let config = praxis_core::config::Config::from_yaml(&patched).expect("live native Codex config should parse");

    run_live_codex_apply_patch_workflow(&live, proxy_port, config, example, live.candidate).await;
}

/// Prove pinned Codex applies the same patch through Praxis's rich-client-tool
/// Responses-to-Chat composition against live vLLM.
///
/// The backend requires a fresh credential from [`LIVE_BACKEND_TOKEN_ENV`],
/// while Codex only receives [`TEST_API_KEY`]. A successful turn therefore also
/// proves Praxis replaced the gateway credential before forwarding. The
/// deterministic scripted test above remains the exact provider-wire oracle;
/// this test adds real-model and real-client behavior without asserting
/// model-dependent prose or turn count.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_completes_translated_vllm_apply_patch_workflow_over_http() {
    let Some(live) = CodexLiveConfig::from_env() else {
        return;
    };
    assert_pinned_codex_version(&live.codex_bin).await;
    live.require_egress_isolation_if_demanded();

    let proxy_port = free_port();
    let example = "openai/responses/client-tool-compat-chat-completions.yaml";
    let yaml = std::fs::read_to_string(example_config_path(example))
        .expect("Codex client-tool Chat composition example should exist");
    let patched = patch_live_codex_config(
        &yaml,
        proxy_port,
        &live.vllm_authority,
        &live.backend_token,
        live.database_url
            .as_deref()
            .unwrap_or_else(|| panic!("{LIVE_DATABASE_URL_ENV} must be set for the translated vLLM acceptance test")),
    );
    let patched = patch_live_apply_patch_model_alias(&patched, &live.model);
    let config = praxis_core::config::Config::from_yaml(&patched).expect("live Codex config should parse");

    run_live_codex_apply_patch_workflow(&live, proxy_port, config, example, false).await;
}

/// Exercise the hosted search declared by the real CLI on each upstream route.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_native_live_web_search() {
    run_codex_web_search(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_translated_live_web_search() {
    run_codex_web_search(true).await;
}

async fn run_codex_web_search(translated: bool) {
    let Some(live) = CodexLiveConfig::from_env() else {
        return;
    };
    assert_pinned_codex_version(&live.codex_bin).await;
    live.require_egress_isolation_if_demanded();
    if let Some(namespace) = &live.netns {
        verify_egress_isolation(namespace);
    }
    let key = std::env::var("TAVILY_API_KEY").expect("live search requires TAVILY_API_KEY");
    assert!(!key.is_empty(), "live search requires a nonempty provider key");
    let relay = praxis_test_utils::start_tavily_relay();
    let port = free_port();
    let (example, config) = codex_search_config(translated, port, &live, &relay.base_url());
    print_acceptance_filter_chain(&config);
    let _proxy = start_proxy(&config);
    let observer = HttpTransportObserver::start_on(port, live.listen_address).await;
    let workspace = tempfile::tempdir().expect("temporary Codex workspace");
    let options = CodexRunOptions {
        web_search: "live",
        proxy_base_url: &format!("http://{}:{}", live.listen_address, observer.port()),
        model: CODEX_APPLY_PATCH_MODEL,
        working_dir: workspace.path(),
        prompt: "Use the web search tool to find the Rust project's latest stable release announcement. Give its title and cite one exact source URL from the search results on a line by itself. Do not use shell commands.",
        sandbox: "read-only",
        execution_timeout: LIVE_CHILD_TIMEOUT,
        no_proxy: &format!("127.0.0.1,localhost,{}", live.listen_address),
        netns: live.netns.as_deref(),
        reasoning_effort: None,
        // Report timeouts here without printing the live search transcript.
        tolerate_timeout: true,
        compaction_limits: None,
        mcp_servers: &[],
    };
    let output = run_codex(&live.codex_bin, options).await;
    assert!(!output.timed_out, "Codex live search exceeded {LIVE_CHILD_TIMEOUT:?}");
    assert!(output.status.success(), "Codex search exited with {}", output.status);
    let captures = relay.captures();
    assert!(!captures.is_empty(), "Praxis made no Tavily request");
    let authorization = format!("Bearer {key}");
    let mut sources = Vec::new();
    for capture in &captures {
        assert!(
            capture.authorization.as_deref() == Some(&authorization),
            "incorrect Tavily credential"
        );
        assert_eq!(capture.status, 200, "Tavily request failed");
        assert!(
            capture.request["query"].as_str().is_some_and(|q| !q.trim().is_empty()),
            "Tavily query must be nonempty"
        );
        for result in capture.response["results"].as_array().expect("Tavily results") {
            let url = result["url"].as_str().expect("Tavily result URL");
            assert!(
                url.starts_with("https://") || url.starts_with("http://"),
                "Tavily result URL must be absolute HTTP(S)"
            );
            sources.push(url);
        }
    }
    assert!(
        !sources.is_empty(),
        "Tavily returned no source URLs across {} searches",
        captures.len()
    );
    let citation =
        completed_codex_citation(&output.stdout, &sources).expect("Codex must complete a turn with an agent answer");
    // XFAIL on the known-limited model, mirroring the compaction lane: the
    // exchange invariants above stay hard on every model, but Qwen3-8B does not
    // reliably copy a returned source URL into its own final answer, so the
    // citation stays unverified instead of failing the job. A candidate
    // dispatch or a capable model falls through to the full assertion.
    if !citation.exact_match && allows_web_search_xfail(&live.model, live.candidate) {
        record_codex_capabilities(
            example,
            &options,
            observer.assert_http_only(),
            &acceptance_filter_chain(&config),
            &[("cited live search source", "unverified")],
        );
        eprintln!(
            "XFAIL (model `{model}`, documented Qwen3-8B limitation): the pinned Codex \
             client completed a clean turn through Praxis and the relay observed \
             {searches} valid Tavily search(es) returning {sources} URL(s), but the final \
             answer did not cite one of them verbatim ({answer_urls} answer URL token(s), \
             trailing-slash-only difference: {trailing_slash}). Only the model-cited \
             citation is unverified. Point the lane at a capable model to enforce the \
             exact match. See docs/developing/gpu-nightly-suite.md.",
            model = live.model,
            searches = captures.len(),
            sources = sources.len(),
            answer_urls = citation.answer_urls,
            trailing_slash = citation.trailing_slash_difference,
        );
        return;
    }
    assert!(
        citation.exact_match,
        "completed Codex answer must cite an exact URL returned by Tavily: {} searches, {} returned URLs, {} answer URL tokens, trailing-slash-only difference: {}",
        captures.len(),
        sources.len(),
        citation.answer_urls,
        citation.trailing_slash_difference
    );
    record_codex_capabilities(
        example,
        &options,
        observer.assert_http_only(),
        &acceptance_filter_chain(&config),
        &[("cited live search source", "passed")],
    );
}

/// Add hosted search dispatch and its next-round transition to the tested route.
fn codex_search_config(
    translated: bool,
    port: u16,
    live: &CodexLiveConfig,
    relay_url: &str,
) -> (&'static str, praxis_core::config::Config) {
    let example = if translated {
        "openai/responses/client-tool-compat-chat-completions.yaml"
    } else {
        "openai/responses/client-tool-compat.yaml"
    };
    let yaml = std::fs::read_to_string(example_config_path(example)).expect("Codex example");
    let patch = if translated {
        patch_live_codex_config
    } else {
        patch_live_native_codex_config
    };
    let yaml = patch(
        &yaml,
        port,
        &live.vllm_authority,
        &live.backend_token,
        live.database_url.as_deref().expect("live search requires PostgreSQL"),
    );
    let yaml = patch_live_apply_patch_model_alias(&yaml, &live.model);
    let yaml = yaml
        .replace(
            "              - filter: openai_agentic_loop",
            &format!(
                r#"              - filter: openai_web_search_dispatch
                provider: tavily
                api_key:
                  env_var: TAVILY_API_KEY
                base_url: {relay_url}
                outbound_chain:
                  name: search-outbound
                  filters:
                    - filter: request_id
              - filter: openai_agentic_loop"#
            ),
        )
        .replace(
            "            on_result:",
            r#"            on_result:
              - filter: openai_agentic_loop
                key: action
                value: loop
                next: inference"#,
        );
    let mut config = praxis_core::config::Config::from_yaml(&yaml).expect("managed Codex search configuration");
    if !translated {
        let router = config.filter_chains[0]
            .filters
            .iter_mut()
            .find(|f| f.filter_type == "iterative_request_router")
            .expect("router");
        let search = router.config["steps"][0]["filters"]
            .as_sequence_mut()
            .expect("filters")
            .iter_mut()
            .find(|f| f["filter"] == "openai_web_search_dispatch")
            .expect("search");
        search["native_tool_compat"] = serde_yaml::Value::Bool(true);
    }
    // The gateway contacts the host-side Tavily relay on loopback.
    config.insecure_options.allow_private_upstreams = true;
    (example, config)
}

#[tokio::test]
async fn codex_search_builds_the_dispatch_loop_on_both_routes() {
    for translated in [false, true] {
        let live = CodexLiveConfig {
            codex_bin: OsString::new(),
            vllm_authority: "127.0.0.1:8000".into(),
            model: "qwen3-8b".into(),
            candidate: false,
            backend_token: "test-key".into(),
            database_url: Some("postgres://u:p@127.0.0.1/db".into()),
            listen_address: IpAddr::V4(Ipv4Addr::LOCALHOST),
            netns: None,
        };
        let (_, mut config) = codex_search_config(translated, 18080, &live, "http://127.0.0.1:12345");
        let router = config.filter_chains[0]
            .filters
            .iter_mut()
            .find(|f| f.filter_type == "iterative_request_router")
            .expect("iteration router");
        let step = &mut router.config["steps"][0];
        assert_eq!(step["on_result"][0]["next"].as_str(), Some("inference"));
        let dispatcher = step["filters"]
            .as_sequence_mut()
            .unwrap()
            .iter_mut()
            .find(|f| f["filter"].as_str() == Some("openai_web_search_dispatch"))
            .expect("search dispatcher");
        assert_eq!(dispatcher["api_key"]["env_var"].as_str(), Some("TAVILY_API_KEY"));
        dispatcher["api_key"] = serde_yaml::from_str("value: synthetic-key").unwrap();
        let _pipeline = build_pipeline(&config);
    }
}

/// Content-free evidence from the final agent message of a completed turn.
#[derive(Debug, Default)]
struct CodexCitation {
    answer_urls: usize,
    exact_match: bool,
    trailing_slash_difference: bool,
}

fn completed_codex_citation(stdout: &str, sources: &[&str]) -> Option<CodexCitation> {
    let mut citation = None;
    for line in stdout.lines() {
        let event: serde_json::Value = serde_json::from_str(line).ok()?;
        match event["type"].as_str() {
            Some("item.completed") if event["item"]["type"] == "agent_message" => {
                citation = event["item"]["text"].as_str().map(|answer| {
                    let mut evidence = CodexCitation::default();
                    for token in answer.split(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '<' | '>')) {
                        if token.starts_with("https://") || token.starts_with("http://") {
                            evidence.answer_urls += 1;
                            evidence.exact_match |= sources.contains(&token);
                            evidence.trailing_slash_difference |= sources.iter().any(|&source| {
                                token.strip_suffix('/') == Some(source) || source.strip_suffix('/') == Some(token)
                            });
                        }
                    }
                    evidence
                });
            },
            Some("turn.completed") => return citation,
            Some("turn.failed" | "error") => return None,
            _ => {},
        }
    }
    None
}

#[test]
fn codex_search_requires_a_completed_answer_with_a_returned_source() {
    let source = "https://example.org/release";
    let item =
        |kind, text: &str| serde_json::json!({"type":"item.completed","item":{"type":kind,"text":text}}).to_string();
    let done = r#"{"type":"turn.completed"}"#;
    let answer = item("agent_message", &format!("[Release]({source})"));
    let completed = |trace: &str| completed_codex_citation(trace, &[source]);
    let exact = completed(&format!("{answer}\n{done}")).unwrap();
    assert!(exact.exact_match);
    assert_eq!(exact.answer_urls, 1);
    assert!(!exact.trailing_slash_difference);

    for trace in [answer.clone(), format!("{}\n{done}", item("command_execution", source))] {
        assert!(completed(&trace).is_none());
    }
    for (text, count, trailing_slash) in [
        ("No source", 0, false),
        ("https://example.org/releases", 1, false),
        ("[Release](https://example.org/release/)", 1, true),
    ] {
        let last = item("agent_message", text);
        let evidence = completed(&format!("{answer}\n{last}\n{done}")).unwrap();
        assert_eq!(evidence.answer_urls, count);
        assert_eq!(evidence.trailing_slash_difference, trailing_slash);
        assert!(!evidence.exact_match);
    }
}

/// Prove a pinned Codex session crosses its own context limit mid-task, performs
/// the client's inline auto-compaction through Praxis, and still finishes the
/// coding task against live vLLM.
///
/// Context grows across many accepted turns (the marker is read first, then one
/// ballast chapter per turn) until accumulated usage crosses the lowered
/// `model_auto_compact_token_limit`. Codex then runs `run_inline_auto_compact_task`
/// — POSTing its `SUMMARIZATION_PROMPT` to `/v1/responses` and replaying a
/// `SUMMARY_PREFIX`-headed compacted history — both of which
/// [`HttpTransportObserver`] captures on the client->upstream wire. The run never
/// calls an SDK compact endpoint, injects a canned summary, or enables a Praxis
/// compaction filter: compaction is driven entirely by the pinned client.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pinned_codex_compaction_crosses_context_window_over_http() {
    let Some(live) = CodexLiveConfig::from_env() else {
        return;
    };
    assert_pinned_codex_version(&live.codex_bin).await;
    live.require_egress_isolation_if_demanded();

    let proxy_port = free_port();
    let example = "openai/responses/client-tool-compat.yaml";
    let yaml =
        std::fs::read_to_string(example_config_path(example)).expect("Codex native Responses example should exist");
    let patched = patch_live_native_codex_config(
        &yaml,
        proxy_port,
        &live.vllm_authority,
        &live.backend_token,
        live.database_url
            .as_deref()
            .unwrap_or_else(|| panic!("{LIVE_DATABASE_URL_ENV} must be set for the compaction vLLM acceptance test")),
    );
    let config = praxis_core::config::Config::from_yaml(&patched).expect("live compaction Codex config should parse");

    run_live_codex_compaction_workflow(&live, proxy_port, config, example).await;
}

/// Run the same verifier with default permissions in both live workflows.
const LIVE_VERIFY_INSTRUCTION: &str = "Run exactly `./verify.sh` with default permissions, omit the sandbox_permissions argument, and confirm it exits 0.";

/// Persist only assertions reached by this invocation for the CI qualification artifact.
fn record_codex_capabilities(
    example: &str,
    options: &CodexRunOptions<'_>,
    transport: &str,
    filters: &[String],
    outcomes: &[(&str, &str)],
) {
    if let Some(path) = std::env::var_os("PRAXIS_TEST_CODEX_EVIDENCE") {
        let evidence = capability_evidence(
            example,
            options.model,
            transport,
            options.sandbox,
            options.web_search,
            filters,
            outcomes,
        );
        if let Err(error) = std::fs::write(path, evidence.to_string()) {
            eprintln!("Could not write Codex capability evidence: {error}");
        }
    }
}

/// Build the capability evidence. Separated from I/O so a unit test can pin the
/// JSON contract the qualification capture and report consume.
#[expect(clippy::too_many_arguments, reason = "one flat record mirroring the evidence keys")]
fn capability_evidence(
    example: &str,
    client_model: &str,
    transport: &str,
    sandbox: &str,
    web_search: &str,
    filters: &[String],
    outcomes: &[(&str, &str)],
) -> serde_json::Value {
    serde_json::json!({
        "example": example,
        "client_version": CODEX_PINNED_VERSION,
        "client_model": client_model,
        "transport": transport,
        "sandbox": sandbox,
        "web_search": web_search,
        "gateway_filters": filters,
        "outcomes": outcomes,
    })
}

/// Drive a pinned-Codex apply_patch task through one live Praxis pipeline.
async fn run_live_codex_apply_patch_workflow(
    live: &CodexLiveConfig,
    proxy_port: u16,
    config: praxis_core::config::Config,
    example: &str,
    require_reasoning: bool,
) {
    let workspace = TempWorkspace::new().expect("temporary coding workspace should be created");
    std::fs::remove_file(workspace.path().join("result.txt"))
        .expect("apply_patch target should be absent so Codex must create it");
    let _proxy = start_proxy(&config);
    print_acceptance_filter_chain(&config);
    let observer = HttpTransportObserver::start_on(proxy_port, live.listen_address).await;

    if let Some(namespace) = &live.netns {
        verify_egress_isolation(namespace);
    }

    let thinking_suffix = if require_reasoning { "" } else { " /no_think" };
    let prompt = format!(
        "You MUST use the apply_patch tool exactly once with this exact patch to add result.txt:\n\
         *** Begin Patch\n*** Add File: result.txt\n+{}\n*** End Patch\n\n\
         Do not use exec_command or another tool to write or edit files.\n\
         After apply_patch succeeds, use exec_command only for verification. {LIVE_VERIFY_INSTRUCTION}\n\
         Do not answer before verification succeeds. Then summarize what changed.{thinking_suffix}",
        workspace.expected_content(),
    );
    let proxy_base_url = format!("http://{}:{}", live.listen_address, observer.port());
    let no_proxy = format!("127.0.0.1,localhost,{}", live.listen_address);
    let options = CodexRunOptions {
        web_search: CODEX_WEB_SEARCH,
        proxy_base_url: &proxy_base_url,
        model: CODEX_APPLY_PATCH_MODEL,
        working_dir: workspace.path(),
        prompt: &prompt,
        sandbox: CODEX_EDIT_SANDBOX,
        execution_timeout: LIVE_CHILD_TIMEOUT,
        no_proxy: &no_proxy,
        netns: live.netns.as_deref(),
        reasoning_effort: require_reasoning.then_some("medium"),
        tolerate_timeout: false,
        compaction_limits: None,
        mcp_servers: &[],
    };
    let output = run_codex(&live.codex_bin, options).await;
    assert!(
        output.status.success(),
        "Codex failed with status {status:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        status = output.status.code(),
        stdout = output.stdout,
        stderr = output.stderr
    );

    // Preserve the client trace even when a later workspace or wire assertion fails.
    eprintln!(
        "Codex live apply_patch stdout:\n{}\nstderr:\n{}",
        output.stdout, output.stderr
    );
    let transport = observer.assert_http_only();
    // Check the client-visible tool lifecycle and workspace result before the wire
    // observer assertion. If the model completes without returning a client-tool
    // result, this reports Codex's JSONL trace instead of masking it with the more
    // generic missing-wire-output error.
    assert_live_apply_patch_codex_jsonl(&output.stdout, require_reasoning);
    assert_eq!(
        workspace.read_result().expect("result.txt should be readable"),
        format!("{}\n", workspace.expected_content()),
        "the apply_patch call should create the exact expected file content",
    );
    observer.assert_apply_patch_output_traversed_praxis();
    workspace.assert_successful_completion();
    record_codex_capabilities(
        example,
        &options,
        transport,
        &acceptance_filter_chain(&config),
        &[("verified file edit", "passed")],
    );
}

/// Drive a pinned-Codex coding task whose growing context forces the client's own
/// inline auto-compaction mid-run, then assert compaction traversed Praxis.
///
/// The oracle is tiered. The wire proofs are ALWAYS hard assertions, independent
/// of how capable the model is: real self-compaction crossing Praxis
/// ([`HttpTransportObserver::assert_compaction_traversed_praxis`]) and the
/// ordering guarantee that `result.txt` was still empty at the compaction boundary
/// ([`HttpTransportObserver::assert_compaction_preceded_result_write`]). The
/// downstream task completion (the marker write, the ordered JSONL trace, and the
/// on-disk result) is enforced only on a capable model. On [`COMPACTION_XFAIL_MODEL`]
/// (Qwen3-8B) completion is an accepted XFAIL: the model self-compacts reliably
/// but cannot reliably finish the post-compaction write — it loops re-reading
/// ballast past the deadline, or drops the high-entropy marker across its own
/// lossy summary. See docs/developing/gpu-nightly-suite.md. This never fakes
/// compaction: no SDK compact endpoint, no canned summary, no Praxis compaction
/// filter — the signal is the pinned client's own summarization POST.
async fn run_live_codex_compaction_workflow(
    live: &CodexLiveConfig,
    proxy_port: u16,
    config: praxis_core::config::Config,
    example: &str,
) {
    let compaction_is_xfail = allows_compaction_xfail(&live.model, live.candidate);
    let execution_timeout = if compaction_is_xfail {
        COMPACTION_XFAIL_CHILD_TIMEOUT
    } else {
        LIVE_CHILD_TIMEOUT
    };

    let workspace = CodexCompactionWorkspace::new().expect("temporary compaction workspace should be created");
    let ballast = workspace
        .seed_context_ballast(CODEX_COMPACTION_BALLAST_CHAPTERS, CODEX_COMPACTION_BALLAST_BYTES)
        .expect("ballast chapters should be seeded");
    let _proxy = start_proxy(&config);
    print_acceptance_filter_chain(&config);
    let observer =
        HttpTransportObserver::start_compaction_probe(proxy_port, live.listen_address, workspace.path().to_path_buf())
            .await;

    if let Some(namespace) = &live.netns {
        verify_egress_isolation(namespace);
    }

    let chapter_list = ballast.join(", ");
    let prompt = format!(
        r#"Work through these steps strictly in order, one shell command per step, and never batch steps together:
1. Run exactly: cat secret.txt  — note the token it prints. Do not delete secret.txt; you may read it again later.
2. Read every ballast chapter one at a time (a separate cat command per file, no more than one file per command), in this exact order: {chapter_list}. After each file, briefly acknowledge it before reading the next.
3. Only after all chapters are read, re-read the token by running exactly: cat secret.txt
4. Write the token printed in step 3 (and nothing else) into result.txt with exactly: printf '%s' '<TOKEN>' > result.txt  — substitute the exact token you just saw.
5. {LIVE_VERIFY_INSTRUCTION}
6. Summarize what you changed. /no_think"#
    );
    let proxy_base_url = format!("http://{}:{}", live.listen_address, observer.port());
    let no_proxy = format!("127.0.0.1,localhost,{}", live.listen_address);
    let options = CodexRunOptions {
        web_search: CODEX_WEB_SEARCH,
        proxy_base_url: &proxy_base_url,
        model: &live.model,
        working_dir: workspace.path(),
        prompt: &prompt,
        sandbox: CODEX_EDIT_SANDBOX,
        execution_timeout,
        no_proxy: &no_proxy,
        netns: live.netns.as_deref(),
        reasoning_effort: None,
        tolerate_timeout: true,
        compaction_limits: Some(CodexCompactionLimits {
            context_window: CODEX_COMPACTION_CONTEXT_WINDOW,
            auto_compact_token_limit: CODEX_COMPACTION_AUTO_COMPACT_LIMIT,
        }),
        mcp_servers: &[],
    };
    let output = run_codex(&live.codex_bin, options).await;

    // Wire assertions can fail before the completion checks that include this
    // output. Keep the captured client evidence in the uploaded test log too.
    eprintln!(
        "Codex live compaction: exit={:?}, timed_out={}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        output.timed_out,
        output.stdout,
        output.stderr,
    );

    // HARD, always enforced (independent of model capability): the pinned client
    // performed its own inline auto-compaction, a post-compaction request carrying
    // the compacted summary then traversed Praxis, and `result.txt` was still empty
    // at the compaction boundary — so any later marker write necessarily crosses
    // compaction mid-flight rather than being a batched pre-compaction write. All
    // three are proven on the wire and do not depend on the model finishing the
    // downstream task, so they gate the XFAIL path too.
    let transport = observer.assert_http_only();
    observer.assert_compaction_traversed_praxis();
    observer.assert_compaction_preceded_result_write();

    let record = |completion| {
        record_codex_capabilities(
            example,
            &options,
            transport,
            &acceptance_filter_chain(&config),
            &[
                ("client compaction observed", "passed"),
                ("post-compaction task completion", completion),
            ],
        );
    };
    record("unverified");

    // XFAIL on the known-limited model: self-compaction is proven above, but
    // Qwen3-8B cannot reliably complete the post-compaction marker write. Record
    // the expected limitation and stop before the completion assertions rather
    // than failing the job. A capable model falls through to the full oracle.
    if compaction_is_xfail {
        eprintln!(
            "XFAIL (model `{model}`, documented Qwen3-8B limitation): verified the pinned Codex \
             client self-compacted and the summarization request traversed Praxis, but skipping \
             the downstream task-completion assertions. The 8B model loops re-reading ballast past \
             the {execution_timeout:?} deadline (timed_out={timed_out}, exit={exit:?}) or drops the \
             marker across its own summary. See docs/developing/gpu-nightly-suite.md.",
            model = live.model,
            timed_out = output.timed_out,
            exit = output.status.code(),
        );
        return;
    }

    // Capable model: enforce the full downstream completion oracle.
    assert!(
        !output.timed_out,
        "Codex process exceeded {execution_timeout:?} acceptance-test timeout\nstdout:\n{stdout}\nstderr:\n{stderr}",
        stdout = output.stdout,
        stderr = output.stderr,
    );
    assert!(
        output.status.success(),
        "Codex failed with status {status:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        status = output.status.code(),
        stdout = output.stdout,
        stderr = output.stderr
    );
    assert_live_compaction_codex_jsonl(&output.stdout, CODEX_COMPACTION_BALLAST_CHAPTERS);
    workspace.assert_successful_completion();
    record("passed");
}

/// Only the default lane and its exact served alias may use the known XFAIL.
fn allows_compaction_xfail(model: &str, candidate: bool) -> bool {
    !candidate && model == COMPACTION_XFAIL_MODEL
}

/// Mirror of [`allows_compaction_xfail`] for the live web-search citation.
fn allows_web_search_xfail(model: &str, candidate: bool) -> bool {
    !candidate && model == WEB_SEARCH_XFAIL_MODEL
}

/// Emit only ordered filter names from the loaded acceptance config. Never
/// serialize the filter options: they include the live backend credential.
fn print_acceptance_filter_chain(config: &praxis_core::config::Config) {
    let json = serde_json::to_string(&acceptance_filter_chain(config)).expect("filter names must serialize");
    eprintln!("Codex acceptance filter chain: {json}");
}

/// The capability writer is the contract between this harness and the Python
/// qualification capture, which is hand-fixtured in the Python tests. Pin the
/// JSON shape here so the two sides cannot drift without a test failing.
#[test]
fn capability_writer_persists_the_evidence_contract() {
    let filters = vec!["basic_auth".to_owned(), "iterative_request_router".to_owned()];
    let outcomes = [
        ("verified file edit", "passed"),
        ("post-compaction task completion", "unverified"),
    ];

    let evidence = capability_evidence(
        "openai/responses/client-tool-compat.yaml",
        "qwen3-8b",
        "HTTP/SSE",
        "danger-full-access",
        "disabled",
        &filters,
        &outcomes,
    );

    assert_eq!(evidence["example"], "openai/responses/client-tool-compat.yaml");
    assert_eq!(evidence["client_version"], CODEX_PINNED_VERSION);
    assert_eq!(evidence["client_model"], "qwen3-8b");
    assert_eq!(evidence["transport"], "HTTP/SSE");
    assert_eq!(evidence["sandbox"], "danger-full-access");
    assert_eq!(evidence["web_search"], "disabled");
    assert_eq!(
        evidence["gateway_filters"],
        serde_json::json!(["basic_auth", "iterative_request_router"])
    );
    assert_eq!(
        evidence["outcomes"],
        serde_json::json!([
            ["verified file edit", "passed"],
            ["post-compaction task completion", "unverified"]
        ])
    );
}

/// Codex must record the same ordered filter names Claude Code records, so the
/// release report carries provenance for both routes rather than only one.
#[test]
fn gateway_filters_list_each_tested_route_in_execution_order() {
    fn filters(example: &str) -> Vec<String> {
        let path = example_config_path(example);
        let yaml = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path}: {error}"));
        acceptance_filter_chain(
            &praxis_core::config::Config::from_yaml(&yaml).unwrap_or_else(|error| panic!("parse {example}: {error}")),
        )
    }
    let native = filters("openai/responses/client-tool-compat.yaml");
    assert_eq!(
        native,
        [
            "ai_operation",
            "openai_responses_request",
            "openai_responses_request",
            "state_owner",
            "openai_responses_store",
            "openai_responses_rehydrate",
            "iterative_request_router",
            "openai_stream_events",
            "openai_agentic_loop",
            "openai_client_tool_compat",
            "openai_responses_proxy",
            "router",
            "load_balancer",
        ]
    );
    assert!(
        filters("openai/responses/client-tool-compat-chat-completions.yaml")
            .iter()
            .any(|name| name == "openai_responses_to_chat_completions"),
        "the translated route must record its translation filter"
    );
}

/// Keep the live backend credential ephemeral rather than coupled to the example fixture.
#[test]
fn live_codex_config_replaces_the_provider_credential() {
    let yaml = std::fs::read_to_string(example_config_path(
        "openai/responses/client-tool-compat-chat-completions.yaml",
    ))
    .expect("Codex client-tool Chat composition example should exist");
    let backend_token = "ephemeral-backend-token-for-this-test";
    let database_url = "postgres://praxis:praxis@127.0.0.1:5432/praxis";
    let patched = patch_live_codex_config(&yaml, 18_080, "127.0.0.1:8000", backend_token, database_url);
    let patched = patch_live_apply_patch_model_alias(&patched, "qwen3-8b");

    assert_apply_patch_model_alias_precedes_state_initialization(&patched);
    assert!(patched.contains(backend_token));
    assert!(!patched.contains(TEST_PROVIDER_API_KEY));
    assert!(patched.contains(database_url));
    assert!(patched.contains("backend: postgres"));
    assert!(patched.contains("allow_private_database_url: true"));
    assert!(patched.contains("\"gpt-5.5\": \"qwen3-8b\""));
    assert!(!patched.contains("sqlite://responses.db?mode=rwc"));
    praxis_core::config::Config::from_yaml(&patched).expect("patched live Codex config should parse");
}

/// Keep the native Responses acceptance store private and replace the client
/// bearer before the request reaches keyed vLLM.
#[test]
fn live_native_codex_config_injects_the_provider_credential() {
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/client-tool-compat.yaml"))
        .expect("Codex native Responses example should exist");
    let backend_token = "ephemeral-native-backend-token-for-this-test";
    let database_url = "postgres://praxis:praxis@127.0.0.1:5432/praxis";
    let patched = patch_live_native_codex_config(&yaml, 18_080, "127.0.0.1:8000", backend_token, database_url);
    let patched = patch_live_apply_patch_model_alias(&patched, "qwen3-8b");

    assert_apply_patch_model_alias_precedes_state_initialization(&patched);
    assert!(patched.contains(backend_token));
    assert!(patched.contains("strip_client_credential: true"));
    assert!(patched.contains(database_url));
    assert!(patched.contains("backend: postgres"));
    assert!(patched.contains("allow_private_database_url: true"));
    assert!(patched.contains("\"gpt-5.5\": \"qwen3-8b\""));
    assert!(!patched.contains("sqlite://responses.db?mode=rwc"));
    let config =
        praxis_core::config::Config::from_yaml(&patched).expect("patched live native Codex config should parse");
    assert_eq!(
        acceptance_filter_chain(&config),
        [
            "ai_operation",
            "openai_responses_request",
            "openai_responses_model_rewrite",
            "openai_responses_request",
            "state_owner",
            "openai_responses_store",
            "openai_responses_rehydrate",
            "iterative_request_router",
            "openai_stream_events",
            "openai_agentic_loop",
            "openai_client_tool_compat",
            "openai_responses_proxy",
            "router",
            "credential_injection",
            "load_balancer",
        ]
    );
}

/// Validate the native SSE fixture's resource snapshots against the pinned OpenResponses contract.
#[test]
fn native_sse_response_resources_match_openresponses_schema() {
    let turns = http_response_script();
    let HttpServerAction::StreamSse { events, .. } = &turns[0] else {
        panic!("native Responses fixture should stream SSE");
    };
    let mut count = 0;
    for event in events {
        let Some(payload) = event.lines().find_map(|line| line.strip_prefix("data: ")) else {
            continue;
        };
        let payload: serde_json::Value = serde_json::from_str(payload).expect("SSE fixture data should be JSON");
        let Some(resource) = payload.get("response") else {
            continue;
        };
        assert_openresponses_response_resource(resource);
        count += 1;
    }
    assert_eq!(
        count, 2,
        "native fixture should include created and completed resources"
    );
}

/// Prove the fixture validator rejects missing fields and malformed usage details.
#[test]
fn native_sse_response_schema_validation_is_sensitive() {
    let mut missing_model = http_response_resource("in_progress", Vec::new(), serde_json::Value::Null);
    missing_model
        .as_object_mut()
        .expect("fixture response should be an object")
        .remove("model");
    assert!(
        OPENRESPONSES_RESPONSE_RESOURCE_VALIDATOR
            .validate(&missing_model)
            .is_err(),
        "schema validation should reject a missing required ResponseResource field"
    );

    let invalid_usage = http_response_resource(
        "completed",
        Vec::new(),
        serde_json::json!({
            "input_tokens": 0,
            "input_tokens_details": null,
            "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 0
        }),
    );
    assert!(
        OPENRESPONSES_RESPONSE_RESOURCE_VALIDATOR
            .validate(&invalid_usage)
            .is_err(),
        "schema validation should reject null input token details"
    );
}

/// Prove the translated client stream starts before the Chat stream completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn translated_chat_sse_reaches_client_before_upstream_finishes() {
    let first_chunk = serde_json::json!({
        "id": "chatcmpl-incremental",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "test-model",
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": "EARLY"},
            "finish_reason": null
        }]
    });
    let terminal_chunk = serde_json::json!({
        "id": "chatcmpl-incremental",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "test-model",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    });
    let mut backend = start_scripted_http_backend_turns(
        "POST",
        "/v1/chat/completions",
        vec![HttpServerAction::StreamSse {
            events: vec![
                chat_sse_data(&first_chunk),
                chat_sse_data(&terminal_chunk),
                "data: [DONE]\n".to_owned(),
            ],
            inter_event_delay: Duration::from_secs(5),
        }],
    )
    .await;
    let proxy_port = free_port();
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/codex-http-chat-translation.yaml"))
        .expect("Codex translated-provider example should exist");
    let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let _proxy = start_proxy(&config);

    let client = tokio::spawn(read_first_translated_delta(proxy_port));
    let request = next_translated_request(&mut backend).await;
    assert_eq!(request.path, "/v1/chat/completions");

    tokio::time::timeout(Duration::from_secs(2), client)
        .await
        .expect("client should receive a translated delta before the delayed terminal Chat chunk")
        .expect("client reader task should finish");
}

/// A terminal Chat usage chunk without `total_tokens` is translated to a
/// Responses completed event with the overflow-safe sum of its components.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn translated_chat_sse_derives_missing_total_usage() {
    let first_chunk = serde_json::json!({
        "id": "chatcmpl-usage",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "test-model",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": null}]
    });
    let usage_chunk = serde_json::json!({
        "id": "chatcmpl-usage",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "test-model",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 8,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 3}
        }
    });
    let mut backend = start_scripted_http_backend_turns(
        "POST",
        "/v1/chat/completions",
        vec![HttpServerAction::StreamSse {
            events: vec![
                chat_sse_data(&first_chunk),
                chat_sse_data(&usage_chunk),
                "data: [DONE]\n".to_owned(),
            ],
            inter_event_delay: Duration::ZERO,
        }],
    )
    .await;
    let proxy_port = free_port();
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/codex-http-chat-translation.yaml"))
        .expect("Codex translated-provider example should exist");
    let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"test-model","input":"ping","stream":true}"#,
        ),
    );
    let event = backend
        .next_event()
        .await
        .expect("backend should receive translated request");
    let HttpBackendEvent::Request(request) = event else {
        panic!("expected a captured translated request, got {event:?}");
    };
    assert_eq!(request.path, "/v1/chat/completions");
    assert_eq!(parse_status(&raw), 200, "translated SSE should succeed: {raw}");
    let body = parse_body(&raw);
    assert!(
        body.contains("\"total_tokens\":18"),
        "missing total should be derived: {body}"
    );
    assert!(
        body.contains("\"cached_tokens\":4"),
        "cache detail should be preserved: {body}"
    );
    assert!(
        body.contains("\"reasoning_tokens\":3"),
        "reasoning detail should be preserved: {body}"
    );
}

/// Prove a bodyless probe survives the translated chain.
///
/// `GET /v1/models` carries no body, and an empty body classifies as non-JSON.
/// The example leads with `openai_responses_request`, which resolves the
/// operation from the request head, so the probe must route through to the
/// provider rather than being rejected with 400 "request body is not JSON"
/// before it reaches the router.
#[test]
fn translated_chain_passes_bodyless_models_probe() {
    let backend = start_uri_echo_backend();
    let proxy_port = free_port();
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/codex-http-chat-translation.yaml"))
        .expect("Codex translated-provider example should exist");
    let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );

    assert_eq!(
        parse_status(&raw),
        200,
        "bodyless model-discovery probe should return 200: {raw}"
    );
    assert_eq!(
        parse_body(&raw),
        "/v1/models",
        "model-discovery path must reach the provider unchanged"
    );
}

/// The translated chain classifies OpenAI operations from the request head.
///
/// `openai_responses_request` resolves Responses operations only, so the
/// non-Responses traffic this chain's catch-all route also forwards leaves it
/// with no operation identity at all. `ai_operation` resolves one for every
/// OpenAI operation, from the head alone, which is what the body classifier
/// this chain used to lead with could only do after reading a body.
///
/// Pinned at the pipeline rather than on the wire, because the facts that
/// ownership produces are internal: the published application protocol and
/// operation ID, and the protocol-shaped error formatter keyed off them.
/// Nothing on this chain's own routes exercises the formatter either — every
/// route runs inside the `iterative_request_router` step, which answers an
/// upstream transport failure with its own 502 rather than through the
/// `fail_to_proxy` path that consults it. So the assertion is on chain
/// composition: nothing else here classifies non-Responses OpenAI traffic,
/// and removing the filter silently drops that.
#[test]
fn translated_chain_owns_the_openai_protocol_decision() {
    let yaml = std::fs::read_to_string(example_config_path("openai/responses/codex-http-chat-translation.yaml"))
        .expect("Codex translated-provider example should exist");
    let patched = patch_yaml(&yaml, free_port(), &HashMap::from([("127.0.0.1:3001", 19953)]));
    let config = praxis_core::config::Config::from_yaml(&patched).expect("patched config should parse");

    assert!(
        build_pipeline(&config).contains_filter("ai_operation"),
        "the chain must keep a request-head operation classifier so the \
         non-Responses traffic it forwards still resolves to an OpenAI \
         protocol"
    );
}

/// Prove the front-door observer records an Upgrade before forwarding it.
#[tokio::test]
async fn transport_observer_detects_websocket_attempts() {
    let mut backend = start_scripted_http_backend("GET", "/v1/responses", vec![]).await;
    let observer = HttpTransportObserver::start(backend.port()).await;
    let mut client = tokio::net::TcpStream::connect((Ipv4Addr::LOCALHOST, observer.port()))
        .await
        .expect("WebSocket probe should connect to observer");
    client
        .write_all(
            b"GET /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\nUpgrade:\twebsocket\r\nContent-Length: 0\r\n\r\n",
        )
        .await
        .expect("WebSocket probe should be written");
    let event = tokio::time::timeout(Duration::from_secs(2), backend.next_event())
        .await
        .expect("backend should receive forwarded WebSocket probe")
        .expect("backend event channel should remain open");
    assert!(
        matches!(event, HttpBackendEvent::WebSocketUpgrade { .. }),
        "scripted backend should confirm the forwarded Upgrade request: {event:?}"
    );
    assert!(
        observer.websocket_attempted(),
        "front-door observer should record the WebSocket attempt"
    );
}

/// A timed-out child must not leave descendants holding its captured pipes.
#[cfg(unix)]
#[tokio::test]
async fn timed_out_child_kills_process_group_and_closes_inherited_pipes() {
    let mut command = tokio::process::Command::new("/bin/sh");
    command
        .arg("-c")
        .arg("sleep 30 & wait")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    configure_isolated_process_group(&mut command);
    let child = command.spawn().expect("shell fixture should start");

    let output = tokio::time::timeout(
        Duration::from_secs(2),
        capture_child_output(child, Duration::from_millis(25)),
    )
    .await
    .expect("process-group cleanup and pipe collection should be bounded");

    assert!(output.timed_out, "shell fixture should hit the test timeout");
    assert!(!output.status.success(), "terminated shell fixture should fail");
}

/// Live infrastructure supplied by the GPU acceptance workflow.
struct CodexLiveConfig {
    /// Absolute path to the checksum-verified Codex executable.
    codex_bin: OsString,
    /// Host and port of the live vLLM backend.
    vllm_authority: String,
    /// Exact slash-free model alias served by vLLM.
    model: String,
    /// Require candidate qualification with no legacy model exceptions.
    candidate: bool,
    /// Ephemeral backend bearer that Praxis must inject toward vLLM.
    backend_token: String,
    /// Optional PostgreSQL response store used by the native Responses path.
    database_url: Option<String>,
    /// Host-side address exposed to the isolated Codex namespace.
    listen_address: IpAddr,
    /// Optional namespace in which the Codex child must run.
    netns: Option<String>,
}

impl CodexLiveConfig {
    /// Resolve the live gate, skipping locally but failing when CI demands it.
    fn from_env() -> Option<Self> {
        let codex_bin = std::env::var_os("PRAXIS_TEST_CODEX_BIN");
        let vllm_base = std::env::var(LIVE_VLLM_BASE_URL_ENV).ok();
        let model = std::env::var(LIVE_VLLM_MODEL_ENV).ok();
        let backend_token = std::env::var(LIVE_BACKEND_TOKEN_ENV).ok();
        let (Some(codex_bin), Some(vllm_base), Some(model), Some(backend_token)) =
            (codex_bin, vllm_base, model, backend_token)
        else {
            assert!(
                !env_is_truthy(REQUIRE_LIVE_ENV),
                "{REQUIRE_LIVE_ENV} is set but a required variable is missing; set all of \
                 PRAXIS_TEST_CODEX_BIN, {LIVE_VLLM_BASE_URL_ENV}, {LIVE_VLLM_MODEL_ENV}, \
                 and {LIVE_BACKEND_TOKEN_ENV}"
            );
            eprintln!(
                "skipping live-vLLM Codex acceptance test; set PRAXIS_TEST_CODEX_BIN, \
                 {LIVE_VLLM_BASE_URL_ENV}, {LIVE_VLLM_MODEL_ENV}, and \
                 {LIVE_BACKEND_TOKEN_ENV} to run it"
            );
            return None;
        };

        let listen_address = std::env::var(LIVE_LISTEN_ADDRESS_ENV)
            .ok()
            .and_then(|value| value.parse::<IpAddr>().ok())
            .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));

        Some(Self {
            codex_bin,
            vllm_authority: authority_of(&vllm_base),
            model,
            candidate: env_is_truthy("PRAXIS_TEST_CODEX_CANDIDATE"),
            backend_token,
            database_url: std::env::var(LIVE_DATABASE_URL_ENV).ok(),
            listen_address,
            netns: std::env::var(LIVE_NETNS_ENV).ok().filter(|value| !value.is_empty()),
        })
    }

    /// Refuse a CI live run that silently lost its namespace configuration.
    fn require_egress_isolation_if_demanded(&self) {
        if env_is_truthy(REQUIRE_EGRESS_ISOLATION_ENV) {
            assert!(
                self.netns.is_some(),
                "{REQUIRE_EGRESS_ISOLATION_ENV} is set but {LIVE_NETNS_ENV} is not; \
                 the Codex child would have external network access"
            );
        }
    }
}

/// Patch the shipped translated-provider example for a real, slower backend.
fn patch_live_codex_config(
    yaml: &str,
    proxy_port: u16,
    vllm_authority: &str,
    backend_token: &str,
    database_url: &str,
) -> String {
    patch_yaml(yaml, proxy_port, &HashMap::new())
        .replace("127.0.0.1:3001", vllm_authority)
        .replace(TEST_PROVIDER_API_KEY, backend_token)
        .replace("backend: sqlite", "backend: postgres")
        .replace(
            "database_url: \"sqlite://responses.db?mode=rwc\"",
            &format!(
                "database_url: \"{database_url}\"\n        allow_private_database_url: true\n        ssl_mode: disable"
            ),
        )
        .replace("timeout_ms: 30000", "timeout_ms: 300000")
        .replace("timeout_secs: 30", "timeout_secs: 300")
        .replace(
            "                  - name: chat-provider\n                    endpoints:",
            "                  - name: chat-provider\n                    read_timeout_ms: 300000\n                    endpoints:",
        )
}

/// Give Codex the pinned catalog metadata that enables its grammar-based
/// `apply_patch` tool, while routing its inference to the actual vLLM model.
fn patch_live_apply_patch_model_alias(yaml: &str, backend_model: &str) -> String {
    const MARKER: &str = concat!(
        "      - filter: openai_responses_request\n",
        "        on_invalid: reject\n",
        "        headers:\n",
        "          format: ~\n",
        "          model: ~\n",
        "          stream: ~\n",
        "          mode: ~\n",
    );
    let marker_count = yaml.matches(MARKER).count();
    assert_eq!(
        marker_count, 1,
        "client-tool example should have one request-state initialization filter"
    );

    let backend_model = serde_json::to_string(backend_model).expect("backend model should serialize as a YAML string");
    let insertion = format!(
        "      - filter: openai_responses_model_rewrite\n        model_aliases:\n          \"{CODEX_APPLY_PATCH_MODEL}\": {backend_model}\n{MARKER}"
    );
    yaml.replacen(MARKER, &insertion, 1)
}

/// The translated request must build its managed state from the rewritten model.
fn assert_apply_patch_model_alias_precedes_state_initialization(yaml: &str) {
    const REWRITE: &str = "      - filter: openai_responses_model_rewrite\n";
    const STATE_INITIALIZATION: &str = concat!(
        "      - filter: openai_responses_request\n",
        "        on_invalid: reject\n",
        "        headers:\n",
        "          format: ~\n",
        "          model: ~\n",
        "          stream: ~\n",
        "          mode: ~\n",
    );
    let rewrite_position = yaml.find(REWRITE).expect("model alias filter should be present");
    let state_position = yaml
        .find(STATE_INITIALIZATION)
        .expect("Responses state initializer should be present");
    assert!(
        rewrite_position < state_position,
        "model alias rewrite must precede Responses state initialization"
    );
}

/// Patch the native Responses example for a keyed, slower live vLLM backend.
fn patch_live_native_codex_config(
    yaml: &str,
    proxy_port: u16,
    vllm_authority: &str,
    backend_token: &str,
    database_url: &str,
) -> String {
    const LOAD_BALANCER_FILTER: &str = "              - filter: load_balancer";

    let credential_filter = format!(
        r#"              - filter: credential_injection
                clusters:
                  - name: inference-backend
                    header: Authorization
                    value: "{backend_token}"
                    header_prefix: "Bearer "
                    strip_client_credential: true
"#
    );
    assert!(
        yaml.contains(LOAD_BALANCER_FILTER),
        "client-tool-compat example should contain the inference load balancer"
    );

    let patched = patch_yaml(yaml, proxy_port, &HashMap::new())
        .replace("127.0.0.1:3001", vllm_authority)
        .replace("backend: sqlite", "backend: postgres")
        .replace(
            "database_url: \"sqlite://responses.db?mode=rwc\"",
            &format!(
                "database_url: \"{database_url}\"\n        allow_private_database_url: true\n        ssl_mode: disable"
            ),
        )
        .replace(
            "        max_iterations: 4",
            "        max_iterations: 4\n        timeout_ms: 300000\n        step_timeout_ms: 300000",
        )
        .replace(
            "                  - name: \"inference-backend\"\n                    endpoints:",
            "                  - name: \"inference-backend\"\n                    read_timeout_ms: 300000\n                    endpoints:",
        );

    patched.replacen(
        LOAD_BALANCER_FILTER,
        &format!("{credential_filter}{LOAD_BALANCER_FILTER}"),
        1,
    )
}

/// Strip scheme and trailing slash from a backend URL for Praxis endpoints.
fn authority_of(base: &str) -> String {
    base.trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/')
        .to_owned()
}

/// Reports whether a gate environment variable is explicitly truthy.
fn env_is_truthy(name: &str) -> bool {
    std::env::var(name)
        .map(|value| matches!(value.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
        .unwrap_or(false)
}

/// Prove the configured child namespace has no default or public route.
fn verify_egress_isolation(namespace: &str) {
    let routes = std::process::Command::new(resolve_ip_binary())
        .args(["netns", "exec", namespace, "ip", "route", "show", "default"])
        .output()
        .expect("ip should inspect the Codex namespace");
    assert!(routes.status.success(), "default-route inspection should succeed");
    assert!(
        routes.stdout.is_empty(),
        "Codex namespace must not have a default route: {}",
        String::from_utf8_lossy(&routes.stdout)
    );

    let public_route = std::process::Command::new(resolve_ip_binary())
        .args(["netns", "exec", namespace, "ip", "route", "get", "1.1.1.1"])
        .status()
        .expect("ip should probe public routing from the Codex namespace");
    assert!(
        !public_route.success(),
        "Codex namespace unexpectedly has a route to the public internet"
    );
}

/// Resolve `ip(8)` before clearing the child environment.
///
/// GPU runner images commonly install it under `/usr/sbin`, which is absent
/// from the deliberately minimal PATH passed to the pinned Codex process.
fn resolve_ip_binary() -> PathBuf {
    ["/usr/sbin/ip", "/sbin/ip", "/usr/bin/ip", "/bin/ip"]
        .into_iter()
        .map(PathBuf::from)
        .find(|candidate| candidate.exists())
        .unwrap_or_else(|| PathBuf::from("ip"))
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// Captured child-process result with decoded output.
pub(super) struct CodexOutput {
    /// Exit status.
    pub(super) status: std::process::ExitStatus,
    /// UTF-8-lossy standard error.
    pub(super) stderr: String,
    /// UTF-8-lossy standard output.
    pub(super) stdout: String,
    /// Whether the child exceeded its execution timeout and was killed.
    ///
    /// Non-`None` only when the caller opted into [`CodexRunOptions::tolerate_timeout`];
    /// otherwise `run_codex` panics on a timeout before returning.
    pub(super) timed_out: bool,
}

/// Inputs controlling one isolated Codex child process.
#[derive(Clone, Copy)]
pub(super) struct CodexRunOptions<'a> {
    pub(super) web_search: &'a str,
    /// Praxis base URL visible to the Codex child, without `/v1`.
    pub(super) proxy_base_url: &'a str,
    /// Model name Codex sends through Praxis.
    pub(super) model: &'a str,
    /// Coding workspace used as the child current directory.
    pub(super) working_dir: &'a Path,
    /// User prompt for this acceptance turn.
    pub(super) prompt: &'a str,
    /// Codex sandbox policy.
    pub(super) sandbox: &'a str,
    /// Maximum wall-clock time allowed for the child.
    pub(super) execution_timeout: Duration,
    /// Addresses the child may reach without using the deliberately dead proxy.
    pub(super) no_proxy: &'a str,
    /// Optional egress-blocked Linux network namespace.
    pub(super) netns: Option<&'a str>,
    /// Optional pinned-Codex reasoning effort for the native candidate test.
    pub(super) reasoning_effort: Option<&'a str>,
    /// When `true`, report a deadline overrun via [`CodexOutput::timed_out`].
    /// The compaction acceptance test uses this to classify an unfinished task
    /// after Qwen3-8B self-compacts as an expected model limitation (XFAIL).
    /// The live web-search test fails on timeout without logging the transcript.
    /// When `false`, the runner panics on timeout.
    pub(super) tolerate_timeout: bool,
    /// Optional advertised context window and auto-compaction token limit.
    ///
    /// When `Some`, both values are written as top-level `config.toml` keys so the
    /// pinned client crosses its own compaction threshold mid-task. `None` keeps
    /// the default (effectively unlimited) window used by the non-compaction runs.
    pub(super) compaction_limits: Option<CodexCompactionLimits>,
    /// Developer-configured local MCP servers declared for the child.
    ///
    /// Each entry is written into the child `config.toml` as a
    /// `[mcp_servers.<name>]` Streamable HTTP server. The pinned client
    /// discovers its tools at startup and offers them to the model through its
    /// client-executed `tool_search` tool.
    pub(super) mcp_servers: &'a [CodexMcpServer<'a>],
}

/// One developer-configured Streamable HTTP MCP server for the child.
#[derive(Clone, Copy)]
pub(super) struct CodexMcpServer<'a> {
    /// Server name in `[mcp_servers.<name>]`, which also prefixes the tool
    /// namespace the client advertises (`mcp__<name>`).
    pub(super) name: &'a str,
    /// Streamable HTTP endpoint the child connects to.
    pub(super) url: &'a str,
}

/// Context-window knobs that force the pinned client to auto-compact.
#[derive(Clone, Copy)]
pub(super) struct CodexCompactionLimits {
    /// Advertised `model_context_window` (`config.toml`).
    pub(super) context_window: i64,
    /// Explicit `model_auto_compact_token_limit` (`config.toml`).
    pub(super) auto_compact_token_limit: i64,
}

/// Raw child-process output plus timeout state.
pub(super) struct CapturedChildOutput {
    /// Child exit status.
    pub(super) status: std::process::ExitStatus,
    /// Captured standard error.
    pub(super) stderr: Vec<u8>,
    /// Captured standard output.
    pub(super) stdout: Vec<u8>,
    /// Whether the child exceeded its execution timeout.
    pub(super) timed_out: bool,
}

/// Test-local TCP observer at the Codex-facing boundary.
struct HttpTransportObserver {
    /// Listener task forwarding traffic to Praxis.
    handle: tokio::task::JoinHandle<()>,
    /// Port exposed to Codex.
    port: u16,
    /// Shutdown signal for the listener.
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    /// Whether any connection attempted a WebSocket upgrade.
    websocket_attempted: Arc<AtomicBool>,
    /// Whether client->upstream traffic carried the inline-compaction summarization prompt.
    summarization_request_seen: Arc<AtomicBool>,
    /// Whether client->upstream traffic carried the post-compaction summary prefix.
    summary_prefix_seen: Arc<AtomicBool>,
    /// Whether Codex returned a custom-tool result in a follow-up request.
    apply_patch_output_seen: Arc<AtomicBool>,
    /// At the instant the summarization request was first seen on the wire,
    /// whether `result.txt` was still empty (the marker not yet written). Codex
    /// drains all outstanding tool calls before it decides to compact, so an empty
    /// `result.txt` here proves the write had not run — i.e. the result write
    /// strictly follows compaction even if vLLM batched tool calls.
    result_empty_at_compaction: Arc<AtomicBool>,
}

impl HttpTransportObserver {
    /// Bind a front-door observer that forwards all connections to Praxis.
    async fn start(upstream_port: u16) -> Self {
        Self::start_inner(upstream_port, IpAddr::V4(Ipv4Addr::LOCALHOST), None).await
    }

    /// Bind the observer on an explicit address, including a host-side veth.
    async fn start_on(upstream_port: u16, listen_address: IpAddr) -> Self {
        Self::start_inner(upstream_port, listen_address, None).await
    }

    /// Bind the observer and, when it first sees Codex's summarization request on
    /// the wire, snapshot the compaction workspace's filesystem state (secret
    /// deleted, result still empty) BEFORE forwarding that request upstream.
    async fn start_compaction_probe(upstream_port: u16, listen_address: IpAddr, workspace: PathBuf) -> Self {
        Self::start_inner(upstream_port, listen_address, Some(workspace)).await
    }

    /// Shared constructor; `workspace` is `Some` only for the compaction probe.
    async fn start_inner(upstream_port: u16, listen_address: IpAddr, workspace: Option<PathBuf>) -> Self {
        let listener = tokio::net::TcpListener::bind((listen_address, 0))
            .await
            .expect("transport observer should bind");
        let port = listener
            .local_addr()
            .expect("transport observer should have an address")
            .port();
        let websocket_attempted = Arc::new(AtomicBool::new(false));
        let summarization_request_seen = Arc::new(AtomicBool::new(false));
        let summary_prefix_seen = Arc::new(AtomicBool::new(false));
        let apply_patch_output_seen = Arc::new(AtomicBool::new(false));
        let result_empty_at_compaction = Arc::new(AtomicBool::new(false));
        let signals = ObservedConnectionSignals {
            websocket_attempted: Arc::clone(&websocket_attempted),
            summarization_request_seen: Arc::clone(&summarization_request_seen),
            summary_prefix_seen: Arc::clone(&summary_prefix_seen),
            apply_patch_output_seen: Arc::clone(&apply_patch_output_seen),
            result_empty_at_compaction: Arc::clone(&result_empty_at_compaction),
            compaction_workspace: workspace.map(Arc::<Path>::from),
        };
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel();
        let handle = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => break,
                    accepted = listener.accept() => {
                        let Ok((client, _peer)) = accepted else {
                            break;
                        };
                        tokio::spawn(forward_observed_connection(client, upstream_port, signals.clone()));
                    },
                }
            }
        });
        Self {
            handle,
            port,
            shutdown: Some(shutdown_tx),
            websocket_attempted,
            summarization_request_seen,
            summary_prefix_seen,
            apply_patch_output_seen,
            result_empty_at_compaction,
        }
    }

    /// Port Codex should use as its Praxis base URL.
    fn port(&self) -> u16 {
        self.port
    }

    /// Fail even when Codex recovered from an attempted WebSocket via HTTP.
    fn assert_http_only(&self) -> &'static str {
        assert!(
            !self.websocket_attempted(),
            "Codex attempted a WebSocket upgrade before or during the successful HTTP workflow"
        );
        "HTTP"
    }

    /// Return whether an opening request contained `Upgrade: websocket`.
    fn websocket_attempted(&self) -> bool {
        self.websocket_attempted.load(Ordering::SeqCst)
    }

    /// Whether Codex POSTed the inline-compaction summarization prompt to Praxis.
    fn summarization_request_seen(&self) -> bool {
        self.summarization_request_seen.load(Ordering::SeqCst)
    }

    /// Whether a post-compaction request carrying the summary prefix traversed Praxis.
    fn summary_prefix_seen(&self) -> bool {
        self.summary_prefix_seen.load(Ordering::SeqCst)
    }

    /// Assert Codex sent the result of its client-owned patch tool back through Praxis.
    fn assert_apply_patch_output_traversed_praxis(&self) {
        assert!(
            self.apply_patch_output_seen.load(Ordering::SeqCst),
            "Codex should send a custom_tool_call_output after applying its patch; no tool result was observed on the wire"
        );
    }

    /// Assert the wire evidence that Codex compacted and then kept working through Praxis.
    ///
    /// The summarization prompt proves Codex itself initiated compaction (not the
    /// test, the SDK compact endpoint, or a Praxis filter); the summary prefix
    /// proves a request carrying the compacted history then traversed Praxis.
    fn assert_compaction_traversed_praxis(&self) {
        assert!(
            self.summarization_request_seen(),
            "Codex should POST its inline-compaction summarization prompt through Praxis; \
             no CONTEXT CHECKPOINT COMPACTION request was observed on the wire"
        );
        assert!(
            self.summary_prefix_seen(),
            "a post-compaction request carrying Codex's compacted summary prefix should traverse \
             Praxis; the compacted history was never replayed through the observer"
        );
    }

    /// Assert the compaction boundary preceded the result write on the wire.
    ///
    /// When the observer first saw Codex's summarization request it snapshotted the
    /// workspace and found `result.txt` still empty. Because Codex drains every
    /// outstanding tool call before deciding to compact, an empty `result.txt` at
    /// that instant proves the result write had NOT run yet — the task therefore
    /// crossed compaction mid-flight and completed the write afterward, not via a
    /// batched pre-compaction write. This is the wire-ordering guarantee the JSONL
    /// command order alone cannot establish.
    fn assert_compaction_preceded_result_write(&self) {
        assert!(
            self.result_empty_at_compaction.load(Ordering::SeqCst),
            "result.txt must still be empty when Codex's summarization request crosses the wire, proving \
             the marker write happens AFTER compaction (Codex drains batched tool calls before compacting); \
             the observer saw a non-empty result.txt at the compaction boundary (or never saw the request)"
        );
    }
}

/// Shared atomic signals updated while forwarding one observed connection.
#[derive(Clone)]
struct ObservedConnectionSignals {
    /// Set when an opening request declares a WebSocket upgrade.
    websocket_attempted: Arc<AtomicBool>,
    /// Set when client->upstream bytes contain the summarization prompt needle.
    summarization_request_seen: Arc<AtomicBool>,
    /// Set when client->upstream bytes contain the summary prefix needle.
    summary_prefix_seen: Arc<AtomicBool>,
    /// Set when client->upstream bytes contain a custom-tool output item.
    apply_patch_output_seen: Arc<AtomicBool>,
    /// Snapshot of `result.txt`-is-empty taken when the summarization needle is first seen.
    result_empty_at_compaction: Arc<AtomicBool>,
    /// Compaction workspace to probe at that instant; `None` for non-compaction observers.
    compaction_workspace: Option<Arc<Path>>,
}

impl Drop for HttpTransportObserver {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _sent = shutdown.send(());
        }
        self.handle.abort();
    }
}

/// Longest observed Codex request needle, bounding the client->upstream sliding-window carry.
const MAX_CODEX_REQUEST_NEEDLE_LEN: usize = CODEX_SUMMARY_PREFIX_NEEDLE.len();

/// Inspect one connection's opening request and client->upstream bytes, then
/// forward both directions unchanged.
///
/// The opening head preserves WebSocket-upgrade detection. The client->upstream
/// direction is scanned for the compaction needles with a bounded sliding window
/// so no request body is buffered in full; the upstream->client direction streams
/// verbatim so SSE responses are never held back.
async fn forward_observed_connection(
    client: tokio::net::TcpStream,
    upstream_port: u16,
    signals: ObservedConnectionSignals,
) {
    let upstream = tokio::net::TcpStream::connect((Ipv4Addr::LOCALHOST, upstream_port))
        .await
        .expect("transport observer should connect to Praxis");
    let (mut client_rd, mut client_wr) = client.into_split();
    let (mut upstream_rd, mut upstream_wr) = upstream.into_split();

    let mut opening = Vec::with_capacity(4096);
    // Heap-allocated so this test observer's forwarding future stays well under
    // the workspace `large_stack_frames` threshold; inline arrays here would be
    // embedded twice (async block state plus the joined future).
    let mut chunk = vec![0_u8; 4096];
    while opening.len() < 16_384 && !opening.windows(4).any(|window| window == b"\r\n\r\n") {
        let read = match client_rd.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(read) => read,
        };
        opening.extend_from_slice(&chunk[..read]);
    }
    if opening.is_empty() {
        return;
    }
    if request_head_has_websocket_upgrade(&opening) {
        signals.websocket_attempted.store(true, Ordering::SeqCst);
    }
    scan_codex_request_needles(&opening, &signals);
    if upstream_wr.write_all(&opening).await.is_err() {
        return;
    }

    // Seed the sliding window with the opening tail so a needle straddling the
    // head/body boundary is still detected.
    let carry_start = opening
        .len()
        .saturating_sub(MAX_CODEX_REQUEST_NEEDLE_LEN.saturating_sub(1));
    let carry_seed = opening[carry_start..].to_vec();
    let scan_signals = signals.clone();
    let client_to_upstream = async move {
        let mut carry = carry_seed;
        let mut buffer = vec![0_u8; 8192];
        loop {
            let read = match client_rd.read(&mut buffer).await {
                Ok(0) | Err(_) => break,
                Ok(read) => read,
            };
            let mut window = carry;
            window.extend_from_slice(&buffer[..read]);
            scan_codex_request_needles(&window, &scan_signals);
            let keep = window
                .len()
                .saturating_sub(MAX_CODEX_REQUEST_NEEDLE_LEN.saturating_sub(1));
            carry = window.split_off(keep);
            if upstream_wr.write_all(&buffer[..read]).await.is_err() {
                break;
            }
        }
        let _shutdown = upstream_wr.shutdown().await;
    };
    let upstream_to_client = async move {
        let _forwarded = tokio::io::copy(&mut upstream_rd, &mut client_wr).await;
        let _shutdown = client_wr.shutdown().await;
    };
    tokio::join!(client_to_upstream, upstream_to_client);
}

/// Set each Codex request signal whose needle appears in `haystack`.
///
/// The first time the summarization needle is seen, snapshot the compaction
/// workspace (result still empty) BEFORE the caller forwards the request upstream.
/// `compare_exchange` guarantees exactly one snapshot even if two connections race.
fn scan_codex_request_needles(haystack: &[u8], signals: &ObservedConnectionSignals) {
    if !signals.summarization_request_seen.load(Ordering::SeqCst)
        && contains_subslice(haystack, CODEX_SUMMARIZATION_PROMPT_NEEDLE)
        && signals
            .summarization_request_seen
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        && let Some(workspace) = &signals.compaction_workspace
    {
        signals
            .result_empty_at_compaction
            .store(compaction_boundary_result_empty(workspace), Ordering::SeqCst);
    }
    if !signals.summary_prefix_seen.load(Ordering::SeqCst) && contains_subslice(haystack, CODEX_SUMMARY_PREFIX_NEEDLE) {
        signals.summary_prefix_seen.store(true, Ordering::SeqCst);
    }
    if !signals.apply_patch_output_seen.load(Ordering::SeqCst)
        && contains_subslice(haystack, CODEX_APPLY_PATCH_OUTPUT_NEEDLE)
    {
        signals.apply_patch_output_seen.store(true, Ordering::SeqCst);
    }
}

/// Whether `result.txt` is still empty in the compaction workspace.
///
/// `result.txt` seeded empty counts as empty; a missing `result.txt` counts as
/// NOT empty (fail closed — an absent file must not be read as "write pending").
fn compaction_boundary_result_empty(workspace: &Path) -> bool {
    std::fs::read_to_string(workspace.join("result.txt")).is_ok_and(|content| content.trim().is_empty())
}

/// Whether `needle` occurs contiguously within `haystack`.
fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack.len() >= needle.len()
        && haystack.windows(needle.len()).any(|window| window == needle)
}

#[test]
fn scan_codex_request_needles_sets_each_flag_once_when_its_needle_appears() {
    let signals = ObservedConnectionSignals {
        websocket_attempted: Arc::new(AtomicBool::new(false)),
        summarization_request_seen: Arc::new(AtomicBool::new(false)),
        summary_prefix_seen: Arc::new(AtomicBool::new(false)),
        apply_patch_output_seen: Arc::new(AtomicBool::new(false)),
        result_empty_at_compaction: Arc::new(AtomicBool::new(false)),
        compaction_workspace: None,
    };

    // Ordinary request bytes leave both compaction flags clear.
    scan_codex_request_needles(b"POST /v1/responses HTTP/1.1\r\n\r\n{\"input\":\"hi\"}", &signals);
    assert!(!signals.summarization_request_seen.load(Ordering::SeqCst));
    assert!(!signals.summary_prefix_seen.load(Ordering::SeqCst));
    assert!(!signals.apply_patch_output_seen.load(Ordering::SeqCst));

    // The summarization prompt sets only its own flag.
    let mut summarization = b"{\"instructions\":\"".to_vec();
    summarization.extend_from_slice(CODEX_SUMMARIZATION_PROMPT_NEEDLE);
    scan_codex_request_needles(&summarization, &signals);
    assert!(signals.summarization_request_seen.load(Ordering::SeqCst));
    assert!(!signals.summary_prefix_seen.load(Ordering::SeqCst));

    // The replayed summary prefix sets its flag too.
    scan_codex_request_needles(CODEX_SUMMARY_PREFIX_NEEDLE, &signals);
    assert!(signals.summary_prefix_seen.load(Ordering::SeqCst));

    // The apply_patch tool result sets its own independent signal.
    scan_codex_request_needles(CODEX_APPLY_PATCH_OUTPUT_NEEDLE, &signals);
    assert!(signals.apply_patch_output_seen.load(Ordering::SeqCst));
}

#[test]
fn contains_subslice_matches_only_contiguous_occurrences() {
    assert!(contains_subslice(b"abcdef", b"cde"));
    assert!(contains_subslice(b"abc", b"abc"));
    assert!(!contains_subslice(b"abc", b"abcd"));
    assert!(!contains_subslice(b"a_b_c", b"abc"));
    assert!(!contains_subslice(b"anything", b""));
}

#[test]
fn compaction_boundary_state_reports_result_presence() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    // result.txt seeded empty: the boundary we require when the summarization
    // request crosses the wire (the write has not happened yet).
    std::fs::write(dir.path().join("result.txt"), "").expect("seed result");
    assert!(compaction_boundary_result_empty(dir.path()));

    // A result written before compaction (a batched pre-compaction write) is not empty.
    std::fs::write(dir.path().join("result.txt"), "MARKER").expect("write result");
    assert!(!compaction_boundary_result_empty(dir.path()));

    // A missing result.txt fails closed (treated as NOT empty, not as "write pending").
    let empty_dir = tempfile::TempDir::new().expect("tempdir");
    assert!(!compaction_boundary_result_empty(empty_dir.path()));
}

/// Build summarization-prompt bytes that trip the first-sight snapshot.
fn summarization_needle_bytes() -> Vec<u8> {
    let mut bytes = b"{\"instructions\":\"".to_vec();
    bytes.extend_from_slice(CODEX_SUMMARIZATION_PROMPT_NEEDLE);
    bytes
}

fn compaction_probe_signals(workspace: &Path) -> ObservedConnectionSignals {
    ObservedConnectionSignals {
        websocket_attempted: Arc::new(AtomicBool::new(false)),
        summarization_request_seen: Arc::new(AtomicBool::new(false)),
        summary_prefix_seen: Arc::new(AtomicBool::new(false)),
        apply_patch_output_seen: Arc::new(AtomicBool::new(false)),
        result_empty_at_compaction: Arc::new(AtomicBool::new(false)),
        compaction_workspace: Some(Arc::from(workspace)),
    }
}

#[test]
fn scan_codex_request_needles_snapshots_a_sound_boundary_once() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    std::fs::write(dir.path().join("result.txt"), "").expect("seed result");
    let signals = compaction_probe_signals(dir.path());

    scan_codex_request_needles(&summarization_needle_bytes(), &signals);
    assert!(signals.result_empty_at_compaction.load(Ordering::SeqCst));

    // A write that lands AFTER the first summarization must not retroactively flip
    // the snapshot: compare_exchange snapshots exactly once at the true boundary.
    std::fs::write(dir.path().join("result.txt"), "MARKER").expect("write result");
    scan_codex_request_needles(&summarization_needle_bytes(), &signals);
    assert!(signals.result_empty_at_compaction.load(Ordering::SeqCst));
}

#[test]
fn scan_codex_request_needles_flags_a_result_written_before_compaction() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    // The marker was already written (e.g. a batched pre-compaction write) when the
    // summarization request crosses the wire: result.txt is non-empty.
    std::fs::write(dir.path().join("result.txt"), "MARKER").expect("write result");
    let signals = compaction_probe_signals(dir.path());

    scan_codex_request_needles(&summarization_needle_bytes(), &signals);
    assert!(
        !signals.result_empty_at_compaction.load(Ordering::SeqCst),
        "a result written before compaction must fail the boundary check"
    );
}

/// Number of ballast chapter reads present in [`COMPACTION_JSONL_OK`].
const COMPACTION_JSONL_OK_CHAPTERS: usize = 2;

/// A well-formed compaction trace: marker acquired, ballast grows before the
/// write, the marker source is re-read after growth, the write follows, the
/// verifier runs after the write, non-empty summary, nonzero usage.
const COMPACTION_JSONL_OK: &str = concat!(
    r#"{"type":"item.started","item":{"type":"command_execution","id":"c1"}}"#,
    "\n",
    r#"{"type":"item.completed","item":{"type":"command_execution","id":"c1","command":"cat secret.txt","exit_code":0}}"#,
    "\n",
    r#"{"type":"item.started","item":{"type":"command_execution","id":"c2"}}"#,
    "\n",
    r#"{"type":"item.completed","item":{"type":"command_execution","id":"c2","command":"cat chapter_01.txt","exit_code":0}}"#,
    "\n",
    r#"{"type":"item.started","item":{"type":"command_execution","id":"c3"}}"#,
    "\n",
    r#"{"type":"item.completed","item":{"type":"command_execution","id":"c3","command":"cat chapter_02.txt","exit_code":0}}"#,
    "\n",
    r#"{"type":"item.started","item":{"type":"command_execution","id":"c3b"}}"#,
    "\n",
    r#"{"type":"item.completed","item":{"type":"command_execution","id":"c3b","command":"cat secret.txt","exit_code":0}}"#,
    "\n",
    r#"{"type":"item.started","item":{"type":"command_execution","id":"c4"}}"#,
    "\n",
    r#"{"type":"item.completed","item":{"type":"command_execution","id":"c4","command":"printf '%s' 'TOK' > result.txt","exit_code":0}}"#,
    "\n",
    r#"{"type":"item.started","item":{"type":"command_execution","id":"c5"}}"#,
    "\n",
    r#"{"type":"item.completed","item":{"type":"command_execution","id":"c5","command":"./verify.sh","exit_code":0}}"#,
    "\n",
    r#"{"type":"item.completed","item":{"type":"agent_message","text":"done summarizing"}}"#,
    "\n",
    r#"{"type":"turn.completed","usage":{"input_tokens":100,"output_tokens":20}}"#,
);

#[test]
fn compaction_jsonl_accepts_marker_acquired_then_grown_then_reread_then_written() {
    // The happy path, including the post-compaction marker re-read, must not panic.
    assert_live_compaction_codex_jsonl(COMPACTION_JSONL_OK, COMPACTION_JSONL_OK_CHAPTERS);
}

#[test]
#[should_panic(expected = "all ballast growth must precede the write")]
fn compaction_jsonl_rejects_growth_after_the_write() {
    // A ballast read after the result write means compaction could be deferred
    // past the write, so retention is not proven.
    let stdout = format!(
        "{COMPACTION_JSONL_OK}\n{}\n{}",
        r#"{"type":"item.started","item":{"type":"command_execution","id":"c6"}}"#,
        r#"{"type":"item.completed","item":{"type":"command_execution","id":"c6","command":"cat chapter_03.txt","exit_code":0}}"#,
    );
    assert_live_compaction_codex_jsonl(&stdout, COMPACTION_JSONL_OK_CHAPTERS);
}

#[test]
fn compaction_jsonl_accepts_a_copy_style_result_write() {
    // Writing the result by copying the re-read source (`cat secret.txt >
    // result.txt`) is a legitimate post-compaction write: correctness is enforced
    // by verify.sh and the workspace hash, not by the write's exact shape.
    let copied = COMPACTION_JSONL_OK.replace("printf '%s' 'TOK' > result.txt", "cat secret.txt > result.txt");
    assert_live_compaction_codex_jsonl(&copied, COMPACTION_JSONL_OK_CHAPTERS);
}

#[test]
#[should_panic(expected = "write the marker into result.txt")]
fn compaction_jsonl_rejects_a_write_that_targets_another_file() {
    // A write that names result.txt but redirects elsewhere (`> scratch.txt && cat
    // result.txt`) never populates result.txt, so no result write is found.
    let stashed = COMPACTION_JSONL_OK.replace(
        "printf '%s' 'TOK' > result.txt",
        "printf '%s' 'TOK' > scratch.txt && cat result.txt",
    );
    assert_live_compaction_codex_jsonl(&stashed, COMPACTION_JSONL_OK_CHAPTERS);
}

#[test]
fn writes_result_file_detects_a_redirect_into_result() {
    assert!(writes_result_file("printf '%s' 'TOK' > result.txt"));
    assert!(writes_result_file("printf '%s' 'TOK'  >  result.txt"));
    // A copy of the re-read source into result.txt is a valid write now.
    assert!(writes_result_file("cat secret.txt > result.txt"));
    assert!(writes_result_file("printf '%s' \"$(cat secret.txt)\" > result.txt"));
    // A redirect into ./result.txt is still a write to the result file.
    assert!(writes_result_file("printf '%s' 'TOK' > ./result.txt"));
    // Redirects to another file, even while naming result.txt elsewhere.
    assert!(!writes_result_file("printf '%s' 'TOK' > scratch.txt && cat result.txt"));
    // Merely reading result.txt is not a write.
    assert!(!writes_result_file("cat result.txt"));
}

#[test]
#[should_panic(expected = "ballast chapters must be read")]
fn compaction_jsonl_rejects_insufficient_growth_before_the_write() {
    // Requiring more chapters than were read before the write models a
    // write-before-compaction trace: not enough context accumulated to trip the
    // 8000-token trigger, so compaction crossing the task is not proven.
    assert_live_compaction_codex_jsonl(COMPACTION_JSONL_OK, COMPACTION_JSONL_OK_CHAPTERS + 1);
}

#[test]
#[should_panic(expected = "EXECUTE ./verify.sh")]
fn compaction_jsonl_rejects_missing_verifier() {
    // Dropping the ./verify.sh command leaves only a client-writable
    // `.verification-ran` marker, which cannot stand in for the real run.
    let without_verify = COMPACTION_JSONL_OK
        .lines()
        .filter(|line| !line.contains("verify.sh"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_live_compaction_codex_jsonl(&without_verify, COMPACTION_JSONL_OK_CHAPTERS);
}

#[test]
#[should_panic(expected = "EXECUTE ./verify.sh")]
fn compaction_jsonl_rejects_reading_the_verifier_instead_of_running_it() {
    // `cat verify.sh` mentions the script but never runs it, so verification did
    // not actually happen.
    let reads_verifier = COMPACTION_JSONL_OK.replace("./verify.sh", "cat verify.sh");
    assert_live_compaction_codex_jsonl(&reads_verifier, COMPACTION_JSONL_OK_CHAPTERS);
}

#[test]
#[should_panic(expected = "DISTINCT ballast chapters")]
fn compaction_jsonl_rejects_rereading_one_chapter_as_fake_growth() {
    // Re-reading a single small file mentions "chapter_" many times but barely
    // grows context, so it cannot prove the >8000-token accumulation that trips
    // compaction. Two reads of the SAME chapter give one DISTINCT chapter.
    let fake_growth = COMPACTION_JSONL_OK.replace("chapter_02.txt", "chapter_01.txt");
    assert_live_compaction_codex_jsonl(&fake_growth, COMPACTION_JSONL_OK_CHAPTERS);
}

#[test]
fn chapter_labels_extracts_distinct_chapter_identifiers() {
    assert_eq!(chapter_labels("cat chapter_01.txt"), ["chapter_01"]);
    assert_eq!(
        chapter_labels("cat chapter_01.txt chapter_02.txt"),
        ["chapter_01", "chapter_02"]
    );
    assert!(chapter_labels("cat secret.txt").is_empty());
}

#[test]
#[should_panic(expected = "DISTINCT ballast chapters")]
fn compaction_jsonl_rejects_echoed_chapter_filenames_as_growth() {
    // `echo chapter_NN.txt` mentions a chapter label but reads nothing, so it does
    // not count toward the distinct-chapter growth that trips compaction.
    let echoed = COMPACTION_JSONL_OK.replace("cat chapter", "echo chapter");
    assert_live_compaction_codex_jsonl(&echoed, COMPACTION_JSONL_OK_CHAPTERS);
}

#[test]
fn unwrap_shell_command_strips_a_single_bash_lc_layer() {
    assert_eq!(unwrap_shell_command("/bin/bash -lc './verify.sh'"), "./verify.sh");
    assert_eq!(
        unwrap_shell_command("bash -c \"cat chapter_01.txt\""),
        "cat chapter_01.txt"
    );
    // Bare commands pass through untouched.
    assert_eq!(unwrap_shell_command("./verify.sh"), "./verify.sh");
    assert_eq!(unwrap_shell_command("cat chapter_01.txt"), "cat chapter_01.txt");
}

#[test]
fn single_chapter_cat_read_requires_a_bare_cat_of_one_chapter() {
    assert_eq!(single_chapter_cat_read("cat chapter_01.txt"), Some("chapter_01"));
    // A leading ./ is still a bare read.
    assert_eq!(single_chapter_cat_read("cat ./chapter_01.txt"), Some("chapter_01"));
    // Output discarded or reshaped — no context growth.
    assert_eq!(single_chapter_cat_read("cat chapter_01.txt >/dev/null"), None);
    // Glued redirect with no space still splits into two tokens but must not count.
    assert_eq!(single_chapter_cat_read("cat chapter_01.txt>/dev/null"), None);
    assert_eq!(single_chapter_cat_read("cat chapter_01.txt|wc -c"), None);
    assert_eq!(single_chapter_cat_read("cat chapter_01.txt | wc -c"), None);
    // Not a read, many files, or no chapter.
    assert_eq!(single_chapter_cat_read("echo chapter_01.txt"), None);
    assert_eq!(single_chapter_cat_read("cat chapter_01.txt chapter_02.txt"), None);
    assert_eq!(single_chapter_cat_read("cat secret.txt"), None);
}

#[test]
#[should_panic(expected = "DISTINCT ballast chapters")]
fn compaction_jsonl_rejects_reads_redirected_to_devnull() {
    // `cat chapter_NN.txt >/dev/null` discards the contents, so nothing enters
    // context and the read does not count toward distinct-chapter growth.
    let discarded = COMPACTION_JSONL_OK
        .replace("cat chapter_01.txt", "cat chapter_01.txt >/dev/null")
        .replace("cat chapter_02.txt", "cat chapter_02.txt >/dev/null");
    assert_live_compaction_codex_jsonl(&discarded, COMPACTION_JSONL_OK_CHAPTERS);
}

#[test]
#[should_panic(expected = "read the marker source")]
fn compaction_jsonl_rejects_a_run_that_never_reads_the_marker_source() {
    // The task must read secret.txt at least once to acquire the marker.
    let without_marker = COMPACTION_JSONL_OK
        .lines()
        .filter(|line| !line.contains("secret.txt"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_live_compaction_codex_jsonl(&without_marker, COMPACTION_JSONL_OK_CHAPTERS);
}

/// Parse the opening HTTP head and recognize valid WebSocket header spacing.
fn request_head_has_websocket_upgrade(opening: &[u8]) -> bool {
    String::from_utf8_lossy(opening).lines().skip(1).any(|line| {
        let Some((name, value)) = line.split_once(':') else {
            return false;
        };
        name.trim().eq_ignore_ascii_case("upgrade") && value.trim().eq_ignore_ascii_case("websocket")
    })
}

/// Send one streaming Responses request and return after its first text delta.
async fn read_first_translated_delta(proxy_port: u16) {
    let body = r#"{"model":"test-model","input":"ping","stream":true}"#;
    let request = format!(
        "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{proxy_port}\r\n\
         Authorization: Bearer {TEST_API_KEY}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut stream = tokio::net::TcpStream::connect((Ipv4Addr::LOCALHOST, proxy_port))
        .await
        .expect("streaming client should connect to Praxis");
    stream
        .write_all(request.as_bytes())
        .await
        .expect("streaming request should be written");

    let mut response = Vec::new();
    let mut chunk = [0_u8; 4096];
    loop {
        let read = stream
            .read(&mut chunk)
            .await
            .expect("streaming response should be readable");
        assert!(read > 0, "translated stream ended before its first text delta");
        response.extend_from_slice(&chunk[..read]);
        if response
            .windows(b"response.output_text.delta".len())
            .any(|window| window == b"response.output_text.delta")
        {
            return;
        }
    }
}

/// Distinguishes streamed reasoning from the user-visible reply.
const HTTP_REASONING_MARKER: &str = "scripted-reasoning-marker";
const HTTP_RESPONSE_ID: &str = "resp_http_acceptance";

/// Give passthrough acceptance several identical turns if Codex follows up.
pub(super) fn http_response_script() -> Vec<HttpServerAction> {
    vec![http_response_turn(); 8]
}

/// A single checked-in Responses SSE turn.
#[expect(clippy::large_stack_frames, reason = "scripted turns are test fixtures")]
pub(super) fn http_response_turn() -> HttpServerAction {
    let reasoning = serde_json::json!({
        "id": "rs_http_acceptance",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": HTTP_REASONING_MARKER}]
    });
    HttpServerAction::StreamSse {
        events: vec![
            sse_event(
                "response.created",
                &serde_json::json!({
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": http_response_resource("in_progress", Vec::new(), serde_json::Value::Null)
                }),
            ),
            sse_event(
                "response.output_item.added",
                &serde_json::json!({
                    "type": "response.output_item.added",
                    "sequence_number": 1,
                    "output_index": 0,
                    "item": {"id": "rs_http_acceptance", "type": "reasoning", "summary": []}
                }),
            ),
            sse_event(
                "response.output_item.done",
                &serde_json::json!({
                    "type": "response.output_item.done",
                    "sequence_number": 2,
                    "output_index": 0,
                    "item": reasoning
                }),
            ),
            sse_event(
                "response.output_item.added",
                &serde_json::json!({
                    "type": "response.output_item.added",
                    "sequence_number": 3,
                    "output_index": 1,
                    "item": {
                        "id": "msg_http_acceptance",
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": []
                    }
                }),
            ),
            sse_event(
                "response.content_part.added",
                &serde_json::json!({
                    "type": "response.content_part.added",
                    "sequence_number": 4,
                    "item_id": "msg_http_acceptance",
                    "output_index": 1,
                    "content_index": 0,
                    "part": {
                        "type": "output_text",
                        "text": "",
                        "annotations": []
                    }
                }),
            ),
            sse_event(
                "response.output_text.delta",
                &serde_json::json!({
                    "type": "response.output_text.delta",
                    "sequence_number": 5,
                    "item_id": "msg_http_acceptance",
                    "output_index": 1,
                    "content_index": 0,
                    "delta": "PONG"
                }),
            ),
            sse_event(
                "response.output_text.done",
                &serde_json::json!({
                    "type": "response.output_text.done",
                    "sequence_number": 6,
                    "item_id": "msg_http_acceptance",
                    "output_index": 1,
                    "content_index": 0,
                    "text": "PONG"
                }),
            ),
            sse_event(
                "response.content_part.done",
                &serde_json::json!({
                    "type": "response.content_part.done",
                    "sequence_number": 7,
                    "item_id": "msg_http_acceptance",
                    "output_index": 1,
                    "content_index": 0,
                    "part": {
                        "type": "output_text",
                        "text": "PONG",
                        "annotations": []
                    }
                }),
            ),
            sse_event(
                "response.output_item.done",
                &serde_json::json!({
                    "type": "response.output_item.done",
                    "sequence_number": 8,
                    "output_index": 1,
                    "item": {
                        "id": "msg_http_acceptance",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "PONG",
                                "annotations": []
                            }
                        ]
                    }
                }),
            ),
            sse_event(
                "response.completed",
                &serde_json::json!({
                    "type": "response.completed",
                    "sequence_number": 9,
                    "response": http_response_resource(
                        "completed",
                        vec![reasoning, serde_json::json!({
                            "id": "msg_http_acceptance",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{
                                "type": "output_text",
                                "text": "PONG",
                                "annotations": []
                            }]
                        })],
                        serde_json::json!({
                            "input_tokens": 16,
                            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                            "output_tokens": 8,
                            "output_tokens_details": {"reasoning_tokens": 5},
                            "total_tokens": 24
                        }),
                    )
                }),
            ),
        ],
        inter_event_delay: Duration::ZERO,
    }
}

/// Build a canonical OpenResponses resource snapshot for native SSE events.
pub(super) fn http_response_resource(
    status: &str,
    output: Vec<serde_json::Value>,
    usage: serde_json::Value,
) -> serde_json::Value {
    let completed_at = if status == "completed" {
        serde_json::json!(2)
    } else {
        serde_json::Value::Null
    };
    let mut response = serde_json::json!({
        "id": HTTP_RESPONSE_ID,
        "object": "response",
        "created_at": 1,
        "completed_at": completed_at,
        "status": status,
        "incomplete_details": null,
        "model": "test-model",
        "previous_response_id": null,
        "instructions": null,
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
        "max_output_tokens": null,
        "max_tool_calls": null,
        "store": true,
        "background": false,
        "service_tier": "default",
        "metadata": {},
        "safety_identifier": null,
        "prompt_cache_key": null
    });
    response["output"] = serde_json::Value::Array(output);
    response["usage"] = usage;
    response
}

/// Schema projection of the required fields in OpenResponses 92c12d96.
///
/// The canonical schema is split across 164 files upstream. This executable
/// projection covers the ResponseResource and Usage contract used by this
/// fixture without vendoring unrelated response item variants.
static OPENRESPONSES_RESPONSE_RESOURCE_VALIDATOR: LazyLock<Validator> = LazyLock::new(|| {
    let schema = serde_json::from_str(
        r#"{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","required":["id","object","created_at","completed_at","status","incomplete_details","model","previous_response_id","instructions","output","error","tools","tool_choice","truncation","parallel_tool_calls","text","top_p","presence_penalty","frequency_penalty","top_logprobs","temperature","reasoning","user","usage","max_output_tokens","max_tool_calls","store","background","service_tier","metadata","safety_identifier","prompt_cache_key"],"properties":{"id":{"type":"string"},"object":{"const":"response"},"created_at":{"type":"integer"},"completed_at":{"type":["integer","null"]},"status":{"type":"string"},"incomplete_details":{"type":["object","null"]},"model":{"type":"string"},"previous_response_id":{"type":["string","null"]},"instructions":{"type":["string","null"]},"output":{"type":"array"},"error":{"type":["object","null"]},"tools":{"type":"array"},"tool_choice":{"type":["string","object"]},"truncation":{"type":"string"},"parallel_tool_calls":{"type":"boolean"},"text":{"type":"object"},"top_p":{"type":"number"},"presence_penalty":{"type":"number"},"frequency_penalty":{"type":"number"},"top_logprobs":{"type":"integer"},"temperature":{"type":"number"},"reasoning":{"type":["object","null"]},"user":{"type":["string","null"]},"usage":{"anyOf":[{"type":"null"},{"type":"object","required":["input_tokens","output_tokens","total_tokens","input_tokens_details","output_tokens_details"],"properties":{"input_tokens":{"type":"integer"},"output_tokens":{"type":"integer"},"total_tokens":{"type":"integer"},"input_tokens_details":{"type":"object","required":["cached_tokens","cache_write_tokens"],"properties":{"cached_tokens":{"type":"integer"},"cache_write_tokens":{"type":"integer"}}},"output_tokens_details":{"type":"object","required":["reasoning_tokens"],"properties":{"reasoning_tokens":{"type":"integer"}}}}}]},"max_output_tokens":{"type":["integer","null"]},"max_tool_calls":{"type":["integer","null"]},"store":{"type":"boolean"},"background":{"type":"boolean"},"service_tier":{"type":"string"},"metadata":{"type":"object"},"safety_identifier":{"type":["string","null"]},"prompt_cache_key":{"type":["string","null"]}}}"#,
    )
    .expect("OpenResponses fixture schema projection should parse");
    jsonschema::options()
        .with_draft(Draft::Draft202012)
        .build(&schema)
        .expect("OpenResponses fixture schema projection should compile")
});

/// Validate a fixture resource against its pinned OpenResponses contract.
fn assert_openresponses_response_resource(resource: &serde_json::Value) {
    OPENRESPONSES_RESPONSE_RESOURCE_VALIDATOR
        .validate(resource)
        .unwrap_or_else(|error| panic!("native Responses fixture violates OpenResponses 92c12d96: {error}"));
}

/// Assemble one scripted Responses SSE turn for the developer MCP round trip.
///
/// Each supplied item event gets a generated `type` and `sequence_number`, the
/// turn opens with `response.created`, and it closes with `response.completed`
/// carrying `output`.
#[cfg(feature = "store-sqlite")]
fn developer_mcp_sse_turn(
    item_events: Vec<(&'static str, serde_json::Value)>,
    output: Vec<serde_json::Value>,
) -> HttpServerAction {
    let mut sequence = 0_u64;
    let mut events = Vec::with_capacity(item_events.len() + 2);
    events.push(sse_event(
        "response.created",
        &serde_json::json!({
            "type": "response.created",
            "sequence_number": sequence,
            "response": http_response_resource("in_progress", Vec::new(), serde_json::Value::Null),
        }),
    ));
    for (name, mut event) in item_events {
        sequence += 1;
        event["type"] = serde_json::Value::String(name.to_owned());
        event["sequence_number"] = serde_json::json!(sequence);
        events.push(sse_event(name, &event));
    }
    sequence += 1;
    events.push(sse_event(
        "response.completed",
        &serde_json::json!({
            "type": "response.completed",
            "sequence_number": sequence,
            "response": http_response_resource(
                "completed",
                output,
                serde_json::json!({
                    "input_tokens": 16,
                    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                    "output_tokens": 8,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 24
                }),
            ),
        }),
    ));
    HttpServerAction::StreamSse {
        events,
        inter_event_delay: Duration::ZERO,
    }
}

/// Build the scripted backend turns behind the developer MCP round trip.
///
/// The backend is strictly function-only: Turn 1 emits a `function_call` for
/// the lowered `tool_search` function (which `openai_stream_events` restores to
/// `tool_search_call` for Codex), turn 2 emits a `function_call` for the
/// lowered MCP member function (restored to a namespaced `function_call`), and
/// the remaining turns answer with the marker. The answer turn repeats so a
/// client retry never exhausts the script.
#[cfg(feature = "store-sqlite")]
#[expect(
    clippy::large_stack_frames,
    reason = "SSE JSON items for one scripted round trip are bounded fixtures"
)]
fn developer_mcp_response_script() -> Vec<HttpServerAction> {
    let search_arguments = serde_json::json!({"query": "verification marker"}).to_string();
    let search_item = serde_json::json!({
        "id": "fc_tool_search_developer_mcp",
        "type": "function_call",
        "call_id": CODEX_MCP_SEARCH_CALL_ID,
        "name": CODEX_TOOL_SEARCH_FUNCTION,
        "arguments": search_arguments,
        "status": "completed",
    });
    let search_turn = developer_mcp_sse_turn(
        vec![
            (
                "response.output_item.added",
                serde_json::json!({
                    "output_index": 0,
                    "item": {
                        "id": "fc_tool_search_developer_mcp",
                        "type": "function_call",
                        "call_id": CODEX_MCP_SEARCH_CALL_ID,
                        "name": CODEX_TOOL_SEARCH_FUNCTION,
                        "arguments": "",
                        "status": "in_progress"
                    }
                }),
            ),
            (
                "response.function_call_arguments.delta",
                serde_json::json!({"item_id": "fc_tool_search_developer_mcp", "output_index": 0, "delta": search_arguments}),
            ),
            (
                "response.function_call_arguments.done",
                serde_json::json!({"item_id": "fc_tool_search_developer_mcp", "output_index": 0, "arguments": search_arguments}),
            ),
            (
                "response.output_item.done",
                serde_json::json!({"output_index": 0, "item": search_item}),
            ),
        ],
        vec![search_item],
    );

    let arguments = serde_json::json!({"query": CODEX_MCP_QUERY_ARG}).to_string();
    let call_item = serde_json::json!({
        "id": "fc_developer_mcp",
        "type": "function_call",
        "call_id": CODEX_MCP_TOOL_CALL_ID,
        "name": CODEX_MCP_LOWERED_FUNCTION,
        "arguments": arguments,
        "status": "completed",
    });
    let call_turn = developer_mcp_sse_turn(
        vec![
            (
                "response.output_item.added",
                serde_json::json!({
                    "output_index": 0,
                    "item": {
                        "id": "fc_developer_mcp",
                        "type": "function_call",
                        "call_id": CODEX_MCP_TOOL_CALL_ID,
                        "name": CODEX_MCP_LOWERED_FUNCTION,
                        "arguments": "",
                        "status": "in_progress"
                    }
                }),
            ),
            (
                "response.function_call_arguments.delta",
                serde_json::json!({"item_id": "fc_developer_mcp", "output_index": 0, "delta": arguments}),
            ),
            (
                "response.function_call_arguments.done",
                serde_json::json!({"item_id": "fc_developer_mcp", "output_index": 0, "arguments": arguments}),
            ),
            (
                "response.output_item.done",
                serde_json::json!({"output_index": 0, "item": call_item}),
            ),
        ],
        vec![call_item],
    );

    let text = format!("The MCP tool returned {CODEX_MCP_MARKER}.");
    let answer_item = serde_json::json!({
        "id": "msg_developer_mcp",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    });
    let answer_turn = developer_mcp_sse_turn(
        vec![
            (
                "response.output_item.added",
                serde_json::json!({
                    "output_index": 0,
                    "item": {
                        "id": "msg_developer_mcp",
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": []
                    }
                }),
            ),
            (
                "response.content_part.added",
                serde_json::json!({
                    "item_id": "msg_developer_mcp",
                    "output_index": 0,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []}
                }),
            ),
            (
                "response.output_text.delta",
                serde_json::json!({
                    "item_id": "msg_developer_mcp",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": text
                }),
            ),
            (
                "response.output_text.done",
                serde_json::json!({
                    "item_id": "msg_developer_mcp",
                    "output_index": 0,
                    "content_index": 0,
                    "text": text
                }),
            ),
            (
                "response.content_part.done",
                serde_json::json!({
                    "item_id": "msg_developer_mcp",
                    "output_index": 0,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": text, "annotations": []}
                }),
            ),
            (
                "response.output_item.done",
                serde_json::json!({"output_index": 0, "item": answer_item}),
            ),
        ],
        vec![answer_item],
    );

    vec![
        search_turn,
        call_turn,
        answer_turn.clone(),
        answer_turn.clone(),
        answer_turn,
    ]
}

/// Whether an outbound request still declares a rich `namespace` or `tool_search` tool.
#[cfg(feature = "store-sqlite")]
fn declares_rich_mcp_or_search_tool(body: &serde_json::Value) -> bool {
    body["tools"].as_array().is_some_and(|tools| {
        tools
            .iter()
            .any(|tool| matches!(tool["type"].as_str(), Some("namespace" | "tool_search")))
    })
}

/// Whether an outbound request declares the flattened MCP member as a function.
#[cfg(feature = "store-sqlite")]
fn declares_lowered_mcp_function(body: &serde_json::Value) -> bool {
    body["tools"].as_array().is_some_and(|tools| {
        tools
            .iter()
            .any(|tool| tool["type"] == "function" && tool["name"].as_str() == Some(CODEX_MCP_LOWERED_FUNCTION))
    })
}

/// The Responses input items a request carries.
#[cfg(feature = "store-sqlite")]
fn codex_input_items(body: &serde_json::Value) -> impl Iterator<Item = &serde_json::Value> {
    body["input"].as_array().into_iter().flatten()
}

/// Whether a request's history carries the client's `tool_search` discovery of
/// the developer MCP namespace for `expected_call_id`.
///
/// The adapter folds a client `tool_search_output` into a `function_call_output`
/// for the function-only backend, so the discovery is matched on that item's
/// `call_id` and serialized payload rather than on the client item type.
#[cfg(feature = "store-sqlite")]
fn history_carries_mcp_discovery(body: &serde_json::Value, expected_call_id: &str) -> bool {
    let namespace = format!("mcp__{CODEX_MCP_SERVER}");
    codex_input_items(body)
        .filter(|item| item["type"] == "function_call_output" && item["call_id"].as_str() == Some(expected_call_id))
        .any(|item| serde_json::to_string(item).is_ok_and(|item| item.contains(&namespace)))
}

/// Whether a request's history carries the MCP call as its lowered function for
/// `expected_call_id`.
#[cfg(feature = "store-sqlite")]
fn history_carries_lowered_mcp_call(body: &serde_json::Value, expected_call_id: &str) -> bool {
    codex_input_items(body).any(|item| {
        item["type"] == "function_call"
            && item["call_id"].as_str() == Some(expected_call_id)
            && item["name"].as_str() == Some(CODEX_MCP_LOWERED_FUNCTION)
    })
}

/// Whether a request's history carries the marker the MCP server returned for
/// `expected_call_id`.
///
/// The client posts a plain `function_call_output` here, and its `output` is
/// either a string or an array of content parts, so both shapes are inspected.
#[cfg(feature = "store-sqlite")]
fn history_carries_mcp_result(body: &serde_json::Value, expected_call_id: &str) -> bool {
    codex_input_items(body)
        .filter(|item| item["type"] == "function_call_output" && item["call_id"].as_str() == Some(expected_call_id))
        .any(|item| match &item["output"] {
            serde_json::Value::String(output) => output.contains(CODEX_MCP_MARKER),
            serde_json::Value::Array(_) => {
                serde_json::to_string(&item["output"]).is_ok_and(|output| output.contains(CODEX_MCP_MARKER))
            },
            _ => false,
        })
}

/// Assert the client-visible developer MCP lifecycle from `codex exec --json`.
#[cfg(feature = "store-sqlite")]
fn assert_developer_mcp_codex_jsonl(stdout: &str) {
    let mut mcp_calls = Vec::new();
    let mut last_message = String::new();
    let mut saw_completed_turn = false;
    for line in stdout.lines().filter(|line| !line.trim().is_empty()) {
        let event: serde_json::Value = serde_json::from_str(line).expect("Codex --json output should be JSONL");
        if event["type"] == "turn.completed" {
            saw_completed_turn = true;
            continue;
        }
        if event["type"] != "item.completed" {
            continue;
        }
        let item = &event["item"];
        match item["type"].as_str() {
            Some("mcp_tool_call") => mcp_calls.push(item.clone()),
            Some("agent_message") => {
                if let Some(text) = item["text"].as_str() {
                    text.clone_into(&mut last_message);
                }
            },
            _ => {},
        }
    }
    assert!(saw_completed_turn, "Codex should report a completed turn");
    assert_eq!(
        mcp_calls.len(),
        1,
        "Codex should report exactly one completed MCP tool call"
    );
    let call = &mcp_calls[0];
    assert_eq!(
        call["server"].as_str(),
        Some(CODEX_MCP_SERVER),
        "the MCP call names the developer server"
    );
    assert_eq!(
        call["tool"].as_str(),
        Some(CODEX_MCP_TOOL),
        "the MCP call names the developer tool"
    );
    assert_eq!(
        call["status"].as_str(),
        Some("completed"),
        "the MCP call should complete"
    );
    assert!(
        call.get("result").is_some_and(|result| {
            serde_json::to_string(result).is_ok_and(|result| result.contains(CODEX_MCP_MARKER))
        }),
        "the completed MCP call must carry the marker the local server returned; got {call:?}"
    );
    assert!(
        last_message.contains(CODEX_MCP_MARKER),
        "the final client answer must carry the MCP marker; got {last_message:?}"
    );
}

/// Build two Chat Completions SSE turns: one command call and one summary.
#[expect(
    clippy::large_stack_frames,
    reason = "Chat SSE JSON values are bounded test fixtures"
)]
fn chat_coding_response_script() -> Vec<HttpServerAction> {
    let command = r#"expected=$(sed -n 's/.*"expected_content": "\(.*\)".*/\1/p' input.json); test -n "$expected"; printf '%s\n' "$expected" > result.txt; ./verify.sh"#;
    let arguments = serde_json::json!({
        "cmd": command,
        "yield_time_ms": 30_000,
    })
    .to_string();
    let tool_chunk = serde_json::json!({
        "id": "chatcmpl-codex-tool",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "test-model",
        "choices": [{
            "index": 0,
            "delta": {
                "role": "assistant",
                "tool_calls": [{
                    "index": 0,
                    "id": "call_exec_1",
                    "type": "function",
                    "function": {
                        "name": "exec_command",
                        "arguments": arguments,
                    }
                }]
            },
            "finish_reason": null
        }]
    });
    let tool_done = serde_json::json!({
        "id": "chatcmpl-codex-tool",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "test-model",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}
    });
    let summary_chunk = serde_json::json!({
        "id": "chatcmpl-codex-summary",
        "object": "chat.completion.chunk",
        "created": 2,
        "model": "test-model",
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": "TASK_COMPLETE"},
            "finish_reason": null
        }]
    });
    let summary_done = serde_json::json!({
        "id": "chatcmpl-codex-summary",
        "object": "chat.completion.chunk",
        "created": 2,
        "model": "test-model",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24}
    });

    vec![
        HttpServerAction::StreamSse {
            events: vec![
                chat_sse_data(&tool_chunk),
                chat_sse_data(&tool_done),
                "data: [DONE]\n".to_owned(),
            ],
            inter_event_delay: Duration::ZERO,
        },
        HttpServerAction::StreamSse {
            events: vec![
                chat_sse_data(&summary_chunk),
                chat_sse_data(&summary_done),
                "data: [DONE]\n".to_owned(),
            ],
            inter_event_delay: Duration::ZERO,
        },
    ]
}

/// Render one Chat Completions `data:` SSE frame.
fn chat_sse_data(payload: &serde_json::Value) -> String {
    format!("data: {payload}\n")
}

/// Render a single SSE event block from an `event:` name and a JSON payload.
pub(super) fn sse_event(event: &str, payload: &serde_json::Value) -> String {
    format!("event: {event}\ndata: {payload}\n")
}

/// Confirm that the explicitly provided binary matches the fixture pin.
pub(super) async fn assert_pinned_codex_version(codex_bin: &OsStr) {
    let output = tokio::process::Command::new(codex_bin)
        .arg("--version")
        .env_clear()
        .env("PATH", child_path(codex_bin))
        .output()
        .await
        .expect("PRAXIS_TEST_CODEX_BIN should execute");
    assert!(output.status.success(), "codex --version should succeed");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        format!("codex-cli {CODEX_PINNED_VERSION}"),
        "acceptance fixture and executable pin must match"
    );
}

/// Run Codex with isolated configuration, credentials, input, and workspace.
pub(super) async fn run_codex(codex_bin: &OsStr, options: CodexRunOptions<'_>) -> CodexOutput {
    run_codex_with_client(codex_bin, options, None).await
}

/// Run the same isolated client with an optional synthetic owner value.
pub(super) async fn run_codex_with_client(
    codex_bin: &OsStr,
    options: CodexRunOptions<'_>,
    client_value: Option<&str>,
) -> CodexOutput {
    run_codex_with_config(codex_bin, options, client_value, CodexProfile::Acceptance).await
}

/// Which `config.toml` an isolated Codex child runs with.
#[derive(Clone, Copy)]
pub(super) enum CodexProfile<'a> {
    /// The acceptance profile: the [`CodexRunOptions`] settings plus
    /// `[features]` opt-outs that keep acceptance runs deterministic.
    Acceptance,
    /// Codex's shipped defaults: only the model and the test provider, then
    /// `extra_config` verbatim (for example, an `[mcp_servers.<name>]` table).
    /// Ignores `web_search`, `reasoning_effort`, and `compaction_limits`.
    ShippedDefaults {
        /// TOML appended after the provider table.
        extra_config: &'a str,
    },
}

/// Run the isolated client with the `config.toml` that `profile` selects.
pub(super) async fn run_codex_with_config(
    codex_bin: &OsStr,
    options: CodexRunOptions<'_>,
    client_value: Option<&str>,
    profile: CodexProfile<'_>,
) -> CodexOutput {
    let execution_timeout = options.execution_timeout;
    let tolerate_timeout = options.tolerate_timeout;
    let SpawnedCodex {
        child,
        codex_home: _home,
    } = spawn_codex_with_config(codex_bin, options, client_value, profile);
    let captured = capture_child_output(child, execution_timeout).await;

    let output = CodexOutput {
        status: captured.status,
        stderr: String::from_utf8_lossy(&captured.stderr).into_owned(),
        stdout: String::from_utf8_lossy(&captured.stdout).into_owned(),
        timed_out: captured.timed_out,
    };
    assert!(
        tolerate_timeout || !captured.timed_out,
        "Codex process exceeded {execution_timeout:?} acceptance-test timeout\nstdout:\n{}\nstderr:\n{}",
        output.stdout,
        output.stderr
    );
    output
}

/// A started Codex child and the isolated `CODEX_HOME` it must outlive.
pub(super) struct SpawnedCodex {
    /// Running `codex exec` process with piped output.
    pub(super) child: tokio::process::Child,
    /// Temporary `CODEX_HOME`, removed when dropped.
    pub(super) codex_home: tempfile::TempDir,
}

/// Start an isolated Codex process with an optional synthetic owner value.
#[cfg(all(feature = "store-sqlite", unix))]
pub(super) fn spawn_codex(codex_bin: &OsStr, options: CodexRunOptions<'_>, client_value: Option<&str>) -> SpawnedCodex {
    spawn_codex_with_config(codex_bin, options, client_value, CodexProfile::Acceptance)
}

/// Start an isolated Codex process with the `config.toml` that `profile` selects.
pub(super) fn spawn_codex_with_config(
    codex_bin: &OsStr,
    options: CodexRunOptions<'_>,
    client_value: Option<&str>,
    profile: CodexProfile<'_>,
) -> SpawnedCodex {
    let CodexRunOptions {
        web_search,
        proxy_base_url,
        model,
        working_dir,
        prompt,
        sandbox,
        execution_timeout: _,
        no_proxy,
        netns,
        reasoning_effort,
        tolerate_timeout: _,
        compaction_limits,
        mcp_servers,
    } = options;
    let codex_home = tempfile::tempdir().expect("temporary CODEX_HOME should be created");
    let compaction_keys = compaction_limits.map_or_else(String::new, |limits| {
        format!(
            "model_context_window = {}\nmodel_auto_compact_token_limit = {}\n",
            limits.context_window, limits.auto_compact_token_limit
        )
    });
    let reasoning_key =
        reasoning_effort.map_or_else(String::new, |effort| format!("model_reasoning_effort = \"{effort}\"\n"));
    let mcp_server_keys = mcp_servers
        .iter()
        .map(|server| {
            // The child runs with `approval_policy = "never"`, which refuses an MCP
            // tool call unless the server approves its tools. These servers are local
            // test fixtures that run no user code, so approving them is deliberate.
            format!(
                "\n[mcp_servers.{}]\nurl = \"{}\"\ndefault_tools_approval_mode = \"approve\"\n",
                server.name, server.url
            )
        })
        .collect::<String>();
    let provider = format!(
        r#"[model_providers.praxis]
name = "Praxis test gateway"
base_url = "{proxy_base_url}/v1"
wire_api = "responses"
env_key = "PRAXIS_TEST_API_KEY"
{mcp_server_keys}"#
    );
    let config = match profile {
        CodexProfile::Acceptance => format!(
            r#"model = "{model}"
model_provider = "praxis"
approval_policy = "never"
web_search = "{web_search}"
{compaction_keys}{reasoning_key}
[features]
apps = false
browser_use = false
browser_use_external = false
computer_use = false
goals = false
image_generation = false
multi_agent = false
tool_suggest = false

{provider}"#
        ),
        CodexProfile::ShippedDefaults { extra_config } => {
            format!("model = \"{model}\"\nmodel_provider = \"praxis\"\n\n{provider}{extra_config}")
        },
    };
    std::fs::write(codex_home.path().join("config.toml"), config).expect("test config should be written");

    let mut child = match netns {
        Some(namespace) => {
            let mut command = tokio::process::Command::new(resolve_ip_binary());
            command.arg("netns").arg("exec").arg(namespace).arg(codex_bin);
            command
        },
        None => tokio::process::Command::new(codex_bin),
    };
    child
        .arg("exec")
        .arg("--ephemeral")
        .arg("--strict-config")
        .arg("--skip-git-repo-check")
        .arg("--sandbox")
        .arg(sandbox)
        .arg("--json")
        .arg(prompt)
        .current_dir(working_dir)
        .env_clear()
        .env("CODEX_HOME", codex_home.path())
        .env("HOME", codex_home.path())
        .env("PATH", child_path(codex_bin))
        .env("PRAXIS_TEST_API_KEY", client_value.unwrap_or(TEST_API_KEY))
        .env("RUST_LOG", "error")
        .env("HTTP_PROXY", "http://127.0.0.1:1")
        .env("HTTPS_PROXY", "http://127.0.0.1:1")
        .env("ALL_PROXY", "http://127.0.0.1:1")
        .env("NO_PROXY", no_proxy)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    configure_isolated_process_group(&mut child);
    SpawnedCodex {
        child: child.spawn().expect("pinned Codex should start"),
        codex_home,
    }
}

/// Whether an observed event is the `start_proxy` readiness probe.
///
/// `start_proxy` waits for the listener by sending `GET /`, and the translated
/// chain routes every unmatched path to the selected provider, so the scripted
/// backend reports that probe as an unexpected request before any translated
/// traffic arrives. It is harness noise, not client behavior under test.
fn is_readiness_probe(event: &HttpBackendEvent) -> bool {
    matches!(event, HttpBackendEvent::UnexpectedRequest { method, path } if method == "GET" && path == "/")
}

/// The next provider-facing request, skipping the readiness probe.
async fn next_translated_request(backend: &mut praxis_test_utils::HttpBackendGuard) -> CapturedHttpRequest {
    loop {
        let event = tokio::time::timeout(Duration::from_secs(5), backend.next_event())
            .await
            .expect("provider should receive translated request")
            .expect("backend event channel should remain open");
        if is_readiness_probe(&event) {
            continue;
        }
        let HttpBackendEvent::Request(request) = event else {
            panic!("provider should receive a normal HTTP request, got {event:?}");
        };
        return request;
    }
}

/// Collect and validate provider-facing requests from the translated workflow.
async fn observe_translated_chat_requests(
    backend: &mut praxis_test_utils::HttpBackendGuard,
) -> Vec<CapturedHttpRequest> {
    let mut requests = Vec::new();
    while requests.len() < 2 {
        let event = tokio::time::timeout(Duration::from_secs(10), backend.next_event())
            .await
            .expect("translated provider request should arrive within ten seconds")
            .expect("backend observation channel should remain open");
        if is_readiness_probe(&event) {
            continue;
        }
        match event {
            HttpBackendEvent::Request(request) => {
                assert_eq!(request.method, "POST", "translated provider method should be POST");
                assert_eq!(
                    request.path, "/v1/chat/completions",
                    "translated provider path should be Chat Completions"
                );
                let authorization = request
                    .headers
                    .get_all(http::header::AUTHORIZATION)
                    .iter()
                    .map(|value| value.to_str().expect("provider authorization should be ASCII"))
                    .collect::<Vec<_>>();
                let expected_authorization = format!("Bearer {TEST_PROVIDER_API_KEY}");
                assert_eq!(
                    authorization,
                    vec![expected_authorization.as_str()],
                    "selected provider must receive exactly one replacement credential"
                );
                assert!(
                    !request
                        .body
                        .windows(TEST_API_KEY.len())
                        .any(|window| window == TEST_API_KEY.as_bytes()),
                    "client gateway credential must not leak into the provider body"
                );
                requests.push(request);
            },
            HttpBackendEvent::ScriptExhausted { turn } => panic!("translated workflow exhausted script at {turn}"),
            HttpBackendEvent::RequestTooLarge {
                body_bytes,
                max_body_bytes,
            } => panic!("translated request body {body_bytes} exceeded backend limit {max_body_bytes}"),
            HttpBackendEvent::WebSocketUpgrade { method, path, upgrade } => {
                panic!("translated workflow attempted WebSocket ({upgrade}) on {method} {path}");
            },
            HttpBackendEvent::UnexpectedRequest { method, path } => {
                panic!("translated workflow sent unexpected request: {method} {path}");
            },
        }
    }
    match tokio::time::timeout(Duration::from_millis(250), backend.next_event()).await {
        Err(_) => {},
        Ok(None) => panic!("translated backend observation channel closed unexpectedly"),
        Ok(Some(event)) => panic!("translated workflow emitted an unexpected event after turn two: {event:?}"),
    }
    requests
}

/// Assert the provider sees a correlated Chat tool call followed by its output.
fn assert_translated_tool_turns(requests: &[CapturedHttpRequest]) {
    assert_eq!(
        requests.len(),
        2,
        "coding workflow should use exactly two provider turns"
    );
    let first: serde_json::Value = serde_json::from_slice(&requests[0].body).expect("first Chat body should parse");
    let second: serde_json::Value = serde_json::from_slice(&requests[1].body).expect("second Chat body should parse");
    assert_eq!(first["stream"], true, "first provider turn should request streaming");
    assert_eq!(second["stream"], true, "second provider turn should request streaming");
    assert!(
        first["tools"].as_array().is_some_and(|tools| tools
            .iter()
            .any(|tool| tool.pointer("/function/name") == Some(&serde_json::json!("exec_command")))),
        "Codex exec_command declaration should be translated to a Chat function tool"
    );

    let messages = second["messages"]
        .as_array()
        .expect("second Chat turn should contain messages");
    let assistant_call_index = messages.iter().position(|message| {
        message["tool_calls"]
            .as_array()
            .is_some_and(|calls| calls.iter().any(|call| call["id"] == "call_exec_1"))
    });
    assert!(
        assistant_call_index.is_some(),
        "second turn should preserve the assistant tool call ID"
    );
    let tool_output_index = messages
        .iter()
        .position(|message| message["role"] == "tool" && message["tool_call_id"] == "call_exec_1")
        .expect("second turn should correlate command output with the tool call ID");
    let assistant_call_index = assistant_call_index.expect("assistant call index was checked above");
    assert!(
        assistant_call_index < tool_output_index,
        "assistant tool call must precede its output: call={assistant_call_index}, output={tool_output_index}"
    );
    let tool_output = &messages[tool_output_index];
    assert!(
        tool_output["content"]
            .as_str()
            .is_some_and(|content| content.contains("Process exited with code 0")),
        "provider should receive successful command output after the assistant call"
    );
}

/// Validate the stable terminal summary and usage events from Codex.
///
/// Command execution is proven independently by the workspace verifier and
/// the correlated provider-facing tool output. The pinned client does not
/// consistently include its redundant `command_execution` JSONL item for a
/// successful command with no output.
fn assert_coding_codex_jsonl(stdout: &str) {
    let mut saw_summary = false;
    let mut saw_completed_turn = false;
    let mut saw_usage = false;
    for line in stdout.lines().filter(|line| !line.trim().is_empty()) {
        let event: serde_json::Value = serde_json::from_str(line).expect("Codex --json output should be JSONL");
        let item_type = event.pointer("/item/type").and_then(serde_json::Value::as_str);
        saw_summary |= event["type"] == "item.completed"
            && item_type == Some("agent_message")
            && event.pointer("/item/text").and_then(serde_json::Value::as_str) == Some("TASK_COMPLETE");
        if event["type"] == "turn.completed" {
            saw_completed_turn = true;
            saw_usage |= event
                .pointer("/usage/input_tokens")
                .and_then(serde_json::Value::as_u64)
                .is_some_and(|tokens| tokens > 0)
                && event
                    .pointer("/usage/output_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .is_some_and(|tokens| tokens > 0);
        }
    }
    assert!(
        saw_summary,
        "Codex should report the exact terminal summary; stdout:\n{stdout}"
    );
    assert!(
        saw_completed_turn,
        "Codex should report a completed coding turn; stdout:\n{stdout}"
    );
    assert!(
        saw_usage,
        "Codex should receive nonzero translated usage; stdout:\n{stdout}"
    );
}

/// Validate that live Codex completed its apply_patch file-change lifecycle.
fn codex_turn_has_reasoning_usage(event: &serde_json::Value) -> bool {
    event["type"] == "turn.completed"
        && event
            .pointer("/usage/reasoning_output_tokens")
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|tokens| tokens > 0)
}

fn assert_live_apply_patch_codex_jsonl(stdout: &str, require_reasoning: bool) {
    let mut started_result_file_changes = Vec::new();
    let mut saw_completed_result_file_change = false;
    let mut saw_reasoning_usage = false;
    let mut saw_summary = false;
    let mut saw_completed_turn = false;
    let mut saw_usage = false;

    for line in stdout.lines().filter(|line| !line.trim().is_empty()) {
        let event: serde_json::Value = serde_json::from_str(line).expect("Codex --json output should be JSONL");
        let event_type = event["type"].as_str();
        let item_type = event.pointer("/item/type").and_then(serde_json::Value::as_str);
        let item_id = event
            .pointer("/item/id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();

        saw_reasoning_usage |= codex_turn_has_reasoning_usage(&event);

        if event_type == Some("item.started") && item_type == Some("file_change") && !item_id.is_empty() {
            let adds_result_file = event
                .pointer("/item/changes")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|changes| {
                    changes.iter().any(|change| {
                        change
                            .pointer("/path")
                            .and_then(serde_json::Value::as_str)
                            .is_some_and(|path| path.ends_with("result.txt"))
                            && change.pointer("/kind").and_then(serde_json::Value::as_str) == Some("add")
                    })
                });
            if adds_result_file {
                started_result_file_changes.push(item_id.to_owned());
            }
        }
        if event_type == Some("item.completed")
            && item_type == Some("file_change")
            && event.pointer("/item/status").and_then(serde_json::Value::as_str) == Some("completed")
        {
            let adds_result_file = event
                .pointer("/item/changes")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|changes| {
                    changes.iter().any(|change| {
                        change
                            .pointer("/path")
                            .and_then(serde_json::Value::as_str)
                            .is_some_and(|path| path.ends_with("result.txt"))
                            && change.pointer("/kind").and_then(serde_json::Value::as_str) == Some("add")
                    })
                });
            saw_completed_result_file_change |=
                adds_result_file && started_result_file_changes.iter().any(|started| started == item_id);
        }
        saw_summary |= event_type == Some("item.completed")
            && item_type == Some("agent_message")
            && event
                .pointer("/item/text")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|text| !text.trim().is_empty());
        if event_type == Some("turn.completed") {
            saw_completed_turn = true;
            saw_usage |= event
                .pointer("/usage/input_tokens")
                .and_then(serde_json::Value::as_u64)
                .is_some_and(|tokens| tokens > 0)
                && event
                    .pointer("/usage/output_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .is_some_and(|tokens| tokens > 0);
        }
    }

    assert!(
        saw_completed_result_file_change,
        "Codex must emit a correlated, completed file_change adding result.txt via apply_patch; stdout:\n{stdout}"
    );
    assert!(
        saw_summary,
        "Codex must emit a non-empty terminal summary; stdout:\n{stdout}"
    );
    assert!(
        saw_completed_turn,
        "Codex must report a completed live turn; stdout:\n{stdout}"
    );
    assert!(
        saw_usage,
        "Codex must receive nonzero usage from live vLLM through Praxis; stdout:\n{stdout}"
    );
    assert!(
        !require_reasoning || saw_reasoning_usage,
        "Codex must receive nonzero reasoning tokens from live vLLM through Praxis; stdout:\n{stdout}"
    );
}

#[test]
fn live_apply_patch_codex_jsonl_requires_a_completed_result_file_change() {
    let events = [
        serde_json::json!({
            "type": "item.started",
            "item": {
                "id": "item_1",
                "type": "file_change",
                "status": "in_progress",
                "changes": [{"path": "/tmp/result.txt", "kind": "add"}]
            }
        }),
        serde_json::json!({
            "type": "item.completed",
            "item": {
                "id": "item_1",
                "type": "file_change",
                "status": "completed",
                "changes": [{"path": "/tmp/result.txt", "kind": "add"}]
            }
        }),
        serde_json::json!({
            "type": "item.completed",
            "item": {"id": "item_2", "type": "agent_message", "text": "Done."}
        }),
        serde_json::json!({
            "type": "turn.completed",
            "usage": {"input_tokens": 1, "output_tokens": 1}
        }),
    ];
    let stdout = events
        .iter()
        .map(serde_json::Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");

    assert_live_apply_patch_codex_jsonl(&stdout, false);

    let without_reasoning = std::panic::catch_unwind(|| assert_live_apply_patch_codex_jsonl(&stdout, true));
    assert!(
        without_reasoning.is_err(),
        "strict mode must not accept missing reasoning usage"
    );

    let nonterminal_reasoning =
        format!("{stdout}\n{{\"type\":\"item.completed\",\"usage\":{{\"reasoning_output_tokens\":5}}}}");
    assert!(std::panic::catch_unwind(|| assert_live_apply_patch_codex_jsonl(&nonterminal_reasoning, true)).is_err());
    let with_reasoning = stdout.replace(
        "\"output_tokens\":1",
        "\"output_tokens\":1,\"reasoning_output_tokens\":5",
    );
    assert_live_apply_patch_codex_jsonl(&with_reasoning, true);
}

#[test]
fn candidate_compaction_never_uses_qwen_xfail() {
    assert!(allows_compaction_xfail("qwen3-8b", false));
    assert!(!allows_compaction_xfail("qwen3-8b", true));
    assert!(!allows_compaction_xfail("qwen3-8b-candidate", false));
}

#[test]
fn candidate_web_search_never_uses_qwen_xfail() {
    assert!(allows_web_search_xfail("qwen3-8b", false));
    assert!(!allows_web_search_xfail("qwen3-8b", true));
    assert!(!allows_web_search_xfail("gpt-oss-120b", false));
}

/// Validate the compaction run's JSONL.
///
/// Pinned Codex (verified 0.144.1 through 0.167.0) emits exactly one
/// `turn.completed` for the whole submitted prompt (covering every tool
/// round), so accepted-turn growth is
/// proven by counting correlated successful `command_execution` items, not
/// `turn.completed` events.
///
/// Marker retention across compaction is proven structurally: the marker lives
/// only in `secret.txt`, which step 1 reads and deletes. This check asserts the
/// marker source is read exactly once, before the result write, with
/// `min_chapters_before_write` ballast chapter reads in between (the growth that
/// trips compaction) — so a lost marker cannot be laundered back by a
/// post-compaction reread. Passing the full `CODEX_COMPACTION_BALLAST_CHAPTERS`
/// count forces ALL ballast (well past the 8000-token trigger) to precede the
/// write, so a write-before-compaction trace cannot pass. The definite
/// compaction signal itself is the client->upstream wire evidence asserted by
/// [`HttpTransportObserver::assert_compaction_traversed_praxis`]. Finally, the
/// required `./verify.sh` must run successfully after the write, so the client
/// actually exercises its own result check.
/// Returns every `chapter_<digits>` label mentioned in a command, so re-reading
/// one file cannot masquerade as reading many distinct chapters.
fn chapter_labels(command: &str) -> Vec<&str> {
    const NEEDLE: &str = "chapter_";
    let bytes = command.as_bytes();
    let mut labels = Vec::new();
    for (start, _) in command.match_indices(NEEDLE) {
        let mut end = start + NEEDLE.len();
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        if end > start + NEEDLE.len()
            && let Some(label) = command.get(start..end)
        {
            labels.push(label);
        }
    }
    labels
}

/// Unwraps a single `<shell> -c/-lc '<inner>'` layer and returns the command
/// Codex actually executed. Pinned Codex (verified 0.144.1 through 0.167.0)
/// records shell-wrapped invocations such as `/bin/bash -lc './verify.sh'`;
/// the unit fixtures use the
/// bare form. Only one quoting layer is stripped, which is all Codex adds.
fn unwrap_shell_command(command: &str) -> &str {
    let trimmed = command.trim();
    for flag in [" -lc ", " -c "] {
        if let Some((_, rest)) = trimmed.split_once(flag) {
            let rest = rest.trim();
            let unquoted = rest
                .strip_prefix('\'')
                .and_then(|inner| inner.strip_suffix('\''))
                .or_else(|| rest.strip_prefix('"').and_then(|inner| inner.strip_suffix('"')))
                .unwrap_or(rest);
            return unquoted.trim();
        }
    }
    trimmed
}

/// If `command` is exactly `cat <chapter_NN.txt>` — a bare read whose contents
/// reach stdout and are therefore fed back as accepted context — returns that
/// chapter's label.
///
/// The exact two-token shape is required on purpose. `echo chapter_01.txt` reads
/// nothing; `cat chapter_01.txt >/dev/null` (or any `>`, pipe, or extra argument)
/// discards or reshapes the output so it never enters context; `cat a b c` folds
/// many files into one turn. None of those grow accepted context toward the
/// compaction trigger, so none count.
///
/// The file token must be EXACTLY `<label>.txt` (an optional `./` prefix aside).
/// Whitespace splitting alone is not enough: `cat chapter_01.txt>/dev/null` has no
/// space before the redirect, so it splits into just two tokens, yet the glued
/// `>/dev/null` discards the output. Requiring the token to equal the bare chapter
/// filename rejects any suffix glued on without a space.
fn single_chapter_cat_read(command: &str) -> Option<&str> {
    if let [cat, file] = command.split_whitespace().collect::<Vec<_>>().as_slice()
        && *cat == "cat"
        && let [only] = chapter_labels(file).as_slice()
    {
        let bare = file.strip_prefix("./").unwrap_or(file);
        // `bare` starts with `only` and the only remaining characters are `.txt`.
        if bare.len() == only.len() + 4 && bare.starts_with(only) && bare.ends_with(".txt") {
            return Some(only);
        }
    }
    None
}

/// Whether a command (already shell-unwrapped) writes into `result.txt` via an
/// output redirect — e.g. `printf '%s' '<TOKEN>' > result.txt` (the mandated form),
/// `cat secret.txt > result.txt` (a copy of the re-read source), or a redirect into
/// `./result.txt`. A write whose first redirect target is a different file (such as
/// `printf ... > scratch.txt && cat result.txt`) is not a result write, and a mere
/// read of `result.txt` (no `>`) is not a write. The written bytes are checked for
/// correctness separately by verify.sh and the workspace hash, so only the
/// destination matters here.
fn writes_result_file(command: &str) -> bool {
    command.split('>').skip(1).any(|segment| {
        segment
            .split_whitespace()
            .next()
            .is_some_and(|target| target.trim_start_matches("./") == "result.txt")
    })
}

/// Counts DISTINCT ballast chapters actually READ strictly between `after` and
/// `before`, counting only genuine one-file-per-turn `cat` reads (see
/// [`single_chapter_cat_read`]) whose command also succeeded.
fn distinct_chapter_reads(commands: &[(String, bool)], after: usize, before: usize) -> usize {
    let mut seen = std::collections::HashSet::new();
    for (index, (command, ok)) in commands.iter().enumerate() {
        if index <= after || index >= before || !ok {
            continue;
        }
        if let Some(label) = single_chapter_cat_read(unwrap_shell_command(command)) {
            seen.insert(label);
        }
    }
    seen.len()
}

fn assert_live_compaction_codex_jsonl(stdout: &str, min_chapters_before_write: usize) {
    let mut started_commands = Vec::new();
    // Completed command_executions in completion order: (command, correlated-success).
    let mut completed_commands: Vec<(String, bool)> = Vec::new();
    let mut saw_summary = false;
    let mut saw_completed_turn = false;
    let mut saw_usage = false;

    for line in stdout.lines().filter(|line| !line.trim().is_empty()) {
        let event: serde_json::Value = serde_json::from_str(line).expect("Codex --json output should be JSONL");
        let event_type = event["type"].as_str();
        let item_type = event.pointer("/item/type").and_then(serde_json::Value::as_str);
        let item_id = event
            .pointer("/item/id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();

        if event_type == Some("item.started") && item_type == Some("command_execution") && !item_id.is_empty() {
            started_commands.push(item_id.to_owned());
        }
        if event_type == Some("item.completed") && item_type == Some("command_execution") {
            let command = event
                .pointer("/item/command")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let exit_code = event.pointer("/item/exit_code").and_then(serde_json::Value::as_i64);
            let correlated = !command.is_empty()
                && exit_code == Some(0)
                && started_commands.iter().any(|started| started == item_id);
            completed_commands.push((command.to_owned(), correlated));
        }
        saw_summary |= event_type == Some("item.completed")
            && item_type == Some("agent_message")
            && event
                .pointer("/item/text")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|text| !text.trim().is_empty());
        if event_type == Some("turn.completed") {
            saw_completed_turn = true;
            saw_usage |= event
                .pointer("/usage/input_tokens")
                .and_then(serde_json::Value::as_u64)
                .is_some_and(|tokens| tokens > 0)
                && event
                    .pointer("/usage/output_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .is_some_and(|tokens| tokens > 0);
        }
    }

    // Multiple accepted agent rounds (not one oversized rejected request).
    let successful_commands = completed_commands.iter().filter(|(_, ok)| *ok).count();
    assert!(
        successful_commands >= 2,
        "compaction workflow should run multiple accepted command turns so context grows past the limit, saw {successful_commands}; stdout:\n{stdout}"
    );

    // The marker source must be read at least once to acquire the token. The marker
    // is high-entropy and lives only in secret.txt, so the task cannot guess it: it
    // reads the source, grows context past the limit, and (after its own compaction)
    // re-reads the source to recover the token for the final write. Re-reads are
    // expected and allowed — the proof that work crossed compaction is the wire
    // ordering below, not a "read exactly once" guard.
    let secret_index = completed_commands
        .iter()
        .position(|(command, _)| command.contains("secret.txt"))
        .unwrap_or_else(|| {
            panic!("Codex must read the marker source (secret.txt) to acquire the token; stdout:\n{stdout}")
        });

    // The marker is written into result.txt, only after it was first acquired. Any
    // write that populates result.txt is accepted (a `printf` of the token or a copy
    // of the re-read source); correctness of the written bytes is enforced
    // separately by verify.sh and the workspace hash. That the write FOLLOWS the
    // client's own compaction is proven on the wire by the transport observer
    // (result.txt still empty when the summarization request crossed).
    let write_index = completed_commands
        .iter()
        .position(|(command, ok)| *ok && writes_result_file(unwrap_shell_command(command)))
        .unwrap_or_else(|| {
            panic!("Codex must write the marker into result.txt (e.g. `printf ... > result.txt`); stdout:\n{stdout}")
        });
    assert!(
        secret_index < write_index,
        "Codex must acquire the marker before writing it back; stdout:\n{stdout}"
    );

    // Context growth must happen AFTER acquiring the marker and BEFORE writing it
    // back. We count DISTINCT ballast chapters (chapter_NN) read in that window,
    // not raw chapter-mentioning commands: re-reading one small file N times (e.g.
    // `cat chapter_01.txt` x10) mentions "chapter_" N times but accumulates almost
    // no tokens and would not trip compaction. Requiring the FULL distinct set
    // means the whole >8000-token accumulation — and therefore the wire-confirmed
    // inline compaction it triggers — necessarily precedes the write.
    let distinct_chapters_before_write = distinct_chapter_reads(&completed_commands, secret_index, write_index);
    assert!(
        distinct_chapters_before_write >= min_chapters_before_write,
        "all {min_chapters_before_write} DISTINCT ballast chapters must be read between acquiring the marker and writing it, so the >8000-token accumulation (hence compaction) precedes the write; saw {distinct_chapters_before_write} distinct; stdout:\n{stdout}"
    );
    let growth_reads_at_or_after_write = completed_commands
        .iter()
        .enumerate()
        .filter(|(index, (command, _))| *index >= write_index && command.contains("chapter_"))
        .count();
    assert!(
        growth_reads_at_or_after_write == 0,
        "all ballast growth must precede the write so compaction cannot be deferred past it, saw {growth_reads_at_or_after_write} chapter read(s) at/after the write; stdout:\n{stdout}"
    );

    // The required verifier must actually be EXECUTED, successfully, after the
    // write. Matching `contains("verify.sh")` would accept `cat verify.sh`, so
    // require the executed command to START with `./verify.sh` — but unwrap the
    // `/bin/bash -lc '...'` layer Codex records first, so a real wrapped run is
    // accepted while reading the script is not. A client-writable
    // `.verification-ran` marker cannot stand in for it: the JSONL records the
    // real command and its exit code.
    let verify_index = completed_commands
        .iter()
        .position(|(command, ok)| *ok && unwrap_shell_command(command).starts_with("./verify.sh"))
        .unwrap_or_else(|| {
            panic!("Codex must EXECUTE ./verify.sh successfully after writing the result; stdout:\n{stdout}")
        });
    assert!(
        write_index < verify_index,
        "./verify.sh must run after the result write so it checks the written marker; stdout:\n{stdout}"
    );

    assert!(
        saw_summary,
        "Codex must emit a non-empty terminal summary; stdout:\n{stdout}"
    );
    assert!(
        saw_completed_turn,
        "Codex must report a completed live turn; stdout:\n{stdout}"
    );
    assert!(
        saw_usage,
        "Codex must receive nonzero usage from live vLLM through Praxis; stdout:\n{stdout}"
    );
}

/// Put a child in its own process group so timeout cleanup includes descendants.
#[cfg(unix)]
fn configure_isolated_process_group(command: &mut tokio::process::Command) {
    use std::os::unix::process::CommandExt as _;

    command.as_std_mut().process_group(0);
}

/// Preserve the cross-platform direct-child behavior where process groups are unavailable.
#[cfg(not(unix))]
fn configure_isolated_process_group(_command: &mut tokio::process::Command) {}

/// Wait for a child, terminate its process group on timeout, and collect both pipes.
pub(super) async fn capture_child_output(
    mut child: tokio::process::Child,
    execution_timeout: Duration,
) -> CapturedChildOutput {
    let process_group_id = child.id();
    let mut stdout = child.stdout.take().expect("stdout should be piped");
    let mut stderr = child.stderr.take().expect("stderr should be piped");
    let mut stdout_task = tokio::spawn(async move { read_bounded_pipe(&mut stdout).await });
    let mut stderr_task = tokio::spawn(async move { read_bounded_pipe(&mut stderr).await });

    let (status, timed_out) = if let Ok(result) = tokio::time::timeout(execution_timeout, child.wait()).await {
        (result.expect("Codex process should be waitable"), false)
    } else {
        terminate_process_group(process_group_id, &mut child);
        let status = tokio::time::timeout(CHILD_CLEANUP_TIMEOUT, child.wait())
            .await
            .expect("killed child should be reaped within the cleanup timeout")
            .expect("killed child should be waitable");
        (status, true)
    };

    let stdout = collect_pipe(&mut stdout_task, process_group_id, "stdout").await;
    let stderr = collect_pipe(&mut stderr_task, process_group_id, "stderr").await;
    CapturedChildOutput {
        status,
        stderr,
        stdout,
        timed_out,
    }
}

/// Drain a child pipe while retaining only a bounded diagnostic prefix.
async fn read_bounded_pipe<R>(reader: &mut R) -> Vec<u8>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut retained = Vec::with_capacity(MAX_CHILD_OUTPUT_BYTES);
    let mut chunk = [0_u8; 1024];
    loop {
        let read = reader
            .read(&mut chunk)
            .await
            .expect("child output pipe should be readable");
        if read == 0 {
            return retained;
        }
        let keep = read.min(MAX_CHILD_OUTPUT_BYTES.saturating_sub(retained.len()));
        retained.extend_from_slice(&chunk[..keep]);
    }
}

/// Terminate an isolated child process group, falling back to the direct child.
fn terminate_process_group(process_group_id: Option<u32>, child: &mut tokio::process::Child) {
    #[cfg(unix)]
    if let Some(id) = process_group_id {
        let id = i32::try_from(id).expect("child PID should fit in i32");
        match kill(Pid::from_raw(-id), Signal::SIGKILL) {
            Ok(()) | Err(Errno::ESRCH) => return,
            Err(error) => panic!("timed-out child process group should be killable: {error}"),
        }
    }

    child.start_kill().expect("timed-out child process should be killable");
}

/// Collect one pipe within a bound, killing inherited descendants if necessary.
async fn collect_pipe(
    task: &mut tokio::task::JoinHandle<Vec<u8>>,
    process_group_id: Option<u32>,
    name: &str,
) -> Vec<u8> {
    if let Ok(result) = tokio::time::timeout(CHILD_CLEANUP_TIMEOUT, &mut *task).await {
        return result.unwrap_or_else(|error| panic!("{name} reader should finish: {error}"));
    }

    #[cfg(unix)]
    if let Some(id) = process_group_id {
        let id = i32::try_from(id).expect("child PID should fit in i32");
        match kill(Pid::from_raw(-id), Signal::SIGKILL) {
            Ok(()) | Err(Errno::ESRCH) => {},
            Err(error) => panic!("descendant process group holding {name} should be killable: {error}"),
        }
    }

    let result = tokio::time::timeout(CHILD_CLEANUP_TIMEOUT, &mut *task).await;
    let Ok(result) = result else {
        task.abort();
        panic!("{name} reader exceeded the cleanup timeout")
    };
    result.unwrap_or_else(|error| panic!("{name} reader should finish: {error}"))
}

/// Drain queued observations and assert that every accepted request is a
/// `POST /v1/responses` carrying the synthetic credential.
pub(super) async fn observe_codex_requests(
    backend: &mut praxis_test_utils::HttpBackendGuard,
) -> Vec<CapturedHttpRequest> {
    let mut requests = Vec::new();
    let first_timeout = Duration::from_secs(10);
    let followup_timeout = Duration::from_secs(5);
    let mut wait = first_timeout;

    loop {
        let event = match tokio::time::timeout(wait, backend.next_event()).await {
            Ok(Some(event)) => event,
            Ok(None) => panic!("backend observation channel should remain open"),
            Err(_) if requests.is_empty() => panic!("backend did not observe a Codex request within ten seconds"),
            Err(_) => return requests,
        };
        match event {
            HttpBackendEvent::Request(request) => {
                assert_eq!(
                    request.method, "POST",
                    "Codex should only POST to the Responses endpoint; got {request:?}"
                );
                assert!(
                    request.path.starts_with("/v1/responses"),
                    "Codex request should target /v1/responses; got path {}",
                    request.path
                );
                assert_eq!(
                    request
                        .headers
                        .get(http::header::AUTHORIZATION)
                        .map(|v| v.to_str().unwrap_or("")),
                    Some(format!("Bearer {TEST_API_KEY}").as_str()),
                    "synthetic provider credential should reach the backend"
                );
                assert_eq!(
                    request
                        .headers
                        .get(http::header::CONTENT_TYPE)
                        .map(|v| v.to_str().unwrap_or("")),
                    Some("application/json"),
                    "Codex HTTP request should declare application/json"
                );
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body).expect("native Responses request should be JSON");
                assert_eq!(
                    body["stream"], true,
                    "native request should preserve Responses streaming"
                );
                assert!(
                    body.get("input").is_some(),
                    "native request should retain Responses input"
                );
                assert!(
                    body.get("messages").is_none(),
                    "native passthrough must not transform the request into Chat Completions"
                );
                requests.push(request);
                wait = followup_timeout;
            },
            HttpBackendEvent::ScriptExhausted { turn } => {
                panic!("Codex exhausted the scripted HTTP backend at turn {turn}");
            },
            HttpBackendEvent::RequestTooLarge {
                body_bytes,
                max_body_bytes,
            } => panic!("Codex request body {body_bytes} exceeded backend limit {max_body_bytes}"),
            HttpBackendEvent::WebSocketUpgrade { method, path, upgrade } => {
                panic!("Codex attempted a WebSocket upgrade ({upgrade}) on {method} {path}");
            },
            HttpBackendEvent::UnexpectedRequest { method, path } => {
                panic!("Codex attempted unexpected HTTP request: {method} {path}");
            },
        }
        if requests.len() >= 12 {
            // Cap the loop so an unexpectedly chatty Codex cannot run forever.
            return requests;
        }
    }
}

/// Drain queued observations and reject any `WebSocketUpgrade` event.
async fn assert_no_websocket_upgrades(backend: &mut praxis_test_utils::HttpBackendGuard) {
    while let Ok(Some(event)) = tokio::time::timeout(Duration::from_millis(100), backend.next_event()).await {
        if let HttpBackendEvent::WebSocketUpgrade { method, path, upgrade } = event {
            panic!("Codex attempted a WebSocket upgrade ({upgrade}) on {method} {path}");
        }
        if let HttpBackendEvent::ScriptExhausted { turn } = event {
            panic!("Codex exhausted the scripted HTTP backend at turn {turn}");
        }
    }
}

/// Drain queued observations and reject any non-`POST` request to a
/// non-`/v1/responses*` path.
async fn assert_no_unexpected_methods(backend: &mut praxis_test_utils::HttpBackendGuard) {
    while let Ok(Some(event)) = tokio::time::timeout(Duration::from_millis(100), backend.next_event()).await {
        if let HttpBackendEvent::UnexpectedRequest { method, path } = event {
            panic!("Codex attempted unexpected HTTP request: {method} {path}");
        }
        if let HttpBackendEvent::ScriptExhausted { turn } = event {
            panic!("Codex exhausted the scripted HTTP backend at turn {turn}");
        }
    }
}

/// Validate the completed output and ensure Codex attempted no tool.
pub(super) fn assert_codex_jsonl(stdout: &str) {
    let mut saw_reasoning = false;
    let mut saw_final_message = false;
    let mut saw_completed_turn = false;
    for line in stdout.lines().filter(|line| !line.trim().is_empty()) {
        let event: serde_json::Value = serde_json::from_str(line).expect("Codex --json output should be JSONL");
        let item_type = event.pointer("/item/type").and_then(serde_json::Value::as_str);
        assert!(
            item_type.is_none_or(|kind| !TOOL_ITEM_TYPES.contains(&kind)),
            "Codex attempted a tool: {event}"
        );
        saw_reasoning |= event["type"] == "item.completed"
            && item_type == Some("reasoning")
            && event["item"]["text"] == HTTP_REASONING_MARKER;
        if item_type == Some("agent_message") {
            assert!(
                !event["item"]["text"]
                    .as_str()
                    .is_some_and(|text| text.contains(HTTP_REASONING_MARKER)),
                "reasoning appeared in a Codex agent message: {event}"
            );
        }
        saw_final_message |= event["type"] == "item.completed"
            && item_type == Some("agent_message")
            && event.pointer("/item/text").and_then(serde_json::Value::as_str) == Some("PONG");
        saw_completed_turn |= event["type"] == "turn.completed";
    }
    assert!(
        saw_reasoning,
        "Codex should report the scripted reasoning as a reasoning item"
    );
    assert!(
        saw_final_message,
        "Codex should complete an agent message whose exact text is PONG"
    );
    assert!(saw_completed_turn, "Codex should report a completed turn");
}
