// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Pinned Claude Code startup and editing with the shipped defaults.
//!
//! Upstream issue: <https://github.com/praxis-proxy/ai/issues/2304>
//!
//! Every other Claude Code scenario narrows the client with `--tools` and
//! `--strict-mcp-config`. These runs pass neither, nor `--mcp-config`: the
//! pinned CLI starts with its own tool inventory and MCP configuration and
//! talks to each shipped Claude Code example, patched only for ports and
//! secrets:
//!
//! ```text
//! native      Claude Code ─► Praxis (messages-native-vllm.yaml)  ─► scripted /v1/messages
//! translated  Claude Code ─► Praxis (messages-to-openai-vllm.yaml) ─► scripted /v1/chat/completions
//! ```
//!
//! A scripted backend stands in for the model, so these scenarios qualify the
//! client and gateway contract, not a model. The first request is compared
//! with `[claude_code.defaults]` in the pin manifest, so a client bump that
//! changes the default inventory or beta values fails here until re-captured.

use std::{path::Path, process::Stdio, time::Duration};

use praxis_core::config::Config;
use praxis_test_utils::{
    CapturedChildOutput, CapturedRequest, StatefulCapturingBackend, capture_child_output,
    configure_isolated_process_group, example_config_path, free_port, patch_yaml, start_proxy,
};
use serde_json::{Value, json};

use super::{
    claude_code::{PIN_MANIFEST, claude_bin},
    opencode::{fixture_path, gateway_credential, gateway_password},
};

/// The client's Anthropic API key. The gateway must strip it before the backend.
const CLIENT_API_KEY: &str = "sk-claude-defaults-client-key-do-not-forward";

/// The client's bearer token for the `ANTHROPIC_AUTH_TOKEN` form.
const CLIENT_AUTH_TOKEN: &str = "claude-defaults-client-bearer-do-not-forward";

/// Upper bound for one client run against the scripted backend.
const CLIENT_TIMEOUT: Duration = Duration::from_secs(90);

/// Text that opens the first request's deferred-tools reminder.
const DEFERRED_TOOLS_MARKER: &str = "The following deferred tools are now available via ToolSearch.";

/// A shipped Claude Code route.
#[derive(Clone, Copy, Debug)]
enum Route {
    /// `messages-native-vllm.yaml`: Anthropic Messages forwarded unchanged.
    Native,
    /// `messages-to-openai-vllm.yaml`: Messages translated to Chat Completions.
    Translated,
}

impl Route {
    /// Both shipped routes.
    const ALL: [Self; 2] = [Self::Native, Self::Translated];

    /// The shipped example config this route runs.
    const fn example(self) -> &'static str {
        match self {
            Self::Native => "anthropic/messages-native-vllm.yaml",
            Self::Translated => "anthropic/messages-to-openai-vllm.yaml",
        }
    }

    /// The path and query the backend receives for a client `POST /v1/messages?beta=true`.
    const fn backend_uri(self) -> &'static str {
        match self {
            Self::Native => "/v1/messages?beta=true",
            Self::Translated => "/v1/chat/completions?beta=true",
        }
    }

    /// One scripted assistant turn that calls `name` with `input`.
    fn tool_use(self, id: &str, name: &str, input: &Value) -> (u16, String) {
        let body = match self {
            Self::Native => anthropic_sse(
                &json!({"type": "tool_use", "id": id, "name": name, "input": {}}),
                &json!({"type": "input_json_delta", "partial_json": input.to_string()}),
                "tool_use",
            ),
            Self::Translated => chat_sse(
                &json!({"role": "assistant", "tool_calls": [{"index": 0, "id": id, "type": "function", "function": {"name": name, "arguments": input.to_string()}}]}),
                "tool_calls",
            ),
        };
        (200, body)
    }

    /// One scripted assistant text turn.
    fn text(self, text: &str) -> (u16, String) {
        let body = match self {
            Self::Native => anthropic_sse(
                &json!({"type": "text", "text": ""}),
                &json!({"type": "text_delta", "text": text}),
                "end_turn",
            ),
            Self::Translated => chat_sse(&json!({"role": "assistant", "content": text}), "stop"),
        };
        (200, body)
    }
}

/// The credential form the client uses for its own Anthropic credential.
#[derive(Clone, Copy, Debug)]
enum Credential {
    /// `ANTHROPIC_API_KEY`, sent as `x-api-key`.
    ApiKey,
    /// `ANTHROPIC_AUTH_TOKEN`, sent as `Authorization: Bearer`.
    Bearer,
}

// -----------------------------------------------------------------------------
// Pin manifest
// -----------------------------------------------------------------------------

#[test]
fn defaults_pin_lists_are_disjoint_and_complete() {
    let tools = defaults_list("tools");
    let deferred = defaults_list("deferred_tools");
    let betas = defaults_list("anthropic_beta");
    assert!(
        tools.iter().any(|tool| tool == "ToolSearch") && tools.iter().any(|tool| tool == "DeferredToolPlaceholder"),
        "the pinned default inventory loads deferred tools through ToolSearch: {tools:?}"
    );
    assert!(
        deferred.iter().all(|tool| !tools.contains(tool)),
        "a deferred tool is named only in the reminder, never declared: {deferred:?}"
    );
    assert!(!betas.is_empty(), "the client always sends anthropic-beta");
    assert_eq!(defaults_scalar("anthropic_version"), "2023-06-01");
}

/// The string array `key` from `[claude_code.defaults]`.
///
/// The test crate has no TOML parser; the manifest keeps these arrays one
/// quoted value per line, which this scan reads.
fn defaults_list(key: &str) -> Vec<String> {
    let section = defaults_section();
    let start = format!("{key} = [");
    let body = section
        .split_once(&start)
        .unwrap_or_else(|| panic!("[claude_code.defaults] should declare {key}"))
        .1;
    let body = body.split_once(']').expect("the array should close").0;
    body.lines()
        .map(str::trim)
        .filter(|line| line.starts_with('"'))
        .map(|line| line.trim_end_matches(',').trim_matches('"').to_owned())
        .collect()
}

/// The scalar `key` from `[claude_code.defaults]`.
fn defaults_scalar(key: &str) -> String {
    let needle = format!("{key} = ");
    defaults_section()
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix(&needle)
                .map(|value| value.trim_matches('"').to_owned())
        })
        .unwrap_or_else(|| panic!("[claude_code.defaults] should declare {key}"))
}

/// The text of `[claude_code.defaults]`, up to the next table header.
fn defaults_section() -> String {
    let manifest = std::fs::read_to_string(fixture_path(PIN_MANIFEST)).expect("pin manifest should be readable");
    let (_, rest) = manifest
        .split_once("\n[claude_code.defaults]\n")
        .expect("pin manifest should declare [claude_code.defaults]");
    rest.split("\n[").next().unwrap_or_default().to_owned()
}

// -----------------------------------------------------------------------------
// Scenarios
// -----------------------------------------------------------------------------

/// Start with the default inventory and edit a file on both shipped routes.
///
/// The client authenticates the documented way: its Anthropic key as
/// `x-api-key` and the gateway credential as `Authorization: Basic` through
/// `ANTHROPIC_CUSTOM_HEADERS`. Each route must:
///
/// - forward the client's first request with the pinned tool inventory, deferred-tool reminder, and beta values, and no
///   MCP tools;
/// - strip both client credentials and inject only the backend token;
/// - carry the Read and Edit results back so the client finishes the edit.
#[tokio::test]
async fn pinned_claude_code_edits_with_shipped_defaults_on_both_routes() {
    let Some(bin) = claude_bin() else {
        return;
    };
    let tools = defaults_list("tools");
    let deferred = defaults_list("deferred_tools");
    let betas = defaults_list("anthropic_beta").join(",");

    for route in Route::ALL {
        let workspace = Workspace::new();
        let target = workspace.file("notes.txt", "status: PLACEHOLDER\n");
        let backend = StatefulCapturingBackend::new(vec![
            route.tool_use("toolu_read", "Read", &json!({"file_path": target})),
            route.tool_use(
                "toolu_edit",
                "Edit",
                &json!({"file_path": target, "old_string": "PLACEHOLDER", "new_string": "EDITED"}),
            ),
            route.text("Updated notes.txt."),
        ])
        .start_with_shutdown();
        let proxy = start_proxy(&gateway_config(route, backend.port()));

        let output = run_client(
            &bin,
            &workspace,
            proxy.addr(),
            Credential::ApiKey,
            "Set the status in notes.txt to EDITED.",
        )
        .await;
        let context = describe(route, &output);
        let result = client_result(&output, &context);
        assert!(output.status.success(), "the client must exit 0: {context}");
        assert_eq!(result["is_error"], false, "{context}");
        assert_eq!(result["result"], "Updated notes.txt.", "{context}");
        assert_eq!(
            workspace.read("notes.txt"),
            "status: EDITED\n",
            "the client must apply the Edit: {context}"
        );

        let posts = backend.requests();
        assert_eq!(
            posts.len(),
            3,
            "one backend request per scripted turn, and nothing else: {context}"
        );
        for post in &posts {
            assert_eq!(post.method, "POST", "{context}");
            assert_eq!(post.uri, route.backend_uri(), "{context}");
            assert_gateway_credentials(route, post, &betas, &context);
        }

        let first = body(&posts[0]);
        assert_eq!(
            declared_tools(route, &first),
            tools,
            "the first request must declare the pinned default inventory: {context}"
        );
        assert_eq!(
            reminder_tools(&first),
            deferred,
            "the first request must name the pinned deferred tools: {context}"
        );
        match route {
            Route::Native => assert_eq!(
                tool_named(route, &first, "DeferredToolPlaceholder")["defer_loading"],
                true,
                "native forwards the deferred-loading marker unchanged: {context}"
            ),
            Route::Translated => assert!(
                first["tools"]
                    .as_array()
                    .is_some_and(|tools| tools.iter().all(|tool| tool["function"].get("defer_loading").is_none())),
                "translation drops the deferred-loading marker: {context}"
            ),
        }

        let read_result = tool_result(route, &body(&posts[1]), "toolu_read");
        assert!(
            read_result.contains("PLACEHOLDER"),
            "the Read result must reach the backend: {context}"
        );
        let edit_result = tool_result(route, &body(&posts[2]), "toolu_edit");
        assert!(
            edit_result.contains("notes.txt") && !edit_result.contains("tool_use_error"),
            "the successful Edit result must reach the backend: {context}"
        );
    }
}

/// The bearer credential form cannot pass either shipped gateway.
///
/// With `ANTHROPIC_AUTH_TOKEN` set, the pinned client sends its own
/// `Authorization: Bearer` header in place of the `Authorization: Basic`
/// gateway credential from `ANTHROPIC_CUSTOM_HEADERS`, so `basic_auth` refuses
/// the request. Retries are disabled to keep the run short; by default the
/// client retries the 401 ten times with backoff before failing.
#[tokio::test]
async fn pinned_claude_code_bearer_credential_is_refused_by_shipped_gateways() {
    let Some(bin) = claude_bin() else {
        return;
    };

    for route in Route::ALL {
        let workspace = Workspace::new();
        workspace.file("notes.txt", "status: PLACEHOLDER\n");
        let backend = StatefulCapturingBackend::new(vec![route.text("unreachable")]).start_with_shutdown();
        let proxy = start_proxy(&gateway_config(route, backend.port()));

        let output = run_client(
            &bin,
            &workspace,
            proxy.addr(),
            Credential::Bearer,
            "Set the status in notes.txt to EDITED.",
        )
        .await;
        let context = describe(route, &output);
        let result = client_result(&output, &context);
        assert!(!output.status.success(), "the client must fail: {context}");
        assert_eq!(result["is_error"], true, "{context}");
        assert_eq!(
            result["api_error_status"], 401,
            "the gateway must refuse the bearer form: {context}"
        );
        assert!(
            backend.requests().is_empty(),
            "a refused request must not reach the backend: {context}"
        );
        assert_eq!(workspace.read("notes.txt"), "status: PLACEHOLDER\n", "{context}");
    }
}

/// Unknown and deferred tools on both shipped routes (issue #1697).
///
/// The scripted model first calls a tool that is not in the inventory, then
/// loads the deferred `CronList` through `ToolSearch` and calls it:
///
/// - The client itself answers the unknown tool with `No such tool available` and continues. Praxis forwards that error
///   result like any other.
/// - Native forwards the `tool_reference` result and the newly loaded `CronList` declaration unchanged.
/// - On the translated route the client stops using tool search after the first response. It replaces the reference
///   with a text note, drops `ToolSearch`, and declares every deferred tool in full, so `CronList` stays callable.
#[tokio::test]
async fn pinned_claude_code_handles_unknown_and_deferred_tools_on_both_routes() {
    let Some(bin) = claude_bin() else {
        return;
    };
    let deferred = defaults_list("deferred_tools");

    for route in Route::ALL {
        let workspace = Workspace::new();
        let backend = StatefulCapturingBackend::new(vec![
            route.tool_use("toolu_unknown", "ScheduledTask", &json!({"cron": "0 9 * * *"})),
            route.tool_use("toolu_search", "ToolSearch", &json!({"query": "select:CronList"})),
            route.tool_use("toolu_cron", "CronList", &json!({})),
            route.text("No jobs are scheduled."),
        ])
        .start_with_shutdown();
        let proxy = start_proxy(&gateway_config(route, backend.port()));

        let output = run_client(
            &bin,
            &workspace,
            proxy.addr(),
            Credential::ApiKey,
            "List my scheduled jobs.",
        )
        .await;
        let context = describe(route, &output);
        let result = client_result(&output, &context);
        assert!(output.status.success(), "the client must exit 0: {context}");
        assert_eq!(result["result"], "No jobs are scheduled.", "{context}");

        let posts = backend.requests();
        assert_eq!(posts.len(), 4, "one backend request per scripted turn: {context}");

        let unknown = tool_result(route, &body(&posts[1]), "toolu_unknown");
        assert!(
            unknown.contains("No such tool available: ScheduledTask"),
            "the client must report the unknown tool to the model: {context}"
        );

        let after_search = body(&posts[2]);
        let search = tool_result(route, &after_search, "toolu_search");
        let declared = declared_tools(route, &after_search);
        match route {
            Route::Native => {
                assert!(
                    search.contains(r#""type":"tool_reference""#) && search.contains(r#""tool_name":"CronList""#),
                    "native forwards the tool_reference result unchanged: {context}"
                );
                assert_eq!(
                    tool_named(route, &after_search, "CronList")["defer_loading"],
                    true,
                    "native forwards the loaded deferred declaration: {context}"
                );
                assert!(declared.iter().any(|tool| tool == "ToolSearch"), "{context}");
            },
            Route::Translated => {
                assert!(
                    !search.contains("tool_reference") && search.contains("Tool references removed"),
                    "the client replaces the reference before translation: {context}"
                );
                assert!(
                    !declared.iter().any(|tool| tool == "ToolSearch"),
                    "the client stops offering ToolSearch: {context}"
                );
                assert!(
                    deferred.iter().all(|tool| declared.contains(tool)),
                    "every deferred tool is declared in full instead: {context}"
                );
            },
        }

        let cron = tool_result(route, &body(&posts[3]), "toolu_cron");
        assert!(
            !cron.is_empty() && !cron.contains("tool_use_error"),
            "the deferred tool must run and its result reach the backend: {context}"
        );
    }
}

// -----------------------------------------------------------------------------
// Gateway and client
// -----------------------------------------------------------------------------

/// The shipped example for `route`, patched only for ports and secrets.
///
/// Both secrets resolve at pipeline build. `std::env::set_var` is `unsafe`, so
/// the gateway password is inlined and `VLLM_API_KEY` is repointed at
/// `CARGO_PKG_NAME`, which Cargo sets for every test binary.
fn gateway_config(route: Route, backend_port: u16) -> Config {
    let example = route.example();
    let path = example_config_path(example);
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path}: {error}"));
    let yaml = patch_yaml(
        &yaml,
        free_port(),
        &std::collections::HashMap::from([("127.0.0.1:8000", backend_port)]),
    );
    let yaml = replace_once(&yaml, "env_var: VLLM_API_KEY", "env_var: CARGO_PKG_NAME", example);
    let yaml = replace_once(
        &yaml,
        "env_var: GATEWAY_AUTH_PASSWORD",
        &format!("password: {}", gateway_password()),
        example,
    );
    Config::from_yaml(&yaml).unwrap_or_else(|error| panic!("parse patched {example}: {error}"))
}

/// Replace `from` exactly once, failing if the example drifted.
fn replace_once(haystack: &str, from: &str, to: &str, example: &str) -> String {
    let count = haystack.matches(from).count();
    assert_eq!(
        count, 1,
        "{example} should contain {from:?} exactly once, found {count}"
    );
    haystack.replace(from, to)
}

/// Run the pinned client once with its default tools and MCP configuration.
///
/// Only isolation and the credential differ from a developer's setup:
/// telemetry, update checks, and nonessential traffic are off, every
/// non-loopback request goes to a dead proxy, and `CLAUDE_CODE_MAX_RETRIES=0`
/// turns a failed request into a prompt exit instead of minutes of backoff.
async fn run_client(
    bin: &str,
    workspace: &Workspace,
    proxy_addr: &str,
    credential: Credential,
    prompt: &str,
) -> CapturedChildOutput {
    let mut command = tokio::process::Command::new(bin);
    command
        .arg("-p")
        .arg(prompt)
        .arg("--permission-mode")
        .arg("acceptEdits")
        .arg("--output-format")
        .arg("json")
        .current_dir(workspace.project())
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("HOME", workspace.home())
        .env("CLAUDE_CONFIG_DIR", workspace.home().join(".claude"))
        .env("ANTHROPIC_BASE_URL", format!("http://{proxy_addr}"))
        .env(
            "ANTHROPIC_CUSTOM_HEADERS",
            format!("Authorization: {}", gateway_credential()),
        )
        .env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
        .env("CLAUDE_CODE_MAX_RETRIES", "0")
        .env("DISABLE_TELEMETRY", "1")
        .env("DISABLE_UPDATES", "1")
        .env("DISABLE_ERROR_REPORTING", "1")
        .env("HTTP_PROXY", "http://127.0.0.1:1")
        .env("HTTPS_PROXY", "http://127.0.0.1:1")
        .env("ALL_PROXY", "http://127.0.0.1:1")
        .env("NO_PROXY", "127.0.0.1,localhost")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    match credential {
        Credential::ApiKey => command.env("ANTHROPIC_API_KEY", CLIENT_API_KEY),
        Credential::Bearer => command.env("ANTHROPIC_AUTH_TOKEN", CLIENT_AUTH_TOKEN),
    };
    configure_isolated_process_group(&mut command);
    let child = command.spawn().expect("the pinned Claude Code should start");
    let output = capture_child_output(child, CLIENT_TIMEOUT).await;
    assert!(!output.timed_out, "the client must finish within {CLIENT_TIMEOUT:?}");
    output
}

/// A project directory and a separate, empty home for one client run.
struct Workspace {
    /// The client's working directory.
    project: tempfile::TempDir,
    /// `HOME` and `CLAUDE_CONFIG_DIR`, so no user configuration or MCP server leaks in.
    home: tempfile::TempDir,
}

impl Workspace {
    fn new() -> Self {
        Self {
            project: tempfile::tempdir().expect("project directory should be created"),
            home: tempfile::tempdir().expect("home directory should be created"),
        }
    }

    fn project(&self) -> &Path {
        self.project.path()
    }

    fn home(&self) -> &Path {
        self.home.path()
    }

    /// Write `name` with `content` and return its canonical absolute path.
    fn file(&self, name: &str, content: &str) -> String {
        let path = self.project().join(name);
        std::fs::write(&path, content).expect("workspace file should be written");
        path.canonicalize()
            .expect("workspace file should resolve")
            .to_string_lossy()
            .into_owned()
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.project().join(name)).expect("workspace file should be readable")
    }
}

// -----------------------------------------------------------------------------
// Assertions on what the backend received
// -----------------------------------------------------------------------------

/// Each forwarded request carries only the backend credential and the
/// client's beta values.
fn assert_gateway_credentials(route: Route, post: &CapturedRequest, betas: &str, context: &str) {
    assert_eq!(
        header(post, "authorization").as_deref(),
        Some(format!("Bearer {}", env!("CARGO_PKG_NAME")).as_str()),
        "only the injected backend token may reach the backend: {context}"
    );
    assert!(header(post, "x-api-key").is_none(), "{context}");
    for secret in [CLIENT_API_KEY, gateway_password()] {
        assert!(
            !post.headers.contains(secret),
            "a client credential reached the backend: {context}"
        );
    }
    assert_eq!(
        header(post, "anthropic-beta").as_deref(),
        Some(betas),
        "the client's beta values reach the backend unchanged: {context}"
    );
    let version = header(post, "anthropic-version");
    match route {
        Route::Native => assert_eq!(
            version.as_deref(),
            Some(defaults_scalar("anthropic_version").as_str()),
            "{context}"
        ),
        Route::Translated => assert!(version.is_none(), "translation removes anthropic-version: {context}"),
    }
}

/// The value of header `name`, matched case-insensitively.
fn header(request: &CapturedRequest, name: &str) -> Option<String> {
    request.headers.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim().to_owned())
    })
}

/// The JSON body of a captured request.
fn body(request: &CapturedRequest) -> Value {
    serde_json::from_str(&request.body).unwrap_or_else(|error| panic!("backend request body should be JSON: {error}"))
}

/// The tool names a request declares, in order.
fn declared_tools(route: Route, body: &Value) -> Vec<String> {
    let pointer = match route {
        Route::Native => "/name",
        Route::Translated => "/function/name",
    };
    body["tools"]
        .as_array()
        .expect("the request should declare tools")
        .iter()
        .filter_map(|tool| tool.pointer(pointer).and_then(Value::as_str).map(str::to_owned))
        .collect()
}

/// The declaration of tool `name`, without the Chat `function` wrapper.
fn tool_named<'a>(route: Route, body: &'a Value, name: &str) -> &'a Value {
    let tool = body["tools"]
        .as_array()
        .and_then(|tools| {
            tools.iter().find(|tool| {
                let declared = match route {
                    Route::Native => &tool["name"],
                    Route::Translated => &tool["function"]["name"],
                };
                declared == name
            })
        })
        .unwrap_or_else(|| panic!("the request should declare {name}"));
    match route {
        Route::Native => tool,
        Route::Translated => &tool["function"],
    }
}

/// The tool names listed in the request's deferred-tools reminder: one per
/// line after the reminder's opening line, up to the next blank line.
fn reminder_tools(body: &Value) -> Vec<String> {
    let text = find_text(body, DEFERRED_TOOLS_MARKER).expect("the request should carry the deferred-tools reminder");
    let (_, rest) = text.split_once(DEFERRED_TOOLS_MARKER).unwrap_or_default();
    rest.lines()
        .skip(1)
        .take_while(|line| !line.trim().is_empty())
        .map(|line| line.trim().to_owned())
        .collect()
}

/// The first string anywhere in `value` that contains `needle`.
fn find_text<'a>(value: &'a Value, needle: &str) -> Option<&'a str> {
    match value {
        Value::String(text) => text.contains(needle).then_some(text.as_str()),
        Value::Array(items) => items.iter().find_map(|item| find_text(item, needle)),
        Value::Object(map) => map.values().find_map(|item| find_text(item, needle)),
        _ => None,
    }
}

/// The result the request carries for `tool_use_id`, rendered as text.
///
/// Native results are Anthropic `tool_result` blocks, whose content may be a
/// string or a block array; translated results are Chat `tool` messages.
fn tool_result(route: Route, body: &Value, tool_use_id: &str) -> String {
    let messages = body["messages"].as_array().expect("the request should carry messages");
    let content = match route {
        Route::Native => messages
            .iter()
            .filter_map(|message| message["content"].as_array())
            .flatten()
            .find(|block| block["type"] == "tool_result" && block["tool_use_id"] == tool_use_id)
            .map(|block| &block["content"]),
        Route::Translated => messages
            .iter()
            .find(|message| message["role"] == "tool" && message["tool_call_id"] == tool_use_id)
            .map(|message| &message["content"]),
    }
    .unwrap_or_else(|| panic!("the request should carry the result for {tool_use_id}"));
    match content {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// The client's single JSON result document.
fn client_result(output: &CapturedChildOutput, context: &str) -> Value {
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(stdout.trim())
        .unwrap_or_else(|error| panic!("the client must print one JSON result ({error}): {context}"))
}

/// Route, exit status, and both streams, for assertion messages.
fn describe(route: Route, output: &CapturedChildOutput) -> String {
    format!(
        "{route:?}: status {:?}\nSTDOUT:\n{}\nSTDERR:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

// -----------------------------------------------------------------------------
// Scripted responses
// -----------------------------------------------------------------------------

/// Anthropic SSE for one assistant turn with a single content block.
fn anthropic_sse(block: &Value, delta: &Value, stop_reason: &str) -> String {
    let events = [
        (
            "message_start",
            json!({"type": "message_start", "message": {"id": "msg_defaults", "type": "message", "role": "assistant", "model": "scripted", "content": [], "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 10, "output_tokens": 0}}}),
        ),
        (
            "content_block_start",
            json!({"type": "content_block_start", "index": 0, "content_block": block}),
        ),
        (
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": delta}),
        ),
        ("content_block_stop", json!({"type": "content_block_stop", "index": 0})),
        (
            "message_delta",
            json!({"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": null}, "usage": {"output_tokens": 5}}),
        ),
        ("message_stop", json!({"type": "message_stop"})),
    ];
    events
        .iter()
        .map(|(name, data)| format!("event: {name}\ndata: {data}\n\n"))
        .collect()
}

/// Chat Completions SSE for one assistant turn.
fn chat_sse(delta: &Value, finish_reason: &str) -> String {
    let first = json!({"id": "chatcmpl-defaults", "object": "chat.completion.chunk", "created": 1, "model": "scripted", "choices": [{"index": 0, "delta": delta, "finish_reason": null}]});
    let last = json!({"id": "chatcmpl-defaults", "object": "chat.completion.chunk", "created": 1, "model": "scripted", "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}});
    format!("data: {first}\n\ndata: {last}\n\ndata: [DONE]\n\n")
}
