// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Capture the pinned Codex CLI's first Responses request as checked-in fixtures.
//!
//! These tests record what the pinned client sends with its default tool
//! profile, so offline tests can drive the client-tool compatibility example
//! with real Codex declarations. Codex's `config.toml` sets only the model and
//! the test provider (plus the MCP server in one variant), so every feature
//! and tool-inventory setting keeps its shipped default. Codex talks straight
//! to a scripted backend (no Praxis in between) that answers with one
//! text-only turn, so it executes no tool. Recapture both fixtures with:
//!
//! ```console
//! PRAXIS_TEST_CODEX_BIN=/absolute/path/to/codex \
//!   cargo test -p praxis-tests-integration --features openai-all,store-sqlite --test suite \
//!   codex_default_profile_capture:: -- --ignored --nocapture
//! ```
//!
//! then review the written files by hand and update
//! `[codex.default_profile_fixtures]` in `fixtures/codex-cli/pin.toml`.

use std::{ffi::OsString, path::Path, time::Duration};

use praxis_test_utils::{
    McpMockConfig, McpToolFixture, start_mcp_mock_server_with_config, start_scripted_http_backend,
};
use serde_json::Value;

use super::{
    codex_http::{
        CODEX_APPLY_PATCH_MODEL, CodexProfile, CodexRunOptions, assert_pinned_codex_version, http_response_turn,
        observe_codex_requests, run_codex_with_config,
    },
    opencode::fixture_path,
};

/// Prompt for the captured turn; the scripted reply never calls a tool.
const PROMPT: &str = "Reply with exactly PONG. Do not call tools.";
/// Placeholder for the disposable workspace path Codex reports as its cwd.
const WORKSPACE_PLACEHOLDER: &str = "/workspace";
/// Placeholder for any other per-run temporary path, such as `CODEX_HOME`.
const TEMP_PATH_PLACEHOLDER: &str = "/tmp/codex-capture";
/// Fixed values for the per-run clock fields Codex reports.
const DATE_PLACEHOLDER: &str = "2026-01-01";
const TIMEZONE_PLACEHOLDER: &str = "UTC";
/// Codex reports its turn start time inside the turn metadata.
const TURN_STARTED_AT_KEY: &str = "turn_started_at_unix_ms";

/// Recapture when the Codex default profile changes. Requires
/// PRAXIS_TEST_CODEX_BIN (see codex_http.rs for the same env var).
#[ignore = "requires PRAXIS_TEST_CODEX_BIN; recapture when Codex's default tool profile changes"]
#[tokio::test]
async fn capture_default_profile_first_request() {
    capture_first_request("codex-cli/default-profile-first-request.json", "").await;
}

#[ignore = "requires PRAXIS_TEST_CODEX_BIN; recapture when Codex's default MCP tool profile changes"]
#[tokio::test]
async fn capture_default_profile_with_mcp_first_request() {
    let mcp = start_mcp_mock_server_with_config(McpMockConfig {
        tools: vec![McpToolFixture::new("get_weather").with_description("Get the weather for a city")],
        ..McpMockConfig::default()
    });
    let extra_config = format!(
        "\n[mcp_servers.weather]\nurl = \"http://{}{}\"\n",
        mcp.endpoint(),
        mcp.path()
    );
    capture_first_request("codex-cli/default-profile-mcp-first-request.json", &extra_config).await;
    assert!(
        mcp.method_count("tools/list") > 0,
        "Codex should list the configured MCP server's tools before its first request"
    );
}

/// Run the pinned client once against a text-only scripted backend and write
/// its sanitized first request to `fixtures/<relative>`.
///
/// `extra_config` is appended to the client's `config.toml`, for example to
/// declare an MCP server.
async fn capture_first_request(relative: &str, extra_config: &str) {
    let codex_bin: OsString =
        std::env::var_os("PRAXIS_TEST_CODEX_BIN").expect("set PRAXIS_TEST_CODEX_BIN to the pinned Codex executable");
    assert_pinned_codex_version(&codex_bin).await;

    // One text-only turn: a second request exhausts the script and fails the capture.
    let mut backend = start_scripted_http_backend("POST", "/v1/responses", vec![http_response_turn()]).await;
    let base_url = format!("http://127.0.0.1:{}", backend.port());
    let workspace = tempfile::tempdir().expect("disposable Codex workspace should be created");
    let output = run_codex_with_config(
        &codex_bin,
        CodexRunOptions {
            // Ignored by `ShippedDefaults`, like `reasoning_effort` and
            // `compaction_limits`: Codex keeps its own defaults.
            web_search: "",
            proxy_base_url: &base_url,
            model: CODEX_APPLY_PATCH_MODEL,
            working_dir: workspace.path(),
            prompt: PROMPT,
            sandbox: "read-only",
            execution_timeout: Duration::from_secs(60),
            no_proxy: "127.0.0.1,localhost",
            netns: None,
            reasoning_effort: None,
            tolerate_timeout: false,
            compaction_limits: None,
            mcp_servers: &[],
        },
        None,
        CodexProfile::ShippedDefaults { extra_config },
    )
    .await;
    assert!(
        output.status.success(),
        "Codex failed with status {status:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        status = output.status.code(),
        stdout = output.stdout,
        stderr = output.stderr
    );

    let requests = observe_codex_requests(&mut backend).await;
    assert_eq!(
        requests.len(),
        1,
        "Codex should send exactly one request for a text-only turn"
    );
    let mut body: Value = serde_json::from_slice(&requests[0].body).expect("Codex request should be JSON");
    Sanitizer::new(workspace.path()).value(&mut body);

    let path = fixture_path(relative);
    let mut text = serde_json::to_string_pretty(&body).expect("sanitized request should serialize");
    text.push('\n');
    std::fs::write(&path, text).unwrap_or_else(|error| panic!("{} should be writable: {error}", path.display()));
    eprintln!("wrote {}; review it by hand before committing", path.display());
}

/// Replaces per-run and machine-specific values in a captured request.
struct Sanitizer {
    /// Workspace path spellings Codex may report.
    workspaces: Vec<String>,
    /// `<temp_dir>/` prefix of every other per-run path.
    temp_prefix: String,
    /// Distinct UUIDs seen so far; each maps to a placeholder by index, so
    /// values that matched in the capture still match in the fixture.
    uuids: Vec<String>,
}

impl Sanitizer {
    fn new(workspace: &Path) -> Self {
        let mut workspaces = vec![workspace.display().to_string()];
        if let Ok(canonical) = workspace.canonicalize() {
            workspaces.push(canonical.display().to_string());
        }
        let temp = std::env::temp_dir().display().to_string();
        Self {
            workspaces,
            temp_prefix: format!("{}/", temp.trim_end_matches('/')),
            uuids: Vec::new(),
        }
    }

    /// Sanitize every string in `value`, including JSON objects Codex
    /// encodes inside strings (its turn metadata).
    fn value(&mut self, value: &mut Value) {
        match value {
            Value::String(text) => {
                if let Ok(mut nested @ Value::Object(_)) = serde_json::from_str::<Value>(text) {
                    self.value(&mut nested);
                    *text = nested.to_string();
                } else {
                    *text = self.text(text);
                }
            },
            Value::Array(items) => items.iter_mut().for_each(|item| self.value(item)),
            Value::Object(map) => {
                if let Some(started) = map.get_mut(TURN_STARTED_AT_KEY) {
                    *started = Value::from(0);
                }
                // Codex serializes some metadata maps in random order; visit
                // keys sorted so UUID placeholders number the same every run.
                let mut keys: Vec<String> = map.keys().cloned().collect();
                keys.sort_unstable();
                for key in keys {
                    if let Some(item) = map.get_mut(&key) {
                        self.value(item);
                    }
                }
            },
            Value::Null | Value::Bool(_) | Value::Number(_) => {},
        }
    }

    fn text(&mut self, text: &str) -> String {
        let mut text = text.to_owned();
        for workspace in &self.workspaces {
            text = text.replace(workspace.as_str(), WORKSPACE_PLACEHOLDER);
        }
        text = replace_tag(&text, "current_date", DATE_PLACEHOLDER);
        text = replace_tag(&text, "timezone", TIMEZONE_PLACEHOLDER);
        text = self.scrub_temp_paths(&text);
        self.scrub_uuids(&text)
    }

    /// Replace each `<temp_dir>/<segment>` with [`TEMP_PATH_PLACEHOLDER`].
    fn scrub_temp_paths(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some((before, after)) = rest.split_once(self.temp_prefix.as_str()) {
            out.push_str(before);
            out.push_str(TEMP_PATH_PLACEHOLDER);
            let end = after
                .find(|c: char| c == '/' || c == '`' || c == '"' || c == '<' || c.is_whitespace())
                .unwrap_or(after.len());
            rest = after.get(end..).unwrap_or_default();
        }
        out.push_str(rest);
        out
    }

    /// Replace each hyphenated UUID with a stable per-capture placeholder.
    fn scrub_uuids(&mut self, text: &str) -> String {
        const UUID_LEN: usize = 36;
        let mut out = String::with_capacity(text.len());
        let mut index = 0;
        while let Some(rest) = text.get(index..).filter(|rest| !rest.is_empty()) {
            if let Some(uuid) = rest.get(..UUID_LEN).filter(|window| is_uuid(window)) {
                let position = self.uuids.iter().position(|seen| seen == uuid).unwrap_or_else(|| {
                    self.uuids.push(uuid.to_owned());
                    self.uuids.len() - 1
                });
                out.push_str(&format!("00000000-0000-0000-0000-{:012}", position + 1));
                index += UUID_LEN;
            } else if let Some(next) = rest.chars().next() {
                out.push(next);
                index += next.len_utf8();
            }
        }
        out
    }
}

/// Whether `text` is a hyphenated 8-4-4-4-12 hex UUID.
fn is_uuid(text: &str) -> bool {
    text.len() == 36
        && text.char_indices().all(|(index, c)| match index {
            8 | 13 | 18 | 23 => c == '-',
            _ => c.is_ascii_hexdigit(),
        })
}

/// Replace the content of every `<tag>...</tag>` in `text` with `replacement`.
fn replace_tag(text: &str, tag: &str, replacement: &str) -> String {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((before, after_open)) = rest.split_once(open.as_str()) {
        out.push_str(before);
        out.push_str(&open);
        let Some((_, after_close)) = after_open.split_once(close.as_str()) else {
            rest = after_open;
            break;
        };
        out.push_str(replacement);
        out.push_str(&close);
        rest = after_close;
    }
    out.push_str(rest);
    out
}
