// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Integration tests for the `model-catalog` example configuration.
//!
//! The catalog answers `GET /v1/models` from the model lists the upstream
//! clusters report, overlaid with configured aliases and filtered by the
//! subject `basic_auth` verified, in the OpenAI or Anthropic format
//! `ai_operation` classified. Catalog requests are never forwarded; the only
//! upstream traffic they cause is the catalog's own model list fetch, which
//! runs through the `model_discovery` chain. Listed IDs must stay routable
//! through the `model_to_provider` chain behind it.

use std::collections::HashMap;

use praxis_test_utils::{
    ProxyGuard, StatefulCapturingBackend, StatefulCapturingGuard, basic_auth_header, example_config_path, free_port,
    http_send, json_post_with_header, load_example_config, parse_body, parse_header, parse_status, start_proxy,
};
use serde_json::Value;

const BACKEND_RESPONSE: &str = r#"{"id":"chatcmpl-1","object":"chat.completion","choices":[]}"#;

/// Model list the `openai` upstream reports. `gpt-4o-mini` has no catalog
/// entry and is listed as-is.
const OPENAI_MODELS: &str = r#"{"object":"list","data":[
    {"id":"gpt-4o","object":"model","created":1715367049,"owned_by":"system"},
    {"id":"gpt-4o-mini","object":"model","created":1721172741,"owned_by":"system"}]}"#;

/// Model list the `vllm` upstream reports, under its own model ID.
const VLLM_MODELS: &str = r#"{"object":"list","data":[
    {"id":"meta-llama/Llama-3.1-70B-Instruct","object":"model","created":1735000000,"owned_by":"vllm"}]}"#;

/// Anthropic-shaped model list the `anthropic` upstream reports.
const ANTHROPIC_MODELS: &str = r#"{"data":[
    {"id":"claude-sonnet-4-5","type":"model","display_name":"Claude Sonnet 4.5","created_at":"2025-09-29T00:00:00Z",
     "capabilities":{
       "batch":{"supported":true},
       "citations":{"supported":true},
       "code_execution":{"supported":false},
       "context_management":{"supported":true,"clear_thinking_20251015":{"supported":true},"clear_tool_uses_20250919":{"supported":true},"compact_20260112":null},
       "effort":{"supported":true,"low":{"supported":true},"medium":{"supported":true},"high":{"supported":true},"max":{"supported":false},"xhigh":null},
       "image_input":{"supported":true},
       "pdf_input":{"supported":true},
       "structured_outputs":{"supported":true},
       "thinking":{"supported":true,"types":{"enabled":{"supported":true},"adaptive":{"supported":false}}}},
     "max_input_tokens":200000,"max_tokens":64000}],
    "has_more":false,"first_id":"claude-sonnet-4-5","last_id":"claude-sonnet-4-5"}"#;

/// Credential the example's `model_discovery` chain injects for `openai`.
const OPENAI_DISCOVERY_AUTHORIZATION: &str = "Bearer example-openai-key";

/// Running example proxy plus the backends behind both clusters.
struct Harness {
    proxy: ProxyGuard,
    openai: StatefulCapturingGuard,
    vllm: StatefulCapturingGuard,
    anthropic: StatefulCapturingGuard,
    password: String,
}

impl Harness {
    /// Each backend answers the catalog's model list fetch first, then one
    /// inference request.
    fn start() -> Self {
        let openai = StatefulCapturingBackend::new(vec![
            (200, OPENAI_MODELS.to_owned()),
            (200, BACKEND_RESPONSE.to_owned()),
        ])
        .start_with_shutdown();
        let vllm =
            StatefulCapturingBackend::new(vec![(200, VLLM_MODELS.to_owned()), (200, BACKEND_RESPONSE.to_owned())])
                .start_with_shutdown();
        let anthropic = StatefulCapturingBackend::new(vec![(200, ANTHROPIC_MODELS.to_owned())]).start_with_shutdown();
        let config = load_example_config(
            "model-catalog.yaml",
            free_port(),
            HashMap::from([
                ("127.0.0.1:3000", openai.port()),
                ("127.0.0.1:3001", vllm.port()),
                ("127.0.0.1:3002", anthropic.port()),
            ]),
        );
        Self {
            proxy: start_proxy(&config),
            openai,
            vllm,
            anthropic,
            password: password_from_example(),
        }
    }

    fn get(&self, path: &str, username: &str) -> String {
        self.get_with(path, username, "")
    }

    /// Send a catalog request as an Anthropic client.
    fn get_anthropic(&self, path: &str, username: &str) -> String {
        self.get_with(path, username, "anthropic-version: 2023-06-01\r\n")
    }

    fn get_with(&self, path: &str, username: &str, extra_headers: &str) -> String {
        let authorization = basic_auth_header(username, &self.password);
        http_send(
            self.proxy.addr(),
            &format!(
                "GET {path} HTTP/1.1\r\n\
                 Host: localhost\r\n\
                 Authorization: {authorization}\r\n\
                 {extra_headers}\
                 Connection: close\r\n\r\n"
            ),
        )
    }

    fn listed_ids(&self, username: &str) -> Vec<String> {
        let raw = self.get("/v1/models", username);
        assert_eq!(parse_status(&raw), 200, "the catalog list should succeed");
        let body: Value = serde_json::from_str(&parse_body(&raw)).expect("catalog list is JSON");
        body["data"]
            .as_array()
            .expect("catalog list has a data array")
            .iter()
            .map(|model| model["id"].as_str().expect("model id").to_owned())
            .collect()
    }

    /// Assert each upstream saw at most the catalog's single model list
    /// fetch, so catalog requests were answered by the proxy.
    fn assert_only_model_list_fetches(&self) {
        for (name, backend) in [
            ("openai", &self.openai),
            ("vllm", &self.vllm),
            ("anthropic", &self.anthropic),
        ] {
            let requests = backend.requests();
            assert!(requests.len() <= 1, "{name} saw more than the model list fetch");
            for request in requests {
                assert_eq!(
                    (request.method.as_str(), request.uri.as_str()),
                    ("GET", "/v1/models"),
                    "{name} must only see the catalog's model list fetch"
                );
            }
        }
    }
}

/// Find a header value in a captured request's raw header block.
fn captured_header<'h>(headers: &'h str, name: &str) -> Option<&'h str> {
    headers.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

/// Read the shared example password so it is not duplicated as a literal.
fn password_from_example() -> String {
    let path = example_config_path("model-catalog.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path}: {error}"));
    yaml.lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("password:")
                .map(|value| value.trim().trim_matches('"').to_owned())
        })
        .expect("model-catalog.yaml has a password field")
}

#[test]
fn example_config_model_catalog_lists_models_per_principal() {
    let harness = Harness::start();

    assert_eq!(
        harness.listed_ids("viewer"),
        ["gpt-4o", "gpt4o", "gpt-4o-mini", "claude-sonnet-4-5"]
    );
    assert_eq!(
        harness.listed_ids("ml-engineer"),
        ["gpt-4o", "gpt4o", "gpt-4o-mini", "llama-70b", "claude-sonnet-4-5"]
    );

    let raw = harness.get("/v1/models", "viewer");
    assert_eq!(
        parse_header(&raw, "cache-control").as_deref(),
        Some("private, no-store"),
        "principal-specific listings must not be shared by caches"
    );
    harness.assert_only_model_list_fetches();
    assert_eq!(
        harness.openai.requests().len(),
        1,
        "the model list is fetched once and cached"
    );
}

#[test]
fn example_config_model_catalog_overlays_discovered_models() {
    let harness = Harness::start();

    let raw = harness.get("/v1/models/gpt-4o", "viewer");
    assert_eq!(parse_status(&raw), 200);
    let gpt: Value = serde_json::from_str(&parse_body(&raw)).expect("model is JSON");
    assert_eq!(gpt["created"], 1_715_367_049, "created comes from the upstream");
    assert_eq!(gpt["owned_by"], "system", "owned_by comes from the upstream");
    assert_eq!(
        gpt["praxis"],
        serde_json::json!({"aliases": ["gpt4o"]}),
        "no metadata is taken from config"
    );

    let raw = harness.get("/v1/models/gpt-4o-mini", "viewer");
    assert_eq!(parse_status(&raw), 200, "unconfigured upstream models are listed");
    let mini: Value = serde_json::from_str(&parse_body(&raw)).expect("model is JSON");
    assert!(mini.get("praxis").is_none(), "no provider label is invented");

    let raw = harness.get("/v1/models/claude-sonnet-4-5", "viewer");
    let claude: Value = serde_json::from_str(&parse_body(&raw)).expect("model is JSON");
    assert_eq!(claude["created"], 1_759_104_000, "Anthropic created_at maps to created");
    assert_eq!(claude["praxis"]["display_name"], "Claude Sonnet 4.5");

    let raw = harness.get("/v1/models/meta-llama%2FLlama-3.1-70B-Instruct", "ml-engineer");
    assert_eq!(
        parse_status(&raw),
        404,
        "an upstream ID claimed by an entry is not listed"
    );

    harness.assert_only_model_list_fetches();
}

#[test]
fn example_config_model_catalog_hides_restricted_model_lookup() {
    let harness = Harness::start();

    let hidden = harness.get("/v1/models/llama-70b", "viewer");
    let unknown = harness.get("/v1/models/no-such-model", "viewer");
    assert_eq!(parse_status(&hidden), 404, "hidden models look unknown");
    assert_eq!(parse_status(&unknown), 404);
    let hidden: Value = serde_json::from_str(&parse_body(&hidden)).expect("404 is JSON");
    assert_eq!(hidden["error"]["code"], "model_not_found");

    let visible = harness.get("/v1/models/llama-70b", "ml-engineer");
    assert_eq!(parse_status(&visible), 200);
    let visible: Value = serde_json::from_str(&parse_body(&visible)).expect("model is JSON");
    assert_eq!(visible["id"], "llama-70b");
    assert_eq!(visible["owned_by"], "vllm");
    assert_eq!(visible["created"], 1_735_000_000, "created comes from the upstream");

    harness.assert_only_model_list_fetches();
}

#[test]
fn example_config_model_catalog_requires_authentication() {
    let harness = Harness::start();
    let raw = http_send(
        harness.proxy.addr(),
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(parse_status(&raw), 401, "basic_auth runs before the catalog");
    assert!(
        harness.openai.requests().is_empty()
            && harness.vllm.requests().is_empty()
            && harness.anthropic.requests().is_empty(),
        "an unauthenticated request must not trigger discovery"
    );
}

#[test]
fn example_config_model_catalog_alias_routes_like_listed_id() {
    let harness = Harness::start();
    assert!(harness.listed_ids("viewer").iter().any(|id| id == "gpt4o"));

    let authorization = format!("Authorization: {}", basic_auth_header("viewer", &harness.password));
    let raw = http_send(
        harness.proxy.addr(),
        &json_post_with_header(
            "/v1/chat/completions",
            r#"{"model":"gpt4o","messages":[{"role":"user","content":"hi"}]}"#,
            &authorization,
        ),
    );
    assert_eq!(parse_status(&raw), 200, "a listed alias should route");

    let forwarded = harness
        .openai
        .requests()
        .into_iter()
        .find(|request| request.uri.starts_with("/v1/chat/completions"))
        .expect("the openai cluster receives the aliased request");
    let body: Value = serde_json::from_str(&forwarded.body).expect("forwarded body is JSON");
    assert_eq!(body["model"], "gpt-4o", "model_to_provider resolves the alias");
    assert!(
        harness
            .vllm
            .requests()
            .iter()
            .all(|request| request.uri == "/v1/models"),
        "the vllm cluster only sees the model list fetch"
    );
}

#[test]
fn example_config_model_catalog_answers_anthropic_clients() {
    let harness = Harness::start();

    let raw = harness.get_anthropic("/v1/models?limit=2", "ml-engineer");
    assert_eq!(parse_status(&raw), 200);
    let page: Value = serde_json::from_str(&parse_body(&raw)).expect("page is JSON");
    let ids: Vec<&str> = page["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|model| model["id"].as_str().expect("id"))
        .collect();
    assert_eq!(
        ids,
        ["claude-sonnet-4-5", "llama-70b"],
        "Anthropic lists are newest first"
    );
    assert_eq!(page["has_more"], true);
    assert_eq!(page["last_id"], "llama-70b");
    assert!(page.get("object").is_none(), "Anthropic lists have no object field");

    let raw = harness.get_anthropic("/v1/models/claude-sonnet-4-5", "viewer");
    let claude: Value = serde_json::from_str(&parse_body(&raw)).expect("model is JSON");
    assert_eq!(claude["type"], "model");
    assert_eq!(claude["display_name"], "Claude Sonnet 4.5");
    assert_eq!(claude["created_at"], "2025-09-29T00:00:00Z");
    assert_eq!(
        claude["max_input_tokens"], 200_000,
        "max_input_tokens comes from the upstream"
    );
    assert_eq!(claude["max_tokens"], 64_000, "max_tokens comes from the upstream");
    assert_eq!(
        claude["capabilities"]["thinking"]["types"]["enabled"]["supported"], true,
        "capabilities are passed through"
    );

    let raw = harness.get_anthropic("/v1/models/gpt-4o", "viewer");
    let gpt: Value = serde_json::from_str(&parse_body(&raw)).expect("model is JSON");
    for field in ["capabilities", "max_input_tokens", "max_tokens"] {
        assert!(
            gpt.get(field).is_some_and(Value::is_null),
            "the Anthropic schema requires {field} to be present and null when unknown"
        );
    }

    let hidden = harness.get_anthropic("/v1/models/llama-70b", "viewer");
    assert_eq!(parse_status(&hidden), 404);
    let hidden: Value = serde_json::from_str(&parse_body(&hidden)).expect("404 is JSON");
    assert_eq!(hidden["type"], "error");
    assert_eq!(hidden["error"]["type"], "not_found_error");

    harness.assert_only_model_list_fetches();
}

#[test]
fn example_config_model_catalog_discovery_uses_the_outbound_chain_credential() {
    let harness = Harness::start();
    assert!(!harness.listed_ids("viewer").is_empty());

    let fetch = harness
        .openai
        .requests()
        .into_iter()
        .find(|request| request.uri == "/v1/models")
        .expect("the openai cluster receives the model list fetch");
    assert_eq!(
        captured_header(&fetch.headers, "authorization"),
        Some(OPENAI_DISCOVERY_AUTHORIZATION),
        "credential_injection in model_discovery supplies the openai key"
    );
    for (name, backend) in [("vllm", &harness.vllm), ("anthropic", &harness.anthropic)] {
        assert!(
            backend
                .requests()
                .iter()
                .all(|request| captured_header(&request.headers, "authorization").is_none()),
            "the openai key never reaches {name}, and the caller's Basic credential is not forwarded"
        );
    }

    let anthropic_fetch = harness
        .anthropic
        .requests()
        .into_iter()
        .find(|request| request.uri == "/v1/models")
        .expect("the anthropic cluster receives the model list fetch");
    assert_eq!(
        captured_header(&anthropic_fetch.headers, "anthropic-version"),
        Some("2023-06-01"),
        "the native Claude API needs a version header, and discovery sends none of its own"
    );
}
