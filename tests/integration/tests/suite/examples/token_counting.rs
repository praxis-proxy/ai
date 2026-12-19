// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Integration tests for token counting filters.
//!
//! These tests only verify that the proxy passes requests/responses
//! through **unchanged** (status, headers, body) when the `token_count`
//! filter is in the chain; they do not assert the extracted token
//! counts themselves — see "Why extracted counts aren't asserted here"
//! below for why that isn't observable from an HTTP integration test
//! for these providers.
//!
//! ## What is tested
//!
//! | Test | Provider | What is verified |
//! |------|----------|-----------------|
//! | `*_body_passes_through` (non-streaming) | openai/anthropic/google/bedrock/azure | 200 OK + body byte-for-byte unchanged |
//! | `*_body_passes_through` (SSE streaming) | openai/anthropic/google | 200 OK + body byte-for-byte unchanged |
//! | `missing_usage_fields_*` | openai | Praxis-Token-* headers absent |
//! | `example_config_*` | openai | 200 OK + body unchanged |
//! | `example_config_token_metrics_carry_promoted_model_label` | openai | `praxis_ai_*` metrics labeled with the `model_to_header`-promoted body model (never `unknown` or a raw client `X-Model`) |
//! | `auto_*_meters_usage` | auto (token-counting-auto.yaml) | `praxis_ai_prompt_tokens_total` / `praxis_ai_output_tokens_total` emitted with the dialect's exact counts, per dialect incl. Anthropic SSE |
//!
//! ## Why extracted counts aren't asserted here
//!
//! In the Praxis/Pingora filter pipeline, response headers are committed
//! *before* the response body is processed. The `token_usage_headers`
//! filter runs its `on_response` hook (where it can write headers) in
//! *reverse* pipeline order, which means it executes *after*
//! `token_count.on_response` but *before* `token_count.on_response_body`.
//! Every provider covered by this test file extracts counts from the
//! response body inside `on_response_body`, at which point response
//! headers have already been sent downstream — so `token_usage_headers`
//! never has anything to inject for these providers, and the extracted
//! counts (written to internal `filter_metadata`) are otherwise not
//! observable from an HTTP client. The `Praxis-Token-*` header
//! assertions below only check for *absence*.
//!
//! Header-based extraction (e.g. Bedrock `InvokeModel`, which reports
//! counts via upstream response *headers* available during
//! `token_count.on_response`) is the one case where header injection
//! *is* observable end-to-end; that path is covered separately in
//! `tests/integration/tests/suite/examples/token_count.rs`.
//!
//! Actual extracted-value correctness for every provider is covered by
//! boundary tests in `filters/src/token_usage/count/tests.rs`.

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use praxis_test_utils::{
    Backend, PraxisProcess, allow_loopback_endpoints, example_config_path, free_port, http_get, http_send, json_post,
    load_example_config, parse_body, parse_header, parse_status, patch_yaml, start_proxy,
};

// -----------------------------------------------------------------------------
// Mock response bodies
// -----------------------------------------------------------------------------

const OPENAI_JSON: &str = r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}"#;

const ANTHROPIC_JSON: &str = r#"{"content":[],"usage":{"input_tokens":10,"output_tokens":20}}"#;

const GOOGLE_JSON: &str =
    r#"{"candidates":[],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":20,"totalTokenCount":30}}"#;

const BEDROCK_CONVERSE_JSON: &str = r#"{"output":{},"usage":{"inputTokens":10,"outputTokens":20}}"#;

const AZURE_JSON: &str = OPENAI_JSON;

const OPENAI_SSE: &str = concat!(
    "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}],\"usage\":null}\n\n",
    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20,\"total_tokens\":30}}\n\n",
    "data: [DONE]\n\n",
);

const ANTHROPIC_SSE: &str = concat!(
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":10}}}\n\n",
    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n",
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":20}}\n\n",
    "data: {\"type\":\"message_stop\"}\n\n",
);

const GOOGLE_SSE: &str = concat!(
    "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hello\"}]}}]}\n\n",
    "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\" world\"}]}}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":20,\"totalTokenCount\":30}}\n\n",
);

const OPENAI_SSE_NOISY: &str = concat!(
    ": ping\n\n",
    "\n",
    "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}],\"usage\":null}\n\n",
    "\n",
    ": keep-alive\n\n",
    "data: {\n  \"choices\": [],\n  \"usage\": {\n    \"prompt_tokens\": 10,\n    \"completion_tokens\": 20,\n    \"total_tokens\": 30\n  }\n}\n\n",
    "data: [DONE]\n\n",
);

const OPENAI_NO_USAGE_JSON: &str = r#"{"choices":[{"message":{"content":"Hello"}}]}"#;

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// Build a YAML config for the token counting pipeline using the example file,
/// substituting `provider: openai` with the given provider name.
fn token_count_config(proxy_port: u16, backend_port: u16, provider: &str) -> praxis_core::config::Config {
    let path = example_config_path("token-counting.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let yaml = yaml.replace("provider: openai", &format!("provider: {provider}"));
    let patched = patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3000", backend_port)]));
    praxis_core::config::Config::from_yaml(&patched).expect("config should parse")
}

// -----------------------------------------------------------------------------
// Non-streaming tests — body passthrough
// -----------------------------------------------------------------------------

#[test]
fn openai_non_streaming_body_passes_through() {
    let backend = Backend::fixed(OPENAI_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = token_count_config(proxy_port, backend.port(), "openai");
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", "{}"));
    assert_eq!(parse_status(&raw), 200);
    assert_eq!(parse_body(&raw), OPENAI_JSON, "body should pass through unchanged");
}

#[test]
fn anthropic_non_streaming_body_passes_through() {
    let backend = Backend::fixed(ANTHROPIC_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = token_count_config(proxy_port, backend.port(), "anthropic");
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/messages", "{}"));
    assert_eq!(parse_status(&raw), 200);
    assert_eq!(parse_body(&raw), ANTHROPIC_JSON, "body should pass through unchanged");
}

#[test]
fn google_non_streaming_body_passes_through() {
    let backend = Backend::fixed(GOOGLE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = token_count_config(proxy_port, backend.port(), "google");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1beta/models/gemini-pro:generateContent", "{}"),
    );
    assert_eq!(parse_status(&raw), 200);
    assert_eq!(parse_body(&raw), GOOGLE_JSON, "body should pass through unchanged");
}

#[test]
fn bedrock_converse_non_streaming_body_passes_through() {
    let backend = Backend::fixed(BEDROCK_CONVERSE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = token_count_config(proxy_port, backend.port(), "bedrock");
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/model/anthropic.claude-3/converse", "{}"));
    assert_eq!(parse_status(&raw), 200);
    assert_eq!(
        parse_body(&raw),
        BEDROCK_CONVERSE_JSON,
        "body should pass through unchanged"
    );
}

#[test]
fn azure_non_streaming_body_passes_through() {
    let backend = Backend::fixed(AZURE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = token_count_config(proxy_port, backend.port(), "azure");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/openai/deployments/gpt-4/chat/completions", "{}"),
    );
    assert_eq!(parse_status(&raw), 200);
    assert_eq!(parse_body(&raw), AZURE_JSON, "body should pass through unchanged");
}

// -----------------------------------------------------------------------------
// SSE streaming tests — body passthrough
// -----------------------------------------------------------------------------

#[test]
fn openai_streaming_body_passes_through() {
    let backend = Backend::fixed(OPENAI_SSE)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = token_count_config(proxy_port, backend.port(), "openai");
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", r#"{"stream":true}"#));
    assert_eq!(parse_status(&raw), 200);
    assert_eq!(parse_body(&raw), OPENAI_SSE, "SSE body should pass through unchanged");
}

#[test]
fn anthropic_streaming_split_events_body_passes_through() {
    let backend = Backend::fixed(ANTHROPIC_SSE)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = token_count_config(proxy_port, backend.port(), "anthropic");
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/messages", r#"{"stream":true}"#));
    assert_eq!(parse_status(&raw), 200);
    assert_eq!(
        parse_body(&raw),
        ANTHROPIC_SSE,
        "SSE body should pass through unchanged"
    );
}

#[test]
fn google_streaming_no_done_sentinel_body_passes_through() {
    let backend = Backend::fixed(GOOGLE_SSE)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = token_count_config(proxy_port, backend.port(), "google");
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1beta/models/gemini-pro:streamGenerateContent", r#"{"stream":true}"#),
    );
    assert_eq!(parse_status(&raw), 200);
    assert_eq!(parse_body(&raw), GOOGLE_SSE, "SSE body should pass through unchanged");
}

// -----------------------------------------------------------------------------
// Passthrough and edge cases
// -----------------------------------------------------------------------------

#[test]
fn non_json_response_body_passes_through_unchanged() {
    let backend = Backend::fixed("Internal Server Error")
        .header("content-type", "text/plain")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = token_count_config(proxy_port, backend.port(), "openai");
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", "{}"));
    assert_eq!(
        parse_status(&raw),
        200,
        "non-JSON upstream response should still return 200"
    );
    assert_eq!(
        parse_body(&raw),
        "Internal Server Error",
        "non-JSON body must be forwarded byte-for-byte"
    );
    assert!(
        parse_header(&raw, "praxis-token-input").is_none(),
        "praxis-token-input must be absent when body is not valid JSON"
    );
}

#[test]
fn missing_usage_fields_no_token_headers_injected() {
    let backend = Backend::fixed(OPENAI_NO_USAGE_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = token_count_config(proxy_port, backend.port(), "openai");
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", "{}"));
    assert_eq!(parse_status(&raw), 200);
    assert!(
        parse_header(&raw, "praxis-token-input").is_none(),
        "praxis-token-input must be absent when usage fields are missing"
    );
    assert!(
        parse_header(&raw, "praxis-token-output").is_none(),
        "praxis-token-output must be absent when usage fields are missing"
    );
    assert!(
        parse_header(&raw, "praxis-token-total").is_none(),
        "praxis-token-total must be absent when usage fields are missing"
    );
}

#[test]
fn openai_streaming_whitespace_and_comments() {
    let backend = Backend::fixed(OPENAI_SSE_NOISY)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = token_count_config(proxy_port, backend.port(), "openai");
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", r#"{"stream":true}"#));
    assert_eq!(parse_status(&raw), 200);
    assert_eq!(
        parse_body(&raw),
        OPENAI_SSE_NOISY,
        "noisy SSE body must pass through byte-for-byte unchanged"
    );
}

// -----------------------------------------------------------------------------
// Example config smoke test
// -----------------------------------------------------------------------------

#[test]
fn example_config_token_counting_openai() {
    let backend = Backend::fixed(OPENAI_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();

    let config = load_example_config(
        "token-counting.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", "{}"));
    assert_eq!(parse_status(&raw), 200, "example config smoke test should return 200");
    assert_eq!(parse_body(&raw), OPENAI_JSON, "body should pass through unchanged");
}

// -----------------------------------------------------------------------------
// Automatic provider selection (`provider: auto`)
// -----------------------------------------------------------------------------
//
// These run the token-counting-auto.yaml example: one chain with
// `provider: auto` serving every dialect on the same base URL. Each test
// asserts the praxis_ai_* usage metrics actually emitted for its dialect —
// passthrough alone would still pass if parser selection were broken.
//
// Every test sends a unique body model, so the counter series it asserts is
// touched only by its own request even though the in-process metrics
// recorder is shared across tests.

#[test]
fn auto_anthropic_non_streaming_meters_usage() {
    auto_dialect_meters_usage("/v1/messages", ANTHROPIC_JSON, "application/json", "auto-anthropic");
}

#[test]
fn auto_openai_responses_non_streaming_meters_usage() {
    auto_dialect_meters_usage("/v1/responses", OPENAI_JSON, "application/json", "auto-openai");
}

#[test]
fn auto_google_non_streaming_meters_usage() {
    auto_dialect_meters_usage(
        "/v1beta/models/gemini-pro:generateContent",
        GOOGLE_JSON,
        "application/json",
        "auto-google",
    );
}

#[test]
fn auto_bedrock_converse_non_streaming_meters_usage() {
    auto_dialect_meters_usage(
        "/model/anthropic.claude-3/converse",
        BEDROCK_CONVERSE_JSON,
        "application/json",
        "auto-bedrock",
    );
}

#[test]
fn auto_anthropic_streaming_meters_usage() {
    auto_dialect_meters_usage("/v1/messages", ANTHROPIC_SSE, "text/event-stream", "auto-sse");
}

/// An unmeterable path under `provider: auto` must pass through and stay
/// unmetered: no parser is guessed from the body, and no token headers are
/// injected.
#[test]
fn auto_unmeterable_path_passes_through_unmetered() {
    let backend = Backend::fixed(OPENAI_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = load_example_config(
        "token-counting-auto.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/models", "{}"));
    assert_eq!(parse_status(&raw), 200);
    assert_eq!(parse_body(&raw), OPENAI_JSON, "body should pass through unchanged");
    assert!(
        parse_header(&raw, "praxis-token-input").is_none(),
        "praxis-token-input must be absent on an unmeterable path"
    );
}

// -----------------------------------------------------------------------------
// Auto-dialect helpers
// -----------------------------------------------------------------------------

/// Send `body` to `path` through the token-counting-auto example with the
/// request's model set to `model`, then assert the example's /metrics
/// endpoint reports the body's usage counts under that model label.
fn auto_dialect_meters_usage(path: &str, body: &str, content_type: &str, model: &str) {
    let mut backend = Backend::fixed(body).header("content-type", content_type);
    if content_type.contains("event-stream") {
        backend = backend.header("cache-control", "no-cache");
    }
    let backend = backend.start_with_shutdown();
    let proxy_port = free_port();
    let config = load_example_config(
        "token-counting-auto.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend.port())]),
    );
    let proxy = start_proxy(&config);

    let request = if content_type.contains("event-stream") {
        format!(r#"{{"model":"{model}","stream":true}}"#)
    } else {
        format!(r#"{{"model":"{model}"}}"#)
    };
    let raw = http_send(proxy.addr(), &json_post(path, &request));
    assert_eq!(parse_status(&raw), 200, "the {model} request should pass through");
    assert_eq!(parse_body(&raw), body, "body should pass through unchanged");

    // Every dialect fixture above reports the same counts: 10 in, 20 out.
    // load_example_config reassigns metrics_address to a fresh free port, so
    // scrape the address the config actually carries, not the patched 9901.
    let admin = config
        .admin
        .metrics_address
        .clone()
        .expect("token-counting-auto.yaml sets admin.metrics_address");
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let (_, metrics) = http_get(&admin, "/metrics", None);
        let input = counter_value(&metrics, "praxis_ai_prompt_tokens_total", model);
        let output = counter_value(&metrics, "praxis_ai_output_tokens_total", model);
        if let (Some(input), Some(output)) = (input, output) {
            assert_eq!(
                (input, output),
                (10, 20),
                "auto must meter {model} from its dialect's usage format:\n{metrics}"
            );
            return;
        }
        assert!(
            Instant::now() < deadline,
            "usage for model {model} never appeared in /metrics:\n{metrics}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Read a labeled `praxis_ai_*` counter from a /metrics scrape, if present.
fn counter_value(metrics: &str, name: &str, model: &str) -> Option<u64> {
    metrics
        .lines()
        .find(|l| {
            l.starts_with(name) && l.contains(&format!(r#"model="{model}""#)) && l.contains(r#"cluster="backend""#)
        })
        .and_then(|l| l.rsplit(' ').next())
        .and_then(|v| v.parse().ok())
}

// -----------------------------------------------------------------------------
// Example config model-labeled metrics
// -----------------------------------------------------------------------------

#[test]
fn example_config_token_metrics_carry_promoted_model_label() {
    let backend = Backend::fixed(OPENAI_JSON)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let (port, admin) = (free_port(), free_port());

    let yaml = std::fs::read_to_string(example_config_path("token-counting.yaml")).expect("read example");
    let patched = allow_loopback_endpoints(&patch_yaml(
        &yaml,
        port,
        &HashMap::from([("127.0.0.1:3000", backend.port()), ("127.0.0.1:9901", admin)]),
    ));
    let mut proxy = PraxisProcess::spawn(&patched, &format!("127.0.0.1:{port}"));

    let raw = http_send(
        &format!("127.0.0.1:{port}"),
        &json_post("/v1/chat/completions", r#"{"model":"gpt-4","messages":[]}"#),
    );
    assert_eq!(parse_status(&raw), 200, "example config should proxy the request");
    assert_eq!(parse_body(&raw), OPENAI_JSON, "body should pass through unchanged");

    // token_count emits praxis_ai_* metrics whose model label comes from the
    // model_to_header-promoted body model, never a raw client X-Model header.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let (_, metrics) = http_get(&format!("127.0.0.1:{admin}"), "/metrics", None);
        let labeled = metrics.lines().any(|l| {
            l.starts_with("praxis_ai_prompt_tokens_total")
                && l.contains(r#"model="gpt-4""#)
                && l.contains(r#"cluster="backend""#)
        });
        if labeled {
            assert!(
                !metrics
                    .lines()
                    .any(|l| l.starts_with("praxis_ai_") && l.contains(r#"model="unknown""#)),
                "no praxis_ai_* metric should carry the unknown model label:\n{metrics}"
            );
            let status = proxy.terminate();
            assert!(
                status.success(),
                "graceful shutdown should exit zero ({status}):\n{}",
                proxy.logs()
            );
            return;
        }
        assert!(
            Instant::now() < deadline,
            "promoted model label never appeared in /metrics:\n{metrics}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}
