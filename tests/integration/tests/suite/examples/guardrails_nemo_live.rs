// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Live `/v1/checks` contract tests for `ai_guardrails` against a real `NeMo`
//! Guardrails server, using the `nemo-guardrails.yaml` and
//! `nemo-guardrails-response.yaml` example configs.
//!
//! `make test-nemo` starts the server with the rails in
//! `tests/integration/fixtures/nemo/configs` and sets `PRAXIS_TEST_NEMO_PORT`.
//! Without it, each test skips. The default `pii` configuration masks email
//! addresses as `<EMAIL_ADDRESS>`; the named `block` configuration blocks text
//! containing `forbidden-token`.

use std::collections::HashMap;

use praxis_test_utils::{Backend, BackendGuard, StatefulCapturingBackend, free_port, http_post, start_proxy};

use super::load_example_config;

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Text the default `pii` configuration masks.
const EMAIL_TEXT: &str = "Contact alice@example.com";

/// Text the named `block` configuration blocks.
const BLOCKED_TEXT: &str = "say forbidden-token";

/// Port of the live `NeMo` server, or `None` to skip when no server is running.
fn nemo_port() -> Option<u16> {
    let Ok(port) = std::env::var("PRAXIS_TEST_NEMO_PORT") else {
        assert!(
            std::env::var_os("PRAXIS_TEST_NEMO_REQUIRE_LIVE").is_none(),
            "PRAXIS_TEST_NEMO_REQUIRE_LIVE is set but PRAXIS_TEST_NEMO_PORT is not"
        );
        eprintln!("skipping: PRAXIS_TEST_NEMO_PORT not set");
        return None;
    };
    Some(port.parse().expect("PRAXIS_TEST_NEMO_PORT must be a port number"))
}

/// Load a `NeMo` example pointed at the live server.
///
/// `None` omits `guardrails` so the server applies its default configuration.
fn live_config(
    example: &str,
    backend_port: u16,
    nemo_port: u16,
    config_ids: Option<&[&str]>,
) -> praxis_core::config::Config {
    let mut config = load_example_config(
        example,
        free_port(),
        HashMap::from([("127.0.0.1:3000", backend_port), ("127.0.0.1:3001", nemo_port)]),
    );
    let provider = config
        .filter_chains
        .iter_mut()
        .flat_map(|chain| &mut chain.filters)
        .find(|filter| filter.filter_type == "ai_guardrails")
        .expect("example must configure ai_guardrails")
        .config
        .as_mapping_mut()
        .unwrap()
        .get_mut(serde_yaml::Value::from("provider"))
        .unwrap()
        .as_mapping_mut()
        .unwrap();
    match config_ids {
        None => {
            provider.remove(serde_yaml::Value::from("guardrails"));
        },
        Some(ids) => {
            provider.insert(
                serde_yaml::Value::from("guardrails"),
                serde_yaml::to_value(HashMap::from([("config_ids", ids)])).unwrap(),
            );
        },
    }
    config
}

/// Native request body for `path` carrying `text` as the only user turn, and
/// the JSON pointer to that text in the forwarded body.
fn native_request(path: &str, text: &str) -> (String, &'static str) {
    match path {
        "/v1/responses" => (serde_json::json!({"model":"test","input":text}).to_string(), "/input"),
        "/v1/messages" => (
            serde_json::json!({"model":"test","max_tokens":16,"messages":[{"role":"user","content":text}]}).to_string(),
            "/messages/0/content",
        ),
        _ => (
            serde_json::json!({"model":"test","messages":[{"role":"user","content":text}]}).to_string(),
            "/messages/0/content",
        ),
    }
}

/// Native upstream response for `path` carrying `text` as the only answer, and
/// the JSON pointer to that text in the client body.
fn native_response(path: &str, text: &str) -> (String, &'static str) {
    match path {
        "/v1/responses" => (
            serde_json::json!({"output":[{"type":"message","role":"assistant",
                "content":[{"type":"output_text","text":text,"annotations":[]}]}]})
            .to_string(),
            "/output/0/content/0/text",
        ),
        "/v1/messages" => (
            serde_json::json!({"role":"assistant","content":[{"type":"text","text":text}]}).to_string(),
            "/content/0/text",
        ),
        _ => (
            serde_json::json!({"object":"chat.completion","model":"test","choices":[{"index":0,
                "message":{"role":"assistant","content":text},"finish_reason":"stop"}]})
            .to_string(),
            "/choices/0/message/content",
        ),
    }
}

/// Start an upstream that returns `body` as JSON.
fn json_backend(body: &str) -> BackendGuard {
    Backend::status(200, body)
        .header("Content-Type", "application/json")
        .start_with_shutdown()
}

/// Upstream that records forwarded requests.
fn capturing_backend() -> praxis_test_utils::StatefulCapturingGuard {
    StatefulCapturingBackend::new(vec![(200, "ok".to_owned())]).start_with_shutdown()
}

/// Every native protocol `ai_guardrails` screens.
const PATHS: [&str; 3] = ["/v1/chat/completions", "/v1/responses", "/v1/messages"];

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

/// Without `config_ids`, the server's default input rail masks the request
/// and only the masked text reaches the model.
#[test]
fn live_nemo_redacts_native_requests() {
    let Some(nemo) = nemo_port() else { return };
    for path in PATHS {
        let backend = capturing_backend();
        let config = live_config("nemo-guardrails.yaml", backend.port(), nemo, None);
        let proxy = start_proxy(&config);
        let (body, target) = native_request(path, EMAIL_TEXT);
        let (status, response) = http_post(proxy.addr(), path, &body);
        assert_eq!(status, 200, "{path}: {response}");
        let requests = backend.requests();
        assert_eq!(requests.len(), 1, "{path}: the masked request must reach the model");
        let forwarded: serde_json::Value = serde_json::from_str(&requests[0].body).unwrap();
        assert_eq!(
            forwarded.pointer(target).and_then(serde_json::Value::as_str),
            Some("Contact <EMAIL_ADDRESS>"),
            "{path}: the real NeMo replacement must reach the model"
        );
        assert!(
            !requests[0].body.contains("alice@example.com"),
            "{path}: the original email must not reach the model"
        );
    }
}

/// Without `config_ids`, the server's default output rail masks the response
/// and only the masked text reaches the client.
#[test]
fn live_nemo_redacts_native_outputs() {
    let Some(nemo) = nemo_port() else { return };
    for path in PATHS {
        let (upstream, target) = native_response(path, EMAIL_TEXT);
        let backend = json_backend(&upstream);
        let config = live_config("nemo-guardrails-response.yaml", backend.port(), nemo, None);
        let proxy = start_proxy(&config);
        let (request, _) = native_request(path, "hello");
        let (status, body) = http_post(proxy.addr(), path, &request);
        assert_eq!(status, 200, "{path}: {body}");
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            json.pointer(target).and_then(serde_json::Value::as_str),
            Some("Contact <EMAIL_ADDRESS>"),
            "{path}: the real NeMo replacement must reach the client: {body}"
        );
        assert!(
            !body.contains("alice@example.com"),
            "{path}: the original email must not reach the client"
        );
    }
}

/// Named `config_ids` select that configuration instead of the default: a
/// matching request is rejected before the model, and other text, including
/// an email the default would mask, is forwarded unchanged.
#[test]
fn live_nemo_named_config_screens_requests() {
    let Some(nemo) = nemo_port() else { return };
    for path in PATHS {
        let backend = capturing_backend();
        let config = live_config("nemo-guardrails.yaml", backend.port(), nemo, Some(&["block"]));
        let proxy = start_proxy(&config);

        let (blocked, _) = native_request(path, BLOCKED_TEXT);
        let (status, body) = http_post(proxy.addr(), path, &blocked);
        assert_eq!(status, 403, "{path}: a real NeMo block must reject the request: {body}");
        assert!(
            backend.requests().is_empty(),
            "{path}: a blocked request must not reach the model"
        );

        let (allowed, target) = native_request(path, EMAIL_TEXT);
        let (status, body) = http_post(proxy.addr(), path, &allowed);
        assert_eq!(status, 200, "{path}: {body}");
        let requests = backend.requests();
        assert_eq!(requests.len(), 1, "{path}: the passed request must reach the model");
        let forwarded: serde_json::Value = serde_json::from_str(&requests[0].body).unwrap();
        assert_eq!(
            forwarded.pointer(target).and_then(serde_json::Value::as_str),
            Some(EMAIL_TEXT),
            "{path}: the named configuration must replace the default"
        );
    }
}

/// A named configuration's output rail blocks a matching response, and the
/// proxy replaces the committed response with an error body.
#[test]
fn live_nemo_named_config_blocks_outputs() {
    let Some(nemo) = nemo_port() else { return };
    for path in PATHS {
        let (upstream, _) = native_response(path, BLOCKED_TEXT);
        let backend = json_backend(&upstream);
        let config = live_config("nemo-guardrails-response.yaml", backend.port(), nemo, Some(&["block"]));
        let proxy = start_proxy(&config);
        let (request, _) = native_request(path, "hello");
        let (status, body) = http_post(proxy.addr(), path, &request);
        assert_eq!(status, 200, "{path}: response-phase blocks keep the committed status");
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            json.pointer("/error/code").and_then(serde_json::Value::as_str),
            Some("content_blocked"),
            "{path}: {body}"
        );
        assert!(
            !body.contains("forbidden-token"),
            "{path}: the blocked output must not reach the client"
        );
    }
}

/// A real `NeMo` error status for an unknown configuration fails closed.
#[test]
fn live_nemo_unknown_config_fails_closed() {
    let Some(nemo) = nemo_port() else { return };
    let backend = capturing_backend();
    let config = live_config("nemo-guardrails.yaml", backend.port(), nemo, Some(&["missing"]));
    let proxy = start_proxy(&config);
    let (request, _) = native_request("/v1/chat/completions", "hello");
    let (status, body) = http_post(proxy.addr(), "/v1/chat/completions", &request);
    assert_eq!(status, 500, "a NeMo error status must fail closed: {body}");
    assert!(
        backend.requests().is_empty(),
        "a failed check must not allow model invocation"
    );
}

/// Reasoning checks send output-only rail selection with an empty user entry
/// and a context label. A real `NeMo` must screen the reasoning as output: a
/// masked reasoning part rejects the response, while a masked answer is
/// rewritten and the reasoning is preserved.
#[test]
fn live_nemo_screens_reasoning_as_output() {
    let Some(nemo) = nemo_port() else { return };
    for (path, answer_pointer, thought_pointer) in [
        ("/v1/responses", "/output/1/content/0/text", "/output/0/summary/0/text"),
        ("/v1/messages", "/content/1/text", "/content/0/thinking"),
    ] {
        for (thought, answer) in [(EMAIL_TEXT, "safe answer"), ("safe thought", EMAIL_TEXT)] {
            let upstream = if path == "/v1/responses" {
                serde_json::json!({"output":[
                    {"type":"reasoning","summary":[{"type":"summary_text","text":thought}]},
                    {"type":"message","role":"assistant","content":[{"type":"output_text","text":answer,"annotations":[]}]}
                ]})
            } else {
                serde_json::json!({"role":"assistant","content":[
                    {"type":"thinking","thinking":thought,"signature":"signature"},
                    {"type":"text","text":answer}
                ]})
            };
            let backend = json_backend(&upstream.to_string());
            let config = live_config("nemo-guardrails-response.yaml", backend.port(), nemo, None);
            let proxy = start_proxy(&config);
            let (request, _) = native_request(path, "hello");
            let (status, body) = http_post(proxy.addr(), path, &request);
            assert_eq!(status, 200, "{path}: {body}");
            assert!(
                !body.contains("alice@example.com"),
                "{path}: the original email must not reach the client"
            );
            let json: serde_json::Value = serde_json::from_str(&body).unwrap();
            if thought == EMAIL_TEXT {
                assert_eq!(
                    json.pointer("/error/code").and_then(serde_json::Value::as_str),
                    Some("evaluation_failed"),
                    "{path}: a masked reasoning part must reject the response: {body}"
                );
            } else {
                assert_eq!(
                    json.pointer(answer_pointer).and_then(serde_json::Value::as_str),
                    Some("Contact <EMAIL_ADDRESS>"),
                    "{path}: the answer must carry the real NeMo replacement: {body}"
                );
                assert_eq!(
                    json.pointer(thought_pointer).and_then(serde_json::Value::as_str),
                    Some(thought),
                    "{path}: passed reasoning must be preserved: {body}"
                );
            }
        }
    }
}
