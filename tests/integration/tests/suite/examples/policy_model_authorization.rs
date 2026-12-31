// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the `policy-model-authorization.yaml` example.
//!
//! `policy` authorizes the client-facing model, using the allowlist in
//! `policy-model-authorization.ppe.yaml`, ahead of `model_to_provider`. The
//! tests check which backend each request reaches and the error envelope a
//! denied client receives.

use std::{collections::HashMap, sync::Arc};

use praxis_core::config::Config;
use praxis_test_utils::{
    CapturedRequest, ProxyGuard, StatefulCapturingBackend, StatefulCapturingGuard, free_port, http_send, json_post,
    load_example_config, parse_body, parse_header, parse_status, start_proxy,
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn example_passes_production_pipeline_validation() {
    let config = config(free_port(), free_port());
    let health = Arc::new(HashMap::new());
    let kv_stores = praxis_core::kv::KvStoreRegistry::new();
    let client = praxis_test_utils::test_subrequest_client();
    let registry = praxis_ai::build_full_registry(&client);
    let inflight_registry = praxis_ai::InFlightRegistry::new();

    let result = praxis_ai::resolve_pipelines(&config, &registry, &health, &kv_stores, &inflight_registry, &client);

    assert!(
        result.is_ok(),
        "the server must accept the example's security filter placement: {:?}",
        result.err()
    );
}

#[test]
fn allowed_openai_model_reaches_openai_backend_with_target_model() {
    let gateway = Gateway::start();

    for path in ["/v1/chat/completions", "/v1/responses"] {
        let raw = gateway.post(path, r#"{"model":"gpt-4o-mini","messages":[]}"#);
        assert_eq!(parse_status(&raw), 200, "{path} must be admitted: {raw}");
        assert_eq!(
            parse_body(&raw),
            "openai-response",
            "{path} must reach the OpenAI cluster"
        );
    }

    let requests = gateway.openai.requests();
    assert_eq!(requests.len(), 2, "both OpenAI paths must be forwarded");
    for request in &requests {
        assert_eq!(
            forwarded_model(request),
            "gpt-4o-mini-2024-07-18",
            "model_to_provider must rewrite the authorized model on {}",
            request.uri
        );
    }
    assert!(
        gateway.anthropic.requests().is_empty(),
        "the Anthropic cluster must not be used"
    );
}

#[test]
fn allowed_anthropic_model_reaches_anthropic_backend_with_target_model() {
    let gateway = Gateway::start();

    for path in ["/v1/messages", "/v1/messages/count_tokens"] {
        let raw = gateway.post(path, r#"{"model":"claude-sonnet-4-5","max_tokens":16,"messages":[]}"#);
        assert_eq!(parse_status(&raw), 200, "{path} must be admitted: {raw}");
        assert_eq!(
            parse_body(&raw),
            "anthropic-response",
            "{path} must reach the Anthropic cluster"
        );
    }

    let requests = gateway.anthropic.requests();
    assert_eq!(requests.len(), 2, "both Anthropic paths must be forwarded");
    for request in &requests {
        assert_eq!(
            forwarded_model(request),
            "claude-sonnet-4-5-20250929",
            "model_to_provider must rewrite the authorized model on {}",
            request.uri
        );
    }
    assert!(
        gateway.openai.requests().is_empty(),
        "the OpenAI cluster must not be used"
    );
}

#[test]
fn unlisted_model_is_denied_on_both_protocols() {
    let gateway = Gateway::start();

    assert_denial(&gateway.post("/v1/chat/completions", r#"{"model":"gpt-4o","messages":[]}"#));
    assert_denial(&gateway.post("/v1/responses", r#"{"model":"gpt-4o","input":"hi"}"#));
    assert_denial(&gateway.post(
        "/v1/messages",
        r#"{"model":"claude-opus-4-1","max_tokens":16,"messages":[]}"#,
    ));

    gateway.assert_no_backend_contact();
}

#[test]
fn denied_streaming_request_receives_json_error_not_event_stream() {
    let gateway = Gateway::start();

    assert_denial(&gateway.post(
        "/v1/chat/completions",
        r#"{"model":"gpt-4o","stream":true,"messages":[]}"#,
    ));
    assert_denial(&gateway.post(
        "/v1/messages",
        r#"{"model":"claude-opus-4-1","stream":true,"max_tokens":16,"messages":[]}"#,
    ));

    gateway.assert_no_backend_contact();
}

#[test]
fn model_allowed_for_one_protocol_is_denied_on_the_other() {
    let gateway = Gateway::start();

    assert_denial(&gateway.post(
        "/v1/messages",
        r#"{"model":"gpt-4o-mini","max_tokens":16,"messages":[]}"#,
    ));
    assert_denial(&gateway.post("/v1/chat/completions", r#"{"model":"claude-sonnet-4-5","messages":[]}"#));

    gateway.assert_no_backend_contact();
}

#[test]
fn provider_target_model_cannot_bypass_the_allowlist() {
    let gateway = Gateway::start();

    assert_denial(&gateway.post(
        "/v1/messages",
        r#"{"model":"claude-sonnet-4-5-20250929","max_tokens":16,"messages":[]}"#,
    ));

    gateway.assert_no_backend_contact();
}

#[test]
fn request_without_a_model_fails_closed() {
    let gateway = Gateway::start();

    for path in ["/v1/chat/completions", "/v1/messages"] {
        let raw = gateway.post(path, r#"{"messages":[]}"#);
        assert_eq!(parse_status(&raw), 403, "{path} without a model must be refused: {raw}");
        assert_eq!(
            parse_header(&raw, "x-policy-violation").as_deref(),
            Some("llm.model_missing"),
            "{path} must name the missing-model violation: {raw}"
        );
    }

    gateway.assert_no_backend_contact();
}

#[test]
fn repeated_model_key_is_refused_before_authorization() {
    let gateway = Gateway::start();

    for path in ["/v1/chat/completions", "/v1/messages"] {
        let raw = gateway.post(
            path,
            r#"{"model":"claude-opus-4-1","model":"gpt-4o-mini","messages":[]}"#,
        );
        assert_eq!(
            parse_status(&raw),
            400,
            "{path} with a repeated model must be refused: {raw}"
        );
        assert_eq!(
            parse_header(&raw, "x-policy-violation").as_deref(),
            Some("llm.duplicate_key"),
            "{path} must name the duplicate-key violation: {raw}"
        );
    }

    gateway.assert_no_backend_contact();
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// The proxy and the two provider backends from the example.
struct Gateway {
    /// Backend bound to the `openai` cluster.
    openai: StatefulCapturingGuard,

    /// Backend bound to the `anthropic` cluster.
    anthropic: StatefulCapturingGuard,

    /// Proxy running the example config.
    proxy: ProxyGuard,
}

impl Gateway {
    /// Start both backends and the proxy with the example config.
    fn start() -> Self {
        let openai = capturing_backend("openai-response");
        let anthropic = capturing_backend("anthropic-response");
        let proxy = start_proxy(&config(openai.port(), anthropic.port()));
        Self {
            openai,
            anthropic,
            proxy,
        }
    }

    /// Send a JSON POST to the proxy and return the raw response.
    fn post(&self, path: &str, body: &str) -> String {
        http_send(self.proxy.addr(), &json_post(path, body))
    }

    /// Assert that no request reached either provider.
    fn assert_no_backend_contact(&self) {
        assert!(
            self.openai.requests().is_empty(),
            "a refused request must not reach the OpenAI cluster"
        );
        assert!(
            self.anthropic.requests().is_empty(),
            "a refused request must not reach the Anthropic cluster"
        );
    }
}

/// Start a backend that answers two requests with `response` and records them.
fn capturing_backend(response: &str) -> StatefulCapturingGuard {
    StatefulCapturingBackend::new(vec![(200, response.to_owned()), (200, response.to_owned())]).start_with_shutdown()
}

/// Load the example, binding each cluster to its own capturing backend.
fn config(openai_port: u16, anthropic_port: u16) -> Config {
    load_example_config(
        "policy-model-authorization.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", openai_port), ("127.0.0.1:3002", anthropic_port)]),
    )
}

/// Return the `model` a backend received.
fn forwarded_model(request: &CapturedRequest) -> String {
    let body: serde_json::Value = serde_json::from_str(&request.body).expect("forwarded body must be JSON");
    body["model"]
        .as_str()
        .expect("forwarded body must carry a model")
        .to_owned()
}

/// Assert a model denial that both OpenAI and Anthropic clients parse.
///
/// Anthropic clients read the top-level `type` and `error.type`; OpenAI
/// clients read `error.message`, `error.type`, `error.code`, and `error.param`.
fn assert_denial(raw: &str) {
    assert_eq!(parse_status(raw), 403, "the model must be denied: {raw}");
    assert_eq!(
        parse_header(raw, "x-policy-violation").as_deref(),
        Some("model_not_allowed"),
        "the denial must come from the policy allowlist: {raw}"
    );
    let content_type = parse_header(raw, "content-type").unwrap_or_default();
    assert!(
        content_type.starts_with("application/json"),
        "a denial must be JSON, not {content_type:?}: {raw}"
    );
    let body: serde_json::Value =
        serde_json::from_str(&parse_body(raw)).unwrap_or_else(|e| panic!("denial body must be JSON ({e}): {raw}"));
    assert_eq!(body["type"], "error", "Anthropic envelope type: {body}");
    let error = &body["error"];
    assert_eq!(error["type"], "permission_error", "error type: {body}");
    assert_eq!(error["code"], "model_not_allowed", "OpenAI error code: {body}");
    assert_eq!(error["param"], "model", "OpenAI error param: {body}");
    assert!(error["message"].is_string(), "error message: {body}");
}
