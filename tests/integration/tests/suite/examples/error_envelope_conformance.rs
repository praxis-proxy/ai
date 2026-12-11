// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Pinned-schema conformance for the shared OpenAI error envelope.
//!
//! Every translator that produces OpenAI Chat Completions errors emits the
//! same envelope (`apis/src/openai/error_envelope.rs`), whose member contract
//! is the pinned `ErrorResponse`/`Error` schema. These tests replay the issue
//! #1752 scenario — a Bedrock 429 reaching the client with `param` missing —
//! plus the Azure and Vertex error paths, through the shipped example
//! configs, and validate the downstream envelope against the pinned schema
//! with the extract-referenced-blocks loader (`praxis_test_utils::openapi`).

use std::{collections::HashMap, sync::LazyLock};

use jsonschema::{Draft, Validator};
use praxis_test_utils::{
    Backend, free_port, http_send, json_post,
    openapi::{component_schema_closure, parse_document},
    parse_body, parse_header, parse_status, start_proxy,
};

use super::load_example_config;

/// Validator built from the repository's pinned OpenAI error contract.
static ERROR_RESPONSE_VALIDATOR: LazyLock<Validator> = LazyLock::new(|| {
    let spec_source = include_str!("../../../../../docs/conformance/specs/openai-openapi.yaml");
    let document = parse_document(spec_source).expect("pinned OpenAI OpenAPI document should parse");
    let selected =
        component_schema_closure(&document, &["ErrorResponse"]).expect("error schema references should resolve");
    let mut schema = serde_json::to_value(selected.get("ErrorResponse").expect("ErrorResponse should exist"))
        .expect("error schema should convert to JSON");
    let schemas = selected
        .into_iter()
        .map(|(name, schema)| {
            serde_json::to_value(schema)
                .map(|schema| (name, schema))
                .expect("referenced error schema should convert to JSON")
        })
        .collect::<serde_json::Map<_, _>>();
    let schema_object = schema
        .as_object_mut()
        .expect("ErrorResponse should be an object schema");
    schema_object.insert("components".to_owned(), serde_json::json!({ "schemas": schemas }));

    jsonschema::options()
        .with_draft(Draft::Draft7)
        .build(&schema)
        .expect("ErrorResponse should compile")
});

/// Assert the envelope satisfies the pinned schema, reporting every violation.
fn assert_error_response_schema(response: &serde_json::Value) {
    let errors: Vec<_> = ERROR_RESPONSE_VALIDATOR.iter_errors(response).collect();
    assert!(
        errors.is_empty(),
        "translated error violates the pinned OpenAI schema: {}",
        errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")
    );
}

/// Assert the full shared member set on a translated error envelope.
fn assert_shared_envelope(response: &serde_json::Value, error_type: &str, code: &str) {
    assert_error_response_schema(response);
    let error = response["error"]
        .as_object()
        .unwrap_or_else(|| panic!("error must be an object, got: {response}"));
    let mut members: Vec<_> = error.keys().collect();
    members.sort();
    assert_eq!(
        members,
        ["code", "message", "param", "type"],
        "the shared envelope carries exactly the pinned members, got: {response}"
    );
    assert_eq!(response["error"]["type"], error_type, "envelope: {response}");
    assert_eq!(response["error"]["code"], code, "envelope: {response}");
    assert!(response["error"]["param"].is_null(), "envelope: {response}");
}

// -----------------------------------------------------------------------------
// Bedrock — the issue #1752 scenario
// -----------------------------------------------------------------------------

/// Start the Bedrock Converse example proxy against `backend_port`.
fn bedrock_proxy(backend_port: u16) -> praxis_test_utils::ProxyGuard {
    let proxy_port = free_port();

    let path = praxis_test_utils::example_config_path("bedrock/chat-completions-to-converse.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let patched = praxis_test_utils::patch_yaml(&yaml, proxy_port, &HashMap::from([("127.0.0.1:3000", backend_port)]))
        .replace(
            "access_key_env_var: AWS_ACCESS_KEY_ID",
            "access_key_env_var: CARGO_PKG_NAME",
        )
        .replace(
            "secret_key_env_var: AWS_SECRET_ACCESS_KEY",
            "secret_key_env_var: CARGO_MANIFEST_DIR",
        );
    let config = praxis_core::config::Config::from_yaml(&patched)
        .unwrap_or_else(|e| panic!("parse bedrock/chat-completions-to-converse.yaml: {e}"));
    start_proxy(&config)
}

/// Bedrock throttles with a flat `{"message": ...}` body and HTTP 429.
fn bedrock_throttling_request() -> String {
    serde_json::json!({
        "model": "anthropic.claude-3-haiku-20240307-v1:0",
        "messages": [{"role": "user", "content": "What is the capital of France?"}]
    })
    .to_string()
}

#[test]
fn bedrock_429_envelope_matches_pinned_schema() {
    // The exact #1752 scenario: a Bedrock ThrottlingException surfaced to a
    // Chat Completions client previously omitted `param`, violating the
    // pinned ErrorResponse schema.
    let backend = Backend::status(429, r#"{"message":"Too many requests"}"#)
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy = bedrock_proxy(backend.port());

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/chat/completions", &bedrock_throttling_request()),
    );
    assert_eq!(parse_status(&raw), 429, "upstream throttling status should survive");

    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error body should be JSON");
    assert_shared_envelope(&response, "rate_limit_error", "rate_limit_exceeded");
    assert_eq!(response["error"]["message"], "Too many requests");
}

#[test]
fn bedrock_unparseable_error_body_uses_fallback_envelope() {
    let backend = Backend::status(503, "service unavailable")
        .header("content-type", "text/plain")
        .start_with_shutdown();
    let proxy = bedrock_proxy(backend.port());

    let raw = http_send(
        proxy.addr(),
        &json_post("/v1/chat/completions", &bedrock_throttling_request()),
    );
    assert_eq!(parse_status(&raw), 503);

    let response: serde_json::Value =
        serde_json::from_str(&parse_body(&raw)).expect("fallback error body should be JSON");
    assert_shared_envelope(&response, "server_error", "service_unavailable");
    assert_eq!(
        response["error"]["message"],
        "Bedrock returned HTTP 503 Service Unavailable"
    );
}

// -----------------------------------------------------------------------------
// Azure
// -----------------------------------------------------------------------------

fn azure_proxy(backend_port: u16) -> praxis_test_utils::ProxyGuard {
    let proxy_port = free_port();
    let config = load_example_config(
        "azure/chat-completions-to-openai.yaml",
        proxy_port,
        HashMap::from([("my-resource.openai.azure.com:443", backend_port)]),
    );
    start_proxy(&config)
}

#[test]
fn azure_4xx_envelope_matches_pinned_schema() {
    let azure_error = serde_json::json!({
        "error": {
            "message": "The API deployment for this resource does not exist.",
            "type": null,
            "code": "DeploymentNotFound",
            "innererror": {"code": "DeploymentNotFound"}
        }
    });
    let backend = Backend::status(404, &azure_error.to_string())
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    assert_eq!(parse_status(&raw), 404);

    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error body should be JSON");
    // The Azure-native code is replaced by the shared table's 404 row and
    // `innererror` disappears by construction.
    assert_shared_envelope(&response, "invalid_request_error", "model_not_found");
    assert_eq!(
        response["error"]["message"],
        "The API deployment for this resource does not exist."
    );
}

#[test]
fn azure_unparseable_error_body_uses_fallback_envelope() {
    let backend = Backend::status(400, "<html>bad request</html>")
        .header("content-type", "text/html")
        .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    assert_eq!(parse_status(&raw), 400);

    let response: serde_json::Value =
        serde_json::from_str(&parse_body(&raw)).expect("fallback error body should be JSON");
    assert_shared_envelope(&response, "invalid_request_error", "invalid_request");
    assert_eq!(response["error"]["message"], "Azure returned HTTP 400 Bad Request");
    assert_eq!(
        parse_header(&raw, "content-type").as_deref(),
        Some("application/json"),
        "the rebuilt envelope must be labeled application/json"
    );
}

/// `gzip` of `{"error":{"message":"Upstream gateway returned an invalid
/// response.","code":"BadGateway"}}` — produced once, offline, so the fixture
/// carries no runtime compression dependency.
const GZIPPED_AZURE_ERROR: &[u8] = &[
    0x1F, 0x8B, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0x25, 0xCB, 0xCD, 0x09, 0x80, 0x30, 0x0C, 0x06, 0xD0,
    0x55, 0x42, 0xCE, 0xE2, 0x00, 0x3D, 0x7A, 0x71, 0x02, 0x07, 0x08, 0xF6, 0xA3, 0x14, 0xEC, 0x0F, 0x49, 0x55, 0xA4,
    0x74, 0x77, 0x11, 0xDF, 0xFD, 0x75, 0x86, 0x6A, 0x51, 0x76, 0x9D, 0x13, 0xCC, 0x24, 0x80, 0x1D, 0x6F, 0xD5, 0x9A,
    0x42, 0x12, 0x05, 0x69, 0xB8, 0xE5, 0x21, 0x45, 0x3B, 0x35, 0xC3, 0x93, 0x64, 0x8A, 0xF9, 0x92, 0x23, 0x7A, 0x52,
    0x58, 0x2D, 0xD9, 0x30, 0xF3, 0xC4, 0x7B, 0xF1, 0xDF, 0x5B, 0xC4, 0xAF, 0xFF, 0xE0, 0x31, 0x5E, 0xAE, 0x13, 0xD0,
    0xC7, 0x5A, 0x00, 0x00, 0x00,
];

#[test]
fn azure_gzipped_error_body_reaches_client_as_plain_json() {
    let backend = Backend::status_bytes(502, GZIPPED_AZURE_ERROR.to_vec())
        .header("content-type", "application/json")
        .header("content-encoding", "gzip")
        .start_with_shutdown();
    let proxy = azure_proxy(backend.port());

    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", body));
    assert_eq!(parse_status(&raw), 502);

    assert_eq!(
        parse_header(&raw, "content-encoding"),
        None,
        "the stale gzip label must be removed so the client decodes the error as plain JSON"
    );
    assert_eq!(parse_header(&raw, "content-type").as_deref(), Some("application/json"));

    let response: serde_json::Value =
        serde_json::from_str(&parse_body(&raw)).expect("rebuilt error body should be plain JSON");
    assert_shared_envelope(&response, "server_error", "internal_error");
    assert_eq!(response["error"]["message"], "Azure returned HTTP 502 Bad Gateway");
}

// -----------------------------------------------------------------------------
// Vertex
// -----------------------------------------------------------------------------

fn vertex_proxy(backend_port: u16) -> praxis_test_utils::ProxyGuard {
    let proxy_port = free_port();
    let config = load_example_config(
        "vertex/chat-completions-to-gemini.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend_port)]),
    );
    start_proxy(&config)
}

#[test]
fn vertex_4xx_envelope_matches_pinned_schema() {
    let vertex_error = serde_json::json!({
        "error": {
            "code": 429,
            "message": "Resource has been exhausted.",
            "status": "RESOURCE_EXHAUSTED"
        }
    });
    let backend = Backend::status(429, &vertex_error.to_string())
        .header("content-type", "application/json")
        .start_with_shutdown();
    let proxy = vertex_proxy(backend.port());

    let request = r#"{"model":"gemini-2.0-flash","messages":[{"role":"user","content":"Hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", request));
    assert_eq!(parse_status(&raw), 429);

    let response: serde_json::Value = serde_json::from_str(&parse_body(&raw)).expect("error body should be JSON");
    // The Vertex gRPC status code (resource_exhausted) is replaced by the
    // shared table's 429 row; the upstream message survives verbatim.
    assert_shared_envelope(&response, "rate_limit_error", "rate_limit_exceeded");
    assert_eq!(response["error"]["message"], "Resource has been exhausted.");
}

#[test]
fn vertex_unparseable_error_body_uses_fallback_envelope() {
    let backend = Backend::status(500, "<html>internal</html>")
        .header("content-type", "text/html")
        .start_with_shutdown();
    let proxy = vertex_proxy(backend.port());

    let request = r#"{"model":"gemini-2.0-flash","messages":[{"role":"user","content":"Hi"}]}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", request));
    assert_eq!(parse_status(&raw), 500);

    let response: serde_json::Value =
        serde_json::from_str(&parse_body(&raw)).expect("fallback error body should be JSON");
    assert_shared_envelope(&response, "server_error", "internal_error");
    assert_eq!(
        response["error"]["message"],
        "Vertex returned HTTP 500 Internal Server Error"
    );
}
