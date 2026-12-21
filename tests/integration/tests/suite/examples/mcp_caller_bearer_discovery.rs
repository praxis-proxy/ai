// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the mcp-caller-bearer-discovery example config.
//!
//! Before discovery, `policy` validates the caller's original `Authorization`
//! bearer against the shared resource audience and leaves the header unchanged.
//! `cluster-status` opts in with
//! `discovery_auth: caller_bearer` and has no service credential configured;
//! `docs` keeps the default `discovery_auth: shared` and gets a static
//! credential from `discovery.outbound_filters`. These tests prove the
//! caller's own bearer reaches the opted-in backend (never the shared
//! backend's static credential, and never vice versa), that discovery is
//! cached per caller for that backend, that a missing/invalid/wrong-audience
//! bearer is denied before any discovery or cache lookup, that every page of
//! a paginated private listing carries the same bearer, and that `tools/call`
//! can discover the opted-in backend on demand — without this feature
//! changing how `tools/call` itself forwards credentials.

use std::{
    collections::HashMap,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use openssl::{hash::MessageDigest, pkey::PKey, sign::Signer};
use praxis_test_utils::{
    McpMockConfig, McpMockServerGuard, McpRecordedRequest, McpToolFixture, ProxyGuard, example_config_path, free_port,
    http_send, parse_body, parse_status, patch_yaml, start_mcp_mock_server_with_config, start_proxy,
};
use serde_json::json;
use tempfile::TempDir;

use super::mcp_broker::{stateless_rpc_body, stateless_rpc_body_with_params};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Shared HS256 secret for the test's policy document.
const JWT_SECRET: &str = "praxis-caller-bearer-test-secret-not-for-production-use";
/// Trusted issuer asserted in minted test tokens.
const JWT_ISSUER: &str = "https://idp.test.local";
/// Audience the policy requires.
const JWT_AUDIENCE: &str = "mcp-caller-discovery";
/// Static service credential `discovery.outbound_filters` injects for the
/// shared `docs` server.
const SHARED_SERVICE_BEARER: &str = "docs-service-credential";
/// Default `discovery.max_age_ms` in the shipped example, large enough that
/// tests not exercising expiry never rediscover mid-test.
const DEFAULT_MAX_AGE_MS: u64 = 300_000;

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn tools_list_merges_private_and_shared_catalogs_with_correct_bearers() {
    let private = start_mcp_mock_server_with_config(McpMockConfig {
        require_authorization: true,
        tools: vec![McpToolFixture::new("pod_status")],
        ..McpMockConfig::default()
    });
    let shared = start_mcp_mock_server_with_config(McpMockConfig {
        tools: vec![McpToolFixture::new("search_docs")],
        ..McpMockConfig::default()
    });
    let gateway = Gateway::start(private, shared, DEFAULT_MAX_AGE_MS);
    let alice = token("alice");

    let raw = gateway.tools_list(Some(&alice));
    assert_eq!(
        parse_status(&raw),
        200,
        "a verified caller's tools/list should succeed: {raw}"
    );

    let names = exposed_tool_names(&json_body(&raw));
    assert!(names.contains(&"cluster_pod_status".to_owned()), "{names:?}");
    assert!(names.contains(&"docs_search_docs".to_owned()), "{names:?}");

    let private_list = recorded_request(&gateway.private, "tools/list");
    assert_authorization(&private_list, &format!("Bearer {alice}"));
    let service_bearer = format!("Bearer {SHARED_SERVICE_BEARER}");
    let shared_list = recorded_request(&gateway.shared, "tools/list");
    assert_authorization(&shared_list, &service_bearer);

    let raw = gateway.tools_call(&alice, "docs_search_docs");
    assert_eq!(parse_status(&raw), 200, "the shared tool call should succeed: {raw}");
    let shared_call = recorded_request(&gateway.shared, "tools/call");
    assert_authorization(&shared_call, &service_bearer);
}

#[test]
fn distinct_callers_get_isolated_private_catalogs_and_reuse_the_shared_listing() {
    let alice = token("alice");
    let bob = token("bob");
    let private = start_mcp_mock_server_with_config(McpMockConfig {
        require_authorization: true,
        tools_by_bearer: HashMap::from([
            (format!("Bearer {alice}"), vec![McpToolFixture::new("alice_dashboard")]),
            (format!("Bearer {bob}"), vec![McpToolFixture::new("bob_dashboard")]),
        ]),
        ..McpMockConfig::default()
    });
    let shared = start_mcp_mock_server_with_config(McpMockConfig {
        tools: vec![McpToolFixture::new("search_docs")],
        ..McpMockConfig::default()
    });
    let gateway = Gateway::start(private, shared, DEFAULT_MAX_AGE_MS);

    let alice_names = exposed_tool_names(&json_body(&gateway.tools_list(Some(&alice))));
    assert!(
        alice_names.contains(&"cluster_alice_dashboard".to_owned()),
        "{alice_names:?}"
    );
    assert!(
        !alice_names.contains(&"cluster_bob_dashboard".to_owned()),
        "{alice_names:?}"
    );

    let bob_names = exposed_tool_names(&json_body(&gateway.tools_list(Some(&bob))));
    assert!(bob_names.contains(&"cluster_bob_dashboard".to_owned()), "{bob_names:?}");
    assert!(
        !bob_names.contains(&"cluster_alice_dashboard".to_owned()),
        "{bob_names:?}"
    );

    assert_eq!(
        gateway.private.method_count("tools/list"),
        2,
        "each caller's first request discovers the private server separately"
    );
    assert_eq!(
        gateway.shared.method_count("tools/list"),
        1,
        "the shared server's listing is cached once and reused across callers"
    );
}

#[test]
fn a_second_token_for_the_same_subject_gets_its_own_private_catalog() {
    let token_a = token_with_claim("alice", "jti", "token-a");
    let token_b = token_with_claim("alice", "jti", "token-b");
    let private = start_mcp_mock_server_with_config(McpMockConfig {
        require_authorization: true,
        tools_by_bearer: HashMap::from([
            (format!("Bearer {token_a}"), vec![McpToolFixture::new("laptop_session")]),
            (format!("Bearer {token_b}"), vec![McpToolFixture::new("phone_session")]),
        ]),
        ..McpMockConfig::default()
    });
    let shared = start_mcp_mock_server_with_config(McpMockConfig::default());
    let gateway = Gateway::start(private, shared, DEFAULT_MAX_AGE_MS);

    let names_a = exposed_tool_names(&json_body(&gateway.tools_list(Some(&token_a))));
    let names_b = exposed_tool_names(&json_body(&gateway.tools_list(Some(&token_b))));
    assert!(names_a.contains(&"cluster_laptop_session".to_owned()), "{names_a:?}");
    assert!(names_b.contains(&"cluster_phone_session".to_owned()), "{names_b:?}");
    assert_ne!(
        names_a, names_b,
        "two distinct bearers for the same subject must not share a cached catalog"
    );
    assert_eq!(
        gateway.private.method_count("tools/list"),
        2,
        "the cache key must be the bearer fingerprint, not the subject"
    );
}

#[test]
fn warm_cache_reuses_the_listing_then_refreshes_after_expiry() {
    let private = start_mcp_mock_server_with_config(McpMockConfig {
        require_authorization: true,
        tools: vec![McpToolFixture::new("pod_status")],
        ..McpMockConfig::default()
    });
    let shared = start_mcp_mock_server_with_config(McpMockConfig::default());
    let gateway = Gateway::start(private, shared, 150);
    let alice = token("alice");

    assert_eq!(parse_status(&gateway.tools_list(Some(&alice))), 200);
    assert_eq!(
        gateway.private.method_count("tools/list"),
        1,
        "a cold cache discovers once"
    );

    assert_eq!(parse_status(&gateway.tools_list(Some(&alice))), 200);
    assert_eq!(
        gateway.private.method_count("tools/list"),
        1,
        "a warm cache serves without rediscovery"
    );

    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(parse_status(&gateway.tools_list(Some(&alice))), 200);
    assert_eq!(
        gateway.private.method_count("tools/list"),
        2,
        "a listing past max_age_ms is rediscovered"
    );
}

#[test]
fn missing_invalid_and_wrong_audience_bearers_are_denied_before_any_discovery() {
    let private = start_mcp_mock_server_with_config(McpMockConfig {
        require_authorization: true,
        tools: vec![McpToolFixture::new("pod_status")],
        ..McpMockConfig::default()
    });
    let shared = start_mcp_mock_server_with_config(McpMockConfig::default());
    let gateway = Gateway::start(private, shared, DEFAULT_MAX_AGE_MS);
    let alice = token("alice");

    // Warm the cache with a verified caller first: the checks below must
    // still deny on a warm cache, not just a cold one.
    assert_eq!(parse_status(&gateway.tools_list(Some(&alice))), 200);
    assert_eq!(gateway.private.method_count("tools/list"), 1);
    assert_eq!(gateway.shared.method_count("tools/list"), 1);

    let missing = gateway.tools_list(None);
    assert_eq!(
        parse_status(&missing),
        401,
        "a missing bearer must be denied: {missing}"
    );

    let mut tampered = alice.clone();
    tampered.push_str("-tampered");
    let invalid = gateway.tools_list(Some(&tampered));
    assert_eq!(
        parse_status(&invalid),
        401,
        "an invalid signature must be denied: {invalid}"
    );

    let wrong_audience = mint_hs256_jwt(&json!({
        "iss": JWT_ISSUER,
        "aud": "some-other-service",
        "sub": "alice",
        "iat": now_unix(),
        "exp": now_unix() + 300,
    }));
    let bad_audience = gateway.tools_list(Some(&wrong_audience));
    assert_eq!(
        parse_status(&bad_audience),
        401,
        "a wrong audience must be denied: {bad_audience}"
    );

    assert_eq!(
        gateway.private.method_count("tools/list"),
        1,
        "none of the three denials may run private discovery, warm cache or not"
    );
    assert_eq!(
        gateway.shared.method_count("tools/list"),
        1,
        "none of the three denials may run shared discovery either"
    );
}

#[test]
fn private_discovery_pages_all_carry_the_callers_bearer() {
    let private = start_mcp_mock_server_with_config(McpMockConfig {
        require_authorization: true,
        tools: vec![McpToolFixture::new("pod_status"), McpToolFixture::new("node_status")],
        page_size: Some(1),
        ..McpMockConfig::default()
    });
    let shared = start_mcp_mock_server_with_config(McpMockConfig::default());
    let gateway = Gateway::start(private, shared, DEFAULT_MAX_AGE_MS);
    let alice = token("alice");

    let names = exposed_tool_names(&json_body(&gateway.tools_list(Some(&alice))));
    assert!(names.contains(&"cluster_pod_status".to_owned()), "{names:?}");
    assert!(names.contains(&"cluster_node_status".to_owned()), "{names:?}");

    let pages: Vec<McpRecordedRequest> = gateway
        .private
        .received_requests()
        .into_iter()
        .filter(|r| r.json_rpc_method.as_deref() == Some("tools/list"))
        .collect();
    assert_eq!(
        pages.len(),
        2,
        "two tools behind a page size of one need two backend pages"
    );
    let bearer = format!("Bearer {alice}");
    for page in &pages {
        assert_authorization(page, &bearer);
    }
}

#[test]
fn tools_call_discovers_the_private_server_on_demand() {
    let private = start_mcp_mock_server_with_config(McpMockConfig {
        require_authorization: true,
        tools: vec![McpToolFixture::new("pod_status")],
        ..McpMockConfig::default()
    });
    let shared = start_mcp_mock_server_with_config(McpMockConfig::default());
    let gateway = Gateway::start(private, shared, DEFAULT_MAX_AGE_MS);
    let alice = token("alice");

    // No prior tools/list: the first contact with the private server is this
    // tools/call, which must discover its listing to route by exposed name.
    let raw = gateway.tools_call(&alice, "cluster_pod_status");
    assert_eq!(
        parse_status(&raw),
        200,
        "a tools/call for an undiscovered caller_bearer tool should still resolve: {raw}"
    );
    assert_eq!(gateway.private.tool_call_count("pod_status"), 1);
    let private_call = recorded_request(&gateway.private, "tools/call");
    assert_authorization(&private_call, &format!("Bearer {alice}"));
    assert_eq!(
        gateway.private.method_count("tools/list"),
        1,
        "tools/call must discover the server's listing to route by exposed name"
    );
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// The example gateway with its two MCP backends.
struct Gateway {
    _policy_dir: TempDir,
    proxy: ProxyGuard,
    private: McpMockServerGuard,
    shared: McpMockServerGuard,
}

impl Gateway {
    /// Start the real `mcp-caller-bearer-discovery.yaml` example, pointed at
    /// `private`/`shared` mock servers and a test-generated policy document
    /// whose secret this test knows, with `discovery.max_age_ms` patched to
    /// `max_age_ms`.
    fn start(private: McpMockServerGuard, shared: McpMockServerGuard, max_age_ms: u64) -> Self {
        let (policy_dir, policy_path) = write_policy();
        let yaml = std::fs::read_to_string(example_config_path("mcp-caller-bearer-discovery.yaml")).unwrap();
        let yaml = replace_once(
            &yaml,
            "examples/configs/mcp-caller-bearer-discovery.ppe.yaml",
            &policy_path,
        );
        let yaml = replace_once(&yaml, "max_age_ms: 300000", &format!("max_age_ms: {max_age_ms}"));
        let yaml = patch_yaml(
            &yaml,
            free_port(),
            &HashMap::from([("127.0.0.1:3001", private.port()), ("127.0.0.1:3002", shared.port())]),
        );
        let proxy = start_proxy(&praxis_core::config::Config::from_yaml(&yaml).unwrap());
        Self {
            _policy_dir: policy_dir,
            proxy,
            private,
            shared,
        }
    }

    /// Send a `tools/list` request, optionally bearing `token`.
    fn tools_list(&self, token: Option<&str>) -> String {
        let body = stateless_rpc_body(1, "tools/list");
        http_send(self.proxy.addr(), &stateless_request(token, "tools/list", None, &body))
    }

    /// Send a `tools/call` for `exposed_name`, bearing `token`.
    fn tools_call(&self, token: &str, exposed_name: &str) -> String {
        let params = format!(r#""name":"{exposed_name}","arguments":{{}}"#);
        let body = stateless_rpc_body_with_params(2, "tools/call", &params);
        http_send(
            self.proxy.addr(),
            &stateless_request(Some(token), "tools/call", Some(exposed_name), &body),
        )
    }
}

/// Copy the example policy with a test issuer and signing key.
fn write_policy() -> (TempDir, String) {
    let dir = TempDir::new().expect("create tempdir");
    let path = dir.path().join("policy.yaml");
    let yaml = std::fs::read_to_string(example_config_path("mcp-caller-bearer-discovery.ppe.yaml"))
        .expect("read example policy");
    let yaml = replace_once(&yaml, "https://idp.example.com", JWT_ISSUER);
    let yaml = replace_once(&yaml, "REPLACE-WITH-A-RANDOM-SHARED-SECRET", JWT_SECRET);
    std::fs::write(&path, yaml).expect("write policy document");
    (dir, path.to_str().expect("utf8 path").to_owned())
}

/// `yaml` with its one occurrence of `from` replaced by `to`.
fn replace_once(yaml: &str, from: &str, to: &str) -> String {
    assert!(yaml.contains(from), "the edit must apply to the example: {from}");
    yaml.replacen(from, to, 1)
}

/// Mint an HS256 JWT signed with [`JWT_SECRET`] over the given claims.
fn mint_hs256_jwt(claims: &serde_json::Value) -> String {
    let encode =
        |value: &serde_json::Value| URL_SAFE_NO_PAD.encode(serde_json::to_vec(value).expect("serialize JWT part"));
    let signing_input = format!("{}.{}", encode(&json!({"alg": "HS256", "typ": "JWT"})), encode(claims));

    let key = PKey::hmac(JWT_SECRET.as_bytes()).expect("HMAC key");
    let mut signer = Signer::new(MessageDigest::sha256(), &key).expect("HS256 signer");
    signer.update(signing_input.as_bytes()).expect("feed signing input");
    let signature = signer.sign_to_vec().expect("HMAC-SHA256 signature");

    format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(signature))
}

/// Seconds since the Unix epoch.
fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_secs()
}

/// A valid token for `subject`, verifiable by the test's policy document.
fn token(subject: &str) -> String {
    mint_hs256_jwt(&json!({
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "sub": subject,
        "iat": now_unix(),
        "exp": now_unix() + 300,
    }))
}

/// A valid token for `subject` carrying one extra claim, so two tokens for
/// the same subject have distinct raw values.
fn token_with_claim(subject: &str, claim: &str, value: &str) -> String {
    mint_hs256_jwt(&json!({
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "sub": subject,
        "iat": now_unix(),
        "exp": now_unix() + 300,
        claim: value,
    }))
}

/// Build a stateless MCP `POST /mcp`, optionally bearing `token` and naming
/// `mcp_name` (required for `tools/call`, absent for `tools/list`).
fn stateless_request(token: Option<&str>, method: &str, mcp_name: Option<&str>, body: &str) -> String {
    let mut req = format!(
        "POST /mcp HTTP/1.1\r\n\
         Host: localhost\r\n\
         Accept: application/json, text/event-stream\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         MCP-Protocol-Version: 2026-07-28\r\n\
         Mcp-Method: {method}\r\n",
        body.len(),
    );
    if let Some(token) = token {
        req.push_str(&format!("Authorization: Bearer {token}\r\n"));
    }
    if let Some(name) = mcp_name {
        req.push_str(&format!("Mcp-Name: {name}\r\n"));
    }
    req.push_str("Connection: close\r\n\r\n");
    req.push_str(body);
    req
}

/// The JSON-RPC body of `raw`.
fn json_body(raw: &str) -> serde_json::Value {
    serde_json::from_str(&parse_body(raw)).unwrap_or_else(|e| panic!("JSON-RPC body: {e}: {raw}"))
}

/// Exposed tool names from a `tools/list` JSON-RPC result.
fn exposed_tool_names(body: &serde_json::Value) -> Vec<String> {
    body["result"]["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("tools/list must return a tools array: {body}"))
        .iter()
        .map(|tool| tool["name"].as_str().expect("tool name").to_owned())
        .collect()
}

fn assert_authorization(req: &McpRecordedRequest, expected: &str) {
    let mut values = req
        .headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("authorization"));
    assert!(
        values.next().is_some_and(|(_, value)| value == expected) && values.next().is_none(),
        "backend must receive exactly one Authorization header with the intended credential"
    );
}

fn recorded_request(server: &McpMockServerGuard, method: &str) -> McpRecordedRequest {
    server
        .received_requests()
        .into_iter()
        .find(|r| r.json_rpc_method.as_deref() == Some(method))
        .unwrap_or_else(|| panic!("backend did not receive {method}"))
}
