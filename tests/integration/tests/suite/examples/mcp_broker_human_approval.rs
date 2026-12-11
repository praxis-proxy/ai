// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional tests for the mcp-broker-human-approval example config.
//!
//! The `/mcp` chain runs `mcp` (classifier), `policy`, then the `mcp` broker
//! with backend sessions. `policy` holds `ops_restart_service` for an OIDC
//! CIBA approval. The test plays the identity provider, so it decides when
//! the approver answers and whether they approve, and it inspects what the
//! MCP server and the client received.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use openssl::{hash::MessageDigest, pkey::PKey, rsa::Rsa, sign::Signer};
use praxis_test_utils::{
    McpMockConfig, McpMockServerGuard, McpToolFixture, StatefulCapturingGuard, example_config_path, free_port,
    http_send, parse_body, parse_header, parse_status, patch_yaml, start_body_aware_backend,
    start_mcp_mock_server_with_config, start_proxy,
};
use tempfile::TempDir;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Broker name of the tool the policy holds for approval.
const SENSITIVE_TOOL: &str = "ops_restart_service";

/// Broker name of the tool the policy allows without approval.
const PLAIN_TOOL: &str = "ops_get_status";

/// The approver the policy names, echoed by the identity provider.
const APPROVER: &str = "oncall@example.com";

/// Request id the identity provider assigns to the approval.
const AUTH_REQ_ID: &str = "ciba-req-1";

/// JSON-RPC code `policy` returns while an approval is pending.
const PENDING: i64 = -32120;

/// Header a client echoes to continue a pending approval.
const ELICITATION_HEADER: &str = "X-Policy-Elicitation-Id";

/// Subject of the caller that asks for the sensitive tool.
const CALLER: &str = "alice";

/// Arguments within the approval scope (`args.instances <= 3`).
const IN_SCOPE: &str = r#"{"service":"billing","instances":2}"#;

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn approved_call_runs_once_on_retry_in_the_same_session() {
    let gateway = Gateway::start();
    let session = gateway.initialize();

    let first = gateway.call(&session, 2, SENSITIVE_TOOL, None);
    let elicitation_id = assert_pending(&first);
    assert_eq!(elicitation_id, AUTH_REQ_ID, "the pending result names the approval");
    assert_eq!(gateway.idp.backchannel_requests(), 1, "one approval is requested");
    assert_eq!(
        gateway.server.method_count("tools/call"),
        0,
        "nothing reaches the server before approval"
    );
    assert_eq!(
        gateway.server.method_count("initialize"),
        0,
        "no backend session is opened before approval"
    );

    let waiting = gateway.call(&session, 3, SENSITIVE_TOOL, Some(&elicitation_id));
    assert_eq!(assert_pending(&waiting), elicitation_id, "still pending");
    assert_eq!(gateway.server.method_count("tools/call"), 0, "{waiting}");

    gateway.idp.answer(Answer::Approved);
    let other = gateway.call_as(
        Caller {
            subject: "mallory",
            session: &session,
            arguments: IN_SCOPE,
        },
        4,
        SENSITIVE_TOOL,
        Some(&elicitation_id),
    );
    assert!(
        json_body(&other)["error"].is_object(),
        "another caller cannot redeem the approval: {other}"
    );
    assert_eq!(gateway.server.method_count("tools/call"), 0, "{other}");

    let approved = gateway.call(&session, 4, SENSITIVE_TOOL, Some(&elicitation_id));
    assert_eq!(parse_status(&approved), 200, "{approved}");
    let body = json_body(&approved);
    assert_eq!(body["id"], 4, "{body}");
    assert!(
        body["result"]["content"][0]["text"]
            .as_str()
            .is_some_and(|text| text.contains("mock result for restart_service")),
        "the client receives the tool result: {body}"
    );
    assert_eq!(gateway.idp.backchannel_requests(), 1, "a retry opens no new approval");
    assert_eq!(gateway.server.tool_call_count("restart_service"), 1, "exactly one call");
    assert_eq!(
        gateway.server.session_ids_for("tools/call"),
        vec![Some("mock-mcp-session-1".to_owned())],
        "the call runs in the gateway session's backend session"
    );

    let replay = gateway.call(&session, 5, SENSITIVE_TOOL, Some(&elicitation_id));
    assert!(
        json_body(&replay)["error"].is_object(),
        "an approval admits one call: {replay}"
    );
    assert_eq!(
        gateway.server.tool_call_count("restart_service"),
        1,
        "a replayed approval never reaches the server"
    );
}

#[test]
fn denied_approval_never_reaches_the_server() {
    let gateway = Gateway::start();
    let session = gateway.initialize();

    let first = gateway.call(&session, 2, SENSITIVE_TOOL, None);
    let elicitation_id = assert_pending(&first);

    gateway.idp.answer(Answer::Denied);
    let denied = gateway.call(&session, 3, SENSITIVE_TOOL, Some(&elicitation_id));
    assert_eq!(parse_status(&denied), 200, "{denied}");
    let body = json_body(&denied);
    assert_eq!(body["id"], 3, "{body}");
    assert!(body["result"].is_null(), "no tool result: {body}");
    assert!(
        body["error"]["code"].as_i64().is_some_and(|code| code != PENDING),
        "a denial is a final error, not pending: {body}"
    );

    let again = gateway.call(&session, 4, SENSITIVE_TOOL, Some(&elicitation_id));
    assert!(json_body(&again)["error"].is_object(), "{again}");
    assert_eq!(
        gateway.server.method_count("tools/call"),
        0,
        "a denied call never reaches the server"
    );
    assert_eq!(gateway.server.method_count("initialize"), 0, "{again}");
}

#[test]
fn tool_without_approval_runs_directly() {
    let gateway = Gateway::start();
    let session = gateway.initialize();

    let raw = gateway.call(&session, 2, PLAIN_TOOL, None);
    assert_eq!(parse_status(&raw), 200, "{raw}");
    let body = json_body(&raw);
    assert!(
        body["result"]["content"][0]["text"]
            .as_str()
            .is_some_and(|text| text.contains("mock result for get_status")),
        "{body}"
    );
    assert_eq!(gateway.server.tool_call_count("get_status"), 1);
    assert_eq!(
        gateway.idp.backchannel_requests(),
        0,
        "a tool without an approval rule never contacts the identity provider"
    );

    let first = gateway.call(&session, 3, SENSITIVE_TOOL, None);
    assert_pending(&first);
    let raw = gateway.call(&session, 4, PLAIN_TOOL, None);
    assert!(
        json_body(&raw)["result"].is_object(),
        "a pending approval does not hold other tools: {raw}"
    );
    assert_eq!(gateway.server.tool_call_count("get_status"), 2);
    assert_eq!(gateway.server.tool_call_count("restart_service"), 0);
}

#[test]
fn approval_scope_refuses_a_retry_with_more_instances() {
    let gateway = Gateway::start();
    let session = gateway.initialize();
    let alice = |arguments| Caller {
        subject: CALLER,
        session: &session,
        arguments,
    };

    let first = gateway.call_as(alice(IN_SCOPE), 2, SENSITIVE_TOOL, None);
    let elicitation_id = assert_pending(&first);
    gateway.idp.answer(Answer::Approved);

    let widened = gateway.call_as(
        alice(r#"{"service":"billing","instances":10}"#),
        3,
        SENSITIVE_TOOL,
        Some(&elicitation_id),
    );
    let body = json_body(&widened);
    assert!(body["result"].is_null(), "no tool result: {body}");
    assert!(
        body["error"]["code"].as_i64().is_some_and(|code| code != PENDING),
        "an approval does not admit arguments outside its scope: {body}"
    );
    assert_eq!(
        gateway.server.method_count("tools/call"),
        0,
        "the widened call never reaches the server"
    );

    let original = gateway.call_as(alice(IN_SCOPE), 4, SENSITIVE_TOOL, Some(&elicitation_id));
    assert!(
        json_body(&original)["error"].is_object(),
        "the refused retry spends the approval: {original}"
    );
    assert_eq!(gateway.server.method_count("tools/call"), 0, "{original}");
}

#[test]
fn approval_scope_bounds_arguments_without_pinning_them() {
    let gateway = Gateway::start();
    let session = gateway.initialize();
    let alice = |arguments| Caller {
        subject: CALLER,
        session: &session,
        arguments,
    };

    let first = gateway.call_as(alice(r#"{"service":"billing","instances":1}"#), 2, SENSITIVE_TOOL, None);
    let elicitation_id = assert_pending(&first);
    gateway.idp.answer(Answer::Approved);

    let changed = gateway.call_as(
        alice(r#"{"service":"search","instances":3}"#),
        3,
        SENSITIVE_TOOL,
        Some(&elicitation_id),
    );
    assert!(
        json_body(&changed)["result"].is_object(),
        "changed arguments inside the scope are admitted: {changed}"
    );
    let forwarded: Vec<serde_json::Value> = gateway
        .server
        .received_requests()
        .into_iter()
        .filter(|request| request.tool_name.as_deref() == Some("restart_service"))
        .map(|request| serde_json::from_str::<serde_json::Value>(&request.body).unwrap()["params"]["arguments"].clone())
        .collect();
    assert_eq!(
        forwarded,
        vec![serde_json::json!({ "service": "search", "instances": 3 })],
        "the server runs the retried arguments, not the ones the approval was requested for"
    );
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// The example gateway with its MCP server and identity provider.
struct Gateway {
    /// Policy document and public key patched for the test identity provider.
    _policy_dir: TempDir,

    /// The test's OIDC CIBA identity provider.
    idp: IdentityProvider,

    /// Running proxy.
    proxy: praxis_test_utils::ProxyGuard,

    /// Key that signs caller tokens.
    signing_key: PKey<openssl::pkey::Private>,

    /// MCP server behind the broker.
    server: McpMockServerGuard,
}

impl Gateway {
    /// Start the example with a session-enforcing MCP server.
    fn start() -> Self {
        let server = start_mcp_mock_server_with_config(McpMockConfig {
            enforce_sessions: true,
            tools: vec![
                McpToolFixture::new("get_status"),
                McpToolFixture::new("restart_service"),
            ],
            ..McpMockConfig::default()
        });
        let idp = IdentityProvider::start();
        let signing_key = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
        let (policy_dir, policy_path) = write_policy(idp.port(), &signing_key);
        let yaml = std::fs::read_to_string(example_config_path("mcp-broker-human-approval.yaml")).unwrap();
        let yaml = replace_once(
            &yaml,
            "examples/configs/mcp-broker-human-approval.ppe.yaml",
            &policy_path,
        );
        let yaml = patch_yaml(&yaml, free_port(), &HashMap::from([("127.0.0.1:3001", server.port())]));
        let proxy = start_proxy(&praxis_core::config::Config::from_yaml(&yaml).unwrap());
        Self {
            _policy_dir: policy_dir,
            idp,
            proxy,
            server,
            signing_key,
        }
    }

    /// Open a gateway session and return its `Mcp-Session-Id`.
    fn initialize(&self) -> String {
        let raw = http_send(
            self.proxy.addr(),
            &mcp_post(
                &self.token(CALLER),
                None,
                None,
                r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}"#,
            ),
        );
        assert_eq!(parse_status(&raw), 200, "initialize should pass the policy: {raw}");
        parse_header(&raw, "mcp-session-id").expect("gateway session must be issued")
    }

    /// Send `tools/call` for `tool` as [`CALLER`] in `session`, echoing `elicitation_id`.
    fn call(&self, session: &str, id: u64, tool: &str, elicitation_id: Option<&str>) -> String {
        let caller = Caller {
            subject: CALLER,
            session,
            arguments: IN_SCOPE,
        };
        self.call_as(caller, id, tool, elicitation_id)
    }

    /// Send `tools/call` for `tool` as `caller`, echoing `elicitation_id`.
    fn call_as(&self, caller: Caller<'_>, id: u64, tool: &str, elicitation_id: Option<&str>) -> String {
        let body = format!(
            r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"{tool}","arguments":{arguments}}}}}"#,
            arguments = caller.arguments,
        );
        http_send(
            self.proxy.addr(),
            &mcp_post(&self.token(caller.subject), Some(caller.session), elicitation_id, &body),
        )
    }

    /// An RS256 caller token for `subject` that the example policy accepts.
    fn token(&self, subject: &str) -> String {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let claims = serde_json::json!({
            "iss": "https://idp.example.com",
            "aud": "mcp-gateway",
            "sub": subject,
            "iat": now,
            "exp": now + 600,
        });
        let encode = |value: &serde_json::Value| URL_SAFE_NO_PAD.encode(value.to_string());
        let input = format!(
            "{}.{}",
            encode(&serde_json::json!({ "alg": "RS256", "typ": "JWT" })),
            encode(&claims)
        );
        let mut signer = Signer::new(MessageDigest::sha256(), &self.signing_key).unwrap();
        signer.update(input.as_bytes()).unwrap();
        format!("{input}.{}", URL_SAFE_NO_PAD.encode(signer.sign_to_vec().unwrap()))
    }
}

/// Who sends a `tools/call`, in which gateway session, with which arguments.
#[derive(Clone, Copy)]
struct Caller<'a> {
    /// Subject of the caller's token.
    subject: &'a str,

    /// Gateway `Mcp-Session-Id`.
    session: &'a str,

    /// JSON object sent as `params.arguments`.
    arguments: &'a str,
}

/// The approver's answer the identity provider reports on the next poll.
#[derive(Clone, Copy)]
enum Answer {
    /// The approver has not answered.
    Pending,

    /// The approver approved.
    Approved,

    /// The approver denied.
    Denied,
}

/// OIDC CIBA identity provider in poll mode.
struct IdentityProvider {
    /// The approver's current answer.
    answer: Arc<Mutex<Answer>>,

    /// Running backend capturing every request.
    backend: StatefulCapturingGuard,
}

impl IdentityProvider {
    /// Start the provider with no answer yet.
    fn start() -> Self {
        let answer = Arc::new(Mutex::new(Answer::Pending));
        let shared = Arc::clone(&answer);
        let backend = start_body_aware_backend(move |body| {
            if body.contains("login_hint=") {
                return (
                    200,
                    serde_json::json!({ "auth_req_id": AUTH_REQ_ID, "expires_in": 300, "interval": 1 }).to_string(),
                );
            }
            let answer = *shared.lock().unwrap();
            match answer {
                Answer::Pending => (400, r#"{"error":"authorization_pending"}"#.to_owned()),
                Answer::Denied => (400, r#"{"error":"access_denied"}"#.to_owned()),
                Answer::Approved => (200, approved_token()),
            }
        });
        Self { answer, backend }
    }

    /// Record the approver's answer.
    fn answer(&self, answer: Answer) {
        *self.answer.lock().unwrap() = answer;
    }

    /// Number of backchannel authentication requests received.
    fn backchannel_requests(&self) -> usize {
        self.backend
            .requests()
            .iter()
            .filter(|request| request.uri == "/ciba/auth")
            .count()
    }

    /// Bound port.
    fn port(&self) -> u16 {
        self.backend.port()
    }
}

/// Token response for an approved request, naming the approver.
fn approved_token() -> String {
    let encode = |value: serde_json::Value| URL_SAFE_NO_PAD.encode(value.to_string());
    let token = format!(
        "{}.{}.signature",
        encode(serde_json::json!({ "alg": "none" })),
        encode(serde_json::json!({ "preferred_username": APPROVER })),
    );
    serde_json::json!({ "access_token": token, "token_type": "Bearer", "expires_in": 60 }).to_string()
}

/// Write the example policy pointed at the identity provider on `port`,
/// trusting caller tokens signed by `key`.
fn write_policy(port: u16, key: &PKey<openssl::pkey::Private>) -> (TempDir, String) {
    let dir = TempDir::new().unwrap();
    let public_key = dir.path().join("idp-public.pem");
    std::fs::write(&public_key, key.public_key_to_pem().unwrap()).unwrap();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/configs/mcp-broker-human-approval.ppe.yaml");
    let yaml = std::fs::read_to_string(path).unwrap();
    let yaml = yaml.replace("127.0.0.1:8090", &format!("127.0.0.1:{port}"));
    let yaml = replace_once(
        &yaml,
        "kind: env_var\n        name: CIBA_CLIENT_SECRET",
        "kind: literal\n        secret: test-secret",
    );
    let yaml = replace_once(&yaml, "/etc/praxis/idp-public.pem", &public_key.to_string_lossy());
    let policy = dir.path().join("policy.yaml");
    std::fs::write(&policy, yaml).unwrap();
    let policy = policy.to_string_lossy().into_owned();
    (dir, policy)
}

/// `yaml` with its one occurrence of `from` replaced by `to`.
fn replace_once(yaml: &str, from: &str, to: &str) -> String {
    assert!(yaml.contains(from), "the edit must apply to the example: {from}");
    yaml.replacen(from, to, 1)
}

/// A `/mcp` POST bearing `token`, with optional session and elicitation headers.
fn mcp_post(token: &str, session: Option<&str>, elicitation_id: Option<&str>, body: &str) -> String {
    let mut headers = format!("Authorization: Bearer {token}\r\n");
    if let Some(session) = session {
        headers.push_str(&format!("Mcp-Session-Id: {session}\r\n"));
    }
    if let Some(id) = elicitation_id {
        headers.push_str(&format!("{ELICITATION_HEADER}: {id}\r\n"));
    }
    format!(
        "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Accept: application/json, text/event-stream\r\n{headers}\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

/// The JSON-RPC body of `raw`.
fn json_body(raw: &str) -> serde_json::Value {
    serde_json::from_str(&parse_body(raw)).unwrap_or_else(|e| panic!("JSON-RPC body: {e}: {raw}"))
}

/// Assert `raw` is a pending approval and return its elicitation id.
fn assert_pending(raw: &str) -> String {
    assert_eq!(parse_status(raw), 200, "{raw}");
    let body = json_body(raw);
    assert_eq!(body["error"]["code"], PENDING, "pending approval: {body}");
    body["error"]["data"]["elicitation_id"]
        .as_str()
        .unwrap_or_else(|| panic!("pending result names its approval: {body}"))
        .to_owned()
}
