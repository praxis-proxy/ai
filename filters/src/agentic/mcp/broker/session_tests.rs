// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Unit tests for current-profile backend session routing, driven through a
//! scripted [`McpBackendClient`] mock.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use async_trait::async_trait;
use bytes::Bytes;
use http::HeaderValue;
use praxis_filter::{FilterAction, HttpFilter};

use super::{
    BackendSessions, McpBrokerFilter,
    backend::{
        BackendCallout, BackendInit, BackendTarget, InitializeFailure, IssuedSession, McpBackendClient, McpBackendError,
    },
    config::{McpBrokerConfig, build_config},
    discovery::{ListingScope, McpToolPages},
};

// -----------------------------------------------------------------------------
// Mock Client
// -----------------------------------------------------------------------------

/// Scripted backend client recording every lifecycle exchange.
#[derive(Default)]
struct MockBackend {
    /// Recorded `(exchange, cluster, detail)` tuples.
    calls: Mutex<Vec<(String, String, String)>>,
    /// Sessions minted so far.
    minted: AtomicUsize,
    /// Error returned by `initialize`, when set.
    initialize_error: Mutex<Option<McpBackendError>>,
    /// A failing `initialize` reports that it issued this session first.
    initialize_issued: Option<&'static str>,
    /// Error returned by `send_initialized`, when set.
    initialized_error: Mutex<Option<McpBackendError>>,
    /// Delay applied to `initialize`.
    initialize_delay: Option<std::time::Duration>,
    /// When set, `initialize` signals the first notify once it starts and
    /// then waits for the second before completing.
    initialize_gate: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
    /// When set, `terminate` signals the first notify once it starts and
    /// then waits for the second before completing.
    terminate_gate: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
    /// Mint no session id (stateless backend).
    sessionless: bool,
    /// Version the backend negotiates instead of echoing the requested one.
    negotiated_version: Option<&'static str>,
}

impl MockBackend {
    fn count(&self, exchange: &str) -> usize {
        self.calls
            .lock()
            .unwrap()
            .iter()
            .filter(|(e, ..)| e == exchange)
            .count()
    }

    fn record(&self, exchange: &str, target: BackendTarget<'_>, detail: String) {
        self.calls
            .lock()
            .unwrap()
            .push((exchange.to_owned(), target.cluster.to_string(), detail));
    }
}

/// Session tests configure no discovery, so no listing is ever requested.
#[async_trait]
impl McpToolPages for MockBackend {
    async fn list_tools_page(
        &self,
        _target: BackendTarget<'_>,
        _scope: ListingScope<'_>,
        _cursor: Option<String>,
        _callout: &BackendCallout,
    ) -> Result<praxis_ai_apis::mcp_session::McpToolPage<serde_json::Value>, McpBackendError> {
        Err(McpBackendError::Transport)
    }

    async fn list_prompts_page(
        &self,
        _target: BackendTarget<'_>,
        _scope: ListingScope<'_>,
        _cursor: Option<String>,
        _callout: &BackendCallout,
    ) -> Result<praxis_ai_apis::mcp_session::McpToolPage<serde_json::Value>, McpBackendError> {
        Err(McpBackendError::Transport)
    }
}

#[async_trait]
impl McpBackendClient for MockBackend {
    async fn initialize(
        &self,
        target: BackendTarget<'_>,
        protocol_version: &str,
        callout: &BackendCallout,
    ) -> Result<BackendInit, InitializeFailure> {
        let auth = callout
            .forwarded_headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        self.record("initialize", target, format!("{protocol_version}|{auth}"));
        if let Some(delay) = self.initialize_delay {
            tokio::time::sleep(delay).await;
        }
        if let Some((started, proceed)) = &self.initialize_gate {
            started.notify_one();
            proceed.notified().await;
        }
        let scripted = self.initialize_error.lock().unwrap().clone();
        if let Some(error) = scripted {
            return Err(InitializeFailure {
                error,
                issued: self.initialize_issued.map(|id| IssuedSession {
                    session_id: HeaderValue::from_static(id),
                    endpoint: Some(Arc::from("10.0.0.9:3001")),
                }),
            });
        }
        let n = self.minted.fetch_add(1, Ordering::SeqCst) + 1;
        Ok(BackendInit {
            protocol_version: Box::from(self.negotiated_version.unwrap_or(protocol_version)),
            session_id: (!self.sessionless).then(|| HeaderValue::from_str(&format!("backend-{n}")).unwrap()),
            endpoint: Some(Arc::from(format!("10.0.0.{n}:3001"))),
        })
    }

    async fn send_initialized(
        &self,
        target: BackendTarget<'_>,
        session: &BackendInit,
        _callout: &BackendCallout,
    ) -> Result<(), McpBackendError> {
        self.record("initialized", target, session_label(session));
        self.initialized_error.lock().unwrap().clone().map_or(Ok(()), Err)
    }

    async fn terminate(
        &self,
        target: BackendTarget<'_>,
        session: &BackendInit,
        callout: &BackendCallout,
    ) -> Result<(), McpBackendError> {
        let auth = callout
            .forwarded_headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        self.record("terminate", target, format!("{}|{auth}", session_label(session)));
        if let Some((started, proceed)) = &self.terminate_gate {
            started.notify_one();
            proceed.notified().await;
        }
        Ok(())
    }

    async fn terminate_issued(
        &self,
        target: BackendTarget<'_>,
        session: &IssuedSession,
        callout: &BackendCallout,
    ) -> Result<(), McpBackendError> {
        let auth = callout
            .forwarded_headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        let id = session.session_id.to_str().unwrap_or_default();
        let endpoint = session.endpoint.as_deref().unwrap_or_default();
        self.record("terminate_issued", target, format!("{id}|{endpoint}|{auth}"));
        Ok(())
    }
}

fn session_label(session: &BackendInit) -> String {
    session
        .session_id
        .as_ref()
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_owned()
}

// -----------------------------------------------------------------------------
// Fixtures
// -----------------------------------------------------------------------------

const SESSION_BROKER_YAML: &str = r#"
backend_sessions:
  max_sessions: 16
servers:
  - name: weather
    cluster: weather-mcp
    path: /weather/mcp
    tool_prefix: "weather_"
    tools:
      - name: get_weather
  - name: calendar
    cluster: calendar-mcp
    path: /mcp
    tool_prefix: "cal_"
    tools:
      - name: create_event
"#;

fn broker_with(mock: Arc<MockBackend>) -> McpBrokerFilter {
    broker_from_yaml(mock, SESSION_BROKER_YAML)
}

fn broker_from_yaml(mock: Arc<MockBackend>, yaml: &str) -> McpBrokerFilter {
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let servers = cfg.servers.clone();
    let (validated, catalog) = build_config(cfg).unwrap();
    let settings = validated.backend_sessions.clone().unwrap();
    let backend = BackendSessions::new(
        mock,
        Some(crate::isolated_subrequest_client(1)),
        &settings,
        validated.supported_versions.clone(),
    )
    .unwrap();
    *McpBrokerFilter::build(&validated, catalog, &servers, Some(backend), None)
}

fn call_request(session: Option<&str>, auth: Option<&str>) -> praxis_filter::Request {
    let mut req = crate::test_utils::make_request(http::Method::POST, "/mcp");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req.headers
        .insert("mcp-protocol-version", "2025-03-26".parse().unwrap());
    if let Some(session) = session {
        req.headers.insert("mcp-session-id", session.parse().unwrap());
    }
    if let Some(auth) = auth {
        req.headers.insert("authorization", auth.parse().unwrap());
    }
    req
}

fn call_body(tool: &str) -> Bytes {
    Bytes::from(format!(
        r#"{{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{{"name":"{tool}","arguments":{{"city":"Paris"}}}}}}"#
    ))
}

/// Outcome of one routed call.
struct Routed {
    action: FilterAction,
    body: Option<Bytes>,
    cluster: Option<String>,
    path: Option<String>,
    set_headers: Vec<(String, String)>,
    removed_headers: Vec<String>,
    pinned_endpoint: Option<String>,
}

async fn route(filter: &McpBrokerFilter, req: &praxis_filter::Request, tool: &str) -> Routed {
    let mut ctx = crate::test_utils::make_filter_context(req);
    ctx.current_filter_id = Some(0);
    let mut body = Some(call_body(tool));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    // Core runs a pre-read body before the header phase and rebuilds
    // `pinned_endpoint_address` empty for it; emulate both.
    ctx.pinned_endpoint_address = None;
    if matches!(action, FilterAction::Release) {
        let header_action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(header_action, FilterAction::Continue),
            "header phase must continue"
        );
    }
    Routed {
        action,
        body,
        cluster: ctx.cluster.as_deref().map(str::to_owned),
        path: ctx.rewritten_path.clone(),
        set_headers: ctx
            .request_headers_to_set
            .iter()
            .map(|(n, v)| (n.as_str().to_owned(), v.to_str().unwrap().to_owned()))
            .collect(),
        removed_headers: ctx
            .request_headers_to_remove
            .iter()
            .map(|n| n.as_str().to_owned())
            .collect(),
        pinned_endpoint: ctx.pinned_endpoint_address.as_deref().map(str::to_owned),
    }
}

/// Route a call, deliver an upstream response with `status`, and return the
/// response hook's action.
async fn route_with_response(
    filter: &McpBrokerFilter,
    req: &praxis_filter::Request,
    tool: &str,
    status: http::StatusCode,
) -> FilterAction {
    let mut ctx = crate::test_utils::make_filter_context(req);
    ctx.current_filter_id = Some(0);
    let mut body = Some(call_body(tool));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    let mut response = crate::test_utils::make_response();
    response.status = status;
    ctx.response_header = Some(&mut response);
    let response_action = filter.on_response(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Release), "call must be forwarded");
    response_action
}

/// Assert `action` replaces a backend `404` with the session-expired error.
fn assert_session_expired(action: &FilterAction) {
    let (status, body) = rejection_json(action);
    assert_eq!(status, 200, "a backend 404 must not reach the client");
    assert_eq!(body["id"], 9, "request id must be echoed");
    assert_eq!(body["error"]["code"], -32603, "session expiry must be -32603");
    assert_eq!(
        body["error"]["data"],
        serde_json::json!({ "server": "weather", "reason": "session_expired" }),
        "the error must name the server and the reason"
    );
}

/// Route a call that never gets a backend response, the way core finishes a
/// request after an upstream connect failure: the response hook runs without
/// headers during cleanup, then completion reports the proxy's `status`.
async fn route_without_response(filter: &McpBrokerFilter, req: &praxis_filter::Request, tool: &str, status: u16) {
    let mut ctx = crate::test_utils::make_filter_context(req);
    ctx.current_filter_id = Some(0);
    let mut body = Some(call_body(tool));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(matches!(action, FilterAction::Release), "call must be forwarded");
    let _cleanup = filter.on_response(&mut ctx).await.unwrap();
    assert!(
        filter.observes_request_completion(),
        "the broker must observe completion"
    );
    filter.on_request_complete(&mut ctx, status);
}

/// Let spawned background terminations run.
async fn settle() {
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
}

fn terminations(mock: &MockBackend) -> Vec<String> {
    mock.calls
        .lock()
        .unwrap()
        .iter()
        .filter(|(e, ..)| e == "terminate")
        .map(|(.., detail)| detail.clone())
        .collect()
}

async fn delete(filter: &McpBrokerFilter, session: &str, auth: Option<&str>) -> FilterAction {
    let mut req = crate::test_utils::make_request(http::Method::DELETE, "/mcp");
    req.headers.insert("mcp-session-id", session.parse().unwrap());
    if let Some(auth) = auth {
        req.headers.insert("authorization", auth.parse().unwrap());
    }
    let mut ctx = crate::test_utils::make_filter_context(&req);
    filter.on_request(&mut ctx).await.unwrap()
}

async fn get(filter: &McpBrokerFilter, session: &str) -> FilterAction {
    let mut req = crate::test_utils::make_request(http::Method::GET, "/mcp");
    req.headers.insert("mcp-session-id", session.parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    filter.on_request(&mut ctx).await.unwrap()
}

/// POST one JSON-RPC request with an optional gateway session.
async fn post(filter: &McpBrokerFilter, session: Option<&str>, body: &str) -> FilterAction {
    let req = call_request(session, None);
    let mut ctx = crate::test_utils::make_filter_context(&req);
    ctx.current_filter_id = Some(0);
    let mut body = Some(Bytes::from(body.to_owned()));
    filter.on_request_body(&mut ctx, &mut body, true).await.unwrap()
}

/// Run `initialize` and return the gateway session id the broker issued.
async fn issue(filter: &McpBrokerFilter) -> String {
    let action = post(
        filter,
        None,
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#,
    )
    .await;
    let FilterAction::Reject(rejection) = action else {
        panic!("initialize must answer locally");
    };
    rejection
        .headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("mcp-session-id"))
        .map(|(_, value)| value.clone())
        .expect("initialize must issue a gateway session")
}

fn status_of(action: &FilterAction) -> Option<u16> {
    match action {
        FilterAction::Reject(rejection) => Some(rejection.status),
        _ => None,
    }
}

fn header<'a>(routed: &'a Routed, name: &str) -> Option<&'a str> {
    routed
        .set_headers
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.as_str())
}

fn rejection_json(action: &FilterAction) -> (u16, serde_json::Value) {
    match action {
        FilterAction::Reject(rejection) => (
            rejection.status,
            serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap(),
        ),
        _ => panic!("expected a rejection"),
    }
}

// -----------------------------------------------------------------------------
// Handshake and Routing
// -----------------------------------------------------------------------------

#[tokio::test]
async fn missing_backend_session_runs_handshake_then_forwards() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;

    let routed = route(&filter, &call_request(Some(gw_1.as_str()), None), "weather_get_weather").await;

    assert!(matches!(routed.action, FilterAction::Release), "call must be forwarded");
    let calls = mock.calls.lock().unwrap().clone();
    assert_eq!(
        calls.iter().map(|(e, ..)| e.as_str()).collect::<Vec<_>>(),
        vec!["initialize", "initialized"],
        "handshake must run initialize then notifications/initialized"
    );
    assert_eq!(calls[0].1, "weather-mcp", "handshake must target the server cluster");
    assert_eq!(
        calls[1].2, "backend-1",
        "initialized must carry the new backend session"
    );
    assert_eq!(
        routed.cluster.as_deref(),
        Some("weather-mcp"),
        "call must route to the cluster"
    );
    assert_eq!(
        routed.path.as_deref(),
        Some("/weather/mcp"),
        "call must use the backend path"
    );
    assert_eq!(
        header(&routed, "mcp-session-id"),
        Some("backend-1"),
        "gateway session must be swapped for the backend session"
    );
    assert_eq!(
        header(&routed, "mcp-protocol-version"),
        Some("2025-03-26"),
        "negotiated backend version must be forwarded"
    );
    let forwarded: serde_json::Value = serde_json::from_slice(routed.body.as_ref().unwrap()).unwrap();
    assert_eq!(
        forwarded["params"]["name"], "get_weather",
        "tool prefix must be stripped"
    );
    assert_eq!(
        forwarded["params"]["arguments"]["city"], "Paris",
        "arguments must be preserved"
    );
}

#[tokio::test]
async fn existing_backend_session_is_reused() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);

    route(&filter, &req, "weather_get_weather").await;
    let second = route(&filter, &req, "weather_get_weather").await;

    assert_eq!(mock.count("initialize"), 1, "an existing session must not re-handshake");
    assert_eq!(
        header(&second, "mcp-session-id"),
        Some("backend-1"),
        "session must be reused"
    );
}

#[tokio::test]
async fn sessions_are_scoped_per_gateway_session_and_server() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_a = issue(&filter).await;
    let gw_b = issue(&filter).await;

    let a = route(&filter, &call_request(Some(gw_a.as_str()), None), "weather_get_weather").await;
    let b = route(&filter, &call_request(Some(gw_b.as_str()), None), "weather_get_weather").await;
    let c = route(&filter, &call_request(Some(gw_a.as_str()), None), "cal_create_event").await;

    assert_eq!(
        mock.count("initialize"),
        3,
        "each (gateway, server) pair needs its own handshake"
    );
    assert_ne!(
        header(&a, "mcp-session-id"),
        header(&b, "mcp-session-id"),
        "gateways must not share"
    );
    assert_ne!(
        header(&a, "mcp-session-id"),
        header(&c, "mcp-session-id"),
        "servers must not share"
    );
    assert_eq!(
        c.cluster.as_deref(),
        Some("calendar-mcp"),
        "calendar call must route to calendar"
    );
}

#[tokio::test]
async fn backend_404_invalidates_and_next_call_reinitializes() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);

    let expired = route_with_response(&filter, &req, "weather_get_weather", http::StatusCode::NOT_FOUND).await;
    let next = route(&filter, &req, "weather_get_weather").await;

    assert_session_expired(&expired);
    assert_eq!(
        mock.count("initialize"),
        2,
        "a backend 404 must force a fresh handshake"
    );
    assert_eq!(
        header(&next, "mcp-session-id"),
        Some("backend-2"),
        "the new session must be used"
    );
}

#[tokio::test]
async fn backend_404_after_reuse_is_answered_as_session_expired() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);
    let reused = route_with_response(&filter, &req, "weather_get_weather", http::StatusCode::OK).await;

    let expired = route_with_response(&filter, &req, "weather_get_weather", http::StatusCode::NOT_FOUND).await;

    assert!(matches!(reused, FilterAction::Continue), "a 200 must pass through");
    assert_session_expired(&expired);
    assert_eq!(mock.count("initialize"), 1, "the expired call must not be retried");
}

#[tokio::test]
async fn sessionless_backend_404_is_answered_as_rejected() {
    let mock = Arc::new(MockBackend {
        sessionless: true,
        ..MockBackend::default()
    });
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);

    let rejected = route_with_response(&filter, &req, "weather_get_weather", http::StatusCode::NOT_FOUND).await;
    let next = route(&filter, &req, "weather_get_weather").await;

    let (status, body) = rejection_json(&rejected);
    assert_eq!(status, 200, "a backend 404 must not reach the client");
    assert_eq!(body["id"], 9, "request id must be echoed");
    assert_eq!(body["error"]["code"], -32603, "a rejected call must be -32603");
    assert_eq!(
        body["error"]["data"],
        serde_json::json!({ "server": "weather", "reason": "rejected", "status": 404 }),
        "the error must name the server, the reason, and the backend status"
    );
    assert!(
        matches!(next.action, FilterAction::Release),
        "the next call must be forwarded"
    );
    assert_eq!(mock.count("initialize"), 1, "no session expired, so none is replaced");
}

#[tokio::test]
async fn late_backend_404_keeps_the_newer_session() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);
    let mut late = crate::test_utils::make_filter_context(&req);
    late.current_filter_id = Some(0);
    let mut body = Some(call_body("weather_get_weather"));
    let forwarded = filter.on_request_body(&mut late, &mut body, true).await.unwrap();
    assert!(matches!(forwarded, FilterAction::Release), "call must be forwarded");
    drop(route_with_response(&filter, &req, "weather_get_weather", http::StatusCode::NOT_FOUND).await);
    route(&filter, &req, "weather_get_weather").await;

    let mut response = crate::test_utils::make_response();
    response.status = http::StatusCode::NOT_FOUND;
    late.response_header = Some(&mut response);
    let expired = filter.on_response(&mut late).await.unwrap();
    let next = route(&filter, &req, "weather_get_weather").await;

    assert_session_expired(&expired);
    assert_eq!(
        mock.count("initialize"),
        2,
        "a 404 for the replaced session must not drop the newer one"
    );
    assert_eq!(
        header(&next, "mcp-session-id"),
        Some("backend-2"),
        "the newer session must stay mapped"
    );
}

#[tokio::test]
async fn failed_handshake_after_backend_404_is_structured() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);
    drop(route_with_response(&filter, &req, "weather_get_weather", http::StatusCode::NOT_FOUND).await);
    *mock.initialize_error.lock().unwrap() = Some(McpBackendError::Timeout);

    let failed = route(&filter, &req, "weather_get_weather").await;

    let (status, body) = rejection_json(&failed.action);
    assert_eq!(status, 200, "a failed handshake must not end the gateway session");
    assert_eq!(body["id"], 9, "request id must be echoed");
    assert_eq!(
        body["error"]["data"]["reason"], "timeout",
        "failure class must be reported"
    );
}

#[tokio::test]
async fn forwarded_calls_are_pinned_to_the_session_endpoint() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);

    let first = route(&filter, &req, "weather_get_weather").await;
    let second = route(&filter, &req, "weather_get_weather").await;

    assert_eq!(
        first.pinned_endpoint.as_deref(),
        Some("10.0.0.1:3001"),
        "the call must reach the endpoint that created the backend session"
    );
    assert_eq!(
        second.pinned_endpoint, first.pinned_endpoint,
        "reused sessions must stay on the same endpoint"
    );
}

#[tokio::test]
async fn backend_502_invalidates_and_next_call_reinitializes() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);

    let passed = route_with_response(&filter, &req, "weather_get_weather", http::StatusCode::BAD_GATEWAY).await;
    let next = route(&filter, &req, "weather_get_weather").await;

    assert!(matches!(passed, FilterAction::Continue), "a 502 must pass through");
    assert_eq!(
        mock.count("initialize"),
        2,
        "an unreachable pinned endpoint must force a fresh handshake"
    );
    assert_eq!(
        next.pinned_endpoint.as_deref(),
        Some("10.0.0.2:3001"),
        "the new session's endpoint must be pinned"
    );
}

#[tokio::test]
async fn unreachable_endpoint_without_response_invalidates() {
    for status in [502, 504] {
        let mock = Arc::new(MockBackend::default());
        let filter = broker_with(Arc::clone(&mock));
        let gw_1 = issue(&filter).await;
        let req = call_request(Some(gw_1.as_str()), None);

        route_without_response(&filter, &req, "weather_get_weather", status).await;
        let next = route(&filter, &req, "weather_get_weather").await;

        assert_eq!(
            mock.count("initialize"),
            2,
            "a proxy {status} with no backend response must force a fresh handshake"
        );
        assert_eq!(
            next.pinned_endpoint.as_deref(),
            Some("10.0.0.2:3001"),
            "the new session's endpoint must be pinned"
        );
    }
}

#[tokio::test]
async fn local_rejection_without_response_keeps_mapping() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);

    route_without_response(&filter, &req, "weather_get_weather", 403).await;
    route(&filter, &req, "weather_get_weather").await;

    assert_eq!(
        mock.count("initialize"),
        1,
        "a local rejection must not drop the session"
    );
}

#[tokio::test]
async fn successful_response_keeps_mapping() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);

    let passed = route_with_response(&filter, &req, "weather_get_weather", http::StatusCode::OK).await;
    route(&filter, &req, "weather_get_weather").await;

    assert!(matches!(passed, FilterAction::Continue), "a 200 must pass through");
    assert_eq!(mock.count("initialize"), 1, "a 200 must not invalidate the session");
}

#[tokio::test]
async fn in_flight_call_keeps_its_slot_until_completion() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_from_yaml(
        Arc::clone(&mock),
        &SESSION_BROKER_YAML.replace("max_sessions: 16", "max_sessions: 1"),
    );
    let gw_1 = issue(&filter).await;
    let gw_2 = issue(&filter).await;
    let first = call_request(Some(gw_1.as_str()), None);
    let mut in_flight = crate::test_utils::make_filter_context(&first);
    in_flight.current_filter_id = Some(0);
    let mut body = Some(call_body("weather_get_weather"));
    let action = filter.on_request_body(&mut in_flight, &mut body, true).await.unwrap();
    assert!(matches!(action, FilterAction::Release), "first call must be forwarded");
    let mut response = crate::test_utils::make_response();
    in_flight.response_header = Some(&mut response);
    let _headers = filter.on_response(&mut in_flight).await.unwrap();

    let blocked = route(&filter, &call_request(Some(gw_2.as_str()), None), "weather_get_weather").await;
    let (_, error) = rejection_json(&blocked.action);
    assert_eq!(
        error["error"]["data"]["reason"], "session_capacity",
        "a call still streaming must keep its slot after response headers"
    );

    // The context stays alive: the completion hook alone must free the slot.
    filter.on_request_complete(&mut in_flight, 200);
    let admitted = route(&filter, &call_request(Some(gw_2.as_str()), None), "weather_get_weather").await;
    assert!(
        matches!(admitted.action, FilterAction::Release),
        "a completed call must release its slot"
    );
    drop(in_flight);
}

#[tokio::test]
async fn evicted_session_is_terminated_with_its_credentials() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_from_yaml(
        Arc::clone(&mock),
        &SESSION_BROKER_YAML.replace("max_sessions: 16", "max_sessions: 1"),
    );
    let gw_1 = issue(&filter).await;
    let gw_2 = issue(&filter).await;
    route(
        &filter,
        &call_request(Some(gw_1.as_str()), Some("Bearer alice")),
        "weather_get_weather",
    )
    .await;
    route(
        &filter,
        &call_request(Some(gw_2.as_str()), Some("Bearer bob")),
        "weather_get_weather",
    )
    .await;
    settle().await;

    assert_eq!(
        terminations(&mock),
        ["backend-1|Bearer alice"],
        "an evicted session must be terminated with the credentials that created it"
    );
}

#[tokio::test]
async fn credential_change_terminates_replaced_session() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    route(
        &filter,
        &call_request(Some(gw_1.as_str()), Some("Bearer alice")),
        "weather_get_weather",
    )
    .await;
    route(
        &filter,
        &call_request(Some(gw_1.as_str()), Some("Bearer bob")),
        "weather_get_weather",
    )
    .await;
    settle().await;

    assert_eq!(
        terminations(&mock),
        ["backend-1|Bearer alice"],
        "the replaced session must be terminated with its own credentials"
    );
}

#[tokio::test]
async fn delete_during_handshake_terminates_instead_of_publishing() {
    let started = Arc::new(tokio::sync::Notify::new());
    let proceed = Arc::new(tokio::sync::Notify::new());
    let mock = Arc::new(MockBackend {
        initialize_gate: Some((Arc::clone(&started), Arc::clone(&proceed))),
        ..MockBackend::default()
    });
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);

    // DELETE runs only once `initialize` has started, and `initialize` finishes
    // only after DELETE has returned.
    let (routed, deleted) = tokio::join!(route(&filter, &req, "weather_get_weather"), async {
        started.notified().await;
        let deleted = delete(&filter, &gw_1, None).await;
        proceed.notify_one();
        deleted
    });

    assert!(
        matches!(&deleted, FilterAction::Reject(r) if r.status == 204),
        "DELETE must return 204"
    );
    let (_, error) = rejection_json(&routed.action);
    assert_eq!(
        error["error"]["data"]["reason"], "session_closed",
        "the call racing DELETE must not be forwarded"
    );
    assert_eq!(
        terminations(&mock),
        ["backend-1|"],
        "the session the racing handshake created must be terminated"
    );
    let after = route(&filter, &req, "weather_get_weather").await;
    assert_eq!(status_of(&after.action), Some(404), "the ended id must be a 404");
    assert_eq!(mock.count("initialize"), 1, "an ended id must open no backend session");
}

#[tokio::test]
async fn credential_change_rebinds_backend_session() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;

    let first = route(
        &filter,
        &call_request(Some(gw_1.as_str()), Some("Bearer alice")),
        "weather_get_weather",
    )
    .await;
    let same = route(
        &filter,
        &call_request(Some(gw_1.as_str()), Some("Bearer alice")),
        "weather_get_weather",
    )
    .await;
    let other = route(
        &filter,
        &call_request(Some(gw_1.as_str()), Some("Bearer bob")),
        "weather_get_weather",
    )
    .await;

    assert_eq!(
        mock.count("initialize"),
        2,
        "a different credential must not reuse the session"
    );
    assert_eq!(
        header(&first, "mcp-session-id"),
        header(&same, "mcp-session-id"),
        "same credential reuses"
    );
    assert_ne!(
        header(&first, "mcp-session-id"),
        header(&other, "mcp-session-id"),
        "credential rebinds"
    );
    let calls = mock.calls.lock().unwrap().clone();
    assert!(
        calls[0].2.ends_with("|Bearer alice"),
        "forwarded credential must reach the handshake"
    );
}

#[tokio::test]
async fn concurrent_first_calls_share_one_handshake() {
    let mock = Arc::new(MockBackend {
        initialize_delay: Some(std::time::Duration::from_millis(50)),
        ..MockBackend::default()
    });
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);

    let (a, b) = tokio::join!(
        route(&filter, &req, "weather_get_weather"),
        route(&filter, &req, "weather_get_weather")
    );

    assert_eq!(
        mock.count("initialize"),
        1,
        "concurrent first calls must initialize once"
    );
    for routed in [&a, &b] {
        assert!(
            matches!(routed.action, FilterAction::Release),
            "each concurrent call must be forwarded"
        );
        assert_eq!(
            header(routed, "mcp-session-id"),
            Some("backend-1"),
            "each concurrent call must use the published session"
        );
    }
}

#[tokio::test]
async fn sessionless_backend_strips_gateway_session_header() {
    let mock = Arc::new(MockBackend {
        sessionless: true,
        ..MockBackend::default()
    });
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;

    let routed = route(&filter, &call_request(Some(gw_1.as_str()), None), "weather_get_weather").await;

    assert!(matches!(routed.action, FilterAction::Release), "call must be forwarded");
    assert!(
        header(&routed, "mcp-session-id").is_none(),
        "no backend session to send"
    );
    assert!(
        routed.removed_headers.iter().any(|n| n == "mcp-session-id"),
        "the gateway session id must never reach the backend"
    );
    assert!(
        routed.pinned_endpoint.is_none(),
        "a sessionless backend holds no endpoint state, so the load balancer chooses freely"
    );
}

#[tokio::test]
async fn client_protocol_version_is_offered_to_backend() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let gw_2 = issue(&filter).await;

    route(&filter, &call_request(Some(gw_1.as_str()), None), "weather_get_weather").await;
    let mut req = call_request(Some(gw_2.as_str()), None);
    req.headers.remove("mcp-protocol-version");
    route(&filter, &req, "weather_get_weather").await;

    let calls = mock.calls.lock().unwrap().clone();
    assert!(
        calls[0].2.starts_with("2025-03-26|"),
        "supported client version must be offered"
    );
    assert!(
        calls[2].2.starts_with(&format!("{}|", filter.default_version)),
        "a missing client version must fall back to the default: {}",
        calls[2].2
    );
}

#[tokio::test]
async fn unsupported_client_version_is_rejected_before_handshake() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let mut req = call_request(Some(gw_1.as_str()), None);
    req.headers
        .insert("mcp-protocol-version", "1999-01-01".parse().unwrap());

    let routed = route(&filter, &req, "weather_get_weather").await;

    let (status, body) = rejection_json(&routed.action);
    assert_eq!(status, 400, "an unsupported version header must be HTTP 400");
    assert_eq!(body["error"]["code"], -32022, "error must be unsupported version");
    assert!(
        mock.calls.lock().unwrap().is_empty(),
        "no backend session may be created"
    );
}

#[tokio::test]
async fn undecodable_client_version_is_rejected_before_handshake() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let mut req = call_request(Some(gw_1.as_str()), None);
    // RFC 9110 §5.5 allows obs-text bytes in a field value; `to_str` rejects them.
    req.headers
        .insert("mcp-protocol-version", HeaderValue::from_bytes(b"2025-\xff").unwrap());

    let routed = route(&filter, &req, "weather_get_weather").await;

    let (status, body) = rejection_json(&routed.action);
    assert_eq!(status, 400, "a present but undecodable version must be HTTP 400");
    assert_eq!(body["error"]["code"], -32022, "error must be unsupported version");
    assert!(
        mock.calls.lock().unwrap().is_empty(),
        "no backend session may be created"
    );
}

// -----------------------------------------------------------------------------
// Failures
// -----------------------------------------------------------------------------

#[tokio::test]
async fn missing_gateway_session_is_invalid_request() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));

    let routed = route(&filter, &call_request(None, None), "weather_get_weather").await;

    let (status, body) = rejection_json(&routed.action);
    assert_eq!(status, 400, "missing session must be a 400");
    assert_eq!(body["error"]["code"], -32600, "missing session must be -32600");
    assert_eq!(mock.count("initialize"), 0, "no handshake without a gateway session");
}

#[tokio::test]
async fn malformed_gateway_session_is_invalid_request() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let long = "a".repeat(257);

    let routed = route(&filter, &call_request(Some(&long), None), "weather_get_weather").await;

    let (status, _) = rejection_json(&routed.action);
    assert_eq!(status, 400, "oversized session id must be rejected");
}

#[tokio::test]
async fn unknown_tool_is_invalid_params() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;

    let routed = route(&filter, &call_request(Some(gw_1.as_str()), None), "nope").await;

    let (_, body) = rejection_json(&routed.action);
    assert_eq!(body["error"]["code"], -32602, "unknown tool must be -32602");
    assert_eq!(mock.count("initialize"), 0, "no handshake for an unknown tool");
}

#[tokio::test]
async fn handshake_failure_is_structured_and_not_cached() {
    let mock = Arc::new(MockBackend::default());
    *mock.initialize_error.lock().unwrap() = Some(McpBackendError::ResponseTooLarge { limit: 1024 });
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let req = call_request(Some(gw_1.as_str()), None);

    let routed = route(&filter, &req, "weather_get_weather").await;

    let (status, body) = rejection_json(&routed.action);
    assert_eq!(status, 200, "current-profile errors are JSON-RPC over 200");
    assert_eq!(body["id"], 9, "request id must be echoed");
    assert_eq!(body["error"]["code"], -32603, "handshake failure must be -32603");
    assert_eq!(body["error"]["data"]["server"], "weather", "server must be reported");
    assert_eq!(
        body["error"]["data"]["reason"], "response_too_large",
        "failure class must be preserved"
    );

    *mock.initialize_error.lock().unwrap() = None;
    let retried = route(&filter, &req, "weather_get_weather").await;
    assert!(
        matches!(retried.action, FilterAction::Release),
        "a failed handshake must not be cached"
    );
}

#[tokio::test]
async fn rejected_handshake_reports_backend_status() {
    let mock = Arc::new(MockBackend::default());
    *mock.initialize_error.lock().unwrap() = Some(McpBackendError::Rejected { status: 401 });
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;

    let routed = route(&filter, &call_request(Some(gw_1.as_str()), None), "weather_get_weather").await;

    let (_, body) = rejection_json(&routed.action);
    assert_eq!(
        body["error"]["data"]["reason"], "rejected",
        "rejection must be classified"
    );
    assert_eq!(body["error"]["data"]["status"], 401, "backend status must be reported");
}

#[tokio::test]
async fn initialized_failure_terminates_new_session() {
    let mock = Arc::new(MockBackend::default());
    *mock.initialized_error.lock().unwrap() = Some(McpBackendError::Timeout);
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;

    let routed = route(&filter, &call_request(Some(gw_1.as_str()), None), "weather_get_weather").await;

    let (_, body) = rejection_json(&routed.action);
    assert_eq!(body["error"]["data"]["reason"], "timeout", "timeout must be classified");
    assert_eq!(
        mock.count("terminate"),
        1,
        "a half-initialized session must be terminated"
    );
}

#[tokio::test]
async fn failed_initialize_terminates_the_session_it_issued() {
    let mock = Arc::new(MockBackend {
        initialize_issued: Some("backend-half"),
        ..MockBackend::default()
    });
    *mock.initialize_error.lock().unwrap() = Some(McpBackendError::Rejected { status: 400 });
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;

    let routed = route(&filter, &call_request(Some(gw_1.as_str()), None), "weather_get_weather").await;

    let (_, body) = rejection_json(&routed.action);
    assert_eq!(
        body["error"]["data"]["reason"], "rejected",
        "the failure keeps its class"
    );
    let calls = mock.calls.lock().unwrap().clone();
    let ended: Vec<_> = calls.iter().filter(|(e, ..)| e == "terminate_issued").collect();
    assert_eq!(ended.len(), 1, "the issued session must be terminated: {calls:?}");
    assert!(
        ended[0].2.starts_with("backend-half|10.0.0.9:3001|"),
        "the issued session is ended on the endpoint that issued it: {calls:?}"
    );
    assert_eq!(mock.count("initialized"), 0, "the handshake is not confirmed");
    assert!(routed.cluster.is_none(), "no tool call may be forwarded");
}

#[tokio::test]
async fn failed_initialize_without_a_session_terminates_nothing() {
    let mock = Arc::new(MockBackend::default());
    *mock.initialize_error.lock().unwrap() = Some(McpBackendError::Timeout);
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;

    let _routed = route(&filter, &call_request(Some(gw_1.as_str()), None), "weather_get_weather").await;

    assert_eq!(mock.count("terminate_issued"), 0, "no session was issued");
    assert_eq!(mock.count("terminate"), 0, "no session was issued");
}

#[tokio::test]
async fn unsupported_backend_version_is_never_confirmed() {
    let mock = Arc::new(MockBackend {
        negotiated_version: Some("2099-01-01"),
        ..MockBackend::default()
    });
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;

    let routed = route(&filter, &call_request(Some(gw_1.as_str()), None), "weather_get_weather").await;

    let (_, body) = rejection_json(&routed.action);
    assert_eq!(
        body["error"]["data"]["reason"], "unsupported_protocol_version",
        "an unsupported fallback must be classified"
    );
    assert_eq!(mock.count("initialized"), 0, "the handshake must not be confirmed");
    assert_eq!(mock.count("terminate"), 1, "the unusable session must be terminated");
    assert!(routed.cluster.is_none(), "no tool call may be forwarded");

    let retried = route(&filter, &call_request(Some(gw_1.as_str()), None), "weather_get_weather").await;
    assert!(
        !matches!(retried.action, FilterAction::Release),
        "the rejected session must not be cached"
    );
    assert_eq!(mock.count("initialize"), 2, "the next call must retry the handshake");
}

#[tokio::test]
async fn delete_terminates_backend_sessions_of_that_gateway_session() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    let gw_2 = issue(&filter).await;
    route(&filter, &call_request(Some(gw_1.as_str()), None), "weather_get_weather").await;
    route(&filter, &call_request(Some(gw_1.as_str()), None), "cal_create_event").await;
    route(&filter, &call_request(Some(gw_2.as_str()), None), "weather_get_weather").await;

    let mut req = crate::test_utils::make_request(http::Method::DELETE, "/mcp");
    req.headers.insert("mcp-session-id", gw_1.parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let action = filter.on_request(&mut ctx).await.unwrap();

    assert!(
        matches!(&action, FilterAction::Reject(r) if r.status == 204),
        "DELETE must still return 204"
    );
    assert_eq!(
        mock.count("terminate"),
        2,
        "both backend sessions of gw-1 must be terminated"
    );
    route(&filter, &call_request(Some(gw_2.as_str()), None), "weather_get_weather").await;
    assert_eq!(mock.count("initialize"), 3, "other gateway sessions must survive");
}

#[tokio::test]
async fn delete_with_other_credential_keeps_backend_sessions() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gw_1 = issue(&filter).await;
    route(
        &filter,
        &call_request(Some(gw_1.as_str()), Some("Bearer alice")),
        "weather_get_weather",
    )
    .await;

    let mut req = crate::test_utils::make_request(http::Method::DELETE, "/mcp");
    req.headers.insert("mcp-session-id", gw_1.parse().unwrap());
    req.headers.insert("authorization", "Bearer mallory".parse().unwrap());
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let action = filter.on_request(&mut ctx).await.unwrap();

    assert!(
        matches!(&action, FilterAction::Reject(r) if r.status == 409),
        "a DELETE that leaves another caller's sessions must answer 409"
    );

    assert_eq!(
        mock.count("terminate"),
        0,
        "another caller must not terminate the session"
    );
    route(
        &filter,
        &call_request(Some(gw_1.as_str()), Some("Bearer alice")),
        "weather_get_weather",
    )
    .await;
    assert_eq!(mock.count("initialize"), 1, "the owner's session must survive");
}

// -----------------------------------------------------------------------------
// Gateway Sessions
// -----------------------------------------------------------------------------

const TOOLS_LIST_BODY: &str = r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#;
const PING_BODY: &str = r#"{"jsonrpc":"2.0","id":3,"method":"ping"}"#;
const INITIALIZE_BODY: &str =
    r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#;
const INITIALIZED_BODY: &str = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;

#[tokio::test]
async fn forged_gateway_session_is_not_found_and_opens_no_backend_session() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));

    let routed = route(&filter, &call_request(Some("mcp-forged"), None), "weather_get_weather").await;

    assert_eq!(status_of(&routed.action), Some(404), "a forged id must be a 404");
    assert_eq!(mock.count("initialize"), 0, "a forged id must open no backend session");
}

#[tokio::test]
async fn tampered_gateway_session_is_not_found() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let issued = issue(&filter).await;
    let mut tampered = issued.into_bytes();
    let last = tampered.last_mut().unwrap();
    *last = if *last == b'A' { b'B' } else { b'A' };
    let tampered = String::from_utf8(tampered).unwrap();

    let routed = route(&filter, &call_request(Some(&tampered), None), "weather_get_weather").await;

    assert_eq!(status_of(&routed.action), Some(404), "a tampered id must be a 404");
    assert_eq!(
        mock.count("initialize"),
        0,
        "a tampered id must open no backend session"
    );
}

#[tokio::test]
async fn forged_gateway_session_is_not_found_on_every_method() {
    let filter = broker_with(Arc::new(MockBackend::default()));

    for body in [TOOLS_LIST_BODY, PING_BODY, INITIALIZED_BODY] {
        let action = post(&filter, Some("mcp-forged"), body).await;
        assert_eq!(status_of(&action), Some(404), "{body} with a forged id must be a 404");
    }
    let deleted = delete(&filter, "mcp-forged", None).await;
    assert_eq!(status_of(&deleted), Some(404), "DELETE of a forged id must be a 404");
}

#[tokio::test]
async fn ids_from_another_broker_instance_are_not_found() {
    let filter = broker_with(Arc::new(MockBackend::default()));
    let other = broker_with(Arc::new(MockBackend::default()));
    let foreign = issue(&other).await;

    let action = post(&filter, Some(&foreign), PING_BODY).await;

    assert_eq!(
        status_of(&action),
        Some(404),
        "each broker build signs with its own key"
    );
}

#[tokio::test]
async fn issued_gateway_session_works_on_every_method() {
    let filter = broker_with(Arc::new(MockBackend::default()));
    let gateway = issue(&filter).await;

    for body in [TOOLS_LIST_BODY, PING_BODY] {
        let action = post(&filter, Some(&gateway), body).await;
        assert_eq!(status_of(&action), Some(200), "{body} with an issued id must succeed");
    }
    let routed = route(&filter, &call_request(Some(&gateway), None), "weather_get_weather").await;
    assert!(
        matches!(routed.action, FilterAction::Release),
        "tools/call must be forwarded"
    );
}

#[tokio::test]
async fn initialize_issues_distinct_gateway_sessions() {
    let filter = broker_with(Arc::new(MockBackend::default()));

    let first = issue(&filter).await;
    let second = issue(&filter).await;

    assert_ne!(first, second, "every initialize must issue a fresh id");
    assert!(first.starts_with("mcp-"), "issued ids keep the mcp- prefix");
    assert!(first.len() <= 256, "issued ids must fit the accepted length");
}

#[tokio::test]
async fn ended_gateway_session_is_not_found() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gateway = issue(&filter).await;
    route(&filter, &call_request(Some(&gateway), None), "weather_get_weather").await;

    let deleted = delete(&filter, &gateway, None).await;
    assert_eq!(status_of(&deleted), Some(204), "the first DELETE ends the session");

    let routed = route(&filter, &call_request(Some(&gateway), None), "weather_get_weather").await;
    assert_eq!(
        status_of(&routed.action),
        Some(404),
        "tools/call after DELETE must be a 404"
    );
    assert_eq!(mock.count("initialize"), 1, "an ended id must open no backend session");
    let action = post(&filter, Some(&gateway), PING_BODY).await;
    assert_eq!(status_of(&action), Some(404), "ping after DELETE must be a 404");
    let again = delete(&filter, &gateway, None).await;
    assert_eq!(status_of(&again), Some(404), "a second DELETE must be a 404");
}

#[tokio::test]
async fn new_initialize_after_delete_issues_a_working_session() {
    let filter = broker_with(Arc::new(MockBackend::default()));
    let ended = issue(&filter).await;
    let deleted = delete(&filter, &ended, None).await;
    assert_eq!(status_of(&deleted), Some(204), "DELETE ends the session");

    let fresh = issue(&filter).await;

    let routed = route(&filter, &call_request(Some(&fresh), None), "weather_get_weather").await;
    assert!(matches!(routed.action, FilterAction::Release), "a fresh id must work");
}

#[tokio::test]
async fn delete_by_other_credential_does_not_end_the_gateway_session() {
    let mock = Arc::new(MockBackend::default());
    let filter = broker_with(Arc::clone(&mock));
    let gateway = issue(&filter).await;
    route(
        &filter,
        &call_request(Some(&gateway), Some("Bearer alice")),
        "weather_get_weather",
    )
    .await;

    let deleted = delete(&filter, &gateway, Some("Bearer mallory")).await;
    assert_eq!(
        status_of(&deleted),
        Some(409),
        "a DELETE that cannot end the session must not answer 204"
    );

    let routed = route(
        &filter,
        &call_request(Some(&gateway), Some("Bearer alice")),
        "weather_get_weather",
    )
    .await;
    assert!(
        matches!(routed.action, FilterAction::Release),
        "another caller's DELETE must not end the owner's gateway session"
    );
}

#[tokio::test]
async fn tools_call_during_delete_termination_is_not_found() {
    let started = Arc::new(tokio::sync::Notify::new());
    let proceed = Arc::new(tokio::sync::Notify::new());
    let mock = Arc::new(MockBackend {
        terminate_gate: Some((Arc::clone(&started), Arc::clone(&proceed))),
        ..MockBackend::default()
    });
    let filter = broker_with(Arc::clone(&mock));
    let gateway = issue(&filter).await;
    let req = call_request(Some(&gateway), None);
    route(&filter, &req, "weather_get_weather").await;

    // The call arrives while DELETE waits for the backend termination.
    let (deleted, racing) = tokio::join!(delete(&filter, &gateway, None), async {
        started.notified().await;
        let racing = route(&filter, &req, "weather_get_weather").await;
        proceed.notify_one();
        racing
    });

    assert_eq!(status_of(&deleted), Some(204), "DELETE ends the session");
    assert_eq!(
        status_of(&racing.action),
        Some(404),
        "a call racing the termination must see the session ended"
    );
    assert_eq!(
        mock.count("initialize"),
        1,
        "the racing call must open no backend session"
    );
}

#[tokio::test]
async fn handshake_queued_behind_delete_does_not_keep_its_session() {
    let started = Arc::new(tokio::sync::Notify::new());
    let proceed = Arc::new(tokio::sync::Notify::new());
    let queued = Arc::new(tokio::sync::Notify::new());
    let mock = Arc::new(MockBackend {
        initialize_gate: Some((Arc::clone(&started), Arc::clone(&proceed))),
        ..MockBackend::default()
    });
    let filter = broker_with(Arc::clone(&mock));
    let gateway = issue(&filter).await;
    let req = call_request(Some(&gateway), None);

    // First call is mid-handshake; the second passed the session check and
    // waits for the handshake permit when DELETE runs.
    let (first, second, deleted) = tokio::join!(
        route(&filter, &req, "weather_get_weather"),
        async {
            started.notified().await;
            queued.notify_one();
            route(&filter, &req, "weather_get_weather").await
        },
        async {
            queued.notified().await;
            settle().await;
            let deleted = delete(&filter, &gateway, None).await;
            proceed.notify_one();
            settle().await;
            proceed.notify_one();
            deleted
        },
    );

    assert_eq!(status_of(&deleted), Some(204), "DELETE ends the session");
    let (_, error) = rejection_json(&first.action);
    assert_eq!(
        error["error"]["data"]["reason"], "session_closed",
        "the handshake DELETE cancelled must not be forwarded"
    );
    assert_eq!(
        status_of(&second.action),
        Some(404),
        "a call still waiting for the handshake permit must see the session ended"
    );
    assert_eq!(
        mock.count("initialize"),
        1,
        "the queued call must open no backend session"
    );
    assert_eq!(
        terminations(&mock),
        ["backend-1|"],
        "the cancelled handshake's session is terminated"
    );
}

#[tokio::test]
async fn ended_gateway_session_is_not_found_on_get_and_initialize() {
    let filter = broker_with(Arc::new(MockBackend::default()));
    let live = issue(&filter).await;
    let ended = issue(&filter).await;
    let deleted = delete(&filter, &ended, None).await;
    assert_eq!(status_of(&deleted), Some(204), "DELETE ends the session");

    assert_eq!(
        status_of(&get(&filter, &ended).await),
        Some(404),
        "GET with an ended id"
    );
    assert_eq!(
        status_of(&get(&filter, "mcp-forged").await),
        Some(404),
        "GET with a forged id"
    );
    assert_eq!(
        status_of(&get(&filter, &live).await),
        Some(405),
        "GET with a live id keeps its 405"
    );
    let reinit = post(&filter, Some(&ended), INITIALIZE_BODY).await;
    assert_eq!(status_of(&reinit), Some(404), "initialize carrying an ended id");
    let forged = post(&filter, Some("mcp-forged"), INITIALIZE_BODY).await;
    assert_eq!(status_of(&forged), Some(404), "initialize carrying a forged id");
    let fresh = post(&filter, None, INITIALIZE_BODY).await;
    assert_eq!(status_of(&fresh), Some(200), "initialize without an id still succeeds");
}

#[tokio::test]
async fn delete_during_another_credentials_handshake_is_refused() {
    let started = Arc::new(tokio::sync::Notify::new());
    let proceed = Arc::new(tokio::sync::Notify::new());
    let mock = Arc::new(MockBackend {
        initialize_gate: Some((Arc::clone(&started), Arc::clone(&proceed))),
        ..MockBackend::default()
    });
    let filter = broker_with(Arc::clone(&mock));
    let gateway = issue(&filter).await;
    let alice = call_request(Some(&gateway), Some("Bearer alice"));

    let (routed, deleted) = tokio::join!(route(&filter, &alice, "weather_get_weather"), async {
        started.notified().await;
        let deleted = delete(&filter, &gateway, Some("Bearer bob")).await;
        proceed.notify_one();
        deleted
    });

    assert_eq!(
        status_of(&deleted),
        Some(409),
        "another credential's handshake in flight keeps the session"
    );
    assert!(
        matches!(routed.action, FilterAction::Release),
        "the in-flight handshake completes and is forwarded"
    );
    let again = route(&filter, &alice, "weather_get_weather").await;
    assert!(
        matches!(again.action, FilterAction::Release),
        "the session stays usable"
    );
    assert_eq!(mock.count("initialize"), 1, "the published session is reused");
}

#[tokio::test]
async fn ended_gateway_session_is_not_found_before_body_errors() {
    let filter = broker_with(Arc::new(MockBackend::default()));
    let live = issue(&filter).await;
    let ended = issue(&filter).await;
    let deleted = delete(&filter, &ended, None).await;
    assert_eq!(status_of(&deleted), Some(204), "DELETE ends the session");

    for body in ["{not json", r#"{"jsonrpc":"2.0","id":1}"#] {
        let action = post(&filter, Some(&ended), body).await;
        assert_eq!(
            status_of(&action),
            Some(404),
            "an ended id wins over body errors: {body}"
        );
        let action = post(&filter, Some(&live), body).await;
        assert_eq!(status_of(&action), Some(400), "a live id keeps the body error: {body}");
    }
}

#[tokio::test]
async fn dropped_handshake_does_not_block_another_callers_delete() {
    let started = Arc::new(tokio::sync::Notify::new());
    let mock = Arc::new(MockBackend {
        initialize_gate: Some((Arc::clone(&started), Arc::new(tokio::sync::Notify::new()))),
        ..MockBackend::default()
    });
    let filter = broker_with(Arc::clone(&mock));
    let gateway = issue(&filter).await;
    let alice = call_request(Some(&gateway), Some("Bearer alice"));

    // The client disconnects mid-handshake: the call's future is dropped.
    tokio::select! {
        _ = route(&filter, &alice, "weather_get_weather") => panic!("the handshake is gated"),
        () = started.notified() => {},
    }

    let deleted = delete(&filter, &gateway, Some("Bearer bob")).await;
    assert_eq!(
        status_of(&deleted),
        Some(204),
        "an abandoned handshake must not count as another caller's session"
    );
}

#[tokio::test]
async fn permit_wait_that_times_out_after_delete_is_not_found() {
    let started = Arc::new(tokio::sync::Notify::new());
    let proceed = Arc::new(tokio::sync::Notify::new());
    let mock = Arc::new(MockBackend {
        initialize_gate: Some((Arc::clone(&started), Arc::clone(&proceed))),
        ..MockBackend::default()
    });
    let yaml = SESSION_BROKER_YAML.replacen("max_sessions: 16", "max_sessions: 16\n  handshake_timeout_ms: 200", 1);
    let filter = broker_from_yaml(Arc::clone(&mock), &yaml);
    let gateway = issue(&filter).await;
    let req = call_request(Some(&gateway), None);

    let (_, waiting) = tokio::join!(route(&filter, &req, "weather_get_weather"), async {
        started.notified().await;
        let waiting = async { route(&filter, &req, "weather_get_weather").await };
        let (waiting, deleted) = tokio::join!(waiting, async {
            settle().await;
            delete(&filter, &gateway, None).await
        });
        assert_eq!(status_of(&deleted), Some(204), "DELETE ends the session");
        proceed.notify_one();
        waiting
    });

    assert_eq!(
        status_of(&waiting.action),
        Some(404),
        "a call whose permit wait times out after DELETE must see the session ended"
    );
}

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

#[test]
fn backend_sessions_require_current_profile() {
    let yaml = format!("protocol_profile: stateless\n{SESSION_BROKER_YAML}");
    let cfg: McpBrokerConfig = serde_yaml::from_str(&yaml).unwrap();
    let err = build_config(cfg).unwrap_err();
    assert!(err.to_string().contains("requires protocol_profile 'current'"), "{err}");
}

#[test]
fn backend_sessions_without_binding_fail() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(SESSION_BROKER_YAML).unwrap();
    let err = McpBrokerFilter::from_config(&yaml).err().expect("must fail");
    assert!(err.to_string().contains("chain-binding"), "{err}");
}

#[test]
fn backend_sessions_reject_reserved_forward_headers() {
    for name in [
        "mcp-session-id",
        "host",
        "x-praxis-secret",
        "connection",
        "content-length",
    ] {
        let yaml = format!("backend_sessions:\n  forward_headers: [{name}]\nservers: []\n");
        let cfg: McpBrokerConfig = serde_yaml::from_str(&yaml).unwrap();
        assert!(build_config(cfg).is_err(), "'{name}' must not be forwardable");
    }
}

#[test]
fn backend_sessions_reject_out_of_range_limits() {
    for field in [
        "max_sessions: 0",
        "idle_timeout_ms: 0",
        "handshake_timeout_ms: 0",
        "max_response_bytes: 0",
        "max_response_bytes: 999999999",
    ] {
        let yaml = format!("backend_sessions:\n  {field}\nservers: []\n");
        let cfg: McpBrokerConfig = serde_yaml::from_str(&yaml).unwrap();
        assert!(build_config(cfg).is_err(), "'{field}' must be rejected");
    }
}

#[test]
fn backend_sessions_reject_operator_load_balancer() {
    let yaml = "backend_sessions:\n  outbound_filters:\n    - filter: load_balancer\n      clusters: []\nservers: []\n";
    let cfg: McpBrokerConfig = serde_yaml::from_str(yaml).unwrap();
    let err = build_config(cfg).unwrap_err();
    assert!(err.to_string().contains("load_balancer"), "{err}");
}

/// Build a one-filter pipeline the way the server does, with optional
/// top-level clusters.
fn build_server_pipeline(
    filter_yaml: &str,
    clusters_yaml: &str,
) -> Result<praxis_filter::FilterPipeline, praxis_filter::FilterError> {
    let registry = crate::build_ai_registry();
    let mut entries: Vec<praxis_core::config::FilterEntry> = serde_yaml::from_str(filter_yaml).unwrap();
    let clusters: Vec<praxis_core::config::Cluster> = serde_yaml::from_str(clusters_yaml).unwrap();
    let insecure: praxis_core::config::InsecureOptions = serde_yaml::from_str("allow_private_endpoints: true").unwrap();
    praxis_filter::FilterPipeline::build_with_chains(
        &mut entries,
        &registry,
        &std::collections::HashMap::new(),
        &insecure,
        &clusters,
    )
}

/// `SESSION_BROKER_YAML` as a single-entry filter list.
fn session_broker_entry() -> String {
    let indented: String = SESSION_BROKER_YAML
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| format!("  {line}\n"))
        .collect();
    format!("- filter: mcp\n{indented}")
}

#[test]
fn handshake_chain_binds_against_top_level_clusters() {
    let clusters = r#"
- name: weather-mcp
  endpoints: ["127.0.0.1:3001"]
- name: calendar-mcp
  endpoints: ["127.0.0.1:3002"]
"#;
    assert!(
        build_server_pipeline(&session_broker_entry(), clusters).is_ok(),
        "handshake chain must bind when clusters are declared at top level"
    );
}

#[test]
fn handshake_chain_requires_top_level_clusters() {
    let err = build_server_pipeline(&session_broker_entry(), "[]")
        .err()
        .expect("undeclared clusters must fail");
    assert!(
        err.to_string().contains("top-level"),
        "error must explain the cluster requirement: {err}"
    );
}

#[test]
fn handshake_chain_accepts_operator_outbound_filters() {
    let entry = session_broker_entry().replace(
        "    max_sessions: 16\n",
        "    max_sessions: 16\n    outbound_filters:\n      - filter: headers\n        request_add:\n          - name: x-broker\n            value: handshake\n",
    );
    let clusters = r#"
- name: weather-mcp
  endpoints: ["127.0.0.1:3001"]
- name: calendar-mcp
  endpoints: ["127.0.0.1:3002"]
"#;
    let result = build_server_pipeline(&entry, clusters);
    assert!(result.is_ok(), "operator filters must bind: {:?}", result.err());
}

#[test]
fn server_build_keeps_plain_broker_working() {
    let entry = "- filter: mcp\n  servers:\n    - name: a\n      cluster: c\n      tools: [{name: t}]\n";
    assert!(
        build_server_pipeline(entry, "[]").is_ok(),
        "a broker without backend_sessions needs no top-level clusters"
    );
}

// -----------------------------------------------------------------------------
// Backend Chain Runtime Resources
// -----------------------------------------------------------------------------

/// What one visit saw in a backend chain the broker owns.
#[derive(Debug, PartialEq, Eq)]
struct VisitedChain {
    /// Whether the chain allows private upstreams.
    allow_private_upstreams: bool,
    /// Whether the chain carries an endpoint health registry.
    has_health_registry: bool,
}

/// Build the broker from `filter_yaml` through a real chain binding against
/// `clusters_yaml`, with `registry`'s filters available to its chains, and
/// return what `inspect` reports about the built filter.
fn inspect_bound_broker<T: Send + 'static>(
    mut registry: praxis_filter::FilterRegistry,
    filter_yaml: &str,
    clusters_yaml: &str,
    inspect: impl Fn(&mut Box<dyn HttpFilter>) -> T + Send + Sync + 'static,
) -> T {
    let slot: Arc<Mutex<Option<T>>> = Arc::new(Mutex::new(None));
    let captured = Arc::clone(&slot);
    registry
        .register_chain_binding(
            "mcp_probe",
            Arc::new(
                move |config: &serde_yaml::Value, ctx: &praxis_filter::ChainBindingContext<'_>| {
                    let mut filter = McpBrokerFilter::from_config_with_binding(config, Some(ctx), None)?;
                    *captured.lock().unwrap() = Some(inspect(&mut filter));
                    Ok(filter)
                },
            ),
        )
        .unwrap();
    let mut entries: Vec<praxis_core::config::FilterEntry> =
        serde_yaml::from_str(&filter_yaml.replacen("filter: mcp", "filter: mcp_probe", 1)).unwrap();
    let clusters: Vec<praxis_core::config::Cluster> = serde_yaml::from_str(clusters_yaml).unwrap();
    praxis_filter::FilterPipeline::build_with_chains(
        &mut entries,
        &registry,
        &std::collections::HashMap::new(),
        &praxis_core::config::InsecureOptions::default(),
        &clusters,
    )
    .unwrap();
    slot.lock().unwrap().take().expect("the broker was built")
}

/// Install runtime resources in the broker's backend chains the way server
/// finalization does, and report what each visited chain carries before and
/// after.
fn visit_backend_chains(filter_yaml: &str, clusters_yaml: &str) -> (Vec<VisitedChain>, Vec<VisitedChain>) {
    inspect_bound_broker(
        praxis_filter::FilterRegistry::with_builtins(),
        filter_yaml,
        clusters_yaml,
        |filter| {
            let snapshot = |filter: &mut Box<dyn HttpFilter>| {
                let mut seen = Vec::new();
                filter.visit_nested_pipelines(&mut |pipeline| {
                    seen.push(VisitedChain {
                        allow_private_upstreams: pipeline.allow_private_upstreams(),
                        has_health_registry: pipeline.health_registry().is_some(),
                    });
                });
                seen
            };
            let before = snapshot(filter);
            let registry: praxis_core::health::HealthRegistry = Arc::default();
            filter.visit_nested_pipelines(&mut |pipeline| {
                pipeline.set_allow_private_upstreams(true);
                pipeline.set_health_registry(Arc::clone(&registry));
            });
            (before, snapshot(filter))
        },
    )
}

/// Both servers' clusters.
const BOTH_CLUSTERS: &str = r#"
- name: weather-mcp
  endpoints: ["127.0.0.1:3001"]
- name: calendar-mcp
  endpoints: ["127.0.0.1:3002"]
"#;

/// A chain carrying both runtime resources after the visit.
const PROVISIONED: VisitedChain = VisitedChain {
    allow_private_upstreams: true,
    has_health_registry: true,
};

/// A chain as binding leaves it.
const UNPROVISIONED: VisitedChain = VisitedChain {
    allow_private_upstreams: false,
    has_health_registry: false,
};

#[test]
fn visit_reaches_the_backend_session_chain() {
    let (before, after) = visit_backend_chains(&session_broker_entry(), BOTH_CLUSTERS);

    assert_eq!(
        before,
        [UNPROVISIONED],
        "binding leaves the session chain unprovisioned"
    );
    assert_eq!(
        after,
        [PROVISIONED],
        "the session chain must carry the health registry and the private-upstream posture"
    );
}

#[test]
fn visit_reaches_the_session_chain_current_discovery_lists_through() {
    let entry = session_broker_entry().replace("      tools:\n        - name: get_weather\n", "      discover: true\n");
    assert!(
        entry.contains("discover: true"),
        "fixture must enable discovery: {entry}"
    );

    let (_, after) = visit_backend_chains(&entry, BOTH_CLUSTERS);

    assert_eq!(
        after,
        [PROVISIONED],
        "current-profile discovery shares the one session chain, which must be visited once"
    );
}

#[test]
fn visit_reaches_the_stateless_discovery_chain() {
    let entry = "- filter: mcp\n  protocol_profile: stateless\n  servers:\n    - name: weather\n      cluster: weather-mcp\n      discover: true\n";

    let (before, after) = visit_backend_chains(entry, BOTH_CLUSTERS);

    assert_eq!(
        before,
        [UNPROVISIONED],
        "binding leaves the discovery chain unprovisioned"
    );
    assert_eq!(after, [PROVISIONED], "the stateless discovery chain must be visited");
}

#[test]
fn visit_skips_a_broker_without_backend_chains() {
    let entry = "- filter: mcp\n  servers:\n    - name: a\n      cluster: c\n      tools: [{name: t}]\n";

    let (before, after) = visit_backend_chains(entry, "[]");

    assert!(before.is_empty() && after.is_empty(), "a static broker owns no chain");
}

/// Test filter for a backend chain: reports the file named in its config and
/// counts the insecure options applied to it.
struct ChainProbe {
    /// File reported by `referenced_files`.
    file: std::path::PathBuf,
    /// Times `apply_insecure_options` ran.
    applied: Arc<AtomicUsize>,
}

#[async_trait]
impl HttpFilter for ChainProbe {
    fn name(&self) -> &'static str {
        "chain_probe"
    }

    fn referenced_files(&self) -> Vec<std::path::PathBuf> {
        vec![self.file.clone()]
    }

    fn apply_insecure_options(&self, _options: &praxis_core::config::InsecureOptions) {
        self.applied.fetch_add(1, Ordering::SeqCst);
    }

    async fn on_request(
        &self,
        _ctx: &mut praxis_filter::HttpFilterContext<'_>,
    ) -> Result<FilterAction, praxis_filter::FilterError> {
        Ok(FilterAction::Continue)
    }
}

/// Builtins plus `chain_probe`, whose instances count into `applied`.
fn probe_registry(applied: &Arc<AtomicUsize>) -> praxis_filter::FilterRegistry {
    let applied = Arc::clone(applied);
    let mut registry = praxis_filter::FilterRegistry::with_builtins();
    registry
        .register(
            "chain_probe",
            praxis_filter::FilterFactory::Http(Arc::new(move |config: &serde_yaml::Value| {
                let file = config["file"].as_str().unwrap_or_default().into();
                let filter: Box<dyn HttpFilter> = Box::new(ChainProbe {
                    file,
                    applied: Arc::clone(&applied),
                });
                Ok(filter)
            })),
        )
        .unwrap();
    registry
}

/// What the broker reports for its backend chains: their referenced files
/// and how many chain filters the insecure options reached.
fn backend_chain_config(filter_yaml: &str) -> (Vec<std::path::PathBuf>, usize) {
    let applied = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&applied);
    inspect_bound_broker(probe_registry(&applied), filter_yaml, BOTH_CLUSTERS, move |filter| {
        let before = counter.load(Ordering::SeqCst);
        filter.apply_insecure_options(&praxis_core::config::InsecureOptions::default());
        let reached = counter.load(Ordering::SeqCst) - before;
        (filter.referenced_files(), reached)
    })
}

#[test]
fn session_chain_files_and_insecure_options_reach_the_broker() {
    let entry = session_broker_entry().replace(
        "    max_sessions: 16\n",
        "    max_sessions: 16\n    outbound_filters:\n      - filter: chain_probe\n        file: /etc/praxis/session.yaml\n",
    );
    assert!(entry.contains("chain_probe"), "fixture must add the probe: {entry}");

    let (files, reached) = backend_chain_config(&entry);

    assert_eq!(
        files,
        [std::path::PathBuf::from("/etc/praxis/session.yaml")],
        "a file the session chain reads must trigger a reload when edited"
    );
    assert_eq!(reached, 1, "insecure options must reach the session chain's filters");
}

#[test]
fn stateless_discovery_chain_files_and_insecure_options_reach_the_broker() {
    let entry = "- filter: mcp\n  protocol_profile: stateless\n  discovery:\n    outbound_filters:\n      - filter: chain_probe\n        file: /etc/praxis/discovery.yaml\n  servers:\n    - name: weather\n      cluster: weather-mcp\n      discover: true\n";

    let (files, reached) = backend_chain_config(entry);

    assert_eq!(
        files,
        [std::path::PathBuf::from("/etc/praxis/discovery.yaml")],
        "a file the discovery chain reads must trigger a reload when edited"
    );
    assert_eq!(reached, 1, "insecure options must reach the discovery chain's filters");
}
