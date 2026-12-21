// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Streamable HTTP MCP mock server for integration tests.
//!
//! Provides a deterministic [Model Context Protocol][mcp] backend
//! that records every inbound request for later assertion. The
//! server runs on a background thread and shuts down when the
//! returned [`McpMockServerGuard`] is dropped.
//!
//! [mcp]: https://spec.modelcontextprotocol.io/

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    io::Write as _,
    net::TcpStream,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use serde_json::{Value, json};

use super::http::{AgenticHttpRequest, parse_agentic_request, write_response};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Default endpoint path.
const DEFAULT_PATH: &str = "/mcp";

/// Default MCP protocol version.
const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";

/// Default server name returned in `initialize` responses.
const DEFAULT_SERVER_NAME: &str = "praxis-test-mcp";

/// Default server version.
const DEFAULT_SERVER_VERSION: &str = "0.0.0-test";

/// Deterministic session ID for stateful sessions.
const MOCK_SESSION_ID: &str = "mock-mcp-session-1";

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

/// Configuration for an MCP mock server instance.
#[expect(clippy::struct_excessive_bools, reason = "test config struct with feature toggles")]
pub struct McpMockConfig {
    /// Endpoint path the server listens on.
    pub path: String,

    /// Protocol version returned in `initialize` results.
    pub protocol_version: String,

    /// Server name returned in `initialize` results.
    pub server_name: String,

    /// Whether to emit `MCP-Session-Id` on `initialize`.
    pub stateful_sessions: bool,

    /// Tools advertised by `tools/list` and accepted
    /// by `tools/call`.
    pub tools: Vec<McpToolFixture>,

    /// Names of advertised tools whose `tools/call` returns
    /// an `isError: true` content result, so the dispatch
    /// filter surfaces a failed `mcp_call`. Tools not listed
    /// here succeed as usual.
    pub failing_tools: Vec<String>,

    /// Emit `tools/call` responses as `text/event-stream` (a single terminal
    /// `data:` frame) instead of `application/json`.
    pub sse_tool_results: bool,

    /// When `Some(n)`, pad the SSE `tools/call` result body to at least `n`
    /// bytes so the transport's wire ceiling rejects it (413 scenario).
    pub oversized_sse_bytes: Option<usize>,

    /// Serve the eager server->client GET "common stream" as a held-open
    /// `text/event-stream` (HTTP 200) instead of the default 405. rmcp opens this
    /// stream right after the initialize handshake for any stateful session; the
    /// default 405 makes the transport treat the server as not supporting SSE and
    /// skip it. Enable this to exercise the GET-common-stream path end-to-end.
    pub serve_get_stream: bool,

    /// When `Some`, attach this value as `structuredContent` to successful
    /// `tools/call` results.
    pub structured_content: Option<Value>,

    /// Mint a unique `MCP-Session-Id` per `initialize` and enforce it: any
    /// other POST without a session gets 400, and one with an unknown or
    /// expired session gets 404, like a real stateful MCP server.
    pub enforce_sessions: bool,

    /// When `Some(n)`, pad the `initialize` result to at least `n` bytes and
    /// send it with chunked transfer encoding (oversized handshake scenario).
    pub oversized_initialize_bytes: Option<usize>,

    /// Answer `initialize` on a `text/event-stream` response and keep that
    /// stream open after the JSON-RPC response, which MCP Streamable HTTP
    /// permits (the server only *should* close it).
    pub sse_initialize_held_open: bool,

    /// Answer `initialize` on a `text/event-stream` response that first
    /// carries a `ping` request with id `mock-ping-<session>`, and hold the
    /// `initialize` result until the client POSTs the pong, as MCP permits.
    pub ping_before_initialize_result: bool,

    /// With `ping_before_initialize_result`, keep the `initialize` stream open
    /// this long after the pong arrives before sending the result.
    pub initialize_result_delay: Option<Duration>,

    /// With `enforce_sessions`, forget each session as soon as its
    /// `notifications/initialized` arrives, so the first request on a freshly
    /// initialized session gets 404.
    pub expire_sessions_once_initialized: bool,

    /// Answer every `tools/call` with HTTP 404.
    pub tools_call_not_found: bool,

    /// Wait this long before answering each `tools/call`.
    pub tool_call_delay: Option<Duration>,

    /// Reject `tools/list` with `401` if `Authorization` is missing or empty.
    pub require_authorization: bool,

    /// Tools served to `tools/list`, keyed by the exact `Authorization`
    /// value. Missing entries fall back to the default listing.
    pub tools_by_bearer: HashMap<String, Vec<McpToolFixture>>,

    /// When set, `tools/list` pages at this many tools per response,
    /// honoring a stringified-offset `params.cursor` and returning
    /// `nextCursor` while tools remain.
    pub page_size: Option<usize>,
}

impl Default for McpMockConfig {
    fn default() -> Self {
        Self {
            path: DEFAULT_PATH.to_owned(),
            protocol_version: DEFAULT_PROTOCOL_VERSION.to_owned(),
            server_name: DEFAULT_SERVER_NAME.to_owned(),
            stateful_sessions: true,
            tools: vec![McpToolFixture::new("echo")],
            failing_tools: Vec::new(),
            sse_tool_results: false,
            oversized_sse_bytes: None,
            serve_get_stream: false,
            structured_content: None,
            enforce_sessions: false,
            oversized_initialize_bytes: None,
            sse_initialize_held_open: false,
            ping_before_initialize_result: false,
            initialize_result_delay: None,
            expire_sessions_once_initialized: false,
            tools_call_not_found: false,
            tool_call_delay: None,
            require_authorization: false,
            tools_by_bearer: HashMap::new(),
            page_size: None,
        }
    }
}

/// A tool fixture advertised by the mock MCP server.
#[derive(Clone)]
pub struct McpToolFixture {
    /// Tool name used for matching in `tools/call`.
    pub name: String,

    /// Tool description shown in `tools/list`.
    pub description: Option<String>,

    /// JSON Schema for the tool's input parameters.
    pub input_schema: Value,

    /// Optional MCP tool annotations (e.g. `{"readOnlyHint": true}`) emitted in
    /// `tools/list`. Used to exercise metadata-admission and read-only trust.
    pub annotations: Option<Value>,

    /// Text this tool returns in its `tools/call` content result. When `None`
    /// the mock returns the default `mock result for {name}`.
    ///
    /// A caller that must prove one specific result travelled end to end (for
    /// example a pinned CLI invoking this server through a gateway) sets a
    /// unique marker here and asserts that marker at the far end.
    pub result_text: Option<String>,
}

impl McpToolFixture {
    /// Create a fixture with the given name, a permissive
    /// object schema, and no description.
    ///
    /// The mock's `tools/call` handler echoes a canned result regardless of the
    /// arguments, so the advertised schema must accept any object: it declares no
    /// properties and does not set `additionalProperties: false`. A fixture that
    /// exercises gateway argument validation sets a stricter schema explicitly
    /// through [`McpToolFixture::with_input_schema`].
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: None,
            input_schema: json!({"type": "object"}),
            annotations: None,
            result_text: None,
        }
    }

    /// Set the tool description.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Set the tool annotations advertised in `tools/list`.
    #[must_use]
    pub fn with_annotations(mut self, annotations: Value) -> Self {
        self.annotations = Some(annotations);
        self
    }

    /// Set the text this tool returns in its `tools/call` content result.
    #[must_use]
    pub fn with_result_text(mut self, result_text: impl Into<String>) -> Self {
        self.result_text = Some(result_text.into());
        self
    }

    /// Advertise `annotations.readOnlyHint` for this tool in `tools/list`.
    #[must_use]
    pub fn with_read_only(mut self, read_only: bool) -> Self {
        self.annotations = Some(json!({"readOnlyHint": read_only}));
        self
    }

    /// Set a custom input schema.
    ///
    /// # Panics
    ///
    /// Panics if `schema` is not a JSON object with
    /// `"type": "object"`, as required by the MCP spec.
    #[must_use]
    pub fn with_input_schema(mut self, schema: Value) -> Self {
        assert!(schema.is_object(), "McpToolFixture inputSchema must be a JSON object");
        assert!(
            schema.get("type").and_then(Value::as_str) == Some("object"),
            "McpToolFixture inputSchema must have \"type\": \"object\""
        );
        self.input_schema = schema;
        self
    }
}

// -----------------------------------------------------------------------------
// Recorded Request
// -----------------------------------------------------------------------------

/// A single request captured by the MCP mock server.
#[derive(Clone, Debug)]
pub struct McpRecordedRequest {
    /// Raw request body.
    pub body: String,

    /// Request headers as `(name, value)` pairs.
    pub headers: Vec<(String, String)>,

    /// HTTP method (e.g. `POST`, `DELETE`).
    pub http_method: String,

    /// JSON-RPC `id` field, if present.
    pub json_rpc_id: Option<Value>,

    /// JSON-RPC `method` field, if present.
    pub json_rpc_method: Option<String>,

    /// URL path without query string.
    pub path: String,

    /// Tool name from `tools/call` params, if present.
    pub tool_name: Option<String>,

    /// Full request URI including query string.
    pub uri: String,
}

// -----------------------------------------------------------------------------
// Server Guard
// -----------------------------------------------------------------------------

/// RAII handle for a running MCP mock server.
///
/// The background listener exits when this guard is
/// dropped. Use the accessor methods to inspect
/// captured request state after sending test traffic.
pub struct McpMockServerGuard {
    /// The configured endpoint path.
    path: String,

    /// Listening port.
    port: u16,

    /// Shared shutdown flag.
    shutdown: Arc<AtomicBool>,

    /// Captured requests.
    state: Arc<Mutex<Vec<McpRecordedRequest>>>,

    /// Live sessions and replaced tools, shared with every connection.
    sessions: Arc<MockSessions>,
}

/// Runtime state every connection shares: session bookkeeping for
/// `enforce_sessions` and the tools [`McpMockServerGuard::set_tools`] set.
#[derive(Default)]
struct MockSessions {
    /// Sessions minted so far.
    minted: AtomicUsize,
    /// Currently valid session ids.
    live: Mutex<HashSet<String>>,
    /// Tools served instead of the configured ones, once replaced.
    tools: Mutex<Option<Vec<McpToolFixture>>>,
}

impl McpMockServerGuard {
    /// Serve `tools` from now on, in `tools/list` and `tools/call`, instead
    /// of the configured tools.
    ///
    /// # Panics
    ///
    /// Panics if `tools` has an invalid schema or the tools mutex is
    /// poisoned.
    pub fn set_tools(&self, tools: Vec<McpToolFixture>) {
        validate_tool_schemas(&tools);
        *self.sessions.tools.lock().unwrap() = Some(tools);
    }

    /// Expire every live session so the next request carrying one gets 404.
    ///
    /// # Panics
    ///
    /// Panics if the session mutex is poisoned.
    pub fn expire_sessions(&self) {
        self.sessions.live.lock().unwrap().clear();
    }

    /// Number of sessions minted by `initialize`.
    pub fn sessions_minted(&self) -> usize {
        self.sessions.minted.load(Ordering::SeqCst)
    }

    /// `MCP-Session-Id` header values of recorded requests with `method`.
    ///
    /// # Panics
    ///
    /// Panics if the state mutex is poisoned.
    pub fn session_ids_for(&self, method: &str) -> Vec<Option<String>> {
        let reqs = self.state.lock().unwrap();
        reqs.iter()
            .filter(|r| r.json_rpc_method.as_deref() == Some(method))
            .map(|r| request_header(&r.headers, "mcp-session-id").map(str::to_owned))
            .collect()
    }

    /// The `host:port` address string.
    pub fn endpoint(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    /// The last `tools/call` tool name received, if any.
    ///
    /// # Panics
    ///
    /// Panics if the state mutex is poisoned.
    pub fn last_tool_call_name(&self) -> Option<String> {
        let reqs = self.state.lock().unwrap();
        reqs.iter()
            .rev()
            .find(|r| r.json_rpc_method.as_deref() == Some("tools/call"))
            .and_then(|r| r.tool_name.clone())
    }

    /// Count of requests with the given JSON-RPC method.
    ///
    /// # Panics
    ///
    /// Panics if the state mutex is poisoned.
    pub fn method_count(&self, method: &str) -> usize {
        let reqs = self.state.lock().unwrap();
        reqs.iter()
            .filter(|r| r.json_rpc_method.as_deref() == Some(method))
            .count()
    }

    /// The configured endpoint path.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The port the server is listening on.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Clone of all captured requests.
    ///
    /// # Panics
    ///
    /// Panics if the state mutex is poisoned.
    pub fn received_requests(&self) -> Vec<McpRecordedRequest> {
        self.state.lock().unwrap().clone()
    }

    /// Count of `tools/call` requests for the given
    /// tool name.
    ///
    /// # Panics
    ///
    /// Panics if the state mutex is poisoned.
    pub fn tool_call_count(&self, tool_name: &str) -> usize {
        let reqs = self.state.lock().unwrap();
        reqs.iter()
            .filter(|r| r.tool_name.as_deref() == Some(tool_name))
            .count()
    }
}

impl Drop for McpMockServerGuard {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        _ = TcpStream::connect(format!("127.0.0.1:{}", self.port));
    }
}

// -----------------------------------------------------------------------------
// Server Lifecycle
// -----------------------------------------------------------------------------

/// Start an MCP mock server with default configuration.
///
/// # Panics
///
/// Panics if the server fails to bind or the config
/// path is invalid.
pub fn start_mcp_mock_server() -> McpMockServerGuard {
    start_mcp_mock_server_with_config(McpMockConfig::default())
}

/// Start an MCP mock server with custom configuration.
///
/// # Panics
///
/// Panics if the server fails to bind, the config
/// path is invalid, or any tool has a non-object
/// `inputSchema`.
pub fn start_mcp_mock_server_with_config(config: McpMockConfig) -> McpMockServerGuard {
    super::validate_config_path(&config.path);
    validate_tool_schemas(&config.tools);

    let (listener, port) = crate::net::port::bind_unique_port();
    let shutdown = Arc::new(AtomicBool::new(false));
    let state: Arc<Mutex<Vec<McpRecordedRequest>>> = Arc::new(Mutex::new(Vec::new()));

    let sessions = Arc::new(MockSessions::default());
    let flag = Arc::clone(&shutdown);
    let shared_state = Arc::clone(&state);
    let shared_sessions = Arc::clone(&sessions);
    let path = config.path.clone();
    let config = Arc::new(config);

    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            if flag.load(Ordering::Acquire) {
                break;
            }
            let cfg = Arc::clone(&config);
            let st = Arc::clone(&shared_state);
            let ss = Arc::clone(&shared_sessions);
            std::thread::spawn(move || handle_connection(stream, &cfg, &st, &ss));
        }
    });

    McpMockServerGuard {
        path,
        port,
        shutdown,
        state,
        sessions,
    }
}

// -----------------------------------------------------------------------------
// Connection Handler
// -----------------------------------------------------------------------------

/// Per-connection entry point; DELETE is special-cased
/// before the POST-only gate.
fn handle_connection(
    mut stream: TcpStream,
    config: &McpMockConfig,
    state: &Mutex<Vec<McpRecordedRequest>>,
    sessions: &MockSessions,
) {
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();

    let Some(req) = parse_agentic_request(&mut stream) else {
        return;
    };

    if req.method == "DELETE" {
        record_request(state, build_record(&req));
        // Only a DELETE the handler accepts ends the session.
        if config.enforce_sessions
            && path_matches(&req.path, &config.path)
            && let Some(session) = request_header(&req.headers, "mcp-session-id")
        {
            sessions.live.lock().unwrap().remove(session);
        }
        handle_delete(&mut stream, &req, config);
        return;
    }

    if req.method == "GET" {
        record_request(state, build_record(&req));
        handle_get_stream(&mut stream, &req, config);
        return;
    }

    if let Some(status) = reject_early(&req, config) {
        record_request(state, build_record(&req));
        write_response(&mut stream, status, reason_for(status), &[], "");
        return;
    }

    dispatch_json_rpc(&mut stream, config, state, sessions, &req);
}

/// `Some(status)` when the request is invalid before
/// JSON-RPC parsing.
fn reject_early(req: &AgenticHttpRequest, config: &McpMockConfig) -> Option<u16> {
    if req.method != "POST" {
        return Some(405);
    }
    if !path_matches(&req.path, &config.path) {
        return Some(404);
    }
    if req.body.is_empty() {
        return Some(400);
    }
    None
}

/// Parse JSON-RPC, record, and route to a handler.
fn dispatch_json_rpc(
    stream: &mut TcpStream,
    config: &McpMockConfig,
    state: &Mutex<Vec<McpRecordedRequest>>,
    sessions: &MockSessions,
    req: &AgenticHttpRequest,
) {
    let Ok(json) = serde_json::from_str::<Value>(&req.body) else {
        record_request(state, build_record(req));
        write_response(stream, 400, "Bad Request", &[], "");
        return;
    };

    let method = json.get("method").and_then(Value::as_str).map(str::to_owned);
    let id = json.get("id").cloned();
    let tool_name = extract_tool_name(&json);

    record_json_rpc(state, req, &id, &method, &tool_name);

    if config.enforce_sessions
        && method.as_deref() != Some("initialize")
        && let Some(status) = session_rejection(req, sessions)
    {
        write_response(stream, status, reason_for(status), &[], "");
        return;
    }

    let replaced = sessions.tools.lock().unwrap().clone();
    let tools = replaced.as_deref().unwrap_or(&config.tools);
    match method.as_deref() {
        Some("initialize") => handle_initialize(stream, config, &id, sessions, state),
        None if json.get("result").is_some() || json.get("error").is_some() => handle_notification(stream),
        Some("notifications/initialized") => handle_initialized(stream, config, sessions, req),
        Some("tools/list") => handle_tools_list_request(stream, config, req, &json, tools),
        Some("tools/call") if config.tools_call_not_found => write_response(stream, 404, "Not Found", &[], ""),
        Some("tools/call") => handle_tools_call(stream, config, tools, &id, tool_name),
        Some("ping") => handle_ping(stream, &id),
        _ => handle_unknown_method(stream, &id),
    }
}

/// Record a parsed JSON-RPC request with its id, method, and tool name.
fn record_json_rpc(
    state: &Mutex<Vec<McpRecordedRequest>>,
    req: &AgenticHttpRequest,
    id: &Option<Value>,
    method: &Option<String>,
    tool_name: &Option<String>,
) {
    let record = McpRecordedRequest {
        json_rpc_id: id.clone(),
        json_rpc_method: method.clone(),
        tool_name: tool_name.clone(),
        ..build_record(req)
    };
    record_request(state, record);
}

/// Accept `notifications/initialized`, first forgetting its session when
/// `expire_sessions_once_initialized` is set.
fn handle_initialized(
    stream: &mut TcpStream,
    config: &McpMockConfig,
    sessions: &MockSessions,
    req: &AgenticHttpRequest,
) {
    if config.expire_sessions_once_initialized
        && let Some(session) = request_header(&req.headers, "mcp-session-id")
    {
        sessions.live.lock().unwrap().remove(session);
    }
    handle_notification(stream);
}

/// HTTP reason phrase for early-rejection status codes.
fn reason_for(status: u16) -> &'static str {
    match status {
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Unknown",
    }
}

// -----------------------------------------------------------------------------
// Method Handlers
// -----------------------------------------------------------------------------

/// `Some(400)` without a session header, `Some(404)` for an unknown one.
fn session_rejection(req: &AgenticHttpRequest, sessions: &MockSessions) -> Option<u16> {
    let Some(session) = request_header(&req.headers, "mcp-session-id") else {
        return Some(400);
    };
    (!sessions.live.lock().unwrap().contains(session)).then_some(404)
}

/// Case-insensitive header lookup on recorded `(name, value)` pairs.
fn request_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

/// Capabilities envelope; emits `MCP-Session-Id`
/// when `stateful_sessions` is set.
fn handle_initialize(
    stream: &mut TcpStream,
    config: &McpMockConfig,
    id: &Option<Value>,
    sessions: &MockSessions,
    state: &Mutex<Vec<McpRecordedRequest>>,
) {
    let mut result = initialize_result(config, id);

    let session_id = mint_session(config, sessions);

    if let Some(n) = config.oversized_initialize_bytes {
        result["result"]["serverInfo"]["padding"] = json!("x".repeat(n));
        write_chunked_json(stream, &result.to_string(), session_id.as_deref());
        return;
    }

    if config.sse_initialize_held_open {
        write_held_open_sse(stream, &result.to_string(), session_id.as_deref());
        return;
    }

    if config.ping_before_initialize_result {
        write_sse_after_ping(
            stream,
            &result.to_string(),
            session_id.as_deref(),
            state,
            config.initialize_result_delay,
        );
        return;
    }

    let body = result.to_string();
    let mut headers: Vec<(&str, String)> = vec![("Content-Type", "application/json".to_owned())];

    if let Some(session_id) = session_id {
        headers.push(("MCP-Session-Id", session_id));
    }

    write_response(stream, 200, "OK", &headers, &body);
}

/// The `initialize` result envelope for request `id`.
fn initialize_result(config: &McpMockConfig, id: &Option<Value>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "protocolVersion": config.protocol_version,
            "capabilities": { "tools": {} },
            "serverInfo": {
                "name": config.server_name,
                "version": DEFAULT_SERVER_VERSION,
            }
        }
    })
}

/// Session id for an `initialize` reply: unique and tracked under
/// `enforce_sessions`, otherwise the fixed id when `stateful_sessions` is set.
fn mint_session(config: &McpMockConfig, sessions: &MockSessions) -> Option<String> {
    if !config.enforce_sessions {
        return config.stateful_sessions.then(|| MOCK_SESSION_ID.to_owned());
    }
    let n = sessions.minted.fetch_add(1, Ordering::SeqCst) + 1;
    let session = format!("mock-mcp-session-{n}");
    sessions.live.lock().unwrap().insert(session.clone());
    Some(session)
}

/// Send `message` as one SSE event, then hold the stream open with keepalive
/// comments until the client closes it or a bounded wait elapses.
fn write_held_open_sse(stream: &mut TcpStream, message: &str, session_id: Option<&str>) {
    let mut head = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n");
    if let Some(session_id) = session_id {
        head.push_str("MCP-Session-Id: ");
        head.push_str(session_id);
        head.push_str("\r\n");
    }
    head.push_str("Connection: close\r\n\r\n");
    let event = format!("data: {message}\n\n");
    if stream.write_all(head.as_bytes()).is_err()
        || stream.write_all(event.as_bytes()).is_err()
        || stream.flush().is_err()
    {
        return;
    }
    for _ in 0..300 {
        std::thread::sleep(Duration::from_millis(100));
        if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
            return;
        }
    }
}

/// Send a `ping` on the `initialize` SSE stream, wait for the client's pong
/// POST (a response with the ping id), then send `message` and close.
fn write_sse_after_ping(
    stream: &mut TcpStream,
    message: &str,
    session_id: Option<&str>,
    state: &Mutex<Vec<McpRecordedRequest>>,
    result_delay: Option<Duration>,
) {
    let mut head = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n");
    if let Some(session_id) = session_id {
        head.push_str("MCP-Session-Id: ");
        head.push_str(session_id);
        head.push_str("\r\n");
    }
    head.push_str("Connection: close\r\n\r\n");
    let ping_id = format!("mock-ping-{}", session_id.unwrap_or("none"));
    let ping = json!({ "jsonrpc": "2.0", "id": ping_id, "method": "ping" });
    if stream.write_all(head.as_bytes()).is_err()
        || stream.write_all(format!("data: {ping}\n\n").as_bytes()).is_err()
        || stream.flush().is_err()
    {
        return;
    }
    if !wait_for_pong(state, &Value::String(ping_id)) {
        return;
    }
    if let Some(delay) = result_delay {
        std::thread::sleep(delay);
    }
    let _sent = stream
        .write_all(format!("data: {message}\n\n").as_bytes())
        .and_then(|()| stream.flush());
}

/// Wait up to five seconds for the client's answer to `ping_id`.
fn wait_for_pong(state: &Mutex<Vec<McpRecordedRequest>>, ping_id: &Value) -> bool {
    for _ in 0..100 {
        let answered = state
            .lock()
            .unwrap()
            .iter()
            .any(|r| r.json_rpc_method.is_none() && r.json_rpc_id.as_ref() == Some(ping_id));
        if answered {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

/// Write a JSON body with chunked transfer encoding in 4 KiB chunks.
fn write_chunked_json(stream: &mut TcpStream, body: &str, session_id: Option<&str>) {
    let mut head = String::from("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n");
    if let Some(session_id) = session_id {
        head.push_str("MCP-Session-Id: ");
        head.push_str(session_id);
        head.push_str("\r\n");
    }
    head.push_str("Connection: close\r\n\r\n");
    if stream.write_all(head.as_bytes()).is_err() {
        return;
    }
    for chunk in body.as_bytes().chunks(4096) {
        let framed = [format!("{:x}\r\n", chunk.len()).as_bytes(), chunk, b"\r\n"].concat();
        if stream.write_all(&framed).is_err() {
            return;
        }
    }
    _ = stream.write_all(b"0\r\n\r\n");
}

/// Notifications have no `id`, so the MCP spec
/// requires 202 with no JSON-RPC body.
fn handle_notification(stream: &mut TcpStream) {
    write_response(stream, 202, "Accepted", &[], "");
}

/// Select the listing for the incoming bearer before paginating it.
fn handle_tools_list_request(
    stream: &mut TcpStream,
    config: &McpMockConfig,
    req: &AgenticHttpRequest,
    json: &Value,
    tools: &[McpToolFixture],
) {
    let auth = request_header(&req.headers, "authorization");
    if config.require_authorization && auth.is_none_or(str::is_empty) {
        write_response(stream, 401, "Unauthorized", &[], "");
        return;
    }
    let tools = auth
        .and_then(|bearer| config.tools_by_bearer.get(bearer))
        .map_or(tools, Vec::as_slice);
    let cursor = json.pointer("/params/cursor").and_then(Value::as_str);
    let id = json.get("id").unwrap_or(&Value::Null);
    handle_tools_list(stream, tools, id, config.page_size, cursor);
}

/// Serialize a page of tools, including its continuation cursor if any.
fn handle_tools_list(
    stream: &mut TcpStream,
    tools: &[McpToolFixture],
    id: &Value,
    page_size: Option<usize>,
    cursor: Option<&str>,
) {
    let offset: usize = cursor.and_then(|c| c.parse().ok()).unwrap_or(0);
    let (page, next_cursor) = match page_size {
        Some(size) if size > 0 => {
            let end = (offset + size).min(tools.len());
            let next = (end < tools.len()).then(|| end.to_string());
            (tools.get(offset..end).unwrap_or(&[]), next)
        },
        _ => (tools, None),
    };

    let tools: Vec<Value> = page.iter().map(listed_tool).collect();

    let mut result = json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": { "tools": tools }
    });
    if let Some(next) = next_cursor {
        result["result"]["nextCursor"] = json!(next);
    }

    let body = result.to_string();
    write_response(
        stream,
        200,
        "OK",
        &[("Content-Type", "application/json".to_owned())],
        &body,
    );
}

/// Serialize a tool definition with its required input schema.
fn listed_tool(fixture: &McpToolFixture) -> Value {
    let mut tool = json!({
        "name": fixture.name,
        "inputSchema": fixture.input_schema,
    });
    if let Some(description) = &fixture.description {
        tool["description"] = json!(description);
    }
    if let Some(annotations) = &fixture.annotations {
        tool["annotations"] = annotations.clone();
    }
    tool
}

/// Known tools get a content result; unknown tools
/// get `-32602` so tests can distinguish.
fn handle_tools_call(
    stream: &mut TcpStream,
    config: &McpMockConfig,
    tools: &[McpToolFixture],
    id: &Option<Value>,
    tool_name: Option<String>,
) {
    let name = tool_name.unwrap_or_default();
    let fixture = tools.iter().find(|t| t.name == name);
    if let Some(delay) = config.tool_call_delay {
        std::thread::sleep(delay);
    }
    let Some(fixture) = fixture else {
        write_unknown_tool_error(stream, id);
        return;
    };

    if config.failing_tools.iter().any(|t| t == &name) {
        write_failing_tool_result(stream, id, &name);
    } else {
        let result_text = tool_result_text(fixture, &name);
        if config.sse_tool_results {
            write_known_tool_result_sse(
                stream,
                id,
                &result_text,
                config.oversized_sse_bytes,
                config.structured_content.as_ref(),
            );
        } else {
            write_known_tool_result(stream, id, &result_text, config.structured_content.as_ref());
        }
    }
}

/// The `tools/call` content text for a known tool.
fn tool_result_text<'a>(fixture: &'a McpToolFixture, name: &str) -> Cow<'a, str> {
    match fixture.result_text.as_deref() {
        Some(text) => Cow::Borrowed(text),
        None => Cow::Owned(format!("mock result for {name}")),
    }
}

/// Empty result object per MCP spec.
fn handle_ping(stream: &mut TcpStream, id: &Option<Value>) {
    let result = json!({"jsonrpc": "2.0", "id": id, "result": {}});
    let body = result.to_string();
    write_response(
        stream,
        200,
        "OK",
        &[("Content-Type", "application/json".to_owned())],
        &body,
    );
}

/// Permissive 204 regardless of session state;
/// stricter validation deferred to later PRs.
fn handle_delete(stream: &mut TcpStream, req: &AgenticHttpRequest, config: &McpMockConfig) {
    if !path_matches(&req.path, &config.path) {
        write_response(stream, 404, "Not Found", &[], "");
        return;
    }
    write_response(stream, 204, "No Content", &[], "");
}

/// The eager server->client "common stream" rmcp opens after initialize.
///
/// When `serve_get_stream` is unset we mirror the default `reject_early`
/// behaviour (405), so existing tests see identical wire behaviour. When set,
/// we return an open `text/event-stream` (HTTP 200) and hold it open with
/// keepalive comments until the client (the rmcp worker) closes the connection
/// on transport drop. SSE comment lines (`: ...`) carry no event data, so the
/// transport's SSE parser ignores them — this exercises the GET-common-stream
/// success arm without injecting spurious server->client messages.
fn handle_get_stream(stream: &mut TcpStream, req: &AgenticHttpRequest, config: &McpMockConfig) {
    if !config.serve_get_stream {
        write_response(stream, 405, "Method Not Allowed", &[], "");
        return;
    }
    if !path_matches(&req.path, &config.path) {
        write_response(stream, 404, "Not Found", &[], "");
        return;
    }

    let head = "HTTP/1.1 200 OK\r\n\
                Content-Type: text/event-stream\r\n\
                Cache-Control: no-cache\r\n\
                \r\n";
    if stream.write_all(head.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }

    // Hold the stream open until the client closes it (transport drop). The
    // bounded cap keeps a stuck thread from leaking past the test's lifetime.
    for _ in 0..600 {
        if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
            return; // client closed -> exit the connection thread
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// JSON-RPC `-32601` error for unrecognized methods.
fn handle_unknown_method(stream: &mut TcpStream, id: &Option<Value>) {
    let result = json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": -32601,
            "message": "Method not found",
        }
    });
    let body = result.to_string();
    write_response(
        stream,
        200,
        "OK",
        &[("Content-Type", "application/json".to_owned())],
        &body,
    );
}

// -----------------------------------------------------------------------------
// Utilities
// -----------------------------------------------------------------------------

/// Pre-populate non-JSON-RPC fields from the raw HTTP
/// request; callers fill in method/id/tool after parsing.
fn build_record(req: &AgenticHttpRequest) -> McpRecordedRequest {
    McpRecordedRequest {
        body: req.body.clone(),
        headers: req.headers.clone(),
        http_method: req.method.clone(),
        json_rpc_id: None,
        json_rpc_method: None,
        path: req.path.clone(),
        tool_name: None,
        uri: req.uri.clone(),
    }
}

/// Catches schemas set directly via `pub input_schema`
/// that bypass `with_input_schema` validation.
fn validate_tool_schemas(tools: &[McpToolFixture]) {
    for tool in tools {
        assert!(
            tool.input_schema.is_object(),
            "tool '{}': inputSchema must be a JSON object",
            tool.name
        );
        assert!(
            tool.input_schema.get("type").and_then(Value::as_str) == Some("object"),
            "tool '{}': inputSchema must have \"type\": \"object\"",
            tool.name
        );
    }
}

/// `params.name` from a `tools/call` body.
fn extract_tool_name(json: &Value) -> Option<String> {
    json.get("params")
        .and_then(|p| p.get("name"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// Query strings are stripped during parsing, so this
/// is a plain equality check.
fn path_matches(request_path: &str, config_path: &str) -> bool {
    request_path == config_path
}

/// Lock is held only for the push; callers must
/// not hold their own lock across this call.
fn record_request(state: &Mutex<Vec<McpRecordedRequest>>, record: McpRecordedRequest) {
    state.lock().unwrap().push(record);
}

/// Successful `tools/call` content result.
fn write_known_tool_result(stream: &mut TcpStream, id: &Option<Value>, text: &str, structured: Option<&Value>) {
    let mut result = json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": [{
                "type": "text",
                "text": text,
            }],
            "isError": false,
        }
    });
    if let Some(structured) = structured {
        result["result"]["structuredContent"] = structured.clone();
    }

    let body = result.to_string();
    write_response(
        stream,
        200,
        "OK",
        &[("Content-Type", "application/json".to_owned())],
        &body,
    );
}

/// Successful `tools/call` content result emitted as SSE.
fn write_known_tool_result_sse(
    stream: &mut TcpStream,
    id: &Option<Value>,
    text: &str,
    oversized_bytes: Option<usize>,
    structured: Option<&Value>,
) {
    let mut result = json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": [{"type": "text", "text": text}],
            "isError": false,
        }
    });
    if let Some(structured) = structured {
        result["result"]["structuredContent"] = structured.clone();
    }

    // Pad the result if oversized_bytes is set to trigger transport's wire ceiling
    if let Some(n) = oversized_bytes {
        let current_len = result.to_string().len();
        if current_len < n {
            result["result"]["_padding"] = json!("x".repeat(n - current_len));
        }
    }

    let sse_body = format!("data: {result}\n\n");
    let resp = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream\r\n\
         Cache-Control: no-cache\r\n\
         Connection: close\r\n\
         Content-Length: {}\r\n\
         \r\n\
         {sse_body}",
        sse_body.len()
    );

    let _sent = stream.write_all(resp.as_bytes());
}

/// `tools/call` content result flagged `isError: true`, so the dispatch filter
/// records the `mcp_call` as failed.
fn write_failing_tool_result(stream: &mut TcpStream, id: &Option<Value>, name: &str) {
    let result = json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": [{
                "type": "text",
                "text": format!("mock failure for {name}"),
            }],
            "isError": true,
        }
    });

    let body = result.to_string();
    write_response(
        stream,
        200,
        "OK",
        &[("Content-Type", "application/json".to_owned())],
        &body,
    );
}

/// JSON-RPC `-32602` error for unknown tool names.
fn write_unknown_tool_error(stream: &mut TcpStream, id: &Option<Value>) {
    let result = json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": -32602,
            "message": "Unknown tool",
        }
    });

    let body = result.to_string();
    write_response(
        stream,
        200,
        "OK",
        &[("Content-Type", "application/json".to_owned())],
        &body,
    );
}
