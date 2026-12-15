// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Wire tests for the managed Responses WebSocket example.

use std::{collections::HashMap, time::Duration};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures::{SinkExt as _, StreamExt as _};
use praxis_core::config::Config;
use praxis_test_utils::{
    CapturedWsMessage, ProxyGuard, WsBackendEvent, WsServerAction, example_config_path, free_port, patch_yaml,
    start_proxy, start_scripted_websocket_backend,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader},
    net::{TcpListener, TcpSocket, TcpStream},
    time::timeout,
};
use tokio_tungstenite::{
    WebSocketStream, client_async,
    tungstenite::{Message, client::IntoClientRequest as _},
};

const WAIT: Duration = Duration::from_secs(8);
const ALICE: &str = "Basic YWxpY2U6ZXhhbXBsZS1wYXNzd29yZA==";

struct TestGateway {
    proxy: ProxyGuard,
    backend: TcpListener,
}

impl TestGateway {
    async fn start(extra_config: &str) -> Self {
        Self::with_config(|yaml| {
            if extra_config.is_empty() {
                return yaml;
            }
            yaml.replace(
                "    upgrade_policy:\n",
                &format!("    upgrade_policy:\n      managed_websocket:\n{extra_config}"),
            )
        })
        .await
    }

    async fn with_config(configure: impl FnOnce(String) -> String) -> Self {
        let backend = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let yaml =
            configure(std::fs::read_to_string(example_config_path("openai/responses/managed-websocket.yaml")).unwrap());
        let config = Config::from_yaml(&patch_yaml(
            &yaml,
            free_port(),
            &HashMap::from([("127.0.0.1:3001", backend.local_addr().unwrap().port())]),
        ))
        .unwrap();
        Self {
            proxy: start_proxy(&config),
            backend,
        }
    }
}

async fn backend_request(backend: &TcpListener) -> (TcpStream, Value) {
    let (socket, _) = timeout(WAIT, backend.accept())
        .await
        .expect("backend must receive an HTTP request")
        .unwrap();
    timeout(WAIT, read_backend_request(socket)).await.unwrap()
}

async fn read_backend_request(socket: TcpStream) -> (TcpStream, Value) {
    let mut socket = BufReader::new(socket);
    let mut line = String::new();
    socket.read_line(&mut line).await.unwrap();
    assert_eq!(
        line.trim_end(),
        "POST /v1/responses HTTP/1.1",
        "vLLM receives an ordinary POST"
    );
    let mut headers = http::HeaderMap::new();
    loop {
        line.clear();
        assert_ne!(
            socket.read_line(&mut line).await.unwrap(),
            0,
            "incomplete backend request"
        );
        if line == "\r\n" {
            break;
        }
        let (name, value) = line.split_once(':').unwrap();
        headers.append(
            http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            value.trim().parse().unwrap(),
        );
    }
    assert_eq!(
        headers["authorization"], "Bearer synthetic-vllm-key",
        "route must inject vLLM credentials"
    );
    assert_eq!(
        headers.get_all("authorization").iter().count(),
        1,
        "gateway credential must be stripped"
    );
    assert!(!headers.contains_key("upgrade"), "vLLM must receive HTTP");
    assert!(
        !headers.contains_key("x-tenant-id"),
        "client tenant header must stay at the gateway"
    );
    assert!(
        !headers.contains_key("x-user-id"),
        "client user header must stay at the gateway"
    );
    let size: usize = headers["content-length"].to_str().unwrap().parse().unwrap();
    assert!(size <= 1024 * 1024, "fixture only accepts bounded turn bodies");
    let mut body = vec![0; size];
    socket.read_exact(&mut body).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    if body["stream"] == true {
        assert_eq!(headers["accept-encoding"], "identity", "SSE must use plain encoding");
    }
    (socket.into_inner(), body)
}

async fn websocket(
    addr: &str,
    credential: Option<&str>,
    slow_reader: bool,
) -> Result<WebSocketStream<TcpStream>, tokio_tungstenite::tungstenite::Error> {
    let mut request = format!("ws://{addr}/v1/responses").into_client_request().unwrap();
    if let Some(credential) = credential {
        request
            .headers_mut()
            .insert("authorization", credential.parse().unwrap());
    }
    request.headers_mut().insert("x-tenant-id", "forged".parse().unwrap());
    request.headers_mut().insert("x-user-id", "bob".parse().unwrap());
    let socket = TcpSocket::new_v4().unwrap();
    if slow_reader {
        socket.set_recv_buffer_size(16384).unwrap();
    }
    let socket = socket.connect(addr.parse().unwrap()).await.unwrap();
    let (ws, response) = timeout(WAIT, Box::pin(client_async(request, socket))).await.unwrap()?;
    assert_eq!(response.status(), 101, "the route must switch protocols");
    Ok(ws)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_websocket_rejects_browser_origin() {
    let gateway = TestGateway::start("").await;
    let mut request = format!("ws://{}/v1/responses", gateway.proxy.addr())
        .into_client_request()
        .unwrap();
    request.headers_mut().insert("authorization", ALICE.parse().unwrap());
    request
        .headers_mut()
        .insert("origin", "https://browser.example".parse().unwrap());
    let transport = TcpStream::connect(gateway.proxy.addr()).await.unwrap();
    let error = timeout(WAIT, Box::pin(client_async(request, transport)))
        .await
        .unwrap()
        .unwrap_err();
    let tokio_tungstenite::tungstenite::Error::Http(response) = error else {
        panic!("expected a rejected upgrade, got {error}");
    };
    assert_eq!(response.status(), 403);
    assert!(
        timeout(Duration::from_millis(100), gateway.backend.accept())
            .await
            .is_err()
    );
}

async fn create(ws: &mut WebSocketStream<TcpStream>, model: &str, store: bool) {
    ws.send(Message::text(
        json!({
            "type": "response.create",
            "model": model,
            "input": "Hello",
            "store": store,
            "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}],
        })
        .to_string(),
    ))
    .await
    .unwrap();
}

async fn next_event(ws: &mut WebSocketStream<TcpStream>) -> Value {
    let message = timeout(WAIT, ws.next())
        .await
        .expect("downstream must receive an event")
        .unwrap()
        .unwrap();
    serde_json::from_str(message.to_text().expect("expected text event")).expect("expected a JSON event")
}

async fn start_sse(socket: &mut TcpStream) {
    socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").await.unwrap();
}

async fn chunk(socket: &mut TcpStream, data: &[u8]) -> std::io::Result<()> {
    socket.write_all(format!("{:x}\r\n", data.len()).as_bytes()).await?;
    socket.write_all(data).await?;
    socket.write_all(b"\r\n").await
}

fn sse(event: &Value) -> String {
    format!("event: {}\r\ndata: {event}\r\n\r\n", event["type"].as_str().unwrap())
}

fn created() -> Value {
    json!({
        "type": "response.created",
        "sequence_number": 0,
        "response": {"id": "resp_ws_fixture", "object": "response", "model": "vllm", "status": "in_progress", "output": []},
    })
}

async fn send_created(socket: &mut TcpStream) {
    start_sse(socket).await;
    let mut upstream = created();
    upstream["sequence_number"] = json!(100);
    let event = sse(&upstream);
    chunk(socket, &event.as_bytes()[..event.len() - 2]).await.unwrap();
    chunk(socket, &event.as_bytes()[event.len() - 2..]).await.unwrap();
}

async fn http_responses_post(addr: &str, body: &str, headers: &str) -> String {
    let mut socket = TcpStream::connect(addr).await.unwrap();
    socket.write_all(format!(
        "POST /v1/responses HTTP/1.1\r\nHost: {addr}\r\nAuthorization: {ALICE}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n{body}",
        body.len(),
    ).as_bytes()).await.unwrap();
    let mut response = String::new();
    timeout(WAIT, socket.read_to_string(&mut response))
        .await
        .unwrap()
        .unwrap();
    response
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_websocket_streams_before_backend_completion() {
    let gateway = TestGateway::start("").await;
    assert!(matches!(
        websocket(gateway.proxy.addr(), None, false).await,
        Err(tokio_tungstenite::tungstenite::Error::Http(response)) if response.status() == 401
    ));
    let mut ws = websocket(gateway.proxy.addr(), Some(ALICE), false).await.unwrap();
    ws.send(Message::text(
        r#"{"type":"response.create","model":"denied-model","model":"vllm","input":"Hello","store":false}"#,
    ))
    .await
    .unwrap();
    let duplicate = next_event(&mut ws).await;
    assert_eq!(duplicate["status"], 400, "{duplicate}");
    create(&mut ws, "vllm", true).await;
    let unsupported_store = next_event(&mut ws).await;
    assert_eq!(unsupported_store["status"], 400, "{unsupported_store}");
    ws.send(Message::text(
        r#"{"type":"response.create","model":"vllm","input":"Hello","store":false,"previous_input_messages":[{"role":"user","content":"Earlier"}]}"#,
    ))
    .await
    .unwrap();
    let history_error = next_event(&mut ws).await;
    assert_eq!(history_error["status"], 400, "{history_error}");
    assert!(
        history_error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("earlier messages in input"),
        "{history_error}"
    );
    ws.send(Message::text(
        r#"{"type":"response.create","model":"vllm","input":"Hello","store":false,"stream_id":"lane-1"}"#,
    ))
    .await
    .unwrap();
    let lane_error = next_event(&mut ws).await;
    assert_eq!(lane_error["stream_id"], "lane-1");
    assert_eq!(lane_error["error"]["param"], "stream_id");
    ws.send(Message::text(
        r#"{"type":"response.create","model":"a","model":"vllm","store":false,"stream_id":"lane-1"}"#,
    ))
    .await
    .unwrap();
    let duplicate_on_lane = next_event(&mut ws).await;
    assert_eq!(duplicate_on_lane["stream_id"], "lane-1");
    assert_eq!(duplicate_on_lane["error"]["param"], "model");
    ws.send(Message::text(
        r#"{"type":"response.create","model":"vllm","input":"Hello","store":false,"tools":[{"type":"code_interpreter","container":{"type":"auto"}}]}"#,
    )).await.unwrap();
    let tool_error = next_event(&mut ws).await;
    assert_eq!(tool_error["status"], 400);
    assert!(
        tool_error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("code_interpreter"),
        "{tool_error}"
    );
    create(&mut ws, "denied-model", false).await;
    let denied = next_event(&mut ws).await;
    assert_eq!(denied["status"], 404, "{denied}");
    assert!(
        timeout(Duration::from_millis(100), gateway.backend.accept())
            .await
            .is_err()
    );

    create(&mut ws, "vllm", false).await;
    let (mut inference, body) = backend_request(&gateway.backend).await;
    assert_eq!(body["model"], "vllm");
    assert_eq!(body["stream"], true);
    assert_eq!(body["store"], false);
    assert_eq!(body["tools"][0]["name"], "lookup");
    assert!(body.get("type").is_none());
    send_created(&mut inference).await;
    // The test itself holds the only handle that can send the rest of the SSE.
    let first = next_event(&mut ws).await;
    assert_eq!(first["type"], "response.created");
    assert_eq!(first["sequence_number"], 0, "normalize the upstream sequence number");
    assert_eq!(first["response"]["id"], "resp_ws_fixture");
    assert_eq!(first["response"]["status"], "in_progress");

    let part = json!({"type": "output_text", "text": "héllo", "annotations": []});
    let item =
        json!({"type": "message", "id": "msg_ws", "role": "assistant", "status": "completed", "content": [part]});
    let completed = json!({
        "id": "resp_ws_fixture", "object": "response", "model": "vllm", "status": "completed",
        "output": [item], "usage": {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
    });
    let tail = [
        json!({"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"id":"msg_ws","type":"message","role":"assistant","status":"in_progress","content":[]}}),
        json!({"type":"response.content_part.added","sequence_number":2,"output_index":0,"content_index":0,"item_id":"msg_ws","part":{"type":"output_text","text":"","annotations":[]}}),
        json!({"type":"response.output_text.delta","sequence_number":3,"output_index":0,"content_index":0,"item_id":"msg_ws","delta":"héllo"}),
        json!({"type":"response.output_text.done","sequence_number":4,"output_index":0,"content_index":0,"item_id":"msg_ws","text":"héllo"}),
        json!({"type":"response.content_part.done","sequence_number":5,"output_index":0,"content_index":0,"item_id":"msg_ws","part":part}),
        json!({"type":"response.output_item.done","sequence_number":6,"output_index":0,"item":item}),
        json!({"type":"response.completed","sequence_number":7,"response":completed}),
    ];
    for event in &tail {
        let frame = sse(event);
        if let Some(split) = frame.find('é') {
            let (left, right) = frame.as_bytes().split_at(split + 1);
            chunk(&mut inference, left).await.unwrap();
            chunk(&mut inference, right).await.unwrap();
        } else {
            chunk(&mut inference, frame.as_bytes()).await.unwrap();
        }
    }
    inference.write_all(b"0\r\n\r\n").await.unwrap();
    for expected in tail {
        let actual = next_event(&mut ws).await;
        assert_eq!(actual["type"], expected["type"]);
        assert_eq!(actual["sequence_number"], expected["sequence_number"]);
        if actual["type"] == "response.output_text.delta" {
            assert_eq!(actual, expected);
        }
        if actual["type"] == "response.completed" {
            assert_eq!(actual["response"]["output"], expected["response"]["output"]);
            assert_eq!(actual["response"]["usage"]["total_tokens"], 5);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_websocket_rejects_protected_sse_before_forwarding_events() {
    let gateway = TestGateway::start("").await;
    let mut ws = websocket(gateway.proxy.addr(), Some(ALICE), false).await.unwrap();
    create(&mut ws, "vllm", false).await;
    let (mut inference, _) = backend_request(&gateway.backend).await;
    let event = sse(&created());
    inference.write_all(format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-transform\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{event}\r\n",
        event.len(),
    ).as_bytes()).await.unwrap();
    let error = next_event(&mut ws).await;
    assert_eq!(error["type"], "error");
    assert_eq!(error["status"], 502);
    expect_backend_disconnect(&mut inference).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_websocket_translates_stream_failure_to_websocket_error() {
    let gateway = TestGateway::start("").await;
    let mut ws = websocket(gateway.proxy.addr(), Some(ALICE), false).await.unwrap();
    create(&mut ws, "vllm", false).await;
    let (mut inference, _) = backend_request(&gateway.backend).await;
    send_created(&mut inference).await;
    assert_eq!(next_event(&mut ws).await, created());

    let error = json!({
        "type": "error", "sequence_number": 1,
        "code": "provider_error", "message": "provider-private-content", "param": null,
    });
    chunk(&mut inference, sse(&error).as_bytes()).await.unwrap();
    inference.write_all(b"0\r\n\r\n").await.unwrap();
    let actual = next_event(&mut ws).await;
    assert_eq!(actual["type"], "error");
    assert_eq!(actual["status"], 502);
    assert_eq!(actual["error"]["code"], "upstream_error");
    assert!(!actual.to_string().contains("provider-private-content"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_websocket_preserves_ordinary_http_post() {
    let gateway = TestGateway::start("").await;
    let response = http_responses_post(
        gateway.proxy.addr(),
        r#"{"model":"vllm","input":"HTTP","store":false,"stream":false}"#,
        "",
    );
    let backend = async {
        let (mut socket, body) = backend_request(&gateway.backend).await;
        assert_eq!(body["stream"], false);
        assert_eq!(body["input"], "HTTP");
        let body = r#"{"id":"resp_http","object":"response","status":"completed","output":[]}"#;
        socket.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
    };
    let (response, ()) = tokio::join!(response, backend);
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(
        response.ends_with(r#"{"id":"resp_http","object":"response","status":"completed","output":[]}"#),
        "{response}"
    );

    let response = h2_responses_post(gateway.proxy.addr(), "");
    let backend = async {
        let (mut socket, body) = backend_request(&gateway.backend).await;
        assert_eq!(body["stream"], true);
        let mut first = created();
        first["sequence_number"] = json!(100);
        let terminal = json!({
            "type": "response.completed", "sequence_number": 101,
            "response": {"id":"resp_ws_fixture","object":"response","status":"completed","output":[]},
        });
        let body = sse(&first) + &sse(&terminal);
        let digest = STANDARD.encode(openssl::sha::sha256(body.as_bytes()));
        let headers = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nETag: \"upstream\"\r\nContent-Digest: sha-256=:{digest}:\r\nRepr-Digest: sha-256=:{digest}:\r\nConnection: close\r\n\r\n",
            body.len()
        );
        socket.write_all(headers.as_bytes()).await.unwrap();
        socket.write_all(body.as_bytes()).await.unwrap();
    };
    let ((head, response, trailers), ()) = timeout(WAIT, async { tokio::join!(response, backend) }).await.unwrap();
    assert_eq!(head.status, 200);
    assert!(trailers.is_none());
    for header in ["content-length", "etag", "content-digest", "repr-digest"] {
        assert!(!head.headers.contains_key(header), "invalidated {header} survived");
    }
    let events: Vec<Value> = response
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|payload| serde_json::from_str(payload).unwrap())
        .collect();
    assert_eq!(events[0], created(), "HTTP POST also normalizes the sequence");
    assert_eq!(events[1]["type"], "response.completed");
    assert_eq!(events[1]["sequence_number"], 1);
}

async fn h2_responses_post(
    addr: &str,
    accept_encoding: &str,
) -> (http::response::Parts, String, Option<http::HeaderMap>) {
    let transport = TcpStream::connect(addr).await.unwrap();
    let (mut client, connection) = Box::pin(h2::client::handshake(transport)).await.unwrap();
    let driver = tokio::spawn(Box::pin(connection));
    let payload = bytes::Bytes::from_static(br#"{"model":"vllm","input":"HTTP SSE","store":false,"stream":true}"#);
    let request = http::Request::post(format!("http://{addr}/v1/responses"))
        .header(http::header::AUTHORIZATION, ALICE)
        .header(http::header::ACCEPT_ENCODING, accept_encoding)
        .header(http::header::CONTENT_TYPE, "application/json")
        .header(http::header::CONTENT_LENGTH, payload.len())
        .body(())
        .unwrap();
    let (response, mut upload) = client.send_request(request, false).unwrap();
    upload.send_data(payload, true).unwrap();
    let response = response.await.unwrap();
    let (parts, mut body) = response.into_parts();
    let mut result = Vec::new();
    while let Some(chunk) = body.data().await {
        result.extend(chunk.unwrap());
    }
    let trailers = body.trailers().await.unwrap();
    driver.abort();
    let _stopped = driver.await;
    (parts, String::from_utf8(result).unwrap(), trailers)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn standalone_stream_rejects_identity_exclusion() {
    let gateway = TestGateway::start("").await;
    let (head, body, _) = timeout(WAIT, h2_responses_post(gateway.proxy.addr(), "gzip, identity;q=0"))
        .await
        .unwrap();
    assert_eq!(head.status, 406);
    assert!(body.contains("Allow identity in Accept-Encoding"));
    assert!(
        timeout(Duration::from_millis(100), gateway.backend.accept())
            .await
            .is_err()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn standalone_stream_enforces_tool_restoration_after_early_hints() {
    let gateway = TestGateway::with_config(|yaml| {
        yaml.replacen(
            "      - filter: openai_responses_proxy\n",
            "      - filter: openai_client_tool_compat\n      - filter: openai_responses_proxy\n",
            1,
        )
    })
    .await;
    let request = r#"{"model":"vllm","input":"Hello","store":false,"stream":true,"tools":[{"type":"custom","name":"edit","format":{"type":"text"}}]}"#;
    let response = http_responses_post(gateway.proxy.addr(), request, "Cache-Control: no-transform\r\n").await;
    assert!(response.contains("HTTP/1.1 400"), "{response}");
    assert!(response.contains("Omit no-transform from Cache-Control"), "{response}");
    assert!(
        timeout(Duration::from_millis(100), gateway.backend.accept())
            .await
            .is_err()
    );

    let downstream = http_responses_post(gateway.proxy.addr(), request, "");
    let backend = async {
        let (mut socket, body) = backend_request(&gateway.backend).await;
        assert_eq!(body["tools"][0]["type"], "function");
        let mut first = created();
        first["response"]["tools"] = body["tools"].clone();
        let event = sse(&first);
        socket.write_all(format!(
                "HTTP/1.1 103 Early Hints\r\nLink: </assets/style.css>; rel=preload; as=style\r\n\r\nHTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-transform\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{event}",
                event.len(),
            ).as_bytes()).await.unwrap();
    };
    let (response, ()) = timeout(WAIT, async { tokio::join!(downstream, backend) })
        .await
        .unwrap();
    assert!(response.contains("HTTP/1.1 502"), "{response}");
    assert!(
        response.contains("Ask your administrator to use an unencoded Responses stream"),
        "{response}"
    );
    assert!(!response.contains("event: response.created"), "{response}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn standalone_stream_delivers_terminal_with_upstream_trailers() {
    let gateway = TestGateway::with_config(|yaml| {
        yaml.replace("            http:\n", "            http:\n              version: h2\n")
    })
    .await;
    let mut first = created();
    first["sequence_number"] = json!(100);
    let terminal = json!({
        "type": "response.completed", "sequence_number": 101,
        "response": {"id":"resp_ws_fixture","object":"response","status":"completed","output":[]},
    });
    let original = sse(&first) + &sse(&terminal);
    let digest = STANDARD.encode(openssl::sha::sha256(original.as_bytes()));
    let backend = async {
        let (transport, _) = gateway.backend.accept().await.unwrap();
        let mut connection = h2::server::handshake(transport).await.unwrap();
        for cache_control in ["extension=\"a,no-transform,b\"", "private, No-Transform"] {
            let (request, mut respond) = connection.accept().await.unwrap().unwrap();
            assert_eq!(request.uri().path(), "/v1/responses");
            assert_eq!(request.method(), http::Method::POST);
            let head = http::Response::builder()
                .header("content-type", "text/event-stream")
                .header("cache-control", cache_control)
                .header("trailer", "Content-Digest")
                .header("etag", "\"upstream\"")
                .body(())
                .unwrap();
            let mut stream = respond.send_response(head, false).unwrap();
            stream
                .send_data(bytes::Bytes::copy_from_slice(original.as_bytes()), false)
                .unwrap();
            let mut trailers = http::HeaderMap::new();
            trailers.insert("content-digest", format!("sha-256=:{digest}:").parse().unwrap());
            stream.send_trailers(trailers).unwrap();
        }
        drop(connection.accept().await);
    };
    let downstream = async {
        let (head, rewritten, trailers) = h2_responses_post(gateway.proxy.addr(), "").await;
        assert_eq!(head.status, 200);
        assert!(!head.headers.contains_key("etag"));
        assert!(trailers.is_none_or(|trailers| trailers.is_empty()));
        let events: Vec<Value> = rewritten
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|payload| serde_json::from_str(payload).unwrap())
            .collect();
        assert_eq!(events[0], created());
        assert_eq!(events[1]["type"], "response.completed");
        assert_eq!(events[1]["sequence_number"], 1);

        let (head, unchanged, trailers) = h2_responses_post(gateway.proxy.addr(), "").await;
        assert_eq!(head.status, 200);
        assert_eq!(head.headers["etag"], "\"upstream\"");
        assert_eq!(unchanged, original);
        assert_eq!(trailers.unwrap()["content-digest"], format!("sha-256=:{digest}:"));
    };
    timeout(
        WAIT,
        Box::pin(async {
            tokio::select! {
                () = downstream => {},
                () = backend => panic!("the HTTP/2 upstream closed before the client finished"),
            }
        }),
    )
    .await
    .unwrap();
}

async fn expect_backend_disconnect(socket: &mut TcpStream) {
    let read = timeout(WAIT, socket.read(&mut [0_u8]))
        .await
        .expect("active backend must be disconnected");
    assert!(
        matches!(&read, Ok(0))
            || read
                .as_ref()
                .is_err_and(|error| error.kind() == std::io::ErrorKind::ConnectionReset),
        "{read:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_websocket_cancels_backend_on_disconnect() {
    let gateway = TestGateway::start("").await;
    let mut ws = websocket(gateway.proxy.addr(), Some(ALICE), false).await.unwrap();
    create(&mut ws, "vllm", false).await;
    let (mut inference, _) = backend_request(&gateway.backend).await;
    send_created(&mut inference).await;
    assert_eq!(next_event(&mut ws).await["type"], "response.created");
    drop(ws);
    expect_backend_disconnect(&mut inference).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_websocket_reports_turn_timeout_after_cancelling_inference() {
    let gateway = TestGateway::start("        operation_timeout_secs: 2\n").await;
    let mut ws = websocket(gateway.proxy.addr(), Some(ALICE), false).await.unwrap();
    create(&mut ws, "vllm", false).await;
    let (mut inference, _) = backend_request(&gateway.backend).await;
    send_created(&mut inference).await;
    assert_eq!(next_event(&mut ws).await["type"], "response.created");
    let error = next_event(&mut ws).await;
    assert_eq!(error["status"], 504, "{error}");
    assert_eq!(error["error"]["code"], "response_timeout");
    expect_backend_disconnect(&mut inference).await;
    create(&mut ws, "vllm", false).await;
    let (mut inference, _) = backend_request(&gateway.backend).await;
    send_created(&mut inference).await;
    assert_eq!(next_event(&mut ws).await["type"], "response.created");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_websocket_cancels_backend_on_session_expiry() {
    let gateway = TestGateway::start("        session_timeout_secs: 2\n").await;
    let mut ws = websocket(gateway.proxy.addr(), Some(ALICE), false).await.unwrap();
    create(&mut ws, "vllm", false).await;
    let (mut inference, _) = backend_request(&gateway.backend).await;
    send_created(&mut inference).await;
    assert_eq!(next_event(&mut ws).await["type"], "response.created");
    let closed = timeout(WAIT, ws.next()).await.unwrap().unwrap().unwrap();
    assert!(closed.is_close(), "{closed:?}");
    expect_backend_disconnect(&mut inference).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_websocket_slow_reader_backpressures_backend() {
    let gateway = TestGateway::start("").await;
    let mut ws = websocket(gateway.proxy.addr(), Some(ALICE), true).await.unwrap();
    create(&mut ws, "vllm", false).await;
    let (mut inference, _) = backend_request(&gateway.backend).await;
    send_created(&mut inference).await;
    assert_eq!(next_event(&mut ws).await["type"], "response.created");
    let mut writer = Box::pin(async {
        let delta = "x".repeat(90 * 1024);
        for n in 1..=240 {
            let event = json!({"type":"response.output_text.delta","sequence_number":n,"output_index":0,"content_index":0,"item_id":"msg_ws","delta":delta});
            chunk(&mut inference, sse(&event).as_bytes()).await?;
        }
        Ok::<(), std::io::Error>(())
    });
    assert!(
        timeout(Duration::from_millis(500), &mut writer).await.is_err(),
        "backend drained while client was not reading"
    );
    let read = async {
        for n in 1..=240 {
            let event = next_event(&mut ws).await;
            assert_eq!(event["type"], "response.output_text.delta");
            assert_eq!(event["sequence_number"], n);
        }
    };
    let (written, ()) = timeout(Duration::from_secs(30), async { tokio::join!(&mut writer, read) })
        .await
        .unwrap();
    written.unwrap();
    drop(writer);
    drop(ws);
    expect_backend_disconnect(&mut inference).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn responses_websocket_preserves_explicit_transparent_passthrough() {
    let mut backend = start_scripted_websocket_backend(vec![WsServerAction::Text("opaque response".to_owned())]).await;
    let port = free_port();
    let config = Config::from_yaml(&format!(
        r#"
listeners:
  - name: transparent
    address: "127.0.0.1:{port}"
    upgrade_policy:
      default: deny
      protocols:
        websocket: passthrough
    filter_chains: [direct]
filter_chains:
  - name: direct
    filters:
      - filter: router
        routes: [{{path: /v1/responses, cluster: upstream}}]
      - filter: load_balancer
        clusters: [{{name: upstream, endpoints: ["127.0.0.1:{}"]}}]
insecure_options:
  allow_private_endpoints: true
"#,
        backend.port()
    ))
    .unwrap();
    let proxy = start_proxy(&config);
    let mut ws = websocket(proxy.addr(), None, false).await.unwrap();
    ws.send(Message::text("opaque request")).await.unwrap();
    let response = timeout(WAIT, ws.next()).await.unwrap().unwrap().unwrap();
    assert_eq!(response.to_text().unwrap(), "opaque response");
    assert!(
        matches!(timeout(WAIT, backend.next_event()).await.unwrap(), Some(WsBackendEvent::Handshake { path, .. }) if path == "/v1/responses")
    );
    assert_eq!(
        timeout(WAIT, backend.next_event()).await.unwrap(),
        Some(WsBackendEvent::ClientMessage(CapturedWsMessage::Text(
            "opaque request".to_owned()
        )))
    );
}
