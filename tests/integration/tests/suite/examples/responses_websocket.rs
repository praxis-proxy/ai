// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Test the shipped filter chain through the AI server and a real WebSocket upgrade.

use std::{collections::HashMap, time::Duration};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures::{SinkExt as _, StreamExt as _};
use praxis_test_utils::{StatefulCapturingBackend, free_port, load_example_config, start_proxy};
use serde_json::{Value, json};
use tokio::{net::TcpListener, time::timeout};
use tokio_tungstenite::{
    accept_async, connect_async,
    tungstenite::{Message, client::IntoClientRequest as _},
};

/// Supply the test-only credential through the normal upgrade path.
fn authorized_request(address: &str) -> http::Request<()> {
    let url = format!("ws://{address}/v1/responses");
    let mut request = url.into_client_request().unwrap();
    let key = STANDARD.encode("alice:fixture-key");
    request
        .headers_mut()
        .insert("authorization", format!("Basic {key}").parse().unwrap());
    request
}

/// One socket carries a completed turn and a local denial. The quota backend
/// sees the subject and charge, never a client credential or inference input.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn example_config_charges_each_turn_before_returning_completion() {
    let backend = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let limitador = StatefulCapturingBackend::new(vec![
        (200, "null".to_owned()),
        (200, "null".to_owned()),
        (429, "null".to_owned()),
    ])
    .start_with_shutdown();
    let mut config = load_example_config(
        "responses-websocket.yaml",
        free_port(),
        HashMap::from([
            ("127.0.0.1:9000", backend.local_addr().unwrap().port()),
            ("127.0.0.1:9090", limitador.port()),
        ]),
    );
    // Use a test-only credential without mutating the process environment.
    let auth = &mut config.filter_chains[0].filters[0].config;
    auth["credentials"][0] = serde_yaml::from_str("username: alice\npassword: fixture-key").unwrap();
    let proxy = start_proxy(&config);
    let exercise = async {
        let url = format!("ws://{}/v1/responses", proxy.addr());
        let unauthorized = Box::pin(connect_async(&url)).await.unwrap_err();
        assert!(
            matches!(unauthorized, tokio_tungstenite::tungstenite::Error::Http(response) if response.status()==401)
        );
        let (mut client, _) = Box::pin(connect_async(authorized_request(proxy.addr()))).await.unwrap();
        let turn = json!({"type":"response.create","model":"example-model","input":"private input"});
        client.send(Message::text(turn.to_string())).await.unwrap();
        let (stream, _) = backend.accept().await.unwrap();
        let mut provider = Box::pin(accept_async(stream)).await.unwrap();
        let forwarded = provider.next().await.unwrap().unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(forwarded.to_text().unwrap()).unwrap(),
            turn
        );
        for event in [
            json!({"type":"response.created","response":{"id":"turn-1","model":"example-model"}}),
            json!({"type":"response.output_text.delta","response_id":"turn-1","delta":"text"}),
            json!({"type":"response.completed","response":{"id":"turn-1","usage":{"total_tokens":17}}}),
        ] {
            provider.send(Message::text(event.to_string())).await.unwrap();
            let reply = client.next().await.unwrap().unwrap();
            assert_eq!(serde_json::from_str::<Value>(reply.to_text().unwrap()).unwrap(), event);
        }
        assert_eq!(limitador.requests().len(), 2, "completion must follow the debit");
        client.send(Message::text(turn.to_string())).await.unwrap();
        let denial = client.next().await.unwrap().unwrap();
        let denial: Value = serde_json::from_str(denial.to_text().unwrap()).unwrap();
        assert_eq!(denial["error"]["code"], "token_quota_exhausted");
        let requests = limitador.requests();
        assert_eq!(requests.len(), 3);
        for (request, (path, delta)) in requests.iter().zip([("/check", 1), ("/report", 17), ("/check", 1)]) {
            assert_eq!(request.uri, path);
            assert!(!request.headers.to_ascii_lowercase().contains("authorization"));
            let body: Value = serde_json::from_str(&request.body).unwrap();
            assert_eq!(
                body,
                json!({"namespace":"responses-websocket","values":{"sub":"alice"},"delta":delta})
            );
        }
        assert!(
            timeout(Duration::from_millis(100), provider.next()).await.is_err(),
            "denied turn reached the provider"
        );
    };
    timeout(Duration::from_secs(10), Box::pin(exercise))
        .await
        .expect("WebSocket example timed out");
}

/// Covers the Praxis adapter for future Kuadrant MCP Gateway integration.
/// Both examples run against the same database. A valid certificate from
/// the same CA with a different fingerprint must still be denied.
#[cfg(feature = "usage-accounting-postgres")]
#[test]
#[ignore = "requires PRAXIS_USAGE_DATABASE_URL and the PostgreSQL accounting schema"]
fn mutual_tls_isolates_workloads_and_shares_a_budget_across_protocols() {
    use praxis_test_utils::{TestCertificates, https_send, parse_status, start_tls_proxy};
    let certificates = TestCertificates::generate();
    let agent = certificates.generate_client_cert();
    let other = certificates.generate_client_cert();
    let pem = std::fs::read(&agent.cert_path).unwrap();
    let cert = rustls_pemfile::certs(&mut pem.as_slice()).next().unwrap().unwrap();
    let fingerprint = praxis_tls::TlsPeerIdentity::from_verified_der(cert.as_ref())
        .unwrap()
        .hex_digest();
    let project = format!(
        "test-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let config = |filename: &str, port: u16| {
        let yaml = std::fs::read_to_string(praxis_test_utils::example_config_path(filename))
            .unwrap()
            .replace("/etc/praxis/tls/tls.crt", certificates.cert_path.to_str().unwrap())
            .replace("/etc/praxis/tls/tls.key", certificates.key_path.to_str().unwrap())
            .replace(
                "/etc/praxis/tls/client-ca.crt",
                certificates.ca_cert_path.to_str().unwrap(),
            )
            .replace(&"0".repeat(64), &fingerprint)
            .replace("project: support", &format!("project: {project}"))
            .replace("reserve_tokens: 1000", "reserve_tokens: 30")
            .replace("subject: 10000", "subject: 42")
            .replace("127.0.0.1:8443", &format!("127.0.0.1:{}", free_port()))
            .replace("127.0.0.1:8444", &format!("127.0.0.1:{}", free_port()))
            .replace("127.0.0.1:9000", &format!("127.0.0.1:{port}"))
            .replace("127.0.0.1:9001", &format!("127.0.0.1:{port}"));
        praxis_core::config::Config::from_yaml(&yaml).unwrap()
    };
    let ready = certificates.client_config_with_cert(&agent);
    let client = certificates.raw_tls_client_config_with_cert(&agent);
    let unauthorized = certificates.raw_tls_client_config_with_cert(&other);
    let rt = tokio::runtime::Runtime::new().unwrap();
    let backend = rt.block_on(TcpListener::bind("127.0.0.1:0")).unwrap();
    let ws_config = config("responses-websocket-mtls.yaml", backend.local_addr().unwrap().port());
    let ws = start_tls_proxy(&ws_config, &ready);
    rt.block_on(async {
        timeout(
            Duration::from_secs(12),
            Box::pin(exercise_secure_turn(ws.addr(), backend, &client, &unauthorized)),
        )
        .await
        .unwrap();
    });
    drop(ws);
    let tool = StatefulCapturingBackend::new(vec![(200, "{}".to_owned())]).start_with_shutdown();
    let mcp = start_tls_proxy(&config("mcp-tool-budgets.yaml", tool.port()), &ready);
    let invoke = |name: &str, key: &str, tls: &std::sync::Arc<rustls::ClientConfig>| {
        let body =
            json!({"jsonrpc":"2.0","method":"tools/call","params":{"name":name,"arguments":{}},"id":1}).to_string();
        let request = format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Tenant-Organization-Id: north\r\nIdempotency-Key: {key}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        parse_status(&https_send(mcp.addr(), &request, tls))
    };
    let key = "f197a973-bf95-4583-aa9b-05ed47650546";
    assert_eq!(invoke("lookup", key, &unauthorized), 403);
    assert_eq!(invoke("other", key, &client), 403);
    assert_eq!(invoke("lookup", "bad-key", &client), 400);
    assert_eq!(invoke("lookup", key, &client), 200);
    assert_eq!(invoke("lookup", key, &client), 409);
    assert_eq!(invoke("lookup", "7a7f62a9-ba19-4423-b017-07454121a601", &client), 429);
    assert_eq!(tool.requests().len(), 1);
}

/// A single accepted turn frees the difference between reservation and
/// final usage. Retrying it must neither dispatch nor charge a second time.
#[cfg(feature = "usage-accounting-postgres")]
async fn exercise_secure_turn(
    addr: &str,
    backend: TcpListener,
    client: &std::sync::Arc<rustls::ClientConfig>,
    unauthorized: &std::sync::Arc<rustls::ClientConfig>,
) {
    use super::responses_websocket_oidc::dial;
    let rejected = Box::pin(dial(addr, unauthorized.clone(), None)).await.unwrap_err();
    assert_eq!(rejected, 403, "reject the unapproved client certificate");
    let mut socket = Box::pin(dial(addr, client.clone(), None)).await.unwrap();
    let turn = json!({"type":"response.create","model":"example-model","input":"hello",
        "event_id":"e861fda6-e48d-4034-ac21-3f94560dd8ab"})
    .to_string();
    socket.send(Message::text(turn.clone())).await.unwrap();
    let (stream, _) = backend.accept().await.unwrap();
    let mut provider = Box::pin(accept_async(stream)).await.unwrap();
    let data = provider.next().await.unwrap().unwrap();
    assert!(
        !data.to_text().unwrap().contains("event_id"),
        "the budget key is private to Praxis"
    );
    assert_eq!(
        serde_json::from_str::<Value>(data.to_text().unwrap()).unwrap()["max_output_tokens"],
        17,
        "send only the remaining output allowance"
    );
    for event in [
        json!({"type":"response.created","response":{"id":"first"}}),
        json!({"type":"response.completed","response":{"id":"first","usage":{"total_tokens":17}}}),
    ] {
        provider.send(Message::text(event.to_string())).await.unwrap();
        let data = socket.next().await.unwrap().unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(data.to_text().unwrap()).unwrap(),
            event,
            "relay the provider event unchanged"
        );
    }
    socket.send(Message::text(turn)).await.unwrap();
    assert!(
        socket
            .next()
            .await
            .unwrap()
            .unwrap()
            .to_text()
            .unwrap()
            .contains("duplicate_operation"),
        "reject reuse of the operation key"
    );
    assert!(
        timeout(Duration::from_millis(100), provider.next()).await.is_err(),
        "a retry must not reach the provider"
    );
}

/// Configure the production filter without any external quota authority.
fn metered_config(port: u16, rate: u32) -> praxis_core::config::Config {
    let mut config = load_example_config(
        "responses-websocket.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:9000", port), ("127.0.0.1:9090", free_port())]),
    );
    let filters = &mut config.filter_chains[0].filters;
    filters[0].config["credentials"][0] = serde_yaml::from_str("username: alice\npassword: fixture-key").unwrap();
    let ws = &mut filters[2].config;
    ws["quota"] = serde_yaml::from_str("enabled: false").unwrap();
    ws["ingress"] = serde_yaml::from_str(&format!("messages_per_second: {rate}")).unwrap();
    config
}

/// A malformed message consumes the same rate budget as a valid one.
/// Neither should open the provider in this test.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn denied_frames_count_towards_the_in_session_rate_limit() {
    let backend = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy = start_proxy(&metered_config(backend.local_addr().unwrap().port(), 1));
    let (mut client, _) = Box::pin(connect_async(authorized_request(proxy.addr()))).await.unwrap();
    let exercise = async {
        for (input, code) in [
            ("not-json", "invalid_inference_request"),
            (
                r#"{"type":"response.create","model":"example-model","input":"hello"}"#,
                "message_rate_exceeded",
            ),
        ] {
            client.send(Message::text(input)).await.unwrap();
            let msg = client.next().await.unwrap().unwrap();
            assert_eq!(
                serde_json::from_str::<Value>(msg.to_text().unwrap()).unwrap()["error"]["code"],
                code
            );
        }
    };
    timeout(Duration::from_secs(5), exercise).await.unwrap();
    assert!(timeout(Duration::from_millis(100), backend.accept()).await.is_err());
}

/// Reproducible end-to-end timing probe over one persistent client and
/// provider pair. Includes metering, protocol validation and both network hops.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "manual timing probe, run with --ignored --nocapture"]
async fn persistent_turn_latency() {
    let backend = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy = start_proxy(&metered_config(backend.local_addr().unwrap().port(), 10000));
    let (mut client, _) = Box::pin(connect_async(authorized_request(proxy.addr()))).await.unwrap();
    let provider = tokio::spawn(async move {
        let (stream, _) = backend.accept().await.unwrap();
        stream.set_nodelay(true).unwrap();
        let mut provider = Box::pin(accept_async(stream)).await.unwrap();
        for n in 0..501 {
            let _request = provider.next().await.unwrap().unwrap();
            let id = format!("response-{n}");
            for event in [
                json!({"type":"response.created","response":{"id":id}}),
                json!({"type":"response.completed","response":{"id":id,"usage":{"total_tokens":7}}}),
            ] {
                provider.send(Message::text(event.to_string())).await.unwrap();
            }
        }
    });
    let exercise = async {
        let mut samples = Vec::with_capacity(500);
        for n in 0..501 {
            let start = std::time::Instant::now();
            client
                .send(Message::text(
                    r#"{"type":"response.create","model":"example-model","input":"hello"}"#,
                ))
                .await
                .unwrap();
            for kind in ["response.created", "response.completed"] {
                let reply = client.next().await.unwrap().unwrap();
                let value: Value = serde_json::from_str(reply.to_text().unwrap()).unwrap();
                assert_eq!(value["type"], kind);
                assert_eq!(value["response"]["id"], format!("response-{n}"));
            }
            if n > 0 {
                samples.push(start.elapsed().as_micros());
            }
        }
        provider.await.unwrap();
        samples.sort_unstable();
        eprintln!(
            "500 metered turns in microseconds, p50 {} p95 {} p99 {}",
            samples[249], samples[474], samples[494]
        );
    };
    timeout(Duration::from_secs(60), Box::pin(exercise)).await.unwrap();
}
