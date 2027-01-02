// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Tests for the llm-d ext_proc routing example configuration.

use std::{
    collections::HashMap,
    error::Error,
    io::{self, Read as _, Write as _},
    net::TcpListener,
    time::{Duration, Instant},
};

use praxis_test_utils::{
    Backend, HttpReadOutcome, PraxisProcess, StatefulCapturingBackend, free_port, http_post, http_send,
    http_send_with_outcome, json_post, json_post_with_header,
    net::ext_proc_mock::{
        ExplicitOverwrite, start_mock_endpoint_picker_processor_overwriting_response_header,
        start_mock_processor_without_destination, start_mock_routing_processor_with_body_replacement,
        start_mock_routing_processor_with_reply_header, start_stalled_mock_routing_processor,
    },
    parse_body, parse_header, parse_header_all, parse_status, start_backend_with_shutdown, start_capturing_backend,
    start_header_echo_backend, start_mock_endpoint_picker_processor,
    start_mock_endpoint_picker_processor_rejecting_response_body,
    start_mock_endpoint_picker_processor_replying_after_response_eos,
    start_mock_endpoint_picker_processor_rewriting_request_destination,
    start_mock_endpoint_picker_processor_with_metadata, start_mock_routing_processor, start_proxy,
};
use tokio::io::{AsyncBufRead, AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};

/// A chat completion request that the example pipeline routes through EPP.
const CHAT_REQUEST: &str = r#"{"model":"llmd-demo","messages":[{"role":"user","content":"hello"}]}"#;
const STREAM_REQUEST: &str = r#"{"model":"llmd-demo","stream":true,"messages":[{"role":"user","content":"hello"}]}"#;
const CHAT_PATH: &str = "/v1/chat/completions";
const SSE_HEADERS: &str =
    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
const FIRST_TEXT: &str = "data: {\"id\":\"chatcmpl-472\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n";
const SSE_DONE: &str = "data: [DONE]\n\n";
const PICK_MESSAGE_TIMEOUT: Duration = Duration::from_millis(500);
const PICK_LIFECYCLE_TIMEOUT: Duration = Duration::from_secs(2);
const WORKER_READ_TIMEOUT: Duration = Duration::from_secs(4);

/// Shorten the request-phase picker deadline while giving the worker time to respond.
fn streaming_example(picker_port: u16) -> praxis_core::config::Config {
    let mut config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", picker_port)]),
    );
    for entry in &mut config.filter_chains[0].filters {
        match entry.filter_type.as_str() {
            "ext_proc" => {
                entry.config["message_timeout_ms"] = u64::try_from(PICK_MESSAGE_TIMEOUT.as_millis())
                    .expect("test timeout fits u64")
                    .into();
                entry.config["lifecycle_timeout_ms"] = u64::try_from(PICK_LIFECYCLE_TIMEOUT.as_millis())
                    .expect("test timeout fits u64")
                    .into();
            },
            "endpoint_selector" => {
                entry.config["connection"]["read_timeout_ms"] = u64::try_from(WORKER_READ_TIMEOUT.as_millis())
                    .expect("test timeout fits u64")
                    .into();
            },
            _ => {},
        }
    }
    config
}

async fn accept_streaming_request(listener: &tokio::net::TcpListener) -> Result<tokio::net::TcpStream, Box<dyn Error>> {
    let (stream, _) = listener.accept().await?;
    let mut stream = BufReader::new(stream);
    let headers = read_http_head(&mut stream).await?;
    assert!(
        headers.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"),
        "the picked worker must receive the chat request"
    );
    let length = parse_header(&headers, "content-length")
        .ok_or_else(|| io::Error::other("missing worker request Content-Length"))?
        .parse::<usize>()?;
    let mut body = vec![0; length];
    stream.read_exact(&mut body).await?;
    assert_eq!(
        body,
        STREAM_REQUEST.as_bytes(),
        "the picked worker must receive the full chat body"
    );
    Ok(stream.into_inner())
}

async fn write_sse_chunk(stream: &mut tokio::net::TcpStream, data: &str) -> io::Result<()> {
    stream
        .write_all(format!("{:x}\r\n{data}\r\n", data.len()).as_bytes())
        .await
}

async fn finish_sse(stream: &mut tokio::net::TcpStream) -> io::Result<()> {
    write_sse_chunk(stream, SSE_DONE).await?;
    stream.write_all(b"0\r\n\r\n").await?;
    stream.shutdown().await
}

async fn request_sse(proxy_addr: &str) -> io::Result<BufReader<tokio::net::TcpStream>> {
    let mut stream = tokio::net::TcpStream::connect(proxy_addr).await?;
    stream
        .write_all(json_post(CHAT_PATH, STREAM_REQUEST).as_bytes())
        .await?;
    Ok(BufReader::new(stream))
}

/// Read the request or response head, leaving the body buffered in the reader.
async fn read_http_head<R: AsyncBufRead + Unpin>(reader: &mut R) -> io::Result<String> {
    let mut head = String::new();
    loop {
        let line_start = head.len();
        if reader.read_line(&mut head).await? == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "HTTP head ended before its blank line",
            ));
        }
        if head.get(line_start..) == Some("\r\n") {
            return Ok(head);
        }
    }
}

async fn assert_sse_head<R: AsyncBufRead + Unpin>(reader: &mut R) -> io::Result<()> {
    let head = read_http_head(reader).await?;
    assert_eq!(parse_status(&head), 200, "the chat stream must succeed");
    assert_eq!(
        parse_header_all(&head, "transfer-encoding"),
        ["chunked"],
        "the fixture response must retain HTTP chunked framing"
    );
    assert!(
        parse_header(&head, "content-length").is_none(),
        "a chunked response must omit Content-Length"
    );
    assert_eq!(
        parse_header(&head, "content-type").as_deref(),
        Some("text/event-stream"),
        "the chat stream must keep its SSE content type"
    );
    Ok(())
}

/// Decode one HTTP chunk from the trailer-free SSE fixture.
/// EOF or a reset before the final chunk stays distinct from invalid framing.
async fn read_sse_chunk<R: AsyncBufRead + Unpin>(reader: &mut R) -> io::Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    let read = reader.read_until(b'\n', &mut line).await;
    if line.is_empty() {
        read?;
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "missing final HTTP chunk"));
    }
    // Validate partial input before propagating a reset or reporting EOF.
    let digits = line
        .strip_suffix(b"\r\n")
        .or_else(|| line.strip_suffix(b"\r"))
        .unwrap_or(&line);
    let size = std::str::from_utf8(digits)
        .ok()
        .filter(|size| !size.is_empty() && size.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .and_then(|size| usize::from_str_radix(size, 16).ok())
        .filter(|&size| size <= FIRST_TEXT.len() + SSE_DONE.len())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid fixture HTTP chunk size"))?;
    read?;
    if !line.ends_with(b"\r\n") {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated HTTP chunk size",
        ));
    }
    let mut body = vec![0; size];
    reader.read_exact(&mut body).await?;
    for &expected in b"\r\n" {
        if reader.read_u8().await? != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid HTTP chunk delimiter",
            ));
        }
    }
    Ok((size != 0).then_some(body))
}

async fn assert_sse_data<R: AsyncBufRead + Unpin>(reader: &mut R, mut expected: &[u8]) -> io::Result<()> {
    while !expected.is_empty() {
        let chunk = read_sse_chunk(reader)
            .await?
            .expect("HTTP ended before the expected SSE event");
        expected = expected
            .strip_prefix(chunk.as_slice())
            .expect("unexpected SSE bytes in HTTP chunk");
    }
    Ok(())
}

async fn assert_sse_end<R: AsyncBufRead + Unpin>(reader: &mut R) -> io::Result<()> {
    assert_eq!(
        read_sse_chunk(reader).await?,
        None,
        "[DONE] must be followed by the final HTTP chunk"
    );
    let mut trailing = [0; 1];
    assert_eq!(
        reader.read(&mut trailing).await?,
        0,
        "HTTP must end after the final chunk"
    );
    Ok(())
}

/// Join reported response-body events into the bytes EPP accounted for.
fn concat_bodies(messages: &[(Vec<u8>, bool)]) -> Vec<u8> {
    messages
        .iter()
        .flat_map(|(body, _end_of_stream)| body.iter().copied())
        .collect()
}

/// Serve one request with a fixed raw response, for framing the stock
/// backends do not produce. Returns the worker address and its thread.
fn start_raw_worker(response: &'static [u8]) -> io::Result<(String, std::thread::JoinHandle<io::Result<()>>)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let address = listener.local_addr()?.to_string();
    let worker = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept()?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        let mut request = Vec::new();
        let mut buffer = [0; 1024];
        while !request.ends_with(CHAT_REQUEST.as_bytes()) {
            let count = stream.read(&mut buffer)?;
            if count == 0 {
                return Err(io::Error::other("worker request ended before its body"));
            }
            request.extend_from_slice(&buffer[..count]);
        }
        stream.write_all(response)
    });
    Ok((address, worker))
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn llmd_ext_proc_requires_cluster_ca_for_a_private_picker() {
    use praxis_test_utils::net::{TestCertificates, ext_proc_mock::start_tls_endpoint_picker};
    use serde_json::json;

    let runtime_ca = TestCertificates::generate_for_san("picker.example");
    let other_ca = TestCertificates::generate_for_san("other.example");
    let worker = StatefulCapturingBackend::new(vec![(200, "picked".into())]).start_with_shutdown();
    let destination = format!("127.0.0.1:{}", worker.port());
    let picker = start_tls_endpoint_picker(&destination, &runtime_ca, false);

    for (tls, expected) in [
        (json!({"sni": "picker.example"}), 503),
        (
            json!({"sni": "picker.example", "ca": {"ca_path": runtime_ca.ca_cert_path}}),
            200,
        ),
        (
            json!({"sni": "picker.example", "ca": {"ca_path": other_ca.ca_cert_path}}),
            503,
        ),
    ] {
        let mut config = super::load_example_config(
            "llmd-ext-proc-routing.yaml",
            free_port(),
            HashMap::from([("127.0.0.1:3001", picker.port())]),
        );
        config.runtime.upstream_ca_file = Some(runtime_ca.ca_cert_path.to_str().unwrap().to_owned());
        config.clusters[0].tls = Some(serde_json::from_value(tls).unwrap());
        let proxy = start_proxy(&config);
        let before = worker.requests().len();
        let response = http_send(proxy.addr(), &json_post(CHAT_PATH, CHAT_REQUEST));
        assert_eq!(parse_status(&response), expected, "{response}");
        assert_eq!(worker.requests().len() - before, usize::from(expected == 200));
    }
}

#[test]
fn llmd_ext_proc_authenticates_the_picker_before_forwarding() {
    use praxis_test_utils::net::{TestCertificates, ext_proc_mock::start_tls_endpoint_picker};
    use serde_json::json;

    let trusted = TestCertificates::generate_for_san("picker.example");
    let other = TestCertificates::generate_for_san("other.example");
    let client = trusted.generate_client_cert();
    let wrong_client = other.generate_client_cert();
    let worker = StatefulCapturingBackend::new(vec![(200, "picked".into()); 2]).start_with_shutdown();
    let destination = format!("127.0.0.1:{}", worker.port());
    for (case, require_client, ca, sni, identity, expected) in [
        ("trusted server", false, &trusted, "picker.example", None, 200),
        ("private CA mismatch", false, &other, "picker.example", None, 503),
        ("wrong server name", false, &trusted, "wrong.example", None, 503),
        ("mutual TLS", true, &trusted, "picker.example", Some(&client), 200),
        ("client identity missing", true, &trusted, "picker.example", None, 503),
        (
            "client issuer unknown",
            true,
            &trusted,
            "picker.example",
            Some(&wrong_client),
            503,
        ),
    ] {
        let picker = start_tls_endpoint_picker(&destination, &trusted, require_client);
        let mut config = super::load_example_config(
            "llmd-ext-proc-routing.yaml",
            free_port(),
            HashMap::from([("127.0.0.1:3001", picker.port())]),
        );
        let mut tls = json!({"sni": sni, "ca": {"ca_path": ca.ca_cert_path}});
        if let Some(identity) = identity {
            tls["client_cert"] = json!({"cert_path": identity.cert_path, "key_path": identity.key_path});
        }
        config.clusters[0].tls = Some(serde_json::from_value(tls).unwrap());
        let proxy = start_proxy(&config);
        let before = worker.requests().len();
        let response = http_send(proxy.addr(), &json_post(CHAT_PATH, CHAT_REQUEST));
        assert_eq!(parse_status(&response), expected, "{case}: {response}");
        assert_eq!(worker.requests().len() - before, usize::from(expected == 200), "{case}");
        assert_eq!(picker.stream_count(), u32::from(expected == 200), "{case}");
        if expected == 200 {
            assert_eq!(
                picker.served_endpoint().as_deref(),
                Some(destination.as_str()),
                "{case}"
            );
        }
    }
}

#[test]
fn llmd_ext_proc_reloads_picker_client_certificate_from_the_same_paths() -> Result<(), Box<dyn Error>> {
    use praxis_test_utils::{
        net::{TestCertificates, ext_proc_mock::start_tls_endpoint_picker},
        start_reloadable_proxy,
    };
    use serde_json::json;

    let trusted = TestCertificates::generate_for_san("picker.example");
    let other = TestCertificates::generate_for_san("other.example");
    let current = other.generate_client_cert();
    let replacement = trusted.generate_client_cert();
    let worker = StatefulCapturingBackend::new(vec![(200, "picked".into())]).start_with_shutdown();
    let destination = format!("127.0.0.1:{}", worker.port());
    let picker = start_tls_endpoint_picker(&destination, &trusted, true);
    let mut config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", picker.port())]),
    );
    config.clusters[0].tls = Some(serde_json::from_value(json!({
        "sni": "picker.example",
        "ca": {"ca_path": trusted.ca_cert_path},
        "client_cert": {"cert_path": current.cert_path, "key_path": current.key_path},
    }))?);
    let yaml = serde_yaml::to_string(&config)?;
    let proxy = start_reloadable_proxy(&yaml);
    let request = json_post(CHAT_PATH, CHAT_REQUEST);

    let raw = http_send(proxy.addr(), &request);
    assert_eq!(
        parse_status(&raw),
        503,
        "the picker must reject the original identity: {raw}"
    );

    std::fs::copy(&replacement.cert_path, &current.cert_path)?;
    std::fs::copy(&replacement.key_path, &current.key_path)?;
    let raw = http_send(proxy.addr(), &request);
    assert_eq!(
        parse_status(&raw),
        503,
        "the active pipeline still has the original identity: {raw}"
    );
    assert!(worker.requests().is_empty());

    let mut next_reload = Instant::now();
    let deadline = next_reload + Duration::from_secs(10);
    loop {
        // HTTP readiness can precede watcher registration. Retry the write
        // at intervals longer than the watcher's debounce window.
        let now = Instant::now();
        if now >= next_reload {
            proxy.write_config(&yaml);
            next_reload = now + Duration::from_secs(1);
        }
        let raw = http_send(proxy.addr(), &request);
        let status = parse_status(&raw);
        if status == 200 {
            assert_eq!(parse_body(&raw), "picked");
            break;
        }
        assert_eq!(status, 503, "unexpected status during reload: {raw}");
        assert!(
            Instant::now() < deadline,
            "reload did not load the replacement identity: {raw}"
        );
        std::thread::sleep(Duration::from_millis(25));
    }
    assert_eq!(worker.requests().len(), 1);
    assert_eq!(picker.stream_count(), 1);
    Ok(())
}

#[test]
fn llmd_ext_proc_routing_example_runs_the_endpoint_picker_response_lifecycle() {
    let backend = start_backend_with_shutdown("llmd-selected-backend");
    let selected_endpoint = format!("127.0.0.1:{}", backend.port());
    let processor = start_mock_endpoint_picker_processor(&selected_endpoint);
    let proxy_port = free_port();

    let config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/chat/completions",
            r#"{"model":"llmd-demo","messages":[{"role":"user","content":"hello"}]}"#,
        ),
    );

    assert_eq!(parse_status(&raw), 200, "example request should return 200");
    assert_eq!(
        parse_body(&raw),
        "llmd-selected-backend",
        "EPP response reporting must preserve the upstream response"
    );
    assert_eq!(
        processor.served_endpoint(),
        Some(selected_endpoint),
        "EPP should learn which selected endpoint served the response"
    );
    let response_body_messages = processor.response_body_messages();
    assert!(
        response_body_messages
            .iter()
            .any(|(body, _end_of_stream)| body == b"llmd-selected-backend"),
        "EPP should receive the backend response body"
    );
    assert!(
        response_body_messages
            .last()
            .is_some_and(|(_body, end_of_stream)| *end_of_stream),
        "EPP should receive a terminal response-body event"
    );
    assert_eq!(
        processor.stream_count(),
        1,
        "one request should use one ext_proc stream"
    );
    assert_eq!(
        processor.protocol_error(),
        None,
        "the Endpoint Picker Protocol fixture should observe the expected lifecycle"
    );
}

#[test]
fn llmd_ext_proc_routing_example_delivers_each_worker_header_once_when_epp_echoes_them() {
    let backend = Backend::fixed("ok")
        .header("Content-Type", "application/json")
        .header("X-Worker", "one")
        .start_with_shutdown();
    let processor = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", backend.port()));
    let proxy = start_proxy(&super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    ));

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));

    assert_eq!(parse_status(&raw), 200, "the worker response should pass through");
    for name in ["content-type", "x-worker"] {
        assert_eq!(
            parse_header_all(&raw, name).len(),
            1,
            "an echoed {name} must replace the worker's value, not repeat it"
        );
    }
    assert_eq!(
        parse_header(&raw, "x-went-into-resp-headers").as_deref(),
        Some("true"),
        "a header EPP adds must still reach the client"
    );
}

#[test]
fn llmd_ext_proc_routing_example_completes_a_response_that_has_no_body() -> io::Result<()> {
    let cases: [(&str, u16, &[u8]); 3] = [
        ("a 204", 204, b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n"),
        (
            "an empty 200",
            200,
            b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        ),
        // `Content-Length` is `1*DIGIT`, so this is the same empty body.
        (
            "an empty 200 spelled 00",
            200,
            b"HTTP/1.1 200 OK\r\nContent-Length: 00\r\nConnection: close\r\n\r\n",
        ),
    ];
    for (case, status, response) in cases {
        let (address, worker) = start_raw_worker(response)?;
        let processor = start_mock_endpoint_picker_processor(&address);
        let proxy = start_proxy(&super::load_example_config(
            "llmd-ext-proc-routing.yaml",
            free_port(),
            HashMap::from([("127.0.0.1:3001", processor.port())]),
        ));

        let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));

        worker.join().expect("worker thread should not panic")?;
        assert_eq!(parse_status(&raw), status, "{case} should pass through");
        assert_eq!(parse_body(&raw), "", "{case} should stay empty");
        assert_eq!(
            processor.completions(),
            1,
            "EPP should record one normal completion for {case}"
        );
        assert_eq!(
            processor.protocol_error(),
            None,
            "EPP should see a complete lifecycle for {case}"
        );
    }
    Ok(())
}

#[test]
fn llmd_ext_proc_routing_example_reports_the_final_response_after_early_hints() -> io::Result<()> {
    let (address, worker) = start_raw_worker(
        b"HTTP/1.1 103 Early Hints\r\nLink: </style.css>; rel=preload\r\n\r\n\
          HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nfinal",
    )?;
    let processor = start_mock_endpoint_picker_processor(&address);
    let proxy = start_proxy(&super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    ));

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));

    worker.join().expect("worker thread should not panic")?;
    assert!(
        raw.contains("HTTP/1.1 200 OK") && raw.ends_with("final"),
        "the final response must follow the interim one, got: {raw}"
    );
    assert_eq!(
        concat_bodies(&processor.response_body_messages()),
        b"final",
        "EPP should account for the final response body"
    );
    assert_eq!(
        processor.protocol_error(),
        None,
        "EPP should see one ResponseHeaders message, for the final response"
    );
    Ok(())
}

#[test]
fn llmd_ext_proc_routing_example_reports_the_worker_body_when_a_translator_rewrites_it() -> Result<(), serde_yaml::Error>
{
    let worker_error = [r#"{"error":{"mess"#.to_owned(), r#"age":"oops"}}"#.to_owned()];
    let backend = Backend::chunked(worker_error.to_vec())
        .status(400)
        .header("Content-Type", "application/json")
        .chunk_delay(Duration::from_millis(20))
        .start_with_shutdown();
    let processor = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", backend.port()));
    let mut config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    // The buffered translator rewrites the worker's error after ext_proc has
    // reported it.
    insert_anthropic_translators(&mut config)?;
    let proxy = start_proxy(&config);

    let raw = http_send(
        proxy.addr(),
        &json_post(
            "/v1/messages",
            r#"{"model":"llmd-demo","max_tokens":16,"messages":[{"role":"user","content":"hello"}]}"#,
        ),
    );

    assert_eq!(parse_status(&raw), 400, "the worker status should pass through");
    assert_eq!(
        parse_body(&raw),
        r#"{"error":{"message":"oops","type":"invalid_request_error"},"request_id":null,"type":"error"}"#,
        "the client should get the translated error"
    );
    let reported = processor.response_body_messages();
    assert_eq!(
        String::from_utf8_lossy(&concat_bodies(&reported)),
        worker_error.concat(),
        "EPP must see what the worker sent, once, with nothing from the translated body"
    );
    assert_eq!(
        reported.iter().filter(|(_body, end_of_stream)| *end_of_stream).count(),
        1,
        "EPP should receive one terminal response-body event"
    );
    Ok(())
}


/// Insert the Anthropic-to-chat translators where the EPP contract requires
/// them: before `ext_proc`, so its response hook runs first and EPP sees the
/// worker's bytes.
fn insert_anthropic_translators(config: &mut praxis_core::config::Config) -> Result<(), serde_yaml::Error> {
    let ext_proc = config.filter_chains[0]
        .filters
        .iter()
        .position(|entry| entry.filter_type == "ext_proc")
        .expect("the example should contain ext_proc");
    config.filter_chains[0].filters.insert(
        ext_proc,
        serde_yaml::from_str(
            "
filter: anthropic_messages_to_chat_completions_stream
response_conditions:
  - when:
      headers:
        content-type: text/event-stream
",
        )?,
    );
    config.filter_chains[0].filters.insert(
        ext_proc,
        serde_yaml::from_str("filter: anthropic_messages_to_chat_completions\nmax_body_bytes: 1048576\n")?,
    );
    Ok(())
}

#[test]
fn llmd_ext_proc_routing_example_reports_worker_sse_while_the_client_gets_anthropic_events()
-> Result<(), Box<dyn Error>> {
    let first_event = concat!(
        r#"data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"llmd-demo","#,
        r#""choices":[{"index":0,"delta":{"role":"assistant","content":"Hel"},"finish_reason":null}]}"#,
        "\n\n"
    );
    let rest = concat!(
        r#"data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"llmd-demo","#,
        r#""choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}"#,
        "\n\n",
        "data: [DONE]\n\n"
    );
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let processor = start_mock_endpoint_picker_processor(&listener.local_addr()?.to_string());
    let mut config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    insert_anthropic_translators(&mut config)?;
    let proxy = start_proxy(&config);
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let raw = runtime.block_on(async {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let (release_worker, wait_for_client) = tokio::sync::oneshot::channel();
        let worker = async {
            let (stream, _) = listener.accept().await?;
            let mut stream = BufReader::new(stream);
            let mut head = String::new();
            loop {
                let mut line = String::new();
                if stream.read_line(&mut line).await? == 0 {
                    return Err(io::Error::other("worker request ended before its headers").into());
                }
                head.push_str(&line);
                if line == "\r\n" {
                    break;
                }
            }
            let length = parse_header(&head, "content-length")
                .ok_or_else(|| io::Error::other("worker should receive Content-Length"))?
                .parse::<usize>()?;
            let mut request_body = vec![0; length];
            stream.read_exact(&mut request_body).await?;

            let stream = stream.get_mut();
            let opening = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\
                 Connection: close\r\n\r\n{:x}\r\n{first_event}\r\n",
                first_event.len(),
            );
            stream.write_all(opening.as_bytes()).await?;
            stream.flush().await?;
            wait_for_client.await?;
            let closing = format!("{:x}\r\n{rest}\r\n0\r\n\r\n", rest.len());
            stream.write_all(closing.as_bytes()).await?;
            stream.shutdown().await?;
            Ok::<(), Box<dyn Error>>(())
        };

        let client = async {
            let request = json_post(
                "/v1/messages",
                r#"{"model":"llmd-demo","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hello"}]}"#,
            );
            let mut stream = tokio::net::TcpStream::connect(proxy.addr()).await?;
            stream.write_all(request.as_bytes()).await?;
            let mut response = Vec::new();
            let mut buffer = [0; 1024];
            while !String::from_utf8_lossy(&response).contains(r#""text":"Hel""#) {
                let count = stream.read(&mut buffer).await?;
                assert_ne!(count, 0, "the proxy closed before translating the first worker event");
                response.extend_from_slice(&buffer[..count]);
            }
            let translated_first = String::from_utf8_lossy(&response).into_owned();
            assert!(
                translated_first.contains("event: content_block_delta")
                    && !translated_first.contains("chat.completion.chunk"),
                "the client should get the first worker event as Anthropic SSE while the worker is paused"
            );
            tokio::time::timeout(Duration::from_secs(2), async {
                while concat_bodies(&processor.response_body_messages()) != first_event.as_bytes() {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .map_err(|_elapsed| {
                io::Error::other(format!(
                    "EPP must receive the first worker event while the worker is paused, got {:?}",
                    String::from_utf8_lossy(&concat_bodies(&processor.response_body_messages()))
                ))
            })?;
            release_worker
                .send(())
                .map_err(|()| io::Error::other("the worker should wait for the first observations"))?;
            stream.read_to_end(&mut response).await?;
            Ok::<String, Box<dyn Error>>(String::from_utf8(response)?)
        };

        Ok::<String, Box<dyn Error>>(
            tokio::time::timeout(Duration::from_secs(8), async { tokio::try_join!(worker, client) })
                .await
                .map_err(|_elapsed| io::Error::other("the streamed exchange did not finish"))??
                .1,
        )
    })?;

    assert_eq!(parse_status(&raw), 200, "the worker status should pass through");
    let body = parse_body(&raw);
    assert!(
        body.contains("event: message_stop") && !body.contains("[DONE]"),
        "the client should get a complete Anthropic stream, not worker events"
    );
    let reported = processor.response_body_messages();
    assert_eq!(
        String::from_utf8_lossy(&concat_bodies(&reported)),
        format!("{first_event}{rest}"),
        "EPP must see the worker's SSE byte for byte, including [DONE]"
    );
    assert_eq!(
        reported.iter().filter(|(_body, end_of_stream)| *end_of_stream).count(),
        1,
        "EPP should receive one terminal response-body event"
    );
    assert_eq!(
        processor.protocol_error(),
        None,
        "the EPP fixture should accept the lifecycle"
    );
    Ok(())
}
#[test]
fn llmd_ext_proc_routing_example_rejects_a_response_translator_listed_after_ext_proc() -> Result<(), Box<dyn Error>> {
    let mut config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", free_port())]),
    );
    let after_ext_proc = config.filter_chains[0]
        .filters
        .iter()
        .position(|entry| entry.filter_type == "ext_proc")
        .ok_or("the example should contain ext_proc")?
        + 1;
    config.filter_chains[0].filters.insert(
        after_ext_proc,
        serde_yaml::from_str("filter: anthropic_messages_to_chat_completions_stream\n")?,
    );
    let client = praxis_test_utils::test_subrequest_client();
    let error = praxis_ai::resolve_pipelines(
        &config,
        &praxis_ai::build_full_registry(&client),
        &std::sync::Arc::new(HashMap::new()),
        &praxis_core::kv::KvStoreRegistry::new(),
        &praxis_ai::InFlightRegistry::new(),
        &client,
    )
    .err()
    .ok_or("a translator that would rewrite the worker stream before EPP sees it must be rejected")?;
    assert!(
        error
            .to_string()
            .contains("must be listed before ext_proc with endpoint_picker_protocol"),
        "unexpected error: {error}"
    );
    Ok(())
}

#[test]
fn llmd_ext_proc_routing_example_keeps_repeated_worker_headers_when_epp_echoes_one() {
    let backend = Backend::fixed("ok")
        .header("Set-Cookie", "first=one; Path=/")
        .header("Set-Cookie", "second=two; Path=/")
        .start_with_shutdown();
    let processor = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", backend.port()));
    let proxy = start_proxy(&super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    ));

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));

    assert_eq!(
        parse_header_all(&raw, "set-cookie"),
        ["first=one; Path=/", "second=two; Path=/"],
        "both cookies must reach the client as separate fields, in order"
    );
    assert_eq!(
        parse_header(&raw, "x-went-into-resp-headers").as_deref(),
        Some("true"),
        "a header EPP adds must still reach the client"
    );
}

#[test]
fn llmd_ext_proc_routing_example_applies_an_explicit_epp_cookie_overwrite() {
    for action in [
        ExplicitOverwrite::AppendAction,
        ExplicitOverwrite::DeprecatedAppendFalse,
    ] {
        let backend = Backend::fixed("ok")
            .header("Set-Cookie", "first=one; Path=/")
            .header("Set-Cookie", "second=two; Path=/")
            .start_with_shutdown();
        let processor = start_mock_endpoint_picker_processor_overwriting_response_header(
            &format!("127.0.0.1:{}", backend.port()),
            "set-cookie",
            "first=one; Path=/",
            action,
        );
        let proxy = start_proxy(&super::load_example_config(
            "llmd-ext-proc-routing.yaml",
            free_port(),
            HashMap::from([("127.0.0.1:3001", processor.port())]),
        ));

        let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));

        assert_eq!(
            parse_status(&raw),
            200,
            "{action:?}: the worker status should pass through"
        );
        assert_eq!(
            parse_header_all(&raw, "set-cookie"),
            ["first=one; Path=/"],
            "{action:?}: an explicit overwrite after llm-d's echo must leave only the chosen cookie"
        );
    }
}

#[test]
fn llmd_ext_proc_routing_example_reports_a_buffered_response_body_to_epp_once() -> Result<(), serde_yaml::Error> {
    let chunks = vec![r#"{"id":"#.to_owned(), r#""chatcmpl-1"}"#.to_owned()];
    let backend = Backend::chunked(chunks.clone())
        .header("Content-Type", "application/json")
        .chunk_delay(Duration::from_millis(20))
        .start_with_shutdown();
    let processor = start_mock_endpoint_picker_processor(&format!("127.0.0.1:{}", backend.port()));
    let mut config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    // A response extraction makes the pipeline buffer the response body.
    config.filter_chains[0].filters.insert(
        2,
        serde_yaml::from_str(
            "
filter: json_body
response_extract:
  - pointer: /id
    metadata: response.id
",
        )?,
    );
    let proxy = start_proxy(&config);

    let raw = http_send(proxy.addr(), &json_post("/v1/chat/completions", CHAT_REQUEST));

    assert_eq!(parse_status(&raw), 200, "the buffered response should pass through");
    assert_eq!(
        parse_body(&raw),
        chunks.concat(),
        "the client should get the whole body"
    );
    assert_eq!(
        concat_bodies(&processor.response_body_messages()),
        chunks.concat().as_bytes(),
        "EPP must see each response byte once, not the chunks and then the buffered body"
    );
    Ok(())
}

#[test]
fn llmd_ext_proc_routing_example_rejects_mismatched_endpoint_picker_metadata() {
    let backend = StatefulCapturingBackend::new(vec![(200, "backend-must-not-run".to_owned())]).start_with_shutdown();
    let selected_endpoint = format!("127.0.0.1:{}", backend.port());
    let processor = start_mock_endpoint_picker_processor_with_metadata(&selected_endpoint, "127.0.0.1:1");
    let proxy_port = free_port();

    let config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    let proxy = start_proxy(&config);

    let (status, _body) = http_post(
        proxy.addr(),
        "/v1/chat/completions",
        r#"{"model":"llmd-demo","messages":[{"role":"user","content":"hello"}]}"#,
    );

    assert_eq!(status, 503, "mismatched EPP endpoint metadata must fail closed");
    assert!(
        backend.requests().is_empty(),
        "Praxis must reject mismatched EPP metadata before contacting the selected backend"
    );
    assert_eq!(
        processor.stream_count(),
        1,
        "the processor should receive the rejected request once"
    );
}

#[test]
fn llmd_ext_proc_routing_example_rejects_request_body_destination_rewrite() {
    let backend = StatefulCapturingBackend::new(vec![(200, "backend-must-not-run".to_owned())]).start_with_shutdown();
    let selected_endpoint = format!("127.0.0.1:{}", backend.port());
    let processor =
        start_mock_endpoint_picker_processor_rewriting_request_destination(&selected_endpoint, "127.0.0.1:1");
    let proxy = start_proxy(&super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    ));

    let (status, _body) = http_post(
        proxy.addr(),
        "/v1/chat/completions",
        r#"{"model":"llmd-demo","messages":[{"role":"user","content":"hello"}]}"#,
    );

    assert_eq!(
        status, 503,
        "a body reply must not replace the validated EPP destination"
    );
    assert!(
        backend.requests().is_empty(),
        "Praxis must reject a destination rewrite before contacting the selected backend"
    );
    assert_eq!(
        processor.stream_count(),
        1,
        "the processor should receive the rejected request once"
    );
}

#[test]
fn llmd_ext_proc_routing_example_reports_each_streamed_response_chunk_to_epp() -> Result<(), Box<dyn Error>> {
    let upstream_chunks = ["first token ".to_owned(), "second token".to_owned()];
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let processor = start_mock_endpoint_picker_processor(&listener.local_addr()?.to_string());
    let config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    let proxy = start_proxy(&config);
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let (release_worker, wait_for_client) = tokio::sync::oneshot::channel();
        let worker = async {
            let (stream, _) = listener.accept().await?;
            let mut stream = BufReader::new(stream);
            let mut head = String::new();
            loop {
                let mut line = String::new();
                if stream.read_line(&mut line).await? == 0 {
                    return Err(io::Error::other("worker request ended before its headers").into());
                }
                head.push_str(&line);
                if line == "\r\n" {
                    break;
                }
            }
            let length = parse_header(&head, "content-length")
                .ok_or_else(|| io::Error::other("worker should receive Content-Length"))?
                .parse::<usize>()?;
            let mut request_body = vec![0; length];
            stream.read_exact(&mut request_body).await?;

            let stream = stream.get_mut();
            let first = &upstream_chunks[0];
            let opening = format!(
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{first}\r\n",
                first.len(),
            );
            stream.write_all(opening.as_bytes()).await?;
            stream.flush().await?;
            wait_for_client.await?;
            let second = &upstream_chunks[1];
            let closing = format!("{:x}\r\n{second}\r\n0\r\n\r\n", second.len());
            stream.write_all(closing.as_bytes()).await?;
            stream.shutdown().await?;
            Ok::<(), Box<dyn Error>>(())
        };

        let client = async {
            let request = json_post(
                "/v1/chat/completions",
                r#"{"model":"llmd-demo","messages":[{"role":"user","content":"hello"}]}"#,
            );
            let mut stream = tokio::net::TcpStream::connect(proxy.addr()).await?;
            stream.write_all(request.as_bytes()).await?;
            let mut response = Vec::new();
            let mut buffer = [0; 1024];
            loop {
                let count = stream.read(&mut buffer).await?;
                assert_ne!(count, 0, "the proxy closed before delivering the first response chunk");
                response.extend_from_slice(&buffer[..count]);
                if parse_body(&String::from_utf8_lossy(&response)).starts_with(&upstream_chunks[0]) {
                    break;
                }
            }
            tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    if processor
                        .response_body_messages()
                        .iter()
                        .any(|(body, end_of_stream)| body == upstream_chunks[0].as_bytes() && !end_of_stream)
                    {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("EPP must receive the first chunk before the worker sends EOF");
            release_worker
                .send(())
                .map_err(|()| io::Error::other("the worker should wait for the first chunk observations"))?;
            stream.read_to_end(&mut response).await?;
            Ok::<String, Box<dyn Error>>(String::from_utf8(response)?)
        };

        let raw = tokio::time::timeout(Duration::from_secs(8), async { tokio::try_join!(worker, client) })
            .await
            .expect("the first response chunk must be delivered before the worker can finish")?
            .1;

        assert_eq!(
            parse_status(&raw),
            200,
            "streaming request should preserve the upstream status"
        );
        assert_eq!(
            parse_body(&raw),
            "first token second token",
            "response reporting must preserve each streamed upstream chunk"
        );
        Ok::<(), Box<dyn Error>>(())
    })?;
    let response_body_messages = processor.response_body_messages();
    let non_empty_messages: Vec<(Vec<u8>, bool)> = response_body_messages
        .iter()
        .filter(|(body, _end_of_stream)| !body.is_empty())
        .cloned()
        .collect();
    assert_eq!(
        non_empty_messages,
        vec![
            (upstream_chunks[0].as_bytes().to_vec(), false),
            (upstream_chunks[1].as_bytes().to_vec(), false),
        ],
        "EPP should receive every non-empty upstream chunk in order"
    );
    assert_eq!(
        response_body_messages
            .iter()
            .filter(|(_body, end_of_stream)| *end_of_stream)
            .count(),
        1,
        "EPP should receive exactly one terminal response-body event"
    );
    assert!(
        response_body_messages
            .last()
            .is_some_and(|(_body, end_of_stream)| *end_of_stream),
        "the terminal response-body event must be last"
    );
    assert_eq!(
        processor.protocol_error(),
        None,
        "the strict EPP fixture should accept the complete streamed lifecycle"
    );
    Ok(())
}

#[test]
fn llmd_ext_proc_routing_example_accepts_multi_chunk_response_when_epp_replies_after_eos() {
    let upstream_chunks = vec!["first part ".to_owned(), "second part".to_owned()];
    let backend = Backend::chunked(upstream_chunks.clone())
        .chunk_delay(Duration::from_millis(20))
        .start_with_shutdown();
    let selected_endpoint = format!("127.0.0.1:{}", backend.port());
    let processor = start_mock_endpoint_picker_processor_replying_after_response_eos(&selected_endpoint);
    let proxy_port = free_port();

    let config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = match http_send_with_outcome(
        proxy.addr(),
        &json_post(
            "/v1/chat/completions",
            r#"{"model":"llmd-demo","messages":[{"role":"user","content":"hello"}]}"#,
        ),
    ) {
        HttpReadOutcome::Eof(response) => response,
        HttpReadOutcome::TimedOut(response) => {
            panic!("the response must complete without stalling at EOS; timed out after: {response:?}");
        },
        HttpReadOutcome::ConnectionError { response, kind } => {
            panic!("the response must complete without stalling at EOS; read failed with {kind:?}: {response:?}");
        },
    };

    assert_eq!(
        parse_status(&raw),
        200,
        "the response must not stall before EPP receives EOS"
    );
    assert_eq!(
        parse_body(&raw),
        "first part second part",
        "all upstream chunks must reach the client"
    );
    assert!(
        raw.ends_with("0\r\n\r\n"),
        "a successful chunked response must include its terminating zero chunk: {raw:?}"
    );
    let response_body_messages = processor.response_body_messages();
    let non_empty_messages: Vec<(Vec<u8>, bool)> = response_body_messages
        .iter()
        .filter(|(body, _end_of_stream)| !body.is_empty())
        .cloned()
        .collect();
    assert_eq!(
        non_empty_messages,
        vec![
            (upstream_chunks[0].as_bytes().to_vec(), false),
            (upstream_chunks[1].as_bytes().to_vec(), false),
        ],
        "EPP must receive every non-empty chunk in order"
    );
    assert_eq!(
        response_body_messages
            .iter()
            .filter(|(_body, end_of_stream)| *end_of_stream)
            .count(),
        1,
        "EPP must receive exactly one EOS event"
    );
    assert!(
        response_body_messages
            .last()
            .is_some_and(|(_body, end_of_stream)| *end_of_stream),
        "the terminal EOS event must be last"
    );
    assert_eq!(
        processor.protocol_error(),
        None,
        "the EPP fixture should observe the complete response lifecycle"
    );
}

#[test]
fn llmd_ext_proc_routing_example_aborts_a_late_epp_rejection_after_committing_headers() {
    let backend = Backend::chunked(vec!["first token ".to_owned(), "second token".to_owned()])
        .chunk_delay(Duration::from_millis(20))
        .start_with_shutdown();
    let selected_endpoint = format!("127.0.0.1:{}", backend.port());
    let processor = start_mock_endpoint_picker_processor_rejecting_response_body(&selected_endpoint, 429);
    let proxy_port = free_port();

    let config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    let proxy = start_proxy(&config);

    let raw = match http_send_with_outcome(
        proxy.addr(),
        &json_post(
            "/v1/chat/completions",
            r#"{"model":"llmd-demo","messages":[{"role":"user","content":"hello"}]}"#,
        ),
    ) {
        HttpReadOutcome::Eof(response) => response,
        HttpReadOutcome::TimedOut(response) => {
            panic!("the proxy must terminate after a late EPP rejection; received: {response:?}");
        },
        HttpReadOutcome::ConnectionError { response, kind } => {
            panic!("the proxy must close cleanly after a late EPP rejection ({kind:?}); received: {response:?}");
        },
    };

    assert_eq!(
        parse_status(&raw),
        200,
        "the upstream status is committed before the EPP receives response-body events"
    );
    assert!(
        !raw.contains(" 429 "),
        "a late EPP rejection cannot fabricate a second HTTP response with status 429"
    );
    let body = parse_body(&raw);
    assert!(
        matches!(body.as_str(), "" | "first token " | "first token second token"),
        "the second chunk can race the EPP rejection, but the response must still abort: {body:?}"
    );

    let transfer_encoding = parse_header(&raw, "transfer-encoding")
        .expect("the streamed backend response must include Transfer-Encoding before its framing is asserted");
    assert!(
        transfer_encoding
            .split(',')
            .any(|coding| coding.trim().eq_ignore_ascii_case("chunked")),
        "the missing terminator proves an abort only for a chunked response, got Transfer-Encoding: {transfer_encoding:?}"
    );
    // RFC 9112 §7.1 requires the final zero-length chunk; §8 defines a
    // chunked response without it as incomplete rather than cleanly complete.
    assert!(
        !raw.ends_with("0\r\n\r\n"),
        "a late EPP rejection must abort the chunked response before its terminating zero chunk: {raw:?}"
    );
    assert_eq!(
        processor.response_body_messages(),
        vec![(b"first token ".to_vec(), false)],
        "the fixture must reject only after receiving the first response-body event"
    );
    assert_eq!(
        processor.protocol_error(),
        None,
        "the EPP fixture should observe a valid lifecycle through its late rejection"
    );
}

fn assert_chat_survives_worker_pause(send_headers_first: bool) -> Result<(), Box<dyn Error>> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let processor = start_mock_endpoint_picker_processor(&listener.local_addr()?.to_string());
    let proxy = start_proxy(&streaming_example(processor.port()));
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let (first_text_seen, wait_for_client) = tokio::sync::oneshot::channel();
        let worker = async {
            let mut stream = accept_streaming_request(&listener).await?;
            if send_headers_first {
                stream.write_all(SSE_HEADERS.as_bytes()).await?;
            }
            // Prefill may take longer than the budget for selecting a worker.
            tokio::time::sleep(PICK_LIFECYCLE_TIMEOUT + Duration::from_millis(100)).await;
            if !send_headers_first {
                stream.write_all(SSE_HEADERS.as_bytes()).await?;
            }
            write_sse_chunk(&mut stream, FIRST_TEXT).await?;
            wait_for_client.await?;
            finish_sse(&mut stream).await?;
            Ok::<(), Box<dyn Error>>(())
        };
        let client = async {
            let mut stream = request_sse(proxy.addr()).await?;
            assert_sse_head(&mut stream).await?;
            assert_sse_data(&mut stream, FIRST_TEXT.as_bytes()).await?;
            first_text_seen
                .send(())
                .expect("the worker must wait for the client to see first text");
            assert_sse_data(&mut stream, SSE_DONE.as_bytes()).await?;
            assert_sse_end(&mut stream).await?;
            Ok::<(), Box<dyn Error>>(())
        };
        tokio::time::timeout(Duration::from_secs(6), async { tokio::try_join!(worker, client) })
            .await
            .expect("the client must receive first text after the pause and before the worker finishes")?;
        Ok::<(), Box<dyn Error>>(())
    })?;
    assert_eq!(
        processor.completions(),
        1,
        "EPP must record exactly one completion after the pause"
    );
    assert_eq!(
        processor.protocol_error(),
        None,
        "the paused worker must preserve the EPP response lifecycle"
    );
    Ok(())
}

#[test]
fn llmd_ext_proc_stream_survives_slow_worker_headers() -> Result<(), Box<dyn Error>> {
    assert_chat_survives_worker_pause(false)
}

#[test]
fn llmd_ext_proc_stream_survives_slow_first_text() -> Result<(), Box<dyn Error>> {
    assert_chat_survives_worker_pause(true)
}

#[tokio::test]
async fn llmd_ext_proc_sse_reader_distinguishes_truncated_and_malformed_chunks() {
    for (wire, expected_kind) in [
        ("", io::ErrorKind::UnexpectedEof),
        ("3", io::ErrorKind::UnexpectedEof),
        ("3\r", io::ErrorKind::UnexpectedEof),
        ("3\r\nxy", io::ErrorKind::UnexpectedEof),
        ("3\r\nxyz\r", io::ErrorKind::UnexpectedEof),
        ("invalid", io::ErrorKind::InvalidData),
        ("invalid\r\n", io::ErrorKind::InvalidData),
        ("3\nxyz\r\n", io::ErrorKind::InvalidData),
        ("3\r\nxyzx", io::ErrorKind::InvalidData),
        ("3\r\nxyznn0\r\n\r\n", io::ErrorKind::InvalidData),
        ("0\r\nx", io::ErrorKind::InvalidData),
    ] {
        let mut reader = io::Cursor::new(wire.as_bytes());
        let error = read_sse_chunk(&mut reader)
            .await
            .expect_err("invalid fixture framing must fail");
        assert_eq!(error.kind(), expected_kind, "unexpected result for {wire:?}");
    }
}

#[test]
fn llmd_ext_proc_stalled_picker_returns_503_before_client_timeout() -> Result<(), serde_yaml::Error> {
    let backend = StatefulCapturingBackend::new(vec![(200, "backend-must-not-run".to_owned())]).start_with_shutdown();
    let processor = start_stalled_mock_routing_processor();
    let mut config = streaming_example(processor.port());
    let selector = config.filter_chains[0]
        .filters
        .iter_mut()
        .find(|entry| entry.filter_type == "endpoint_selector")
        .expect("the example must include an endpoint selector");
    selector.config["status_on_required_failure"] = 424.into();
    config.filter_chains[0].filters.insert(
        1,
        serde_yaml::from_str(&format!(
            "
filter: headers
request_set:
  - name: x-gateway-destination-endpoint
    value: '127.0.0.1:{}'
",
            backend.port(),
        ))?,
    );
    let proxy = start_proxy(&config);
    let start = Instant::now();
    let HttpReadOutcome::Eof(raw) = http_send_with_outcome(proxy.addr(), &json_post(CHAT_PATH, STREAM_REQUEST)) else {
        panic!("Praxis must deliver a complete error response to the HTTP client");
    };
    let elapsed = start.elapsed();
    assert_eq!(processor.stream_count(), 1, "the request must open one picker exchange");
    assert_eq!(
        processor.take_request_bodies(),
        [STREAM_REQUEST.as_bytes()],
        "the picker must stall after receiving the complete chat body"
    );
    assert!(backend.requests().is_empty(), "a stalled pick must fail closed");
    assert_eq!(
        parse_status(&raw),
        503,
        "ext_proc must reject the stalled pick before endpoint selection"
    );
    assert!(!raw.contains("data: "), "a failed pick must precede any SSE events");
    assert!(
        (PICK_LIFECYCLE_TIMEOUT..WORKER_READ_TIMEOUT).contains(&elapsed),
        "expected HTTP 503 at the {PICK_LIFECYCLE_TIMEOUT:?} lifecycle deadline, got {elapsed:?}"
    );
    Ok(())
}

#[test]
fn llmd_ext_proc_selected_worker_stall_returns_504_at_worker_read_deadline() -> Result<(), Box<dyn Error>> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let processor = start_mock_endpoint_picker_processor(&listener.local_addr()?.to_string());
    let proxy = start_proxy(&streaming_example(processor.port()));
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let (request_received, wait_for_request) = tokio::sync::oneshot::channel();
        let (error_seen, wait_for_client) = tokio::sync::oneshot::channel();
        let worker = async {
            let _stream = accept_streaming_request(&listener).await?;
            request_received
                .send(Instant::now())
                .expect("the client must wait for the worker to receive the request");
            wait_for_client.await?;
            Ok::<(), Box<dyn Error>>(())
        };
        let client = async {
            let mut stream = request_sse(proxy.addr()).await?;
            let start = wait_for_request.await?;
            let mut response = read_http_head(&mut stream).await?;
            let elapsed = start.elapsed();
            assert_eq!(
                parse_status(&response),
                504,
                "the selected worker must time out before sending headers"
            );
            let tolerance = Duration::from_millis(500);
            let expected = (WORKER_READ_TIMEOUT - tolerance)..=(WORKER_READ_TIMEOUT + tolerance);
            assert!(
                expected.contains(&elapsed),
                "expected HTTP 504 within {expected:?} of worker request receipt, got {elapsed:?}"
            );
            stream.read_to_string(&mut response).await?;
            let problem: serde_json::Value = serde_json::from_str(&parse_body(&response))?;
            assert_eq!(
                problem["detail"], "Upstream read timed out",
                "the 504 must identify a worker read timeout"
            );
            error_seen
                .send(())
                .expect("the worker must still be connected when the timeout arrives");
            Ok::<(), Box<dyn Error>>(())
        };
        tokio::time::timeout(Duration::from_secs(7), async { tokio::try_join!(worker, client) })
            .await
            .expect("Praxis must time out while the selected worker still holds the connection open")?;
        Ok::<(), Box<dyn Error>>(())
    })?;
    assert_eq!(
        processor.stream_count(),
        1,
        "timeout must follow a successful worker selection"
    );
    Ok(())
}

#[test]
fn llmd_ext_proc_worker_disconnect_leaves_incomplete_stream_and_next_chat_succeeds() -> Result<(), Box<dyn Error>> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let worker_addr = listener.local_addr()?.to_string();
    let processor = start_mock_endpoint_picker_processor(&worker_addr);
    let mut config = streaming_example(processor.port());
    config.runtime.logging.non_blocking = false;
    config.runtime.log_overrides.insert(
        "praxis_protocol::http::pingora::handler::fail_to_proxy".to_owned(),
        "error".to_owned(),
    );
    let proxy_addr = &config.listeners[0].address;
    let proxy = PraxisProcess::spawn(&serde_yaml::to_string(&config)?, proxy_addr);
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let (first_text_seen, wait_for_client) = tokio::sync::oneshot::channel();
        let worker = async {
            let mut stream = accept_streaming_request(&listener).await?;
            stream.write_all(SSE_HEADERS.as_bytes()).await?;
            write_sse_chunk(&mut stream, FIRST_TEXT).await?;
            wait_for_client.await?;
            // Reset the socket after text delivery to exercise the upstream read error.
            stream.set_zero_linger()?;
            drop(stream);

            let mut stream = accept_streaming_request(&listener).await?;
            stream.write_all(SSE_HEADERS.as_bytes()).await?;
            write_sse_chunk(&mut stream, FIRST_TEXT).await?;
            finish_sse(&mut stream).await?;
            Ok::<(), Box<dyn Error>>(())
        };
        let client = async {
            let mut stream = request_sse(proxy_addr).await?;
            assert_sse_head(&mut stream).await?;
            assert_sse_data(&mut stream, FIRST_TEXT.as_bytes()).await?;
            first_text_seen
                .send(())
                .expect("the worker should wait for the first text");
            let next_byte = stream.read_u8().await;
            assert!(
                matches!(
                    &next_byte,
                    Err(error) if matches!(error.kind(), io::ErrorKind::UnexpectedEof | io::ErrorKind::ConnectionReset)
                ),
                "the reset must close the stream after the first text with no trailing bytes, got {next_byte:?}"
            );

            let logs = proxy.logs();
            assert!(
                logs.lines().any(|line| {
                    line.contains("error_code") && line.contains("upstream_read_error") && line.contains(&worker_addr)
                }),
                "Praxis must report an upstream read error for the disconnected worker {worker_addr}:\n{logs}"
            );

            let mut stream = request_sse(proxy_addr).await?;
            assert_sse_head(&mut stream).await?;
            assert_sse_data(&mut stream, format!("{FIRST_TEXT}{SSE_DONE}").as_bytes()).await?;
            assert_sse_end(&mut stream).await?;
            Ok::<(), Box<dyn Error>>(())
        };
        tokio::time::timeout(Duration::from_secs(8), async { tokio::try_join!(worker, client) })
            .await
            .expect("both streams should end promptly")?;
        Ok::<(), Box<dyn Error>>(())
    })?;
    assert_eq!(
        processor.stream_count(),
        2,
        "each chat must use its own picker exchange"
    );
    assert_eq!(processor.completions(), 1, "only the recovery stream completes");
    Ok(())
}

#[test]
fn llmd_ext_proc_client_disconnect_releases_picker_slot() -> Result<(), Box<dyn Error>> {
    assert_epp_admission_recovers_after_client_disconnect(None, Some(1))
}

#[test]
fn llmd_ext_proc_client_disconnect_releases_shared_runtime_slot() -> Result<(), Box<dyn Error>> {
    assert_epp_admission_recovers_after_client_disconnect(Some(1), None)
}

/// Verify that the configured limit blocks a second pick until the client disconnects.
fn assert_epp_admission_recovers_after_client_disconnect(
    runtime_limit: Option<usize>,
    picker_limit: Option<u32>,
) -> Result<(), Box<dyn Error>> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let processor = start_mock_endpoint_picker_processor(&listener.local_addr()?.to_string());
    let mut config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    config.runtime.subrequest_max_connections = runtime_limit;
    config.clusters[0].max_connections = picker_limit;
    config.clusters[0].total_connection_timeout_ms = Some(1_000);
    let ext_proc = config.filter_chains[0]
        .filters
        .iter_mut()
        .find(|entry| entry.filter_type == "ext_proc")
        .expect("the routing example should configure ext_proc");
    // An EPP timeout must not free the slots before the test deadline.
    ext_proc.config["message_timeout_ms"] = 10_000.into();
    ext_proc.config["lifecycle_timeout_ms"] = 15_000.into();
    let proxy = start_proxy(&config);

    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let (client_closed, wait_for_disconnect) = tokio::sync::oneshot::channel();
        let (worker_closed, wait_for_cleanup) = tokio::sync::oneshot::channel();
        let worker = async {
            let mut stream = accept_streaming_request(&listener).await?;
            stream.write_all(SSE_HEADERS.as_bytes()).await?;
            write_sse_chunk(&mut stream, FIRST_TEXT).await?;
            wait_for_disconnect.await?;
            // Keep generating until Praxis observes the disconnect. Never send
            // EOF from this worker, which would release the slot on its own.
            loop {
                match tokio::time::timeout(Duration::from_millis(20), stream.read_u8()).await {
                    Ok(Err(error)) if is_closed_stream(&error) => break,
                    Ok(Err(error)) => return Err(error.into()),
                    Ok(Ok(byte)) => panic!("unexpected request byte after the chat body: {byte}"),
                    Err(_) => match write_sse_chunk(&mut stream, FIRST_TEXT).await {
                        Ok(()) => {},
                        Err(error) if is_closed_stream(&error) => break,
                        Err(error) => return Err(error.into()),
                    },
                }
            }
            worker_closed
                .send(())
                .expect("client should wait for upstream cancellation");

            let mut stream = accept_streaming_request(&listener).await?;
            stream.write_all(SSE_HEADERS.as_bytes()).await?;
            write_sse_chunk(&mut stream, FIRST_TEXT).await?;
            finish_sse(&mut stream).await?;
            Ok::<(), Box<dyn Error>>(())
        };
        let client = async {
            let mut first = request_sse(proxy.addr()).await?;
            assert_sse_head(&mut first).await?;
            assert_sse_data(&mut first, FIRST_TEXT.as_bytes()).await?;

            let mut blocked = request_sse(proxy.addr()).await?;
            let head = read_http_head(&mut blocked).await?;
            assert_eq!(
                parse_status(&head),
                503,
                "the live slot must block another pick: {head}"
            );
            assert_eq!(processor.stream_count(), 1, "the blocked request must never reach EPP");

            first.get_ref().set_zero_linger()?;
            drop(first);
            client_closed.send(()).expect("the worker should still be generating");
            wait_for_cleanup.await?;

            // The worker socket and EPP exchange can finish in either order.
            let mut next = loop {
                let mut next = request_sse(proxy.addr()).await?;
                let head = read_http_head(&mut next).await?;
                let status = parse_status(&head);
                if status == 200 {
                    break next;
                }
                assert_eq!(status, 503, "unexpected status during cleanup: {head}");
                tokio::time::sleep(Duration::from_millis(10)).await;
            };
            assert_sse_data(&mut next, format!("{FIRST_TEXT}{SSE_DONE}").as_bytes()).await?;
            assert_sse_end(&mut next).await?;
            Ok::<(), Box<dyn Error>>(())
        };
        tokio::time::timeout(Duration::from_secs(8), async { tokio::try_join!(worker, client) })
            .await
            .expect("client cancellation must release the slot before the picker lifecycle expires")?;
        Ok::<(), Box<dyn Error>>(())
    })?;
    assert_eq!(processor.stream_count(), 2);
    assert_eq!(processor.completions(), 1, "only the second stream completes");
    Ok(())
}

/// A read or write can be the first operation to observe the peer closing.
fn is_closed_stream(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::UnexpectedEof | io::ErrorKind::ConnectionReset | io::ErrorKind::BrokenPipe
    )
}

/// Route a normal request to the worker returned by the mock processor.
#[test]
fn llmd_ext_proc_routing_example_routes_to_processor_selected_endpoint() {
    let backend = start_backend_with_shutdown("llmd-selected-backend");
    let processor = start_mock_routing_processor(&format!("127.0.0.1:{}", backend.port()));
    let proxy_port = free_port();

    let config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    let proxy = start_proxy(&config);

    let request = json_post_with_header(
        "/v1/chat/completions",
        r#"{"model":"llmd-demo","messages":[{"role":"user","content":"hello"}]}"#,
        concat!(
            "X-Gateway-Base-Model-Name: client-base-fixture\r\n",
            "X-Gateway-Inference-Objective: client-objective-fixture\r\n",
            "X-LLM-D-Inference-Objective: alternate-objective-fixture\r\n",
            "X-LLM-D-Model-Name-Rewrite: client-rewrite-fixture\r\n",
            "X-Gateway-Model-Name-Rewrite: alternate-rewrite-fixture"
        ),
    );
    let response = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&response), 200, "example request should return 200");
    assert_eq!(
        parse_body(&response),
        "llmd-selected-backend",
        "request should route to the processor-selected backend"
    );
    let messages = processor.take_request_headers();
    let headers = messages.first().and_then(|message| message.headers.as_ref());
    assert!(
        headers.is_some_and(|map| map.headers.iter().all(|header| !matches!(
            header.key.as_str(),
            "x-gateway-base-model-name"
                | "x-gateway-inference-objective"
                | "x-llm-d-inference-objective"
                | "x-llm-d-model-name-rewrite"
                | "x-gateway-model-name-rewrite"
        ))),
        "the example should strip unapproved scheduling headers before EPP"
    );
}

#[test]
fn llmd_ext_proc_forwards_epp_replacement_and_streams_before_worker_eof() -> Result<(), Box<dyn Error>> {
    const PATH: &str = "/v1/chat/completions";
    const REQUEST: &str = r#"{"model":"llmd-demo","stream":true,"messages":[{"role":"user","content":"hello"}]}"#;
    const WORKER_REQUEST: &str =
        r#"{"model":"worker-model-name","stream":true,"messages":[{"role":"user","content":"hello"}]}"#;
    const FIRST_EVENT: &str = concat!(
        "data: {\"id\":\"chatcmpl-471\",\"object\":\"chat.completion.chunk\",",
        "\"model\":\"llmd-demo\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n",
    );
    const LAST_EVENT: &str = "data: [DONE]\n\n";

    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let picker = start_mock_routing_processor_with_body_replacement(
        &listener.local_addr()?.to_string(),
        WORKER_REQUEST.as_bytes(),
    );
    let config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", picker.port())]),
    );
    let proxy = start_proxy(&config);
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        let (release_worker, wait_for_client) = tokio::sync::oneshot::channel();
        let worker = async {
            let (stream, _) = listener.accept().await?;
            let mut stream = BufReader::new(stream);
            let mut head = String::new();
            loop {
                let mut line = String::new();
                if stream.read_line(&mut line).await? == 0 {
                    return Err(io::Error::other("worker request ended before its headers").into());
                }
                head.push_str(&line);
                if line == "\r\n" {
                    break;
                }
            }
            assert!(
                head.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"),
                "the picked worker should receive the chat request"
            );
            let length = parse_header(&head, "content-length")
                .ok_or_else(|| io::Error::other("the worker should receive Content-Length"))?
                .parse::<usize>()?;
            assert_eq!(
                length,
                WORKER_REQUEST.len(),
                "the worker's declared body length should match EPP's replacement"
            );
            let mut body = vec![0; length];
            stream.read_exact(&mut body).await?;
            assert_eq!(body, WORKER_REQUEST.as_bytes(), "the worker should receive EPP's replacement");

            let stream = stream.get_mut();
            let opening = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{FIRST_EVENT}\r\n",
                FIRST_EVENT.len(),
            );
            stream.write_all(opening.as_bytes()).await?;
            stream.flush().await?;
            wait_for_client.await?;
            let closing = format!("{:x}\r\n{LAST_EVENT}\r\n0\r\n\r\n", LAST_EVENT.len());
            stream.write_all(closing.as_bytes()).await?;
            stream.shutdown().await?;
            Ok::<(), Box<dyn Error>>(())
        };

        let client = async {
            let mut stream = tokio::net::TcpStream::connect(proxy.addr()).await?;
            stream.write_all(json_post(PATH, REQUEST).as_bytes()).await?;
            let mut response = Vec::new();
            let mut buffer = [0; 1024];
            loop {
                let count = stream.read(&mut buffer).await?;
                assert_ne!(count, 0, "the proxy closed before delivering the first SSE event");
                response.extend_from_slice(&buffer[..count]);
                if parse_body(&String::from_utf8_lossy(&response)).starts_with(FIRST_EVENT) {
                    break;
                }
            }
            release_worker
                .send(())
                .map_err(|()| io::Error::other("the worker should wait for the first client event"))?;
            stream.read_to_end(&mut response).await?;
            let response = String::from_utf8(response)?;
            assert_eq!(parse_status(&response), 200, "the chat stream should succeed");
            assert_eq!(
                parse_body(&response),
                format!("{FIRST_EVENT}{LAST_EVENT}"),
                "both SSE events should reach the client in order"
            );
            Ok::<(), Box<dyn Error>>(())
        };

        tokio::time::timeout(Duration::from_secs(8), async { tokio::try_join!(worker, client) })
            .await
            .expect("the client must see the first SSE event before the worker can finish")?;
        Ok::<(), Box<dyn Error>>(())
    })?;
    assert_eq!(picker.stream_count(), 1, "the request should use one picker exchange");
    assert_eq!(picker.take_request_bodies(), [REQUEST.as_bytes()]);
    Ok(())
}

/// Verify that the first EPP message reflects BBR and request header policy.
#[test]
fn llmd_ext_proc_first_message_contains_gateway_model_and_objective() {
    let backend = start_capturing_backend("llmd-selected-backend");
    let processor = start_mock_routing_processor(&format!("127.0.0.1:{}", backend.port()));
    let proxy_port = free_port();
    let mut config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    let header_policy = serde_yaml::from_str(
        "
filter: headers
request_remove:
  - x-gateway-destination-endpoint
request_set:
  - name: x-gateway-inference-objective
    value: legacy-batch-471
  - name: x-llm-d-inference-objective
    value: batch-471
  - name: x-gateway-base-model-name
    value: llmd-demo-base
  - name: x-llm-d-model-name-rewrite
    value: worker-model-name
  - name: x-gateway-model-name-rewrite
    value: legacy-worker-model-name
",
    )
    .expect("header policy should parse");
    config.filter_chains[0].filters.insert(2, header_policy);
    let rewrite = serde_yaml::from_str(
        "
filter: json_body
request_add:
  - pointer: /user
    value: trusted-tenant
",
    )
    .expect("body rewrite should parse");
    config.filter_chains[0].filters.insert(3, rewrite);
    let proxy = start_proxy(&config);

    let body = r#"{"model":"llmd-demo","messages":[{"role":"user","content":"hello"}]}"#;
    let request = json_post_with_header(
        "/v1/chat/completions",
        body,
        concat!(
            "X-Gateway-Model-Name: client-model\r\n",
            "X-Gateway-Base-Model-Name: client-base\r\n",
            "X-Gateway-Inference-Objective: client-objective\r\n",
            "X-LLM-D-Inference-Objective: alternate-name-fixture\r\n",
            "X-LLM-D-Model-Name-Rewrite: client-rewrite\r\n",
            "X-Gateway-Model-Name-Rewrite: alternate-rewrite-fixture\r\n",
            "X-Gateway-Destination-Endpoint: reserved-header-fixture"
        ),
    );
    let response = http_send(proxy.addr(), &request);
    assert_eq!(
        parse_status(&response),
        200,
        "the earlier removal must preserve EPP's later pick"
    );
    assert_eq!(
        parse_body(&response),
        "llmd-selected-backend",
        "the response must come from EPP's pick"
    );

    let bodies = processor.take_request_bodies();
    let [rewritten] = bodies.as_slice() else {
        panic!("the picker should receive one complete request body");
    };
    assert_ne!(
        rewritten.len(),
        body.len(),
        "the rewrite should change the length advertised by the original client"
    );
    let json: serde_json::Value = serde_json::from_slice(rewritten).expect("rewritten request should be JSON");
    assert_eq!(
        json["user"], "trusted-tenant",
        "EPP should receive the body after the rewrite"
    );
    assert_eq!(
        backend.body().as_bytes(),
        rewritten.as_slice(),
        "the selected worker should receive the same rewritten bytes"
    );
    let messages = processor.take_request_headers();
    assert_eq!(messages.len(), 1);
    let headers = &messages
        .first()
        .expect("EPP should receive request headers")
        .headers
        .as_ref()
        .expect("RequestHeaders should contain a header map")
        .headers;
    let value = |key: &str| {
        headers
            .iter()
            .filter(|header| header.key.eq_ignore_ascii_case(key))
            .map(|header| {
                if header.raw_value.is_empty() {
                    header.value.as_str()
                } else {
                    std::str::from_utf8(&header.raw_value).expect("test header should be UTF-8")
                }
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        (value("x-gateway-model-name"), value("x-gateway-inference-objective")),
        (vec!["llmd-demo"], vec!["legacy-batch-471"]),
        "the first RequestHeaders message must contain the body-derived model and configured objective"
    );
    assert_eq!(value("x-gateway-base-model-name"), vec!["llmd-demo-base"]);
    assert_eq!(value("x-llm-d-inference-objective"), vec!["batch-471"]);
    assert_eq!(value("x-llm-d-model-name-rewrite"), vec!["worker-model-name"]);
    assert_eq!(value("x-gateway-model-name-rewrite"), vec!["legacy-worker-model-name"]);
    assert_eq!(
        value("content-length"),
        [rewritten.len().to_string().as_str()],
        "the first EPP message should advertise the exact rewritten body length once"
    );
    assert!(
        value("x-gateway-destination-endpoint").is_empty(),
        "the picker should supply the destination"
    );
}

#[test]
fn llmd_ext_proc_requires_a_pick_even_if_a_preceding_policy_sets_a_destination() -> Result<(), serde_yaml::Error> {
    let worker = start_backend_with_shutdown("reserved-destination-fixture");
    let processor = start_mock_processor_without_destination();
    let mut config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    config.filter_chains[0].filters.insert(
        1,
        serde_yaml::from_str(&format!(
            "
filter: headers
request_set:
  - name: x-gateway-destination-endpoint
    value: '127.0.0.1:{}'
",
            worker.port(),
        ))?,
    );
    let filters = &mut config.filter_chains[0].filters;
    filters.pop();
    filters.push(serde_yaml::from_str(
        "
filter: endpoint_selector
source_header: x-gateway-destination-endpoint
required: true
status_on_required_failure: 424
strip_header: true
",
    )?);
    let proxy = start_proxy(&config);
    let (status, _) = http_post(proxy.addr(), "/v1/chat/completions", r#"{"model":"llmd-demo"}"#);
    assert_eq!(
        status, 503,
        "the EPP profile must reject a completed response with no pick before endpoint selection"
    );
    assert_eq!(
        processor.take_request_bodies().len(),
        1,
        "the exchange should reach body EOS"
    );
    let messages = processor.take_request_headers();
    let headers = messages.first().and_then(|message| message.headers.as_ref());
    assert!(
        headers.is_some_and(|map| map
            .headers
            .iter()
            .all(|header| header.key != "x-gateway-destination-endpoint")),
        "a preexisting route value must not be sent to EPP"
    );
    Ok(())
}

#[test]
fn llmd_ext_proc_correlates_picker_and_worker_without_forwarding_worker_credentials() -> Result<(), serde_yaml::Error> {
    let worker = start_header_echo_backend();
    let processor = start_mock_routing_processor_with_reply_header(
        &format!("127.0.0.1:{}", worker.port()),
        ("X-Test-Worker-Key", "picker-fixture"),
    );
    let mut config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    let filters = &mut config.filter_chains[0].filters;
    filters.insert(
        1,
        serde_yaml::from_str(
            "
filter: router
routes:
  - path_prefix: /v1/
    cluster: model-worker
",
        )?,
    );
    filters.insert(
        2,
        serde_yaml::from_str(
            "
filter: credential_injection
clusters:
  - name: model-worker
    header: x-test-worker-key
    value: worker-fixture
",
        )?,
    );
    filters.insert(
        3,
        serde_yaml::from_str(
            "
filter: headers
request_set:
  - name: x-test-policy-worker-key
    value: policy-worker-fixture
",
        )?,
    );
    filters.insert(4, serde_yaml::from_str("filter: trace_context")?);
    let proxy = start_proxy(&config);
    let request = json_post_with_header(CHAT_PATH, CHAT_REQUEST, "X-Request-ID: correlation-fixture");
    let response = http_send(proxy.addr(), &request);
    assert_eq!(
        parse_status(&response),
        200,
        "EPP should route the request to the worker echo server"
    );
    let worker_headers = parse_body(&response);
    let worker_ids: Vec<_> = worker_headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .filter(|(name, _)| name.eq_ignore_ascii_case("x-request-id"))
        .map(|(_, value)| value.trim())
        .collect();
    assert_eq!(worker_ids, ["correlation-fixture"]);
    let credential_headers: Vec<_> = worker_headers
        .lines()
        .filter(|line| {
            line.split_once(':')
                .is_some_and(|(name, _)| name.eq_ignore_ascii_case("x-test-worker-key"))
        })
        .collect();
    assert!(
        matches!(credential_headers.as_slice(), [line] if line.eq_ignore_ascii_case("x-test-worker-key: worker-fixture")),
        "the selected worker should receive exactly the gateway's credential when EPP appends to the same header"
    );
    assert!(
        worker_headers
            .lines()
            .any(|line| line.eq_ignore_ascii_case("x-test-policy-worker-key: policy-worker-fixture")),
        "the worker should receive the credential queued through header policy"
    );
    assert!(
        !worker_headers
            .to_ascii_lowercase()
            .contains("x-gateway-destination-endpoint:"),
        "the destination header should be consumed before forwarding to the worker"
    );
    let messages = processor.take_request_headers();
    assert_eq!(messages.len(), 1, "the picker should receive one opening message");
    let picker_headers = &messages[0].headers.as_ref().expect("picker request headers").headers;
    let picker_ids: Vec<_> = picker_headers
        .iter()
        .filter(|header| header.key == "x-request-id")
        .map(|header| header.value.as_str())
        .collect();
    assert_eq!(
        picker_ids, worker_ids,
        "EPP and the worker must see the same request ID"
    );
    assert!(
        picker_headers
            .iter()
            .all(|header| !matches!(header.key.as_str(), "x-test-worker-key" | "x-test-policy-worker-key")),
        "the picker must not receive the worker's credential header"
    );
    Ok(())
}

/// A policy sees the BBR header and can reject before EPP sees the request.
#[test]
fn llmd_ext_proc_deferred_request_respects_prior_policy_rejection() {
    let processor = start_mock_routing_processor("127.0.0.1:1");
    let mut config = super::load_example_config(
        "llmd-ext-proc-routing.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3001", processor.port())]),
    );
    let rejection = serde_yaml::from_str(
        "
filter: static_response
status: 403
conditions:
  - when:
      headers_present: [X-Gateway-Model-Name]
",
    )
    .expect("static response should parse");
    config.filter_chains[0].filters.insert(1, rejection);
    let proxy = start_proxy(&config);

    let (status, _) = http_post(proxy.addr(), "/v1/chat/completions", r#"{"model":"llmd-demo"}"#);
    assert_eq!(status, 403);
    assert_eq!(processor.stream_count(), 0, "the rejected request must never reach EPP");
}
