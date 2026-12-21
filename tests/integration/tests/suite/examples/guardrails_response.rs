// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Integration tests for response-phase guardrails using the
//! `nemo-guardrails-response.yaml` example config.

use std::collections::HashMap;

use praxis_test_utils::{
    Backend, BackendGuard, StatefulCapturingBackend, free_port, http_get, http_post, http_send, parse_header,
    parse_status, start_backend_with_shutdown, start_body_aware_backend, start_capturing_backend, start_proxy,
};

use super::load_example_config;

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Build a Chat Completion JSON response body with the given assistant content.
fn chat_completion_body(content: &str) -> String {
    serde_json::json!({
        "id": "chatcmpl-test-0000000000000000000000000000000000000000",
        "object": "chat.completion",
        "created": 1_700_000_000_i64,
        "model": "test-model",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30
        }
    })
    .to_string()
}

/// Start a mock NeMo server returning the given JSON body.
fn nemo_mock(body: &'static str) -> BackendGuard {
    Backend::status(200, body)
        .header("Content-Type", "application/json")
        .start_with_shutdown()
}

/// Start a mock upstream that returns a Chat Completion response.
fn chat_backend(content: &str) -> BackendGuard {
    let body = chat_completion_body(content);
    Backend::status(200, &body)
        .header("Content-Type", "application/json")
        .start_with_shutdown()
}

/// Start a mock upstream that returns a protocol-native JSON response.
fn json_backend(body: &str) -> BackendGuard {
    Backend::status(200, body)
        .header("Content-Type", "application/json")
        .start_with_shutdown()
}

/// Load `nemo-guardrails-response.yaml` with its listener and NeMo ports patched.
fn load_response_config(proxy_port: u16, backend_port: u16, nemo_port: u16) -> praxis_core::config::Config {
    load_example_config(
        "nemo-guardrails-response.yaml",
        proxy_port,
        HashMap::from([("127.0.0.1:3000", backend_port), ("127.0.0.1:3001", nemo_port)]),
    )
}

/// Bound the gzip fixture's accept wait when the proxy never forwards a request.
#[expect(
    clippy::disallowed_methods,
    reason = "polls a nonblocking listener on a synchronous test thread"
)]
fn accept_gzip_upstream(
    listener: &std::net::TcpListener,
    timeout: std::time::Duration,
) -> std::io::Result<std::net::TcpStream> {
    listener.set_nonblocking(true)?;
    let started = std::time::Instant::now();
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                return Ok(stream);
            },
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                if started.elapsed() >= timeout {
                    return Err(std::io::ErrorKind::TimedOut.into());
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            },
            Err(error) => return Err(error),
        }
    }
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn response_guardrails_config_parses_correctly() {
    let config = load_response_config(free_port(), 29990, 29991);
    assert_eq!(config.listeners.len(), 1, "should have 1 listener");
}

#[test]
fn response_guardrails_gzip_upstream_times_out_without_a_connection() {
    let (listener, _port) = praxis_test_utils::bind_unique_port();
    let error = accept_gzip_upstream(&listener, std::time::Duration::from_millis(20))
        .expect_err("a missing upstream request must time out instead of hanging the test");
    assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
}

/// A gzip-capable upstream honors identity, or deliberately ignores it to test rejection.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks native formats with cooperative and noncompliant upstreams"
)]
fn response_guardrails_handles_gzip_capable_upstreams() {
    use std::{
        io::{Read as _, Write as _},
        time::Duration,
    };

    // gzip-compressed {"secret":"original"}; unexpected encoded bodies must never reach the client.
    const GZIP_BODY: &[u8] = &[
        31, 139, 8, 0, 0, 0, 0, 0, 2, 255, 171, 86, 42, 78, 77, 46, 74, 45, 81, 178, 82, 202, 47, 202, 76, 207, 204,
        75, 204, 81, 170, 5, 0, 23, 212, 21, 11, 21, 0, 0, 0,
    ];
    for (path, request, upstream) in [
        (
            "/v1/responses",
            r#"{"model":"test","input":"Hello"}"#,
            r#"{"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"safe"}]}]}"#,
        ),
        (
            "/v1/messages",
            r#"{"model":"test","max_tokens":10,"messages":[{"role":"user","content":"Hello"}]}"#,
            r#"{"role":"assistant","content":[{"type":"text","text":"safe"}]}"#,
        ),
    ] {
        for force_gzip in [false, true] {
            let (listener, port) = praxis_test_utils::bind_unique_port();
            let nemo = start_capturing_backend(r#"{"status":"passed","content":"safe"}"#);
            let proxy_port = free_port();
            let config = load_response_config(proxy_port, port, nemo.port());
            let proxy = start_proxy(&config);
            // Start the upstream accept deadline after proxy readiness.
            let upstream = upstream.to_owned();
            let backend = std::thread::spawn(move || {
                let mut stream = accept_gzip_upstream(&listener, Duration::from_secs(5))
                    .expect("proxy must connect to the gzip test upstream within five seconds");
                stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                stream.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
                let mut request = Vec::new();
                let mut chunk = [0_u8; 1024];
                while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                    let read = stream.read(&mut chunk).unwrap();
                    assert!(read > 0, "upstream request headers must be complete");
                    request.extend_from_slice(&chunk[..read]);
                }
                let headers = String::from_utf8(request).unwrap().to_ascii_lowercase();
                let identity = headers.lines().any(|line| line.trim() == "accept-encoding: identity");
                let compressed = force_gzip || !identity;
                let body = if compressed { GZIP_BODY } else { upstream.as_bytes() };
                let encoding = if compressed { "Content-Encoding: gzip\r\n" } else { "" };
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{encoding}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
                let _sent = stream.write_all(body);
                identity
            });
            let raw = http_send(
                proxy.addr(),
                &format!(
                    "POST {path} HTTP/1.1\r\nHost: localhost\r\nAccept-Encoding: gzip\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{request}",
                    request.len()
                ),
            );
            assert!(
                backend.join().unwrap(),
                "{path}: upstream must receive identity encoding"
            );
            assert_eq!(parse_status(&raw), if force_gzip { 502 } else { 200 }, "{path}: {raw}");
            assert!(
                parse_header(&raw, "content-encoding").is_none(),
                "{path}: response must not be mislabeled: {raw}"
            );
            if force_gzip {
                assert!(raw.contains("encoded responses cannot be screened"), "{path}: {raw}");
            } else {
                assert!(
                    nemo.body().contains("safe"),
                    "{path}: NeMo must screen the upstream output"
                );
                assert!(raw.contains("safe"), "{path}: original response must pass");
            }
        }
    }
}

/// NeMo returns `"passed"` for the upstream response - the original Chat
/// Completion body is forwarded to the client unchanged.
#[test]
fn response_guardrails_pass_forwards_upstream_body() {
    let backend = chat_backend("Hello! I'm doing well.");
    let nemo = start_capturing_backend(r#"{"status":"passed","content":"Hello! I'm doing well."}"#);
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), nemo.port());
    let proxy = start_proxy(&config);

    let (status, body) = http_post(
        proxy.addr(),
        "/v1/chat/completions",
        r#"{"model":"test","messages":[{"role":"user","content":"Hello"}]}"#,
    );

    assert_eq!(status, 200, "NeMo 'passed' should forward upstream response");
    let payload: serde_json::Value = serde_json::from_str(&nemo.body()).unwrap();
    assert_eq!(
        payload,
        serde_json::json!({
            "model": "",
            "messages": [{"role": "assistant", "content": "Hello! I'm doing well."}],
            "guardrails": {"rail_types": ["output"], "config_ids": ["your-config"]}
        }),
        "response example must select guardrails without overriding the configured NeMo model"
    );
    let json: serde_json::Value = serde_json::from_str(&body).expect("response should be JSON");
    assert_eq!(
        json.get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str()),
        Some("Hello! I'm doing well."),
        "upstream Chat Completion body should reach the client unchanged"
    );
}

/// A native Responses request preserves its operation identity through the
/// example pipeline, so the output body is extracted and checked by NeMo.
#[test]
fn response_guardrails_extracts_openai_responses_output() {
    let upstream = r#"{"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Hello from Responses"}]}]}"#;
    let backend = json_backend(upstream);
    let nemo = start_capturing_backend(r#"{"status":"passed","content":"Hello from Responses"}"#);
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), nemo.port());
    let proxy = start_proxy(&config);

    let (status, body) = http_post(proxy.addr(), "/v1/responses", r#"{"model":"test","input":"Hello"}"#);

    assert_eq!(status, 200, "Responses output should pass when NeMo passes it");
    assert_eq!(
        body, upstream,
        "the native upstream response should reach the client unchanged"
    );
    let payload: serde_json::Value = serde_json::from_str(&nemo.body()).unwrap();
    assert_eq!(
        payload["messages"],
        serde_json::json!([{"role":"assistant","content":"Hello from Responses"}]),
        "the Responses output extractor must send assistant text to NeMo"
    );
}

/// Build two independent response outputs in the selected native format.
fn multiple_output_body(path: &str, second: &str) -> String {
    if path == "/v1/chat/completions" {
        serde_json::json!({"choices":[
            {"index":0,"message":{"role":"assistant","content":"safe"},"finish_reason":"stop"},
            {"index":1,"message":{"role":"assistant","content":second},"finish_reason":"stop"}
        ]})
        .to_string()
    } else {
        serde_json::json!({"output":[
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"safe"}]},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":second}]}
        ]})
        .to_string()
    }
}

/// Match output verdicts by payload, independently of concurrent arrival order.
fn isolated_output_nemo() -> praxis_test_utils::StatefulCapturingGuard {
    start_body_aware_backend(|body| {
        let payload: serde_json::Value = serde_json::from_str(body).unwrap();
        let messages = payload
            .get("messages")
            .and_then(|messages| messages.as_array())
            .unwrap();
        assert_eq!(messages.len(), 1, "each response output must be screened in isolation");
        let content = messages.first().and_then(|message| message.get("content")).unwrap();
        let status = if content.as_str() == Some("harmful") {
            "blocked"
        } else {
            "passed"
        };
        (
            200,
            serde_json::json!({"status":status,"content":content,"rail":"toxicity"}).to_string(),
        )
    })
}

/// Match per-output modified/passed verdicts in a deterministic NeMo test double.
fn redacting_output_nemo() -> praxis_test_utils::StatefulCapturingGuard {
    start_body_aware_backend(|body| {
        let payload: serde_json::Value = serde_json::from_str(body).unwrap();
        let messages = payload.get("messages").and_then(serde_json::Value::as_array).unwrap();
        assert_eq!(messages.len(), 1, "response outputs must be screened independently");
        let text = messages
            .first()
            .and_then(|message| message.get("content"))
            .and_then(serde_json::Value::as_str)
            .unwrap();
        let status = if text.contains("secret") { "modified" } else { "passed" };
        (
            200,
            serde_json::json!({"status":status,"content":text.replace("secret", "masked")}).to_string(),
        )
    })
}

/// Unscreened sibling metadata rejects the whole rewrite, even with fail-open configured.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks passed and empty siblings through the HTTP pipeline"
)]
fn response_guardrails_redaction_rejects_unscreened_sibling_metadata() {
    for text in ["safe", ""] {
        for (field, metadata) in [
            (
                "annotations",
                serde_json::json!([{"type":"url_citation","title":"secret","url":"https://example.test","start_index":0,"end_index":0}]),
            ),
            (
                "logprobs",
                serde_json::json!([{"token":"secret","bytes":[115,101,99,114,101,116],"logprob":-0.1,"top_logprobs":[]}]),
            ),
        ] {
            let mut sibling = serde_json::json!({"type":"output_text","text":text});
            sibling[field] = metadata;
            let upstream = serde_json::json!({"output":[
                {"type":"message","role":"assistant","content":[sibling]},
                {"type":"message","role":"assistant","content":[{"type":"output_text","text":"secret"}]}
            ]})
            .to_string();
            let backend = json_backend(&upstream);
            let nemo = redacting_output_nemo();
            let mut config = load_response_config(free_port(), backend.port(), nemo.port());
            for entry in config.filter_chains.iter_mut().flat_map(|chain| &mut chain.filters) {
                if entry.filter_type == "ai_guardrails" {
                    entry.failure_mode = praxis_core::config::FailureMode::Open;
                }
            }
            let proxy = start_proxy(&config);
            let (status, body) = http_post(proxy.addr(), "/v1/responses", r#"{"model":"test","input":"hello"}"#);
            assert_eq!(status, 200, "response headers are already committed");
            let error: serde_json::Value = serde_json::from_str(&body).unwrap();
            assert_eq!(
                error.pointer("/error/code").and_then(serde_json::Value::as_str),
                Some("evaluation_failed"),
                "unscreened sibling metadata must reject the complete rewrite"
            );
            assert!(
                !body.contains("secret") && !body.contains("masked"),
                "no original or partial rewrite may escape"
            );
            assert_eq!(
                nemo.requests().len(),
                if text.is_empty() { 1 } else { 2 },
                "only nonempty output text is checked"
            );
        }
    }
}

/// Metadata is preserved if no actual text change occurs, including unchanged modified verdicts.
#[test]
fn response_guardrails_noop_preserves_unscreened_sibling_metadata() {
    let upstream = serde_json::json!({"output":[
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"safe"}]},
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"","annotations":[{"title":"secret"}],"logprobs":[{"token":"secret"}]}]}
    ]}).to_string();
    for verdict in [
        r#"{"status":"passed","content":"safe"}"#,
        r#"{"status":"modified","content":"safe"}"#,
    ] {
        let backend = json_backend(&upstream);
        let nemo = nemo_mock(verdict);
        let config = load_response_config(free_port(), backend.port(), nemo.port());
        let proxy = start_proxy(&config);
        let (status, body) = http_post(proxy.addr(), "/v1/responses", r#"{"model":"test","input":"hello"}"#);
        assert_eq!(status, 200, "unchanged output must retain its status");
        assert_eq!(
            body, upstream,
            "no rewrite means no sibling metadata rejection or removal"
        );
    }
}

/// Rewritten metadata is cleared while safe siblings with empty metadata survive.
#[test]
fn response_guardrails_redaction_allows_empty_or_rewritten_sibling_metadata() {
    for all_modified in [false, true] {
        let second = if all_modified { "second secret" } else { "safe" };
        let metadata = if all_modified {
            serde_json::json!([{"token":"secret"}])
        } else {
            serde_json::json!([])
        };
        let upstream = serde_json::json!({"id":"preserved", "output":[
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"secret","annotations":[{"title":"secret"}]}]},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":second,"logprobs":metadata}]}
        ]});
        let backend = json_backend(&upstream.to_string());
        let nemo = redacting_output_nemo();
        let config = load_response_config(free_port(), backend.port(), nemo.port());
        let proxy = start_proxy(&config);
        let (status, body) = http_post(proxy.addr(), "/v1/responses", r#"{"model":"test","input":"hello"}"#);
        assert_eq!(status, 200, "safe native redaction must succeed");
        let mut expected = upstream;
        *expected.pointer_mut("/output/0/content/0/text").unwrap() = serde_json::json!("masked");
        *expected.pointer_mut("/output/0/content/0/annotations").unwrap() = serde_json::json!([]);
        if all_modified {
            *expected.pointer_mut("/output/1/content/0/text").unwrap() = serde_json::json!("second masked");
            *expected.pointer_mut("/output/1/content/0/logprobs").unwrap() = serde_json::json!([]);
        }
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&body).unwrap(),
            expected,
            "rewritten blocks must lose text metadata while safe siblings retain their metadata"
        );
        assert_eq!(nemo.requests().len(), 2, "both assistant outputs must be evaluated");
    }
}

/// Both safe and harmful later outputs must receive their own NeMo check.
#[test]
fn response_guardrails_isolates_each_output_and_honors_later_blocks() {
    for (path, input) in [
        (
            "/v1/chat/completions",
            r#"{"model":"test","messages":[{"role":"user","content":"Hello"}]}"#,
        ),
        ("/v1/responses", r#"{"model":"test","input":"Hello"}"#),
    ] {
        for second in ["second safe", "harmful"] {
            let upstream = multiple_output_body(path, second);
            let backend = json_backend(&upstream);
            let nemo = isolated_output_nemo();
            let config = load_response_config(free_port(), backend.port(), nemo.port());
            let proxy = start_proxy(&config);
            let (status, body) = http_post(proxy.addr(), path, input);
            assert_eq!(status, 200, "response headers are already committed: {body}");
            if second == "harmful" {
                let error: serde_json::Value = serde_json::from_str(&body).unwrap();
                assert_eq!(
                    error.pointer("/error/code").and_then(|value| value.as_str()),
                    Some("content_blocked"),
                    "a harmful later output must block the response"
                );
                assert!(!body.contains("harmful"), "blocked output must not reach the client");
            } else {
                assert_eq!(body, upstream, "every safe output must be forwarded unchanged");
            }
            assert_eq!(nemo.requests().len(), 2, "both assistant outputs must be evaluated");
        }
    }
}

/// A native Anthropic request preserves its operation identity through the
/// example pipeline, so the output body is extracted and checked by NeMo.
#[test]
fn response_guardrails_extracts_anthropic_messages_output() {
    let upstream = r#"{"role":"assistant","content":[{"type":"text","text":"Hello from Anthropic"}]}"#;
    let backend = json_backend(upstream);
    let nemo = start_capturing_backend(r#"{"status":"passed","content":"Hello from Anthropic"}"#);
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), nemo.port());
    let proxy = start_proxy(&config);

    let (status, body) = http_post(
        proxy.addr(),
        "/v1/messages",
        r#"{"model":"test","max_tokens":16,"messages":[{"role":"user","content":"Hello"}]}"#,
    );

    assert_eq!(status, 200, "Anthropic output should pass when NeMo passes it");
    assert_eq!(
        body, upstream,
        "the native upstream response should reach the client unchanged"
    );
    let payload: serde_json::Value = serde_json::from_str(&nemo.body()).unwrap();
    assert_eq!(
        payload["messages"],
        serde_json::json!([{"role":"assistant","content":"Hello from Anthropic"}]),
        "the Anthropic output extractor must send assistant text to NeMo"
    );
}

/// Multi-block response rewrites replace the body, even with Chat-shaped data.
#[test]
fn response_guardrails_rejects_multiblock_redaction() {
    for (path, input, upstream) in [
        (
            "/v1/responses",
            r#"{"model":"test","input":"Hello"}"#,
            r#"{"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"secret "},{"type":"output_text","text":"output"}]}],"choices":[{"index":0,"message":{"role":"assistant","content":"decoy"}}]}"#,
        ),
        (
            "/v1/messages",
            r#"{"model":"test","max_tokens":16,"messages":[{"role":"user","content":"Hello"}]}"#,
            r#"{"id":"msg_test","type":"message","role":"assistant","model":"test","content":[{"type":"text","text":"secret ","citations":null},{"type":"text","text":"output","citations":null}],"stop_reason":"end_turn","stop_sequence":null,"stop_details":null,"container":null,"usage":{"input_tokens":5,"output_tokens":5,"cache_creation":null,"cache_creation_input_tokens":null,"cache_read_input_tokens":null,"inference_geo":null,"output_tokens_details":null,"server_tool_use":null,"service_tier":null}}"#,
        ),
        (
            "/v1/messages",
            r#"{"model":"test","max_tokens":16,"messages":[{"role":"user","content":"Hello"}]}"#,
            r#"{"role":"assistant","content":[{"type":"text","text":"secret "},{"type":"text","text":"output"}],"choices":[{"index":0,"message":{"role":"assistant","content":"decoy"}}]}"#,
        ),
    ] {
        let backend = json_backend(upstream);
        let nemo = start_body_aware_backend(|_| {
            (
                200,
                r#"{"status":"modified","content":"masked","rail":"pii"}"#.to_owned(),
            )
        });
        let config = load_response_config(free_port(), backend.port(), nemo.port());
        let proxy = start_proxy(&config);
        let (status, body) = http_post(proxy.addr(), path, input);
        assert_eq!(status, 200, "response headers are already committed: {body}");
        let error: serde_json::Value = serde_json::from_str(&body).expect("replacement should be JSON");
        assert_eq!(
            error.pointer("/error/code").and_then(|code| code.as_str()),
            Some("evaluation_failed")
        );
        assert!(
            !body.contains("secret"),
            "original {path} output must not reach the client"
        );
        let requests = nemo.requests();
        assert_eq!(
            requests.len(),
            1,
            "the native response must reach NeMo before rejecting its rewrite"
        );
        let request: serde_json::Value =
            serde_json::from_str(&requests.first().expect("one NeMo request").body).expect("NeMo request is JSON");
        assert_eq!(
            request.get("messages"),
            Some(&serde_json::json!([{"role":"assistant","content":"secret output"}])),
            "NeMo must evaluate the combined text from both response blocks"
        );
    }
}

/// Fixture with distinct reasoning and answer text so the policy can vary independently.
fn reasoning_response(path: &str, thought: &str, answer: &str) -> serde_json::Value {
    if path == "/v1/responses" {
        serde_json::json!({"output":[
            {"type":"reasoning","summary":[{"type":"summary_text","text":thought}],
             "content":[{"type":"reasoning_text","text":"additional reasoning"}],"encrypted_content":"opaque"},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":answer}]}
        ]})
    } else {
        serde_json::json!({"role":"assistant","content":[
            {"type":"thinking","thinking":thought,"signature":"signature"},
            {"type":"redacted_thinking","data":"opaque"},{"type":"text","text":answer}
        ]})
    }
}

/// Return verdicts keyed by the exact checked text. The rail name models an untrusted echo.
fn reasoning_nemo(body: &str) -> (u16, String) {
    let check: serde_json::Value = serde_json::from_str(body).unwrap();
    let text = check["messages"].as_array().unwrap().last().unwrap()["content"]
        .as_str()
        .unwrap();
    let (status, replacement) = match text {
        "block" => ("blocked", "refused"),
        "mask" => ("modified", "masked"),
        "empty-mask" => ("modified", ""),
        "noop" => ("modified", text),
        "error" => return (500, String::new()),
        _ => ("passed", text),
    };
    (
        200,
        serde_json::json!({"status":status,"content":replacement,"rail":"PRIVATE_RAIL_ECHO"}).to_string(),
    )
}

/// Check every call payload, including the original plain answer and separately tagged reasoning.
fn assert_reasoning_calls(nemo: &praxis_test_utils::StatefulCapturingGuard, path: &str, thought: &str, answer: &str) {
    let (protocol, kinds) = if path == "/v1/responses" {
        (
            "openai_responses",
            vec![
                ("reasoning_summary", thought),
                ("reasoning_text", "additional reasoning"),
            ],
        )
    } else {
        ("anthropic_messages", vec![("anthropic_thinking", thought)])
    };
    let opts = serde_json::json!({"config_ids":["your-config"],"rail_types":["output"]});
    let mut expected =
        vec![serde_json::json!({"model":"","messages":[{"role":"assistant","content":answer}],"guardrails":opts})];
    for (kind, text) in kinds {
        let mut marked = opts.clone();
        marked["context"] = serde_json::json!({"praxis_guardrails":{"protocol":protocol,"content_kind":kind}});
        expected.push(serde_json::json!({"model":"","messages":[{"role":"user","content":""},{"role":"assistant","content":text}],"guardrails":marked}));
    }
    let calls: Vec<serde_json::Value> = nemo
        .requests()
        .iter()
        .map(|r| serde_json::from_str(&r.body).unwrap())
        .collect();
    assert_eq!(
        calls.len(),
        expected.len(),
        "each target requires exactly one output check"
    );
    for check in expected {
        assert!(calls.contains(&check), "missing check: {check}");
    }
}

/// Exercise explicit fail-closed response handling even with a fail-open filter configuration.
fn reasoning_config(model_port: u16, nemo_port: u16, fail_open: bool) -> praxis_core::config::Config {
    let mut config = load_response_config(free_port(), model_port, nemo_port);
    if fail_open {
        config.insecure_options.allow_open_security_filters = true;
        for entry in config.filter_chains.iter_mut().flat_map(|chain| &mut chain.filters) {
            if entry.filter_type == "ai_guardrails" {
                entry.failure_mode = praxis_core::config::FailureMode::Open;
            }
        }
    }
    config
}

/// Assert the wire result and the full set of checks for one native response.
fn check_reasoning_verdict(path: &str, request: &str, thought: &str, answer: &str, expected: &str) {
    let mut doc = reasoning_response(path, thought, answer);
    let original = serde_json::to_string_pretty(&doc).unwrap();
    let backend = json_backend(&original);
    let nemo = start_body_aware_backend(reasoning_nemo);
    let config = reasoning_config(backend.port(), nemo.port(), thought == "error" || answer == "error");
    let proxy = start_proxy(&config);
    let (status, body) = http_post(proxy.addr(), path, request);
    assert_eq!(status, 200, "the response body hook retains the upstream status");
    assert_reasoning_calls(&nemo, path, thought, answer);
    let result: serde_json::Value = serde_json::from_str(&body).unwrap();
    match expected {
        "passed" => assert_eq!(body, original, "passed output must preserve the upstream bytes"),
        "modified" => {
            if path == "/v1/responses" {
                doc["output"][1]["content"][0]["text"] = "masked".into();
            } else {
                doc["content"][2]["text"] = "masked".into();
                doc["content"][2]["citations"] = serde_json::Value::Null;
            }
            assert_eq!(result, doc, "answer masking must preserve all reasoning state");
        },
        code => {
            assert_eq!(result["error"]["code"], code, "wrong aggregate verdict for {path}");
            assert_eq!(
                result.as_object().unwrap().len(),
                1,
                "rejection must replace the entire native response"
            );
            assert!(
                !body.contains("PRIVATE_RAIL_ECHO"),
                "error bodies must omit provider-supplied rail names"
            );
        },
    }
}

/// Both native endpoints use the same whole-response policy with independent NeMo checks.
#[test]
fn response_guardrails_screen_reasoning_and_answer() {
    for (path, request) in [
        ("/v1/responses", r#"{"model":"test","input":"Hello"}"#),
        (
            "/v1/messages",
            r#"{"model":"test","max_tokens":16,"messages":[{"role":"user","content":"Hello"}]}"#,
        ),
    ] {
        for (thought, answer, outcome) in [
            ("safe", "safe", "passed"),
            ("noop", "noop", "passed"),
            ("safe", "block", "content_blocked"),
            ("block", "safe", "content_blocked"),
            ("mask", "safe", "evaluation_failed"),
            ("safe", "mask", "modified"),
            ("noop", "mask", "modified"),
            ("mask", "mask", "evaluation_failed"),
            ("mask", "block", "content_blocked"),
            ("block", "mask", "content_blocked"),
            ("empty-mask", "safe", "evaluation_failed"),
            ("error", "mask", "evaluation_failed"),
            ("error", "safe", "evaluation_failed"),
            ("safe", "error", "evaluation_failed"),
            ("error", "block", "content_blocked"),
            ("block", "error", "content_blocked"),
            ("block", "block", "content_blocked"),
        ] {
            check_reasoning_verdict(path, request, thought, answer, outcome);
        }
    }
}

/// NeMo returns `"blocked"` for the upstream response - the body is replaced
/// with a JSON error payload (status remains 200 because headers are
/// already committed).
#[test]
fn response_guardrails_block_replaces_body() {
    let backend = chat_backend("toxic content that should be blocked");
    let nemo = nemo_mock(r#"{"status":"blocked","content":"blocked","rail":"toxicity"}"#);
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), nemo.port());
    let proxy = start_proxy(&config);

    let (status, body) = http_post(
        proxy.addr(),
        "/v1/chat/completions",
        r#"{"model":"test","messages":[{"role":"user","content":"Hello"}]}"#,
    );

    assert_eq!(
        status, 200,
        "response-phase block keeps 200 (headers already committed)"
    );
    let trimmed = body.trim();
    let json: serde_json::Value = serde_json::from_str(trimmed).expect("replaced body should be valid JSON");
    let error = json.get("error").expect("body should have 'error' key");
    assert_eq!(error.get("code").and_then(|v| v.as_str()), Some("content_blocked"),);
    assert!(
        error
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .contains("toxicity"),
        "error message should include the triggered rail name"
    );
}

/// NeMo returns `"modified"` for the upstream response - the last assistant
/// message is replaced with the masked text (status remains 200).
#[test]
fn response_guardrails_modified_rewrites_assistant_content() {
    let backend = chat_backend("My SSN is 123-45-6789");
    let nemo = nemo_mock(r#"{"status":"modified","content":"My SSN is [REDACTED]","rail":"pii"}"#);
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), nemo.port());
    let proxy = start_proxy(&config);

    let (status, body) = http_post(
        proxy.addr(),
        "/v1/chat/completions",
        r#"{"model":"test","messages":[{"role":"user","content":"Hello"}]}"#,
    );

    assert_eq!(
        status, 200,
        "NeMo 'modified' should keep 200 and forward a rewritten body"
    );
    assert!(
        !body.contains("123-45-6789"),
        "original PII must not reach the client; got: {body}"
    );
    let json: serde_json::Value = serde_json::from_str(body.trim()).expect("redacted body should be valid JSON");
    assert_eq!(
        json.get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str()),
        Some("My SSN is [REDACTED]"),
        "assistant content should be replaced with NeMo content"
    );
}

/// NeMo returns HTTP 500 for the upstream response - the body is replaced
/// with an error JSON payload (not a 500).
#[test]
fn response_guardrails_provider_http_error_replaces_body() {
    let backend = chat_backend("hello");
    let nemo = Backend::status(500, "Internal Server Error")
        .header("Content-Type", "application/json")
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), nemo.port());
    let proxy = start_proxy(&config);

    let (status, body) = http_post(
        proxy.addr(),
        "/v1/chat/completions",
        r#"{"model":"test","messages":[{"role":"user","content":"hello"}]}"#,
    );

    assert_eq!(
        status, 200,
        "response-phase error keeps 200 (headers already committed)"
    );
    let trimmed = body.trim();
    let json: serde_json::Value = serde_json::from_str(trimmed).expect("error body should be valid JSON");
    assert!(json.get("error").is_some(), "body should contain error payload");
}

/// NeMo is unreachable - the response body is replaced with an error payload.
#[test]
fn response_guardrails_provider_down_replaces_body() {
    let backend = chat_backend("hello world, this is a safe response from the upstream");
    let dead_port = free_port();
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), dead_port);
    let proxy = start_proxy(&config);

    let (status, body) = http_post(
        proxy.addr(),
        "/v1/chat/completions",
        r#"{"model":"test","messages":[{"role":"user","content":"hello"}]}"#,
    );

    assert_eq!(
        status, 200,
        "response-phase provider failure keeps 200 (headers already committed)"
    );
    assert!(
        body.contains(r#""error""#),
        "body should be replaced with an error payload; got: {body}"
    );
}

/// Upstream returns a non-Chat-Completion body (e.g. plain text) - guardrails
/// cannot parse it, body is replaced with an error payload.
#[test]
fn response_guardrails_non_chat_body_replaces_body() {
    let long_text = "x".repeat(512);
    let backend = start_backend_with_shutdown(&long_text);
    let nemo = nemo_mock(r#"{"status":"passed","content":"ok"}"#);
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), nemo.port());
    let proxy = start_proxy(&config);

    let (status, body) = http_post(
        proxy.addr(),
        "/v1/chat/completions",
        r#"{"model":"test","messages":[{"role":"user","content":"hello"}]}"#,
    );

    assert_eq!(
        status, 200,
        "response-phase parse failure keeps 200 (headers already committed)"
    );
    assert!(
        body.contains(r#""error""#),
        "body should be replaced with an error payload; got: {body}"
    );
}

/// A bodyless request cannot carry a prompt, so its response is not model
/// output: a model list on the same listener reaches the client unchanged and
/// `NeMo` is never called.
#[test]
fn response_guardrails_bodyless_request_forwards_upstream_body() {
    let models = r#"{"object":"list","data":[{"id":"test-model","object":"model"}]}"#;
    let backend = Backend::status(200, models)
        .header("Content-Type", "application/json")
        .start_with_shutdown();
    let nemo = StatefulCapturingBackend::new(vec![(200, r#"{"status":"blocked","content":"x"}"#.to_owned())])
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), nemo.port());
    let proxy = start_proxy(&config);

    let (status, body) = http_get(proxy.addr(), "/v1/models", None);

    assert_eq!(status, 200);
    assert_eq!(body, models, "a model list must reach the client unchanged");
    assert!(
        nemo.requests().iter().all(|r| r.method != "POST"),
        "NeMo must not be called for a bodyless request"
    );
}

/// An upstream error is a diagnostic, not a completion: its status and body
/// reach the client unchanged and `NeMo` is never called.
#[test]
fn response_guardrails_upstream_error_is_forwarded() {
    let backend = Backend::status(401, "Unauthorized")
        .header("Content-Type", "text/plain")
        .start_with_shutdown();
    let nemo = StatefulCapturingBackend::new(vec![(200, r#"{"status":"blocked","content":"x"}"#.to_owned())])
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), nemo.port());
    let proxy = start_proxy(&config);

    let (status, body) = http_post(
        proxy.addr(),
        "/v1/chat/completions",
        r#"{"model":"test","messages":[{"role":"user","content":"Hello"}]}"#,
    );

    assert_eq!(status, 401, "the upstream status must reach the client");
    assert_eq!(body, "Unauthorized", "the upstream error body must reach the client");
    assert!(
        nemo.requests().iter().all(|r| r.method != "POST"),
        "NeMo must not be called for an upstream error"
    );
}

/// A streaming request (`stream: true`) cannot be guarded on the response side:
/// an SSE response never arrives as one buffered body, so the output rail would
/// be silently skipped. With a response guardrail active, the request must be
/// rejected before the model is invoked instead of streaming through unevaluated.
#[test]
fn response_guardrails_reject_streaming_before_model() {
    let backend = StatefulCapturingBackend::new(vec![(200, chat_completion_body("unused"))]).start_with_shutdown();
    let nemo = StatefulCapturingBackend::new(vec![(200, r#"{"status":"passed","content":"ok"}"#.to_owned())])
        .start_with_shutdown();
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), nemo.port());
    let proxy = start_proxy(&config);

    let (status, _body) = http_post(
        proxy.addr(),
        "/v1/chat/completions",
        r#"{"model":"test","messages":[{"role":"user","content":"Hello"}],"stream":true}"#,
    );

    assert_eq!(
        status, 422,
        "streaming must be rejected when a response guardrail is active"
    );
    // The upstream model is contacted only by a forwarded POST; a GET "/" is the
    // load-balancer health probe, not a model invocation.
    let forwarded_posts = backend.requests().into_iter().filter(|r| r.method == "POST").count();
    assert_eq!(
        forwarded_posts, 0,
        "the upstream model must not be invoked for a rejected streaming request"
    );
    assert!(
        nemo.requests().iter().all(|r| r.method != "POST"),
        "NeMo must not be called; the request is rejected before any callout"
    );
}

/// Control for the streaming reject: the same response-phase config forwards a
/// non-streaming request to the model as usual.
#[test]
fn response_guardrails_non_streaming_reaches_model() {
    let backend = StatefulCapturingBackend::new(vec![(200, chat_completion_body("Hi"))]).start_with_shutdown();
    let nemo = start_capturing_backend(r#"{"status":"passed","content":"Hi"}"#);
    let proxy_port = free_port();
    let config = load_response_config(proxy_port, backend.port(), nemo.port());
    let proxy = start_proxy(&config);

    let (status, _body) = http_post(
        proxy.addr(),
        "/v1/chat/completions",
        r#"{"model":"test","messages":[{"role":"user","content":"Hello"}],"stream":false}"#,
    );

    assert_eq!(status, 200, "a non-streaming request should reach the model");
    assert!(
        backend.requests().iter().any(|r| r.method == "POST"),
        "the upstream model should be invoked (POST forwarded) for a non-streaming request"
    );
}

/// A native response reaches the client with NeMo's replacement applied.
#[test]
fn response_guardrails_redacts_native_outputs() {
    for (path, request, upstream, target) in [
        (
            "/v1/responses",
            r#"{"model":"test","input":"hello"}"#,
            r#"{"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"secret","annotations":[]}]}]}"#,
            "/output/0/content/0/text",
        ),
        (
            "/v1/messages",
            r#"{"model":"test","max_tokens":16,"messages":[{"role":"user","content":"hello"}]}"#,
            r#"{"role":"assistant","content":[{"type":"text","text":"secret"}]}"#,
            "/content/0/text",
        ),
    ] {
        let backend = json_backend(upstream);
        let nemo = nemo_mock(r#"{"status":"modified","content":"masked"}"#);
        let config = load_response_config(free_port(), backend.port(), nemo.port());
        let proxy = start_proxy(&config);
        let (status, body) = http_post(proxy.addr(), path, request);
        assert_eq!(status, 200, "{body}");
        let response: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            response.pointer(target).and_then(serde_json::Value::as_str),
            Some("masked"),
            "the native output must contain the masked text"
        );
        assert!(
            !body.contains("secret"),
            "the original output text must not reach the client"
        );
    }
}

/// Manual validation with a local NeMo server whose output rail masks PII.
#[test]
#[ignore = "requires a local NeMo service with output masking on port 18001"]
fn live_nemo_redacts_native_outputs() {
    for (path, request, upstream, target) in [
        (
            "/v1/responses",
            r#"{"model":"test","input":"hello"}"#,
            r#"{"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Contact alice@example.com","annotations":[]}]}]}"#,
            "/output/0/content/0/text",
        ),
        (
            "/v1/messages",
            r#"{"model":"test","max_tokens":16,"messages":[{"role":"user","content":"hello"}]}"#,
            r#"{"role":"assistant","content":[{"type":"text","text":"Contact alice@example.com"}]}"#,
            "/content/0/text",
        ),
    ] {
        let backend = json_backend(upstream);
        let mut config = load_response_config(free_port(), backend.port(), 18001);
        let guard = config
            .filter_chains
            .iter_mut()
            .flat_map(|chain| &mut chain.filters)
            .find(|filter| filter.filter_type == "ai_guardrails")
            .unwrap();
        guard
            .config
            .as_mapping_mut()
            .unwrap()
            .get_mut(serde_yaml::Value::from("provider"))
            .unwrap()
            .as_mapping_mut()
            .unwrap()
            .remove(serde_yaml::Value::from("guardrails"));
        let proxy = start_proxy(&config);
        let (status, body) = http_post(proxy.addr(), path, request);
        assert_eq!(status, 200, "{body}");
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        let text = json.pointer(target).and_then(serde_json::Value::as_str).unwrap();
        assert!(
            text.contains("<EMAIL_ADDRESS>"),
            "the real NeMo replacement must reach the client"
        );
        assert!(
            !text.contains("alice@example.com"),
            "the original email must not reach the client"
        );
    }
}
