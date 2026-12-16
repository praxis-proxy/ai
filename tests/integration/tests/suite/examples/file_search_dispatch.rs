// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Integration tests for the file-search-dispatch example config.

use std::collections::HashMap;

use praxis_core::config::Config;
use praxis_test_utils::{
    ProxyGuard, free_port, http_send, json_post, parse_body, parse_header, parse_status, patch_yaml,
    start_backend_with_shutdown, start_capturing_backend, start_proxy, start_stateful_backend,
};
use serde_json::{Value, json};

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Load the example with its environment reference replaced by a test key.
fn load_file_search_callout_config(proxy_port: u16, port_map: &HashMap<&str, u16>) -> Config {
    let path = praxis_test_utils::example_config_path("openai/responses/file-search-dispatch.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let patched = patch_yaml(&yaml, proxy_port, port_map);
    Config::from_yaml(&patched).unwrap_or_else(|e| panic!("parse file-search-dispatch.yaml: {e}"))
}

/// Start a proxy whose test pipeline includes the Pingora subrequest connector.
fn start_file_search_proxy(config: &Config) -> ProxyGuard {
    start_proxy(config)
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[test]
fn file_search_callout_example_runs_model_search_model_round_trip() {
    let first_model_response = json!({
        "id": "resp_search",
        "object": "response",
        "status": "completed",
        "output": [{
            "id": "fs_1",
            "type": "file_search_call",
            "status": "searching",
            "queries": ["What were the Q4 results?"]
        }],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    });
    let final_model_response = json!({
        "id": "resp_final",
        "object": "response",
        "status": "completed",
        "output": [{
            "id": "msg_final",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{
                "type": "output_text",
                "text": "Q4 revenue was $42 million <|file-q4|>",
                "annotations": []
            }]
        }],
        "usage": {"input_tokens": 20, "output_tokens": 7, "total_tokens": 27}
    });
    let model = start_stateful_backend(vec![
        (200, first_model_response.to_string()),
        (200, final_model_response.to_string()),
    ]);
    let mut search_results = vec![json!({
        "file_id": "file-q4",
        "filename": "q4-results.txt",
        "score": 0.99,
        "content": [{"type": "text", "text": "Q4 revenue was $42 million."}],
        "attributes": null
    })];
    search_results.extend((0..10_000).map(|index| {
        json!({
            "file_id": format!("file-noise-{index}"),
            "filename": "noise.txt",
            "score": 0.01,
            "content": []
        })
    }));
    let high_cardinality_search_response = json!({"data": search_results}).to_string();
    let search = start_capturing_backend(&high_cardinality_search_response);
    let proxy_port = free_port();
    let config = load_file_search_callout_config(
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", model.port()), ("127.0.0.1:8001", search.port())]),
    );
    let proxy = start_file_search_proxy(&config);

    let request = json!({
        "model": "llama-3.3-70b",
        "input": "What do the uploaded documents say about Q4 results?",
        "include": ["file_search_call.results"],
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_q4"]}]
    });
    let request = json_post("/v1/responses", &request.to_string()).replacen(
        "Content-Type: application/json",
        "Authorization: Bearer inference-key\r\nX-Tenant-Id: tenant-q4\r\nContent-Type: application/json",
        1,
    );
    let raw = http_send(proxy.addr(), &request);

    assert_eq!(parse_status(&raw), 200, "round trip failed: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("final response should be JSON");
    assert_eq!(response["id"], "resp_final");
    assert_eq!(response["output"][0]["type"], "file_search_call");
    assert_eq!(response["output"][0]["status"], "completed");
    assert_eq!(response["output"][0]["results"][0]["file_id"], "file-q4");
    assert_eq!(response["output"][0]["results"].as_array().map(Vec::len), Some(10));
    assert_eq!(response["output"][1]["type"], "message");
    assert_eq!(
        response["output"][1]["content"][0]["text"],
        "Q4 revenue was $42 million"
    );
    assert_eq!(
        response["output"][1]["content"][0]["annotations"][0]["file_id"],
        "file-q4"
    );
    assert_eq!(
        response["usage"],
        json!({"input_tokens": 30, "output_tokens": 12, "total_tokens": 42})
    );

    let search_request: Value = serde_json::from_str(&search.body()).expect("search request should be JSON");
    assert_eq!(search_request["query"], "What were the Q4 results?");
    assert_eq!(search_request["rewrite_query"], false);

    let model_requests = model.requests();
    let inference_requests = model_requests
        .iter()
        .filter(|request| request.starts_with("POST /v1/responses "))
        .collect::<Vec<_>>();
    assert_eq!(inference_requests.len(), 2);
    for request in inference_requests {
        let lowercase = request.to_ascii_lowercase();
        assert!(lowercase.contains("authorization: bearer inference-key\r\n"));
        assert!(lowercase.contains("x-tenant-id: tenant-q4\r\n"));
    }
}

/// Find the vector-store cluster in the shipped example.
fn vector_store(config: &mut Config) -> &mut praxis_core::config::Cluster {
    config
        .clusters
        .iter_mut()
        .find(|cluster| cluster.name.as_ref() == "vector-stores")
        .expect("vector-store cluster")
}

/// Run one file-search turn against the supplied, fully configured destination.
fn search_cluster_turn(configure: impl FnOnce(u16) -> Config) -> String {
    let model = start_stateful_backend(vec![
        (
            200,
            json!({"id":"resp_search","object":"response","status":"completed","output":[{
                "id":"fs_1","type":"file_search_call","status":"searching","queries":["Q4"]
            }]})
            .to_string(),
        ),
        (
            200,
            json!({"id":"resp_final","object":"response","status":"completed","output":[{
                "id":"msg_final","type":"message","role":"assistant","status":"completed",
                "content":[{"type":"output_text","text":"Done","annotations":[]}]
            }]})
            .to_string(),
        ),
    ]);
    let config = configure(model.port());
    let proxy = start_file_search_proxy(&config);
    http_send(
        proxy.addr(),
        &json_post(
            "/v1/responses",
            r#"{"model":"llama-3.3-70b","input":"Find Q4","tools":[{"type":"file_search","vector_store_ids":["vs_q4"]}]}"#,
        ),
    )
}

#[test]
fn file_search_cluster_requires_client_certificate() {
    let certificates = praxis_test_utils::TestCertificates::generate();
    let client = certificates.generate_client_cert();
    let port = praxis_test_utils::start_mtls_backend(&certificates, r#"{"data":[]}"#);
    for (with_identity, expected) in [(false, 502), (true, 200)] {
        let response = search_cluster_turn(|model_port| {
            let mut config = load_file_search_callout_config(
                free_port(),
                &HashMap::from([("127.0.0.1:8001", port), ("127.0.0.1:3001", model_port)]),
            );
            let mut tls = json!({"sni":"localhost", "ca":{"ca_path":certificates.ca_cert_path}});
            if with_identity {
                tls["client_cert"] = json!({"cert_path":client.cert_path, "key_path":client.key_path});
            }
            vector_store(&mut config).tls = Some(serde_json::from_value(tls).unwrap());
            config
        });
        assert_eq!(
            parse_status(&response),
            expected,
            "client identity present={with_identity}: {response}"
        );
    }
}

#[test]
fn file_search_cluster_enforces_private_address_configuration() {
    let source = std::fs::read_to_string(praxis_test_utils::example_config_path(
        "openai/responses/file-search-dispatch.yaml",
    ))
    .unwrap();
    let denied_literal = source.replace("allow_private_endpoints: true", "allow_private_endpoints: false");
    let error = Config::from_yaml(&denied_literal).expect_err("private literal requires opt-in");
    let message = error.to_string();
    assert!(
        message.contains("cluster 'vector-stores'") && message.contains("allow_private_endpoints"),
        "{message}"
    );

    let search = start_capturing_backend(r#"{"data":[]}"#);
    for (global_opt_in, trusted_endpoint, expected) in [(false, false, 502), (true, false, 200), (false, true, 502)] {
        let response = search_cluster_turn(|model_port| {
            let mut config =
                load_file_search_callout_config(free_port(), &HashMap::from([("127.0.0.1:3001", model_port)]));
            vector_store(&mut config).endpoints =
                serde_json::from_value(json!([format!("localhost:{}", search.port())])).unwrap();
            config.insecure_options.allow_private_upstreams = global_opt_in;
            if trusted_endpoint {
                vector_store(&mut config).trusted_private_endpoints = vec!["localhost".to_owned()];
            }
            config
        });
        assert_eq!(
            parse_status(&response),
            expected,
            "global={global_opt_in}, trusted={trusted_endpoint}: {response}"
        );
    }
}

#[test]
fn reused_file_search_ids_do_not_restore_response_wide_budget() {
    let file_call = |query: &str| {
        json!({
            "id": "fs_reused",
            "type": "file_search_call",
            "status": "searching",
            "queries": [query]
        })
    };
    let mut responses = Vec::new();
    responses.extend(
        ["first", "second", "must not run"]
            .into_iter()
            .enumerate()
            .map(|(index, query)| {
                (
                    200,
                    json!({
                        "id": format!("resp_reused_{index}"),
                        "object": "response",
                        "status": "completed",
                        "output": [file_call(query)]
                    })
                    .to_string(),
                )
            }),
    );
    let model = start_stateful_backend(responses);
    let empty_search = json!({"data": []}).to_string();
    let search = start_stateful_backend(vec![
        (200, empty_search.clone()),
        (200, empty_search.clone()),
        (200, empty_search),
    ]);
    let proxy_port = free_port();
    let config = load_file_search_callout_config(
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", model.port()), ("127.0.0.1:8001", search.port())]),
    );
    let proxy = start_file_search_proxy(&config);
    let request = json!({
        "model": "gpt-4.1",
        "input": "Search repeatedly",
        "max_tool_calls": 2,
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_reused"]}]
    });

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request.to_string()));

    assert_eq!(parse_status(&raw), 200, "reused-ID response failed: {raw}");
    assert_eq!(
        search.requests().len(),
        2,
        "two same-ID model calls consume both slots; the third must not execute"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
    let calls = response["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "file_search_call")
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0]["status"], "completed");
    assert_eq!(calls[1]["status"], "completed");
    assert_eq!(calls[2]["status"], "incomplete");
}

#[test]
fn file_search_callout_example_without_tools_passthrough() {
    let response = r#"{"id":"resp_456","object":"response","output":[{"id":"msg_456","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hello","annotations":[]}]}]}"#;
    let backend = start_backend_with_shutdown(response);
    let proxy_port = free_port();

    let config = load_file_search_callout_config(proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_file_search_proxy(&config);

    let body = r#"{"model":"gpt-4.1","input":"Hello"}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/responses", body));

    assert_eq!(parse_status(&raw), 200, "request failed: {raw}");
    assert_eq!(parse_body(&raw), response, "request should reach inference backend");
    // #1046 boundary test 2: with no file-search tool the dispatcher records no
    // assignment, so it must leave the upstream response bytes AND headers
    // untouched. The body equality above covers the bytes; assert the upstream
    // `Server` header survives and the `Content-Length` still matches the
    // original body — the dispatcher neither strips headers nor rewrites the body.
    assert_eq!(
        parse_header(&raw, "server").as_deref(),
        Some("praxis-test-backend"),
        "no assignment must pass upstream response headers through untouched: {raw}"
    );
    assert_eq!(
        parse_header(&raw, "content-length").as_deref(),
        Some(response.len().to_string().as_str()),
        "no assignment must not rewrite the body or restate its Content-Length: {raw}"
    );
}

// #313 §7.1 / #1046: the buffered file-search-dispatch example fails closed on
// `stream:true`. The proxy auto-derives the streaming transport from the
// client's `stream:true`, so `openai_responses_proxy` runs a Streaming
// sub-request. Because this buffered pipeline has no `openai_stream_events` in
// the step, a loop-terminal error could not reach the client after the stream
// commits, so the loop owner (`openai_agentic_loop`) fails closed with a 500
// before any backend request rather than pass an unsupervised stream through.
// Streaming file_search lives in the separate file-search-streaming example,
// which arms the logical stream.
#[test]
fn file_search_callout_example_fails_closed_on_unarmed_streaming() {
    let response = r#"{"id":"resp_789","object":"response","output":[{"id":"msg_789","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hi","annotations":[]}]}]}"#;
    let backend = start_backend_with_shutdown(response);
    let proxy_port = free_port();
    let config = load_file_search_callout_config(proxy_port, &HashMap::from([("127.0.0.1:3001", backend.port())]));
    let proxy = start_file_search_proxy(&config);

    let body = r#"{"model":"gpt-4.1","input":"Hello","stream":true}"#;
    let raw = http_send(proxy.addr(), &json_post("/v1/responses", body));

    assert_eq!(
        parse_status(&raw),
        500,
        "buffered example fails closed on unarmed streaming (§7.1): {raw}"
    );
    assert!(
        parse_body(&raw).contains("requires openai_stream_events in the same step"),
        "rejection should explain the missing openai_stream_events arm: {raw}"
    );
}

#[test]
fn file_search_callout_example_rejects_parallel_client_function_call() {
    let mixed_response = json!({
        "id": "resp_mixed",
        "object": "response",
        "status": "completed",
        "output": [
            {
                "id": "fs_1",
                "type": "file_search_call",
                "status": "searching",
                "queries": ["What were the Q4 results?"]
            },
            {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup_tax",
                "arguments": "{}",
                "status": "completed"
            }
        ]
    });
    let model = start_stateful_backend(vec![(200, mixed_response.to_string())]);
    let search = start_capturing_backend(&json!({"data": []}).to_string());
    let proxy_port = free_port();
    let config = load_file_search_callout_config(
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", model.port()), ("127.0.0.1:8001", search.port())]),
    );
    let proxy = start_file_search_proxy(&config);
    let request = json!({
        "model": "llama-3.3-70b",
        "input": "Combine the report and tax lookup.",
        "tools": [
            {"type": "file_search", "vector_store_ids": ["vs_q4"]},
            {"type": "function", "name": "lookup_tax", "parameters": {"type": "object"}}
        ]
    });

    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request.to_string()));

    assert_eq!(parse_status(&raw), 502, "mixed-tool response should be rejected: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("mixed response should be JSON");
    assert!(
        response["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("mixed server-owned and client-owned tool calls")),
        "rejection should explain the unsupported combination: {response}"
    );
    let inference_calls = model
        .requests()
        .into_iter()
        .filter(|request| request.starts_with("POST /v1/responses "))
        .count();
    assert_eq!(
        inference_calls, 1,
        "client function output must arrive before reinference"
    );
}

#[test]
fn file_search_callout_example_rejects_non_success_search_response() {
    let first_model_response = json!({
        "id": "resp_search",
        "object": "response",
        "status": "completed",
        "output": [{
            "id": "fs_1",
            "type": "file_search_call",
            "status": "searching",
            "queries": ["What were the Q4 results?"]
        }],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    });
    let model = start_stateful_backend(vec![
        (200, first_model_response.to_string()),
        (200, r#"{"id":"resp_should_not_run"}"#.to_owned()),
    ]);
    let search_error = json!({
        "error": {
            "message": "Rate limit reached for vector store search",
            "type": "rate_limit_error",
            "code": "rate_limit_exceeded"
        }
    })
    .to_string();
    let search = start_stateful_backend(vec![(429, search_error)]);
    let proxy_port = free_port();
    let config = load_file_search_callout_config(
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", model.port()), ("127.0.0.1:8001", search.port())]),
    );
    let proxy = start_file_search_proxy(&config);

    let request = json!({
        "model": "llama-3.3-70b",
        "input": "What do the uploaded documents say about Q4 results?",
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_q4"]}]
    });
    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request.to_string()));

    assert_eq!(parse_status(&raw), 502, "closed search failure should reject: {raw}");
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("rejection should be JSON");
    assert_eq!(response["error"]["type"], "server_error");
    let message = response["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("openai_file_search_dispatch"),
        "closed failure should keep the existing filter error: {response}"
    );
    assert!(
        !message.contains("Rate limit reached for vector store search"),
        "search error body must not leak into the outer rejection: {response}"
    );
    let inference_calls = model
        .requests()
        .into_iter()
        .filter(|request| request.starts_with("POST /v1/responses "))
        .count();
    assert_eq!(inference_calls, 1, "closed search failure must not reinfer");
    assert!(
        !search.requests().is_empty(),
        "the vector-store callout should still fire before the closed rejection"
    );
}

#[test]
fn file_search_callout_example_rejects_oversized_search_response_with_413() {
    // A vector-store response larger than the dispatcher's `max_response_bytes`
    // is surfaced by the 0.5.6 executor as `CalloutOutcome::ResponseTooLarge`,
    // not an opaque callout error. The dispatcher records an actionable 413 and
    // the loop owner rejects the client request with it — distinct from the
    // generic 502 a rate-limited or malformed search produces.
    let first_model_response = json!({
        "id": "resp_search",
        "object": "response",
        "status": "completed",
        "output": [{
            "id": "fs_1",
            "type": "file_search_call",
            "status": "searching",
            "queries": ["What were the Q4 results?"]
        }],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    });
    let model = start_stateful_backend(vec![
        (200, first_model_response.to_string()),
        (200, r#"{"id":"resp_should_not_run"}"#.to_owned()),
    ]);
    // A well-formed search body far larger than the shrunk per-callout ceiling.
    let oversized = json!({
        "data": [{
            "file_id": "file-q4",
            "filename": "q4-results.txt",
            "score": 0.99,
            "content": [{"type": "text", "text": "x".repeat(4096)}],
            "attributes": null
        }]
    })
    .to_string();
    let search = start_stateful_backend(vec![(200, oversized)]);
    let proxy_port = free_port();

    // Shrink only the dispatcher's per-callout ceiling; the enclosing router keeps
    // its 67108864-byte limit, so the unique literal targets the filter alone.
    let path = praxis_test_utils::example_config_path("openai/responses/file-search-dispatch.yaml");
    let yaml = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let yaml = yaml.replace("max_response_bytes: 10485760", "max_response_bytes: 512");
    let patched = patch_yaml(
        &yaml,
        proxy_port,
        &HashMap::from([("127.0.0.1:3001", model.port()), ("127.0.0.1:8001", search.port())]),
    );
    let config = Config::from_yaml(&patched).unwrap_or_else(|e| panic!("parse file-search-dispatch.yaml: {e}"));
    let proxy = start_file_search_proxy(&config);

    let request = json!({
        "model": "llama-3.3-70b",
        "input": "What do the uploaded documents say about Q4 results?",
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_q4"]}]
    });
    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request.to_string()));

    assert_eq!(
        parse_status(&raw),
        413,
        "oversized search response should reject with 413: {raw}"
    );
    let response: Value = serde_json::from_str(&parse_body(&raw)).expect("rejection should be JSON");
    assert_eq!(response["error"]["type"], "invalid_request_error");
    let message = response["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("openai_file_search_dispatch"),
        "413 should carry the dispatcher's filter error: {response}"
    );
    assert!(
        message.contains("exceeded"),
        "413 should explain the size overflow: {response}"
    );
    let inference_calls = model
        .requests()
        .into_iter()
        .filter(|request| request.starts_with("POST /v1/responses "))
        .count();
    assert_eq!(inference_calls, 1, "oversized search failure must not reinfer");
}
