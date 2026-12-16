// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Tests for the `openai_web_search_dispatch` filter.

use super::*;
use crate::{
    RecordAiMetadata as _, openai::responses::agentic_loop::budget::SimpleBudget,
    web_search::config::MAX_SEARCH_QUERY_BYTES,
};

// -----------------------------------------------------------------------------
// Helper: build filter from YAML
// -----------------------------------------------------------------------------

fn make_filter_yaml(provider: &str, api_key: &str) -> serde_yaml::Value {
    serde_yaml::from_str(&format!(
        r#"
provider: {provider}
api_key:
  value: "{api_key}"
default_context_size: medium
timeout_ms: 5000
"#,
    ))
    .unwrap()
}

// -----------------------------------------------------------------------------
// from_config tests
// -----------------------------------------------------------------------------

#[test]
fn from_config_brave() {
    let yaml = make_filter_yaml("brave", "brave-test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml);
    assert!(filter.is_ok(), "should build filter from valid brave config");
}

#[test]
fn from_config_tavily() {
    let yaml = make_filter_yaml("tavily", "tvly-test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml);
    assert!(filter.is_ok(), "should build filter from valid tavily config");
}

#[test]
fn from_config_missing_provider() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
api_key:
  value: "test-key"
"#,
    )
    .unwrap();
    let filter = WebSearchDispatchFilter::from_config(&yaml);
    assert!(filter.is_err(), "should reject config without provider");
}

#[test]
fn from_config_missing_api_key() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
provider: brave
"#,
    )
    .unwrap();
    let filter = WebSearchDispatchFilter::from_config(&yaml);
    assert!(filter.is_err(), "should reject config without api_key");
}

#[test]
fn from_config_empty_api_key() {
    let yaml = make_filter_yaml("brave", "");
    let filter = WebSearchDispatchFilter::from_config(&yaml);
    assert!(filter.is_err(), "should reject empty api_key");
}

#[test]
fn from_config_unknown_provider() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
provider: google
api_key:
  value: "test-key"
"#,
    )
    .unwrap();
    let filter = WebSearchDispatchFilter::from_config(&yaml);
    assert!(filter.is_err(), "should reject unknown provider");
}

#[test]
fn from_config_unknown_field_rejected() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
provider: brave
api_key:
  value: "test-key"
unknown_field: true
"#,
    )
    .unwrap();
    let filter = WebSearchDispatchFilter::from_config(&yaml);
    assert!(filter.is_err(), "should reject unknown config fields");
}

#[test]
fn from_config_validates_max_calls_per_round() {
    for max_calls in [0, MAX_CALLS_PER_ROUND + 1] {
        let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
            "provider: brave\napi_key:\n  value: test-key\nmax_calls_per_round: {max_calls}"
        ))
        .unwrap();
        assert!(WebSearchDispatchFilter::from_config(&yaml).is_err());
    }
    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        "provider: brave\napi_key:\n  value: test-key\nmax_calls_per_round: {MAX_CALLS_PER_ROUND}"
    ))
    .unwrap();
    assert!(WebSearchDispatchFilter::from_config(&yaml).is_ok());
}

#[test]
fn from_config_validates_max_query_bytes() {
    // 8192 is a hard safety ceiling: admins may lower the bound but not raise it.
    for max_query_bytes in [0, MAX_SEARCH_QUERY_BYTES + 1] {
        let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
            "provider: brave\napi_key:\n  value: test-key\nmax_query_bytes: {max_query_bytes}"
        ))
        .unwrap();
        assert!(
            WebSearchDispatchFilter::from_config(&yaml).is_err(),
            "max_query_bytes of {max_query_bytes} must be rejected"
        );
    }
    let lowered: serde_yaml::Value =
        serde_yaml::from_str("provider: brave\napi_key:\n  value: test-key\nmax_query_bytes: 1024").unwrap();
    assert!(
        WebSearchDispatchFilter::from_config(&lowered).is_ok(),
        "an admin may lower max_query_bytes below the ceiling"
    );
}

#[test]
fn from_config_rejects_max_body_bytes() {
    // openai_web_search_dispatch is a read-only reader that produces no request body,
    // so it carries no per-filter raw-body cap: raw request size is governed
    // by the pipeline's body_limits. A stale `max_body_bytes` is a hard error
    // rather than a silently bypassable knob (the core merges sibling buffer
    // modes to the larger limit).
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
provider: brave
api_key:
  value: "test-key"
max_body_bytes: 1024
"#,
    )
    .unwrap();
    let filter = WebSearchDispatchFilter::from_config(&yaml);
    assert!(
        filter.is_err(),
        "openai_web_search_dispatch must reject max_body_bytes; raw body size is governed by the pipeline's body_limits"
    );
}

// -----------------------------------------------------------------------------
// Filter trait tests
// -----------------------------------------------------------------------------

#[test]
fn filter_name() {
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    assert_eq!(filter.name(), "openai_web_search_dispatch");
}

#[tokio::test]
async fn on_request_is_noop() {
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "on_request should always continue"
    );
}

// -----------------------------------------------------------------------------
// emit_status tests
// -----------------------------------------------------------------------------

#[test]
fn emit_status_uses_valid_key() {
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    emit_status(&mut ctx, "ws_proactive", "searching");

    let results = ctx.filter_results.get("openai_web_search_dispatch").unwrap();
    assert_eq!(
        results.get("web_search_call_ws_proactive"),
        Some("searching"),
        "status should be stored with underscore-separated key"
    );
}

#[test]
fn parse_search_request_prefers_current_field_and_rejects_invalid_current_field() {
    let both = serde_json::json!({
        "action": {"query": "legacy", "queries": ["current one", "current two"]}
    });
    let PreparedCall::Dispatchable { queries, action, .. } =
        parse_search_request(&both, "ws_both", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("a call with current queries is dispatchable");
    };
    assert_eq!(queries, ["current one", "current two"]);
    assert_eq!(
        action,
        serde_json::json!({"type": "search", "queries": ["current one", "current two"]})
    );

    let legacy = serde_json::json!({"action": {"query": "legacy"}});
    let PreparedCall::Dispatchable { queries, action, .. } =
        parse_search_request(&legacy, "ws_legacy", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("a call with only the deprecated query is dispatchable");
    };
    assert_eq!(queries, ["legacy"]);
    assert_eq!(action, serde_json::json!({"type": "search", "query": "legacy"}));

    // The OpenAI schema puts no `minItems` on `queries` and still permits the
    // deprecated `query`, so an empty array carries no queries to prefer and
    // must not discard a usable legacy query.
    let empty_current = serde_json::json!({"action": {"query": "legacy", "queries": []}});
    let PreparedCall::Dispatchable { queries, action, .. } =
        parse_search_request(&empty_current, "ws_empty", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("an empty queries array falls back to the deprecated query");
    };
    assert_eq!(queries, ["legacy"]);
    assert_eq!(
        action,
        serde_json::json!({"type": "search", "query": "legacy"}),
        "the fallback reports the legacy action shape it actually dispatched"
    );

    let empty_without_legacy = serde_json::json!({"action": {"queries": []}});
    let PreparedCall::Incomplete { reason, .. } =
        parse_search_request(&empty_without_legacy, "ws_empty_only", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("an empty queries array with no legacy query is incomplete");
    };
    assert_eq!(
        reason.output(MAX_SEARCH_QUERY_BYTES),
        MISSING_QUERY_OUTPUT,
        "a structurally absent query surfaces the missing-query turn"
    );

    let invalid_current = serde_json::json!({"action": {"query": "legacy", "queries": [42]}});
    let PreparedCall::Incomplete { reason, .. } =
        parse_search_request(&invalid_current, "ws_invalid", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("a malformed queries member is incomplete");
    };
    assert_eq!(
        reason.output(MAX_SEARCH_QUERY_BYTES),
        MISSING_QUERY_OUTPUT,
        "a malformed queries member is a structural failure, not a validation failure"
    );

    let non_array_current = serde_json::json!({"action": {"query": "legacy", "queries": "rust"}});
    let PreparedCall::Incomplete { reason, .. } =
        parse_search_request(&non_array_current, "ws_non_array", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("a non-array queries field is incomplete");
    };
    assert_eq!(reason.output(MAX_SEARCH_QUERY_BYTES), MISSING_QUERY_OUTPUT);
}

#[test]
fn parse_search_request_validates_query_before_dispatch() {
    // A query that is blank after trimming never dispatches.
    let blank = serde_json::json!({"action": {"query": "   \t\n"}});
    let PreparedCall::Incomplete { reason, .. } =
        parse_search_request(&blank, "ws_blank", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("a whitespace-only query is not dispatchable");
    };
    assert_eq!(
        reason.output(MAX_SEARCH_QUERY_BYTES),
        invalid_query_output(MAX_SEARCH_QUERY_BYTES),
        "a blank query surfaces the invalid-query turn, not the missing-query one"
    );

    // One invalid member fails the whole call: a completed call that quietly
    // searched less than it asked for would contradict the model's history.
    let mixed = serde_json::json!({"action": {"queries": ["valid query", ""]}});
    let PreparedCall::Incomplete { reason, .. } =
        parse_search_request(&mixed, "ws_mixed", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("one invalid query must fail the whole call instead of partially dispatching");
    };
    assert_eq!(
        reason.output(MAX_SEARCH_QUERY_BYTES),
        invalid_query_output(MAX_SEARCH_QUERY_BYTES)
    );

    // A query over the UTF-8 byte ceiling fails locally instead of reaching
    // hashing or provider request construction (issue #1145).
    let oversized_legacy = serde_json::json!({"action": {"query": "x".repeat(MAX_SEARCH_QUERY_BYTES + 1)}});
    let PreparedCall::Incomplete { reason, .. } =
        parse_search_request(&oversized_legacy, "ws_oversized", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("an oversized legacy query is not dispatchable");
    };
    assert_eq!(
        reason.output(MAX_SEARCH_QUERY_BYTES),
        invalid_query_output(MAX_SEARCH_QUERY_BYTES)
    );

    let oversized_member = serde_json::json!({"action": {"queries": ["x".repeat(MAX_SEARCH_QUERY_BYTES + 1)]}});
    let PreparedCall::Incomplete { reason, .. } =
        parse_search_request(&oversized_member, "ws_oversized_member", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("an oversized queries member is not dispatchable");
    };
    assert_eq!(
        reason.output(MAX_SEARCH_QUERY_BYTES),
        invalid_query_output(MAX_SEARCH_QUERY_BYTES)
    );

    // The ceiling itself is inclusive: a boundary-sized query dispatches.
    let boundary = serde_json::json!({"action": {"query": "x".repeat(MAX_SEARCH_QUERY_BYTES)}});
    let PreparedCall::Dispatchable { queries, .. } =
        parse_search_request(&boundary, "ws_boundary", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("a query at exactly the byte ceiling is dispatchable");
    };
    assert_eq!(
        queries,
        ["x".repeat(MAX_SEARCH_QUERY_BYTES).as_str()],
        "a query at exactly the byte ceiling is dispatchable"
    );

    // The UTF-8 byte count, not the char count, is enforced: a multibyte
    // string over the ceiling in bytes fails even with few characters.
    let multibyte = "é".repeat(MAX_SEARCH_QUERY_BYTES / 2 + 1);
    let multibyte_call = serde_json::json!({"action": {"query": multibyte}});
    let PreparedCall::Incomplete { reason, .. } =
        parse_search_request(&multibyte_call, "ws_multibyte", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("the byte ceiling must count UTF-8 bytes, not characters");
    };
    assert_eq!(
        reason.output(MAX_SEARCH_QUERY_BYTES),
        invalid_query_output(MAX_SEARCH_QUERY_BYTES),
        "the byte ceiling must count UTF-8 bytes, not characters"
    );

    // Surrounding whitespace is trimmed from a valid query before dispatch.
    let padded = serde_json::json!({"action": {"query": "  rust language  "}});
    let PreparedCall::Dispatchable { queries, action, .. } =
        parse_search_request(&padded, "ws_padded", 0, 0, MAX_SEARCH_QUERY_BYTES)
    else {
        panic!("a valid query is dispatchable");
    };
    assert_eq!(queries, ["rust language"], "a valid query is dispatched trimmed");
    assert_eq!(action, serde_json::json!({"type": "search", "query": "rust language"}));
}

#[test]
fn parse_search_request_enforces_configured_lower_bound() {
    // An admin-lowered bound, not the 8192 ceiling, gates dispatch and names
    // itself in the model-facing failure so the model can shorten the query.
    let lowered = 16;
    let over_lowered = serde_json::json!({"action": {"query": "x".repeat(lowered + 1)}});
    let PreparedCall::Incomplete { reason, .. } = parse_search_request(&over_lowered, "ws_lowered", 0, 0, lowered)
    else {
        panic!("a query over the configured lower bound is not dispatchable");
    };
    let output = reason.output(lowered);
    assert_eq!(
        output,
        invalid_query_output(lowered),
        "the failure names the configured lower bound"
    );
    assert!(
        output.contains(&format!("exceeded {lowered} bytes")),
        "the model-facing output reports the actual configured limit"
    );

    let within_lowered = serde_json::json!({"action": {"query": "x".repeat(lowered)}});
    let PreparedCall::Dispatchable { queries, .. } =
        parse_search_request(&within_lowered, "ws_within_lowered", 0, 0, lowered)
    else {
        panic!("a query within the configured lower bound is dispatchable");
    };
    assert_eq!(
        queries,
        ["x".repeat(lowered).as_str()],
        "a query within the configured lower bound is dispatchable"
    );
}
// -----------------------------------------------------------------------------
// Response ownership
// -----------------------------------------------------------------------------

#[tokio::test]
async fn response_hook_is_execution_only_noop() {
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    ctx.extensions.insert({
        let mut state = ResponsesState {
            ..ResponsesState::default()
        };
        state.select_test_output(
            "web_search_call",
            vec![serde_json::json!({
                "type": "web_search_call",
                "id": "ws_1",
                "action": {"type": "search", "query": "test query"}
            })],
        );
        state
    });

    let action = filter.on_response_body(&mut ctx, &mut None, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "the request-only dispatcher must not own response transitions"
    );
    assert!(
        ctx.filter_results.is_empty(),
        "the dispatcher must not publish a response action"
    );
    assert_eq!(
        ctx.extensions.get::<ResponsesState>().unwrap().web_search_calls.len(),
        1,
        "response validation belongs to the agentic-loop owner"
    );
}

#[test]
fn filter_response_body_access_is_read_only() {
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    assert_eq!(
        filter.response_body_access(),
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    );
}

// -----------------------------------------------------------------------------
// on_request_body: Passthrough
// -----------------------------------------------------------------------------

#[tokio::test]
async fn on_request_body_passthrough_without_state() {
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));
}

#[tokio::test]
async fn on_request_body_passthrough_when_no_web_search_calls() {
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let state = ResponsesState::from_request_body(body);
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(state.web_search_calls.is_empty());
}

#[tokio::test]
async fn on_request_body_passthrough_on_non_end_of_stream() {
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output(
        "web_search_call",
        vec![serde_json::json!({
            "type": "web_search_call",
            "id": "ws_1",
            "action": {"type": "search", "query": "test"}
        })],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, false).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));
}

// -----------------------------------------------------------------------------
// on_request_body: Search Execution
// -----------------------------------------------------------------------------

fn make_filter_yaml_with_base_url(provider: &str, api_key: &str, base_url: &str) -> serde_yaml::Value {
    serde_yaml::from_str(&format!(
        r#"
provider: {provider}
api_key:
  value: "{api_key}"
default_context_size: medium
timeout_ms: 5000
base_url: "{base_url}"
"#,
    ))
    .unwrap()
}

fn spawn_brave_mock(listener: std::net::TcpListener) {
    use std::io::{Read as _, Write as _};
    let body = serde_json::json!({
        "web": {
            "results": [{
                "title": "Rust Lang",
                "url": "https://rust-lang.org",
                "description": "Systems programming language"
            }]
        }
    })
    .to_string();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0_u8; 4096];
        let _n = stream.read(&mut buf).unwrap();
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes()).unwrap();
    });
}

/// Serve one `(status, body)` per sequential search callout.
///
/// Each entry answers exactly one connection, letting a single test drive a
/// mixed batch where earlier calls succeed and later calls fail.
fn spawn_search_responses(listener: std::net::TcpListener, responses: Vec<(u16, String)>) {
    use std::io::{Read as _, Write as _};
    std::thread::spawn(move || {
        for (status, body) in responses {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0_u8; 4096];
            let _n = stream.read(&mut buf).unwrap();
            let response = format!(
                "HTTP/1.1 {status} Test\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
        }
    });
}

/// A single Brave web result body for search-execution tests.
fn brave_ok_body() -> String {
    serde_json::json!({
        "web": {"results": [{
            "title": "Rust Lang",
            "url": "https://rust-lang.org",
            "description": "Systems programming language"
        }]}
    })
    .to_string()
}

#[tokio::test]
async fn on_request_body_executes_search_and_populates_state() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_brave_mock(listener);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({
        "model": "gpt-4o",
        "input": "test",
        "include": ["web_search_call.action.sources"],
    });
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output(
        "web_search_call",
        vec![serde_json::json!({
            "type": "web_search_call",
            "id": "ws_exec_1",
            "action": {"type": "search", "query": "rust language"}
        })],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.web_search_calls.is_empty(),
        "calls should be cleared after execution"
    );
    assert!(!state.messages.is_empty(), "tool result should be appended to messages");
    assert!(
        !state.persisted_messages.is_empty(),
        "tool result should be appended to persisted_messages"
    );
    assert!(
        !state.accumulated_output.is_empty(),
        "output item should be appended to accumulated_output"
    );

    let output = &state.accumulated_output[0];
    assert_eq!(output["type"], "web_search_call");
    assert_eq!(output["id"], "ws_exec_1");
    assert_eq!(output["status"], "completed");
    assert_eq!(output["action"]["query"], "rust language");
    assert!(output.get("sources").is_none(), "no top-level sources");
    let sources = output["action"]["sources"].as_array().unwrap();
    assert_eq!(sources.len(), 1);
    assert_eq!(sources[0]["type"], "url");
    assert_eq!(sources[0]["url"], "https://rust-lang.org");
}

#[tokio::test]
async fn on_request_body_executes_current_queries_without_duplicating_legacy_query() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_search_responses(listener, vec![(200, brave_ok_body()), (200, brave_ok_body())]);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let mut state = ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "test"}));
    state.select_test_output(
        "web_search_call",
        vec![serde_json::json!({
            "type": "web_search_call",
            "id": "ws_queries",
            "action": {
                "type": "search",
                "query": "first query",
                "queries": ["first query", "second query"]
            }
        })],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a call carrying both field shapes is dispatched inline, not short-circuited"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.web_search_calls_executed, 1, "one hosted action was dispatched");
    let output = &state.accumulated_output[0];
    assert_eq!(
        output["action"]["queries"],
        serde_json::json!(["first query", "second query"])
    );
    assert!(
        output["action"].get("query").is_none(),
        "current output must not retain deprecated query"
    );
    let bridge = state
        .messages
        .iter()
        .find(|message| message["type"] == "function_call")
        .unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(bridge["arguments"].as_str().unwrap()).unwrap(),
        serde_json::json!({"queries": ["first query", "second query"]})
    );
}

#[tokio::test]
async fn on_request_body_falls_back_to_legacy_query_when_queries_is_empty() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_brave_mock(listener);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let mut state = ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "test"}));
    state.select_test_output(
        "web_search_call",
        vec![serde_json::json!({
            "type": "web_search_call",
            "id": "ws_empty_queries",
            "action": {"type": "search", "query": "legacy query", "queries": []}
        })],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "the legacy fallback dispatches inline, not short-circuited"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.web_search_calls_executed, 1,
        "an empty queries array still dispatches the deprecated query"
    );
    assert_eq!(state.accumulated_output[0]["status"], "completed");
    assert_ne!(
        state.messages.last().unwrap()["output"],
        MISSING_QUERY_OUTPUT,
        "a usable legacy query is never reported as a missing query"
    );
}

#[tokio::test]
async fn on_request_body_omits_sources_without_include() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_brave_mock(listener);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output(
        "web_search_call",
        vec![serde_json::json!({
            "type": "web_search_call",
            "id": "ws_exec_2",
            "action": {"type": "search", "query": "rust language"}
        })],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    let output = &state.accumulated_output[0];
    assert_eq!(output["action"]["query"], "rust language");
    assert!(
        output["action"].get("sources").is_none(),
        "sources omitted when not in include"
    );
}

#[tokio::test]
async fn on_request_body_missing_query_produces_failed_status() {
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output(
        "web_search_call",
        vec![serde_json::json!({
            "type": "web_search_call",
            "id": "ws_no_query",
            "action": {"type": "search"}
        })],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(state.web_search_calls.is_empty());

    let output = &state.accumulated_output[0];
    assert_eq!(output["status"], "failed", "missing query should produce failed status");

    let bridge_call = &state.messages[state.messages.len() - 2];
    assert_eq!(bridge_call["type"], "function_call");
    assert_eq!(bridge_call["arguments"], r#"{}"#);
    assert_eq!(
        bridge_call["status"], "completed",
        "the synthetic function call was fully generated; its output carries the incomplete execution result"
    );
    let bridge_output = state.messages.last().unwrap();
    assert_eq!(bridge_output["type"], "function_call_output");
    assert_eq!(
        bridge_output["output"],
        "Web search could not run because the query was missing."
    );
    assert_eq!(
        state.persisted_messages.last(),
        Some(bridge_output),
        "persisted history must contain the truthful model continuation"
    );
}

/// Blank and oversized queries fail locally without reaching the provider
/// (issue #1145): no paid search is spent, the failed turn stays bounded, and
/// the potentially body-sized query text is never echoed into the output.
#[tokio::test]
async fn on_request_body_invalid_query_fails_without_provider_request() {
    // Bind but never accept: a provider dial would land in the listen backlog,
    // so a successful non-blocking accept afterwards proves one was attempted.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let mut state = ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "test"}));
    state.select_test_output(
        "web_search_call",
        vec![
            serde_json::json!({
                "type": "web_search_call",
                "id": "ws_blank_query",
                "action": {"type": "search", "query": "   "}
            }),
            serde_json::json!({
                "type": "web_search_call",
                "id": "ws_oversized_query",
                "action": {"type": "search", "query": "x".repeat(MAX_SEARCH_QUERY_BYTES + 1)}
            }),
        ],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "an invalid query must never reject the Response"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.web_search_calls.is_empty(),
        "calls should be cleared after execution"
    );
    assert_eq!(
        state.web_search_calls_executed, 0,
        "an invalid query must not be dispatched"
    );

    for output in &state.accumulated_output {
        assert_eq!(
            output["status"], "failed",
            "invalid queries should produce failed status"
        );
        assert_eq!(
            output["action"],
            serde_json::json!({"type": "search", "query": ""}),
            "the failed turn carries the bounded placeholder action, never the raw query"
        );
    }
    let bridge_outputs: Vec<&Value> = state
        .messages
        .iter()
        .filter(|message| message["type"] == "function_call_output")
        .collect();
    assert_eq!(
        bridge_outputs.len(),
        2,
        "each invalid call bridges one bounded failure to the model"
    );
    for bridge_output in bridge_outputs {
        assert_eq!(
            bridge_output["output"],
            invalid_query_output(MAX_SEARCH_QUERY_BYTES),
            "each failed call bridges the bounded reason naming the configured limit"
        );
    }
    assert_eq!(
        state.persisted_messages.last(),
        Some(state.messages.last().unwrap()),
        "persisted history must contain the truthful model continuation"
    );

    listener.set_nonblocking(true).unwrap();
    assert!(
        matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock),
        "an invalid query must never reach the search provider"
    );
}

/// A valid query with surrounding whitespace dispatches trimmed, so the
/// provider request and the public action never carry padding.
#[tokio::test]
async fn on_request_body_dispatches_trimmed_query() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_brave_mock(listener);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let mut state = ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "test"}));
    state.select_test_output(
        "web_search_call",
        vec![serde_json::json!({
            "type": "web_search_call",
            "id": "ws_padded_query",
            "action": {"type": "search", "query": "  rust language  "}
        })],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.web_search_calls_executed, 1, "the trimmed query was dispatched");
    let output = &state.accumulated_output[0];
    assert_eq!(output["status"], "completed");
    assert_eq!(
        output["action"]["query"], "rust language",
        "the public action reports the trimmed query that was actually dispatched"
    );
}

#[tokio::test]
async fn on_request_body_provider_failure_produces_failed_item_and_truthful_input() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_search_responses(listener, vec![(503, String::new())]);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    // The response phase already accumulated the model's placeholder call.
    state.accumulated_output = vec![serde_json::json!({
        "type": "web_search_call",
        "id": "ws_fail_1",
        "status": "completed",
        "action": {"type": "search", "query": "rust language"}
    })];
    state.current_round_output_start = Some(0);
    state.select_test_output(
        "web_search_call",
        vec![serde_json::json!({
            "type": "web_search_call",
            "id": "ws_fail_1",
            "status": "completed",
            "action": {"type": "search", "query": "rust language"}
        })],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a provider failure must never reject the Response"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.web_search_calls.is_empty(),
        "calls should be cleared after execution"
    );

    // The placeholder is replaced in place: exactly one public item, marked failed.
    assert_eq!(
        state.accumulated_output.len(),
        1,
        "the failed outcome must replace the placeholder, not duplicate it"
    );
    let output = &state.accumulated_output[0];
    assert_eq!(output["type"], "web_search_call");
    assert_eq!(output["id"], "ws_fail_1");
    assert_eq!(output["status"], "failed");
    assert_eq!(output["action"]["query"], "rust language");

    // The model receives the bounded failure notice through a backend-valid
    // function_call_output bridge, never an invalid hosted web_search_call (#808).
    assert!(
        state
            .messages
            .iter()
            .all(|m| m.get("type").and_then(Value::as_str) != Some("web_search_call")),
        "failure continuation must not feed the model a hosted web_search_call: {:?}",
        state.messages
    );
    let output = state.messages.last().unwrap();
    assert_eq!(output["type"], "function_call_output");
    assert_eq!(output["output"], "Web search unavailable.");
    assert_eq!(
        state.persisted_messages.last().unwrap()["output"],
        "Web search unavailable.",
        "persisted history mirrors the model input"
    );
}

#[tokio::test]
async fn on_request_body_empty_results_remain_completed() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let empty_body = serde_json::json!({"web": {"results": []}}).to_string();
    spawn_search_responses(listener, vec![(200, empty_body)]);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output(
        "web_search_call",
        vec![serde_json::json!({
            "type": "web_search_call",
            "id": "ws_empty_1",
            "action": {"type": "search", "query": "rust language"}
        })],
    );
    state.simple_budget = Some(SimpleBudget::new(8_388_608, 0).unwrap());
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.dispatch_failure.is_none(),
        "a small budgeted result must complete"
    );
    let output = &state.accumulated_output[0];
    assert_eq!(
        output["status"], "completed",
        "a successful zero-result search stays completed"
    );
    let output = state.messages.last().unwrap();
    assert_eq!(output["type"], "function_call_output");
    assert_eq!(output["output"], "No search results found.");
}

#[tokio::test]
async fn budgeted_web_search_rejects_oversized_body_without_publishing_results() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let calls = spawn_counting_body_mock(listener, "x".repeat(32_768));
    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&request);
    let mut state = ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "test"}));
    state.simple_budget = Some(SimpleBudget::new(1_048_576, 0).unwrap());
    state.select_test_output(
        "web_search_call",
        vec![serde_json::json!({
            "type": "web_search_call",
            "id": "ws_budget",
            "action": {"type": "search", "query": "rust language"}
        })],
    );
    ctx.extensions.insert(state);

    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut None, true).await.unwrap(),
        FilterAction::Continue
    ));
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(state.dispatch_failure.as_ref().map(|failure| failure.status), Some(502));
    assert!(
        state
            .messages
            .iter()
            .all(|item| item.get("type").and_then(Value::as_str) != Some("function_call_output")),
        "no successful bridge may be published"
    );
    assert!(
        state
            .persisted_messages
            .iter()
            .all(|item| item.get("type").and_then(Value::as_str) != Some("function_call_output")),
        "no result may enter persisted history"
    );
    assert_eq!(ctx.filter_metadata.get("responses.skip_persist"), Some("true"));
}

#[test]
fn web_search_turn_reservation_covers_both_bridge_owners_and_source_projection() {
    let action = serde_json::json!({"type": "search", "query": "rust"});
    let results = vec![SearchResult {
        title: "Rust".to_owned(),
        url: "https://example.test".to_owned(),
        snippet: "x".repeat(4_096),
    }];
    let ids = SearchCallIds::new("ws_1", &["rust"], 0, 0);
    let (peak, retained) = web_search_turn_charges(&ids, &action, &results, true).unwrap();
    let mut budget = SimpleBudget::new(1_048_576, 0).unwrap();
    let remaining = budget.remaining_bytes().unwrap();
    assert!(budget.reserve_additional_input(remaining - peak));
    assert!(
        budget.reserve_additional_input(peak),
        "the exact admission boundary fits"
    );
    assert!(budget.settle_additional_input(peak, retained));
    assert_eq!(budget.remaining_bytes(), Some(peak - retained));
    assert!(!budget.reserve_additional_input(peak - retained + 1));
}

#[test]
fn web_search_body_preflight_obeys_exact_wire_boundary() {
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let query = "rust";
    let overhead = query.len() * 8 + 4_096;
    for (wire_bytes, expected) in [(127, None), (128, Some(1)), (256, Some(2))] {
        let mut ctx = crate::test_utils::make_filter_context(&request);
        let mut budget = SimpleBudget::new(1_048_576, 0).unwrap();
        let remaining = budget.remaining_bytes().unwrap();
        assert!(budget.reserve_additional_input(remaining - overhead - wire_bytes));
        let state = ResponsesState {
            simple_budget: Some(budget),
            ..ResponsesState::default()
        };
        ctx.extensions.insert(state);
        assert_eq!(web_search_response_limit(&ctx, query, &[]), expected);
    }
}

#[tokio::test]
async fn on_request_body_mixed_batch_preserves_completed_and_failed() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_search_responses(listener, vec![(200, brave_ok_body()), (503, String::new())]);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    // Both placeholders were accumulated during the response phase.
    state.accumulated_output = vec![
        serde_json::json!({
            "type": "web_search_call",
            "id": "ws_ok",
            "status": "completed",
            "action": {"type": "search", "query": "rust language"}
        }),
        serde_json::json!({
            "type": "web_search_call",
            "id": "ws_fail",
            "status": "completed",
            "action": {"type": "search", "query": "rust crates"}
        }),
    ];
    state.current_round_output_start = Some(0);
    state.select_test_output(
        "web_search_call",
        vec![
            serde_json::json!({
                "type": "web_search_call",
                "id": "ws_ok",
                "status": "completed",
                "action": {"type": "search", "query": "rust language"}
            }),
            serde_json::json!({
                "type": "web_search_call",
                "id": "ws_fail",
                "status": "completed",
                "action": {"type": "search", "query": "rust crates"}
            }),
        ],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.accumulated_output.len(),
        2,
        "each placeholder is replaced in place, so no duplicates are produced"
    );

    let completed = &state.accumulated_output[0];
    assert_eq!(completed["id"], "ws_ok");
    assert_eq!(completed["status"], "completed");

    let failed = &state.accumulated_output[1];
    assert_eq!(failed["id"], "ws_fail");
    assert_eq!(failed["status"], "failed");

    // Each call bridges its own outcome through a function_call_output, appended
    // after the original input in call order.
    let outputs: Vec<&Value> = state
        .messages
        .iter()
        .filter(|m| m.get("type").and_then(Value::as_str) == Some("function_call_output"))
        .collect();
    assert_eq!(outputs.len(), 2, "one function_call_output per call");
    assert!(
        outputs[0]["output"].as_str().unwrap().contains("Rust Lang"),
        "the completed call feeds its results to the model: {:?}",
        outputs[0]
    );
    assert_eq!(
        outputs[1]["output"], "Web search unavailable.",
        "the failed call feeds the bounded notice to the model"
    );
}

#[tokio::test]
async fn on_request_body_enforces_shared_max_tool_calls_across_web_search_batch() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_search_responses(listener, vec![(200, brave_ok_body())]);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let calls = vec![
        serde_json::json!({
            "type":"web_search_call", "id":"ws_allowed",
            "action":{"type":"search", "query":"rust language"}
        }),
        serde_json::json!({
            "type":"web_search_call", "id":"ws_rejected",
            "action":{"type":"search", "query":"second query"}
        }),
    ];
    let mut state = ResponsesState::from_request_body(serde_json::json!({
        "model":"gpt-4o", "input":"test", "max_tool_calls":1
    }));
    state.response_object = serde_json::json!({"object":"response", "output":calls.clone()});
    state.accumulated_output = calls.clone();
    state.current_round_output_start = Some(0);
    state.select_test_output("web_search_call", calls);
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "budget exhaustion must defer completion to the owner"
    );
    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state.deferred_tool_limit_completion,
        "the agentic loop must finish only after sibling dispatchers run"
    );
    assert_eq!(state.accumulated_output[0]["status"], "completed");
    assert_eq!(state.accumulated_output[1]["status"], "failed");
    assert_eq!(state.messages.last().unwrap()["output"], TOOL_LIMIT_OUTPUT);
}

// -----------------------------------------------------------------------------
// on_request_body: Backend-Valid Continuation (issue #808)
// -----------------------------------------------------------------------------

#[tokio::test]
async fn on_request_body_appends_backend_valid_continuation() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_brave_mock(listener);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output(
        "web_search_call",
        vec![serde_json::json!({
            "type": "web_search_call",
            "id": "ws_bridge_1",
            "action": {"type": "search", "query": "rust language"}
        })],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "search execution should continue"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();

    for scope in [&state.messages, &state.persisted_messages] {
        assert!(
            scope
                .iter()
                .all(|m| m.get("type").and_then(Value::as_str) != Some("web_search_call")),
            "continuation must not contain hosted web_search_call items: {scope:?}"
        );
    }

    let call = state
        .messages
        .iter()
        .find(|m| m.get("type").and_then(Value::as_str) == Some("function_call"))
        .expect("continuation should include a synthetic function_call");
    assert_eq!(call["name"], "web_search");
    let call_id = call["call_id"].as_str().expect("function_call needs a call_id");

    assert!(
        call_id.len() <= 64,
        "bridge call_id must be <= 64 chars, got {}: {call_id}",
        call_id.len()
    );
    assert_ne!(call_id, "ws_bridge_1", "bridge must not reuse the unbounded hosted id");

    let output = state
        .messages
        .iter()
        .find(|m| m.get("type").and_then(Value::as_str) == Some("function_call_output"))
        .expect("continuation should include a function_call_output");
    let bridge_start = state
        .messages
        .iter()
        .position(|m| m.get("type").and_then(Value::as_str) == Some("function_call"))
        .expect("continuation should include a function_call");
    assert_eq!(
        state.pending_local_tool_guardrail_start,
        Some(bridge_start),
        "the new search bridge should be marked from its function_call"
    );
    assert_eq!(output["call_id"], call_id, "output must reference the call");
    let text = output["output"].as_str().expect("output should be a string");
    assert!(
        text.contains("rust-lang.org"),
        "search results must reach the model: {text}"
    );

    let public = &state.accumulated_output[0];
    assert_eq!(
        public["type"], "web_search_call",
        "public web_search_call output is retained for the response only"
    );
    assert_eq!(public["id"], "ws_bridge_1");
}

#[cfg(feature = "openai-agentic-loop")]
#[tokio::test]
async fn web_search_continuation_serializes_backend_valid_input() {
    use praxis_filter::SelectedUpstreamBodyOutcome;

    use crate::openai::responses::{AgenticLoopFilter, responses_proxy::ResponsesProxyFilter};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_brave_mock(listener);

    let agentic_loop = AgenticLoopFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let web_search = WebSearchDispatchFilter::from_config(&make_filter_yaml_with_base_url(
        "brave",
        "test-key",
        &format!("http://{addr}"),
    ))
    .unwrap();
    let proxy = ResponsesProxyFilter::from_config(&serde_yaml::Value::Null).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let request_body = serde_json::json!({
        "model": "gpt-4.1",
        "input": "search rust",
        "tools": [{"type": "web_search"}],
    });
    ctx.extensions.insert(ResponsesState::from_request_body(request_body));

    // Response phase: the model emits a web_search_call; agentic_loop extracts it.
    let response_body = serde_json::json!({
        "id": "resp_1",
        "object": "response",
        "model": "gpt-4.1",
        "output": [{
            "type": "web_search_call",
            "id": "ws_e2e_1",
            "status": "completed",
            "action": {"type": "search", "query": "rust language"}
        }]
    });
    let mut resp = Some(Bytes::from(serde_json::to_vec(&response_body).unwrap()));
    let action = agentic_loop.on_response_body(&mut ctx, &mut resp, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "agentic_loop should signal loop"
    );

    // Re-entry request phase: web_search executes the search and bridges results,
    // then the proxy rebuilds the outbound body from continuation state.
    let action = web_search.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "web_search dispatch should continue"
    );
    let mut body = Some(Bytes::from(br#"{"model":"gpt-4.1","input":"search rust"}"#.to_vec()));
    // The proxy rebuilds the outbound body in the selected-upstream body phase
    // (it translates after upstream selection), not in on_request_body.
    let action = proxy
        .on_selected_upstream_request_body(&mut ctx, &mut body)
        .await
        .unwrap();
    assert!(
        matches!(action, SelectedUpstreamBodyOutcome::Continue),
        "proxy body rebuild should continue"
    );

    let serialized: Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
    let input = serialized["input"]
        .as_array()
        .expect("rebuilt body should carry an input array");
    assert!(
        input
            .iter()
            .all(|m| m.get("type").and_then(Value::as_str) != Some("web_search_call")),
        "#808: backend input must not contain hosted web_search_call items: {input:?}"
    );
    assert!(
        input
            .iter()
            .any(|m| m.get("type").and_then(Value::as_str) == Some("function_call_output")),
        "backend input should carry search results via function_call_output: {input:?}"
    );
}

// -----------------------------------------------------------------------------
// Output formatting tests
// -----------------------------------------------------------------------------

#[test]
fn build_output_item_completed_with_sources_included() {
    let item = build_output_item(
        "ws_123",
        "completed",
        serde_json::json!({"type": "search", "query": "test query"}),
        &[],
        true,
    );
    assert_eq!(item["type"], "web_search_call");
    assert_eq!(item["id"], "ws_123");
    assert_eq!(item["status"], "completed");
    assert_eq!(item["action"]["type"], "search");
    assert_eq!(item["action"]["query"], "test query");
    let sources = item["action"]["sources"].as_array().unwrap();
    assert!(sources.is_empty(), "no sources when results empty");
}

#[test]
fn build_output_item_omits_sources_when_not_included() {
    let results = vec![SearchResult {
        title: "Rust Lang".into(),
        url: "https://rust-lang.org".into(),
        snippet: "Systems".into(),
    }];
    let item = build_output_item(
        "ws_123",
        "completed",
        serde_json::json!({"type": "search", "query": "test query"}),
        &results,
        false,
    );
    assert_eq!(item["action"]["type"], "search");
    assert_eq!(item["action"]["query"], "test query");
    assert!(
        item["action"].get("sources").is_none(),
        "sources omitted when include_sources is false"
    );
}

#[test]
fn build_output_item_with_results() {
    let results = vec![
        SearchResult {
            title: "Rust Lang".into(),
            url: "https://rust-lang.org".into(),
            snippet: "Systems".into(),
        },
        SearchResult {
            title: "Crates.io".into(),
            url: "https://crates.io".into(),
            snippet: "Packages".into(),
        },
    ];
    let item = build_output_item(
        "ws_123",
        "completed",
        serde_json::json!({"type": "search", "query": "search query"}),
        &results,
        true,
    );
    assert!(item.get("sources").is_none(), "no top-level sources");
    let sources = item["action"]["sources"].as_array().unwrap();
    assert_eq!(sources.len(), 2);
    assert_eq!(sources[0]["type"], "url");
    assert_eq!(sources[0]["url"], "https://rust-lang.org");
    assert!(sources[0].get("title").is_none(), "title excluded from url source");
    assert_eq!(sources[1]["type"], "url");
    assert_eq!(sources[1]["url"], "https://crates.io");
}

#[test]
fn build_tool_result_messages_empty() {
    let [call, output] = build_tool_result_messages(
        "ws_123",
        &serde_json::json!({"type": "search", "query": "rust"}),
        &[],
        None,
    );
    assert_eq!(
        call["type"], "function_call",
        "continuation bridge is a backend-valid function_call/function_call_output pair, never a hosted web_search_call"
    );
    assert_eq!(call["call_id"], "ws_123");
    assert_eq!(call["name"], "web_search");
    assert_eq!(call["arguments"], r#"{"query":"rust"}"#);
    assert_eq!(call["status"], "completed");
    assert_eq!(output["type"], "function_call_output");
    assert_eq!(output["call_id"], "ws_123");
    assert_eq!(output["output"], "No search results found.");
}

#[test]
fn build_tool_result_messages_with_results() {
    let results = vec![SearchResult {
        title: "Example".into(),
        url: "https://example.com".into(),
        snippet: "A description".into(),
    }];
    let [call, output] = build_tool_result_messages(
        "ws_123",
        &serde_json::json!({"type": "search", "query": "example query"}),
        &results,
        None,
    );
    assert_eq!(call["type"], "function_call");
    assert_eq!(call["arguments"], r#"{"query":"example query"}"#);
    assert_eq!(output["type"], "function_call_output");
    assert_eq!(output["call_id"], "ws_123");
    let text = output["output"].as_str().unwrap();
    assert!(text.contains("[1] Example"));
    assert!(text.contains("https://example.com"));
    assert!(text.contains("A description"));
}

// -----------------------------------------------------------------------------
// Bridge call_id bounding (issue #808)
// -----------------------------------------------------------------------------

#[test]
fn bridge_call_id_is_bounded_for_unbounded_source_id() {
    // OpenAI web-search ids have no maximum length, but a synthetic function
    // call_id must stay within the OpenResponses 64-char limit.
    let long_source = format!("ws_{}", "a".repeat(4096));
    let id = bridge_call_id(&long_source, &["rust language"], 0);
    assert!(
        id.len() <= 64,
        "bridge call_id must be <= 64 chars for an unbounded source id, got {}: {id}",
        id.len()
    );
}

#[test]
fn bridge_call_id_is_deterministic() {
    assert_eq!(
        bridge_call_id("ws_1", &["rust"], 0),
        bridge_call_id("ws_1", &["rust"], 0),
        "identical inputs must yield the same bridge call_id"
    );
}

#[test]
fn bridge_call_id_covers_every_query() {
    // A multi-query call hashes all of its queries, so two calls agreeing on
    // the first query but differing later still get distinct identities.
    assert_ne!(
        bridge_call_id("ws_1", &["rust", "cargo"], 0),
        bridge_call_id("ws_1", &["rust", "rustup"], 0),
        "a differing trailing query must change the bridge call_id"
    );
    assert_ne!(
        bridge_call_id("ws_1", &["ab", "c"], 0),
        bridge_call_id("ws_1", &["a", "bc"], 0),
        "query boundaries must not be lost to concatenation"
    );
}

#[test]
fn bridge_call_id_is_unique_for_duplicate_source_ids() {
    // Two calls in one turn sharing a source id must not collide, or their
    // function_call_output pairs would be ambiguous.
    assert_ne!(
        bridge_call_id("ws_dup", &["rust"], 0),
        bridge_call_id("ws_dup", &["rust"], 1),
        "duplicate source ids must produce distinct bridge call_ids per index"
    );
}

#[test]
fn bridge_call_id_is_unique_for_absent_source_ids() {
    // Absent ids collapse to the "ws_unknown" fallback; the call index still
    // disambiguates each bridge.
    assert_ne!(
        bridge_call_id("ws_unknown", &["rust"], 0),
        bridge_call_id("ws_unknown", &["rust"], 1),
        "absent source ids must still produce distinct bridge call_ids per index"
    );
}

#[test]
fn build_tool_result_messages_failed_carry_bounded_notice() {
    let [call, output] = build_tool_result_messages(
        "ws_123",
        &serde_json::json!({"type": "search", "query": "rust"}),
        &[],
        Some(SEARCH_UNAVAILABLE),
    );
    assert_eq!(
        call["type"], "function_call",
        "failure bridge is a backend-valid function_call/function_call_output pair, never a hosted web_search_call"
    );
    assert_eq!(call["call_id"], "ws_123");
    assert_eq!(call["name"], "web_search");
    assert_eq!(call["arguments"], r#"{"query":"rust"}"#);
    assert_eq!(call["status"], "completed");
    assert_eq!(output["type"], "function_call_output");
    assert_eq!(output["call_id"], "ws_123");
    assert_eq!(
        output["output"], "Web search unavailable.",
        "failed tool result must feed the model the bounded notice"
    );
}

#[test]
fn build_tool_result_messages_incomplete_reports_not_performed() {
    // A non-dispatched call (over-budget or missing query) must not be
    // misrepresented to the model as a completed search with no results.
    let [call, output] = build_tool_result_messages(
        "ws_123",
        &serde_json::json!({"type": "search", "query": "rust"}),
        &[],
        Some(NOT_PERFORMED_OUTPUT),
    );
    assert_eq!(call["type"], "function_call");
    assert_eq!(call["call_id"], "ws_123");
    assert_eq!(output["type"], "function_call_output");
    assert_eq!(output["output"], "Web search not performed.");
}

#[test]
fn format_search_results_multiple() {
    let results = vec![
        SearchResult {
            title: "First".into(),
            url: "https://first.com".into(),
            snippet: "First result".into(),
        },
        SearchResult {
            title: "Second".into(),
            url: "https://second.com".into(),
            snippet: "Second result".into(),
        },
    ];
    let formatted = format_search_results(&results);
    assert!(formatted.contains("[1] First"));
    assert!(formatted.contains("[2] Second"));
    assert!(formatted.contains("\n\n"), "results should be separated by blank line");
}

// -----------------------------------------------------------------------------
// Call budget: max_tool_calls and the server-side per-continuation cap
// -----------------------------------------------------------------------------

/// Brave mock that serves every connection and counts dispatched requests.
fn spawn_counting_brave_mock(listener: std::net::TcpListener) -> Arc<std::sync::atomic::AtomicUsize> {
    spawn_counting_body_mock(listener, brave_ok_body())
}

/// Counting mock that answers every connection with the same `body`.
fn spawn_counting_body_mock(listener: std::net::TcpListener, body: String) -> Arc<std::sync::atomic::AtomicUsize> {
    use std::{
        io::{Read as _, Write as _},
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };
    let counter = Arc::new(AtomicUsize::new(0));
    let thread_counter = Arc::clone(&counter);
    std::thread::spawn(move || {
        while let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0_u8; 4096];
            let _n = stream.read(&mut buf).unwrap_or(0);
            thread_counter.fetch_add(1, Ordering::SeqCst);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _written = stream.write_all(response.as_bytes());
        }
    });
    counter
}

fn web_search_call(id: &str, query: &str) -> Value {
    serde_json::json!({
        "type": "web_search_call",
        "id": id,
        "action": {"type": "search", "query": query}
    })
}

/// Find the `function_call_output` bridged for `query` in a message list.
///
/// The backend-valid continuation is a `function_call`/`function_call_output`
/// pair keyed by a bounded hash id (issue #808), so the tool result is located
/// by the query carried in the `function_call` arguments rather than by the
/// unbounded public `web_search_call.id`.
fn find_bridge_output<'a>(
    messages: &'a crate::openai::responses::history::MessageHistory,
    query: &str,
) -> Option<&'a Value> {
    let needle = serde_json::json!({ "query": query }).to_string();
    let call_id = messages.iter().find_map(|m| {
        (m["type"] == "function_call" && m["arguments"] == needle)
            .then(|| m["call_id"].as_str())
            .flatten()
    })?;
    messages
        .iter()
        .find(|m| m["type"] == "function_call_output" && m["call_id"] == call_id)
}

#[test]
fn remaining_budget_keeps_large_max_tool_calls_uncapped() {
    let state =
        ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "x", "max_tool_calls": 1000}));
    assert_eq!(
        remaining_web_search_budget(&state),
        1000,
        "the tool-call budget is not intersected with the query fan-out cap"
    );
}

#[test]
fn remaining_budget_subtracts_prior_model_calls() {
    let mut state =
        ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "x", "max_tool_calls": 5}));
    assert_eq!(remaining_web_search_budget(&state), 5);
    state.accumulated_output = vec![
        serde_json::json!({"type":"web_search_call", "id":"ws_1", "status":"completed"}),
        serde_json::json!({"type":"web_search_call", "id":"ws_2", "status":"failed"}),
    ];
    assert_eq!(
        remaining_web_search_budget(&state),
        3,
        "prior model calls reduce the remaining client allowance regardless of execution status"
    );
}

#[test]
fn remaining_budget_saturates_when_exhausted() {
    let mut state =
        ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "x", "max_tool_calls": 2}));
    state.accumulated_output = (0..5)
        .map(|index| serde_json::json!({"type":"web_search_call", "id":format!("ws_{index}"), "status":"completed"}))
        .collect();
    assert_eq!(
        remaining_web_search_budget(&state),
        0,
        "an over-budget count saturates to zero remaining searches"
    );
}

#[test]
fn remaining_budget_subtracts_non_web_builtin_calls() {
    // `max_tool_calls` is shared across built-in tools: a completed file search
    // consumes the single-call budget, leaving nothing for a pending web search.
    let mut state =
        ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "x", "max_tool_calls": 1}));
    state.accumulated_output = vec![serde_json::json!({
        "type": "file_search_call",
        "id": "fs_1",
        "status": "completed",
    })];
    assert_eq!(
        remaining_web_search_budget(&state),
        0,
        "a completed file search must exhaust the shared max_tool_calls budget"
    );
}

#[test]
fn remaining_budget_counts_web_and_non_web_builtin_together() {
    // Two web-search model calls and a completed file search all draw down the
    // same shared allowance.
    let mut state =
        ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "x", "max_tool_calls": 5}));
    state.accumulated_output = vec![
        serde_json::json!({"type": "file_search_call", "id": "fs_1", "status": "completed"}),
        serde_json::json!({"type": "web_search_call", "id": "ws_1", "status": "completed"}),
        serde_json::json!({"type": "web_search_call", "id": "ws_2", "status": "failed"}),
        // A non-built-in item (a message) must not consume budget.
        serde_json::json!({"type": "message", "id": "msg_1"}),
    ];
    assert_eq!(
        remaining_web_search_budget(&state),
        2,
        "5 - (2 web calls + 1 file search) = 2"
    );
}

#[test]
fn remaining_budget_counts_moved_out_file_search_calls() {
    // A completed file search from a prior round is folded into the shared
    // `accumulated_output` accumulator before the next iterative round. It must
    // still exhaust the shared `max_tool_calls` budget, or a later web search
    // would overshoot the cap.
    let mut state =
        ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "x", "max_tool_calls": 1}));
    state.accumulated_output = vec![serde_json::json!({
        "type": "file_search_call",
        "id": "fs_moved",
        "status": "completed",
    })];
    assert_eq!(
        remaining_web_search_budget(&state),
        0,
        "a prior-round completed file search must exhaust the shared max_tool_calls budget"
    );
}

#[test]
fn remaining_budget_ignores_pending_file_search_calls() {
    // A file-search call that is still `searching`/`in_progress` has not yet
    // been admitted by its local dispatcher, so this prior-call helper must not
    // draw it down before ordered current-round admission evaluates it.
    let mut state =
        ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "x", "max_tool_calls": 1}));
    state.accumulated_output = vec![serde_json::json!({
        "type": "file_search_call",
        "id": "fs_pending",
        "status": "searching",
    })];
    assert_eq!(
        remaining_web_search_budget(&state),
        1,
        "a pending file search must not exhaust the shared max_tool_calls budget"
    );
}

#[tokio::test]
async fn on_request_body_honors_client_max_tool_calls() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let count = spawn_counting_brave_mock(listener);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test", "max_tool_calls": 1});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output(
        "web_search_call",
        vec![web_search_call("ws_a", "first"), web_search_call("ws_b", "second")],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    assert_eq!(
        count.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "only one provider request should be dispatched under max_tool_calls=1"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.web_search_calls_executed, 1, "one search recorded as executed");
    assert!(
        state.web_search_calls.is_empty(),
        "pending calls cleared after execution"
    );
    assert_eq!(state.accumulated_output.len(), 2, "both calls produce an output item");
    assert_eq!(state.accumulated_output[0]["id"], "ws_a");
    assert_eq!(state.accumulated_output[0]["status"], "completed");
    assert_eq!(state.accumulated_output[1]["id"], "ws_b");
    assert_eq!(
        state.accumulated_output[1]["status"], "failed",
        "the ordered admission pass rejects the over-budget call"
    );
    assert_eq!(
        state.accumulated_output[1]["action"]["query"], "second",
        "the declined query is preserved in the failed item"
    );

    assert!(state.deferred_tool_limit_completion);
    // The model-facing bridge and durable history report the tool-call limit
    // without presenting the rejected call as a completed empty search.
    let bridge = find_bridge_output(&state.messages, "second").expect("ws_b bridge present");
    assert_eq!(
        bridge["output"], TOOL_LIMIT_OUTPUT,
        "the over-budget bridge must report the ordered admission rejection"
    );
    let persisted = find_bridge_output(&state.persisted_messages, "second").expect("ws_b persisted");
    assert_eq!(
        persisted["output"], TOOL_LIMIT_OUTPUT,
        "durable history must report the ordered admission rejection"
    );
    // The dispatched call remains a truthful bridge carrying real results.
    let dispatched = find_bridge_output(&state.messages, "first").expect("ws_a bridge present");
    assert_ne!(
        dispatched["output"], TOOL_LIMIT_OUTPUT,
        "the dispatched call must carry a real search outcome"
    );
    assert!(
        dispatched["output"].as_str().unwrap().contains("Rust Lang"),
        "the dispatched bridge carries the provider results"
    );
}

#[tokio::test]
async fn on_request_body_budget_spans_iterations() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let count = spawn_counting_brave_mock(listener);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test", "max_tool_calls": 2});
    let mut state = ResponsesState::from_request_body(body);
    // Simulate one admitted search in a prior IRR iteration.
    state.web_search_calls_executed = 1;
    let current = vec![web_search_call("ws_c", "third"), web_search_call("ws_d", "fourth")];
    state.current_round_output_start = Some(1);
    state.accumulated_output = vec![
        serde_json::json!({"type":"web_search_call", "id":"ws_prior", "status":"completed"}),
        current[0].clone(),
        current[1].clone(),
    ];
    state.response_object = serde_json::json!({"output": current});
    state.select_test_output("web_search_call", state.output_items().to_vec());
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    assert_eq!(
        count.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "only the single remaining budget slot is dispatched this round"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.web_search_calls_executed, 2,
        "cumulative executions reach but do not exceed the client budget"
    );
    assert_eq!(state.accumulated_output[1]["status"], "completed");
    assert_eq!(state.accumulated_output[2]["status"], "failed");
}

#[tokio::test]
async fn incomplete_prior_call_still_exhausts_later_round_budget() {
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let next = web_search_call("ws_reentry", "must not run");
    let mut state =
        ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "test", "max_tool_calls": 1}));
    state.current_round_output_start = Some(1);
    state.accumulated_output = vec![
        serde_json::json!({
            "type": "web_search_call",
            "id": "ws_malformed",
            "status": "failed",
            "action": {"type": "search", "query": ""},
        }),
        next.clone(),
    ];
    state.response_object = serde_json::json!({"output": [next.clone()]});
    state.select_test_output("web_search_call", vec![next]);
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.web_search_calls_executed, 0, "no provider request was admitted");
    assert_eq!(state.accumulated_output[1]["status"], "failed");
    assert!(
        state.deferred_tool_limit_completion,
        "the owner must terminate after ordered budget exhaustion"
    );
}

#[tokio::test]
async fn on_request_body_exhausted_budget_dispatches_nothing() {
    // Budget is already spent, so no live provider is contacted.
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test", "max_tool_calls": 2});
    let mut state = ResponsesState::from_request_body(body);
    state.web_search_calls_executed = 2;
    let current = web_search_call("ws_e", "fifth");
    state.current_round_output_start = Some(2);
    state.accumulated_output = vec![
        serde_json::json!({"type":"web_search_call", "id":"ws_prior_1", "status":"completed"}),
        serde_json::json!({"type":"web_search_call", "id":"ws_prior_2", "status":"completed"}),
        current.clone(),
    ];
    state.response_object = serde_json::json!({"output":[current.clone()]});
    state.select_test_output("web_search_call", vec![current]);
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.web_search_calls_executed, 2, "no further searches executed");
    assert!(state.web_search_calls.is_empty());
    assert_eq!(state.accumulated_output.len(), 3);
    assert_eq!(state.accumulated_output[2]["status"], "failed");
    assert_eq!(state.accumulated_output[2]["action"]["query"], "fifth");
}

#[tokio::test]
async fn on_request_body_without_max_tool_calls_dispatches_all_under_cap() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let count = spawn_counting_brave_mock(listener);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output(
        "web_search_call",
        vec![web_search_call("ws_f", "a"), web_search_call("ws_g", "b")],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    assert_eq!(
        count.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "both searches dispatch when the client omits max_tool_calls and the count is under the server cap"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.web_search_calls_executed, 2);
    assert!(
        state
            .accumulated_output
            .iter()
            .all(|item| item["status"] == "completed"),
        "all searches completed under the server cap"
    );
}

#[tokio::test]
async fn stale_web_selection_cannot_replace_another_search_output() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let count = spawn_counting_brave_mock(listener);
    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut state = ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "test"}));
    state.select_test_output(
        "web_search_call",
        vec![
            web_search_call("ws_stale", "must stay untouched"),
            web_search_call("ws_valid", "execute"),
        ],
    );
    state.accumulated_output[0]["id"] = serde_json::json!("ws_replaced");
    let replaced = state.accumulated_output[0].clone();
    assert_eq!(state.selected_web_search_calls().len(), 1);
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));
    assert_eq!(count.load(std::sync::atomic::Ordering::SeqCst), 1);

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.accumulated_output.len(), 2);
    assert_eq!(state.accumulated_output[0], replaced);
    assert_eq!(state.accumulated_output[1]["id"], "ws_valid");
    assert_eq!(state.accumulated_output[1]["status"], "completed");
    assert!(find_bridge_output(&state.messages, "execute").is_some());
    assert!(find_bridge_output(&state.messages, "must stay untouched").is_none());
}

#[tokio::test]
async fn missing_required_credential_records_security_failure() {
    // Filter requires the caller's per-user "brave" slot; ctx has NO credentials.
    let yaml: serde_yaml::Value =
        serde_yaml::from_str("provider: brave\napi_key:\n  value: fallback-key\nuser_credential: brave").unwrap();
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    ctx.extensions.insert({
        let mut state = ResponsesState {
            ..ResponsesState::default()
        };
        state.select_test_output(
            "web_search_call",
            vec![serde_json::json!({
                "id": "ws_1",
                "action": {"type": "search", "query": "hello"}
            })],
        );
        state
    });

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    let failure = state.security_failure.as_ref().expect("security failure recorded");
    assert_eq!(failure.status, 401);
    assert_eq!(failure.code, "missing_callout_context");
    assert_eq!(state.web_search_calls_executed, 0, "no provider request dispatched");
}

// -----------------------------------------------------------------------------
// Round-0 credential preflight
//
// On the initial client request (no web_search_calls yet) the filter must fail
// closed with a 401 BEFORE any inference round when a hosted web-search tool is
// declared, could run under the effective `tool_choice`, and the required
// per-user credential is absent. Under terminal streaming the re-entry check
// fires only after HTTP 200 has committed, so the preflight is the only place a
// truthful 401 can be returned for a streaming request.
// -----------------------------------------------------------------------------

/// Build a web-search filter that requires the caller's per-user "brave" slot.
fn scoped_web_search_filter() -> Box<dyn HttpFilter> {
    let yaml: serde_yaml::Value =
        serde_yaml::from_str("provider: brave\napi_key:\n  value: fallback-key\nuser_credential: brave").unwrap();
    WebSearchDispatchFilter::from_config(&yaml).unwrap()
}

/// Run `on_request_body` for a fresh initial request built from `body`, with no
/// pending `web_search_calls`, returning the resulting action.
async fn run_initial_request(filter: &dyn HttpFilter, body: Value) -> FilterAction {
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    ctx.extensions.insert(ResponsesState::from_request_body(body));
    filter.on_request_body(&mut ctx, &mut None, true).await.unwrap()
}

#[tokio::test]
async fn initial_streaming_request_missing_credential_rejects_before_first_round() {
    // A fresh streaming request that declares web_search but omits the required
    // per-user credential must be rejected with a 401 before any round runs; the
    // re-entry check is unreachable once the stream has committed HTTP 200.
    let filter = scoped_web_search_filter();
    let action = run_initial_request(
        filter.as_ref(),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "search for cats",
            "stream": true,
            "tools": [{"type": "web_search"}]
        }),
    )
    .await;

    let FilterAction::Reject(rejection) = action else {
        panic!("expected a fail-closed rejection, got {action:?}");
    };
    assert_eq!(
        rejection.status, 401,
        "missing per-user credential must fail closed with 401"
    );
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(
        body["error"]["code"], "missing_callout_context",
        "rejection must carry the missing_callout_context code"
    );
    assert!(
        body["error"]["message"].as_str().unwrap().contains("brave"),
        "rejection message should name the missing slot"
    );
}

#[tokio::test]
async fn initial_request_with_populated_credential_passes_preflight() {
    // The credential is present, so the preflight succeeds; with no pending
    // web_search_calls the filter simply continues without rejecting.
    let filter = scoped_web_search_filter();
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut creds = crate::CalloutCredentials::new();
    creds.insert("brave".to_owned(), secrecy::SecretString::from("tok-xyz"));
    ctx.extensions.insert(creds);
    ctx.extensions
        .insert(ResponsesState::from_request_body(serde_json::json!({
            "model": "gpt-4o",
            "input": "search for cats",
            "stream": true,
            "tools": [{"type": "web_search"}]
        })));

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a populated credential must pass the preflight, got {action:?}"
    );
}

#[tokio::test]
async fn initial_request_tool_choice_none_skips_preflight() {
    // `tool_choice: "none"` forbids all tools, so web search cannot run and no
    // credential is required even though the tool is declared.
    let filter = scoped_web_search_filter();
    let action = run_initial_request(
        filter.as_ref(),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "hello",
            "tool_choice": "none",
            "tools": [{"type": "web_search"}]
        }),
    )
    .await;
    assert!(
        matches!(action, FilterAction::Continue),
        "tool_choice=none disables web search, so no credential preflight applies, got {action:?}"
    );
}

#[tokio::test]
async fn initial_request_tool_choice_forces_other_tool_skips_preflight() {
    // Forcing a non-web-search tool means web search cannot run this turn.
    let filter = scoped_web_search_filter();
    let action = run_initial_request(
        filter.as_ref(),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "hello",
            "tool_choice": {"type": "function", "name": "get_weather"},
            "tools": [{"type": "web_search"}, {"type": "function", "name": "get_weather"}]
        }),
    )
    .await;
    assert!(
        matches!(action, FilterAction::Continue),
        "forcing a different tool skips the web-search credential preflight, got {action:?}"
    );
}

#[tokio::test]
async fn initial_request_without_web_search_tool_skips_preflight() {
    // No hosted web-search tool is declared, so the preflight never applies.
    let filter = scoped_web_search_filter();
    let action = run_initial_request(
        filter.as_ref(),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "hello",
            "tools": [{"type": "function", "name": "get_weather"}]
        }),
    )
    .await;
    assert!(
        matches!(action, FilterAction::Continue),
        "no declared web-search tool means no credential preflight, got {action:?}"
    );
}

#[tokio::test]
async fn initial_request_tool_choice_forces_web_search_rejects() {
    // An object `tool_choice` that forces the hosted web-search tool keeps it
    // eligible, so a missing credential still fails closed at round 0.
    let filter = scoped_web_search_filter();
    let action = run_initial_request(
        filter.as_ref(),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "search for cats",
            "tool_choice": {"type": "web_search"},
            "tools": [{"type": "web_search"}]
        }),
    )
    .await;
    let FilterAction::Reject(rejection) = action else {
        panic!("forcing web_search with a missing credential must reject, got {action:?}");
    };
    assert_eq!(rejection.status, 401, "forced web search without a credential must 401");
}

#[tokio::test]
async fn initial_request_allowing_a_continuation_tool_rejects_missing_credential() {
    // `allowed_tools` excludes web search but permits file_search. Its continuation
    // resets tool_choice to "auto" and retains the declared web-search tool, so web
    // search is reachable and its missing per-user credential must fail closed at
    // round 0 — the re-entry check fires only after streaming commits HTTP 200.
    let filter = scoped_web_search_filter();
    let action = run_initial_request(
        filter.as_ref(),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "search for cats",
            "stream": true,
            "tools": [{"type": "web_search"}],
            "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "file_search"}]},
        }),
    )
    .await;
    let FilterAction::Reject(rejection) = action else {
        panic!("a reachable web-search tool with a missing credential must reject, got {action:?}");
    };
    assert_eq!(
        rejection.status, 401,
        "reachable web search without a credential must 401"
    );
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "missing_callout_context");
}

// -----------------------------------------------------------------------------
// Round-0 user_location preflight (issue #1548)
// -----------------------------------------------------------------------------

/// Request body declaring a hosted web-search tool with the given `user_location`.
fn web_search_request_with_location(user_location: &Value) -> Value {
    serde_json::json!({
        "model": "gpt-4o",
        "input": "weather near me",
        "tools": [{"type": "web_search", "user_location": user_location}],
    })
}

#[tokio::test]
async fn preflight_rejects_location_field_the_provider_cannot_honor() {
    // Brave supports only `country`; a `city` it cannot forward must be rejected
    // explicitly rather than silently dropped (issue #1548).
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let action = run_initial_request(
        filter.as_ref(),
        web_search_request_with_location(&serde_json::json!({"type": "approximate", "city": "Paris"})),
    )
    .await;

    let FilterAction::Reject(rejection) = action else {
        panic!("an unsupported location field must be rejected, got {action:?}");
    };
    assert_eq!(rejection.status, 400, "unsupported location use must be a 400");
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "unsupported_parameter");
    assert!(
        body["error"]["message"].as_str().unwrap().contains("city"),
        "rejection message should name the unsupported field: {body}"
    );
}

#[tokio::test]
async fn preflight_rejects_country_for_a_provider_that_cannot_map_it() {
    // Tavily's `country` is a full-name enum the canonical ISO code cannot map to,
    // so even a country is unsupported and must be rejected rather than dropped.
    let yaml = make_filter_yaml("tavily", "tvly-test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let action = run_initial_request(
        filter.as_ref(),
        web_search_request_with_location(&serde_json::json!({"type": "approximate", "country": "FR"})),
    )
    .await;

    let FilterAction::Reject(rejection) = action else {
        panic!("a country Tavily cannot map must be rejected, got {action:?}");
    };
    assert_eq!(rejection.status, 400);
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_parameter");
    assert!(body["error"]["message"].as_str().unwrap().contains("country"));
}

#[tokio::test]
async fn preflight_allows_a_supported_country() {
    // Brave accepts an ISO country directly, so a country-only location passes the
    // preflight; with no pending calls the filter simply continues.
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let action = run_initial_request(
        filter.as_ref(),
        web_search_request_with_location(&serde_json::json!({"type": "approximate", "country": "FR"})),
    )
    .await;
    assert!(
        matches!(action, FilterAction::Continue),
        "a supported country must pass preflight, got {action:?}"
    );
}

#[tokio::test]
async fn preflight_ignores_null_and_empty_location_members() {
    // Null/empty members are canonical "unset" and must never trip the preflight,
    // even for a provider that honors no location field.
    let yaml = make_filter_yaml("tavily", "tvly-test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let action = run_initial_request(
        filter.as_ref(),
        web_search_request_with_location(&serde_json::json!({
            "type": "approximate",
            "country": null,
            "city": "",
        })),
    )
    .await;
    assert!(
        matches!(action, FilterAction::Continue),
        "null/empty members must not trip the preflight, got {action:?}"
    );
}

#[tokio::test]
async fn preflight_skips_when_no_user_location_is_declared() {
    // No `user_location` means nothing to translate or reject, even for Tavily.
    let filter = {
        let yaml = make_filter_yaml("tavily", "tvly-test-key");
        WebSearchDispatchFilter::from_config(&yaml).unwrap()
    };
    let action = run_initial_request(
        filter.as_ref(),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "hello",
            "tools": [{"type": "web_search"}],
        }),
    )
    .await;
    assert!(matches!(action, FilterAction::Continue), "got {action:?}");
}

#[tokio::test]
async fn preflight_skips_when_allowed_tools_excludes_web_search() {
    // `allowed_tools` constrains the callable set: when it names only a client
    // function, web search cannot run this turn, so an unsupported location on the
    // (ineligible) web-search tool must not trigger a rejection (issue #1548).
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let action = run_initial_request(
        filter.as_ref(),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "weather near me",
            "tools": [{"type": "web_search", "user_location": {"type": "approximate", "city": "Paris"}}],
            "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "lookup"}]},
        }),
    )
    .await;
    assert!(
        matches!(action, FilterAction::Continue),
        "an excluded web-search tool must not be rejected for its location, got {action:?}"
    );
}

#[tokio::test]
async fn preflight_rejects_when_allowed_tools_includes_web_search() {
    // When `allowed_tools` does name web search, an unsupported location on it must
    // still be rejected, matching the default-eligible behavior.
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let action = run_initial_request(
        filter.as_ref(),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "weather near me",
            "tools": [{"type": "web_search", "user_location": {"type": "approximate", "city": "Paris"}}],
            "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "web_search"}]},
        }),
    )
    .await;
    let FilterAction::Reject(rejection) = action else {
        panic!("an allowed web-search tool with an unsupported location must reject, got {action:?}");
    };
    assert_eq!(rejection.status, 400);
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_parameter");
    assert!(body["error"]["message"].as_str().unwrap().contains("city"));
}

#[tokio::test]
async fn preflight_rejects_when_allowed_tools_names_another_continuation_tool() {
    // `allowed_tools` excludes web search but permits file_search. A file-search
    // continuation resets tool_choice to "auto" and retains the declared web-search
    // tool, so web search becomes reachable and its unsupported location must be
    // rejected at round 0 rather than silently dropped later (issue #1548).
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let action = run_initial_request(
        filter.as_ref(),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "weather near me",
            "tools": [{"type": "web_search", "user_location": {"type": "approximate", "city": "Paris"}}],
            "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "file_search"}]},
        }),
    )
    .await;
    let FilterAction::Reject(rejection) = action else {
        panic!("a reachable web-search tool with an unsupported location must reject, got {action:?}");
    };
    assert_eq!(rejection.status, 400);
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_parameter");
    assert!(body["error"]["message"].as_str().unwrap().contains("city"));
}

#[tokio::test]
async fn preflight_rejects_when_tool_choice_forces_another_continuation_tool() {
    // Forcing file_search (not web search) still drives a continuation that re-opens
    // tool_choice, so a declared web-search tool is reachable and its unsupported
    // location must be rejected at round 0.
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let action = run_initial_request(
        filter.as_ref(),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "weather near me",
            "tools": [{"type": "web_search", "user_location": {"type": "approximate", "city": "Paris"}}],
            "tool_choice": {"type": "file_search"},
        }),
    )
    .await;
    let FilterAction::Reject(rejection) = action else {
        panic!("forcing a continuation tool must still preflight web search, got {action:?}");
    };
    assert_eq!(rejection.status, 400);
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_parameter");
}

#[tokio::test]
async fn preflight_rejects_a_country_the_provider_cannot_represent() {
    // Brave carries the country in the `X-Loc-Country` header. A value with a
    // control character passes the field-support check but cannot be encoded, so it
    // must be rejected here rather than silently dropped at dispatch (issue #1548).
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let action = run_initial_request(
        filter.as_ref(),
        web_search_request_with_location(&serde_json::json!({"type": "approximate", "country": "FR\n"})),
    )
    .await;
    let FilterAction::Reject(rejection) = action else {
        panic!("an unrepresentable country must be rejected, got {action:?}");
    };
    assert_eq!(rejection.status, 400);
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_value");
    assert!(
        body["error"]["message"].as_str().unwrap().contains("country"),
        "rejection message should name the offending field: {body}"
    );
}

#[tokio::test]
async fn preflight_checks_only_the_selected_web_search_tool() {
    // Only the last web-search tool is used, as on hosted OpenAI, so location
    // fields on an earlier tool are neither honored nor rejected.
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    for dropped in [
        serde_json::json!({"type": "approximate", "city": "Paris"}),
        serde_json::json!({"type": "approximate", "country": "FR\n"}),
    ] {
        let request = serde_json::json!({
            "model": "gpt-4o",
            "input": "weather near me",
            "tools": [
                {"type": "web_search", "user_location": dropped},
                {"type": "web_search_preview", "user_location": {"type": "approximate", "country": "FR"}},
            ],
        });
        let action = run_initial_request(filter.as_ref(), request).await;
        assert!(
            matches!(action, FilterAction::Continue),
            "a dropped tool's location must not be validated: {dropped} -> {action:?}"
        );
    }

    let request = serde_json::json!({
        "model": "gpt-4o",
        "input": "weather near me",
        "tools": [
            {"type": "web_search"},
            {"type": "web_search_preview", "user_location": {"type": "approximate", "city": "Paris"}},
        ],
    });
    let action = run_initial_request(filter.as_ref(), request).await;
    let FilterAction::Reject(rejection) = action else {
        panic!("an unsupported field on the selected tool must be rejected, got {action:?}");
    };
    assert_eq!(rejection.status, 400);
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_parameter");
    assert!(body["error"]["message"].as_str().unwrap().contains("city"));
}

#[tokio::test]
async fn preflight_allows_web_search_tools_with_different_countries() {
    // Different countries do not conflict: dispatch forwards the last tool's.
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let request = serde_json::json!({
        "model": "gpt-4o",
        "input": "weather near me",
        "tools": [
            {"type": "web_search", "user_location": {"type": "approximate", "country": "FR"}},
            {"type": "web_search_preview", "user_location": {"type": "approximate", "country": "DE"}},
        ],
    });
    let action = run_initial_request(filter.as_ref(), request).await;
    assert!(
        matches!(action, FilterAction::Continue),
        "different countries across tools must pass preflight, got {action:?}"
    );
}

#[test]
fn country_pick_uses_the_last_web_search_tool() {
    let fr = serde_json::json!({"type": "web_search", "user_location": {"type": "approximate", "country": "FR"}});
    let de =
        serde_json::json!({"type": "web_search_preview", "user_location": {"type": "approximate", "country": "DE"}});
    let omitted = serde_json::json!({"type": "web_search_preview"});
    let null = serde_json::json!({"type": "web_search_preview", "user_location": null});
    let null_country =
        serde_json::json!({"type": "web_search_preview", "user_location": {"type": "approximate", "country": null}});
    let no_fields = serde_json::json!({"type": "web_search_preview", "user_location": {"type": "approximate"}});
    let function = serde_json::json!({"type": "function", "name": "lookup", "parameters": {}});
    let cases: [(Vec<&Value>, Option<&str>); 13] = [
        (vec![&fr], Some("FR")),
        (vec![&omitted], Some("US")),
        (vec![&null], Some("US")),
        (vec![&null_country], None),
        (vec![&no_fields], None),
        (vec![&null, &fr], Some("FR")),
        (vec![&null_country, &fr], Some("FR")),
        (vec![&fr, &null], Some("US")),
        (vec![&fr, &omitted], Some("US")),
        (vec![&fr, &null_country], None),
        (vec![&fr, &de], Some("DE")),
        (vec![&de, &fr, &function], Some("FR")),
        (vec![&function], None),
    ];
    for (tools, expected) in cases {
        let state = ResponsesState::from_request_body(serde_json::json!({
            "model": "gpt-4o",
            "input": "weather near me",
            "tools": tools,
        }));
        assert_eq!(
            web_search_country_from_state(&state),
            expected,
            "tools: {}",
            serde_json::to_string(&tools).unwrap()
        );
    }
}

#[test]
fn tool_choice_does_not_change_the_selected_web_search_tool() {
    // Hosted OpenAI keeps the last web-search tool even when `tool_choice`
    // names the type of an earlier one.
    let state = ResponsesState::from_request_body(serde_json::json!({
        "model": "gpt-4o",
        "input": "weather near me",
        "tools": [
            {"type": "web_search_preview", "user_location": {"type": "approximate", "country": "FR"},
             "search_context_size": "high"},
            {"type": "web_search", "user_location": {"type": "approximate", "country": "DE"},
             "search_context_size": "low"},
        ],
        "tool_choice": {"type": "web_search_preview"},
    }));
    assert_eq!(web_search_country_from_state(&state), Some("DE"));
    assert_eq!(web_search_context_size_from_state(&state), Some("low"));
}

#[test]
fn context_size_comes_only_from_the_selected_web_search_tool() {
    let state = ResponsesState::from_request_body(serde_json::json!({
        "model": "gpt-4o",
        "input": "search",
        "tools": [
            {"type": "web_search", "search_context_size": "high"},
            {"type": "web_search_preview"},
        ],
    }));
    assert_eq!(
        web_search_context_size_from_state(&state),
        None,
        "an earlier tool's search_context_size must not fill in for the selected tool"
    );
}

#[tokio::test]
async fn preflight_rejects_a_malformed_country_for_you_com() {
    // You.com carries the country in a JSON alpha-2 enum. A malformed value passes
    // the field-support check but is not a well-formed alpha-2 code, so it must be
    // rejected here rather than forwarded for You.com to 400 on (issue #1548).
    let yaml = make_filter_yaml("you", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let action = run_initial_request(
        filter.as_ref(),
        web_search_request_with_location(&serde_json::json!({"type": "approximate", "country": "France"})),
    )
    .await;
    let FilterAction::Reject(rejection) = action else {
        panic!("a malformed You.com country must be rejected, got {action:?}");
    };
    assert_eq!(rejection.status, 400);
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "invalid_value");
    assert!(body["error"]["message"].as_str().unwrap().contains("country"));
}

/// A declared `tool_search` with the given `execution`, plus a web-search tool
/// carrying an unsupported `city`, so the preflight decision turns only on whether the
/// `tool_search` declaration is server-executed.
fn web_search_with_declared_tool_search(execution: Option<&str>) -> Value {
    let mut tool_search = serde_json::json!({"type": "tool_search"});
    if let Some(mode) = execution {
        tool_search["execution"] = serde_json::json!(mode);
    }
    serde_json::json!({
        "model": "gpt-4o",
        "input": "weather near me",
        "tools": [
            {"type": "web_search", "user_location": {"type": "approximate", "city": "Paris"}},
            tool_search,
        ],
    })
}

#[tokio::test]
async fn preflight_rejects_when_tool_choice_forces_a_server_executed_discovery_tool() {
    // `tools` declares a server-executed `tool_search` (hosted MCP connector discovery);
    // `tool_choice` forces it with a bare selector. Its continuation re-opens tool_choice,
    // so the declared web-search tool is reachable and its unsupported location must be
    // rejected at round 0 — resolving `execution` from the declaration, not the selector
    // (issue #1548).
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let mut request = web_search_with_declared_tool_search(Some("server"));
    request["tool_choice"] = serde_json::json!({"type": "tool_search"});
    let action = run_initial_request(filter.as_ref(), request).await;
    let FilterAction::Reject(rejection) = action else {
        panic!("forcing the server discovery tool must still preflight web search, got {action:?}");
    };
    assert_eq!(rejection.status, 400);
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_parameter");
    assert!(body["error"]["message"].as_str().unwrap().contains("city"));
}

#[tokio::test]
async fn preflight_rejects_when_allowed_tools_names_a_server_executed_discovery_tool() {
    // `tools` declares a server-executed `tool_search`; `allowed_tools` names it with a
    // bare selector (no `execution`). The declaration is authoritative: its deferred
    // discovery continuation resets tool_choice to "auto" and retains the declared
    // web-search tool, so web search becomes reachable and its unsupported location must
    // be rejected at round 0 (issue #1548).
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let mut request = web_search_with_declared_tool_search(Some("server"));
    request["tool_choice"] = serde_json::json!({
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "tool_search"}],
    });
    let action = run_initial_request(filter.as_ref(), request).await;
    let FilterAction::Reject(rejection) = action else {
        panic!("a reachable web-search tool with an unsupported location must reject, got {action:?}");
    };
    assert_eq!(rejection.status, 400);
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_parameter");
    assert!(body["error"]["message"].as_str().unwrap().contains("city"));
}

#[tokio::test]
async fn preflight_rejects_from_declaration_even_when_selector_claims_client_execution() {
    // Adversarial: `tools` declares a server-executed `tool_search`, but the
    // `allowed_tools` selector carries `execution: "client"`. A selector only names the
    // tool by type; `execution` is a declaration property, so the server declaration
    // wins and web search is reachable — reject at round 0 (issue #1548).
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let mut request = web_search_with_declared_tool_search(Some("server"));
    request["tool_choice"] = serde_json::json!({
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "tool_search", "execution": "client"}],
    });
    let action = run_initial_request(filter.as_ref(), request).await;
    let FilterAction::Reject(rejection) = action else {
        panic!("a server-executed declaration must win over a client selector, got {action:?}");
    };
    assert_eq!(rejection.status, 400);
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_parameter");
    assert!(body["error"]["message"].as_str().unwrap().contains("city"));
}

#[tokio::test]
async fn preflight_skips_when_allowed_tools_names_a_default_client_discovery_tool() {
    // `tools` declares a bare `tool_search` (defaults to client execution); `allowed_tools`
    // names it. A client tool search returns its call to the API client without a
    // server-side continuation, so the excluded web-search tool stays unreachable and its
    // unsupported location must NOT be rejected (issue #1548 — a client round trip can
    // never enable web search this response).
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let mut request = web_search_with_declared_tool_search(None);
    request["tool_choice"] = serde_json::json!({
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "tool_search"}],
    });
    let action = run_initial_request(filter.as_ref(), request).await;
    assert!(
        matches!(action, FilterAction::Continue),
        "a client-executed tool search must leave web search unreachable, got {action:?}"
    );
}

#[tokio::test]
async fn preflight_skips_when_allowed_tools_names_an_explicit_client_discovery_tool() {
    // `tools` declares an explicit `execution: "client"` tool_search — unambiguously a
    // client round trip — so it cannot make the excluded web-search tool reachable and
    // its unsupported location must NOT be rejected (issue #1548).
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let mut request = web_search_with_declared_tool_search(Some("client"));
    request["tool_choice"] = serde_json::json!({
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "tool_search"}],
    });
    let action = run_initial_request(filter.as_ref(), request).await;
    assert!(
        matches!(action, FilterAction::Continue),
        "an explicit client-executed tool search must leave web search unreachable, got {action:?}"
    );
}

/// Run `on_request_body` for a fresh initial request carrying a caller-built
/// `ResponsesState` — e.g. one with a populated `mcp_tool_map`, as it would be after
/// `openai_mcp_connector` has rewritten MCP tools to functions.
#[cfg(feature = "openai-mcp-tools")]
async fn run_initial_request_with_state(filter: &dyn HttpFilter, state: ResponsesState) -> FilterAction {
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    ctx.extensions.insert(state);
    filter.on_request_body(&mut ctx, &mut None, true).await.unwrap()
}

#[cfg(feature = "openai-mcp-tools")]
#[tokio::test]
async fn preflight_rejects_when_allowed_tools_names_a_resolved_mcp_function() {
    // `openai_mcp_connector` rewrites an MCP selector to a plain `function` and
    // populates `mcp_tool_map`, so `allowed_tools` names only that function. Its MCP
    // continuation re-opens tool_choice and retains the declared web-search tool, so
    // web search is reachable and its unsupported location must be rejected at round 0
    // rather than silently dropped later (issue #1548).
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let mut state = ResponsesState::from_request_body(serde_json::json!({
        "model": "gpt-4o",
        "input": "weather near me",
        "tools": [
            {"type": "web_search", "user_location": {"type": "approximate", "city": "Paris"}},
            {"type": "function", "name": "docs__lookup", "parameters": {"type": "object"}},
        ],
        "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "docs__lookup"}]},
    }));
    state.mcp_tool_map.insert(
        ("docs".to_owned(), "lookup".to_owned()),
        serde_json::json!({"server_label": "docs", "tool_definition": {"name": "lookup"}}),
    );

    let action = run_initial_request_with_state(filter.as_ref(), state).await;
    let FilterAction::Reject(rejection) = action else {
        panic!("a resolved MCP function must keep web search eligible, got {action:?}");
    };
    assert_eq!(rejection.status, 400);
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_parameter");
    assert!(body["error"]["message"].as_str().unwrap().contains("city"));
}

#[cfg(feature = "openai-mcp-tools")]
#[tokio::test]
async fn preflight_skips_when_allowed_tools_names_a_non_mcp_function() {
    // With MCP tools resolved, an `allowed_tools` function whose name is NOT in
    // `mcp_tool_map` is a genuine client function: it returns to the client without a
    // server continuation, so web search stays unreachable and its unsupported
    // location must NOT be rejected (issue #1548 — preserves the client-function case).
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let mut state = ResponsesState::from_request_body(serde_json::json!({
        "model": "gpt-4o",
        "input": "weather near me",
        "tools": [
            {"type": "web_search", "user_location": {"type": "approximate", "city": "Paris"}},
            {"type": "function", "name": "client_lookup", "parameters": {"type": "object"}},
        ],
        "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "client_lookup"}]},
    }));
    // A resolved MCP tool exists, but it is not the one `allowed_tools` permits.
    state.mcp_tool_map.insert(
        ("docs".to_owned(), "lookup".to_owned()),
        serde_json::json!({"server_label": "docs", "tool_definition": {"name": "lookup"}}),
    );

    let action = run_initial_request_with_state(filter.as_ref(), state).await;
    assert!(
        matches!(action, FilterAction::Continue),
        "a non-MCP client function must leave web search unreachable, got {action:?}"
    );
}

// -----------------------------------------------------------------------------
// Query fan-out: one call, several queries
// -----------------------------------------------------------------------------

/// Build a pending call carrying the current multi-query `action.queries` form.
fn web_search_queries_call(id: &str, queries: &[&str]) -> Value {
    serde_json::json!({
        "type": "web_search_call",
        "id": id,
        "action": {"type": "search", "queries": queries}
    })
}

/// Find the `function_call_output` bridged for a multi-query call.
fn find_queries_bridge_output<'a>(
    messages: &'a crate::openai::responses::history::MessageHistory,
    queries: &[&str],
) -> Option<&'a Value> {
    let needle = serde_json::json!({ "queries": queries }).to_string();
    let call_id = messages.iter().find_map(|m| {
        (m["type"] == "function_call" && m["arguments"] == needle)
            .then(|| m["call_id"].as_str())
            .flatten()
    })?;
    messages
        .iter()
        .find(|m| m["type"] == "function_call_output" && m["call_id"] == call_id)
}

#[tokio::test]
async fn multi_query_call_costs_one_tool_call_unit() {
    // `max_tool_calls` counts logical built-in tool calls: a single
    // `web_search_call` carrying three queries fits in a budget of one, while
    // still issuing one provider request per query.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let count = spawn_counting_brave_mock(listener);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let queries = ["first", "second", "third"];
    let body = serde_json::json!({"model": "gpt-4o", "input": "test", "max_tool_calls": 1});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output("web_search_call", vec![web_search_queries_call("ws_multi", &queries)]);
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a multi-query call within the tool-call budget is dispatched, not short-circuited"
    );

    assert_eq!(
        count.load(std::sync::atomic::Ordering::SeqCst),
        3,
        "every query in the call reaches the provider"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.web_search_calls_executed, 1,
        "a multi-query call consumes exactly one tool-call unit"
    );
    assert_eq!(state.accumulated_output.len(), 1);
    assert_eq!(
        state.accumulated_output[0]["status"], "completed",
        "all queries dispatched, so the call is complete"
    );
    assert!(
        !state.deferred_tool_limit_completion,
        "a single call must not exhaust max_tool_calls: 1"
    );
    let bridge = find_queries_bridge_output(&state.messages, &queries).expect("multi-query bridge present");
    assert!(
        bridge["output"].as_str().unwrap().contains("Rust Lang"),
        "the bridge carries the gathered results"
    );
}

#[tokio::test]
async fn query_cap_bounds_the_whole_batch_and_keeps_partial_results() {
    // The fan-out cap is spent across the batch, not per call: the client omits
    // max_tool_calls, so this cap alone bounds the (paid) provider requests one
    // continuation may issue. A first call consumes nearly all of it, the next
    // call is clipped mid-way and keeps the results it did obtain — mirroring
    // the file-search clipped-fan-out rule — and the last call reaches the
    // provider not at all.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let count = spawn_counting_brave_mock(listener);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let owned: Vec<String> = (0..MAX_WEB_SEARCH_QUERIES_PER_CONTINUATION - 1)
        .map(|index| format!("q{index}"))
        .collect();
    let bulk: Vec<&str> = owned.iter().map(String::as_str).collect();
    let clipped = ["clipped in", "clipped out", "also clipped out"];
    let starved = ["never reached", "nor this one"];
    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output(
        "web_search_call",
        vec![
            web_search_queries_call("ws_bulk", &bulk),
            web_search_queries_call("ws_clipped", &clipped),
            web_search_queries_call("ws_starved", &starved),
        ],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a batch bounded by the fan-out cap still continues the request"
    );

    assert_eq!(
        count.load(std::sync::atomic::Ordering::SeqCst),
        MAX_WEB_SEARCH_QUERIES_PER_CONTINUATION,
        "the fan-out cap bounds the provider requests the whole batch may issue"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.web_search_calls_executed, 2,
        "only the calls that reached the provider count as dispatched tool calls"
    );
    assert_eq!(
        state.accumulated_output[0]["status"], "completed",
        "the first call fit inside the cap"
    );
    assert_eq!(
        state.accumulated_output[1]["status"], "failed",
        "a call whose queries were clipped is failed"
    );
    assert_eq!(
        state.accumulated_output[2]["status"], "failed",
        "a call left with no query allowance is failed"
    );
    for messages in [&state.messages, &state.persisted_messages] {
        let bridge = find_queries_bridge_output(messages, &clipped).expect("clipped bridge present");
        assert!(
            bridge["output"].as_str().unwrap().contains("Rust Lang"),
            "a clipped call bridges the results it did gather, not a not-performed notice"
        );
        let bridge = find_queries_bridge_output(messages, &starved).expect("starved bridge present");
        assert_eq!(
            bridge["output"], NOT_PERFORMED_OUTPUT,
            "an undispatched call must not fabricate results"
        );
    }
}

#[tokio::test]
async fn query_cap_boundary_keeps_zero_result_successes_truthful() {
    // Both sides of the fan-out cap, with every query answered by an empty
    // result set: a call that exactly fills the cap is dispatched whole and
    // reports the successful no-results search, while one query past the cap is
    // clipped and must still say the searches ran rather than claiming nothing
    // was performed.
    async fn dispatch(n_queries: usize) -> (usize, String, String) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let empty_body = serde_json::json!({"web": {"results": []}}).to_string();
        let count = spawn_counting_body_mock(listener, empty_body);

        let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
        let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

        let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let owned: Vec<String> = (0..n_queries).map(|index| format!("q{index}")).collect();
        let queries: Vec<&str> = owned.iter().map(String::as_str).collect();
        let mut state = ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "test"}));
        state.select_test_output(
            "web_search_call",
            vec![web_search_queries_call("ws_cap_boundary", &queries)],
        );
        ctx.extensions.insert(state);

        let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "dispatching {n_queries} queries must not short-circuit the request"
        );

        let state = ctx.extensions.get::<ResponsesState>().unwrap();
        let status = state.accumulated_output[0]["status"].as_str().unwrap().to_owned();
        let bridge = find_queries_bridge_output(&state.messages, &queries).expect("bridge present");
        let output = bridge["output"].as_str().unwrap().to_owned();
        (count.load(std::sync::atomic::Ordering::SeqCst), status, output)
    }

    let cap = MAX_WEB_SEARCH_QUERIES_PER_CONTINUATION;
    assert_eq!(
        dispatch(cap).await,
        (cap, "completed".to_owned(), NO_RESULTS_OUTPUT.to_owned()),
        "a call filling the cap exactly is dispatched whole, and empty result sets are successes"
    );
    assert_eq!(
        dispatch(cap + 1).await,
        (cap, "failed".to_owned(), PARTIAL_CLIPPED_OUTPUT.to_owned()),
        "one query past the cap clips the call, which still reached the provider {cap} times"
    );
}

#[tokio::test]
async fn provider_failure_after_success_keeps_partial_results() {
    // The first query succeeds and the second fails: the call keeps the results
    // it gathered and is reported incomplete rather than failed.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_search_responses(listener, vec![(200, brave_ok_body()), (503, String::new())]);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let queries = ["works", "breaks", "never dispatched"];
    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output("web_search_call", vec![web_search_queries_call("ws_partial", &queries)]);
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a provider failure must never reject the Response"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.web_search_calls_executed, 1);
    assert_eq!(
        state.accumulated_output[0]["status"], "failed",
        "a partially answered call uses the failed status"
    );
    let bridge = find_queries_bridge_output(&state.messages, &queries).expect("partial bridge present");
    assert!(
        bridge["output"].as_str().unwrap().contains("Rust Lang"),
        "results from the successful query survive the later failure"
    );
    assert_ne!(
        bridge["output"], "Web search unavailable.",
        "a call that gathered results must not report a bare unavailable notice"
    );
}

#[tokio::test]
async fn all_queries_failing_reports_failed_call() {
    // No query returned anything, so the call stays `failed` with the bounded
    // unavailable notice. The mock would answer a second callout successfully,
    // so any result content here proves the first failure did not stop the
    // fan-out and spend a further (paid) provider request.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_search_responses(listener, vec![(503, String::new()), (200, brave_ok_body())]);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let queries = ["breaks", "never dispatched"];
    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output(
        "web_search_call",
        vec![web_search_queries_call("ws_all_fail", &queries)],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a provider failure is reported to the model, not surfaced as a rejected request"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.accumulated_output[0]["status"], "failed",
        "a call that gathered nothing is failed, not incomplete"
    );
    let bridge = find_queries_bridge_output(&state.messages, &queries).expect("failed bridge present");
    assert_eq!(
        bridge["output"], "Web search unavailable.",
        "the first provider failure ends the call's fan-out"
    );
}

#[tokio::test]
async fn zero_result_success_before_failure_is_not_reported_as_failed() {
    // The first query succeeds with no rows and the second fails. Judging the
    // call by its empty result set alone would report it `failed` with the
    // unavailable notice, hiding the fact that a query did run and found
    // nothing.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let empty_body = serde_json::json!({"web": {"results": []}}).to_string();
    spawn_search_responses(listener, vec![(200, empty_body), (503, String::new())]);

    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);

    let queries = ["finds nothing", "breaks"];
    let body = serde_json::json!({"model": "gpt-4o", "input": "test"});
    let mut state = ResponsesState::from_request_body(body);
    state.select_test_output(
        "web_search_call",
        vec![web_search_queries_call("ws_zero_then_fail", &queries)],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a partially failed call is reported to the model, not surfaced as a rejected request"
    );

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.accumulated_output[0]["status"], "failed",
        "a query that ran and found nothing is a success, but the overall partial call uses failed status"
    );
    let bridge = find_queries_bridge_output(&state.messages, &queries).expect("partial bridge present");
    assert_eq!(
        bridge["output"], PARTIAL_UNAVAILABLE_OUTPUT,
        "the notice reports the partial dispatch, not a call that never reached the provider"
    );
}

#[test]
fn status_and_notice_separates_zero_result_successes_from_non_execution() {
    // `successful` counts queries the provider answered, including those that
    // answered with no rows, so each cause below is reported on its own terms.
    let cases = [
        (
            (0, 2, 2),
            ("failed", Some(SEARCH_UNAVAILABLE)),
            "no query was ever answered",
        ),
        (
            (1, 3, 3),
            ("failed", Some(PARTIAL_UNAVAILABLE_OUTPUT)),
            "short of both bounds, so a query was lost to a provider failure",
        ),
        (
            (2, 5, 2),
            ("failed", Some(PARTIAL_CLIPPED_OUTPUT)),
            "stopped exactly at the cap with queries left, so the batch budget clipped it",
        ),
        (
            (3, 3, 5),
            ("completed", None),
            "every query was answered well inside the cap",
        ),
        (
            (2, 2, 2),
            ("completed", None),
            "a cap met exactly by the last query clipped nothing",
        ),
    ];

    for ((successful, n_queries, query_cap), expected, reason) in cases {
        assert_eq!(
            status_and_notice(successful, n_queries, query_cap),
            expected,
            "{successful} of {n_queries} queries under a cap of {query_cap}: {reason}"
        );
    }
}

#[test]
fn remaining_budget_leaves_calls_unbounded_without_max_tool_calls() {
    let state = ResponsesState::from_request_body(serde_json::json!({"model": "gpt-4o", "input": "x"}));
    assert_eq!(
        remaining_web_search_budget(&state),
        usize::MAX,
        "omitting max_tool_calls leaves the tool-call dimension to max_calls_per_round"
    );
}

#[test]
fn build_tool_result_messages_incomplete_with_results_keeps_them() {
    let results = vec![SearchResult {
        title: "Rust Lang".to_owned(),
        url: "https://rust-lang.org".to_owned(),
        snippet: "Systems programming language".to_owned(),
    }];
    let action = serde_json::json!({"type": "search", "queries": ["a", "b"]});
    let messages = build_tool_result_messages("ws_partial", &action, &results, Some(PARTIAL_UNAVAILABLE_OUTPUT));
    let output = messages[1]["output"].as_str().unwrap();
    assert!(
        output.contains("Rust Lang"),
        "a partial call keeps the rows it gathered before the provider failed"
    );
    assert!(
        output.contains(PARTIAL_UNAVAILABLE_OUTPUT),
        "the partial notice is appended so the model knows the rows are incomplete"
    );
}

// -----------------------------------------------------------------------------
// bound_streamed_search_action tests
// -----------------------------------------------------------------------------

#[test]
fn bound_streamed_search_action_replaces_invalid_queries() {
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    ctx.record_ai_metadata(MAX_QUERY_METADATA, "16".to_owned());
    let oversized = "x".repeat(17);
    for action in [
        serde_json::json!({"type": "search", "query": oversized}),
        serde_json::json!({"type": "search", "query": "   "}),
        serde_json::json!({"type": "search", "queries": ["ok", oversized]}),
        serde_json::json!({"type": "search", "queries": [{"nested": oversized}]}),
    ] {
        let mut item = serde_json::json!({"type": "web_search_call", "id": "ws_1", "action": action});
        bound_streamed_search_action(&ctx, &mut item);
        assert_eq!(
            item["action"],
            invalid_search_action(),
            "an undispatchable streamed query is replaced with the bounded placeholder"
        );
    }
}

#[test]
fn bound_streamed_search_action_keeps_valid_and_queryless_items() {
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    ctx.record_ai_metadata(MAX_QUERY_METADATA, "16".to_owned());
    for item in [
        serde_json::json!({"type": "web_search_call", "id": "ws_1", "action": {"type": "search", "query": " rust "}}),
        serde_json::json!({"type": "web_search_call", "id": "ws_1", "status": "in_progress"}),
        serde_json::json!({"type": "web_search_call", "id": "ws_1", "action": {"type": "search"}}),
        serde_json::json!({"type": "message", "action": {"query": "x".repeat(17)}}),
    ] {
        let mut bounded = item.clone();
        bound_streamed_search_action(&ctx, &mut bounded);
        assert_eq!(
            bounded, item,
            "a dispatchable, queryless, or non-search item passes unchanged"
        );
    }
}

#[test]
fn bound_streamed_search_action_is_noop_without_dispatcher_bound() {
    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let ctx = crate::test_utils::make_filter_context(&req);
    let item = serde_json::json!({
        "type": "web_search_call",
        "id": "ws_1",
        "action": {"type": "search", "query": "x".repeat(MAX_SEARCH_QUERY_BYTES + 1)}
    });
    let mut bounded = item.clone();
    bound_streamed_search_action(&ctx, &mut bounded);
    assert_eq!(
        bounded, item,
        "without the dispatcher in the chain the stream filter leaves the item as-is"
    );
}

#[test]
fn search_bridge_shares_payloads_and_detaches_on_mutation() {
    let mut state = ResponsesState::from_request_body(serde_json::json!({"input": "hello"}));
    let start = state.messages.len();
    state.append_local_tool_results([
        serde_json::json!({"type": "function_call", "call_id": "bridge"}),
        serde_json::json!({"type": "function_call_output", "call_id": "bridge", "output": "results"}),
    ]);
    for index in start..start + 2 {
        assert!(
            state.messages.shares_item_with(index, &state.persisted_messages, index),
            "bridge histories must share immutable payloads"
        );
    }
    state.messages.get_mut(start + 1).unwrap()["output"] = serde_json::json!("edited");
    assert_eq!(
        state.persisted_messages[start + 1]["output"],
        "results",
        "working edits must not change persisted results"
    );
}

// -----------------------------------------------------------------------------
// filters.allowed_domains enforcement (issue #1768)
// -----------------------------------------------------------------------------

/// Request body declaring a hosted web-search tool with the given `filters`.
fn web_search_request_with_filters(filters: &Value) -> Value {
    serde_json::json!({
        "model": "gpt-4o",
        "input": "search praxis",
        "include": ["web_search_call.action.sources"],
        "tools": [{"type": "web_search", "filters": filters}],
    })
}

/// Assert that `action` is a 400 rejection carrying `code`.
fn assert_filters_rejected(action: &FilterAction, code: &str) {
    let FilterAction::Reject(rejection) = action else {
        panic!("unenforceable filters must be rejected, got {action:?}");
    };
    assert_eq!(rejection.status, 400, "unenforceable filters must be a 400");
    let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], code, "unexpected rejection: {body}");
}

#[tokio::test]
async fn on_request_body_drops_results_outside_allowed_domains() {
    // Regression for issue #1768: the provider returns one result outside the
    // client's allow-list. It must reach neither the model continuation nor the
    // public `action.sources`, while the allowed subdomain result survives.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let provider_body = serde_json::json!({
        "web": {"results": [
            {"title": "Outside", "url": "https://outside.example/result", "description": "disallowed"},
            {"title": "Inside", "url": "https://docs.example.org/praxis", "description": "allowed"},
        ]}
    })
    .to_string();
    spawn_search_responses(listener, vec![(200, provider_body)]);
    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut state = ResponsesState::from_request_body(web_search_request_with_filters(
        &serde_json::json!({"allowed_domains": ["example.org"]}),
    ));
    state.select_test_output("web_search_call", vec![web_search_call("ws_domains", "praxis proxy")]);
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue), "got {action:?}");

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    let output = state
        .accumulated_output
        .iter()
        .find(|item| item["id"] == "ws_domains")
        .unwrap();
    assert_eq!(output["status"], "completed");
    let sources: Vec<&str> = output["action"]["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|source| source["url"].as_str().unwrap())
        .collect();
    assert_eq!(
        sources,
        ["https://docs.example.org/praxis"],
        "only allowed-domain results may be public sources"
    );
    for (label, messages) in [("messages", &state.messages), ("persisted", &state.persisted_messages)] {
        let continuation = serde_json::to_string(messages).unwrap();
        assert!(
            !continuation.contains("outside.example"),
            "disallowed result must not enter the {label} continuation: {continuation}"
        );
        assert!(
            continuation.contains("docs.example.org"),
            "allowed result must reach the {label} continuation: {continuation}"
        );
    }
}

#[tokio::test]
async fn on_request_body_drops_results_on_blocked_domains() {
    // A block-list subtracts from the allow-list, so a blocked subdomain of an
    // allowed domain never reaches the model or the public sources.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let provider_body = serde_json::json!({
        "web": {"results": [
            {"title": "Blocked", "url": "https://docs.example.org/private", "description": "blocked"},
            {"title": "Blocked domain", "url": "https://outside.example/result", "description": "outside allow-list"},
            {"title": "Inside", "url": "https://www.example.org/praxis", "description": "allowed"},
        ]}
    })
    .to_string();
    spawn_search_responses(listener, vec![(200, provider_body)]);
    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut state = ResponsesState::from_request_body(web_search_request_with_filters(&serde_json::json!({
        "allowed_domains": ["example.org"],
        "blocked_domains": ["docs.example.org"],
    })));
    state.select_test_output("web_search_call", vec![web_search_call("ws_blocked", "praxis proxy")]);
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue), "got {action:?}");

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    let output = state
        .accumulated_output
        .iter()
        .find(|item| item["id"] == "ws_blocked")
        .unwrap();
    let sources: Vec<&str> = output["action"]["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|source| source["url"].as_str().unwrap())
        .collect();
    assert_eq!(
        sources,
        ["https://www.example.org/praxis"],
        "blocked domains must not be public sources"
    );
    for (label, messages) in [("messages", &state.messages), ("persisted", &state.persisted_messages)] {
        let continuation = serde_json::to_string(messages).unwrap();
        assert!(
            !continuation.contains("docs.example.org") && !continuation.contains("outside.example"),
            "blocked result must not enter the {label} continuation: {continuation}"
        );
        assert!(
            continuation.contains("www.example.org"),
            "permitted result must reach the {label} continuation: {continuation}"
        );
    }
}

#[tokio::test]
async fn on_request_body_drops_unverifiable_results_on_blocked_domains() {
    // A block-list-only request must not retain a result whose host cannot be
    // verified: otherwise a malformed or scheme-relative provider URL passes the
    // "not blocked" check and reaches the model.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let provider_body = serde_json::json!({
        "web": {"results": [
            {"title": "Scheme relative", "url": "//outside.example/result", "description": "no scheme"},
            {"title": "Malformed", "url": "not a url", "description": "unparseable"},
            {"title": "Opaque scheme", "url": "custom://EXAMPLE.ORG/result", "description": "case-preserving host"},
            {"title": "Inside", "url": "https://www.example.org/praxis", "description": "verifiable"},
        ]}
    })
    .to_string();
    spawn_search_responses(listener, vec![(200, provider_body)]);
    let yaml = make_filter_yaml_with_base_url("brave", "test-key", &format!("http://{addr}"));
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();

    let req = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut ctx = crate::test_utils::make_filter_context(&req);
    let mut state = ResponsesState::from_request_body(web_search_request_with_filters(
        &serde_json::json!({"blocked_domains": ["docs.example.org"]}),
    ));
    state.select_test_output(
        "web_search_call",
        vec![web_search_call("ws_unverifiable", "praxis proxy")],
    );
    ctx.extensions.insert(state);

    let action = filter.on_request_body(&mut ctx, &mut None, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue), "got {action:?}");

    let state = ctx.extensions.get::<ResponsesState>().unwrap();
    let output = state
        .accumulated_output
        .iter()
        .find(|item| item["id"] == "ws_unverifiable")
        .unwrap();
    let sources: Vec<&str> = output["action"]["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|source| source["url"].as_str().unwrap())
        .collect();
    assert_eq!(
        sources,
        ["https://www.example.org/praxis"],
        "results with an unverifiable host must not be public sources"
    );
    for (label, messages) in [("messages", &state.messages), ("persisted", &state.persisted_messages)] {
        let continuation = serde_json::to_string(messages).unwrap();
        assert!(
            !continuation.contains("outside.example")
                && !continuation.contains("not a url")
                && !continuation.contains("custom://"),
            "unverifiable results must not enter the {label} continuation: {continuation}"
        );
        assert!(
            continuation.contains("www.example.org"),
            "the verifiable result must reach the {label} continuation: {continuation}"
        );
    }
}

#[tokio::test]
async fn preflight_rejects_unenforceable_filters() {
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let too_many: Vec<String> = (0..=MAX_DOMAINS_PER_LIST).map(|i| format!("d{i}.example")).collect();
    let invalid = [
        serde_json::json!("example.org"),
        serde_json::json!({"allowed_domains": "example.org"}),
        serde_json::json!({"allowed_domains": [1]}),
        serde_json::json!({"allowed_domains": ["example.org/path"]}),
        serde_json::json!({"allowed_domains": ["*.example.org"]}),
        serde_json::json!({"allowed_domains": ["%2a.example.org"]}),
        serde_json::json!({"allowed_domains": ["example.org.."]}),
        serde_json::json!({"allowed_domains": too_many}),
        serde_json::json!({"blocked_domains": "example.org"}),
        serde_json::json!({"blocked_domains": [null]}),
        serde_json::json!({"blocked_domains": ["example.org/path"]}),
        serde_json::json!({"blocked_domains": ["example.*"]}),
        serde_json::json!({"blocked_domains": ["%2a.example.org"]}),
        serde_json::json!({"blocked_domains": too_many}),
    ];
    for filters in invalid {
        let action = run_initial_request(filter.as_ref(), web_search_request_with_filters(&filters)).await;
        assert_filters_rejected(&action, "invalid_value");
    }

    // The adapter, not the shared matcher, owns the client-facing message.
    for (field, value) in [
        (DomainField::Allowed, serde_json::json!(["a b"])),
        (DomainField::Blocked, serde_json::json!(["*.example.org"])),
        (DomainField::Blocked, serde_json::json!(too_many.clone())),
    ] {
        let rejection = domain_entries(Some(&value), field)
            .and_then(|entries| domain_list(entries, field))
            .unwrap_err();
        let body: Value = serde_json::from_slice(rejection.body.as_ref().unwrap()).unwrap();
        let message = body["error"]["message"].as_str().unwrap();
        assert!(
            message.contains(&format!("filters.{}", field.as_str())),
            "the rejection names {}: {message}",
            field.as_str()
        );
    }

    // A filter member dispatch does not implement must not be silently ignored.
    let action = run_initial_request(
        filter.as_ref(),
        web_search_request_with_filters(&serde_json::json!({"search_domain_filter": ["example.org"]})),
    )
    .await;
    assert_filters_rejected(&action, "unsupported_parameter");
}

#[tokio::test]
async fn only_the_selected_web_search_tool_filters_apply() {
    // Hosted OpenAI ignores every web-search tool but the last, so an earlier
    // tool's filters neither restrict results nor conflict with the last tool's.
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    for (second, expected) in [
        (serde_json::json!({"type": "web_search_preview"}), None),
        (
            serde_json::json!({"type": "web_search_preview", "filters": {"allowed_domains": ["other.example"]}}),
            Some(serde_json::json!({"allowed_domains": ["other.example"]})),
        ),
        (
            serde_json::json!({"type": "web_search_preview", "filters": {"blocked_domains": ["other.example"]}}),
            Some(serde_json::json!({"blocked_domains": ["other.example"]})),
        ),
    ] {
        let request = serde_json::json!({
            "model": "gpt-4o",
            "input": "search praxis",
            "tools": [{"type": "web_search", "filters": {
                "allowed_domains": ["example.org", "a.example"],
            }}, second],
        });
        let state = ResponsesState::from_request_body(request.clone());
        let expected = expected.map_or(DomainFilters::Unrestricted, |filters| {
            tool_domain_filters(&serde_json::json!({"filters": filters})).unwrap()
        });
        assert!(
            web_search_domain_filters_from_state(&state).unwrap() == expected,
            "the last tool's filters must apply: {request}"
        );
        let action = run_initial_request(filter.as_ref(), request.clone()).await;
        assert!(
            matches!(action, FilterAction::Continue),
            "differing filters across tools must pass preflight: {request} -> {action:?}"
        );
    }

    // As on hosted OpenAI, a dropped tool's domain entries are not parsed, but
    // its filters must still be well formed. The selected tool gets both checks.
    let dropped = |filters: Value| {
        serde_json::json!({
            "model": "gpt-4o",
            "input": "search praxis",
            "tools": [
                {"type": "web_search", "filters": filters},
                {"type": "web_search_preview"},
            ],
        })
    };
    for filters in [
        serde_json::json!({"allowed_domains": ["example.org/path"]}),
        serde_json::json!({"allowed_domains": ["*.example.org"]}),
        serde_json::json!({"blocked_domains": ["example.org.."]}),
    ] {
        let action = run_initial_request(filter.as_ref(), dropped(filters.clone())).await;
        assert!(
            matches!(action, FilterAction::Continue),
            "a dropped tool's domain entries must not be parsed: {filters} -> {action:?}"
        );
    }
    let too_many: Vec<String> = (0..=MAX_DOMAINS_PER_LIST).map(|i| format!("d{i}.example")).collect();
    for (filters, code) in [
        (serde_json::json!("example.org"), "invalid_value"),
        (serde_json::json!({"allowed_domains": "example.org"}), "invalid_value"),
        (serde_json::json!({"allowed_domains": [1]}), "invalid_value"),
        (serde_json::json!({"blocked_domains": "example.org"}), "invalid_value"),
        (serde_json::json!({"blocked_domains": too_many}), "invalid_value"),
        (
            serde_json::json!({"search_domain_filter": ["example.org"]}),
            "unsupported_parameter",
        ),
    ] {
        let action = run_initial_request(filter.as_ref(), dropped(filters)).await;
        assert_filters_rejected(&action, code);
    }
    let selected_invalid = serde_json::json!({
        "model": "gpt-4o",
        "input": "search praxis",
        "tools": [
            {"type": "web_search"},
            {"type": "web_search_preview", "filters": {"search_domain_filter": ["example.org"]}},
        ],
    });
    let action = run_initial_request(filter.as_ref(), selected_invalid).await;
    assert_filters_rejected(&action, "unsupported_parameter");
}

#[tokio::test]
async fn preflight_allows_enforceable_filters() {
    let yaml = make_filter_yaml("brave", "test-key");
    let filter = WebSearchDispatchFilter::from_config(&yaml).unwrap();
    let requests = [
        web_search_request_with_filters(&Value::Null),
        web_search_request_with_filters(&serde_json::json!({})),
        web_search_request_with_filters(&serde_json::json!({"allowed_domains": null})),
        web_search_request_with_filters(&serde_json::json!({"allowed_domains": []})),
        web_search_request_with_filters(&serde_json::json!({"allowed_domains": ["https://Example.org/"]})),
        web_search_request_with_filters(&serde_json::json!({"blocked_domains": ["example.org"]})),
        web_search_request_with_filters(&serde_json::json!({"blocked_domains": []})),
        web_search_request_with_filters(&serde_json::json!({
            "allowed_domains": ["example.org"],
            "blocked_domains": ["docs.example.org"],
        })),
        serde_json::json!({
            "model": "gpt-4o",
            "input": "search praxis",
            "tools": [
                {"type": "web_search", "filters": {
                    "allowed_domains": ["example.org", "a.example"],
                    "blocked_domains": ["docs.example.org"],
                }},
                {"type": "web_search_preview", "filters": {
                    "allowed_domains": ["A.example", "example.org"],
                    "blocked_domains": ["https://Docs.Example.org/"],
                }},
            ],
        }),
    ];
    for request in requests {
        let action = run_initial_request(filter.as_ref(), request.clone()).await;
        assert!(
            matches!(action, FilterAction::Continue),
            "enforceable filters must pass preflight: {request} -> {action:?}"
        );
    }
}

#[test]
fn native_web_search_lowering_preserves_hosted_state_and_restores_calls() {
    let mut state = ResponsesState::from_request_body(serde_json::json!({
        "model":"qwen", "tools":[{"type":"web_search","external_web_access":true}],
        "tool_choice":{"type":"web_search"}
    }));
    lower_native_web_search(&mut state);
    assert_eq!(state.tools[0]["type"], "web_search");
    assert_eq!(state.request_body["tools"][0]["type"], "function");
    assert_eq!(state.request_body["tools"][0]["name"], "web_search");
    assert_eq!(state.request_body["tool_choice"]["name"], "web_search");
    assert!(state.request_body_requires_rebuild());
    let once = state.request_body.clone();
    lower_native_web_search(&mut state);
    assert_eq!(state.request_body, once);
    let mut response = serde_json::json!({"output":[{
        "type":"function_call","id":"search_1","call_id":"search_1",
        "name":"web_search","arguments":"{\"queries\":[\"Rust release\"]}"
    }]});
    restore_web_search_calls(&mut response);
    assert_eq!(response["output"][0]["type"], "web_search_call");
    assert_eq!(response["output"][0]["action"]["queries"][0], "Rust release");
    assert_eq!(response["output"][0]["status"], "in_progress");
}
