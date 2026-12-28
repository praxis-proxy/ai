// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

use std::time::Duration;

use bytes::Bytes;
use http::StatusCode;
use praxis_core::time::FixedTimeSource;
use praxis_filter::{
    BodyAccess, BodyMode, ClientResponseHeadersCommitted, FilterAction, HttpFilterContext, Request,
    SelectedUpstreamBodyOutcome, SubRequestResponseMode,
};
use serde_json::json;

use super::{
    Exchange, FiniteResponse, ResponseTranslation, ResponsesToChatCompletionsFilter, error::normalize_provider_error,
    recorded_created_at, translate_canonical_state,
};
use crate::openai::{
    responses::{
        agentic_loop::{AgenticBudgetPolicy, budget::SimpleBudget},
        state::ResponsesState,
    },
    translation::{
        chat_completions::responses_request_to_chat_request,
        reasoning::{ReasoningDialect, ReasoningOptions},
    },
};

/// A filter context with a filter ID, as in a pipeline.
fn filter_context(request: &Request) -> HttpFilterContext<'_> {
    let mut context = crate::test_utils::make_filter_context(request);
    context.current_filter_id = Some(0);
    context
}

/// The exchange state this filter keeps in `context`.
fn exchange<'a>(context: &'a HttpFilterContext<'_>) -> &'a Exchange {
    context.get_filter_state::<Exchange>().unwrap()
}

/// Record a translated request, as the selected-upstream hook does.
fn arm(context: &mut HttpFilterContext<'_>) {
    context.insert_filter_state(Exchange {
        created_at: None,
        response: None,
    });
}

/// Record the Responses resource creation timestamp for an armed exchange.
fn record_created_at(context: &mut HttpFilterContext<'_>, created_at: u64) {
    context.get_filter_state_mut::<Exchange>().unwrap().created_at = Some(created_at);
}

/// Select a finite response translation for an armed exchange.
fn respond_finite(context: &mut HttpFilterContext<'_>, finite: FiniteResponse) {
    context.get_filter_state_mut::<Exchange>().unwrap().response = Some(ResponseTranslation::Finite(finite));
}

#[tokio::test]
async fn finite_logprob_bytes_errors_include_retry_guidance_and_skip_persistence() {
    for (token_bytes, alternative_bytes) in [
        (json!(null), json!([72])),
        (json!([72]), json!(null)),
        (json!(null), json!(null)),
        (json!(["invalid"]), json!([72])),
        (json!([72]), json!([1.5])),
    ] {
        let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
        let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
        let mut context = filter_context(&request);
        let mut state = ResponsesState::from_request_body(json!({"model":"m", "input":"Hi"}));
        state.response_id = Some("resp_logprob_bytes".to_owned());
        state.response_created_at = Some(0);
        context.extensions.insert(state);
        arm(&mut context);
        respond_finite(&mut context, FiniteResponse::Success);
        let chat = json!({
            "id":"chatcmpl-logprobs", "object":"chat.completion", "model":"m", "created":0,
            "choices":[{"index":0, "finish_reason":"stop",
                "message":{"role":"assistant", "content":"unsafe-token"},
                "logprobs":{"content":[{"token":"unsafe-token", "logprob":-0.1,
                    "bytes":token_bytes, "top_logprobs":[{
                        "token":"unsafe-token", "logprob":-0.2, "bytes":alternative_bytes
                    }]}]}}]
        });
        let mut body = Some(Bytes::from(serde_json::to_vec(&chat).unwrap()));
        let action = filter.on_response_body(&mut context, &mut body, true).await.unwrap();
        let FilterAction::Reject(rejection) = action else {
            panic!("unrepresentable logprobs must produce a client-visible rejection");
        };
        assert_eq!(rejection.status, 500);
        assert!(
            rejection
                .headers
                .iter()
                .any(|(name, value)| name == "content-type" && value == "application/json")
        );
        let error: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
        assert_eq!(
            error,
            json!({"error": {
                "message": super::LOGPROB_BYTES_ERROR, "type":"server_error", "code":"server_error", "param":null
            }})
        );
        assert!(body.is_none(), "the upstream token records must be discarded");
        assert_eq!(context.filter_metadata.get("responses.skip_persist"), Some("true"));
    }
}

#[tokio::test]
async fn budgeted_buffered_text_translates_with_shared_request_reservation() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let mut state = ResponsesState::from_request_body(json!({"model":"m","input":"hello","store":false}));
    state.messages = vec![json!({"role":"user","content":"hello"})].into();
    state.simple_budget = SimpleBudget::new_with_store(1_048_576, 2_000, false);
    context.extensions.insert(state);
    let mut body = Some(Bytes::from_static(br#"{"model":"m","input":"hello","store":false}"#));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(matches!(action, SelectedUpstreamBodyOutcome::Continue));
    let outbound: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(outbound["messages"][0]["content"], "hello");
    assert_eq!(outbound["model"], "m");
}

#[tokio::test]
async fn budgeted_chat_preserves_high_cardinality_forwarded_parameters() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let extra = (0..100)
        .map(|index| (format!("key_{index}"), json!({})))
        .collect::<serde_json::Map<_, _>>();
    let value = json!({"model":"m","input":"hello","store":false,"extra_body":extra});
    let wire = serde_json::to_vec(&value).unwrap();
    let charge = crate::openai::responses::agentic_loop::budget::input_charge(&wire).unwrap();
    let mut state = ResponsesState::from_request_body(value);
    state.messages = vec![json!({"role":"user","content":"hello"})].into();
    state.simple_budget = SimpleBudget::new_with_store(2_097_152, charge, false);
    context.extensions.insert(state);
    let mut body = Some(Bytes::from(wire));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(matches!(action, SelectedUpstreamBodyOutcome::Continue));
    let outbound: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(outbound["extra_body"].as_object().unwrap().len(), 100);
}

#[tokio::test]
async fn budgeted_chat_request_overflow_rejects_before_dispatch() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let mut state = ResponsesState::from_request_body(json!({"model":"m","input":"hello","store":false}));
    state.messages = vec![json!({"role":"user","content":"hello"})].into();
    state.simple_budget = SimpleBudget::new_with_store(4_096, 100, false);
    context.extensions.insert(state);
    let original = Bytes::from_static(br#"{"model":"m","input":"hello","store":false}"#);
    let mut body = Some(original.clone());

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("translation must reject when its own request tree cannot be reserved");
    };
    assert_eq!(rejection.status, 413);
    let error: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Shorten `input` or remove unused `tools`")
    );
    assert_eq!(body.as_deref(), Some(original.as_ref()));
    assert!(context.get_filter_state::<Exchange>().is_none());
}

#[tokio::test]
async fn budgeted_chat_response_overflow_rejects_before_json_parse() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    respond_finite(&mut context, FiniteResponse::Success);
    let mut state = ResponsesState::from_request_body(json!({"model":"m","input":"hello","store":false}));
    state.simple_budget = SimpleBudget::new_with_store(65_536, 2_000, false);
    context.extensions.insert(state);
    let mut body = Some(Bytes::from(vec![b'x'; 5_000]));

    let action = filter.on_response_body(&mut context, &mut body, true).await.unwrap();

    let FilterAction::Reject(rejection) = action else {
        panic!("response must reject before parsing a body that exceeds its budget");
    };
    assert_eq!(rejection.status, 502);
    let error: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Try lowering `max_output_tokens`")
    );
    assert!(body.is_none());
    assert_eq!(context.filter_metadata.get("responses.skip_persist"), Some("true"));
}

#[tokio::test]
async fn budgeted_finite_echo_reservation_counts_moved_out_input() {
    // #1618 moved `input` out of `request_body`; the finite echo reservation must
    // still count it, or a large input echo slips through unreserved. A tiny-param
    // request with a large input and headroom that fits the params echo but not the
    // input echo must reject.
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    respond_finite(&mut context, FiniteResponse::Success);
    let big_input: Vec<_> = (0..400)
        .map(|i| json!({"role": "user", "content": format!("message {i} with some filler text to add bytes")}))
        .collect();
    let mut state = ResponsesState::from_request_body(json!({"model": "m", "input": big_input, "store": false}));
    assert!(
        state.request_body.get("input").is_none(),
        "precondition: #1618 strips input from request_body"
    );
    // Headroom (limit - input_charge - response_reserve = 1M - 605K - 375K = 20K)
    // comfortably covers the params echo + small response, but not the
    // (params + input) * 4 echo projection the ~28 KB input adds (~112 KB).
    state.simple_budget = SimpleBudget::new_with_store(1_000_000, 605_000, false);
    assert!(state.simple_budget.is_some(), "budget params must be admissible");
    context.extensions.insert(state);
    let mut body = Some(Bytes::from_static(
        br#"{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
    ));

    let action = filter.on_response_body(&mut context, &mut body, true).await.unwrap();

    let FilterAction::Reject(rejection) = action else {
        panic!("the finite echo reservation must count the moved-out input and reject");
    };
    assert_eq!(rejection.status, 502);
    assert!(body.is_none());
}

#[tokio::test]
async fn budgeted_chat_stream_rejects_partial_frame_before_retaining_it() {
    for headers_committed in [false, true] {
        let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
        let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
        let mut context = filter_context(&request);
        arm(&mut context);
        context
            .filter_metadata
            .insert("openai_responses_format.stream", "true")
            .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
        context
            .filter_metadata
            .insert("responses.response_id", "resp_stream_budget")
            .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
        record_created_at(&mut context, 1_700_000_000);
        let mut state = ResponsesState::from_request_body(json!({
            "model": "m",
            "input": "hello",
            "stream": true,
            "store": false
        }));
        state.simple_budget = SimpleBudget::new_with_store(65_536, 2_000, false);
        context.extensions.insert(state);
        let response = Box::leak(Box::new(crate::test_utils::make_response()));
        response.headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream"),
        );
        context.response_header = Some(response);
        assert!(matches!(
            filter.on_response(&mut context).await.unwrap(),
            FilterAction::Continue
        ));
        context.response_header = None;
        if headers_committed {
            context.extensions.insert(ClientResponseHeadersCommitted);
        }
        let mut first_byte = Some(Bytes::from_static(b":"));
        assert!(matches!(
            filter
                .on_response_body(&mut context, &mut first_byte, false)
                .await
                .unwrap(),
            FilterAction::Continue
        ));
        let mut first_comment_end = Some(Bytes::from_static(b" ping\n\n"));
        assert!(matches!(
            filter
                .on_response_body(&mut context, &mut first_comment_end, false)
                .await
                .unwrap(),
            FilterAction::Continue
        ));
        let frame = b"data: {\"id\":\"chatcmpl_budget\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}";
        let mut split_line = Some(Bytes::copy_from_slice(frame));
        assert!(matches!(
            filter
                .on_response_body(&mut context, &mut split_line, false)
                .await
                .unwrap(),
            FilterAction::Continue
        ));
        let mut frame_end = Some(Bytes::from_static(b"\n\n"));
        assert!(matches!(
            filter
                .on_response_body(&mut context, &mut frame_end, false)
                .await
                .unwrap(),
            FilterAction::Continue
        ));
        // Comments produce no semantic output. Their transient framing charge
        // must be released rather than accumulating as if 200 frames survived.
        for _ in 0..200 {
            let mut keepalive = Some(Bytes::from_static(b": ping\n\n"));
            assert!(matches!(
                filter
                    .on_response_body(&mut context, &mut keepalive, false)
                    .await
                    .unwrap(),
                FilterAction::Continue
            ));
        }
        let mut body = Some(Bytes::from(vec![b'x'; 256 * 1024]));

        let action = filter.on_response_body(&mut context, &mut body, false).await.unwrap();

        assert!(body.is_none(), "the provider frame must not reach the client");
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(
            context.filter_metadata.get("responses.stream_error_code"),
            Some("server_error")
        );
        assert_eq!(
            context.filter_metadata.get("responses.stream_error_message"),
            Some(super::CHAT_RESPONSE_OVERFLOW)
        );
        assert_eq!(context.filter_metadata.get("responses.skip_persist"), Some("true"));
        assert_eq!(
            context.filter_results["openai_agentic_loop"].get("action"),
            Some("done")
        );
        let mut later = Some(Bytes::from_static(b"data: [DONE]\n\n"));
        assert!(matches!(
            filter.on_response_body(&mut context, &mut later, true).await.unwrap(),
            FilterAction::Continue
        ));
        assert!(later.is_none(), "the failed stream must suppress later callbacks");
    }
}

#[tokio::test]
async fn budgeted_chat_stream_closes_after_many_small_deltas() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    context
        .filter_metadata
        .insert("openai_responses_format.stream", "true")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_many_deltas")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    record_created_at(&mut context, 1_700_000_000);
    let mut state = ResponsesState::from_request_body(json!({
        "model": "m", "input": "hello", "stream": true, "store": false
    }));
    state.simple_budget = SimpleBudget::new_with_store(1_048_576, 2_000, false);
    context.extensions.insert(state);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    context.response_header = Some(response);
    assert!(matches!(
        filter.on_response(&mut context).await.unwrap(),
        FilterAction::Continue
    ));
    context.response_header = None;

    // A completed comment leaves spare parser capacity. A tiny next frame
    // should not reserve 32 times that empty capacity again.
    let mut comment = Some(Bytes::from(format!(":{}\n\n", "x".repeat(12_000))));
    assert!(matches!(
        filter
            .on_response_body(&mut context, &mut comment, false)
            .await
            .unwrap(),
        FilterAction::Continue
    ));
    let mut keepalive = Some(Bytes::from_static(b": ping\n\n"));
    assert!(matches!(
        filter
            .on_response_body(&mut context, &mut keepalive, false)
            .await
            .unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(context.filter_metadata.get("responses.stream_error_code"), None);

    let frame = format!(
        "data: {{\"id\":\"chatcmpl_many\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
        "x".repeat(100)
    );
    for _ in 0..100 {
        let mut body = Some(Bytes::copy_from_slice(frame.as_bytes()));
        assert!(matches!(
            filter.on_response_body(&mut context, &mut body, false).await.unwrap(),
            FilterAction::Continue
        ));
        assert_ne!(context.filter_metadata.get("responses.skip_persist"), Some("true"));
    }
    let mut finish = Some(Bytes::from_static(
        b"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
    ));
    assert!(matches!(
        filter.on_response_body(&mut context, &mut finish, false).await.unwrap(),
        FilterAction::Continue
    ));
    let mut done = Some(Bytes::from_static(b"data: [DONE]\n\n"));
    assert!(matches!(
        filter.on_response_body(&mut context, &mut done, false).await.unwrap(),
        FilterAction::Continue
    ));
    let translated = String::from_utf8(done.unwrap().to_vec()).unwrap();
    assert!(translated.contains("event: response.completed\n"), "{translated}");
    assert_eq!(context.filter_metadata.get("responses.stream_error_code"), None);
}

#[tokio::test]
async fn budgeted_finite_chat_buffer_uses_listener_cap() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    context.extensions.insert(
        AgenticBudgetPolicy::from_config(&serde_yaml::from_str("max_retained_bytes: 1048576").unwrap()).unwrap(),
    );
    context.response_header = Some(Box::leak(Box::new(crate::test_utils::make_response())));

    let action = filter.on_response(&mut context).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    assert!(matches!(
        context.response_body_mode,
        BodyMode::StreamBuffer {
            max_bytes: Some(131_072)
        }
    ));
}

#[test]
fn default_config_parses() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();

    assert_eq!(filter.name(), "openai_responses_to_chat_completions");
    assert_eq!(filter.request_body_access(), BodyAccess::None);
    assert_eq!(
        filter.selected_upstream_request_body_access(),
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    );
    assert!(
        matches!(
            filter.request_body_mode(),
            BodyMode::StreamBuffer {
                max_bytes: Some(67_108_864)
            }
        ),
        "the default request body limit must buffer up to the 64 MiB ceiling"
    );
    assert!(
        matches!(filter.response_body_mode(), BodyMode::Stream),
        "streaming responses are translated incrementally, not buffered"
    );
}

#[tokio::test]
async fn request_headers_wait_for_successful_classification() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);

    let action = filter.on_request(&mut context).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "an unclassified create request must continue without rewriting"
    );
    assert!(
        context.request_headers_to_remove.is_empty(),
        "no request headers may be removed before classification"
    );
}

#[tokio::test]
async fn non_responses_traffic_continues_without_rewriting_or_arming() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::GET, "/v1/models");
    let mut context = filter_context(&request);
    let original = Bytes::from_static(br#"{"model":"gpt-4.1-mini","input":"hello"}"#);
    let mut body = Some(original.clone());

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(
        matches!(action, SelectedUpstreamBodyOutcome::Continue),
        "a non-Responses request must pass through unchanged"
    );
    assert_eq!(body.as_deref(), Some(original.as_ref()));
    assert!(
        context.get_filter_state::<Exchange>().is_none(),
        "non-create request must not arm response processing"
    );
    assert!(
        recorded_created_at(&context).is_none(),
        "non-create request must not set created_at"
    );
}

#[tokio::test]
async fn compact_rejected_on_translated_route() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses/compact");
    let mut context = filter_context(&request);
    let mut body = Some(Bytes::from_static(br#"{"previous_response_id":"resp_abc"}"#));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("compact on a translated route must be rejected");
    };
    assert_eq!(rejection.status, 400);
    let error: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(
        error["error"]["message"].as_str().unwrap().contains("compact"),
        "error must name the operation"
    );
    assert!(
        context.get_filter_state::<Exchange>().is_none(),
        "rejected request must not arm response processing"
    );
}

#[tokio::test]
async fn count_input_tokens_rejected_on_translated_route() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses/input_tokens");
    let mut context = filter_context(&request);
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1","input":"hello"}"#));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("count input tokens on a translated route must be rejected");
    };
    assert_eq!(rejection.status, 400);
    let error: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("count input tokens"),
        "error must name the operation"
    );
}

#[tokio::test]
async fn cancel_rejected_on_translated_route() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses/resp_1/cancel");
    let mut context = filter_context(&request);
    // Cancel carries no body (registry `RequestBody::None`); the guard must
    // still fire when the selected-upstream hook runs with `body = None`.
    let mut body: Option<Bytes> = None;

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("cancel on a translated route must be rejected");
    };
    assert_eq!(rejection.status, 400);
    let error: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(
        error["error"]["message"].as_str().unwrap().contains("cancel"),
        "error must name the operation"
    );
    assert!(
        context.get_filter_state::<Exchange>().is_none(),
        "rejected request must not arm response processing"
    );
}

#[tokio::test]
async fn get_response_rejected_on_translated_route() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::GET, "/v1/responses/resp_1");
    let mut context = filter_context(&request);
    let mut body: Option<Bytes> = None;

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("get response on a translated route must be rejected");
    };
    assert_eq!(rejection.status, 400);
    let error: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(
        error["error"]["message"].as_str().unwrap().contains("get response"),
        "error must name the operation"
    );
}

#[tokio::test]
async fn delete_response_rejected_on_translated_route() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::DELETE, "/v1/responses/resp_1");
    let mut context = filter_context(&request);
    let mut body: Option<Bytes> = None;

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("delete response on a translated route must be rejected");
    };
    assert_eq!(rejection.status, 400);
    let error: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(
        error["error"]["message"].as_str().unwrap().contains("delete response"),
        "error must name the operation"
    );
}

#[tokio::test]
async fn list_input_items_rejected_on_translated_route() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::GET, "/v1/responses/resp_1/input_items");
    let mut context = filter_context(&request);
    let mut body: Option<Bytes> = None;

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("list input items on a translated route must be rejected");
    };
    assert_eq!(rejection.status, 400);
    let error: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(
        error["error"]["message"].as_str().unwrap().contains("list input items"),
        "error must name the operation"
    );
}

#[tokio::test]
async fn plain_get_responses_continues_on_translated_route() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    // `GET /v1/responses` (no id) matches only the WebSocket handshake route,
    // which the guard deliberately ignores by matching under `Transport::Http`.
    // It must pass through rather than be rejected as an HTTP operation.
    let request = crate::test_utils::make_request(http::Method::GET, "/v1/responses");
    let mut context = filter_context(&request);
    let mut body: Option<Bytes> = None;

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(
        matches!(action, SelectedUpstreamBodyOutcome::Continue),
        "plain GET /v1/responses must pass through the translator unchanged"
    );
    assert!(
        context.get_filter_state::<Exchange>().is_none(),
        "passthrough request must not arm response processing"
    );
}

#[tokio::test]
async fn chat_completions_traffic_continues_on_translated_route() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut context = filter_context(&request);
    let original = Bytes::from_static(br#"{"model":"gpt-4.1","messages":[{"role":"user","content":"hi"}]}"#);
    let mut body = Some(original.clone());

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(
        matches!(action, SelectedUpstreamBodyOutcome::Continue),
        "Chat Completions traffic must pass through the translator unchanged"
    );
    assert_eq!(body.as_deref(), Some(original.as_ref()));
}

#[test]
fn custom_rewritten_body_limit_parses() {
    let yaml = serde_yaml::from_str("max_rewritten_body_bytes: 1048576").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();

    // The configured limit bounds only the translated body this filter
    // produces; the buffer still accepts up to the absolute ceiling because
    // the pipeline's body_limits governs the raw transport cap.
    assert!(
        matches!(
            filter.request_body_mode(),
            BodyMode::StreamBuffer {
                max_bytes: Some(67_108_864)
            }
        ),
        "the rewritten-body limit must not replace the pipeline's raw transport ceiling"
    );
}

#[test]
fn zero_rewritten_body_limit_is_rejected() {
    let yaml = serde_yaml::from_str("max_rewritten_body_bytes: 0").unwrap();

    assert!(
        ResponsesToChatCompletionsFilter::from_config(&yaml).is_err(),
        "invalid configuration must be rejected"
    );
}

#[test]
fn oversized_rewritten_body_limit_is_rejected() {
    let yaml = serde_yaml::from_str("max_rewritten_body_bytes: 67108865").unwrap();

    assert!(
        ResponsesToChatCompletionsFilter::from_config(&yaml).is_err(),
        "invalid configuration must be rejected"
    );
}

#[test]
fn legacy_max_body_bytes_is_rejected() {
    let yaml = serde_yaml::from_str("max_body_bytes: 1048576").unwrap();

    assert!(
        ResponsesToChatCompletionsFilter::from_config(&yaml).is_err(),
        "legacy max_body_bytes should be rejected as an unknown field"
    );
}

#[test]
fn streaming_with_reasoning_dialect_is_allowed() {
    let request = json!({"model": "m", "input": "hi", "stream": true});
    let vllm = ReasoningOptions {
        dialect: ReasoningDialect::Vllm,
        ..ReasoningOptions::default()
    };

    assert_eq!(
        responses_request_to_chat_request(&request, &vllm).unwrap()["stream"],
        true
    );
}

#[test]
fn streaming_without_reasoning_dialect_is_allowed() {
    let request = json!({"model": "m", "input": "hi", "stream": true});

    assert_eq!(
        responses_request_to_chat_request(&request, &ReasoningOptions::default()).unwrap()["stream"],
        true
    );
}

#[test]
fn non_streaming_with_reasoning_dialect_is_allowed() {
    let request = json!({"model": "m", "input": "hi"});
    let vllm = ReasoningOptions {
        dialect: ReasoningDialect::Vllm,
        ..ReasoningOptions::default()
    };

    assert!(
        responses_request_to_chat_request(&request, &vllm)
            .unwrap()
            .get("stream")
            .is_none()
    );
}

#[test]
fn unknown_config_key_is_rejected() {
    let yaml = serde_yaml::from_str("unexpected: true").unwrap();

    assert!(
        ResponsesToChatCompletionsFilter::from_config(&yaml).is_err(),
        "invalid configuration must be rejected"
    );
}

#[test]
fn zero_max_sse_buffer_bytes_is_rejected() {
    let yaml = serde_yaml::from_str("max_sse_buffer_bytes: 0").unwrap();

    assert!(
        ResponsesToChatCompletionsFilter::from_config(&yaml).is_err(),
        "invalid configuration must be rejected"
    );
}

#[test]
fn zero_max_stream_events_is_rejected() {
    let yaml = serde_yaml::from_str("max_stream_events: 0").unwrap();

    assert!(
        ResponsesToChatCompletionsFilter::from_config(&yaml).is_err(),
        "invalid configuration must be rejected"
    );
}

#[test]
fn zero_max_tool_call_argument_bytes_is_rejected() {
    let yaml = serde_yaml::from_str("max_tool_call_argument_bytes: 0").unwrap();

    assert!(
        ResponsesToChatCompletionsFilter::from_config(&yaml).is_err(),
        "invalid configuration must be rejected"
    );
}

#[test]
fn zero_max_tool_calls_is_rejected() {
    let yaml = serde_yaml::from_str("max_tool_calls: 0").unwrap();

    assert!(
        ResponsesToChatCompletionsFilter::from_config(&yaml).is_err(),
        "invalid configuration must be rejected"
    );
}

#[test]
fn zero_max_stream_frames_is_rejected() {
    let yaml = serde_yaml::from_str("max_stream_frames: 0").unwrap();

    assert!(
        ResponsesToChatCompletionsFilter::from_config(&yaml).is_err(),
        "invalid configuration must be rejected"
    );
}

#[test]
fn zero_max_emitted_sse_frame_bytes_is_rejected() {
    let yaml = serde_yaml::from_str("max_emitted_sse_frame_bytes: 0").unwrap();

    assert!(
        ResponsesToChatCompletionsFilter::from_config(&yaml).is_err(),
        "invalid configuration must be rejected"
    );
}

#[test]
fn response_body_access_is_read_write() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();

    assert_eq!(
        filter.response_body_access(),
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    );
}

#[tokio::test]
async fn classified_non_responses_request_continues_without_rewriting() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_chat_completions")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let mut body = Some(Bytes::from_static(br#"{"messages":[]}"#));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(
        matches!(action, SelectedUpstreamBodyOutcome::Continue),
        "a non-Responses classified request must continue unchanged"
    );
}

#[tokio::test]
async fn responses_create_without_classifier_metadata_fails_closed() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    let mut body = Some(Bytes::from_static(br#"{"model":"m","input":"hello"}"#));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert_server_error(action);
}

#[tokio::test]
async fn classified_responses_create_without_state_fails_closed() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let mut body = Some(Bytes::from_static(br#"{"model":"m","input":"hello"}"#));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert_server_error(action);
}

#[tokio::test]
async fn canonical_state_translates_across_iterative_metadata_boundary() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    let mut state = ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "stream": false
    }));
    state.response_id = Some("resp_iterative".to_owned());
    context.extensions.insert(state);
    let mut body = Some(Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"hello","stream":false}"#,
    ));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(matches!(action, SelectedUpstreamBodyOutcome::Continue));
    let translated: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(translated["messages"][0]["content"], "hello");
    assert_eq!(translated["stream"], false);
    assert!(context.get_filter_state::<Exchange>().is_some());
}

#[tokio::test]
async fn canonical_state_installs_stream_converter_across_iterative_metadata_boundary() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    let mut state = ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "stream": true
    }));
    state.response_id = Some("resp_iterative".to_owned());
    context.extensions.insert(state);
    let mut body = Some(Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"hello","stream":true}"#,
    ));

    let request_action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();
    assert!(
        matches!(request_action, SelectedUpstreamBodyOutcome::Continue),
        "canonical streaming request should translate successfully"
    );
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    context.response_header = Some(response);

    let response_action = filter.on_response(&mut context).await.unwrap();

    assert!(
        matches!(response_action, FilterAction::Continue),
        "preserved canonical state must seed streaming translation across the metadata boundary"
    );
    assert!(matches!(
        exchange(&context).response,
        Some(ResponseTranslation::Stream(Some(_)))
    ));
}

#[tokio::test]
async fn unvalidated_state_does_not_bypass_missing_classifier_metadata() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello"
    })));
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1-mini","input":"hello"}"#));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert_server_error(action);
    assert!(context.get_filter_state::<Exchange>().is_none());
}

#[tokio::test]
async fn unresolved_previous_response_id_fails_closed() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "false")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "current input",
        "previous_response_id": "resp_previous"
    })));
    let original = Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"current input","previous_response_id":"resp_previous"}"#,
    );
    let mut body = Some(original.clone());

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("expected rejection");
    };
    assert_eq!(rejection.status, 500);
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "server_error");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Ask your platform administrator to check that the route")
    );
    assert_eq!(body.as_deref(), Some(original.as_ref()));
    assert!(
        context.get_filter_state::<Exchange>().is_none(),
        "unresolved previous_response_id must not arm response processing"
    );
    assert!(
        recorded_created_at(&context).is_none(),
        "unresolved previous_response_id must not set created_at"
    );
}

#[tokio::test]
async fn unresolved_streaming_previous_response_id_fails_closed_with_json_error() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "true")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "current input",
        "previous_response_id": "resp_previous",
        "stream": true
    })));
    let original = Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"current input","previous_response_id":"resp_previous","stream":true}"#,
    );
    let mut body = Some(original.clone());

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("expected rejection");
    };
    assert_eq!(rejection.status, 500);
    assert_eq!(
        rejection.headers.iter().find(|(name, _)| name == "content-type"),
        Some(&("content-type".to_owned(), "application/json".to_owned())),
        "an unresolved streaming request that fails before the stream is committed returns a JSON error envelope, not an SSE event (issue #1001)"
    );
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "server_error");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Ask your platform administrator to check that the route")
    );
    assert_eq!(body.as_deref(), Some(original.as_ref()));
    assert!(
        context.get_filter_state::<Exchange>().is_none(),
        "unresolved streaming request must not arm response processing"
    );
    assert!(
        recorded_created_at(&context).is_none(),
        "unresolved streaming request must not set created_at"
    );
}

#[tokio::test]
async fn streaming_responses_create_without_state_uses_json_error() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "true")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let mut body = Some(Bytes::from_static(br#"{"model":"m","input":"hello","stream":true}"#));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("expected rejection");
    };
    assert_eq!(rejection.status, 500);
    assert_eq!(
        rejection.headers.iter().find(|(name, _)| name == "content-type"),
        Some(&("content-type".to_owned(), "application/json".to_owned())),
        "a streaming request that fails before the stream is committed returns a JSON error envelope, not an SSE event (issue #1001)"
    );
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "server_error");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Ask your platform administrator to check that the route")
    );
}

fn assert_server_error(action: SelectedUpstreamBodyOutcome) {
    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("expected rejection");
    };
    assert_eq!(rejection.status, 500);
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "server_error");
}

#[tokio::test]
async fn canonical_state_is_translated_and_arms_response() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let fixed_time = FixedTimeSource::new(Duration::from_secs(1_700_000_000));
    let mut context = filter_context(&request);
    context.time_source = &fixed_time;
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "false")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let request_body = json!({
        "model": "gpt-4.1-mini",
        "input": "current input",
        "stream": false
    });
    let mut state = ResponsesState::from_request_body(request_body);
    state.messages = vec![
        json!({"role": "user", "content": "earlier history"}),
        json!({"role": "user", "content": "current input"}),
    ]
    .into();
    context.extensions.insert(state);
    let mut body = Some(Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"current input","stream":false}"#,
    ));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(
        matches!(action, SelectedUpstreamBodyOutcome::Continue),
        "canonical Responses request should translate successfully"
    );
    let translated: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(translated["model"], "gpt-4.1-mini");
    assert_eq!(translated["messages"][0]["content"], "earlier history");
    assert_eq!(translated["messages"][1]["content"], "current input");
    assert_eq!(translated["stream"], false);
    assert!(
        context
            .request_headers_to_remove
            .contains(&http::header::ACCEPT_ENCODING),
        "translation must strip accept-encoding to prevent opaque responses"
    );
    assert!(context.get_filter_state::<Exchange>().is_some());
    assert_eq!(recorded_created_at(&context), Some(1_700_000_000));
    assert_eq!(
        context
            .extensions
            .get::<ResponsesState>()
            .and_then(|state| state.response_created_at),
        Some(1_700_000_000)
    );
}

#[test]
fn always_advertises_streaming_subrequest_capability() {
    // Running inside the iterative router, the filter always declares the
    // streaming subrequest capability. The transport is chosen per request from
    // the effective `stream` bit, never a build-time flag — a flag would make a
    // `stream: true` request silently buffer, and so never dispatch the search.
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    assert!(
        filter.may_select_streaming_subrequest_response(),
        "the filter must always advertise the build-time streaming-subrequest contract"
    );
}

/// Drive one create request through the selected-upstream body hook with the
/// given config and return the translated subrequest transport.
async fn selected_subrequest_mode(config_yaml: &str, request_body: serde_json::Value) -> SubRequestResponseMode {
    let config = serde_yaml::from_str(config_yaml).unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&config).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .extensions
        .insert(ResponsesState::from_request_body(request_body.clone()));
    let mut body = Some(Bytes::from(serde_json::to_vec(&request_body).unwrap()));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();
    assert!(
        matches!(action, SelectedUpstreamBodyOutcome::Continue),
        "translation should continue"
    );
    assert!(
        context.get_filter_state::<Exchange>().is_some(),
        "translation should arm"
    );
    context.subrequest_response_mode()
}

#[tokio::test]
async fn selects_streaming_transport_for_streaming_request() {
    // An effective stream:true request must keep each translated per-round stream
    // internal to the router so `openai_agentic_loop` can parse it and dispatch.
    let mode = selected_subrequest_mode("{}", json!({"model": "gpt-4.1-mini", "input": "hello", "stream": true})).await;
    assert_eq!(
        mode,
        SubRequestResponseMode::Streaming,
        "an effective stream:true request must keep each translated round internal to the router"
    );
}

#[tokio::test]
async fn selects_buffered_transport_for_non_streaming_request() {
    let mode = selected_subrequest_mode(
        "{}",
        json!({"model": "gpt-4.1-mini", "input": "hello", "stream": false}),
    )
    .await;
    assert_eq!(
        mode,
        SubRequestResponseMode::Buffered,
        "a non-streaming request must not select the streaming subrequest transport"
    );
}

#[tokio::test]
async fn selects_buffered_transport_when_stream_is_absent() {
    // A request that omits `stream` entirely buffers, matching a `stream: false`
    // request: only an explicit effective stream:true selects the streaming path.
    let mode = selected_subrequest_mode("{}", json!({"model": "gpt-4.1-mini", "input": "hello"})).await;
    assert_eq!(
        mode,
        SubRequestResponseMode::Buffered,
        "an absent stream bit must leave the subrequest transport at its buffered default"
    );
}

#[tokio::test]
async fn malformed_responses_input_is_rejected_before_request_translation() {
    let cases = [
        (
            "scalar input",
            json!({"model": "m", "input": 42}),
            "unsupported Responses input type for Chat Completions translation: number. Send `input` as a string or array of input items.",
        ),
        (
            "non-object input item",
            json!({"model": "m", "input": [42]}),
            "Responses input item must be a JSON object",
        ),
        (
            "function call without call_id",
            json!({"model": "m", "input": [{"type": "function_call", "name": "lookup", "arguments": "{}"}]}),
            "Responses function_call input item is missing required field `call_id`",
        ),
    ];

    for (case, request_body, expected_message) in cases {
        let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
        let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
        let mut context = filter_context(&request);
        context
            .filter_metadata
            .insert("openai_responses_request.format", "openai_responses")
            .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
        context
            .extensions
            .insert(ResponsesState::from_request_body(request_body.clone()));
        let original = Bytes::from(serde_json::to_vec(&request_body).unwrap());
        let mut body = Some(original.clone());

        let action = filter
            .on_selected_upstream_request_body(&mut context, &mut body)
            .await
            .unwrap();

        let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
            panic!("{case} should be rejected");
        };
        assert_eq!(rejection.status, 400, "{case} should produce a client error");
        let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
        assert_eq!(parsed["error"]["code"], "invalid_request_error", "{case}");
        assert_eq!(parsed["error"]["message"], expected_message, "{case}");
        assert_eq!(
            body.as_deref(),
            Some(original.as_ref()),
            "{case} should not rewrite the body"
        );
        assert!(
            context.get_filter_state::<Exchange>().is_none(),
            "{case} must not arm response processing"
        );
    }
}

#[tokio::test]
async fn rehydrated_previous_response_id_translates_full_history() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "false")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let request_body = json!({
        "model": "gpt-4.1-mini",
        "input": "current input",
        "previous_response_id": "resp_previous",
        "stream": false
    });
    let mut state = ResponsesState::from_request_body(request_body);
    state.history_rehydrated = true;
    state.messages = vec![
        json!({"role": "user", "content": "earlier question"}),
        json!({"role": "assistant", "content": "earlier answer"}),
        json!({"role": "user", "content": "current input"}),
    ]
    .into();
    context.extensions.insert(state);
    let mut body = Some(Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"current input","previous_response_id":"resp_previous","stream":false}"#,
    ));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(
        matches!(action, SelectedUpstreamBodyOutcome::Continue),
        "rehydrated continuation should translate successfully"
    );
    let translated: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(
        translated["messages"],
        json!([
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": "current input"}
        ])
    );
    assert!(
        translated.get("input").is_none(),
        "Responses-only field `input` must be stripped from translated body"
    );
    assert!(
        translated.get("previous_response_id").is_none(),
        "Responses-only field `previous_response_id` must be stripped from translated body"
    );
    assert!(context.get_filter_state::<Exchange>().is_some());
}

#[tokio::test]
async fn translated_request_over_configured_limit_is_rejected() {
    let yaml = serde_yaml::from_str("max_rewritten_body_bytes: 1024").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let request_body = json!({
        "model": "gpt-4.1-mini",
        "input": "x".repeat(1024),
    });
    let encoded = serde_json::to_vec(&request_body).unwrap();
    context
        .extensions
        .insert(ResponsesState::from_request_body(request_body));
    let mut body = Some(Bytes::from(encoded));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("expected rejection");
    };
    assert_eq!(rejection.status, 413);
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "invalid_request_error");
    let message = parsed["error"]["message"].as_str().unwrap();
    assert!(message.contains("exceeds maximum (1024 bytes)"), "{message}");
    assert!(
        message.contains("Shorten `input` or remove unused `tools`"),
        "{message}"
    );
    assert!(
        context.get_filter_state::<Exchange>().is_none(),
        "oversized request must not arm response processing"
    );
    assert!(
        recorded_created_at(&context).is_none(),
        "oversized request must not set created_at"
    );
}

#[tokio::test]
async fn web_search_translation_preserves_canonical_hosted_tool_state() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let request_body = json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "tools": [{
            "type": "web_search",
            "search_context_size": "high",
            "user_location": {"type": "approximate", "country": "FR"}
        }],
        "tool_choice": {"type": "web_search"}
    });
    context
        .extensions
        .insert(ResponsesState::from_request_body(request_body.clone()));
    let mut body = Some(Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"hello","tools":[{"type":"web_search","search_context_size":"high","user_location":{"type":"approximate","country":"FR"}}],"tool_choice":{"type":"web_search"}}"#,
    ));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(matches!(action, SelectedUpstreamBodyOutcome::Continue));
    let translated: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(translated["tools"][0]["function"]["name"], "web_search");
    assert_eq!(
        translated["tool_choice"],
        json!({"type": "function", "function": {"name": "web_search"}})
    );
    let state = context.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(state.tools.as_slice(), request_body["tools"].as_array().unwrap());
    assert_eq!(state.tool_choice, request_body["tool_choice"]);
    assert!(context.get_filter_state::<Exchange>().is_some());
}

#[tokio::test]
async fn lowered_request_body_tools_translate_over_canonical_rich_tools() {
    // Issue #1206: `openai_client_tool_compat` lowers rich client tools (here a
    // `custom` tool) into `request_body["tools"]` only, leaving canonical
    // `state.tools` rich for response-side restore. Chat Completions translation
    // must read the lowered outbound view so a function-only backend receives a
    // valid `function` tool instead of being rejected with `UnsupportedToolType`.
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let mut state = ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "tools": [{"type": "custom", "name": "apply_patch", "description": "edit files"}],
    }));
    // Simulate compat lowering: only the outbound request body is rewritten.
    state.request_body["tools"] = json!([{
        "type": "function",
        "name": "apply_patch",
        "parameters": {"type": "object", "properties": {}},
    }]);
    context.extensions.insert(state);
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1-mini","input":"hello"}"#));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(
        matches!(action, SelectedUpstreamBodyOutcome::Continue),
        "lowered function tools must translate successfully, not reject as UnsupportedToolType"
    );
    let translated: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(
        translated["tools"][0]["type"], "function",
        "the backend must receive the lowered function tool"
    );
    assert_eq!(translated["tools"][0]["function"]["name"], "apply_patch");
    let state = context.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.tools[0]["type"], "custom",
        "translation must not mutate canonical rich tools (needed for response-side restore)"
    );
}

#[tokio::test]
async fn lowered_request_body_tool_choice_translates_over_canonical() {
    // Companion to the tools case: the outbound `tool_choice` in `request_body`
    // must win over the canonical value so a lowered choice reaches the backend.
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let mut state = ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
        "tool_choice": "none",
    }));
    // Compat rewrote only the outbound choice; canonical stays "none".
    state.request_body["tool_choice"] = json!("required");
    context.extensions.insert(state);
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1-mini","input":"hello"}"#));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(matches!(action, SelectedUpstreamBodyOutcome::Continue));
    let translated: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(
        translated["tool_choice"], "required",
        "the lowered outbound tool_choice must win over the canonical value"
    );
    let state = context.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.tool_choice, "none",
        "translation must not mutate the canonical tool_choice"
    );
}

#[tokio::test]
async fn non_compat_state_translation_is_golden_unchanged() {
    // Regression lock for issue #1206's accessor switch: when no filter has lowered
    // tools, `request_body` mirrors canonical state, so reading tools/tool_choice
    // through `request_tools()`/`request_tool_choice()` must produce exactly the same
    // Chat request as reading canonical `state.tools`/`state.tool_choice` did before.
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "tools": [{
            "type": "function",
            "name": "lookup",
            "description": "look things up",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        }],
        "tool_choice": "auto",
    })));
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4.1-mini","input":"hello"}"#));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(matches!(action, SelectedUpstreamBodyOutcome::Continue));
    let translated: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(
        translated["tools"],
        json!([{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "look things up",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }]),
        "non-compat function tools translate to their exact Chat shape through the accessor"
    );
    assert_eq!(
        translated["tool_choice"], "auto",
        "an explicit tool_choice with tools present is preserved verbatim"
    );
}

#[tokio::test]
async fn null_tool_choice_translates_as_absent() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "tools": [{
            "type": "function",
            "name": "lookup",
            "parameters": {"type": "object"},
        }],
        "tool_choice": null,
    })));
    let mut body = Some(Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"hello","tool_choice":null}"#,
    ));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(matches!(action, SelectedUpstreamBodyOutcome::Continue));
    let state = context.extensions.get::<ResponsesState>().unwrap();
    assert_eq!(
        state.tool_choice,
        json!("auto"),
        "canonical tool_choice in ResponsesState must normalize null to auto"
    );
    let translated: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert!(translated.get("tools").is_some());
    assert!(
        translated.get("tool_choice").is_none(),
        "explicit null tool_choice must be omitted from translated Chat Completions request"
    );
}

#[tokio::test]
async fn streaming_translation_error_uses_responses_json_error() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "true")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "stream": true,
        "tools": [{"type": "code_interpreter"}]
    })));
    let mut body = Some(Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"hello","stream":true,"tools":[{"type":"code_interpreter"}]}"#,
    ));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("expected rejection");
    };
    assert_responses_json_translation_error(&rejection);
    assert!(
        context.get_filter_state::<Exchange>().is_none(),
        "streaming translation error must not arm response processing"
    );
    assert!(
        recorded_created_at(&context).is_none(),
        "streaming translation error must not set created_at"
    );
}

#[test]
fn unsupported_reasoning_mode_is_returned_to_client_without_logging_it() {
    const MODE: &str = "reasoning-mode-log-marker";
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "reasoning": {"mode": MODE}
    })));

    let logs = crate::test_utils::capture_log_output(|| {
        let Err(SelectedUpstreamBodyOutcome::Reject(rejection)) =
            translate_canonical_state(&context, &ReasoningOptions::default(), &[])
        else {
            panic!("unsupported reasoning mode must be rejected");
        };
        assert_eq!(rejection.status, 400);
        let body: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
        assert!(body["error"]["message"].as_str().unwrap().contains(MODE));
    });
    assert!(logs.contains("reasoning.mode"), "{logs}");
    assert!(!logs.contains(MODE), "{logs}");
}

fn assert_responses_json_translation_error(rejection: &praxis_filter::Rejection) {
    assert_eq!(rejection.status, 400);
    assert_eq!(
        rejection.headers.iter().find(|(name, _)| name == "content-type"),
        Some(&("content-type".to_owned(), "application/json".to_owned())),
        "a request-phase translation failure returns a JSON error envelope, not an SSE event (issue #1001)"
    );
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["type"], "invalid_request_error");
    assert_eq!(parsed["error"]["code"], "invalid_request_error");
    assert_eq!(
        parsed["error"]["message"],
        "unsupported Responses tool type for Chat Completions translation: code_interpreter. Remove the unsupported entry from `tools` or use an endpoint that supports it."
    );
    assert!(
        parsed["error"]["param"].is_null(),
        "a request-level error carries no param"
    );
}

#[tokio::test]
async fn successful_sse_response_installs_stream_converter() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "true")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_stream")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "stream": true
    })));
    let mut request_body = Some(Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"hello","stream":true}"#,
    ));
    let request_action = filter
        .on_selected_upstream_request_body(&mut context, &mut request_body)
        .await
        .unwrap();
    assert!(
        matches!(request_action, SelectedUpstreamBodyOutcome::Continue),
        "installing the stream converter must let the request continue"
    );
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    response
        .headers
        .insert(http::header::CONTENT_LENGTH, http::HeaderValue::from_static("42"));
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "a successful SSE response must continue for streaming translation"
    );
    // The streaming path stays in Stream mode; it must not buffer the response.
    assert!(
        matches!(context.response_body_mode, BodyMode::Stream),
        "the streaming path must stay in Stream mode and never buffer the response"
    );
    let headers = &context.response_header.as_ref().unwrap().headers;
    // The event-stream media type is preserved and stale framing metadata dropped.
    assert_eq!(headers.get(http::header::CONTENT_TYPE).unwrap(), "text/event-stream");
    assert!(
        !headers.contains_key(http::header::CONTENT_LENGTH),
        "stale Content-Length framing must be dropped from the translated stream"
    );
}

#[tokio::test]
async fn streaming_success_without_response_id_fails_closed() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "true")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    record_created_at(&mut context, 1_700_000_000);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    let FilterAction::Reject(rejection) = action else {
        panic!("expected a fail-closed rejection");
    };
    assert_eq!(rejection.status, 500);
}

#[tokio::test]
async fn non_sse_success_for_streaming_request_is_rejected() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "true")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    let FilterAction::Reject(rejection) = action else {
        panic!("expected an unsupported-representation rejection");
    };
    assert_eq!(
        rejection.status, 502,
        "a streaming client must not receive finite JSON success"
    );
    assert_eq!(
        rejection.headers.iter().find(|(name, _)| name == "content-type"),
        Some(&("content-type".to_owned(), "application/json".to_owned())),
        "the rejection is produced before any stream is committed, so it uses the JSON error envelope",
    );
}

#[tokio::test]
async fn streaming_content_encoded_response_is_rejected() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "true")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    record_created_at(&mut context, 1_700_000_000);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_stream")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    response
        .headers
        .insert(http::header::CONTENT_ENCODING, http::HeaderValue::from_static("gzip"));
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    let FilterAction::Reject(rejection) = action else {
        panic!("expected an unsupported-representation rejection");
    };
    assert_eq!(rejection.status, 502);
}

#[tokio::test]
async fn non_streaming_success_upgrades_to_bounded_buffer() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    response
        .headers
        .insert(http::header::CONTENT_LENGTH, http::HeaderValue::from_static("42"));
    response
        .headers
        .insert(http::header::ETAG, http::HeaderValue::from_static("\"provider\""));
    response
        .headers
        .insert("content-digest", http::HeaderValue::from_static("sha-256=:abc=:"));
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "a finite success must continue for translation"
    );
    assert!(
        matches!(
            context.response_body_mode,
            BodyMode::StreamBuffer {
                max_bytes: Some(67_108_864)
            }
        ),
        "a finite success must use the pipeline's bounded raw transport buffer"
    );
    assert!(
        !context
            .response_header
            .as_ref()
            .unwrap()
            .headers
            .contains_key(http::header::CONTENT_LENGTH),
        "Content-Length must be dropped before the body is retranslated"
    );
    for header in [http::header::ETAG, http::HeaderName::from_static("content-digest")] {
        assert!(
            !context.response_header.as_ref().unwrap().headers.contains_key(&header),
            "a stale representation header must be dropped: {header:?}"
        );
    }
    assert!(
        context.response_headers_modified,
        "dropping response headers must mark them modified"
    );
}

#[tokio::test]
async fn encoded_success_is_rejected_before_response_headers_are_committed() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response
        .headers
        .insert(http::header::CONTENT_ENCODING, http::HeaderValue::from_static("gzip"));
    response.headers.insert(
        http::header::CONTENT_RANGE,
        http::HeaderValue::from_static("bytes 0-41/42"),
    );
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    let FilterAction::Reject(rejection) = action else {
        panic!("encoded finite success should be rejected");
    };
    assert_eq!(rejection.status, 502);
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "server_error");
}

#[tokio::test]
async fn partial_content_success_is_rejected_before_response_headers_are_committed() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.status = StatusCode::PARTIAL_CONTENT;
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    let FilterAction::Reject(rejection) = action else {
        panic!("partial finite success should be rejected");
    };
    assert_eq!(rejection.status, 502);
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "server_error");
}

#[tokio::test]
async fn non_ok_sse_response_fails_closed_instead_of_leaking_chat_framing() {
    // A non-`200` SSE body is a provider-side error stream in Chat Completions
    // framing. Passing it through unmodified would leak Chat-format events to a
    // Responses client, so it must fail closed with a normalized error instead.
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.status = StatusCode::INTERNAL_SERVER_ERROR;
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    let FilterAction::Reject(rejection) = action else {
        panic!("a non-200 SSE error stream must fail closed, not pass through raw Chat framing");
    };
    assert_eq!(rejection.status, 502);
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "server_error");
}

#[tokio::test]
async fn sse_response_for_non_streaming_request_is_rejected() {
    // A `stream:false` client (no streaming metadata) must never have SSE
    // conversion installed: an event-stream body cannot satisfy the finite
    // contract, so the filter fails closed with a finite server error instead
    // of translating it into a Responses event stream the client never asked
    // for.
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    let FilterAction::Reject(rejection) = action else {
        panic!("an SSE body for a non-streaming request should be rejected");
    };
    assert_eq!(rejection.status, 502);
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "server_error");
    // The finite reject must be a JSON error body, not an SSE error event.
    assert!(
        !parsed["error"]["message"].as_str().unwrap().is_empty(),
        "the finite reject must carry a non-empty JSON error message"
    );
}

#[tokio::test]
async fn redirect_response_is_not_treated_as_provider_error() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.status = StatusCode::TEMPORARY_REDIRECT;
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "a redirect must pass through unchanged"
    );
    assert!(
        matches!(context.response_body_mode, BodyMode::Stream),
        "a redirect response must not be buffered"
    );
    assert!(
        exchange(&context).response.is_none(),
        "a redirect must not capture a response status for translation"
    );
    assert!(
        !context.response_headers_modified,
        "a redirect must not modify response headers"
    );
}

#[tokio::test]
async fn response_cleanup_without_headers_does_not_arm_body_processing() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);

    let action = filter.on_response(&mut context).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "cleanup without response headers must continue"
    );
    assert!(
        matches!(context.response_body_mode, BodyMode::Stream),
        "cleanup without headers must leave the body in Stream mode"
    );
    assert!(
        exchange(&context).response.is_none(),
        "cleanup without headers must not capture a response status"
    );
}

#[tokio::test]
async fn finite_json_error_for_streaming_request_upgrades_to_buffer() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "true")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.status = StatusCode::BAD_REQUEST;
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "a finite JSON error for a streaming request must continue"
    );
    assert!(
        matches!(context.response_body_mode, BodyMode::StreamBuffer { .. }),
        "a finite JSON error for a streaming request must upgrade to a bounded buffer"
    );
}

#[tokio::test]
async fn sse_error_response_fails_closed() {
    // A non-`200` SSE error stream carries Chat Completions framing; forwarding
    // it verbatim would leak that framing to a Responses client, so it must fail
    // closed with a normalized error rather than pass through as a stream.
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.status = StatusCode::BAD_REQUEST;
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    context.response_header = Some(response);

    let action = filter.on_response(&mut context).await.unwrap();

    let FilterAction::Reject(rejection) = action else {
        panic!("a non-200 SSE error stream must fail closed");
    };
    assert_eq!(rejection.status, 502);
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "server_error");
}

#[tokio::test]
async fn non_streaming_chat_response_becomes_response_resource() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let fixed_time = FixedTimeSource::new(Duration::from_secs(1_700_000_000));
    let mut context = filter_context(&request);
    context.time_source = &fixed_time;
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "false")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_test_123")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let request_value = json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "previous_response_id": "resp_previous",
        "stream": false
    });
    let mut state = ResponsesState::from_request_body(request_value);
    state.history_rehydrated = true;
    context.extensions.insert(state);
    let mut request_body = Some(Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"hello","stream":false}"#,
    ));
    let request_action = filter
        .on_selected_upstream_request_body(&mut context, &mut request_body)
        .await
        .unwrap();
    assert!(
        matches!(request_action, SelectedUpstreamBodyOutcome::Continue),
        "a rehydrated finite create request must continue"
    );
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    response
        .headers
        .insert(http::header::CONTENT_LENGTH, http::HeaderValue::from_static("999"));
    context.response_header = Some(response);
    let response_action = filter.on_response(&mut context).await.unwrap();
    assert!(
        matches!(response_action, FilterAction::Continue),
        "a finite JSON success response must continue for translation"
    );
    let response = context.response_header.as_ref().unwrap();
    assert_eq!(response.status, StatusCode::OK);
    assert_eq!(
        response.headers.get(http::header::CONTENT_TYPE).unwrap(),
        "application/json"
    );
    assert!(
        !response.headers.contains_key(http::header::CONTENT_LENGTH),
        "Content-Length must be dropped before the body is retranslated"
    );
    assert!(
        context.response_headers_modified,
        "retranslating the response must mark headers modified"
    );
    context.response_header = None;
    let mut response_body = Some(Bytes::from_static(
        br#"{"id":"chatcmpl_1","object":"chat.completion","model":"gpt-4.1-mini","choices":[{"index":0,"message":{"role":"assistant","content":"Hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#,
    ));

    let body_action = filter
        .on_response_body(&mut context, &mut response_body, true)
        .await
        .unwrap();

    assert!(
        matches!(body_action, FilterAction::Continue),
        "translating a finite success body must continue"
    );
    let translated: serde_json::Value = serde_json::from_slice(response_body.as_deref().unwrap()).unwrap();
    assert_eq!(translated["id"], "resp_test_123");
    assert_eq!(translated["object"], "response");
    assert_eq!(translated["previous_response_id"], "resp_previous");
    assert_eq!(translated["output"][0]["content"][0]["text"], "Hello");
    assert_eq!(translated["usage"]["input_tokens"], 3);
    assert_eq!(translated["usage"]["output_tokens"], 2);
}

#[tokio::test]
async fn non_streaming_response_echoes_array_input_moved_out_of_request_body() {
    // #1618 moves `input` out of `request_body` at state init, so the synthesized
    // Responses resource must echo it from the shared history instead. Regression
    // guard for the inference-fixture replay that caught an empty `input` echo.
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let fixed_time = FixedTimeSource::new(Duration::from_secs(1_700_000_000));
    let mut context = filter_context(&request);
    context.time_source = &fixed_time;
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "false")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_echo_input")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let input = json!([{"role": "user", "content": [{"type": "input_text", "text": "What is 2+2?"}]}]);
    let request_value = json!({"model": "gpt-4.1-mini", "input": input, "stream": false});
    let state = ResponsesState::from_request_body(request_value);
    assert!(
        state.request_body.get("input").is_none(),
        "precondition: #1618 strips input from request_body"
    );
    context.extensions.insert(state);
    let mut request_body = Some(Bytes::from(
        serde_json::to_vec(&json!({"model": "gpt-4.1-mini", "input": input, "stream": false})).unwrap(),
    ));
    assert!(matches!(
        filter
            .on_selected_upstream_request_body(&mut context, &mut request_body)
            .await
            .unwrap(),
        SelectedUpstreamBodyOutcome::Continue
    ));
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);
    assert!(matches!(
        filter.on_response(&mut context).await.unwrap(),
        FilterAction::Continue
    ));
    context.response_header = None;
    let mut response_body = Some(Bytes::from_static(
        br#"{"id":"chatcmpl_1","object":"chat.completion","model":"gpt-4.1-mini","choices":[{"index":0,"message":{"role":"assistant","content":"4"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}"#,
    ));

    let body_action = filter
        .on_response_body(&mut context, &mut response_body, true)
        .await
        .unwrap();

    assert!(matches!(body_action, FilterAction::Continue));
    let translated: serde_json::Value = serde_json::from_slice(response_body.as_deref().unwrap()).unwrap();
    assert_eq!(
        translated["input"], input,
        "the resource must echo the array input reconstructed from state, not an empty value"
    );
}

#[tokio::test]
async fn chat_file_search_function_call_becomes_responses_function_call() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let fixed_time = FixedTimeSource::new(Duration::from_secs(1_700_000_000));
    let mut context = filter_context(&request);
    context.time_source = &fixed_time;
    let request_value = json!({
        "model": "chat-only-model",
        "input": "find revenue",
        "stream": false,
        "store": false,
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_q4"]}],
        "tool_choice": {"type": "file_search"}
    });
    let mut state = ResponsesState::from_request_body(request_value);
    state.response_id = Some("resp_file_search".to_owned());
    context.extensions.insert(state);
    let mut request_body = Some(Bytes::from_static(
        br#"{"model":"chat-only-model","input":"find revenue"}"#,
    ));
    let request_action = filter
        .on_selected_upstream_request_body(&mut context, &mut request_body)
        .await
        .unwrap();
    assert!(matches!(request_action, SelectedUpstreamBodyOutcome::Continue));

    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);
    let response_action = filter.on_response(&mut context).await.unwrap();
    assert!(matches!(response_action, FilterAction::Continue));
    context.response_header = None;
    let mut response_body = Some(Bytes::from_static(
        br#"{"id":"chatcmpl_search","object":"chat.completion","model":"chat-only-model","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_search","type":"function","function":{"name":"file_search","arguments":"{\"query\":\"Q4 revenue\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}"#,
    ));

    let body_action = filter
        .on_response_body(&mut context, &mut response_body, true)
        .await
        .unwrap();

    assert!(matches!(body_action, FilterAction::Continue));
    let translated: serde_json::Value = serde_json::from_slice(response_body.as_deref().unwrap()).unwrap();
    assert_eq!(translated["id"], "resp_file_search");
    assert_eq!(translated["tools"][0]["type"], "file_search");
    assert_eq!(translated["output"][0]["type"], "function_call");
    assert_eq!(translated["output"][0]["name"], "file_search");
    assert_eq!(translated["output"][0]["arguments"], "{\"query\":\"Q4 revenue\"}");
}

#[tokio::test]
async fn buffered_file_search_echo_uses_hosted_tools_after_backend_lowering() {
    // Reproduces the state left by openai_file_search_dispatch: request_body carries
    // the private lowered `file_search` function destined for the backend, while
    // state.tools/state.tool_choice retain the client's hosted declaration. The
    // client-visible response must echo the hosted file_search tool and forced
    // choice, never the private function shim.
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let fixed_time = FixedTimeSource::new(Duration::from_secs(1_700_000_000));
    let mut context = filter_context(&request);
    context.time_source = &fixed_time;
    let request_value = json!({
        "model": "chat-only-model",
        "input": "find revenue",
        "stream": false,
        "store": false,
        "tools": [{"type": "file_search", "vector_store_ids": ["vs_q4"]}],
        "tool_choice": {"type": "file_search"}
    });
    let mut state = ResponsesState::from_request_body(request_value);
    state.response_id = Some("resp_file_search".to_owned());
    // openai_file_search_dispatch lowers request_body in place before this filter runs.
    state.request_body["tools"] = json!([{
        "type": "function",
        "name": "file_search",
        "description": "Search the configured vector stores for relevant files.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        },
        "strict": true
    }]);
    state.request_body["tool_choice"] = json!({"type": "function", "name": "file_search"});
    context.extensions.insert(state);
    let mut request_body = Some(Bytes::from_static(
        br#"{"model":"chat-only-model","input":"find revenue"}"#,
    ));
    let request_action = filter
        .on_selected_upstream_request_body(&mut context, &mut request_body)
        .await
        .unwrap();
    assert!(matches!(request_action, SelectedUpstreamBodyOutcome::Continue));

    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);
    let response_action = filter.on_response(&mut context).await.unwrap();
    assert!(matches!(response_action, FilterAction::Continue));
    context.response_header = None;
    let mut response_body = Some(Bytes::from_static(
        br#"{"id":"chatcmpl_search","object":"chat.completion","model":"chat-only-model","choices":[{"index":0,"message":{"role":"assistant","content":"Revenue was strong."},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}"#,
    ));

    let body_action = filter
        .on_response_body(&mut context, &mut response_body, true)
        .await
        .unwrap();

    assert!(matches!(body_action, FilterAction::Continue));
    let translated: serde_json::Value = serde_json::from_slice(response_body.as_deref().unwrap()).unwrap();
    assert_eq!(
        translated["tools"][0]["type"], "file_search",
        "response must echo the hosted file_search tool, not the lowered private function"
    );
    assert_eq!(
        translated["tools"][0]["vector_store_ids"],
        json!(["vs_q4"]),
        "hosted vector_store_ids must survive into the client-visible echo"
    );
    assert_eq!(
        translated["tool_choice"],
        json!({"type": "file_search"}),
        "forced hosted tool_choice must be echoed, not the lowered private function choice"
    );
}

#[tokio::test]
async fn malformed_success_aborts_after_headers_are_sent() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    record_created_at(&mut context, 1_700_000_000);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_test_123")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello"
    })));
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);
    assert!(
        matches!(filter.on_response(&mut context).await.unwrap(), FilterAction::Continue),
        "a malformed finite success must continue at the header stage"
    );
    context.response_header = None;
    let mut body = Some(Bytes::from_static(b"not-json"));

    let error = filter
        .on_response_body(&mut context, &mut body, true)
        .await
        .unwrap_err();

    assert!(
        error.to_string().contains("invalid Chat Completions response"),
        "a malformed Chat body must abort with an invalid-response error"
    );
    assert_eq!(body.as_deref(), Some(b"not-json".as_slice()));
}

#[tokio::test]
async fn malformed_success_shape_aborts_after_headers_are_sent() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    record_created_at(&mut context, 1_700_000_000);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_test_123")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello"
    })));
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);
    assert!(matches!(
        filter.on_response(&mut context).await.unwrap(),
        FilterAction::Continue
    ));
    context.response_header = None;
    let original = Bytes::from_static(b"{}");
    let mut body = Some(original.clone());

    let error = filter
        .on_response_body(&mut context, &mut body, true)
        .await
        .unwrap_err();

    assert!(error.to_string().contains("choices must be an array"));
    assert_eq!(body.as_deref(), Some(original.as_ref()));
}

#[tokio::test]
async fn multiple_choice_success_aborts_after_headers_are_sent() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    record_created_at(&mut context, 1_700_000_000);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_test_123")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello"
    })));
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);
    assert!(matches!(
        filter.on_response(&mut context).await.unwrap(),
        FilterAction::Continue
    ));
    context.response_header = None;
    // Two valid choices must fail closed rather than translate into a
    // Responses resource that silently drops the second choice.
    let original = Bytes::from_static(
        br#"{"id":"chatcmpl-multi","object":"chat.completion","created":0,"model":"m","choices":[{"finish_reason":"stop","index":0,"message":{"role":"assistant","content":"first"}},{"finish_reason":"stop","index":1,"message":{"role":"assistant","content":"second"}}]}"#,
    );
    let mut body = Some(original.clone());

    let error = filter
        .on_response_body(&mut context, &mut body, true)
        .await
        .unwrap_err();

    assert!(
        error.to_string().contains("choices must contain exactly one choice"),
        "{error}"
    );
    assert_eq!(body.as_deref(), Some(original.as_ref()));
}

#[tokio::test]
async fn finite_provider_error_uses_captured_status_without_mutable_headers() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.status = StatusCode::TOO_MANY_REQUESTS;
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    response
        .headers
        .insert(http::header::CONTENT_ENCODING, http::HeaderValue::from_static("gzip"));
    response.headers.insert(
        http::header::CONTENT_RANGE,
        http::HeaderValue::from_static("bytes 0-41/42"),
    );
    context.response_header = Some(response);
    assert!(
        matches!(filter.on_response(&mut context).await.unwrap(), FilterAction::Continue),
        "a finite provider error must continue at the header stage"
    );
    assert!(
        !context
            .response_header
            .as_ref()
            .unwrap()
            .headers
            .contains_key(http::header::CONTENT_ENCODING),
        "Content-Encoding must be dropped from a normalized provider error"
    );
    assert!(
        !context
            .response_header
            .as_ref()
            .unwrap()
            .headers
            .contains_key(http::header::CONTENT_RANGE),
        "Content-Range must be dropped from a normalized provider error"
    );
    context.response_header = None;
    let mut body = Some(Bytes::from_static(
        br#"{"error":{"code":"rate_limit_exceeded","message":"slow down"}}"#,
    ));

    let action = filter.on_response_body(&mut context, &mut body, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "normalizing a finite provider error body must continue"
    );
    let parsed: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "rate_limit_exceeded");
    assert_eq!(parsed["error"]["type"], "rate_limit_exceeded");
    assert_eq!(parsed["error"]["message"], "slow down");
    assert!(
        parsed["error"]["param"].is_null(),
        "a normalized provider error carries no param"
    );
}

#[tokio::test]
async fn finite_provider_error_without_a_code_takes_it_from_the_captured_status() {
    let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.status = StatusCode::TOO_MANY_REQUESTS;
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);
    assert!(matches!(
        filter.on_response(&mut context).await.unwrap(),
        FilterAction::Continue
    ));
    context.response_header = None;
    let mut body = Some(Bytes::from_static(br#"{"error":{"message":"slow down"}}"#));

    let action = filter.on_response_body(&mut context, &mut body, true).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    let parsed: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(
        parsed["error"]["code"], "rate_limit_exceeded",
        "the 429 seen with the headers names a code the provider left out"
    );
}

#[tokio::test]
async fn expanded_provider_error_falls_back_within_configured_limit() {
    let yaml = serde_yaml::from_str("max_rewritten_body_bytes: 1024").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.status = StatusCode::BAD_REQUEST;
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);
    assert!(
        matches!(filter.on_response(&mut context).await.unwrap(), FilterAction::Continue),
        "an oversized-fallback provider error must continue at the header stage"
    );
    context.response_header = None;
    let provider_body = serde_json::to_vec(&json!({
        "error": {
            "code": "invalid_prompt",
            "message": "x".repeat(950)
        }
    }))
    .unwrap();
    assert!(
        provider_body.len() <= 1024,
        "the crafted provider error body must fit within the configured limit"
    );
    let mut body = Some(Bytes::from(provider_body));

    let action = filter.on_response_body(&mut context, &mut body, true).await.unwrap();

    assert!(
        matches!(action, FilterAction::Continue),
        "normalizing the provider error must continue"
    );
    assert!(
        body.as_ref().unwrap().len() <= 1024,
        "the normalized error body must stay within max_body_bytes"
    );
    let parsed: serde_json::Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["message"], "upstream provider returned an error");
}

#[tokio::test]
async fn oversized_translated_success_aborts_after_headers_are_sent() {
    let yaml = serde_yaml::from_str("max_rewritten_body_bytes: 1024").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    arm(&mut context);
    record_created_at(&mut context, 1_700_000_000);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_test_123")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello"
    })));
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);
    assert!(
        matches!(filter.on_response(&mut context).await.unwrap(), FilterAction::Continue),
        "an oversized translated success must continue at the header stage"
    );
    context.response_header = None;
    let provider_body = json!({
        "id": "chatcmpl_large",
        "object": "chat.completion",
        "model": "gpt-4.1-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "x".repeat(2_048)},
            "finish_reason": "stop"
        }]
    });
    let mut body = Some(Bytes::from(serde_json::to_vec(&provider_body).unwrap()));

    let error = filter
        .on_response_body(&mut context, &mut body, true)
        .await
        .unwrap_err();

    assert!(
        error.to_string().contains("translated response exceeds maximum size"),
        "an oversized translated success must abort with a size-limit error"
    );
}

#[tokio::test]
async fn successful_sse_chunks_translate_to_responses_events() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "true")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_stream")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let mut state = ResponsesState::from_request_body(json!({
        "model": "gpt-4.1-mini",
        "input": "hello",
        "stream": true,
        "tool_choice": "auto"
    }));
    state.citation_files.insert("file-q4".to_owned(), "q4.txt".to_owned());
    state.original_tool_choice = Some(json!({"type": "web_search"}));
    state.simple_budget = SimpleBudget::new_with_store(8_388_608, 2_000, false);
    context.extensions.insert(state);
    let mut request_body = Some(Bytes::from_static(
        br#"{"model":"gpt-4.1-mini","input":"hello","stream":true}"#,
    ));
    let request_action = filter
        .on_selected_upstream_request_body(&mut context, &mut request_body)
        .await
        .unwrap();
    assert!(
        matches!(request_action, SelectedUpstreamBodyOutcome::Continue),
        "installing the stream converter must let the streaming request continue"
    );
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    context.response_header = Some(response);
    let response_action = filter.on_response(&mut context).await.unwrap();
    assert!(
        matches!(response_action, FilterAction::Continue),
        "streaming response should continue for SSE translation"
    );
    assert!(
        matches!(context.response_body_mode, BodyMode::Stream),
        "streaming response must be processed in stream mode"
    );
    context.response_header = None;

    let chunks: [(&[u8], bool); 3] = [
        (
            b"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<|file-q4|>Hello\"}}]}\n\n",
            false,
        ),
        (
            b"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4.1-mini\",\"choices\":[{\"index\":0,\"delta\":{\"annotations\":[{\"type\":\"url_citation\",\"url_citation\":{\"start_index\":11,\"end_index\":16,\"url\":\"https://example.com\",\"title\":\"Example\"}}]},\"finish_reason\":\"stop\"}]}\n\n",
            false,
        ),
        (b"data: [DONE]\n\n", true),
    ];
    let mut emitted = Vec::new();
    for (chunk, end_of_stream) in chunks {
        let mut body = Some(Bytes::copy_from_slice(chunk));
        let action = filter
            .on_response_body(&mut context, &mut body, end_of_stream)
            .await
            .unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "each translated stream chunk should continue"
        );
        if let Some(bytes) = body {
            emitted.extend_from_slice(&bytes);
        }
    }

    let text = String::from_utf8(emitted).unwrap();
    // The provider Chat framing never leaks into the translated stream.
    assert!(
        !text.contains("chat.completion.chunk"),
        "provider Chat chunk framing must not leak into the translated stream: {text}"
    );
    assert!(
        !text.contains("[DONE]"),
        "the Chat [DONE] sentinel must not leak into the translated stream: {text}"
    );
    // The canonical Responses lifecycle is emitted, ending with the terminal.
    assert!(
        text.contains("event: response.created\n"),
        "translated stream must emit response.created: {text}"
    );
    assert!(
        text.contains("event: response.output_text.delta\n"),
        "translated stream must emit response.output_text.delta: {text}"
    );
    assert!(
        text.contains("event: response.completed\n"),
        "translated stream must end with response.completed: {text}"
    );
    // The message item id follows the finite convention (response + chat id).
    assert!(
        text.contains("\"item_id\":\"msg_resp_stream_chatcmpl_1\""),
        "translated message item id must follow the finite convention: {text}"
    );

    let completed = text
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.completed\n"))
        .unwrap();
    let data = completed.lines().nth(1).unwrap().strip_prefix("data: ").unwrap();
    let parsed: serde_json::Value = serde_json::from_str(data).unwrap();
    assert_eq!(parsed["response"]["status"], "completed");
    let part = &parsed["response"]["output"][0]["content"][0];
    assert_eq!(part["text"], "Hello");
    let citation_event = text
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.output_text.annotation.added\n"))
        .unwrap();
    let data = citation_event.lines().nth(1).unwrap().strip_prefix("data: ").unwrap();
    let citation: serde_json::Value = serde_json::from_str(data).unwrap();
    assert_eq!(citation["annotation"], part["annotations"][0]);
    assert_eq!(citation["annotation"]["start_index"], 0);
    assert_eq!(citation["annotation"]["end_index"], 5);
    let state = context.extensions.get::<ResponsesState>().unwrap();
    assert!(
        state
            .streamed_file_citation_rewrites
            .contains("msg_resp_stream_chatcmpl_1")
    );
    assert_eq!(
        parsed["response"]["tool_choice"],
        json!({"type": "web_search"}),
        "streaming snapshots must preserve the client's original tool choice across internal rounds",
    );
}

#[test]
fn nested_valid_response_code_and_message_are_preserved() {
    let normalized = normalize_provider_error(
        StatusCode::TOO_MANY_REQUESTS,
        br#"{"error":{"code":"rate_limit_exceeded","message":"slow down"}}"#,
    );
    assert_eq!(normalized.code, "rate_limit_exceeded");
    assert_eq!(normalized.message, "slow down");
}

#[test]
fn direct_invalid_base64_code_is_mapped() {
    let normalized = normalize_provider_error(
        StatusCode::BAD_REQUEST,
        br#"{"code":"invalid_base64","message":"bad image"}"#,
    );
    assert_eq!(normalized.code, "invalid_base64_image");
    assert_eq!(normalized.message, "bad image");
}

#[test]
fn unknown_client_error_falls_back_to_invalid_prompt() {
    let normalized = normalize_provider_error(
        StatusCode::UNPROCESSABLE_ENTITY,
        br#"{"error":{"code":"backend_specific","message":"bad request"}}"#,
    );
    assert_eq!(normalized.code, "invalid_prompt");
    assert_eq!(normalized.message, "bad request");
}

#[test]
fn code_less_rate_limit_uses_rate_limit_error_code() {
    let normalized = normalize_provider_error(StatusCode::TOO_MANY_REQUESTS, br#"{"error":{"message":"slow down"}}"#);
    assert_eq!(normalized.code, "rate_limit_exceeded");
    assert_eq!(normalized.message, "slow down");
}

#[test]
fn authentication_errors_do_not_masquerade_as_invalid_prompts() {
    for status in [StatusCode::UNAUTHORIZED, StatusCode::FORBIDDEN] {
        let normalized = normalize_provider_error(status, br#"{"error":{"message":"access denied"}}"#);
        assert_eq!(normalized.code, "server_error");
        assert_eq!(normalized.message, "access denied");
    }
}

#[test]
fn malformed_server_error_falls_back_without_reflecting_body() {
    let normalized = normalize_provider_error(StatusCode::BAD_GATEWAY, b"private upstream details");
    assert_eq!(normalized.code, "server_error");
    assert_eq!(normalized.message, "upstream provider returned an error");
}

#[test]
fn reasoning_dialect_config_parses() {
    let yaml = serde_yaml::from_str("reasoning:\n  dialect: vllm\n  max_reasoning_bytes: 1024").unwrap();

    assert!(ResponsesToChatCompletionsFilter::from_config(&yaml).is_ok());
}

#[test]
fn default_reasoning_dialect_is_none() {
    let yaml = serde_yaml::from_str("{}").unwrap();

    assert!(ResponsesToChatCompletionsFilter::from_config(&yaml).is_ok());
}

#[test]
fn zero_max_reasoning_bytes_is_rejected() {
    let yaml = serde_yaml::from_str("reasoning:\n  dialect: vllm\n  max_reasoning_bytes: 0").unwrap();

    assert!(ResponsesToChatCompletionsFilter::from_config(&yaml).is_err());
}

#[test]
fn max_reasoning_bytes_exceeding_body_limit_is_rejected() {
    let yaml =
        serde_yaml::from_str("max_body_bytes: 1024\nreasoning:\n  dialect: vllm\n  max_reasoning_bytes: 2048").unwrap();

    assert!(ResponsesToChatCompletionsFilter::from_config(&yaml).is_err());
}

#[test]
fn unknown_reasoning_config_key_is_rejected() {
    let yaml = serde_yaml::from_str("reasoning:\n  dialect: vllm\n  unexpected: true").unwrap();

    assert!(ResponsesToChatCompletionsFilter::from_config(&yaml).is_err());
}

#[tokio::test]
async fn reasoning_summary_auto_request_is_accepted_as_best_effort() {
    // Codex CLI >= 0.166.0 sends `reasoning.summary: "auto"` for every model,
    // so the translated route must accept it; the backend without a
    // safe-summary contract simply produces no summary items.
    let yaml = serde_yaml::from_str("reasoning:\n  dialect: vllm").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "deepseek-r1",
        "input": "hello",
        "reasoning": {"summary": "auto"}
    })));
    let mut body = Some(Bytes::from_static(
        br#"{"model":"deepseek-r1","input":"hello","reasoning":{"summary":"auto"}}"#,
    ));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    assert!(
        matches!(action, SelectedUpstreamBodyOutcome::Continue),
        "auto summary is a best-effort request and must translate"
    );
}

#[tokio::test]
async fn reasoning_summary_explicit_value_is_rejected_for_dialect_without_safe_summary() {
    let yaml = serde_yaml::from_str("reasoning:\n  dialect: vllm").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "deepseek-r1",
        "input": "hello",
        "reasoning": {"summary": "concise"}
    })));
    let mut body = Some(Bytes::from_static(
        br#"{"model":"deepseek-r1","input":"hello","reasoning":{"summary":"concise"}}"#,
    ));

    let action = filter
        .on_selected_upstream_request_body(&mut context, &mut body)
        .await
        .unwrap();

    let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
        panic!("expected rejection");
    };
    assert_eq!(rejection.status, 400);
    let parsed: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(parsed["error"]["code"], "invalid_request_error");
    assert!(
        context.get_filter_state::<Exchange>().is_none(),
        "summary rejection must not arm response processing"
    );
}

#[tokio::test]
async fn vllm_reasoning_content_is_extracted_end_to_end() {
    let yaml = serde_yaml::from_str("reasoning:\n  dialect: vllm").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let fixed_time = FixedTimeSource::new(Duration::from_secs(1_700_000_000));
    let mut context = filter_context(&request);
    context.time_source = &fixed_time;
    context
        .filter_metadata
        .insert("openai_responses_request.format", "openai_responses")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("openai_responses_request.stream", "false")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_reasoning_1")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    let request_value = json!({
        "model": "deepseek-r1",
        "input": "hello",
        "reasoning": {"effort": "medium"},
        "stream": false
    });
    context
        .extensions
        .insert(ResponsesState::from_request_body(request_value));
    let mut request_body = Some(Bytes::from_static(
        br#"{"model":"deepseek-r1","input":"hello","reasoning":{"effort":"medium"},"stream":false}"#,
    ));
    let request_action = filter
        .on_selected_upstream_request_body(&mut context, &mut request_body)
        .await
        .unwrap();
    assert!(matches!(request_action, SelectedUpstreamBodyOutcome::Continue));
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);
    assert!(matches!(
        filter.on_response(&mut context).await.unwrap(),
        FilterAction::Continue
    ));
    context.response_header = None;
    // vLLM emits `reasoning` and sets the deprecated `reasoning_content` alias to null.
    // extraction must read the current field.
    let mut response_body = Some(Bytes::from_static(
        br#"{"id":"chatcmpl_1","object":"chat.completion","model":"deepseek-r1","choices":[{"index":0,"message":{"role":"assistant","content":"The answer is 4.","reasoning":"2 plus 2 is 4.","reasoning_content":null},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":8,"total_tokens":18,"completion_tokens_details":{"reasoning_tokens":5}}}"#,
    ));

    let body_action = filter
        .on_response_body(&mut context, &mut response_body, true)
        .await
        .unwrap();

    assert!(matches!(body_action, FilterAction::Continue));
    let translated: serde_json::Value = serde_json::from_slice(response_body.as_deref().unwrap()).unwrap();
    assert_eq!(translated["output"][0]["type"], "reasoning");
    assert_eq!(translated["output"][0]["id"], "rs_resp_reasoning_1_chatcmpl_1");
    assert_eq!(translated["output"][0]["content"][0]["type"], "reasoning_text");
    assert_eq!(translated["output"][0]["content"][0]["text"], "2 plus 2 is 4.");
    assert_eq!(translated["output"][0]["summary"], json!([]));
    assert_eq!(translated["output"][1]["type"], "message");
    assert_eq!(translated["output"][1]["content"][0]["text"], "The answer is 4.");
    assert_eq!(translated["reasoning"]["effort"], "medium");
    assert_eq!(translated["usage"]["output_tokens_details"]["reasoning_tokens"], 5);
}

#[tokio::test]
async fn default_dialect_leaves_reasoning_content_unextracted() {
    let yaml = serde_yaml::from_str("{}").unwrap();
    let filter = ResponsesToChatCompletionsFilter::from_config(&yaml).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let fixed_time = FixedTimeSource::new(Duration::from_secs(1_700_000_000));
    let mut context = filter_context(&request);
    context.time_source = &fixed_time;
    arm(&mut context);
    record_created_at(&mut context, 1_700_000_000);
    context
        .filter_metadata
        .insert("responses.response_id", "resp_plain_1")
        .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    context.extensions.insert(ResponsesState::from_request_body(json!({
        "model": "deepseek-r1",
        "input": "hello"
    })));
    let response = Box::leak(Box::new(crate::test_utils::make_response()));
    response.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    context.response_header = Some(response);
    assert!(matches!(
        filter.on_response(&mut context).await.unwrap(),
        FilterAction::Continue
    ));
    context.response_header = None;
    let mut response_body = Some(Bytes::from_static(
        br#"{"id":"chatcmpl_1","object":"chat.completion","model":"deepseek-r1","choices":[{"index":0,"message":{"role":"assistant","content":"answer","reasoning_content":"hidden"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
    ));

    let body_action = filter
        .on_response_body(&mut context, &mut response_body, true)
        .await
        .unwrap();

    assert!(matches!(body_action, FilterAction::Continue));
    let translated: serde_json::Value = serde_json::from_slice(response_body.as_deref().unwrap()).unwrap();
    let output = translated["output"].as_array().unwrap();
    assert_eq!(output.len(), 1);
    assert_eq!(output[0]["type"], "message");
    assert!(output.iter().all(|item| item["type"] != "reasoning"));
}

#[test]
fn translated_late_reasoning_tracks_each_round_in_request_state() {
    use std::fmt::Write as _;

    let config: super::config::ResponsesToChatCompletionsConfig =
        serde_yaml::from_str("reasoning:\n  dialect: vllm").unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
    let mut context = filter_context(&request);
    let mut state = ResponsesState::from_request_body(json!({"model": "m", "input": "hello", "stream": true}));
    state
        .accumulated_output
        .push(json!({"type": "message", "role": "assistant", "content": "earlier turn"}));
    context.extensions.insert(state);
    for _ in 0..2 {
        let converter =
            super::stream::StreamConverter::new("resp_shared".to_owned(), 0, config.stream_limits(), config.reasoning);
        context.insert_filter_state(Exchange {
            created_at: None,
            response: Some(ResponseTranslation::Stream(Some(Box::new(converter)))),
        });
        let mut provider = String::new();
        for delta in [
            json!({"content": "answer"}),
            json!({"reasoning": "thought"}),
            json!({"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}),
        ] {
            write!(
                provider,
                "data: {}\n\n",
                json!({
                    "id": "chatcmpl_shared", "object": "chat.completion.chunk", "model": "m",
                    "choices": [{"index": 0, "delta": delta}]
                })
            )
            .unwrap();
        }
        provider.push_str(
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n",
        );
        let mut body = Some(Bytes::from(provider));
        assert!(matches!(
            ResponsesToChatCompletionsFilter::transform_stream_response(&mut context, &mut body, false).unwrap(),
            FilterAction::Continue
        ));
        let terminal: serde_json::Value = std::str::from_utf8(body.as_ref().unwrap())
            .unwrap()
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).unwrap())
            .next_back()
            .unwrap();
        // EOF is a later callback, after the successful terminal was emitted.
        assert!(matches!(
            ResponsesToChatCompletionsFilter::transform_stream_response(&mut context, &mut None, true).unwrap(),
            FilterAction::Continue
        ));
        let state = context.extensions.get_mut::<ResponsesState>().unwrap();
        state
            .accumulated_output
            .extend(terminal["response"]["output"].as_array().unwrap().iter().cloned());
    }
    assert_eq!(
        context
            .extensions
            .get::<ResponsesState>()
            .unwrap()
            .translated_reasoning_replay,
        [1..=2, 4..=5]
    );
}

#[tokio::test]
async fn access_programs_is_rejected_before_chat_translation() {
    for selection in [
        json!({}),
        json!({"cyber": "standard"}),
        json!({"cyber": "daybreak_blue"}),
        json!({"cyber": "daybreak_red"}),
        json!(null),
    ] {
        let filter = ResponsesToChatCompletionsFilter::from_config(&serde_yaml::Value::Null).unwrap();
        let request = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
        let mut context = filter_context(&request);
        context
            .filter_metadata
            .insert("openai_responses_request.format", "openai_responses")
            .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
        let request_body = json!({"model": "m", "input": "hello", "access_programs": selection});
        let mut body = Some(Bytes::from(serde_json::to_vec(&request_body).unwrap()));
        context
            .extensions
            .insert(ResponsesState::from_request_body(request_body));
        let action = filter
            .on_selected_upstream_request_body(&mut context, &mut body)
            .await
            .unwrap();
        let SelectedUpstreamBodyOutcome::Reject(rejection) = action else {
            panic!("expected access_programs rejection");
        };
        assert_eq!(rejection.status, 400);
        let error: serde_json::Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
        assert_eq!(error["error"]["type"], "invalid_request_error");
        assert_eq!(error["error"]["code"], "invalid_request_error");
        assert!(error["error"]["message"].as_str().unwrap().contains("access_programs"));
        assert!(context.get_filter_state::<Exchange>().is_none());
    }
}
