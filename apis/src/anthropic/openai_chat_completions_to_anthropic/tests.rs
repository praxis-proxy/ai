// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

use base64::{Engine as _, engine::general_purpose::STANDARD};
use bytes::Bytes;
use http::{HeaderValue, StatusCode};
use praxis_filter::{
    CredentialReference, CredentialRequirement, CredentialStrategy, FilterAction, Response, RouteDecision,
    RouteDecisionPublisher, SelectedUpstreamBodyOutcome,
};
use serde_json::{Value, json};

use super::{
    BOUND_PREFIX, OpenaiChatCompletionsToAnthropicFilter, RESPONSE_ARMED, request::translate_request, response,
};
use crate::RecordAiMetadata as _;

const INPUT: &str = r#"{
      "model":"client-model",
      "max_completion_tokens":90,
      "stream":true,
      "stream_options":{"include_usage":true},
      "messages":[
        {"role":"system","content":"be useful"},
        {"role":"user","content":"find weather"},
        {"role":"assistant","tool_calls":[{"id":"call-1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Oslo\"}"}}]},
        {"role":"tool","tool_call_id":"call-1","content":"snow"}
      ],
      "tools":[{"type":"function","function":{"name":"weather","description":"look up weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],
      "tool_choice":{"type":"function","function":{"name":"weather"}}
    }"#;

#[test]
fn converts_legacy_request_direction_and_binds_target_model() {
    let (bytes, profile) = translate_request(INPUT.as_bytes(), "claude-test", &[]).unwrap();
    let translated: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(translated["model"], "claude-test");
    assert_eq!(translated["max_tokens"], 90);
    assert_eq!(translated["system"], "be useful");
    assert_eq!(translated["messages"][0]["content"][0]["text"], "find weather");
    assert_eq!(translated["messages"][1]["content"][0]["type"], "tool_use");
    assert_eq!(translated["messages"][1]["content"][0]["input"]["city"], "Oslo");
    assert_eq!(translated["messages"][2]["content"][0]["tool_use_id"], "call-1");
    assert_eq!(translated["tools"][0]["input_schema"]["type"], "object");
    assert_eq!(translated["tool_choice"], json!({"type":"tool","name":"weather"}));
    assert_eq!(
        profile.client_model, "client-model",
        "the profile must preserve the client-visible model"
    );
    assert!(profile.stream);
    assert!(profile.include_usage);
}

#[test]
fn supported_sampling_values_are_preserved() {
    for field in ["temperature", "top_p"] {
        for value in [json!(0), json!(1), json!(0.5)] {
            let mut input = json!({"model":"m","messages":[{"role":"user","content":"hi"}]});
            input[field] = value.clone();
            let (translated, _) =
                translate_request(&serde_json::to_vec(&input).unwrap(), "provider-model", &[]).unwrap();
            let body: Value = serde_json::from_slice(&translated).unwrap();
            assert_eq!(body[field], value, "sampling values must reach the provider unchanged");
        }
    }
}

#[test]
fn stop_null_matches_omitted_and_strings_still_translate() {
    let base = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    let (omitted_bytes, _) = translate_request(&serde_json::to_vec(&base).unwrap(), "provider-model", &[]).unwrap();
    let omitted: Value = serde_json::from_slice(&omitted_bytes).unwrap();
    assert!(omitted.get("stop_sequences").is_none());

    let mut with_null = base.clone();
    with_null["stop"] = Value::Null;
    let (null_bytes, _) = translate_request(&serde_json::to_vec(&with_null).unwrap(), "provider-model", &[]).unwrap();
    let with_null_body: Value = serde_json::from_slice(&null_bytes).unwrap();
    assert!(
        with_null_body.get("stop_sequences").is_none(),
        "explicit stop null must match an omitted stop field"
    );

    let mut with_string = base.clone();
    with_string["stop"] = json!("END");
    let (string_bytes, _) =
        translate_request(&serde_json::to_vec(&with_string).unwrap(), "provider-model", &[]).unwrap();
    let with_string_body: Value = serde_json::from_slice(&string_bytes).unwrap();
    assert_eq!(with_string_body["stop_sequences"], json!(["END"]));

    let mut with_array = base;
    with_array["stop"] = json!(["a", "b"]);
    let (array_bytes, _) = translate_request(&serde_json::to_vec(&with_array).unwrap(), "provider-model", &[]).unwrap();
    let with_array_body: Value = serde_json::from_slice(&array_bytes).unwrap();
    assert_eq!(with_array_body["stop_sequences"], json!(["a", "b"]));
}

#[tokio::test]
async fn configured_version_overrides_caller_version() {
    for version in ["2023-06-01", "2026-10-21"] {
        let config = serde_yaml::from_str(&format!("api_version: '{version}'")).unwrap();
        let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();
        let mut request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
        request
            .headers
            .insert("anthropic-version", HeaderValue::from_static("caller-version"));
        let mut ctx = crate::test_utils::make_filter_context(&request);
        selected_profile_metadata(&mut ctx);
        ctx.extra_request_headers
            .push(("Anthropic-Version".into(), "native-default".to_owned()));
        ctx.extra_request_headers
            .push(("x-unrelated".into(), "preserved".to_owned()));
        assert!(matches!(
            filter.on_request(&mut ctx).await.unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(
            ctx.extra_request_headers,
            vec![("x-unrelated".into(), "preserved".to_owned())],
            "translation must remove competing version extras while preserving unrelated headers"
        );
        assert!(
            ctx.request_headers_to_set
                .iter()
                .any(|(header, value)| header == "anthropic-version" && value == version),
            "translated routes must use operator-selected version {version}"
        );
    }
}

#[test]
fn rejects_unmapped_fields() {
    for (field, value) in [("frequency_penalty", json!(0.3)), ("top_k", json!(40))] {
        let mut input = json!({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":8});
        input[field] = value;
        assert!(
            translate_request(&serde_json::to_vec(&input).unwrap(), "provider-model", &[])
                .unwrap_err()
                .contains(field),
            "unsupported fields must retain structural validation"
        );
    }
}

#[test]
fn invalid_tool_arguments_still_fail() {
    let invalid = br#"{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"call","type":"function","function":{"name":"f","arguments":"[]"}}]}],"max_tokens":8}"#;
    assert!(
        translate_request(invalid, "provider-model", &[])
            .unwrap_err()
            .contains("JSON object")
    );
}

#[test]
fn defaults_missing_max_tokens_and_preserves_alias_precedence() {
    let base = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]"#;
    let defaulted = format!("{base}}}");
    let (bytes, _) = translate_request(defaulted.as_bytes(), "provider-model", &[]).unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap()["max_tokens"],
        4096,
        "omitting both token aliases must use the compatibility default"
    );

    for (field, expected) in [("max_tokens", 12), ("max_completion_tokens", 13)] {
        let input = format!("{base},\"{field}\":{expected}}}");
        let (bytes, _) = translate_request(input.as_bytes(), "provider-model", &[]).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["max_tokens"],
            expected,
            "an explicit {field} must override the compatibility default"
        );
    }
    let equal = format!("{base},\"max_tokens\":14,\"max_completion_tokens\":14}}");
    let (bytes, _) = translate_request(equal.as_bytes(), "provider-model", &[]).unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap()["max_tokens"],
        14,
        "equal token aliases must preserve their explicit value"
    );
    let conflict = format!("{base},\"max_tokens\":15,\"max_completion_tokens\":16}}");
    let (bytes, _) = translate_request(conflict.as_bytes(), "provider-model", &[]).unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap()["max_tokens"],
        16,
        "max_completion_tokens must take precedence over max_tokens"
    );
}

#[test]
fn rejects_invalid_token_values() {
    for (field, value) in [
        ("max_tokens", "0"),
        ("max_tokens", "-1"),
        ("max_tokens", "1.5"),
        ("max_tokens", "\"many\""),
        ("max_tokens", "null"),
        ("max_completion_tokens", "0"),
        ("max_completion_tokens", "-1"),
        ("max_completion_tokens", "1.5"),
        ("max_completion_tokens", "\"many\""),
        ("max_completion_tokens", "null"),
    ] {
        let input = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"{field}":{value}}}"#);
        assert!(
            translate_request(input.as_bytes(), "provider-model", &[])
                .unwrap_err()
                .contains("positive integer"),
            "{field} value {value} should be rejected"
        );
    }
}

#[test]
fn accepts_and_drops_only_the_legacy_ignored_options() {
    for (field, value) in [
        ("user", r#""customer-42""#),
        ("n", "1"),
        ("seed", "42"),
        ("parallel_tool_calls", "true"),
    ] {
        let input = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"max_tokens":8,"{field}":{value}}}"#
        );
        let (bytes, _) = translate_request(input.as_bytes(), "provider-model", &[]).unwrap();
        let output: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(
            output.get(field).is_none(),
            "{field} must be intentionally omitted upstream"
        );
    }
    let combined = br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"user":"u","n":1,"seed":-7,"parallel_tool_calls":false}"#;
    let (bytes, _) = translate_request(combined, "provider-model", &[]).unwrap();
    let output: Value = serde_json::from_slice(&bytes).unwrap();
    for field in ["user", "n", "seed", "parallel_tool_calls"] {
        assert!(
            output.get(field).is_none(),
            "the combined request must omit {field} upstream"
        );
    }
}

#[test]
fn multiple_choices_require_explicit_single_choice_fallback() {
    let input = br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"n":3}"#;
    let error = translate_request(input, "provider-model", &[]).unwrap_err();
    assert!(error.contains("Set n to 1"));
    let allowed = [super::config::ChatToAnthropicLossyFeature::MultipleChoices];
    let (body, _) = translate_request(input, "provider-model", &allowed).unwrap();
    let upstream: Value = serde_json::from_slice(&body).unwrap();
    assert!(upstream.get("n").is_none());
    let malformed = br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"n":0}"#;
    assert!(translate_request(malformed, "provider-model", &allowed).is_err());
}

#[test]
fn rejects_malformed_ignored_options() {
    for (field, value) in [
        ("user", "1"),
        ("n", "0"),
        ("n", "1.5"),
        ("seed", "true"),
        ("parallel_tool_calls", "1"),
    ] {
        let input = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"max_tokens":8,"{field}":{value}}}"#
        );
        assert!(
            translate_request(input.as_bytes(), "provider-model", &[]).is_err(),
            "invalid {field} must be rejected"
        );
    }
}

#[test]
fn translates_base64_and_remote_image_sources_in_content_order() {
    let input = br#"{"model":"client-model","messages":[{"role":"user","content":[{"type":"text","text":"first"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC","detail":"high"}},{"type":"text","text":"last"},{"type":"image_url","image_url":{"url":"https://images.example.test/photo.png"}}]}]}"#;
    let (bytes, profile) = translate_request(input, "provider-model", &[]).unwrap();
    let output: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        output["model"], "provider-model",
        "image requests must use the selected provider model"
    );
    assert_eq!(
        profile.client_model, "client-model",
        "the profile must preserve the client-visible model"
    );
    let content = output["messages"][0]["content"].as_array().unwrap();
    assert_eq!(
        content.len(),
        4,
        "image conversion must retain every input content block"
    );
    assert_eq!(
        content[0],
        json!({"type":"text","text":"first"}),
        "leading text must remain before the first image"
    );
    assert_eq!(
        content[1],
        json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"}}),
        "the inline image must preserve its encoding and declared media type"
    );
    assert_eq!(
        content[2],
        json!({"type":"text","text":"last"}),
        "intervening text must remain between the images"
    );
    assert_eq!(
        content[3],
        json!({"type":"image","source":{"type":"url","url":"https://images.example.test/photo.png"}}),
        "the remote image must remain an unchanged URL reference"
    );
}

#[test]
fn rejects_assistant_images_without_relabeling_or_dropping_them() {
    for image in [
        "https://images.example.test/photo.png",
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC",
    ] {
        let input = json!({"model":"m","messages":[
            {"role":"user","content":"Describe the image"},
            {"role":"assistant","content":[
                {"type":"text","text":"before"},
                {"type":"image_url","image_url":{"url":image}},
                {"type":"text","text":"after"}
            ]}
        ]});
        assert!(
            translate_request(input.to_string().as_bytes(), "provider-model", &[])
                .unwrap_err()
                .contains("supported only in user messages"),
            "assistant image must be rejected for source {image}"
        );
    }
}

#[test]
fn rejects_invalid_preferred_token_alias_even_with_valid_legacy_alias() {
    for invalid in [json!(0), json!(-1), json!(1.5), json!("many"), Value::Null] {
        let input = json!({"model":"m","messages":[{"role":"user","content":"hi"}],
            "max_tokens":8,"max_completion_tokens":invalid});
        assert!(
            translate_request(input.to_string().as_bytes(), "provider-model", &[])
                .unwrap_err()
                .contains("positive integer"),
            "invalid preferred alias must not fall back to max_tokens"
        );
    }
}

#[test]
fn validates_base64_beyond_the_image_signature_and_preserves_encoded_data() {
    let mut decoded = b"\x89PNG\r\n\x1a\n".to_vec();
    decoded.resize(32 * 1024, 0);
    let encoded = STANDARD.encode(&decoded);
    let request = |payload: &str| {
        json!({"model":"m","messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":format!("data:image/png;base64,{payload}")}}
        ]}]})
        .to_string()
    };
    let (translated, _) = translate_request(request(&encoded).as_bytes(), "provider-model", &[]).unwrap();
    let translated: Value = serde_json::from_slice(&translated).unwrap();
    assert_eq!(
        translated["messages"][0]["content"][0]["source"]["data"], encoded,
        "incremental validation must forward the original encoding unchanged"
    );
    for invalid in [
        format!("{encoded}%"),
        format!("{encoded}AAAA"),
        encoded.trim_end_matches('=').to_owned(),
    ] {
        assert!(
            translate_request(request(&invalid).as_bytes(), "provider-model", &[])
                .unwrap_err()
                .contains("invalid base64"),
            "invalid trailing data or padding after a valid signature must be rejected"
        );
    }
}

#[test]
fn rejects_malformed_or_unsupported_images() {
    for (url, reason) in [
        ("data:image/png;base64,%%%", "invalid base64"),
        ("data:image/png;base64,aGVsbG8=", "does not match"),
        ("data:image/svg+xml;base64,PHN2Zz4=", "media type"),
        ("data:image/png,abc", "base64 encoding marker"),
        ("http://images.example.test/a.png", "HTTPS URL"),
        (
            "https://user:password@images.example.test/a.png",
            "embedded credentials",
        ),
        ("https://user@images.example.test/a.png", "embedded credentials"),
        ("not a url", "valid HTTPS"),
    ] {
        let input = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{url}"}}}}]}}]}}"#
        );
        assert!(
            translate_request(input.as_bytes(), "provider-model", &[])
                .unwrap_err()
                .contains(reason),
            "{url} should fail with {reason}"
        );
    }
}

#[test]
fn parallel_tool_selection_preserves_defaults_without_enabling_tools() {
    for (fields, expected) in [
        (json!({"parallel_tool_calls":false}), None),
        (json!({"tools":[], "parallel_tool_calls":false}), None),
        (
            json!({"tools":[], "tool_choice":"none", "parallel_tool_calls":false}),
            None,
        ),
        (json!({"tools":[{"type":"function","function":{"name":"f"}}]}), None),
        (
            json!({"tools":[{"type":"function","function":{"name":"f"}}], "parallel_tool_calls":true}),
            None,
        ),
        (
            json!({"tools":[{"type":"function","function":{"name":"f"}}], "tool_choice":"auto", "parallel_tool_calls":true}),
            Some(json!({"type":"auto"})),
        ),
    ] {
        let mut input = json!({"model":"m","messages":[{"role":"user","content":"hi"}]});
        input
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let (bytes, _) = translate_request(&serde_json::to_vec(&input).unwrap(), "provider-model", &[]).unwrap();
        let translated: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(translated.get("tool_choice"), expected.as_ref());
    }
}

#[test]
fn tool_choice_none_preserves_tools_for_existing_tool_history() {
    let input = br#"{"model":"m","messages":[{"role":"assistant","tool_calls":[{"id":"call-1","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call-1","content":"done"},{"role":"user","content":"continue"}],"max_tokens":8,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"none"}"#;
    let (bytes, _) = translate_request(input, "provider-model", &[]).unwrap();
    let translated: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(translated["tools"][0]["name"], "f");
    assert_eq!(translated["tool_choice"], json!({"type":"none"}));
    assert_eq!(translated["messages"][0]["content"][0]["type"], "tool_use");
    assert_eq!(translated["messages"][1]["content"][0]["type"], "tool_result");
    assert_eq!(translated["messages"][1]["content"][0]["tool_use_id"], "call-1");
}

#[test]
fn empty_assistant_text_is_omitted_when_tool_calls_are_present() {
    let input = br#"{"model":"m","messages":[{"role":"assistant","content":"","tool_calls":[{"id":"call-1","type":"function","function":{"name":"f","arguments":"{}"}}]}],"max_tokens":8,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]}"#;
    let (bytes, _) = translate_request(input, "provider-model", &[]).unwrap();
    let translated: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(translated["messages"][0]["content"].as_array().unwrap().len(), 1);
    assert_eq!(translated["messages"][0]["content"][0]["type"], "tool_use");
}

#[test]
fn converts_anthropic_json_tools_usage_and_stop_reason() {
    let body = br#"{"type":"message","id":"msg_123","role":"assistant","model":"claude","content":[{"type":"text","text":"done"},{"type":"tool_use","id":"toolu_1","name":"weather","input":{"city":"Oslo"}}],"stop_reason":"tool_use","usage":{"input_tokens":10,"output_tokens":4,"cache_read_input_tokens":2}}"#;
    let translated: Value =
        serde_json::from_slice(&response::translate_response(body, "client-model").unwrap()).unwrap();
    assert_eq!(translated["id"], "chatcmpl-msg_123");
    assert_eq!(translated["model"], "client-model");
    assert_eq!(translated["choices"][0]["message"]["content"], "done");
    assert_eq!(
        translated["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"Oslo\"}"
    );
    assert_eq!(translated["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(translated["usage"]["total_tokens"], 16);
    assert_eq!(translated["usage"]["prompt_tokens_details"]["cached_tokens"], 2);
}

#[test]
fn includes_cached_input_in_client_visible_usage() {
    let body = br#"{"type":"message","id":"msg_cached","role":"assistant","content":[],"stop_reason":"end_turn","usage":{"input_tokens":10,"cache_read_input_tokens":1000,"cache_creation_input_tokens":50,"output_tokens":4}}"#;
    let translated: Value =
        serde_json::from_slice(&response::translate_response(body, "client-model").unwrap()).unwrap();
    assert_eq!(translated["usage"]["prompt_tokens"], 1060);
    assert_eq!(translated["usage"]["completion_tokens"], 4);
    assert_eq!(translated["usage"]["total_tokens"], 1064);
    assert_eq!(translated["usage"]["prompt_tokens_details"]["cached_tokens"], 1000);
}

#[test]
fn rejects_overflowed_cached_input_usage() {
    let body = format!(
        "{{\"type\":\"message\",\"id\":\"msg_overflow\",\"role\":\"assistant\",\"content\":[],\"stop_reason\":\"end_turn\",\"usage\":{{\"input_tokens\":{},\"cache_read_input_tokens\":1,\"output_tokens\":0}}}}",
        u64::MAX
    );
    assert!(
        response::translate_response(body.as_bytes(), "client-model")
            .unwrap_err()
            .to_string()
            .contains("overflow")
    );
}

#[test]
fn accepts_zero_cache_counters() {
    let body = br#"{"type":"message","id":"msg_zero","role":"assistant","content":[],"stop_reason":"end_turn","usage":{"input_tokens":7,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":2}}"#;
    let translated: Value =
        serde_json::from_slice(&response::translate_response(body, "client-model").unwrap()).unwrap();
    assert_eq!(translated["usage"]["prompt_tokens"], 7);
    assert_eq!(translated["usage"]["total_tokens"], 9);
    assert_eq!(translated["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
}

#[test]
fn accepts_null_cache_counters() {
    let body = br#"{"type":"message","id":"msg_null","role":"assistant","content":[],"stop_reason":"end_turn","usage":{"input_tokens":7,"cache_read_input_tokens":null,"cache_creation_input_tokens":null,"output_tokens":2}}"#;
    let translated: Value =
        serde_json::from_slice(&response::translate_response(body, "client-model").unwrap()).unwrap();
    assert_eq!(translated["usage"]["prompt_tokens"], 7);
    assert_eq!(translated["usage"]["total_tokens"], 9);
    assert!(translated["usage"]["prompt_tokens_details"].is_null());
}

#[test]
fn maps_refusal_stop_reason_to_content_filter() {
    let body = br#"{"type":"message","id":"msg_refusal","role":"assistant","model":"claude","content":[{"type":"text","text":"I cannot help with that request."}],"stop_reason":"refusal","usage":{"input_tokens":4,"output_tokens":6}}"#;
    let translated: Value =
        serde_json::from_slice(&response::translate_response(body, "client-model").unwrap()).unwrap();
    assert_eq!(translated["choices"][0]["finish_reason"], "content_filter");
    let unsupported = br#"{"type":"message","id":"msg_future","role":"assistant","model":"claude","content":[],"stop_reason":"future_reason","usage":{"input_tokens":4,"output_tokens":0}}"#;
    assert_eq!(
        response::translate_response(unsupported, "client-model")
            .unwrap_err()
            .to_string(),
        "unsupported Anthropic stop_reason \"future_reason\""
    );
}

#[test]
fn maps_context_window_exhaustion_to_length() {
    let body = br#"{"type":"message","id":"msg_context_limit","role":"assistant","model":"claude","content":[{"type":"text","text":"partial answer"}],"stop_reason":"model_context_window_exceeded","usage":{"input_tokens":4,"output_tokens":6}}"#;
    let translated: Value =
        serde_json::from_slice(&response::translate_response(body, "client-model").unwrap()).unwrap();
    assert_eq!(translated["choices"][0]["message"]["content"], "partial answer");
    assert_eq!(translated["choices"][0]["finish_reason"], "length");
}

#[test]
fn maps_anthropic_errors_to_openai_error_envelope() {
    let error = response::translate_error(
        br#"{"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#,
        529,
    );
    let value: Value = serde_json::from_slice(&error).unwrap();
    let members = value["error"].as_object().unwrap();
    let mut keys: Vec<_> = members.keys().collect();
    keys.sort();
    assert_eq!(keys, ["code", "message", "param", "type"]);
    assert_eq!(value["error"]["message"], "busy");
    assert_eq!(value["error"]["type"], "server_error");
    assert_eq!(
        value["error"]["code"], "internal_error",
        "the code must be a shared-table string, not the numeric HTTP status"
    );
    assert!(value["error"]["param"].is_null());
}

#[tokio::test]
async fn preserves_upstream_error_status_across_response_callbacks() {
    let config: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = json_response();
    response.status = StatusCode::TOO_MANY_REQUESTS;
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(7);
    selected_profile_metadata(&mut ctx);
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    ctx.response_header = None;
    let mut body = Some(Bytes::from_static(br#"{"type":"error","error":{"message":"busy"}}"#));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    let translated: Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
    assert_eq!(translated["error"]["message"], "busy");
    assert_eq!(translated["error"]["type"], "rate_limit_error");
    assert_eq!(translated["error"]["code"], "rate_limit_exceeded");
    assert!(translated["error"]["param"].is_null());
}

#[tokio::test]
async fn request_profile_stays_pinned_through_response_after_route_metadata_changes() {
    let config: serde_yaml::Value = serde_yaml::from_str("max_body_bytes: 4096").unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions?trace=1");
    let mut response = Response {
        status: StatusCode::OK,
        headers: [(http::header::CONTENT_TYPE, HeaderValue::from_static("application/json"))]
            .into_iter()
            .collect(),
    };
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(7);
    selected_profile_metadata(&mut ctx);
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(ctx.rewritten_path.as_deref(), Some("/v1/messages?trace=1"));
    assert!(
        ctx.request_headers_to_remove
            .iter()
            .any(|header| header == "authorization")
    );
    assert!(
        ctx.request_headers_to_set
            .iter()
            .any(|(header, value)| header == "anthropic-version" && value == "2023-06-01")
    );

    let mut body = Some(Bytes::from_static(
        br#"{"model":"client-model","messages":[{"role":"user","content":"hi"}],"max_tokens":20}"#,
    ));
    let outcome = filter
        .on_selected_upstream_request_body(&mut ctx, &mut body)
        .await
        .unwrap();
    assert!(matches!(outcome, SelectedUpstreamBodyOutcome::Continue));
    let upstream: Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
    assert_eq!(upstream["model"], "claude-test");

    // Simulate a later overlay selection. The bound profile is the response authority.
    ctx.record_ai_metadata("intelligent_route.api_format", "openai-chat");
    ctx.record_ai_metadata("intelligent_route.overlay_revision", "a".repeat(64));
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(ctx.filter_metadata.get(RESPONSE_ARMED), Some("true"));
    let anthropic = Bytes::from_static(br#"{"type":"message","id":"msg_1","role":"assistant","model":"claude-test","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2}}"#);
    let mut response_body = Some(anthropic);
    assert!(matches!(
        filter
            .on_response_body(&mut ctx, &mut response_body, true)
            .await
            .unwrap(),
        FilterAction::Continue
    ));
    let downstream: Value = serde_json::from_slice(response_body.as_ref().unwrap()).unwrap();
    assert_eq!(downstream["model"], "client-model");
    assert_eq!(downstream["choices"][0]["message"]["content"], "ok");
    assert_eq!(
        ctx.filter_metadata
            .get(&format!("{BOUND_PREFIX}revision"))
            .unwrap()
            .len(),
        64
    );
}

#[tokio::test]
async fn default_config_translates_selected_anthropic_request() {
    let config: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = crate::test_utils::make_filter_context(&request);
    selected_profile_metadata(&mut ctx);

    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let mut body = Some(Bytes::from_static(
        br#"{"model":"client-model","messages":[{"role":"user","content":"hi"}],"max_tokens":20}"#,
    ));
    let outcome = filter
        .on_selected_upstream_request_body(&mut ctx, &mut body)
        .await
        .unwrap();
    assert!(matches!(outcome, SelectedUpstreamBodyOutcome::Continue));
    let translated: Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
    assert_eq!(translated["messages"][0]["content"][0]["text"], "hi");
    assert_eq!(translated["max_tokens"], 20);
}

#[tokio::test]
async fn an_anthropic_candidate_needs_an_api_key_decision() {
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&serde_yaml::from_str("{}").unwrap()).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");

    for (strategy, accepted) in [
        (Some(CredentialStrategy::ApiKey), true),
        (Some(CredentialStrategy::Bearer), false),
        (None, false),
    ] {
        let mut ctx = crate::test_utils::make_filter_context(&request);
        selected_profile_metadata_with_format(&mut ctx, "messages");
        publish_decision(&mut ctx, strategy);

        let action = filter.on_request(&mut ctx).await.unwrap();

        assert_eq!(matches!(action, FilterAction::Continue), accepted, "{strategy:?}");
        let bound = |field: &str| ctx.filter_metadata.get(&format!("{BOUND_PREFIX}{field}"));
        let expected = accepted.then_some(["apikey", "anthropic-key", "tenant-a", "api-key"]);
        for (index, field) in [
            "credential_strategy",
            "credential_name",
            "credential_namespace",
            "credential_key",
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                bound(field),
                expected.map(|values| values[index]),
                "{strategy:?} {field}"
            );
        }
    }
}

#[tokio::test]
async fn credential_metadata_does_not_stand_in_for_a_decision() {
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&serde_yaml::from_str("{}").unwrap()).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = crate::test_utils::make_filter_context(&request);
    selected_profile_metadata_with_format(&mut ctx, "messages");
    for (field, value) in [
        ("strategy", "apikey"),
        ("name", "anthropic-key"),
        ("namespace", "tenant-a"),
        ("key", "api-key"),
    ] {
        ctx.record_ai_metadata(format!("intelligent_route.credential.{field}"), value);
    }

    let action = filter.on_request(&mut ctx).await.unwrap();

    assert!(
        matches!(&action, FilterAction::Reject(rejection) if rejection.status == 503),
        "{action:?}"
    );
}

#[tokio::test]
async fn openai_candidate_rewrites_only_the_selected_target_model() {
    let config: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = crate::test_utils::make_filter_context(&request);
    selected_profile_metadata_with_format(&mut ctx, "openai-chat");
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let original = Bytes::from_static(
        br#"{"model":"client-model","messages":[{"role":"user","content":"hi"}],"max_tokens":20,"n":3,"parallel_tool_calls":false}"#,
    );
    let mut body = Some(original.clone());
    let outcome = filter
        .on_selected_upstream_request_body(&mut ctx, &mut body)
        .await
        .unwrap();
    assert!(matches!(outcome, SelectedUpstreamBodyOutcome::Continue));
    let translated: Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
    assert_eq!(translated["model"], "claude-test");
    let mut original_value: Value = serde_json::from_slice(&original).unwrap();
    original_value["model"] = Value::String("claude-test".to_owned());
    assert_eq!(translated, original_value);
}

#[tokio::test]
#[expect(clippy::panic, reason = "tests assert that unsupported requests are rejected")]
async fn selected_request_body_limit_rejects_before_json_parsing() {
    let config: serde_yaml::Value = serde_yaml::from_str("max_request_body_bytes: 1").unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = crate::test_utils::make_filter_context(&request);
    selected_profile_metadata(&mut ctx);
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));

    let mut body = Some(Bytes::from_static(b"{}"));
    let outcome = filter
        .on_selected_upstream_request_body(&mut ctx, &mut body)
        .await
        .unwrap();
    let SelectedUpstreamBodyOutcome::Reject(rejection) = outcome else {
        panic!("body over the configured limit must be rejected");
    };
    assert_eq!(rejection.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert!(
        String::from_utf8_lossy(rejection.body.as_deref().unwrap())
            .contains("size limit set by the platform administrator")
    );
}

#[tokio::test]
#[expect(
    clippy::panic,
    reason = "tests assert that request bodies at the limit pass and over-limit bodies fail"
)]
async fn split_request_limit_accepts_boundary_and_rejects_one_byte_over() {
    let valid = br#"{"model":"client-model","messages":[{"role":"user","content":"hi"}],"max_tokens":20}"#;
    let max_request_body_bytes = valid.len() + 2;
    let yaml = format!("max_request_body_bytes: {max_request_body_bytes}\nmax_response_body_bytes: 1");
    let config: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();

    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = crate::test_utils::make_filter_context(&request);
    selected_profile_metadata(&mut ctx);
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let mut at_limit = Vec::from(valid.as_slice());
    at_limit.extend_from_slice(b"  ");
    assert_eq!(at_limit.len(), max_request_body_bytes);
    let mut body = Some(Bytes::from(at_limit));
    let outcome = filter
        .on_selected_upstream_request_body(&mut ctx, &mut body)
        .await
        .unwrap();
    assert!(matches!(outcome, SelectedUpstreamBodyOutcome::Continue));

    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = crate::test_utils::make_filter_context(&request);
    selected_profile_metadata(&mut ctx);
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let mut over_limit = Vec::from(valid.as_slice());
    over_limit.extend_from_slice(b"   ");
    assert_eq!(over_limit.len(), max_request_body_bytes + 1);
    let mut body = Some(Bytes::from(over_limit));
    let outcome = filter
        .on_selected_upstream_request_body(&mut ctx, &mut body)
        .await
        .unwrap();
    let SelectedUpstreamBodyOutcome::Reject(rejection) = outcome else {
        panic!("request one byte over the configured limit must be rejected");
    };
    assert_eq!(rejection.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert!(String::from_utf8_lossy(rejection.body.as_deref().unwrap()).contains("request_too_large"));
}

#[tokio::test]
async fn translates_json_response_split_across_streamed_chunks() {
    let config: serde_yaml::Value = serde_yaml::from_str("max_body_bytes: 4096").unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = json_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(7);
    selected_profile_metadata(&mut ctx);
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    translate_request_body(filter.as_ref(), &mut ctx).await;
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));

    let upstream = anthropic_json_response();
    let split = upstream.len() / 2;
    let mut first = Some(Bytes::copy_from_slice(&upstream[..split]));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut first, false).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(
        first,
        Some(Bytes::new()),
        "raw provider JSON must not leak before translation"
    );
    assert!(ctx.get_filter_state::<super::BufferedJsonResponse>().is_some());

    let mut second = Some(Bytes::copy_from_slice(&upstream[split..]));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut second, true).await.unwrap(),
        FilterAction::Continue
    ));
    let downstream: Value = serde_json::from_slice(second.as_ref().unwrap()).unwrap();
    assert_eq!(downstream["model"], "client-model");
    assert_eq!(downstream["choices"][0]["message"]["content"], "split response");
    assert_eq!(downstream["usage"]["total_tokens"], 5);
    assert!(ctx.get_filter_state::<super::BufferedJsonResponse>().is_none());
}

#[tokio::test]
#[expect(
    clippy::panic,
    reason = "tests assert that over-limit provider responses are rejected"
)]
async fn rejects_json_response_that_exceeds_accumulation_limit() {
    let config: serde_yaml::Value = serde_yaml::from_str("max_response_body_bytes: 128").unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = json_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(7);
    selected_profile_metadata(&mut ctx);
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    translate_request_body(filter.as_ref(), &mut ctx).await;
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));

    let upstream = anthropic_json_response();
    let split = 96;
    assert!(split < 128 && upstream.len() > 128);
    let mut first = Some(Bytes::copy_from_slice(&upstream[..split]));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut first, false).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(first, Some(Bytes::new()));
    let mut second = Some(Bytes::copy_from_slice(&upstream[split..]));
    let action = filter.on_response_body(&mut ctx, &mut second, true).await.unwrap();
    let FilterAction::Reject(rejection) = action else {
        panic!("over-limit provider JSON must be rejected");
    };
    assert_eq!(rejection.status, StatusCode::BAD_GATEWAY);
    assert!(
        String::from_utf8_lossy(rejection.body.as_deref().unwrap())
            .contains("size limit set by the platform administrator")
    );
    assert!(ctx.get_filter_state::<super::BufferedJsonResponse>().is_none());
}

#[tokio::test]
#[expect(
    clippy::panic,
    reason = "tests assert the response cap remains independent of the larger request cap"
)]
async fn split_response_limit_is_enforced_after_a_larger_request_limit_accepts() {
    let upstream = anthropic_json_response();
    let response_limit = upstream.len();
    let yaml = format!("max_request_body_bytes: 4096\nmax_response_body_bytes: {response_limit}");
    let config: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();

    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = json_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(7);
    selected_profile_metadata(&mut ctx);
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    translate_request_body(filter.as_ref(), &mut ctx).await;
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let mut body = Some(Bytes::copy_from_slice(upstream));
    assert!(matches!(
        filter.on_response_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    assert!(serde_json::from_slice::<Value>(body.as_ref().unwrap()).is_ok());

    let yaml = format!(
        "max_request_body_bytes: 4096\nmax_response_body_bytes: {}",
        response_limit - 1
    );
    let config: serde_yaml::Value = serde_yaml::from_str(&yaml).unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = json_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(7);
    selected_profile_metadata(&mut ctx);
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    translate_request_body(filter.as_ref(), &mut ctx).await;
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let mut body = Some(Bytes::copy_from_slice(upstream));
    let action = filter.on_response_body(&mut ctx, &mut body, true).await.unwrap();
    let FilterAction::Reject(rejection) = action else {
        panic!("response one byte over the configured response limit must be rejected");
    };
    assert_eq!(rejection.status, StatusCode::BAD_GATEWAY);
    assert!(String::from_utf8_lossy(rejection.body.as_deref().unwrap()).contains("provider_response_too_large"));
}

#[tokio::test]
async fn rejects_invalid_provider_responses_with_a_bounded_log_category() {
    for (provider_body, category) in [
        (br#"{"unexpected_provider_marker": invalid}"#.as_slice(), "invalid_json"),
        (
            br#"{"type":"message","role":"assistant","id":"msg","content":[{"type":"unexpected_provider_marker"}]}"#
                .as_slice(),
            "invalid_content",
        ),
    ] {
        assert_invalid_provider_response(provider_body, category).await;
    }
}

/// Check the client rejection and operator diagnostic for an invalid response.
#[expect(clippy::panic, reason = "tests assert that invalid provider responses are rejected")]
async fn assert_invalid_provider_response(provider_body: &'static [u8], category: &str) {
    let config: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = json_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(7);
    selected_profile_metadata(&mut ctx);
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    translate_request_body(filter.as_ref(), &mut ctx).await;
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));

    let mut invalid_response = Some(Bytes::from_static(provider_body));
    let (action, logs) =
        crate::test_utils::capture_log_output_async(filter.on_response_body(&mut ctx, &mut invalid_response, true))
            .await;
    assert!(logs.contains(category), "{logs}");
    assert!(
        !logs.contains("unexpected_provider_marker"),
        "provider content reached logs"
    );
    let FilterAction::Reject(rejection) = action.unwrap() else {
        panic!("invalid provider response must produce a downstream 502");
    };
    assert_eq!(rejection.status, StatusCode::BAD_GATEWAY);
    let body: Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert_eq!(body["error"]["type"], "server_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("check the upstream response format")
    );
    assert_eq!(
        invalid_response,
        Some(Bytes::new()),
        "invalid provider bytes must not reach the client"
    );
}

#[tokio::test]
async fn openai_candidate_json_response_remains_chunked_passthrough() {
    let config: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
    let filter = OpenaiChatCompletionsToAnthropicFilter::from_config(&config).unwrap();
    let request = crate::test_utils::make_request(http::Method::POST, "/v1/chat/completions");
    let mut response = json_response();
    let mut ctx = crate::test_utils::make_filter_context(&request);
    ctx.current_filter_id = Some(7);
    selected_profile_metadata_with_format(&mut ctx, "openai-chat");
    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(ctx.filter_metadata.get(RESPONSE_ARMED), None);

    for (chunk, eos) in [(b"{\"choices\":".as_slice(), false), (b"[]}".as_slice(), true)] {
        let original = Bytes::copy_from_slice(chunk);
        let mut body = Some(original.clone());
        assert!(matches!(
            filter.on_response_body(&mut ctx, &mut body, eos).await.unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(
            body,
            Some(original),
            "OpenAI response chunk must pass through unchanged"
        );
    }
    assert!(ctx.get_filter_state::<super::BufferedJsonResponse>().is_none());
}

async fn translate_request_body(
    filter: &dyn praxis_filter::HttpFilter,
    ctx: &mut praxis_filter::HttpFilterContext<'_>,
) {
    let mut body = Some(Bytes::from_static(
        br#"{"model":"client-model","messages":[{"role":"user","content":"hi"}],"max_tokens":20}"#,
    ));
    let outcome = filter.on_selected_upstream_request_body(ctx, &mut body).await.unwrap();
    assert!(matches!(outcome, SelectedUpstreamBodyOutcome::Continue));
}

fn json_response() -> Response {
    Response {
        status: StatusCode::OK,
        headers: [(http::header::CONTENT_TYPE, HeaderValue::from_static("application/json"))]
            .into_iter()
            .collect(),
    }
}

fn anthropic_json_response() -> &'static [u8] {
    br#"{"type":"message","id":"msg_split","role":"assistant","model":"claude-test","content":[{"type":"text","text":"split response"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":2}}"#
}

fn selected_profile_metadata(ctx: &mut praxis_filter::HttpFilterContext<'_>) {
    selected_profile_metadata_with_format(ctx, "messages");
    publish_decision(ctx, Some(CredentialStrategy::ApiKey));
}

/// Publish the decision of a router that chose an Anthropic candidate.
fn publish_decision(ctx: &mut praxis_filter::HttpFilterContext<'_>, strategy: Option<CredentialStrategy>) {
    let credential = match strategy {
        Some(strategy) => CredentialRequirement::required(
            CredentialReference::kubernetes_secret("anthropic-key", "tenant-a", "api-key").unwrap(),
            strategy,
        ),
        None => CredentialRequirement::NotRequired,
    };
    let decision = RouteDecision::new("intelligent_route", "anthropic", "model/provider", credential).unwrap();
    RouteDecisionPublisher::new().publish(ctx, decision).unwrap();
}

fn selected_profile_metadata_with_format(ctx: &mut praxis_filter::HttpFilterContext<'_>, format: &str) {
    ctx.record_ai_metadata("intelligent_route.outcome", "routed");
    ctx.record_ai_metadata("intelligent_route.stable_id", "model/provider");
    ctx.record_ai_metadata("intelligent_route.overlay_revision", "b".repeat(64));
    ctx.record_ai_metadata("intelligent_route.api_format", format);
    ctx.record_ai_metadata("intelligent_route.path", "/v1/messages");
    ctx.record_ai_metadata("intelligent_route.target_model", "claude-test");
    ctx.record_ai_metadata("intelligent_route.name", "client-model");
}
