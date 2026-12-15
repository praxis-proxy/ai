// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Data-driven replay for committed inference transformation fixtures.

use std::{collections::BTreeSet, path::PathBuf};

use praxis_test_utils::inference_fixture::{
    RecordedBody, ScenarioRunner, WireFixture, check_coverage, discover_recordings, discover_scenarios,
};
use serde_json::{Value, json};

/// Exercise recorded transformations with noncanonical payload-member order.
/// Provider-owned envelopes retain their scenario order during translation;
/// arbitrary tool schemas and metadata are varied even across translations.
#[tokio::test]
pub(super) async fn all_inference_fixtures_preserve_retained_json_order() {
    let root = fixture_root();
    let scenarios = discover_scenarios(&root).expect("inference scenarios must be discoverable");
    let recordings = discover_recordings(&root).expect("inference recordings must be discoverable");
    let mut exercised = 0;
    for recording in recordings {
        if !cfg!(feature = "vertex-anthropic-filter") && recording.scenario_id == "vertex/anthropic-wire-translation" {
            continue;
        }
        let scenario_path = scenarios
            .get(&recording.scenario_id)
            .expect("recording must have a scenario");
        let mut scenario = praxis_test_utils::inference_fixture::InferenceScenario::load(scenario_path)
            .expect("preservation scenario must load");
        let expected = WireFixture::load(&recording.path).expect("preservation recording must load");
        for (turn, expected_turn) in scenario.turns.iter_mut().zip(&expected.turns) {
            if let RecordedBody::Json { value } = &mut turn.request.body {
                if same_json_except_model(&expected_turn.client.request.body, &expected_turn.upstream.request.body) {
                    reverse_object_members(value);
                } else {
                    vary_opaque_json_order(value);
                }
            }
        }
        ScenarioRunner::replay(&scenario, &expected)
            .await
            .unwrap_or_else(|error| {
                panic!(
                    "retained JSON order changed for scenario `{}` and provider `{}`: {error}",
                    recording.scenario_id, recording.provider
                );
            });
        exercised += 1;
    }
    assert!(exercised > 0, "the preservation sweep must execute recordings");
}

/// The expected fixture identifies same-format forwarding independently of
/// the implementation being tested. Model replacement/removal is permitted.
fn same_json_except_model(before: &RecordedBody, after: &RecordedBody) -> bool {
    let (RecordedBody::Json { value: before }, RecordedBody::Json { value: after }) = (before, after) else {
        return false;
    };
    let (Some(before), Some(after)) = (before.as_object(), after.as_object()) else {
        return false;
    };
    before.keys().filter(|key| key.as_str() != "model").count()
        == after.keys().filter(|key| key.as_str() != "model").count()
        && before
            .iter()
            .filter(|(key, _)| key.as_str() != "model")
            .all(|(key, value)| after.get(key) == Some(value))
}

/// Change caller-owned JSON data, rather than provider protocol envelopes.
fn vary_opaque_json_order(value: &mut Value) {
    match value {
        Value::Object(object) => {
            for (key, value) in object {
                if matches!(key.as_str(), "parameters" | "input_schema" | "metadata") {
                    reverse_object_members(value);
                } else {
                    vary_opaque_json_order(value);
                }
            }
        },
        Value::Array(values) => values.iter_mut().for_each(vary_opaque_json_order),
        _ => {},
    }
}

/// Reverse every object's insertion order without changing values or arrays.
fn reverse_object_members(value: &mut Value) {
    match value {
        Value::Object(object) => {
            let members = std::mem::take(object);
            for (key, mut value) in members.into_iter().rev() {
                reverse_object_members(&mut value);
                object.insert(key, value);
            }
        },
        Value::Array(values) => values.iter_mut().for_each(reverse_object_members),
        _ => {},
    }
}

const STREAM_SCENARIO: &str = "messages/basic-stream";
const STREAM_PROVIDER: &str = "openai";
const ERROR_SCENARIO: &str = "messages/upstream-error";
const ERROR_PROVIDER: &str = "synthetic";
const MALFORMED_TOOL_ARGUMENTS_SCENARIO: &str = "messages/malformed-tool-arguments";
const MALFORMED_TOOL_ARGUMENTS_PROVIDER: &str = "synthetic";
const EMPTY_STRING_TOOL_ARGUMENTS_SCENARIO: &str = "messages/empty-string-tool-arguments";
const EMPTY_STRING_TOOL_ARGUMENTS_PROVIDER: &str = "synthetic";
const MALFORMED_COMPACTION_SCENARIO: &str = "responses/chat-malformed-compaction";
const MALFORMED_COMPACTION_PROVIDER: &str = "synthetic";
const NATIVE_ANTHROPIC_PROVIDER: &str = "anthropic";
const NATIVE_ANTHROPIC_SCENARIOS: [&str; 3] = [
    "messages/native-basic-nonstream",
    "messages/native-basic-stream",
    "messages/native-tool-use",
];
const NATIVE_TOOL_USE_SCENARIO: &str = "messages/native-tool-use";
const NATIVE_RESPONSES_PROVIDERS: [&str; 2] = ["openai", "vllm"];
const NATIVE_RESPONSES_SCENARIOS: [&str; 3] = [
    "responses/native-basic-nonstream",
    "responses/native-basic-stream",
    "responses/native-tool-call",
];
const NATIVE_RESPONSES_TEXT_SCENARIO: &str = "responses/native-basic-nonstream";
const NATIVE_RESPONSES_STREAM_SCENARIO: &str = "responses/native-basic-stream";
const NATIVE_RESPONSES_TOOL_SCENARIO: &str = "responses/native-tool-call";
const AGENTIC_PARALLEL_TOOL_CALLS_SCENARIO: &str = "responses/agentic-parallel-tool-calls";
const AGENTIC_PARALLEL_TOOL_CALLS_PROVIDER: &str = "synthetic";
const AGENTIC_STATUS_LESS_FUNCTION_CALL_SCENARIO: &str = "responses/agentic-status-less-function-call";
const AGENTIC_STATUS_LESS_FUNCTION_CALL_PROVIDER: &str = "synthetic";

#[tokio::test]
async fn all_inference_fixtures_replay() {
    let root = fixture_root();
    check_coverage(&root).unwrap_or_else(|error| {
        panic!("inference fixture coverage must be complete: {error}");
    });
    let scenarios = discover_scenarios(&root).unwrap_or_else(|error| {
        panic!("inference scenario discovery must succeed: {error}");
    });
    let recordings = discover_recordings(&root).unwrap_or_else(|error| {
        panic!("inference recording discovery must succeed: {error}");
    });
    let mut recorded_scenarios = BTreeSet::new();
    let mut native_anthropic_scenarios = BTreeSet::new();
    let mut native_responses_recordings = BTreeSet::new();
    let mut saw_stream_representative = false;
    let mut saw_error_representative = false;
    let mut saw_malformed_tool_arguments = false;
    let mut saw_empty_string_tool_arguments = false;
    let mut saw_malformed_compaction = false;
    let mut saw_agentic_parallel_tool_calls = false;
    let mut saw_agentic_status_less_function_call = false;

    for recording in recordings {
        // The canonical fixture gate enables this experimental adapter; plain
        // integration runs still cover every non-experimental recording.
        if !cfg!(feature = "vertex-anthropic-filter") && recording.scenario_id == "vertex/anthropic-wire-translation" {
            recorded_scenarios.insert(recording.scenario_id);
            continue;
        }
        let scenario_id = recording.scenario_id.as_str();
        let provider = recording.provider.as_str();
        let scenario_path = scenarios.get(scenario_id).unwrap_or_else(|| {
            panic!("recording for scenario `{scenario_id}` and provider `{provider}` has no declared scenario");
        });
        let scenario =
            praxis_test_utils::inference_fixture::InferenceScenario::load(scenario_path).unwrap_or_else(|error| {
                panic!("scenario `{scenario_id}` for provider `{provider}` must load: {error}");
            });
        let expected = WireFixture::load(&recording.path).unwrap_or_else(|error| {
            panic!("recording for scenario `{scenario_id}` and provider `{provider}` must load: {error}");
        });
        if scenario_id == "responses/single-pass-streaming" {
            assert_eq!(scenario.example_config, "openai/responses/single-pass-streaming.yaml");
        }
        assert_eq!(
            expected.scenario_id, scenario.id,
            "recording scenario identity mismatch for scenario `{scenario_id}` and provider `{provider}`"
        );
        assert_eq!(
            expected.provenance.provider, provider,
            "recording provider identity mismatch for scenario `{scenario_id}` and provider `{provider}`"
        );

        let report = ScenarioRunner::replay(&scenario, &expected)
            .await
            .unwrap_or_else(|error| {
                panic!("replay failed for scenario `{scenario_id}` and provider `{provider}`: {error}");
            });

        if scenario_id == STREAM_SCENARIO && provider == STREAM_PROVIDER {
            assert_stream_event_order(&report.actual, scenario_id, provider);
            saw_stream_representative = true;
        }
        if scenario_id == ERROR_SCENARIO && provider == ERROR_PROVIDER {
            assert_synthetic_rate_limit(&report.actual, scenario_id, provider);
            saw_error_representative = true;
        }
        if scenario_id == MALFORMED_TOOL_ARGUMENTS_SCENARIO && provider == MALFORMED_TOOL_ARGUMENTS_PROVIDER {
            assert_malformed_tool_arguments_error(&report.actual, scenario_id, provider);
            saw_malformed_tool_arguments = true;
        }
        if scenario_id == EMPTY_STRING_TOOL_ARGUMENTS_SCENARIO && provider == EMPTY_STRING_TOOL_ARGUMENTS_PROVIDER {
            assert_empty_string_tool_arguments(&report.actual, scenario_id, provider);
            saw_empty_string_tool_arguments = true;
        }
        if scenario_id == MALFORMED_COMPACTION_SCENARIO && provider == MALFORMED_COMPACTION_PROVIDER {
            assert_malformed_compaction_error(&report.actual, scenario_id, provider);
            saw_malformed_compaction = true;
        }
        if provider == NATIVE_ANTHROPIC_PROVIDER && NATIVE_ANTHROPIC_SCENARIOS.contains(&scenario_id) {
            native_anthropic_scenarios.insert(scenario_id.to_owned());
            if scenario_id == NATIVE_TOOL_USE_SCENARIO {
                assert_native_tool_use(&report.actual, scenario_id, provider);
            }
        }
        if scenario_id == AGENTIC_PARALLEL_TOOL_CALLS_SCENARIO && provider == AGENTIC_PARALLEL_TOOL_CALLS_PROVIDER {
            assert_agentic_parallel_tool_calls(&report.actual, scenario_id, provider);
            saw_agentic_parallel_tool_calls = true;
        }
        if scenario_id == AGENTIC_STATUS_LESS_FUNCTION_CALL_SCENARIO
            && provider == AGENTIC_STATUS_LESS_FUNCTION_CALL_PROVIDER
        {
            assert_agentic_status_less_function_call(&report.actual, scenario_id, provider);
            saw_agentic_status_less_function_call = true;
        }
        if NATIVE_RESPONSES_PROVIDERS.contains(&provider) && NATIVE_RESPONSES_SCENARIOS.contains(&scenario_id) {
            native_responses_recordings.insert((scenario_id.to_owned(), provider.to_owned()));
            assert_native_responses_passthrough(&report.actual, scenario_id, provider);
            match scenario_id {
                NATIVE_RESPONSES_TEXT_SCENARIO => assert_native_responses_text(&report.actual, scenario_id, provider),
                NATIVE_RESPONSES_STREAM_SCENARIO => {
                    assert_native_responses_stream(&report.actual, scenario_id, provider);
                },
                NATIVE_RESPONSES_TOOL_SCENARIO => {
                    assert_native_responses_tool_call(&report.actual, scenario_id, provider);
                },
                _ => unreachable!("the scenario was checked against NATIVE_RESPONSES_SCENARIOS"),
            }
        }
        recorded_scenarios.insert(recording.scenario_id);
    }

    for scenario_id in scenarios.keys() {
        assert!(
            recorded_scenarios.contains(scenario_id),
            "declared scenario `{scenario_id}` has no discovered recording"
        );
    }
    assert!(
        saw_stream_representative,
        "missing representative recording for scenario `{STREAM_SCENARIO}` and provider `{STREAM_PROVIDER}`"
    );
    assert!(
        saw_error_representative,
        "missing representative recording for scenario `{ERROR_SCENARIO}` and provider `{ERROR_PROVIDER}`"
    );
    assert!(
        saw_malformed_tool_arguments,
        "missing representative recording for scenario `{MALFORMED_TOOL_ARGUMENTS_SCENARIO}` and provider `{MALFORMED_TOOL_ARGUMENTS_PROVIDER}`"
    );
    assert!(
        saw_empty_string_tool_arguments,
        "missing representative recording for scenario `{EMPTY_STRING_TOOL_ARGUMENTS_SCENARIO}` and provider `{EMPTY_STRING_TOOL_ARGUMENTS_PROVIDER}`"
    );
    assert!(
        saw_malformed_compaction,
        "missing representative recording for scenario `{MALFORMED_COMPACTION_SCENARIO}` and provider `{MALFORMED_COMPACTION_PROVIDER}`"
    );
    assert!(
        saw_agentic_parallel_tool_calls,
        "missing representative recording for scenario `{AGENTIC_PARALLEL_TOOL_CALLS_SCENARIO}` and provider `{AGENTIC_PARALLEL_TOOL_CALLS_PROVIDER}`"
    );
    assert!(
        saw_agentic_status_less_function_call,
        "missing representative recording for scenario `{AGENTIC_STATUS_LESS_FUNCTION_CALL_SCENARIO}` and provider `{AGENTIC_STATUS_LESS_FUNCTION_CALL_PROVIDER}`"
    );
    for scenario_id in NATIVE_ANTHROPIC_SCENARIOS {
        assert!(
            native_anthropic_scenarios.contains(scenario_id),
            "missing native recording for scenario `{scenario_id}` and provider `{NATIVE_ANTHROPIC_PROVIDER}`"
        );
    }
    for scenario_id in NATIVE_RESPONSES_SCENARIOS {
        for provider in NATIVE_RESPONSES_PROVIDERS {
            assert!(
                native_responses_recordings
                    .iter()
                    .any(|(recorded_scenario, recorded_provider)| {
                        recorded_scenario == scenario_id && recorded_provider == provider
                    }),
                "missing native recording for scenario `{scenario_id}` and provider `{provider}`"
            );
        }
    }
}

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/inference")
}

fn assert_stream_event_order(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    let RecordedBody::Sse { frames, done } = &turn.client.response.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a client SSE body");
    };
    assert!(
        !done,
        "scenario `{scenario_id}` and provider `{provider}` must not add an Anthropic DONE marker"
    );
    assert_eq!(
        frames.iter().map(|frame| frame.event.as_deref()).collect::<Vec<_>>(),
        [
            Some("message_start"),
            Some("content_block_start"),
            Some("content_block_delta"),
            Some("content_block_delta"),
            Some("content_block_delta"),
            Some("content_block_delta"),
            Some("content_block_delta"),
            Some("content_block_delta"),
            Some("content_block_delta"),
            Some("content_block_delta"),
            Some("content_block_delta"),
            Some("content_block_stop"),
            Some("message_delta"),
            Some("message_stop"),
        ],
        "client SSE event order changed for scenario `{scenario_id}` and provider `{provider}`"
    );
}

fn assert_synthetic_rate_limit(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    let upstream_expected = json!({"error": {"message": "slow down", "type": "rate_limit_error"}});
    let client_expected = json!({
        "type": "error",
        "error": {"message": "slow down", "type": "rate_limit_error"},
        "request_id": null
    });
    assert_eq!(
        turn.upstream.response.status, 429,
        "upstream status changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    assert_eq!(
        turn.client.response.status, 429,
        "client status changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    let RecordedBody::Json { value: upstream } = &turn.upstream.response.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay an upstream JSON error");
    };
    let RecordedBody::Json { value: client } = &turn.client.response.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a client JSON error");
    };
    assert_eq!(
        upstream, &upstream_expected,
        "upstream 429 body changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    assert_eq!(
        client, &client_expected,
        "client 429 body changed for scenario `{scenario_id}` and provider `{provider}`"
    );
}

fn assert_malformed_tool_arguments_error(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    let client_expected = json!({
        "type": "error",
        "error": {"message": "Internal proxy error", "type": "api_error"},
        "request_id": "req_malformed_tool"
    });
    assert_eq!(
        turn.client.response.status, 500,
        "client status changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    let RecordedBody::Json { value: client } = &turn.client.response.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a client JSON error envelope");
    };
    assert_eq!(
        client, &client_expected,
        "malformed tool arguments must convert to an Anthropic api_error envelope for scenario `{scenario_id}` and provider `{provider}`"
    );
}

fn assert_empty_string_tool_arguments(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    assert_eq!(
        turn.client.response.status, 200,
        "client status changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    let RecordedBody::Json { value } = &turn.client.response.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a client JSON body");
    };
    let content = value["content"].as_array().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay Anthropic content blocks");
    });
    let tool_use = content
        .iter()
        .find(|block| block["type"] == "tool_use")
        .unwrap_or_else(|| {
            panic!("scenario `{scenario_id}` and provider `{provider}` must replay a tool_use content block");
        });
    assert_eq!(
        tool_use["name"], "now",
        "tool name changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    assert_eq!(
        tool_use["input"],
        json!({}),
        "empty-string tool arguments must become an empty tool_use input for scenario `{scenario_id}` and provider `{provider}`"
    );
    assert_eq!(
        value["stop_reason"], "tool_use",
        "stop reason changed for scenario `{scenario_id}` and provider `{provider}`"
    );
}

fn assert_malformed_compaction_error(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    let client_expected = json!({
        "error": {
            "message": "Responses compaction input item field `encrypted_content` must be valid base64",
            "type": "invalid_request_error",
            "param": null,
            "code": "invalid_request_error"
        }
    });
    assert_eq!(
        turn.client.response.status, 400,
        "client status changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    let RecordedBody::Json { value: client } = &turn.client.response.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a client JSON error");
    };
    assert_eq!(
        client, &client_expected,
        "malformed compaction must fail closed with an invalid_request_error for scenario `{scenario_id}` and provider `{provider}`"
    );
    assert_eq!(
        turn.upstream.request.path, "",
        "malformed compaction must not contact upstream for scenario `{scenario_id}` and provider `{provider}`"
    );
    assert_eq!(
        turn.upstream.response.status, 0,
        "malformed compaction must record an empty upstream response for scenario `{scenario_id}` and provider `{provider}`"
    );
}

fn assert_native_tool_use(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    let RecordedBody::Json { value } = &turn.client.response.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a client JSON body");
    };
    let content = value["content"].as_array().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay Anthropic content blocks");
    });
    let tool_use = content
        .iter()
        .find(|block| block["type"] == "tool_use")
        .unwrap_or_else(|| {
            panic!("scenario `{scenario_id}` and provider `{provider}` must replay a tool_use content block");
        });
    assert_eq!(
        tool_use["name"], "get_weather",
        "tool name changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    assert_eq!(
        value["stop_reason"], "tool_use",
        "stop reason changed for scenario `{scenario_id}` and provider `{provider}`"
    );
}

fn assert_native_responses_passthrough(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    assert_eq!(
        turn.client.request.path, "/v1/responses",
        "client path changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    assert_eq!(
        turn.upstream.request.path, "/v1/responses",
        "upstream path changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    assert_eq!(
        turn.client.request.body, turn.upstream.request.body,
        "native Responses request changed for scenario `{scenario_id}` and provider `{provider}`"
    );
}

fn assert_native_responses_text(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    let RecordedBody::Json { value } = &turn.client.response.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a JSON Responses body");
    };
    assert_eq!(
        value["object"], "response",
        "response object changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    let output = value["output"].as_array().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` must contain Responses output items");
    });
    assert!(
        output.iter().any(|item| {
            item["type"] == "message"
                && item["content"].as_array().is_some_and(|content| {
                    content
                        .iter()
                        .any(|part| part["type"] == "output_text" && part["text"].is_string())
                })
        }),
        "scenario `{scenario_id}` and provider `{provider}` must contain output text"
    );
}

fn assert_native_responses_stream(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    let RecordedBody::Sse { frames, done } = &turn.client.response.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a Responses SSE body");
    };
    assert!(!done, "Responses streams must not add a `[DONE]` marker");
    let mut compact = Vec::new();
    for event in frames.iter().filter_map(|frame| frame.event.as_deref()) {
        if compact.last().copied() != Some(event) {
            compact.push(event);
        }
    }
    assert_eq!(
        compact,
        [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ],
        "Responses SSE event order changed for scenario `{scenario_id}` and provider `{provider}`"
    );
}

fn assert_native_responses_tool_call(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    let RecordedBody::Json { value } = &turn.client.response.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a JSON Responses body");
    };
    let function_call = value["output"]
        .as_array()
        .and_then(|items| items.iter().find(|item| item["type"] == "function_call"))
        .unwrap_or_else(|| {
            panic!("scenario `{scenario_id}` and provider `{provider}` must contain a function_call output item");
        });
    assert_eq!(
        function_call["name"], "get_weather",
        "function name changed for scenario `{scenario_id}` and provider `{provider}`"
    );
    let arguments = function_call["arguments"].as_str().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` must contain string function arguments");
    });
    let decoded: Value = serde_json::from_str(arguments).unwrap_or_else(|error| {
        panic!("scenario `{scenario_id}` and provider `{provider}` returned invalid function arguments: {error}");
    });
    assert!(
        decoded.is_object(),
        "function arguments changed shape for scenario `{scenario_id}` and provider `{provider}`"
    );
}

fn assert_agentic_parallel_tool_calls(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    let RecordedBody::Json { value: upstream_body } = &turn.upstream.request.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a JSON upstream request body");
    };
    assert_eq!(
        upstream_body["parallel_tool_calls"], true,
        "agentic loop must preserve parallel_tool_calls=true for scenario `{scenario_id}` and provider `{provider}`"
    );
    let RecordedBody::Json { value: client_body } = &turn.client.request.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a JSON client request body");
    };
    assert_eq!(
        client_body["parallel_tool_calls"], true,
        "client request must enable parallel_tool_calls for scenario `{scenario_id}` and provider `{provider}`"
    );
}

fn assert_agentic_status_less_function_call(actual: &WireFixture, scenario_id: &str, provider: &str) {
    let turn = actual.turns.first().unwrap_or_else(|| {
        panic!("scenario `{scenario_id}` and provider `{provider}` replayed without a turn");
    });
    let RecordedBody::Json { value: client_body } = &turn.client.response.body else {
        panic!("scenario `{scenario_id}` and provider `{provider}` must replay a JSON client response body");
    };
    let function_call = client_body["output"]
        .as_array()
        .and_then(|items| items.iter().find(|item| item["type"] == "function_call"))
        .unwrap_or_else(|| {
            panic!("scenario `{scenario_id}` and provider `{provider}` must contain a function_call output item");
        });
    assert!(
        function_call.get("status").is_none(),
        "function_call item must be status-less for scenario `{scenario_id}` and provider `{provider}`"
    );
}
