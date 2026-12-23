// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

#![expect(
    clippy::items_after_statements,
    clippy::let_underscore_must_use,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::clone_on_ref_ptr,
    clippy::doc_markdown,
    clippy::significant_drop_tightening,
    clippy::too_many_lines,
    reason = "tests"
)]

use std::{
    borrow::Cow,
    collections::HashMap,
    time::{Duration, Instant},
};

use bytes::Bytes;
use http::{HeaderMap, Method, StatusCode, Uri, header::CONTENT_LENGTH};
use praxis_filter::{TrustedHeaderMutation, parse_filter_config};

use super::*;
use crate::{
    duplex::{ExchangeConfig, ExchangeError, ExchangeEvent, ExtProcExchange},
    mutations,
    proto::envoy::service::{
        common::v3::{HeaderValue, HeaderValueOption, HttpStatus},
        ext_proc::v3::{
            BodySendMode as ProtoBodySendMode, CommonResponse, HeaderMutation, HeadersResponse, HttpBody, HttpHeaders,
            HttpTrailers, ImmediateResponse,
        },
    },
    proto_value_to_json,
};

const _: () = assert!(
    MAX_COALESCED_BODY_BYTES == praxis_core::config::ABSOLUTE_MAX_BODY_BYTES,
    "coalesced body limit must match Praxis's absolute body ceiling"
);

/// Capture tracing events emitted by one synchronous test operation.
fn capture_log_output<T>(run: impl FnOnce() -> T) -> (T, String) {
    use std::{
        fmt::Write as _,
        sync::{Arc, Mutex},
    };

    use tracing_subscriber::layer::SubscriberExt as _;

    struct Capture(Arc<Mutex<String>>);

    struct FieldWriter<'a>(&'a mut String);

    impl tracing::field::Visit for FieldWriter<'_> {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            write!(self.0, " {}={value:?}", field.name()).expect("writing to a String cannot fail");
        }
    }

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
        fn on_event(&self, event: &tracing::Event<'_>, _ctx: tracing_subscriber::layer::Context<'_, S>) {
            let mut line = event.metadata().level().to_string();
            event.record(&mut FieldWriter(&mut line));
            let mut output = self.0.lock().expect("log capture lock");
            output.push_str(&line);
            output.push('\n');
        }
    }

    let output = Arc::new(Mutex::new(String::new()));
    let subscriber = tracing_subscriber::registry().with(Capture(Arc::clone(&output)));
    let result = tracing::subscriber::with_default(subscriber, run);
    let output = std::mem::take(&mut *output.lock().expect("log capture lock"));
    (result, output)
}

// -----------------------------------------------------------------------------
// Config Parsing
// -----------------------------------------------------------------------------

#[tokio::test]
async fn parse_valid_config() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
message_timeout_ms: 500
"#,
    )
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).unwrap();
    assert_eq!(filter.name(), "ext_proc");
}

#[tokio::test]
async fn parse_minimal_config() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(r#"target: "http://127.0.0.1:50051""#).unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();
    assert_eq!(filter.name(), "ext_proc");
}

#[tokio::test]
async fn parse_full_config_with_processing_mode() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
message_timeout_ms: 500
max_message_timeout_ms: 5000
processing_mode:
  request_header_mode: send
  response_header_mode: send
  request_body_mode: none
  response_body_mode: none
  request_trailer_mode: skip
  response_trailer_mode: skip
"#,
    )
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).unwrap();
    assert_eq!(filter.name(), "ext_proc");
}

#[tokio::test]
async fn parse_full_duplex_request_with_response_headers_send() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
message_timeout_ms: 500
lifecycle_timeout_ms: 5000
processing_mode:
  request_header_mode: send
  response_header_mode: send
  request_body_mode: full_duplex_streamed
  response_body_mode: none
  request_trailer_mode: skip
  response_trailer_mode: skip
"#,
    )
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).unwrap();
    assert_eq!(filter.name(), "ext_proc");
}

#[tokio::test]
async fn accepts_full_duplex_response_for_endpoint_picker() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
endpoint_picker_protocol: true
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: send
  response_body_mode: full_duplex_streamed
"#,
    )
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).expect("full-duplex endpoint-picker mode should be accepted");
    assert_eq!(filter.name(), "ext_proc");
}

#[tokio::test]
async fn endpoint_picker_requires_complete_lifecycle_profile() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
endpoint_picker_protocol: true
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml)
        .err()
        .expect("endpoint picker without response lifecycle should be rejected");
    assert!(
        err.to_string().contains("endpoint_picker_protocol requires"),
        "error should describe the required lifecycle profile: {err}"
    );
}

#[test]
fn defaults_core_fields() {
    let cfg = minimal_config();

    assert_eq!(
        cfg.message_timeout_ms, DEFAULT_MESSAGE_TIMEOUT_MS,
        "default message_timeout_ms should be {DEFAULT_MESSAGE_TIMEOUT_MS}"
    );
    assert_eq!(
        cfg.status_on_error, DEFAULT_STATUS_ON_ERROR,
        "default status_on_error should be {DEFAULT_STATUS_ON_ERROR}"
    );
    assert!(
        cfg.max_message_timeout_ms.is_none(),
        "default max_message_timeout_ms should be None"
    );
    assert_eq!(
        cfg.deferred_close_timeout_ms, DEFAULT_DEFERRED_CLOSE_TIMEOUT_MS,
        "default deferred_close_timeout_ms should be {DEFAULT_DEFERRED_CLOSE_TIMEOUT_MS}"
    );
}

#[test]
fn defaults_processing_mode() {
    let pm = minimal_config().processing_mode;
    assert_eq!(
        pm.request_header_mode,
        HeaderSendMode::Send,
        "default request_header_mode"
    );
    assert_eq!(
        pm.response_header_mode,
        HeaderSendMode::Send,
        "default response_header_mode"
    );
    assert_eq!(pm.request_body_mode, BodySendMode::None, "default request_body_mode");
    assert_eq!(pm.response_body_mode, BodySendMode::None, "default response_body_mode");
    assert_eq!(
        pm.request_trailer_mode,
        HeaderSendMode::Skip,
        "default request_trailer_mode"
    );
    assert_eq!(
        pm.response_trailer_mode,
        HeaderSendMode::Skip,
        "default response_trailer_mode"
    );
}

#[test]
fn defaults_feature_flags() {
    let cfg = minimal_config();

    assert!(!cfg.allow_mode_override, "default allow_mode_override should be false");
    assert!(!cfg.observability_mode, "default observability_mode should be false");
    assert!(
        !cfg.disable_immediate_response,
        "default disable_immediate_response should be false"
    );
    assert!(
        !cfg.allow_content_length_header,
        "default allow_content_length_header should be false"
    );
    assert!(
        !cfg.send_body_without_waiting_for_header_response,
        "default send_body_without_waiting should be false"
    );
    assert!(
        cfg.allowed_override_modes.is_empty(),
        "default allowed_override_modes should be empty"
    );
    assert!(cfg.mutation_rules.is_none(), "default mutation_rules should be None");
    assert!(cfg.forward_rules.is_none(), "default forward_rules should be None");
}

#[tokio::test]
async fn missing_target_errors() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("message_timeout_ms: 500").unwrap();
    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("target"),
        "error should mention missing target field: {err}"
    );
}

#[tokio::test]
async fn invalid_target_uri_errors() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "not a valid uri"
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("invalid target URI"),
        "error should mention invalid target URI: {err}"
    );
}

#[tokio::test]
async fn unknown_field_errors() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
bogus_field: true
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("unknown field"),
        "error should mention unknown field: {err}"
    );
}

// -----------------------------------------------------------------------------
// Unsupported Feature Validation
// -----------------------------------------------------------------------------

#[tokio::test]
async fn rejects_request_header_mode_skip() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
processing_mode:
  request_header_mode: skip
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("request_header_mode"),
        "error should mention request_header_mode: {err}"
    );
}

#[tokio::test]
async fn accepts_response_header_mode_skip() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
processing_mode:
  response_header_mode: skip
"#,
    )
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).expect("response_header_mode skip should be supported");
    assert_eq!(filter.name(), "ext_proc");
}

#[tokio::test]
async fn rejects_request_trailer_mode_send() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
processing_mode:
  request_trailer_mode: send
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("request_trailer_mode"),
        "error should mention request_trailer_mode: {err}"
    );
}

#[tokio::test]
async fn rejects_response_trailer_mode_send() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
processing_mode:
  response_trailer_mode: send
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("response_trailer_mode"),
        "error should mention response_trailer_mode: {err}"
    );
}

#[tokio::test]
async fn rejects_allow_mode_override() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
allow_mode_override: true
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("allow_mode_override"),
        "error should mention allow_mode_override: {err}"
    );
}

#[tokio::test]
async fn rejects_observability_mode() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
observability_mode: true
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("observability_mode"),
        "error should mention observability_mode: {err}"
    );
}

#[tokio::test]
async fn rejects_disable_immediate_response() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
disable_immediate_response: true
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("disable_immediate_response"),
        "error should mention disable_immediate_response: {err}"
    );
}

#[tokio::test]
async fn rejects_mutation_rules() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
mutation_rules:
  allow: ["x-custom"]
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("mutation_rules"),
        "error should mention mutation_rules: {err}"
    );
}

#[tokio::test]
async fn rejects_forward_rules() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
forward_rules:
  allowed_headers: ["content-type"]
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("forward_rules"),
        "error should mention forward_rules: {err}"
    );
}

#[tokio::test]
async fn rejects_allow_content_length_header() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
allow_content_length_header: true
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("allow_content_length_header"),
        "error should mention allow_content_length_header: {err}"
    );
}

#[tokio::test]
async fn rejects_send_body_without_waiting() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
send_body_without_waiting_for_header_response: true
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string()
            .contains("send_body_without_waiting_for_header_response"),
        "error should mention send_body_without_waiting_for_header_response: {err}"
    );
}

#[test]
fn accepts_custom_status_on_error() {
    let cfg: ExtProcConfig = parse_filter_config(
        "ext_proc",
        &serde_yaml::from_str(
            r#"target: "http://127.0.0.1:50051"
status_on_error: 503"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(cfg.status_on_error, 503, "custom status_on_error should be preserved");
}

#[test]
fn accepts_custom_deferred_close_timeout() {
    let cfg: ExtProcConfig = parse_filter_config(
        "ext_proc",
        &serde_yaml::from_str(
            r#"target: "http://127.0.0.1:50051"
deferred_close_timeout_ms: 10000"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        cfg.deferred_close_timeout_ms, 10000,
        "custom deferred_close_timeout_ms should be preserved"
    );
}

#[tokio::test]
async fn rejects_non_full_duplex_request_body_send_mode_variants() {
    for mode in ["streamed", "buffered", "buffered_partial"] {
        let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
            r#"
target: "http://127.0.0.1:50051"
processing_mode:
  request_body_mode: {mode}
"#,
        ))
        .unwrap();

        let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
        assert!(
            err.to_string().contains("request_body_mode"),
            "{mode} error should mention request_body_mode: {err}"
        );
        assert!(
            err.to_string().contains("not yet supported"),
            "{mode} should parse but fail validation: {err}"
        );
    }
}

#[tokio::test]
async fn rejects_all_response_body_send_mode_variants() {
    for mode in ["streamed", "buffered", "buffered_partial"] {
        let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
            r#"
target: "http://127.0.0.1:50051"
processing_mode:
  response_body_mode: {mode}
"#,
        ))
        .unwrap();

        let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
        assert!(
            err.to_string().contains("response_body_mode"),
            "{mode} error should mention response_body_mode: {err}"
        );
        assert!(
            err.to_string().contains("not yet supported"),
            "{mode} should parse but fail validation: {err}"
        );
    }
}

#[test]
fn endpoint_picker_response_requires_matching_metadata() {
    let response = endpoint_picker_headers_response("10.0.0.8:8000");
    let metadata = endpoint_picker_metadata("10.0.0.8:8000");

    assert!(
        validate_endpoint_picker_response(&response, Some(&metadata)).is_ok(),
        "matching endpoint-picker values should be accepted"
    );
}

#[test]
fn endpoint_picker_response_accepts_only_unconditional_destination_actions() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let metadata = endpoint_picker_metadata("10.0.0.8:8000");
    let response_with = |action: HeaderAppendAction| {
        let mut response = endpoint_picker_headers_response("10.0.0.8:8000");
        response
            .response
            .as_mut()
            .and_then(|common| common.header_mutation.as_mut())
            .and_then(|mutation| mutation.set_headers.first_mut())
            .expect("endpoint-picker fixture has one destination header")
            .append_action = action as i32;
        response
    };

    // llm-d-router sets only the key and raw value, which is the proto
    // default `AppendIfExistsOrAdd` (pkg/epp/handlers/request.go).
    for action in [
        HeaderAppendAction::AppendIfExistsOrAdd,
        HeaderAppendAction::OverwriteIfExistsOrAdd,
    ] {
        assert!(
            validate_endpoint_picker_response(&response_with(action), Some(&metadata)).is_ok(),
            "{action:?} always publishes the pick and must be accepted"
        );
    }
    for action in [HeaderAppendAction::OverwriteIfExists, HeaderAppendAction::AddIfAbsent] {
        let error = validate_endpoint_picker_response(&response_with(action), Some(&metadata)).unwrap_err();
        assert!(
            error.to_string().contains("set unconditionally"),
            "{action:?} may never publish the pick and must fail closed: {error}"
        );
    }
}

#[test]
fn endpoint_picker_response_rejects_destination_that_is_not_a_header_value() {
    let response = endpoint_picker_headers_response("10.0.0.8:8000\n");
    let metadata = endpoint_picker_metadata("10.0.0.8:8000\n");

    let error = validate_endpoint_picker_response(&response, Some(&metadata)).unwrap_err();
    assert!(
        error.to_string().contains("not a valid header value"),
        "a destination that cannot be installed must fail before its metadata is published: {error}"
    );
}

#[test]
fn endpoint_picker_response_rejects_mismatched_metadata() {
    let response = endpoint_picker_headers_response("10.0.0.8:8000");
    let metadata = endpoint_picker_metadata("10.0.0.9:8000");

    let error = validate_endpoint_picker_response(&response, Some(&metadata)).unwrap_err();
    assert!(
        error.to_string().contains("disagree"),
        "mismatched endpoint-picker values must fail closed: {error}"
    );
}

#[test]
fn endpoint_picker_response_rejects_missing_metadata() {
    let response = endpoint_picker_headers_response("10.0.0.8:8000");

    let error = validate_endpoint_picker_response(&response, None).unwrap_err();
    assert!(
        error.to_string().contains("missing envoy.lb metadata"),
        "missing endpoint-picker metadata must fail closed: {error}"
    );
}

#[test]
fn endpoint_picker_reports_the_upstream_that_served_the_response() {
    let req = make_request(Method::POST, "/v1/chat/completions");
    let mut ctx = make_ctx(&req);
    ctx.upstream = Some(praxis_core::connectivity::Upstream {
        address: std::sync::Arc::from("10.128.0.8:8000"),
        authority: None,
        base_path: None,
        tls: None,
        connection: std::sync::Arc::new(praxis_core::connectivity::ConnectionOptions::default()),
    });

    let metadata = served_endpoint_metadata(&ctx).expect("the selected upstream should produce metadata");
    let served = metadata
        .filter_metadata
        .get(ENDPOINT_PICKER_METADATA_NAMESPACE)
        .and_then(|namespace| namespace.fields.get(SERVED_ENDPOINT_METADATA_KEY))
        .and_then(|value| match &value.kind {
            Some(prost_wkt_types::value::Kind::StringValue(value)) => Some(value),
            Some(_) | None => None,
        });

    assert_eq!(served.map(String::as_str), Some("10.128.0.8:8000"));
}

/// Build an EPP response which picks one destination through a header mutation.
fn endpoint_picker_headers_response(endpoint: &str) -> HeadersResponse {
    HeadersResponse {
        response: Some(CommonResponse {
            header_mutation: Some(HeaderMutation {
                set_headers: vec![make_hvo(DESTINATION_ENDPOINT_HEADER, endpoint)],
                remove_headers: Vec::new(),
            }),
            ..Default::default()
        }),
    }
}

/// Build Endpoint Picker Protocol metadata for one selected destination.
fn endpoint_picker_metadata(endpoint: &str) -> prost_wkt_types::Struct {
    let mut endpoint_fields = HashMap::new();
    endpoint_fields.insert(
        DESTINATION_ENDPOINT_HEADER.to_owned(),
        prost_wkt_types::Value {
            kind: Some(prost_wkt_types::value::Kind::StringValue(endpoint.to_owned())),
        },
    );
    let mut fields = HashMap::new();
    fields.insert(
        ENDPOINT_PICKER_METADATA_NAMESPACE.to_owned(),
        prost_wkt_types::Value {
            kind: Some(prost_wkt_types::value::Kind::StructValue(prost_wkt_types::Struct {
                fields: endpoint_fields,
            })),
        },
    );
    prost_wkt_types::Struct { fields }
}

#[test]
fn endpoint_picker_request_body_response_rejects_destination_header_mutation() {
    let response = BodyResponse {
        response: Some(CommonResponse {
            header_mutation: Some(HeaderMutation {
                set_headers: vec![make_hvo(DESTINATION_ENDPOINT_HEADER, "10.0.0.9:8000")],
                ..Default::default()
            }),
            ..Default::default()
        }),
    };

    let error = validate_endpoint_picker_body_response(&response, None).unwrap_err();
    assert!(
        error.to_string().contains("must not mutate the destination header"),
        "body replies must not replace a validated endpoint: {error}"
    );
}

#[test]
fn endpoint_picker_request_body_response_rejects_endpoint_metadata() {
    let response = BodyResponse::default();

    let error = validate_endpoint_picker_body_response(&response, Some(&endpoint_picker_metadata("10.0.0.9:8000")))
        .unwrap_err();
    assert!(
        error.to_string().contains("must not set envoy.lb metadata"),
        "body replies must not replace validated endpoint metadata: {error}"
    );
}

#[test]
fn endpoint_picker_request_body_response_allows_unrelated_edits() {
    let response = BodyResponse {
        response: Some(CommonResponse {
            header_mutation: Some(HeaderMutation {
                set_headers: vec![make_hvo("x-picker-trace", "request-body")],
                ..Default::default()
            }),
            ..Default::default()
        }),
    };
    let mut metadata = prost_wkt_types::Struct::default();
    metadata.fields.insert(
        "picker.trace".to_owned(),
        prost_wkt_types::Value {
            kind: Some(prost_wkt_types::value::Kind::StringValue("body".to_owned())),
        },
    );

    assert!(
        validate_endpoint_picker_body_response(&response, Some(&metadata)).is_ok(),
        "the endpoint-picker profile must still permit unrelated request-body edits"
    );
}

/// Build a filter whose only use is logging a processor error.
fn error_logging_filter() -> ExtProcFilter {
    ExtProcFilter {
        defer_request_processing: false,
        required_pool: None,
        endpoint: Endpoint::from_static("http://127.0.0.1:50051"),
        lazy_channel: std::sync::OnceLock::new(),
        message_timeout: Duration::from_millis(DEFAULT_MESSAGE_TIMEOUT_MS),
        max_message_timeout: None,
        deferred_close_timeout: Duration::from_millis(DEFAULT_DEFERRED_CLOSE_TIMEOUT_MS),
        endpoint_picker_protocol: false,
        lifecycle_timeout: Duration::from_millis(DEFAULT_LIFECYCLE_TIMEOUT_MS),
        request_body_mode: BodySendMode::None,
        response_body_mode: BodySendMode::None,
        response_header_mode: HeaderSendMode::Send,
        status_on_error: DEFAULT_STATUS_ON_ERROR,
        target: "http://127.0.0.1:50051".to_owned(),
    }
}

#[test]
fn unexpected_processor_event_logs_its_kind_without_payload() {
    const SECRET_MARKER: &str = "response-content-must-not-reach-logs";

    let event = ExchangeEvent::RequestHeaders {
        response: HeadersResponse {
            response: Some(CommonResponse {
                header_mutation: Some(HeaderMutation {
                    set_headers: vec![make_hvo("x-private", SECRET_MARKER)],
                    ..Default::default()
                }),
                ..Default::default()
            }),
        },
        metadata: None,
    };
    let Some(ResponseBodyOutcome::Error(error)) = response_body_event_outcome(Ok(event), false) else {
        panic!("an unexpected event must produce a response-body error");
    };
    let filter = error_logging_filter();

    let (_action, logs) = capture_log_output(|| filter.call_or_reject(Err(error.into())));

    assert!(
        logs.contains("RequestHeaders"),
        "the event kind should remain available for diagnosis: {logs}"
    );
    assert!(
        !logs.contains(SECRET_MARKER),
        "processor payload must not reach logs: {logs}"
    );
}

#[test]
fn grpc_status_logs_its_code_without_the_processor_message() {
    const SECRET_MARKER: &str = "status-message-must-not-reach-logs";
    let status = tonic::Status::internal(SECRET_MARKER);
    let Some(ResponseBodyOutcome::Error(error)) = response_body_event_outcome(Err(ExchangeError::Grpc(status)), false)
    else {
        panic!("a non-OK gRPC status must produce a response-body error");
    };

    let (_action, logs) = capture_log_output(|| error_logging_filter().call_or_reject(Err(error.into())));

    assert!(
        logs.contains("Internal"),
        "the gRPC code should remain available for diagnosis: {logs}"
    );
    assert!(
        !logs.contains(SECRET_MARKER),
        "a processor status message can echo request content and must not reach logs: {logs}"
    );
}

#[tokio::test]
async fn rejects_status_on_error_zero() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
status_on_error: 0
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("status_on_error"),
        "error should mention status_on_error: {err}"
    );
}

#[tokio::test]
async fn rejects_status_on_error_out_of_range() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
status_on_error: 600
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("status_on_error"),
        "error should mention status_on_error: {err}"
    );
}

#[tokio::test]
async fn rejects_message_timeout_ms_zero() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
message_timeout_ms: 0
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("message_timeout_ms"),
        "error should reject message_timeout_ms set to 0: {err}"
    );
}

#[tokio::test]
async fn rejects_max_message_timeout_ms_zero() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
max_message_timeout_ms: 0
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("max_message_timeout_ms"),
        "error should reject max_message_timeout_ms set to 0: {err}"
    );
}

#[tokio::test]
async fn rejects_max_message_timeout_ms_less_than_message_timeout_ms() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
message_timeout_ms: 500
max_message_timeout_ms: 100
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("max_message_timeout_ms"),
        "error should reject max_message_timeout_ms less than message_timeout_ms: {err}"
    );
}

#[tokio::test]
async fn accepts_deferred_close_timeout_shorter_than_message_timeout() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
message_timeout_ms: 500
deferred_close_timeout_ms: 100
"#,
    )
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).expect("shorter deferred close should be accepted");
    assert_eq!(filter.name(), "ext_proc");
}

#[tokio::test]
async fn accepts_zero_deferred_close_timeout() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
deferred_close_timeout_ms: 0
"#,
    )
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).expect("zero deferred close should be accepted");
    assert_eq!(filter.name(), "ext_proc");
}

#[tokio::test]
async fn rejects_allowed_override_modes_with_entries() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
allowed_override_modes:
  - request_header_mode: send
    response_header_mode: send
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("allowed_override_modes"),
        "error should mention allowed_override_modes: {err}"
    );
}

// -----------------------------------------------------------------------------
// Pipeline-Level failure_mode
// -----------------------------------------------------------------------------

#[tokio::test]
async fn failure_mode_in_yaml_is_stripped_by_parse() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
failure_mode: open
"#,
    )
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).unwrap();
    assert_eq!(
        filter.name(),
        "ext_proc",
        "failure_mode should be stripped as a structural key and not cause an unknown-field error"
    );
}

#[tokio::test]
async fn filter_entry_captures_failure_mode_open() {
    let entry: praxis_filter::FilterEntry = serde_yaml::from_str(
        r#"
filter: ext_proc
failure_mode: open
target: "http://127.0.0.1:50051"
"#,
    )
    .unwrap();

    assert_eq!(
        entry.failure_mode,
        praxis_filter::FailureMode::Open,
        "FilterEntry should capture failure_mode: open"
    );

    let filter = ExtProcFilter::from_config(&entry.config).unwrap();
    assert_eq!(
        filter.name(),
        "ext_proc",
        "filter should build from the entry config after structural key stripping"
    );
}

#[tokio::test]
async fn filter_entry_captures_failure_mode_closed() {
    let entry: praxis_filter::FilterEntry = serde_yaml::from_str(
        r#"
filter: ext_proc
failure_mode: closed
target: "http://127.0.0.1:50051"
message_timeout_ms: 300
"#,
    )
    .unwrap();

    assert_eq!(
        entry.failure_mode,
        praxis_filter::FailureMode::Closed,
        "FilterEntry should capture failure_mode: closed"
    );

    let filter = ExtProcFilter::from_config(&entry.config).unwrap();
    assert_eq!(
        filter.name(),
        "ext_proc",
        "filter should build from the entry config after structural key stripping"
    );
}

#[tokio::test]
async fn filter_entry_defaults_failure_mode_to_closed() {
    let entry: praxis_filter::FilterEntry = serde_yaml::from_str(
        r#"
filter: ext_proc
target: "http://127.0.0.1:50051"
"#,
    )
    .unwrap();

    assert_eq!(
        entry.failure_mode,
        praxis_filter::FailureMode::Closed,
        "FilterEntry should default failure_mode to Closed"
    );

    let filter = ExtProcFilter::from_config(&entry.config).unwrap();
    assert_eq!(
        filter.name(),
        "ext_proc",
        "filter should build from the entry config without failure_mode"
    );
}

#[tokio::test]
async fn pipeline_builds_with_ext_proc_and_failure_mode() {
    let mut registry = praxis_filter::FilterRegistry::with_builtins();
    registry
        .register("ext_proc", praxis_filter::http_builtin(ExtProcFilter::from_config))
        .unwrap();

    let mut entries: Vec<praxis_filter::FilterEntry> = serde_yaml::from_str(
        r#"
- filter: ext_proc
  failure_mode: open
  target: "http://127.0.0.1:50051"
- filter: ext_proc
  failure_mode: closed
  target: "http://127.0.0.1:50052"
"#,
    )
    .unwrap();

    let pipeline = praxis_filter::FilterPipeline::build(&mut entries, &registry).unwrap();
    assert_eq!(pipeline.len(), 2, "pipeline should contain both ext_proc filters");
}

#[tokio::test]
async fn rejects_negative_max_message_timeout_ms() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
max_message_timeout_ms: -1
"#,
    )
    .unwrap();

    let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
    assert!(
        err.to_string().contains("max_message_timeout_ms") || err.to_string().contains("integer"),
        "error should reject negative max_message_timeout_ms: {err}"
    );
}

// -----------------------------------------------------------------------------
// Proto Conversion: request_to_proto_headers
// -----------------------------------------------------------------------------

#[test]
fn request_to_proto_headers_includes_method_and_path() {
    let req = make_request(Method::POST, "/api/v1/users");
    let ctx = make_ctx(&req);

    let proto = mutations::request_to_proto_headers(&ctx);
    let headers = proto.headers.unwrap().headers;

    let method = headers
        .iter()
        .find(|h| h.key == ":method")
        .expect("should include :method");
    assert_eq!(method.value, "POST", "method pseudo-header should match request method");

    let path = headers.iter().find(|h| h.key == ":path").expect("should include :path");
    assert_eq!(
        path.value, "/api/v1/users",
        "path pseudo-header should match request URI"
    );
}

#[test]
fn request_to_proto_headers_preserves_query_string() {
    let req = make_request(Method::GET, "/search?q=secret&page=1");
    let ctx = make_ctx(&req);

    let proto = mutations::request_to_proto_headers(&ctx);
    let headers = proto.headers.unwrap().headers;

    let path = headers.iter().find(|h| h.key == ":path").expect("should include :path");
    assert_eq!(
        path.value, "/search?q=secret&page=1",
        "path pseudo-header should include query string"
    );
}

#[test]
fn request_to_proto_headers_includes_scheme() {
    let req = make_request(Method::GET, "/");
    let ctx = make_ctx(&req);

    let proto = mutations::request_to_proto_headers(&ctx);
    let headers = proto.headers.unwrap().headers;

    let scheme = headers
        .iter()
        .find(|h| h.key == ":scheme")
        .expect("should include :scheme");
    assert_eq!(scheme.value, "http", "scheme should default to http");
}

#[test]
fn request_to_proto_headers_includes_https_scheme() {
    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);
    ctx.downstream_tls = true;

    let proto = mutations::request_to_proto_headers(&ctx);
    let headers = proto.headers.unwrap().headers;

    let scheme = headers
        .iter()
        .find(|h| h.key == ":scheme")
        .expect("should include :scheme");
    assert_eq!(scheme.value, "https", "scheme should be https when TLS is active");
}

#[test]
fn request_to_proto_headers_includes_authority() {
    let mut req = make_request(Method::GET, "/");
    req.headers.insert("host", "example.com".parse().unwrap());
    let ctx = make_ctx(&req);

    let proto = mutations::request_to_proto_headers(&ctx);
    let headers = proto.headers.unwrap().headers;

    let authority = headers
        .iter()
        .find(|h| h.key == ":authority")
        .expect("should include :authority");
    assert_eq!(authority.value, "example.com", "authority should match host header");
}

#[test]
fn request_to_proto_headers_omits_authority_when_no_host() {
    let req = make_request(Method::GET, "/");
    let ctx = make_ctx(&req);

    let proto = mutations::request_to_proto_headers(&ctx);
    let headers = proto.headers.unwrap().headers;

    assert!(
        headers.iter().all(|h| h.key != ":authority"),
        "should not include :authority when host header is absent"
    );
}

#[test]
fn request_to_proto_headers_includes_request_headers() {
    let mut req = make_request(Method::GET, "/");
    req.headers.insert("content-type", "application/json".parse().unwrap());
    req.headers.insert("x-request-id", "abc-123".parse().unwrap());
    let ctx = make_ctx(&req);

    let proto = mutations::request_to_proto_headers(&ctx);
    let headers = proto.headers.unwrap().headers;

    let ct = headers
        .iter()
        .find(|h| h.key == "content-type")
        .expect("should include content-type");
    assert_eq!(ct.value, "application/json", "content-type should match");

    let rid = headers
        .iter()
        .find(|h| h.key == "x-request-id")
        .expect("should include x-request-id");
    assert_eq!(rid.value, "abc-123", "x-request-id should match");
}

#[test]
fn request_to_proto_headers_preserves_non_utf8_header_bytes() {
    let mut req = make_request(Method::GET, "/");
    req.headers
        .insert("x-binary", http::HeaderValue::from_bytes(b"\xff\xfe").unwrap());
    let ctx = make_ctx(&req);

    let proto = mutations::request_to_proto_headers(&ctx);
    let header = proto
        .headers
        .unwrap()
        .headers
        .into_iter()
        .find(|header| header.key == "x-binary")
        .expect("binary header should be forwarded");
    assert!(header.value.is_empty(), "invalid UTF-8 should not be lossy text");
    assert_eq!(header.raw_value, b"\xff\xfe");
}

// -----------------------------------------------------------------------------
// Proto Conversion: response_to_proto_headers
// -----------------------------------------------------------------------------

#[test]
fn response_to_proto_headers_includes_status() {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.status = StatusCode::NOT_FOUND;
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let proto = mutations::response_to_proto_headers(&ctx);
    let headers = proto.headers.unwrap().headers;

    let status = headers
        .iter()
        .find(|h| h.key == ":status")
        .expect("should include :status");
    assert_eq!(status.value, "404", "status pseudo-header should match response status");
}

#[test]
fn response_to_proto_headers_includes_response_headers() {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.headers.insert("x-powered-by", "praxis".parse().unwrap());
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let proto = mutations::response_to_proto_headers(&ctx);
    let headers = proto.headers.unwrap().headers;

    let hdr = headers
        .iter()
        .find(|h| h.key == "x-powered-by")
        .expect("should include x-powered-by");
    assert_eq!(hdr.value, "praxis", "x-powered-by value should match");
}

#[test]
fn response_to_proto_headers_preserves_non_utf8_header_bytes() {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.headers
        .insert("x-binary", http::HeaderValue::from_bytes(b"\xfe\xff").unwrap());
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let proto = mutations::response_to_proto_headers(&ctx);
    let header = proto
        .headers
        .unwrap()
        .headers
        .into_iter()
        .find(|header| header.key == "x-binary")
        .expect("binary header should be forwarded");
    assert!(header.value.is_empty(), "invalid UTF-8 should not be lossy text");
    assert_eq!(header.raw_value, b"\xfe\xff");
}

#[test]
fn callout_timeout_override_rejects_invalid_protobuf_durations() {
    let response = |seconds: i64, nanos: i32| ProcessingResponse {
        override_message_timeout: Some(prost_types::Duration { seconds, nanos }),
        ..Default::default()
    };

    assert_eq!(
        callout::parse_timeout_override(&response(2, 0), Some(Duration::from_secs(5))),
        Some(Duration::from_secs(2))
    );
    assert!(callout::parse_timeout_override(&response(-1, 0), Some(Duration::from_secs(5))).is_none());
    assert!(callout::parse_timeout_override(&response(1, -1), Some(Duration::from_secs(5))).is_none());
    assert!(callout::parse_timeout_override(&response(1, 1_000_000_000), Some(Duration::from_secs(5))).is_none());
    assert!(callout::parse_timeout_override(&response(0, 0), Some(Duration::from_secs(5))).is_none());
}

#[test]
fn response_to_proto_headers_empty_when_no_response() {
    let req = make_request(Method::GET, "/");
    let ctx = make_ctx(&req);

    let proto = mutations::response_to_proto_headers(&ctx);
    let headers = proto.headers.unwrap().headers;
    assert!(
        headers.is_empty(),
        "headers should be empty when response_header is None"
    );
}

// -----------------------------------------------------------------------------
// Mutation: apply_request_header_mutation
// -----------------------------------------------------------------------------

#[test]
fn apply_request_header_mutation_adds_to_extra_headers() {
    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let mutation = HeaderMutation {
        set_headers: vec![make_appending_hvo("x-custom", "value1")],
        remove_headers: vec![],
    };

    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert_eq!(ctx.extra_request_headers.len(), 1, "should add one header");
    assert_eq!(ctx.extra_request_headers[0].0, "x-custom", "header name should match");
    assert_eq!(ctx.extra_request_headers[0].1, "value1", "header value should match");
}

#[test]
fn apply_request_header_mutation_skips_pseudo_headers() {
    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let mutation = HeaderMutation {
        set_headers: vec![
            make_appending_hvo(":method", "POST"),
            make_appending_hvo(":path", "/new"),
            make_appending_hvo("x-real", "kept"),
        ],
        remove_headers: vec![],
    };

    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert_eq!(ctx.extra_request_headers.len(), 1, "should skip pseudo-headers");
    assert_eq!(
        ctx.extra_request_headers[0].0, "x-real",
        "only non-pseudo header should be added"
    );
}

#[test]
fn apply_request_header_mutation_removes_header() {
    let mut req = make_request(Method::GET, "/");
    req.headers.insert("x-remove-me", "gone".parse().unwrap());
    let mut ctx = make_ctx(&req);

    let mutation = HeaderMutation {
        set_headers: vec![],
        remove_headers: vec!["x-remove-me".to_owned()],
    };

    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert_eq!(
        ctx.request_headers_to_remove.len(),
        1,
        "should queue one header for removal"
    );
    assert_eq!(
        ctx.request_headers_to_remove[0].as_str(),
        "x-remove-me",
        "removed header name should match"
    );
}

#[test]
fn apply_request_header_mutation_removal_skips_pseudo_headers() {
    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let mutation = HeaderMutation {
        set_headers: vec![],
        remove_headers: vec![":method".to_owned(), ":path".to_owned()],
    };

    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert!(
        ctx.request_headers_to_remove.is_empty(),
        "pseudo-header removals should be skipped"
    );
}

#[test]
fn apply_request_header_mutation_overwrite_uses_set_queue() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let mut req = make_request(Method::GET, "/");
    req.headers.insert("x-existing", "old".parse().unwrap());
    let mut ctx = make_ctx(&req);

    let hvo = make_hvo_with_append(
        "x-existing",
        "new",
        HeaderAppendAction::OverwriteIfExistsOrAdd as i32,
        None,
    );
    let mutation = HeaderMutation {
        set_headers: vec![hvo],
        remove_headers: vec![],
    };

    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert!(
        ctx.extra_request_headers.is_empty(),
        "overwrite should not use extra_request_headers"
    );
    assert_eq!(
        ctx.request_headers_to_set.len(),
        1,
        "overwrite should use request_headers_to_set"
    );
    assert_eq!(
        ctx.request_headers_to_set[0].0.as_str(),
        "x-existing",
        "name should match"
    );
    assert_eq!(ctx.request_headers_to_set[0].1, "new", "value should match");
}

#[test]
fn apply_request_header_mutation_overwrite_if_exists_skips_absent() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let hvo = make_hvo_with_append("x-absent", "value", HeaderAppendAction::OverwriteIfExists as i32, None);
    let mutation = HeaderMutation {
        set_headers: vec![hvo],
        remove_headers: vec![],
    };

    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert!(
        ctx.request_headers_to_set.is_empty(),
        "overwrite-if-exists should skip absent headers"
    );
    assert!(
        ctx.extra_request_headers.is_empty(),
        "should not fall through to append"
    );
}

#[test]
fn apply_request_header_mutation_overwrite_if_exists_replaces_present() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let mut req = make_request(Method::GET, "/");
    req.headers.insert("x-existing", "old".parse().unwrap());
    let mut ctx = make_ctx(&req);

    let hvo = make_hvo_with_append("x-existing", "new", HeaderAppendAction::OverwriteIfExists as i32, None);
    let mutation = HeaderMutation {
        set_headers: vec![hvo],
        remove_headers: vec![],
    };

    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert!(
        ctx.extra_request_headers.is_empty(),
        "overwrite-if-exists should not use extra_request_headers"
    );
    assert_eq!(
        ctx.request_headers_to_set.len(),
        1,
        "overwrite-if-exists should use request_headers_to_set when present"
    );
    assert_eq!(ctx.request_headers_to_set[0].1, "new", "value should match");
}

#[test]
fn apply_request_header_mutation_add_if_absent_skips_existing() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let mut req = make_request(Method::GET, "/");
    req.headers.insert("x-existing", "old".parse().unwrap());
    let mut ctx = make_ctx(&req);

    let hvo = make_hvo_with_append("x-existing", "new", HeaderAppendAction::AddIfAbsent as i32, None);
    let mutation = HeaderMutation {
        set_headers: vec![hvo],
        remove_headers: vec![],
    };

    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert!(
        ctx.extra_request_headers.is_empty(),
        "add-if-absent should skip existing headers"
    );
}

#[test]
fn apply_request_header_mutation_add_if_absent_adds_missing() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let hvo = make_hvo_with_append("x-new", "value", HeaderAppendAction::AddIfAbsent as i32, None);
    let mutation = HeaderMutation {
        set_headers: vec![hvo],
        remove_headers: vec![],
    };

    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert_eq!(
        ctx.extra_request_headers.len(),
        1,
        "add-if-absent should add missing headers"
    );
    assert_eq!(ctx.extra_request_headers[0].0, "x-new", "header name should match");
}

#[test]
fn apply_request_header_mutation_records_ordered_pre_read_mutations() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);
    let header_name = http::HeaderName::from_static("x-dest");

    let append_mutation = HeaderMutation {
        set_headers: vec![make_appending_hvo("x-dest", "initial")],
        remove_headers: vec![],
    };
    mutations::apply_request_header_mutation(&append_mutation, &mut ctx);

    let remove_then_set = HeaderMutation {
        set_headers: vec![make_hvo_with_append(
            "x-dest",
            "final",
            HeaderAppendAction::OverwriteIfExistsOrAdd as i32,
            None,
        )],
        remove_headers: vec!["x-dest".to_owned()],
    };
    mutations::apply_request_header_mutation(&remove_then_set, &mut ctx);

    assert_eq!(
        ctx.pre_read_mutations.len(),
        3,
        "should preserve Add, Remove, Set ordering across processor responses"
    );
    assert!(
        matches!(
            &ctx.pre_read_mutations[0],
            TrustedHeaderMutation::Add(name, value) if name == header_name && value == "initial"
        ),
        "first mutation should be the appended initial value"
    );
    assert!(
        matches!(
            &ctx.pre_read_mutations[1],
            TrustedHeaderMutation::Remove(name) if name == header_name
        ),
        "second mutation should remove the destination"
    );
    assert!(
        matches!(
            &ctx.pre_read_mutations[2],
            TrustedHeaderMutation::Set(name, value) if name == header_name && value == "final"
        ),
        "third mutation should set the final destination"
    );
    assert_eq!(
        ctx.resolve_trusted_header(&header_name).unwrap().as_deref(),
        Some("final"),
        "ordered trusted log should resolve to the final value"
    );
}

#[test]
fn ordered_ext_proc_mutations_preserve_earlier_grouped_mutations() {
    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);
    let owner = http::HeaderName::from_static("x-owner");
    ctx.request_headers_to_remove.push(http::header::ACCEPT_ENCODING);
    ctx.request_headers_to_set
        .push((owner.clone(), http::HeaderValue::from_static("tenant-a")));
    ctx.extra_request_headers
        .push((Cow::Borrowed("x-classified"), "yes".to_owned()));

    let mutation = HeaderMutation {
        set_headers: vec![make_appending_hvo("x-ext-proc", "applied")],
        remove_headers: vec![],
    };
    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert!(matches!(
        &ctx.pre_read_mutations[0],
        TrustedHeaderMutation::Remove(name) if name == http::header::ACCEPT_ENCODING
    ));
    assert!(matches!(
        &ctx.pre_read_mutations[1],
        TrustedHeaderMutation::Set(name, value) if name == owner && value == "tenant-a"
    ));
    assert!(matches!(
        &ctx.pre_read_mutations[2],
        TrustedHeaderMutation::Add(name, value) if name == "x-classified" && value == "yes"
    ));
    assert!(matches!(
        &ctx.pre_read_mutations[3],
        TrustedHeaderMutation::Add(name, value) if name == "x-ext-proc" && value == "applied"
    ));
}

// -----------------------------------------------------------------------------
// Mutation: apply_response_header_mutation
// -----------------------------------------------------------------------------

#[test]
fn apply_response_header_mutation_modifies_response() {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let mutation = HeaderMutation {
        set_headers: vec![make_appending_hvo("x-added", "new-value")],
        remove_headers: vec![],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    assert!(ctx.response_headers_modified, "should set response_headers_modified");
    let resp = ctx.response_header.unwrap();
    assert_eq!(
        resp.headers.get("x-added").unwrap(),
        "new-value",
        "header should be inserted"
    );
}

#[test]
fn apply_response_header_mutation_removes_header() {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.headers.insert("x-remove-me", "gone".parse().unwrap());
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let mutation = HeaderMutation {
        set_headers: vec![],
        remove_headers: vec!["x-remove-me".to_owned()],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    assert!(ctx.response_headers_modified, "should set response_headers_modified");
    let resp = ctx.response_header.unwrap();
    assert!(resp.headers.get("x-remove-me").is_none(), "header should be removed");
}

#[test]
fn apply_response_header_mutation_removes_before_sets() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.headers.insert("x-target", "old".parse().unwrap());
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let mutation = HeaderMutation {
        set_headers: vec![make_hvo_with_append(
            "x-target",
            "new",
            HeaderAppendAction::OverwriteIfExistsOrAdd as i32,
            None,
        )],
        remove_headers: vec!["x-target".to_owned()],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    assert!(ctx.response_headers_modified, "should set response_headers_modified");
    let resp = ctx.response_header.unwrap();
    assert_eq!(
        resp.headers.get("x-target").unwrap(),
        "new",
        "remove plus set should leave the new response header value"
    );
}

#[test]
fn apply_response_header_mutation_remove_absent_does_not_mark_modified() {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let mutation = HeaderMutation {
        set_headers: vec![],
        remove_headers: vec!["x-nonexistent".to_owned()],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    assert!(
        !ctx.response_headers_modified,
        "removing an absent header should not mark response as modified"
    );
}

#[test]
fn apply_response_header_mutation_skips_pseudo_headers() {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let mutation = HeaderMutation {
        set_headers: vec![make_appending_hvo(":status", "404")],
        remove_headers: vec![":status".to_owned()],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    assert!(
        !ctx.response_headers_modified,
        "pseudo-header mutations should not mark headers as modified"
    );
}

#[test]
fn apply_response_header_mutation_noop_when_no_response() {
    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let mutation = HeaderMutation {
        set_headers: vec![make_appending_hvo("x-added", "value")],
        remove_headers: vec![],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    assert!(
        !ctx.response_headers_modified,
        "should not modify when response_header is None"
    );
}

// -----------------------------------------------------------------------------
// Mutation: HeaderAppendAction (via set_response_headers)
// -----------------------------------------------------------------------------

#[test]
fn response_header_overwrite_action_replaces() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.headers.insert("x-existing", "original".parse().unwrap());
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let hvo = make_hvo_with_append(
        "x-existing",
        "replaced",
        HeaderAppendAction::OverwriteIfExistsOrAdd as i32,
        None,
    );
    let mutation = HeaderMutation {
        set_headers: vec![hvo],
        remove_headers: vec![],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    let resp = ctx.response_header.unwrap();
    assert_eq!(
        resp.headers.get("x-existing").unwrap(),
        "replaced",
        "overwrite action should replace the existing value"
    );
}

#[test]
fn response_header_zero_action_with_append_true_appends() {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.headers.insert("x-existing", "original".parse().unwrap());
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let mutation = HeaderMutation {
        set_headers: vec![make_hvo_with_append("x-existing", "appended", 0, Some(true))],
        remove_headers: vec![],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    let resp = ctx.response_header.unwrap();
    let values: Vec<&str> = resp
        .headers
        .get_all("x-existing")
        .iter()
        .map(|v| v.to_str().unwrap_or_default())
        .collect();
    assert_eq!(
        values,
        vec!["original", "appended"],
        "deprecated append=true should append"
    );
}

#[test]
fn response_header_zero_action_with_append_false_overwrites() {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.headers.insert("x-existing", "original".parse().unwrap());
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let mutation = HeaderMutation {
        set_headers: vec![make_hvo_with_append("x-existing", "replaced", 0, Some(false))],
        remove_headers: vec![],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    let resp = ctx.response_header.unwrap();
    assert_eq!(
        resp.headers.get("x-existing").unwrap(),
        "replaced",
        "deprecated append=false should overwrite"
    );
}

#[test]
fn response_header_both_unset_overwrites() {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.headers.insert("x-existing", "original".parse().unwrap());
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let mutation = HeaderMutation {
        set_headers: vec![make_hvo("x-existing", "replaced")],
        remove_headers: vec![],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    let resp = ctx.response_header.unwrap();
    let values: Vec<&str> = resp
        .headers
        .get_all("x-existing")
        .iter()
        .map(|v| v.to_str().unwrap_or_default())
        .collect();
    assert_eq!(
        values,
        vec!["replaced"],
        "both fields unset must overwrite, as Envoy's ext_proc filter does"
    );
}

#[test]
fn response_header_overwrite_if_exists_replaces_present() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.headers.insert("x-existing", "original".parse().unwrap());
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let hvo = make_hvo_with_append(
        "x-existing",
        "replaced",
        HeaderAppendAction::OverwriteIfExists as i32,
        None,
    );
    let mutation = HeaderMutation {
        set_headers: vec![hvo],
        remove_headers: vec![],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    assert!(ctx.response_headers_modified, "should mark as modified");
    let resp = ctx.response_header.unwrap();
    assert_eq!(
        resp.headers.get("x-existing").unwrap(),
        "replaced",
        "overwrite-if-exists should replace present header"
    );
}

#[test]
fn response_header_overwrite_if_exists_skips_absent() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let hvo = make_hvo_with_append("x-absent", "value", HeaderAppendAction::OverwriteIfExists as i32, None);
    let mutation = HeaderMutation {
        set_headers: vec![hvo],
        remove_headers: vec![],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    assert!(
        !ctx.response_headers_modified,
        "overwrite-if-exists should not modify when header is absent"
    );
    let resp = ctx.response_header.unwrap();
    assert!(
        resp.headers.get("x-absent").is_none(),
        "absent header should remain absent"
    );
}

#[test]
fn response_header_add_if_absent_adds_missing() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let hvo = make_hvo_with_append("x-new", "value", HeaderAppendAction::AddIfAbsent as i32, None);
    let mutation = HeaderMutation {
        set_headers: vec![hvo],
        remove_headers: vec![],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    assert!(ctx.response_headers_modified, "should mark as modified");
    let resp = ctx.response_header.unwrap();
    assert_eq!(
        resp.headers.get("x-new").unwrap(),
        "value",
        "add-if-absent should add missing header"
    );
}

#[test]
fn response_header_add_if_absent_skips_existing() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.headers.insert("x-existing", "original".parse().unwrap());
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let hvo = make_hvo_with_append("x-existing", "new", HeaderAppendAction::AddIfAbsent as i32, None);
    let mutation = HeaderMutation {
        set_headers: vec![hvo],
        remove_headers: vec![],
    };

    mutations::apply_response_header_mutation(&mutation, &mut ctx, mutations::ResponseEcho::Overwrite);

    assert!(
        !ctx.response_headers_modified,
        "add-if-absent should not modify when header exists"
    );
    let resp = ctx.response_header.unwrap();
    assert_eq!(
        resp.headers.get("x-existing").unwrap(),
        "original",
        "existing header should be unchanged"
    );
}

// -----------------------------------------------------------------------------
// Mutation: immediate_to_rejection
// -----------------------------------------------------------------------------

#[test]
fn immediate_to_rejection_maps_status_body_headers() {
    let imm = ImmediateResponse {
        status: Some(HttpStatus { code: 403 }),
        headers: Some(HeaderMutation {
            set_headers: vec![make_appending_hvo("x-reason", "blocked")],
            remove_headers: vec![],
        }),
        body: "forbidden".to_owned(),
        grpc_status: None,
        details: String::new(),
    };

    let action = mutations::immediate_to_rejection(&imm);
    let rejection = match action {
        FilterAction::Reject(r) => r,
        other => panic!("expected Reject, got {other:?}"),
    };

    assert_eq!(rejection.status, 403, "status should match");
    assert_eq!(rejection.body.unwrap(), Bytes::from("forbidden"), "body should match");
    assert_eq!(rejection.headers.len(), 1, "should have one header");
    assert_eq!(rejection.headers[0].0, "x-reason", "header name should match");
    assert_eq!(rejection.headers[0].1, "blocked", "header value should match");
}

#[test]
fn immediate_to_rejection_defaults_status_to_200() {
    let imm = ImmediateResponse {
        status: None,
        headers: None,
        body: String::new(),
        grpc_status: None,
        details: String::new(),
    };

    let action = mutations::immediate_to_rejection(&imm);
    let rejection = match action {
        FilterAction::Reject(r) => r,
        other => panic!("expected Reject, got {other:?}"),
    };

    assert_eq!(rejection.status, 200, "should default to 200 when status absent");
    assert!(rejection.body.is_none(), "empty body should be None");
    assert!(rejection.headers.is_empty(), "should have no headers");
}

#[test]
fn immediate_to_rejection_clamps_invalid_status() {
    let imm = ImmediateResponse {
        status: Some(HttpStatus { code: 999 }),
        headers: None,
        body: String::new(),
        grpc_status: None,
        details: String::new(),
    };

    let action = mutations::immediate_to_rejection(&imm);
    let rejection = match action {
        FilterAction::Reject(r) => r,
        other => panic!("expected Reject, got {other:?}"),
    };

    assert_eq!(rejection.status, 500, "out-of-range status should clamp to 500");
}

// -----------------------------------------------------------------------------
// Utility: header_value_string
// -----------------------------------------------------------------------------

#[test]
fn header_value_string_prefers_raw_value() {
    let hv = HeaderValue {
        key: "x-test".to_owned(),
        value: "text-value".to_owned(),
        raw_value: b"raw-value".to_vec(),
    };

    assert_eq!(
        mutations::header_value_string(&hv),
        "raw-value",
        "should prefer raw_value when non-empty"
    );
}

#[test]
fn header_value_string_falls_back_to_value() {
    let hv = HeaderValue {
        key: "x-test".to_owned(),
        value: "text-value".to_owned(),
        raw_value: Vec::new(),
    };

    assert_eq!(
        mutations::header_value_string(&hv),
        "text-value",
        "should fall back to value when raw_value is empty"
    );
}

// -----------------------------------------------------------------------------
// Utility: is_pseudo_header
// -----------------------------------------------------------------------------

#[test]
fn is_pseudo_header_detects_colon_prefix() {
    assert!(mutations::is_pseudo_header(":method"), ":method is a pseudo-header");
    assert!(mutations::is_pseudo_header(":path"), ":path is a pseudo-header");
    assert!(mutations::is_pseudo_header(":status"), ":status is a pseudo-header");
    assert!(
        !mutations::is_pseudo_header("content-type"),
        "content-type is not a pseudo-header"
    );
    assert!(
        !mutations::is_pseudo_header("x-custom"),
        "x-custom is not a pseudo-header"
    );
}

// -----------------------------------------------------------------------------
// Mutation: apply_headers_response delegates by phase
// -----------------------------------------------------------------------------

#[test]
fn apply_headers_response_delegates_to_request_phase() {
    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let hr = HeadersResponse {
        response: Some(CommonResponse {
            status: 0,
            header_mutation: Some(HeaderMutation {
                set_headers: vec![make_appending_hvo("x-from-proc", "req")],
                remove_headers: vec![],
            }),
            body_mutation: None,
            trailers: None,
            clear_route_cache: false,
        }),
    };

    mutations::apply_headers_response(&hr, &mut ctx, Phase::Request);

    assert_eq!(
        ctx.extra_request_headers.len(),
        1,
        "should add to extra request headers"
    );
    assert_eq!(
        ctx.extra_request_headers[0].0, "x-from-proc",
        "header name should match"
    );
}

#[test]
fn apply_headers_response_delegates_to_response_phase() {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let hr = HeadersResponse {
        response: Some(CommonResponse {
            status: 0,
            header_mutation: Some(HeaderMutation {
                set_headers: vec![make_appending_hvo("x-from-proc", "resp")],
                remove_headers: vec![],
            }),
            body_mutation: None,
            trailers: None,
            clear_route_cache: false,
        }),
    };

    mutations::apply_headers_response(&hr, &mut ctx, Phase::Response);

    assert!(ctx.response_headers_modified, "should set response_headers_modified");
    let resp = ctx.response_header.unwrap();
    assert_eq!(
        resp.headers.get("x-from-proc").unwrap(),
        "resp",
        "header should be set on response"
    );
}

// -----------------------------------------------------------------------------
// gRPC Callout Integration
// -----------------------------------------------------------------------------

#[tokio::test]
async fn grpc_request_headers_round_trip_applies_mutation() {
    let (addr, _guard) = start_mock_processor(MockBehavior::AddHeader {
        name: "x-injected".to_owned(),
        value: "from-processor".to_owned(),
    })
    .await;

    let channel = connect_channel(addr).await;

    let req = make_request(Method::GET, "/test");
    let mut ctx = make_ctx(&req);
    let timeout = Duration::from_secs(5);

    let action = callout::process_request_headers(channel, &addr.to_string(), timeout, None, &mut ctx)
        .await
        .expect("callout should succeed");

    assert!(
        matches!(action, FilterAction::Continue),
        "action should be Continue after header mutation"
    );
    let injected = ctx.extra_request_headers.iter().find(|(k, _)| k == "x-injected");
    assert!(injected.is_some(), "processor-injected header should be present");
    assert_eq!(
        injected.unwrap().1,
        "from-processor",
        "injected header value should match"
    );
}

#[tokio::test]
async fn grpc_response_headers_round_trip_applies_mutation() {
    let (addr, _guard) = start_mock_processor(MockBehavior::AddHeader {
        name: "x-resp-injected".to_owned(),
        value: "from-processor".to_owned(),
    })
    .await;

    let channel = connect_channel(addr).await;

    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);
    let timeout = Duration::from_secs(5);

    let action = callout::process_response_headers(channel, &addr.to_string(), timeout, None, &mut ctx)
        .await
        .expect("callout should succeed");

    assert!(
        matches!(action, FilterAction::Continue),
        "action should be Continue after response header mutation"
    );
    assert!(ctx.response_headers_modified, "response_headers_modified should be set");
    let resp = ctx.response_header.unwrap();
    assert_eq!(
        resp.headers.get("x-resp-injected").unwrap(),
        "from-processor",
        "response header should be mutated"
    );
}

#[tokio::test]
async fn filter_sends_response_headers_on_existing_exchange() {
    struct TwoPhaseProcessor {
        streams: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait]
    impl ExternalProcessor for TwoPhaseProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            self.streams.fetch_add(1, std::sync::atomic::Ordering::SeqCst);

            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);

            tokio::spawn(async move {
                let first = stream.message().await.unwrap().unwrap();
                assert!(
                    matches!(first.request, Some(processing_request::Request::RequestHeaders(_))),
                    "first ext_proc message should be RequestHeaders"
                );
                let request_response = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: Some(CommonResponse {
                            header_mutation: Some(HeaderMutation {
                                set_headers: vec![make_appending_hvo("x-request-phase", "seen")],
                                remove_headers: vec![],
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(request_response)).await);

                let second = stream.message().await.unwrap().unwrap();
                assert!(
                    matches!(second.request, Some(processing_request::Request::ResponseHeaders(_))),
                    "second ext_proc message should be ResponseHeaders"
                );
                let response_response = ProcessingResponse {
                    response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                        response: Some(CommonResponse {
                            header_mutation: Some(HeaderMutation {
                                set_headers: vec![make_appending_hvo("x-response-phase", "mutated")],
                                remove_headers: vec![],
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(response_response)).await);
            });

            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let streams = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(TwoPhaseProcessor {
        streams: std::sync::Arc::clone(&streams),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  request_header_mode: send
  response_header_mode: send
  request_body_mode: none
  response_body_mode: none
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/same-stream");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let request_action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(request_action, FilterAction::Continue),
        "request header processing should continue, got {request_action:?}"
    );
    assert_eq!(
        streams.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "request phase should open exactly one Process stream"
    );
    assert!(
        ctx.get_filter_state::<ExtProcState>()
            .is_some_and(|state| state.request_phase_complete),
        "request phase should leave the exchange open for response headers"
    );
    assert!(
        ctx.extra_request_headers
            .iter()
            .any(|(name, value)| name == "x-request-phase" && value == "seen"),
        "request header mutation should be applied before response phase"
    );

    let mut resp = make_response();
    ctx.response_header = Some(&mut resp);

    let response_action = filter.on_response(&mut ctx).await.unwrap();
    assert!(
        matches!(response_action, FilterAction::Continue),
        "response header processing should continue"
    );
    assert_eq!(
        streams.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "response phase should reuse the existing Process stream"
    );
    assert!(
        ctx.get_filter_state::<ExtProcState>().is_none(),
        "response phase should close and remove the exchange after response headers"
    );
    assert!(
        ctx.response_headers_modified,
        "response header mutation should mark headers modified"
    );
    assert_eq!(
        ctx.response_header
            .as_ref()
            .unwrap()
            .headers
            .get("x-response-phase")
            .unwrap(),
        "mutated",
        "response header mutation should be applied"
    );
}

#[tokio::test]
async fn response_header_mode_skip_does_not_process_response_headers() {
    let (addr, _guard) = start_mock_processor(MockBehavior::AddHeader {
        name: "x-request-phase".to_owned(),
        value: "seen".to_owned(),
    })
    .await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  request_header_mode: send
  response_header_mode: skip
  request_body_mode: none
  response_body_mode: none
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/skip-response-headers");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let request_action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(request_action, FilterAction::Continue),
        "request header processing should continue, got {request_action:?}"
    );
    assert!(
        ctx.extra_request_headers
            .iter()
            .any(|(name, value)| name == "x-request-phase" && value == "seen"),
        "request header mutation should still be applied"
    );
    assert!(
        ctx.get_filter_state::<ExtProcState>().is_none(),
        "response_header_mode skip should close the exchange after request headers"
    );

    let mut resp = make_response();
    ctx.response_header = Some(&mut resp);

    let response_action = filter.on_response(&mut ctx).await.unwrap();
    assert!(
        matches!(response_action, FilterAction::Continue),
        "response_header_mode skip should pass response headers through"
    );
    assert!(
        !ctx.response_headers_modified,
        "response_header_mode skip should not mutate response headers"
    );
}

#[tokio::test]
async fn grpc_immediate_response_returns_rejection() {
    let (addr, _guard) = start_mock_processor(MockBehavior::ImmediateReject {
        status: 403,
        body: "blocked".to_owned(),
    })
    .await;

    let channel = connect_channel(addr).await;

    let req = make_request(Method::GET, "/secret");
    let mut ctx = make_ctx(&req);
    let timeout = Duration::from_secs(5);

    let action = callout::process_request_headers(channel, &addr.to_string(), timeout, None, &mut ctx)
        .await
        .expect("callout should succeed");

    let rejection = match action {
        FilterAction::Reject(r) => r,
        other => panic!("expected Reject, got {other:?}"),
    };
    assert_eq!(rejection.status, 403, "rejection status should match");
    assert_eq!(
        rejection.body.unwrap(),
        Bytes::from("blocked"),
        "rejection body should match"
    );
}

#[tokio::test]
async fn grpc_noop_response_returns_continue() {
    let (addr, _guard) = start_mock_processor(MockBehavior::Noop).await;

    let channel = connect_channel(addr).await;

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);
    let timeout = Duration::from_secs(5);

    let action = callout::process_request_headers(channel, &addr.to_string(), timeout, None, &mut ctx)
        .await
        .expect("callout should succeed");

    assert!(
        matches!(action, FilterAction::Continue),
        "no-op response should produce Continue"
    );
    assert!(
        ctx.extra_request_headers.is_empty(),
        "no headers should be added for no-op response"
    );
}

#[tokio::test]
async fn grpc_unexpected_response_type_returns_error() {
    let (addr, _guard) = start_mock_processor(MockBehavior::UnexpectedBodyResponse).await;

    let channel = connect_channel(addr).await;

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);
    let timeout = Duration::from_secs(5);

    let result = callout::process_request_headers(channel, &addr.to_string(), timeout, None, &mut ctx).await;

    assert!(result.is_err(), "unexpected response type should return Err");
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("RequestBody"),
        "error should name the unexpected variant: {err}"
    );
    assert!(err.contains("request"), "error should mention the phase: {err}");
}

#[tokio::test]
async fn grpc_phase_mismatched_response_returns_error() {
    let (addr, _guard) = start_mock_processor(MockBehavior::AlwaysResponseHeaders).await;

    let channel = connect_channel(addr).await;

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);
    let timeout = Duration::from_secs(5);

    let result = callout::process_request_headers(channel, &addr.to_string(), timeout, None, &mut ctx).await;

    assert!(result.is_err(), "phase-mismatched response should return Err");
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("ResponseHeaders"),
        "error should name the mismatched variant: {err}"
    );
}

#[tokio::test]
async fn grpc_timeout_returns_error() {
    let (addr, _guard) = start_mock_processor(MockBehavior::Hang).await;

    let channel = connect_channel(addr).await;

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);
    let timeout = Duration::from_millis(50);

    let result = callout::process_request_headers(channel, &addr.to_string(), timeout, None, &mut ctx).await;

    assert!(result.is_err(), "timed-out callout should return Err");
    let err = result.unwrap_err().to_string();
    assert!(err.contains("timeout"), "error should mention timeout: {err}");
}

#[tokio::test]
async fn grpc_timeout_with_filter_returns_status_on_error() {
    let (addr, _guard) = start_mock_processor(MockBehavior::Hang).await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 50
status_on_error: 503
"#,
    ))
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let action = filter.on_request(&mut ctx).await.expect("should not return Err");

    let rejection = match action {
        FilterAction::Reject(r) => r,
        other => panic!("expected Reject, got {other:?}"),
    };
    assert_eq!(
        rejection.status, 503,
        "rejection status should match configured status_on_error"
    );
}

#[tokio::test]
async fn grpc_timeout_with_filter_returns_status_on_error_on_response() {
    let (addr, _guard) = start_mock_processor(MockBehavior::Hang).await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 50
status_on_error: 502
"#,
    ))
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    let action = filter.on_response(&mut ctx).await.expect("should not return Err");

    let rejection = match action {
        FilterAction::Reject(r) => r,
        other => panic!("expected Reject, got {other:?}"),
    };
    assert_eq!(
        rejection.status, 502,
        "rejection status should match configured status_on_error"
    );
}

#[tokio::test]
async fn grpc_override_timeout_extends_deadline() {
    let (addr, _guard) = start_mock_processor(MockBehavior::OverrideThenRespond {
        override_ms: 2000,
        delay_ms: 200,
        name: "x-after-override".to_owned(),
        value: "extended".to_owned(),
    })
    .await;

    let channel = connect_channel(addr).await;

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);
    // Original timeout is shorter than the server delay.
    // Without the override replacing the deadline, this would time out.
    let timeout = Duration::from_millis(100);
    let max_timeout = Some(Duration::from_secs(5));

    let action = callout::process_request_headers(channel, &addr.to_string(), timeout, max_timeout, &mut ctx)
        .await
        .expect("override should extend deadline past the server delay");

    assert!(
        matches!(action, FilterAction::Continue),
        "action should be Continue after override + mutation"
    );
    let injected = ctx.extra_request_headers.iter().find(|(k, _)| k == "x-after-override");
    assert!(
        injected.is_some(),
        "header from post-override response should be present"
    );
}

#[tokio::test]
async fn grpc_override_ignored_without_max_timeout() {
    let (addr, _guard) = start_mock_processor(MockBehavior::OverrideThenRespond {
        override_ms: 500,
        delay_ms: 0,
        name: "x-ignored".to_owned(),
        value: "value".to_owned(),
    })
    .await;

    let channel = connect_channel(addr).await;

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);
    let timeout = Duration::from_secs(5);

    let action = callout::process_request_headers(channel, &addr.to_string(), timeout, None, &mut ctx)
        .await
        .expect("callout should succeed");

    assert!(
        matches!(action, FilterAction::Continue),
        "override without max_timeout should return Continue (no-op)"
    );
    assert!(
        ctx.extra_request_headers.is_empty(),
        "no headers should be added when override is ignored"
    );
}

#[tokio::test]
async fn grpc_override_clamped_to_max_timeout() {
    let (addr, _guard) = start_mock_processor(MockBehavior::OverrideThenRespond {
        override_ms: 5000,
        delay_ms: 300,
        name: "x-late".to_owned(),
        value: "value".to_owned(),
    })
    .await;

    let channel = connect_channel(addr).await;

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);
    let timeout = Duration::from_millis(100);
    // max_timeout is shorter than the server delay, so the clamped
    // override (200ms) expires before the 300ms delayed response.
    let max_timeout = Some(Duration::from_millis(200));

    let result = callout::process_request_headers(channel, &addr.to_string(), timeout, max_timeout, &mut ctx).await;

    assert!(result.is_err(), "clamped override should time out");
    let err = result.unwrap_err().to_string();
    assert!(err.contains("timeout"), "error should mention timeout: {err}");
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

/// Build a minimal [`praxis_filter::Request`].
fn make_request(method: Method, path: &str) -> praxis_filter::Request {
    praxis_filter::Request {
        method,
        uri: path.parse::<Uri>().expect("invalid URI in test"),
        headers: HeaderMap::new(),
    }
}

/// Build a minimal OK [`praxis_filter::Response`].
fn make_response() -> praxis_filter::Response {
    praxis_filter::Response {
        headers: HeaderMap::new(),
        status: StatusCode::OK,
    }
}

/// Deterministic ID generator for tests.
static TEST_ID_GENERATOR: std::sync::LazyLock<praxis_core::id::IdGenerator> =
    std::sync::LazyLock::new(|| praxis_core::id::IdGenerator::with_seed(0));

/// Build a minimal [`HttpFilterContext`] for unit tests.
#[expect(clippy::too_many_lines, reason = "test utility enumerates all context fields")]
fn make_ctx(req: &praxis_filter::Request) -> HttpFilterContext<'_> {
    HttpFilterContext {
        buffered_request_body: None,
        body_done_indices: Vec::new(),
        branch_iterations: HashMap::new(),
        grpc_completion: None,
        client_addr: None,
        client_socket_addr: None,
        local_socket_addr: None,
        cluster: None,
        current_filter_id: None,
        downstream_tls: false,
        endpoint_lease: None,
        hedge_policy: None,
        extensions: praxis_filter::RequestExtensions::default(),
        executed_filter_indices: Vec::new(),
        executed_branch_filters: Vec::new(),
        extra_request_headers: Vec::new(),
        request_headers_to_remove: Vec::new(),
        request_headers_to_set: Vec::new(),
        request_header_mutations: Vec::new(),
        filter_metadata: praxis_filter::FilterMetadata::default(),
        structured_metadata: HashMap::new(),
        pre_read_mutations: Vec::new(),
        prior_pre_read_mutations: Vec::new(),
        filter_results: HashMap::new(),
        filter_state: HashMap::new(),
        health_registry: None,
        job_handle: None,
        id_generator: &TEST_ID_GENERATOR,
        kv_stores: None,
        session_stores: None,
        metrics_route: None,
        peer_identity: None,
        request: req,
        request_body_bytes: 0,
        request_body_mode: BodyMode::Stream,
        request_start: Instant::now(),
        response_delivery_complete: None,
        response_body_bytes: 0,
        response_body_mode: BodyMode::Stream,
        response_header: None,
        response_headers_modified: false,
        subrequest_client: None,
        subrequest_response_mode: praxis_filter::SubRequestResponseMode::Buffered,
        attempted_endpoints: Vec::new(),
        retry_policy: None,
        route_retry_policy: None,
        cluster_admission: None,
        endpoint_reselector: None,
        pinned_endpoint_address: None,
        rewritten_path: None,
        selected_endpoint_index: None,
        time_source: &praxis_core::time::SystemTimeSource,
        upstream: None,
        upstream_reached: false,
    }
}

/// Build a [`HeaderValueOption`] that appends to any existing value.
fn make_appending_hvo(key: &str, value: &str) -> HeaderValueOption {
    make_hvo_with_append(key, value, 0, Some(true))
}

/// Build a [`HeaderValueOption`] with neither append field set, as llm-d sends it.
fn make_hvo(key: &str, value: &str) -> HeaderValueOption {
    HeaderValueOption {
        header: Some(HeaderValue {
            key: key.to_owned(),
            value: value.to_owned(),
            raw_value: Vec::new(),
        }),
        append: None,
        append_action: 0,
    }
}

/// Build a [`HeaderValueOption`] with explicit append control.
fn make_hvo_with_append(key: &str, value: &str, append_action: i32, append: Option<bool>) -> HeaderValueOption {
    HeaderValueOption {
        header: Some(HeaderValue {
            key: key.to_owned(),
            value: value.to_owned(),
            raw_value: Vec::new(),
        }),
        append,
        append_action,
    }
}

/// Connect a tonic [`Channel`] to the given address.
async fn connect_channel(addr: SocketAddr) -> Channel {
    Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap()
}

/// Parse a minimal valid config for default-checking tests.
fn minimal_config() -> ExtProcConfig {
    let yaml: serde_yaml::Value = serde_yaml::from_str(r#"target: "http://127.0.0.1:50051""#).unwrap();
    parse_filter_config("ext_proc", &yaml).unwrap()
}

// -----------------------------------------------------------------------------
// Mock gRPC Server
// -----------------------------------------------------------------------------

use std::{net::SocketAddr, pin::Pin};

use async_trait::async_trait;
use tokio::sync::oneshot;
use tokio_stream::Stream;

use crate::proto::envoy::service::ext_proc::v3::{
    BodyResponse, ProcessingRequest, ProcessingResponse, ProtocolConfiguration, TrailersResponse,
    external_processor_server::{ExternalProcessor, ExternalProcessorServer},
    processing_request, processing_response,
};

/// Configurable behavior for the mock external processor.
#[derive(Clone)]
enum MockBehavior {
    /// Add a header to the response mutation.
    AddHeader { name: String, value: String },

    /// Return an `ImmediateResponse` rejection.
    ImmediateReject { status: i32, body: String },

    /// Return a response with no mutations.
    Noop,

    /// Never respond (for timeout testing).
    Hang,

    /// Return an unexpected `RequestBody` response type.
    UnexpectedBodyResponse,

    /// Return `ResponseHeaders` regardless of request phase.
    AlwaysResponseHeaders,

    /// Send an `override_message_timeout` first, then the real response.
    OverrideThenRespond {
        override_ms: u64,
        delay_ms: u64,
        name: String,
        value: String,
    },
}

/// Mock implementation of the Envoy `ExternalProcessor` gRPC service.
struct MockProcessor {
    behavior: MockBehavior,
}

#[async_trait]
impl ExternalProcessor for MockProcessor {
    type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

    async fn process(
        &self,
        request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
    ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
        let mut stream = request.into_inner();
        let msg = stream
            .message()
            .await?
            .ok_or_else(|| tonic::Status::internal("empty request stream"))?;

        match &self.behavior {
            MockBehavior::OverrideThenRespond {
                override_ms,
                delay_ms,
                name,
                value,
            } => {
                let override_resp = build_override_response(*override_ms);
                let real_resp = build_add_header_response(&msg, name, value);
                let delay = Duration::from_millis(*delay_ms);
                let (tx, rx) = tokio::sync::mpsc::channel(2);
                tokio::spawn(async move {
                    drop(tx.send(Ok(override_resp)).await);
                    tokio::time::sleep(delay).await;
                    drop(tx.send(Ok(real_resp)).await);
                });
                let output = tokio_stream::wrappers::ReceiverStream::new(rx);
                Ok(tonic::Response::new(Box::pin(output)))
            },
            behavior => {
                let responses = build_mock_responses(behavior, &msg).await;
                let output = futures::stream::iter(responses.into_iter().map(Ok));
                Ok(tonic::Response::new(Box::pin(output)))
            },
        }
    }
}

/// Dispatch mock behavior to response builder(s).
async fn build_mock_responses(behavior: &MockBehavior, msg: &ProcessingRequest) -> Vec<ProcessingResponse> {
    match behavior {
        MockBehavior::Hang => {
            futures::future::pending::<()>().await;
            unreachable!("pending future should never resolve");
        },
        MockBehavior::OverrideThenRespond { .. } => {
            unreachable!("handled directly in process()")
        },
        MockBehavior::Noop => vec![build_noop_response(msg)],
        MockBehavior::AddHeader { name, value } => vec![build_add_header_response(msg, name, value)],
        MockBehavior::ImmediateReject { status, body } => vec![build_immediate_response(*status, body)],
        MockBehavior::UnexpectedBodyResponse => vec![build_unexpected_body_response()],
        MockBehavior::AlwaysResponseHeaders => vec![build_always_response_headers()],
    }
}

/// Build a response that echoes back the phase with no mutations.
fn build_noop_response(req: &ProcessingRequest) -> ProcessingResponse {
    let response = match &req.request {
        Some(processing_request::Request::RequestHeaders(_)) => {
            processing_response::Response::RequestHeaders(HeadersResponse { response: None })
        },
        Some(processing_request::Request::RequestBody(_)) => {
            processing_response::Response::RequestBody(BodyResponse { response: None })
        },
        Some(processing_request::Request::RequestTrailers(_)) => {
            processing_response::Response::RequestTrailers(TrailersResponse { header_mutation: None })
        },
        Some(processing_request::Request::ResponseHeaders(_)) => {
            processing_response::Response::ResponseHeaders(HeadersResponse { response: None })
        },
        Some(processing_request::Request::ResponseBody(_)) => {
            processing_response::Response::ResponseBody(BodyResponse { response: None })
        },
        Some(processing_request::Request::ResponseTrailers(_)) => {
            processing_response::Response::ResponseTrailers(TrailersResponse { header_mutation: None })
        },
        None => processing_response::Response::RequestHeaders(HeadersResponse { response: None }),
    };
    ProcessingResponse {
        response: Some(response),
        ..Default::default()
    }
}

/// Build a response that adds a single header via [`HeaderMutation`].
fn build_add_header_response(req: &ProcessingRequest, name: &str, value: &str) -> ProcessingResponse {
    let mutation = Some(HeaderMutation {
        set_headers: vec![make_appending_hvo(name, value)],
        remove_headers: vec![],
    });
    let common = Some(CommonResponse {
        status: 0,
        header_mutation: mutation,
        body_mutation: None,
        trailers: None,
        clear_route_cache: false,
    });
    let response = match &req.request {
        Some(processing_request::Request::ResponseHeaders(_)) => {
            processing_response::Response::ResponseHeaders(HeadersResponse { response: common })
        },
        _ => processing_response::Response::RequestHeaders(HeadersResponse { response: common }),
    };
    ProcessingResponse {
        response: Some(response),
        ..Default::default()
    }
}

/// Build an [`ImmediateResponse`] rejection.
fn build_immediate_response(status: i32, body: &str) -> ProcessingResponse {
    ProcessingResponse {
        response: Some(processing_response::Response::ImmediateResponse(ImmediateResponse {
            status: Some(HttpStatus { code: status }),
            headers: None,
            body: body.to_owned(),
            grpc_status: None,
            details: String::new(),
        })),
        ..Default::default()
    }
}

/// Build a response with only `override_message_timeout` and no `response` oneof.
fn build_override_response(override_ms: u64) -> ProcessingResponse {
    ProcessingResponse {
        response: None,
        override_message_timeout: Some(prost_types::Duration {
            seconds: i64::try_from(override_ms / 1000).unwrap_or(0),
            nanos: i32::try_from((override_ms % 1000) * 1_000_000).unwrap_or(0),
        }),
        ..Default::default()
    }
}

/// Build a `RequestBody` response to trigger the unexpected-type error path.
fn build_unexpected_body_response() -> ProcessingResponse {
    ProcessingResponse {
        response: Some(processing_response::Response::RequestBody(BodyResponse {
            response: None,
        })),
        ..Default::default()
    }
}

/// Build a `ResponseHeaders` response regardless of the request phase.
fn build_always_response_headers() -> ProcessingResponse {
    ProcessingResponse {
        response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
            response: None,
        })),
        ..Default::default()
    }
}

/// RAII guard that shuts down the mock gRPC server on drop.
struct MockServerGuard {
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for MockServerGuard {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

/// Start a mock `ExternalProcessor` gRPC server on a random port.
///
/// Returns the listen address and an RAII guard that shuts down
/// the server when dropped.
async fn start_mock_processor(behavior: MockBehavior) -> (SocketAddr, MockServerGuard) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    let svc = ExternalProcessorServer::new(MockProcessor { behavior });

    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });

    wait_for_server(addr).await;

    let guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };
    (addr, guard)
}

/// Poll until the server accepts a TCP connection.
async fn wait_for_server(addr: SocketAddr) {
    for _ in 0..100 {
        if tokio::net::TcpStream::connect(addr).await.is_ok() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("mock server at {addr} did not become ready");
}

// =============================================================================
// Duplex Exchange Tests
// =============================================================================

fn default_exchange_config() -> ExchangeConfig {
    ExchangeConfig {
        message_timeout: Duration::from_secs(5),
        max_message_timeout: None,
        request_body_mode: BodySendMode::None,
        response_body_mode: BodySendMode::None,
    }
}

fn streamed_body_exchange_config() -> ExchangeConfig {
    ExchangeConfig {
        request_body_mode: BodySendMode::Streamed,
        response_body_mode: BodySendMode::Streamed,
        ..default_exchange_config()
    }
}

fn full_duplex_exchange_config() -> ExchangeConfig {
    ExchangeConfig {
        request_body_mode: BodySendMode::FullDuplexStreamed,
        response_body_mode: BodySendMode::FullDuplexStreamed,
        ..default_exchange_config()
    }
}

// -----------------------------------------------------------------------------
// Duplex Mock Server
// -----------------------------------------------------------------------------

/// Configurable behavior for the duplex mock processor.
///
/// Unlike [`MockBehavior`] which handles one message,
/// this reads the full conversation.
#[derive(Clone)]
enum DuplexBehavior {
    /// Read request headers, respond with header mutation.
    EchoHeaders { name: String, value: String },

    /// Read headers + body chunks. Respond only after body EOS.
    /// Returns header response then body response.
    DelayedRouting { header_name: String, header_value: String },

    /// Respond with ImmediateResponse on request headers.
    ImmediateOnHeaders { status: i32, body: String },

    /// Read headers, then respond with ImmediateResponse on first body chunk.
    ImmediateOnBody { status: i32, body: String },

    /// Read headers + body EOS, respond with multiple StreamedBodyResponse chunks.
    StreamedBodyChunks { chunks: Vec<Vec<u8>> },

    /// Handle full lifecycle: request headers, request body, response headers.
    FullLifecycle {
        req_header_name: String,
        req_header_value: String,
        resp_header_name: String,
        resp_header_value: String,
    },

    /// Read headers + body EOS. Body response has header mutation but no body mutation.
    HeaderOnlyBodyResponse { header_name: String, header_value: String },

    /// Never respond (timeout testing).
    Hang,

    /// Close stream immediately without responding.
    CloseEarly,

    /// Send override_message_timeout then delayed header response.
    OverrideTimeout {
        override_ms: u64,
        delay_ms: u64,
        name: String,
        value: String,
    },

    /// Echo headers, respond with unexpected body response type.
    UnexpectedResponseType,

    /// Read headers + body, respond to both. Body response uses
    /// simple BodyMutation (not streamed).
    HeadersAndBody,
}

struct DuplexMockProcessor {
    behavior: DuplexBehavior,
}

#[async_trait]
impl ExternalProcessor for DuplexMockProcessor {
    type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

    async fn process(
        &self,
        request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
    ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
        let mut stream = request.into_inner();
        let behavior = self.behavior.clone();

        let (tx, rx) = tokio::sync::mpsc::channel(16);
        tokio::spawn(async move {
            match behavior {
                DuplexBehavior::EchoHeaders { name, value } => {
                    let msg = stream.message().await.unwrap().unwrap();
                    let resp = build_add_header_response(&msg, &name, &value);
                    drop(tx.send(Ok(resp)).await);
                },
                DuplexBehavior::DelayedRouting {
                    header_name,
                    header_value,
                } => {
                    let header_msg = stream.message().await.unwrap().unwrap();
                    loop {
                        let body_msg = stream.message().await.unwrap().unwrap();
                        if let Some(processing_request::Request::RequestBody(b)) = &body_msg.request
                            && b.end_of_stream
                        {
                            break;
                        }
                    }
                    let header_resp = build_add_header_response(&header_msg, &header_name, &header_value);
                    drop(tx.send(Ok(header_resp)).await);
                    use crate::proto::envoy::service::ext_proc::v3::{
                        BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                    };
                    let body_resp = ProcessingResponse {
                        response: Some(processing_response::Response::RequestBody(BodyResponse {
                            response: Some(CommonResponse {
                                body_mutation: Some(BodyMutation {
                                    mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                                        body: Vec::new(),
                                        end_of_stream: true,
                                    })),
                                }),
                                ..Default::default()
                            }),
                        })),
                        ..Default::default()
                    };
                    drop(tx.send(Ok(body_resp)).await);
                },
                DuplexBehavior::ImmediateOnHeaders { status, body } => {
                    let _msg = stream.message().await.unwrap().unwrap();
                    let resp = build_immediate_response(status, &body);
                    drop(tx.send(Ok(resp)).await);
                },
                DuplexBehavior::ImmediateOnBody { status, body } => {
                    let _headers = stream.message().await.unwrap().unwrap();
                    let header_resp = ProcessingResponse {
                        response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                            response: None,
                        })),
                        ..Default::default()
                    };
                    drop(tx.send(Ok(header_resp)).await);
                    let _body_msg = stream.message().await.unwrap().unwrap();
                    let resp = build_immediate_response(status, &body);
                    drop(tx.send(Ok(resp)).await);
                },
                DuplexBehavior::StreamedBodyChunks { chunks } => {
                    let _headers = stream.message().await.unwrap().unwrap();
                    loop {
                        let body_msg = stream.message().await.unwrap().unwrap();
                        if let Some(processing_request::Request::RequestBody(b)) = &body_msg.request
                            && b.end_of_stream
                        {
                            break;
                        }
                    }
                    let header_resp = ProcessingResponse {
                        response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                            response: None,
                        })),
                        ..Default::default()
                    };
                    drop(tx.send(Ok(header_resp)).await);

                    for (i, chunk) in chunks.iter().enumerate() {
                        let is_last = i == chunks.len() - 1;
                        use crate::proto::envoy::service::ext_proc::v3::{
                            BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                        };
                        let body_resp = ProcessingResponse {
                            response: Some(processing_response::Response::RequestBody(BodyResponse {
                                response: Some(CommonResponse {
                                    body_mutation: Some(BodyMutation {
                                        mutation: Some(body_mutation::Mutation::StreamedResponse(
                                            StreamedBodyResponse {
                                                body: chunk.clone(),
                                                end_of_stream: is_last,
                                            },
                                        )),
                                    }),
                                    ..Default::default()
                                }),
                            })),
                            ..Default::default()
                        };
                        drop(tx.send(Ok(body_resp)).await);
                    }
                },
                DuplexBehavior::FullLifecycle {
                    req_header_name,
                    req_header_value,
                    resp_header_name,
                    resp_header_value,
                } => {
                    let header_msg = stream.message().await.unwrap().unwrap();
                    let req_resp = build_add_header_response(&header_msg, &req_header_name, &req_header_value);
                    drop(tx.send(Ok(req_resp)).await);

                    while let Ok(Some(msg)) = stream.message().await {
                        if let Some(processing_request::Request::ResponseHeaders(_)) = msg.request {
                            let resp_resp = ProcessingResponse {
                                response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                                    response: Some(CommonResponse {
                                        header_mutation: Some(HeaderMutation {
                                            set_headers: vec![make_appending_hvo(
                                                &resp_header_name,
                                                &resp_header_value,
                                            )],
                                            remove_headers: vec![],
                                        }),
                                        ..Default::default()
                                    }),
                                })),
                                ..Default::default()
                            };
                            drop(tx.send(Ok(resp_resp)).await);
                            break;
                        }
                    }
                },
                DuplexBehavior::HeaderOnlyBodyResponse {
                    header_name,
                    header_value,
                } => {
                    let _headers_msg = stream.message().await.unwrap().unwrap();
                    loop {
                        let body_msg = stream.message().await.unwrap().unwrap();
                        if let Some(processing_request::Request::RequestBody(b)) = &body_msg.request
                            && b.end_of_stream
                        {
                            break;
                        }
                    }
                    let header_resp = ProcessingResponse {
                        response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                            response: None,
                        })),
                        ..Default::default()
                    };
                    drop(tx.send(Ok(header_resp)).await);
                    use crate::proto::envoy::service::{
                        common::v3::{HeaderValue, HeaderValueOption},
                        ext_proc::v3::{CommonResponse, HeaderMutation},
                    };
                    let body_resp = ProcessingResponse {
                        response: Some(processing_response::Response::RequestBody(BodyResponse {
                            response: Some(CommonResponse {
                                header_mutation: Some(HeaderMutation {
                                    set_headers: vec![HeaderValueOption {
                                        header: Some(HeaderValue {
                                            key: header_name,
                                            raw_value: header_value.into_bytes(),
                                            ..Default::default()
                                        }),
                                        ..Default::default()
                                    }],
                                    ..Default::default()
                                }),
                                body_mutation: None,
                                ..Default::default()
                            }),
                        })),
                        ..Default::default()
                    };
                    drop(tx.send(Ok(body_resp)).await);
                },
                DuplexBehavior::Hang => {
                    futures::future::pending::<()>().await;
                },
                DuplexBehavior::CloseEarly => {},
                DuplexBehavior::OverrideTimeout {
                    override_ms,
                    delay_ms,
                    name,
                    value,
                } => {
                    let msg = stream.message().await.unwrap().unwrap();
                    let override_resp = build_override_response(override_ms);
                    drop(tx.send(Ok(override_resp)).await);
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    let real_resp = build_add_header_response(&msg, &name, &value);
                    drop(tx.send(Ok(real_resp)).await);
                },
                DuplexBehavior::UnexpectedResponseType => {
                    let _msg = stream.message().await.unwrap().unwrap();
                    let resp = build_unexpected_body_response();
                    drop(tx.send(Ok(resp)).await);
                },
                DuplexBehavior::HeadersAndBody => {
                    let header_msg = stream.message().await.unwrap().unwrap();
                    let header_resp = build_noop_response(&header_msg);
                    drop(tx.send(Ok(header_resp)).await);

                    let _body_msg = stream.message().await.unwrap().unwrap();
                    let body_resp = ProcessingResponse {
                        response: Some(processing_response::Response::RequestBody(BodyResponse {
                            response: None,
                        })),
                        ..Default::default()
                    };
                    drop(tx.send(Ok(body_resp)).await);
                },
            }
        });

        let output = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(tonic::Response::new(Box::pin(output)))
    }
}

async fn start_duplex_processor(behavior: DuplexBehavior) -> (SocketAddr, MockServerGuard) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    let svc = ExternalProcessorServer::new(DuplexMockProcessor { behavior });

    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });

    wait_for_server(addr).await;

    let guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };
    (addr, guard)
}

fn make_request_headers() -> processing_request::Request {
    processing_request::Request::RequestHeaders(HttpHeaders {
        headers: Some(proto::envoy::service::ext_proc::v3::HeaderMap {
            headers: vec![HeaderValue {
                key: ":method".to_owned(),
                value: "GET".to_owned(),
                raw_value: Vec::new(),
            }],
        }),
        end_of_stream: false,
    })
}

fn make_request_body(body: &[u8], end_of_stream: bool) -> processing_request::Request {
    processing_request::Request::RequestBody(HttpBody {
        body: Bytes::copy_from_slice(body),
        end_of_stream,
    })
}

fn make_response_headers() -> processing_request::Request {
    processing_request::Request::ResponseHeaders(HttpHeaders {
        headers: Some(proto::envoy::service::ext_proc::v3::HeaderMap {
            headers: vec![HeaderValue {
                key: ":status".to_owned(),
                value: "200".to_owned(),
                raw_value: Vec::new(),
            }],
        }),
        end_of_stream: false,
    })
}

fn make_request_trailers() -> processing_request::Request {
    processing_request::Request::RequestTrailers(HttpTrailers {
        trailers: Some(proto::envoy::service::ext_proc::v3::HeaderMap { headers: vec![] }),
    })
}

// -----------------------------------------------------------------------------
// Duplex Exchange Test Functions
// -----------------------------------------------------------------------------

/// Mock that records the protocol_config from the first message.
struct ProtocolConfigRecorder {
    recorded: std::sync::Arc<tokio::sync::Mutex<Option<ProtocolConfiguration>>>,
}

#[async_trait]
impl ExternalProcessor for ProtocolConfigRecorder {
    type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

    async fn process(
        &self,
        request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
    ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
        let mut stream = request.into_inner();
        let recorded = self.recorded.clone();

        let (tx, rx) = tokio::sync::mpsc::channel(4);
        tokio::spawn(async move {
            let mut first = true;
            while let Ok(Some(msg)) = stream.message().await {
                if first {
                    *recorded.lock().await = msg.protocol_config;
                    first = false;
                }
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);
            }
        });

        let output = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(tonic::Response::new(Box::pin(output)))
    }
}

#[tokio::test]
async fn duplex_first_message_includes_protocol_config() {
    let recorded = std::sync::Arc::new(tokio::sync::Mutex::new(None));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    let svc = ExternalProcessorServer::new(ProtocolConfigRecorder {
        recorded: recorded.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        request_body_mode: BodySendMode::FullDuplexStreamed,
        response_body_mode: BodySendMode::FullDuplexStreamed,
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let _resp = exchange.receive().await.unwrap();

    let pc = recorded.lock().await;
    let pc = pc.as_ref().expect("first message should include protocol_config");
    assert_eq!(
        pc.request_body_mode, 4,
        "request_body_mode should be FULL_DUPLEX_STREAMED"
    );
    assert_eq!(
        pc.response_body_mode, 4,
        "response_body_mode should be FULL_DUPLEX_STREAMED"
    );

    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_second_message_omits_protocol_config() {
    let all_configs: std::sync::Arc<tokio::sync::Mutex<Vec<Option<ProtocolConfiguration>>>> =
        std::sync::Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    struct AllConfigRecorder {
        configs: std::sync::Arc<tokio::sync::Mutex<Vec<Option<ProtocolConfiguration>>>>,
    }

    #[async_trait]
    impl ExternalProcessor for AllConfigRecorder {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let configs = self.configs.clone();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(msg)) = stream.message().await {
                    configs.lock().await.push(msg.protocol_config);
                    let resp = build_noop_response(&msg);
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let svc = ExternalProcessorServer::new(AllConfigRecorder {
        configs: all_configs.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &streamed_body_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _r1 = exchange.receive().await.unwrap();
    exchange.send(make_request_body(b"data", true)).await.unwrap();
    let _r2 = exchange.receive().await.unwrap();

    drop(exchange);
    let _ = shutdown_tx.send(());

    let configs = all_configs.lock().await;
    assert_eq!(configs.len(), 2, "server should have received 2 messages");
    assert!(configs[0].is_some(), "first message should include protocol_config");
    assert!(configs[1].is_none(), "second message should omit protocol_config");
}

#[tokio::test]
async fn duplex_request_headers_round_trip() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::EchoHeaders {
        name: "x-injected".to_owned(),
        value: "from-duplex".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let resp = exchange.receive().await.unwrap();
    assert!(
        matches!(resp, ExchangeEvent::RequestHeaders { .. }),
        "should receive a response with header mutation"
    );
}

#[tokio::test]
async fn duplex_request_body_round_trip() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::HeadersAndBody).await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &streamed_body_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _hdr_resp = exchange.receive().await.unwrap();
    exchange.send(make_request_body(b"hello", true)).await.unwrap();
    let body_resp = exchange.receive().await.unwrap();
    assert!(
        matches!(body_resp, ExchangeEvent::RequestBody { .. }),
        "should receive a body response"
    );
}

#[tokio::test]
async fn duplex_delayed_routing_no_deadlock() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::DelayedRouting {
        header_name: "x-endpoint".to_owned(),
        header_value: "10.0.0.1:8080".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    exchange.send(make_request_body(b"chunk1", false)).await.unwrap();
    exchange.send(make_request_body(b"chunk2", true)).await.unwrap();

    let header_resp = exchange.receive().await.unwrap();
    assert!(
        matches!(header_resp, ExchangeEvent::RequestHeaders { .. }),
        "should receive deferred header response after body EOS"
    );
    let body_resp = exchange.receive().await.unwrap();
    assert!(
        matches!(body_resp, ExchangeEvent::RequestBody { .. }),
        "should receive body response after header response"
    );
}

#[tokio::test]
async fn duplex_multiple_sends_before_any_receive() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::DelayedRouting {
        header_name: "x-ep".to_owned(),
        header_value: "ep1".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    exchange.send(make_request_body(b"all-at-once", true)).await.unwrap();

    let r1 = exchange.receive().await.unwrap();
    let r2 = exchange.receive().await.unwrap();
    assert!(
        matches!(r1, ExchangeEvent::RequestHeaders { .. }),
        "first response should exist"
    );
    assert!(
        matches!(r2, ExchangeEvent::RequestBody { .. }),
        "second response should exist"
    );
}

#[tokio::test]
async fn duplex_response_headers_on_same_stream() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::FullLifecycle {
        req_header_name: "x-req".to_owned(),
        req_header_value: "val".to_owned(),
        resp_header_name: "x-resp".to_owned(),
        resp_header_value: "val".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    let _req_resp = exchange.receive().await.unwrap();

    exchange.send(make_response_headers()).await.unwrap();
    let resp_resp = exchange.receive().await.unwrap();
    assert!(
        matches!(resp_resp, ExchangeEvent::ResponseHeaders { .. }),
        "should receive response headers on the same stream"
    );
}

#[tokio::test]
async fn duplex_streamed_body_chunks() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::StreamedBodyChunks {
        chunks: vec![b"chunk1".to_vec(), b"chunk2".to_vec(), b"chunk3".to_vec()],
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    exchange.send(make_request_body(b"body", true)).await.unwrap();

    let _header_resp = exchange.receive().await.unwrap();

    let mut chunks_received = 0;
    for _ in 0..3 {
        let resp = exchange.receive().await.unwrap();
        assert!(
            matches!(resp, ExchangeEvent::RequestBody { .. }),
            "should receive body response chunk"
        );
        chunks_received += 1;
    }
    assert_eq!(chunks_received, 3, "should receive all 3 streamed body chunks");
}

#[tokio::test]
async fn duplex_immediate_response_on_headers() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::ImmediateOnHeaders {
        status: 403,
        body: "blocked".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    let resp = exchange.receive().await.unwrap();
    assert!(
        matches!(resp, ExchangeEvent::Immediate { .. }),
        "should receive ImmediateResponse during headers"
    );
}

#[tokio::test]
async fn duplex_immediate_response_on_body() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::ImmediateOnBody {
        status: 413,
        body: "too large".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &streamed_body_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    let _hdr = exchange.receive().await.unwrap();
    exchange.send(make_request_body(b"big", true)).await.unwrap();
    let resp = exchange.receive().await.unwrap();
    assert!(
        matches!(resp, ExchangeEvent::Immediate { .. }),
        "should receive ImmediateResponse during body"
    );
}

#[tokio::test]
async fn duplex_unexpected_response_type_rejected() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::UnexpectedResponseType).await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "wrong-phase response should be rejected by output validation"
    );
}

#[tokio::test]
async fn duplex_empty_stream_error() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::CloseEarly).await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::EmptyStream)),
        "should return EmptyStream when server closes without responding"
    );
}

#[tokio::test]
async fn duplex_timeout_before_response() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::Hang).await;
    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        message_timeout: Duration::from_millis(50),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::Timeout)),
        "should timeout when server hangs"
    );
}

#[tokio::test]
async fn duplex_timeout_override_accepted() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::OverrideTimeout {
        override_ms: 2000,
        delay_ms: 200,
        name: "x-after".to_owned(),
        value: "override".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        message_timeout: Duration::from_millis(100),
        max_message_timeout: Some(Duration::from_secs(5)),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let resp = exchange.receive().await.unwrap();
    assert!(
        matches!(resp, ExchangeEvent::RequestHeaders { .. }),
        "override should extend deadline past delay"
    );
}

#[tokio::test]
async fn duplex_timeout_override_clamped() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::OverrideTimeout {
        override_ms: 5000,
        delay_ms: 300,
        name: "x-late".to_owned(),
        value: "val".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        message_timeout: Duration::from_millis(100),
        max_message_timeout: Some(Duration::from_millis(200)),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::Timeout)),
        "clamped override should still timeout"
    );
}

#[tokio::test]
async fn duplex_timeout_override_ignored_without_max() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::OverrideTimeout {
        override_ms: 500,
        delay_ms: 0,
        name: "x-after".to_owned(),
        value: "val".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    // Override envelope is consumed and ignored (no max_timeout
    // configured). The real response follows.
    let event = exchange.receive().await.unwrap();
    assert!(
        matches!(event, ExchangeEvent::RequestHeaders { .. }),
        "override without max_timeout is consumed and ignored; real response returned"
    );
}

#[test]
fn exchange_is_send_and_sync() {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    assert_send::<ExtProcExchange>();
    assert_sync::<ExtProcExchange>();
}

#[tokio::test]
async fn duplex_transport_error() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);

    let channel = Endpoint::from_shared(format!("http://{addr}")).unwrap().connect_lazy();

    let config = ExchangeConfig {
        message_timeout: Duration::from_millis(500),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    let send_result = exchange.send(make_request_headers()).await;
    if send_result.is_err() {
        return;
    }
    let recv_result = exchange.receive().await;
    assert!(recv_result.is_err(), "connecting to closed port should fail on receive");
}

#[tokio::test]
async fn duplex_finish_sending_causes_server_eof() {
    let eof_observed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    struct EofObserver {
        eof_observed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    #[async_trait]
    impl ExternalProcessor for EofObserver {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let eof_flag = self.eof_observed.clone();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(msg)) = stream.message().await {
                    let resp = build_noop_response(&msg);
                    drop(tx.send(Ok(resp)).await);
                }
                eof_flag.store(true, std::sync::atomic::Ordering::SeqCst);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let svc = ExternalProcessorServer::new(EofObserver {
        eof_observed: eof_observed.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _resp = exchange.receive().await.unwrap();
    exchange.finish_sending();

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        eof_observed.load(std::sync::atomic::Ordering::SeqCst),
        "server should observe EOF on request stream after finish_sending"
    );

    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_receive_after_finish_sending() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::DelayedRouting {
        header_name: "x-ep".to_owned(),
        header_value: "ep1".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    exchange.send(make_request_body(b"data", true)).await.unwrap();
    exchange.finish_sending();

    let r1 = exchange.receive().await.unwrap();
    assert!(
        matches!(r1, ExchangeEvent::RequestHeaders { .. }),
        "should still receive after finish_sending"
    );
    let r2 = exchange.receive().await.unwrap();
    assert!(
        matches!(r2, ExchangeEvent::RequestBody { .. }),
        "should receive second response after finish_sending"
    );
}

#[tokio::test]
async fn duplex_send_after_finish_sending_fails() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::EchoHeaders {
        name: "x-test".to_owned(),
        value: "ok".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());

    exchange.finish_sending();
    let result = exchange.send(make_request_headers()).await;
    assert!(
        matches!(result, Err(ExchangeError::SendFailed)),
        "sending after finish_sending should fail deterministically"
    );
}

#[tokio::test]
async fn duplex_drop_exchange_cleans_up() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::Hang).await;
    let channel = connect_channel(addr).await;
    let exchange = ExtProcExchange::open(channel, &default_exchange_config());
    drop(exchange);
}

#[tokio::test]
async fn duplex_concurrent_exchanges_no_crosstalk() {
    struct EchoIdProcessor;

    #[async_trait]
    impl ExternalProcessor for EchoIdProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(msg)) = stream.message().await {
                    if let Some(processing_request::Request::RequestHeaders(h)) = &msg.request {
                        let id_header = h
                            .headers
                            .as_ref()
                            .and_then(|m| m.headers.iter().find(|hv| hv.key == "x-exchange-id"))
                            .map(|hv| hv.value.clone())
                            .unwrap_or_default();
                        let resp = build_add_header_response(&msg, "x-echo-id", &id_header);
                        drop(tx.send(Ok(resp)).await);
                    }
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(EchoIdProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let shared_channel = connect_channel(addr).await;

    let mut handles = Vec::new();
    for i in 0_u64..100 {
        let channel = shared_channel.clone();
        handles.push(tokio::spawn(async move {
            let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
            let unique_id = format!("exchange-{i}");
            let headers = processing_request::Request::RequestHeaders(HttpHeaders {
                headers: Some(proto::envoy::service::ext_proc::v3::HeaderMap {
                    headers: vec![
                        HeaderValue {
                            key: ":method".to_owned(),
                            value: "GET".to_owned(),
                            raw_value: Vec::new(),
                        },
                        HeaderValue {
                            key: "x-exchange-id".to_owned(),
                            value: unique_id.clone(),
                            raw_value: Vec::new(),
                        },
                    ],
                }),
                end_of_stream: false,
            });
            exchange.send(headers).await.unwrap();
            let resp = exchange.receive().await.unwrap();
            if let ExchangeEvent::RequestHeaders { response: hr, .. } = &resp
                && let Some(common) = &hr.response
                && let Some(mutation) = &common.header_mutation
            {
                let echoed = mutation
                    .set_headers
                    .iter()
                    .find(|hvo| hvo.header.as_ref().is_some_and(|h| h.key == "x-echo-id"))
                    .and_then(|hvo| hvo.header.as_ref())
                    .map(|h| h.value.as_str());
                assert_eq!(
                    echoed,
                    Some(unique_id.as_str()),
                    "exchange {i} should echo back its own unique ID"
                );
                return;
            }
            panic!("exchange {i} did not receive expected echo response");
        }));
    }
    for handle in handles {
        handle.await.unwrap();
    }
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_exchange_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ExtProcExchange>();
}

#[tokio::test]
async fn duplex_existing_fd00_tests_unaffected() {
    let (addr, _guard) = start_mock_processor(MockBehavior::AddHeader {
        name: "x-existing".to_owned(),
        value: "works".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let req = make_request(Method::GET, "/test");
    let mut ctx = make_ctx(&req);
    let action = callout::process_request_headers(channel, &addr.to_string(), Duration::from_secs(5), None, &mut ctx)
        .await
        .unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "existing callout should still work alongside duplex module"
    );
}

#[tokio::test]
async fn duplex_terminal_state_after_timeout() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::Hang).await;
    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        message_timeout: Duration::from_millis(50),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let _timeout = exchange.receive().await;
    assert!(exchange.is_terminal(), "exchange should be closed after timeout");

    let send_result = exchange.send(make_request_headers()).await;
    assert!(
        matches!(send_result, Err(ExchangeError::Closed)),
        "send after timeout should return Closed"
    );
    let recv_result = exchange.receive().await;
    assert!(
        matches!(recv_result, Err(ExchangeError::Closed)),
        "receive after timeout should return Closed"
    );
}

#[tokio::test]
async fn duplex_response_body_round_trip() {
    struct ResponseBodyProcessor;

    #[async_trait]
    impl ExternalProcessor for ResponseBodyProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(msg)) = stream.message().await {
                    let resp = match &msg.request {
                        Some(processing_request::Request::RequestHeaders(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                                response: None,
                            })),
                            ..Default::default()
                        },
                        Some(processing_request::Request::ResponseHeaders(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                                response: None,
                            })),
                            ..Default::default()
                        },
                        Some(processing_request::Request::ResponseBody(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::ResponseBody(BodyResponse {
                                response: None,
                            })),
                            ..Default::default()
                        },
                        _ => ProcessingResponse::default(),
                    };
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(ResponseBodyProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &streamed_body_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    let _req_hdr = exchange.receive().await.unwrap();

    exchange.send(make_response_headers()).await.unwrap();
    let _resp_hdr = exchange.receive().await.unwrap();

    let resp_body = processing_request::Request::ResponseBody(HttpBody {
        body: Bytes::from_static(b"response body data"),
        end_of_stream: true,
    });
    exchange.send(resp_body).await.unwrap();
    let resp = exchange.receive().await.unwrap();
    assert!(
        matches!(resp, ExchangeEvent::ResponseBody { .. }),
        "should receive ResponseBody response"
    );

    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_server_observes_client_cancellation() {
    let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    struct CancellationObserver {
        cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    #[async_trait]
    impl ExternalProcessor for CancellationObserver {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let flag = self.cancelled.clone();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                if let Ok(Some(_msg)) = stream.message().await {
                    let resp = ProcessingResponse {
                        response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                            response: None,
                        })),
                        ..Default::default()
                    };
                    drop(tx.send(Ok(resp)).await);
                }
                while let Ok(Some(_msg)) = stream.message().await {}
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
                drop(tx);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let svc = ExternalProcessorServer::new(CancellationObserver {
        cancelled: cancelled.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _resp = exchange.receive().await.unwrap();
    drop(exchange);

    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        cancelled.load(std::sync::atomic::Ordering::SeqCst),
        "server should observe client cancellation when exchange is dropped"
    );

    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_repeated_clean_close() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::EchoHeaders {
        name: "x-close".to_owned(),
        value: "test".to_owned(),
    })
    .await;

    let shared_channel = connect_channel(addr).await;

    for i in 0..20 {
        let mut exchange = ExtProcExchange::open(shared_channel.clone(), &default_exchange_config());
        exchange.send(make_request_headers()).await.unwrap();
        let resp = exchange.receive().await.unwrap();
        assert!(
            matches!(resp, ExchangeEvent::RequestHeaders { .. }),
            "exchange {i} should receive a response"
        );
        exchange.finish_sending();
    }
}

// -----------------------------------------------------------------------------
// Directional State and Ordering Tests
// -----------------------------------------------------------------------------

#[tokio::test]
async fn duplex_request_body_before_headers_rejected() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::EchoHeaders {
        name: "x-t".to_owned(),
        value: "v".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &streamed_body_exchange_config());
    let result = exchange.send(make_request_body(b"data", false)).await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "body before headers should be rejected"
    );
}

#[tokio::test]
async fn duplex_duplicate_request_headers_rejected() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::EchoHeaders {
        name: "x-t".to_owned(),
        value: "v".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let result = exchange.send(make_request_headers()).await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "duplicate request headers should be rejected"
    );
}

#[tokio::test]
async fn duplex_body_after_eos_rejected() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::HeadersAndBody).await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    exchange.send(make_request_body(b"data", true)).await.unwrap();
    let result = exchange.send(make_request_body(b"more", false)).await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "body after EOS should be rejected"
    );
}

#[tokio::test]
async fn duplex_legal_response_while_request_open() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::FullLifecycle {
        req_header_name: "x-r".to_owned(),
        req_header_value: "v".to_owned(),
        resp_header_name: "x-s".to_owned(),
        resp_header_value: "v".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _req_resp = exchange.receive().await.unwrap();
    exchange.send(make_response_headers()).await.unwrap();
    let resp_resp = exchange.receive().await.unwrap();
    assert!(
        matches!(resp_resp, ExchangeEvent::ResponseHeaders { .. }),
        "response headers should be legal while request direction has only sent headers"
    );
}

#[tokio::test]
async fn duplex_request_trailers_send_and_classify() {
    struct TrailerProcessor;

    #[async_trait]
    impl ExternalProcessor for TrailerProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(msg)) = stream.message().await {
                    let resp = match &msg.request {
                        Some(processing_request::Request::RequestHeaders(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                                response: None,
                            })),
                            ..Default::default()
                        },
                        Some(processing_request::Request::RequestTrailers(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::RequestTrailers(TrailersResponse {
                                header_mutation: None,
                            })),
                            ..Default::default()
                        },
                        _ => ProcessingResponse::default(),
                    };
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(TrailerProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _hdr = exchange.receive().await.unwrap();

    let trailers = processing_request::Request::RequestTrailers(HttpTrailers {
        trailers: Some(proto::envoy::service::ext_proc::v3::HeaderMap { headers: vec![] }),
    });
    exchange.send(trailers).await.unwrap();
    let event = exchange.receive().await.unwrap();
    assert!(
        matches!(event, ExchangeEvent::RequestTrailers { .. }),
        "should classify request trailers response"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_dynamic_metadata_preserved() {
    struct MetadataProcessor;

    #[async_trait]
    impl ExternalProcessor for MetadataProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                if let Ok(Some(_msg)) = stream.message().await {
                    let mut fields = HashMap::new();
                    fields.insert(
                        "test_key".to_owned(),
                        prost_wkt_types::Value {
                            kind: Some(prost_wkt_types::value::Kind::StringValue("test_value".to_owned())),
                        },
                    );
                    let resp = ProcessingResponse {
                        response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                            response: None,
                        })),
                        dynamic_metadata: Some(prost_wkt_types::Struct { fields }),
                        ..Default::default()
                    };
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(MetadataProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    match event {
        ExchangeEvent::RequestHeaders { metadata, .. } => {
            let md = metadata.expect("metadata should be present");
            assert!(
                md.fields.contains_key("test_key"),
                "dynamic_metadata should be preserved on typed event"
            );
        },
        other => panic!("expected RequestHeaders, got {other:?}"),
    }
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_full_duplex_no_per_message_timeout() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::DelayedRouting {
        header_name: "x-ep".to_owned(),
        header_value: "ep1".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        message_timeout: Duration::from_millis(50),
        request_body_mode: BodySendMode::FullDuplexStreamed,
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    exchange.send(make_request_body(b"data", true)).await.unwrap();
    let event = exchange.receive().await.unwrap();
    assert!(
        matches!(event, ExchangeEvent::RequestHeaders { .. }),
        "full-duplex receive without timeout should succeed even with low message_timeout"
    );
}

#[tokio::test]
async fn duplex_immediate_response_sets_terminal() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::ImmediateOnHeaders {
        status: 403,
        body: "blocked".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    assert!(
        matches!(event, ExchangeEvent::Immediate { .. }),
        "should be immediate event"
    );
    assert!(
        exchange.is_terminal(),
        "exchange should be terminal after ImmediateResponse"
    );
    let send_result = exchange.send(make_request_body(b"data", true)).await;
    assert!(
        matches!(send_result, Err(ExchangeError::Closed)),
        "send after immediate should return Closed"
    );
}

#[tokio::test]
async fn duplex_override_envelope_ignores_response_data() {
    struct OverrideWithResponseProcessor;

    #[async_trait]
    impl ExternalProcessor for OverrideWithResponseProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                if let Ok(Some(msg)) = stream.message().await {
                    let override_with_response = ProcessingResponse {
                        response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                            response: None,
                        })),
                        override_message_timeout: Some(prost_types::Duration { seconds: 2, nanos: 0 }),
                        ..Default::default()
                    };
                    drop(tx.send(Ok(override_with_response)).await);
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    let real_resp = build_add_header_response(&msg, "x-real", "response");
                    drop(tx.send(Ok(real_resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(OverrideWithResponseProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        max_message_timeout: Some(Duration::from_secs(5)),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    match &event {
        ExchangeEvent::RequestHeaders { response, .. } => {
            assert!(
                response.response.is_some(),
                "should receive the REAL response, not the override envelope's response"
            );
        },
        other => panic!("expected RequestHeaders from real response, got {other:?}"),
    }
    drop(exchange);
    let _ = shutdown_tx.send(());
}

// -----------------------------------------------------------------------------
// Duplex Exchange Evidence Tests
// -----------------------------------------------------------------------------

#[tokio::test]
async fn duplex_body_mode_none_rejects_body_send() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::EchoHeaders {
        name: "x-t".to_owned(),
        value: "v".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _hdr = exchange.receive().await.unwrap();
    let result = exchange.send(make_request_body(b"rejected", false)).await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "body send with BodySendMode::None should be rejected with OrderingViolation"
    );
}

#[tokio::test]
async fn duplex_non_full_duplex_body_creates_active_state() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::HeadersAndBody).await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &streamed_body_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    let hdr_resp = exchange.receive().await.unwrap();
    assert!(
        matches!(hdr_resp, ExchangeEvent::RequestHeaders { .. }),
        "should receive header response before sending body"
    );

    exchange.send(make_request_body(b"chunk1", true)).await.unwrap();
    let body_resp = exchange.receive().await.unwrap();
    assert!(
        matches!(body_resp, ExchangeEvent::RequestBody { .. }),
        "non-full-duplex body chunk must receive body response before sending another"
    );
}

#[tokio::test]
async fn duplex_second_non_fd_send_while_active_rejected() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::HeadersAndBody).await;
    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &streamed_body_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    let result = exchange.send(make_request_body(b"chunk", false)).await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "sending body before headers response should fail because active state is already outstanding"
    );
}

#[tokio::test]
async fn duplex_response_trailers_send_and_classify() {
    struct ResponseTrailerProcessor;

    #[async_trait]
    impl ExternalProcessor for ResponseTrailerProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(msg)) = stream.message().await {
                    let resp = match &msg.request {
                        Some(processing_request::Request::RequestHeaders(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                                response: None,
                            })),
                            ..Default::default()
                        },
                        Some(processing_request::Request::ResponseHeaders(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                                response: None,
                            })),
                            ..Default::default()
                        },
                        Some(processing_request::Request::ResponseTrailers(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::ResponseTrailers(TrailersResponse {
                                header_mutation: None,
                            })),
                            ..Default::default()
                        },
                        _ => ProcessingResponse::default(),
                    };
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(ResponseTrailerProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    let _req_hdr = exchange.receive().await.unwrap();

    exchange.send(make_response_headers()).await.unwrap();
    let _resp_hdr = exchange.receive().await.unwrap();

    let trailers = processing_request::Request::ResponseTrailers(HttpTrailers {
        trailers: Some(proto::envoy::service::ext_proc::v3::HeaderMap { headers: vec![] }),
    });
    exchange.send(trailers).await.unwrap();
    let event = exchange.receive().await.unwrap();
    assert!(
        matches!(event, ExchangeEvent::ResponseTrailers { .. }),
        "should classify response trailers response"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_metadata_on_body_event() {
    struct BodyMetadataProcessor;

    #[async_trait]
    impl ExternalProcessor for BodyMetadataProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(msg)) = stream.message().await {
                    let resp = match &msg.request {
                        Some(processing_request::Request::RequestHeaders(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                                response: None,
                            })),
                            ..Default::default()
                        },
                        Some(processing_request::Request::RequestBody(_)) => {
                            let mut fields = HashMap::new();
                            fields.insert(
                                "body_key".to_owned(),
                                prost_wkt_types::Value {
                                    kind: Some(prost_wkt_types::value::Kind::StringValue("body_value".to_owned())),
                                },
                            );
                            ProcessingResponse {
                                response: Some(processing_response::Response::RequestBody(BodyResponse {
                                    response: None,
                                })),
                                dynamic_metadata: Some(prost_wkt_types::Struct { fields }),
                                ..Default::default()
                            }
                        },
                        _ => ProcessingResponse::default(),
                    };
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(BodyMetadataProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &streamed_body_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _hdr = exchange.receive().await.unwrap();
    exchange.send(make_request_body(b"data", true)).await.unwrap();
    let event = exchange.receive().await.unwrap();
    match event {
        ExchangeEvent::RequestBody { metadata, .. } => {
            let md = metadata.expect("metadata should be present on body event");
            assert!(
                md.fields.contains_key("body_key"),
                "dynamic_metadata should be preserved on ExchangeEvent::RequestBody"
            );
        },
        other => panic!("expected RequestBody, got {other:?}"),
    }
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_metadata_on_immediate_event() {
    struct ImmediateMetadataProcessor;

    #[async_trait]
    impl ExternalProcessor for ImmediateMetadataProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                if let Ok(Some(_msg)) = stream.message().await {
                    let mut fields = HashMap::new();
                    fields.insert(
                        "imm_key".to_owned(),
                        prost_wkt_types::Value {
                            kind: Some(prost_wkt_types::value::Kind::StringValue("imm_value".to_owned())),
                        },
                    );
                    let resp = ProcessingResponse {
                        response: Some(processing_response::Response::ImmediateResponse(ImmediateResponse {
                            status: Some(HttpStatus { code: 429 }),
                            headers: None,
                            body: "rate limited".to_owned(),
                            grpc_status: None,
                            details: String::new(),
                        })),
                        dynamic_metadata: Some(prost_wkt_types::Struct { fields }),
                        ..Default::default()
                    };
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(ImmediateMetadataProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    match event {
        ExchangeEvent::Immediate { metadata, .. } => {
            let md = metadata.expect("metadata should be present on immediate event");
            assert!(
                md.fields.contains_key("imm_key"),
                "dynamic_metadata should be preserved on ExchangeEvent::Immediate"
            );
        },
        other => panic!("expected Immediate, got {other:?}"),
    }
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_override_ignored_in_full_duplex() {
    struct FullDuplexOverrideProcessor;

    #[async_trait]
    impl ExternalProcessor for FullDuplexOverrideProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(8);
            tokio::spawn(async move {
                let _headers = stream.message().await.unwrap().unwrap();
                let override_envelope = build_override_response(5000);
                drop(tx.send(Ok(override_envelope)).await);
                let header_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(header_resp)).await);

                let _body = stream.message().await.unwrap().unwrap();
                use crate::proto::envoy::service::ext_proc::v3::{
                    BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                };
                let body_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: Some(CommonResponse {
                            body_mutation: Some(BodyMutation {
                                mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                                    body: b"data".to_vec(),
                                    end_of_stream: true,
                                })),
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(body_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(FullDuplexOverrideProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        max_message_timeout: Some(Duration::from_secs(10)),
        ..full_duplex_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let hdr_event = exchange.receive().await.unwrap();
    assert!(
        matches!(hdr_event, ExchangeEvent::RequestHeaders { .. }),
        "override envelope ignored; real header response returned"
    );

    exchange.send(make_request_body(b"data", true)).await.unwrap();
    let body_event = exchange.receive().await.unwrap();
    assert!(
        matches!(body_event, ExchangeEvent::RequestBody { .. }),
        "should receive body response in full-duplex mode"
    );

    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_repeated_override_ignored() {
    struct DoubleOverrideProcessor;

    #[async_trait]
    impl ExternalProcessor for DoubleOverrideProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(8);
            tokio::spawn(async move {
                let msg = stream.message().await.unwrap().unwrap();
                let override1 = build_override_response(2000);
                drop(tx.send(Ok(override1)).await);
                let override2 = build_override_response(3000);
                drop(tx.send(Ok(override2)).await);
                let real_resp = build_add_header_response(&msg, "x-real", "response");
                drop(tx.send(Ok(real_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(DoubleOverrideProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        max_message_timeout: Some(Duration::from_secs(10)),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    match &event {
        ExchangeEvent::RequestHeaders { response, .. } => {
            assert!(
                response.response.is_some(),
                "should receive the real response with header mutation, not an override envelope"
            );
        },
        other => panic!("expected RequestHeaders from real response, got {other:?}"),
    }
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_zero_duration_override_ignored() {
    struct ZeroOverrideProcessor;

    #[async_trait]
    impl ExternalProcessor for ZeroOverrideProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let msg = stream.message().await.unwrap().unwrap();
                let zero_override = ProcessingResponse {
                    override_message_timeout: Some(prost_types::Duration { seconds: 0, nanos: 0 }),
                    ..Default::default()
                };
                drop(tx.send(Ok(zero_override)).await);
                let real_resp = build_add_header_response(&msg, "x-real", "response");
                drop(tx.send(Ok(real_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(ZeroOverrideProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        max_message_timeout: Some(Duration::from_secs(10)),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    match &event {
        ExchangeEvent::RequestHeaders { response, .. } => {
            assert!(
                response.response.is_some(),
                "should receive the real response, not the zero-override envelope"
            );
        },
        other => panic!("expected RequestHeaders from real response, got {other:?}"),
    }
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_backpressure_deterministic() {
    struct BarrierProcessor {
        barrier: std::sync::Arc<tokio::sync::Barrier>,
    }

    #[async_trait]
    impl ExternalProcessor for BarrierProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let barrier = self.barrier.clone();
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            tokio::spawn(async move {
                let _msg = stream.message().await.unwrap().unwrap();
                barrier.wait().await;
                while let Ok(Some(msg)) = stream.message().await {
                    let resp = build_noop_response(&msg);
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(2));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(BarrierProcessor {
        barrier: barrier.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();

    let chunk_size = 16_384; // 16 KiB
    let big_chunk = vec![0xAB_u8; chunk_size];
    let max_attempts = 256;
    let mut sent_count = 0_usize;
    for _ in 0..max_attempts {
        let send_fut = exchange.send(make_request_body(&big_chunk, false));
        let result = tokio::time::timeout(Duration::from_millis(200), send_fut).await;
        if result.is_err() {
            break;
        }
        result.unwrap().unwrap();
        sent_count += 1;
    }
    assert!(
        sent_count < max_attempts,
        "sends should eventually block due to backpressure; sent all {max_attempts} without blocking"
    );

    barrier.wait().await;

    let resume_send = exchange.send(make_request_body(b"after-release", true));
    let result = tokio::time::timeout(Duration::from_secs(2), resume_send).await;
    assert!(result.is_ok(), "sends should resume after barrier is released");

    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_deadline_starts_at_send_commit() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::Hang).await;
    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        message_timeout: Duration::from_millis(50),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);

    let before_send = tokio::time::Instant::now();
    exchange.send(make_request_headers()).await.unwrap();

    tokio::time::sleep(Duration::from_millis(30)).await;

    let result = exchange.receive().await;
    let elapsed = before_send.elapsed();
    assert!(
        matches!(result, Err(ExchangeError::Timeout)),
        "should timeout when server hangs"
    );
    assert!(
        elapsed < Duration::from_millis(100),
        "deadline should be ~50ms from send, not from receive; elapsed: {elapsed:?}"
    );
    assert!(
        elapsed >= Duration::from_millis(40),
        "deadline should not expire before the configured timeout; elapsed: {elapsed:?}"
    );
}

#[tokio::test]
async fn duplex_unsolicited_response_rejected() {
    struct UnsolicitedResponseProcessor;

    #[async_trait]
    impl ExternalProcessor for UnsolicitedResponseProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let _msg = stream.message().await.unwrap().unwrap();
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(UnsolicitedResponseProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "unsolicited response for direction with no outbound headers should be rejected"
    );
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("expected") || err.contains("unsolicited"),
        "error should indicate wrong response type: {err}"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_full_duplex_headers_no_timeout() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::OverrideTimeout {
        override_ms: 0,
        delay_ms: 200,
        name: "x-delayed".to_owned(),
        value: "ok".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        message_timeout: Duration::from_millis(50),
        request_body_mode: BodySendMode::FullDuplexStreamed,
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    assert!(
        matches!(event, ExchangeEvent::RequestHeaders { .. }),
        "full-duplex headers should not timeout even when response is delayed past message_timeout"
    );
}

#[tokio::test]
async fn duplex_full_duplex_trailers_while_deferred() {
    struct DeferredTrailerProcessor;

    #[async_trait]
    impl ExternalProcessor for DeferredTrailerProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            tokio::spawn(async move {
                let mut messages = Vec::new();
                while let Ok(Some(msg)) = stream.message().await {
                    let is_trailers = matches!(msg.request, Some(processing_request::Request::RequestTrailers(_)));
                    messages.push(msg);
                    if is_trailers {
                        break;
                    }
                }
                for msg in &messages {
                    let resp = match &msg.request {
                        Some(processing_request::Request::RequestHeaders(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                                response: None,
                            })),
                            ..Default::default()
                        },
                        Some(processing_request::Request::RequestBody(_)) => {
                            use crate::proto::envoy::service::ext_proc::v3::{
                                BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                            };
                            ProcessingResponse {
                                response: Some(processing_response::Response::RequestBody(BodyResponse {
                                    response: Some(CommonResponse {
                                        body_mutation: Some(BodyMutation {
                                            mutation: Some(body_mutation::Mutation::StreamedResponse(
                                                StreamedBodyResponse {
                                                    body: Vec::new(),
                                                    end_of_stream: false,
                                                },
                                            )),
                                        }),
                                        ..Default::default()
                                    }),
                                })),
                                ..Default::default()
                            }
                        },
                        Some(processing_request::Request::RequestTrailers(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::RequestTrailers(TrailersResponse {
                                header_mutation: None,
                            })),
                            ..Default::default()
                        },
                        _ => ProcessingResponse::default(),
                    };
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(DeferredTrailerProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());

    exchange.send(make_request_headers()).await.unwrap();
    exchange.send(make_request_body(b"chunk1", false)).await.unwrap();
    exchange.send(make_request_body(b"chunk2", false)).await.unwrap();

    let trailers = processing_request::Request::RequestTrailers(HttpTrailers {
        trailers: Some(proto::envoy::service::ext_proc::v3::HeaderMap { headers: vec![] }),
    });
    exchange.send(trailers).await.unwrap();

    let r1 = exchange.receive().await.unwrap();
    assert!(
        matches!(r1, ExchangeEvent::RequestHeaders { .. }),
        "should receive deferred header response"
    );
    let r2 = exchange.receive().await.unwrap();
    assert!(
        matches!(r2, ExchangeEvent::RequestBody { .. }),
        "should receive body response"
    );
    let r3 = exchange.receive().await.unwrap();
    assert!(
        matches!(r3, ExchangeEvent::RequestBody { .. }),
        "should receive second body response"
    );
    let r4 = exchange.receive().await.unwrap();
    assert!(
        matches!(r4, ExchangeEvent::RequestTrailers { .. }),
        "should receive trailer response"
    );

    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_streamed_body_response_in_non_fd_rejected() {
    struct StreamedInNonFdProcessor;

    #[async_trait]
    impl ExternalProcessor for StreamedInNonFdProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let _headers = stream.message().await.unwrap().unwrap();
                let header_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(header_resp)).await);

                let _body = stream.message().await.unwrap().unwrap();
                use crate::proto::envoy::service::ext_proc::v3::{
                    BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                };
                let body_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: Some(CommonResponse {
                            body_mutation: Some(BodyMutation {
                                mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                                    body: b"streamed".to_vec(),
                                    end_of_stream: true,
                                })),
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(body_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(StreamedInNonFdProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &streamed_body_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _hdr = exchange.receive().await.unwrap();
    exchange.send(make_request_body(b"data", true)).await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "StreamedBodyResponse mutation in non-full-duplex mode should be rejected"
    );
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("StreamedBodyResponse"),
        "error should mention StreamedBodyResponse: {err}"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_non_streamed_body_response_in_fd_rejected() {
    struct NonStreamedInFdProcessor;

    #[async_trait]
    impl ExternalProcessor for NonStreamedInFdProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let _headers = stream.message().await.unwrap().unwrap();
                let header_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(header_resp)).await);

                let _body = stream.message().await.unwrap().unwrap();
                use crate::proto::envoy::service::ext_proc::v3::{BodyMutation, CommonResponse, body_mutation};
                let body_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: Some(CommonResponse {
                            body_mutation: Some(BodyMutation {
                                mutation: Some(body_mutation::Mutation::Body(b"replaced".to_vec())),
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(body_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(NonStreamedInFdProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _hdr = exchange.receive().await.unwrap();
    exchange.send(make_request_body(b"data", true)).await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "non-StreamedBodyResponse mutation in full-duplex mode should be rejected"
    );
    let err = result.unwrap_err().to_string();
    assert!(err.contains("full-duplex"), "error should mention full-duplex: {err}");
    drop(exchange);
    let _ = shutdown_tx.send(());
}

// -----------------------------------------------------------------------------
// Duplex Exchange Regression Tests
// -----------------------------------------------------------------------------

#[tokio::test]
async fn duplex_request_body_response_without_body_send_rejected() {
    struct HeadersOnlyFdProcessor;

    #[async_trait]
    impl ExternalProcessor for HeadersOnlyFdProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let _headers = stream.message().await.unwrap().unwrap();
                let header_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(header_resp)).await);
                use crate::proto::envoy::service::ext_proc::v3::{
                    BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                };
                let body_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: Some(CommonResponse {
                            body_mutation: Some(BodyMutation {
                                mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                                    body: b"unsolicited".to_vec(),
                                    end_of_stream: true,
                                })),
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(body_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(HeadersOnlyFdProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _hdr = exchange.receive().await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "body response without any body send should be rejected in full-duplex"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_request_trailer_response_without_trailer_send_rejected() {
    struct HeadersBodyNoTrailerFdProcessor;

    #[async_trait]
    impl ExternalProcessor for HeadersBodyNoTrailerFdProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(8);
            tokio::spawn(async move {
                let _headers = stream.message().await.unwrap().unwrap();
                let header_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(header_resp)).await);

                let _body = stream.message().await.unwrap().unwrap();
                use crate::proto::envoy::service::ext_proc::v3::{
                    BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                };
                let body_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: Some(CommonResponse {
                            body_mutation: Some(BodyMutation {
                                mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                                    body: b"data".to_vec(),
                                    end_of_stream: true,
                                })),
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(body_resp)).await);

                let trailer_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestTrailers(TrailersResponse {
                        header_mutation: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(trailer_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(HeadersBodyNoTrailerFdProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    exchange.send(make_request_body(b"data", true)).await.unwrap();
    let _hdr = exchange.receive().await.unwrap();
    let _body = exchange.receive().await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "trailer response without trailer send should be rejected in full-duplex"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_response_body_response_without_body_send_rejected() {
    struct ResponseHeadersOnlyFdProcessor;

    #[async_trait]
    impl ExternalProcessor for ResponseHeadersOnlyFdProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let _req_hdrs = stream.message().await.unwrap().unwrap();
                let req_hdr_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(req_hdr_resp)).await);

                let _resp_hdrs = stream.message().await.unwrap().unwrap();
                let resp_hdr_resp = ProcessingResponse {
                    response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp_hdr_resp)).await);

                use crate::proto::envoy::service::ext_proc::v3::{
                    BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                };
                let body_resp = ProcessingResponse {
                    response: Some(processing_response::Response::ResponseBody(BodyResponse {
                        response: Some(CommonResponse {
                            body_mutation: Some(BodyMutation {
                                mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                                    body: b"unsolicited".to_vec(),
                                    end_of_stream: true,
                                })),
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(body_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(ResponseHeadersOnlyFdProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _req_hdr = exchange.receive().await.unwrap();
    exchange.send(make_response_headers()).await.unwrap();
    let _resp_hdr = exchange.receive().await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "response body response without body send should be rejected in full-duplex"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_response_trailer_response_without_trailer_send_rejected() {
    struct ResponseHeadersOnlyTrailerProcessor;

    #[async_trait]
    impl ExternalProcessor for ResponseHeadersOnlyTrailerProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let _req_hdrs = stream.message().await.unwrap().unwrap();
                let req_hdr_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(req_hdr_resp)).await);

                let _resp_hdrs = stream.message().await.unwrap().unwrap();
                let resp_hdr_resp = ProcessingResponse {
                    response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp_hdr_resp)).await);

                let trailer_resp = ProcessingResponse {
                    response: Some(processing_response::Response::ResponseTrailers(TrailersResponse {
                        header_mutation: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(trailer_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(ResponseHeadersOnlyTrailerProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _req_hdr = exchange.receive().await.unwrap();
    exchange.send(make_response_headers()).await.unwrap();
    let _resp_hdr = exchange.receive().await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "response trailer response without trailer send should be rejected in full-duplex"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_duplicate_non_fd_body_response_rejected() {
    struct DuplicateBodyResponseProcessor;

    #[async_trait]
    impl ExternalProcessor for DuplicateBodyResponseProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(8);
            tokio::spawn(async move {
                let _headers = stream.message().await.unwrap().unwrap();
                let header_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(header_resp)).await);

                let _body = stream.message().await.unwrap().unwrap();
                let body_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(body_resp)).await);

                let dup_body_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(dup_body_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(DuplicateBodyResponseProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &streamed_body_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _hdr = exchange.receive().await.unwrap();
    exchange.send(make_request_body(b"data", true)).await.unwrap();
    let _body = exchange.receive().await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "duplicate body response in non-full-duplex mode should be rejected (no active state)"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_cross_direction_non_fd_response_without_active_match_rejected() {
    struct CrossDirectionProcessor;

    #[async_trait]
    impl ExternalProcessor for CrossDirectionProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let _headers = stream.message().await.unwrap().unwrap();
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(CrossDirectionProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "cross-direction ResponseHeaders without response headers committed should be rejected"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_unsolicited_immediate_before_first_send_rejected() {
    struct ImmediateBeforeSendProcessor;

    #[async_trait]
    impl ExternalProcessor for ImmediateBeforeSendProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            _request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::ImmediateResponse(ImmediateResponse {
                        status: Some(HttpStatus { code: 500 }),
                        headers: None,
                        body: "unsolicited".to_owned(),
                        grpc_status: None,
                        details: String::new(),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(ImmediateBeforeSendProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "immediate response before first send should be rejected"
    );
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("before first send"),
        "error should mention 'before first send': {err}"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_rejected_response_does_not_advance_output_phase() {
    struct WrongThenCorrectProcessor;

    #[async_trait]
    impl ExternalProcessor for WrongThenCorrectProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(8);
            tokio::spawn(async move {
                let _headers = stream.message().await.unwrap().unwrap();
                let wrong_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(wrong_resp)).await);
                let correct_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(correct_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(WrongThenCorrectProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        request_body_mode: BodySendMode::Streamed,
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();

    let (req_before, resp_before) = exchange.output_phases();

    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "RequestBody response before RequestHeaders output should be rejected"
    );

    let (req_after, resp_after) = exchange.output_phases();
    assert_eq!(
        req_before, req_after,
        "request output phase should be unchanged after rejection"
    );
    assert_eq!(
        resp_before, resp_after,
        "response output phase should be unchanged after rejection"
    );

    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_negative_override_ignored() {
    struct NegativeOverrideProcessor;

    #[async_trait]
    impl ExternalProcessor for NegativeOverrideProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let msg = stream.message().await.unwrap().unwrap();
                let bad_override = ProcessingResponse {
                    override_message_timeout: Some(prost_types::Duration { seconds: -1, nanos: 0 }),
                    ..Default::default()
                };
                drop(tx.send(Ok(bad_override)).await);
                let real_resp = build_add_header_response(&msg, "x-real", "response");
                drop(tx.send(Ok(real_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(NegativeOverrideProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        max_message_timeout: Some(Duration::from_secs(10)),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    assert!(
        matches!(event, ExchangeEvent::RequestHeaders { .. }),
        "negative seconds override should be consumed and ignored; real response returned"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_negative_nanos_override_ignored() {
    struct NegativeNanosOverrideProcessor;

    #[async_trait]
    impl ExternalProcessor for NegativeNanosOverrideProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let msg = stream.message().await.unwrap().unwrap();
                let bad_override = ProcessingResponse {
                    override_message_timeout: Some(prost_types::Duration { seconds: 1, nanos: -1 }),
                    ..Default::default()
                };
                drop(tx.send(Ok(bad_override)).await);
                let real_resp = build_add_header_response(&msg, "x-real", "response");
                drop(tx.send(Ok(real_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(NegativeNanosOverrideProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        max_message_timeout: Some(Duration::from_secs(10)),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    assert!(
        matches!(event, ExchangeEvent::RequestHeaders { .. }),
        "negative nanos override should be consumed and ignored; real response returned"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_out_of_range_nanos_override_ignored() {
    struct OutOfRangeNanosProcessor;

    #[async_trait]
    impl ExternalProcessor for OutOfRangeNanosProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let msg = stream.message().await.unwrap().unwrap();
                let bad_override = ProcessingResponse {
                    override_message_timeout: Some(prost_types::Duration {
                        seconds: 1,
                        nanos: 2_000_000_000,
                    }),
                    ..Default::default()
                };
                drop(tx.send(Ok(bad_override)).await);
                let real_resp = build_add_header_response(&msg, "x-real", "response");
                drop(tx.send(Ok(real_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(OutOfRangeNanosProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        max_message_timeout: Some(Duration::from_secs(10)),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    assert!(
        matches!(event, ExchangeEvent::RequestHeaders { .. }),
        "out-of-range nanos override should be consumed and ignored; real response returned"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_sub_millisecond_override_ignored() {
    struct SubMsOverrideProcessor;

    #[async_trait]
    impl ExternalProcessor for SubMsOverrideProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let msg = stream.message().await.unwrap().unwrap();
                let bad_override = ProcessingResponse {
                    override_message_timeout: Some(prost_types::Duration {
                        seconds: 0,
                        nanos: 500_000, // 0.5ms, below MIN_OVERRIDE
                    }),
                    ..Default::default()
                };
                drop(tx.send(Ok(bad_override)).await);
                let real_resp = build_add_header_response(&msg, "x-real", "response");
                drop(tx.send(Ok(real_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(SubMsOverrideProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        max_message_timeout: Some(Duration::from_secs(10)),
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    assert!(
        matches!(event, ExchangeEvent::RequestHeaders { .. }),
        "sub-millisecond override (0.5ms) should be consumed and ignored; real response returned"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_deadline_overflow_returns_error_not_panic() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::EchoHeaders {
        name: "x-overflow".to_owned(),
        value: "test".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let config = ExchangeConfig {
        message_timeout: Duration::MAX,
        ..default_exchange_config()
    };
    let mut exchange = ExtProcExchange::open(channel, &config);
    let result = exchange.send(make_request_headers()).await;
    assert!(
        matches!(result, Err(ExchangeError::DeadlineOverflow)),
        "Duration::MAX should fail at send with deadline overflow, not panic"
    );
}

#[test]
fn response_body_deadline_overflow_returns_error_not_panic() {
    let result = response_body_deadline(Duration::MAX);
    assert_eq!(
        result.unwrap_err(),
        ExchangeError::DeadlineOverflow.to_string(),
        "Duration::MAX should return a deadline-overflow error, not panic"
    );
}

#[tokio::test]
async fn open_with_request_headers_rejects_non_headers() {
    use crate::proto::envoy::service::ext_proc::v3::HttpBody;

    let channel = Channel::from_static("http://[::1]:1").connect_lazy();
    let config = full_duplex_exchange_config();
    let body_req = processing_request::Request::RequestBody(HttpBody {
        body: Bytes::new(),
        end_of_stream: false,
    });
    match ExtProcExchange::open_with_request_headers(channel, &config, body_req) {
        Err(ExchangeError::OrderingViolation(msg)) => {
            assert!(msg.contains("RequestBody"), "expected RequestBody in message: {msg}");
        },
        Err(other) => panic!("expected OrderingViolation, got: {other:?}"),
        Ok(_) => panic!("expected error for non-RequestHeaders preload"),
    }
}

#[tokio::test]
async fn open_with_request_headers_commits_state_and_receives() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::EchoHeaders {
        name: "x-test".to_owned(),
        value: "ok".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let mut exchange =
        ExtProcExchange::open_with_request_headers(channel, &full_duplex_exchange_config(), make_request_headers())
            .unwrap();
    let event = exchange.receive().await.unwrap();
    assert!(
        matches!(event, ExchangeEvent::RequestHeaders { .. }),
        "should receive RequestHeaders response immediately - state was committed at construction"
    );
}

#[tokio::test]
async fn duplex_trailer_metadata_preserved() {
    struct TrailerMetadataProcessor;

    #[async_trait]
    impl ExternalProcessor for TrailerMetadataProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(msg)) = stream.message().await {
                    let resp = match &msg.request {
                        Some(processing_request::Request::RequestHeaders(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                                response: None,
                            })),
                            ..Default::default()
                        },
                        Some(processing_request::Request::RequestTrailers(_)) => {
                            let mut fields = HashMap::new();
                            fields.insert(
                                "trailer_key".to_owned(),
                                prost_wkt_types::Value {
                                    kind: Some(prost_wkt_types::value::Kind::StringValue("trailer_value".to_owned())),
                                },
                            );
                            ProcessingResponse {
                                response: Some(processing_response::Response::RequestTrailers(TrailersResponse {
                                    header_mutation: None,
                                })),
                                dynamic_metadata: Some(prost_wkt_types::Struct { fields }),
                                ..Default::default()
                            }
                        },
                        _ => ProcessingResponse::default(),
                    };
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(TrailerMetadataProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _hdr = exchange.receive().await.unwrap();
    exchange.send(make_request_trailers()).await.unwrap();
    let event = exchange.receive().await.unwrap();
    match event {
        ExchangeEvent::RequestTrailers { metadata, .. } => {
            let md = metadata.expect("metadata should be present on trailer event");
            assert!(
                md.fields.contains_key("trailer_key"),
                "dynamic_metadata should be preserved on ExchangeEvent::RequestTrailers"
            );
        },
        other => panic!("expected RequestTrailers, got {other:?}"),
    }
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_cancelled_blocked_send_leaves_state_unchanged() {
    use crate::duplex::commit_message;

    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let timeout = Duration::from_millis(200);

    let fill_msg = ProcessingRequest {
        request: Some(make_request_headers()),
        ..Default::default()
    };
    tx.send(fill_msg).await.unwrap();

    {
        let cancelled_msg = ProcessingRequest {
            request: Some(make_request_body(b"CANCELLED_ID", false)),
            ..Default::default()
        };
        let blocked = commit_message(&tx, cancelled_msg, Some(timeout));
        let poll_result = tokio::time::timeout(Duration::from_millis(50), blocked).await;
        assert!(poll_result.is_err(), "send should be pending while channel is full");
    }

    let first = rx.recv().await.unwrap();
    assert!(
        matches!(first.request, Some(processing_request::Request::RequestHeaders(_))),
        "first received should be the fill message, not the cancelled body"
    );

    assert!(
        rx.try_recv().is_err(),
        "channel should be empty after removing the fill message; cancelled message must not be present"
    );

    let followup_msg = ProcessingRequest {
        request: Some(make_request_body(b"FOLLOWUP_ID", true)),
        ..Default::default()
    };
    let result = commit_message(&tx, followup_msg, None).await;
    assert!(result.is_ok(), "follow-up should succeed after cancelled send");

    let received = rx.recv().await.unwrap();
    if let Some(processing_request::Request::RequestBody(body)) = &received.request {
        assert_eq!(
            body.body.as_ref(),
            b"FOLLOWUP_ID",
            "should receive follow-up, not cancelled message"
        );
    } else {
        panic!("expected RequestBody follow-up");
    }
}

#[tokio::test]
async fn duplex_repeated_close_with_eof_count() {
    let eof_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

    struct EofCountingProcessor {
        eof_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait]
    impl ExternalProcessor for EofCountingProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let eof_count = self.eof_count.clone();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(msg)) = stream.message().await {
                    let resp = build_noop_response(&msg);
                    drop(tx.send(Ok(resp)).await);
                }
                eof_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(EofCountingProcessor {
        eof_count: eof_count.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let shared_channel = connect_channel(addr).await;

    for i in 0..100 {
        let mut exchange = ExtProcExchange::open(shared_channel.clone(), &default_exchange_config());
        exchange.send(make_request_headers()).await.unwrap();
        let resp = exchange.receive().await.unwrap();
        assert!(
            matches!(resp, ExchangeEvent::RequestHeaders { .. }),
            "exchange {i} should receive a response"
        );
        exchange.finish_sending();
        drop(exchange);
    }

    tokio::time::sleep(Duration::from_millis(200)).await;

    let observed = eof_count.load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(observed, 100, "server should observe exactly 100 EOFs, got {observed}");

    let mut final_exchange = ExtProcExchange::open(shared_channel.clone(), &default_exchange_config());
    final_exchange.send(make_request_headers()).await.unwrap();
    let resp = final_exchange.receive().await.unwrap();
    assert!(
        matches!(resp, ExchangeEvent::RequestHeaders { .. }),
        "final exchange on same channel should succeed"
    );
    final_exchange.finish_sending();

    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_cross_direction_started_non_fd_duplicate_body_rejected() {
    struct WrongTypeProcessor;

    #[async_trait]
    impl ExternalProcessor for WrongTypeProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            tokio::spawn(async move {
                let mut msg_count = 0_u32;
                while let Ok(Some(msg)) = stream.message().await {
                    msg_count += 1;
                    let resp = if msg_count == 5 {
                        ProcessingResponse {
                            response: Some(processing_response::Response::ResponseBody(BodyResponse {
                                response: None,
                            })),
                            ..Default::default()
                        }
                    } else {
                        build_noop_response(&msg)
                    };
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(WrongTypeProcessor);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = streamed_body_exchange_config();
    let mut exchange = ExtProcExchange::open(channel, &config);
    exchange.send(make_request_headers()).await.unwrap();
    let _rh = exchange.receive().await.unwrap();

    exchange.send(make_request_body(b"chunk1", false)).await.unwrap();
    let _rb = exchange.receive().await.unwrap();

    exchange.send(make_response_headers()).await.unwrap();
    let _resh = exchange.receive().await.unwrap();

    exchange
        .send(processing_request::Request::ResponseBody(HttpBody {
            body: Bytes::from_static(b"resp_body"),
            end_of_stream: false,
        }))
        .await
        .unwrap();
    let _resb = exchange.receive().await.unwrap();

    exchange.send(make_request_body(b"chunk2", false)).await.unwrap();
    let result = exchange.receive().await;
    assert!(
        matches!(result, Err(ExchangeError::OrderingViolation(_))),
        "ResponseBody when active expects RequestBody must be rejected"
    );
    drop(exchange);
    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn duplex_blocked_send_deadline_starts_after_commit() {
    use std::pin::pin;

    use crate::duplex::commit_message;

    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let timeout = Duration::from_millis(200);

    let fill_msg = ProcessingRequest {
        request: Some(make_request_headers()),
        ..Default::default()
    };
    tx.send(fill_msg).await.unwrap();

    let target_msg = ProcessingRequest {
        request: Some(make_request_body(b"target", false)),
        ..Default::default()
    };
    let mut blocked_future = pin!(commit_message(&tx, target_msg, Some(timeout)));

    let poll_result = tokio::time::timeout(Duration::from_millis(250), &mut blocked_future).await;
    assert!(poll_result.is_err(), "send should remain pending while channel is full");

    let _first = rx.recv().await.unwrap();

    let result = blocked_future.await;
    let deadline = result.unwrap().unwrap();

    let remaining = deadline.duration_since(tokio::time::Instant::now());
    assert!(
        remaining > Duration::from_millis(150),
        "deadline should have ~200ms remaining since it started at commit, not at reserve: {remaining:?}"
    );
}

// -----------------------------------------------------------------------------
// Single-Owner Pending-Process Driver Tests
// -----------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn driver_delayed_response_headers_current_thread() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::DelayedRouting {
        header_name: "x-ep".to_owned(),
        header_value: "ep1".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let config = full_duplex_exchange_config();
    let mut exchange = ExtProcExchange::open(channel, &config);

    exchange.send(make_request_headers()).await.unwrap();
    exchange.send(make_request_body(b"chunk1", false)).await.unwrap();
    exchange.send(make_request_body(b"chunk2", false)).await.unwrap();
    exchange.send(make_request_body(b"", true)).await.unwrap();

    let event = tokio::time::timeout(Duration::from_secs(5), exchange.receive())
        .await
        .expect("should not timeout")
        .expect("should receive headers response");
    assert!(
        matches!(event, ExchangeEvent::RequestHeaders { .. }),
        "first event should be request headers response"
    );
}

#[tokio::test]
async fn driver_one_process_invocation() {
    let invocation_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    struct CountingProcessor {
        count: std::sync::Arc<std::sync::atomic::AtomicU32>,
    }

    #[async_trait]
    impl ExternalProcessor for CountingProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            self.count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(_msg)) = stream.message().await {
                    let resp = ProcessingResponse {
                        response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                            response: None,
                        })),
                        ..Default::default()
                    };
                    drop(tx.send(Ok(resp)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let svc = ExternalProcessorServer::new(CountingProcessor {
        count: invocation_count.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &default_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    let _resp = exchange.receive().await.unwrap();
    drop(exchange.send(make_request_headers()).await);
    drop(exchange);

    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(
        invocation_count.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "exactly one Process invocation per exchange"
    );

    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn driver_outbound_half_close_preserves_drain() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::ImmediateOnBody {
        status: 403,
        body: "blocked".to_owned(),
    })
    .await;
    let channel = connect_channel(addr).await;
    let config = full_duplex_exchange_config();
    let mut exchange = ExtProcExchange::open(channel, &config);

    exchange.send(make_request_headers()).await.unwrap();
    let _hdr = exchange.receive().await.unwrap();
    exchange.send(make_request_body(b"data", true)).await.unwrap();

    let event = tokio::time::timeout(Duration::from_secs(5), exchange.receive())
        .await
        .expect("should not timeout")
        .expect("should receive immediate response");
    assert!(
        matches!(&event, ExchangeEvent::Immediate { response, .. } if response.status.as_ref().is_some_and(|s| s.code == 403)),
        "should receive ImmediateResponse with exact 403 status"
    );
}

// =============================================================================
// PR3 Integration Tests: ExtProcFilter full-duplex body processing
// =============================================================================

#[tokio::test]
async fn config_accepts_full_duplex_streamed() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    )
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).unwrap();
    assert_eq!(filter.name(), "ext_proc", "full_duplex_streamed should be accepted");
}

#[test]
fn deferred_request_processing_requires_full_duplex() {
    let yaml = serde_yaml::from_str("target: http://127.0.0.1:50051\ndefer_request_processing: true").unwrap();
    let error = ExtProcFilter::from_config(&yaml).err().unwrap();
    assert!(
        error
            .to_string()
            .contains("requires request_body_mode: full_duplex_streamed")
    );
}

#[tokio::test]
async fn config_rejects_streamed_buffered_partial() {
    for mode in ["streamed", "buffered", "buffered_partial"] {
        let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
            r#"
target: "http://127.0.0.1:50051"
processing_mode:
  request_body_mode: {mode}
"#,
        ))
        .unwrap();

        let err = ExtProcFilter::from_config(&yaml).err().expect("should error");
        let msg = err.to_string();
        assert!(
            msg.contains("request_body_mode"),
            "{mode} should mention request_body_mode: {msg}"
        );
        assert!(
            msg.contains("not yet supported"),
            "{mode} should indicate not yet supported: {msg}"
        );
    }
}

#[tokio::test]
async fn endpoint_picker_response_reporting_is_read_only() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
endpoint_picker_protocol: true
processing_mode:
  request_body_mode: full_duplex_streamed
  response_body_mode: full_duplex_streamed
  response_header_mode: send
"#,
    )
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).unwrap();
    assert_eq!(
        filter.request_body_access(),
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional),
        "full-duplex filter should declare ReadWrite body access"
    );
    assert_eq!(
        filter.response_body_access(),
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional),
        "EPP response reporting must not permit body mutation"
    );
}

#[tokio::test]
async fn full_duplex_filter_body_mode_stream_buffer() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    )
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).unwrap();
    assert_eq!(
        filter.request_body_mode(),
        BodyMode::StreamBuffer { max_bytes: None },
        "full-duplex filter should declare StreamBuffer body mode"
    );
}

#[tokio::test]
async fn header_only_mode_unchanged() {
    let (addr, _guard) = start_mock_processor(MockBehavior::AddHeader {
        name: "x-header-only".to_owned(),
        value: "works".to_owned(),
    })
    .await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  response_header_mode: skip
"#,
    ))
    .unwrap();

    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    assert_eq!(
        filter.request_body_access(),
        BodyAccess::None,
        "header-only mode should declare no body access"
    );
    assert_eq!(
        filter.request_body_mode(),
        BodyMode::Stream,
        "header-only mode should declare Stream body mode"
    );

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "header-only on_request should succeed via request-header exchange"
    );
    let injected = ctx.extra_request_headers.iter().find(|(k, _)| k == "x-header-only");
    assert!(
        injected.is_some(),
        "header mutation from request-header exchange should be applied"
    );
}

#[tokio::test]
async fn full_duplex_headers_sent_before_body() {
    struct OrderTrackingProcessor {
        order: std::sync::Arc<tokio::sync::Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl ExternalProcessor for OrderTrackingProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let order = self.order.clone();
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            tokio::spawn(async move {
                while let Ok(Some(msg)) = stream.message().await {
                    let label = match &msg.request {
                        Some(processing_request::Request::RequestHeaders(_)) => "headers",
                        Some(processing_request::Request::RequestBody(b)) => {
                            if b.end_of_stream {
                                "body_eos"
                            } else {
                                "body_chunk"
                            }
                        },
                        _ => "other",
                    };
                    order.lock().await.push(label.to_owned());

                    let label_str = label.to_owned();
                    if label_str == "body_eos" {
                        let header_resp = ProcessingResponse {
                            response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                                response: None,
                            })),
                            ..Default::default()
                        };
                        drop(tx.send(Ok(header_resp)).await);

                        use crate::proto::envoy::service::ext_proc::v3::{
                            BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                        };
                        let body_resp = ProcessingResponse {
                            response: Some(processing_response::Response::RequestBody(BodyResponse {
                                response: Some(CommonResponse {
                                    body_mutation: Some(BodyMutation {
                                        mutation: Some(body_mutation::Mutation::StreamedResponse(
                                            StreamedBodyResponse {
                                                body: Vec::new(),
                                                end_of_stream: true,
                                            },
                                        )),
                                    }),
                                    ..Default::default()
                                }),
                            })),
                            ..Default::default()
                        };
                        drop(tx.send(Ok(body_resp)).await);
                    }
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let order = std::sync::Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(OrderTrackingProcessor { order: order.clone() });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/data");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let mut body = Some(Bytes::from("pre-read chunk"));
    let action = filter.on_request_body(&mut ctx, &mut body, false).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "on_request_body (pre-read) should succeed"
    );

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "on_request after pre-read should succeed (idempotent)"
    );

    let mut eos_body = None;
    let action = filter.on_request_body(&mut ctx, &mut eos_body, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "on_request_body EOS should succeed"
    );

    let observed = order.lock().await;
    assert!(
        observed.len() >= 2,
        "processor should have received at least headers and body_eos, got: {observed:?}"
    );
    assert_eq!(
        observed[0], "headers",
        "first message to processor should be headers: {observed:?}"
    );

    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn full_duplex_body_chunks_sent_incrementally() {
    struct ChunkRecordingProcessor {
        chunks: std::sync::Arc<tokio::sync::Mutex<Vec<Bytes>>>,
    }

    #[async_trait]
    impl ExternalProcessor for ChunkRecordingProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let chunks = self.chunks.clone();
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            tokio::spawn(async move {
                let _headers = stream.message().await.unwrap().unwrap();

                loop {
                    let msg = stream.message().await.unwrap().unwrap();
                    if let Some(processing_request::Request::RequestBody(b)) = msg.request {
                        chunks.lock().await.push(b.body.clone());
                        if b.end_of_stream {
                            break;
                        }
                    }
                }

                let header_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(header_resp)).await);

                let body_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(body_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let chunks = std::sync::Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(ChunkRecordingProcessor { chunks: chunks.clone() });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/stream");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Continue), "on_request should succeed");

    for chunk_data in [b"chunk1".as_slice(), b"chunk2", b"chunk3"] {
        let mut body = Some(Bytes::from(chunk_data.to_vec()));
        let action = filter.on_request_body(&mut ctx, &mut body, false).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "intermediate body chunk should succeed"
        );
    }

    let mut eos_body = None;
    let action = filter.on_request_body(&mut ctx, &mut eos_body, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue), "EOS body should succeed");

    let observed = chunks.lock().await;
    assert_eq!(
        observed.len(),
        4,
        "processor should receive 3 chunks + 1 EOS body: {observed:?}"
    );
    assert_eq!(observed[0].as_ref(), b"chunk1", "first chunk should be 'chunk1'");
    assert_eq!(observed[1].as_ref(), b"chunk2", "second chunk should be 'chunk2'");
    assert_eq!(observed[2].as_ref(), b"chunk3", "third chunk should be 'chunk3'");
    assert!(observed[3].is_empty(), "EOS body should be empty: {:?}", observed[3]);

    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn full_duplex_eos_does_not_resend_body() {
    struct EosBodyRecorder {
        eos_body: std::sync::Arc<tokio::sync::Mutex<Option<Bytes>>>,
    }

    #[async_trait]
    impl ExternalProcessor for EosBodyRecorder {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let eos_body = self.eos_body.clone();
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            tokio::spawn(async move {
                let _headers = stream.message().await.unwrap().unwrap();

                loop {
                    let msg = stream.message().await.unwrap().unwrap();
                    if let Some(processing_request::Request::RequestBody(b)) = msg.request
                        && b.end_of_stream
                    {
                        *eos_body.lock().await = Some(b.body.clone());
                        break;
                    }
                }

                let header_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(header_resp)).await);

                use crate::proto::envoy::service::ext_proc::v3::{
                    BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                };
                let body_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: Some(CommonResponse {
                            body_mutation: Some(BodyMutation {
                                mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                                    body: Vec::new(),
                                    end_of_stream: true,
                                })),
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(body_resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let eos_body = std::sync::Arc::new(tokio::sync::Mutex::new(None));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(EosBodyRecorder {
        eos_body: eos_body.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/eos-test");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let _action = filter.on_request(&mut ctx).await.unwrap();
    let mut body = Some(Bytes::from("accumulated data"));
    let _action = filter.on_request_body(&mut ctx, &mut body, false).await.unwrap();

    let mut eos_body_param = Some(Bytes::from("accumulated data"));
    let _action = filter
        .on_request_body(&mut ctx, &mut eos_body_param, true)
        .await
        .unwrap();

    let observed = eos_body.lock().await;
    let eos = observed.as_ref().expect("EOS body should have been recorded");
    assert!(
        eos.is_empty(),
        "EOS body sent to processor should be empty, not contain accumulated data: {eos:?}"
    );

    let _ = shutdown_tx.send(());
}

#[tokio::test]
async fn full_duplex_deferred_routing_response() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::DelayedRouting {
        header_name: "x-gateway-destination-endpoint".to_owned(),
        header_value: "10.0.0.1:8080".to_owned(),
    })
    .await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/route");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "on_request should return Continue"
    );

    let mut body = Some(Bytes::from(r#"{"prompt":"hello"}"#));
    let action = filter.on_request_body(&mut ctx, &mut body, false).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "body chunk should return Continue"
    );

    let mut eos_body = None;
    let action = filter.on_request_body(&mut ctx, &mut eos_body, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "EOS should return Continue after drain"
    );

    let endpoint_header = ctx
        .extra_request_headers
        .iter()
        .find(|(k, _)| k == "x-gateway-destination-endpoint");
    assert!(
        endpoint_header.is_some(),
        "x-gateway-destination-endpoint should be injected by the processor"
    );
    assert_eq!(
        endpoint_header.unwrap().1,
        "10.0.0.1:8080",
        "endpoint value should match"
    );
}

#[tokio::test]
async fn full_duplex_immediate_response_rejects() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::ImmediateOnHeaders {
        status: 403,
        body: "blocked by policy".to_owned(),
    })
    .await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/blocked");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "on_request in full-duplex returns Continue regardless"
    );

    let mut eos_body = None;
    let action = filter.on_request_body(&mut ctx, &mut eos_body, true).await.unwrap();
    let rejection = match action {
        FilterAction::Reject(r) => r,
        other => panic!("expected Reject from ImmediateResponse during drain, got {other:?}"),
    };
    assert_eq!(rejection.status, 403, "rejection status should match ImmediateResponse");
}

#[tokio::test]
async fn full_duplex_exchange_timeout() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::Hang).await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 50
status_on_error: 504
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/timeout");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "on_request should succeed even with hanging processor"
    );

    let mut eos_body = None;
    let action = filter.on_request_body(&mut ctx, &mut eos_body, true).await.unwrap();
    let rejection = match action {
        FilterAction::Reject(r) => r,
        other => panic!("expected Reject from timeout, got {other:?}"),
    };
    assert_eq!(
        rejection.status, 504,
        "timeout should produce rejection with status_on_error"
    );
}

#[tokio::test]
async fn full_duplex_configured_lifecycle_timeout() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::Hang).await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 50
lifecycle_timeout_ms: 100
status_on_error: 503
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/configured-timeout");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let start = Instant::now();
    let mut eos_body = None;
    let action = filter.on_request_body(&mut ctx, &mut eos_body, true).await.unwrap();
    let elapsed = start.elapsed();

    let rejection = match action {
        FilterAction::Reject(r) => r,
        other => panic!("expected Reject from configured lifecycle timeout, got {other:?}"),
    };
    assert_eq!(rejection.status, 503, "configured lifecycle timeout should produce 503");
    assert!(
        elapsed < Duration::from_secs(3),
        "lifecycle timeout should fire near configured 100ms, not default 5s (took {elapsed:?})"
    );
}

#[test]
fn config_rejects_lifecycle_timeout_exceeding_max() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://localhost:9999"
lifecycle_timeout_ms: 400000
processing_mode:
  response_header_mode: skip
"#,
    )
    .unwrap();
    match ExtProcFilter::from_config(&yaml) {
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains("exceeds maximum"),
                "should reject lifecycle_timeout_ms > 300000: {msg}"
            );
        },
        Ok(_) => panic!("expected error for lifecycle_timeout_ms > 300000"),
    }
}

#[test]
fn config_rejects_lifecycle_timeout_below_message_timeout() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://localhost:9999"
message_timeout_ms: 5000
lifecycle_timeout_ms: 1000
processing_mode:
  response_header_mode: skip
"#,
    )
    .unwrap();
    match ExtProcFilter::from_config(&yaml) {
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains("lifecycle_timeout_ms") && msg.contains("message_timeout_ms"),
                "should reject lifecycle < message: {msg}"
            );
        },
        Ok(_) => panic!("expected error for lifecycle_timeout_ms < message_timeout_ms"),
    }
}

// =============================================================================
// proto_value_to_json Tests
// =============================================================================

#[test]
fn proto_value_nan_maps_to_null() {
    let value = prost_wkt_types::Value {
        kind: Some(prost_wkt_types::value::Kind::NumberValue(f64::NAN)),
    };
    assert_eq!(
        proto_value_to_json(&value),
        serde_json::Value::Null,
        "NaN should map to null"
    );
}

#[test]
fn proto_value_infinity_maps_to_null() {
    let value = prost_wkt_types::Value {
        kind: Some(prost_wkt_types::value::Kind::NumberValue(f64::INFINITY)),
    };
    assert_eq!(
        proto_value_to_json(&value),
        serde_json::Value::Null,
        "infinity should map to null"
    );
}

#[test]
fn proto_value_neg_infinity_maps_to_null() {
    let value = prost_wkt_types::Value {
        kind: Some(prost_wkt_types::value::Kind::NumberValue(f64::NEG_INFINITY)),
    };
    assert_eq!(
        proto_value_to_json(&value),
        serde_json::Value::Null,
        "negative infinity should map to null"
    );
}

#[test]
fn proto_value_finite_number_preserved() {
    let value = prost_wkt_types::Value {
        kind: Some(prost_wkt_types::value::Kind::NumberValue(42.5)),
    };
    assert_eq!(
        proto_value_to_json(&value),
        serde_json::json!(42.5),
        "finite number should be preserved"
    );
}

#[test]
fn proto_value_nested_nan_maps_to_null() {
    let mut fields = HashMap::new();
    fields.insert(
        "score".to_owned(),
        prost_wkt_types::Value {
            kind: Some(prost_wkt_types::value::Kind::NumberValue(f64::NAN)),
        },
    );
    fields.insert(
        "name".to_owned(),
        prost_wkt_types::Value {
            kind: Some(prost_wkt_types::value::Kind::StringValue("test".to_owned())),
        },
    );
    let value = prost_wkt_types::Value {
        kind: Some(prost_wkt_types::value::Kind::StructValue(prost_wkt_types::Struct {
            fields,
        })),
    };
    let json = proto_value_to_json(&value);
    assert_eq!(json["score"], serde_json::Value::Null, "nested NaN should map to null");
    assert_eq!(
        json["name"],
        serde_json::json!("test"),
        "sibling string should be preserved"
    );
}

// =============================================================================
// Bodyless Request Through on_request
// =============================================================================

#[tokio::test]
async fn bodyless_get_through_on_request_creates_exchange_state() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::EchoHeaders {
        name: "x-echo".to_owned(),
        value: "ok".to_owned(),
    })
    .await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/health");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "bodyless GET on_request should return Continue, got {action:?}"
    );

    let state = ctx.get_filter_state::<ExtProcState>();
    assert!(state.is_some(), "on_request should store ExtProcState in filter_state");
    assert!(
        state.unwrap().headers_sent,
        "ExtProcState.headers_sent should be true after on_request"
    );
}

// =============================================================================
// on_response Pass-Through in Full-Duplex Mode
// =============================================================================

#[tokio::test]
async fn on_response_passthrough_in_full_duplex_mode() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::Hang).await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/api");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_response(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "on_response in full-duplex mode should return Continue without callout, got {action:?}"
    );
}

#[tokio::test]
async fn full_duplex_header_only_body_response_preserves_body() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::HeaderOnlyBodyResponse {
        header_name: "x-injected".to_owned(),
        header_value: "from-processor".to_owned(),
    })
    .await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 2000
lifecycle_timeout_ms: 5000
status_on_error: 503
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/body-preserve");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let original_body = Bytes::from("original request body");
    let mut body = Some(original_body.clone());
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "should complete successfully, got {action:?}"
    );
    assert_eq!(
        body,
        Some(original_body),
        "original body must be preserved when processor sends no body mutation"
    );
    assert!(
        ctx.request_headers_to_set
            .iter()
            .any(|(name, value)| name == "x-injected" && value == "from-processor"),
        "header mutation from the body response must be queued alongside the preserved body"
    );
}

#[tokio::test]
async fn full_duplex_coalesced_body_response_respects_request_body_limit() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::StreamedBodyChunks {
        chunks: vec![b"abcde".to_vec()],
    })
    .await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 2000
lifecycle_timeout_ms: 5000
status_on_error: 503
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/body-limit");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);
    ctx.set_request_body_mode(BodyMode::StreamBuffer { max_bytes: Some(4) });

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let mut body = Some(Bytes::from_static(b"original"));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Reject(Rejection { status: 503, .. })),
        "oversized coalesced body mutation should use status_on_error, got {action:?}"
    );
}

#[tokio::test]
async fn deferred_request_preserves_early_picker_rejection() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::ImmediateOnHeaders {
        status: 429,
        body: "picker is saturated".to_owned(),
    })
    .await;
    let yaml = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
defer_request_processing: true
status_on_error: 503
lifecycle_timeout_ms: 2000
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();
    let req = make_request(Method::POST, "/v1/chat/completions");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);
    ctx.buffered_request_body = Some(Bytes::from(vec![b'a'; 8 * REQUEST_BODY_CHUNK_BYTES]));

    let action = filter.on_request(&mut ctx).await.unwrap();
    let FilterAction::Reject(rejection) = action else {
        panic!("expected the picker rejection, got {action:?}");
    };
    assert_eq!(rejection.status, 429);
    assert_eq!(rejection.body.as_deref(), Some(b"picker is saturated".as_slice()));
}

#[tokio::test]
async fn deferred_request_delivers_processor_body_replacement_to_selected_upstream() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::StreamedBodyChunks {
        chunks: vec![b"rewritten".to_vec()],
    })
    .await;
    let yaml = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
defer_request_processing: true
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();
    let req = make_request(Method::POST, "/body-rewrite");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);
    ctx.buffered_request_body = Some(Bytes::from_static(b"original"));

    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(ctx.buffered_request_body.as_deref(), Some(b"original".as_slice()));
    assert!(
        ctx.request_header_mutations
            .iter()
            .any(|edit| { matches!(edit, TrustedHeaderMutation::Remove(name) if name == CONTENT_LENGTH) }),
        "the deferred replacement should remove Content-Length after reply edits"
    );

    let mut body = ctx.buffered_request_body.clone();
    assert!(matches!(
        filter
            .on_selected_upstream_request_body(&mut ctx, &mut body)
            .await
            .unwrap(),
        SelectedUpstreamBodyOutcome::Continue
    ));
    assert_eq!(body.as_deref(), Some(b"rewritten".as_slice()));
}

#[test]
fn deferred_request_projects_contract_headers_after_policy_edits() {
    let mut req = make_request(Method::POST, "/v1/chat/completions");
    req.headers.insert(
        "X-LLM-D-Inference-Fairness-Id",
        http::HeaderValue::from_static("spoofed-fairness"),
    );
    req.headers.insert(
        "X-Gateway-Inference-Fairness-Id",
        http::HeaderValue::from_static("spoofed-fairness"),
    );
    req.headers.insert(
        "X-LLM-D-Inference-Priority-Class",
        http::HeaderValue::from_static("spoofed-priority"),
    );
    req.headers
        .insert("Authorization", http::HeaderValue::from_static("Bearer client-secret"));
    req.headers
        .insert("X-Api-Key", http::HeaderValue::from_static("client-secret"));
    req.headers.insert(
        "X-Gateway-Destination-Endpoint",
        http::HeaderValue::from_static("10.0.0.1:8080"),
    );
    req.headers
        .insert("X-Sensitive", http::HeaderValue::from_static("do-not-send"));
    req.headers
        .insert("X-Slo-Ttft-Ms", http::HeaderValue::from_static("10"));

    let mut ctx = make_ctx(&req);
    for name in [
        "x-llm-d-inference-fairness-id",
        "x-gateway-inference-fairness-id",
        "x-llm-d-inference-priority-class",
    ] {
        ctx.request_headers_to_remove.push(http::HeaderName::from_static(name));
    }
    ctx.request_headers_to_set.extend([
        (
            http::HeaderName::from_static("x-llm-d-inference-fairness-id"),
            http::HeaderValue::from_static("tenant-a"),
        ),
        (
            http::HeaderName::from_static("x-gateway-inference-fairness-id"),
            http::HeaderValue::from_static("tenant-a"),
        ),
        (
            http::HeaderName::from_static("x-llm-d-inference-priority-class"),
            http::HeaderValue::from_static("sheddable"),
        ),
    ]);

    let sent = mutations::prepare_deferred_request(&mut ctx);
    assert_eq!(
        deferred_header_values(&sent, "x-llm-d-inference-fairness-id"),
        vec!["tenant-a".to_owned()],
        "the canonical fairness header must use the post-policy value"
    );
    assert_eq!(
        deferred_header_values(&sent, "x-gateway-inference-fairness-id"),
        vec!["tenant-a".to_owned()],
        "the legacy fairness alias must use the post-policy value"
    );
    assert_eq!(
        deferred_header_values(&sent, "x-llm-d-inference-priority-class"),
        vec!["sheddable".to_owned()],
        "the priority-class header must use the post-policy value"
    );
    for excluded in [
        "authorization",
        "x-api-key",
        "x-gateway-destination-endpoint",
        "x-sensitive",
        "x-slo-ttft-ms",
    ] {
        assert!(
            deferred_header_values(&sent, excluded).is_empty(),
            "deferred EPP request must omit {excluded}"
        );
    }
}

#[test]
fn deferred_request_preserves_contract_header_value_shapes() {
    let mut req = make_request(Method::POST, "/v1/chat/completions");
    req.headers.insert(
        "X-LLM-D-Inference-Fairness-Id",
        http::HeaderValue::from_static("client-fairness"),
    );
    req.headers.insert(
        "X-Gateway-Inference-Fairness-Id",
        http::HeaderValue::from_static("client-fairness"),
    );
    req.headers.insert(
        "X-LLM-D-Inference-Priority-Class",
        http::HeaderValue::from_static("client-priority"),
    );

    let mut ctx = make_ctx(&req);
    ctx.request_headers_to_set.extend([
        (
            http::HeaderName::from_static("x-llm-d-inference-fairness-id"),
            http::HeaderValue::from_static(""),
        ),
        (
            http::HeaderName::from_static("x-gateway-inference-fairness-id"),
            http::HeaderValue::from_static("tenant-a,tenant-b"),
        ),
        (
            http::HeaderName::from_static("x-llm-d-inference-priority-class"),
            http::HeaderValue::from_static("critical,sheddable"),
        ),
    ]);
    let sent = mutations::prepare_deferred_request(&mut ctx);
    assert_eq!(
        deferred_header_values(&sent, "x-llm-d-inference-fairness-id"),
        vec![String::new()],
        "an empty contract value must remain one empty value"
    );
    assert_eq!(
        deferred_header_values(&sent, "x-gateway-inference-fairness-id"),
        vec!["tenant-a,tenant-b".to_owned()],
        "a comma-joined fairness value must not be split or normalized"
    );
    assert_eq!(
        deferred_header_values(&sent, "x-llm-d-inference-priority-class"),
        vec!["critical,sheddable".to_owned()],
        "a comma-joined priority value must not be split or normalized"
    );
}

#[test]
fn deferred_request_omits_append_only_and_worker_extra_policy_values() {
    let mut req = make_request(Method::POST, "/v1/chat/completions");
    req.headers.insert(
        "X-LLM-D-Inference-Fairness-Id",
        http::HeaderValue::from_static("client-fairness"),
    );
    req.headers.insert(
        "X-Gateway-Inference-Fairness-Id",
        http::HeaderValue::from_static("client-legacy-fairness"),
    );
    req.headers.insert(
        "X-LLM-D-Inference-Priority-Class",
        http::HeaderValue::from_static("client-priority"),
    );

    let mut ctx = make_ctx(&req);
    ctx.request_headers_to_set.push((
        http::HeaderName::from_static("x-llm-d-inference-fairness-id"),
        http::HeaderValue::from_static("tenant-a"),
    ));
    ctx.request_header_mutations.extend([
        TrustedHeaderMutation::Remove(http::HeaderName::from_static("x-llm-d-inference-priority-class")),
        TrustedHeaderMutation::Add(
            http::HeaderName::from_static("x-llm-d-inference-priority-class"),
            "critical".to_owned(),
        ),
    ]);
    ctx.extra_request_headers
        .push((Cow::Borrowed("x-llm-d-inference-fairness-id"), "worker-only".to_owned()));

    let sent = mutations::prepare_deferred_request(&mut ctx);
    assert!(
        deferred_header_values(&sent, "x-llm-d-inference-fairness-id").is_empty(),
        "a worker-only fairness override must suppress the earlier EPP Set"
    );
    assert!(
        deferred_header_values(&sent, "x-gateway-inference-fairness-id").is_empty(),
        "an untouched client fairness alias must not reach EPP"
    );
    assert!(
        deferred_header_values(&sent, "x-llm-d-inference-priority-class").is_empty(),
        "an append-only priority value must not reach EPP without a surviving Set"
    );
}

#[test]
fn deferred_request_omits_policy_sets_removed_or_extended() {
    let mut req = make_request(Method::POST, "/v1/chat/completions");
    req.headers.insert(
        "X-LLM-D-Inference-Fairness-Id",
        http::HeaderValue::from_static("client-fairness"),
    );
    req.headers.insert(
        "X-Gateway-Inference-Fairness-Id",
        http::HeaderValue::from_static("client-legacy-fairness"),
    );
    req.headers.insert(
        "X-LLM-D-Inference-Priority-Class",
        http::HeaderValue::from_static("client-priority"),
    );

    let mut ctx = make_ctx(&req);
    ctx.pre_read_mutations.extend([
        TrustedHeaderMutation::Set(
            http::HeaderName::from_static("x-llm-d-inference-fairness-id"),
            http::HeaderValue::from_static("tenant-a"),
        ),
        TrustedHeaderMutation::Add(
            http::HeaderName::from_static("x-llm-d-inference-fairness-id"),
            "pre-read-extra".to_owned(),
        ),
    ]);
    ctx.request_headers_to_set.extend([
        (
            http::HeaderName::from_static("x-gateway-inference-fairness-id"),
            http::HeaderValue::from_static("tenant-b"),
        ),
        (
            http::HeaderName::from_static("x-llm-d-inference-priority-class"),
            http::HeaderValue::from_static("critical"),
        ),
    ]);
    ctx.request_header_mutations.extend([
        TrustedHeaderMutation::Add(
            http::HeaderName::from_static("x-gateway-inference-fairness-id"),
            "request-extra".to_owned(),
        ),
        TrustedHeaderMutation::Remove(http::HeaderName::from_static("x-llm-d-inference-priority-class")),
    ]);

    let sent = mutations::prepare_deferred_request(&mut ctx);
    assert!(
        deferred_header_values(&sent, "x-llm-d-inference-fairness-id").is_empty(),
        "a pre-read add after a fairness Set must not become a duplicate EPP value"
    );
    assert!(
        deferred_header_values(&sent, "x-gateway-inference-fairness-id").is_empty(),
        "a request-phase add after a fairness Set must not become a duplicate EPP value"
    );
    assert!(
        deferred_header_values(&sent, "x-llm-d-inference-priority-class").is_empty(),
        "a request-phase remove after a priority-class Set must win"
    );
}

#[test]
fn deferred_request_projects_last_surviving_policy_set() {
    let mut req = make_request(Method::POST, "/v1/chat/completions");
    req.headers.insert(
        "X-LLM-D-Inference-Fairness-Id",
        http::HeaderValue::from_static("client-fairness"),
    );
    req.headers.insert(
        "X-Gateway-Inference-Fairness-Id",
        http::HeaderValue::from_static("client-legacy-fairness"),
    );
    req.headers.insert(
        "X-LLM-D-Inference-Priority-Class",
        http::HeaderValue::from_static("client-priority"),
    );

    let mut ctx = make_ctx(&req);
    ctx.pre_read_mutations.extend([
        TrustedHeaderMutation::Add(
            http::HeaderName::from_static("x-llm-d-inference-fairness-id"),
            "pre-read-extra".to_owned(),
        ),
        TrustedHeaderMutation::Set(
            http::HeaderName::from_static("x-llm-d-inference-fairness-id"),
            http::HeaderValue::from_static("tenant-a"),
        ),
    ]);
    ctx.request_headers_to_set.push((
        http::HeaderName::from_static("x-gateway-inference-fairness-id"),
        http::HeaderValue::from_static("tenant-b"),
    ));
    ctx.request_header_mutations.extend([
        TrustedHeaderMutation::Add(
            http::HeaderName::from_static("x-llm-d-inference-priority-class"),
            "request-extra".to_owned(),
        ),
        TrustedHeaderMutation::Set(
            http::HeaderName::from_static("x-llm-d-inference-priority-class"),
            http::HeaderValue::from_static("critical"),
        ),
    ]);

    let sent = mutations::prepare_deferred_request(&mut ctx);
    assert_eq!(
        deferred_header_values(&sent, "x-llm-d-inference-fairness-id"),
        vec!["tenant-a".to_owned()],
        "the last pre-read fairness Set must survive as one value"
    );
    assert_eq!(
        deferred_header_values(&sent, "x-gateway-inference-fairness-id"),
        vec!["tenant-b".to_owned()],
        "the grouped request fairness Set must survive as one value"
    );
    assert_eq!(
        deferred_header_values(&sent, "x-llm-d-inference-priority-class"),
        vec!["critical".to_owned()],
        "the last request-phase priority Set must survive as one value"
    );
}

#[test]
fn deferred_request_omits_contract_headers_policy_does_not_set() {
    let mut req = make_request(Method::POST, "/v1/chat/completions");
    req.headers.insert(
        "X-LLM-D-Inference-Fairness-Id",
        http::HeaderValue::from_static("client-fairness"),
    );
    req.headers.insert(
        "X-Gateway-Inference-Fairness-Id",
        http::HeaderValue::from_static("client-legacy-fairness"),
    );
    req.headers.insert(
        "X-LLM-D-Inference-Priority-Class",
        http::HeaderValue::from_static("critical"),
    );

    let mut ctx = make_ctx(&req);
    ctx.request_headers_to_set.push((
        http::HeaderName::from_static("x-gateway-inference-fairness-id"),
        http::HeaderValue::from_static("tenant-a"),
    ));

    let sent = mutations::prepare_deferred_request(&mut ctx);
    assert!(
        deferred_header_values(&sent, "x-llm-d-inference-fairness-id").is_empty(),
        "a client canonical fairness value must not accompany a policy-set legacy alias"
    );
    assert_eq!(
        deferred_header_values(&sent, "x-gateway-inference-fairness-id"),
        vec!["tenant-a".to_owned()],
        "the policy-set legacy fairness alias must reach deferred EPP"
    );
    assert!(
        deferred_header_values(&sent, "x-llm-d-inference-priority-class").is_empty(),
        "a client priority class must not reach deferred EPP without a policy set"
    );

    ctx.request_headers_to_set.clear();
    ctx.request_headers_to_set.push((
        http::HeaderName::from_static("x-llm-d-inference-fairness-id"),
        http::HeaderValue::from_static("tenant-b"),
    ));
    let sent = mutations::prepare_deferred_request(&mut ctx);
    assert_eq!(
        deferred_header_values(&sent, "x-llm-d-inference-fairness-id"),
        vec!["tenant-b".to_owned()],
        "the policy-set canonical fairness header must reach deferred EPP"
    );
    assert!(
        deferred_header_values(&sent, "x-gateway-inference-fairness-id").is_empty(),
        "a client legacy fairness value must not accompany a policy-set canonical header"
    );
}

fn deferred_header_values(sent: &HttpHeaders, name: &str) -> Vec<String> {
    sent.headers
        .as_ref()
        .expect("deferred request should carry a header map")
        .headers
        .iter()
        .filter(|header| header.key == name)
        .map(|header| header.value.clone())
        .collect()
}

#[test]
fn deferred_reply_header_edits_follow_request_policy() {
    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    let mut req = make_request(Method::POST, "/v1/chat/completions");
    req.headers
        .insert("tracestate", http::HeaderValue::from_static("client=state"));
    req.headers
        .insert("content-type", http::HeaderValue::from_static("application/json"));
    let mut ctx = make_ctx(&req);
    ctx.request_header_mutations.extend([
        TrustedHeaderMutation::Set(
            http::HeaderName::from_static("traceparent"),
            http::HeaderValue::from_static("policy-trace"),
        ),
        TrustedHeaderMutation::Set(
            http::HeaderName::from_static("x-request-id"),
            http::HeaderValue::from_static("policy-id"),
        ),
        TrustedHeaderMutation::Remove(http::HeaderName::from_static("tracestate")),
    ]);
    let header = |key: &str, value: &str, action: HeaderAppendAction| HeaderValueOption {
        header: Some(HeaderValue {
            key: key.to_owned(),
            value: value.to_owned(),
            ..Default::default()
        }),
        append_action: action.into(),
        ..Default::default()
    };
    mutations::apply_deferred_request_header_mutation(
        &HeaderMutation {
            remove_headers: vec!["x-request-id".to_owned()],
            set_headers: vec![
                header("traceparent", "picker-trace", HeaderAppendAction::OverwriteIfExists),
                header("tracestate", "picker=state", HeaderAppendAction::AddIfAbsent),
                header(
                    "content-type",
                    "application/json",
                    HeaderAppendAction::AppendIfExistsOrAdd,
                ),
            ],
        },
        &mut ctx,
    );

    let mut headers = req.headers.clone();
    for edit in &ctx.request_header_mutations {
        edit.apply_to(&mut headers);
    }
    assert!(
        !headers.contains_key("x-request-id"),
        "picker removal should follow the policy set"
    );
    assert_eq!(
        headers["traceparent"], "picker-trace",
        "conditional overwrite should see the policy set"
    );
    assert_eq!(
        headers["tracestate"], "picker=state",
        "conditional add should see the policy removal"
    );
    assert_eq!(
        headers.get_all("content-type").iter().count(),
        1,
        "a stock EPP echo should preserve singleton worker headers"
    );
}

#[tokio::test]
async fn full_duplex_body_mutation_removes_content_length() {
    let (addr, _guard) = start_duplex_processor(DuplexBehavior::StreamedBodyChunks {
        chunks: vec![b"rewritten".to_vec()],
    })
    .await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 2000
lifecycle_timeout_ms: 5000
status_on_error: 503
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let mut req = make_request(Method::POST, "/body-rewrite");
    req.headers.insert(CONTENT_LENGTH, "8".parse().unwrap());
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let mut body = Some(Bytes::from_static(b"original"));
    let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "body mutation should complete successfully, got {action:?}"
    );
    assert_eq!(
        body,
        Some(Bytes::from_static(b"rewritten")),
        "processor body mutation should replace the request body"
    );
    assert!(
        ctx.request_headers_to_remove.contains(&CONTENT_LENGTH),
        "body mutation must remove stale Content-Length before forwarding"
    );
    assert!(
        ctx.pre_read_mutations.iter().any(|mutation| matches!(
            mutation,
                TrustedHeaderMutation::Remove(name) if name == CONTENT_LENGTH
        )),
        "trusted mutation log should also remove stale Content-Length"
    );
}

#[tokio::test]
async fn response_body_terminal_outcome_remains_readable_after_send_closure() {
    struct TerminalAfterRequestClose {
        request_closed: tokio::sync::mpsc::UnboundedSender<()>,
        release_terminal: std::sync::Arc<tokio::sync::Mutex<Option<oneshot::Receiver<()>>>>,
    }

    #[async_trait]
    impl ExternalProcessor for TerminalAfterRequestClose {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            let request_closed = self.request_closed.clone();
            let release_terminal = self
                .release_terminal
                .lock()
                .await
                .take()
                .expect("one Process call should own the terminal signal");

            tokio::spawn(async move {
                for expected in ["request headers", "request body", "response headers"] {
                    let Some(Ok(message)) = stream.message().await.transpose() else {
                        return;
                    };
                    if tx.send(Ok(build_noop_response(&message))).await.is_err() {
                        return;
                    }
                    let valid = matches!(
                        (expected, message.request),
                        ("request headers", Some(processing_request::Request::RequestHeaders(_)))
                            | (
                                "request body",
                                Some(processing_request::Request::RequestBody(HttpBody {
                                    end_of_stream: true,
                                    ..
                                })),
                            )
                            | (
                                "response headers",
                                Some(processing_request::Request::ResponseHeaders(_))
                            )
                    );
                    if !valid {
                        return;
                    }
                }

                // A closed request half does not close the processor's response
                // half. Hold the terminal response until Praxis has closed its
                // sender, then prove that it still consumes this outcome.
                drop(stream);
                let _ = request_closed.send(());
                if release_terminal.await.is_err() {
                    return;
                }
                drop(tx.send(Ok(build_immediate_response(429, "rate limited"))).await);
            });

            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let (request_closed_tx, mut request_closed_rx) = tokio::sync::mpsc::unbounded_channel();
    let (release_terminal_tx, release_terminal_rx) = oneshot::channel();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(TerminalAfterRequestClose {
        request_closed: request_closed_tx,
        release_terminal: std::sync::Arc::new(tokio::sync::Mutex::new(Some(release_terminal_rx))),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::RequestHeaders { .. })
    ));
    exchange.send(make_request_body(b"request", true)).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::RequestBody { .. })
    ));
    exchange.send(make_response_headers()).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::ResponseHeaders { .. })
    ));

    tokio::time::timeout(Duration::from_secs(1), request_closed_rx.recv())
        .await
        .expect("processor should observe request-half closure")
        .expect("processor closure signal should be sent");
    exchange.finish_sending();
    let _ = release_terminal_tx.send(());

    let outcome = tokio::time::timeout(
        Duration::from_secs(1),
        receive_terminal_response_body_outcome(
            &mut exchange,
            false,
            tokio::time::Instant::now() + Duration::from_millis(500),
        ),
    )
    .await
    .expect("terminal EPP outcome should arrive after send closure")
    .expect("terminal EPP outcome should be valid");
    assert!(matches!(
        outcome,
        ResponseBodyOutcome::Immediate { response, .. }
            if response.status.as_ref().is_some_and(|status| status.code == 429)
    ));
}

#[tokio::test]
async fn response_body_send_receives_rejection_while_outbound_channel_is_full() {
    struct RejectWhileSendPending {
        release_rejection: std::sync::Arc<tokio::sync::Mutex<Option<oneshot::Receiver<()>>>>,
        request_stream_closed: tokio::sync::mpsc::UnboundedSender<()>,
        response_body_seen: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    #[async_trait]
    impl ExternalProcessor for RejectWhileSendPending {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            let release_rejection = self
                .release_rejection
                .lock()
                .await
                .take()
                .expect("one Process call should own the rejection signal");
            let request_stream_closed = self.request_stream_closed.clone();
            let response_body_seen = self.response_body_seen.clone();

            tokio::spawn(async move {
                for expected in ["request headers", "request body", "response headers"] {
                    let Some(Ok(message)) = stream.message().await.transpose() else {
                        return;
                    };
                    if tx.send(Ok(build_noop_response(&message))).await.is_err() {
                        return;
                    }
                    let valid = matches!(
                        (expected, message.request),
                        ("request headers", Some(processing_request::Request::RequestHeaders(_)))
                            | (
                                "request body",
                                Some(processing_request::Request::RequestBody(HttpBody {
                                    end_of_stream: true,
                                    ..
                                })),
                            )
                            | (
                                "response headers",
                                Some(processing_request::Request::ResponseHeaders(_))
                            )
                    );
                    if !valid {
                        return;
                    }
                }

                if release_rejection.await.is_err() {
                    return;
                }
                if tx
                    .send(Ok(build_immediate_response(429, "rate limited")))
                    .await
                    .is_err()
                {
                    return;
                }
                while let Ok(Some(message)) = stream.message().await {
                    if matches!(message.request, Some(processing_request::Request::ResponseBody(_))) {
                        response_body_seen.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                let _ = request_stream_closed.send(());
            });

            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let (release_rejection_tx, release_rejection_rx) = oneshot::channel();
    let (request_stream_closed_tx, mut request_stream_closed_rx) = tokio::sync::mpsc::unbounded_channel();
    let response_body_seen = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(RejectWhileSendPending {
        release_rejection: std::sync::Arc::new(tokio::sync::Mutex::new(Some(release_rejection_rx))),
        request_stream_closed: request_stream_closed_tx,
        response_body_seen: response_body_seen.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::RequestHeaders { .. })
    ));
    exchange.send(make_request_body(b"request", true)).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::RequestBody { .. })
    ));
    exchange.send(make_response_headers()).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::ResponseHeaders { .. })
    ));

    // Occupy the capacity that `send_response_body_event` must reserve. This
    // makes its send future pending without relying on transport timing.
    let held_permit = tokio::time::timeout(Duration::from_secs(1), exchange.reserve_outbound_capacity_for_test())
        .await
        .expect("outbound channel should become available")
        .expect("outbound channel should remain connected");

    let _ = release_rejection_tx.send(());
    let outcome = tokio::time::timeout(
        Duration::from_secs(1),
        send_response_body_event(
            &mut exchange,
            HttpBody {
                body: Bytes::from_static(b"pending"),
                end_of_stream: false,
            },
            false,
            Duration::from_secs(2),
        ),
    )
    .await
    .expect("EPP rejection must win before the pending send deadline")
    .expect("EPP rejection should be valid")
    .expect("EPP rejection should finish response reporting");
    assert!(matches!(
        outcome,
        ResponseBodyOutcome::Immediate { response, .. }
            if response.status.as_ref().is_some_and(|status| status.code == 429)
    ));

    drop(held_permit);
    exchange.finish_sending();
    drop(exchange);
    tokio::time::timeout(Duration::from_secs(1), request_stream_closed_rx.recv())
        .await
        .expect("processor should observe request-stream closure")
        .expect("processor closure signal should be sent");
    assert!(
        !response_body_seen.load(std::sync::atomic::Ordering::Relaxed),
        "a pending body event must not be committed after the terminal rejection"
    );
}

#[tokio::test]
async fn response_body_session_closes_exchange_when_eos_waiter_times_out() {
    struct SilentAfterResponseEos {
        response_eos_seen: tokio::sync::mpsc::UnboundedSender<()>,
        request_stream_closed: tokio::sync::mpsc::UnboundedSender<()>,
    }

    #[async_trait]
    impl ExternalProcessor for SilentAfterResponseEos {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            let response_eos_seen = self.response_eos_seen.clone();
            let request_stream_closed = self.request_stream_closed.clone();

            tokio::spawn(async move {
                let Some(Ok(request_headers)) = stream.message().await.transpose() else {
                    return;
                };
                if !matches!(
                    request_headers.request,
                    Some(processing_request::Request::RequestHeaders(_))
                ) {
                    return;
                }
                drop(
                    tx.send(Ok(ProcessingResponse {
                        response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                            response: None,
                        })),
                        ..Default::default()
                    }))
                    .await,
                );

                let Some(Ok(request_body)) = stream.message().await.transpose() else {
                    return;
                };
                if !matches!(
                    request_body.request,
                    Some(processing_request::Request::RequestBody(HttpBody {
                        end_of_stream: true,
                        ..
                    }))
                ) {
                    return;
                }
                use crate::proto::envoy::service::ext_proc::v3::{BodyMutation, StreamedBodyResponse, body_mutation};
                drop(
                    tx.send(Ok(ProcessingResponse {
                        response: Some(processing_response::Response::RequestBody(BodyResponse {
                            response: Some(CommonResponse {
                                body_mutation: Some(BodyMutation {
                                    mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                                        body: Vec::new(),
                                        end_of_stream: true,
                                    })),
                                }),
                                ..Default::default()
                            }),
                        })),
                        ..Default::default()
                    }))
                    .await,
                );

                let Some(Ok(response_headers)) = stream.message().await.transpose() else {
                    return;
                };
                if !matches!(
                    response_headers.request,
                    Some(processing_request::Request::ResponseHeaders(_))
                ) {
                    return;
                }
                drop(
                    tx.send(Ok(ProcessingResponse {
                        response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                            response: None,
                        })),
                        ..Default::default()
                    }))
                    .await,
                );

                let Some(Ok(response_eos)) = stream.message().await.transpose() else {
                    return;
                };
                if !matches!(
                    response_eos.request,
                    Some(processing_request::Request::ResponseBody(HttpBody {
                        end_of_stream: true,
                        ..
                    }))
                ) {
                    return;
                }
                let _ = response_eos_seen.send(());

                // Keep the response stream open but send no terminal EPP
                // response. The test passes only if the session observes its
                // dropped EOS waiter and closes the request stream itself.
                if matches!(stream.message().await, Ok(None)) {
                    let _ = request_stream_closed.send(());
                }
            });

            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let (response_eos_seen_tx, mut response_eos_seen_rx) = tokio::sync::mpsc::unbounded_channel();
    let (request_stream_closed_tx, mut request_stream_closed_rx) = tokio::sync::mpsc::unbounded_channel();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(SilentAfterResponseEos {
        response_eos_seen: response_eos_seen_tx,
        request_stream_closed: request_stream_closed_tx,
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::RequestHeaders { .. })
    ));
    exchange.send(make_request_body(b"request", true)).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::RequestBody { .. })
    ));
    exchange.send(make_response_headers()).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::ResponseHeaders { .. })
    ));

    let timeout = Duration::from_millis(50);
    let mut session = ResponseBodySession::start(exchange, timeout);
    let Err(error) = tokio::time::timeout(
        Duration::from_secs(1),
        session.finish(
            HttpBody {
                body: Bytes::from_static(b"response"),
                end_of_stream: true,
            },
            timeout,
        ),
    )
    .await
    .expect("finish must not hang when the EOS timeout regresses") else {
        panic!("silent EPP response after EOS should time out");
    };
    assert!(
        error
            .to_string()
            .contains("message timeout processing response body EOS"),
        "EOS timeout should reach the caller: {error}"
    );
    tokio::time::timeout(Duration::from_secs(1), response_eos_seen_rx.recv())
        .await
        .expect("EPP should receive response EOS")
        .expect("EPP response EOS signal should be sent");
    tokio::time::timeout(Duration::from_secs(1), request_stream_closed_rx.recv())
        .await
        .expect("response-body task should close the stream after the EOS waiter times out")
        .expect("request stream closure signal should be sent");
}

#[tokio::test]
async fn response_body_session_finish_returns_pending_rejection_when_command_queue_is_closed() {
    fn closed_session(outcome: Option<ResponseBodyOutcome>) -> ResponseBodySession {
        let (chunks, receiver) = TokioMpsc::channel(1);
        drop(receiver);
        let (sender, outcome_receiver) = TokioOneshot::channel();
        if let Some(outcome) = outcome {
            drop(sender.send(outcome));
        } else {
            drop(sender);
        }
        ResponseBodySession {
            chunks,
            outcome: Some(outcome_receiver),
        }
    }

    let expected_metadata = endpoint_picker_metadata("10.128.0.8:8000");
    let rejection = ResponseBodyOutcome::Immediate {
        response: Box::new(ImmediateResponse {
            status: Some(HttpStatus { code: 429 }),
            body: "rate limited".to_owned(),
            ..Default::default()
        }),
        metadata: Some(expected_metadata.clone()),
    };
    let outcome = closed_session(Some(rejection))
        .finish(
            HttpBody {
                body: Bytes::new(),
                end_of_stream: true,
            },
            Duration::from_millis(1),
        )
        .await
        .expect("a stored EPP rejection should win over the closed queue");
    match outcome {
        ResponseBodyOutcome::Immediate { response, metadata } => {
            assert!(response.status.as_ref().is_some_and(|status| status.code == 429));
            assert_eq!(metadata, Some(expected_metadata));
        },
        ResponseBodyOutcome::Continue | ResponseBodyOutcome::Released | ResponseBodyOutcome::Error(_) => {
            panic!("a stored EPP rejection should win over the closed queue");
        },
    }

    let Err(error) = closed_session(None)
        .finish(
            HttpBody {
                body: Bytes::new(),
                end_of_stream: true,
            },
            Duration::from_millis(1),
        )
        .await
    else {
        panic!("a closed queue without an EPP outcome should remain an error");
    };
    assert!(error.to_string().contains("response-body session closed"));
}

#[tokio::test]
async fn response_body_session_prefers_epp_rejection_while_waiting_for_full_queue() {
    let (chunks, _receiver) = TokioMpsc::channel(1);
    chunks
        .try_send(HttpBody {
            body: Bytes::from_static(b"already queued"),
            end_of_stream: false,
        })
        .expect("fixture should fill the bounded queue");
    let (sender, outcome) = TokioOneshot::channel();
    let expected_metadata = endpoint_picker_metadata("10.128.0.8:8000");
    let rejection = ResponseBodyOutcome::Immediate {
        response: Box::new(ImmediateResponse {
            status: Some(HttpStatus { code: 429 }),
            body: "rate limited".to_owned(),
            ..Default::default()
        }),
        metadata: Some(expected_metadata.clone()),
    };
    let mut session = ResponseBodySession {
        chunks,
        outcome: Some(outcome),
    };
    // Publish only after the capacity wait has started, and require the wait
    // to end well before its own deadline.
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(20)).await;
        drop(sender.send(rejection));
    });

    let queue_deadline = Duration::from_secs(30);
    let enqueue = session.enqueue(
        HttpBody {
            body: Bytes::from_static(b"next chunk"),
            end_of_stream: false,
        },
        queue_deadline,
        "test queue timeout",
    );
    let outcome = tokio::time::timeout(Duration::from_secs(1), enqueue)
        .await
        .expect("an EPP rejection must wake the capacity wait before the queue deadline")
        .expect("an EPP rejection should win over full-queue backpressure")
        .expect("an EPP rejection should complete the session");
    match outcome {
        ResponseBodyOutcome::Immediate { response, metadata } => {
            assert!(response.status.as_ref().is_some_and(|status| status.code == 429));
            assert_eq!(metadata, Some(expected_metadata));
        },
        ResponseBodyOutcome::Continue | ResponseBodyOutcome::Released | ResponseBodyOutcome::Error(_) => {
            panic!("the EPP rejection must win over the full queue");
        },
    }
}

#[tokio::test]
async fn response_body_session_applies_bounded_backpressure_only_when_queue_is_full() {
    let (chunks, _receiver) = TokioMpsc::channel(1);
    let (_outcome_sender, outcome) = TokioOneshot::channel();
    let mut session = ResponseBodySession {
        chunks,
        outcome: Some(outcome),
    };
    let body = || HttpBody {
        body: Bytes::from_static(b"chunk"),
        end_of_stream: false,
    };

    assert!(matches!(
        session.report(body(), false, Duration::from_millis(10)).await,
        Ok(ResponseBodyOutcome::Continue)
    ));
    let Err(error) = session.report(body(), false, Duration::from_millis(10)).await else {
        panic!("a full response-body queue must apply bounded backpressure");
    };
    assert!(
        error.to_string().contains("message timeout queuing response body"),
        "full queue should time out instead of buffering without bound: {error}"
    );
}

#[tokio::test]
async fn response_body_session_releases_when_epp_closes_cleanly_during_response_reporting() {
    struct CloseAfterFirstResponseBody {
        first_body_seen: tokio::sync::mpsc::UnboundedSender<()>,
    }

    #[async_trait]
    impl ExternalProcessor for CloseAfterFirstResponseBody {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            let first_body_seen = self.first_body_seen.clone();
            tokio::spawn(async move {
                while let Ok(Some(request)) = stream.message().await {
                    let response = match request.request {
                        Some(processing_request::Request::RequestHeaders(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                                response: None,
                            })),
                            ..Default::default()
                        },
                        Some(processing_request::Request::RequestBody(HttpBody {
                            end_of_stream: true, ..
                        })) => {
                            use crate::proto::envoy::service::ext_proc::v3::{
                                BodyMutation, StreamedBodyResponse, body_mutation,
                            };
                            ProcessingResponse {
                                response: Some(processing_response::Response::RequestBody(BodyResponse {
                                    response: Some(CommonResponse {
                                        body_mutation: Some(BodyMutation {
                                            mutation: Some(body_mutation::Mutation::StreamedResponse(
                                                StreamedBodyResponse {
                                                    body: Vec::new(),
                                                    end_of_stream: true,
                                                },
                                            )),
                                        }),
                                        ..Default::default()
                                    }),
                                })),
                                ..Default::default()
                            }
                        },
                        Some(processing_request::Request::ResponseHeaders(_)) => ProcessingResponse {
                            response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                                response: None,
                            })),
                            ..Default::default()
                        },
                        Some(processing_request::Request::ResponseBody(_)) => {
                            let _ = first_body_seen.send(());
                            return;
                        },
                        _ => return,
                    };
                    if tx.send(Ok(response)).await.is_err() {
                        return;
                    }
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let (first_body_seen_tx, mut first_body_seen_rx) = tokio::sync::mpsc::unbounded_channel();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(CloseAfterFirstResponseBody {
        first_body_seen: first_body_seen_tx,
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let channel = connect_channel(addr).await;
    let mut exchange = ExtProcExchange::open(channel, &full_duplex_exchange_config());
    exchange.send(make_request_headers()).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::RequestHeaders { .. })
    ));
    exchange.send(make_request_body(b"request", true)).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::RequestBody { .. })
    ));
    exchange.send(make_response_headers()).await.unwrap();
    assert!(matches!(
        exchange.receive().await,
        Ok(ExchangeEvent::ResponseHeaders { .. })
    ));

    let timeout = Duration::from_millis(500);
    let mut session = ResponseBodySession::start(exchange, timeout);
    let first_outcome = session
        .report(
            HttpBody {
                body: Bytes::from_static(b"first"),
                end_of_stream: false,
            },
            false,
            timeout,
        )
        .await
        .expect("first response body event should be accepted");
    tokio::time::timeout(Duration::from_secs(1), first_body_seen_rx.recv())
        .await
        .expect("EPP should receive the first response body event")
        .expect("first response body notification should be sent");

    let outcome = match first_outcome {
        ResponseBodyOutcome::Continue => session
            .finish(
                HttpBody {
                    body: Bytes::new(),
                    end_of_stream: true,
                },
                timeout,
            )
            .await
            .expect("a clean EPP close should release response reporting"),
        outcome => outcome,
    };
    assert!(matches!(outcome, ResponseBodyOutcome::Released));
}

#[tokio::test]
async fn full_duplex_endpoint_picker_reuses_exchange_when_epp_replies_after_response_eos() {
    type ResponseBodyChunks = std::sync::Arc<tokio::sync::Mutex<Vec<(Vec<u8>, bool)>>>;

    struct FullDuplexResponseHeaderProcessor {
        streams: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        response_body_chunks: ResponseBodyChunks,
        served_endpoint: std::sync::Arc<tokio::sync::Mutex<Option<String>>>,
    }

    #[async_trait]
    impl ExternalProcessor for FullDuplexResponseHeaderProcessor {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            self.streams.fetch_add(1, std::sync::atomic::Ordering::SeqCst);

            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(8);
            let response_body_chunks = self.response_body_chunks.clone();
            let served_endpoint = self.served_endpoint.clone();

            tokio::spawn(async move {
                let first = stream.message().await.unwrap().unwrap();
                assert!(
                    matches!(first.request, Some(processing_request::Request::RequestHeaders(_))),
                    "first ext_proc message should be RequestHeaders"
                );

                loop {
                    let msg = stream.message().await.unwrap().unwrap();
                    if let Some(processing_request::Request::RequestBody(body)) = msg.request
                        && body.end_of_stream
                    {
                        break;
                    }
                }

                let header_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(
                        endpoint_picker_headers_response("10.128.0.8:8000"),
                    )),
                    dynamic_metadata: Some(endpoint_picker_metadata("10.128.0.8:8000")),
                    ..Default::default()
                };
                drop(tx.send(Ok(header_resp)).await);

                use crate::proto::envoy::service::ext_proc::v3::{
                    BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                };
                let body_resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: Some(CommonResponse {
                            body_mutation: Some(BodyMutation {
                                mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                                    body: Vec::new(),
                                    end_of_stream: true,
                                })),
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(body_resp)).await);

                let response_headers = stream.message().await.unwrap().unwrap();
                assert!(
                    matches!(
                        response_headers.request,
                        Some(processing_request::Request::ResponseHeaders(_))
                    ),
                    "response phase should send ResponseHeaders after request body drain"
                );
                *served_endpoint.lock().await = response_headers
                    .metadata_context
                    .as_ref()
                    .and_then(|metadata| metadata.filter_metadata.get(ENDPOINT_PICKER_METADATA_NAMESPACE))
                    .and_then(|namespace| namespace.fields.get(SERVED_ENDPOINT_METADATA_KEY))
                    .and_then(|value| match &value.kind {
                        Some(prost_wkt_types::value::Kind::StringValue(value)) => Some(value.clone()),
                        Some(_) | None => None,
                    });
                let response_resp = ProcessingResponse {
                    response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(response_resp)).await);

                while let Some(message) = stream.message().await.unwrap() {
                    if let Some(processing_request::Request::ResponseBody(body)) = message.request {
                        let end_of_stream = body.end_of_stream;
                        response_body_chunks
                            .lock()
                            .await
                            .push((body.body.to_vec(), end_of_stream));
                        if end_of_stream {
                            use crate::proto::envoy::service::ext_proc::v3::{
                                BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                            };
                            let response = ProcessingResponse {
                                response: Some(processing_response::Response::ResponseBody(BodyResponse {
                                    response: Some(CommonResponse {
                                        body_mutation: Some(BodyMutation {
                                            mutation: Some(body_mutation::Mutation::StreamedResponse(
                                                StreamedBodyResponse {
                                                    body: Vec::new(),
                                                    end_of_stream: true,
                                                },
                                            )),
                                        }),
                                        ..Default::default()
                                    }),
                                })),
                                ..Default::default()
                            };
                            drop(tx.send(Ok(response)).await);
                            break;
                        }
                    }
                }
            });

            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let streams = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let response_body_chunks = std::sync::Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let served_endpoint = std::sync::Arc::new(tokio::sync::Mutex::new(None));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(FullDuplexResponseHeaderProcessor {
        streams: std::sync::Arc::clone(&streams),
        response_body_chunks: response_body_chunks.clone(),
        served_endpoint: served_endpoint.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
endpoint_picker_protocol: true
message_timeout_ms: 5000
lifecycle_timeout_ms: 5000
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: send
  response_body_mode: full_duplex_streamed
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/fd-response-headers");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);
    ctx.upstream = Some(praxis_core::connectivity::Upstream {
        address: std::sync::Arc::from("10.128.0.9:8000"),
        authority: None,
        base_path: None,
        tls: None,
        connection: std::sync::Arc::new(praxis_core::connectivity::ConnectionOptions::default()),
    });

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "on_request should bootstrap full-duplex exchange"
    );

    let mut body = Some(Bytes::from_static(b"request chunk"));
    let action = filter.on_request_body(&mut ctx, &mut body, false).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "non-terminal request body chunk should be sent"
    );

    let mut eos_body = None;
    let action = filter.on_request_body(&mut ctx, &mut eos_body, true).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "request body EOS should drain request responses and keep exchange open"
    );
    assert!(
        ctx.get_filter_state::<ExtProcState>()
            .is_some_and(|state| state.request_phase_complete),
        "request drain should leave exchange state ready for response headers"
    );

    let mut resp = make_response();
    resp.headers.insert(CONTENT_LENGTH, "24".parse().unwrap());
    ctx.response_header = Some(&mut resp);
    let action = filter.on_response(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "response headers should be processed on the existing exchange"
    );
    assert_eq!(
        streams.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "full-duplex request and response headers should use one Process stream"
    );
    assert_eq!(
        ctx.response_header.as_ref().unwrap().headers.get(CONTENT_LENGTH),
        Some(&"24".parse().unwrap()),
        "response reporting must not alter response headers"
    );

    let mut first_response_chunk = Some(Bytes::from_static(b"first token"));
    let action = filter
        .on_response_body(&mut ctx, &mut first_response_chunk, false)
        .await
        .unwrap();
    assert!(matches!(action, FilterAction::Continue));
    assert_eq!(
        first_response_chunk,
        Some(Bytes::from_static(b"first token")),
        "response reporting must preserve the source chunk"
    );
    tokio::time::timeout(Duration::from_secs(1), async {
        while response_body_chunks.lock().await.is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("EPP must receive the first chunk before Praxis reports EOS");
    assert_eq!(
        *response_body_chunks.lock().await,
        vec![(b"first token".to_vec(), false)],
        "the first chunk must be reported on its own, not held until EOS"
    );
    let mut response_eos = Some(Bytes::from_static(b"second token"));
    let action = filter
        .on_response_body(&mut ctx, &mut response_eos, true)
        .await
        .unwrap();
    assert!(matches!(action, FilterAction::Continue));
    assert_eq!(
        response_eos,
        Some(Bytes::from_static(b"second token")),
        "response reporting must preserve the terminal source chunk"
    );

    assert_eq!(
        *served_endpoint.lock().await,
        Some("10.128.0.9:8000".to_owned()),
        "response headers must report the endpoint that actually served the request"
    );
    assert_eq!(
        *response_body_chunks.lock().await,
        vec![(b"first token".to_vec(), false), (b"second token".to_vec(), true)],
        "each response chunk, including EOS, must reach the EPP"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn endpoint_picker_allows_clean_close_after_request_processing() {
    struct RequestOnlyEndpointPicker {
        streams: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait]
    impl ExternalProcessor for RequestOnlyEndpointPicker {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            self.streams.fetch_add(1, std::sync::atomic::Ordering::SeqCst);

            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(2);
            tokio::spawn(async move {
                use crate::proto::envoy::service::ext_proc::v3::{BodyMutation, StreamedBodyResponse, body_mutation};

                let request_headers = stream.message().await.unwrap().unwrap();
                assert!(matches!(
                    request_headers.request,
                    Some(processing_request::Request::RequestHeaders(_))
                ));

                loop {
                    let message = stream.message().await.unwrap().unwrap();
                    if matches!(
                        message.request,
                        Some(processing_request::Request::RequestBody(HttpBody {
                            end_of_stream: true,
                            ..
                        }))
                    ) {
                        break;
                    }
                }

                tx.send(Ok(ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(
                        endpoint_picker_headers_response("10.128.0.8:8000"),
                    )),
                    dynamic_metadata: Some(endpoint_picker_metadata("10.128.0.8:8000")),
                    ..Default::default()
                }))
                .await
                .unwrap();
                tx.send(Ok(ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: Some(CommonResponse {
                            body_mutation: Some(BodyMutation {
                                mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                                    body: Vec::new(),
                                    end_of_stream: true,
                                })),
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                }))
                .await
                .unwrap();

                // Dropping the response sender ends the gRPC response stream
                // successfully. This processor selected an endpoint but does
                // not need response headers or response-body accounting.
            });

            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let streams = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(RequestOnlyEndpointPicker {
        streams: std::sync::Arc::clone(&streams),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
endpoint_picker_protocol: true
message_timeout_ms: 500
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: send
  response_body_mode: full_duplex_streamed
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/v1/messages/count_tokens");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);
    ctx.upstream = Some(praxis_core::connectivity::Upstream {
        address: std::sync::Arc::from("10.128.0.8:8000"),
        authority: None,
        base_path: None,
        tls: None,
        connection: std::sync::Arc::new(praxis_core::connectivity::ConnectionOptions::default()),
    });

    assert!(matches!(
        filter.on_request(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    let mut request_body = Some(Bytes::from_static(b"{}"));
    assert!(matches!(
        filter
            .on_request_body(&mut ctx, &mut request_body, false)
            .await
            .unwrap(),
        FilterAction::Continue
    ));
    let mut request_eos = None;
    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut request_eos, true).await.unwrap(),
        FilterAction::Continue
    ));

    let mut response = make_response();
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    assert!(
        ctx.get_filter_state::<ExtProcState>()
            .is_some_and(ExtProcState::is_released),
        "a clean EPP close after request processing should disable only response reporting"
    );

    let mut response_body = Some(Bytes::from_static(b"{\"input_tokens\": 12}"));
    assert!(matches!(
        filter
            .on_response_body(&mut ctx, &mut response_body, true)
            .await
            .unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(response_body, Some(Bytes::from_static(b"{\"input_tokens\": 12}")));
    assert!(
        ctx.get_filter_state::<ExtProcState>().is_none(),
        "the skipped response-reporting state should be released at EOS"
    );
    assert_eq!(streams.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn response_body_without_exchange_rejects_with_status_on_error() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
target: "http://127.0.0.1:50051"
endpoint_picker_protocol: true
status_on_error: 503
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: send
  response_body_mode: full_duplex_streamed
"#,
    )
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();
    let request = make_request(Method::POST, "/response-body-current-thread");
    let mut ctx = make_ctx(&request);
    let mut body = Some(Bytes::from_static(b"response"));

    let action = filter
        .on_response_body(&mut ctx, &mut body, true)
        .await
        .expect("missing exchange state should fail closed");

    assert!(
        matches!(action, FilterAction::Reject(Rejection { status: 503, .. })),
        "missing exchange state should use status_on_error, got {action:?}"
    );
}

#[tokio::test]
async fn endpoint_picker_response_header_timeout_rejects_with_status_on_error() {
    struct HangOnResponseHeaders {
        response_headers_received: std::sync::Mutex<Option<TokioOneshot::Sender<()>>>,
    }

    #[async_trait]
    impl ExternalProcessor for HangOnResponseHeaders {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            let response_headers_received = self
                .response_headers_received
                .lock()
                .expect("response-header signal lock")
                .take();

            tokio::spawn(async move {
                let _request_headers = stream.message().await.unwrap().unwrap();
                let _request_body = stream.message().await.unwrap().unwrap();
                let request_headers = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(
                        endpoint_picker_headers_response("10.128.0.8:8000"),
                    )),
                    dynamic_metadata: Some(endpoint_picker_metadata("10.128.0.8:8000")),
                    ..Default::default()
                };
                drop(tx.send(Ok(request_headers)).await);
                use crate::proto::envoy::service::ext_proc::v3::{
                    BodyMutation, CommonResponse, StreamedBodyResponse, body_mutation,
                };
                let request_body = ProcessingResponse {
                    response: Some(processing_response::Response::RequestBody(BodyResponse {
                        response: Some(CommonResponse {
                            body_mutation: Some(BodyMutation {
                                mutation: Some(body_mutation::Mutation::StreamedResponse(StreamedBodyResponse {
                                    body: Vec::new(),
                                    end_of_stream: true,
                                })),
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(request_body)).await);
                let Ok(Some(response_headers)) = stream.message().await else {
                    return;
                };
                if !matches!(
                    response_headers.request,
                    Some(processing_request::Request::ResponseHeaders(_))
                ) {
                    return;
                }
                if let Some(response_headers_received) = response_headers_received {
                    let _ = response_headers_received.send(());
                }
                // A full-duplex EPP exchange has no internal active-processing
                // deadline, so this verifies the filter's outer round-trip bound.
                futures::future::pending::<()>().await;
            });

            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let (response_headers_received_tx, response_headers_received_rx) = TokioOneshot::channel();
    let svc = ExternalProcessorServer::new(HangOnResponseHeaders {
        response_headers_received: std::sync::Mutex::new(Some(response_headers_received_tx)),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
endpoint_picker_protocol: true
message_timeout_ms: 100
status_on_error: 504
processing_mode:
  request_body_mode: full_duplex_streamed
  response_header_mode: send
  response_body_mode: full_duplex_streamed
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::POST, "/timeout-response");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);
    ctx.upstream = Some(praxis_core::connectivity::Upstream {
        address: std::sync::Arc::from("10.128.0.8:8000"),
        authority: None,
        base_path: None,
        tls: None,
        connection: std::sync::Arc::new(praxis_core::connectivity::ConnectionOptions::default()),
    });

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let mut request_eos = None;
    let action = filter.on_request_body(&mut ctx, &mut request_eos, true).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let mut resp = make_response();
    ctx.response_header = Some(&mut resp);

    let action = tokio::time::timeout(Duration::from_secs(1), filter.on_response(&mut ctx))
        .await
        .expect("response-header timeout test must fail rather than hang when the internal timeout regresses")
        .unwrap();

    tokio::time::timeout(Duration::from_secs(1), response_headers_received_rx)
        .await
        .expect("EPP mock must receive ResponseHeaders before the filter times out")
        .expect("EPP mock must signal the received ResponseHeaders");

    match &action {
        FilterAction::Reject(r) if r.status == 504 => {},
        other => panic!("response-header timeout should reject with 504, got {other:?}"),
    }
}

#[tokio::test]
async fn response_header_immediate_response_on_existing_exchange() {
    struct ImmediateOnResponseHeaders {
        streams: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait]
    impl ExternalProcessor for ImmediateOnResponseHeaders {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            self.streams.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);

            tokio::spawn(async move {
                let _headers = stream.message().await;
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);

                let _response_headers = stream.message().await;
                use crate::proto::envoy::service::common::v3::HttpStatus;
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::ImmediateResponse(ImmediateResponse {
                        status: Some(HttpStatus { code: 429 }),
                        body: "rate limited by processor".to_owned(),
                        ..Default::default()
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);
            });

            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let streams = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(ImmediateOnResponseHeaders {
        streams: std::sync::Arc::clone(&streams),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  response_header_mode: send
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/immediate-response-phase");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let mut resp = make_response();
    ctx.response_header = Some(&mut resp);

    let action = filter.on_response(&mut ctx).await.unwrap();
    match &action {
        FilterAction::Reject(r) if r.status == 429 => {},
        other => panic!("response-header ImmediateResponse should produce 429 rejection, got {other:?}"),
    }
    assert_eq!(
        streams.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "ImmediateResponse during response headers should use the same Process stream"
    );
}

#[tokio::test]
async fn response_header_dynamic_metadata_persisted() {
    struct MetadataOnResponseHeaders;

    #[async_trait]
    impl ExternalProcessor for MetadataOnResponseHeaders {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);

            tokio::spawn(async move {
                let _headers = stream.message().await;
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);

                let _response_headers = stream.message().await;
                let mut fields = HashMap::new();
                fields.insert(
                    "response_model".to_owned(),
                    prost_wkt_types::Value {
                        kind: Some(prost_wkt_types::value::Kind::StringValue("gpt-4o".to_owned())),
                    },
                );
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                        response: None,
                    })),
                    dynamic_metadata: Some(prost_wkt_types::Struct { fields }),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);
            });

            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let svc = ExternalProcessorServer::new(MetadataOnResponseHeaders);
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(svc)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 5000
processing_mode:
  response_header_mode: send
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/metadata-response");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let mut resp = make_response();
    ctx.response_header = Some(&mut resp);

    let action = filter.on_response(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "response header processing should continue, got {action:?}"
    );
    assert_eq!(
        ctx.get_structured_metadata("ext_proc", "response_model"),
        Some(&serde_json::json!("gpt-4o")),
        "response-phase dynamic metadata should be persisted to structured_metadata"
    );
}

#[tokio::test]
async fn header_only_request_trailing_drain_does_not_hang() {
    struct RespondThenHang;

    #[async_trait]
    impl ExternalProcessor for RespondThenHang {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let _headers = stream.message().await;
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: Some(CommonResponse {
                            header_mutation: Some(HeaderMutation {
                                set_headers: vec![make_appending_hvo("x-trailing-drain", "applied")],
                                remove_headers: vec![],
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);
                futures::future::pending::<()>().await;
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(ExternalProcessorServer::new(RespondThenHang))
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 100
deferred_close_timeout_ms: 100
processing_mode:
  response_header_mode: skip
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/trailing-drain");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let start = Instant::now();
    let action = filter.on_request(&mut ctx).await.unwrap();
    let elapsed = start.elapsed();

    assert!(matches!(action, FilterAction::Continue));
    assert!(
        elapsed < Duration::from_secs(5),
        "header-only request must not hang on trailing drain (took {elapsed:?})"
    );
    assert!(
        ctx.extra_request_headers.iter().any(|(n, _)| n == "x-trailing-drain"),
        "mutation from the response should still be applied"
    );
}

#[tokio::test]
async fn response_header_continue_trailing_drain_does_not_hang() {
    struct RespondBothThenHang;

    #[async_trait]
    impl ExternalProcessor for RespondBothThenHang {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let _headers = stream.message().await;
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);

                let _response_headers = stream.message().await;
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                        response: Some(CommonResponse {
                            header_mutation: Some(HeaderMutation {
                                set_headers: vec![make_appending_hvo("x-resp-drain", "applied")],
                                remove_headers: vec![],
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);
                futures::future::pending::<()>().await;
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(ExternalProcessorServer::new(RespondBothThenHang))
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 200
deferred_close_timeout_ms: 200
processing_mode:
  response_header_mode: send
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/resp-trailing-drain");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let mut resp = make_response();
    ctx.response_header = Some(&mut resp);

    let start = Instant::now();
    let action = filter.on_response(&mut ctx).await.unwrap();
    let elapsed = start.elapsed();

    assert!(matches!(action, FilterAction::Continue));
    assert!(
        elapsed < Duration::from_secs(5),
        "response-header Continue must not hang on trailing drain (took {elapsed:?})"
    );
    assert!(ctx.response_headers_modified, "response mutation should be applied");
}

#[tokio::test]
async fn response_header_immediate_does_not_hang_on_trailing_drain() {
    struct ImmediateThenHang;

    #[async_trait]
    impl ExternalProcessor for ImmediateThenHang {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let _headers = stream.message().await;
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);

                let _response_headers = stream.message().await;
                use crate::proto::envoy::service::common::v3::HttpStatus;
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::ImmediateResponse(ImmediateResponse {
                        status: Some(HttpStatus { code: 503 }),
                        body: "rejected during response".to_owned(),
                        ..Default::default()
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);
                futures::future::pending::<()>().await;
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(ExternalProcessorServer::new(ImmediateThenHang))
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 200
deferred_close_timeout_ms: 200
processing_mode:
  response_header_mode: send
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/imm-trailing-drain");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let mut resp = make_response();
    ctx.response_header = Some(&mut resp);

    let start = Instant::now();
    let action = filter.on_response(&mut ctx).await.unwrap();
    let elapsed = start.elapsed();

    match &action {
        FilterAction::Reject(r) if r.status == 503 => {},
        other => panic!("response-header ImmediateResponse should produce 503, got {other:?}"),
    }
    assert!(
        elapsed < Duration::from_secs(5),
        "ImmediateResponse must not hang on trailing drain (took {elapsed:?})"
    );
}

#[tokio::test]
async fn response_header_mode_send_without_state_rejects() {
    let (addr, _guard) = start_mock_processor(MockBehavior::AddHeader {
        name: "x-req".to_owned(),
        value: "ok".to_owned(),
    })
    .await;

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 200
status_on_error: 502
processing_mode:
  response_header_mode: send
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/missing-state");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    // Skip on_request so no ExtProcState is stored
    let mut resp = make_response();
    ctx.response_header = Some(&mut resp);

    let action = filter.on_response(&mut ctx).await.unwrap();
    match &action {
        FilterAction::Reject(r) if r.status == 502 => {},
        other => panic!("missing state should reject with status_on_error 502, got {other:?}"),
    }
}

#[tokio::test]
async fn response_header_override_timeout_respected() {
    struct OverrideThenDelayedResponse;

    #[async_trait]
    impl ExternalProcessor for OverrideThenDelayedResponse {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                let _headers = stream.message().await;
                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::RequestHeaders(HeadersResponse {
                        response: None,
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);

                let _response_headers = stream.message().await;
                // Send override extending timeout to 2s.
                let override_resp = ProcessingResponse {
                    override_message_timeout: Some(prost_types::Duration { seconds: 2, nanos: 0 }),
                    ..Default::default()
                };
                drop(tx.send(Ok(override_resp)).await);

                // Delay past original message_timeout (200ms) but within override (2s).
                tokio::time::sleep(Duration::from_millis(400)).await;

                let resp = ProcessingResponse {
                    response: Some(processing_response::Response::ResponseHeaders(HeadersResponse {
                        response: Some(CommonResponse {
                            header_mutation: Some(HeaderMutation {
                                set_headers: vec![make_appending_hvo("x-override-worked", "yes")],
                                remove_headers: vec![],
                            }),
                            ..Default::default()
                        }),
                    })),
                    ..Default::default()
                };
                drop(tx.send(Ok(resp)).await);
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(ExternalProcessorServer::new(OverrideThenDelayedResponse))
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;
    let _guard = MockServerGuard {
        shutdown: Some(shutdown_tx),
    };

    let yaml: serde_yaml::Value = serde_yaml::from_str(&format!(
        r#"
target: "http://{addr}"
message_timeout_ms: 200
max_message_timeout_ms: 5000
deferred_close_timeout_ms: 200
processing_mode:
  response_header_mode: send
"#,
    ))
    .unwrap();
    let filter = ExtProcFilter::from_config(&yaml).unwrap();

    let req = make_request(Method::GET, "/override-timeout");
    let mut ctx = make_ctx(&req);
    ctx.current_filter_id = Some(42);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(matches!(action, FilterAction::Continue));

    let mut resp = make_response();
    ctx.response_header = Some(&mut resp);

    let action = filter.on_response(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "response headers should succeed via timeout override, got {action:?}"
    );
    assert_eq!(
        ctx.response_header
            .as_ref()
            .unwrap()
            .headers
            .get("x-override-worked")
            .unwrap(),
        "yes",
        "response mutation from delayed-but-overridden response should be applied"
    );
}

#[tokio::test]
async fn open_with_request_headers_rejects_non_full_duplex() {
    let channel = Channel::from_static("http://[::1]:1").connect_lazy();
    let config = default_exchange_config();
    match ExtProcExchange::open_with_request_headers(channel, &config, make_request_headers()) {
        Err(ExchangeError::OrderingViolation(msg)) => {
            assert!(msg.contains("full-duplex"), "should mention full-duplex: {msg}");
        },
        Err(other) => panic!("expected OrderingViolation, got: {other:?}"),
        Ok(_) => panic!("expected error for non-full-duplex preload"),
    }
}

#[tokio::test]
async fn open_with_request_headers_envelope_contains_protocol_config() {
    use crate::proto::envoy::service::ext_proc::v3::HttpBody;

    struct PreloadedConfigRecorder {
        configs: std::sync::Arc<tokio::sync::Mutex<Vec<Option<ProtocolConfiguration>>>>,
    }

    #[async_trait]
    impl ExternalProcessor for PreloadedConfigRecorder {
        type ProcessStream = Pin<Box<dyn Stream<Item = Result<ProcessingResponse, tonic::Status>> + Send>>;

        async fn process(
            &self,
            request: tonic::Request<tonic::Streaming<ProcessingRequest>>,
        ) -> Result<tonic::Response<Self::ProcessStream>, tonic::Status> {
            let mut stream = request.into_inner();
            let configs = self.configs.clone();
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            tokio::spawn(async move {
                while let Ok(Some(msg)) = stream.message().await {
                    configs.lock().await.push(msg.protocol_config);
                    let response = build_noop_response(&msg);
                    drop(tx.send(Ok(response)).await);
                }
            });
            Ok(tonic::Response::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )))
        }
    }

    let configs = std::sync::Arc::new(tokio::sync::Mutex::new(Vec::new()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let service = ExternalProcessorServer::new(PreloadedConfigRecorder {
        configs: configs.clone(),
    });
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            })
            .await
            .unwrap();
    });
    wait_for_server(addr).await;

    let channel = connect_channel(addr).await;
    let config = full_duplex_exchange_config();
    let mut exchange = ExtProcExchange::open_with_request_headers(channel, &config, make_request_headers()).unwrap();

    exchange
        .send(processing_request::Request::RequestBody(HttpBody {
            body: Bytes::new(),
            end_of_stream: true,
        }))
        .await
        .unwrap();

    assert!(matches!(
        exchange.receive().await.unwrap(),
        ExchangeEvent::RequestHeaders { .. }
    ));
    assert!(matches!(
        exchange.receive().await.unwrap(),
        ExchangeEvent::RequestBody { .. }
    ));

    let configs = configs.lock().await;
    assert_eq!(
        configs.len(),
        2,
        "processor should receive preloaded headers and one body message"
    );
    let first = configs[0]
        .as_ref()
        .expect("preloaded RequestHeaders envelope must include ProtocolConfiguration");
    assert_eq!(
        first.request_body_mode,
        ProtoBodySendMode::FullDuplexStreamed as i32,
        "preloaded protocol config must advertise full-duplex request body mode"
    );
    assert_eq!(
        first.response_body_mode,
        ProtoBodySendMode::FullDuplexStreamed as i32,
        "preloaded protocol config must preserve response body mode"
    );
    assert!(
        !first.send_body_without_waiting_for_header_response,
        "preloaded protocol config must preserve the explicit false setting"
    );
    assert!(
        configs[1].is_none(),
        "body message after preloaded headers must omit ProtocolConfiguration"
    );

    drop(exchange);
    let _ = shutdown_tx.send(());
}

// =============================================================================
// Host mutation protection tests
// =============================================================================

#[test]
fn host_set_mutation_is_skipped() {
    use crate::proto::envoy::service::{
        common::v3::{HeaderValue, HeaderValueOption},
        ext_proc::v3::HeaderMutation,
    };

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let mutation = HeaderMutation {
        set_headers: vec![HeaderValueOption {
            header: Some(HeaderValue {
                key: "Host".to_owned(),
                raw_value: b"evil.example.com".to_vec(),
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    };
    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert!(
        ctx.extra_request_headers.is_empty(),
        "Host set must not enter extra_request_headers"
    );
    assert!(
        ctx.request_headers_to_set.is_empty(),
        "Host set must not enter request_headers_to_set"
    );
    assert!(
        ctx.pre_read_mutations.is_empty(),
        "Host set must not enter pre_read_mutations"
    );
}

#[test]
fn host_remove_mutation_is_skipped() {
    use crate::proto::envoy::service::ext_proc::v3::HeaderMutation;

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let mutation = HeaderMutation {
        remove_headers: vec!["host".to_owned()],
        ..Default::default()
    };
    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert!(
        ctx.request_headers_to_remove.is_empty(),
        "Host remove must not enter request_headers_to_remove"
    );
    assert!(
        ctx.pre_read_mutations.is_empty(),
        "Host remove must not enter pre_read_mutations"
    );
}

#[test]
fn host_case_insensitive_protection() {
    use crate::proto::envoy::service::{
        common::v3::{HeaderValue, HeaderValueOption},
        ext_proc::v3::HeaderMutation,
    };

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let mutation = HeaderMutation {
        set_headers: vec![HeaderValueOption {
            header: Some(HeaderValue {
                key: "HOST".to_owned(),
                raw_value: b"upper.example.com".to_vec(),
                ..Default::default()
            }),
            ..Default::default()
        }],
        remove_headers: vec!["hOsT".to_owned()],
    };
    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert!(ctx.extra_request_headers.is_empty());
    assert!(ctx.request_headers_to_set.is_empty());
    assert!(ctx.request_headers_to_remove.is_empty());
    assert!(ctx.pre_read_mutations.is_empty());
}

#[test]
fn host_protection_does_not_block_ordinary_headers() {
    use crate::proto::envoy::service::{
        common::v3::{HeaderValue, HeaderValueOption},
        ext_proc::v3::HeaderMutation,
    };

    let req = make_request(Method::GET, "/");
    let mut ctx = make_ctx(&req);

    let mutation = HeaderMutation {
        set_headers: vec![
            HeaderValueOption {
                header: Some(HeaderValue {
                    key: "Host".to_owned(),
                    raw_value: b"skipped.example.com".to_vec(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            HeaderValueOption {
                header: Some(HeaderValue {
                    key: "x-gateway-destination-endpoint".to_owned(),
                    raw_value: b"10.0.0.1:8080".to_vec(),
                    ..Default::default()
                }),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    mutations::apply_request_header_mutation(&mutation, &mut ctx);

    assert!(
        ctx.request_headers_to_set
            .iter()
            .any(|(n, _)| n == "x-gateway-destination-endpoint"),
        "ordinary header must still be applied"
    );
    assert!(
        !ctx.request_headers_to_set.iter().any(|(n, _)| n == "host"),
        "Host must not be set by the processor"
    );
    assert_eq!(
        ctx.pre_read_mutations.len(),
        1,
        "only the non-Host mutation should be in pre_read"
    );
}

// -----------------------------------------------------------------------------
// Response headers: repeated fields echoed by llm-d
// -----------------------------------------------------------------------------

/// Apply `mutation` to a response carrying two distinct cookies and return
/// the `Set-Cookie` and `X-Picker` fields left on it, in order.
fn cookie_fields_after(mutation: &HeaderMutation, echo: mutations::ResponseEcho) -> Vec<String> {
    let req = make_request(Method::GET, "/");
    let mut resp = make_response();
    resp.headers.append("set-cookie", "first=one; Path=/".parse().unwrap());
    resp.headers.append("set-cookie", "second=two; Path=/".parse().unwrap());
    let mut ctx = make_ctx(&req);
    ctx.response_header = Some(&mut resp);

    mutations::apply_response_header_mutation(mutation, &mut ctx, echo);

    let resp = ctx.response_header.unwrap();
    ["set-cookie", "x-picker"]
        .into_iter()
        .flat_map(|name| {
            resp.headers
                .get_all(name)
                .iter()
                .map(move |value| format!("{name}: {}", value.to_str().unwrap()))
        })
        .collect()
}

#[test]
fn response_header_mutations_keep_only_the_implicit_endpoint_picker_echo() {
    use mutations::ResponseEcho::{KeepRepeatedField, Overwrite};

    use crate::proto::envoy::service::common::v3::header_value_option::HeaderAppendAction;

    const FIRST: &str = "first=one; Path=/";
    const SECOND: &str = "second=two; Path=/";
    let overwrite = HeaderAppendAction::OverwriteIfExistsOrAdd as i32;
    let set = |hvo| HeaderMutation {
        set_headers: vec![hvo],
        remove_headers: vec![],
    };
    let cookie = |value: &str| format!("set-cookie: {value}");
    let cases = [
        (
            "implicit echo of the last value",
            KeepRepeatedField,
            set(make_hvo("set-cookie", SECOND)),
            vec![cookie(FIRST), cookie(SECOND)],
        ),
        (
            "explicit OVERWRITE_IF_EXISTS_OR_ADD",
            KeepRepeatedField,
            set(make_hvo_with_append("set-cookie", FIRST, overwrite, None)),
            vec![cookie(FIRST)],
        ),
        (
            "explicit overwrite with the last value",
            KeepRepeatedField,
            set(make_hvo_with_append("set-cookie", SECOND, overwrite, None)),
            vec![cookie(SECOND)],
        ),
        (
            "deprecated append: false",
            KeepRepeatedField,
            set(make_hvo_with_append("set-cookie", FIRST, 0, Some(false))),
            vec![cookie(FIRST)],
        ),
        (
            "implicit value that is not the last",
            KeepRepeatedField,
            set(make_hvo("set-cookie", FIRST)),
            vec![cookie(FIRST)],
        ),
        (
            "explicit append",
            KeepRepeatedField,
            set(make_hvo_with_append("set-cookie", "third=three", 0, Some(true))),
            vec![cookie(FIRST), cookie(SECOND), cookie("third=three")],
        ),
        (
            "implicit overwrite with a new value",
            KeepRepeatedField,
            set(make_hvo("set-cookie", "third=three")),
            vec![cookie("third=three")],
        ),
        (
            "removal",
            KeepRepeatedField,
            HeaderMutation {
                set_headers: vec![],
                remove_headers: vec!["set-cookie".to_owned()],
            },
            vec![],
        ),
        (
            "new picker-plugin header",
            KeepRepeatedField,
            set(make_hvo("x-picker", "scored")),
            vec![cookie(FIRST), cookie(SECOND), "x-picker: scored".to_owned()],
        ),
        (
            "general ext_proc implicit overwrite",
            Overwrite,
            set(make_hvo("set-cookie", SECOND)),
            vec![cookie(SECOND)],
        ),
        (
            "general ext_proc explicit overwrite",
            Overwrite,
            set(make_hvo_with_append("set-cookie", FIRST, overwrite, None)),
            vec![cookie(FIRST)],
        ),
    ];
    for (name, echo, mutation, expected) in cases {
        assert_eq!(cookie_fields_after(&mutation, echo), expected, "{name}");
    }
}

// -----------------------------------------------------------------------------
// Response body: bodyless framing and buffered reporting
// -----------------------------------------------------------------------------

#[test]
fn content_length_zero_in_any_valid_spelling_declares_an_empty_body() {
    for (value, empty) in [("0", true), ("00", true), ("0, 0", true), ("10", false), ("", false)] {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_LENGTH, value.parse().unwrap());
        assert_eq!(
            declares_empty_body(&headers),
            empty,
            "Content-Length {value:?} misjudged"
        );
    }
    assert!(
        !declares_empty_body(&HeaderMap::new()),
        "a response with no Content-Length does not declare its length"
    );
}

/// Build a state that already reported `reported` response bytes to EPP.
fn state_with_reported_bytes(reported: usize) -> ExtProcState {
    ExtProcState {
        exchange_owner: ExchangeOwner::Released,
        headers_sent: true,
        request_phase_complete: true,
        body_replacement: None,
        response_bytes_reported: reported,
    }
}

#[test]
fn buffered_response_end_reports_only_worker_bytes_not_yet_seen() {
    let worker = Bytes::from_static(b"first second");

    assert_eq!(
        state_with_reported_bytes(6).unreported_worker_bytes(&worker, 12),
        "second",
        "bytes that arrived with end of stream are still owed"
    );
    assert_eq!(
        state_with_reported_bytes(12).unreported_worker_bytes(&worker, 12),
        "",
        "a fully reported body owes nothing"
    );
}

#[test]
fn buffered_response_end_never_reports_a_rewritten_buffer() {
    let rewritten = Bytes::from_static(b"a longer translated body");

    assert_eq!(
        state_with_reported_bytes(12).unreported_worker_bytes(&rewritten, 12),
        "",
        "a rewrite after full reporting must add nothing"
    );
    assert_eq!(
        state_with_reported_bytes(6).unreported_worker_bytes(&rewritten, 12),
        "",
        "a rewritten buffer no longer holds the worker's remaining bytes"
    );
}
