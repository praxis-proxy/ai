// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! A separate binary for the process-wide OpenTelemetry tracing subscriber.

#![expect(
    clippy::expect_used,
    clippy::tests_outside_test_module,
    reason = "the isolated test process fails immediately on incomplete collector evidence"
)]

use std::{
    collections::HashMap,
    sync::{Arc, mpsc},
};

use bytes::Bytes;
use opentelemetry_proto::tonic::{
    collector::trace::v1::{
        ExportTraceServiceRequest, ExportTraceServiceResponse,
        trace_service_server::{TraceService, TraceServiceServer},
    },
    common::v1::{KeyValue, any_value::Value},
    trace::v1::{Span, span::SpanKind},
};
use praxis_ai_filters::inference::complexity_policy::{
    ClassifierRevision, ComplexityEvidence, RankedComplexity, RankedEvidence,
};
use praxis_core::config::Config;
use praxis_filter::{
    BodyAccess, BodyMode, BodyRequirement, FilterAction, FilterError, FilterFactory, HttpFilter, HttpFilterContext,
};
use praxis_test_utils::{
    StatefulCapturingBackend, bind_unique_port, example_config_path, free_port, http_get, http_send,
    load_example_config, parse_body, parse_status, start_proxy_with_registry, wait_for_tcp,
};

/// Request correlation value expected on routing events and the access log.
const REQUEST_ID: &str = "semantic-otel-request";
/// Trace ID supplied by the incoming W3C header.
const TRACE_ID: &str = "4bf92f3577b34da6a3ce929d0e0e4736";
/// Identifies the separate request that uses the default access-log fields.
const PRIVACY_REQUEST_ID: &str = "semantic-otel-privacy";
/// Trace ID of the privacy request.
const PRIVACY_TRACE_ID: &str = "4bf92f3577b34da6a3ce929d0e0e4739";
/// A distinctive prompt excerpt that must stay out of logs and traces.
const PRIVACY_MARKER: &str = "otel8f42b7";
/// Model revision bound to the one qualified ModelCar in the producer.
const REVISION: &str = "c5f55ef419d268ba843c544dc00988d1e9878044";
/// Content digest of the verified ModelCar.
const ARTIFACT_DIGEST: &str = "blake3:d6a7f9582d3af81a88673f53c9512427c6d13c35f9fc93ec574840d4841cf995";
/// Taxonomy expected from the pinned ModelCar.
const TAXONOMY: &str = "scr-default-anchors-v1";

/// Loopback OTLP receiver that passes decoded data to the test.
struct Collector(mpsc::Sender<ExportTraceServiceRequest>);

#[tonic::async_trait]
impl TraceService for Collector {
    async fn export(
        &self,
        request: tonic::Request<ExportTraceServiceRequest>,
    ) -> Result<tonic::Response<ExportTraceServiceResponse>, tonic::Status> {
        self.0
            .send(request.into_inner())
            .map_err(|_| tonic::Status::unavailable("test collector closed"))?;
        Ok(tonic::Response::new(ExportTraceServiceResponse {
            partial_success: None,
        }))
    }
}

/// Supplies controlled complexity evidence before the real model-selection filter.
struct EvidenceFixture;

#[async_trait::async_trait]
impl HttpFilter for EvidenceFixture {
    fn name(&self) -> &'static str {
        "semantic_otel_evidence_fixture"
    }

    async fn on_request(&self, _: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(BodyRequirement::Required)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer { max_bytes: None }
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        _: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }
        let evidence = RankedEvidence::new(
            ClassifierRevision {
                classifier_id: "fixture-complexity".into(),
                model_revision: "fixture-model-1".into(),
                tokenizer_revision: "fixture-tokenizer-1".into(),
                taxonomy_revision: "fixture-taxonomy-1".into(),
                score_semantics: "fixture-raw-score-v1".into(),
            },
            Box::new([
                RankedComplexity {
                    label: "SIMPLE".into(),
                    score: 0.9,
                },
                RankedComplexity {
                    label: "COMPLEX".into(),
                    score: 0.1,
                },
            ]),
        )
        .expect("valid controlled classification evidence");
        ctx.extensions.insert(ComplexityEvidence::Classified(evidence));
        Ok(FilterAction::Continue)
    }
}

/// Keep the collector runtime alive until the gateway exporter has flushed.
fn start_collector() -> (tokio::runtime::Runtime, u16, mpsc::Receiver<ExportTraceServiceRequest>) {
    let runtime = tokio::runtime::Runtime::new().expect("collector runtime");
    let (listener, port) = bind_unique_port();
    listener.set_nonblocking(true).expect("nonblocking collector");
    let (send, receive) = mpsc::channel();
    let incoming = {
        let _enter = runtime.enter();
        let listener = tokio::net::TcpListener::from_std(listener).expect("collector listener");
        tonic::transport::server::TcpIncoming::from(listener)
    };
    runtime.spawn(async move {
        tonic::transport::Server::builder()
            .add_service(TraceServiceServer::new(Collector(send)))
            .serve_with_incoming(incoming)
            .await
            .expect("serve collector");
    });
    (runtime, port, receive)
}

/// Check trace ID, request ID, event ordering, and privacy across a real export.
#[test]
#[cfg_attr(
    feature = "llmd-semantic-classifier",
    ignore = "requires the verified pinned ModelCar"
)]
#[expect(
    clippy::too_many_lines,
    reason = "keep the proxy and exporter lifecycle visible in the test"
)]
fn semantic_routing_events_match_the_trace_in_access_logs() {
    let (_runtime, port, receive) = start_collector();
    let small = StatefulCapturingBackend::new(vec![(200, "small".into()); 2]).start_with_shutdown();
    let reasoning = StatefulCapturingBackend::new(vec![(200, "reasoning".into()); 2]).start_with_shutdown();
    let dir = tempfile::tempdir().expect("test log directory");
    let log_path = dir.path().join("access.ndjson");
    let default_log_path = dir.path().join("default-access.ndjson");
    let model = cfg!(feature = "llmd-semantic-classifier")
        .then(|| std::env::var("EMBEDDED_CLASSIFIER_MODEL_DIR").expect("verified pinned ModelCar"));
    let metrics = format!("127.0.0.1:{}", free_port());
    let config = telemetry_config(
        [small.port(), reasoning.port()],
        port,
        [&log_path, &default_log_path],
        model.as_deref(),
        &metrics,
    );
    let tracing = praxis_ai::init_tracing(&config).expect("start OTLP export");
    let mut registry = praxis_ai::build_full_registry(&praxis_test_utils::test_subrequest_client());
    if model.is_none() {
        registry
            .register(
                "semantic_otel_evidence_fixture",
                FilterFactory::Http(Arc::new(|_| Ok(Box::new(EvidenceFixture)))),
            )
            .expect("register evidence fixture");
    }
    let mut proxy = start_proxy_with_registry(&config, &registry);
    let cases = test_cases(model.is_some());
    for case in &cases {
        let response = send_prompt(proxy.addr(), case.request_id, case.trace_id, &case.prompt);
        assert_eq!(parse_status(&response), case.status, "{response}");
        if let Some(pool) = case.pool {
            assert_eq!(parse_body(&response), pool, "upstream response");
        }
    }
    if model.is_some() {
        assert_native_metrics(&metrics);
    }
    let prompt = format!(
        "{PRIVACY_MARKER}. What is the capital of France? {}",
        "Please respond with the city name in plain text. ".repeat(8)
    );
    let response = send_prompt(proxy.addr(), PRIVACY_REQUEST_ID, PRIVACY_TRACE_ID, &prompt);
    assert_eq!(parse_status(&response), 200, "{response}");
    proxy.shutdown().expect("flush access log and close request spans");
    drop(tracing);

    let log = std::fs::read_to_string(log_path).expect("access log contents");
    let exported = receive.try_iter().collect::<Vec<_>>();
    let exported_text = format!("{exported:?}");
    let records: Vec<serde_json::Value> = log
        .lines()
        .map(|line| serde_json::from_str(line).expect("access log record"))
        .collect();
    assert_eq!(records.len(), cases.len(), "each request must reach the access log");
    for (case, record) in cases.iter().zip(records) {
        let prompt = case.prompt.trim_end();
        assert!(!log.contains(prompt), "routing case prompt found in access log");
        assert!(
            !exported_text.contains(prompt),
            "routing case prompt found in decoded OTLP export"
        );
        assert_eq!(record["trace_id"], case.trace_id, "{record}");
        assert_eq!(record["request_id"], case.request_id, "{record}");
        assert_exported_routing(&exported, case, model.is_some());
    }
    assert_prompt_privacy(&default_log_path, &exported, &exported_text, model.is_some());
}

/// Send a traceable chat request through the real listener.
fn send_prompt(address: &str, request_id: &str, trace_id: &str, prompt: &str) -> String {
    let body = serde_json::json!({"messages": [{"role": "user", "content": prompt}]}).to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Request-ID: {request_id}\r\nTraceparent: 00-{trace_id}-00f067aa0ba902b7-01\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len(),
    );
    http_send(address, &request)
}

/// Check the dedicated request was logged and exported without a prompt excerpt.
fn assert_prompt_privacy(
    log_path: &std::path::Path,
    exported: &[ExportTraceServiceRequest],
    exported_text: &str,
    native: bool,
) {
    let log = std::fs::read_to_string(log_path).expect("default access log contents");
    let record: serde_json::Value = serde_json::from_str(&log).expect("one default access log record");
    assert_eq!(record["request_id"], PRIVACY_REQUEST_ID);
    assert_eq!(record["status"], "200");
    let request_bytes = record["request_body_bytes"]
        .as_str()
        .and_then(|bytes| bytes.parse::<u64>().ok());
    assert!(request_bytes.is_some_and(|bytes| bytes > 300));
    let spans = trace_spans(exported, PRIVACY_TRACE_ID);
    assert!(spans.iter().any(|span| span.kind == i32::from(SpanKind::Server)));
    if native {
        assert!(spans.iter().any(
            |span| span.name == "semantic_classify" && attribute(&span.attributes, "outcome") == Some("classified")
        ));
    }
    assert!(
        !log.contains(PRIVACY_MARKER),
        "prompt excerpt found in default access log"
    );
    assert!(
        !exported_text.contains(PRIVACY_MARKER),
        "prompt excerpt found in decoded OTLP export"
    );
}

/// One independently traceable request and its expected joined result.
struct Case {
    /// Caller-supplied ID for the gateway access-log assertion.
    request_id: &'static str,
    /// Independent W3C trace for each scenario.
    trace_id: &'static str,
    /// Prompt used to exercise routing.
    prompt: String,
    /// HTTP result after policy.
    status: u16,
    /// Expected label when the classifier supplies a ranking.
    label: Option<&'static str>,
    /// Effective public model and pool are absent for rejection.
    model: Option<&'static str>,
    /// Mock worker pool selected by real routing.
    pool: Option<&'static str>,
}

/// Use stable upstream fixture prompts when testing the pinned model.
#[expect(clippy::too_many_lines, reason = "keep the three expected request results together")]
fn test_cases(native: bool) -> Vec<Case> {
    let simple = Case {
        request_id: REQUEST_ID,
        trace_id: TRACE_ID,
        prompt: if native {
            "What is the capital of France?"
        } else {
            "Controlled-evidence routing fixture"
        }
        .into(),
        status: 200,
        label: Some("SIMPLE"),
        model: Some("small-model"),
        pool: Some("small"),
    };
    if !native {
        return vec![simple];
    }
    vec![
        simple,
        Case {
            request_id: REQUEST_ID,
            trace_id: "4bf92f3577b34da6a3ce929d0e0e4737",
            prompt:
                "Prove by mathematical induction that the sum of the first n odd positive integers equals n squared."
                    .into(),
            status: 200,
            label: Some("REASONING"),
            model: Some("reasoning-model"),
            pool: Some("reasoning"),
        },
        Case {
            request_id: "semantic-otel-input-limit",
            trace_id: "4bf92f3577b34da6a3ce929d0e0e4738",
            prompt: "hello ".repeat(400),
            status: 503,
            label: None,
            model: None,
            pool: None,
        },
    ]
}

/// Scrape the existing bounded classifier metrics after serving real requests.
fn assert_native_metrics(address: &str) {
    wait_for_tcp(address);
    let (status, metrics) = http_get(address, "/metrics", None);
    assert_eq!(status, 200, "classifier metrics endpoint");
    let sample = |name: &str, labels: &[&str], value: &str| {
        assert_eq!(metric_sample(&metrics, name, labels), Some(value), "{name} {labels:?}");
    };
    sample("praxis_ai_classifier_model_info{", &[REVISION, TAXONOMY], "1");
    sample("praxis_ai_classifier_outcomes_total{", &["outcome=\"classified\""], "2");
    sample(
        "praxis_ai_classifier_outcomes_total{",
        &["outcome=\"input_limit\""],
        "1",
    );
    sample("praxis_ai_classifier_seconds_count{", &["outcome=\"classified\""], "2");
    assert_dashboard_metrics(&metrics);
}

/// Verify the real scrape provides the dashboard's summary and policy series.
fn assert_dashboard_metrics(metrics: &str) {
    let p95 = metric_sample(
        metrics,
        "praxis_ai_classifier_seconds{",
        &["outcome=\"classified\"", "quantile=\"0.95\""],
    )
    .and_then(|sample| sample.parse::<f64>().ok());
    assert!(p95.is_some_and(|seconds| seconds.is_finite() && seconds >= 0.0));
    for (label, outcome, reason) in [
        ("SIMPLE", "ok", "none"),
        ("REASONING", "ok", "none"),
        ("none", "failed", "abstain"),
    ] {
        assert_eq!(
            metric_sample(
                metrics,
                "praxis_ai_complexity_policy_decisions_total{",
                &[
                    &format!("complexity_label=\"{label}\""),
                    &format!("outcome=\"{outcome}\""),
                    &format!("degrade_reason=\"{reason}\""),
                ],
            ),
            Some("1"),
            "{label} {outcome}"
        );
    }
}

/// Read the value of a Prometheus sample with the required labels.
fn metric_sample<'a>(metrics: &'a str, name: &str, labels: &[&str]) -> Option<&'a str> {
    metrics
        .lines()
        .find(|line| line.starts_with(name) && labels.iter().all(|label| line.contains(label)))
        .and_then(|line| line.split_whitespace().nth(1))
}

/// Locate the spans exported under the caller's trace ID.
fn trace_spans<'a>(exported: &'a [ExportTraceServiceRequest], trace_id: &str) -> Vec<&'a Span> {
    exported
        .iter()
        .flat_map(|request| &request.resource_spans)
        .flat_map(|resource| &resource.scope_spans)
        .flat_map(|scope| &scope.spans)
        .filter(|span| {
            span.trace_id
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
                == trace_id
        })
        .collect()
}

#[expect(
    clippy::too_many_lines,
    reason = "validate the same captured trace and both routing events together"
)]
/// Find both routing events on the incoming request's exported trace.
fn assert_exported_routing(exported: &[ExportTraceServiceRequest], case: &Case, native: bool) {
    let spans = trace_spans(exported, case.trace_id);
    assert!(
        spans.iter().any(|span| span.kind == i32::from(SpanKind::Server)),
        "missing gateway span"
    );
    let events = spans.iter().flat_map(|span| &span.events).collect::<Vec<_>>();
    let find_event = |message: &str| {
        events
            .iter()
            .find(|event| event.name == message || attribute(&event.attributes, "message") == Some(message))
            .expect("routing event on the exported gateway trace")
    };
    let classify = if native {
        Some(assert_classification(&spans, case))
    } else {
        assert!(
            spans.iter().all(|span| span.name != "semantic_classify"),
            "inactive classifier emitted a span"
        );
        None
    };
    if case.model.is_none() {
        assert!(
            !events.iter().any(|event| event.name == "semantic model stamped"
                || event.name == "semantic pool selected"
                || matches!(
                    attribute(&event.attributes, "message"),
                    Some("semantic model stamped" | "semantic pool selected")
                )),
            "rejected request must not stamp or route"
        );
        return;
    }
    let stamp = find_event("semantic model stamped");
    let route = find_event("semantic pool selected");
    for event in [stamp, route] {
        assert!(value(&event.attributes, "request_id").is_none(), "{event:?}");
        assert_eq!(attribute(&event.attributes, "chosen_model"), case.model, "{event:?}");
    }
    assert_eq!(attribute(&route.attributes, "pool"), case.pool, "{route:?}");
    if let Some(classify) = classify {
        assert!(
            classify.end_time_unix_nano <= stamp.time_unix_nano,
            "classification must precede stamp"
        );
    }
    assert!(stamp.time_unix_nano <= route.time_unix_nano, "route must follow stamp");
}

/// Check the producer span itself, including evidence and the actual policy decision.
fn assert_classification<'a>(spans: &[&'a Span], case: &Case) -> &'a Span {
    let span = spans
        .iter()
        .find(|span| span.name == "semantic_classify")
        .expect("classifier span");
    let fields = &span.attributes;
    assert!(
        spans.iter().any(|parent| parent.span_id == span.parent_span_id),
        "classifier span must have a request ancestor"
    );
    assert!(value(fields, "request_id").is_none(), "{fields:?}");
    assert_eq!(attribute(fields, "classifier_id"), Some("complexity"), "{fields:?}");
    assert_eq!(attribute(fields, "model_revision"), Some(REVISION), "{fields:?}");
    assert_eq!(
        attribute(fields, "artifact_digest"),
        Some(ARTIFACT_DIGEST),
        "{fields:?}"
    );
    assert_eq!(attribute(fields, "taxonomy_revision"), Some(TAXONOMY), "{fields:?}");
    assert_eq!(attribute(fields, "top_label"), case.label, "{fields:?}");
    let usable = case.label.is_some();
    assert_eq!(
        attribute(fields, "outcome"),
        Some(if usable { "classified" } else { "input_limit" }),
        "{fields:?}"
    );
    assert_eq!(
        attribute(fields, "degrade_reason"),
        Some(if usable { "none" } else { "abstain" }),
        "{fields:?}"
    );
    assert!(
        number(fields, "classify_ms").is_some_and(|value| value.is_finite() && value >= 0.0),
        "{fields:?}"
    );
    assert_eq!(
        number(fields, "margin").is_some_and(|value| value.is_finite() && value >= 0.0),
        usable,
        "{fields:?}"
    );
    span
}

#[expect(
    clippy::indexing_slicing,
    clippy::too_many_lines,
    reason = "patch the fixed shape of the checked-in test example"
)]
/// Extend the shipped routing example with the collector and file log.
fn telemetry_config(
    [small, reasoning]: [u16; 2],
    collector_port: u16,
    [log_path, default_log_path]: [&std::path::Path; 2],
    model: Option<&str>,
    metrics: &str,
) -> Config {
    let config = load_example_config(
        if model.is_some() {
            "embedded-classifier.yaml"
        } else {
            "complexity-policy.yaml"
        },
        free_port(),
        HashMap::from([("127.0.0.1:3000", small), ("127.0.0.1:3001", reasoning)]),
    );
    let mut yaml = serde_yaml::to_value(config).expect("example configuration");
    let filters = yaml["filter_chains"][0]["filters"]
        .as_sequence_mut()
        .expect("example filters");
    let overlay = example_config_path("data/complexity-routing-overlay.json");
    let overlay = overlay.as_str();
    for filter in filters.iter_mut() {
        match filter["filter"].as_str() {
            Some("semantic_classifier") => {
                filter["model_dir"] = model.expect("real model fixture").into();
                filter["timeout_ms"] = 5_000.into();
            },
            Some("model_selection") => filter["complexity_policy"]["overlay_file"] = overlay.into(),
            Some("intelligent_route") => filter["overlay_file"] = overlay.into(),
            _ => {},
        }
    }
    let privacy_request = serde_json::json!({"headers": {"x-request-id": PRIVACY_REQUEST_ID}});
    let access_logs = [
        serde_json::json!({
            "filter": "access_log",
            "conditions": [{"unless": privacy_request}],
            "fields": ["request_id", "trace_id", "status"],
            "sink": {"type": "file", "path": log_path}
        }),
        serde_json::json!({
            "filter": "access_log",
            "conditions": [{"when": privacy_request}],
            "sink": {"type": "file", "path": default_log_path}
        }),
    ];
    filters.splice(
        1..1,
        access_logs.map(|config| serde_yaml::to_value(config).expect("file sink")),
    );
    if model.is_none() {
        let selection = filters
            .iter()
            .position(|filter| filter["filter"] == "model_selection")
            .expect("model selection in example");
        filters.insert(
            selection,
            serde_yaml::from_str("filter: semantic_otel_evidence_fixture").expect("fixture config"),
        );
    }
    yaml["admin"]["metrics_address"] = metrics.into();
    yaml["telemetry"]["otlp_endpoint"] = format!("http://127.0.0.1:{collector_port}").into();
    yaml["telemetry"]["sampling_rate"] = serde_yaml::to_value(1.0).expect("sampling rate");
    yaml["runtime"]["log_overrides"]["praxis_filter::pipeline::http_utils"] = "debug".into();
    yaml["runtime"]["log_overrides"]["praxis_ai_filters::inference"] = "debug".into();
    Config::from_yaml(&serde_yaml::to_string(&yaml).expect("serialize telemetry example")).expect("telemetry example")
}

/// Read a string field without coercing values from other OTLP types.
fn attribute<'a>(attributes: &'a [KeyValue], name: &str) -> Option<&'a str> {
    match value(attributes, name)? {
        Value::StringValue(value) => Some(value),
        _ => None,
    }
}

/// Read a measured double directly without formatting it as text.
fn number(attributes: &[KeyValue], name: &str) -> Option<f64> {
    match value(attributes, name)? {
        Value::DoubleValue(value) => Some(*value),
        _ => None,
    }
}

/// Find the protobuf value recorded under an attribute name.
fn value<'a>(attributes: &'a [KeyValue], name: &str) -> Option<&'a Value> {
    let attribute = attributes.iter().find(|value| value.key == name)?;
    attribute.value.as_ref()?.value.as_ref()
}
