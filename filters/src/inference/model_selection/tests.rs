// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Model intent boundary tests; the selector deliberately contains no classifier.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::{
    inference::{ClassificationCause, ClassificationFailure, EvidenceContract},
    test_utils::{make_filter_context as bare_filter_context, make_request},
};

const SEMANTIC_POLICY: &str = "
semantic_policy:
  margin:
    threshold: 0.5
    score_semantics: raw-logit-v1
    classifier_revision: classifier-1
    model_revision: model-1
    tokenizer_revision: tokenizer-1
    taxonomy_revision: taxonomy-1
  not_attempted: abstain
  fallbacks:
    unavailable: safe-fallback
    abstain: safe-fallback
    invalid_evidence: safe-fallback
    low_margin: safe-fallback
";

fn classified() -> ClassificationOutcome {
    ClassificationOutcome::Classified(
        ClassifiedEvidence::new(
            EvidenceContract::new("raw-logit-v1", "classifier-1", "model-1", "tokenizer-1", "taxonomy-1").unwrap(),
            [("reasoning".into(), 1.0), ("simple".into(), 0.0)],
        )
        .unwrap(),
    )
}

/// Most legacy model-selection tests exercise the healthy mapping path.
fn make_filter_context(request: &praxis_filter::Request) -> HttpFilterContext<'_> {
    let mut ctx = bare_filter_context(request);
    ctx.extensions.insert(classified());
    ctx
}

#[test]
fn endpoint_guard_is_limited_to_chat_completions() {
    for (method, path, applies) in [
        (http::Method::POST, "/v1/chat/completions", true),
        (http::Method::POST, "/v1/chat/completions?query=1", true),
        (http::Method::GET, "/v1/chat/completions", false),
        (http::Method::POST, "/v1/responses", false),
        (http::Method::POST, "/mcp", false),
    ] {
        assert_eq!(is_chat_completion(&make_request(method, path)), applies);
    }
}

/// Existing model members keep their slot; an absent model is appended.
const MODEL_POSITION_CASES: [(&str, &str); 4] = [
    (
        r#"{"model":"small","messages":[],"stream":true}"#,
        r#"{"model":"reasoning-large","messages":[],"stream":true}"#,
    ),
    (
        r#"{"messages":[],"model":"small","stream":true}"#,
        r#"{"messages":[],"model":"reasoning-large","stream":true}"#,
    ),
    (
        r#"{"messages":[],"stream":true,"model":"small"}"#,
        r#"{"messages":[],"stream":true,"model":"reasoning-large"}"#,
    ),
    (
        r#"{"messages":[],"stream":true}"#,
        r#"{"messages":[],"stream":true,"model":"reasoning-large"}"#,
    ),
];

#[tokio::test]
async fn auto_route_preserves_model_member_position_during_active_mutation() {
    let selector = selector("reasoning-large", None);
    let filter = filter("mode: auto_route", &selector);
    let request = make_request(http::Method::POST, "/v1/chat/completions");
    for (raw, expected) in MODEL_POSITION_CASES {
        let mut ctx = make_filter_context(&request);
        let mut body = Some(Bytes::from_static(raw.as_bytes()));
        assert!(matches!(
            filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(
            body.as_deref().unwrap(),
            expected.as_bytes(),
            "active rewrite must preserve member positions"
        );
    }
}

#[tokio::test]
async fn auto_route_preserves_non_model_tokens_verbatim() {
    let selector = selector("reasoning-large", None);
    let filter = filter("mode: auto_route", &selector);
    let request = make_request(http::Method::POST, "/v1/chat/completions");
    for (raw, expected) in [
        (
            r#" { "m\u006fdel" : "small", "messages": [], "tools": [{"enum":[18446744073709551617,-18446744073709551617,1.23000,1e+30,-0]}], "x":"caf\u00e9", "x":"duplicate" } "#,
            r#" { "m\u006fdel" : "reasoning-large", "messages": [], "tools": [{"enum":[18446744073709551617,-18446744073709551617,1.23000,1e+30,-0]}], "x":"caf\u00e9", "x":"duplicate" } "#,
        ),
        (
            r#" { "messages": [], "enum": [18446744073709551617,1.23000] } "#,
            r#" { "messages": [], "enum": [18446744073709551617,1.23000] ,"model":"reasoning-large"} "#,
        ),
    ] {
        let mut ctx = make_filter_context(&request);
        let mut body = Some(Bytes::from_static(raw.as_bytes()));
        assert!(matches!(
            filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(body.as_deref().unwrap(), expected.as_bytes());
    }
}

#[tokio::test]
async fn non_chat_response_keeps_the_upstream_model_header() {
    let selector = selector("reasoning-large", None);
    let filter = filter("mode: auto_route", &selector);
    let request = make_request(http::Method::GET, "/v1/models");
    let mut ctx = make_filter_context(&request);
    let mut body = None;
    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    let mut response = crate::test_utils::make_response();
    response
        .headers
        .insert("x-gateway-model-name", "upstream-model".parse().unwrap());
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(
        ctx.response_header.as_ref().unwrap().headers["x-gateway-model-name"],
        "upstream-model"
    );
    assert!(!ctx.response_headers_modified);
    assert_eq!(selector.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn auto_route_inserts_an_escaped_model_into_an_empty_object() {
    let mut body = Some(Bytes::from_static(b" { } \n"));
    replace_model(&mut body, r#"large"quoted\model"#, true).unwrap();
    assert_eq!(
        body.as_deref().unwrap(),
        b" { \"model\":\"large\\\"quoted\\\\model\"} \n"
    );
}

/// Capture all tracing levels without a formatter's callsite filtering.
/// Keep another dispatcher alive so parallel callsite registration consults
/// the capture dispatcher instead of another test thread's default.
fn capture_log_output(run: impl FnOnce()) -> String {
    use std::fmt::Write as _;

    use tracing_subscriber::layer::SubscriberExt as _;

    struct Capture(Arc<std::sync::Mutex<String>>);
    struct Fields<'a>(&'a mut String);

    impl tracing::field::Visit for Fields<'_> {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            write!(self.0, " {}={value:?}", field.name()).unwrap();
        }
    }

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
        fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
            let mut line = event.metadata().level().to_string();
            event.record(&mut Fields(&mut line));
            let mut output = self.0.lock().unwrap();
            output.push_str(&line);
            output.push('\n');
        }
    }

    let interest_guard = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let output = Arc::new(std::sync::Mutex::new(String::new()));
    let subscriber = tracing_subscriber::registry().with(Capture(Arc::clone(&output)));
    tracing::subscriber::with_default(subscriber, run);
    drop(interest_guard);
    std::mem::take(&mut *output.lock().unwrap())
}

/// Deterministic policy/transport stand-in, with an observable invocation count.
struct Selector {
    calls: AtomicUsize,
    model: &'static str,
    status: Option<u16>,
}

#[async_trait]
impl SemanticModelSelector for Selector {
    async fn select_model(
        &self,
        _: &mut HttpFilterContext<'_>,
        request: &Map<String, Value>,
        _: &ClassifiedEvidence,
    ) -> Result<String, Rejection> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        assert!(
            !request.contains_key("model"),
            "client model must not reach semantic input"
        );
        assert!(request.contains_key("messages"), "prompt data must reach the selector");
        self.status.map_or_else(
            || Ok(self.model.to_owned()),
            |status| Err(error(status, "policy_degradation", "Selection rejected.").with_header("retry-after", "2")),
        )
    }
}

/// Build a selector whose result is independent of the client model.
fn selector(model: &'static str, status: Option<u16>) -> Arc<Selector> {
    Arc::new(Selector {
        calls: AtomicUsize::new(0),
        model,
        status,
    })
}

/// Build strict YAML through the public integration constructor.
fn filter(mode: &str, selector: &Arc<Selector>) -> Box<dyn HttpFilter> {
    let yaml = if mode.contains("auto_route") {
        format!("{mode}\n{SEMANTIC_POLICY}")
    } else {
        mode.to_owned()
    };
    let config = serde_yaml::from_str(&yaml).unwrap();
    ModelSelectionFilter::from_config_with_selector(&config, Arc::<Selector>::clone(selector)).unwrap()
}

#[test]
fn config_is_strict_and_respect_is_default() {
    let filter = ModelSelectionFilter::from_config(&serde_yaml::Value::Null).unwrap();
    assert_eq!(filter.name(), "model_selection");
    assert_eq!(
        filter.request_body_access(),
        BodyAccess::ReadOnly(BodyRequirement::Required)
    );
    assert_eq!(filter.response_body_access(), BodyAccess::None);
    assert_eq!(filter.request_body_mode(), BodyMode::StreamBuffer { max_bytes: None });
    for yaml in [
        "mode: auto",
        "mode: null",
        "enabled: true",
        "header: authorization",
        "header: x-praxis-ai-format",
        "header: content-length",
        "header: Content-Encoding",
        "header: cOnTeNt-EnCoDiNg",
        "header: x-ext-protocol-session",
        "header: X-Ext-Agent-Task",
        "header: x-praxis-ai-effective-model",
    ] {
        assert!(
            ModelSelectionFilter::from_config(&serde_yaml::from_str(yaml).unwrap()).is_err(),
            "{yaml}"
        );
    }
}

#[tokio::test]
async fn unchanged_auto_selection_retains_original_storage_and_publishes_identity() {
    let selector = selector("small", None);
    let filter = filter("mode: auto_route", &selector);
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    let raw = Bytes::from_static(br#" { "model": "sm\u0061ll", "messages": [], "stream": true } "#);
    let pointer = raw.as_ptr();
    let mut body = Some(raw);
    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(
        body.as_ref().unwrap().as_ptr(),
        pointer,
        "matching selection must retain the body allocation"
    );
    assert_eq!(selector.calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.filter_metadata.get(EFFECTIVE_MODEL), Some("small"));
    assert_eq!(ctx.request_headers_to_set[0].1, "small");
}

#[tokio::test]
async fn default_preserves_explicit_small_even_for_reasoning_and_ignores_request_flags() {
    let selector = selector("reasoning-large", None);
    let filter = filter("{}", &selector);
    let req = make_request(http::Method::POST, "/v1/chat/completions?trace=true");
    let mut ctx = make_filter_context(&req);
    let raw = Bytes::from_static(br#"{ "model": "small", "messages":[{"role":"user","content":"Prove Fermat's last theorem"}], "auto_route":true }"#);
    let mut body = Some(raw.clone());
    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(body, Some(raw), "respect mode must not serialize the body");
    assert_eq!(selector.calls.load(Ordering::SeqCst), 0);
    assert_eq!(ctx.filter_metadata.get(EFFECTIVE_MODEL).unwrap(), "small");
    assert_eq!(
        ctx.filter_metadata.get("model_selection.original_model").unwrap(),
        "small"
    );
    assert_eq!(
        ctx.filter_metadata.get("model_selection.mode").unwrap(),
        "respect_client"
    );
}

#[tokio::test]
async fn respect_client_forwards_uninterpreted_numeric_extensions() {
    let selector = selector("reasoning-large", None);
    let filter = filter("{}", &selector);
    let request = make_request(http::Method::POST, "/v1/chat/completions");
    for raw in [
        r#"{"model":"small","messages":[],"vendor_extension":1e400}"#,
        r#"{"vendor_extension":[-1e400,18446744073709551617],"m\u006fdel":"small","messages":[]}"#,
    ] {
        let mut ctx = make_filter_context(&request);
        let mut body = Some(Bytes::from_static(raw.as_bytes()));
        assert!(matches!(
            filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(body.as_deref().unwrap(), raw.as_bytes());
        assert_eq!(ctx.filter_metadata.get(EFFECTIVE_MODEL), Some("small"));
    }
    assert_eq!(selector.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn respect_client_rejects_invalid_utf8_in_unrelated_strings() {
    let selector = selector("reasoning-large", None);
    let filter = filter("{}", &selector);
    let request = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&request);
    let mut body = Some(Bytes::from_static(b"{\"model\":\"small\",\"extension\":\"\xff\"}"));
    let FilterAction::Reject(rejection) = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap() else {
        panic!("accepted invalid UTF-8")
    };
    assert_eq!(rejection.status, 400);
    assert_eq!(selector.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn auto_route_keeps_typed_selector_input_range_boundary() {
    let selector = selector("reasoning-large", None);
    let filter = filter("mode: auto_route", &selector);
    let request = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&request);
    let raw = br#"{"model":"small","messages":[],"extension":1e400}"#;
    let mut body = Some(Bytes::from_static(raw));
    let FilterAction::Reject(rejection) = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap() else {
        panic!("accepted unrepresentable selector input")
    };
    assert_eq!(rejection.status, 400);
    let envelope: Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
    assert!(
        envelope["error"]["message"]
            .as_str()
            .unwrap()
            .contains("automatic model selection")
    );
    assert_eq!(body.as_deref(), Some(raw.as_slice()));
    assert_eq!(selector.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one complete request per optional client-model variant"
)]
async fn auto_selects_with_or_without_a_client_model_and_preserves_other_fields() {
    for model in [None, Some("small"), Some("unknown-model")] {
        let selector = selector("reasoning-large", None);
        let filter = filter("mode: auto_route", &selector);
        let req = make_request(http::Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&req);
        let mut request =
            serde_json::json!({"messages": [], "stream": true, "tools": [{"type":"function"}], "max_tokens":17});
        if let Some(model) = model {
            request["model"] = model.into();
        }
        let mut body = Some(Bytes::from(request.to_string()));
        assert!(matches!(
            filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
            FilterAction::Continue
        ));
        request["model"] = "reasoning-large".into();
        assert_eq!(
            serde_json::from_slice::<Value>(body.as_deref().unwrap()).unwrap(),
            request
        );
        assert_eq!(ctx.request_headers_to_set[0].1, "reasoning-large");
        assert_eq!(ctx.filter_metadata.get(EFFECTIVE_MODEL).unwrap(), "reasoning-large");
        assert_eq!(ctx.filter_metadata.get("model_selection.original_model"), model);
        assert_eq!(selector.calls.load(Ordering::SeqCst), 1);
        assert!(matches!(
            filter.on_request(&mut ctx).await.unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(
            selector.calls.load(Ordering::SeqCst),
            1,
            "header phase must not reclassify"
        );
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "invalid-value matrix with unchanged-body and no-call assertions"
)]
async fn invalid_requests_fail_before_selection_in_both_modes() {
    let too_long = serde_json::json!({"model":"x".repeat(257),"messages":[]}).to_string();
    for mode in ["mode: respect_client", "mode: auto_route"] {
        let selector = selector("large", None);
        let filter = filter(mode, &selector);
        for raw in [
            "",
            "{",
            "[]",
            "null",
            "42",
            r#"{"model":null}"#,
            r#"{"model":17}"#,
            r#"{"model":{}}"#,
            r#"{"model":[]}"#,
            r#"{"model":false}"#,
            r#"{"model":"small","model":"large"}"#,
            r#"{"model":"small","model":"small"}"#,
            r#"{"model":"small","\u006dodel":"large"}"#,
            r#"{"model":""}"#,
            r#"{"model":"   "}"#,
            r#"{"model":" small"}"#,
            r#"{"model":"small "}"#,
            r#"{"model":" small "}"#,
            r#"{"model":"\tsmall"}"#,
            r#"{"model":"small\t"}"#,
            r#"{"model":"\u00a0small"}"#,
            r#"{"model":"small\u00a0"}"#,
            r#"{"model":"a\nb"}"#,
            r#"{"model":"sm\tall"}"#,
            r#"{"model":"sm\u0000all"}"#,
            r#"{"model":"sm\u007fall"}"#,
            r#"{"model":"sm\u0085all"}"#,
            r#"{"model":"publishers/ns/models/café"}"#,
            r#"{"model":"publishers/ns/models/caf\u00e9"}"#,
            r#"{"model":"模型"}"#,
            r#"{"model":"small","extension":1e}"#,
            r#"{"model":"small","extension":1e400,"model":"small"}"#,
            r#"{"model":"small","extension":"\q"}"#,
            too_long.as_str(),
        ] {
            let req = make_request(http::Method::POST, "/v1/chat/completions");
            let mut ctx = make_filter_context(&req);
            let mut body = Some(Bytes::copy_from_slice(raw.as_bytes()));
            let original = body.clone();
            let FilterAction::Reject(rejection) = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap()
            else {
                panic!("accepted {raw}")
            };
            assert_eq!(rejection.status, 400, "{raw}");
            let envelope: Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
            assert_eq!(envelope["error"]["type"], "invalid_request_error");
            assert_eq!(body, original);
            assert!(ctx.extra_request_headers.is_empty());
            assert!(ctx.request_headers_to_set.is_empty());
            assert!(ctx.pre_read_mutations.is_empty());
            assert!(ctx.filter_metadata.get(EFFECTIVE_MODEL).is_none());
        }
        assert_eq!(selector.calls.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test]
async fn missing_model_in_respect_mode_does_not_enable_semantics() {
    let selector = selector("large", None);
    let filter = filter("{}", &selector);
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    let mut body = Some(Bytes::from_static(br#"{"messages":[]}"#));
    let FilterAction::Reject(rejection) = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap() else {
        panic!("accepted missing model")
    };
    assert_eq!(rejection.status, 400);
    assert_eq!(selector.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn unrelated_operations_bypass_selection_in_both_modes() {
    for mode in ["{}", "mode: auto_route"] {
        let selector = selector("large", None);
        let filter = filter(mode, &selector);
        for (method, path) in [
            (http::Method::GET, "/v1/models"),
            (http::Method::GET, "/health"),
            (http::Method::GET, "/v1/chat/completions"),
            (http::Method::OPTIONS, "/v1/chat/completions"),
            (http::Method::POST, "/v1/chat/completions/id"),
            (http::Method::POST, "/v1/responses"),
            (http::Method::POST, "/v1/messages"),
            (http::Method::POST, "/mcp"),
        ] {
            let req = make_request(method, path);
            let mut ctx = make_filter_context(&req);
            let mut body = Some(Bytes::from_static(b"not inference JSON"));
            let original = body.clone();
            assert!(matches!(
                filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
                FilterAction::Continue
            ));
            assert_eq!(body, original, "{path}");
            assert!(ctx.filter_metadata.get(EFFECTIVE_MODEL).is_none(), "{path}");
            assert!(ctx.request_headers_to_set.is_empty(), "{path}");
        }
        assert_eq!(selector.calls.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test]
async fn selected_identity_survives_kserve_translation_despite_client_spoof() {
    for mode in ["{}", "mode: auto_route"] {
        let selector = selector("publishers/ns/models/large", None);
        let selection = filter(mode, &selector);
        let config = serde_yaml::from_str("header: X-Gateway-Model-Name").unwrap();
        let resolver = crate::LlmisvcModelProviderResolverFilter::from_config(&config).unwrap();
        let mut req = make_request(http::Method::POST, "/v1/chat/completions");
        req.headers
            .insert("x-gateway-model-name", "publishers/ns/models/spoof".parse().unwrap());
        let mut ctx = make_filter_context(&req);
        let mut body = Some(Bytes::from_static(
            br#"{"model":"publishers/ns/models/small","messages":[]}"#,
        ));
        assert!(matches!(
            selection.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
            FilterAction::Continue
        ));
        assert!(matches!(
            resolver.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
            FilterAction::Continue
        ));
        let selected = if mode == "{}" { "small" } else { "large" };
        let public = format!("publishers/ns/models/{selected}");
        let value: Value = serde_json::from_slice(body.as_deref().unwrap()).unwrap();
        assert_eq!(value["model"], selected);
        assert_eq!(ctx.filter_metadata.get(EFFECTIVE_MODEL), Some(public.as_str()));
        assert_eq!(ctx.request_headers_to_set[0].1, public);
    }
}

#[tokio::test]
async fn auto_route_without_policy_map_fails_pipeline_construction() {
    let config = serde_yaml::from_str(&format!("mode: auto_route\n{SEMANTIC_POLICY}")).unwrap();
    assert!(ModelSelectionFilter::from_config(&config).is_err());
}

struct FallbackSelector {
    fallback_calls: AtomicUsize,
    permitted: bool,
}

#[async_trait]
impl SemanticModelSelector for FallbackSelector {
    async fn select_model(
        &self,
        _: &mut HttpFilterContext<'_>,
        _: &Map<String, Value>,
        _: &ClassifiedEvidence,
    ) -> Result<String, Rejection> {
        panic!("degraded evidence reached normal mapping")
    }

    async fn select_fallback(
        &self,
        _: &mut HttpFilterContext<'_>,
        _: &Map<String, Value>,
        reference: &str,
        _: DegradeReason,
    ) -> Result<Option<String>, Rejection> {
        assert_eq!(reference, "safe-fallback");
        self.fallback_calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.permitted.then(|| "small".to_owned()))
    }
}

fn fallback_filter(selector: Arc<FallbackSelector>) -> Box<dyn HttpFilter> {
    ModelSelectionFilter::from_config_with_selector(
        &serde_yaml::from_str(&format!("mode: auto_route\n{SEMANTIC_POLICY}")).unwrap(),
        selector,
    )
    .unwrap()
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "permitted and denied branches share one complete request assertion"
)]
async fn missing_handoff_uses_only_a_permitted_configured_fallback() {
    for permitted in [true, false] {
        let selector = Arc::new(FallbackSelector {
            fallback_calls: AtomicUsize::new(0),
            permitted,
        });
        let filter = fallback_filter(Arc::clone(&selector));
        let request = make_request(http::Method::POST, "/v1/chat/completions");
        let mut ctx = bare_filter_context(&request);
        let mut body = Some(Bytes::from_static(br#"{"model":"client","messages":[],"stream":true}"#));
        let action = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap();
        assert_eq!(selector.fallback_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            ctx.filter_metadata.get("model_selection.degrade_reason"),
            Some("invalid_evidence")
        );
        assert_eq!(
            ctx.filter_metadata.get("model_selection.classifier_cause"),
            Some("missing")
        );
        if permitted {
            assert!(matches!(action, FilterAction::Continue));
            assert_eq!(ctx.filter_metadata.get(EFFECTIVE_MODEL), Some("small"));
            assert_eq!(
                serde_json::from_slice::<Value>(body.as_deref().unwrap()).unwrap()["model"],
                "small"
            );
        } else {
            let FilterAction::Reject(rejection) = action else {
                panic!("denied fallback was accepted")
            };
            assert_eq!(rejection.status, 503);
            let envelope: Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
            assert_eq!(envelope["error"]["code"], "semantic_invalid_evidence");
            assert!(ctx.filter_metadata.get(EFFECTIVE_MODEL).is_none());
        }
    }
}

#[tokio::test]
async fn overload_never_uses_a_configured_fallback() {
    let selector = Arc::new(FallbackSelector {
        fallback_calls: AtomicUsize::new(0),
        permitted: true,
    });
    let filter = fallback_filter(Arc::clone(&selector));
    let request = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = bare_filter_context(&request);
    ctx.extensions
        .insert(ClassificationOutcome::Failed(ClassificationFailure::Overload(
            ClassificationCause::Capacity,
        )));
    let mut body = Some(Bytes::from_static(br#"{"messages":[]}"#));
    let FilterAction::Reject(rejection) = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap() else {
        panic!("classifier overload was accepted")
    };
    assert_eq!(rejection.status, 503);
    assert_eq!(selector.fallback_calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        ctx.filter_metadata.get("model_selection.degrade_reason"),
        Some("overload")
    );
}

#[tokio::test]
async fn expired_request_budget_blocks_timeout_fallback() {
    let selector = Arc::new(FallbackSelector {
        fallback_calls: AtomicUsize::new(0),
        permitted: true,
    });
    let filter = fallback_filter(Arc::clone(&selector));
    let request = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = bare_filter_context(&request);
    ctx.extensions
        .insert(ClassificationOutcome::Failed(ClassificationFailure::Timeout(
            ClassificationCause::Deadline,
        )));
    ctx.extensions.insert(praxis_core::grpc::GrpcDeadline::new(
        std::time::Instant::now() - std::time::Duration::from_millis(1),
        false,
        false,
    ));
    let mut body = Some(Bytes::from_static(br#"{"messages":[]}"#));
    let FilterAction::Reject(rejection) = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap() else {
        panic!("expired timeout used fallback")
    };
    assert_eq!(rejection.status, 503);
    assert_eq!(selector.fallback_calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        ctx.filter_metadata.get("model_selection.degrade_reason"),
        Some("timeout")
    );
}

#[tokio::test]
async fn forwards_degrade_policy_rejection_without_reinterpretation() {
    for status in [429, 503] {
        let selector = selector("unused", Some(status));
        let filter = filter("mode: auto_route", &selector);
        let req = make_request(http::Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&req);
        let mut body = Some(Bytes::from_static(br#"{"messages":[]}"#));
        let original = body.clone();
        let FilterAction::Reject(rejection) = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap() else {
            panic!("ignored rejection")
        };
        assert_eq!(rejection.status, status);
        assert!(rejection.headers.contains(&("retry-after".into(), "2".into())));
        assert_eq!(body, original);
        assert!(ctx.filter_metadata.get(EFFECTIVE_MODEL).is_none());
    }
}

/// Routing identities exclude padding, control characters, and non-ASCII characters.
const UNSAFE_SELECTOR_MODELS: &[&str] = &[
    "",
    " ",
    "bad\r\nheader",
    "\0",
    " small",
    "small ",
    " small ",
    "\tsmall",
    "small\t",
    "\u{a0}small",
    "small\u{a0}",
    "sm\tall",
    "sm\0all",
    "sm\u{7f}all",
    "sm\u{85}all",
    "publishers/ns/models/café",
    "模型",
    "model-🚀",
];

#[tokio::test]
async fn rejects_unsafe_selector_results() {
    for &selected in UNSAFE_SELECTOR_MODELS {
        let selector = selector(selected, None);
        let filter = filter("mode: auto_route", &selector);
        let req = make_request(http::Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&req);
        let raw = br#"{"messages":[]}"#;
        let mut body = Some(Bytes::from_static(raw));
        let FilterAction::Reject(rejection) = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap() else {
            panic!("accepted unsafe selector result")
        };
        assert_eq!(rejection.status, 503);
        let envelope: Value = serde_json::from_slice(rejection.body.as_deref().unwrap()).unwrap();
        assert_eq!(envelope["error"]["code"], "semantic_unavailable");
        assert!(
            envelope["error"]["message"]
                .as_str()
                .unwrap()
                .contains("Ask your administrator to repair automatic model selection.")
        );
        assert_eq!(body.as_deref(), Some(raw.as_slice()));
        assert_eq!(selector.calls.load(Ordering::SeqCst), 1);
        assert!(ctx.extra_request_headers.is_empty());
        assert!(ctx.request_headers_to_set.is_empty());
        assert!(ctx.pre_read_mutations.is_empty());
        assert!(ctx.filter_metadata.get(EFFECTIVE_MODEL).is_none());
    }
}

#[tokio::test]
async fn end_of_stream_only_and_single_trusted_header_replaces_spoofs() {
    let selector = selector("large", None);
    let filter = filter("mode: auto_route\nheader: X-Model", &selector);
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers.append("x-model", "spoof".parse().unwrap());
    req.headers.append("x-model", "spoof-again".parse().unwrap());
    let mut ctx = make_filter_context(&req);
    ctx.extra_request_headers.push(("X-Model".into(), "stale".into()));
    ctx.request_headers_to_set
        .push((HeaderName::from_static("x-model"), "stale-set".parse().unwrap()));
    ctx.extra_request_headers.push(("x-unrelated".into(), "keep".into()));
    let mut body = Some(Bytes::from_static(br#"{"model":"small","messages":[]}"#));
    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut body, false).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(selector.calls.load(Ordering::SeqCst), 0);
    assert!(ctx.request_headers_to_remove.is_empty());
    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(selector.calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.request_headers_to_remove, [HeaderName::from_static("x-model")]);
    assert_eq!(ctx.extra_request_headers, [("x-unrelated".into(), "keep".into())]);
    assert_eq!(ctx.request_headers_to_set.len(), 1);
    assert_eq!(ctx.request_headers_to_set[0].1, "large");
}

#[tokio::test]
async fn auto_route_propagates_effective_model_metadata_exhaustion_from_selector() {
    struct FillingSelector;

    #[async_trait]
    impl SemanticModelSelector for FillingSelector {
        async fn select_model(
            &self,
            ctx: &mut HttpFilterContext<'_>,
            _: &Map<String, Value>,
            _: &ClassifiedEvidence,
        ) -> Result<String, Rejection> {
            for index in 0..128 {
                ctx.filter_metadata
                    .insert(format!("selector.{index}"), "value")
                    .unwrap();
            }
            Ok("small".to_owned())
        }
    }

    let filter = ModelSelectionFilter::from_config_with_selector(
        &serde_yaml::from_str(&format!("mode: auto_route\n{SEMANTIC_POLICY}")).unwrap(),
        Arc::new(FillingSelector),
    )
    .unwrap();
    let request = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&request);
    let mut body = Some(Bytes::from_static(br#"{"messages":[]}"#));
    let error = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap_err();
    let rejected = error.downcast_ref::<praxis_filter::MetadataRejected>().unwrap();
    assert_eq!(rejected.limit(), praxis_filter::MetadataLimit::EntryCount);
    assert_eq!(rejected.key(), EFFECTIVE_MODEL);
    assert!(ctx.filter_metadata.get(EFFECTIVE_MODEL).is_none());
}

#[tokio::test]
async fn respect_client_propagates_effective_model_metadata_exhaustion() {
    let selector = selector("large", None);
    let filter = filter("mode: respect_client", &selector);
    let request = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&request);
    for index in 0..128 {
        ctx.filter_metadata.insert(format!("prior.{index}"), "value").unwrap();
    }
    let mut body = Some(Bytes::from_static(br#"{"model":"small","messages":[]}"#));
    let error = filter.on_request_body(&mut ctx, &mut body, true).await.unwrap_err();
    let rejected = error.downcast_ref::<praxis_filter::MetadataRejected>().unwrap();
    assert_eq!(rejected.limit(), praxis_filter::MetadataLimit::EntryCount);
    assert_eq!(rejected.key(), EFFECTIVE_MODEL);
    assert_eq!(selector.calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "capacity boundaries verify request, metrics, and response identity on the same context"
)]
async fn effective_model_remains_available_at_metadata_capacity() {
    let selector = selector("small", None);
    let filter = filter("mode: auto_route", &selector);
    let request = make_request(http::Method::POST, "/v1/chat/completions");
    for replace_existing in [false, true] {
        let mut ctx = make_filter_context(&request);
        for index in 0..127 {
            ctx.filter_metadata.insert(format!("prior.{index}"), "value").unwrap();
        }
        if replace_existing {
            ctx.filter_metadata.insert(EFFECTIVE_MODEL, "previous").unwrap();
        }
        let mut body = Some(Bytes::from_static(br#"{"model":"client","messages":[]}"#));
        assert!(matches!(
            filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(ctx.filter_metadata.len(), 128);
        assert_eq!(ctx.filter_metadata.get(EFFECTIVE_MODEL), Some("small"));
        assert_eq!(crate::llm_metrics::resolve_model(&ctx), "small");
        assert_eq!(ctx.request_headers_to_set[0].1, "small");
        let mut response = crate::test_utils::make_response();
        response
            .headers
            .insert("x-gateway-model-name", "upstream".parse().unwrap());
        ctx.response_header = Some(&mut response);
        assert!(matches!(
            filter.on_response(&mut ctx).await.unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(
            ctx.response_header.as_ref().unwrap().headers["x-gateway-model-name"],
            "small"
        );
    }
}

#[tokio::test]
async fn effective_model_wins_over_earlier_format_metadata_in_metrics() {
    let selector = selector("effective-large", None);
    let filter = filter("mode: auto_route", &selector);
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata("openai_chat_completions_request.model", "client-small");
    let mut body = Some(Bytes::from_static(br#"{"messages":[]}"#));
    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(crate::llm_metrics::resolve_model(&ctx), "effective-large");
}

#[test]
fn logs_contain_mutation_metadata_but_no_request_content() {
    let selector = selector("effective-large", None);
    let filter = filter("mode: auto_route", &selector);
    let output = capture_log_output(|| {
        futures::executor::block_on(async {
            let req = make_request(http::Method::POST, "/v1/chat/completions");
            let mut ctx = make_filter_context(&req);
            let mut body = Some(Bytes::from_static(
                br#"{"model":"PRIVATE_MODEL_MARKER","messages":[{"content":"PRIVATE_PROMPT_MARKER"}]}"#,
            ));
            assert!(matches!(
                filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
                FilterAction::Continue
            ));
        });
    });
    assert!(
        output.contains("model_selection"),
        "must capture the actual mutation event: {output}"
    );
    assert!(!output.contains("PRIVATE_MODEL_MARKER"));
    assert!(!output.contains("PRIVATE_PROMPT_MARKER"));
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "response identity and split SSE passthrough share the selected context"
)]
async fn response_exposes_public_identity_without_changing_sse_chunks() {
    let selector = selector("public-large", None);
    let filter = filter("mode: auto_route", &selector);
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    let mut body = Some(Bytes::from_static(br#"{"messages":[],"stream":true}"#));
    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    let mut response = crate::test_utils::make_response();
    response
        .headers
        .insert("x-gateway-model-name", "backend-spoof".parse().unwrap());
    response
        .headers
        .insert("content-type", "text/event-stream".parse().unwrap());
    ctx.response_header = Some(&mut response);
    assert!(matches!(
        filter.on_response(&mut ctx).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(
        ctx.response_header.as_ref().unwrap().headers["x-gateway-model-name"],
        "public-large"
    );
    for (raw, end) in [
        ("data: {\"model\":\"deployment-name\"}\n", false),
        ("\ndata: [DONE]\n\n", true),
    ] {
        let mut chunk = Some(Bytes::copy_from_slice(raw.as_bytes()));
        let original = chunk.clone();
        assert!(matches!(
            filter.on_response_body(&mut ctx, &mut chunk, end).unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(chunk, original);
    }
}

#[tokio::test]
async fn shared_filter_keeps_concurrent_request_decisions_separate() {
    let selector = selector("selected-large", None);
    let filter: Arc<dyn HttpFilter> = filter("mode: auto_route", &selector).into();
    let mut tasks = Vec::new();
    for id in 0..16 {
        let filter = Arc::clone(&filter);
        tasks.push(tokio::spawn(async move {
            let original = format!("client-{id}");
            let req = make_request(http::Method::POST, "/v1/chat/completions");
            let mut ctx = make_filter_context(&req);
            let mut body = Some(Bytes::from(
                serde_json::json!({"model":original,"messages":[]}).to_string(),
            ));
            assert!(matches!(
                filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
                FilterAction::Continue
            ));
            assert_eq!(
                ctx.filter_metadata.get("model_selection.original_model"),
                Some(original.as_str())
            );
            assert_eq!(ctx.filter_metadata.get(EFFECTIVE_MODEL), Some("selected-large"));
        }));
    }
    for task in tasks {
        task.await.unwrap();
    }
    assert_eq!(selector.calls.load(Ordering::SeqCst), 16);
}

#[test]
fn promoted_model_length_boundary_is_in_bytes() {
    assert!(valid_model(&"x".repeat(256)));
    assert!(!valid_model(&"x".repeat(257)));
}

#[tokio::test]
async fn stamps_into_an_existing_ordered_mutation_log() {
    let selector = selector("large", None);
    let filter = filter("mode: auto_route", &selector);
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    let header = HeaderName::from_static("x-gateway-model-name");
    ctx.pre_read_mutations
        .push(TrustedHeaderMutation::Add(header.clone(), "old".into()));
    let mut body = Some(Bytes::from_static(br#"{"messages":[]}"#));
    assert!(matches!(
        filter.on_request_body(&mut ctx, &mut body, true).await.unwrap(),
        FilterAction::Continue
    ));
    assert_eq!(ctx.resolve_trusted_header(&header).unwrap(), Some("large".into()));
    assert_eq!(ctx.pre_read_mutations.len(), 2);
    assert!(
        ctx.request_headers_to_set.is_empty(),
        "do not mix grouped and ordered mutations"
    );
}
