// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

use praxis_ai_apis::{RecordAiMetadata as _, subrequest::SubRequestError};

use super::*;
use crate::test_utils::{make_filter_context, make_request};

/// Retain the concrete filter for assertions while the registry owns its trait object.
struct SharedMetering(Arc<ExternalMeteringFilter>);

#[async_trait]
impl HttpFilter for SharedMetering {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        self.0.on_request(ctx).await
    }
}

/// Build the concrete filter with a private test client.
fn build_filter(yaml: &serde_yaml::Value) -> Result<ExternalMeteringFilter, FilterError> {
    build_filter_at(yaml, "127.0.0.1:1")
}

/// Register a factory that exposes the built filter for direct hook tests.
fn capturing_registry(
    slot: &Arc<std::sync::Mutex<Option<Arc<ExternalMeteringFilter>>>>,
) -> Result<praxis_filter::FilterRegistry, FilterError> {
    let capture = Arc::clone(slot);
    let mut registry = praxis_filter::FilterRegistry::with_builtins();
    registry.register_chain_binding(
        "external_metering",
        Arc::new(move |config: &serde_yaml::Value, binding: &ChainBindingContext<'_>| {
            let filter = Arc::new(ExternalMeteringFilter::build(
                config,
                binding,
                crate::isolated_subrequest_client(1),
            )?);
            *capture.lock().unwrap() = Some(Arc::clone(&filter));
            let shared: Box<dyn HttpFilter> = Box::new(SharedMetering(filter));
            Ok(shared)
        }),
    )?;
    Ok(registry)
}

/// Bind the test metering cluster to the supplied endpoint.
fn build_filter_at(yaml: &serde_yaml::Value, endpoint: &str) -> Result<ExternalMeteringFilter, FilterError> {
    use praxis_core::config::{Cluster, InsecureOptions};
    use praxis_filter::FilterEntry;
    let slot = Arc::new(std::sync::Mutex::new(None));
    let registry = capturing_registry(&slot)?;
    let clusters: Vec<Cluster> = serde_yaml::from_str(&format!("- name: metering\n  endpoints: ['{endpoint}']"))?;
    let mut entry = yaml.clone();
    entry["filter"] = "external_metering".into();
    let mut entries: Vec<FilterEntry> = vec![serde_yaml::from_value(entry)?];
    let insecure = InsecureOptions {
        allow_private_endpoints: true,
        ..Default::default()
    };
    FilterPipeline::build_with_chains(
        &mut entries,
        &registry,
        &std::collections::HashMap::new(),
        &insecure,
        &clusters,
    )?;
    Ok(Arc::into_inner(slot.lock().unwrap().take().unwrap()).unwrap())
}

// -----------------------------------------------------------------------------
// Config Parsing
// -----------------------------------------------------------------------------

#[test]
fn valid_config_parses() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
"#,
    )
    .unwrap();
    let filter = build_filter(&yaml).unwrap();
    assert_eq!(filter.name(), "external_metering");
}

#[test]
fn config_with_all_fields_parses() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
timeout_seconds: 10
feature_key: "custom-tokens"
source: "my-gateway"
fail_open: false
identity_header_prefix: "x-custom-"
"#,
    )
    .unwrap();
    let filter = build_filter(&yaml).unwrap();
    assert_eq!(filter.name(), "external_metering");
}

#[test]
fn config_with_fallbacks_parses() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
default_username: "anonymous"
default_model: "unknown"
"#,
    )
    .unwrap();
    let filter = build_filter(&yaml).unwrap();

    assert_eq!(filter.default_username.as_deref(), Some("anonymous"));
    assert_eq!(filter.default_model.as_deref(), Some("unknown"));
}

#[test]
fn config_without_fallbacks_leaves_them_unset() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
"#,
    )
    .unwrap();
    let filter = build_filter(&yaml).unwrap();

    assert!(filter.default_username.is_none());
    assert!(filter.default_model.is_none());
}

#[test]
fn config_parses_identity_claims() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
identity_username_claim: "preferred_username"
identity_group_claim: "groups"
"#,
    )
    .unwrap();
    let filter = build_filter(&yaml).unwrap();

    assert_eq!(filter.identity_username_claim.as_deref(), Some("preferred_username"));
    assert_eq!(filter.identity_group_claim.as_deref(), Some("groups"));
}

#[test]
fn config_without_identity_claims_leaves_them_unset() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
"#,
    )
    .unwrap();
    let filter = build_filter(&yaml).unwrap();

    assert!(filter.identity_username_claim.is_none());
    assert!(filter.identity_group_claim.is_none());
}

#[test]
fn config_rejects_invalid_cluster_targets() {
    for (yaml, expected) in [
        ("{}", "cluster"),
        ("metering_url: http://old", "cluster"),
        (
            "cluster: metering\nallow_private_endpoint: true",
            "allow_private_endpoint",
        ),
        ("cluster: unknown", "unknown"),
        ("cluster: metering\npath: relative", "metering"),
        ("cluster: metering\npath: /a?q", "metering"),
        ("cluster: metering\npath: '/a#f'", "metering"),
    ] {
        let config = serde_yaml::from_str(yaml).unwrap();
        let error = build_filter(&config).err().unwrap().to_string();
        assert!(
            error.contains("external_metering") && error.contains(expected),
            "{error}"
        );
    }
}

#[test]
fn config_provider_parses() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
provider: "openai-prod"
"#,
    )
    .unwrap();
    let filter = build_filter(&yaml).unwrap();

    assert_eq!(filter.provider.as_deref(), Some("openai-prod"));
}

#[test]
fn config_without_provider_leaves_it_unset() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
"#,
    )
    .unwrap();
    let filter = build_filter(&yaml).unwrap();

    assert!(filter.provider.is_none());
}

// -----------------------------------------------------------------------------
// Provider Resolution
// -----------------------------------------------------------------------------

#[test]
fn resolve_provider_prefers_configured_value() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("cluster: metering\nprovider: \"configured\"\n").unwrap();
    let filter = build_filter(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    // Even when a cluster is routed, the static config value wins.
    ctx.cluster = Some(Arc::from("routed-cluster"));

    assert_eq!(filter.resolve_provider(&ctx), "configured");
}

#[test]
fn resolve_provider_falls_back_to_cluster_name() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("cluster: metering\n").unwrap();
    let filter = build_filter(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.cluster = Some(Arc::from("routed-cluster"));

    assert_eq!(filter.resolve_provider(&ctx), "routed-cluster");
}

#[test]
fn resolve_provider_empty_when_neither_present() {
    let yaml: serde_yaml::Value = serde_yaml::from_str("cluster: metering\n").unwrap();
    let filter = build_filter(&yaml).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    // No configured provider and no routed cluster (the ext-proc data path).
    let ctx = make_filter_context(&req);

    assert_eq!(filter.resolve_provider(&ctx), "");
}

// -----------------------------------------------------------------------------
// Fallback Runtime Behavior
// -----------------------------------------------------------------------------

#[tokio::test]
async fn default_username_meters_anonymous_request() {
    // Unroutable metering URL makes the balance check fail instantly;
    // fail-open (the default) still admits and stores the metering state.
    let filter = filter_from_yaml("cluster: metering\ndefault_username: \"anonymous\"\n");
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    assert!(
        !ctx.filter_state.is_empty(),
        "default_username must cause metering state to be stored"
    );
}

#[test]
fn default_model_is_used_when_no_model_was_captured() {
    let filter = filter_from_yaml("cluster: metering\ndefault_model: \"unknown\"\n");
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let ctx = make_filter_context(&req);
    let state = state_for("alice", "");

    assert_eq!(filter.resolve_report_model(&ctx, &state), "unknown");
}

#[test]
fn captured_model_wins_over_default_model() {
    let filter = filter_from_yaml("cluster: metering\ndefault_model: \"unknown\"\n");
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata(META_METERING_MODEL.to_owned(), "gpt-4".to_owned());
    let state = state_for("alice", "");

    assert_eq!(filter.resolve_report_model(&ctx, &state), "gpt-4");
}

#[test]
fn provider_resolved_public_model_wins_over_rewritten_body_model() {
    let filter = filter_from_yaml("cluster: metering\ndefault_model: \"unknown\"\n");
    let req = make_request(http::Method::POST, "/v1/messages");
    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata(MODEL_PROVIDER_CLIENT_MODEL_METADATA, "claude-sonnet-4-5");
    ctx.record_ai_metadata(META_METERING_MODEL.to_owned(), "vertex/claude-sonnet-4-5".to_owned());
    let state = state_for("alice", "");

    assert_eq!(filter.resolve_report_model(&ctx, &state), "claude-sonnet-4-5");
}

#[test]
fn provider_resolved_model_does_not_override_captured_identity_model() {
    let filter = filter_from_yaml("cluster: metering\n");
    let req = make_request(http::Method::POST, "/v1/messages");
    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata(MODEL_PROVIDER_CLIENT_MODEL_METADATA, "claude-sonnet-4-5");
    let state = state_for("alice", "tenant-model");

    assert_eq!(filter.resolve_report_model(&ctx, &state), "tenant-model");
}

#[tokio::test]
async fn provider_resolved_public_model_is_used_for_balance_check() {
    let filter = filter_from_yaml("cluster: metering\ndefault_username: \"alice\"\ndefault_model: \"unknown\"\n");
    let req = make_request(http::Method::POST, "/v1/messages");
    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata(MODEL_PROVIDER_CLIENT_MODEL_METADATA, "claude-sonnet-4-5");

    let action = filter.on_request(&mut ctx).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    let state = ctx
        .filter_state
        .values()
        .find_map(|value| value.downcast_ref::<MeteringState>())
        .expect("on_request stores metering state");
    assert_eq!(state.model, "claude-sonnet-4-5");
}

#[test]
fn empty_model_without_default_stays_empty() {
    let filter = filter_from_yaml("cluster: metering\n");
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let ctx = make_filter_context(&req);
    let state = state_for("alice", "");

    assert_eq!(filter.resolve_report_model(&ctx, &state), "");
}

#[test]
fn config_empty_prefix_fails() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
identity_header_prefix: ""
"#,
    )
    .unwrap();
    let result = build_filter(&yaml);
    assert!(result.is_err());
}

#[test]
fn config_empty_cluster_fails() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: ""
"#,
    )
    .unwrap();
    let result = build_filter(&yaml);
    assert!(result.is_err());
}

#[test]
fn config_zero_timeout_fails() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
timeout_seconds: 0
"#,
    )
    .unwrap();
    let result = build_filter(&yaml);
    assert!(result.is_err());
}

#[test]
fn config_prefix_with_invalid_header_chars_fails() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
identity_header_prefix: "x tenant "
"#,
    )
    .unwrap();
    let result = build_filter(&yaml);
    assert!(result.is_err(), "prefix with spaces must be rejected");
}

#[test]
fn config_empty_namespace_fails() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
identity_metadata_namespace: ""
"#,
    )
    .unwrap();
    let result = build_filter(&yaml);
    assert!(result.is_err(), "empty namespace must be rejected");
}

#[test]
fn config_unknown_field_fails() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
unknown_field: true
"#,
    )
    .unwrap();
    let result = build_filter(&yaml);
    assert!(result.is_err());
}

// -----------------------------------------------------------------------------
// Balance Response Parsing
// -----------------------------------------------------------------------------

#[test]
fn balance_response_has_access_continues() {
    let body = br#"{"hasAccess": true, "balance": 9000.0, "usage": 1000.0}"#;
    let action = parse_balance_result(body, billing_only(true));
    assert!(matches!(action, FilterAction::Continue));
}

#[test]
fn balance_response_no_access_rejects() {
    let body = br#"{"hasAccess": false, "balance": 0.0, "usage": 10000.0}"#;
    let action = parse_balance_result(body, billing_only(true));
    assert!(matches!(action, FilterAction::Reject(_)));
}

#[test]
fn balance_response_invalid_json_fail_open() {
    let body = b"not json";
    let action = parse_balance_result(body, billing_only(true));
    assert!(matches!(action, FilterAction::Continue));
}

#[test]
fn balance_response_invalid_json_fail_closed() {
    let body = b"not json";
    let action = parse_balance_result(body, billing_only(false));
    assert!(matches!(action, FilterAction::Reject(_)));
}

#[test]
fn balance_response_empty_body_fail_open() {
    let action = parse_balance_result(b"", billing_only(true));
    assert!(matches!(action, FilterAction::Continue));
}

#[test]
fn balance_response_empty_body_fail_closed() {
    let action = parse_balance_result(b"", billing_only(false));
    assert!(matches!(action, FilterAction::Reject(_)));
}

// -----------------------------------------------------------------------------
// Model Policy Gate
// -----------------------------------------------------------------------------

/// Policy with model-policy enforcement disabled — the legacy billing-only
/// contract, used by the tests above this section.
fn billing_only(fail_open: bool) -> AdmissionPolicy {
    AdmissionPolicy {
        billing_fail_open: fail_open,
        model_policy_check: false,
    }
}

/// Model-policy-enabled policy.
fn model_policy(billing_fail_open: bool) -> AdmissionPolicy {
    AdmissionPolicy {
        billing_fail_open,
        model_policy_check: true,
    }
}

/// Assert a rejection carries the given status and body.
fn assert_reject(action: FilterAction, status: u16, body: &str) {
    match action {
        FilterAction::Reject(rejection) => {
            assert_eq!(rejection.status, status, "unexpected rejection status");
            assert_eq!(
                rejection.body.as_deref(),
                Some(body.as_bytes()),
                "unexpected rejection body"
            );
        },
        other => panic!("expected Reject({status}) with body {body:?}, got {other:?}"),
    }
}

#[test]
fn model_policy_defaults_to_disabled() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
"#,
    )
    .unwrap();
    let filter = build_filter(&yaml).unwrap();

    assert!(!filter.model_policy_check, "model policy must default to disabled");
}

#[test]
fn model_policy_fail_open_field_is_rejected() {
    // The model gate is always fail-closed, so the removed availability
    // knob must fail config loading rather than silently widen admission.
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
model_policy_check: true
model_policy_fail_open: true
"#,
    )
    .unwrap();
    assert!(
        build_filter(&yaml).is_err(),
        "deny_unknown_fields must reject the removed model_policy_fail_open field"
    );
}

#[test]
fn model_policy_fields_parse() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
model_policy_check: true
"#,
    )
    .unwrap();
    let filter = build_filter(&yaml).unwrap();

    assert!(filter.model_policy_check);
}

#[test]
fn model_denial_rejects_despite_budget_and_billing_fail_open() {
    // The headline case of issue #1719: budget remains, the model is denied.
    let body = br#"{"hasAccess": true, "modelAllowed": false}"#;
    let action = parse_balance_result(body, model_policy(true));
    assert_reject(action, 403, "model not allowed for this user");
}

#[test]
fn model_denial_takes_precedence_over_budget_exhaustion() {
    let body = br#"{"hasAccess": false, "modelAllowed": false}"#;
    let action = parse_balance_result(body, model_policy(false));
    assert_reject(action, 403, "model not allowed for this user");
}

#[test]
fn budget_denial_with_model_allow_rejects_429() {
    let body = br#"{"hasAccess": false, "modelAllowed": true}"#;
    let action = parse_balance_result(body, model_policy(true));
    assert_reject(action, 429, "token budget exhausted");
}

#[test]
fn model_and_budget_allow_continues() {
    let body = br#"{"hasAccess": true, "modelAllowed": true}"#;
    let action = parse_balance_result(body, model_policy(false));
    assert!(
        matches!(action, FilterAction::Continue),
        "both gates allow, so the request continues"
    );
}

#[test]
fn missing_model_verdict_fails_closed_when_policy_enabled() {
    // A legacy response carrying only `hasAccess` leaves the model gate
    // without a verdict — never an implicit allow, and never admitted by
    // the billing gate failing open.
    let body = br#"{"hasAccess": true}"#;
    let action = parse_balance_result(body, model_policy(true));
    assert_reject(action, 503, "metering system unavailable");
}

#[test]
fn null_and_wrong_typed_model_verdicts_are_unavailable() {
    for body in [
        r#"{"hasAccess": true, "modelAllowed": null}"#,
        r#"{"hasAccess": true, "modelAllowed": "yes"}"#,
        r#"{"hasAccess": true, "modelAllowed": 1}"#,
    ] {
        let action = parse_balance_result(body.as_bytes(), model_policy(true));
        assert_reject(action, 503, "metering system unavailable");
    }
}

#[test]
fn wrong_typed_model_verdict_preserves_budget_verdict() {
    // Per-gate parsing: an unusable `modelAllowed` must not discard a valid
    // explicit budget denial.
    let body = br#"{"hasAccess": false, "modelAllowed": "yes"}"#;
    let action = parse_balance_result(body, model_policy(true));
    assert_reject(action, 429, "token budget exhausted");
}

#[test]
fn billing_fail_open_with_model_gate_rejects_on_unusable_payload() {
    // Independence check: billing fail-open must not drag the model gate
    // open — and the model gate can no longer be configured open at all.
    let action = parse_balance_result(b"", model_policy(true));
    assert_reject(action, 503, "metering system unavailable");
}

// -----------------------------------------------------------------------------
// Availability — Transport-Level Callout Failures (issue #1719 coverage)
// -----------------------------------------------------------------------------

/// A synthetic metering callout response.
fn sub_response(status: u16, body: &str) -> SubResponse {
    SubResponse {
        status,
        version: http::Version::HTTP_11,
        headers: http::HeaderMap::new(),
        trailers: None,
        body: Bytes::copy_from_slice(body.as_bytes()),
    }
}

/// A model-policy filter with the given billing availability policy;
/// The metering cluster points to a closed port because these tests inject the
/// callout result directly.
fn availability_filter(billing_fail_open: bool) -> ExternalMeteringFilter {
    filter_from_yaml(&format!(
        "cluster: metering\nfail_open: {billing_fail_open}\nmodel_policy_check: true\n"
    ))
}

/// Every transport-level failure leaves both gates without verdicts, so
/// billing fail-open with the always-fail-closed model gate must reject
/// with 503.
#[test]
fn model_gate_fails_closed_on_timeout_despite_billing_fail_open() {
    let filter = availability_filter(true);
    let action = filter.interpret_balance(Err(SubRequestError::DeadlineExceeded.into()));
    assert_reject(action, 503, "metering system unavailable");
}

#[test]
fn model_gate_fails_closed_on_non_2xx_despite_billing_fail_open() {
    let filter = availability_filter(true);
    let action = filter.interpret_balance(Ok(sub_response(500, "internal error")));
    assert_reject(action, 503, "metering system unavailable");
}

#[test]
fn model_gate_fails_closed_on_oversized_response_despite_billing_fail_open() {
    // A metering response above the 64 KiB callout cap is truncated by the
    // transport and surfaces as a `ResponseTooLarge` error, never as
    // verdicts.
    let filter = availability_filter(true);
    let action = filter.interpret_balance(Err(SubRequestError::ResponseTooLarge {
        actual: MAX_CALLOUT_RESPONSE_BYTES + 1,
        limit: MAX_CALLOUT_RESPONSE_BYTES,
    }
    .into()));
    assert_reject(action, 503, "metering system unavailable");
}

#[test]
fn transport_failures_reject_under_the_model_gate_regardless_of_billing() {
    // The model gate is always fail-closed, so a shared callout failure
    // rejects with 503 no matter how the billing gate is configured.
    let make_failure = |case: usize| match case {
        0 => Err(SubRequestError::DeadlineExceeded.into()),
        1 => Err(SubRequestError::ResponseTooLarge {
            actual: MAX_CALLOUT_RESPONSE_BYTES + 1,
            limit: MAX_CALLOUT_RESPONSE_BYTES,
        }
        .into()),
        _ => Ok(sub_response(503, "overloaded")),
    };
    for case in 0..3 {
        for billing_fail_open in [true, false] {
            let filter = availability_filter(billing_fail_open);
            assert_reject(
                filter.interpret_balance(make_failure(case)),
                503,
                "metering system unavailable",
            );
        }
    }
}

#[test]
fn transport_failures_never_authorize_an_explicit_denial_path() {
    // Sanity: an explicit `modelAllowed: false` on a usable 2xx payload still
    // wins over every availability policy.
    let filter = availability_filter(true);
    let action = filter.interpret_balance(Ok(sub_response(200, r#"{"hasAccess": true, "modelAllowed": false}"#)));
    assert_reject(action, 403, "model not allowed for this user");
}

#[test]
fn policy_disabled_preserves_legacy_missing_verdict_behavior() {
    let body = br#"{"hasAccess": true}"#;
    let action = parse_balance_result(body, billing_only(true));
    assert!(
        matches!(action, FilterAction::Continue),
        "policy disabled: a missing modelAllowed must not affect admission"
    );
}

#[test]
fn verdicts_extract_both_fields() {
    let verdicts = parse_balance_verdicts(br#"{"hasAccess": true, "modelAllowed": false}"#);
    assert_eq!(
        verdicts.has_access,
        Some(true),
        "hasAccess must be extracted when present"
    );
    assert_eq!(
        verdicts.model_allowed,
        Some(false),
        "modelAllowed must be extracted when present"
    );
}

#[test]
fn verdicts_treat_missing_fields_as_unavailable() {
    let verdicts = parse_balance_verdicts(br#"{"hasAccess": true}"#);
    assert_eq!(
        verdicts.has_access,
        Some(true),
        "hasAccess must survive a missing modelAllowed"
    );
    assert_eq!(
        verdicts.model_allowed, None,
        "a missing modelAllowed leaves the model gate without a verdict"
    );
}

#[test]
fn verdicts_treat_wrong_types_as_unavailable() {
    let verdicts = parse_balance_verdicts(br#"{"hasAccess": "true", "modelAllowed": 7}"#);
    assert_eq!(
        verdicts.has_access, None,
        "a wrongly typed hasAccess is unavailable, not false"
    );
    assert_eq!(
        verdicts.model_allowed, None,
        "a wrongly typed modelAllowed is unavailable, not false"
    );
}

#[test]
fn verdicts_on_unparseable_body_are_all_unavailable() {
    for body in ["", "not json", r#"{"truncated:"#] {
        let verdicts = parse_balance_verdicts(body.as_bytes());
        assert_eq!(
            verdicts.has_access, None,
            "an unparseable body leaves hasAccess without a verdict"
        );
        assert_eq!(
            verdicts.model_allowed, None,
            "an unparseable body leaves modelAllowed without a verdict"
        );
    }
}

#[test]
fn verdicts_treat_duplicate_gate_keys_as_unavailable() {
    // serde's object map collapses duplicate names to the last value; an
    // ambiguous payload must not authorize through the surviving winner.
    let verdicts = parse_balance_verdicts(br#"{"hasAccess": false, "hasAccess": true}"#);
    assert_eq!(
        verdicts.has_access, None,
        "a duplicated hasAccess is unavailable, not the last value"
    );
    assert_eq!(verdicts.model_allowed, None);

    // Escape spellings decode to the same member name and count as duplicates.
    let verdicts = parse_balance_verdicts(br#"{"modelAllowed": true, "model\u0041llowed": false}"#);
    assert_eq!(
        verdicts.model_allowed, None,
        "an escaped duplicate spelling is still a duplicate"
    );
    assert_eq!(verdicts.has_access, None);
}

#[test]
fn verdicts_duplicate_gate_key_discards_only_that_gate() {
    let verdicts = parse_balance_verdicts(br#"{"hasAccess": true, "hasAccess": true, "modelAllowed": false}"#);
    assert_eq!(
        verdicts.has_access, None,
        "a duplicated hasAccess is unavailable for the budget gate alone"
    );
    assert_eq!(
        verdicts.model_allowed,
        Some(false),
        "a valid modelAllowed survives a duplicated hasAccess"
    );
}

#[test]
fn verdicts_read_a_single_escaped_gate_key() {
    let verdicts = parse_balance_verdicts(br#"{"has\u0041ccess": true}"#);
    assert_eq!(
        verdicts.has_access,
        Some(true),
        "one escaped spelling of hasAccess is unambiguous and still a verdict"
    );
}

#[test]
fn balance_response_duplicate_has_access_fail_closed_rejects() {
    // The last value would admit the request; a duplicate key must not.
    let body = br#"{"hasAccess": false, "hasAccess": true, "balance": 9000.0}"#;
    let action = parse_balance_result(body, billing_only(false));
    assert!(
        matches!(action, FilterAction::Reject(_)),
        "a duplicated hasAccess must not admit under fail_open: false"
    );
}

#[test]
fn balance_response_duplicate_model_allowed_rejects_despite_billing_fail_open() {
    // The model gate is always fail-closed, so a duplicated modelAllowed
    // must reject even when the billing gate fails open.
    let body = br#"{"hasAccess": true, "modelAllowed": true, "modelAllowed": false}"#;
    let action = parse_balance_result(body, model_policy(true));
    assert!(
        matches!(action, FilterAction::Reject(_)),
        "a duplicated modelAllowed must not admit, even with billing fail_open: true"
    );
}

// -----------------------------------------------------------------------------
// Model Policy — Request Phase
// -----------------------------------------------------------------------------

fn model_policy_filter_yaml(extra: &str) -> serde_yaml::Value {
    serde_yaml::from_str(&format!(
        r#"
cluster: metering
fail_open: true
identity_header_prefix: "x-tenant-"
default_username: "anonymous"
default_model: "unknown"
model_policy_check: true
{extra}
"#
    ))
    .unwrap()
}

/// Serve one canned entitlement response admitting both gates on an
/// ephemeral loopback port, returning that port. The model gate is always
/// fail-closed, so admission paths need a live verdict; single-shot server
/// pattern mirroring `gcp/tests.rs`.
fn spawn_admitting_metering() -> u16 {
    use std::io::{Read as _, Write as _};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0_u8; 4096];
        let _ = stream.read(&mut buf).unwrap();
        let body = r#"{"hasAccess": true, "modelAllowed": true}"#;
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(response.as_bytes()).unwrap();
    });
    port
}

#[tokio::test]
async fn model_policy_rejects_missing_identity_before_callout() {
    // Reporting defaults must not stand in for a trusted identity when the
    // model gate is enabled; the skip-metering path must not bypass it either.
    let filter = build_filter(&model_policy_filter_yaml("")).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert_reject(action, 403, "tenant identity required for model authorization");
}

#[tokio::test]
async fn model_policy_rejects_unresolvable_model() {
    // `default_model` is a reporting fallback only — it must never be
    // authorized in place of the actual requested model.
    let filter = build_filter(&model_policy_filter_yaml("")).unwrap();
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers
        .insert("x-tenant-username", http::HeaderValue::from_static("alice"));
    let mut ctx = make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert_reject(action, 403, "request model required for model authorization");
}

#[tokio::test]
async fn model_policy_resolves_model_from_buffered_body() {
    let port = spawn_admitting_metering();
    let filter = build_filter_at(&model_policy_filter_yaml(""), &format!("127.0.0.1:{port}")).unwrap();
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers
        .insert("x-tenant-username", http::HeaderValue::from_static("alice"));
    let mut ctx = make_filter_context(&req);
    ctx.buffered_request_body = Some(Bytes::from_static(br#"{"model": "gpt-4o", "messages": []}"#));

    // The admitting metering service returns allow verdicts for both gates.
    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "both gates allow through the live admitting metering service"
    );
    let state = ctx
        .filter_state
        .get(&0)
        .and_then(|s| s.downcast_ref::<MeteringState>())
        .expect("state should be stored after the callout");
    assert_eq!(
        state.model, "gpt-4o",
        "the public body model must be resolved for the preflight"
    );
    assert_eq!(state.username, "alice");
}

#[tokio::test]
async fn model_policy_rejects_identity_model_conflicting_with_client_model() {
    // Regression for the divergence the model gate must close: a trusted
    // identity claim naming model A while `model_to_provider` recorded (and
    // the provider will receive) requested model B must not authorize A.
    let filter = build_filter(&model_policy_filter_yaml("")).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert("x-tenant-model".to_owned(), "identity-model".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert(MODEL_PROVIDER_CLIENT_MODEL_METADATA, "requested-model")
        .unwrap();

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert_reject(action, 403, "conflicting model inputs for model authorization");
    assert!(
        ctx.filter_state.is_empty(),
        "a model conflict must reject before any balance callout stores state"
    );
}

#[tokio::test]
async fn model_policy_rejects_identity_model_conflicting_with_body_model() {
    let filter = build_filter(&model_policy_filter_yaml("")).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert("x-tenant-model".to_owned(), "identity-model".to_owned())
        .unwrap();
    ctx.buffered_request_body = Some(Bytes::from_static(br#"{"model": "body-model", "messages": []}"#));

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert_reject(action, 403, "conflicting model inputs for model authorization");
}

#[tokio::test]
async fn model_policy_rejects_escaped_body_model_value_alongside_identity_model() {
    // Regression: an undecodable body model must not read as model-absent.
    // The provider decodes the member to `gpt-4o`, so authorizing the
    // trusted identity claim `gpt-4o-mini` would admit a request for a
    // model the preflight never compared.
    let filter = build_filter(&model_policy_filter_yaml("")).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert("x-tenant-model".to_owned(), "gpt-4o-mini".to_owned())
        .unwrap();
    ctx.buffered_request_body = Some(Bytes::from_static(br#"{"model":"gpt\u002d4o","messages":[]}"#));

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert_reject(action, 403, "conflicting model inputs for model authorization");
    assert!(
        ctx.filter_state.is_empty(),
        "an unusable body model must reject before any balance callout stores state"
    );
}

#[tokio::test]
async fn model_policy_rejects_duplicate_body_model_keys_alongside_identity_model() {
    // Regression: duplicate `model` keys leave the provider's parser to pick
    // a winner, so neither value may be authorized against the identity
    // claim — including when one of them agrees with it.
    let filter = build_filter(&model_policy_filter_yaml("")).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert("x-tenant-model".to_owned(), "gpt-4o-mini".to_owned())
        .unwrap();
    ctx.buffered_request_body = Some(Bytes::from_static(
        br#"{"model":"gpt-4o-mini","model":"gpt-4o","messages":[]}"#,
    ));

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert_reject(action, 403, "conflicting model inputs for model authorization");
    assert!(
        ctx.filter_state.is_empty(),
        "ambiguous duplicate model keys must reject before any balance callout stores state"
    );
}

#[tokio::test]
async fn model_policy_rejects_escaped_body_model_key_alongside_identity_model() {
    // An escaped key spelling still names `model`, so its value is a real
    // model source and must conflict-check like a plain spelling.
    let filter = build_filter(&model_policy_filter_yaml("")).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert("x-tenant-model".to_owned(), "gpt-4o-mini".to_owned())
        .unwrap();
    ctx.buffered_request_body = Some(Bytes::from_static(br#"{ "stream": true, "\u006dodel": "gpt-4o" }"#));

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert_reject(action, 403, "conflicting model inputs for model authorization");
}

#[tokio::test]
async fn model_policy_allows_absent_body_model_alongside_identity_model() {
    // Control for the unusable-body rejections: a body with no `model`
    // member at all is genuinely absent, so the identity model alone
    // authorizes (here through the admitting metering service).
    let port = spawn_admitting_metering();
    let filter = build_filter_at(&model_policy_filter_yaml(""), &format!("127.0.0.1:{port}")).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert("x-tenant-model".to_owned(), "gpt-4o-mini".to_owned())
        .unwrap();
    ctx.buffered_request_body = Some(Bytes::from_static(br#"{"prompt": "hi"}"#));

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a body without a model member is absent, not conflicting"
    );
    let state = ctx
        .filter_state
        .get(&0)
        .and_then(|s| s.downcast_ref::<MeteringState>())
        .expect("state should be stored after the callout");
    assert_eq!(
        state.model, "gpt-4o-mini",
        "an absent body model must leave the identity model authoritative"
    );
}

/// Build a valid JSON body carrying `gpt-4o`, padded to exactly `len` bytes.
fn padded_json_body(len: usize) -> Bytes {
    let prefix = br#"{"model":"gpt-4o","pad":""#;
    let suffix = br#""}"#;
    let mut body = prefix.to_vec();
    body.extend(std::iter::repeat_n(b'x', len - prefix.len() - suffix.len()));
    body.extend_from_slice(suffix);
    Bytes::from(body)
}

#[tokio::test]
async fn model_policy_rejects_body_above_pre_read_bound_regardless_of_pipeline_buffers() {
    // The pipeline merges `StreamBuffer` limits by keeping the largest
    // requested bound, so another filter can raise (or remove) the cap the
    // framework enforces on this filter's behalf. The documented bound must
    // hold regardless: the filter rejects the oversized buffer itself,
    // before any callout.
    let filter = build_filter(&model_policy_filter_yaml("")).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();
    ctx.buffered_request_body = Some(Bytes::from(vec![b'x'; DEFAULT_JSON_BODY_MAX_BYTES + 1]));

    let action = filter.on_request(&mut ctx).await.unwrap();
    match action {
        FilterAction::Reject(rejection) => {
            assert_eq!(
                rejection.status, 413,
                "a body above the pre-read bound must reject with 413"
            );
            assert_eq!(
                rejection.body, None,
                "the 413 mirrors the framework's bare pre-read overflow rejection"
            );
        },
        other => panic!("expected Reject(413) for an oversized body, got {other:?}"),
    }
    assert!(
        ctx.filter_state.is_empty(),
        "an oversized body must reject before any balance callout stores state"
    );
}

#[tokio::test]
async fn model_policy_allows_body_at_pre_read_bound() {
    // Control: a body exactly at the bound is within the documented cap and
    // must flow through the admitting metering service, not reject.
    let port = spawn_admitting_metering();
    let filter = build_filter_at(&model_policy_filter_yaml(""), &format!("127.0.0.1:{port}")).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();
    ctx.buffered_request_body = Some(padded_json_body(DEFAULT_JSON_BODY_MAX_BYTES));

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a body exactly at the pre-read bound is within the cap, not above it"
    );
    let state = ctx
        .filter_state
        .get(&0)
        .and_then(|s| s.downcast_ref::<MeteringState>())
        .expect("state should be stored after the callout");
    assert_eq!(
        state.model, "gpt-4o",
        "the at-bound body's model must still resolve for the preflight"
    );
}

#[tokio::test]
async fn model_policy_ignores_body_once_client_model_is_recorded() {
    // `model_to_provider` records the client-facing model and rewrites the
    // buffered body to the provider target during the pre-read, so by the
    // time this filter's request hook runs the body legitimately names a
    // different (provider) model. The body is not a comparison source once
    // a client-facing model exists: the preflight must authorize the
    // client-facing alias — the model the provider rewrite preserves.
    let port = spawn_admitting_metering();
    let filter = build_filter_at(&model_policy_filter_yaml(""), &format!("127.0.0.1:{port}")).unwrap();
    let req = make_request(http::Method::POST, "/v1/messages");
    let mut ctx = make_filter_context(&req);
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert(MODEL_PROVIDER_CLIENT_MODEL_METADATA, "claude-sonnet-4-5")
        .unwrap();
    // The body as it looks after model_to_provider rewrote it to the target.
    ctx.buffered_request_body = Some(Bytes::from_static(
        br#"{"model": "claude-sonnet-4-5@20250929", "messages": []}"#,
    ));

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "a provider-side rewrite is not a model conflict; the admitting service authorizes it"
    );
    let state = ctx
        .filter_state
        .get(&0)
        .and_then(|s| s.downcast_ref::<MeteringState>())
        .expect("state should be stored after the callout");
    assert_eq!(
        state.model, "claude-sonnet-4-5",
        "the preflight must authorize the client-facing alias, never the provider target"
    );
}

#[tokio::test]
async fn model_policy_agreeing_model_sources_authorize_the_requested_model() {
    // The positive direction of non-divergence: when every source names the
    // same model, the preflight authorizes exactly that model — the one the
    // provider receives (modulo the provider-side rewrite, which preserves
    // the client-facing alias). No client-model metadata is recorded, so
    // the body's model is a comparison source alongside the identity claim
    // (the preceding test is the control for a completed rewrite).
    let port = spawn_admitting_metering();
    let filter = build_filter_at(&model_policy_filter_yaml(""), &format!("127.0.0.1:{port}")).unwrap();
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert("x-tenant-model".to_owned(), "requested-model".to_owned())
        .unwrap();
    ctx.buffered_request_body = Some(Bytes::from_static(br#"{"model": "requested-model", "messages": []}"#));

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "agreeing sources must be admitted by the authorizing service"
    );
    let state = ctx
        .filter_state
        .get(&0)
        .and_then(|s| s.downcast_ref::<MeteringState>())
        .expect("state should be stored after the callout");
    assert_eq!(
        state.model, "requested-model",
        "the preflight must authorize the model every source agrees on"
    );
}

#[tokio::test]
async fn model_policy_disabled_preserves_identity_model_precedence_for_reporting() {
    // Legacy contract: without enforcement, a conflicting identity model
    // still wins for metering attribution — no rejection, no comparison.
    let filter = filter_from_yaml("cluster: metering\nfail_open: true\nidentity_header_prefix: \"x-tenant-\"\n");
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert("x-tenant-model".to_owned(), "identity-model".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert(MODEL_PROVIDER_CLIENT_MODEL_METADATA, "requested-model")
        .unwrap();

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "policy disabled: conflicting sources must not reject, the legacy contract is unchanged"
    );
    let state = ctx
        .filter_state
        .get(&0)
        .and_then(|s| s.downcast_ref::<MeteringState>())
        .expect("state should be stored after the callout");
    assert_eq!(
        state.model, "identity-model",
        "policy disabled: the trusted identity model remains the reporting attribution"
    );
}

#[tokio::test]
async fn model_policy_verified_identity_model_wins_over_forged_header() {
    let port = spawn_admitting_metering();
    let filter = build_filter_at(&model_policy_filter_yaml(""), &format!("127.0.0.1:{port}")).unwrap();
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    // Forged raw header, lower trust tier than verified metadata.
    req.headers
        .insert("x-tenant-model", http::HeaderValue::from_static("forged-model"));
    req.headers
        .insert("x-tenant-username", http::HeaderValue::from_static("alice"));
    let mut ctx = make_filter_context(&req);
    // A verification filter mapped both claims; the raw forged model header
    // is in a lower trust tier and must be ignored entirely.
    ctx.filter_metadata
        .insert("x-tenant-model".to_owned(), "verified-model".to_owned())
        .unwrap();
    ctx.filter_metadata
        .insert("x-tenant-username".to_owned(), "alice".to_owned())
        .unwrap();

    let action = filter.on_request(&mut ctx).await.unwrap();
    assert!(
        matches!(action, FilterAction::Continue),
        "the verified identity model must be admitted by the authorizing service"
    );
    let state = ctx
        .filter_state
        .get(&0)
        .and_then(|s| s.downcast_ref::<MeteringState>())
        .expect("state should be stored after the callout");
    assert_eq!(
        state.model, "verified-model",
        "a forged raw model header must never override verified identity metadata"
    );
}

#[test]
fn request_body_mode_is_stream_buffer_when_model_policy_enabled() {
    let filter = build_filter(&model_policy_filter_yaml("")).unwrap();
    assert!(
        matches!(
            filter.request_body_mode(),
            BodyMode::StreamBuffer {
                max_bytes: Some(DEFAULT_JSON_BODY_MAX_BYTES)
            }
        ),
        "the pre-read bound must be the standard JSON body maximum, not an arbitrary cap"
    );
}

#[test]
fn request_body_mode_is_stream_when_model_policy_disabled() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        r#"
cluster: metering
"#,
    )
    .unwrap();
    let filter = build_filter(&yaml).unwrap();
    assert!(matches!(filter.request_body_mode(), BodyMode::Stream));
}

// -----------------------------------------------------------------------------
// URL Construction
// -----------------------------------------------------------------------------

#[test]
fn balance_url_encodes_special_chars() {
    let url = build_balance_path("/billing", "user@example.com", "inference-tokens", "gpt-4o");
    assert!(url.contains("user%40example.com"), "@ should be encoded: {url}");
    assert!(url.contains("inference-tokens"), "hyphens should not be encoded: {url}");
    assert!(url.contains("gpt-4o"), "hyphens in model should not be encoded: {url}");
}

#[test]
fn balance_url_strips_trailing_slash() {
    let url = build_balance_path("/billing/", "testuser", "tokens", "llama");
    assert!(url.starts_with("/billing/api/"));
    assert!(!url.contains("//api/"));
}

// -----------------------------------------------------------------------------
// CloudEvent Construction
// -----------------------------------------------------------------------------

#[test]
fn usage_event_has_correct_structure() {
    let state = state_for("testuser", "gpt-4");
    let tokens = TokenCounts {
        input: 100,
        output: 50,
        total: 150,
        cache_read: 80,
        cache_write: 20,
        reasoning: 30,
        ..TokenCounts::default()
    };

    let event = build_usage_event(&event_ctx("evt-1", &state), tokens);

    assert_eq!(event["specversion"], "1.0");
    assert_eq!(event["type"], CE_TYPE_USAGE);
    assert_eq!(event["subject"], "testuser");
    assert_eq!(event["data"]["prompt_tokens"], 100);
    assert_eq!(event["data"]["completion_tokens"], 50);
    assert_eq!(event["data"]["total_tokens"], 150);
    assert_eq!(event["data"]["cached_input_tokens"], 80);
    assert_eq!(event["data"]["cache_creation_tokens"], 20);
    assert_eq!(event["data"]["reasoning_tokens"], 30);
    assert_eq!(event["data"]["duration_ms"], 500);
    assert_eq!(event["data"]["model"], "gpt-4");
    assert_eq!(event["data"]["organization_id"], "org-1");
    assert_eq!(event["data"]["cost_center"], "cc-42");
}

#[test]
fn usage_event_carries_reasoning_tokens() {
    let state = state_for("testuser", "o1");
    let tokens = TokenCounts {
        input: 10,
        output: 90,
        total: 100,
        cache_read: 0,
        cache_write: 0,
        reasoning: 64,
        ..TokenCounts::default()
    };

    let event = build_usage_event(&event_ctx("evt-r", &state), tokens);

    assert_eq!(
        event["data"]["reasoning_tokens"], 64,
        "reasoning tokens published by token_count must reach the usage CloudEvent"
    );
}

#[test]
fn token_counts_read_includes_reasoning() {
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata(META_TOKEN_REASONING.to_owned(), "17".to_owned());

    let tokens = TokenCounts::read(&ctx);

    assert_eq!(
        tokens.reasoning, 17,
        "TokenCounts::read must pick up the token.reasoning key"
    );
}

#[test]
fn token_counts_read_defaults_reasoning_to_zero() {
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let ctx = make_filter_context(&req);

    let tokens = TokenCounts::read(&ctx);

    assert_eq!(
        tokens.reasoning, 0,
        "absent token.reasoning must read as zero, not error"
    );
}

#[test]
fn usage_event_carries_shared_quota_audit_fields() {
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let filter_ctx = make_filter_context(&req);
    let tokens = TokenCounts::read_with_policy(&filter_ctx, quota_snapshot_fixture());
    let state = state_for("testuser", "gpt-4");

    let event = build_usage_event(&event_ctx("evt-quota", &state), tokens);

    assert_eq!(event["data"]["quota_value"], 55);
    assert_eq!(event["data"]["quota_formula"], "weighted-quota-v1");
    assert_eq!(event["data"]["quota_unit"], "quota_units");
    assert_eq!(event["data"]["quota_status"], "evaluated");
    assert_eq!(event["data"]["quota_usage"]["input"]["uncached"], 12);
    assert_eq!(event["data"]["quota_usage"]["reported"]["cache_read"], false);
    assert_eq!(event["data"]["quota_context"]["route"], "chat");
    assert_eq!(event["data"]["quota_context"]["backend"], "openai-primary");
}

/// Build the exact typed PPE snapshot retained by metering for auditing.
fn quota_snapshot_fixture() -> PolicyQuotaSnapshot {
    PolicyQuotaSnapshot {
        value: Some(55),
        formula: Some("weighted-quota-v1".to_owned()),
        unit: Some("quota_units".to_owned()),
        status: Some("evaluated".to_owned()),
        usage: Some(
            serde_json::from_str(
            r#"{"input":{"total":12,"uncached":12,"cache_read":0,"cache_write":0},"output":{"total":3,"visible":3,"reasoning":0},"total":15,"unclassified":0,"typed":true,"reported":{"input":true,"output":true,"total":true,"cache_read":false,"cache_write":false,"reasoning":false}}"#,
        )
            .unwrap(),
        ),
        context: Some(
            serde_json::from_str(
            r#"{"route":"chat","backend":"openai-primary","provider":"openai","model":"gpt-4"}"#,
        )
            .unwrap(),
        ),
    }
}

#[test]
fn error_event_has_correct_structure() {
    let mut state = state_for("testuser", "gpt-4");
    state.is_error = true;
    state.response_status = 500;

    let event = build_error_event(&event_ctx("evt-2", &state));

    assert_eq!(event["type"], CE_TYPE_ERROR);
    assert_eq!(event["data"]["status_code"], 500);
    assert_eq!(event["data"]["user"], "testuser");
    assert_eq!(event["data"]["organization_id"], "org-1");
    assert_eq!(event["data"]["cost_center"], "cc-42");
}

#[test]
fn absent_organization_and_cost_center_emit_empty_strings() {
    let mut state = state_for("testuser", "gpt-4");
    state.organization_id.clear();
    state.cost_center.clear();

    let event = build_usage_event(
        &event_ctx("evt-empty", &state),
        TokenCounts {
            input: 1,
            output: 1,
            total: 2,
            cache_read: 0,
            cache_write: 0,
            reasoning: 0,
            ..TokenCounts::default()
        },
    );

    assert_eq!(event["data"]["organization_id"], "");
    assert_eq!(event["data"]["cost_center"], "");
}

// -----------------------------------------------------------------------------
// Identity Header Capture
// -----------------------------------------------------------------------------

#[test]
fn captures_tenant_headers_with_default_prefix() {
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers.insert("x-tenant-username", "alice".parse().unwrap());
    req.headers.insert("x-tenant-group", "engineering".parse().unwrap());
    req.headers.insert("x-tenant-subscription", "sub-42".parse().unwrap());
    req.headers.insert("x-tenant-model", "gpt-4".parse().unwrap());
    req.headers.insert("x-tenant-organization-id", "org-9".parse().unwrap());
    req.headers.insert("x-tenant-cost-center", "cc-7".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    let state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    assert_eq!(state.username, "alice");
    assert_eq!(state.group, "engineering");
    assert_eq!(state.subscription, "sub-42");
    assert_eq!(state.model, "gpt-4");
    assert_eq!(state.organization_id, "org-9");
    assert_eq!(state.cost_center, "cc-7");
}

#[test]
fn strips_identity_and_auth_headers() {
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers.insert("x-tenant-username", "alice".parse().unwrap());
    req.headers.insert("authorization", "Bearer sk-test".parse().unwrap());
    req.headers.insert("x-tenant-organization-id", "org-9".parse().unwrap());
    req.headers.insert("x-tenant-cost-center", "cc-7".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    let _state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    let removed: Vec<&str> = ctx.request_headers_to_remove.iter().map(HeaderName::as_str).collect();
    assert!(removed.contains(&"x-tenant-username"));
    assert!(removed.contains(&"x-tenant-organization-id"));
    assert!(removed.contains(&"x-tenant-cost-center"));
    assert!(removed.contains(&"authorization"));
    assert!(removed.contains(&"x-api-key"));
}

#[test]
fn identity_claims_configured_but_no_extension_falls_through_to_headers() {
    // Tier 0 is only consulted when a policy/auth filter published an
    // AuthenticatedIdentity. With the claims configured but no such extension
    // (the common case for a request the policy engine did not authenticate),
    // capture must fall through to the lower tiers rather than yielding an
    // empty identity. End-to-end tier-0 resolution is covered by the
    // external_metering_policy_engine integration test, since the extension's
    // constructor is private to Praxis core.
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers.insert("x-tenant-username", "alice".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    let state = capture_identity(
        &mut ctx,
        "x-tenant-",
        "identity",
        Some("preferred_username"),
        Some("groups"),
    );

    assert_eq!(
        state.username, "alice",
        "header identity must survive when no extension is present"
    );
}

#[test]
fn custom_prefix_captures_correctly() {
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers.insert("x-myco-username", "bob".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    let state = capture_identity(&mut ctx, "x-myco-", "identity", None, None);

    assert_eq!(state.username, "bob");
}

#[test]
fn missing_username_returns_empty() {
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    let state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    assert!(state.username.is_empty());
}

#[test]
fn verified_identity_ignores_forged_headers_and_guard_metadata() {
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    // Client-forged headers alongside a valid JWT.
    req.headers
        .insert("x-tenant-subscription", "sub-forged".parse().unwrap());
    req.headers.insert("x-tenant-model", "model-forged".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    // Verified claims written by an authentication filter (unnamespaced).
    ctx.record_ai_metadata("x-tenant-username".to_owned(), "alice".to_owned());
    ctx.record_ai_metadata("x-tenant-group".to_owned(), "engineering".to_owned());
    // Guard-captured copies of the forged headers (namespaced).
    ctx.record_ai_metadata("identity.x-tenant-subscription".to_owned(), "sub-forged".to_owned());
    ctx.record_ai_metadata("identity.x-tenant-model".to_owned(), "model-forged".to_owned());

    let state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    assert_eq!(state.username, "alice");
    assert_eq!(state.group, "engineering");
    assert!(
        state.subscription.is_empty(),
        "forged subscription must be ignored when identity is verified: {}",
        state.subscription
    );
    assert!(
        state.model.is_empty(),
        "forged model must be ignored when identity is verified: {}",
        state.model
    );
}

#[test]
fn verified_billing_identity_ignores_forged_org_and_cost_center() {
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers
        .insert("x-tenant-organization-id", "org-forged".parse().unwrap());
    req.headers.insert("x-tenant-cost-center", "cc-forged".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata("x-tenant-organization-id".to_owned(), "org-verified".to_owned());
    ctx.record_ai_metadata("x-tenant-cost-center".to_owned(), "cc-verified".to_owned());
    ctx.record_ai_metadata("identity.x-tenant-organization-id".to_owned(), "org-forged".to_owned());
    ctx.record_ai_metadata("identity.x-tenant-cost-center".to_owned(), "cc-forged".to_owned());

    let state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    assert_eq!(state.organization_id, "org-verified");
    assert_eq!(state.cost_center, "cc-verified");
}

#[test]
fn guard_metadata_supplies_identity_without_verified_claims() {
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata("identity.x-tenant-username".to_owned(), "bob".to_owned());
    ctx.record_ai_metadata("identity.x-tenant-group".to_owned(), "ml".to_owned());
    ctx.record_ai_metadata("identity.x-tenant-subscription".to_owned(), "sub-7".to_owned());
    ctx.record_ai_metadata("identity.x-tenant-model".to_owned(), "claude-3".to_owned());

    let state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    assert_eq!(state.username, "bob");
    assert_eq!(state.group, "ml");
    assert_eq!(state.subscription, "sub-7");
    assert_eq!(state.model, "claude-3");
}

#[test]
fn partial_verified_identity_blocks_lower_tiers() {
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers
        .insert("x-tenant-username", "header-mallory".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    // An auth filter that maps only the group claim, no username.
    ctx.record_ai_metadata("x-tenant-group".to_owned(), "engineering".to_owned());
    // Guard-captured copy of a forged subscription.
    ctx.record_ai_metadata("identity.x-tenant-subscription".to_owned(), "sub-forged".to_owned());

    let state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    assert_eq!(state.group, "engineering", "verified group must survive");
    assert!(
        state.subscription.is_empty(),
        "guard metadata must not extend a partially verified identity: {}",
        state.subscription
    );
    assert!(
        state.username.is_empty(),
        "raw header must not extend a partially verified identity"
    );
}

#[test]
fn custom_namespace_supplies_guard_identity() {
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata("tenant-meta.x-tenant-username".to_owned(), "bob".to_owned());

    let state = capture_identity(&mut ctx, "x-tenant-", "tenant-meta", None, None);

    assert_eq!(state.username, "bob", "configured namespace must resolve tier 2");
}

#[test]
fn multi_value_identity_header_is_fully_stripped() {
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers.insert("x-tenant-username", "alice".parse().unwrap());
    req.headers.append("x-tenant-username", "mallory".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    let state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    assert_eq!(state.username, "alice", "first value wins during capture");
    let removed: Vec<&str> = ctx.request_headers_to_remove.iter().map(HeaderName::as_str).collect();
    assert!(
        removed.contains(&"x-tenant-username"),
        "the duplicated header name must be marked for removal (removing a name drops every value): {removed:?}"
    );
}

#[test]
fn guard_identity_blocks_raw_header_fallback() {
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    // Raw header not captured by the guard — anomalous, must not
    // be trusted once any metadata identity exists.
    req.headers.insert("x-tenant-subscription", "raw-sub".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata("identity.x-tenant-username".to_owned(), "bob".to_owned());

    let state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    assert_eq!(state.username, "bob");
    assert!(
        state.subscription.is_empty(),
        "raw header must be ignored when guard metadata identity exists: {}",
        state.subscription
    );
    let removed: Vec<&str> = ctx.request_headers_to_remove.iter().map(HeaderName::as_str).collect();
    assert!(
        removed.contains(&"x-tenant-subscription"),
        "unused identity header must still be stripped: {removed:?}"
    );
}

#[test]
fn guard_group_only_blocks_raw_header_username() {
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers
        .insert("x-tenant-username", "header-mallory".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata("identity.x-tenant-group".to_owned(), "ml".to_owned());

    let state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    assert_eq!(state.group, "ml", "guard group must survive");
    assert!(
        state.username.is_empty(),
        "raw header must not extend a partial guard identity"
    );
}

#[test]
fn group_falls_back_to_subscription() {
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers.insert("x-tenant-username", "alice".parse().unwrap());
    req.headers.insert("x-tenant-subscription", "sub-99".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    let state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    assert_eq!(state.group, "sub-99");
}

#[test]
fn strips_accept_encoding_to_keep_response_readable() {
    let mut req = make_request(http::Method::POST, "/v1/chat/completions");
    req.headers.insert("x-tenant-username", "alice".parse().unwrap());
    req.headers
        .insert("accept-encoding", "gzip, deflate, br".parse().unwrap());

    let mut ctx = make_filter_context(&req);
    let _state = capture_identity(&mut ctx, "x-tenant-", "identity", None, None);

    let removed: Vec<&str> = ctx.request_headers_to_remove.iter().map(HeaderName::as_str).collect();
    assert!(removed.contains(&"accept-encoding"));
}

// -----------------------------------------------------------------------------
// Model Extraction
// -----------------------------------------------------------------------------

/// The usable model the extractor resolves, if any.
fn extracted(body: &[u8]) -> Option<String> {
    match extract_model_from_bytes(body) {
        BodyModel::Usable(model) => Some(model),
        BodyModel::Absent | BodyModel::Unusable => None,
    }
}

#[test]
fn extracts_model_from_compact_json() {
    let body = br#"{"model":"gpt-4","messages":[]}"#;
    assert_eq!(extracted(body).as_deref(), Some("gpt-4"));
}

#[test]
fn extracts_model_with_whitespace_around_colon() {
    let body = br#"{ "model" : "claude-sonnet-4" , "stream": true }"#;
    assert_eq!(extracted(body).as_deref(), Some("claude-sonnet-4"));
}

#[test]
fn extracts_model_when_not_first_field() {
    let body = br#"{"stream":true,"max_tokens":100,"model":"gpt-4o-mini"}"#;
    assert_eq!(extracted(body).as_deref(), Some("gpt-4o-mini"));
}

#[test]
fn extract_model_ignores_nested_decoy() {
    // A "model" key inside a message object must not win over the real
    // top-level field, regardless of field order.
    let body = br#"{"messages":[{"role":"user","content":"hi","model":"decoy"}],"model":"gpt-4"}"#;
    assert_eq!(
        extracted(body).as_deref(),
        Some("gpt-4"),
        "nested decoy must not shadow the top-level model"
    );
}

#[test]
fn extract_model_ignores_decoy_inside_string_value() {
    let body = br#"{"prompt":"please say \"model\": \"decoy\" back","model":"gpt-4o"}"#;
    assert_eq!(
        extracted(body).as_deref(),
        Some("gpt-4o"),
        "a quoted decoy inside a string value must be skipped"
    );
}

#[test]
fn extract_model_is_absent_when_only_nested() {
    let body = br#"{"messages":[{"model":"decoy","content":"hi"}]}"#;
    assert!(
        matches!(extract_model_from_bytes(body), BodyModel::Absent),
        "a nested-only model key must not be attributed"
    );
}

#[test]
fn extract_model_is_absent_when_no_model_member() {
    let body = br#"{"messages":[{"role":"user","content":"hi"}]}"#;
    assert!(
        matches!(extract_model_from_bytes(body), BodyModel::Absent),
        "a body with no top-level model member must read as absent, not unusable: \
         absence leaves the identity model authoritative"
    );
}

#[test]
fn extract_model_is_unusable_on_truncated_value() {
    let body = br#"{"model":"gpt-4"#;
    assert!(
        matches!(extract_model_from_bytes(body), BodyModel::Unusable),
        "a cut-off model value must be unusable, not absent: the provider would parse a complete name"
    );
}

#[test]
fn extract_model_is_unusable_on_non_utf8() {
    let body = &[0xFF_u8, 0xFE, 0x00, 0x01];
    assert!(
        matches!(extract_model_from_bytes(body), BodyModel::Unusable),
        "a non-UTF-8 body cannot be JSON the provider parses; it must not read as model-absent"
    );
}

#[test]
fn extract_model_is_unusable_on_non_string_value() {
    let body = br#"{"model":null}"#;
    assert!(
        matches!(extract_model_from_bytes(body), BodyModel::Unusable),
        "a non-string model value is present but undecodable, not absent"
    );
}

#[test]
fn extracts_model_from_escaped_key() {
    // `"\u006dodel"` decodes to `"model"`, so it names the same member.
    let body = br#"{ "stream": true, "\u006dodel": "gpt-4o" }"#;
    assert_eq!(
        extracted(body).as_deref(),
        Some("gpt-4o"),
        "an escaped key spelling must still resolve the model"
    );
}

#[test]
fn extract_model_is_unusable_on_escaped_value() {
    // The provider decodes this member to `gpt-4`; the raw extractor must
    // not authorize under the escaped spelling the policy never sees.
    let body = br#"{"model":"gpt\u002d4"}"#;
    assert!(
        matches!(extract_model_from_bytes(body), BodyModel::Unusable),
        "an escaped model value must fail closed rather than authorize a different name"
    );
}

#[test]
fn extract_model_is_unusable_on_duplicate_raw_keys() {
    let body = br#"{"model":"gpt-4o","model":"claude-sonnet-4"}"#;
    assert!(
        matches!(extract_model_from_bytes(body), BodyModel::Unusable),
        "duplicate model keys must not be attributed: the provider's parser picks its own winner"
    );
}

#[test]
fn extract_model_is_unusable_on_duplicate_decoded_keys() {
    // The raw and escaped spellings both decode to `model`.
    let body = br#"{"model":"gpt-4o","\u006dodel":"claude-sonnet-4"}"#;
    assert!(
        matches!(extract_model_from_bytes(body), BodyModel::Unusable),
        "a raw and an escaped `model` key are duplicates and must not be attributed"
    );
}

// -----------------------------------------------------------------------------
// Model Extraction — Differential Coverage
// -----------------------------------------------------------------------------

/// The top-level `model` a strict JSON parse assigns, mirroring what a
/// provider's parser would read from the same bytes.
fn serde_json_model(bytes: &[u8]) -> Option<String> {
    serde_json::from_slice::<serde_json::Value>(bytes)
        .ok()?
        .get("model")?
        .as_str()
        .map(str::to_owned)
}

/// Hand-curated adversarial corpus: every way a body can be ambiguous,
/// undecodable, misleading, or simply malformed about its model.
const ADVERSARIAL_BODIES: &[&[u8]] = &[
    br#"{"model":"gpt-4o","messages":[]}"#,
    br#"{ "model" : "claude-sonnet-4" , "stream": true }"#,
    br#"{"stream":true,"model":"gpt-4o-mini"}"#,
    br#"{"model":"gpt-4o","model":"claude-sonnet-4"}"#,
    br#"{"model":"gpt-4o","\u006dodel":"claude-sonnet-4"}"#,
    br#"{"model":"gpt\u002d4o"}"#,
    br#"{ "\u006dodel" : "gpt-4o" }"#,
    br#"{"messages":[{"role":"user","model":"decoy"}],"model":"gpt-4o"}"#,
    br#"{"prompt":"say \"model\": \"decoy\" back","model":"gpt-4o"}"#,
    br#"{"model":"gp\"t-4"}"#,
    br#"{"model":"gpt-4\\o"}"#,
    br#"{"model":null}"#,
    br#"{"model":42}"#,
    br#"{"model":true}"#,
    br#"{"messages":[]}"#,
    br#"{"messages":[{"model":"decoy"}]}"#,
    br#"{}"#,
    br#"[]"#,
    br#"null"#,
    br#"42"#,
    b"   ",
    b"",
    br#"{"model":"gpt-4"#,
    br#"{"mod"#,
    br#"{"model":"x"} trailing"#,
    b"\xFF\xFE\x00\x01",
];

/// Deterministic xorshift PRNG so a failing generation reproduces exactly.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        usize::try_from(self.0 % n as u64).expect("reduced modulo n always fits usize")
    }

    fn pick_str<'a>(&mut self, items: &'a [&'a str]) -> &'a str {
        items[self.below(items.len())]
    }
}

/// A scalar JSON value; strings deliberately include escapes, quotes, and
/// non-ASCII text that stress the scanner's string tracking.
fn scalar(rng: &mut Rng) -> String {
    match rng.below(6) {
        0 => "null".to_owned(),
        1 => rng.below(9999).to_string(),
        2 if rng.below(2) == 0 => "true".to_owned(),
        2 => "false".to_owned(),
        3 => r#""has \"escaped\" quotes and \\ backslashes""#.to_owned(),
        4 => "\"unicode ünïcödé → ✓\"".to_owned(),
        _ => format!("\"plain string {}\"", rng.below(9999)),
    }
}

/// A filler JSON value; nested levels may carry decoy `model` keys, which
/// must never surface as the top-level model.
fn filler_value(rng: &mut Rng, depth: u8) -> String {
    if depth >= 3 || rng.below(3) == 0 {
        return scalar(rng);
    }
    if rng.below(2) == 0 {
        let members: Vec<String> = (0..rng.below(4))
            .map(|_| {
                if rng.below(4) == 0 {
                    format!(r#""model":"decoy-{}""#, rng.below(99))
                } else {
                    format!(r#""key-{}":{}"#, rng.below(99), filler_value(rng, depth + 1))
                }
            })
            .collect();
        format!("{{{}}}", members.join(","))
    } else {
        let items: Vec<String> = (0..rng.below(4)).map(|_| filler_value(rng, depth + 1)).collect();
        format!("[{}]", items.join(","))
    }
}

/// Deterministically generate a valid JSON body with exactly one top-level
/// `model` member — plain or escaped-key spelling, plain string value —
/// alongside the model a JSON parser must read from it.
fn generated_body(rng: &mut Rng) -> (Vec<u8>, String) {
    const MODELS: &[&str] = &["gpt-4o", "claude-sonnet-4-5", "llama3.1:70b", "模型-x", "a.b/c-d_e"];
    const KEYS: &[&str] = &[r#""model""#, r#""\u006dodel""#];
    const FILLER_KEYS: &[&str] = &["messages", "stream", "temperature", "prompt", "tools", "user"];
    let expected = rng.pick_str(MODELS).to_owned();
    let model_member = format!(r#"{}:"{}""#, rng.pick_str(KEYS), expected);
    let mut members: Vec<String> = (0..rng.below(5))
        .map(|_| {
            let key = rng.pick_str(FILLER_KEYS);
            format!(r#""{key}":{}"#, filler_value(rng, 0))
        })
        .collect();
    members.insert(rng.below(members.len() + 1), model_member);
    let separator = if rng.below(2) == 0 { ", " } else { "," };
    (format!("{{{}}}", members.join(separator)).into_bytes(), expected)
}

#[test]
fn extractor_never_claims_a_model_a_parser_would_not_read() {
    // Security property (CWE-436 interpretation conflict): whenever the
    // extractor reports a usable model, any JSON parser that accepts the
    // body must read the exact same value — the provider must never see a
    // model the preflight did not compare. Bodies a parser rejects are
    // unconstrained: the provider refuses them too, so no divergence is
    // possible.
    let mut rng = Rng(0x5EED_1719);
    let mut corpus: Vec<Vec<u8>> = ADVERSARIAL_BODIES.iter().map(|b| b.to_vec()).collect();
    corpus.extend((0..500).map(|_| generated_body(&mut rng).0));
    for body in corpus {
        if let BodyModel::Usable(claimed) = extract_model_from_bytes(&body)
            && let Some(parsed) = serde_json_model(&body)
        {
            assert_eq!(
                parsed,
                claimed,
                "extractor and JSON parser disagree on {:?}",
                String::from_utf8_lossy(&body)
            );
        }
    }
}

#[test]
fn extractor_resolves_every_unambiguous_model() {
    // Completeness: a valid body whose single top-level `model` member has
    // a plain string value must resolve to exactly what a JSON parser
    // reads — a miss would spuriously reject well-formed requests.
    let mut rng = Rng(0x1719_5EED);
    for _ in 0..500 {
        let (body, expected) = generated_body(&mut rng);
        let parsed = serde_json_model(&body).unwrap_or_else(|| {
            panic!(
                "generated body must be valid JSON: {:?}",
                String::from_utf8_lossy(&body)
            )
        });
        assert_eq!(parsed, expected, "generator and parser disagree on {body:?}");
        assert_eq!(
            extracted(&body).as_deref(),
            Some(expected.as_str()),
            "extractor missed the unambiguous model in {:?}",
            String::from_utf8_lossy(&body)
        );
    }
}

// -----------------------------------------------------------------------------
// Token Metadata Reading
// -----------------------------------------------------------------------------

#[test]
fn reads_token_metadata() {
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata("token.input".to_owned(), "150".to_owned());
    ctx.record_ai_metadata("token.output".to_owned(), "80".to_owned());
    ctx.record_ai_metadata("token.total".to_owned(), "230".to_owned());

    assert_eq!(read_token_meta(&ctx, META_TOKEN_INPUT), 150);
    assert_eq!(read_token_meta(&ctx, META_TOKEN_OUTPUT), 80);
    assert_eq!(read_token_meta(&ctx, META_TOKEN_TOTAL), 230);
}

#[test]
fn missing_token_metadata_returns_zero() {
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let ctx = make_filter_context(&req);

    assert_eq!(read_token_meta(&ctx, META_TOKEN_INPUT), 0);
}

// -----------------------------------------------------------------------------
// Request Lifecycle
// -----------------------------------------------------------------------------

fn filter_from_yaml(yaml: &str) -> ExternalMeteringFilter {
    let parsed: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
    build_filter(&parsed).unwrap()
}

#[tokio::test]
async fn skips_metering_when_no_identity_and_no_fallback() {
    let filter = filter_from_yaml("cluster: metering\n");
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);

    let action = filter.on_request(&mut ctx).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    assert!(ctx.filter_state.is_empty());
}

#[tokio::test]
async fn request_body_records_model_in_metadata() {
    let filter = filter_from_yaml("cluster: metering\n");
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    let mut body = Some(Bytes::from_static(br#"{"model":"gpt-4","stream":true}"#));

    let action = filter.on_request_body(&mut ctx, &mut body, false).await.unwrap();

    assert!(matches!(action, FilterAction::Release));
    assert_eq!(ctx.filter_metadata.get(META_METERING_MODEL), Some("gpt-4"));
}

#[tokio::test]
async fn request_body_does_not_override_identity_model() {
    let filter = filter_from_yaml("cluster: metering\n");
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    ctx.record_ai_metadata(META_METERING_MODEL.to_owned(), "from-header".to_owned());
    let mut body = Some(Bytes::from_static(br#"{"model":"from-body"}"#));

    let _action = filter.on_request_body(&mut ctx, &mut body, false).await.unwrap();

    assert_eq!(ctx.filter_metadata.get(META_METERING_MODEL), Some("from-header"));
}

// -----------------------------------------------------------------------------
// Response Lifecycle
// -----------------------------------------------------------------------------

#[tokio::test]
async fn response_body_is_noop_before_end_of_stream() {
    let filter = filter_from_yaml("cluster: metering\n");
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    store_state(&mut ctx, state_for("alice", "gpt-4"));
    let mut body = Some(Bytes::from_static(b"chunk"));

    let action = filter.on_response_body(&mut ctx, &mut body, false).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
    // State survives so the terminal chunk can still report usage.
    assert!(!ctx.filter_state.is_empty());
}

#[tokio::test]
async fn response_body_without_state_is_noop() {
    let filter = filter_from_yaml("cluster: metering\n");
    let req = make_request(http::Method::POST, "/v1/chat/completions");
    let mut ctx = make_filter_context(&req);
    let mut body = None;

    let action = filter.on_response_body(&mut ctx, &mut body, true).await.unwrap();

    assert!(matches!(action, FilterAction::Continue));
}

// -----------------------------------------------------------------------------
// Internal Auth Token (issue #1721)
// -----------------------------------------------------------------------------

#[test]
fn internal_auth_token_value_builds_authenticated_filter() {
    let filter = filter_from_yaml("cluster: metering\ninternal_auth_token:\n  value: mtoken\n");
    assert!(
        filter.auth_token.is_some(),
        "a configured internal_auth_token must publish an auth handle"
    );
}

#[test]
fn no_internal_auth_token_leaves_callouts_unauthenticated() {
    let filter = filter_from_yaml("cluster: metering\n");
    assert!(filter.auth_token.is_none());
    assert!(
        matches!(filter.auth_header(), AuthOutcome::Unauthenticated),
        "omitting internal_auth_token must resolve to Unauthenticated (unchanged legacy behavior)"
    );
}

#[test]
fn internal_auth_token_resolves_to_sensitive_bearer_header() {
    let filter = filter_from_yaml("cluster: metering\ninternal_auth_token:\n  value: mtoken\n");
    let AuthOutcome::Header(value) = filter.auth_header() else {
        panic!("a configured token must resolve to an authenticated header outcome");
    };
    assert_eq!(value.to_str().unwrap(), "Bearer mtoken");
    assert!(
        value.is_sensitive(),
        "the Authorization header must be marked sensitive so it is never logged"
    );
}

#[test]
fn auth_outcome_from_missing_payload_fails_closed() {
    // A post-startup rotation gap publishes a None payload; the callout must
    // not be sent unauthenticated.
    assert!(matches!(auth_outcome_from_payload(None), AuthOutcome::Unavailable));
}

#[test]
fn auth_outcome_from_payload_builds_sensitive_header() {
    let AuthOutcome::Header(value) = auth_outcome_from_payload(Some("Bearer tok")) else {
        panic!("a valid payload must resolve to a header");
    };
    assert_eq!(value.to_str().unwrap(), "Bearer tok");
    assert!(value.is_sensitive());
}

#[test]
fn auth_outcome_from_invalid_payload_fails_closed() {
    // A payload that cannot form a legal header value fails closed rather than
    // panicking or sending garbage (defense in depth; the transform already
    // validates at publication).
    assert!(matches!(
        auth_outcome_from_payload(Some("bad\nvalue")),
        AuthOutcome::Unavailable
    ));
}

#[test]
fn authed_headers_unauthenticated_sends_no_authorization() {
    let headers = authed_headers(AuthOutcome::Unauthenticated).expect("unauthenticated must not fail closed");
    assert!(headers.is_empty());
}

#[test]
fn authed_headers_attaches_authorization() {
    let value = http::HeaderValue::from_static("Bearer tok");
    let headers = authed_headers(AuthOutcome::Header(value)).expect("an available token must not fail closed");
    assert_eq!(headers.get(http::header::AUTHORIZATION).unwrap(), "Bearer tok");
}

#[test]
fn authed_headers_unavailable_fails_closed() {
    assert!(
        authed_headers(AuthOutcome::Unavailable).is_none(),
        "an unavailable token must fail the callout closed (no unauthenticated send)"
    );
}

#[test]
fn balance_callout_fail_open_admits_on_unavailable_token() {
    let filter = filter_from_yaml("cluster: metering\nfail_open: true\n");
    assert!(
        matches!(
            filter.balance_callout_headers(AuthOutcome::Unavailable),
            Err(FilterAction::Continue)
        ),
        "a token gap must not send an unauthenticated balance callout; fail_open then admits"
    );
}

#[test]
fn balance_callout_fail_closed_rejects_on_unavailable_token() {
    let filter = filter_from_yaml("cluster: metering\nfail_open: false\n");
    assert!(
        matches!(
            filter.balance_callout_headers(AuthOutcome::Unavailable),
            Err(FilterAction::Reject(_))
        ),
        "a token gap must not send an unauthenticated balance callout; fail_closed then rejects"
    );
}

#[test]
fn balance_callout_attaches_authorization_when_available() {
    let filter = filter_from_yaml("cluster: metering\n");
    match filter.balance_callout_headers(AuthOutcome::Header(http::HeaderValue::from_static("Bearer tok"))) {
        Ok(headers) => assert_eq!(headers.get(http::header::AUTHORIZATION).unwrap(), "Bearer tok"),
        Err(_) => panic!("an available token must produce authenticated balance headers"),
    }
}

#[test]
fn balance_callout_unauthenticated_when_no_token() {
    let filter = filter_from_yaml("cluster: metering\n");
    match filter.balance_callout_headers(AuthOutcome::Unauthenticated) {
        Ok(headers) => assert!(
            headers.is_empty(),
            "no token configured must send an unauthenticated callout"
        ),
        Err(_) => panic!("no token configured must not fail closed"),
    }
}

#[test]
fn report_callout_drops_on_unavailable_token() {
    assert!(
        report_callout_headers(AuthOutcome::Unavailable).is_none(),
        "a token gap must drop the usage report rather than send it unauthenticated"
    );
}

#[test]
fn report_callout_attaches_authorization_when_available() {
    match report_callout_headers(AuthOutcome::Header(http::HeaderValue::from_static("Bearer tok"))) {
        Some(headers) => assert_eq!(headers.get(http::header::AUTHORIZATION).unwrap(), "Bearer tok"),
        None => panic!("an available token must produce authenticated usage-report headers"),
    }
}

#[test]
fn internal_auth_token_empty_value_fails_build() {
    let yaml: serde_yaml::Value =
        serde_yaml::from_str("cluster: metering\ninternal_auth_token:\n  value: \"\"\n").unwrap();
    assert!(
        build_filter(&yaml).is_err(),
        "an empty internal_auth_token must fail loud at startup"
    );
}

#[test]
fn internal_auth_token_invalid_header_value_fails_build() {
    let yaml: serde_yaml::Value =
        serde_yaml::from_str("cluster: metering\ninternal_auth_token:\n  value: \"bad\\nvalue\"\n").unwrap();
    assert!(
        build_filter(&yaml).is_err(),
        "a token that cannot form a legal header value must fail at startup"
    );
}

#[test]
fn internal_auth_token_missing_file_fails_build() {
    let yaml: serde_yaml::Value = serde_yaml::from_str(
        "cluster: metering\ninternal_auth_token:\n  file: \"/nonexistent/praxis-metering-token-xyz\"\n",
    )
    .unwrap();
    assert!(
        build_filter(&yaml).is_err(),
        "an unreadable token file must fail loud at startup"
    );
}

#[test]
fn internal_auth_token_debug_redacts_inline_value() {
    let yaml: serde_yaml::Value =
        serde_yaml::from_str("cluster: metering\ninternal_auth_token:\n  value: top-secret-xyz\n").unwrap();
    let cfg = parse_filter_config::<ExternalMeteringConfig>("external_metering", &yaml).unwrap();
    let rendered = format!("{cfg:?}");
    assert!(
        !rendered.contains("top-secret-xyz"),
        "config Debug must not leak the inline token: {rendered}"
    );
    assert!(
        rendered.contains("[REDACTED]"),
        "config Debug must redact the inline token: {rendered}"
    );
}

fn event_ctx<'a>(event_id: &'a str, state: &'a MeteringState) -> EventContext<'a> {
    EventContext {
        duration_ms: 500,
        event_id,
        provider: "openai",
        source: "gw",
        state,
    }
}

fn state_for(username: &str, model: &str) -> MeteringState {
    MeteringState {
        username: username.into(),
        group: "engineering".into(),
        subscription: "sub-1".into(),
        organization_id: "org-1".into(),
        cost_center: "cc-42".into(),
        model: model.into(),
        user_agent: "test/1.0".into(),
        request_start: Instant::now(),
        is_error: false,
        response_status: 200,
    }
}
