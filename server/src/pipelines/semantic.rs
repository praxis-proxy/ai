// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Construction-time checks for the model-selection pipeline's phase contract.

use std::collections::{HashMap, HashSet};

use praxis_core::config::{Condition, ConditionMatch, FailureMode, FilterEntry};

use super::{config_bool, config_str, is_picker};

/// The operation for which model selection commits a public identity.
const CHAT_PATH: &str = "/v1/chat/completions";

/// Reject writers that could alter the dispatch copy before the screened body is committed.
pub(super) fn validate_guardrail_writers(
    entries: &[FilterEntry],
    pipeline: &praxis_filter::FilterPipeline,
    listener: &str,
    build: impl Fn(&mut [FilterEntry]) -> Result<praxis_filter::FilterPipeline, praxis_filter::FilterError>,
) -> Result<(), praxis_filter::FilterError> {
    let deferred_guardrail =
        |entry: &FilterEntry| entry.filter_type == "ai_guardrails" && config_bool(entry, "defer_request_processing");
    let Some(guard) = entries.iter().rposition(deferred_guardrail) else {
        return Ok(());
    };
    // Core exposes per-filter hook participation and pipeline-wide writability.
    // Probe only earlier participants; read-only route verifiers remain compatible.
    for (entry, filter) in entries.iter().zip(pipeline.introspection()).take(guard) {
        // Deferred guardrails commit the same final screened buffer at dispatch.
        if deferred_guardrail(entry) {
            continue;
        }
        if filter.phases.contains(&"selected_upstream_request_body")
            && build(&mut [entry.clone()])?
                .body_capabilities()
                .any_selected_upstream_request_body_writer
        {
            return Err(format!(
                "listener '{listener}': selected-upstream body writer '{}' must follow deferred ai_guardrails",
                entry.filter_type
            )
            .into());
        }
    }
    Ok(())
}

/// A streaming Core HTTP policy may complete admission on the first chunk.
/// Inspect the loaded instance so a policy reload cannot invalidate the check.
pub(super) fn validate_policy_phase(
    pipeline: &praxis_filter::FilterPipeline,
    listener: &str,
) -> Result<(), praxis_filter::FilterError> {
    if pipeline.contains_filter("model_selection") && pipeline.contains_filter("policy") {
        let mut seen_selection = false;
        let mut public_body = false;
        for filter in pipeline.introspection() {
            if !may_cover_chat(&filter.conditions) {
                continue;
            }
            let body = filter.request_body.map(|body| (body.access, body.mode));
            if filter.filter == "model_selection" {
                seen_selection = true;
                public_body = true;
            } else if filter.filter == "policy" {
                if !seen_selection && body == Some(("read_only", "stream")) {
                    continue; // An earlier HTTP-only policy can establish caller identity.
                }
                if !public_body || body != Some(("read_only", "stream_buffer")) {
                    return Err(format!("listener '{listener}': model admission requires a buffered read-only Core policy after selection and before backend body rewrites; configure an LLM route for the public model").into());
                }
            } else if body.is_some_and(|(access, _)| access == "read_write") {
                public_body = false;
            }
        }
    }
    Ok(())
}

/// Check the one operation for which selection guarantees a stamp.
fn covers_chat(owner: &FilterEntry) -> bool {
    owner.failure_mode == FailureMode::Closed
        && owner.conditions.iter().all(stable_condition)
        && praxis_filter::should_execute(
            &owner.conditions,
            &praxis_filter::Request {
                method: http::Method::POST,
                uri: http::Uri::from_static(CHAT_PATH),
                headers: http::HeaderMap::new(),
            },
        )
}

/// Ignore mutable predicates when deciding whether a policy can see chat.
fn may_cover_chat(conditions: &[Condition]) -> bool {
    let chat = praxis_filter::Request {
        method: http::Method::POST,
        uri: http::Uri::from_static(CHAT_PATH),
        headers: http::HeaderMap::new(),
    };
    conditions.iter().all(|condition| {
        if stable_condition(condition) {
            return praxis_filter::should_execute(std::slice::from_ref(condition), &chat);
        }
        let Condition::When(predicate) = condition else {
            return true;
        };
        let target = Condition::When(ConditionMatch {
            methods: predicate.methods.clone(),
            path: predicate.path.clone(),
            path_prefix: predicate.path_prefix.clone(),
            grpc: None,
            headers: None,
            headers_present: None,
            bound_upstream: None,
            selected_upstream: None,
        });
        praxis_filter::should_execute(&[target], &chat)
    })
}

/// Only method and path survive pre-read and request-phase header mutations.
pub(super) fn stable_condition(condition: &Condition) -> bool {
    let (Condition::When(predicate) | Condition::Unless(predicate)) = condition;
    matches!(
        predicate,
        ConditionMatch {
            path: _,
            path_prefix: _,
            methods: _,
            grpc: None,
            headers: None,
            headers_present: None,
            bound_upstream: None,
            selected_upstream: None
        }
    )
}

/// Validate the supported main-chain composition without adding request-path work.
#[expect(
    clippy::too_many_lines,
    reason = "keeps the listener phase contract in one ordered pass"
)]
pub(super) fn validate(
    entries: &[FilterEntry],
    chains: &HashMap<&str, &[FilterEntry]>,
    listener: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let invalid = |reason: &str| -> Box<dyn std::error::Error + Send + Sync> {
        format!("listener '{listener}': model_selection pipeline: {reason}").into()
    };
    let mut selections = entries
        .iter()
        .enumerate()
        .filter(|(_, e)| e.filter_type == "model_selection");
    let Some((selection, owner)) = selections.next() else {
        return Ok(());
    };
    let automatic = owner.config.get("mode").and_then(serde_yaml::Value::as_str) == Some("auto_route");
    let selected_header = stamp_header(owner, "X-Gateway-Model-Name");
    #[cfg(feature = "token-rate-limit-filter")]
    let last_model_limiter = validate_model_limiters(entries, selection, selected_header)?;
    #[cfg(not(feature = "token-rate-limit-filter"))]
    let last_model_limiter: Option<usize> = None;
    let phase_sensitive = |entry: &FilterEntry| {
        matches!(entry.filter_type.as_str(), "semantic_classifier" | "ai_guardrails")
            || (entry.filter_type == "policy" && may_cover_chat(&entry.conditions))
            || is_picker(entry)
    };
    if !automatic
        && last_model_limiter.is_none()
        && !entries.iter().any(phase_sensitive)
        && !super::branch_contains(entries, chains, &mut HashSet::new(), &phase_sensitive)
    {
        return Ok(());
    }
    if selections.next().is_some() {
        return Err(invalid("use one model_selection owner per listener pipeline"));
    }
    if super::branch_contains(entries, chains, &mut HashSet::new(), &|entry| {
        entry.filter_type == "model_selection" || phase_sensitive(entry)
    }) {
        return Err(invalid(
            "selection, classification, guardrails and EPP require main-chain lifecycle hooks",
        ));
    }
    validate_picker_destination(entries)?;
    let mut routed = false;
    let mut iterated = false;
    let mut screened = false;
    let mut model_admission = false;
    for (index, entry) in entries.iter().enumerate() {
        match entry.filter_type.as_str() {
            "semantic_classifier" => {
                if !automatic || index >= selection {
                    return Err(invalid(
                        "semantic_classifier requires auto_route and must precede model_selection; omit it in respect-client pipelines",
                    ));
                }
                // Evaluate the same administrative scope at both body hooks.
                if serde_yaml::to_value(&entry.conditions)? != serde_yaml::to_value(&owner.conditions)? {
                    return Err(invalid(
                        "semantic_classifier and model_selection require identical conditions",
                    ));
                }
            },
            "model_to_header" if stamp_header(entry, "X-Model").eq_ignore_ascii_case(selected_header) => {
                return Err(invalid(
                    "model_selection replaces model_to_header; do not install competing model writers",
                ));
            },
            "ai_guardrails" => {
                if entry
                    .config
                    .get("phase")
                    .and_then(|phase| phase.get("request"))
                    .and_then(serde_yaml::Value::as_bool)
                    == Some(false)
                {
                    continue; // Response-only screening has no request callout to order.
                }
                if index < selection || (model_admission && !config_bool(entry, "defer_request_processing")) {
                    return Err(invalid(
                        "ai_guardrails must follow model_selection with defer_request_processing: true so screening runs after admission",
                    ));
                }
                if routed || iterated {
                    return Err(invalid(
                        "request guardrails must precede pool routing and iterative dispatch",
                    ));
                }
                screened = true;
            },
            "policy" if index < selection || !may_cover_chat(&entry.conditions) => {},
            "policy"
                if !covers_chat(owner)
                    || entry.failure_mode != FailureMode::Closed
                    || screened
                    || routed
                    || iterated =>
            {
                return Err(invalid(
                    "fail-closed model admission must follow selection for POST /v1/chat/completions and precede guardrails and routing",
                ));
            },
            "policy" => model_admission = true,
            "token_rate_limit" if last_model_limiter == Some(index) => {
                model_admission = true;
                if screened || routed || iterated {
                    return Err(invalid("model admission must precede guardrails and pool routing"));
                }
            },
            "iterative_request_router" => {
                if index < selection {
                    return Err(invalid("iterative dispatch must follow model_selection"));
                }
                iterated = true;
            },
            // These filters resolve inference requests to pools. An MCP broker
            // selects tool backends; a load balancer selects a worker.
            "router" | "intelligent_route" | "provider_route" | "model_to_provider" => {
                if index < selection {
                    return Err(invalid("pool routing must follow model_selection"));
                }
                routed = true;
            },
            "ext_proc" if is_picker(entry) && (!routed || !config_bool(entry, "defer_request_processing")) => {
                return Err(invalid(
                    "EPP requires preceding pool routing and defer_request_processing: true",
                ));
            },
            "ext_proc"
                if is_picker(entry)
                    && entry
                        .config
                        .get("required_pool")
                        .and_then(serde_yaml::Value::as_str)
                        .is_none_or(|pool| pool.trim().is_empty()) =>
            {
                return Err(invalid(
                    "EPP requires required_pool to match the routed pool at request time",
                ));
            },
            _ => {},
        }
        if !iterated
            && super::branch_contains(std::slice::from_ref(entry), chains, &mut HashSet::new(), &|nested| {
                nested.filter_type == "iterative_request_router"
            })
        {
            iterated = true;
        }
    }
    Ok(())
}

/// Validate every limiter's phase requirements even in a plain respect-client chain.
///
/// Once screening or routing starts, nothing later can perform model admission,
/// so only the last model-aware limiter's index is needed for the ordering check.
#[cfg(feature = "token-rate-limit-filter")]
fn validate_model_limiters(
    entries: &[FilterEntry],
    selection: usize,
    header: &str,
) -> Result<Option<usize>, praxis_filter::FilterError> {
    let mut last = None;
    for (index, entry) in entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.filter_type == "token_rate_limit")
    {
        let (conditioned_on_model, scoped_to_chat) = limiter_conditions(&entry.conditions, header);
        if praxis_ai_filters::TokenRateLimitFilter::validate_model_admission(
            &entry.config,
            header,
            conditioned_on_model,
            may_cover_chat(&entry.conditions),
        )? {
            if !scoped_to_chat || index < selection || !entries.get(selection).is_some_and(covers_chat) {
                return Err("model-aware token_rate_limit requires an exact POST /v1/chat/completions condition after a fail-closed model_selection covering that operation".into());
            }
            last = Some(index);
        }
    }
    Ok(last)
}

/// Return whether the outer conditions depend on the stamp and whether they
/// restrict the limiter to the exact operation owned by model selection.
#[cfg(feature = "token-rate-limit-filter")]
fn limiter_conditions(conditions: &[Condition], header: &str) -> (bool, bool) {
    let mut chat_path = false;
    let mut post_only = false;
    let mut conditioned_on_model = false;
    for condition in conditions {
        let (Condition::When(predicate) | Condition::Unless(predicate)) = condition;
        conditioned_on_model |= predicate
            .headers
            .iter()
            .flat_map(|headers| headers.keys())
            .chain(predicate.headers_present.iter().flatten())
            .any(|name| name.eq_ignore_ascii_case(header));
        if matches!(condition, Condition::When(_)) {
            chat_path |= predicate.path.as_deref() == Some(CHAT_PATH);
            post_only |= predicate
                .methods
                .as_deref()
                .is_some_and(|methods| matches!(methods, [method] if method.eq_ignore_ascii_case("POST")));
        }
    }
    (conditioned_on_model, chat_path && post_only)
}

/// A missing EPP destination must stop dispatch even when every picker is skipped.
fn validate_picker_destination(entries: &[FilterEntry]) -> Result<(), praxis_filter::FilterError> {
    let Some(last_picker) = entries.iter().rposition(is_picker) else {
        return Ok(());
    };
    let selector = entries.iter().enumerate().skip(last_picker + 1).find(|(_, entry)| {
        entry.filter_type == "endpoint_selector"
            && super::unconditional_closed(entry)
            && config_bool(entry, "required")
            && entry
                .config
                .get("source_header")
                .and_then(serde_yaml::Value::as_str)
                .is_some_and(|header| header.eq_ignore_ascii_case("x-gateway-destination-endpoint"))
    });
    let Some((index, _)) = selector else {
        return Err("semantic EPP requires an unconditional, required endpoint_selector for x-gateway-destination-endpoint after all pickers".into());
    };
    if entries.iter().take(index).any(|entry| {
        matches!(entry.filter_type.as_str(), "iterative_request_router" | "load_balancer")
            || entry
                .branch_chains
                .as_ref()
                .is_some_and(|branches| !branches.is_empty())
    }) {
        return Err(
            "semantic EPP cannot branch, balance or iteratively dispatch before its required endpoint_selector".into(),
        );
    }
    Ok(())
}

/// Resolve a model writer's configured output header or its own default.
fn stamp_header<'a>(entry: &'a FilterEntry, default: &'a str) -> &'a str {
    config_str(entry, "header").unwrap_or(default)
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "test-only fixture parsing")]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "test-only fixture parsing")]
mod tests {
    use super::*;

    fn check(yaml: &str) -> bool {
        let entries: Vec<FilterEntry> = serde_yaml::from_str(yaml).expect("test entries");
        validate(&entries, &HashMap::new(), "test").is_ok()
    }

    #[test]
    fn semantic_pipeline_rejects_phase_inversions() {
        for yaml in [
            "- filter: semantic_classifier\n- filter: model_selection",
            "- filter: model_selection\n  mode: auto_route\n- filter: semantic_classifier",
            "- filter: router\n- filter: model_selection\n  mode: auto_route",
            "- filter: model_selection\n  mode: auto_route\n- filter: model_to_header\n  header: x-gateway-model-name",
            "- filter: model_selection\n  mode: auto_route\n- filter: policy\n- filter: ai_guardrails",
            "- filter: model_selection\n- filter: ext_proc\n  endpoint_picker_protocol: true",
            "- filter: model_selection\n- filter: router\n- filter: ext_proc\n  endpoint_picker_protocol: true",
            "- filter: model_selection\n  mode: auto_route\n- filter: model_selection",
            "- filter: model_selection\n- filter: ai_guardrails\n  defer_request_processing: true\n- filter: policy",
            "- filter: model_selection\n- filter: router\n- filter: ai_guardrails\n  defer_request_processing: true",
            "- filter: model_selection\n- filter: iterative_request_router\n- filter: ai_guardrails\n  defer_request_processing: true",
            "- filter: model_selection\n  mode: auto_route\n- filter: iterative_request_router\n- filter: policy",
            "- filter: model_selection\n- filter: router\n- filter: ext_proc\n  defer_request_processing: true\n  endpoint_picker_protocol: true",
            "- filter: semantic_classifier\n  conditions: [{when: {methods: [POST]}}]\n- filter: model_selection\n  mode: auto_route",
        ] {
            assert!(!check(yaml), "accepted unsafe composition: {yaml}");
        }
    }

    #[test]
    fn semantic_pipeline_accepts_explicit_modes_and_deferred_consumers() {
        assert!(check("- filter: model_selection\n- filter: router"));
        assert!(check(
            "- filter: model_selection\n- filter: ai_guardrails\n  phase: {request: false, response: true}"
        ));
        assert!(check(
            "- filter: semantic_classifier\n- filter: model_selection\n  mode: auto_route\n- filter: policy\n- filter: ai_guardrails\n  defer_request_processing: true\n- filter: intelligent_route\n- filter: ext_proc\n  defer_request_processing: true\n  endpoint_picker_protocol: true\n  required_pool: reasoning\n- filter: endpoint_selector\n  required: true\n  source_header: x-gateway-destination-endpoint"
        ));
        assert!(check(
            "- filter: model_selection\n- filter: ai_guardrails\n  defer_request_processing: true\n- filter: iterative_request_router"
        ));
        assert!(
            check("- filter: ai_guardrails\n- filter: router"),
            "standalone guardrail behavior is unchanged"
        );
    }

    #[cfg(feature = "token-rate-limit-filter")]
    fn limiter(header: &str, key: &str, rule: &str) -> String {
        format!(
            "- filter: model_selection\n  mode: auto_route\n  header: {header}\n- filter: token_rate_limit\n  conditions: [{{when: {{methods: [POST], path: /v1/chat/completions}}}}]\n  backend: {{kind: memory}}\n  key: {key}\n  rules:\n    - name: budget\n      algorithm: sliding_window\n      window: 1h\n      capacity: 10\n      {rule}"
        )
    }

    #[cfg(feature = "token-rate-limit-filter")]
    #[test]
    fn semantic_pipeline_aligns_model_key_forms_with_the_stamp() {
        for key in [
            "model",
            "[authenticated_subject, model]",
            "{dimensions: [model]}",
            "{type: model}",
        ] {
            assert!(
                !check(&limiter("X-Gateway-Model-Name", key, "reserved_tokens: 1")),
                "{key}"
            );
            assert!(check(&limiter("X-Model", key, "reserved_tokens: 1")), "{key}");
        }
    }

    #[cfg(feature = "token-rate-limit-filter")]
    #[test]
    fn semantic_pipeline_requires_fixed_reservations_only_for_model_consumers() {
        let estimate = "estimation: {strategy: max_tokens, fallback_estimate: 1}";
        assert!(check(&limiter("X-Gateway-Model-Name", "global", estimate)));
        for key in [
            "{header: x-gateway-model-name}",
            "{header: ' x-gateway-model-name '}",
            "{dimensions: [{type: header, name: X-GATEWAY-MODEL-NAME}]}",
            "{model: {header: x-gateway-model-name}}",
            "{model: {header: ' X-Gateway-Model-Name '}}",
        ] {
            assert!(
                check(&limiter("X-Gateway-Model-Name", key, "reserved_tokens: 1")),
                "{key}"
            );
            assert!(!check(&limiter("X-Gateway-Model-Name", key, estimate)), "{key}");
        }
        let matched = format!("{estimate}\n      match: {{headers: {{X-Gateway-Model-Name: small}}}}");
        assert!(!check(&limiter("X-Gateway-Model-Name", "global", &matched)));
        let scoped =
            limiter("X-Gateway-Model-Name", "global", estimate).replace("/v1/chat/completions", "/v1/embeddings");
        assert!(check(&scoped));
        assert!(check(&scoped.replace("key: global", "key: model")));
    }

    #[cfg(feature = "token-rate-limit-filter")]
    #[test]
    fn semantic_pipeline_checks_model_quota_in_default_respect_client_mode() {
        let config = |key, rule| limiter("X-Gateway-Model-Name", key, rule).replace("  mode: auto_route\n", "");
        let model_key = "{header: x-gateway-model-name}";
        let fixed = "reserved_tokens: 1";
        let body_estimate = "estimation: {strategy: max_tokens, fallback_estimate: 1}";
        assert!(check(&config(model_key, fixed)));
        assert!(!check(&config(model_key, body_estimate)));
        assert!(!check(&config("{dimensions: [model]}", fixed)));

        let after_router = "- filter: router\n- filter: token_rate_limit";
        assert!(!check(
            &config(model_key, fixed).replace("- filter: token_rate_limit", after_router)
        ));
        let embeddings = config("global", body_estimate)
            .replace("- filter: token_rate_limit", after_router)
            .replace("/v1/chat/completions", "/v1/embeddings");
        assert!(check(&embeddings));
    }

    #[cfg(feature = "token-rate-limit-filter")]
    #[test]
    fn semantic_pipeline_checks_conditioned_quota_and_bypass_scope() {
        let fixed = limiter("X-Gateway-Model-Name", "global", "reserved_tokens: 1");
        for gate in [
            "when: {headers: {X-Gateway-Model-Name: reasoning}}",
            "unless: {headers_present: [x-gateway-model-name]}",
        ] {
            let gated = fixed.replace("conditions: [", &format!("conditions: [{{{gate}}}, "));
            assert!(check(&gated));
            assert!(!check(&gated.replace(
                "reserved_tokens: 1",
                "estimation: {strategy: max_tokens, fallback_estimate: 1}"
            )));
            assert!(!check(&gated.replace(
                "- filter: token_rate_limit",
                "- filter: router\n- filter: token_rate_limit"
            )));
            assert!(!check(&gated.replace("methods: [POST], ", "")));
        }
        let keyed = fixed.replace("key: global", "key: {header: x-gateway-model-name}");
        assert!(!check(&keyed.replace("/v1/chat/completions", "/v1/embeddings")));
        assert!(!check(&keyed.replace(
            "mode: auto_route",
            "mode: auto_route\n  conditions: [{when: {methods: [GET]}}]"
        )));
    }

    #[test]
    fn semantic_pipeline_requires_deferred_screening_and_a_required_picker_destination() {
        assert!(!check(
            "- filter: model_selection\n- filter: policy\n- filter: ai_guardrails"
        ));
        // Resolved policy validation distinguishes an early HTTP policy from an LLM policy.
        assert!(check("- filter: policy\n- filter: model_selection"));
        assert!(check(
            "- filter: model_selection\n- filter: ai_guardrails\n  phase: {request: true, response: true}"
        ));
        assert!(!check(
            "- filter: model_selection\n- filter: model_to_provider\n- filter: ai_guardrails\n  defer_request_processing: true"
        ));
        let pickers = "- filter: model_selection\n- filter: router\n- filter: ext_proc\n  endpoint_picker_protocol: true\n  defer_request_processing: true\n  required_pool: small";
        let selector = "- filter: endpoint_selector\n  source_header: x-gateway-destination-endpoint\n  required: true";
        let valid = format!("{pickers}\n{selector}");
        assert!(check(&valid));
        assert!(check(&valid.replace("filter: router", "filter: model_to_provider")));
        for invalid in [
            pickers.to_owned(),
            format!("{selector}\n{pickers}"),
            valid.replace("required: true", "required: false"),
            valid.replace(
                "required: true",
                "required: true\n  conditions: [{when: {methods: [POST]}}]",
            ),
            valid.replace("x-gateway-destination-endpoint", "x-other"),
        ] {
            assert!(!check(&invalid), "{invalid}");
        }
    }

    #[test]
    fn semantic_pipeline_rejects_body_hooks_hidden_in_branches() {
        for filter in [
            "model_selection",
            "semantic_classifier",
            "ai_guardrails",
            "ext_proc\n  endpoint_picker_protocol: true",
        ] {
            let entries: Vec<FilterEntry> = serde_yaml::from_str("- filter: model_selection\n  mode: auto_route\n- filter: router\n  branch_chains:\n    - name: branch\n      rejoin: terminal\n      chains: [nested]").unwrap();
            let nested: Vec<FilterEntry> = serde_yaml::from_str(&format!("- filter: {filter}")).unwrap();
            assert!(validate(&entries, &HashMap::from([("nested", nested.as_slice())]), "test").is_err());
        }
    }

    #[test]
    fn semantic_pipeline_rejects_iterative_dispatch_in_branch_before_screening() {
        let entries: Vec<FilterEntry> = serde_yaml::from_str("- filter: model_selection\n- filter: request_id\n  branch_chains:\n    - name: branch\n      rejoin: terminal\n      chains: [nested]\n- filter: ai_guardrails\n  defer_request_processing: true").unwrap();
        let nested: Vec<FilterEntry> = serde_yaml::from_str("- filter: iterative_request_router").unwrap();
        let error = validate(&entries, &HashMap::from([("nested", nested.as_slice())]), "test").unwrap_err();
        assert!(error.to_string().contains("iterative dispatch"), "{error}");
    }
}
