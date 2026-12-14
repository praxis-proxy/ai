// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Construction-time checks for the model-selection pipeline's phase contract.

use std::collections::{HashMap, HashSet};

use praxis_core::config::FilterEntry;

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
    let phase_sensitive = |entry: &FilterEntry| {
        entry.filter_type == "semantic_classifier"
            || (entry.filter_type == "ai_guardrails" && flag(entry, "defer_request_processing"))
            || is_picker(entry)
    };
    if !automatic
        && !entries.iter().any(phase_sensitive)
        && !super::branch_contains(entries, chains, &mut HashSet::new(), &phase_sensitive)
    {
        return Ok(());
    }
    if selections.next().is_some() {
        return Err(invalid("use one model_selection owner per listener pipeline"));
    }
    if super::branch_contains(entries, chains, &mut HashSet::new(), &|entry| {
        matches!(
            entry.filter_type.as_str(),
            "model_selection" | "semantic_classifier" | "ai_guardrails"
        ) || is_picker(entry)
    }) {
        return Err(invalid(
            "selection, classification, guardrails and EPP require main-chain lifecycle hooks",
        ));
    }
    let mut routed = false;
    let mut screened = false;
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
            "model_to_header"
                if stamp_header(entry, "X-Model").eq_ignore_ascii_case(stamp_header(owner, "X-Gateway-Model-Name")) =>
            {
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
                if index < selection || !flag(entry, "defer_request_processing") {
                    return Err(invalid(
                        "ai_guardrails must follow model_selection with defer_request_processing: true so screening runs after admission",
                    ));
                }
                if routed {
                    return Err(invalid("request guardrails must precede pool routing"));
                }
                screened = true;
            },
            "policy" | "token_rate_limit" => {
                if screened || routed {
                    return Err(invalid("model admission must precede guardrails and pool routing"));
                }
                if entry.filter_type == "token_rate_limit" {
                    validate_quota(entry, owner).map_err(invalid)?;
                }
            },
            "router" | "intelligent_route" | "provider_route" => {
                if index < selection {
                    return Err(invalid("pool routing must follow model_selection"));
                }
                routed = true;
            },
            "ext_proc" if is_picker(entry) && (!routed || !flag(entry, "defer_request_processing")) => {
                return Err(invalid(
                    "EPP requires preceding pool routing and defer_request_processing: true",
                ));
            },
            _ => {},
        }
    }
    Ok(())
}

/// Keep quota admission in the request phase and align built-in model keys with the stamp.
fn validate_quota(entry: &FilterEntry, owner: &FilterEntry) -> Result<(), &'static str> {
    let rules = entry.config.get("rules").and_then(serde_yaml::Value::as_sequence);
    if rules.is_some_and(|rules| {
        rules.iter().any(|rule| {
            rule.get("reserved_tokens")
                .and_then(serde_yaml::Value::as_u64)
                .is_none()
                && rule
                    .get("estimation")
                    .and_then(|e| e.get("strategy"))
                    .and_then(serde_yaml::Value::as_str)
                    != Some("fixed")
        })
    }) {
        return Err("token_rate_limit requires fixed reservations for every rule so admission follows the model stamp");
    }
    let header = stamp_header(owner, "X-Gateway-Model-Name");
    if entry.config.get("key").is_some_and(uses_model_key) && !header.eq_ignore_ascii_case("X-Model") {
        return Err(
            "token_rate_limit key: model reads X-Model; align selection's header or use the explicit selected-header key",
        );
    }
    Ok(())
}

/// Identify the llm-d EPP profile of the `ext_proc` filter.
fn is_picker(entry: &FilterEntry) -> bool {
    entry.filter_type == "ext_proc" && flag(entry, "endpoint_picker_protocol")
}

/// Resolve a model writer's configured output header or its own default.
fn stamp_header<'a>(entry: &'a FilterEntry, default: &'a str) -> &'a str {
    entry
        .config
        .get("header")
        .and_then(serde_yaml::Value::as_str)
        .unwrap_or(default)
}

/// Find the built-in model dimension, including within a composite quota key.
fn uses_model_key(key: &serde_yaml::Value) -> bool {
    key.as_str() == Some("model") || key.as_sequence().is_some_and(|keys| keys.iter().any(uses_model_key))
}

/// Read an explicitly enabled boolean from a flattened filter configuration.
fn flag(entry: &FilterEntry, field: &str) -> bool {
    entry.config.get(field).and_then(serde_yaml::Value::as_bool) == Some(true)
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
            "- filter: model_selection\n  mode: auto_route\n- filter: ai_guardrails",
            "- filter: model_selection\n- filter: ext_proc\n  endpoint_picker_protocol: true",
            "- filter: model_selection\n- filter: router\n- filter: ext_proc\n  endpoint_picker_protocol: true",
            "- filter: model_selection\n  mode: auto_route\n- filter: model_selection",
            "- filter: model_selection\n- filter: ai_guardrails\n  defer_request_processing: true\n- filter: policy",
            "- filter: model_selection\n- filter: router\n- filter: ai_guardrails\n  defer_request_processing: true",
            "- filter: model_selection\n  mode: auto_route\n- filter: token_rate_limit\n  rules: [{estimation: {strategy: max_tokens}}]",
            "- filter: model_selection\n  mode: auto_route\n- filter: token_rate_limit\n  rules: [{reserved_tokens: null, estimation: {strategy: max_tokens}}]",
            "- filter: model_selection\n  mode: auto_route\n- filter: token_rate_limit\n  key: [authenticated_subject, model]\n  rules: [{reserved_tokens: 1}]",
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
            "- filter: model_selection\n  header: X-Model\n- filter: token_rate_limit\n  key: [authenticated_subject, model]\n  rules: [{reserved_tokens: 1}]"
        ));
        assert!(check(
            "- filter: semantic_classifier\n- filter: model_selection\n  mode: auto_route\n- filter: policy\n- filter: ai_guardrails\n  defer_request_processing: true\n- filter: intelligent_route\n- filter: ext_proc\n  defer_request_processing: true\n  endpoint_picker_protocol: true\n- filter: endpoint_selector"
        ));
        assert!(
            check("- filter: ai_guardrails\n- filter: router"),
            "standalone guardrail behavior is unchanged"
        );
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
}
