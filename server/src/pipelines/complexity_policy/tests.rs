// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Regressions for request-phase paths that can skip pre-read policy owners.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "controlled configuration fixtures"
)]

use super::*;

fn entries(yaml: &str) -> Vec<FilterEntry> {
    serde_yaml::from_str(yaml).unwrap()
}

const POLICY: &str = "- filter: model_selection\n  mode: auto_route\n  complexity_policy: {}\n";
const BRANCH: &str = "- filter: headers\n  branch_chains:\n    - name: bypass\n      rejoin: lb\n      chains:\n        - name: bypass-route\n          filters:\n            - filter: router\n              routes: [{path_prefix: /, cluster: remote}]\n";

#[test]
fn policy_rejects_forward_and_terminal_branch_bypasses() {
    for rejoin in ["lb", "terminal"] {
        let yaml = format!(
            "{}{}- filter: load_balancer\n  name: lb\n",
            BRANCH.replace("rejoin: lb", &format!("rejoin: {rejoin}")),
            POLICY
        );
        let error = validate_complexity_policy_pipeline(&entries(&yaml), &HashMap::new(), "inference").unwrap_err();
        assert!(error.to_string().contains("branches before model_selection"));
    }
    // Branches after selection cannot remove its request-phase execution mark.
    assert!(
        validate_complexity_policy_pipeline(&entries(&format!("{POLICY}{BRANCH}")), &HashMap::new(), "inference")
            .is_ok()
    );
}

#[test]
fn policy_rejects_mutable_conditions_but_accepts_method_path_conditions() {
    for condition in [
        "unless: {headers_present: [X-Gateway-Model-Name]}",
        "when: {headers: {x-gateway-model-name: small-model}}",
        "when: {grpc: false}",
    ] {
        let yaml = format!("{POLICY}  conditions: [{{{condition}}}]\n");
        assert!(validate_complexity_policy_pipeline(&entries(&yaml), &HashMap::new(), "inference").is_err());
    }
    let yaml = format!("{POLICY}  conditions: [{{when: {{methods: [POST], path: /v1/chat/completions}}}}]\n");
    assert!(validate_complexity_policy_pipeline(&entries(&yaml), &HashMap::new(), "inference").is_ok());
}

#[test]
fn policy_rejects_named_branch_placement_repetition_and_fail_open() {
    let nested = entries(POLICY);
    let chains = HashMap::from([("nested", nested.as_slice())]);
    let branch = entries(
        "- filter: headers\n  branch_chains:\n    - name: nested\n      chains: [nested]\n      rejoin: terminal\n",
    );
    assert!(
        validate_complexity_policy_pipeline(&branch, &chains, "inference")
            .unwrap_err()
            .to_string()
            .contains("not a branch")
    );
    assert!(validate_complexity_policy_pipeline(&entries(&POLICY.repeat(2)), &HashMap::new(), "inference").is_err());
    assert!(
        validate_complexity_policy_pipeline(
            &entries(&format!("{POLICY}  failure_mode: open\n")),
            &HashMap::new(),
            "inference"
        )
        .is_err()
    );
    let ordinary = entries("- filter: model_selection\n  mode: respect_client\n");
    assert!(validate_complexity_policy_pipeline(&ordinary, &HashMap::new(), "inference").is_ok());
}

#[test]
fn policy_rejects_nested_iteration_forwarding() {
    let yaml = format!("{POLICY}- filter: iterative_request_router\n");
    assert!(validate_complexity_policy_pipeline(&entries(&yaml), &HashMap::new(), "inference").is_err());
    let iterative = entries("- filter: iterative_request_router\n");
    let chains = HashMap::from([("loop", iterative.as_slice())]);
    let yaml = format!(
        "{POLICY}- filter: headers\n  branch_chains:\n    - name: loop\n      chains: [loop]\n      rejoin: terminal\n"
    );
    assert!(validate_complexity_policy_pipeline(&entries(&yaml), &chains, "inference").is_err());
}

#[test]
fn policy_cannot_hide_in_composite_configuration() {
    let nested = entries(
        "- filter: iterative_request_router\n  steps:\n    - name: nested\n      filters:\n        - filter: model_selection\n          complexity_policy: {}\n",
    );
    assert!(
        validate_complexity_policy_pipeline(&nested, &HashMap::new(), "inference")
            .unwrap_err()
            .to_string()
            .contains("main listener chain")
    );
    let tagged = entries(
        "- filter: iterative_request_router\n  steps: !nested\n    - name: nested\n      filters:\n        - filter: model_selection\n          complexity_policy: {}\n",
    );
    assert!(validate_complexity_policy_pipeline(&tagged, &HashMap::new(), "inference").is_err());
    let plain = entries("- filter: iterative_request_router\n  steps: []\n");
    assert!(validate_complexity_policy_pipeline(&plain, &HashMap::new(), "inference").is_ok());
}

#[test]
fn policy_ignores_inert_schema_examples() {
    let schema = "- filter: mcp\n  mode: broker\n  servers:\n    - name: tools\n      cluster: backend\n      tools:\n        - name: echo\n          input_schema:\n            type: object\n            examples: [{filter: model_selection, complexity_policy: {}}]\n";
    for yaml in [schema.to_owned(), format!("{POLICY}{schema}")] {
        let configured = entries(&yaml);
        let before = serde_yaml::to_value(&configured).unwrap();
        assert!(validate_complexity_policy_pipeline(&configured, &HashMap::new(), "inference").is_ok());
        assert_eq!(serde_yaml::to_value(&configured).unwrap(), before);
    }
}

#[test]
fn policy_ignores_examples_inside_executable_steps() {
    let yaml = "- filter: iterative_request_router\n  steps:\n    - name: tools\n      filters:\n        - filter: mcp\n          servers:\n            - name: tools\n              cluster: backend\n              tools:\n                - name: echo\n                  input_schema: {examples: [{filter: model_selection, complexity_policy: {}}]}\n";
    assert!(validate_complexity_policy_pipeline(&entries(yaml), &HashMap::new(), "inference").is_ok());
}

#[test]
fn policy_checks_named_and_inline_outbound_chains() {
    let actual = entries(POLICY);
    let chains = HashMap::from([("policy", actual.as_slice())]);
    for outbound in [
        "policy",
        "{name: inline, filters: [{filter: model_selection, complexity_policy: {}}]}",
    ] {
        let configured = entries(&format!("- filter: headers\n  outbound_chain: {outbound}\n"));
        assert!(validate_complexity_policy_pipeline(&configured, &chains, "inference").is_err());
    }
    let cycle = entries("- filter: headers\n  outbound_chain: cycle\n");
    let chains = HashMap::from([("cycle", cycle.as_slice())]);
    assert!(validate_complexity_policy_pipeline(&cycle, &chains, "inference").is_ok());
}

#[test]
fn policy_checks_mcp_executable_outbound_filters() {
    for field in ["backend_sessions", "discovery"] {
        let configured = entries(&format!(
            "- filter: mcp\n  {field}:\n    outbound_filters: [{{filter: model_selection, complexity_policy: {{}}}}]\n"
        ));
        assert!(validate_complexity_policy_pipeline(&configured, &HashMap::new(), "inference").is_err());
    }
}
