// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Load-time rule for MCP connector filters that accept request-named servers.
//!
//! A request-named MCP server is one a client names itself (`tools[].server_url`
//! in Responses, an unmatched `mcp_servers[].url` in Messages). Its calls run
//! the filter's `outbound_chain`, which must exist and hold a top-level
//! `policy` filter. Core binds `outbound_chain` and removes it from the config
//! the filter parses, so the filter cannot check this itself; the listener
//! build checks it on the expanded entries instead.

use std::collections::{HashMap, HashSet};

use praxis_core::config::{ChainRef, FailureMode, FilterEntry};

/// Error type returned by pipeline validation.
type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Require an `outbound_chain` holding `policy` on every reachable MCP
/// connector filter that accepts request-named servers.
///
/// Visits the listener's entries, the steps of each `iterative_request_router`,
/// every inline or named branch chain, and every entry's `outbound_chain`.
///
/// # Errors
///
/// Returns an error naming the listener, the filter, and the missing field or
/// filter.
pub(crate) fn validate_request_named_mcp_servers(
    entries: &[FilterEntry],
    chains: &HashMap<&str, &[FilterEntry]>,
    listener_name: &str,
) -> Result<(), BoxError> {
    visit(entries, chains, &mut HashSet::new(), listener_name)
}

/// Check `entries` and everything nested in them.
fn visit(
    entries: &[FilterEntry],
    chains: &HashMap<&str, &[FilterEntry]>,
    visited: &mut HashSet<String>,
    listener_name: &str,
) -> Result<(), BoxError> {
    for entry in entries {
        if let Some(switch) = accepted_request_named_switch(entry) {
            check_outbound_chain(entry, chains, switch)
                .map_err(|error| format!("listener '{listener_name}': {}: {error}", entry.filter_type))?;
        }
        for nested in irr_step_entries(entry)? {
            visit(&nested, chains, visited, listener_name)?;
        }
        visit_branches(entry, chains, visited, listener_name)?;
        visit_outbound_chain(entry, chains, visited, listener_name)?;
    }
    Ok(())
}

/// Check the filters of `entry`'s `outbound_chain`, each named chain once.
fn visit_outbound_chain(
    entry: &FilterEntry,
    chains: &HashMap<&str, &[FilterEntry]>,
    visited: &mut HashSet<String>,
    listener_name: &str,
) -> Result<(), BoxError> {
    let Some(outbound) = entry.config.get("outbound_chain") else {
        return Ok(());
    };
    match serde_yaml::from_value::<ChainRef>(outbound.clone())? {
        ChainRef::Inline { filters, .. } => visit(&filters, chains, visited, listener_name),
        ChainRef::Named(name) if visited.insert(name.clone()) => {
            let filters = chains.get(name.as_str()).copied().unwrap_or_default();
            visit(filters, chains, visited, listener_name)
        },
        ChainRef::Named(_) => Ok(()),
    }
}

/// The parsed filter entries of each step of an `iterative_request_router`.
fn irr_step_entries(entry: &FilterEntry) -> Result<Vec<Vec<FilterEntry>>, BoxError> {
    if entry.filter_type != "iterative_request_router" {
        return Ok(Vec::new());
    }
    let Some(steps) = entry.config.get("steps").and_then(serde_yaml::Value::as_sequence) else {
        return Ok(Vec::new());
    };
    steps
        .iter()
        .filter_map(|step| step.get("filters").and_then(serde_yaml::Value::as_sequence))
        .map(|filters| {
            filters
                .iter()
                .cloned()
                .map(serde_yaml::from_value)
                .collect::<Result<Vec<FilterEntry>, _>>()
                .map_err(Into::into)
        })
        .collect()
}

/// Check every inline or named branch chain of `entry`, each named chain once.
fn visit_branches(
    entry: &FilterEntry,
    chains: &HashMap<&str, &[FilterEntry]>,
    visited: &mut HashSet<String>,
    listener_name: &str,
) -> Result<(), BoxError> {
    for chain in entry
        .branch_chains
        .iter()
        .flatten()
        .flat_map(|branch| branch.chains.iter())
    {
        match chain {
            ChainRef::Inline { filters, .. } => visit(filters, chains, visited, listener_name)?,
            ChainRef::Named(name) if visited.insert(name.clone()) => {
                let filters = chains.get(name.as_str()).copied().unwrap_or_default();
                visit(filters, chains, visited, listener_name)?;
            },
            ChainRef::Named(_) => {},
        }
    }
    Ok(())
}

/// The setting through which `entry` accepts request-named servers, if it
/// does: `require_connector: false` (default `true`) for
/// `openai_mcp_connector`, `allow_client_servers: true` (default `false`) for
/// `anthropic_mcp_connector`.
fn accepted_request_named_switch(entry: &FilterEntry) -> Option<&'static str> {
    let flag = |field: &str| entry.config.get(field).and_then(serde_yaml::Value::as_bool);
    match entry.filter_type.as_str() {
        "openai_mcp_connector" if flag("require_connector") == Some(false) => Some("require_connector: false"),
        "anthropic_mcp_connector" if flag("allow_client_servers") == Some(true) => Some("allow_client_servers: true"),
        _ => None,
    }
}

/// Require `entry`'s `outbound_chain` to exist and hold a top-level `policy`
/// that runs on every exchange: no request or response conditions, and
/// `failure_mode: closed` (the default), so neither a skipped condition nor a
/// policy error lets a request-named call through.
fn check_outbound_chain(
    entry: &FilterEntry,
    chains: &HashMap<&str, &[FilterEntry]>,
    switch: &str,
) -> Result<(), BoxError> {
    let Some(outbound) = entry.config.get("outbound_chain") else {
        return Err(format!(
            "{switch} requires outbound_chain, the chain request-named MCP servers run; it must hold a `policy` filter without conditions and with failure_mode: closed"
        )
        .into());
    };
    let reference: ChainRef = serde_yaml::from_value(outbound.clone())?;
    let filters = match &reference {
        ChainRef::Inline { filters, .. } => filters.as_slice(),
        // Core reports an unknown chain name when it binds the reference.
        ChainRef::Named(name) => chains.get(name.as_str()).copied().unwrap_or_default(),
    };
    if filters.iter().any(runs_on_every_exchange) {
        Ok(())
    } else {
        Err(format!(
            "{switch} requires a `policy` filter in outbound_chain without conditions and with failure_mode: closed"
        )
        .into())
    }
}

/// Whether `filter` is a `policy` that no condition or error can skip.
fn runs_on_every_exchange(filter: &FilterEntry) -> bool {
    filter.filter_type == "policy"
        && filter.conditions.is_empty()
        && filter.response_conditions.is_empty()
        && filter.failure_mode == FailureMode::Closed
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    /// Validate a listener built from `yaml` entries and named `chains`.
    fn validate(yaml: &str, named: &[(&str, &str)]) -> Result<(), String> {
        let entries: Vec<FilterEntry> = serde_yaml::from_str(yaml).unwrap();
        let owned: Vec<(String, Vec<FilterEntry>)> = named
            .iter()
            .map(|(name, filters)| ((*name).to_owned(), serde_yaml::from_str(filters).unwrap()))
            .collect();
        let chains: HashMap<&str, &[FilterEntry]> = owned
            .iter()
            .map(|(name, filters)| (name.as_str(), filters.as_slice()))
            .collect();
        validate_request_named_mcp_servers(&entries, &chains, "l").map_err(|error| error.to_string())
    }

    /// `filter` with `extra` config, inside an IRR step.
    fn in_irr(filter: &str, extra: &str) -> String {
        format!(
            "- filter: iterative_request_router\n  initial_step: s\n  steps:\n    - name: s\n      filters:\n        - filter: {filter}\n{extra}"
        )
    }

    const POLICY_CHAIN: &str = "          outbound_chain:\n            name: out\n            filters:\n              - filter: policy\n                config_path: p.yaml\n";

    #[test]
    fn opting_in_without_outbound_chain_names_the_field() {
        for (filter, switch) in [
            ("openai_mcp_connector", "require_connector: false"),
            ("anthropic_mcp_connector", "allow_client_servers: true"),
        ] {
            let error = validate(&in_irr(filter, &format!("          {switch}\n")), &[]).unwrap_err();
            assert!(error.contains(&format!("{switch} requires outbound_chain")), "{error}");
            assert!(error.contains(filter), "{error}");
        }
    }

    #[test]
    fn outbound_chain_must_hold_policy() {
        let chain = "          outbound_chain:\n            name: out\n            filters:\n              - filter: request_id\n";
        let error = validate(
            &in_irr(
                "openai_mcp_connector",
                &format!("          require_connector: false\n{chain}"),
            ),
            &[],
        )
        .unwrap_err();
        assert!(
            error.contains("requires a `policy` filter in outbound_chain"),
            "{error}"
        );

        validate(
            &in_irr(
                "openai_mcp_connector",
                &format!("          require_connector: false\n{POLICY_CHAIN}"),
            ),
            &[],
        )
        .unwrap();
    }

    #[test]
    fn a_policy_that_can_be_skipped_does_not_count() {
        for skippable in [
            "conditions:\n                  - when:\n                      methods: [POST]\n",
            "response_conditions:\n                  - when:\n                      status: [200]\n",
            "failure_mode: open\n",
        ] {
            let chain = format!(
                "          outbound_chain:\n            name: out\n            filters:\n              - filter: policy\n                config_path: p.yaml\n                {skippable}"
            );
            let error = validate(
                &in_irr(
                    "openai_mcp_connector",
                    &format!("          require_connector: false\n{chain}"),
                ),
                &[],
            )
            .unwrap_err();
            assert!(error.contains("without conditions"), "{skippable}: {error}");
        }
    }

    #[test]
    fn named_outbound_chain_is_resolved() {
        let config = in_irr(
            "anthropic_mcp_connector",
            "          allow_client_servers: true\n          outbound_chain: mcp-out\n",
        );
        validate(&config, &[("mcp-out", "- filter: policy\n  config_path: p.yaml\n")]).unwrap();
        let error = validate(&config, &[("mcp-out", "- filter: request_id\n")]).unwrap_err();
        assert!(error.contains("`policy` filter"), "{error}");
    }

    #[test]
    fn default_settings_need_no_outbound_chain() {
        validate(&in_irr("openai_mcp_connector", ""), &[]).unwrap();
        validate(&in_irr("anthropic_mcp_connector", ""), &[]).unwrap();
        validate(
            &in_irr("openai_mcp_connector", "          require_connector: true\n"),
            &[],
        )
        .unwrap();
    }

    #[test]
    fn connectors_inside_an_outbound_chain_are_checked() {
        let inline = "- filter: openai_mcp_connector\n  outbound_chain:\n    name: outer\n    filters:\n      - filter: anthropic_mcp_connector\n        allow_client_servers: true\n";
        let error = validate(inline, &[]).unwrap_err();
        assert!(error.contains("anthropic_mcp_connector"), "{error}");

        let named = "- filter: openai_mcp_connector\n  outbound_chain: outer\n";
        let outer = "- filter: anthropic_mcp_connector\n  allow_client_servers: true\n";
        let error = validate(named, &[("outer", outer)]).unwrap_err();
        assert!(error.contains("requires outbound_chain"), "{error}");

        // A named chain that references itself is visited once.
        let cyclic = "- filter: openai_mcp_connector\n  outbound_chain: loop\n";
        validate(cyclic, &[("loop", cyclic)]).unwrap();
    }

    #[test]
    fn filters_in_named_branches_are_checked() {
        let yaml = "- filter: router\n  branch_chains:\n    - name: b\n      chains: [mcp]\n";
        let mcp = "- filter: openai_mcp_connector\n  require_connector: false\n";
        let error = validate(yaml, &[("mcp", mcp)]).unwrap_err();
        assert!(error.contains("requires outbound_chain"), "{error}");
    }
}
