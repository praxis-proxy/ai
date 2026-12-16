// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Construction-time reachability contract for complexity-controlled forwarding.

use std::collections::{HashMap, HashSet};

use praxis_core::config::{ChainRef, Condition, ConditionMatch, FailureMode, FilterEntry};
use praxis_filter::FilterError;
use serde::Deserialize;

/// Validate the expanded listener before building a complexity-policy pipeline.
///
/// Core pre-reads bodies before request-phase branches and rechecks conditions
/// against the rewritten request. Its selected-upstream hooks run only for
/// entries executed in that request phase. This preview therefore requires a
/// branch-free prefix before selection and stable method/path conditions on it.
/// Branches after selection remain protected by its final verification hook.
///
/// # Errors
/// Returns an error for a policy whose final verification can be bypassed, or
/// for an iterative router that can forward a nested request before that check.
/// Called by the AI server at startup/reload; custom builders must call it too.
pub fn validate_complexity_policy_pipeline(
    entries: &[FilterEntry],
    chains: &HashMap<&str, &[FilterEntry]>,
    listener: &str,
) -> Result<(), FilterError> {
    let fail = |message: &str| -> FilterError { format!("listener '{listener}': complexity_policy {message}").into() };
    let mut visited = HashSet::new();
    for entry in entries {
        if nested_policy(entry, chains, &mut visited)? {
            return Err(fail("must be in the main listener chain, not a branch"));
        }
    }
    let mut policies = entries.iter().enumerate().filter(|(_, entry)| is_policy(entry));
    let Some((selection, entry)) = policies.next() else {
        return Ok(());
    };
    if policies.next().is_some() {
        return Err(fail("requires exactly one policy selector per listener"));
    }
    validate_selection_prefix(entries, selection, entry).map_err(fail)?;
    let iterative = |entry: &FilterEntry| entry.filter_type == "iterative_request_router";
    if entries.iter().any(iterative) || super::branch_contains(entries, chains, &mut HashSet::new(), &iterative) {
        return Err(fail(
            "does not support iterative_request_router forwarding before final verification",
        ));
    }
    Ok(())
}

/// Keep the selected-upstream participant reachable under Core's request gating.
fn validate_selection_prefix(
    entries: &[FilterEntry],
    selection: usize,
    entry: &FilterEntry,
) -> Result<(), &'static str> {
    if entry.failure_mode != FailureMode::Closed {
        return Err("requires a fail-closed model_selection filter");
    }
    if entry.conditions.iter().any(|condition| !stable_condition(condition)) {
        return Err(
            "selection conditions may contain only method/path predicates; mutable header or routing conditions can skip final verification",
        );
    }
    if entries.iter().take(selection).any(|prior| {
        prior
            .branch_chains
            .as_ref()
            .is_some_and(|branches| !branches.is_empty())
    }) {
        return Err(
            "does not support branches before model_selection; move branching after selection so final verification remains reachable",
        );
    }
    Ok(())
}

/// A policy key, unlike ordinary respect-client selection, opts into this contract.
fn is_policy(entry: &FilterEntry) -> bool {
    entry.filter_type == "model_selection"
        && entry
            .config
            .get("complexity_policy")
            .is_some_and(|value| !value.is_null())
}

/// Inspect executable branches and outbound/composite pipelines, never application data.
fn nested_policy(
    entry: &FilterEntry,
    chains: &HashMap<&str, &[FilterEntry]>,
    visited: &mut HashSet<String>,
) -> Result<bool, FilterError> {
    for chain in entry.branch_chains.iter().flatten().flat_map(|branch| &branch.chains) {
        if chain_policy(chain, chains, visited)? {
            return Ok(true);
        }
    }
    if let Some(outbound) = entry.config.get("outbound_chain") {
        // Only this executable field is deserialized into Core's owned chain type.
        let chain: ChainRef = serde_yaml::from_value(outbound.clone())?;
        if chain_policy(&chain, chains, visited)? {
            return Ok(true);
        }
    }
    for filters in composite_filters(entry)? {
        if entries_policy(&filters, chains, visited)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Follow Core chain references with cycle protection for named chains.
fn chain_policy(
    chain: &ChainRef,
    chains: &HashMap<&str, &[FilterEntry]>,
    visited: &mut HashSet<String>,
) -> Result<bool, FilterError> {
    match chain {
        ChainRef::Inline { filters, .. } => entries_policy(filters, chains, visited),
        ChainRef::Named(name) if visited.insert(name.clone()) => {
            entries_policy(chains.get(name.as_str()).copied().unwrap_or_default(), chains, visited)
        },
        ChainRef::Named(_) => Ok(false),
    }
}

/// Only parsed filter entries can be policy selectors.
fn entries_policy(
    entries: &[FilterEntry],
    chains: &HashMap<&str, &[FilterEntry]>,
    visited: &mut HashSet<String>,
) -> Result<bool, FilterError> {
    for entry in entries {
        if is_policy(entry) || nested_policy(entry, chains, visited)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The executable portion of an IRR step; other step fields are not pipelines.
#[derive(Deserialize)]
struct StepFilters {
    /// Filters executed by this step; other step fields are not pipelines.
    #[serde(default)]
    filters: Vec<FilterEntry>,
}

/// Read filter lists only at the locations their owning filters execute.
fn composite_filters(entry: &FilterEntry) -> Result<Vec<Vec<FilterEntry>>, FilterError> {
    if entry.filter_type == "iterative_request_router" {
        let Some(steps) = entry.config.get("steps") else {
            return Ok(Vec::new());
        };
        // Configuration-time ownership is required by Serde, not request cloning.
        let steps: Vec<StepFilters> = serde_yaml::from_value(steps.clone())?;
        return Ok(steps.into_iter().map(|step| step.filters).collect());
    }
    let mut lists = Vec::new();
    if entry.filter_type == "mcp" {
        for field in ["backend_sessions", "discovery"] {
            if let Some(filters) = entry
                .config
                .get(field)
                .and_then(|config| config.get("outbound_filters"))
            {
                lists.push(serde_yaml::from_value(filters.clone())?);
            }
        }
    }
    Ok(lists)
}

/// Only predicates whose inputs survive pre-read stamping unchanged are supported.
fn stable_condition(condition: &Condition) -> bool {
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
            selected_upstream: None,
        }
    )
}

#[cfg(test)]
mod tests;
