// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024 Praxis Contributors

//! Filter pipeline resolution for server listeners.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

#[cfg(feature = "openai-responses")]
use praxis_ai_apis::openai::AgenticBudgetPolicy;
use praxis_core::config::{
    BodyLimitsConfig, ChainRef, Config, ExpandedFilterChains, FailureMode, FilterEntry, InsecureOptions, Listener,
};
use praxis_filter::{FilterPipeline, FilterRegistry};
use praxis_protocol::ListenerPipelines;
use praxis_tls::ClientCertMode;

#[cfg(feature = "complexity-policy")]
mod complexity_policy;
#[cfg(feature = "complexity-policy")]
pub use complexity_policy::validate_complexity_policy_pipeline;
mod semantic;

// -----------------------------------------------------------------------------
// Pipeline Resolution
// -----------------------------------------------------------------------------

/// Build a Core filter pipeline with the AI model-selection lifecycle checks.
///
/// # Errors
/// Returns a configuration error for invalid filter configuration or ordering.
pub fn build_listener_pipeline(
    entries: &mut [FilterEntry],
    registry: &FilterRegistry,
    chains: &HashMap<&str, &[FilterEntry]>,
    config: &Config,
    listener: &str,
) -> Result<FilterPipeline, praxis_filter::FilterError> {
    #[cfg(feature = "complexity-policy")]
    validate_complexity_policy_pipeline(entries, chains, listener)?;
    semantic::validate(entries, chains, listener)?;
    let build = |entries: &mut [FilterEntry]| {
        FilterPipeline::build_with_chains(entries, registry, chains, &config.insecure_options, &config.clusters)
    };
    let pipeline = build(entries)?;
    semantic::validate_policy_phase(&pipeline, listener)?;
    semantic::validate_guardrail_writers(entries, &pipeline, listener, build)?;
    Ok(pipeline)
}

/// Build a [`FilterPipeline`] for each listener by resolving named chains.
///
/// # Errors
///
/// Returns an error when pipeline construction fails (unknown filter chain
/// referenced by listener, filter instantiation failure, branch chain
/// resolution error, body limit conflict, or pipeline ordering violation).
///
/// [`FilterPipeline`]: praxis_filter::FilterPipeline
#[expect(
    clippy::too_many_arguments,
    reason = "threads config, registries, and shared services"
)]
pub fn resolve_pipelines(
    config: &Config,
    registry: &FilterRegistry,
    health_registry: &praxis_core::health::HealthRegistry,
    kv_stores: &praxis_core::kv::KvStoreRegistry,
    inflight_registry: &praxis_ai_filters::InFlightRegistry,
    subrequest_client: &praxis_core::subrequest::SubRequestClient,
) -> Result<ListenerPipelines, Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(feature = "store")]
    {
        resolve_pipelines_with_stores(
            config,
            registry,
            health_registry,
            kv_stores,
            inflight_registry,
            subrequest_client,
            &HashMap::new(),
        )
    }
    #[cfg(not(feature = "store"))]
    {
        build_listener_pipelines(
            config,
            registry,
            health_registry,
            kv_stores,
            inflight_registry,
            subrequest_client,
            |_| false,
            |_, _| {},
        )
    }
}

/// Validate pipelines with the same listener store registries and readiness
/// gates that server startup constructs.
///
/// This is the CLI validation path for builds with a concrete store backend.
/// It validates store references without opening pools, then builds the exact
/// effective filter ordering used while serving.
///
/// # Errors
///
/// Returns an error from store wiring validation or pipeline construction.
#[cfg(feature = "_store-backend")]
#[expect(
    clippy::too_many_arguments,
    reason = "threads config, registries, and shared services"
)]
pub fn validate_pipelines_with_store_wiring(
    config: &Config,
    registry: &FilterRegistry,
    health_registry: &praxis_core::health::HealthRegistry,
    kv_stores: &praxis_core::kv::KvStoreRegistry,
    inflight_registry: &praxis_ai_filters::InFlightRegistry,
    subrequest_client: &praxis_core::subrequest::SubRequestClient,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let (store_registries, _service, _reload, _readiness) = crate::store_provision::build_store_wiring(config)?;
    resolve_pipelines_with_stores(
        config,
        registry,
        health_registry,
        kv_stores,
        inflight_registry,
        subrequest_client,
        &store_registries,
    )?;
    Ok(())
}

/// Like [`resolve_pipelines`], but attaches a caller-provided
/// response-store registry per listener. The async serve and reload paths
/// provision backends first and pass the populated registries here; a listener
/// without a provided registry gets an empty one, which is the behaviour the
/// validation, CLI, and test paths rely on.
///
/// # Errors
///
/// Same as [`resolve_pipelines`].
#[cfg(feature = "store")]
#[expect(
    clippy::too_many_arguments,
    reason = "threads config, registries, shared services, and per-listener stores"
)]
pub(crate) fn resolve_pipelines_with_stores(
    config: &Config,
    registry: &FilterRegistry,
    health_registry: &praxis_core::health::HealthRegistry,
    kv_stores: &praxis_core::kv::KvStoreRegistry,
    inflight_registry: &praxis_ai_filters::InFlightRegistry,
    subrequest_client: &praxis_core::subrequest::SubRequestClient,
    store_registries: &crate::StoreRegistries,
) -> Result<ListenerPipelines, Box<dyn std::error::Error + Send + Sync>> {
    build_listener_pipelines(
        config,
        registry,
        health_registry,
        kv_stores,
        inflight_registry,
        subrequest_client,
        |listener| store_registries.contains_key(&listener.name),
        |listener, pipeline| {
            pipeline.add_pipeline_extension(Box::new(
                store_registries.get(&listener.name).cloned().unwrap_or_default(),
            ));
        },
    )
}

/// Build a pipeline per listener, applying `attach` to each after the shared
/// configuration and before validation. `attach` is where the store path adds
/// its per-listener registry; the store-free build passes a no-op.
///
/// # Errors
///
/// Returns an error when pipeline construction fails.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "threads config, registries, shared services, and a per-listener hook; store gate, budget cap injection, and pipeline assembly form one build"
)]
fn build_listener_pipelines(
    config: &Config,
    registry: &FilterRegistry,
    health_registry: &praxis_core::health::HealthRegistry,
    kv_stores: &praxis_core::kv::KvStoreRegistry,
    inflight_registry: &praxis_ai_filters::InFlightRegistry,
    subrequest_client: &praxis_core::subrequest::SubRequestClient,
    gate_store_traffic: impl Fn(&Listener) -> bool,
    attach: impl Fn(&Listener, &mut FilterPipeline),
) -> Result<ListenerPipelines, Box<dyn std::error::Error + Send + Sync>> {
    // Hand the shared sub-request connector to the policy filters this registry
    // builds. Mirrors praxis core's per-runtime `runtime_registry`: a policy
    // filter needs the connector while it is constructed by `build_with_chains`,
    // too early for `FilterPipeline::set_subrequest_client`, and cloning keeps
    // the caller's registry free of this build's connector.
    let registry = runtime_registry_with_policy_connector(registry, subrequest_client);
    // Expand each chain's inherited `conditions:` into its filters before
    // composition, so a chain-level gate applies to every filter in the chain
    // (chain gate evaluated first, AND-composed with each filter's own gate).
    // `as_slices()` borrows the expanded entries for branch/outbound chain
    // resolution; `for_listener()` concatenates the listener's referenced chains
    // in declaration order with the same inherited conditions folded in.
    let expanded_chains = ExpandedFilterChains::new(&config.filter_chains);
    let chains = expanded_chains.as_slices();

    let mut pipelines = HashMap::with_capacity(config.listeners.len());
    let mut protocols = HashMap::with_capacity(config.listeners.len());

    for listener in &config.listeners {
        let mut entries = expanded_chains.for_listener(listener)?;

        #[cfg(feature = "store")]
        if gate_store_traffic(listener) {
            // Provider chains require peer_identity_trust to remain the first
            // filter. The readiness gate is otherwise the first operator so it
            // rejects cold-start traffic before any store consumer runs.
            let gate_index = usize::from(
                entries
                    .first()
                    .is_some_and(|entry| entry.filter_type == "peer_identity_trust"),
            );
            entries.insert(gate_index, store_readiness_gate_entry());
        }
        #[cfg(not(feature = "store"))]
        let _ = &gate_store_traffic;

        // Inject the retained-payload budget caps into the expanded listener
        // entries and a per-listener owned copy of the expanded branch chains, so
        // the inherited chain conditions folded in by `ExpandedFilterChains`
        // survive the rewrite. `chains` shadows the borrowed expanded slices with
        // the budget-adjusted owned copies for this listener's build.
        #[cfg(feature = "openai-responses")]
        let mut owned_chains: HashMap<String, Vec<FilterEntry>> = chains
            .iter()
            .map(|(name, filters)| ((*name).to_owned(), filters.to_vec()))
            .collect();
        #[cfg(feature = "openai-responses")]
        let budget_policy = prepare_agentic_budget_entries(&mut entries, &mut owned_chains)?;
        #[cfg(feature = "openai-responses")]
        let chains: HashMap<&str, &[_]> = owned_chains
            .iter()
            .map(|(name, filters)| (name.as_str(), filters.as_slice()))
            .collect();
        #[cfg(feature = "openai-responses")]
        let request_body_limit = agentic_request_body_cap(config.body_limits.max_request_bytes, budget_policy);
        #[cfg(not(feature = "openai-responses"))]
        let request_body_limit = config.body_limits.max_request_bytes;
        #[cfg(any(feature = "openai-mcp-tools", feature = "anthropic-mcp-connector-filter"))]
        crate::mcp_request_named::validate_request_named_mcp_servers(&entries, &chains, &listener.name)?;
        #[cfg(feature = "token-rate-limit-filter")]
        validate_shared_token_quota_pipeline(&entries, &chains, &listener.name)?;
        #[cfg(feature = "llmd-ext-proc")]
        validate_endpoint_picker_response_order(
            &entries,
            &registry,
            &chains,
            &config.insecure_options,
            &config.clusters,
            &listener.name,
        )?;
        validate_token_count_auto_pipeline(&entries, &listener.name)?;
        let mut pipeline = build_listener_pipeline(&mut entries, &registry, &chains, config, &listener.name)?;
        configure_pipeline(
            &mut pipeline,
            config,
            health_registry,
            kv_stores,
            inflight_registry,
            subrequest_client,
            request_body_limit,
        )?;
        #[cfg(feature = "openai-responses")]
        if let Some(policy) = budget_policy {
            pipeline.add_pipeline_extension(Box::new(policy));
        }
        attach(listener, &mut pipeline);

        validate_provider_boundary(listener, &entries, &chains)?;
        validate_pipeline(&pipeline, &entries, &listener.name, &config.insecure_options)?;

        protocols.insert(listener.name.clone(), (listener.protocol, listener.http1_only));
        pipelines.insert(listener.name.clone(), Arc::new(pipeline));
    }

    Ok(ListenerPipelines::with_bound_protocols(pipelines, protocols))
}

/// Require Endpoint Picker Protocol `ext_proc` to observe the worker's response.
///
/// Response-body hooks run in reverse declaration order, so a filter listed
/// after `ext_proc` handles each chunk first. EPP accounts for the bytes the
/// worker sent; one that can rewrite them, such as a protocol translator, must
/// be listed before `ext_proc`. This ordering applies to the top-level
/// listener pipeline; branch filters never run body hooks. EPP response
/// conditions, however, are also invalid in direct IRR step pipelines because
/// both their response-header and response-body hooks run there.
///
/// Each later top-level entry is built the way the listener builds it, so
/// filters that bind an outbound chain are checked too.
#[cfg(feature = "llmd-ext-proc")]
#[expect(
    clippy::too_many_arguments,
    reason = "validates ordering against the same dependencies used by listener construction"
)]
fn validate_endpoint_picker_response_order(
    entries: &[FilterEntry],
    registry: &FilterRegistry,
    chains: &HashMap<&str, &[FilterEntry]>,
    insecure_options: &InsecureOptions,
    clusters: &[praxis_core::config::Cluster],
    listener_name: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    validate_endpoint_picker_response_conditions(entries, listener_name)?;

    let Some((picker, _)) = entries.iter().enumerate().find(|(_, entry)| is_picker(entry)) else {
        return Ok(());
    };
    for entry in entries.iter().skip(picker + 1) {
        let mut single = [entry.clone()];
        let built = FilterPipeline::build_with_chains(&mut single, registry, chains, insecure_options, clusters)?;
        if built.body_capabilities().any_response_body_writer {
            return Err(format!(
                "listener '{listener_name}': filter '{}' rewrites response bodies and must be listed before \
                 ext_proc with endpoint_picker_protocol, so EPP observes the worker's response",
                entry.filter_type
            )
            .into());
        }
    }
    Ok(())
}

/// Validate that `token_count` with `provider: auto` can resolve a parser.
///
/// Auto mode reads the `AiOperationMatch` that `ai_operation` publishes, so a
/// chain that configures auto without the classifier meters nothing while
/// looking configured — every request is simply unclassified. Fail at startup
/// with the remedy instead: add `ai_operation` before `token_count`, or select
/// an explicit `provider`.
fn validate_token_count_auto_pipeline(
    entries: &[FilterEntry],
    listener_name: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let classifiers = filter_indices(entries, "ai_operation");
    for counter_index in filter_indices(entries, "token_count") {
        let Some(counter) = entries.get(counter_index) else {
            continue;
        };
        if config_str(counter, "provider") != Some("auto") {
            continue;
        }
        if !classifiers.iter().any(|class_index| class_index < &counter_index) {
            return Err(format!(
                "listener '{listener_name}': token_count with provider: auto requires an ai_operation filter earlier in the same chain; add ai_operation before token_count or set an explicit provider"
            )
            .into());
        }
    }
    Ok(())
}

/// Reject conditional EPP filters in the listener and in direct IRR steps.
///
/// Core builds every IRR step as a nested pipeline, so its EPP response hooks
/// have the same header-before-body lifecycle invariant. Core rejects nested
/// IRRs and branch chains in a step, so this needs to inspect only the direct
/// `steps[].filters` entries.
#[cfg(feature = "llmd-ext-proc")]
fn validate_endpoint_picker_response_conditions(
    entries: &[FilterEntry],
    listener_name: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let conditional_epp = |entry: &FilterEntry| is_picker(entry) && !entry.response_conditions.is_empty();
    if entries.iter().any(&conditional_epp) || direct_irr_step_contains(entries, &conditional_epp)? {
        return Err(format!(
            "listener '{listener_name}': ext_proc with endpoint_picker_protocol requires empty response_conditions"
        )
        .into());
    }

    Ok(())
}

/// Whether a direct IRR step contains an entry accepted by `matches`.
///
/// Core rejects an IRR nested in a step, so its direct step filters are the
/// only nested pipelines that this listener-level validation must inspect.
#[cfg(feature = "llmd-ext-proc")]
fn direct_irr_step_contains(
    entries: &[FilterEntry],
    matches: &impl Fn(&FilterEntry) -> bool,
) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
    for entry in entries {
        if entry.filter_type != "iterative_request_router" {
            continue;
        }
        let Some(steps) = entry.config.get("steps").and_then(serde_yaml::Value::as_sequence) else {
            continue;
        };
        for step in steps {
            let Some(filters) = step.get("filters").and_then(serde_yaml::Value::as_sequence) else {
                continue;
            };
            let step_entries: Vec<FilterEntry> = filters
                .iter()
                .cloned()
                .map(serde_yaml::from_value)
                .collect::<Result<_, _>>()?;
            if step_entries.iter().any(matches) {
                return Ok(true);
            }
        }
    }

    Ok(false)
}

/// Validate the single-source response chain used by shared quota enforcement.
///
/// Request filters are declared in `token_rate_limit -> policy ->
/// token_count` order so their response-body hooks run in the inverse order.
/// Requiring unconditional, unique producers prevents a missing branch or
/// response condition from silently settling a reservation at its estimate.
#[cfg(feature = "token-rate-limit-filter")]
#[expect(
    clippy::too_many_lines,
    reason = "keeps uniqueness, conditions, and ordering in one startup invariant audit"
)]
fn validate_shared_token_quota_pipeline(
    entries: &[FilterEntry],
    chains: &HashMap<&str, &[FilterEntry]>,
    listener_name: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if branch_contains(entries, chains, &mut HashSet::new(), &is_shared_quota_limiter) {
        return Err(format!(
            "listener '{listener_name}': token_rate_limit with use_token_quota must be top-level, not branch-conditional"
        )
        .into());
    }
    let shared_limiters = entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.filter_type == "token_rate_limit" && config_bool(entry, "use_token_quota"))
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    if shared_limiters.is_empty() {
        return Ok(());
    }

    let policy_filters = filter_indices(entries, "policy");
    let token_counters = filter_indices(entries, "token_count");
    let ([policy_index], [count_index]) = (policy_filters.as_slice(), token_counters.as_slice()) else {
        return Err(format!(
            "listener '{listener_name}': token_rate_limit with use_token_quota requires exactly one policy and one token_count filter"
        )
        .into());
    };
    let (Some(policy), Some(counter)) = (entries.get(*policy_index), entries.get(*count_index)) else {
        return Err(format!("listener '{listener_name}': internal shared quota filter index is invalid").into());
    };
    if config_str(policy, "body_access").is_some_and(|mode| mode != "read_only") {
        return Err(format!(
            "listener '{listener_name}': policy must use body_access: read_only when token_rate_limit uses shared quota"
        )
        .into());
    }
    if policy.failure_mode != FailureMode::Closed
        || counter.failure_mode != FailureMode::Closed
        || !policy.conditions.is_empty()
        || !policy.response_conditions.is_empty()
        || !counter.conditions.is_empty()
        || !counter.response_conditions.is_empty()
    {
        return Err(format!(
            "listener '{listener_name}': policy and token_count must be unconditional and fail-closed when token_rate_limit uses shared quota"
        )
        .into());
    }
    if shared_limiters.iter().any(|index| index >= policy_index) || policy_index >= count_index {
        return Err(format!(
            "listener '{listener_name}': shared quota filters must be ordered token_rate_limit -> policy -> token_count"
        )
        .into());
    }
    Ok(())
}

/// Whether an entry is a shared-quota limiter.
#[cfg(feature = "token-rate-limit-filter")]
fn is_shared_quota_limiter(entry: &FilterEntry) -> bool {
    entry.filter_type == "token_rate_limit" && config_bool(entry, "use_token_quota")
}

/// Detect a matching entry nested in any reachable inline or named branch.
fn branch_contains(
    entries: &[FilterEntry],
    chains: &HashMap<&str, &[FilterEntry]>,
    visited: &mut HashSet<String>,
    matches: &impl Fn(&FilterEntry) -> bool,
) -> bool {
    entries.iter().any(|entry| {
        entry.branch_chains.as_ref().is_some_and(|branches| {
            branches.iter().any(|branch| {
                branch.chains.iter().any(|chain| {
                    let nested = match chain {
                        ChainRef::Inline { filters, .. } => filters.as_slice(),
                        ChainRef::Named(name) => {
                            if visited.insert(name.clone()) {
                                chains.get(name.as_str()).copied().unwrap_or_default()
                            } else {
                                &[]
                            }
                        },
                    };
                    nested.iter().any(matches) || branch_contains(nested, chains, visited, matches)
                })
            })
        })
    })
}

/// Return every index for one filter type in an expanded listener chain.
fn filter_indices(entries: &[FilterEntry], filter_type: &str) -> Vec<usize> {
    entries
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| (entry.filter_type == filter_type).then_some(index))
        .collect()
}

/// Identify a filter using the llm-d endpoint-picker protocol.
fn is_picker(entry: &FilterEntry) -> bool {
    entry.filter_type == "ext_proc" && config_bool(entry, "endpoint_picker_protocol")
}

/// Read one boolean from a filter's flattened configuration mapping.
fn config_bool(entry: &FilterEntry, field: &str) -> bool {
    entry.config.get(field).and_then(serde_yaml::Value::as_bool) == Some(true)
}

/// Read one string from a filter's flattened configuration mapping.
fn config_str<'a>(entry: &'a FilterEntry, field: &str) -> Option<&'a str> {
    entry.config.get(field).and_then(serde_yaml::Value::as_str)
}

/// Clone `registry` and hand it the proxy's shared sub-request `connector` as
/// its policy connector, so every `policy` filter `build_with_chains`
/// constructs from the returned registry dials through one runtime's keepalive
/// pool, admission limit, and circuit breaker instead of opening its own.
///
/// Cloning (rather than mutating the caller's registry) keeps the connector
/// scoped to this build: praxis core's per-runtime `runtime_registry` has the
/// same shape, and the server sets the connector on its own copy each time it
/// resolves pipelines.
fn runtime_registry_with_policy_connector(
    registry: &FilterRegistry,
    subrequest_client: &praxis_core::subrequest::SubRequestClient,
) -> FilterRegistry {
    let mut runtime = registry.clone();
    runtime.set_policy_connector(subrequest_client.connector());
    runtime
}

/// Prepare the loop budget and IRR response caps before building a listener
/// pipeline. The integration harness uses this same path as the server.
///
/// # Errors
///
/// Returns an error for invalid loop configuration or an unbounded loop route.
#[cfg(feature = "openai-responses")]
pub fn prepare_agentic_budget_entries(
    entries: &mut [FilterEntry],
    chains: &mut HashMap<String, Vec<FilterEntry>>,
) -> Result<Option<AgenticBudgetPolicy>, Box<dyn std::error::Error + Send + Sync>> {
    // Scan against a stable snapshot while rewriting both the listener entries
    // and its named branch chains. The response cap is local to this listener.
    let original = chains.clone();
    let original_refs: HashMap<&str, &[_]> = original
        .iter()
        .map(|(name, filters)| (name.as_str(), filters.as_slice()))
        .collect();
    let policy = agentic_budget_policy(entries, &original_refs)?;
    if let Some(policy) = policy {
        cap_agentic_irr_responses(entries, &original_refs, policy)?;
        for filters in chains.values_mut() {
            cap_agentic_irr_responses(filters, &original_refs, policy)?;
        }
        let rewritten_refs: HashMap<&str, &[_]> = chains
            .iter()
            .map(|(name, filters)| (name.as_str(), filters.as_slice()))
            .collect();
        validate_agentic_irr_caps(entries, &rewritten_refs, policy)?;
    }
    Ok(policy)
}

/// Clamp the whole listener's raw request-body buffer before any filter sees
/// a create body. This also constrains other routes on that listener until
/// core exposes a route-specific transport limit.
#[cfg(feature = "openai-responses")]
#[must_use]
pub fn agentic_request_body_cap(configured: Option<usize>, policy: Option<AgenticBudgetPolicy>) -> Option<usize> {
    policy.map_or(configured, |policy| {
        let maximum = policy.max_request_body_bytes();
        Some(configured.map_or(maximum, |configured| configured.min(maximum)))
    })
}

/// Discover nested loop limits at pipeline construction, before the first
/// request filter can parse or copy a body. Branches are combined by the
/// smallest reachable limit because their runtime selection is not yet known.
#[cfg(feature = "openai-responses")]
#[expect(
    clippy::too_many_lines,
    reason = "recursive traversal of nested IRR steps and branch chains"
)]
fn agentic_budget_policy(
    entries: &[FilterEntry],
    chains: &HashMap<&str, &[FilterEntry]>,
) -> Result<Option<AgenticBudgetPolicy>, Box<dyn std::error::Error + Send + Sync>> {
    #[expect(
        clippy::too_many_lines,
        reason = "recursive traversal of nested IRR steps and branch chains"
    )]
    fn visit(
        entries: &[FilterEntry],
        chains: &HashMap<&str, &[FilterEntry]>,
        visited: &mut HashSet<String>,
        policy: &mut Option<AgenticBudgetPolicy>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        for entry in entries {
            if entry.filter_type == "openai_agentic_loop" {
                let next = AgenticBudgetPolicy::from_config(&entry.config)?;
                *policy = Some(policy.map_or(next, |current| current.min(next)));
            }
            if entry.filter_type == "iterative_request_router"
                && let Some(steps) = entry.config.get("steps").and_then(serde_yaml::Value::as_sequence)
            {
                for step in steps {
                    if let Some(filters) = step.get("filters").and_then(serde_yaml::Value::as_sequence) {
                        let nested: Vec<FilterEntry> = filters
                            .iter()
                            .cloned()
                            .map(serde_yaml::from_value)
                            .collect::<Result<_, _>>()?;
                        visit(&nested, chains, visited, policy)?;
                    }
                }
            }
            if let Some(branches) = &entry.branch_chains {
                for chain in branches.iter().flat_map(|branch| branch.chains.iter()) {
                    match chain {
                        ChainRef::Inline { filters, .. } => visit(filters, chains, visited, policy)?,
                        ChainRef::Named(name) if visited.insert(name.clone()) => {
                            if let Some(filters) = chains.get(name.as_str()) {
                                visit(filters, chains, visited, policy)?;
                            }
                        },
                        ChainRef::Named(_) => {},
                    }
                }
            }
        }
        Ok(())
    }

    let mut policy = None;
    visit(entries, chains, &mut HashSet::new(), &mut policy)?;
    Ok(policy)
}

/// Lower loop-bearing IRR transport caps before core builds their subpipelines.
/// Core buffers that response before any AI body hook can reject it.
#[cfg(feature = "openai-responses")]
#[expect(
    clippy::too_many_lines,
    reason = "rewrites reachable inline and nested IRR configs before core builds them"
)]
fn cap_agentic_irr_responses(
    entries: &mut [FilterEntry],
    chains: &HashMap<&str, &[FilterEntry]>,
    policy: AgenticBudgetPolicy,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    for entry in entries {
        if entry.filter_type == "iterative_request_router"
            && let Some(steps) = entry.config.get("steps").and_then(serde_yaml::Value::as_sequence)
        {
            let mut step_entries = Vec::new();
            for step in steps {
                if let Some(filters) = step.get("filters").and_then(serde_yaml::Value::as_sequence) {
                    let parsed: Vec<FilterEntry> = filters
                        .iter()
                        .cloned()
                        .map(serde_yaml::from_value)
                        .collect::<Result<_, _>>()?;
                    step_entries.extend(parsed);
                }
            }
            if agentic_budget_policy(&step_entries, chains)?.is_some() {
                let maximum = policy.max_irr_response_bytes();
                let configured = configured_irr_response_cap(&entry.config)?;
                if let Some(mapping) = entry.config.as_mapping_mut() {
                    mapping.insert(
                        serde_yaml::Value::String("max_response_bytes".to_owned()),
                        serde_yaml::to_value(configured.min(maximum))?,
                    );
                }
            }
            // A step may itself contain an IRR. Rewrite that nested config
            // before core builds the step's subpipeline.
            if let Some(steps) = entry
                .config
                .get_mut("steps")
                .and_then(serde_yaml::Value::as_sequence_mut)
            {
                for step in steps {
                    if let Some(filters) = step.get_mut("filters").and_then(serde_yaml::Value::as_sequence_mut) {
                        for filter in filters {
                            let mut nested: FilterEntry = serde_yaml::from_value(filter.clone())?;
                            cap_agentic_irr_responses(std::slice::from_mut(&mut nested), chains, policy)?;
                            *filter = serde_yaml::to_value(nested)?;
                        }
                    }
                }
            }
        }
        if let Some(branches) = &mut entry.branch_chains {
            for chain in branches.iter_mut().flat_map(|branch| branch.chains.iter_mut()) {
                if let ChainRef::Inline { filters, .. } = chain {
                    cap_agentic_irr_responses(filters, chains, policy)?;
                }
            }
        }
    }
    Ok(())
}

/// Read the effective core IRR response cap while preserving malformed values.
#[cfg(feature = "openai-responses")]
fn configured_irr_response_cap(config: &serde_yaml::Value) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
    // This is the default in the pinned core IRR. A present invalid value must
    // retain core's validation error instead of being silently overwritten.
    const DEFAULT_IRR_RESPONSE_BYTES: usize = 10_485_760;
    match config.get("max_response_bytes") {
        None => Ok(DEFAULT_IRR_RESPONSE_BYTES),
        Some(value) => {
            let value = value
                .as_u64()
                .ok_or("iterative_request_router.max_response_bytes must be a positive integer")?;
            Ok(usize::try_from(value)?)
        },
    }
}

/// Core 0.7.2 buffers an IRR subresponse before any AI response filter runs.
/// Require its existing transport cap to fit inside the budget's raw-response
/// reserve, even when an unrelated IRR on this listener has a larger cap.
#[cfg(feature = "openai-responses")]
#[expect(
    clippy::too_many_lines,
    reason = "validates the same nested IRR and branch graph as cap preparation"
)]
fn validate_agentic_irr_caps(
    entries: &[FilterEntry],
    chains: &HashMap<&str, &[FilterEntry]>,
    policy: AgenticBudgetPolicy,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    #[expect(
        clippy::too_many_lines,
        reason = "walks nested IRR steps and branch chains with cycle protection"
    )]
    fn visit(
        entries: &[FilterEntry],
        chains: &HashMap<&str, &[FilterEntry]>,
        visited: &mut HashSet<(String, bool)>,
        maximum: usize,
        inside_irr: bool,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        for entry in entries {
            // Only enforce loop placement when the loop can actually be
            // registered. With `openai-agentic-loop` disabled (but the Responses
            // budget still active), `openai_agentic_loop` is an unknown filter:
            // let registration report that rather than pre-empting it with a
            // placement error here.
            #[cfg(feature = "openai-agentic-loop")]
            if entry.filter_type == "openai_agentic_loop" && !inside_irr {
                return Err("openai_agentic_loop requires a bounded iterative_request_router step".into());
            }
            if entry.filter_type == "iterative_request_router"
                && let Some(steps) = entry.config.get("steps").and_then(serde_yaml::Value::as_sequence)
            {
                let mut step_entries = Vec::new();
                for step in steps {
                    if let Some(filters) = step.get("filters").and_then(serde_yaml::Value::as_sequence) {
                        let parsed: Vec<FilterEntry> = filters
                            .iter()
                            .cloned()
                            .map(serde_yaml::from_value)
                            .collect::<Result<_, _>>()?;
                        step_entries.extend(parsed);
                    }
                }
                if agentic_budget_policy(&step_entries, chains)?.is_some() {
                    let cap = configured_irr_response_cap(&entry.config)?;
                    if cap > maximum {
                        return Err(format!(
                            "iterative_request_router with openai_agentic_loop requires max_response_bytes <= {maximum} for the retained-payload budget"
                        )
                        .into());
                    }
                }
                visit(&step_entries, chains, visited, maximum, true)?;
            }
            if let Some(branches) = &entry.branch_chains {
                for chain in branches.iter().flat_map(|branch| branch.chains.iter()) {
                    match chain {
                        ChainRef::Inline { filters, .. } => visit(filters, chains, visited, maximum, inside_irr)?,
                        ChainRef::Named(name) if visited.insert((name.clone(), inside_irr)) => {
                            if let Some(filters) = chains.get(name.as_str()) {
                                visit(filters, chains, visited, maximum, inside_irr)?;
                            }
                        },
                        ChainRef::Named(_) => {},
                    }
                }
            }
        }
        Ok(())
    }

    visit(
        entries,
        chains,
        &mut HashSet::new(),
        policy.max_irr_response_bytes(),
        false,
    )
}

/// Build the server-owned gate placed before store consumers on a listener
/// whose store registry is provisioned asynchronously.
#[cfg(feature = "store")]
fn store_readiness_gate_entry() -> FilterEntry {
    FilterEntry {
        filter_type: praxis_ai_filters::STORE_READINESS_GATE_FILTER_NAME.to_owned(),
        branch_chains: None,
        conditions: Vec::new(),
        name: None,
        response_conditions: Vec::new(),
        failure_mode: FailureMode::Closed,
        config: serde_yaml::Value::Mapping(serde_yaml::Mapping::new()),
    }
}

/// Apply body limits, health registry, KV stores, and insecure options to a
/// pipeline. Store registries are attached by the caller's `attach` hook.
#[expect(
    clippy::too_many_arguments,
    reason = "threads config, registries, shared services, and the effective transport cap"
)]
fn configure_pipeline(
    pipeline: &mut FilterPipeline,
    config: &Config,
    health_registry: &praxis_core::health::HealthRegistry,
    kv_stores: &praxis_core::kv::KvStoreRegistry,
    inflight_registry: &praxis_ai_filters::InFlightRegistry,
    subrequest_client: &praxis_core::subrequest::SubRequestClient,
    request_body_limit: Option<usize>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let limits = BodyLimitsConfig {
        max_buffer_bytes: config.body_limits.max_buffer_bytes,
        max_request_bytes: request_body_limit,
        max_response_bytes: config.body_limits.max_response_bytes,
    };
    pipeline.configure_body_limits(&limits, config.insecure_options.allow_unbounded_body)?;
    if !health_registry.is_empty() {
        pipeline.set_health_registry(Arc::clone(health_registry));
    }
    if !kv_stores.is_empty() {
        pipeline.set_kv_stores(kv_stores.clone());
    }
    crate::install_pipeline_extensions(pipeline, inflight_registry);
    pipeline.set_subrequest_client(subrequest_client.clone());
    // Propagate the private-upstream override into the pipeline and its nested
    // callout chains (e.g. `openai_file_resolve`'s and the MCP callouts'
    // outbound chains) so their runtime SSRF checks read the configured value on
    // every (re)build.
    pipeline.set_allow_private_upstreams(config.insecure_options.allow_private_upstreams);
    pipeline.apply_insecure_options(&config.insecure_options);
    // Per-filter duration histograms are opt-in; without this the
    // `metrics.filter_duration` flag would parse but never take effect.
    pipeline.set_record_filter_duration_metrics(config.metrics.filter_duration);
    Ok(())
}

// -----------------------------------------------------------------------------
// Pipeline Validation
// -----------------------------------------------------------------------------

/// Enforce the non-bypassable trust contract for AI-owned provider-hop context.
///
/// `x-ai-routing-*` fields are intentionally outside Praxis's reserved namespace
/// so they can cross the upstream boundary. Every provider consumer therefore
/// requires mandatory client certificates and an unconditional, fail-closed
/// `peer_identity_trust` as the first filter in the provider chain.
fn validate_provider_boundary(
    listener: &Listener,
    entries: &[FilterEntry],
    chains: &HashMap<&str, &[FilterEntry]>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if branch_contains(entries, chains, &mut HashSet::new(), &|entry| {
        entry.filter_type == "provider_route"
    }) {
        return Err(format!(
            "listener '{}': provider_route must be top-level, not branch-conditional",
            listener.name
        )
        .into());
    }

    let provider_indices = entries
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| (entry.filter_type == "provider_route").then_some(index))
        .collect::<Vec<_>>();
    if provider_indices.is_empty() {
        return Ok(());
    }

    validate_provider_listener_tls(listener)?;
    for provider_index in provider_indices {
        validate_provider_entry(listener, entries, provider_index)?;
    }

    Ok(())
}

/// Require mutual TLS on a listener that consumes provider context.
fn validate_provider_listener_tls(listener: &Listener) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if listener
        .tls
        .as_ref()
        .is_none_or(|tls| tls.client_cert_mode != ClientCertMode::Require)
    {
        return Err(format!(
            "listener '{}': provider_route requires tls.client_cert_mode: require",
            listener.name
        )
        .into());
    }
    Ok(())
}

/// Validate one provider consumer and its non-bypassable peer trust filter.
fn validate_provider_entry(
    listener: &Listener,
    entries: &[FilterEntry],
    provider_index: usize,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let provider = entries
        .get(provider_index)
        .ok_or_else(|| format!("listener '{}': invalid provider_route index", listener.name))?;
    validate_unconditional_closed(&listener.name, provider)?;
    let peer = required_peer_identity_trust(&listener.name, entries, provider_index)?;
    validate_unconditional_closed(&listener.name, peer)?;
    Ok(())
}

/// Find the mandatory first-position peer trust filter for a provider consumer.
fn required_peer_identity_trust<'a>(
    listener_name: &str,
    entries: &'a [FilterEntry],
    provider_index: usize,
) -> Result<&'a FilterEntry, Box<dyn std::error::Error + Send + Sync>> {
    let preceding = entries
        .get(..provider_index)
        .ok_or_else(|| format!("listener '{listener_name}': invalid provider_route prefix"))?;
    let (peer_index, peer) = preceding
        .iter()
        .enumerate()
        .rev()
        .find(|(_, entry)| entry.filter_type == "peer_identity_trust")
        .ok_or_else(|| {
            format!("listener '{listener_name}': provider_route requires a preceding peer_identity_trust")
        })?;
    if peer_index != 0 {
        return Err(format!(
            "listener '{listener_name}': peer_identity_trust must be the first filter in a provider chain"
        )
        .into());
    }
    Ok(peer)
}

/// Whether the filter always runs and propagates failure.
fn unconditional_closed(entry: &FilterEntry) -> bool {
    entry.conditions.is_empty() && entry.failure_mode == FailureMode::Closed
}

/// Require a security-boundary filter to execute unconditionally and fail closed.
fn validate_unconditional_closed(
    listener_name: &str,
    entry: &FilterEntry,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if !unconditional_closed(entry) {
        return Err(format!(
            "listener '{listener_name}': {} must be unconditional and fail-closed for the provider boundary",
            entry.filter_type
        )
        .into());
    }
    Ok(())
}

/// Run pipeline ordering validation; either fail or warn depending
/// on insecure option flags.
#[expect(
    clippy::allow_attributes,
    reason = "the lint only fires with some tracing feature sets"
)]
#[allow(
    clippy::cognitive_complexity,
    reason = "pre-existing complexity above threshold; tracing macro expansion varies with enabled features"
)]
fn validate_pipeline(
    pipeline: &FilterPipeline,
    entries: &[FilterEntry],
    listener_name: &str,
    insecure_options: &InsecureOptions,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let errors = pipeline.ordering_errors(
        entries,
        insecure_options.allow_open_security_filters,
        &insecure_options.effective_pipeline_checks(),
    );

    if insecure_options.skip_pipeline_validation {
        for msg in &errors {
            tracing::warn!(listener = %listener_name, "{msg}");
        }
    } else if !errors.is_empty() {
        for msg in &errors {
            tracing::error!(listener = %listener_name, "{msg}");
        }
        return Err(format!(
            "pipeline validation failed for listener '{listener_name}': {}",
            errors.join("; ")
        )
        .into());
    }

    for warning in pipeline.ordering_warnings() {
        tracing::warn!(listener = %listener_name, "{warning}");
    }

    Ok(())
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests {
    use praxis_core::{config::Config, health::HealthRegistry};
    use praxis_filter::FilterRegistry;

    use super::*;

    #[cfg(feature = "llmd-ext-proc")]
    #[test]
    fn deferred_guardrails_must_precede_selected_body_writers() {
        let config = Config::from_yaml(
            "
clusters: [{name: picker, endpoints: ['picker.example:50051'], http: {version: h2}}]
listeners: [{name: inference, address: '127.0.0.1:8080', filter_chains: [main]}]
filter_chains:
  - name: main
    filters:
      - filter: ext_proc
        cluster: picker
        defer_request_processing: true
        processing_mode: {request_body_mode: full_duplex_streamed}
      - filter: ai_guardrails
        defer_request_processing: true
        provider: {type: nemo, endpoint: 'http://127.0.0.1:3001/v1/checks'}
",
        )
        .unwrap();
        let registry = crate::build_full_registry(&test_client());
        let mut entries = config.filter_chains[0].filters.clone();
        let build = |entries: &mut [FilterEntry]| {
            build_listener_pipeline(entries, &registry, &HashMap::new(), &config, "inference")
        };
        let error = build(&mut entries.clone())
            .err()
            .expect("writer before deferred screening must fail at startup");
        assert!(
            error
                .to_string()
                .contains("selected-upstream body writer 'ext_proc' must follow deferred ai_guardrails"),
            "{error}"
        );
        entries.reverse();
        build(&mut entries.clone())
            .expect("a selected-upstream writer may translate the screened body after the guardrail");
        entries.push(entries[0].clone());
        let error = build(&mut entries)
            .err()
            .expect("a writer between deferred guardrails must fail at startup");
        assert!(
            error.to_string().contains("selected-upstream body writer 'ext_proc'"),
            "{error}"
        );
    }

    #[cfg(feature = "llmd-ext-proc")]
    #[test]
    fn resolve_pipelines_accepts_endpoint_picker_without_work_stealing() {
        let config = Config::from_yaml(
            r#"
runtime:
  work_stealing: false
clusters: [{name: picker, endpoints: ['picker.example:50051'], http: {version: h2}}]
listeners:
  - name: inference
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: ext_proc
        cluster: picker
        endpoint_picker_protocol: true
        processing_mode:
          request_body_mode: full_duplex_streamed
          response_header_mode: send
          response_body_mode: full_duplex_streamed
"#,
        )
        .expect("endpoint picker config should parse");
        let client = test_client();
        let registry = crate::build_full_registry(&client);

        resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &client,
        )
        .expect("async endpoint picker should support a current-thread runtime");
    }

    #[cfg(feature = "llmd-ext-proc")]
    #[test]
    fn resolve_pipelines_enforces_endpoint_picker_response_conditions() {
        let config = |response_conditions: &str| {
            Config::from_yaml(&format!(
                r#"
clusters:
  - name: picker
    endpoints: ['picker.example:50051']
    http:
      version: h2
listeners:
  - name: inference
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: ext_proc
        cluster: picker
        endpoint_picker_protocol: true
{response_conditions}        processing_mode:
          request_body_mode: full_duplex_streamed
          response_header_mode: send
          response_body_mode: full_duplex_streamed
"#
            ))
            .expect("endpoint picker config should parse")
        };
        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let conditional = config("        response_conditions:\n          - when:\n              status: [200]\n");
        let error = resolve_pipelines(
            &conditional,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &client,
        )
        .err()
        .expect("conditional endpoint picker must fail listener construction");
        assert!(
            error
                .to_string()
                .contains("ext_proc with endpoint_picker_protocol requires empty response_conditions"),
            "unexpected error: {error}"
        );

        let unconditional = config("");
        resolve_pipelines(
            &unconditional,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &client,
        )
        .expect("unconditional endpoint picker should build successfully");
    }

    #[cfg(feature = "llmd-ext-proc")]
    #[test]
    fn resolve_pipelines_enforces_endpoint_picker_response_conditions_in_irr_step() {
        let config = |response_conditions: &str| {
            Config::from_yaml(&format!(
                r#"
clusters:
  - name: picker
    endpoints: ['picker.example:50051']
    http:
      version: h2
listeners:
  - name: inference
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: iterative_request_router
        initial_step: call-worker
        steps:
          - name: call-worker
            filters:
              - filter: ext_proc
                cluster: picker
                endpoint_picker_protocol: true
{response_conditions}                processing_mode:
                  request_body_mode: full_duplex_streamed
                  response_header_mode: send
                  response_body_mode: full_duplex_streamed
"#
            ))
            .expect("IRR endpoint picker config should parse")
        };
        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let conditional = config(
            "                response_conditions:\n                  - when:\n                      status: [200]\n",
        );
        let error = resolve_pipelines(
            &conditional,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &client,
        )
        .err()
        .expect("conditional endpoint picker in an IRR step must fail listener construction");
        assert!(
            error
                .to_string()
                .contains("ext_proc with endpoint_picker_protocol requires empty response_conditions"),
            "unexpected error: {error}"
        );

        let unconditional = config("");
        resolve_pipelines(
            &unconditional,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &client,
        )
        .expect("unconditional endpoint picker in an IRR step should build successfully");
    }

    #[cfg(feature = "llmd-ext-proc")]
    fn picker_cluster() -> praxis_core::config::Cluster {
        serde_yaml::from_str("name: picker\nendpoints: ['picker.example:50051']\nhttp: {version: h2}").unwrap()
    }

    #[cfg(feature = "llmd-ext-proc")]
    #[test]
    fn endpoint_picker_rejects_a_response_rewriter_listed_after_it() {
        let picker = "
- filter: ext_proc
  cluster: picker
  endpoint_picker_protocol: true
  processing_mode:
    request_body_mode: full_duplex_streamed
    response_header_mode: send
    response_body_mode: full_duplex_streamed
";
        let translator = "
- filter: anthropic_messages_to_chat_completions_stream
";
        let selector = "
- filter: endpoint_selector
  source_header: x-gateway-destination-endpoint
";
        let client = test_client();
        let registry = crate::build_full_registry(&client);
        for (order, rejected) in [
            ([translator, picker, selector], false),
            ([picker, selector, translator], true),
            ([picker, translator, selector], true),
        ] {
            let entries: Vec<FilterEntry> = serde_yaml::from_str(&order.concat()).expect("entries should parse");
            let result = validate_endpoint_picker_response_order(
                &entries,
                &registry,
                &HashMap::new(),
                &InsecureOptions::default(),
                &[picker_cluster()],
                "inference",
            );
            assert_eq!(result.is_err(), rejected, "order {order:?}: {result:?}");
            if let Err(error) = result {
                assert!(
                    error.to_string().contains(
                        "filter 'anthropic_messages_to_chat_completions_stream' rewrites response bodies and must be \
                         listed before ext_proc"
                    ),
                    "unexpected error: {error}"
                );
            }
        }
    }

    #[cfg(feature = "llmd-ext-proc")]
    #[test]
    fn endpoint_picker_rejects_response_conditions() {
        let picker = "
- filter: ext_proc
  cluster: picker
  endpoint_picker_protocol: true
  processing_mode:
    request_body_mode: full_duplex_streamed
    response_header_mode: send
    response_body_mode: full_duplex_streamed
";
        let cases = [
            (
                "header condition on the first EPP",
                format!(
                    "{picker}\n  response_conditions:\n    - when:\n        headers:\n          content-type: text/event-stream\n"
                ),
            ),
            (
                "status condition on the first EPP",
                format!("{picker}\n  response_conditions:\n    - when:\n        status: [200]\n"),
            ),
            (
                "condition on a later EPP",
                format!("{picker}{picker}\n  response_conditions:\n    - unless:\n        status: [500]\n"),
            ),
        ];
        let client = test_client();
        let registry = crate::build_full_registry(&client);
        for (case, yaml) in cases {
            let entries: Vec<FilterEntry> = serde_yaml::from_str(&yaml).expect("entries should parse");
            let error = validate_endpoint_picker_response_order(
                &entries,
                &registry,
                &HashMap::new(),
                &InsecureOptions::default(),
                &[picker_cluster()],
                "inference",
            )
            .expect_err("endpoint picker response conditions must be rejected");
            assert!(
                error
                    .to_string()
                    .contains("ext_proc with endpoint_picker_protocol requires empty response_conditions"),
                "unexpected error for {case}: {error}"
            );
        }
    }

    #[cfg(all(feature = "llmd-ext-proc", feature = "openai-file-resolve-filter"))]
    #[test]
    fn endpoint_picker_accepts_a_chain_binding_filter_listed_after_it() {
        let yaml = r#"
- filter: ext_proc
  cluster: picker
  endpoint_picker_protocol: true
  processing_mode:
    request_body_mode: full_duplex_streamed
    response_header_mode: send
    response_body_mode: full_duplex_streamed
- filter: openai_file_resolve
  cluster: files-api
  allow_pre_security_callout: true
"#;
        let client = test_client();
        let registry = crate::build_full_registry(&client);
        let entries: Vec<FilterEntry> = serde_yaml::from_str(yaml).expect("entries should parse");
        let cluster = serde_yaml::from_str("name: files-api\nendpoints: [files-api:8321]").unwrap();
        validate_endpoint_picker_response_order(
            &entries,
            &registry,
            &HashMap::new(),
            &InsecureOptions::default(),
            &[picker_cluster(), cluster],
            "inference",
        )
        .expect("a filter that binds an outbound chain and does not rewrite response bodies must be accepted");
    }

    #[test]
    fn token_count_auto_requires_the_classifier_before_it() {
        let valid: Vec<FilterEntry> = serde_yaml::from_str(
            "
- filter: ai_operation
- filter: token_count
  provider: auto
",
        )
        .unwrap();
        validate_token_count_auto_pipeline(&valid, "inference").unwrap();

        for (yaml, expected) in [
            (
                "
- filter: token_count
  provider: auto
",
                "requires an ai_operation filter earlier",
            ),
            (
                "
- filter: token_count
  provider: auto
- filter: ai_operation
",
                "requires an ai_operation filter earlier",
            ),
        ] {
            let entries: Vec<FilterEntry> = serde_yaml::from_str(yaml).unwrap();
            let error = validate_token_count_auto_pipeline(&entries, "inference")
                .expect_err("auto without a preceding classifier must fail validation");
            assert!(
                error.to_string().contains(expected),
                "unexpected error for auto without a classifier: {error}"
            );
        }
    }

    #[test]
    fn token_count_explicit_provider_needs_no_classifier() {
        let entries: Vec<FilterEntry> = serde_yaml::from_str(
            "
- filter: token_count
  provider: anthropic
",
        )
        .unwrap();
        validate_token_count_auto_pipeline(&entries, "inference")
            .expect("an explicit provider resolves its parser without classification");
    }

    #[cfg(feature = "token-rate-limit-filter")]
    #[test]
    fn shared_token_quota_pipeline_requires_unique_unconditional_ordered_producers() {
        let valid: Vec<FilterEntry> = serde_yaml::from_str(
            "
- filter: token_rate_limit
  use_token_quota: true
- filter: policy
  body_access: read_only
- filter: token_count
",
        )
        .unwrap();
        validate_shared_token_quota_pipeline(&valid, &HashMap::new(), "inference").unwrap();

        for (yaml, expected) in [
            (
                "
- filter: token_rate_limit
  use_token_quota: true
- filter: token_count
",
                "exactly one policy and one token_count",
            ),
            (
                "
- filter: policy
- filter: token_rate_limit
  use_token_quota: true
- filter: token_count
",
                "token_rate_limit -> policy -> token_count",
            ),
            (
                "
- filter: token_rate_limit
  use_token_quota: true
- filter: policy
  body_access: read_write
- filter: token_count
",
                "policy must use body_access: read_only",
            ),
            (
                "
- filter: token_rate_limit
  use_token_quota: true
- filter: policy
  failure_mode: open
- filter: token_count
",
                "unconditional and fail-closed",
            ),
            (
                "
- filter: token_rate_limit
  use_token_quota: true
- filter: policy
  response_conditions:
    - when:
        status: [200]
- filter: token_count
",
                "must be unconditional",
            ),
            (
                "
- filter: token_rate_limit
  use_token_quota: true
- filter: policy
- filter: policy
- filter: token_count
",
                "exactly one policy and one token_count",
            ),
        ] {
            let entries: Vec<FilterEntry> = serde_yaml::from_str(yaml).unwrap();
            let error = validate_shared_token_quota_pipeline(&entries, &HashMap::new(), "inference").unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[cfg(feature = "token-rate-limit-filter")]
    #[test]
    fn shared_token_quota_limiter_must_not_be_branch_conditional() {
        let entries: Vec<FilterEntry> = serde_yaml::from_str(
            "
- filter: request_id
  branch_chains:
    - name: quota
      rejoin: terminal
      chains:
        - name: quota-inline
          filters:
            - filter: token_rate_limit
              use_token_quota: true
",
        )
        .unwrap();
        let error = validate_shared_token_quota_pipeline(&entries, &HashMap::new(), "inference").unwrap_err();
        assert!(error.to_string().contains("must be top-level"), "{error}");

        let named: Vec<FilterEntry> = serde_yaml::from_str(
            "
- filter: token_rate_limit
  use_token_quota: true
",
        )
        .unwrap();
        let named_entries: Vec<FilterEntry> = serde_yaml::from_str(
            "
- filter: request_id
  branch_chains:
    - name: quota
      rejoin: terminal
      chains: [quota-chain]
",
        )
        .unwrap();
        let chains = HashMap::from([("quota-chain", named.as_slice())]);
        let error = validate_shared_token_quota_pipeline(&named_entries, &chains, "inference").unwrap_err();
        assert!(error.to_string().contains("must be top-level"), "{error}");
    }

    #[test]
    fn filter_duration_flag_enables_per_filter_histograms() {
        let yaml = format!("metrics:\n  filter_duration: true\n{VALID_CONFIG_YAML}");
        let config = Config::from_yaml(&yaml).unwrap();
        let registry = FilterRegistry::with_builtins();
        let pipelines = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        )
        .unwrap();
        assert!(
            pipelines.get("web").unwrap().load().records_filter_duration_metrics(),
            "metrics.filter_duration must reach the pipeline"
        );

        let config = valid_config();
        let pipelines = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        )
        .unwrap();
        assert!(
            !pipelines.get("web").unwrap().load().records_filter_duration_metrics(),
            "per-filter histograms stay off by default"
        );
    }

    #[test]
    #[cfg(feature = "openai-responses")]
    fn nested_agentic_budget_is_available_before_request_filters() {
        let entries: Vec<FilterEntry> = serde_yaml::from_str(
            "
- filter: openai_responses_format
- filter: openai_responses_validate
- filter: iterative_request_router
  initial_step: inference
  steps:
    - name: inference
      filters:
        - filter: openai_agentic_loop
          max_retained_bytes: 8192
        - filter: openai_agentic_loop
          max_retained_bytes: 4096
",
        )
        .unwrap();
        let policy = agentic_budget_policy(&entries, &HashMap::new()).unwrap().unwrap();
        assert_eq!(policy.max_retained_bytes(), 4096);
    }

    #[test]
    #[cfg(feature = "openai-responses")]
    fn loop_transport_cap_is_lowered_before_core_builds_it() {
        let mut entries: Vec<FilterEntry> = serde_yaml::from_str(
            "\n- filter: iterative_request_router\n  initial_step: inference\n  max_response_bytes: 10485760\n  steps:\n    - name: inference\n      filters:\n        - filter: openai_agentic_loop\n          max_retained_bytes: 4096\n",
        )
        .unwrap();
        let policy = agentic_budget_policy(&entries, &HashMap::new()).unwrap().unwrap();
        cap_agentic_irr_responses(&mut entries, &HashMap::new(), policy).unwrap();
        validate_agentic_irr_caps(&entries, &HashMap::new(), policy).unwrap();
        assert_eq!(entries[0].config["max_response_bytes"].as_u64(), Some(512));
    }

    #[test]
    #[cfg(feature = "openai-responses")]
    fn named_branch_irr_receives_the_same_transport_cap() {
        let mut chains = HashMap::from([(
            "agentic".to_owned(),
            serde_yaml::from_str(
                "- filter: iterative_request_router\n  initial_step: inference\n  steps:\n    - name: inference\n      filters:\n        - filter: openai_agentic_loop\n",
            )
            .unwrap(),
        )]);
        let mut entries: Vec<FilterEntry> = serde_yaml::from_str(
            "- filter: request_id\n  branch_chains:\n    - name: go\n      rejoin: terminal\n      chains: [agentic]\n",
        )
        .unwrap();

        let policy = prepare_agentic_budget_entries(&mut entries, &mut chains)
            .unwrap()
            .unwrap();
        assert_eq!(policy.max_retained_bytes(), 67_108_864);
        assert_eq!(
            chains["agentic"][0].config["max_response_bytes"].as_u64(),
            Some(8_388_608)
        );
    }

    #[test]
    #[cfg(feature = "openai-responses")]
    fn nested_irr_receives_the_same_transport_cap() {
        let mut entries: Vec<FilterEntry> = serde_yaml::from_str(
            "- filter: iterative_request_router\n  initial_step: outer\n  steps:\n    - name: outer\n      filters:\n        - filter: iterative_request_router\n          initial_step: inference\n          steps:\n            - name: inference\n              filters:\n                - filter: openai_agentic_loop\n",
        )
        .unwrap();

        prepare_agentic_budget_entries(&mut entries, &mut HashMap::new()).unwrap();
        assert_eq!(entries[0].config["max_response_bytes"].as_u64(), Some(8_388_608));
        assert_eq!(
            entries[0].config["steps"][0]["filters"][0]["max_response_bytes"].as_u64(),
            Some(8_388_608),
        );
    }

    #[test]
    #[cfg(feature = "openai-responses")]
    fn loop_listener_raw_body_cap_precedes_parsing() {
        let policy =
            AgenticBudgetPolicy::from_config(&serde_yaml::from_str("max_retained_bytes: 4096").unwrap()).unwrap();
        assert_eq!(agentic_request_body_cap(Some(10_485_760), Some(policy)), Some(128));
        assert_eq!(agentic_request_body_cap(None, Some(policy)), Some(128));
        assert_eq!(agentic_request_body_cap(Some(64), Some(policy)), Some(64));
        assert_eq!(agentic_request_body_cap(Some(10_485_760), None), Some(10_485_760));

        let mut config = valid_config();
        config.body_limits.max_buffer_bytes = 4096.try_into().unwrap();
        let mut pipeline = FilterPipeline::build(&mut [], &FilterRegistry::with_builtins()).unwrap();
        configure_pipeline(
            &mut pipeline,
            &config,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
            agentic_request_body_cap(config.body_limits.max_request_bytes, Some(policy)),
        )
        .unwrap();
        assert_eq!(
            pipeline.request_body_ceiling(),
            Some(128),
            "the agentic request cap must survive wiring"
        );
        assert_eq!(
            pipeline.buffer_cap(),
            4096,
            "the independent buffering cap must also survive wiring"
        );
    }

    #[test]
    #[cfg(feature = "openai-responses")]
    fn malformed_loop_transport_cap_is_not_repaired() {
        let mut entries: Vec<FilterEntry> = serde_yaml::from_str(
            "\n- filter: iterative_request_router\n  initial_step: inference\n  max_response_bytes: invalid\n  steps:\n    - name: inference\n      filters:\n        - filter: openai_agentic_loop\n",
        )
        .unwrap();
        let policy = agentic_budget_policy(&entries, &HashMap::new()).unwrap().unwrap();
        assert!(cap_agentic_irr_responses(&mut entries, &HashMap::new(), policy).is_err());
    }

    #[test]
    #[cfg(feature = "openai-responses")]
    fn branch_only_agentic_budget_is_discovered_before_branch_consumption() {
        let config = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: request_id
        branch_chains:
          - name: bounded
            rejoin: terminal
            chains:
              - name: bounded-inline
                filters:
                  - filter: openai_agentic_loop
                    max_retained_bytes: 4096
                  - filter: static_response
                    status: 200
      - filter: static_response
        status: 200
"#,
        )
        .unwrap();
        let chains: HashMap<&str, &[FilterEntry]> = config
            .filter_chains
            .iter()
            .map(|chain| (chain.name.as_str(), chain.filters.as_slice()))
            .collect();
        let entries = &config.filter_chains[0].filters;
        assert_eq!(
            agentic_budget_policy(entries, &chains)
                .unwrap()
                .unwrap()
                .max_retained_bytes(),
            4096,
        );
    }

    #[test]
    fn resolve_pipelines_builds_for_each_listener() {
        let config = valid_config();
        let registry = FilterRegistry::with_builtins();
        let pipelines = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        )
        .unwrap();
        assert!(
            pipelines.get("web").is_some(),
            "pipeline should exist for 'web' listener"
        );
    }

    #[test]
    fn mcp_broker_example_validates_without_router() {
        let config = mcp_broker_config();
        let pipelines = resolve_mcp_broker(&config).expect("the shipped broker example must pass startup validation");
        assert!(pipelines.get("default").is_some(), "the MCP listener must be built");
    }

    #[test]
    fn mcp_broker_rejects_undefined_clusters() {
        let mut config = mcp_broker_config();
        config.filter_chains[0].filters[0].config["servers"][1]["cluster"] = "missing-mcp".into();

        let error = resolve_mcp_broker(&config)
            .err()
            .expect("an undefined broker target must fail startup validation");
        assert!(error.to_string().contains("'missing-mcp'"), "{error}");
    }

    #[test]
    fn mcp_broker_rejects_competing_router() {
        let mut config = mcp_broker_config();
        let router =
            serde_yaml::from_str("filter: router\nroutes:\n  - path_prefix: /\n    cluster: weather-mcp\n").unwrap();
        config.filter_chains[0].filters.insert(1, router);

        let error = resolve_mcp_broker(&config)
            .err()
            .expect("a router must not overwrite the broker's cluster selection");
        assert!(
            error.to_string().contains("multiple cluster-selecting filters"),
            "{error}"
        );
    }

    #[test]
    fn mcp_broker_current_profile_does_not_select_clusters() {
        let mut config = mcp_broker_config();
        let broker = &mut config.filter_chains[0].filters[0].config;
        broker["protocol_profile"] = "current".into();
        let mapping = broker.as_mapping_mut().unwrap();
        mapping.remove(serde_yaml::Value::from("cache_scope"));
        mapping.remove(serde_yaml::Value::from("cache_ttl_ms"));

        let error = resolve_mcp_broker(&config)
            .err()
            .expect("the current profile does not route tools/call");
        assert!(
            error.to_string().contains("load_balancer without a preceding"),
            "{error}"
        );

        let router =
            serde_yaml::from_str("filter: router\nroutes:\n  - path_prefix: /\n    cluster: weather-mcp\n").unwrap();
        config.filter_chains[0].filters[1].config["clusters"]
            .as_sequence_mut()
            .unwrap()
            .truncate(1);
        config.filter_chains[0].filters.insert(1, router);

        let pipelines = resolve_mcp_broker(&config)
            .expect("the current profile must not require its unused calendar cluster or conflict with the router");
        assert!(
            pipelines.get("default").is_some(),
            "the current-profile listener must be built"
        );
    }

    #[test]
    fn mcp_broker_backend_sessions_validates_without_router() {
        let config = Config::from_yaml(include_str!("../../examples/configs/mcp-session-broker.yaml")).unwrap();
        let pipelines = resolve_mcp_broker(&config)
            .expect("the current-profile broker example with backend sessions must pass startup validation");
        assert!(
            pipelines.get("default").is_some(),
            "the current-profile MCP listener must be built"
        );
    }

    #[test]
    fn build_registry_hands_policy_filters_the_shared_connector() {
        // Build-time contract for `policy` filters: pipeline construction must
        // hand the proxy's shared sub-request connector to the registry it
        // builds filters from, so a `policy` filter's outbound calls (JWKS
        // fetches, token exchanges) share one runtime's pool rather than each
        // opening its own. praxis core moved this from a process-global to a
        // per-registry connector, so the contract is now observable directly on
        // the build registry instead of through a registered probe filter.
        let registry = FilterRegistry::with_builtins();
        assert!(
            registry.policy_connector().is_none(),
            "a freshly built registry must not carry a policy connector"
        );

        let client = test_client();
        let runtime = runtime_registry_with_policy_connector(&registry, &client);

        let handed = runtime
            .policy_connector()
            .expect("pipeline construction must register a policy connector");
        assert!(
            std::ptr::eq(handed.connector(), client.connector().connector()),
            "policy filters must receive the proxy's shared connector"
        );
        assert!(
            registry.policy_connector().is_none(),
            "cloning must keep the caller's registry free of this build's connector"
        );
    }

    #[test]
    fn resolve_pipelines_does_not_mutate_callers_registry() {
        // Clone-discipline contract, asserted through the real production entry
        // point rather than the helper in isolation: `resolve_pipelines` ->
        // `build_listener_pipelines` hands `build_with_chains` a *cloned* runtime
        // registry carrying the connector, so the caller's registry must still
        // have no policy connector after a full build. This catches a regression
        // that set the connector on the caller's registry (or reordered the clone
        // so the shared registry is mutated in place) while
        // `build_registry_hands_policy_filters_the_shared_connector` proves the
        // cloned registry actually carries it. A built policy filter's own
        // connector is `pub(super)` in core and cannot be inspected from here, so
        // the shared-connector contract is asserted at the registry boundary,
        // exactly as praxis core tests its own `runtime_registry`.
        let registry = FilterRegistry::with_builtins();
        assert!(
            registry.policy_connector().is_none(),
            "a freshly built registry must not carry a policy connector"
        );

        let pipelines = resolve_pipelines(
            &valid_config(),
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        )
        .expect("the production build path must succeed");
        assert!(
            pipelines.get("web").is_some(),
            "the build must still produce a pipeline"
        );

        assert!(
            registry.policy_connector().is_none(),
            "resolve_pipelines must build from a clone and never mutate the caller's registry"
        );
    }

    #[test]
    fn config_rejects_unknown_filter_chain() {
        let config = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [nonexistent]
filter_chains:
  - name: main
    filters:
      - filter: static_response
        status: 200
"#,
        );
        assert!(
            config.is_err(),
            "config referencing nonexistent chain should fail to parse"
        );
    }

    #[test]
    fn resolve_pipelines_empty_chains_produces_empty_pipeline() {
        let config = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters: []
"#,
        )
        .unwrap();
        let registry = FilterRegistry::with_builtins();
        let pipelines = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        )
        .unwrap();
        let pipeline = pipelines.get("web").unwrap().load();
        assert!(
            pipeline.is_empty(),
            "pipeline with empty filter chain should have no filters"
        );
    }

    #[test]
    fn resolve_pipelines_multiple_chains_concatenated() {
        let config = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [observability, routing]
filter_chains:
  - name: observability
    filters:
      - filter: request_id
  - name: routing
    filters:
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: backend
      - filter: load_balancer
        clusters:
          - name: backend
            endpoints: ["10.0.0.1:80"]
insecure_options:
  allow_private_endpoints: true
"#,
        )
        .unwrap();
        let registry = FilterRegistry::with_builtins();
        let pipelines = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        )
        .unwrap();
        let pipeline = pipelines.get("web").unwrap().load();
        assert_eq!(pipeline.len(), 3, "two chains should produce 3 filters total");
    }

    #[test]
    fn resolve_pipelines_applies_body_limits() {
        let config = Config::from_yaml(
            r#"
body_limits:
  max_request_bytes: 1024
  max_response_bytes: 2048
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: backend
      - filter: load_balancer
        clusters:
          - name: backend
            endpoints: ["10.0.0.1:80"]
insecure_options:
  allow_private_endpoints: true
"#,
        )
        .unwrap();
        let registry = FilterRegistry::with_builtins();
        let pipelines = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        )
        .unwrap();
        let pipeline = pipelines.get("web").unwrap().load();
        let caps = pipeline.body_capabilities();
        assert!(caps.needs_request_body, "body limits should enable request body access");
        assert!(
            caps.needs_response_body,
            "body limits should enable response body access"
        );
        assert_eq!(
            caps.request_body_mode,
            praxis_filter::BodyMode::SizeLimit { max_bytes: 1024 },
            "default Stream should become SizeLimit for enforcement"
        );
        assert_eq!(
            caps.response_body_mode,
            praxis_filter::BodyMode::SizeLimit { max_bytes: 2048 },
            "default Stream should become SizeLimit for enforcement"
        );
    }

    #[test]
    fn model_inspection_inherits_configured_body_limits() {
        for (limits, insecure, expected, buffer_cap) in [
            ("", "", Some(10_485_760), 67_108_864),
            ("max_request_bytes: 33554432", "", Some(33_554_432), 67_108_864),
            ("max_buffer_bytes: 134217728", "", Some(10_485_760), 134_217_728),
            ("max_request_bytes: 134217728", "", None, 67_108_864),
            (
                "max_request_bytes: 134217728, max_buffer_bytes: 134217728",
                "",
                Some(134_217_728),
                134_217_728,
            ),
            ("max_request_bytes: 2048, max_buffer_bytes: 1024", "", None, 1024),
            ("max_request_bytes: 1024, max_buffer_bytes: 2048", "", Some(1024), 2048),
            (
                "max_request_bytes: null, max_buffer_bytes: 2048",
                "allow_unbounded_body: true",
                Some(2048),
                2048,
            ),
        ] {
            let config = Config::from_yaml(&format!(
                r#"
body_limits: {{ {limits} }}
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: model_to_header
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: backend
      - filter: load_balancer
        clusters:
          - name: backend
            endpoints: ["127.0.0.1:8001"]
insecure_options:
  allow_private_endpoints: true
  {insecure}
"#
            ))
            .unwrap();
            let client = test_client();
            let registry = crate::build_full_registry(&client);
            let pipelines = resolve_pipelines(
                &config,
                &registry,
                &empty_health_registry(),
                &empty_kv_stores(),
                &empty_inflight_registry(),
                &client,
            );
            let Some(expected) = expected else {
                let error = pipelines
                    .err()
                    .expect("the buffered pipeline must reject incompatible limits");
                assert!(
                    error.to_string().contains("exceeds body_limits.max_buffer_bytes"),
                    "{limits}: {error}"
                );
                continue;
            };
            let pipelines = pipelines.unwrap();
            let pipeline = pipelines.get("web").unwrap().load();
            assert_eq!(pipeline.buffer_cap(), buffer_cap, "buffer cap for {limits}");
            assert_eq!(
                pipeline.body_capabilities().request_body_mode,
                praxis_filter::BodyMode::StreamBuffer {
                    max_bytes: Some(expected)
                },
                "effective inspection limit for {limits}"
            );
        }
    }

    #[test]
    fn resolve_pipelines_applies_max_buffer_bytes() {
        for cap in [4096, 134_217_728] {
            let mut config = valid_config();
            config.body_limits.max_buffer_bytes = cap.try_into().unwrap();
            config.body_limits.max_request_bytes = Some(cap);
            config.body_limits.max_response_bytes = Some(268_435_456);
            config.filter_chains[0].filters.insert(
                0,
                serde_yaml::from_str(
                    "filter: json_body\nmax_body_bytes: 268435456\nrequest_remove: [/secret]\nresponse_remove: [/secret]",
                )
                .unwrap(),
            );
            let pipelines = resolve_pipelines(
                &config,
                &FilterRegistry::with_builtins(),
                &empty_health_registry(),
                &empty_kv_stores(),
                &empty_inflight_registry(),
                &test_client(),
            )
            .unwrap();
            let pipeline = pipelines.get("web").unwrap().load();
            assert_eq!(
                pipeline.buffer_cap(),
                cap,
                "configured buffering cap must reach the pipeline"
            );
            let expected = praxis_filter::BodyMode::StreamBuffer { max_bytes: Some(cap) };
            assert_eq!(pipeline.body_capabilities().request_body_mode, expected);
            assert_eq!(pipeline.body_capabilities().response_body_mode, expected);
        }
    }

    #[cfg(all(feature = "openai-file-resolve-filter", feature = "openai-mcp-tools"))]
    #[test]
    fn resolve_pipelines_transport_limit_governs_openai_responses_raw_body() {
        // Every OpenAI Responses body filter declares a 64 MiB StreamBuffer
        // ceiling. The pipeline's body_limits.max_request_bytes is the only
        // raw transport cap: it must clamp the merged StreamBuffer down to the
        // configured limit, proving a filter's large declaration cannot widen
        // the raw buffer past what the transport allows.
        let config = Config::from_yaml(
            r#"
insecure_options:
  skip_pipeline_validation: true
body_limits:
  max_request_bytes: 1048576
clusters:
  - name: files-api
    endpoints: [files-api:8321]
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: openai_file_resolve
        cluster: files-api
        allow_pre_security_callout: true
        outbound_chain:
          name: files-api-outbound
          filters:
            - filter: headers
              request_set:
                - name: x-file-callout
                  value: file-resolve
      - filter: openai_doc_extract
        allow_pre_security_callout: true
      - filter: openai_tool_parse
      - filter: openai_mcp_connector
      - filter: openai_responses_proxy
"#,
        )
        .unwrap();
        let mut registry = FilterRegistry::with_builtins();
        let client = test_client();
        praxis_ai_filters::register_ai_filters(&mut registry, Some(&client));
        let pipelines = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &client,
        )
        .unwrap();
        let pipeline = pipelines.get("web").unwrap().load();
        let caps = pipeline.body_capabilities();
        assert_eq!(
            caps.request_body_mode,
            praxis_filter::BodyMode::StreamBuffer {
                max_bytes: Some(1_048_576)
            },
            "the pipeline body_limits ceiling must clamp the filters' 64 MiB StreamBuffer to the transport cap"
        );
    }

    #[test]
    fn resolve_pipelines_allows_router_without_lb() {
        let config = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: backend
"#,
        )
        .unwrap();
        let registry = FilterRegistry::with_builtins();
        let result = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        );
        assert!(result.is_ok(), "router without LB should be a warning, not an error");
    }

    #[test]
    fn resolve_pipelines_skip_validation_downgrades_to_warnings() {
        let config = Config::from_yaml(
            r#"
insecure_options:
  skip_pipeline_validation: true
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: backend
"#,
        )
        .unwrap();
        let registry = FilterRegistry::with_builtins();
        let result = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        );
        assert!(result.is_ok(), "skip_pipeline_validation should allow startup");
    }

    #[test]
    fn provider_route_rejects_plaintext_listener() {
        let (listener, entries) = provider_boundary_parts("", peer_then_provider_filters());

        let err = validate_provider_boundary(&listener, &entries, &HashMap::new())
            .expect_err("plaintext provider listener must fail");

        assert!(err.to_string().contains("client_cert_mode: require"), "{err}");
    }

    #[test]
    fn provider_route_rejects_optional_client_certificate() {
        let (listener, entries) = provider_boundary_parts(&provider_tls("request"), peer_then_provider_filters());

        let err = validate_provider_boundary(&listener, &entries, &HashMap::new())
            .expect_err("optional client certificate must fail");

        assert!(err.to_string().contains("client_cert_mode: require"), "{err}");
    }

    #[test]
    fn provider_route_rejects_missing_peer_trust() {
        let (listener, entries) = provider_boundary_parts(&provider_tls("require"), provider_filter());

        let err = validate_provider_boundary(&listener, &entries, &HashMap::new())
            .expect_err("provider route without peer trust must fail");

        assert!(err.to_string().contains("preceding peer_identity_trust"), "{err}");
    }

    #[test]
    fn provider_route_rejects_peer_trust_after_consumer() {
        let filters = format!("{}{}", provider_filter(), peer_filter(""));
        let (listener, entries) = provider_boundary_parts(&provider_tls("require"), &filters);

        let err = validate_provider_boundary(&listener, &entries, &HashMap::new())
            .expect_err("peer trust after provider route must fail");

        assert!(err.to_string().contains("preceding peer_identity_trust"), "{err}");
    }

    #[test]
    fn provider_route_rejects_open_peer_trust() {
        let filters = format!("{}{}", peer_filter("        failure_mode: open\n"), provider_filter());
        let (listener, entries) = provider_boundary_parts(&provider_tls("require"), &filters);

        let err = validate_provider_boundary(&listener, &entries, &HashMap::new())
            .expect_err("fail-open peer trust must fail");

        assert!(err.to_string().contains("unconditional and fail-closed"), "{err}");
    }

    #[test]
    fn provider_route_rejects_filter_before_peer_trust() {
        let filters = format!("      - filter: request_id\n{}{}", peer_filter(""), provider_filter());
        let (listener, entries) = provider_boundary_parts(&provider_tls("require"), &filters);

        let err = validate_provider_boundary(&listener, &entries, &HashMap::new())
            .expect_err("an earlier filter could branch around peer trust");

        assert!(err.to_string().contains("must be the first filter"), "{err}");
    }

    #[test]
    fn provider_route_rejects_open_provider_consumer() {
        let provider = provider_filter().replacen(
            "        provider_id:",
            "        failure_mode: open\n        provider_id:",
            1,
        );
        let filters = format!("{}{}", peer_filter(""), provider);
        let (listener, entries) = provider_boundary_parts(&provider_tls("require"), &filters);

        let err = validate_provider_boundary(&listener, &entries, &HashMap::new())
            .expect_err("fail-open provider consumer must fail");

        assert!(err.to_string().contains("unconditional and fail-closed"), "{err}");
    }

    #[test]
    fn provider_route_rejects_conditional_peer_trust() {
        let filters = format!(
            "{}{}",
            peer_filter("        conditions:\n          - when:\n              path_prefix: /v1\n"),
            provider_filter()
        );
        let (listener, entries) = provider_boundary_parts(&provider_tls("require"), &filters);

        let err = validate_provider_boundary(&listener, &entries, &HashMap::new())
            .expect_err("conditional peer trust must fail");

        assert!(err.to_string().contains("unconditional and fail-closed"), "{err}");
    }

    #[test]
    fn provider_route_rejects_conditional_provider_consumer() {
        let provider = provider_filter().replacen(
            "        provider_id:",
            "        conditions:\n          - when:\n              path_prefix: /v1\n        provider_id:",
            1,
        );
        let filters = format!("{}{}", peer_filter(""), provider);
        let (listener, entries) = provider_boundary_parts(&provider_tls("require"), &filters);

        let err = validate_provider_boundary(&listener, &entries, &HashMap::new())
            .expect_err("conditional provider consumer must fail");

        assert!(err.to_string().contains("unconditional and fail-closed"), "{err}");
    }

    #[test]
    fn provider_route_rejects_branch_conditional_consumer() {
        let (listener, entries) = provider_boundary_parts(
            &provider_tls("require"),
            "      - filter: peer_identity_trust
        trusted_peers:
          - organization: ai-grid
        branch_chains:
          - name: provider-branch
            chains:
              - name: inline-provider
                filters:
                  - filter: provider_route
                    provider_id: test-provider
                    routes:
                      - candidate_id: candidate-a
                        cluster: backend
                        model: model-a
                        paths: [/v1/chat/completions]
",
        );

        let err = validate_provider_boundary(&listener, &entries, &HashMap::new())
            .expect_err("branch-conditional provider consumer must fail");

        assert!(err.to_string().contains("must be top-level"), "{err}");
    }

    #[test]
    fn provider_route_accepts_required_mtls_and_preceding_peer_trust() {
        let (listener, entries) = provider_boundary_parts(&provider_tls("require"), peer_then_provider_filters());

        validate_provider_boundary(&listener, &entries, &HashMap::new()).expect("valid provider boundary");
    }

    #[test]
    fn resolve_pipelines_rejects_misaligned_clusters() {
        let config = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: missing
      - filter: load_balancer
        clusters:
          - name: other
            endpoints: ["10.0.0.1:80"]
insecure_options:
  allow_private_endpoints: true
"#,
        )
        .unwrap();
        let registry = FilterRegistry::with_builtins();
        let result = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        );
        assert!(result.is_err(), "misaligned clusters should fail validation");
        let err = result.err().unwrap().to_string();
        assert!(
            err.contains("missing") && err.contains("not defined"),
            "error should name the missing cluster: {err}"
        );
    }

    #[test]
    fn resolve_pipelines_rejects_open_security_filter() {
        let config = Config::from_yaml(
            r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: ip_acl
        allow: ["10.0.0.0/8"]
        failure_mode: open
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: backend
      - filter: load_balancer
        clusters:
          - name: backend
            endpoints: ["10.0.0.1:80"]
insecure_options:
  allow_private_endpoints: true
"#,
        )
        .unwrap();
        let registry = FilterRegistry::with_builtins();
        let result = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        );
        assert!(result.is_err(), "open security filter should fail validation");
        let err = result.err().unwrap().to_string();
        assert!(
            err.contains("failure_mode: open") && err.contains("ip_acl"),
            "error should mention open ip_acl: {err}"
        );
    }

    #[test]
    fn resolve_pipelines_allows_open_security_with_insecure_flag() {
        let config = Config::from_yaml(
            r#"
insecure_options:
  allow_open_security_filters: true
  allow_private_endpoints: true
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: ip_acl
        allow: ["10.0.0.0/8"]
        failure_mode: open
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: backend
      - filter: load_balancer
        clusters:
          - name: backend
            endpoints: ["10.0.0.1:80"]
"#,
        )
        .unwrap();
        let registry = FilterRegistry::with_builtins();
        let result = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &test_client(),
        );
        assert!(result.is_ok(), "allow_open_security_filters should permit open ip_acl");
    }

    #[test]
    fn resolve_pipelines_threads_kv_stores() {
        let config = valid_config();
        let registry = FilterRegistry::with_builtins();
        let kv = make_kv_registry();
        let pipelines = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &kv,
            &empty_inflight_registry(),
            &test_client(),
        )
        .unwrap();
        let pipeline = pipelines.get("web").unwrap().load();
        assert!(pipeline.kv_stores().is_some(), "pipeline should have kv_stores set");
    }

    #[test]
    fn resolve_pipelines_empty_kv_not_set() {
        let config = valid_config();
        let registry = FilterRegistry::with_builtins();
        let kv = empty_kv_stores();
        let pipelines = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &kv,
            &empty_inflight_registry(),
            &test_client(),
        )
        .unwrap();
        let pipeline = pipelines.get("web").unwrap().load();
        assert!(
            pipeline.kv_stores().is_none(),
            "empty kv_stores should not be set on pipeline"
        );
    }

    #[test]
    fn resolve_pipelines_threads_subrequest_client() {
        let config = valid_config();
        let registry = FilterRegistry::with_builtins();
        let client = test_client();
        let pipelines = resolve_pipelines(
            &config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &client,
        )
        .unwrap();
        let pipeline = pipelines.get("web").unwrap().load();
        assert!(
            pipeline.subrequest_client().is_some(),
            "pipeline should have subrequest_client set after resolve_pipelines",
        );
    }

    // -------------------------------------------------------------------------
    // Test Utilities
    // -------------------------------------------------------------------------

    /// Load the shipped stateless broker example without validation skips.
    fn mcp_broker_config() -> Config {
        Config::from_yaml(include_str!("../../examples/configs/mcp-stateless-broker.yaml")).unwrap()
    }

    /// Exercise production startup validation with the real MCP filter registered.
    fn resolve_mcp_broker(config: &Config) -> Result<ListenerPipelines, Box<dyn std::error::Error + Send + Sync>> {
        let client = test_client();
        let mut registry = FilterRegistry::with_builtins();
        praxis_ai_filters::register_ai_filters(&mut registry, Some(&client));
        resolve_pipelines(
            config,
            &registry,
            &empty_health_registry(),
            &empty_kv_stores(),
            &empty_inflight_registry(),
            &client,
        )
    }

    /// Empty health registry for tests without health checks.
    fn empty_health_registry() -> HealthRegistry {
        Arc::new(HashMap::new())
    }

    /// Empty KV store registry for tests without KV stores.
    fn empty_kv_stores() -> praxis_core::kv::KvStoreRegistry {
        praxis_core::kv::KvStoreRegistry::new()
    }

    /// Throwaway in-flight registry for tests that don't exercise it.
    fn empty_inflight_registry() -> praxis_ai_filters::InFlightRegistry {
        praxis_ai_filters::InFlightRegistry::new()
    }

    /// Minimal sub-request client for tests. The connector builds a rustls
    /// config, which needs the process-wide crypto provider first (the binary
    /// installs it at startup; a no-op after the first call).
    fn test_client() -> praxis_core::subrequest::SubRequestClient {
        praxis_tls::provider::install();
        praxis_core::subrequest::SubRequestClient::new(praxis_core::subrequest::SubRequestConnector::new(8, None))
    }

    /// KV store registry with one test store.
    fn make_kv_registry() -> praxis_core::kv::KvStoreRegistry {
        let registry = praxis_core::kv::KvStoreRegistry::new();
        registry.get_or_create_memory("test");
        registry
    }

    /// Minimal valid config with one listener for pipeline tests.
    const VALID_CONFIG_YAML: &str = r#"
listeners:
  - name: web
    address: "127.0.0.1:8080"
    filter_chains: [main]
filter_chains:
  - name: main
    filters:
      - filter: router
        routes:
          - path_prefix: "/"
            cluster: backend
      - filter: load_balancer
        clusters:
          - name: backend
            endpoints: ["10.0.0.1:80"]
insecure_options:
  allow_private_endpoints: true
"#;

    fn valid_config() -> Config {
        Config::from_yaml(VALID_CONFIG_YAML).unwrap()
    }

    /// Parse one listener and return its resolved top-level filter entries.
    fn provider_boundary_parts(tls: &str, filters: &str) -> (Listener, Vec<FilterEntry>) {
        let config = Config::from_yaml(&format!(
            r#"
listeners:
  - name: provider
    address: "127.0.0.1:8443"
    filter_chains: [provider]{tls}
filter_chains:
  - name: provider
    filters:
{filters}
"#
        ))
        .expect("provider boundary config should parse");
        (config.listeners[0].clone(), config.filter_chains[0].filters.clone())
    }

    /// Listener TLS block with the requested downstream client-cert mode.
    fn provider_tls(mode: &str) -> String {
        format!(
            r#"
    tls:
      certificates:
        - cert_path: "/tmp/provider.crt"
          key_path: "/tmp/provider.key"
      client_ca:
        ca_path: "/tmp/grid-ca.crt"
      client_cert_mode: {mode}"#
        )
    }

    /// Fail-closed peer filter followed by the provider consumer.
    fn peer_then_provider_filters() -> &'static str {
        concat!(
            "      - filter: peer_identity_trust\n",
            "        trusted_peers:\n",
            "          - organization: ai-grid\n",
            "      - filter: provider_route\n",
            "        provider_id: test-provider\n",
            "        routes:\n",
            "          - candidate_id: candidate-a\n",
            "            cluster: backend\n",
            "            model: model-a\n",
            "            paths: [/v1/chat/completions]\n",
        )
    }

    /// Peer filter YAML with optional entry-level fields.
    fn peer_filter(entry_fields: &str) -> String {
        format!(
            "      - filter: peer_identity_trust\n\
             {entry_fields}\
             \x20       trusted_peers:\n\
             \x20         - organization: ai-grid\n"
        )
    }

    /// Provider consumer filter YAML.
    fn provider_filter() -> &'static str {
        concat!(
            "      - filter: provider_route\n",
            "        provider_id: test-provider\n",
            "        routes:\n",
            "          - candidate_id: candidate-a\n",
            "            cluster: backend\n",
            "            model: model-a\n",
            "            paths: [/v1/chat/completions]\n",
        )
    }
}
