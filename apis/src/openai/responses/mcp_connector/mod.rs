// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Responses MCP discovery, approval, and execution.
//!
//! The connector expands declarations on the first inference round and consumes
//! the MCP assignments on re-entry. The agentic loop owns model-response
//! classification and iteration. Stream events compose the logical SSE response.

mod approval;
pub(super) mod config;

#[cfg(test)]
#[cfg(feature = "store-sqlite")]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests;

use std::{
    borrow::{Borrow, Cow},
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use bytes::Bytes;
use praxis_core::config::InsecureOptions;
use praxis_filter::{
    BodyAccess, BodyMode, ChainBindingContext, FilterAction, FilterError, FilterPipeline, HttpFilter,
    HttpFilterContext, Rejection, parse_filter_config,
};
use tracing::{debug, warn};

#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
use self::config::MAX_MCP_CALL_ID_BYTES;
use self::{
    approval::{
        ApprovalError, ResolvedApproval, build_approved_tool_call, build_denial_message, extract_approval_responses,
        is_approval_response, parse_approval_response, resolve_approval,
    },
    config::{McpConnectorConfig, MinimumApproval, build_config},
};
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
use super::state::McpApprovalState;
use super::{
    DEFAULT_STORE_NAME,
    agentic_loop::budget::input_charge,
    error::responses_error_rejection,
    mcp_tool_resolve::{
        ResolveError, consume_pending_list_tools_failure, discover_deferred_connectors_with_forwarded_headers,
        has_pending_deferred_discovery, resolve_error_action,
    },
    state::{DispatchFailure, McpConnectorContextPolicy, McpExecutionBudget, ResponsesState},
};
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
use crate::mcp_core::{
    classify::{McpDisposition, classify_mcp},
    connector::bind_client_server_chain,
    execute::size_limit_fallback,
    fingerprint::target_fingerprint,
};
use crate::{
    RecordAiMetadata as _,
    callout_headers::effective_body_callout_headers,
    callout_identity::{McpCalloutIdentity, stage_mcp_callout_identity},
    json_body::{MAX_JSON_BODY_BYTES, serialized_len},
    mcp_client,
    mcp_core::{
        admission::{ConnectorToolPolicy, McpAdmissionDecisions, McpAdmissionPolicy},
        classify::ApprovalFloor,
        execute::{
            self, MIN_RETAINED_RESULT_BYTES, McpCallIdentity, McpCallOutcome, McpExecutionOptions,
            McpResultLimitExceeded, McpToolCall, bounded_fallback_call_id,
        },
        fingerprint::{
            bind_credential_context, bind_forwarded_header_context, bind_owner_context, is_connector_tool_entry,
        },
        naming::{McpToolIndex, McpToolMatch},
    },
    state_owner::StateOwner,
    store::{OwnerScopedResponseStore, PendingApprovalRecord, ResponseStoreRegistry},
};

/// Step-local metadata carrying the configured response fan-out cap to the owner.
const MAX_CALLS_METADATA: &str = "responses.mcp_max_calls_per_round";

/// A minimal JSON-RPC `initialize` reply needs roughly 13 KiB under
/// `mcp_result_charge`. Keep a generous floor before a single-use approval
/// can be consumed.
const MIN_MCP_INITIALIZE_PARSE_CHARGE: usize = 256 * 1_024;

/// A budget failure must terminate the request even when an MCP server or
/// outbound filter is configured to fail open.
fn mcp_budget_rejection() -> Rejection {
    responses_error_rejection(
        413,
        "invalid_request_error",
        "MCP dispatch exceeds a processing limit set by the platform administrator.",
    )
}

/// Charge the copies made while parsing client approval decisions. The input
/// tree was admitted at ingress; these are the independent id/reason strings,
/// lookup vectors, and decision values held through the Store transaction.
fn reserve_approval_inputs(state: &mut ResponsesState, count: usize, serialized_bytes: usize) -> bool {
    let Some(budget) = state.simple_budget.as_mut() else {
        return true;
    };
    serialized_bytes
        .checked_mul(4)
        .and_then(|bytes| count.checked_mul(4_096).and_then(|fixed| bytes.checked_add(fixed)))
        .is_some_and(|charge| budget.reserve_additional_input(charge))
}

/// Reserve Store rows before fetching their payload columns. A separate
/// argument-tree charge is made after the rows arrive and before parsing them.
fn reserve_pending_approval_rows(state: &mut ResponsesState, count: usize, payload_bytes: usize) -> bool {
    let Some(budget) = state.simple_budget.as_mut() else {
        return true;
    };
    payload_bytes
        .checked_mul(8)
        .and_then(|bytes| count.checked_mul(8_192).and_then(|fixed| bytes.checked_add(fixed)))
        .is_some_and(|charge| budget.reserve_additional_input(charge))
}

/// JSON encoded inside a provider `arguments` string is invisible to the
/// outer response's node count. Preflight it before `normalize_arguments`
/// creates a second parsed tree for the callout.
fn mcp_argument_parse_charge(calls: &[&serde_json::Value]) -> Option<usize> {
    calls.iter().try_fold(0_usize, |sum, call| {
        let charge = call
            .get("arguments")
            .and_then(serde_json::Value::as_str)
            .map_or(Some(0), |arguments| input_charge(arguments.as_bytes()))?;
        sum.checked_add(charge)
    })
}

/// Reserve independent slots for every call before a tool can execute. Each
/// slot covers a bounded raw response, lexical JSON preflight, rmcp parsing,
/// result construction, and the private/public result projections. The result
/// limit is derived from the available request headroom, so ordinary small
/// calls can proceed even when the operator's per-result maximum is large.
fn reserve_mcp_execution(
    state: &mut ResponsesState,
    count: usize,
    max_result_bytes: usize,
    max_total_result_bytes: usize,
) -> Option<McpExecutionBudget> {
    let budget = state.simple_budget.as_mut()?;
    let remaining = budget.remaining_bytes()?;
    // Control replies such as `initialize` have their own structural parser
    // cost. The operator's tool-result cap cannot limit that allowance.
    let slot = remaining / 2 / count.max(1);
    let result_limit = max_result_bytes
        .min(max_total_result_bytes / count.max(1))
        .min(slot / 8);
    if count == 0 || result_limit < MIN_RETAINED_RESULT_BYTES {
        return None;
    }
    let reserved = slot.checked_mul(count)?;
    let parse_charge_limit = slot / 2;
    let wire_limit = parse_charge_limit / 16;
    if parse_charge_limit < MIN_MCP_INITIALIZE_PARSE_CHARGE
        || wire_limit < 512
        || !budget.reserve_additional_input(reserved)
    {
        return None;
    }
    Some(McpExecutionBudget {
        call_count: count,
        result_limit,
        wire_limit,
        parse_charge_limit,
        reserved,
        transient_argument_charge: 0,
    })
}

/// Settle the in-flight callout allowance to only the result copies that will
/// survive in request state. The transport and parser owners are gone here.
fn settle_mcp_execution(state: &mut ResponsesState, results: &[McpCallResult]) -> bool {
    let Some(execution) = state.mcp_execution_budget.take() else {
        return state.simple_budget.is_none();
    };
    let retained = results.iter().try_fold(0_usize, |sum, result| {
        result
            .retained_bytes()?
            .checked_mul(4)?
            .checked_add(4_096)
            .and_then(|charge| sum.checked_add(charge))
    });
    retained.is_some_and(|charge| {
        let Some(owned_peak) = execution.reserved.checked_add(execution.transient_argument_charge) else {
            return false;
        };
        state
            .simple_budget
            .as_mut()
            .is_some_and(|budget| budget.settle_additional_input(owned_peak, charge))
    })
}

// -----------------------------------------------------------------------------
// McpConnectorFilter
// -----------------------------------------------------------------------------

/// Discovers and executes MCP tools for the Responses API agentic loop.
///
/// Configure once inside the inference step, before `openai_agentic_loop` and
/// `openai_responses_proxy`. Keep `openai_stream_events` ahead of the connector
/// for streamed requests. Request parsing and rehydration run before the IRR.
///
/// The first inference round expands eager declarations into admitted functions
/// and records an `mcp_list_tools` item for each resolved server. Deferred
/// connectors keep a sanitized declaration until the model emits a
/// `tool_search_call`. The agentic loop uses the resolved map to assign work
/// and decide whether inference continues. The connector executes its assignments
/// on re-entry and appends each result using the original call ID.
///
/// For approval resumes, include the MCP declaration alongside the approval
/// response and configure `openai_responses_store` and
/// `openai_responses_rehydrate`. The connector reapplies current operator
/// policy and matches the approval against the target and caller identity.
///
/// Results with `structuredContent` use a compact JSON object containing both
/// `content` and `structuredContent` in the model-facing `function_call_output`
/// and public `mcp_call.output` strings. This preserves structured-only results
/// and distinct text or media blocks. Without structured content, text blocks
/// remain newline-joined and non-text results remain JSON content arrays.
/// The combined serialized output is subject to the existing result-byte limits.
///
/// # YAML
///
/// ```yaml
/// filter: openai_mcp_connector
/// ```
///
/// # Full YAML
///
/// ```yaml
/// filter: openai_mcp_connector
/// connectors:
///   - id: corp_drive
///     server_url: https://drive-mcp.internal/mcp
///     tool_policy: read_only
/// require_connector: true
/// tool_admission:
///   mode: protected
/// minimum_approval: always
/// user_credential: mcp_gateway
/// authorization_assertion: mcp_gateway
/// forward_headers: [x-tenant-id]
/// outbound_chain:
///   name: mcp-egress
///   filters:
///     - filter: request_id
/// discovery_timeout_ms: 5000
/// max_servers: 10
/// max_tools: 128
/// max_rewritten_body_bytes: 67108864
/// call_timeout_ms: 30000
/// max_calls_per_round: 32
/// max_parallel_calls: 8
/// max_result_bytes: 1048576
/// max_total_result_bytes: 8388608
/// ```
///
/// Ambient credentials, assertions, and trusted forwarded headers are scoped
/// to configured connectors. Client-selected servers use only their own
/// request-supplied credentials. Discovery and execution are capped by the
/// IRR's remaining deadline.
///
/// `outbound_chain` (an inline chain or a top-level `filter_chains` name) runs
/// around every MCP exchange; Praxis binds it to this filter instance. The
/// transport stages and validates each destination first, except for a
/// `broker_path` connector, whose destination the chain's `mcp` broker and
/// `load_balancer` select. Praxis rejects a chain that buffers response
/// bodies, and, when any connector sets `broker_path`, a chain that can
/// neither select a destination nor answer locally. A `broker_path` call
/// fails when no `outbound_chain` is configured.
///
/// MCP tools that name their own `server_url` are rejected unless
/// `require_connector` is false. They then run `client_server_chain`, never
/// `outbound_chain`: one request can use a broker connector and its own
/// servers, and those servers receive only what the request gave them.
pub struct McpConnectorFilter {
    /// Per-filter namespace preventing sessions from crossing dispatcher
    /// configuration boundaries within one logical execution.
    pool_namespace: mcp_client::McpPoolNamespace,
    /// Optional per-user bearer slot required for configured connectors.
    pub(super) user_credential_slot: Option<String>,
    /// Optional opaque assertion slot required for configured connectors.
    pub(super) authorization_assertion_slot: Option<String>,
    /// Selector-only pipeline for an instance without an `outbound_chain`.
    /// Its finalized posture also decides whether private MCP destinations
    /// are permitted.
    pub(super) outbound_pipeline: Arc<FilterPipeline>,
    /// Chain that request-named MCP servers run, bound from
    /// `client_server_chain`. Their exchanges fail without one.
    pub(super) client_server_chain: Option<Arc<FilterPipeline>>,
    /// Trusted request headers explicitly allowed across the MCP boundary.
    pub(super) forward_headers: Vec<http::HeaderName>,
    /// Operator approval floor combined monotonically with each tool's client
    /// `require_approval` policy. [`ApprovalFloor::Always`] forces approval for
    /// every MCP call; [`ApprovalFloor::None`] preserves the client-driven policy.
    minimum_approval: ApprovalFloor,
    /// Timeout for MCP tool calls.
    timeout: Duration,
    /// Connector ID to server URL mapping.
    pub(super) connectors: HashMap<String, url::Url>,

    /// Connectors served by the `mcp` broker in the outbound chain. Their
    /// exchanges are dialed by the chain, never by URL.
    pub(super) broker_connectors: Arc<HashSet<String>>,

    /// Whether client-selected direct MCP `server_url` entries are rejected.
    pub(super) require_connector: bool,

    /// Operator metadata-admission policy snapshot.
    pub(super) admission_policy: McpAdmissionPolicy,

    /// Per-connector operator tool policies, keyed by connector id. Direct,
    /// client-selected targets always use `Deny` and never appear here.
    pub(super) connector_tool_policies: HashMap<String, ConnectorToolPolicy>,

    /// Maximum size in bytes of the body produced after expanding
    /// `mcp` tool entries into `function` entries.
    pub(super) max_rewritten_body_bytes: usize,

    /// Maximum number of distinct MCP servers per request.
    pub(super) max_servers: usize,

    /// Maximum number of tools returned by a single MCP server.
    pub(super) max_tools: usize,

    /// Per-server discovery timeout.
    pub(super) discovery_timeout: Duration,

    /// Hard cap on calls accepted from one model round.
    max_calls_per_round: usize,
    /// Maximum number of concurrent calls.
    max_parallel_calls: usize,
    /// Maximum retained bytes for one call result.
    max_result_bytes: usize,
    /// Maximum retained bytes across one call batch.
    max_total_result_bytes: usize,
}

impl McpConnectorFilter {
    /// Build from parsed YAML config, binding `client_server_chain`.
    ///
    /// Core binds a configured `outbound_chain` to this instance (see
    /// [`HttpFilter::outbound_http_requirements`]). The selector-only pipeline
    /// built here serves an instance without one.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the config is invalid, `client_server_chain`
    /// fails to bind or holds no `policy` filter, or the selector-only
    /// pipeline cannot be built.
    pub fn from_config(
        config: &serde_yaml::Value,
        ctx: &ChainBindingContext<'_>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: McpConnectorConfig = parse_filter_config("openai_mcp_connector", config)?;
        let validated = build_config(cfg)?;
        let client_server_chain = validated
            .client_server_chain
            .as_ref()
            .map(|chain| bind_client_server_chain("openai_mcp_connector", chain, ctx))
            .transpose()?;
        // Posture stays at its safe default until pipeline finalization
        // propagates the operator's global insecure options.
        let outbound_pipeline = mcp_client::build_bare_outbound_pipeline(false)
            .map_err(|error| FilterError::from(format!("openai_mcp_connector: {error}")))?;
        Self::assemble(&validated, outbound_pipeline, client_server_chain)
    }

    /// Build without chain binding. A configured `client_server_chain` runs
    /// the selector-only pipeline, so tests can dial request-named servers.
    #[cfg(test)]
    pub(super) fn from_unbound_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        Self::build_unbound(config, false)
    }

    #[cfg(test)]
    pub(super) fn from_config_allow_private(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        Self::build_unbound(config, true)
    }

    #[cfg(test)]
    fn build_unbound(config: &serde_yaml::Value, allow_private: bool) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: McpConnectorConfig = parse_filter_config("openai_mcp_connector", config)?;
        let validated = build_config(cfg)?;
        let bare = || {
            mcp_client::build_bare_outbound_pipeline(allow_private)
                .map_err(|error| FilterError::from(format!("openai_mcp_connector: {error}")))
        };
        let client_server_chain = validated
            .client_server_chain
            .as_ref()
            .map(|_chain| bare())
            .transpose()?;
        Self::assemble(&validated, bare()?, client_server_chain)
    }

    /// Assemble the filter from a validated config and a bound outbound pipeline.
    #[expect(
        clippy::too_many_lines,
        reason = "linear assembly of the shared connector policy and operation limits"
    )]
    fn assemble(
        validated: &McpConnectorConfig,
        outbound_pipeline: Arc<FilterPipeline>,
        client_server_chain: Option<Arc<FilterPipeline>>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let connectors = validated
            .connectors
            .iter()
            .map(|c| {
                let url = c
                    .target_url()
                    .map_err(|e| FilterError::from(format!("openai_mcp_connector: connector \"{}\": {e}", c.id)))?;
                Ok((c.id.clone(), url))
            })
            .collect::<Result<HashMap<String, url::Url>, FilterError>>()?;
        let connector_tool_policies = validated
            .connectors
            .iter()
            .map(|c| (c.id.clone(), c.tool_policy.snapshot()))
            .collect();
        let broker_connectors = validated
            .connectors
            .iter()
            .filter(|c| c.broker_path.is_some())
            .map(|c| c.id.clone())
            .collect::<HashSet<String>>();
        Ok(Box::new(Self {
            connectors,
            broker_connectors: Arc::new(broker_connectors),
            connector_tool_policies,
            require_connector: validated.require_connector,
            admission_policy: validated.tool_admission.snapshot(),
            max_rewritten_body_bytes: validated.max_rewritten_body_bytes,
            max_servers: validated.max_servers,
            max_tools: validated.max_tools,
            discovery_timeout: Duration::from_millis(validated.discovery_timeout_ms),
            pool_namespace: mcp_client::McpPoolNamespace::new(),
            user_credential_slot: validated.user_credential.clone(),
            authorization_assertion_slot: validated.authorization_assertion.clone(),
            outbound_pipeline,
            client_server_chain,
            forward_headers: validated
                .forward_headers
                .iter()
                .filter_map(|name| http::HeaderName::from_bytes(name.as_bytes()).ok())
                .collect(),
            minimum_approval: validated
                .minimum_approval
                .map_or(ApprovalFloor::None, MinimumApproval::as_floor),
            timeout: Duration::from_millis(validated.call_timeout_ms),
            max_calls_per_round: validated.max_calls_per_round,
            max_parallel_calls: validated.max_parallel_calls,
            max_result_bytes: validated.max_result_bytes,
            max_total_result_bytes: validated.max_total_result_bytes,
        }))
    }

    /// Execute the pending MCP calls admitted by the per-round MCP limit.
    ///
    /// MCP tools are exempt from the client `max_tool_calls` budget (the OpenAI
    /// Responses API scopes that budget to built-in tools); the whole batch has
    /// already been bounded by `max_calls_per_round` before this runs, so every
    /// call here executes.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "callout threads the per-request MCP subrequest executor through the dispatch batch"
    )]
    async fn execute_pending_calls(
        &self,
        state: &ResponsesState,
        mcp_calls: &[&serde_json::Value],
        tool_index: &McpToolIndex<'_>,
        forwarded_headers: &http::HeaderMap,
        callout: &mcp_client::McpCallout,
        connector_identity: Option<&McpCalloutIdentity>,
        session_pool: &mcp_client::McpSessionPool,
        execution_budget: Option<McpExecutionBudget>,
    ) -> Result<Vec<McpCallResult>, McpResultLimitExceeded> {
        debug!(
            count = mcp_calls.len(),
            parallel = state.parallel_tool_calls,
            "executing pending MCP tool calls"
        );
        let (per_result_limit, execution_batch_limit) = admitted_result_limits(
            mcp_calls.len(),
            0,
            execution_budget.map_or(self.max_result_bytes, |budget| budget.result_limit),
            self.max_total_result_bytes,
        )?;
        let options = McpExecutionOptions {
            parallel: state.parallel_tool_calls,
            max_parallel_calls: self.max_parallel_calls,
            max_result_bytes: per_result_limit,
            max_total_result_bytes: execution_batch_limit,
            timeout: self.timeout,
            forwarded_header_names: &self.forward_headers,
            forwarded_headers: Some(forwarded_headers),
            connector_identity,
            session_pool,
            pool_namespace: self.pool_namespace,
            admission: &state.mcp_admission,
            transport_budget: execution_budget.map(|budget| mcp_client::McpBudgetedCallLimits {
                wire_limit: budget.wire_limit,
                parse_charge_limit: budget.parse_charge_limit,
            }),
        };
        execute_mcp_calls(mcp_calls, tool_index, options, callout).await
    }

    /// Select only configured headers from the effective body-phase request.
    fn forwarded_headers(&self, ctx: &HttpFilterContext<'_>) -> http::HeaderMap {
        let effective = effective_body_callout_headers(ctx, Cow::Borrowed(&ctx.request.headers));
        let mut forwarded = http::HeaderMap::with_capacity(self.forward_headers.len());
        for name in &self.forward_headers {
            if let Some(value) = effective.get(name) {
                forwarded.insert(name.clone(), value.clone());
            }
        }
        forwarded
    }

    /// Size selected ambient header copies before creating the forwarded map.
    fn forwarded_header_reservation(&self, ctx: &HttpFilterContext<'_>) -> Option<usize> {
        let effective = effective_body_callout_headers(ctx, Cow::Borrowed(&ctx.request.headers));
        self.forward_headers.iter().try_fold(0_usize, |sum, name| {
            let Some(value) = effective.get(name) else {
                return Some(sum);
            };
            name.as_str()
                .len()
                .checked_add(value.as_bytes().len())?
                .checked_mul(4)?
                .checked_add(256)?
                .checked_add(sum)
        })
    }

    /// Bind connector approvals to the ambient headers this request will send.
    fn bind_request_forwarded_header_context(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        headers: &http::HeaderMap,
        connector_identity: Option<&McpCalloutIdentity>,
    ) {
        let Some(state) = ctx.extensions.get_mut::<ResponsesState>() else {
            return;
        };
        for entry in state.mcp_tool_map.values_mut() {
            bind_forwarded_header_context(entry, &self.forward_headers, headers);
            bind_owner_context(entry, connector_identity.map(McpCalloutIdentity::owner));
            bind_credential_context(entry, connector_identity.and_then(McpCalloutIdentity::user_credential));
        }
    }

    /// Append MCP execution results to private continuation and public output state.
    fn append_results(ctx: &mut HttpFilterContext<'_>, results: Vec<McpCallResult>) {
        let Some(state) = ctx.extensions.get_mut::<ResponsesState>() else {
            warn!("ResponsesState missing when appending results");
            return;
        };
        for result in results {
            state.append_local_tool_results([result.message]);
            // Record execution provenance keyed on the item id `stream_events`
            // reads, so only this locally executed `mcp_call` gains a synthesized
            // lifecycle.
            if let Some(id) = result.output_item.get("id").and_then(serde_json::Value::as_str) {
                state.locally_executed_output_items.insert(id.to_owned());
            }
            state.accumulated_output.push(result.output_item);
        }
        let tool_index = McpToolIndex::new(&state.mcp_tool_map);
        let admission = &state.mcp_admission;
        let output = &state.accumulated_output;
        let round_start = state.current_round_output_start.unwrap_or(0);
        state.tool_calls.retain(|assignment| {
            !assignment
                .resolve(output, round_start, "function_call")
                .is_some_and(|call| is_mcp_owned_call(call, &tool_index, admission))
        });
        state.approved_tool_calls.clear();
    }

    /// Fail closed when no shared sub-request client is available to dial the
    /// MCP `tools/call` callout.
    ///
    /// The filtered-subrequest transport requires the parent transport captured
    /// from the request context; without it the callout cannot be issued, so the
    /// request is rejected with an HTTP 500 rather than silently skipping MCP
    /// execution (which would return the model's unresolved tool calls to the
    /// client).
    fn no_subrequest_client_action() -> FilterAction {
        FilterAction::Reject(responses_error_rejection(
            500,
            "server_error",
            "no sub-request client available for the MCP tools/call callout",
        ))
    }

    /// Record a terminal failure without retaining an oversized result batch.
    fn result_limit_action(ctx: &mut HttpFilterContext<'_>) -> FilterAction {
        if let Some(state) = ctx.extensions.get_mut::<ResponsesState>() {
            state.tool_calls.clear();
            state.approved_tool_calls.clear();
            state.dispatch_failure = Some(DispatchFailure {
                status: 502,
                code: "server_error",
                message: "MCP tool results exceed a size limit set by the platform administrator.".to_owned(),
            });
        }
        FilterAction::Continue
    }

    /// Record a terminal request-wide budget failure for the agentic owner.
    fn budget_limit_action(ctx: &mut HttpFilterContext<'_>) -> FilterAction {
        if let Some(state) = ctx.extensions.get_mut::<ResponsesState>() {
            state.tool_calls.clear();
            state.approved_tool_calls.clear();
            state.dispatch_failure = Some(DispatchFailure {
                status: 502,
                code: "server_error",
                message: "MCP dispatch exceeds a processing limit set by the platform administrator.".to_owned(),
            });
        }
        FilterAction::Continue
    }

    /// Resume any pending approvals carried by the current request input.
    ///
    /// Parses each `mcp_approval_response`, correlates it to the server-owned
    /// pending record the proxy wrote when it emitted the request, binds it to a
    /// unique current tool-map target (target identity, not just arguments),
    /// atomically claims single-use consumption, and then either injects an
    /// approved tool call or appends a denial `function_call_output`. Consent
    /// provenance comes only from the pending store, never from the
    /// (client-influenced) conversation history, so a forged or persisted
    /// `mcp_approval_request` has no matching record and fails closed. Also
    /// fails closed on any malformed, unknown, stale, replayed, or mismatched
    /// approval.
    #[expect(
        clippy::too_many_lines,
        clippy::cognitive_complexity,
        clippy::large_stack_frames,
        reason = "five borrow-scoped phases: parse, load, resolve, consume, apply"
    )]
    async fn resume_approvals(&self, ctx: &mut HttpFilterContext<'_>) -> Result<(), Rejection> {
        let approval_input = ctx.extensions.get::<ResponsesState>().and_then(|state| {
            (state.iteration == 0).then(|| {
                let count = state.messages.iter().filter(|item| is_approval_response(item)).count();
                let bytes = state
                    .messages
                    .iter()
                    .filter(|item| is_approval_response(item))
                    .try_fold(0_usize, |sum, item| sum.checked_add(serialized_len(item).ok()?));
                (count, bytes)
            })
        });
        if let Some((count, _)) = approval_input
            && count > self.max_calls_per_round
        {
            return Err(approval_rejection(&ApprovalError::Malformed(format!(
                "This request includes too many approval responses; the platform administrator allows at most {}.",
                self.max_calls_per_round
            ))));
        }
        if let Some((count, bytes)) = approval_input
            && count != 0
            && !bytes.is_some_and(|bytes| {
                ctx.extensions
                    .get_mut::<ResponsesState>()
                    .is_some_and(|state| reserve_approval_inputs(state, count, bytes))
            })
        {
            return Err(mcp_budget_rejection());
        }
        // Phase 0: parse the client-supplied approval responses and capture the
        // response that issued them. Only the correlation id, verdict, and
        // reason are trusted from the client; the pending call itself is looked
        // up server-side below, scoped to the issuing response.
        let (inputs, previous_response_id) = {
            let Some(state) = ctx.extensions.get::<ResponsesState>() else {
                return Ok(());
            };
            if state.iteration != 0 {
                return Ok(());
            }
            let responses = extract_approval_responses(&state.messages);
            if responses.is_empty() {
                return Ok(());
            }
            // Bound the batch before any store work. A single model round can emit
            // several `mcp_approval_request` items (batched or parallel tool
            // calls), so a resume turn legitimately carries several matching
            // `mcp_approval_response` items. The per-round MCP cap already bounds
            // how many approvals one round could have emitted, so it is the
            // natural ceiling for the resume batch: it keeps the fail-closed work
            // per request finite and holds the server-owned pending-approval load
            // query (`get_pending_approvals`, one `IN (...)` placeholder per
            // approval id in a single statement) far under PostgreSQL's 16-bit Bind
            // parameter ceiling (max_calls_per_round is capped at 1024, versus the
            // ~65k parameter limit). A larger batch than one round could have
            // produced is a client error.
            let max_batch = self.max_calls_per_round;
            if responses.len() > max_batch {
                let e = ApprovalError::Malformed(format!(
                    "This request includes too many approval responses; the platform administrator allows at most {max_batch}."
                ));
                warn!(error = %e.message(), "mcp_connector: rejecting oversized approval-response batch");
                return Err(approval_rejection(&e));
            }
            // A pending approval is bound to the response that issued it. Without
            // the originating previous_response_id the proxy cannot scope the
            // lookup to that response, so the approval fails closed rather than
            // letting a fresh, unrelated request claim a known outstanding
            // approval.
            let Some(previous_response_id) = state.previous_response_id.clone() else {
                let e = ApprovalError::Malformed(
                    "an mcp_approval_response requires previous_response_id to identify the originating request"
                        .to_owned(),
                );
                warn!(error = %e.message(), "mcp_connector: rejecting approval response without previous_response_id");
                return Err(approval_rejection(&e));
            };
            let mut inputs = Vec::with_capacity(responses.len());
            for response in responses {
                match parse_approval_response(response) {
                    Ok(input) => inputs.push(input),
                    Err(e) => {
                        warn!(error = %e.message(), "mcp_connector: rejecting malformed approval response");
                        return Err(approval_rejection(&e));
                    },
                }
            }
            // Reject a repeated approval_request_id before any store access. Each
            // proxy-issued mcp_approval_request carries a unique id, so a batch that
            // names one twice is ambiguous (which verdict wins?) and a client
            // error. Failing closed here is clearer than letting the atomic
            // all-or-nothing consume roll back the whole batch and misreport the
            // repeat as an "already used" replay, and it keeps the store queries
            // duplicate-free.
            let mut seen_ids = HashSet::with_capacity(inputs.len());
            for input in &inputs {
                if !seen_ids.insert(input.approval_id.as_str()) {
                    let e = ApprovalError::Malformed(format!(
                        "an mcp_approval_response batch must not repeat approval_request_id '{}'",
                        input.approval_id
                    ));
                    warn!(error = %e.message(), "mcp_connector: rejecting duplicate approval-response id");
                    return Err(approval_rejection(&e));
                }
            }
            (inputs, previous_response_id)
        };

        // Phase 1: load the server-owned pending records issued by
        // previous_response_id. History is never trusted for correlation: a
        // client-forged mcp_approval_request (whether inlined into the request or
        // persisted into the trace on a prior turn) has no matching pending row
        // and is therefore invisible here, and an approval issued by a different
        // response is out of scope under this previous_response_id.
        let owner = ctx.extensions.get::<StateOwner>().cloned().ok_or_else(|| {
            responses_error_rejection(401, "missing_state_owner", "trusted state owner assertion is required")
        })?;
        let store = ctx
            .extensions
            .get::<ResponseStoreRegistry>()
            .and_then(|registry| registry.get_scoped(DEFAULT_STORE_NAME, &owner))
            .ok_or_else(|| {
                warn!("mcp_connector: response store unavailable while resuming approvals");
                responses_error_rejection(
                    500,
                    "server_error",
                    "Tool approval is unavailable on this platform. Contact the platform administrator.",
                )
            })?;
        let approval_ids: Vec<&str> = inputs.iter().map(|i| i.approval_id.as_str()).collect();
        if ctx
            .extensions
            .get::<ResponsesState>()
            .is_some_and(|state| state.simple_budget.is_some())
        {
            let payload_bytes = store
                .pending_approval_payload_bytes(&previous_response_id, &approval_ids)
                .await
                .map_err(|e| {
                    warn!(error = %e, "mcp_connector: failed to size pending approvals");
                    responses_error_rejection(500, "server_error", "failed to size pending approvals")
                })?;
            if !ctx
                .extensions
                .get_mut::<ResponsesState>()
                .is_some_and(|state| reserve_pending_approval_rows(state, inputs.len(), payload_bytes))
            {
                return Err(mcp_budget_rejection());
            }
        }
        let pending_records = store
            .get_pending_approvals(&previous_response_id, &approval_ids)
            .await
            .map_err(|e| {
                warn!(error = %e, "mcp_connector: failed to load pending approvals");
                responses_error_rejection(500, "server_error", "failed to load pending approvals")
            })?;

        // Phase 2: correlate each response to its pending record and bind it to a
        // unique current tool-map target. A response without a matching pending
        // record — unknown, stale, or forged — fails closed before any side effect.
        let resolved = {
            let Some(state) = ctx.extensions.get::<ResponsesState>() else {
                return Ok(());
            };
            let pending_by_id: HashMap<&str, &PendingApprovalRecord> =
                pending_records.iter().map(|r| (r.approval_id.as_str(), r)).collect();
            let mut resolved = Vec::with_capacity(inputs.len());
            for input in &inputs {
                let Some(&pending) = pending_by_id.get(input.approval_id.as_str()) else {
                    let e = ApprovalError::UnknownApprovalId(format!(
                        "no pending approval request matches id '{}'",
                        input.approval_id
                    ));
                    warn!(error = %e.message(), "mcp_connector: rejecting unknown approval response");
                    return Err(approval_rejection(&e));
                };
                match resolve_approval(input, pending, &state.mcp_tool_map) {
                    Ok(decision) => resolved.push(decision),
                    Err(e) => {
                        warn!(error = %e.message(), "mcp_connector: rejecting unresolvable approval response");
                        return Err(approval_rejection(&e));
                    },
                }
            }
            // Re-validate every approving resumption against the current operator
            // policy BEFORE the single-use approval is consumed (#1724). Resolve
            // re-ran this request and rebuilt the admission verdicts, so a call
            // whose tool is now denied (connector policy changed, or no longer
            // classified read-only) is rejected here without spending its approval. The
            // dispatch-time check in the shared executor remains as defense in
            // depth.
            for decision in &resolved {
                if decision.approve
                    && let Some(reason) = state
                        .mcp_admission
                        .admitted_denial(&decision.server_label, &decision.tool_name)
                {
                    let e = ApprovalError::TargetUnresolvable(format!(
                        "The platform administrator's current policy forbids this tool call. {}",
                        reason.message()
                    ));
                    warn!(error = %e.message(), "mcp_connector: rejecting approval for a policy-denied tool");
                    return Err(approval_rejection(&e));
                }
            }
            resolved
        };

        // A successful claim is irreversible. Reserve every call that this
        // approval batch will make executable before consuming any row.
        let approved_count = resolved.iter().filter(|decision| decision.approve).count();
        let mut approval_argument_charge = 0;
        if approved_count != 0
            && let Some(state) = ctx.extensions.get_mut::<ResponsesState>()
            && let Some(budget) = state.simple_budget.as_mut()
        {
            let charge = pending_records
                .iter()
                .filter(|record| {
                    resolved
                        .iter()
                        .any(|decision| decision.approve && decision.approval_id == record.approval_id)
                })
                .try_fold(0_usize, |sum, record| {
                    sum.checked_add(input_charge(record.arguments.as_bytes())?)
                })
                .ok_or_else(mcp_budget_rejection)?;
            if !budget.reserve_additional_input(charge) {
                return Err(mcp_budget_rejection());
            }
            approval_argument_charge = charge;
        }
        if approved_count != 0
            && let Some(state) = ctx.extensions.get_mut::<ResponsesState>()
            && state.simple_budget.is_some()
        {
            let tool_index = McpToolIndex::new(&state.mcp_tool_map);
            let selected_calls = state.selected_tool_calls();
            let current_count = count_mcp_tool_calls(&selected_calls, &tool_index, &state.mcp_admission);
            let current_calls = extract_mcp_tool_calls(&selected_calls, &tool_index, &state.mcp_admission);
            let sibling_charge = mcp_argument_parse_charge(&current_calls).ok_or_else(mcp_budget_rejection)?;
            if !state
                .simple_budget
                .as_mut()
                .is_some_and(|budget| budget.reserve_additional_input(sibling_charge))
            {
                return Err(mcp_budget_rejection());
            }
            let count = current_count
                .checked_add(approved_count)
                .ok_or_else(mcp_budget_rejection)?;
            let mut execution = reserve_mcp_execution(state, count, self.max_result_bytes, self.max_total_result_bytes)
                .ok_or_else(mcp_budget_rejection)?;
            execution.transient_argument_charge = approval_argument_charge
                .checked_add(sibling_charge)
                .ok_or_else(mcp_budget_rejection)?;
            state.mcp_execution_budget = Some(execution);
        }

        // Phase 3: atomically claim single-use consumption for the whole batch.
        // Every id here has a pending row, so a failed transition means the
        // approval was already consumed (replay) rather than never issued.
        let consumed_at = i64::try_from(ctx.time_source.now().as_millis()).unwrap_or(i64::MAX);
        let claim_ids: Vec<&str> = resolved.iter().map(|d| d.approval_id.as_str()).collect();
        consume_batch(&store, &previous_response_id, &claim_ids, consumed_at).await?;

        // Phase 4: apply the decisions to request-scoped state.
        let Some(state) = ctx.extensions.get_mut::<ResponsesState>() else {
            return Ok(());
        };
        // Approval responses are proxy-level control items: keep them in the
        // persisted trace but strip them from backend-bound messages.
        state.messages.retain(|m| !is_approval_response(m));
        for decision in &resolved {
            apply_decision(state, decision);
        }
        Ok(())
    }
}

/// Atomically claim single-use consumption of every approval in the batch,
/// failing closed on replay, store error, or missing backend.
///
/// The claim is all-or-nothing: a single replayed or duplicated approval
/// rejects the whole batch without consuming any id, so a corrected retry can
/// still resume the legitimately approved calls.
async fn consume_batch(
    store: &OwnerScopedResponseStore,
    response_id: &str,
    approval_ids: &[&str],
    consumed_at: i64,
) -> Result<(), Rejection> {
    match store.consume_approvals(response_id, approval_ids, consumed_at).await {
        Ok(None) => Ok(()),
        Ok(Some(index)) => {
            let approval_id = approval_ids.get(index).copied().unwrap_or_default();
            warn!(
                approval_id,
                "mcp_connector: approval already consumed; rejecting replay"
            );
            Err(responses_error_rejection(
                400,
                "invalid_request_error",
                &format!("approval '{approval_id}' has already been used"),
            ))
        },
        Err(e) => {
            warn!(error = %e, "mcp_connector: failed to claim approval consumption");
            Err(responses_error_rejection(
                500,
                "server_error",
                "failed to record approval consumption",
            ))
        },
    }
}

/// Map an [`ApprovalError`] to a fail-closed `400 invalid_request_error`.
fn approval_rejection(error: &ApprovalError) -> Rejection {
    responses_error_rejection(400, "invalid_request_error", error.message())
}

/// Record each server-owned pending approval and emit its client-visible
/// `mcp_approval_request` into `accumulated_output`.
///
/// Each record captures the resolved target fingerprint — the sole source of
/// truth for a later `mcp_approval_response` — which is deliberately NOT echoed
/// on the client-visible event so a client cannot reproduce it. The records are
/// drained and persisted by the store filter so the resume turn can correlate a
/// response back to this proxy-issued request. Execution provenance is recorded
/// so `stream_events` may synthesize each approval item's lifecycle; a bare
/// `accumulated_output` push is not proof that this filter produced the item.
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
fn record_and_emit_approvals(state: &mut ResponsesState, pending: Vec<PendingApproval>) {
    for call in pending {
        let record = PendingApprovalRecord {
            approval_id: call.call_id,
            server_label: call.server_label,
            tool_name: call.tool_name,
            arguments: call.arguments,
            target_fingerprint: call.target_fingerprint,
        };
        state.locally_executed_output_items.insert(record.approval_id.clone());
        state.accumulated_output.push(serde_json::json!({
            "type": "mcp_approval_request",
            "id": record.approval_id,
            "name": record.tool_name,
            "server_label": record.server_label,
            "arguments": record.arguments,
        }));
        state.pending_approvals.push(record);
    }
}

/// Fail-closed rejection when an approval-required call could never be resumed.
///
/// The mandatory `mcp_approval_response` follow-up correlates back to a
/// server-owned pending record via `previous_response_id`. That record is
/// written only when this response is persisted, which requires BOTH the client
/// opting into storage (`store`, default `true`) AND the store filter having
/// armed persistence for THIS exchange. Either gap means the emitted
/// `mcp_approval_request` could never be resumed, so fail closed before emitting.
/// Returns `None` when the approval is resumable.
///
/// The armed marker (`ResponsesState::store_persist_armed`) is exchange-scoped,
/// so — unlike pipeline-scoped registry membership — it also rejects when the
/// store filter is absent, request-conditioned out, or ordered after this
/// dispatch filter. It is set during the request phase and therefore cannot
/// observe a response-phase persistence skip: a store filter gated by
/// `response_conditions` arms during the request but then skips persisting the
/// response. Composing a conditional store filter into an approval pipeline is
/// therefore unsupported. That narrower residual is not eliminated here, but it
/// still fails closed at resume (an unresumable approval yields a clean error,
/// never an executed unapproved tool) and requires a self-contradictory
/// configuration — conditioning the store to drop the very response it must
/// persist. Rejecting such a composition at pipeline-build time is a Praxis-level
/// follow-up.
///
/// The client-controlled `store=false` is a `400`; a store not armed to persist
/// this response is a server-configuration `500`, mirroring the resume path's
/// identical guard.
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
fn approval_persistence_rejection(state: &ResponsesState, tool_name: &str) -> Option<ApprovalRejection> {
    if !response_will_be_stored(state) {
        warn!(
            tool_name = %tool_name,
            "mcp_connector: rejecting approval-required call because store=false makes it unresumable"
        );
        return Some(approval_requires_store_rejection(tool_name));
    }
    if !state.store_persist_armed {
        warn!(
            tool_name = %tool_name,
            "mcp_connector: rejecting approval-required call because the response store did not arm \
             persistence for this exchange"
        );
        return Some(approval_store_unavailable_rejection());
    }
    None
}

/// A fail-closed approval rejection as raw parts, so the caller can surface it as
/// a pre-commitment JSON envelope (buffered) or a committed-stream SSE error
/// (streaming) without re-deriving the status, code, and message.
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
struct ApprovalRejection {
    /// HTTP status for the pre-commitment JSON envelope. Ignored on a committed
    /// stream, where headers are already sent and the error is an SSE event.
    status: u16,
    /// Machine-readable error code, shared by both surfaces.
    code: &'static str,
    /// Human-readable explanation, shared by both surfaces.
    message: String,
}

/// Whether the client opted into persistence for this Responses request.
///
/// OpenAI's `store` field defaults to `true`; only an explicit `store: false`
/// disables persistence. This mirrors how the store filter reads the same flag
/// (fail-open toward persistence), so it catches the one persistence decision a
/// client controls directly. It does not re-check the store filter's other
/// preconditions (a success status, the expected content type, record
/// completeness, store availability); those guard against a non-conforming
/// backend, not client intent, and a failure there still fails closed at resume
/// time with a 400.
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
fn response_will_be_stored(state: &ResponsesState) -> bool {
    state
        .request_body
        .get("store")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true)
}

/// Fail-closed `400` for an approval-required call on a non-persisted response.
///
/// Combining `require_approval` with `store: false` is a client error: the
/// mandatory `mcp_approval_response` follow-up correlates to server-owned state
/// via `previous_response_id`, which only exists when the response is stored.
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
fn approval_requires_store_rejection(tool_name: &str) -> ApprovalRejection {
    ApprovalRejection {
        status: 400,
        code: "invalid_request_error",
        message: format!(
            "MCP tool '{tool_name}' requires approval, but this request set store=false; approvals require \
             store=true so the mcp_approval_response follow-up can resume via previous_response_id"
        ),
    }
}

/// Fail-closed `500` for an approval-required call when the response store did
/// not arm persistence for this exchange.
///
/// Unlike `store: false` (a client choice → `400`), an unarmed store is a
/// server-side configuration gap: the request is well-formed but no store filter
/// will persist this response's pending approval — because the store filter is
/// absent, request-conditioned out, or ordered after dispatch — so the mandatory
/// follow-up could never resume. This mirrors the resume path, which returns the
/// same server error when the store is unavailable.
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
fn approval_store_unavailable_rejection() -> ApprovalRejection {
    ApprovalRejection {
        status: 500,
        code: "server_error",
        message: "Tool approval is unavailable on this platform. Contact the platform administrator.".to_owned(),
    }
}

/// Apply one resolved approval decision to request-scoped state.
///
/// Approval injects a function-call-shaped tool call for the dispatch path to
/// execute; denial appends a truthful `function_call_output` so inference
/// resumes without a tool call.
fn apply_decision(state: &mut ResponsesState, decision: &ResolvedApproval) {
    if decision.approve {
        debug!(
            approval_id = %decision.approval_id,
            tool_name = %decision.tool_name,
            "resuming approved MCP tool call"
        );
        state.approved_tool_calls.push(build_approved_tool_call(decision));
    } else {
        debug!(approval_id = %decision.approval_id, "recording denied MCP approval");
        let denial = build_denial_message(&decision.approval_id, decision.reason.as_deref());
        let result_start = state.messages.len();
        if state.captures_persistence_history() {
            state.messages.push(denial.clone());
            state.push_persisted_message(denial);
        } else {
            state.messages.push(denial);
        }
        state.mark_local_tool_results_from(result_start);
    }
}

/// Eager discovery has run for this logical client request.
struct PreparedMcpTools;

#[async_trait]
impl HttpFilter for McpConnectorFilter {
    fn name(&self) -> &'static str {
        "openai_mcp_connector"
    }

    /// Opt into Core's per-instance `outbound_chain`. A `broker_path`
    /// connector stages no destination, so a chain serving one must select it
    /// or answer locally; Core checks that at load.
    fn outbound_http_requirements(&self) -> Option<praxis_filter::OutboundHttpRequirements> {
        Some(praxis_filter::OutboundHttpRequirements {
            caller_stages_destination: self.broker_connectors.is_empty(),
            requires_streaming: true,
        })
    }

    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        // Propagate runtime resources and the finalized SSRF posture into the
        // bound outbound pipeline. It is uniquely owned during configuration, so
        // `Arc::get_mut` succeeds; a shared handle would mean the pipeline was
        // already cloned before finalization, which must not happen.
        for pipeline in std::iter::once(&mut self.outbound_pipeline).chain(self.client_server_chain.as_mut()) {
            if let Some(pipeline) = Arc::get_mut(pipeline) {
                visitor(pipeline);
            } else {
                debug_assert!(false, "outbound pipeline must be uniquely owned during configuration");
            }
        }
    }

    fn referenced_files(&self) -> Vec<std::path::PathBuf> {
        let mut files = self.outbound_pipeline.referenced_files();
        if let Some(chain) = &self.client_server_chain {
            files.extend(chain.referenced_files());
        }
        files
    }

    fn apply_insecure_options(&self, options: &InsecureOptions) {
        self.outbound_pipeline.apply_insecure_options(options);
        if let Some(chain) = &self.client_server_chain {
            chain.apply_insecure_options(options);
        }
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        // Accept up to the absolute ceiling; the pipeline's body_limits
        // decides the raw cap. The separate rewrite cap applies after expansion.
        BodyMode::StreamBuffer {
            max_bytes: Some(MAX_JSON_BODY_BYTES),
        }
    }

    fn bound_upstream_request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    async fn on_bound_upstream_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<praxis_filter::BoundUpstreamBodyOutcome, FilterError> {
        super::bound_body_outcome(self.on_request_body(ctx, body, true).await?)
    }

    fn response_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    }

    fn response_body_mode(&self) -> BodyMode {
        BodyMode::Stream
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        // Listener-level discovery runs its synthesized response through
        // the normal response hooks. Inside IRR, the body hook returns it
        // through the executor's local-response path.
        Ok(consume_pending_list_tools_failure(ctx).unwrap_or(FilterAction::Continue))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "connector request lifecycle stages must execute in order"
    )]
    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }
        if ctx.extensions.get::<PreparedMcpTools>().is_none() {
            let action = self.prepare_mcp_tools(ctx, body, end_of_stream).await?;
            if !matches!(action, FilterAction::Continue) {
                return Ok(action);
            }
            ctx.extensions.insert(PreparedMcpTools);
        }
        ctx.record_ai_metadata(MAX_CALLS_METADATA, self.max_calls_per_round.to_string());
        // Publish the operator approval floor onto typed request state so the
        // owner's response-phase approval partitioning (`prepare_response_round`)
        // applies it this IRR iteration. Unlike `FilterMetadata::insert` (bounded entry
        // count; silently drops a new key once full), a struct field cannot be
        // dropped under metadata saturation, so a configured security floor can
        // never be silently disabled. When there is no `ResponsesState` there is
        // no MCP tool map to gate, so nothing is lost by skipping.
        if let Some(state) = ctx.extensions.get_mut::<ResponsesState>() {
            state.mcp_operator_approval_floor = self.minimum_approval;
        }
        let has_mcp_work = ctx.extensions.get::<ResponsesState>().is_some_and(|state| {
            !state.mcp_tool_map.is_empty()
                || !state.deferred_mcp.is_empty()
                || state.mcp_admission.has_denied()
                || state.messages.iter().any(is_approval_response)
        });
        if !has_mcp_work {
            return Ok(FilterAction::Continue);
        }
        // Skip dispatch prep when this round has nothing to dispatch. Connector
        // entries are the exception: their ambient owner/credential/header context
        // must be bound onto the tool map this round so a floor-forced approval's
        // target fingerprint (minted in the response phase) matches the fingerprint
        // recomputed on resume, which binds the same context. Skipping the bind
        // here would fingerprint an unbound connector entry at grant and a bound
        // one at resume, so the approval could never be resumed.
        if let Some(state) = ctx.extensions.get::<ResponsesState>()
            && state.simple_budget.is_some()
            && state.selected_tool_calls().is_empty()
            && state.deferred_mcp.is_empty()
            && (state.iteration != 0 || !state.messages.iter().any(is_approval_response))
            && !state.mcp_tool_map.values().any(is_connector_tool_entry)
        {
            return Ok(FilterAction::Continue);
        }
        if ctx
            .extensions
            .get::<ResponsesState>()
            .is_some_and(|state| state.simple_budget.is_some())
        {
            let charge = self.forwarded_header_reservation(ctx);
            if !charge.is_some_and(|charge| {
                ctx.extensions
                    .get_mut::<ResponsesState>()
                    .and_then(|state| state.simple_budget.as_mut())
                    .is_some_and(|budget| budget.reserve_additional_input(charge))
            }) {
                return Ok(FilterAction::Reject(mcp_budget_rejection()));
            }
        }
        let forwarded_headers = self.forwarded_headers(ctx);

        // Approval resume runs before the approved call is injected into
        // `tool_calls`, so stage connector identity from the resolved tool map
        // itself. This binds pending approvals to the effective per-user bearer
        // without retaining the raw credential. Direct URL-only requests never
        // stage or bind ambient connector context.
        let has_connector_state = ctx.extensions.get::<ResponsesState>().is_some_and(|state| {
            !state.deferred_mcp.is_empty() || state.mcp_tool_map.values().any(is_connector_tool_entry)
        });
        let dispatch_context_policy = McpConnectorContextPolicy::new(
            self.user_credential_slot.as_deref(),
            self.authorization_assertion_slot.as_deref(),
        );
        if has_connector_state
            && ctx
                .extensions
                .get::<ResponsesState>()
                .is_some_and(|state| state.mcp_connector_context_policy != dispatch_context_policy)
        {
            if let Some(state) = ctx.extensions.get_mut::<ResponsesState>() {
                state.record_security_failure(DispatchFailure {
                    status: 401,
                    code: "missing_callout_context",
                    message: "MCP connector context policy does not match tool resolution".to_owned(),
                });
            }
            return Ok(FilterAction::Continue);
        }
        let connector_identity = if has_connector_state {
            match stage_mcp_callout_identity(
                ctx,
                self.user_credential_slot.as_deref(),
                self.authorization_assertion_slot.as_deref(),
            ) {
                Ok(identity) => identity,
                Err(_missing) => {
                    if let Some(state) = ctx.extensions.get_mut::<ResponsesState>() {
                        state.record_security_failure(DispatchFailure {
                            status: 401,
                            code: "missing_callout_context",
                            message: "required MCP connector context is missing".to_owned(),
                        });
                    }
                    return Ok(FilterAction::Continue);
                },
            }
        } else {
            None
        };
        self.bind_request_forwarded_header_context(ctx, &forwarded_headers, connector_identity.as_ref());

        // Fetch (or lazily create) the per-execution MCP session pool. It lives
        // in the request's threaded `RequestExtensions`, so this same pool is
        // shared across every agentic round and dropped — cancelling every idle
        // session — when the request completes, is cancelled, or the pipeline is
        // reloaded. The handle is a cheap `Arc` clone threaded into each call.
        let session_pool = ctx
            .extensions
            .get_or_insert_with(mcp_client::McpSessionPool::new)
            .clone();

        // Resume approvals from the previous turn before executing any calls.
        // On approval this injects a function-call-shaped tool call that the
        // dispatch machinery below runs; on denial it appends a
        // `function_call_output` so inference resumes without a tool call.
        if let Err(rejection) = self.resume_approvals(ctx).await {
            return Ok(FilterAction::Reject(rejection));
        }

        let Some(state) = ctx.extensions.get::<ResponsesState>() else {
            return Ok(FilterAction::Continue);
        };
        let needs_discovery = has_pending_deferred_discovery(state);
        let selected_calls = state.selected_tool_calls();
        // A round with no admitted MCP tools can still carry a model-generated
        // call to a policy-denied tool, which must be rejected rather than passed
        // through: keep processing when denied verdicts exist (#1724).
        if !needs_discovery
            && (selected_calls.is_empty() || (state.mcp_tool_map.is_empty() && !state.mcp_admission.has_denied()))
        {
            return Ok(FilterAction::Continue);
        }

        let has_connector_calls = selected_calls.iter().any(|call| {
            let Some(name) = call.get("name").and_then(serde_json::Value::as_str) else {
                return false;
            };
            let index = McpToolIndex::new(&state.mcp_tool_map);
            matches!(index.get(name), Some(McpToolMatch::Unique { entry, .. }) if is_connector_tool_entry(entry))
        });
        let needs_connector_context = needs_discovery || has_connector_calls;
        debug_assert!(
            !needs_connector_context || has_connector_state,
            "connector calls or discovery must originate from staged connector state"
        );

        // Capture the parent transport and downstream attributes once, pairing
        // them with the bound outbound pipeline. Both deferred `tools/list`
        // discovery and `tools/call` execution dial through it. Fail closed if the
        // pipeline exposes no shared sub-request client: an MCP callout cannot dial
        // without it, so reject rather than silently skip MCP work.
        let Some(callout) = mcp_client::McpCallout::from_context(
            ctx,
            Arc::clone(&self.outbound_pipeline),
            self.client_server_chain.as_ref(),
        )
        .map(|callout| callout.with_broker_connectors(Arc::clone(&self.broker_connectors))) else {
            return Ok(Self::no_subrequest_client_action());
        };

        if needs_discovery {
            let fallback = if body.as_ref().is_none_or(Bytes::is_empty) {
                ctx.extensions
                    .get::<ResponsesState>()
                    // Serialize the current request explicitly: `request_body` holds
                    // parameters only, so re-attach the current input in its form (#1618).
                    .and_then(|state| serde_json::to_vec(&super::request_input::CurrentRequestBody::new(state)).ok())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let bytes = body
                .as_ref()
                .filter(|bytes| !bytes.is_empty())
                .map_or(fallback.as_slice(), |bytes| bytes.as_ref());
            let action = discover_pending_connectors(
                ctx,
                bytes,
                &self.forward_headers,
                &forwarded_headers,
                &callout,
                connector_identity.as_ref(),
            )
            .await?;
            if !matches!(action, FilterAction::Continue) {
                return Ok(action);
            }
        }

        // Discovery can populate the tool map in this same request phase. Size
        // the final executable batch after it completes, before `tools/call`.
        let budgeted_count = ctx.extensions.get::<ResponsesState>().and_then(|state| {
            state.simple_budget.map(|_| {
                let tool_index = McpToolIndex::new(&state.mcp_tool_map);
                let selected_calls = state.selected_tool_calls();
                count_mcp_tool_calls(&selected_calls, &tool_index, &state.mcp_admission)
            })
        });
        let execution_budget = if let Some(count) = budgeted_count.filter(|count| *count != 0) {
            let Some(state) = ctx.extensions.get_mut::<ResponsesState>() else {
                return Ok(Self::budget_limit_action(ctx));
            };
            let execution = if let Some(prepaid) = state.mcp_execution_budget {
                (prepaid.call_count == count).then_some(prepaid)
            } else {
                let tool_index = McpToolIndex::new(&state.mcp_tool_map);
                let selected_calls = state.selected_tool_calls();
                let calls = extract_mcp_tool_calls(&selected_calls, &tool_index, &state.mcp_admission);
                let Some(argument_charge) = mcp_argument_parse_charge(&calls) else {
                    return Ok(Self::budget_limit_action(ctx));
                };
                if !state
                    .simple_budget
                    .as_mut()
                    .is_some_and(|budget| budget.reserve_additional_input(argument_charge))
                {
                    return Ok(Self::budget_limit_action(ctx));
                }
                reserve_mcp_execution(state, count, self.max_result_bytes, self.max_total_result_bytes).map(
                    |mut execution| {
                        execution.transient_argument_charge = argument_charge;
                        execution
                    },
                )
            };
            let Some(execution) = execution else {
                return Ok(Self::budget_limit_action(ctx));
            };
            state.mcp_execution_budget = Some(execution);
            Some(execution)
        } else {
            None
        };

        let Some(state) = ctx.extensions.get::<ResponsesState>() else {
            return Ok(FilterAction::Continue);
        };
        let selected_calls = state.selected_tool_calls();
        if selected_calls.is_empty() || (state.mcp_tool_map.is_empty() && !state.mcp_admission.has_denied()) {
            return Ok(FilterAction::Continue);
        }

        let tool_index = McpToolIndex::new(&state.mcp_tool_map);
        let mcp_calls = extract_mcp_tool_calls(&selected_calls, &tool_index, &state.mcp_admission);
        if mcp_calls.is_empty() {
            return Ok(FilterAction::Continue);
        }

        let results = match self
            .execute_pending_calls(
                state,
                &mcp_calls,
                &tool_index,
                &forwarded_headers,
                &callout,
                connector_identity.as_ref(),
                &session_pool,
                execution_budget,
            )
            .await
        {
            Ok(results) => results,
            Err(_limit) => {
                return Ok(if execution_budget.is_some() {
                    Self::budget_limit_action(ctx)
                } else {
                    Self::result_limit_action(ctx)
                });
            },
        };
        if let Some(state) = ctx.extensions.get_mut::<ResponsesState>()
            && !settle_mcp_execution(state, &results)
        {
            return Ok(Self::budget_limit_action(ctx));
        }
        Self::append_results(ctx, results);

        Ok(FilterAction::Continue)
    }
}

/// Load deferred connector tools when a hosted `tool_search_call` is pending.
#[expect(
    clippy::too_many_arguments,
    reason = "deferred discovery needs request state, trusted headers, executor, and scoped identity"
)]
async fn discover_pending_connectors(
    ctx: &mut HttpFilterContext<'_>,
    body: &[u8],
    forwarded_header_names: &[http::HeaderName],
    forwarded_headers: &http::HeaderMap,
    callout: &mcp_client::McpCallout,
    connector_identity: Option<&McpCalloutIdentity>,
) -> Result<FilterAction, FilterError> {
    let Some(state) = ctx.extensions.get_mut::<ResponsesState>() else {
        warn!("ResponsesState missing when discovering deferred MCP connectors");
        return Ok(FilterAction::Continue);
    };
    match discover_deferred_connectors_with_forwarded_headers(
        state,
        forwarded_header_names,
        forwarded_headers,
        callout,
        connector_identity,
    )
    .await
    {
        Ok(()) => Ok(FilterAction::Continue),
        // Deferred discovery runs on the loop's request-phase re-entry. A
        // streamed first round may already have committed HTTP 200, so an
        // HTTP 413 JSON Reject would corrupt that SSE stream. Let the loop
        // owner emit its terminal SSE error through DispatchFailure.
        Err(ResolveError::RetainedBudget) => Ok(McpConnectorFilter::budget_limit_action(ctx)),
        Err(err) => {
            let streaming = ctx.extensions.get::<ResponsesState>().is_some_and(|state| {
                state.request_body.get("stream").and_then(serde_json::Value::as_bool) == Some(true)
            });
            Ok(resolve_error_action(ctx, &err, streaming, body))
        },
    }
}

/// Return the response fan-out cap this dispatcher published for the owner.
#[cfg(feature = "openai-agentic-loop")]
pub(crate) fn configured_max_calls_per_round(ctx: &HttpFilterContext<'_>) -> Option<usize> {
    ctx.filter_metadata.get(MAX_CALLS_METADATA)?.parse().ok()
}

/// Validate and partition one model-produced MCP round for request-side execution.
///
/// Called by `openai_agentic_loop` during its response phase, before it publishes
/// the sole loop decision. This bounds and validates the batch, emits durable
/// approval requests, and leaves only executable MCP calls in `tool_calls` for
/// this dispatcher's next request phase.
#[expect(
    clippy::too_many_lines,
    reason = "validation and approval partitioning form one atomic pre-dispatch operation"
)]
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
pub(crate) fn prepare_response_round(
    state: &mut ResponsesState,
    max_calls_per_round: usize,
    operator_floor: ApprovalFloor,
) -> Result<(), DispatchFailure> {
    let selected_calls = state.selected_tool_calls();
    // A denied-only round has an empty `mcp_tool_map` but still carries
    // model-generated calls to policy-denied tools that the dispatcher will
    // reject. Keep validating them (per-round cap, unique call ids) rather than
    // skipping straight to dispatch (#1724).
    if selected_calls.is_empty() || (state.mcp_tool_map.is_empty() && !state.mcp_admission.has_denied()) {
        return Ok(());
    }
    let tool_index = McpToolIndex::new(&state.mcp_tool_map);
    let mcp_call_count = count_mcp_tool_calls(&selected_calls, &tool_index, &state.mcp_admission);
    if mcp_call_count > max_calls_per_round {
        return Err(DispatchFailure {
            status: 502,
            code: "server_error",
            message: "model response exceeded the configured MCP call limit".to_owned(),
        });
    }
    let mcp_calls = extract_mcp_tool_calls(&selected_calls, &tool_index, &state.mcp_admission);
    if mcp_calls.is_empty() {
        return Ok(());
    }
    if !mcp_call_ids_are_unique_and_new(&mcp_calls, &state.accumulated_output) {
        return Err(DispatchFailure {
            status: 502,
            code: "server_error",
            message: format!(
                "model response contained duplicate, missing, or oversized MCP call_id values \
                 (maximum {MAX_MCP_CALL_ID_BYTES} bytes)"
            ),
        });
    }
    if !mcp_calls
        .iter()
        .any(|call| classify_mcp(call, &tool_index, operator_floor) == McpDisposition::ApprovalRequired)
    {
        return Ok(());
    }

    // The provider payload is already admitted, but approval records, emitted
    // items, persisted rows, and executable call staging are new owners. Admit
    // their worst-case projection before `check_single_approval` copies fields.
    let staging_charge = if state.simple_budget.is_some() {
        mcp_calls.iter().try_fold(0_usize, |sum, call| {
            serialized_len(call)
                .ok()?
                .checked_mul(12)?
                .checked_add(8_192)
                .and_then(|item| sum.checked_add(item))
        })
    } else {
        Some(0)
    };
    drop(mcp_calls);
    drop(selected_calls);
    if let Some(budget) = state.simple_budget.as_mut()
        && !staging_charge.is_some_and(|charge| budget.reserve_additional_input(charge))
    {
        return Err(DispatchFailure {
            status: 502,
            code: "server_error",
            message: "MCP approval processing exceeds a limit set by the platform administrator.".to_owned(),
        });
    }

    let selected_calls = state.selected_tool_calls();
    let mcp_calls = extract_mcp_tool_calls(&selected_calls, &tool_index, &state.mcp_admission);

    let mut pending = Vec::new();
    let mut executable = Vec::new();
    for call in mcp_calls {
        if let Some(approval) = check_single_approval(call, &tool_index, operator_floor) {
            pending.push(approval);
        } else {
            if let Some(assignment) = state.tool_calls.iter().find(|assignment| {
                assignment
                    .resolve(
                        &state.accumulated_output,
                        state.current_round_output_start.unwrap_or(0),
                        "function_call",
                    )
                    .is_some_and(|item| std::ptr::eq(item, call))
            }) {
                executable.push(assignment.clone());
            }
        }
    }
    if pending.is_empty() {
        return Ok(());
    }

    debug!(count = pending.len(), "MCP tool calls require approval");
    let tool_name = pending.first().map_or("", |approval| approval.tool_name.as_str());
    if let Some(rejection) = approval_persistence_rejection(state, tool_name) {
        return Err(DispatchFailure {
            status: rejection.status,
            code: rejection.code,
            message: rejection.message,
        });
    }
    record_and_emit_approvals(state, pending);
    let tool_index = McpToolIndex::new(&state.mcp_tool_map);
    let admission = &state.mcp_admission;
    let output = &state.accumulated_output;
    let round_start = state.current_round_output_start.unwrap_or(0);
    state.tool_calls.retain(|assignment| {
        !assignment
            .resolve(output, round_start, "function_call")
            .is_some_and(|call| is_mcp_owned_call(call, &tool_index, admission))
    });
    if executable.is_empty() {
        state.mcp_approval_state = McpApprovalState::ApprovalPendingThenReturn;
    } else {
        state.tool_calls.extend(executable);
        state.mcp_approval_state = McpApprovalState::ExecuteUngatedThenReturn;
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Approval Handling
// -----------------------------------------------------------------------------

/// Info about a tool call that requires approval.
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
struct PendingApproval {
    /// Call ID.
    call_id: String,
    /// Server label.
    server_label: String,
    /// Tool name.
    tool_name: String,
    /// Tool arguments as JSON string.
    arguments: String,
    /// Fingerprint of the resolved target (URL, headers, authorization,
    /// connector) captured at approval time. Recorded on the
    /// `mcp_approval_request` so the resume turn can reject a redirected target.
    target_fingerprint: String,
}

// -----------------------------------------------------------------------------
// MCP Tool Call Identification
// -----------------------------------------------------------------------------

/// Borrow the MCP tool calls from the `tool_calls` list by checking
/// `mcp_tool_map`.
fn extract_mcp_tool_calls<'a, T: Borrow<serde_json::Value>>(
    tool_calls: &'a [T],
    tool_index: &McpToolIndex<'_>,
    admission: &McpAdmissionDecisions,
) -> Vec<&'a serde_json::Value> {
    tool_calls
        .iter()
        .map(Borrow::borrow)
        .filter(|tc| is_mcp_owned_call(tc, tool_index, admission))
        .collect()
}

/// Count MCP-owned function calls without cloning provider payloads.
fn count_mcp_tool_calls<T: Borrow<serde_json::Value>>(
    tool_calls: &[T],
    tool_index: &McpToolIndex<'_>,
    admission: &McpAdmissionDecisions,
) -> usize {
    tool_calls
        .iter()
        .filter(|tc| is_mcp_owned_call((*tc).borrow(), tool_index, admission))
        .count()
}

/// Whether a tool call is MCP-owned: either resolved into the dispatch map
/// (admitted) or recorded as denied by operator admission (#1724).
///
/// Denied calls are kept MCP-owned so a forged model-generated call to a
/// policy-denied tool is routed to an explicit dispatch rejection rather than
/// mis-classified as a client-owned function and returned to the caller.
fn is_mcp_owned_call(
    tool_call: &serde_json::Value,
    tool_index: &McpToolIndex<'_>,
    admission: &McpAdmissionDecisions,
) -> bool {
    if is_mcp_tool_call(tool_call, tool_index) {
        return true;
    }
    tool_call
        .get("name")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|name| admission.is_denied_encoded(name))
}

/// Require every MCP function call to carry a distinct, bounded correlation ID.
///
/// Results are matched and response-wide budgets are deduplicated by `call_id`,
/// so accepting a missing or repeated value would make separately executed
/// side effects indistinguishable. The id is also persisted verbatim as an
/// approval correlation id and echoed by retained results. Its raw length is
/// capped at [`MAX_MCP_CALL_ID_BYTES`], and its serialized fallback is checked
/// against [`MIN_RETAINED_RESULT_BYTES`] before any approval record is created.
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
fn mcp_call_ids_are_unique_and_new(
    tool_calls: &[&serde_json::Value],
    accumulated_output: &[serde_json::Value],
) -> bool {
    let mut seen = HashSet::with_capacity(tool_calls.len());
    tool_calls.iter().all(|call| {
        let Some(call_id) = call.get("call_id").and_then(serde_json::Value::as_str) else {
            return false;
        };
        if call_id.is_empty() || call_id.len() > MAX_MCP_CALL_ID_BYTES || !call_id_fallback_fits(call) {
            return false;
        }
        seen.insert(call_id)
            && !accumulated_output.iter().any(|item| {
                item.get("type").and_then(serde_json::Value::as_str) == Some("mcp_call")
                    && item.get("id").and_then(serde_json::Value::as_str) == Some(call_id)
            })
    })
}

/// Check whether a future result-limit fallback containing this call id fits
/// the minimum per-call reservation after JSON escaping.
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
fn call_id_fallback_fits(tool_call: &serde_json::Value) -> bool {
    let mut call = responses_tool_call(tool_call);
    call.approval_request_id = Some(call.fallback_call_id);
    size_limit_fallback::<McpCallResult>(&call)
        .retained_bytes()
        .is_some_and(|bytes| bytes <= MIN_RETAINED_RESULT_BYTES)
}

/// Check whether a tool call is an MCP tool call by matching the
/// encoded function name against the tool map.
///
/// This is the membership fast-path: its result is identical to
/// `classify_mcp(tool_call, tool_index) != McpDisposition::NotMcp`, but it is a
/// pure `contains` lookup that never parses the per-tool approval policy, so the
/// tool-extraction hot loops do not pay the policy-parse cost of a full
/// disposition on every call.
fn is_mcp_tool_call(tool_call: &serde_json::Value, tool_index: &McpToolIndex<'_>) -> bool {
    tool_call
        .get("name")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|name| tool_index.contains(name))
}

/// Find an entry in the tool map by encoded function name.
///
/// Returns the unique match from a precomputed reverse index. Ambiguous lossy
/// encodings fail closed rather than routing nondeterministically.
#[cfg(test)]
#[cfg(feature = "store-sqlite")]
fn find_by_encoded_name<'a>(
    tool_index: &McpToolIndex<'a>,
    encoded_name: &str,
) -> Option<(&'a (String, String), &'a serde_json::Value)> {
    match tool_index.get(encoded_name)? {
        McpToolMatch::Unique { key, entry } => Some((key, entry)),
        McpToolMatch::Ambiguous { count } => {
            warn!(
                encoded_name,
                server_count = count,
                "multiple entries produce the same encoded tool name"
            );
            None
        },
    }
}

// -----------------------------------------------------------------------------
// Approval Pre-check
// -----------------------------------------------------------------------------

/// Collect every MCP tool call that requires approval. The complete batch is
/// returned to the client before any member executes, so one approval-gated
/// call cannot race with a sibling side effect.
#[cfg(test)]
#[cfg(feature = "store-sqlite")]
fn partition_calls_by_approval(
    mcp_calls: Vec<&serde_json::Value>,
    tool_map: &HashMap<(String, String), serde_json::Value>,
    operator_floor: ApprovalFloor,
) -> (Vec<PendingApproval>, Vec<serde_json::Value>) {
    let tool_index = McpToolIndex::new(tool_map);
    let mut pending = Vec::new();
    let mut ungated = Vec::new();
    for call in mcp_calls {
        if let Some(approval) = check_single_approval(call, &tool_index, operator_floor) {
            pending.push(approval);
        } else {
            ungated.push((*call).clone());
        }
    }
    (pending, ungated)
}

/// Extract the call ID from a tool call value.
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
fn extract_call_id(tc: &serde_json::Value) -> String {
    tc.get("call_id")
        .or_else(|| tc.get("id"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown")
        .to_owned()
}

/// Extract serialised arguments from a tool call value.
///
/// Uses the same string-vs-non-string convention as
/// [`normalize_arguments`](crate::mcp_core::execute::normalize_arguments) but only produces the canonical string,
/// avoiding the deep clone that full normalization performs on
/// non-string values.
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
fn extract_arguments(tc: &serde_json::Value) -> String {
    match tc.get("arguments") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// Build the client-visible approval request for a tool call, if it needs one.
///
/// Returns `Some` only when [`classify_mcp`] deems the call
/// [`McpDisposition::ApprovalRequired`] — an MCP call whose effective policy
/// (the `operator_floor` combined monotonically with the client per-tool
/// `require_approval`) requires approval, or one whose encoded name is ambiguous
/// across servers (fail-closed). The disposition decision is owned by
/// [`classify_mcp`]; this function only resolves the identity fields needed to
/// render the `mcp_approval_request`.
#[expect(clippy::too_many_lines, reason = "linear validation with clear structure")]
#[cfg(any(feature = "openai-agentic-loop", all(test, feature = "store-sqlite")))]
fn check_single_approval(
    tc: &serde_json::Value,
    tool_index: &McpToolIndex<'_>,
    operator_floor: ApprovalFloor,
) -> Option<PendingApproval> {
    if classify_mcp(tc, tool_index, operator_floor) != McpDisposition::ApprovalRequired {
        return None;
    }

    let encoded_name = tc.get("name").and_then(serde_json::Value::as_str)?;
    // A unique match carries the true server label, original tool name, and a
    // bindable target fingerprint. An ambiguous encoded name cannot be
    // attributed to one server or bound on resume, so it fails closed with the
    // encoded name, an "unknown" label, and an empty fingerprint.
    let (key, entry) = match tool_index.get(encoded_name) {
        Some(McpToolMatch::Unique { key, entry }) => (key, entry),
        Some(McpToolMatch::Ambiguous { count }) => {
            warn!(
                encoded_name,
                server_count = count,
                "ambiguous encoded tool name in approval check; requiring approval"
            );
            // Ambiguous targets cannot be uniquely bound on resume; leave the
            // fingerprint empty so resolution fails closed rather than matching.
            return Some(PendingApproval {
                call_id: extract_call_id(tc),
                server_label: "unknown".to_owned(),
                tool_name: encoded_name.to_owned(),
                arguments: extract_arguments(tc),
                target_fingerprint: String::new(),
            });
        },
        // `classify_mcp` returned `ApprovalRequired`, so the name matched at
        // least one tool; a `None` here would contradict that. Fail closed.
        None => return None,
    };

    let server_label = entry
        .get("server_label")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown")
        .to_owned();
    Some(PendingApproval {
        call_id: extract_call_id(tc),
        server_label,
        tool_name: key.1.clone(),
        arguments: extract_arguments(tc),
        target_fingerprint: target_fingerprint(entry),
    })
}

// -----------------------------------------------------------------------------
// Execution
// -----------------------------------------------------------------------------

/// Reserve fixed-size rejection records, then divide the remaining aggregate
/// allowance only among calls that can perform external work.
fn admitted_result_limits(
    executable_count: usize,
    rejected_count: usize,
    max_result_bytes: usize,
    max_total_result_bytes: usize,
) -> Result<(usize, usize), McpResultLimitExceeded> {
    let rejected_reservation = rejected_count
        .checked_mul(MIN_RETAINED_RESULT_BYTES)
        .ok_or(McpResultLimitExceeded)?;
    let execution_batch_limit = max_total_result_bytes
        .checked_sub(rejected_reservation)
        .ok_or(McpResultLimitExceeded)?;
    let per_result_limit = max_result_bytes.min(execution_batch_limit / executable_count.max(1));
    Ok((per_result_limit, execution_batch_limit))
}

/// Result of executing a single MCP tool call.
#[derive(Debug)]
struct McpCallResult {
    /// Tool result message for `messages` and `persisted_messages`.
    message: serde_json::Value,
    /// Output item for `output_items`.
    output_item: serde_json::Value,
    /// A transport or result ceiling failed before a complete result was kept.
    limit_exceeded: bool,
}

impl McpCallOutcome for McpCallResult {
    /// Maximum simultaneous owners of a result payload while a task constructs
    /// the temporary output plus private, public-output, error, and persisted
    /// representations. Four is the worst case for an MCP tool-error result.
    const PAYLOAD_OWNER_COUNT: usize = 4;

    fn success(call: &McpCallIdentity<'_>, output: &str, is_error: bool) -> Self {
        build_success_result(
            call.call_id,
            call.server_label,
            call.tool_name,
            call.arguments,
            output,
            is_error,
            call.approval_request_id,
        )
    }

    fn error(call: &McpCallIdentity<'_>, message: &str) -> Self {
        build_error_result(
            call.call_id,
            call.server_label,
            call.tool_name,
            call.arguments,
            message,
            call.approval_request_id,
        )
    }

    /// Serialized bytes retained across private replay, persistence, and public output.
    fn retained_bytes(&self) -> Option<usize> {
        serialized_len(&self.message)
            .ok()?
            .checked_mul(2)?
            .checked_add(serialized_len(&self.output_item).ok()?)
    }

    fn limit_exceeded(&self) -> bool {
        self.limit_exceeded
    }

    fn mark_limit_exceeded(&mut self) {
        self.limit_exceeded = true;
    }
}

/// Borrow the shared call view of one Responses `function_call` item.
///
/// The correlation id is `call_id`, falling back to the item `id`; arguments
/// are the JSON-encoded `arguments` string.
fn responses_tool_call(tool_call: &serde_json::Value) -> McpToolCall<'_> {
    let field = |name: &str| tool_call.get(name).and_then(serde_json::Value::as_str);
    McpToolCall {
        encoded_name: field("name"),
        call_id: field("call_id").or_else(|| field("id")).unwrap_or("unknown"),
        fallback_call_id: bounded_fallback_call_id(field("call_id"), field("id")),
        arguments: tool_call.get("arguments"),
        approval_request_id: approval_request_id(tool_call),
    }
}

/// Execute Responses `function_call` items as MCP tool calls through the
/// shared executor.
async fn execute_mcp_calls(
    mcp_calls: &[&serde_json::Value],
    tool_index: &McpToolIndex<'_>,
    options: McpExecutionOptions<'_>,
    callout: &mcp_client::McpCallout,
) -> Result<Vec<McpCallResult>, McpResultLimitExceeded> {
    let calls: Vec<McpToolCall<'_>> = mcp_calls.iter().map(|tc| responses_tool_call(tc)).collect();
    // Boxed once per round: the generic batch future holds every in-flight call
    // and would otherwise inflate the dispatch filter's request future.
    Box::pin(execute::execute_mcp_calls(&calls, tool_index, options, callout)).await
}

// -----------------------------------------------------------------------------
// Result Construction
// -----------------------------------------------------------------------------

/// Build result structs for a successful MCP call.
#[expect(clippy::too_many_arguments, reason = "all args needed for result construction")]
#[expect(clippy::too_many_lines, reason = "success/error branches expand the json! blocks")]
fn build_success_result(
    call_id: &str,
    server_label: &str,
    tool_name: &str,
    arguments: &str,
    output_text: &str,
    is_error: bool,
    approval_request_id: Option<&str>,
) -> McpCallResult {
    let message = serde_json::json!({
        "type": "function_call_output",
        "call_id": call_id,
        "output": if is_error {
            format!("Error: {output_text}")
        } else {
            output_text.to_owned()
        },
    });

    let output_item = if is_error {
        serde_json::json!({
            "type": "mcp_call",
            "id": call_id,
            "approval_request_id": approval_request_id,
            "server_label": server_label,
            "name": tool_name,
            "arguments": arguments,
            "output": output_text,
            "error": {
                "type": "mcp_tool_execution_error",
                "content": output_text,
            },
        })
    } else {
        serde_json::json!({
            "type": "mcp_call",
            "id": call_id,
            "approval_request_id": approval_request_id,
            "server_label": server_label,
            "name": tool_name,
            "arguments": arguments,
            "output": output_text,
        })
    };

    McpCallResult {
        message,
        output_item,
        limit_exceeded: false,
    }
}

/// Extract the approval correlation id threaded through an approved tool call.
fn approval_request_id(tool_call: &serde_json::Value) -> Option<&str> {
    tool_call.get("approval_request_id").and_then(serde_json::Value::as_str)
}

/// Build result structs for a failed MCP call.
#[expect(clippy::too_many_arguments, reason = "all args needed for result construction")]
fn build_error_result(
    call_id: &str,
    server_label: &str,
    tool_name: &str,
    arguments: &str,
    error_message: &str,
    approval_request_id: Option<&str>,
) -> McpCallResult {
    let message = serde_json::json!({
        "type": "function_call_output",
        "call_id": call_id,
        "output": format!("Error: {error_message}"),
    });

    let output_item = serde_json::json!({
        "type": "mcp_call",
        "id": call_id,
        "approval_request_id": approval_request_id,
        "server_label": server_label,
        "name": tool_name,
        "arguments": arguments,
        "output": "",
        "error": {
            "type": "mcp_tool_execution_error",
            "content": error_message,
        },
    });

    McpCallResult {
        message,
        output_item,
        limit_exceeded: false,
    }
}
