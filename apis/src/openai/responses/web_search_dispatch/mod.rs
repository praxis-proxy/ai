// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Web search filter for the Responses API agentic loop.
//!
//! Executes calls prepared by `openai_agentic_loop` during the request-body
//! phase of the next `iterative_request_router` iteration. The owner performs
//! response classification, admission, and the sole loop transition; this
//! dispatcher only executes the admitted searches via [`SearchClient`] and
//! appends their results to request-scoped state.
//!
//! # Pipeline dependencies
//!
//! - **`openai_agentic_loop`** must run after this filter in request order, so response order is `openai_agentic_loop`
//!   then `openai_web_search_dispatch`.
//! - The IRR transition must match `openai_agentic_loop.action = "loop"` and target the same inference step.
//!
//! [`ResponsesState::web_search_calls`]: super::state::ResponsesState
//! [`SearchClient`]: crate::web_search::SearchClient

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::needless_raw_strings,
    clippy::needless_raw_string_hashes,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests;

use std::{mem::size_of, sync::Arc};

use async_trait::async_trait;
use bytes::Bytes;
use praxis_filter::{
    BodyAccess, BodyMode, ChainBindingContext, FilterAction, FilterError, FilterPipeline, HttpFilter,
    HttpFilterContext, IterationState, Rejection, parse_filter_config,
};
use serde_json::Value;
use tracing::{debug, warn};

use super::{
    agentic_loop::budget::SimpleBudget,
    bounded_json_size,
    error::{responses_error_rejection, responses_error_rejection_with_code},
    state::{
        DispatchFailure, ResponsesState, consumed_builtin_tool_calls_before_current_round,
        current_round_tool_call_admissions,
    },
};
use crate::{
    RecordAiMetadata as _,
    callout_identity::{CalloutContextMissing, CalloutIdentity, stage_callout_identity},
    callout_policy::MISSING_CALLOUT_CONTEXT,
    json_body::MAX_JSON_BODY_BYTES,
    web_search::{
        CalloutContext, OpenAiWebSearchConfig, SEARCH_UNAVAILABLE, SearchClient, SearchContextSize, SearchOutcome,
        SearchQueryValidation, SearchResult, build_config,
        config::MAX_CALLS_PER_ROUND,
        domains::{DomainFilters, DomainList},
        format_search_results, is_web_search_tool_type,
        provider::MAX_SEARCH_RESPONSE_BYTES,
        validate_search_query,
    },
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Step-local metadata carrying the configured response fan-out cap to the owner.
const MAX_CALLS_METADATA: &str = "responses.web_search_max_calls_per_round";

/// Step-local metadata carrying the configured per-query byte bound to the
/// stream filter, so it can bound a model-streamed item before dispatch runs.
const MAX_QUERY_METADATA: &str = "responses.web_search_max_query_bytes";

/// Country forwarded when the selected web-search tool omits `user_location` or
/// sets it to `null`, matching the hosted OpenAI default.
const DEFAULT_COUNTRY: &str = "US";

/// Include value that gates `action.sources` in the output item.
const INCLUDE_ACTION_SOURCES: &str = "web_search_call.action.sources";

/// Maximum entries accepted in one `filters.allowed_domains` or
/// `filters.blocked_domains` list.
///
/// Matches the hosted OpenAI limit per list and bounds the per-result matching
/// work a client can request. The protocol-neutral
/// [`crate::web_search::domains::DomainList`] itself accepts any length.
const MAX_DOMAINS_PER_LIST: usize = 100;

/// One client-declared web-search `filters` domain list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DomainField {
    /// `filters.allowed_domains`: only these hosts and their subdomains are permitted.
    Allowed,
    /// `filters.blocked_domains`: these hosts and their subdomains are never permitted.
    Blocked,
}

impl DomainField {
    /// The JSON member name, used in client-facing messages.
    const fn as_str(self) -> &'static str {
        match self {
            Self::Allowed => "allowed_domains",
            Self::Blocked => "blocked_domains",
        }
    }
}

/// The unparsed entries of one shape-checked `filters` domain list.
type DomainEntries<'a> = Option<&'a [Value]>;

/// Server-side hard cap on search queries dispatched in one continuation.
///
/// Bounds the number of (potentially paid) provider requests issued per
/// re-entry even when the client omits `max_tool_calls`. One
/// `web_search_call` may carry several queries, so this caps the
/// query fan-out rather than the number of tool calls. The tool-call allowance
/// is bounded separately by the client's `max_tool_calls` and by the configured
/// `max_calls_per_round`.
const MAX_WEB_SEARCH_QUERIES_PER_CONTINUATION: usize = 64;

/// Model-facing result for a malformed call without `action.query`.
const MISSING_QUERY_OUTPUT: &str = "Web search could not run because the query was missing.";

/// Model-facing result for a call whose query failed dispatch validation:
/// blank after trimming, or over the configured `max_query_bytes` bound.
///
/// Names the configured cap so the model can shorten its query on the next
/// round; the ceiling itself is [`crate::web_search::config::MAX_SEARCH_QUERY_BYTES`].
fn invalid_query_output(max_query_bytes: usize) -> String {
    format!("Web search could not run because the query was blank or exceeded {max_query_bytes} bytes.")
}

/// Model-facing result when the response-wide tool budget is exhausted.
const TOOL_LIMIT_OUTPUT: &str = "Web search was not executed because max_tool_calls was exhausted.";

/// Model-facing result for a call a budget left undispatched.
const NOT_PERFORMED_OUTPUT: &str = "Web search not performed.";

/// Model-facing result when the search service returned no results.
const NO_RESULTS_OUTPUT: &str = "No search results found.";

/// Model-facing result when the search service became unavailable before the call was completed.
const PARTIAL_UNAVAILABLE_OUTPUT: &str = "Web search was performed partially before search service became unavailable.";

/// Model-facing result when the call was clipped by the maximum query cap.
const PARTIAL_CLIPPED_OUTPUT: &str = "Web search was performed partially before reaching the maximum query cap.";

// -----------------------------------------------------------------------------
// WebSearchDispatchFilter
// -----------------------------------------------------------------------------

/// Web search filter for model-driven `web_search_call` dispatch.
///
/// Detects pending web search calls in the response phase and
/// executes them on re-entry via the `iterative_request_router`
/// agentic loop.
///
/// Each provider request is executed through the shared filtered-subrequest
/// executor, which enforces destination authority, DNS/SSRF, TLS/SNI, and
/// `Host` centrally. An optional `outbound_chain` runs operator-managed
/// cross-cutting filters (headers, credentials, logging) on the callout; when
/// omitted it defaults to an empty inline chain (pure passthrough), so the
/// central protections still apply.
///
/// A client's web-search `filters.allowed_domains` and `filters.blocked_domains`
/// are enforced by the proxy on every provider result, so a result outside the
/// allow-list (or under a blocked domain) never reaches the model or
/// `action.sources`. Malformed or unsupported `filters` are
/// rejected with HTTP 400 before the first inference round whenever the
/// request's `tool_choice` leaves a web-search tool eligible; a request that
/// forbids every hosted search with `"none"` is not validated because no search
/// can run. `filters` is accepted on every web-search tool type this filter
/// executes, including the `web_search_preview` variants whose pinned schema
/// does not declare it.
///
/// Domain handling matches hosted OpenAI where hosted documents it: each list
/// accepts up to 100 bare domains (no scheme), both match subdomains, and an
/// absent, null, or empty list restricts nothing. A wildcard entry such as
/// `*.example.org` (including percent-encoded spellings) and an entry with an
/// empty label are rejected rather than stored literally, and while either list
/// is active a result whose URL is not an absolute `http`/`https` URL with a
/// verifiable host is dropped. Hosted does not document how the two lists
/// combine; dispatch applies the allow-list and then removes blocked domains,
/// so a host matching both is blocked.
///
/// When a request declares more than one web-search tool, only the last one is
/// used, whatever its type and regardless of `tool_choice`. Its `user_location`,
/// `filters`, and `search_context_size` apply to every search in the request;
/// the same settings on earlier web-search tools are ignored. An earlier tool's
/// `allowed_domains` or `blocked_domains` therefore does not restrict results
/// when a later web-search tool declares different or no `filters`. An earlier
/// tool's `filters` must still be well formed (an object or null holding only
/// `allowed_domains` and `blocked_domains`, each an array of at most 100
/// strings or null), but its domain entries and `user_location` are not
/// checked. This matches observed hosted OpenAI behavior, which is
/// undocumented.
///
/// Only `user_location.country` is forwarded to the provider. An omitted or
/// `null` `user_location` forwards `US`, the hosted OpenAI default; a location
/// without a `country`, such as `{"type": "approximate"}`, forwards none.
/// Tavily accepts no location field, so it never receives a country.
///
/// # YAML
///
/// ```yaml
/// filter: openai_web_search_dispatch
/// provider: brave
/// api_key:
///   env_var: WEB_SEARCH_API_KEY
/// ```
///
/// # Full YAML
///
/// ```yaml
/// filter: openai_web_search_dispatch
/// provider: brave
/// api_key:
///   env_var: WEB_SEARCH_API_KEY
/// outbound_chain: web_search_outbound
/// default_context_size: medium
/// timeout_ms: 10000
/// max_calls_per_round: 32
/// max_query_bytes: 8192
/// ```
pub struct WebSearchDispatchFilter {
    /// Enables function lowering at the native outbound Responses boundary.
    native_tool_compat: bool,
    /// The search client for executing queries.
    search_client: SearchClient,
    /// Default search context size.
    default_context_size: SearchContextSize,
    /// Maximum calls accepted from one model response.
    max_calls_per_round: usize,
    /// Maximum UTF-8 bytes accepted for one dispatched search query. Defaults
    /// to the shared [`crate::web_search::config::MAX_SEARCH_QUERY_BYTES`] ceiling; admins may lower it.
    max_query_bytes: usize,
    /// Prebuilt outbound filter chain each provider request executes through.
    outbound: Arc<FilterPipeline>,
    /// Configured callout-credential slot id (non-secret). When set, each provider
    /// request uses the caller's per-user secret from this slot instead of the
    /// shared `api_key`; a missing/empty slot value fails the response closed.
    user_credential_slot: Option<String>,
    /// Retains the API key file watcher (for a `file`-sourced key) for the
    /// filter's lifetime so rotation keeps publishing; dropping it stops the
    /// watcher. `None` for `value`/`env_var` sources.
    _watch_handle: Option<crate::credential_source::WatchHandle>,
}

impl WebSearchDispatchFilter {
    /// Create a filter, binding its configured outbound chain through `ctx`.
    ///
    /// Uses an isolated [`SubRequestClient`] with a default pool size of 4.
    /// Prefer [`from_chain_binding_with_client`] when a shared client is
    /// available.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is invalid, the outbound
    /// chain cannot be bound, or the search client cannot be constructed.
    ///
    /// [`FilterError`]: praxis_filter::FilterError
    /// [`SubRequestClient`]: praxis_core::subrequest::SubRequestClient
    /// [`from_chain_binding_with_client`]: Self::from_chain_binding_with_client
    pub fn from_chain_binding(
        config: &serde_yaml::Value,
        ctx: &ChainBindingContext<'_>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let client = crate::subrequest::isolated_client(4);
        Self::build(config, client, ctx)
    }

    /// Create a filter using the shared [`SubRequestClient`], binding its
    /// configured outbound chain through `ctx`.
    ///
    /// The shared client inherits the server-level pool size and connection
    /// limits from the runtime configuration.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is invalid, the outbound
    /// chain cannot be bound, or the search client cannot be constructed.
    ///
    /// [`FilterError`]: praxis_filter::FilterError
    /// [`SubRequestClient`]: praxis_core::subrequest::SubRequestClient
    pub fn from_chain_binding_with_client(
        config: &serde_yaml::Value,
        client: crate::subrequest::SubRequestClient,
        ctx: &ChainBindingContext<'_>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        Self::build(config, client, ctx)
    }

    /// Shared constructor body: parse config, bind the outbound chain, and
    /// assemble the filter.
    ///
    /// The outbound chain is bound once here via
    /// [`ChainBindingContext::bind_chain`], so a chain that cannot be resolved
    /// or built fails the pipeline build rather than a request.
    fn build(
        config: &serde_yaml::Value,
        subrequest_client: crate::subrequest::SubRequestClient,
        ctx: &ChainBindingContext<'_>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: OpenAiWebSearchConfig = parse_filter_config("openai_web_search_dispatch", config)?;
        // Bind the operator-configured outbound chain before `into_shared`
        // consumes `cfg`. A `Named` reference resolves against the top-level
        // `filter_chains` map; an `Inline` reference embeds directly. The
        // executor seeds and re-pins `filter_ctx.upstream` from the
        // `StagedUpstream` the search client stages, so the chain needs no
        // upstream-selecting filter of its own.
        let outbound = Arc::new(ctx.bind_chain(&cfg.outbound_chain)?);
        Self::assemble(cfg, subrequest_client, outbound)
    }

    /// Validate the parsed config and assemble the filter around an
    /// already-bound outbound pipeline.
    fn assemble(
        cfg: OpenAiWebSearchConfig,
        subrequest_client: crate::subrequest::SubRequestClient,
        outbound: Arc<FilterPipeline>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        if cfg.max_calls_per_round == 0 || cfg.max_calls_per_round > MAX_CALLS_PER_ROUND {
            return Err(format!(
                "openai_web_search_dispatch: max_calls_per_round must be between 1 and {MAX_CALLS_PER_ROUND}"
            )
            .into());
        }
        let max_calls_per_round = cfg.max_calls_per_round;
        let native_tool_compat = cfg.native_tool_compat;
        let (validated, watch_handle) = build_config("openai_web_search_dispatch", &cfg.into_shared())?;
        let search_client = SearchClient::from_config("openai_web_search_dispatch", &validated, subrequest_client)?;
        Ok(Box::new(Self {
            native_tool_compat,
            search_client,
            default_context_size: validated.default_context_size,
            max_calls_per_round,
            max_query_bytes: validated.max_query_bytes,
            outbound,
            user_credential_slot: validated.user_credential,
            _watch_handle: watch_handle,
        }))
    }

    /// Test-only convenience constructor binding a minimal outbound chain.
    ///
    /// Production registers `openai_web_search_dispatch` as a chain-binding filter and
    /// supplies the operator-configured outbound chain (see
    /// [`from_chain_binding`](Self::from_chain_binding)); unit tests that only
    /// exercise dispatch logic bind a minimal builtin-only chain, since the
    /// [`FilteredSubrequestExecutor`] seeds the upstream from the search
    /// client's `StagedUpstream` and still enforces destination authority,
    /// DNS/SSRF, TLS/SNI, and `Host` centrally.
    ///
    /// [`FilteredSubrequestExecutor`]: praxis_filter::FilteredSubrequestExecutor
    #[cfg(test)]
    fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let client = crate::subrequest::isolated_client(4);
        Self::from_config_with_client(config, client)
    }

    /// Test-only convenience constructor (shared client, minimal outbound chain).
    ///
    /// See [`from_config`](Self::from_config).
    #[cfg(test)]
    fn from_config_with_client(
        config: &serde_yaml::Value,
        client: crate::subrequest::SubRequestClient,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        // `outbound_chain` is optional, so fixtures that omit it parse via the
        // default. Bind a minimal builtin-only pipeline for tests (the executor
        // still enforces SSRF/TLS/Host regardless of chain contents); private
        // upstreams are permitted so tests can dial loopback mocks.
        let cfg: OpenAiWebSearchConfig = parse_filter_config("openai_web_search_dispatch", config)?;
        let outbound = crate::web_search::test_outbound_pipeline()?;
        Self::assemble(cfg, client, Arc::new(outbound))
    }

    /// Execute a single web search call and append its outcome to state.
    ///
    /// A provider failure never rejects the Response. The model instead
    /// receives a truthful `failed` `web_search_call` plus a bounded failure
    /// message — bridged as a backend-valid `function_call`/`function_call_output`
    /// pair — so the agentic loop can continue. Uses the batch-resolved caller
    /// identity for provider credential staging and owner attribution.
    ///
    /// The call's identities carry its position within the pending queue, which
    /// keeps the synthetic bridge `call_id` unique even when the hosted source
    /// ids collide or are absent (issue #808).
    ///
    /// Returns how many queries were dispatched.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "threads identity and retained response admission through one search"
    )]
    async fn execute_single_search(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        prepared: PreparedCall<'_>,
        context_size: SearchContextSize,
        scope: SearchScope<'_>,
        identity: &CalloutIdentity,
        query_cap: usize,
    ) -> usize {
        // `admit_call` only passes dispatchable calls through, so the
        // incomplete branch is unreachable by construction; fail closed if
        // that invariant is ever violated.
        let PreparedCall::Dispatchable { ids, queries, action } = prepared else {
            warn!("web_search_call reached dispatch without a validated query; skipping");
            return 0;
        };
        let mut results = Vec::new();
        let mut dispatched = 0_usize;
        let mut successful = 0_usize;
        for query in queries.iter().take(query_cap) {
            let Some(response_limit) = web_search_response_limit(ctx, query, &results) else {
                record_web_search_budget_failure(ctx);
                return dispatched;
            };
            if response_limit < br#"{"results":[]}"#.len() {
                record_web_search_budget_failure(ctx);
                return dispatched;
            }
            dispatched = dispatched.saturating_add(1);
            // Capture the originating client's attributes and current outbound depth
            // so the callout's outbound chain sees the real caller and the executor
            // continues this request's depth accounting instead of resetting to zero.
            let callout = CalloutContext::from_filter_context(ctx);
            match self
                .search_client
                .search_with_response_limit(
                    &self.outbound,
                    callout,
                    query,
                    Some(context_size),
                    scope.country,
                    identity,
                    response_limit,
                )
                .await
            {
                SearchOutcome::Results(mut query_results) => {
                    // Providers cannot be trusted to honor a domain restriction, so
                    // enforce it here before a result reaches the model or the
                    // public `action.sources` (issue #1768).
                    query_results.retain(|result| scope.domain_filters.permits_url(&result.url));
                    results.append(&mut query_results);
                },
                SearchOutcome::RetainedLimitExceeded => {
                    record_web_search_budget_failure(ctx);
                    return dispatched;
                },
                SearchOutcome::Failed => {
                    warn!(
                        call_id = ids.public,
                        "web search provider failed; continuing with a failed tool result"
                    );
                    let (status, notice) = status_and_notice(successful, queries.len(), query_cap);
                    append_search_turn(ctx, &ids, status, action, results, notice);
                    return dispatched;
                },
            }
            successful = successful.saturating_add(1);
        }
        let (status, notice) = status_and_notice(successful, queries.len(), query_cap);
        append_search_turn(ctx, &ids, status, action, results, notice);
        dispatched
    }

    /// Fail closed with a 401 when the initial request declares an eligible hosted
    /// web-search tool but the required per-user credential is absent, before the
    /// first inference round runs.
    ///
    /// The re-entry check in [`Self::resolve_batch_identity`] runs only after the
    /// model emits a `web_search` call; under terminal streaming that is after HTTP
    /// 200 has committed — too late to fail closed, and it leaks the first round's
    /// output. This round-0 preflight closes that gap for both streaming and
    /// buffered transports. The identity is re-derived at re-entry from the same
    /// context, so this only proves presence and discards its result.
    fn preflight_managed_credential(&self, ctx: &HttpFilterContext<'_>) -> Result<(), Rejection> {
        match stage_callout_identity(ctx, self.user_credential_slot.as_deref()) {
            Ok(_identity) => Ok(()),
            Err(CalloutContextMissing::Credential { slot }) => Err(responses_error_rejection(
                401,
                MISSING_CALLOUT_CONTEXT,
                &format!("web search requires the '{slot}' per-user credential, which was not provided"),
            )),
        }
    }

    /// Fail closed with a 400 when the initial request's web-search `user_location`
    /// carries fields the configured provider cannot honor.
    ///
    /// The canonical web-search state preserves every `user_location` member, but
    /// the dispatcher forwards only a supported ISO `country` to the provider
    /// (issue #1548). Rather than silently drop `city`/`region`/`timezone` — or a
    /// `country` a provider cannot map from an ISO code — this rejects the request
    /// explicitly so a location-sensitive search never runs with location
    /// semantics the caller did not actually get.
    ///
    /// Only the selected (last) web-search tool is checked; the others are
    /// ignored, as on hosted OpenAI. See [`selected_web_search_tool`].
    fn preflight_location_support(&self, state: &ResponsesState) -> Result<(), Rejection> {
        if let Some(user_location) = selected_web_search_tool(state).and_then(|tool| tool.get("user_location")) {
            self.reject_unsupported_location_fields(user_location)?;
        }
        if let Some(country) = web_search_country_from_state(state) {
            self.reject_unrepresentable_country(country)?;
        }
        Ok(())
    }

    /// Reject `user_location` fields the configured provider cannot honor at all
    /// (e.g. `city`/`region`/`timezone`, or `country` for Tavily).
    fn reject_unsupported_location_fields(&self, user_location: &Value) -> Result<(), Rejection> {
        let unsupported = self.search_client.unsupported_location_fields(user_location);
        if unsupported.is_empty() {
            return Ok(());
        }
        let message = format!(
            "web search provider '{provider}' cannot honor user_location field(s): {fields}. \
             Remove them or omit user_location.",
            provider = self.search_client.provider_name(),
            fields = unsupported.join(", "),
        );
        Err(responses_error_rejection_with_code(
            400,
            "invalid_request_error",
            "unsupported_parameter",
            &message,
        ))
    }

    /// Reject a supported `country` the provider cannot represent in its forwarding
    /// channel (e.g. Brave's `X-Loc-Country` header rejects control characters, and
    /// You.com's JSON enum requires a well-formed ISO alpha-2 code), rather than
    /// letting the dispatcher silently drop it and search without the caller's
    /// location (issue #1548).
    fn reject_unrepresentable_country(&self, country: &str) -> Result<(), Rejection> {
        if self.search_client.country_is_representable(country) {
            return Ok(());
        }
        let message = format!(
            "web search provider '{provider}' cannot represent the user_location.country value; \
             it must be a plain ISO 3166-1 alpha-2 code with no control characters.",
            provider = self.search_client.provider_name(),
        );
        Err(responses_error_rejection_with_code(
            400,
            "invalid_request_error",
            "invalid_value",
            &message,
        ))
    }

    /// Resolve the caller's identity once for the whole batch, recording a fail-closed
    /// 401 security failure and returning `None` when a required per-user credential is absent.
    fn resolve_batch_identity(&self, ctx: &mut HttpFilterContext<'_>) -> Option<CalloutIdentity> {
        match stage_callout_identity(ctx, self.user_credential_slot.as_deref()) {
            Ok(identity) => Some(identity),
            Err(CalloutContextMissing::Credential { slot }) => {
                if let Some(state) = ctx.extensions.get_mut::<ResponsesState>() {
                    state.record_security_failure(DispatchFailure {
                        status: 401,
                        code: MISSING_CALLOUT_CONTEXT,
                        message: format!(
                            "web search requires the '{slot}' per-user credential, which was not provided"
                        ),
                    });
                }
                None
            },
        }
    }

    /// Update cumulative execution count and clear the pending queue after dispatch.
    fn finalize_pending_searches(ctx: &mut HttpFilterContext<'_>, dispatched: usize) {
        if let Some(state) = ctx.extensions.get_mut::<ResponsesState>() {
            state.web_search_calls_executed = state
                .web_search_calls_executed
                .saturating_add(u32::try_from(dispatched).unwrap_or(u32::MAX));
            state.web_search_calls.clear();
        }
    }

    /// Execute admitted web search `calls` within the batch budgets, then
    /// update the cumulative execution count and clear the pending queue.
    ///
    /// [`admit_call`] resolves every call the batch budgets exclude, so only
    /// admitted calls reach the provider here. A call that gets only part of
    /// its queries is dispatched and reported as failed with the results it
    /// obtained. Returns whether any call was rejected by the response-wide
    /// ordered admission pass, which forces local completion without another
    /// model round.
    #[expect(
        clippy::too_many_lines,
        reason = "one ordered pass preserves tool admission and terminal budget failure"
    )]
    async fn execute_pending_searches(&self, ctx: &mut HttpFilterContext<'_>, batch: PendingSearchBatch<'_>) -> bool {
        // A missing per-user credential recorded a write-once security failure in
        // `resolve_batch_identity`. The agentic loop consults `security_failure.take()`
        // before any pending-queue logic, so it 401s before this queue is read again;
        // leaving `web_search_calls` un-cleared here is intentional, not a leak.
        let Some(identity) = self.resolve_batch_identity(ctx) else {
            return false;
        };
        let mut calls_dispatched = 0_usize;
        let mut queries_dispatched = 0_usize;
        let mut tool_limit_exceeded = false;
        for prepared in batch.calls {
            if ctx
                .extensions
                .get::<ResponsesState>()
                .is_some_and(|state| state.dispatch_failure.is_some())
            {
                break;
            }
            let rejected = rejected(batch.admissions, prepared.index());
            tool_limit_exceeded |= rejected;
            let query_cap = batch.query_budget.saturating_sub(queries_dispatched);
            let over_budget = calls_dispatched >= batch.call_budget || query_cap == 0;
            let Some(prepared) = admit_call(ctx, prepared, rejected, over_budget, self.max_query_bytes) else {
                continue;
            };
            let dispatched = self
                .execute_single_search(ctx, prepared, batch.context_size, batch.scope, &identity, query_cap)
                .await;
            if dispatched > 0 {
                calls_dispatched = calls_dispatched.saturating_add(1);
                queries_dispatched = queries_dispatched.saturating_add(dispatched);
            }
        }

        Self::finalize_pending_searches(ctx, calls_dispatched);
        tool_limit_exceeded
    }
}

#[async_trait]
impl HttpFilter for WebSearchDispatchFilter {
    fn name(&self) -> &'static str {
        "openai_web_search_dispatch"
    }

    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        if let Some(pipeline) = Arc::get_mut(&mut self.outbound) {
            visitor(pipeline);
        } else {
            debug_assert!(
                false,
                "openai_web_search_dispatch outbound pipeline must be uniquely owned during configuration"
            );
        }
    }

    fn referenced_files(&self) -> Vec<std::path::PathBuf> {
        self.outbound.referenced_files()
    }

    fn apply_insecure_options(&self, options: &praxis_core::config::InsecureOptions) {
        self.outbound.apply_insecure_options(options);
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        // Buffer up to the absolute JSON ceiling; the pipeline's body_limits
        // governs the real raw-request cap (merged across sibling filters and
        // clamped to the transport ceiling by praxis core).
        BodyMode::StreamBuffer {
            max_bytes: Some(MAX_JSON_BODY_BYTES),
        }
    }

    fn response_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    }

    fn response_body_mode(&self) -> BodyMode {
        BodyMode::Stream
    }

    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "budgeted dispatch and local terminal response form one lifecycle"
    )]
    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        _body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }
        ctx.record_ai_metadata(MAX_CALLS_METADATA, self.max_calls_per_round.to_string());
        ctx.record_ai_metadata(MAX_QUERY_METADATA, self.max_query_bytes.to_string());

        if self.native_tool_compat
            && let Some(state) = ctx.extensions.get_mut::<ResponsesState>()
        {
            if state
                .tools
                .iter()
                .any(|tool| tool["type"] == "function" && tool["name"] == "web_search")
                && has_hosted_web_search(state)
            {
                return Ok(FilterAction::Reject(responses_error_rejection(
                    400,
                    "invalid_request_error",
                    "function name web_search conflicts with hosted search",
                )));
            }
            ctx.extensions.insert(NativeWebSearchCompatibility);
        }
        let Some(state) = ctx.extensions.get::<ResponsesState>() else {
            return Ok(FilterAction::Continue);
        };

        // Round-0 location and domain-filter preflight. The canonical web-search
        // state preserves the full `user_location` and `filters`, but the dispatcher
        // only forwards a supported ISO `country` and enforces `allowed_domains`
        // and `blocked_domains`. Reject anything else explicitly rather than
        // silently changing search semantics by dropping constraints dispatch
        // cannot honor (issues #1548, #1768).
        if is_initial_request(ctx)
            && request_declares_eligible_web_search(state)
            && let Err(rejection) = self
                .preflight_location_support(state)
                .and_then(|()| preflight_domain_filters(state))
        {
            return Ok(FilterAction::Reject(rejection));
        }

        // Round-0 credential preflight. When the initial request declares a hosted
        // web-search tool that could run under the effective `tool_choice` and a
        // per-user credential slot is configured, resolve it now so a missing
        // credential fails closed BEFORE any inference round runs — the re-entry
        // check would otherwise fire only after streaming has committed HTTP 200.
        if self.user_credential_slot.is_some()
            && is_initial_request(ctx)
            && request_declares_eligible_web_search(state)
            && let Err(rejection) = self.preflight_managed_credential(ctx)
        {
            return Ok(FilterAction::Reject(rejection));
        }

        let selected = state.selected_web_search_outputs();
        if selected.is_empty() {
            return Ok(FilterAction::Continue);
        }

        let admissions = state.max_tool_calls.map(|_| {
            // The borrowed projection is needed only for synchronous admission;
            // release it before constructing the asynchronous dispatch future.
            let values: Vec<_> = selected.iter().map(|(_, item)| *item).collect();
            current_round_tool_call_admissions(state, &values)
        });
        let context_size = ctx
            .filter_metadata
            .get("tool_parse.search_context_size")
            .or_else(|| web_search_context_size_from_state(state))
            .map_or(self.default_context_size, SearchContextSize::from_str_or_default);

        // Capture the supported ISO country code (owned) while the shared immutable
        // borrow is still live; threading it through the batch after `mem::take`
        // takes a mutable borrow of state would otherwise conflict. The code is a
        // short alpha-2 string, so this owns the minimum needed across the boundary.
        let country: Option<String> = web_search_country_from_state(state).map(str::to_owned);
        // Own the domain filters for the same reason. The round-0 preflight
        // already rejected an unenforceable filter; should one still reach
        // re-entry, fail closed by permitting no result rather than dropping it.
        let domain_filters = web_search_domain_filters_from_state(state).unwrap_or(DomainFilters::DenyAll);

        // Only the ID and action fields need an async local owner while the
        // canonical full items stay in accumulated_output.
        let call_budget = remaining_web_search_budget(state);
        let projection_charge = selected.iter().try_fold(0_usize, |used, (_, item)| {
            let id = item.get("id").and_then(Value::as_str).map_or(0, str::len);
            let action = item
                .get("action")
                .map_or(Some(0), |value| bounded_json_size(value, usize::MAX).ok().flatten())?;
            used.checked_add(id.checked_add(action)?.checked_mul(16)?.checked_add(1_024)?)
        });
        if state.simple_budget.is_some()
            && projection_charge
                .zip(state.simple_budget.and_then(SimpleBudget::remaining_bytes))
                .is_none_or(|(charge, remaining)| charge > remaining)
        {
            record_web_search_budget_failure(ctx);
            return Ok(FilterAction::Continue);
        }
        let calls: Vec<(usize, Value)> = selected
            .into_iter()
            .map(|(output_index, item)| {
                let mut projection = serde_json::Map::new();
                if let Some(id) = item.get("id") {
                    projection.insert("id".to_owned(), id.clone());
                }
                if let Some(action) = item.get("action") {
                    projection.insert("action".to_owned(), action.clone());
                }
                (output_index, Value::Object(projection))
            })
            .collect();
        if let Some(state) = ctx.extensions.get_mut::<ResponsesState>() {
            if let Some(budget) = state.simple_budget.as_mut()
                && !budget.reserve_additional_input(projection_charge.unwrap_or(usize::MAX))
            {
                record_web_search_budget_failure(ctx);
                return Ok(FilterAction::Continue);
            }
            state.web_search_calls.clear();
        }

        // Parse each pending action once here; every dispatch branch below
        // reuses the same parse instead of re-reading the raw call.
        let prepared = prepare_calls(&calls, self.max_query_bytes);

        let execute_count = admissions.as_ref().map_or(prepared.len(), |values| {
            values.iter().filter(|admitted| **admitted).count()
        });
        let rejected_count = prepared.len().saturating_sub(execute_count);
        debug!(
            count = execute_count,
            rejected = rejected_count,
            "executing pending web search calls"
        );

        let tool_limit_exceeded = self
            .execute_pending_searches(
                ctx,
                PendingSearchBatch {
                    calls: prepared,
                    admissions: admissions.as_deref(),
                    call_budget,
                    query_budget: MAX_WEB_SEARCH_QUERIES_PER_CONTINUATION,
                    context_size,
                    scope: SearchScope {
                        country: country.as_deref(),
                        domain_filters: &domain_filters,
                    },
                },
            )
            .await;
        drop(calls);
        if let Some(state) = ctx.extensions.get_mut::<ResponsesState>()
            && let Some(budget) = state.simple_budget.as_mut()
            && !budget.settle_additional_input(projection_charge.unwrap_or_default(), 0)
        {
            record_web_search_budget_failure(ctx);
        }
        if tool_limit_exceeded && let Some(state) = ctx.extensions.get_mut::<ResponsesState>() {
            state.deferred_tool_limit_completion = true;
        }
        Ok(FilterAction::Continue)
    }
}

/// Return the response fan-out cap this dispatcher published for the owner.
#[cfg(feature = "openai-agentic-loop")]
pub(crate) fn configured_max_calls_per_round(ctx: &HttpFilterContext<'_>) -> Option<usize> {
    ctx.filter_metadata.get(MAX_CALLS_METADATA)?.parse().ok()
}

/// Replace the action of a model-streamed `web_search_call` that can never
/// dispatch with the bounded placeholder its final item will carry.
///
/// The model announces a call in `output_item.added` before this dispatcher
/// validates it, so without this a body-sized query would reach a streaming
/// client ahead of the bounded replacement item (issue #1145). An action that
/// carries no `query`/`queries` yet (a normal in-progress opening) is left
/// untouched. A no-op unless this dispatcher published its query bound for the
/// request.
pub(crate) fn bound_streamed_search_action(ctx: &HttpFilterContext<'_>, item: &mut Value) {
    if item.get("type").and_then(Value::as_str) != Some("web_search_call") {
        return;
    }
    let Some(max_query_bytes) = ctx
        .filter_metadata
        .get(MAX_QUERY_METADATA)
        .and_then(|value| value.parse::<usize>().ok())
    else {
        return;
    };
    let Some(action) = item.get("action") else {
        return;
    };
    if action.get("query").is_none() && action.get("queries").is_none() {
        return;
    }
    let call_id = item.get("id").and_then(Value::as_str).unwrap_or("ws_unknown");
    if matches!(
        parse_search_request(item, call_id, 0, 0, max_query_bytes),
        PreparedCall::Dispatchable { .. }
    ) {
        return;
    }
    if let Some(object) = item.as_object_mut() {
        object.insert("action".to_owned(), invalid_search_action());
    }
}

/// Bounded placeholder action carried by a call that dispatched nothing, so a
/// potentially body-sized query is never echoed into public output.
fn invalid_search_action() -> Value {
    serde_json::json!({"type": "search", "query": ""})
}

/// Whether this is the initial client request (model round 0), not an IRR re-entry.
///
/// The credential preflight applies only to the fresh request: on re-entry the
/// pending-queue path already resolves and fail-closes the credential.
fn is_initial_request(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.extensions
        .get::<IterationState>()
        .is_none_or(|state| state.iteration() == 0)
}

/// Whether the initial request declares a hosted web-search tool that could run
/// at any point this turn, so the round-0 location and credential preflights apply.
fn request_declares_eligible_web_search(state: &ResponsesState) -> bool {
    let declares = state.tools.iter().any(|tool| {
        tool.get("type")
            .and_then(Value::as_str)
            .is_some_and(is_web_search_tool_type)
    });
    declares && {
        // Build the MCP-name test once per request; the predicates below reuse it
        // to recognize a resolved MCP tool that was rewritten to a plain `function`.
        let is_mcp_function = mcp_function_membership(&state.mcp_tool_map);
        // A `tool_choice`/`allowed_tools` entry is a short *selector*; the `execution`
        // mode that decides whether a `tool_search` drives a continuation lives on the
        // matching *declaration* in `state.tools`, so resolve it there once (#1548).
        let server_tool_search = declares_server_executed_tool_search(&state.tools);
        tool_choice_permits_web_search(&state.tool_choice, &is_mcp_function, server_tool_search)
    }
}

/// Whether `state.tools` declares a server-executed `tool_search`. Its hosted
/// discovery drives an agentic continuation that reopens web search, whereas a
/// client-executed one (the default) returns to the API client. A `tool_choice`
/// selector only names the tool by type, so the authoritative `execution` mode must
/// be read from the declaration here rather than from the selector (issue #1548).
fn declares_server_executed_tool_search(tools: &[Value]) -> bool {
    tools.iter().any(|tool| {
        tool.get("type").and_then(Value::as_str) == Some("tool_search") && !tool_search_is_client_executed(tool)
    })
}

/// Whether a hosted tool `type` string names a tool whose server-side dispatch
/// drives an agentic continuation.
///
/// When one of these runs, `openai_agentic_loop::prepare_iteration` resets
/// `tool_choice` to `"auto"` for the next model round while retaining the declared
/// `tools`. So permitting any continuation-driving tool makes a declared
/// web-search tool reachable on a later round regardless of the *initial*
/// `tool_choice` — the round-0 preflight must treat it as eligible (issue #1548).
///
/// `tool_search` is deliberately absent here: it drives a continuation only when
/// server-executed (hosted MCP connector discovery), and its `execution` mode lives
/// on the *declaration* in `state.tools` — not on the `tool_choice` selector that
/// names it — so [`declares_server_executed_tool_search`] resolves it, threaded into
/// [`tool_entry_drives_web_search_continuation`]. A client `function` never drives a
/// server continuation (its result returns to the client), so permitting only client
/// functions leaves web search unreachable.
fn tool_type_drives_web_search_continuation(tool_type: &str) -> bool {
    is_web_search_tool_type(tool_type) || matches!(tool_type, "file_search" | "mcp")
}

/// Whether one tool or forced-`tool_choice` selector keeps a declared web-search
/// tool reachable this turn.
///
/// Recognizes the continuation-driving hosted tool *types* directly (see
/// [`tool_type_drives_web_search_continuation`]); a `tool_search` only when the
/// request declares a server-executed one (`server_tool_search`, resolved from
/// `state.tools` because the selector carries no `execution`); and, additionally, a
/// `function` entry that is actually a resolved MCP tool. `openai_mcp_connector`
/// rewrites every MCP selector to a plain `{"type":"function","name":"<label>__<tool>"}`
/// and overwrites `ResponsesState.tools`/`tool_choice`, erasing the `"mcp"` type;
/// `mcp_tool_map` is the only surviving provenance. Such a function still drives an
/// MCP continuation that re-opens `tool_choice`, so web search stays reachable
/// (issue #1548). A malformed entry with no `type` is conservatively eligible.
fn tool_entry_drives_web_search_continuation(
    tool: &Value,
    is_mcp_function: &impl Fn(&str) -> bool,
    server_tool_search: bool,
) -> bool {
    let Some(tool_type) = tool.get("type").and_then(Value::as_str) else {
        return true;
    };
    // A `tool_search` selector names the tool by type only; whether it drives a
    // continuation depends on the declaration's `execution` mode, pre-resolved into
    // `server_tool_search`. A client-executed tool search (the default) returns its
    // call to the API client without an IRR round (issue #1548).
    if tool_type == "tool_search" {
        return server_tool_search;
    }
    if tool_type_drives_web_search_continuation(tool_type) {
        return true;
    }
    // A resolved MCP tool reads as a plain `function`; recover its provenance by name.
    match tool.get("name").and_then(Value::as_str) {
        Some(name) if tool_type == "function" => is_mcp_function(name),
        _ => false,
    }
}

/// Whether a `tool_search` *declaration* is client-executed — the default. A client
/// tool search returns its call to the API client without driving a server-side
/// discovery round, so it cannot make a declared web-search tool reachable this
/// response (issue #1548). Mirrors `openai_client_tool_compat::tool_search_is_client`:
/// `execution` absent or `"client"` is client; `"server"` (or any other value) is
/// server-executed and conservatively treated as continuation-driving.
fn tool_search_is_client_executed(tool: &Value) -> bool {
    matches!(tool.get("execution").and_then(Value::as_str), None | Some("client"))
}

/// A reusable test for whether an outbound `function` name belongs to a resolved
/// MCP tool, built once per request from `mcp_tool_map` (issue #1548).
#[cfg(feature = "openai-mcp-tools")]
fn mcp_function_membership(
    mcp_tool_map: &std::collections::HashMap<(String, String), Value>,
) -> impl Fn(&str) -> bool + '_ {
    let index = crate::mcp_core::naming::McpToolIndex::new(mcp_tool_map);
    move |name: &str| index.contains(name)
}

/// Without MCP tool support no `function` can be MCP-owned, so none is ever treated
/// as continuation-driving.
#[cfg(not(feature = "openai-mcp-tools"))]
fn mcp_function_membership(
    _mcp_tool_map: &std::collections::HashMap<(String, String), Value>,
) -> impl Fn(&str) -> bool {
    |_name: &str| false
}

/// Whether `tool_choice` leaves a hosted web-search tool eligible to run this turn.
///
/// `"none"` forbids all tools; an object forcing a single client `function` also
/// excludes it. An object forcing a web-search tool — or any other hosted tool, or
/// a resolved MCP `function`, whose continuation re-opens `tool_choice` (see
/// [`tool_entry_drives_web_search_continuation`]) — keeps it eligible. An
/// `allowed_tools` object constrains the callable set, so web search is eligible
/// only when its `tools` list names web search or another continuation-driving
/// tool (a list that allows only a client function excludes it). Every other
/// shape — `"auto"`, `"required"`, or an absent/unknown choice — keeps web search
/// eligible. Being conservatively eligible is safe: the re-entry check still fails
/// closed if the callout runs.
fn tool_choice_permits_web_search(
    tool_choice: &Value,
    is_mcp_function: &impl Fn(&str) -> bool,
    server_tool_search: bool,
) -> bool {
    match tool_choice {
        Value::String(keyword) => keyword != "none",
        Value::Object(choice) => match choice.get("type").and_then(Value::as_str) {
            Some("allowed_tools") => allowed_tools_permit_web_search(choice, is_mcp_function, server_tool_search),
            None => true,
            Some(_) => tool_entry_drives_web_search_continuation(tool_choice, is_mcp_function, server_tool_search),
        },
        _ => true,
    }
}

/// Whether an `allowed_tools` choice leaves web search reachable via its list.
///
/// The `tools` array constrains which tools the model may call. Web search is
/// reachable when the list names web search directly or any other
/// continuation-driving tool (`file_search`, `mcp`, a server-executed `tool_search`,
/// or a resolved MCP `function`), because that tool's continuation resets
/// `tool_choice` to `"auto"` and re-admits the retained web-search tool (issue
/// #1548). A list naming only client functions, or only a client-executed
/// `tool_search`, leaves it unreachable. A missing or malformed `tools` field is
/// treated as conservatively reachable — the re-entry check still fails closed if a
/// callout actually runs.
fn allowed_tools_permit_web_search(
    choice: &serde_json::Map<String, Value>,
    is_mcp_function: &impl Fn(&str) -> bool,
    server_tool_search: bool,
) -> bool {
    match choice.get("tools").and_then(Value::as_array) {
        Some(tools) => tools
            .iter()
            .any(|tool| tool_entry_drives_web_search_continuation(tool, is_mcp_function, server_tool_search)),
        None => true,
    }
}

/// Borrowed inputs for one request-side web-search dispatch batch.
struct PendingSearchBatch<'a> {
    /// Calls retained from the current model round, parsed once.
    calls: Vec<PreparedCall<'a>>,
    /// Ordered response-wide budget decisions, when the client set a limit.
    admissions: Option<&'a [bool]>,
    /// Remaining built-in tool calls allowed by the client's `max_tool_calls`.
    call_budget: usize,
    /// Remaining provider requests (queries) allowed by the server-side fan-out cap.
    query_budget: usize,
    /// Search result size requested for this response.
    context_size: SearchContextSize,
    /// Request-wide constraints applied to every search in the batch.
    scope: SearchScope<'a>,
}

/// Request-wide constraints the client declared on its web-search tools.
#[derive(Clone, Copy)]
struct SearchScope<'a> {
    /// Supported ISO country code forwarded to the provider, when the request's
    /// `user_location` set one (issue #1548). `None` leaves location unset.
    country: Option<&'a str>,
    /// Domain filters enforced on every provider result (issue #1768).
    /// [`DomainFilters::Unrestricted`] permits every result.
    domain_filters: &'a DomainFilters,
}

/// Public and bridge identifiers for one appended web-search result.
///
/// `public` is the hosted, client-facing `web_search_call.id` retained on the
/// public output item. `bridge` is the bounded, deterministic id used for the
/// backend-valid `function_call`/`function_call_output` pair, since the raw
/// hosted id can exceed the `OpenResponses` 64-character `call_id` limit (issue
/// #808).
///
/// Owned by the [`PreparedCall`] it identifies, so both derive from one parse.
struct SearchCallIds<'a> {
    /// Client-facing `web_search_call.id` for the public output item.
    public: &'a str,
    /// Bounded, backend-valid id for the synthetic bridge pair.
    bridge: String,
    /// Position within the current model round.
    index: usize,
    /// Absolute position of the selected canonical public item.
    output_index: usize,
}

impl<'a> SearchCallIds<'a> {
    /// Derive the bounded bridge ID for one provider-facing ID and round position.
    fn new(public: &'a str, queries: &[&str], index: usize, output_index: usize) -> Self {
        Self {
            public,
            bridge: bridge_call_id(public, queries, index),
            index,
            output_index,
        }
    }
}

/// One pending call, with its hosted action parsed once for the whole batch.
///
/// The two states are exclusive by construction: a dispatchable call carries
/// its validated queries and canonical action, while an incomplete call
/// carries only the bounded reason it can never dispatch, so a reason can
/// never be combined with queries the batch would dispatch (see
/// `docs/developing/type-design.md`).
enum PreparedCall<'a> {
    /// A call with at least one validated query, ready for the provider.
    Dispatchable {
        /// Identities derived from this call's id, queries, and round position.
        ids: SearchCallIds<'a>,
        /// Queries in provider-supplied order, each trimmed and bounded by the
        /// configured `max_query_bytes`.
        queries: Vec<&'a str>,
        /// Canonical client-visible search action.
        action: Value,
    },
    /// A call that can never dispatch, carrying why.
    Incomplete {
        /// Identities derived from this call's id and round position.
        ids: SearchCallIds<'a>,
        /// Bounded reason the call dispatched nothing.
        reason: IncompleteReason,
    },
}

/// Why a pending call can never dispatch.
enum IncompleteReason {
    /// `action.query`/`action.queries` was missing or structurally malformed.
    MissingQuery,
    /// A query failed dispatch validation: blank after trimming, or over the
    /// configured `max_query_bytes` bound.
    InvalidQuery,
}

impl IncompleteReason {
    /// Bounded model-facing output explaining why the call dispatched nothing.
    ///
    /// The invalid-query text names the configured cap so the model can
    /// shorten its query on the next round.
    fn output(self, max_query_bytes: usize) -> std::borrow::Cow<'static, str> {
        match self {
            Self::MissingQuery => std::borrow::Cow::Borrowed(MISSING_QUERY_OUTPUT),
            Self::InvalidQuery => std::borrow::Cow::Owned(invalid_query_output(max_query_bytes)),
        }
    }
}

impl<'a> PreparedCall<'a> {
    /// Position within the current model round, regardless of dispatchability.
    fn index(&self) -> usize {
        match self {
            Self::Dispatchable { ids, .. } | Self::Incomplete { ids, .. } => ids.index,
        }
    }

    /// Pair a parsed action with the identities its queries and position derive.
    fn dispatchable(call_id: &'a str, index: usize, output_index: usize, queries: Vec<&'a str>, action: Value) -> Self {
        Self::Dispatchable {
            ids: SearchCallIds::new(call_id, &queries, index, output_index),
            queries,
            action,
        }
    }

    /// Placeholder for a call carrying no usable `action.queries` or `action.query`.
    fn malformed(call_id: &'a str, index: usize, output_index: usize) -> Self {
        Self::incomplete(call_id, index, output_index, IncompleteReason::MissingQuery)
    }

    /// Placeholder for a call whose query failed dispatch validation.
    fn invalid(call_id: &'a str, index: usize, output_index: usize) -> Self {
        Self::incomplete(call_id, index, output_index, IncompleteReason::InvalidQuery)
    }

    /// Placeholder for a call that dispatches nothing, surfacing `reason` as
    /// its bounded model-facing failure.
    fn incomplete(call_id: &'a str, index: usize, output_index: usize, reason: IncompleteReason) -> Self {
        Self::Incomplete {
            ids: SearchCallIds::new(call_id, &[], index, output_index),
            reason,
        }
    }
}

/// Parse each pending call once, preserving pending-queue order.
fn prepare_calls(calls: &[(usize, Value)], max_query_bytes: usize) -> Vec<PreparedCall<'_>> {
    calls
        .iter()
        .enumerate()
        .map(|(index, (output_index, call))| {
            let call_id = call.get("id").and_then(Value::as_str).unwrap_or("ws_unknown");
            parse_search_request(call, call_id, index, *output_index, max_query_bytes)
        })
        .collect()
}

/// Whether the response-wide ordered admission pass refused the call at
/// `index`. Absent admissions mean the client set no `max_tool_calls`.
fn rejected(admissions: Option<&[bool]>, index: usize) -> bool {
    admissions
        .and_then(|values| values.get(index))
        .is_some_and(|admitted| !admitted)
}

/// Decide whether one pending call may reach the provider, appending its
/// terminal turn when it may not.
///
/// A call without a dispatchable query — missing, or invalid per the shared
/// query policy — is surfaced as failed on every path, since neither
/// rejection nor a budget has anything to dispatch. A call `rejected` by
/// the response-wide ordered admission pass fails locally and forces completion
/// without another model round. An `over_budget` call — one that can spend
/// neither a tool-call unit nor a single provider request — is surfaced as
/// failed without reaching the provider.
fn admit_call<'a>(
    ctx: &mut HttpFilterContext<'_>,
    prepared: PreparedCall<'a>,
    rejected: bool,
    over_budget: bool,
    max_query_bytes: usize,
) -> Option<PreparedCall<'a>> {
    match prepared {
        PreparedCall::Incomplete { ids, reason } => {
            warn!(
                call_id = ids.public,
                "web_search_call has no dispatchable query (missing or invalid), skipping"
            );
            append_incomplete(ctx, &ids, &reason.output(max_query_bytes));
            None
        },
        PreparedCall::Dispatchable { .. } if !rejected && !over_budget => Some(prepared),
        PreparedCall::Dispatchable { ids, action, .. } => {
            let (status, notice) = if rejected {
                ("failed", TOOL_LIMIT_OUTPUT)
            } else {
                ("failed", NOT_PERFORMED_OUTPUT)
            };
            append_search_turn(ctx, &ids, status, action, Vec::new(), Some(notice));
            None
        },
    }
}

/// Resolve one dispatched call's terminal status and its model-facing notice.
fn status_and_notice(successful: usize, n_queries: usize, query_cap: usize) -> (&'static str, Option<&'static str>) {
    if successful == 0 {
        return ("failed", Some(SEARCH_UNAVAILABLE));
    }

    if successful < n_queries && successful < query_cap {
        return ("failed", Some(PARTIAL_UNAVAILABLE_OUTPUT));
    }

    if successful == query_cap && successful < n_queries {
        return ("failed", Some(PARTIAL_CLIPPED_OUTPUT));
    }

    ("completed", None)
}

/// The web-search tool declaration preflight and dispatch honor: the last one
/// in `tools`.
///
/// Hosted OpenAI keeps only the last web-search tool, whatever its type, and
/// ignores the others, including their `user_location`, `filters`, and
/// `search_context_size`. `tool_choice` does not change the selection.
fn selected_web_search_tool(state: &ResponsesState) -> Option<&Value> {
    web_search_tools(state).next_back()
}

/// Every web-search tool declaration in `tools`, in order.
fn web_search_tools(state: &ResponsesState) -> impl DoubleEndedIterator<Item = &Value> {
    state.tools.iter().filter(|tool| {
        tool.get("type")
            .and_then(Value::as_str)
            .is_some_and(is_web_search_tool_type)
    })
}

/// Recover per-request search context after IRR resets step-local metadata.
fn web_search_context_size_from_state(state: &ResponsesState) -> Option<&str> {
    selected_web_search_tool(state)?
        .get("search_context_size")
        .and_then(Value::as_str)
}

/// The ISO `country` code to forward, from the selected web-search tool.
///
/// An omitted or `null` `user_location` means [`DEFAULT_COUNTRY`], as on hosted
/// OpenAI. A location with a missing, null, or empty `country` (e.g.
/// `{"type": "approximate"}`) forwards no country. The round-0 preflight already
/// rejected a country the provider cannot honor.
fn web_search_country_from_state(state: &ResponsesState) -> Option<&str> {
    match selected_web_search_tool(state)?.get("user_location") {
        None | Some(Value::Null) => Some(DEFAULT_COUNTRY),
        Some(user_location) => user_location
            .get("country")
            .and_then(Value::as_str)
            .filter(|country| !country.is_empty()),
    }
}

/// Fail closed with a 400 when the initial request declares web-search `filters`
/// dispatch cannot enforce (issue #1768).
///
/// As on hosted OpenAI, every web-search tool's `filters` must be well formed,
/// but only the selected tool's domain entries are parsed.
fn preflight_domain_filters(state: &ResponsesState) -> Result<(), Rejection> {
    let mut tools = web_search_tools(state);
    let Some(selected) = tools.next_back() else {
        return Ok(());
    };
    for tool in tools {
        filter_domain_lists(tool)?;
    }
    tool_domain_filters(selected).map(drop)
}

/// Resolve the selected web-search tool's domain filters.
///
/// Filters on other web-search tools are ignored, as on hosted OpenAI.
fn web_search_domain_filters_from_state(state: &ResponsesState) -> Result<DomainFilters, Rejection> {
    selected_web_search_tool(state).map_or(Ok(DomainFilters::Unrestricted), tool_domain_filters)
}

/// Parse one web-search tool's `filters`, rejecting members dispatch cannot enforce.
///
/// Rejection messages never echo client-supplied keys or values.
fn tool_domain_filters(tool: &Value) -> Result<DomainFilters, Rejection> {
    let (allowed, blocked) = filter_domain_lists(tool)?;
    Ok(DomainFilters::new(
        domain_list(allowed, DomainField::Allowed)?,
        domain_list(blocked, DomainField::Blocked)?,
    ))
}

/// Check the shape of one web-search tool's `filters` and return its
/// `allowed_domains` and `blocked_domains` entries, unparsed.
///
/// `filters` must be an object or null with only those two members. Hosted
/// OpenAI enforces this shape on every web-search tool, including ignored ones.
fn filter_domain_lists(tool: &Value) -> Result<(DomainEntries<'_>, DomainEntries<'_>), Rejection> {
    let filters = match tool.get("filters") {
        None | Some(Value::Null) => return Ok((None, None)),
        Some(Value::Object(filters)) => filters,
        Some(_) => return Err(invalid_filters("web search filters must be an object or null.")),
    };
    if filters
        .keys()
        .any(|key| !matches!(key.as_str(), "allowed_domains" | "blocked_domains"))
    {
        return Err(responses_error_rejection_with_code(
            400,
            "invalid_request_error",
            "unsupported_parameter",
            "web search filters support only allowed_domains and blocked_domains.",
        ));
    }
    Ok((
        domain_entries(filters.get("allowed_domains"), DomainField::Allowed)?,
        domain_entries(filters.get("blocked_domains"), DomainField::Blocked)?,
    ))
}

/// Check one `filters` domain list is null or an array of at most
/// [`MAX_DOMAINS_PER_LIST`] strings, the hosted cap.
fn domain_entries(value: Option<&Value>, field: DomainField) -> Result<DomainEntries<'_>, Rejection> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(entries)) if entries.iter().all(Value::is_string) => {
            if entries.len() > MAX_DOMAINS_PER_LIST {
                return Err(invalid_filters(&format!(
                    "filters.{} accepts at most {MAX_DOMAINS_PER_LIST} domains.",
                    field.as_str()
                )));
            }
            Ok(Some(entries))
        },
        Some(_) => Err(invalid_filters(&format!(
            "filters.{} must be an array of strings or null.",
            field.as_str()
        ))),
    }
}

/// Parse one shape-checked `filters` domain list.
///
/// This adapter owns the client-facing message; the shared [`DomainList`] owns
/// host parsing and matching.
fn domain_list(entries: DomainEntries<'_>, field: DomainField) -> Result<Option<DomainList>, Rejection> {
    let Some(entries) = entries else {
        return Ok(None);
    };
    DomainList::parse(entries.iter().filter_map(Value::as_str)).map_err(|_entry_error| {
        invalid_filters(&format!(
            "filters.{} entries must be bare domain names such as `example.com`.",
            field.as_str()
        ))
    })
}

/// A 400 `invalid_value` rejection for an unenforceable web-search `filters` value.
fn invalid_filters(message: &str) -> Rejection {
    responses_error_rejection_with_code(400, "invalid_request_error", "invalid_value", message)
}

/// Parse a hosted search action while preserving legacy compatibility. A valid,
/// non-empty `queries` array is authoritative, with (deprecated) `query` as a fallback.
///
/// Every query must pass the shared query policy ([`validate_search_query`])
/// before it reaches hashing or request construction: one that is blank after
/// trimming or exceeds the configured `max_query_bytes` (bounded above by
/// [`crate::web_search::config::MAX_SEARCH_QUERY_BYTES`]) fails the whole call locally as a bounded
/// incomplete turn, so no paid provider request is issued and no body-sized
/// string is amplified into the outbound URI or JSON body (issue #1145).
fn parse_search_request<'a>(
    call: &'a Value,
    call_id: &'a str,
    index: usize,
    output_index: usize,
    max_query_bytes: usize,
) -> PreparedCall<'a> {
    let Some(action) = call.get("action") else {
        return PreparedCall::malformed(call_id, index, output_index);
    };
    let legacy_query = action.get("query").and_then(Value::as_str);
    match action.get("queries") {
        Some(Value::Array(values)) if !values.is_empty() => prepared_from_current_queries(
            call_id,
            index,
            output_index,
            values,
            legacy_query.is_some(),
            max_query_bytes,
        ),
        Some(Value::Array(_)) | None => match legacy_query {
            Some(query) => match validate_search_query(query, max_query_bytes) {
                SearchQueryValidation::Valid(query) => {
                    let action = serde_json::json!({"type": "search", "query": query});
                    PreparedCall::dispatchable(call_id, index, output_index, vec![query], action)
                },
                SearchQueryValidation::Blank | SearchQueryValidation::Oversized => {
                    PreparedCall::invalid(call_id, index, output_index)
                },
            },
            None => PreparedCall::malformed(call_id, index, output_index),
        },
        Some(_) => PreparedCall::malformed(call_id, index, output_index),
    }
}

/// Assemble a call from the authoritative `queries` array.
///
/// A non-string member is a structural failure, so the call never falls back
/// to the deprecated `query` field. Every string member must still pass
/// [`validated_queries`] before the call becomes dispatchable.
#[expect(
    clippy::too_many_arguments,
    reason = "call identity and position plus the parsed action fields and shared query bound"
)]
fn prepared_from_current_queries<'a>(
    call_id: &'a str,
    index: usize,
    output_index: usize,
    values: &'a [Value],
    has_legacy_query: bool,
    max_query_bytes: usize,
) -> PreparedCall<'a> {
    let Some(queries) = values.iter().map(Value::as_str).collect::<Option<Vec<_>>>() else {
        return PreparedCall::malformed(call_id, index, output_index);
    };
    if has_legacy_query {
        warn!(
            call_id,
            "web_search_call contains deprecated action.query and action.queries; using action.queries"
        );
    }
    let Some(queries) = validated_queries(&queries, max_query_bytes) else {
        return PreparedCall::invalid(call_id, index, output_index);
    };
    let action = serde_json::json!({"type": "search", "queries": queries});
    PreparedCall::dispatchable(call_id, index, output_index, queries, action)
}

/// Trim and validate every query of one call, or `None` when any is invalid.
///
/// A single invalid query fails its whole call rather than being silently
/// dropped: the model then receives a bounded failed result naming the
/// problem, instead of a completed call that quietly searched less than it
/// asked for.
fn validated_queries<'a>(raw: &[&'a str], max_query_bytes: usize) -> Option<Vec<&'a str>> {
    let mut validated = Vec::with_capacity(raw.len());
    for query in raw {
        let SearchQueryValidation::Valid(trimmed) = validate_search_query(query, max_query_bytes) else {
            // Log only the size, never the query text: an invalid query may be
            // body-sized, and echoing it would repeat the amplification in the
            // log pipeline.
            warn!(
                query_bytes = query.len(),
                limit_bytes = max_query_bytes,
                "web_search_call query is blank or exceeds the dispatch byte cap; failing the call"
            );
            return None;
        };
        validated.push(trimmed);
    }
    Some(validated)
}

/// Remaining web searches this continuation may dispatch.
///
/// This is only the tool-call dimension: it counts logical built-in tool calls,
/// so a three-query `web_search_call` costs one unit. The (potentially paid)
/// provider requests such a call issues are bounded separately by
/// [`MAX_WEB_SEARCH_QUERIES_PER_CONTINUATION`]. When the client omits
/// `max_tool_calls`, only that server cap constrains the dispatch.
///
/// `max_tool_calls` is a single budget shared across *every* built-in tool
/// type, so the allowance is the declared maximum minus all built-in calls
/// already admitted in prior model rounds. Calls are reconstructed from retained
/// output occurrences rather than provider execution counts, so incomplete
/// calls remain charged and a current-round web execution cannot be counted
/// again when a sibling dispatcher evaluates ordered admission. Matching calls
/// copied between state owners are reconciled by occurrence multiplicity,
/// mirroring
/// the owner-side ordered admission applied to file-search assignments.
fn remaining_web_search_budget(state: &ResponsesState) -> usize {
    let used = consumed_builtin_tool_calls_before_current_round(state);
    state.max_tool_calls.map_or(usize::MAX, |max| {
        usize::try_from(max).unwrap_or(usize::MAX).saturating_sub(used)
    })
}

/// Append a completed search turn to [`ResponsesState`].
///
/// An empty `results` slice is a successful zero-result search: the model
/// receives `No search results found.` and the public item stays `completed`.
/// A non-`completed` status with no results (an over-budget call that was never
/// dispatched, or one whose every provider request failed) threads through a
/// truthful `failure_output` bridge, so the model-facing history never
/// contradicts the client-visible output item or pollutes durable rehydration
/// history. A partially dispatched call bridges the results it did gather. A
/// missing-query call uses the more specific [`append_incomplete`] instead.
#[expect(
    clippy::too_many_arguments,
    reason = "one search turn's identities, status, action, results, and failure text"
)]
fn append_search_turn(
    ctx: &mut HttpFilterContext<'_>,
    ids: &SearchCallIds<'_>,
    status: &str,
    action: Value,
    results: Vec<SearchResult>,
    notice: Option<&'static str>,
) {
    let include_sources = include_action_sources(ctx);
    let Some((peak_charge, retained_charge)) = web_search_turn_charges(ids, &action, &results, include_sources) else {
        record_web_search_budget_failure(ctx);
        return;
    };
    if let Some(state) = ctx.extensions.get_mut::<ResponsesState>()
        && let Some(budget) = state.simple_budget.as_mut()
        && !budget.reserve_additional_input(peak_charge)
    {
        record_web_search_budget_failure(ctx);
        return;
    }
    let bridge = build_tool_result_messages(&ids.bridge, &action, &results, notice);
    let output_item = build_output_item(ids.public, status, action, &results, include_sources);
    push_search_turn(ctx, output_item, bridge, ids);
    drop(results);
    if let Some(state) = ctx.extensions.get_mut::<ResponsesState>()
        && let Some(budget) = state.simple_budget.as_mut()
        && !budget.settle_additional_input(peak_charge, retained_charge)
    {
        record_web_search_budget_failure(ctx);
    }
}

/// Append a malformed search turn to [`ResponsesState`].
///
/// The public item uses the schema's fail-closed `failed` status with a
/// bounded placeholder action, while the backend-valid bridge carries the
/// missing arguments and `incomplete_output` — the specific reason the call
/// dispatched nothing. This prevents the next inference iteration and
/// persisted replay from treating a missing or invalid query as a successful
/// search with zero results, and never echoes a potentially body-sized query
/// into the output (issue #1145).
fn append_incomplete(ctx: &mut HttpFilterContext<'_>, ids: &SearchCallIds<'_>, incomplete_output: &str) {
    let Some((peak_charge, retained_charge)) = web_search_incomplete_charges(ids) else {
        record_web_search_budget_failure(ctx);
        return;
    };
    if let Some(state) = ctx.extensions.get_mut::<ResponsesState>()
        && let Some(budget) = state.simple_budget.as_mut()
        && !budget.reserve_additional_input(peak_charge)
    {
        record_web_search_budget_failure(ctx);
        return;
    }
    let include_sources = include_action_sources(ctx);
    let output_item = build_output_item(ids.public, "failed", invalid_search_action(), &[], include_sources);
    let bridge = build_incomplete_tool_result_messages(&ids.bridge, incomplete_output);
    push_search_turn(ctx, output_item, bridge, ids);
    if let Some(state) = ctx.extensions.get_mut::<ResponsesState>()
        && let Some(budget) = state.simple_budget.as_mut()
        && !budget.settle_additional_input(peak_charge, retained_charge)
    {
        record_web_search_budget_failure(ctx);
    }
}

/// Public and bridge IDs have separate canonical, provenance, model, and
/// persisted owners even when the provider returned no result rows.
fn web_search_id_charges(ids: &SearchCallIds<'_>) -> Option<(usize, usize)> {
    let bytes = ids.public.len().checked_add(ids.bridge.len())?;
    Some((bytes.checked_mul(8)?, bytes.checked_mul(4)?))
}

/// Small failure bridge and public placeholder, including independently owned IDs.
fn web_search_incomplete_charges(ids: &SearchCallIds<'_>) -> Option<(usize, usize)> {
    let (peak, retained) = web_search_id_charges(ids)?;
    Some((peak.checked_add(8_192)?, retained.checked_add(4_096)?))
}

/// Reserve independent decoded, formatted, public, and twice-retained bridge
/// owners before constructing them. The smaller charge survives after the
/// decoded rows and formatter scratch have dropped.
fn web_search_turn_charges(
    ids: &SearchCallIds<'_>,
    action: &Value,
    results: &[SearchResult],
    include_sources: bool,
) -> Option<(usize, usize)> {
    let rows = web_search_results_bytes(results)?;
    let action = bounded_json_size(action, usize::MAX).ok().flatten()?;
    let (id_peak, id_retained) = web_search_id_charges(ids)?;
    let structural = results
        .len()
        .checked_mul(if include_sources { 1_024 } else { 512 })?
        .checked_add(4_096)?;
    let retained = rows
        .checked_mul(if include_sources { 8 } else { 6 })?
        .checked_add(action.checked_mul(4)?)?
        .checked_add(id_retained)?
        .checked_add(structural)?;
    let peak = rows
        .checked_mul(if include_sources { 16 } else { 12 })?
        .checked_add(action.checked_mul(8)?)?
        .checked_add(id_peak)?
        .checked_add(structural.checked_mul(2)?)?;
    Some((peak, retained))
}

/// Whether `action.sources` should be included in output items, per the
/// `web_search_call.action.sources` include gate.
fn include_action_sources(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.extensions
        .get::<ResponsesState>()
        .is_some_and(|s| s.include.iter().any(|v| v == INCLUDE_ACTION_SOURCES))
}

/// Push a search turn — public output item plus the model-facing bridge pair —
/// into state.
///
/// `bridge` is the backend-valid `function_call`/`function_call_output` pair.
/// When durable history is enabled, the per-element clone keeps the working and
/// persisted histories independent. The public `output_item` is upserted so the
/// placeholder accumulated during the response phase is replaced in place.
fn push_search_turn(ctx: &mut HttpFilterContext<'_>, output_item: Value, bridge: [Value; 2], ids: &SearchCallIds<'_>) {
    if let Some(state) = ctx.extensions.get_mut::<ResponsesState>() {
        let round_start = state
            .current_round_output_start
            .unwrap_or(state.accumulated_output.len());
        let selected = ids.output_index >= round_start
            && state.accumulated_output.get(ids.output_index).is_some_and(|item| {
                item.get("type").and_then(Value::as_str) == Some("web_search_call")
                    && item.get("id").and_then(Value::as_str) == Some(ids.public)
            });
        if !selected {
            state.dispatch_failure = Some(DispatchFailure {
                status: 502,
                code: "server_error",
                message: "web-search output selection became stale before result commit".to_owned(),
            });
            return;
        }
        state.append_local_tool_results(bridge);
        // Record execution provenance keyed on the item id `stream_events` reads:
        // this replaces the model's placeholder with an executed result, so only
        // now may the search's lifecycle be synthesized. A placeholder copied into
        // `accumulated_output` by a failed round never reaches here.
        if let Some(id) = output_item.get("id").and_then(Value::as_str) {
            state.locally_executed_output_items.insert(id.to_owned());
        }
        if let Some(slot) = state.accumulated_output.get_mut(ids.output_index) {
            *slot = output_item;
        }
    }
}

/// Owned provider rows kept locally while a multi-query call is in flight.
fn web_search_results_bytes(results: &[SearchResult]) -> Option<usize> {
    results.iter().try_fold(0_usize, |used, result| {
        used.checked_add(2 * size_of::<SearchResult>())?
            .checked_add(result.title.capacity())?
            .checked_add(result.url.capacity())?
            .checked_add(result.snippet.capacity())
    })
}

/// Preflight the raw provider body and decoded JSON tree before a paid query.
/// The JSON tree may contain many small nodes unrelated to retained rows, so
/// its wire allowance is deliberately smaller than the remaining byte budget.
fn web_search_response_limit(
    ctx: &HttpFilterContext<'_>,
    query: &str,
    prior_results: &[SearchResult],
) -> Option<usize> {
    let Some(budget) = ctx
        .extensions
        .get::<ResponsesState>()
        .and_then(|state| state.simple_budget)
    else {
        return Some(MAX_SEARCH_RESPONSE_BYTES);
    };
    let prior = web_search_results_bytes(prior_results)?.checked_mul(4)?;
    let request = query.len().checked_mul(8)?.checked_add(4_096)?;
    let available = budget.remaining_bytes()?.checked_sub(prior)?.checked_sub(request)?;
    let body_limit = available / 128;
    (body_limit > 0).then_some(body_limit.min(MAX_SEARCH_RESPONSE_BYTES))
}

/// Keep exhaustion distinct from an ordinary provider failure and suppress
/// persistence of this failed logical response.
fn record_web_search_budget_failure(ctx: &mut HttpFilterContext<'_>) {
    if let Some(state) = ctx.extensions.get_mut::<ResponsesState>() {
        state.dispatch_failure = Some(DispatchFailure {
            status: 502,
            code: "server_error",
            message: "Web search exceeds a processing limit set by the platform administrator.".to_owned(),
        });
    }
    ctx.record_ai_metadata("responses.skip_persist", "true");
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Emit a `web_search_call` status update via filter results.
#[cfg_attr(not(test), expect(dead_code, reason = "reserved for per-call status tracking"))]
pub(crate) fn emit_status(ctx: &mut HttpFilterContext<'_>, call_id: &str, status: &str) {
    let key = format!("web_search_call_{call_id}");
    let results = ctx.filter_results.entry("openai_web_search_dispatch").or_default();
    if results.set(key, status.to_owned()).is_ok() {
        debug!(call_id, status, "emitted web_search_call status");
    }
}

/// Build a `web_search_call` output item for the response.
///
/// `action.sources` is only included when `include_sources` is true,
/// matching the `web_search_call.action.sources` include gate.
pub(crate) fn build_output_item(
    call_id: &str,
    status: &str,
    mut action: Value,
    results: &[SearchResult],
    include_sources: bool,
) -> Value {
    if include_sources {
        let sources: Vec<Value> = results
            .iter()
            .map(|r| {
                serde_json::json!({
                    "type": "url",
                    "url": r.url,
                })
            })
            .collect();
        if let Some(obj) = action.as_object_mut() {
            obj.insert("sources".to_owned(), Value::Array(sources));
        }
    }

    serde_json::json!({
        "type": "web_search_call",
        "id": call_id,
        "status": status,
        "action": action,
    })
}

/// Build the backend-valid continuation for a search.
///
/// A hosted `web_search_call` item is not a valid `OpenResponses` `input`
/// type (see issue #808), so the model-facing history bridges the result
/// through a synthetic `function_call` + `function_call_output` pair —
/// mirroring [`file_search_dispatch`](super::file_search_dispatch). The
/// public `web_search_call` output item is emitted separately by
/// [`build_output_item`] and only reaches `accumulated_output`.
///
/// `call_id` must be a bounded, backend-valid identifier from
/// [`bridge_call_id`]: the raw hosted id can exceed the `OpenResponses`
/// 64-character `call_id` limit.
pub(crate) fn build_tool_result_messages(
    call_id: &str,
    action: &Value,
    results: &[SearchResult],
    notice: Option<&'static str>,
) -> [Value; 2] {
    let content = match (results.is_empty(), notice) {
        // Completed with zero rows: a successful search that found nothing.
        (true, None) => NO_RESULTS_OUTPUT.to_owned(),
        // Never dispatched, every query failed, or no results: the notice is the only content.
        (true, Some(notice)) => notice.to_owned(),
        // Search successful without failure / partial: return the results.
        (false, None) => format_search_results(results),
        // Partial: keep the rows the call did gather and append the notice.
        (false, Some(notice)) => {
            let mut content = format_search_results(results);
            content.push_str("\n\n");
            content.push_str(notice);
            content
        },
    };
    let arguments = search_arguments(action);
    [
        serde_json::json!({
            "type": "function_call",
            "call_id": call_id,
            "name": "web_search",
            "arguments": arguments,
            "status": "completed",
        }),
        serde_json::json!({
            "type": "function_call_output",
            "call_id": call_id,
            "output": content,
        }),
    ]
}

/// Derive the private function arguments from the client-visible action.
fn search_arguments(action: &Value) -> String {
    #[derive(serde::Serialize)]
    #[serde(untagged)]
    enum Arguments<'a> {
        Queries { queries: &'a Value },
        Query { query: &'a str },
    }
    match action.get("queries") {
        Some(queries) => serde_json::to_string(&Arguments::Queries { queries }),
        None => serde_json::to_string(&Arguments::Query {
            query: action.get("query").and_then(Value::as_str).unwrap_or_default(),
        }),
    }
    .unwrap_or_else(|_error| "{}".to_owned())
}

/// Build the backend-valid continuation for a call that dispatched nothing.
///
/// The synthetic function call is fully generated, so its status is
/// `completed`; the empty arguments and `incomplete_output` truthfully
/// describe the incomplete hosted-tool execution and stay bounded even when
/// the rejected query was body-sized.
pub(crate) fn build_incomplete_tool_result_messages(call_id: &str, incomplete_output: &str) -> [Value; 2] {
    [
        serde_json::json!({
            "type": "function_call",
            "call_id": call_id,
            "name": "web_search",
            "arguments": "{}",
            "status": "completed",
        }),
        serde_json::json!({
            "type": "function_call_output",
            "call_id": call_id,
            "output": incomplete_output,
        }),
    ]
}

/// FNV-1a offset basis for deterministic bridge identities.
const FNV_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;

/// Derive a deterministic, bounded `call_id` for the synthetic bridge.
///
/// A hosted `web_search_call.id` is unbounded, but the synthetic
/// `function_call` `call_id` must stay within the `OpenResponses`
/// 64-character limit or a conforming backend rejects the continuation
/// (issue #808) — mirroring the bounded ids in
/// [`file_search_dispatch`](super::file_search_dispatch).
///
/// `index` is the call's position in the pending queue, guaranteeing distinct
/// ids even when `source_id` values collide or are absent — otherwise multiple
/// bridges would share one `call_id` and their `function_call_output` pairing
/// would be ambiguous. The `ws_{index}_{hash:016x}` form is at most 40 bytes.
pub(crate) fn bridge_call_id(source_id: &str, queries: &[&str], index: usize) -> String {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

    let mut hash = FNV_OFFSET_BASIS;
    for part in std::iter::once(source_id).chain(queries.iter().copied()) {
        for byte in part.as_bytes().iter().copied().chain(std::iter::once(0xFF)) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    format!("ws_{index}_{hash:016x}")
}


/// Expose locally executed search as a function to inference backends.
pub(crate) fn lower_native_web_search(state: &mut ResponsesState) {
    let Some(tools) = state.request_body.get_mut("tools").and_then(Value::as_array_mut) else {
        return;
    };
    let mut changed = false;
    for tool in tools {
        if tool
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(is_web_search_tool_type)
        {
            *tool = crate::openai::translation::chat_completions::synthesized_web_search_tool_responses();
            changed = true;
        }
    }
    if changed {
        if state
            .request_body
            .get("tool_choice")
            .and_then(|v| v.get("type"))
            .and_then(Value::as_str)
            .is_some_and(is_web_search_tool_type)
            && let Some(object) = state.request_body.as_object_mut()
        {
            object.insert(
                "tool_choice".into(),
                serde_json::json!({"type":"function","name":"web_search"}),
            );
        }
        state.mark_request_body_for_rebuild();
    }
}

/// Identify the private inference function that represents hosted search.
pub(crate) fn private_web_search_call(item: &Value) -> bool {
    item["type"] == "function_call" && item["name"] == "web_search"
}

/// Check the canonical tool declarations retained for local dispatch.
pub(crate) fn has_hosted_web_search(state: &ResponsesState) -> bool {
    state.tools.iter().any(|t| {
        t.get("type")
            .and_then(Value::as_str)
            .is_some_and(is_web_search_tool_type)
    })
}

/// Restore the private inference call before the agentic owner admits it.
#[cfg(any(feature = "openai-agentic-loop", test))]
pub(crate) fn restore_web_search_calls(response: &mut Value) {
    let Some(items) = response.get_mut("output").and_then(Value::as_array_mut) else {
        return;
    };
    for item in items {
        if private_web_search_call(item) {
            let id = item
                .get("id")
                .or_else(|| item.get("call_id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let arguments = item.get("arguments").and_then(Value::as_str).unwrap_or("");
            if let Ok(restored) = crate::openai::translation::chat_completions::web_search_call_output_item_from_parts(
                id,
                arguments,
                "in_progress",
            ) {
                *item = restored;
            }
        }
    }
}

/// Request-scoped permission to lower hosted search at the native outbound boundary.
#[derive(Clone, Copy)]
pub(crate) struct NativeWebSearchCompatibility;
