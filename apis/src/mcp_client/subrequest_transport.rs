// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Route the outbound MCP Streamable-HTTP exchange through a filtered
//! subrequest.
//!
//! This is the `#957` seam: instead of dialing the MCP server with an inline
//! `reqwest` client, the [`rmcp`] [`StreamableHttpClient`] adapter here targets
//! the dynamic MCP URL through praxis's URL-aware target preparation
//! ([`prepare_url_target_with_policy`]) and runs the request through a bound outbound
//! [`FilteredSubrequestExecutor`] chain. The chain reuses praxis's own SSRF/DNS
//! validation, TLS/SNI handling, Host binding, deadline, and response-size
//! guardrails rather than reimplementing them per call.
//!
//! Both POST→SSE (client-initiated request/response that may stream) and
//! server-initiated GET SSE streams are supported through the filtered subrequest
//! path. Buffered exchanges (JSON responses) are parsed directly, and streaming
//! `text/event-stream` responses are forwarded incrementally via the SSE byte
//! adapter.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    net::SocketAddr,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

use bytes::Bytes;
use futures::stream::BoxStream;
use http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use praxis_core::{
    connectivity::{UrlResolutionPolicy, UrlTargetError, prepare_url_target_with_policy},
    subrequest::{DEPTH_HEADER, SubRequestClient},
};
use praxis_filter::{
    CalloutOutcome, CalloutResponse, FilterEntry, FilterPipeline, FilterRegistry, FilteredSubrequestExecutor,
    HttpFilterContext, IterationState, OutboundHttpClient, RequestExtensions, StagedResponseMode, StagedUpstream,
    StagedUpstreamFallback, StreamingResponseBody, SubRequest, SubRequestResponseMode, SubResponse, SubrequestRuntime,
    TraceContext,
};
use rmcp::{
    model::{ClientJsonRpcMessage, ClientRequest, JsonRpcMessage, ServerJsonRpcMessage},
    transport::{
        common::http_header::{HEADER_LAST_EVENT_ID, HEADER_SESSION_ID},
        streamable_http_client::{
            AuthRequiredError, InsufficientScopeError, StreamableHttpClient, StreamableHttpError,
            StreamableHttpPostResponse,
        },
    },
};
use sse_stream::{Error as SseError, Sse};

use super::{McpBudgetedCallLimits, McpClientError, McpDisplayUrl, mcp_result_charge};
use crate::{StateOwner, callout_target::AddressPolicy, is_event_stream_content_type};

/// Wire byte ceiling for a control-plane MCP response.
///
/// Bounds the buffered body of `initialize`, each `tools/list` page, and any
/// other non-`tools/call` exchange before deserialization, so an untrusted
/// server cannot exhaust proxy memory with an oversized control response. Ported
/// from the previous reqwest-layer `bounded_http` client; this is now the single
/// home for the MCP response tiers, since the dial runs through the executor.
/// `mod.rs` derives its cumulative `tools/list` budget from this value.
pub(super) const MAX_CONTROL_RESPONSE_BYTES: usize = 1_048_576;

/// JSON-RPC envelope allowance added on top of the configured `tools/call`
/// result cap, covering the surrounding result object beyond the raw payload.
const MAX_TOOL_RESULT_ENVELOPE_BYTES: usize = 65_536;

/// Worst-case expansion factor for a UTF-8 payload rendered as JSON (`\u00XX`
/// escaping), applied to the configured `tools/call` result cap so the wire
/// ceiling admits any result that fits within the decoded cap.
const MAX_JSON_STRING_EXPANSION: usize = 6;

/// Default per-event SSE payload cap used when rmcp does not supply an explicit maximum.
const DEFAULT_MAX_SSE_EVENT_SIZE: usize = 16 * 1024 * 1024;

/// Translate a configured *decoded* `tools/call` result cap into the *wire* byte
/// ceiling to enforce before deserialization (worst-case JSON expansion plus the
/// JSON-RPC envelope allowance).
fn tool_result_wire_cap(max_result_bytes: usize) -> usize {
    max_result_bytes
        .saturating_mul(MAX_JSON_STRING_EXPANSION)
        .saturating_add(MAX_TOOL_RESULT_ENVELOPE_BYTES)
}

/// Loose executor backstop for a streaming callout (spec §4.5, F3).
///
/// praxis always arms its outer `CalloutStreamingBody` at the `max_response_bytes`
/// passed to [`McpSubrequestClient::execute_streaming`] and rejects an overflowing
/// chunk with an opaque `FilterError`, discarding our typed 413. If that ceiling
/// equalled the adapter's binding cap, praxis would trip *first* and the
/// transport's own `try_unfold` counter would never record
/// [`TransportSignal::ResponseTooLarge`]. So the executor ceiling is loosened to
/// twice the binding adapter cap: the adapter counter (still keyed to the exact
/// per-message/cumulative cap) trips first for any single chunk up to the full cap
/// size and yields HTTP 413, while the ceiling stays finite (not `usize::MAX`) so
/// the `None`-body buffered fallback and the success-`application/json` drain
/// (`collect_body`/`drain_body`) remain memory-bounded — at 2x the cap.
fn streaming_executor_backstop(binding_cap: usize) -> usize {
    binding_cap.saturating_mul(2)
}

/// The `mcp-session-id` header carrying the Streamable-HTTP session token.
fn session_id_header() -> HeaderName {
    HeaderName::from_static("mcp-session-id")
}

/// Request-extension marker that arms the streaming subrequest path.
///
/// For a pipeline the executor runs directly (not a Core-bound
/// `outbound_chain`), the MCP client inserts it into the callout's
/// [`RequestExtensions`] only on its streaming exchanges (streaming POSTs and
/// the GET stream). A selector filter in that pipeline reads it during
/// `on_request` and sets the subrequest response mode to streaming. Its
/// absence keeps every other callout (buffered
/// `initialize`/`tools/list`/`tools/call`, DELETE) on the buffered ladder.
#[derive(Debug, Clone, Copy)]
pub struct McpStreamingRequested;

// -----------------------------------------------------------------------------
// McpTransportError
// -----------------------------------------------------------------------------

/// Failure categories for the filtered-subrequest MCP transport.
///
/// Every variant is credential-safe: its `Display` never echoes the MCP URL,
/// userinfo, query, or any header value. This is the `Error` associated type of
/// [`McpSubrequestClient`], surfaced to `rmcp` as
/// [`StreamableHttpError::Client`].
#[derive(Debug, thiserror::Error)]
pub(crate) enum McpTransportError {
    /// The filtered subrequest failed to complete the exchange (transport
    /// failure, deadline, or an unexpected streaming response).
    #[error("mcp subrequest transport failed")]
    Transport,

    /// The MCP target URL could not be prepared into a dial target.
    #[error("mcp target preparation failed")]
    Target,

    /// The MCP target resolved to an address the SSRF policy rejected.
    ///
    /// [`McpSubrequestClient::execute`] records the typed classification
    /// out-of-band (see [`TransportSignal`]) before returning this variant, so
    /// the free-standing caller can reconstruct the SSRF rejection after `rmcp`
    /// discards the typed error.
    #[error("mcp target blocked by address policy")]
    SsrfBlocked,

    /// The outbound JSON-RPC message could not be serialized.
    #[error("failed to serialize mcp request")]
    Serialize,

    /// The server returned a status or a session/auth header the transport
    /// could not represent.
    #[error("mcp server returned an unrepresentable status or header")]
    InvalidStatus,

    /// The outbound MCP pipeline or TLS material could not be constructed.
    #[error("failed to set up the mcp outbound path")]
    Setup,

    /// The server's response exceeded the configured size limit.
    ///
    /// The filtered callout classifies the oversized response as
    /// [`CalloutOutcome::ResponseTooLarge`]; the transport records the typed
    /// overflow out-of-band (see [`TransportSignal`]) and returns this variant so
    /// the caller can map it to HTTP 413.
    #[error("mcp server returned a response exceeding the size limit")]
    ResponseTooLarge,
}

// -----------------------------------------------------------------------------
// TransportSignal
// -----------------------------------------------------------------------------

/// A typed transport classification observed on an MCP callout, carried
/// out-of-band past `rmcp`'s opaque transport-error mapping.
///
/// `rmcp`'s `StreamableHttpClient` funnels every transport failure through an
/// opaque `.map_err(|_source| …)` that discards the typed [`McpTransportError`],
/// so neither a [`CalloutOutcome::ResponseTooLarge`] classification nor an SSRF
/// address rejection can ride out on the returned `StreamableHttpError`.
/// [`McpSubrequestClient::execute`] records the classification here instead
/// (first signal wins), and the free-standing caller in `mod.rs` reads it back
/// via [`transport_signal_error`] after the rmcp `serve`/pagination call fails.
#[derive(Clone, Copy)]
pub(crate) enum TransportSignal {
    /// The server's response exceeded the effective size limit; maps to HTTP 413.
    ResponseTooLarge {
        /// The effective response-size limit that was exceeded.
        limit: usize,
    },
    /// The MCP target resolved to an address the SSRF policy rejected.
    SsrfBlocked,
    /// The MCP target URL was structurally invalid or disallowed at parse time
    /// (bad scheme, embedded userinfo, a fragment, or a malformed/disallowed host
    /// literal) — rejected before any dial. Distinct from [`Self::SsrfBlocked`]
    /// only in the surfaced error text; both are permanent, hard rejections.
    TargetRejected,
}

/// Response limits one `tools/call` applies to its session's exchanges.
///
/// A reusable session installs the limits of each call it serves, so a session
/// opened under one round's limits never applies them to a later call.
#[derive(Clone, Copy)]
pub(crate) struct McpCallLimits {
    /// Wire byte ceiling for a `tools/call` response and each GET SSE event.
    tool_result_bytes: usize,
    /// Cumulative wire-byte ceiling for a server-initiated GET SSE stream.
    stream_cumulative_cap: usize,
    /// Wire and preparse ceilings reserved by the Responses budget, if any.
    budgeted: Option<McpBudgetedCallLimits>,
}

impl McpCallLimits {
    /// Limits for a call whose result may retain `max_result_bytes`, narrowed
    /// to `budgeted` when the Responses owner reserved one.
    ///
    /// The `tools/call` ceiling is expanded for worst-case JSON string escaping.
    pub(crate) fn for_tool(max_result_bytes: usize, budgeted: Option<McpBudgetedCallLimits>) -> Self {
        let wire = tool_result_wire_cap(max_result_bytes);
        Self::with_caps(wire, wire.saturating_add(MAX_CONTROL_RESPONSE_BYTES), budgeted)
    }

    /// Limits from explicit ceilings, each narrowed to `budgeted`.
    fn with_caps(
        tool_result_bytes: usize,
        stream_cumulative_cap: usize,
        budgeted: Option<McpBudgetedCallLimits>,
    ) -> Self {
        let narrow = |cap: usize| budgeted.map_or(cap, |limits| cap.min(limits.wire_limit));
        Self {
            tool_result_bytes: narrow(tool_result_bytes),
            stream_cumulative_cap: narrow(stream_cumulative_cap),
            budgeted,
        }
    }
}

/// Per-call transport state shared by every clone of a reusable session's
/// transport: the active call's error slot and response limits.
///
/// Each exclusive `tools/call` installs a fresh `OnceLock` before sending. The
/// transport clones read the current generation when starting a POST, while the
/// standalone GET SSE stream uses a detached slot. An idle-stream failure can
/// therefore never be mistaken for the later tool call's failure.
pub(crate) struct TransportSignalState {
    /// Signal generation assigned to the active initialization or tool call.
    active: Mutex<Option<Arc<OnceLock<TransportSignal>>>>,
    /// Limits of the call the session serves, or last served while idle, and
    /// a count of installs that identifies that call.
    limits: Mutex<(McpCallLimits, u64)>,
}

impl TransportSignalState {
    /// Create state with a pristine initialization-generation signal.
    fn new(limits: McpCallLimits) -> Self {
        Self {
            active: Mutex::new(Some(Arc::new(OnceLock::new()))),
            limits: Mutex::new((limits, 0)),
        }
    }

    /// The limits in force.
    fn limits(&self) -> McpCallLimits {
        self.limits.lock().unwrap_or_else(std::sync::PoisonError::into_inner).0
    }

    /// Ceilings a GET stream applies under the limits in force: the
    /// tool-result wire cap per event, the cumulative backstop, and the
    /// budgeted preparse ceiling, counted from the start of the current call.
    pub(super) fn get_stream_caps(&self) -> crate::mcp_client::sse_adapter::SseCaps {
        let (limits, epoch) = *self.limits.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        crate::mcp_client::sse_adapter::SseCaps::new(
            limits.tool_result_bytes,
            limits.stream_cumulative_cap,
            limits.budgeted.map(|budget| budget.parse_charge_limit),
        )
        .for_epoch(epoch)
    }

    /// Apply `limits` to the session's next exchanges.
    pub(crate) fn install_limits(&self, limits: McpCallLimits) {
        let mut guard = self.limits.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = (limits, guard.1.wrapping_add(1));
    }

    /// Return the active signal, or a detached slot for idle traffic.
    pub(crate) fn current(&self) -> Arc<OnceLock<TransportSignal>> {
        let guard = self.active.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.as_ref().map_or_else(|| Arc::new(OnceLock::new()), Arc::clone)
    }

    /// Install and return a pristine signal generation for one tool call.
    pub(crate) fn begin_exchange(&self) -> Arc<OnceLock<TransportSignal>> {
        let signal = Arc::new(OnceLock::new());
        let mut guard = self.active.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(Arc::clone(&signal));
        signal
    }

    /// Clear `signal` only if it still owns the active exchange generation.
    pub(crate) fn finish_exchange(&self, signal: &Arc<OnceLock<TransportSignal>>) {
        let mut guard = self.active.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.as_ref().is_some_and(|active| Arc::ptr_eq(active, signal)) {
            *guard = None;
        }
    }

    /// Record an SSE failure only while a tool call owns an active generation.
    pub(crate) fn record_active(&self, classification: TransportSignal) {
        let guard = self.active.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(signal) = guard.as_ref() {
            signal.get_or_init(|| classification);
        }
    }
}

// -----------------------------------------------------------------------------
// Outbound chain construction
// -----------------------------------------------------------------------------

/// Build the selector chain entry through [`FilterEntry`]'s own parser, the
/// path operator configs use, so the entry is structurally valid and has no
/// conditions.
#[expect(clippy::expect_used, reason = "static streaming-selector entry YAML is always valid")]
fn streaming_selector_entry() -> FilterEntry {
    serde_yaml::from_str(&format!(
        "filter: {name}",
        name = super::McpStreamingSelectorFilter::NAME
    ))
    .expect("static streaming-selector entry YAML is always valid")
}

/// Build the pipeline for a filter instance configured without an
/// `outbound_chain`.
///
/// Core gives such an instance no outbound client, so the executor runs this
/// pipeline directly. Its only filter is the streaming selector, which lets an
/// exchange receive a streamed SSE reply. Every callout stages its own
/// destination ([`StagedUpstream`]), so no filter selects an upstream. This is
/// migration debt; see [`super::streaming_selector`].
///
/// `allow_private` mirrors the operator's global private-upstream posture: the
/// executor's peer builder consults [`FilterPipeline::allow_private_upstreams`]
/// and refuses private dial targets unless it is set, so the pipeline must
/// carry the same policy [`ssrf_validate`] enforces. Pipeline finalization
/// overwrites it with the operator's global insecure options.
///
/// # Errors
///
/// Returns [`McpClientError::Connection`] if the pipeline cannot be built.
pub(crate) fn build_bare_outbound_pipeline(allow_private: bool) -> Result<Arc<FilterPipeline>, McpClientError> {
    let mut registry = FilterRegistry::with_builtins();
    let selector = praxis_filter::FilterFactory::Http(Arc::new(super::McpStreamingSelectorFilter::from_config));
    let connection_error = |_error| McpClientError::Connection {
        url: McpDisplayUrl::invalid(),
    };
    registry
        .register(super::McpStreamingSelectorFilter::NAME, selector)
        .map_err(connection_error)?;
    let mut entries = vec![streaming_selector_entry()];
    let mut pipeline = FilterPipeline::build(&mut entries, &registry).map_err(connection_error)?;
    pipeline.set_allow_private_upstreams(allow_private);
    Ok(Arc::new(pipeline))
}

// -----------------------------------------------------------------------------
// McpCallout
// -----------------------------------------------------------------------------

/// How an MCP callout runs each exchange.
#[derive(Clone)]
enum McpDispatch {
    /// The filter instance's `outbound_chain`, bound by Core. The chain runs
    /// once per exchange; an exchange that stages no destination is dialed
    /// wherever the chain selects.
    Bound(Arc<OutboundHttpClient>),
    /// A pipeline the executor runs directly: the selector-only pipeline of a
    /// filter instance without an `outbound_chain`, or a chain a caller binds
    /// itself (the `mcp` broker's backend sessions).
    Pipeline {
        /// Shared parent sub-request transport (connection pool included).
        client: SubRequestClient,
        /// Downstream attributes captured from the owning request context.
        downstream: Arc<SubrequestRuntime>,
        /// Pipeline run around each exchange.
        pipeline: Arc<FilterPipeline>,
        /// Sub-request nesting depth for callouts issued from this context.
        depth: u8,
    },
    /// No chain may carry this exchange: a request-named server of a filter
    /// configured without a `client_server_chain`. Every exchange fails.
    Refused,
}

impl McpDispatch {
    /// How request-named servers run: `chain` as a caller pipeline, or
    /// [`McpDispatch::Refused`] without one.
    fn client_servers(
        chain: Option<&Arc<FilterPipeline>>,
        client: &SubRequestClient,
        downstream: &Arc<SubrequestRuntime>,
        depth: u8,
    ) -> Arc<Self> {
        Arc::new(chain.map_or(Self::Refused, |chain| Self::Pipeline {
            client: client.clone(),
            downstream: Arc::clone(downstream),
            pipeline: Arc::clone(chain),
            depth,
        }))
    }
}

/// The request-scoped resources an MCP callout dials through.
///
/// Both MCP connector filters construct one per request via
/// [`from_context`](Self::from_context) and thread it down to
/// [`list_tools_with_forwarded_headers`](super::list_tools_with_forwarded_headers)/
/// [`call_tool_with_forwarded_headers`](super::call_tool_with_forwarded_headers), which build an
/// [`McpSubrequestClient`] from it.
///
/// It never fabricates a connector or a default runtime: the callout shares
/// the server's connection pool and carries the originating client's address,
/// TLS posture, peer identity, and request start, so the outbound chain sees
/// the same downstream context the top-level request does.
#[derive(Clone)]
pub(crate) struct McpCallout {
    /// How each exchange is sent.
    dispatch: McpDispatch,
    /// Approved request correlation projected into every MCP exchange.
    trace_context: Option<TraceContext>,
    /// Absolute enclosing IRR deadline shared by initialize/list/call exchanges.
    parent_deadline: Option<Instant>,
    /// Whether private/loopback MCP destinations are permitted, taken from the
    /// finalized pipeline posture (never a per-filter opt-in).
    allow_private: bool,
    /// Which server this callout's entry names, set by
    /// [`for_entry`](Self::for_entry).
    route: EntryRoute,
    /// Configured connectors served by the `mcp` broker in the bound chain.
    broker_connectors: Option<Arc<HashSet<String>>>,
    /// How exchanges with a request-named server run: the filter's
    /// `client_server_chain`, never the chain that holds the broker.
    /// [`McpDispatch::Refused`] when the filter has none.
    client_servers: Arc<McpDispatch>,
}

/// The kind of MCP server a callout's tool entry names.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EntryRoute {
    /// A configured URL connector, or no entry yet: dialed by URL through the
    /// filter's own chain.
    Connector,
    /// A connector served by the `mcp` broker: the bound outbound chain
    /// selects the destination of every exchange.
    Broker,
    /// A server the request names itself: dialed by URL through the
    /// `client_server_chain`. Its exchanges carry the server's `Host`, so
    /// `policy` there can decide by destination host.
    ClientServer,
}

impl McpCallout {
    /// Capture the outbound client for the active filter invocation.
    ///
    /// With an `outbound_chain` configured, exchanges go through Core's client
    /// for that chain. Without one, they run `pipeline` (the filter's
    /// selector-only pipeline) through the executor.
    ///
    /// Exchanges with a request-named server run `client_server_chain`
    /// instead (see [`for_entry`](Self::for_entry)); without one they fail.
    ///
    /// Returns [`None`] when the request has no shared sub-request client
    /// (for example a pipeline built without a server runtime): an MCP callout
    /// cannot proceed without it, so the caller fails closed.
    ///
    /// `allow_private` is read from `pipeline`, which pipeline finalization
    /// sets from the operator's global insecure posture, the same value the
    /// executor's peer builder enforces.
    pub(crate) fn from_context(
        ctx: &HttpFilterContext<'_>,
        pipeline: Arc<FilterPipeline>,
        client_server_chain: Option<&Arc<FilterPipeline>>,
    ) -> Option<Self> {
        let client = ctx.subrequest_client?.clone();
        let allow_private = pipeline.allow_private_upstreams();
        let iteration_state = ctx.extensions.get::<IterationState>();
        let parent_deadline = iteration_state.map(IterationState::deadline);
        let trace_context = ctx.extensions.get::<TraceContext>().cloned();
        let depth = resolve_callout_depth(iteration_state.map(IterationState::depth), &ctx.request.headers);
        let downstream = Arc::new(SubrequestRuntime::from_context(ctx));
        let client_servers = McpDispatch::client_servers(client_server_chain, &client, &downstream, depth);
        let dispatch = if let Some(bound) = ctx.outbound_http() {
            McpDispatch::Bound(Arc::new(bound))
        } else {
            McpDispatch::Pipeline {
                client,
                downstream,
                pipeline,
                depth,
            }
        };
        Some(Self {
            dispatch,
            trace_context,
            parent_deadline,
            allow_private,
            route: EntryRoute::Connector,
            broker_connectors: None,
            client_servers,
        })
    }

    /// Assemble a callout from request-scoped parts captured by a caller that
    /// binds its own outbound `pipeline`. Every exchange ends by `deadline`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one parameter per request-scoped resource the callout carries"
    )]
    pub(super) fn from_parts(
        client: SubRequestClient,
        downstream: SubrequestRuntime,
        pipeline: Arc<FilterPipeline>,
        depth: u8,
        trace_context: Option<TraceContext>,
        deadline: Instant,
    ) -> Self {
        let allow_private = pipeline.allow_private_upstreams();
        Self {
            dispatch: McpDispatch::Pipeline {
                client,
                downstream: Arc::new(downstream),
                pipeline,
                depth,
            },
            trace_context,
            parent_deadline: Some(deadline),
            allow_private,
            route: EntryRoute::Connector,
            broker_connectors: None,
            client_servers: Arc::new(McpDispatch::Refused),
        }
    }

    /// Name the configured connectors whose exchanges the bound chain dials.
    pub(crate) fn with_broker_connectors(mut self, connectors: Arc<HashSet<String>>) -> Self {
        if !connectors.is_empty() {
            self.broker_connectors = Some(connectors);
        }
        self
    }

    /// The callout for one MCP tool entry.
    ///
    /// An entry of a connector served by the `mcp` broker in the bound chain
    /// is dialed by that chain instead of by URL: the broker answers or routes
    /// each exchange, and the chain's `load_balancer` dials the cluster the
    /// broker selects. An entry without a connector names its own server: it
    /// runs the filter's `client_server_chain` and is dialed by URL, so the
    /// chain that holds the broker, and every credential it adds, never sees
    /// it. The entry's `connector_id` is trusted because the connector filter
    /// writes it only for a configured connector.
    pub(crate) fn for_entry(&self, entry: &serde_json::Value) -> Cow<'_, Self> {
        let connector_id = entry
            .get("connector_id")
            .and_then(serde_json::Value::as_str)
            .filter(|id| !id.is_empty());
        let Some(connector_id) = connector_id else {
            return Cow::Owned(Self {
                dispatch: McpDispatch::clone(&self.client_servers),
                route: EntryRoute::ClientServer,
                ..self.clone()
            });
        };
        let served_by_broker = self
            .broker_connectors
            .as_ref()
            .is_some_and(|connectors| connectors.contains(connector_id));
        if served_by_broker {
            Cow::Owned(Self {
                route: EntryRoute::Broker,
                ..self.clone()
            })
        } else {
            Cow::Borrowed(self)
        }
    }

    /// Whether private/loopback MCP destinations are permitted for this callout.
    pub(crate) fn allow_private(&self) -> bool {
        self.allow_private
    }

    /// Bound one MCP transport exchange by the enclosing IRR deadline.
    fn deadline(&self, now: Instant, step_timeout: Duration) -> Instant {
        let step_deadline = now.checked_add(step_timeout).unwrap_or(now);
        self.parent_deadline
            .map_or(step_deadline, |parent| step_deadline.min(parent))
    }

    /// Build a callout backed by a fabricated connector and a bare, empty
    /// outbound pipeline, for unit tests that exercise the transport without a
    /// live pipeline build.
    ///
    /// # Errors
    ///
    /// Returns [`McpClientError`] if the bare outbound pipeline cannot be built.
    #[cfg(test)]
    pub(crate) fn fabricated(allow_private: bool) -> Result<Self, McpClientError> {
        let pipeline = build_bare_outbound_pipeline(allow_private)?;
        let mut callout = Self::from_parts(
            crate::subrequest::isolated_client(1),
            SubrequestRuntime::new(None, false, None, Instant::now()),
            pipeline,
            0,
            None,
            Instant::now(),
        )
        .without_parent_deadline();
        // Request-named servers run the same bare pipeline in these tests.
        callout.client_servers = Arc::new(callout.dispatch.clone());
        Ok(callout)
    }

    /// Drop the parent deadline of a fabricated test callout.
    #[cfg(test)]
    fn without_parent_deadline(mut self) -> Self {
        self.parent_deadline = None;
        self
    }

    /// Attach an explicit parent deadline to a fabricated test callout.
    #[cfg(test)]
    pub(crate) fn with_parent_deadline_for_test(mut self, deadline: Instant) -> Self {
        self.parent_deadline = Some(deadline);
        self
    }

    /// Replace the bare test pipeline with an observable one.
    #[cfg(test)]
    pub(crate) fn with_pipeline_for_test(mut self, pipeline: Arc<FilterPipeline>) -> Self {
        if let McpDispatch::Pipeline { pipeline: current, .. } = &mut self.dispatch {
            *current = Arc::clone(&pipeline);
        }
        if let McpDispatch::Pipeline { pipeline: current, .. } = Arc::make_mut(&mut self.client_servers) {
            *current = pipeline;
        }
        self
    }
}

/// Resolve the sub-request nesting depth for an MCP callout issued from a
/// filter context.
///
/// The executor increments this value for the nested request
/// ([`FrameworkHeaders::set_depth`] emits `self.depth + 1`), so it must reflect
/// the depth of the *current* request, not a fixed zero. Sources, in order:
///
/// 1. The iterative-router's [`IterationState::depth`], when the callout is issued from inside an IRR step (the
///    dispatch filter's case).
/// 2. Otherwise the reserved `x-praxis-iterative-depth` header on the incoming request, set by the framework when this
///    proxy is itself reached as a nested sub-request. The header uses the `x-praxis-*` reserved prefix, so ingress
///    rejects client-spoofed values; a malformed value falls back to 0.
/// 3. Otherwise 0, for a genuine top-level request.
///
/// Hard-coding 0 would let a nested callout under-report its depth and defeat the
/// executor's loop-prevention bound.
///
/// [`FrameworkHeaders::set_depth`]: praxis_core::subrequest::FrameworkHeaders::set_depth
fn resolve_callout_depth(iteration_state_depth: Option<u8>, headers: &HeaderMap) -> u8 {
    if let Some(depth) = iteration_state_depth {
        return depth;
    }
    headers
        .get(DEPTH_HEADER)
        .and_then(|value| value.to_str().ok())
        .and_then(|raw| raw.parse::<u8>().ok())
        .unwrap_or(0)
}

// -----------------------------------------------------------------------------
// DialTarget
// -----------------------------------------------------------------------------

/// Places the destination facts a bound outbound chain reads to select the
/// upstream of one MCP exchange.
///
/// Implemented by callers whose MCP server is an operator-configured cluster:
/// the chain they bind carries the cluster selector and load balancer, so the
/// transport neither resolves a URL nor stages an upstream itself.
pub trait McpExchangeStage: Send + Sync {
    /// Insert this exchange's destination facts into `extensions`.
    fn stage(&self, extensions: &mut RequestExtensions);

    /// Stage for a message sent while this stage's exchange is still open,
    /// such as the answer to a request the server sent on its response
    /// stream. That message must reach the endpoint serving the stream.
    ///
    /// Called after the exchange's response head arrived, so the chain has
    /// already run its response filters and reported the endpoint it dialed.
    fn follow_up(&self) -> Arc<dyn McpExchangeStage>;
}

/// How an [`McpSubrequestClient`] reaches its MCP server.
#[derive(Clone)]
enum DialTarget {
    /// Resolve the request URL, validate it against the SSRF policy, and stage
    /// the resulting upstream. The policy follows the target's provenance:
    /// [`UrlResolutionPolicy::OperatorCached`] for an operator-configured
    /// connector, [`UrlResolutionPolicy::ClientPerCall`] for a client-selected
    /// `server_url` so a client cannot prime or probe the shared DNS cache.
    Url(UrlResolutionPolicy),
    /// Stage nothing: the filter's `outbound_chain` selects the destination
    /// (the `mcp` broker answers the exchange or names the cluster for the
    /// chain's `load_balancer`).
    ChainSelects,
    /// Let a caller-bound chain select the destination from the staged facts.
    Chain(Arc<dyn McpExchangeStage>),
}

// -----------------------------------------------------------------------------
// McpSubrequestClient
// -----------------------------------------------------------------------------

/// `rmcp` Streamable-HTTP client that routes each exchange through a filtered
/// subrequest.
#[derive(Clone)]
pub(crate) struct McpSubrequestClient {
    /// Request-scoped transport, downstream attributes, and bound pipeline.
    callout: McpCallout,
    /// Per-exchange duration ceiling.
    step_timeout: Duration,
    /// Wire byte ceiling for control-plane replies and session `DELETE`.
    control_bytes: usize,
    /// How each exchange reaches the MCP server.
    target: DialTarget,
    /// Trusted owner projected only for configured connector exchanges.
    owner: Option<StateOwner>,
    /// Response limits and the replaceable out-of-band record of a typed
    /// classification observed on a control or tool POST.
    ///
    /// The limits bound `tools/call` responses (JSON-expansion adjusted; see
    /// [`Self::response_limit`]), GET SSE events, and the GET stream's coarse
    /// cumulative raw-wire `DoS` backstop; `paginate_tools` remains the
    /// authoritative decoded listing gate. A pooled session installs each
    /// call's limits before sending it.
    ///
    /// `rmcp` discards the typed [`McpTransportError`] on failure, so a
    /// [`CalloutOutcome::ResponseTooLarge`] classification or an SSRF address
    /// rejection is recorded here (first signal wins) and read back by the caller
    /// via [`transport_signal_error`] after the rmcp `serve`/pagination call
    /// fails. Shared through the [`Clone`] the transport requires, so the handle
    /// taken before the client is moved into the rmcp transport observes writes
    /// made during the exchange.
    signal_state: Arc<TransportSignalState>,
}

impl McpSubrequestClient {
    /// Build a client for the control-plane exchanges performed by
    /// [`list_tools_with_forwarded_headers`](super::list_tools_with_forwarded_headers):
    /// `initialize` and `tools/list`.
    ///
    /// No `tools/call` result flows over this transport, so every response is
    /// bounded to [`MAX_CONTROL_RESPONSE_BYTES`] before deserialization.
    pub(crate) fn control(
        callout: McpCallout,
        step_timeout: Duration,
        resolution_policy: UrlResolutionPolicy,
        owner: Option<StateOwner>,
    ) -> Self {
        Self::with_limits(
            callout,
            step_timeout,
            Self::control_limits(None),
            resolution_policy,
            owner,
        )
    }

    /// Control-session limits: `tools/call` never flows, so every reply uses
    /// the control ceiling and the GET stream the listing backstop.
    fn control_limits(budgeted: Option<McpBudgetedCallLimits>) -> McpCallLimits {
        McpCallLimits::with_caps(
            MAX_CONTROL_RESPONSE_BYTES,
            crate::mcp_client::MAX_LISTING_RESPONSE_BYTES.saturating_add(MAX_CONTROL_RESPONSE_BYTES),
            budgeted,
        )
    }

    /// Use a fresh control session whose wire and parser limits were reserved
    /// by the owning Responses request before MCP discovery starts.
    pub(crate) fn control_with_budget(
        callout: McpCallout,
        step_timeout: Duration,
        resolution_policy: UrlResolutionPolicy,
        owner: Option<StateOwner>,
        limits: McpBudgetedCallLimits,
    ) -> Self {
        Self::with_limits(
            callout,
            step_timeout,
            Self::control_limits(Some(limits)),
            resolution_policy,
            owner,
        )
    }

    /// Build a client for
    /// [`call_tool_with_forwarded_headers`](super::call_tool_with_forwarded_headers):
    /// `initialize` uses the control ceiling and the `tools/call` response is
    /// bounded to the configured `max_result_bytes` cap, expanded for worst-case
    /// JSON string escaping.
    ///
    /// `step_timeout` bounds each individual HTTP exchange; the `callout` carries
    /// the parent transport and the bound outbound pipeline whose finalized
    /// posture decides whether loopback destinations are permitted.
    #[cfg(test)]
    pub(crate) fn for_tool(
        callout: McpCallout,
        step_timeout: Duration,
        max_result_bytes: usize,
        resolution_policy: UrlResolutionPolicy,
        owner: Option<StateOwner>,
    ) -> Self {
        Self::for_tool_with_budget(callout, step_timeout, max_result_bytes, resolution_policy, None, owner)
    }

    /// Build a tool transport with a request-wide budgeted preparse ceiling.
    #[expect(
        clippy::too_many_arguments,
        reason = "budgeted tool transport threads callout, timeout, result cap, policy, limits, and owner"
    )]
    pub(crate) fn for_tool_with_budget(
        callout: McpCallout,
        step_timeout: Duration,
        max_result_bytes: usize,
        resolution_policy: UrlResolutionPolicy,
        budgeted_limits: Option<McpBudgetedCallLimits>,
        owner: Option<StateOwner>,
    ) -> Self {
        Self::with_limits(
            callout,
            step_timeout,
            McpCallLimits::for_tool(max_result_bytes, budgeted_limits),
            resolution_policy,
            owner,
        )
    }

    /// Shared constructor: move in the callout and install the first call's
    /// limits.
    fn with_limits(
        callout: McpCallout,
        step_timeout: Duration,
        limits: McpCallLimits,
        resolution_policy: UrlResolutionPolicy,
        owner: Option<StateOwner>,
    ) -> Self {
        let target = if callout.route == EntryRoute::Broker {
            DialTarget::ChainSelects
        } else {
            DialTarget::Url(resolution_policy)
        };
        Self {
            callout,
            step_timeout,
            control_bytes: MAX_CONTROL_RESPONSE_BYTES,
            target,
            owner,
            signal_state: Arc::new(TransportSignalState::new(limits)),
        }
    }

    /// Build a client whose exchanges reach the server through the bound
    /// outbound chain's own destination selection.
    ///
    /// The request URI is used in origin form and `stage` places the
    /// destination facts the chain reads on each exchange. Every reply,
    /// session `DELETE` included, is bounded to `max_response_bytes`.
    pub(super) fn for_chain(
        callout: McpCallout,
        step_timeout: Duration,
        max_response_bytes: usize,
        stage: Arc<dyn McpExchangeStage>,
    ) -> Self {
        Self {
            callout,
            step_timeout,
            control_bytes: max_response_bytes,
            target: DialTarget::Chain(stage),
            owner: None,
            signal_state: Arc::new(TransportSignalState::new(McpCallLimits::with_caps(
                max_response_bytes,
                max_response_bytes,
                None,
            ))),
        }
    }

    /// Take a handle to this client's transport-signal record before the client
    /// is moved into the rmcp transport.
    ///
    /// The returned [`Arc`] aliases the same [`OnceLock`] the transport writes to
    /// during an exchange, so the caller can read back a
    /// [`CalloutOutcome::ResponseTooLarge`] classification or an SSRF address
    /// rejection after the rmcp `serve`/pagination call fails (see
    /// [`transport_signal_error`]).
    pub(crate) fn signal_handle(&self) -> Arc<OnceLock<TransportSignal>> {
        self.signal_state.current()
    }

    /// Shared state used by a pooled session to install a fresh signal for each
    /// exclusive tool call.
    pub(crate) fn signal_state(&self) -> Arc<TransportSignalState> {
        Arc::clone(&self.signal_state)
    }

    /// Per-event wire ceiling for a GET SSE stream (the tool-result wire cap).
    fn wire_cap(&self) -> usize {
        self.signal_state.limits().tool_result_bytes
    }

    /// Cumulative wire ceiling for a GET SSE stream.
    fn stream_cumulative_cap(&self) -> usize {
        self.signal_state.limits().stream_cumulative_cap
    }

    /// Wire and preparse ceilings reserved by the Responses budget, if any.
    fn budgeted_limits(&self) -> Option<McpBudgetedCallLimits> {
        self.signal_state.limits().budgeted
    }

    /// Select the wire byte ceiling for one outbound message.
    ///
    /// `tools/call` responses use the configured tool-result ceiling; every other
    /// exchange (`initialize`, `tools/list`, notifications, ...) is bounded to the
    /// control ceiling so an untrusted server cannot exhaust proxy memory on the
    /// control plane.
    fn response_limit(&self, message: &ClientJsonRpcMessage) -> usize {
        match message {
            ClientJsonRpcMessage::Request(request) if matches!(request.request, ClientRequest::CallToolRequest(_)) => {
                self.wire_cap()
            },
            _ => self.control_response_limit(),
        }
    }

    /// Shared control-plane bound for POST replies and session DELETE cleanup.
    pub(super) fn control_response_limit(&self) -> usize {
        self.budgeted_limits()
            .map_or(self.control_bytes, |limits| self.control_bytes.min(limits.wire_limit))
    }

    /// Reject compact JSON trees before rmcp allocates parsed nodes.
    fn admit_json_parse(
        &self,
        bytes: &[u8],
        signal: &Arc<OnceLock<TransportSignal>>,
    ) -> Result<(), StreamableHttpError<McpTransportError>> {
        admit_json_parse_charge(
            bytes,
            self.budgeted_limits().map(|limits| limits.parse_charge_limit),
            signal,
        )
    }

    /// Prepare and validate the dial for `uri` — SSRF/DNS validation, upstream
    /// staging, and executor construction — returning the staged executor,
    /// request, extensions, and deadline for the caller to run.
    #[expect(
        clippy::too_many_lines,
        reason = "linear prepare/validate/dial sequence reads clearest inline"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "method/uri/body/headers/limit describe one dial call"
    )]
    async fn prepare_staged_request(
        &self,
        method: Method,
        uri: &str,
        body: Bytes,
        headers: HeaderMap,
        signal: &Arc<OnceLock<TransportSignal>>,
    ) -> Result<(SubRequest, RequestExtensions, Instant), StreamableHttpError<McpTransportError>> {
        let deadline = self.callout.deadline(Instant::now(), self.step_timeout);
        let mut extensions = RequestExtensions::default();
        match &self.target {
            DialTarget::Url(resolution_policy) => {
                let allow_private = self.callout.allow_private;
                let target = match prepare_url_target_with_policy(
                    uri,
                    deadline,
                    move |addrs| ssrf_validate(addrs, allow_private),
                    *resolution_policy,
                )
                .await
                {
                    Ok(target) => target,
                    Err(error) => {
                        if let Some(classification) = prepare_error_signal(&error) {
                            // First signal wins; the free-standing caller reconstructs the
                            // typed hard rejection (SSRF or invalid target) after rmcp
                            // discards the transport error (see `transport_signal_error`).
                            // Transient failures (DNS, deadline) record nothing and fall
                            // back to the caller's generic connection error.
                            signal.get_or_init(|| classification);
                        }
                        return Err(map_prepare_error(&error));
                    },
                };
                let staged = StagedUpstream::from_prepared_target(&target)
                    .map_err(|_error| StreamableHttpError::Client(McpTransportError::Setup))?;
                // Stage the validated dial target (and its DNS-failover set) so the
                // executor seeds the nested context's upstream before the request
                // phase. The bound outbound pipeline never selects the upstream.
                extensions.insert(staged);
                extensions.insert(StagedUpstreamFallback::from_prepared_target(&target));
            },
            // The chain selects the destination (cluster, endpoint pin, TLS,
            // and private-address policy come from that cluster).
            DialTarget::ChainSelects => {
                // Only a Core-bound `outbound_chain` can select the
                // destination; the selector-only pipeline never does.
                if matches!(self.callout.dispatch, McpDispatch::Pipeline { .. }) {
                    tracing::warn!("mcp broker_path connector has no outbound_chain to select its destination");
                    return Err(StreamableHttpError::Client(McpTransportError::Setup));
                }
            },
            DialTarget::Chain(stage) => stage.stage(&mut extensions),
        }
        let origin = origin_form(uri).map_err(StreamableHttpError::Client)?;
        let mut headers = headers;
        if self.callout.route == EntryRoute::ClientServer && matches!(self.target, DialTarget::Url(_)) {
            // A request-named server's `Host` is set before its chain runs, so
            // `policy` there sees the destination host. Core supplies `Host`
            // only after the chain's request filters.
            headers.insert(http::header::HOST, url_host(uri).map_err(StreamableHttpError::Client)?);
        }

        let request = SubRequest {
            method,
            uri: origin,
            headers,
            body,
        };
        if let Some(owner) = self.owner.as_ref() {
            extensions.insert(owner.clone());
        }
        if let Some(trace_context) = self.callout.trace_context.as_ref() {
            extensions.insert(trace_context.clone());
        }
        Ok((request, extensions, deadline))
    }

    /// Prepare `uri` and run one exchange through the callout's chain.
    #[expect(clippy::large_stack_frames, reason = "executor futures are inherently large")]
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "method/uri/body/headers/limit/mode describe one dial call, one arm per dispatch kind"
    )]
    async fn dispatch(
        &self,
        method: Method,
        uri: &str,
        body: Bytes,
        headers: HeaderMap,
        max_response_bytes: usize,
        mode: SubRequestResponseMode,
        signal: &Arc<OnceLock<TransportSignal>>,
    ) -> Result<CalloutOutcome, StreamableHttpError<McpTransportError>> {
        let (request, mut extensions, deadline) =
            self.prepare_staged_request(method, uri, body, headers, signal).await?;
        let outcome = match &self.callout.dispatch {
            McpDispatch::Bound(client) => {
                Box::pin(client.send(&request, extensions, Some(mode), max_response_bytes, deadline))
                    .await
                    .map(|sent| sent.outcome)
            },
            McpDispatch::Pipeline {
                client,
                downstream,
                pipeline,
                depth,
            } => {
                stage_pipeline_mode(pipeline, mode, &mut extensions);
                let executor = FilteredSubrequestExecutor::for_callout(
                    client.clone(),
                    downstream.as_ref().clone(),
                    *depth,
                    max_response_bytes,
                    self.step_timeout,
                );
                Box::pin(executor.run_classified(pipeline, &request, extensions, deadline)).await
            },
            McpDispatch::Refused => {
                tracing::warn!("mcp request-named server refused: the filter has no client_server_chain");
                return Err(StreamableHttpError::Client(McpTransportError::Setup));
            },
        };
        outcome.map_err(|_error| StreamableHttpError::Client(McpTransportError::Transport))
    }

    /// Prepare, validate, and dial `uri`, returning the buffered response.
    ///
    /// SSRF/DNS validation, TLS/SNI, Host binding, and the response-size ceiling
    /// are enforced by [`prepare_url_target_with_policy`] and the executor.
    #[expect(
        clippy::too_many_arguments,
        reason = "method/uri/body/headers/limit describe one dial call"
    )]
    pub(super) async fn execute(
        &self,
        method: Method,
        uri: &str,
        body: Bytes,
        headers: HeaderMap,
        max_response_bytes: usize,
        signal: &Arc<OnceLock<TransportSignal>>,
    ) -> Result<SubResponse, StreamableHttpError<McpTransportError>> {
        let outcome = Box::pin(self.dispatch(
            method,
            uri,
            body,
            headers,
            max_response_bytes,
            SubRequestResponseMode::Buffered,
            signal,
        ))
        .await?;
        match outcome {
            CalloutOutcome::Response(CalloutResponse::Buffered(response)) => Ok(response),
            CalloutOutcome::ResponseTooLarge { actual, limit } => {
                tracing::debug!(actual = ?actual, limit, "mcp callout response exceeded size limit");
                // First signal wins; the caller reads this back after rmcp
                // discards the typed error (see `transport_signal_error`).
                signal.get_or_init(|| TransportSignal::ResponseTooLarge { limit });
                Err(StreamableHttpError::Client(McpTransportError::ResponseTooLarge))
            },
            // A single request/response MCP exchange never selects streaming, and
            // `CalloutOutcome` is `#[non_exhaustive]`: fail closed on any other
            // outcome (streaming or a future variant).
            _ => Err(StreamableHttpError::Client(McpTransportError::Transport)),
        }
    }

    /// Build the header map for a POST message, injecting Accept, Content-Type,
    /// and the optional session-id header.
    #[expect(
        clippy::unused_self,
        reason = "method form matches the refactored post_message call site"
    )]
    fn build_post_headers(
        &self,
        mut headers: HeaderMap,
        session_id: Option<&str>,
    ) -> Result<HeaderMap, StreamableHttpError<McpTransportError>> {
        headers.insert(
            http::header::ACCEPT,
            HeaderValue::from_static("text/event-stream, application/json"),
        );
        headers.insert(http::header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(session) = session_id {
            let value = HeaderValue::from_str(session)
                .map_err(|_error| StreamableHttpError::Client(McpTransportError::InvalidStatus))?;
            headers.insert(session_id_header(), value);
        }
        Ok(headers)
    }

    /// Build the header map for a GET stream, injecting Accept, session-id, and
    /// optional Last-Event-ID for resumption.
    #[expect(
        clippy::unused_self,
        reason = "method form matches the get_stream_with_max_sse_event_size call site"
    )]
    fn build_get_stream_headers(
        &self,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        session_id: Option<&Arc<str>>,
        last_event_id: Option<&str>,
    ) -> Result<HeaderMap, StreamableHttpError<McpTransportError>> {
        let mut headers = build_request_headers(auth_header, custom_headers)?;
        // GET SSE streams accept only text/event-stream.
        headers.insert(http::header::ACCEPT, HeaderValue::from_static("text/event-stream"));
        if let Some(session) = session_id {
            let value = HeaderValue::from_str(session)
                .map_err(|_error| StreamableHttpError::Client(McpTransportError::InvalidStatus))?;
            headers.insert(session_id_header(), value);
        }
        if let Some(id) = last_event_id {
            // Set from the rmcp-owned resumption cursor; a caller-supplied
            // Last-Event-ID was already rejected by build_request_headers.
            let value = HeaderValue::from_str(id)
                .map_err(|_error| StreamableHttpError::Client(McpTransportError::InvalidStatus))?;
            headers.insert(HEADER_LAST_EVENT_ID, value);
        }
        Ok(headers)
    }

    /// Classify a GET stream response into an rmcp SSE stream or a hard rejection.
    ///
    /// For the `200 text/event-stream` forward path, the body is moved into the
    /// SSE adapter and ownership transfers to the returned stream. For every other
    /// classification (405, 404, any non-SSE success), the body is cancelled
    /// before the error is returned.
    #[expect(
        clippy::too_many_lines,
        reason = "response classification mirrors the rmcp reference client"
    )]
    async fn classify_get_stream_response(
        &self,
        response: SubResponse,
        body: Option<Box<dyn StreamingResponseBody>>,
        signal: crate::mcp_client::sse_adapter::SseSignalTarget,
    ) -> Result<BoxStream<'static, Result<Sse, SseError>>, StreamableHttpError<McpTransportError>> {
        let status = StatusCode::from_u16(response.status)
            .map_err(|_error| StreamableHttpError::Client(McpTransportError::InvalidStatus))?;
        let content_type = response
            .headers
            .get(http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok());

        if status == StatusCode::UNAUTHORIZED
            && let Some(header) = www_authenticate(&response.headers)
        {
            if let Some(mut body) = body {
                body.cancel().await;
            }
            return Err(StreamableHttpError::AuthRequired(AuthRequiredError::new(header)));
        }
        if status == StatusCode::FORBIDDEN
            && let Some(header) = www_authenticate(&response.headers)
        {
            if let Some(mut body) = body {
                body.cancel().await;
            }
            return Err(StreamableHttpError::InsufficientScope(InsufficientScopeError::new(
                header, None,
            )));
        }

        let is_sse = status.is_success() && content_type.is_some_and(is_event_stream_content_type);
        if !is_sse {
            // 405 / 404 / any non-SSE success: this server has no GET stream.
            // best-effort cancel the forwarded body before rejecting (it is None
            // only when praxis buffered, handled by the Some guard below).
            if let Some(mut body) = body {
                body.cancel().await;
            }
            return Err(StreamableHttpError::ServerDoesNotSupportSse);
        }

        let Some(body) = body else {
            // Success + SSE content type but praxis buffered: no stream to forward.
            return Err(StreamableHttpError::ServerDoesNotSupportSse);
        };

        // The GET stream outlives the call that opened it, so it reads the
        // session's current call limits (wire cap per event, cumulative
        // backstop, preparse ceiling) for every chunk and event.
        Ok(crate::mcp_client::sse_adapter::sse_stream_from_body_with_limits(
            body,
            crate::mcp_client::sse_adapter::SseLimits::Session(Arc::clone(&self.signal_state)),
            signal,
        ))
    }

    /// Streaming twin of [`Self::execute`]: arms the callout for streaming and returns
    /// the header response plus the streaming body when praxis selected streaming.
    ///
    /// Returns `(response, None)` when the callout was buffered anyway (Blocker 5:
    /// the full buffered body is preserved on `response.body`), and records a 413
    /// signal on [`CalloutOutcome::ResponseTooLarge`].
    #[expect(
        clippy::too_many_arguments,
        reason = "method/uri/body/headers/limit describe one dial call"
    )]
    async fn execute_streaming(
        &self,
        method: Method,
        uri: &str,
        body: Bytes,
        headers: HeaderMap,
        max_response_bytes: usize,
        signal: &Arc<OnceLock<TransportSignal>>,
    ) -> Result<(SubResponse, Option<Box<dyn StreamingResponseBody>>), StreamableHttpError<McpTransportError>> {
        let outcome = Box::pin(self.dispatch(
            method,
            uri,
            body,
            headers,
            max_response_bytes,
            SubRequestResponseMode::Streaming,
            signal,
        ))
        .await?;
        match outcome {
            CalloutOutcome::Response(CalloutResponse::Streaming { response, body }) => Ok((response, Some(body))),
            CalloutOutcome::Response(CalloutResponse::Buffered(response)) => Ok((response, None)),
            CalloutOutcome::ResponseTooLarge { actual, limit } => {
                tracing::debug!(actual = ?actual, limit, "mcp streaming callout response exceeded size limit");
                signal.get_or_init(|| TransportSignal::ResponseTooLarge { limit });
                Err(StreamableHttpError::Client(McpTransportError::ResponseTooLarge))
            },
            _ => Err(StreamableHttpError::Client(McpTransportError::Transport)),
        }
    }

    /// Classify a streaming POST response into an rmcp post response.
    ///
    /// For the `200 text/event-stream` forward path, the body is moved into the
    /// SSE adapter and ownership transfers to the returned stream. For every other
    /// classification (ack, error, buffered JSON), the body is cancelled or drained
    /// before the result is returned.
    #[expect(
        clippy::too_many_lines,
        reason = "response classification mirrors the rmcp reference client"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "response + budget args match the buffered ladder"
    )]
    async fn classify_streaming_post_response(
        &self,
        response: SubResponse,
        mut body: Box<dyn StreamingResponseBody>,
        session_was_attached: bool,
        per_event_cap: usize,
        max_sse_event_size: usize,
        signal: Arc<OnceLock<TransportSignal>>,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<McpTransportError>> {
        let status = StatusCode::from_u16(response.status)
            .map_err(|_error| StreamableHttpError::Client(McpTransportError::InvalidStatus))?;

        if status == StatusCode::UNAUTHORIZED
            && let Some(header) = www_authenticate(&response.headers)
        {
            body.cancel().await;
            return Err(StreamableHttpError::AuthRequired(AuthRequiredError::new(header)));
        }
        if status == StatusCode::FORBIDDEN
            && let Some(header) = www_authenticate(&response.headers)
        {
            body.cancel().await;
            return Err(StreamableHttpError::InsufficientScope(InsufficientScopeError::new(
                header, None,
            )));
        }
        if matches!(status, StatusCode::ACCEPTED | StatusCode::NO_CONTENT) {
            body.cancel().await;
            return Ok(StreamableHttpPostResponse::Accepted);
        }
        if status == StatusCode::NOT_FOUND && session_was_attached {
            body.cancel().await;
            return Err(StreamableHttpError::SessionExpired);
        }

        let session_id_out = response
            .headers
            .get(session_id_header())
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let content_type = response
            .headers
            .get(http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);

        if !status.is_success() {
            // Mirror the buffered classifier: surface a structured JSON-RPC error
            // to the client instead of collapsing every failure to a generic
            // "HTTP {status}". Bound the error body by the control ceiling and,
            // unlike the success drain, record NO size signal — an oversize or
            // unparseable error body falls back to the HTTP status, never a
            // spurious 413 (see collect_capped). Exactly one of the two branches
            // cancels the body.
            if content_type.as_deref().is_some_and(is_json_content_type) {
                if let Some(bytes) = collect_capped(&mut body, MAX_CONTROL_RESPONSE_BYTES.min(per_event_cap)).await
                    && error_body_fits_parse_charge(
                        &bytes,
                        self.budgeted_limits().map(|limits| limits.parse_charge_limit),
                    )
                    && let Some(message) = parse_json_rpc_error(&String::from_utf8_lossy(&bytes))
                {
                    return Ok(StreamableHttpPostResponse::Json(message, session_id_out));
                }
            } else {
                drain_body(&mut body).await;
            }
            return Err(StreamableHttpError::UnexpectedServerResponse(
                format!("HTTP {status}").into(),
            ));
        }

        match content_type.as_deref() {
            Some(ct) if is_event_stream_content_type(ct) => {
                let sse = crate::mcp_client::sse_adapter::sse_stream_from_body_with_budget(
                    body,
                    per_event_cap,
                    per_event_cap, // POST cumulative == per-message ceiling (F3: both from response_limit)
                    // rmcp's `config.max_sse_event_size` is an outer backstop only; raise it to
                    // the per-message cap so it never clamps the per-event bound below it.
                    max_sse_event_size.max(per_event_cap),
                    Arc::clone(&signal).into(),
                    self.budgeted_limits().map(|limits| limits.parse_charge_limit),
                );
                Ok(StreamableHttpPostResponse::Sse(sse, session_id_out))
            },
            Some(ct) if is_json_content_type(ct) => {
                // A streaming JSON body: buffer it (bounded by the per-message cap,
                // failing closed on oversize or a transport error) and parse the
                // terminal message. A Request always needs a reply, so an
                // unparseable body is a typed UnexpectedServerResponse, never an
                // Accepted ack (which is reserved for one-way messages).
                let buffered = collect_body(&mut body, per_event_cap, &signal).await?;
                self.admit_json_parse(&buffered, &signal)?;
                match serde_json::from_slice::<ServerJsonRpcMessage>(&buffered) {
                    Ok(message) => Ok(StreamableHttpPostResponse::Json(message, session_id_out)),
                    Err(_error) => Err(StreamableHttpError::UnexpectedServerResponse(
                        "streaming JSON response was not a valid JSON-RPC message".into(),
                    )),
                }
            },
            other => {
                body.cancel().await;
                Err(StreamableHttpError::UnexpectedContentType(other.map(str::to_owned)))
            },
        }
    }

    /// Send one JSON-RPC message as a streaming-armed POST and return the
    /// response head with its body, before any status classification.
    ///
    /// `base` carries the caller's headers; the transport adds `Accept`,
    /// `Content-Type`, and the session id. Pair with
    /// [`Self::classify_post_response`].
    #[expect(
        clippy::too_many_arguments,
        reason = "uri, message, session, headers, and signal describe one POST"
    )]
    pub(super) async fn send_streaming_post(
        &self,
        uri: &str,
        message: &ClientJsonRpcMessage,
        session_id: Option<&str>,
        base: HeaderMap,
        signal: &Arc<OnceLock<TransportSignal>>,
    ) -> Result<(SubResponse, Option<Box<dyn StreamingResponseBody>>), StreamableHttpError<McpTransportError>> {
        let headers = self.build_post_headers(base, session_id)?;
        let max_response_bytes = self.response_limit(message);
        let body =
            serde_json::to_vec(message).map_err(|_error| StreamableHttpError::Client(McpTransportError::Serialize))?;
        self.execute_streaming(
            Method::POST,
            uri,
            Bytes::from(body),
            headers,
            streaming_executor_backstop(max_response_bytes),
            signal,
        )
        .await
    }

    /// Classify a POST response from [`Self::send_streaming_post`] into an rmcp
    /// post response, streaming SSE bodies and buffering JSON ones.
    #[expect(
        clippy::too_many_arguments,
        reason = "response, request, and limits describe one classification"
    )]
    pub(super) async fn classify_post_response(
        &self,
        response: SubResponse,
        body: Option<Box<dyn StreamingResponseBody>>,
        message: &ClientJsonRpcMessage,
        session_was_attached: bool,
        max_sse_event_size: usize,
        signal: Arc<OnceLock<TransportSignal>>,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<McpTransportError>> {
        match body {
            // Blocker 5: praxis buffered anyway; classify the full buffered response.
            None => classify_buffered_post_response(
                response,
                message,
                session_was_attached,
                self.budgeted_limits().map(|limits| limits.parse_charge_limit),
                &signal,
            ),
            Some(streaming_body) => {
                self.classify_streaming_post_response(
                    response,
                    streaming_body,
                    session_was_attached,
                    self.response_limit(message),
                    max_sse_event_size,
                    signal,
                )
                .await
            },
        }
    }
}

impl StreamableHttpClient for McpSubrequestClient {
    type Error = McpTransportError;

    async fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<McpTransportError>> {
        let session_was_attached = session_id.is_some();
        let base = build_request_headers(auth_header, custom_headers)?;
        let headers = self.build_post_headers(base, session_id.as_deref())?;
        let max_response_bytes = self.response_limit(&message);
        let signal = self.signal_handle();
        let body =
            serde_json::to_vec(&message).map_err(|_error| StreamableHttpError::Client(McpTransportError::Serialize))?;
        let response = Box::pin(self.execute(
            Method::POST,
            &uri,
            Bytes::from(body),
            headers,
            max_response_bytes,
            &signal,
        ))
        .await?;
        classify_buffered_post_response(
            response,
            &message,
            session_was_attached,
            self.budgeted_limits().map(|limits| limits.parse_charge_limit),
            &signal,
        )
    }

    async fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<(), StreamableHttpError<McpTransportError>> {
        let mut headers = build_request_headers(auth_header, custom_headers)?;
        let value = HeaderValue::from_str(&session_id)
            .map_err(|_error| StreamableHttpError::Client(McpTransportError::InvalidStatus))?;
        headers.insert(session_id_header(), value);

        let signal = Arc::new(OnceLock::new());
        let response = Box::pin(self.execute(
            Method::DELETE,
            &uri,
            Bytes::new(),
            headers,
            self.control_response_limit(),
            &signal,
        ))
        .await?;
        let status = StatusCode::from_u16(response.status)
            .map_err(|_error| StreamableHttpError::Client(McpTransportError::InvalidStatus))?;
        // A server that does not support session deletion is not an error.
        if status == StatusCode::METHOD_NOT_ALLOWED {
            return Ok(());
        }
        if status.is_success() {
            Ok(())
        } else {
            Err(StreamableHttpError::UnexpectedServerResponse(
                format!("HTTP {status}").into(),
            ))
        }
    }

    async fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<BoxStream<'static, Result<Sse, SseError>>, StreamableHttpError<McpTransportError>> {
        self.get_stream_with_max_sse_event_size(
            uri,
            session_id,
            last_event_id,
            auth_header,
            custom_headers,
            DEFAULT_MAX_SSE_EVENT_SIZE,
        )
        .await
    }

    async fn get_stream_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        // rmcp's outer backstop never binds: the session's tool-result wire
        // cap is the authoritative per-event bound for the GET stream.
        _max_sse_event_size: usize,
    ) -> Result<BoxStream<'static, Result<Sse, SseError>>, StreamableHttpError<McpTransportError>> {
        let headers = self.build_get_stream_headers(
            auth_header,
            custom_headers,
            session_id.as_ref(),
            last_event_id.as_deref(),
        )?;
        // Standalone GET failures belong to the idle stream, not the next tool
        // POST. Keep their signal generation detached from the reusable call
        // state so they cannot poison later error classification.
        let signal = Arc::new(OnceLock::new());
        let (response, body) = self
            .execute_streaming(
                Method::GET,
                &uri,
                Bytes::new(),
                headers,
                streaming_executor_backstop(self.stream_cumulative_cap()),
                &signal,
            )
            .await?;
        self.classify_get_stream_response(
            response,
            body,
            crate::mcp_client::sse_adapter::SseSignalTarget::Active(Arc::clone(&self.signal_state)),
        )
        .await
    }

    async fn post_message_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<McpTransportError>> {
        // Only client Requests can produce a streaming SSE result worth forwarding
        // incrementally. Notifications / responses / errors are one-way; keep them
        // on the unchanged buffered ack ladder.
        if !matches!(message, ClientJsonRpcMessage::Request(_)) {
            return self
                .post_message(uri, message, session_id, auth_header, custom_headers)
                .await;
        }

        let base = build_request_headers(auth_header, custom_headers)?;
        let signal = self.signal_handle();
        let (response, maybe_body) = self
            .send_streaming_post(&uri, &message, session_id.as_deref(), base, &signal)
            .await?;
        self.classify_post_response(
            response,
            maybe_body,
            &message,
            session_id.is_some(),
            max_sse_event_size,
            signal,
        )
        .await
    }
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

/// Reject a JSON payload before rmcp builds its object tree.
fn admit_json_parse_charge(
    bytes: &[u8],
    parse_charge_limit: Option<usize>,
    signal: &Arc<OnceLock<TransportSignal>>,
) -> Result<(), StreamableHttpError<McpTransportError>> {
    if let Some(limit) = parse_charge_limit
        && mcp_result_charge(bytes).is_none_or(|charge| charge > limit)
    {
        signal.get_or_init(|| TransportSignal::ResponseTooLarge { limit });
        return Err(StreamableHttpError::Client(McpTransportError::ResponseTooLarge));
    }
    Ok(())
}

/// Whether a non-2xx error body is small enough to attempt JSON-RPC error
/// parsing under the budgeted parse-charge limit.
///
/// Unlike [`admit_json_parse_charge`], a body over the limit is NOT a 413 and
/// records NO size signal: an oversize (or `mcp_result_charge`-incomputable) error
/// body is simply left unparsed so the response falls back to its upstream HTTP
/// status, rather than masking that status with a spurious `ResponseTooLarge`.
fn error_body_fits_parse_charge(bytes: &[u8], parse_charge_limit: Option<usize>) -> bool {
    match parse_charge_limit {
        Some(limit) => mcp_result_charge(bytes).is_some_and(|charge| charge <= limit),
        None => true,
    }
}

/// Classify a fully buffered POST response into an rmcp post response.
/// Verbatim the ladder previously inlined in `post_message`.
#[expect(
    clippy::too_many_lines,
    reason = "response classification mirrors the rmcp reference client"
)]
#[expect(
    clippy::needless_pass_by_value,
    reason = "takes ownership to match the buffered execute return and the Blocker-5 fallback"
)]
fn classify_buffered_post_response(
    response: SubResponse,
    message: &ClientJsonRpcMessage,
    session_was_attached: bool,
    parse_charge_limit: Option<usize>,
    signal: &Arc<OnceLock<TransportSignal>>,
) -> Result<StreamableHttpPostResponse, StreamableHttpError<McpTransportError>> {
    let status = StatusCode::from_u16(response.status)
        .map_err(|_error| StreamableHttpError::Client(McpTransportError::InvalidStatus))?;

    if status == StatusCode::UNAUTHORIZED
        && let Some(header) = www_authenticate(&response.headers)
    {
        return Err(StreamableHttpError::AuthRequired(AuthRequiredError::new(header)));
    }
    if status == StatusCode::FORBIDDEN
        && let Some(header) = www_authenticate(&response.headers)
    {
        return Err(StreamableHttpError::InsufficientScope(InsufficientScopeError::new(
            header, None,
        )));
    }
    if matches!(status, StatusCode::ACCEPTED | StatusCode::NO_CONTENT) {
        return Ok(StreamableHttpPostResponse::Accepted);
    }
    if status == StatusCode::NOT_FOUND && session_was_attached {
        return Err(StreamableHttpError::SessionExpired);
    }

    let session_id_out = response
        .headers
        .get(session_id_header())
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let content_type = response
        .headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);

    // A framing-only success for a one-way client message is an ack.
    if status.is_success()
        && response.body.is_empty()
        && matches!(
            message,
            ClientJsonRpcMessage::Notification(_) | ClientJsonRpcMessage::Response(_) | ClientJsonRpcMessage::Error(_)
        )
    {
        return Ok(StreamableHttpPostResponse::Accepted);
    }

    if !status.is_success() {
        // Unlike the success drain, a non-2xx error body never records a size
        // signal or 413s: when it exceeds the parse-charge limit it is left
        // unparsed and the response falls back to its HTTP status (mirrors the
        // streaming arm).
        if content_type.as_deref().is_some_and(is_json_content_type)
            && error_body_fits_parse_charge(&response.body, parse_charge_limit)
        {
            let body = String::from_utf8_lossy(&response.body);
            if let Some(message) = parse_json_rpc_error(&body) {
                return Ok(StreamableHttpPostResponse::Json(message, session_id_out));
            }
        }
        return Err(StreamableHttpError::UnexpectedServerResponse(
            format!("HTTP {status}").into(),
        ));
    }

    match content_type.as_deref() {
        Some(content_type) if is_event_stream_content_type(content_type) => {
            match parse_buffered_sse_terminal(&response.body, parse_charge_limit, signal)? {
                Some(message) => Ok(StreamableHttpPostResponse::Json(message, session_id_out)),
                None => Err(StreamableHttpError::UnexpectedServerResponse(
                    "buffered SSE stream contained no JSON-RPC message".into(),
                )),
            }
        },
        Some(content_type) if is_json_content_type(content_type) => {
            admit_json_parse_charge(&response.body, parse_charge_limit, signal)?;
            match serde_json::from_slice::<ServerJsonRpcMessage>(&response.body) {
                Ok(message) => Ok(StreamableHttpPostResponse::Json(message, session_id_out)),
                // A Request always needs a reply; an unparseable body is a typed
                // UnexpectedServerResponse, never an Accepted ack (which is
                // reserved for one-way messages).
                Err(_error) => Err(StreamableHttpError::UnexpectedServerResponse(
                    "buffered JSON response was not a valid JSON-RPC message".into(),
                )),
            }
        },
        other => Err(StreamableHttpError::UnexpectedContentType(other.map(str::to_owned))),
    }
}

/// Stage the response mode for one exchange through a bound pipeline.
///
/// Core applies the staged mode, so the chain needs no selector. A chain that
/// buffers response bodies reads every reply whole, since core fails a
/// streaming callout on such a chain.
fn stage_pipeline_mode(
    pipeline: &FilterPipeline,
    requested: SubRequestResponseMode,
    extensions: &mut RequestExtensions,
) {
    let buffers = matches!(
        pipeline.body_capabilities().response_body_mode,
        praxis_filter::BodyMode::StreamBuffer { .. }
    );
    let mode = if buffers {
        SubRequestResponseMode::Buffered
    } else {
        requested
    };
    extensions.insert(StagedResponseMode(mode));
    if mode == SubRequestResponseMode::Streaming {
        extensions.insert(McpStreamingRequested);
    }
}

/// Drain a streaming body to completion, discarding all chunks.
async fn drain_body(body: &mut Box<dyn StreamingResponseBody>) {
    while let Ok(Some(_chunk)) = body.next_chunk().await {}
    body.cancel().await;
}

/// Collect a streaming body into a single `Bytes` buffer, failing closed.
///
/// Accumulates chunks into one bounded [`bytes::BytesMut`] and enforces a local
/// byte `cap`. A chunk that would exceed it is rejected before being copied.
/// On overflow the size signal is recorded into
/// `signal` (first wins) so the typed 413 survives rmcp's opaque error mapping,
/// the body is cancelled, and a typed [`McpTransportError::ResponseTooLarge`] is
/// returned — never the truncated buffer.
///
/// A `next_chunk()` error also fails closed the same way. On this armed
/// streaming-JSON drain the body is wrapped at the loosened `2×` executor
/// backstop specifically so that response *size* is the dominant failure mode:
/// praxis withholds an oversize chunk as an opaque error, so mapping any
/// `next_chunk()` error to `ResponseTooLarge` keeps the typed 413. Conflating a
/// rare genuine transport error with a 413 on this path is still fail-closed and
/// never turns an error into a success. Clean EOF (`Ok(None)`) cancels the body
/// and returns the buffered bytes.
async fn collect_body(
    body: &mut Box<dyn StreamingResponseBody>,
    cap: usize,
    signal: &Arc<OnceLock<TransportSignal>>,
) -> Result<Bytes, StreamableHttpError<McpTransportError>> {
    let mut buf = bytes::BytesMut::new();
    loop {
        match body.next_chunk().await {
            Ok(Some(chunk)) => {
                if buf.len().checked_add(chunk.len()).is_none_or(|total| total > cap) {
                    signal.get_or_init(|| TransportSignal::ResponseTooLarge { limit: cap });
                    body.cancel().await;
                    return Err(StreamableHttpError::Client(McpTransportError::ResponseTooLarge));
                }
                buf.extend_from_slice(&chunk);
            },
            Ok(None) => {
                body.cancel().await;
                return Ok(buf.freeze());
            },
            Err(_error) => {
                // The armed streaming body withholds an oversize chunk at the 2x
                // executor backstop as an opaque error; on this drain size is the
                // dominant failure mode, so any next_chunk error fails closed as a
                // 413. This never yields a false success and never returns the
                // partial buffer.
                signal.get_or_init(|| TransportSignal::ResponseTooLarge { limit: cap });
                body.cancel().await;
                return Err(StreamableHttpError::Client(McpTransportError::ResponseTooLarge));
            },
        }
    }
}

/// Collect a non-2xx error body into a bounded buffer for structured-error
/// extraction, without recording a size signal.
///
/// Distinct from [`collect_body`] on purpose: on the error path an oversize or
/// truncated body must NOT surface as a 413. This helper takes no signal handle —
/// so it structurally cannot record [`TransportSignal::ResponseTooLarge`] — and
/// returns [`None`] before copying an overflowing chunk or on a `next_chunk()` error,
/// letting the caller fall back to the true HTTP status. The body is cancelled in
/// every case; a clean EOF within `cap` returns `Some(bytes)`.
async fn collect_capped(body: &mut Box<dyn StreamingResponseBody>, cap: usize) -> Option<Bytes> {
    let mut buf = bytes::BytesMut::new();
    loop {
        match body.next_chunk().await {
            Ok(Some(chunk)) => {
                if buf.len().checked_add(chunk.len()).is_none_or(|total| total > cap) {
                    body.cancel().await;
                    return None;
                }
                buf.extend_from_slice(&chunk);
            },
            Ok(None) => {
                body.cancel().await;
                return Some(buf.freeze());
            },
            Err(_error) => {
                body.cancel().await;
                return None;
            },
        }
    }
}

/// Merge caller custom headers and an optional bearer token into a header map.
///
/// Reserved Streamable-HTTP headers (`Accept`, `Mcp-Session-Id`,
/// `Last-Event-ID`) are rejected before insertion: the transport sets them from
/// trusted state (content negotiation, the `rmcp`-owned session token, and — for
/// GET resumption — the last event id), so a caller-supplied value could
/// otherwise select or fix a session or override content negotiation. This
/// mirrors `rmcp`'s own reqwest transport, which fails closed on the same set.
///
/// # Errors
///
/// Returns [`StreamableHttpError::ReservedHeaderConflict`] if a caller header is
/// reserved, or [`StreamableHttpError::Client`] with
/// [`McpTransportError::InvalidStatus`] if the auth token is not a valid header
/// value.
fn build_request_headers(
    auth_header: Option<String>,
    custom_headers: HashMap<HeaderName, HeaderValue>,
) -> Result<HeaderMap, StreamableHttpError<McpTransportError>> {
    let mut headers = HeaderMap::new();
    for (name, value) in custom_headers {
        if is_reserved_streamable_http_header(&name) {
            return Err(StreamableHttpError::ReservedHeaderConflict(name.to_string()));
        }
        headers.insert(name, value);
    }
    if let Some(token) = auth_header {
        let value = HeaderValue::from_str(&format!("Bearer {token}"))
            .map_err(|_error| StreamableHttpError::Client(McpTransportError::InvalidStatus))?;
        headers.insert(http::header::AUTHORIZATION, value);
    }
    Ok(headers)
}

/// Whether `name` is a reserved Streamable-HTTP header the transport owns.
///
/// Matches `Accept`, `Mcp-Session-Id`, and `Last-Event-ID` case-insensitively.
/// `MCP-Protocol-Version` is deliberately *not* reserved: callers may pin it.
fn is_reserved_streamable_http_header(name: &HeaderName) -> bool {
    name == http::header::ACCEPT
        || name.as_str().eq_ignore_ascii_case(HEADER_SESSION_ID)
        || name.as_str().eq_ignore_ascii_case(HEADER_LAST_EVENT_ID)
}

/// Extract a `WWW-Authenticate` header value, if present and printable.
fn www_authenticate(headers: &HeaderMap) -> Option<String> {
    headers
        .get(http::header::WWW_AUTHENTICATE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

/// Compute the origin-form request target (path + query) for `url`.
///
/// # Errors
///
/// Returns [`McpTransportError::Target`] if the URL or its path/query cannot be
/// parsed into a URI.
fn origin_form(url: &str) -> Result<http::Uri, McpTransportError> {
    let uri: http::Uri = url.parse().map_err(|_error| McpTransportError::Target)?;
    let path_and_query = uri.path_and_query().map_or("/", http::uri::PathAndQuery::as_str);
    path_and_query.parse().map_err(|_error| McpTransportError::Target)
}

/// The `Host` value for an absolute MCP URL: its host and, when present, its
/// port. Never carries userinfo.
fn url_host(url: &str) -> Result<HeaderValue, McpTransportError> {
    let uri: http::Uri = url.parse().map_err(|_error| McpTransportError::Target)?;
    let host = uri.host().ok_or(McpTransportError::Target)?;
    let value = match uri.port_u16() {
        Some(port) => HeaderValue::from_str(&format!("{host}:{port}")),
        None => HeaderValue::from_str(host),
    };
    value.map_err(|_error| McpTransportError::Target)
}

/// Read back a recorded transport signal as a caller-facing [`McpClientError`],
/// if one was observed on the callout.
///
/// `rmcp` discards the typed [`McpTransportError`] the transport returns, so a
/// [`CalloutOutcome::ResponseTooLarge`] classification or an SSRF address
/// rejection is recorded out-of-band in the client's signal [`OnceLock`] (see
/// [`McpSubrequestClient::signal_handle`]) and read back here after the rmcp
/// `serve`/pagination call fails. Returns [`None`] when no signal was recorded,
/// so the caller can fall back to its generic connection error. `url` carries the
/// credential-safe display URL for the surfaced error.
pub(crate) fn transport_signal_error(
    signal: &OnceLock<TransportSignal>,
    url: &McpDisplayUrl,
) -> Option<McpClientError> {
    match signal.get()? {
        TransportSignal::ResponseTooLarge { limit } => Some(McpClientError::ResponseTooLarge {
            url: url.clone(),
            limit: *limit,
        }),
        TransportSignal::SsrfBlocked => Some(super::ssrf_blocked(url.clone(), super::SSRF_BLOCK_REASON)),
        TransportSignal::TargetRejected => Some(McpClientError::InvalidTarget { url: url.clone() }),
    }
}

/// Validate an MCP target URL against scheme, credential, and SSRF policy on the
/// cache-hit path, where no dial is made.
///
/// On a cache miss the resolved addresses are validated during the actual
/// callout by [`McpSubrequestClient::execute`] (which runs the same
/// [`prepare_url_target_with_policy`] + [`ssrf_validate`] pair), so this is the *only* extra
/// DNS resolution the resolver performs — and only when a cached listing lets it
/// skip the dial entirely. Reusing [`prepare_url_target_with_policy`] makes a cache hit
/// enforce exactly the policy a live callout would: scheme/userinfo/fragment
/// rejection, DNS resolution, and the [`ssrf_validate`] address hook.
///
/// # Errors
///
/// Classifies the preparation failure exactly as the live callout would (see
/// [`classify_prepare_error`]): [`McpClientError::SsrfBlocked`] when the target
/// resolves to an address the SSRF policy refuses, [`McpClientError::InvalidTarget`]
/// for a structurally invalid or disallowed URL (bad scheme, embedded userinfo,
/// a fragment, or a malformed/disallowed host literal), or
/// [`McpClientError::Connection`] for a transient failure (DNS resolution or a
/// deadline). The URL is reduced to a credential-safe display form first.
pub(crate) async fn validate_mcp_target(
    url: &str,
    timeout: Duration,
    allow_private: bool,
    resolution_policy: UrlResolutionPolicy,
) -> Result<(), McpClientError> {
    let display_url = super::parse_display_url(url);
    let Some(deadline) = Instant::now().checked_add(timeout) else {
        return Err(McpClientError::Connection { url: display_url });
    };
    match prepare_url_target_with_policy(
        url,
        deadline,
        move |addrs| ssrf_validate(addrs, allow_private),
        resolution_policy,
    )
    .await
    {
        Ok(_target) => Ok(()),
        Err(error) => Err(classify_prepare_error(&error, display_url)),
    }
}

/// Select the DNS resolution policy for an MCP dial target by its provenance.
///
/// An operator-configured connector (`connector_id` present in the request's MCP
/// tool entry) targets an operator-managed host, so it resolves through the
/// shared DNS cache ([`UrlResolutionPolicy::OperatorCached`]). A client-selected
/// `server_url` resolves per call ([`UrlResolutionPolicy::ClientPerCall`]) so a
/// client cannot prime or probe the operator cache with a hostname it chose.
#[must_use]
pub(crate) fn mcp_resolution_policy(is_connector: bool) -> UrlResolutionPolicy {
    if is_connector {
        UrlResolutionPolicy::OperatorCached
    } else {
        UrlResolutionPolicy::ClientPerCall
    }
}

/// Classify a [`prepare_url_target_with_policy`] failure into the caller-facing
/// [`McpClientError`], distinguishing permanent target rejections that must fail
/// hard from transient dial-time failures.
///
/// Permanent rejections — an SSRF policy block ([`UrlTargetError::PolicyRejected`])
/// and a structurally invalid or disallowed URL ([`UrlTargetError::InvalidTarget`],
/// which also covers host literals rejected at parse time such as a bracketed IPv4
/// or an IPv4-mapped IPv6 address) — map to [`McpClientError::SsrfBlocked`] and
/// [`McpClientError::InvalidTarget`] respectively, so a streaming `tools/list`
/// retains its HTTP error. Transient failures (DNS resolution, a deadline, or any
/// future [`UrlTargetError`] variant) map to [`McpClientError::Connection`], which
/// a streaming listing may surface as a soft in-band lifecycle event.
///
/// This is the single source of truth shared by the cache-hit validator
/// ([`validate_mcp_target`]) and the live callout path ([`prepare_error_signal`]
/// plus [`transport_signal_error`]), guaranteeing identical failure shapes across
/// both.
fn classify_prepare_error(error: &UrlTargetError, url: McpDisplayUrl) -> McpClientError {
    match error {
        UrlTargetError::PolicyRejected(_) => super::ssrf_blocked(url, super::SSRF_BLOCK_REASON),
        UrlTargetError::InvalidTarget(_) => McpClientError::InvalidTarget { url },
        _ => McpClientError::Connection { url },
    }
}

/// Record the out-of-band [`TransportSignal`] for a [`prepare_url_target_with_policy`]
/// failure, if the failure is a permanent hard rejection.
///
/// Mirrors the permanent/transient split in [`classify_prepare_error`]: an SSRF
/// policy block and a structurally invalid target are recorded so the caller can
/// reconstruct the typed hard rejection after rmcp discards the transport error;
/// transient failures (DNS, deadline) record nothing and fall back to the caller's
/// generic [`McpClientError::Connection`].
fn prepare_error_signal(error: &UrlTargetError) -> Option<TransportSignal> {
    match error {
        UrlTargetError::PolicyRejected(_) => Some(TransportSignal::SsrfBlocked),
        UrlTargetError::InvalidTarget(_) => Some(TransportSignal::TargetRejected),
        _ => None,
    }
}

/// SSRF policy hook applied to the resolved MCP addresses.
///
/// Uses the shared AI address policy for both literal-IP and DNS-resolution
/// paths. Metadata, unspecified, and multicast destinations remain forbidden;
/// other non-public destinations follow the explicit private-target opt-in.
///
/// # Errors
///
/// Returns an opaque, credential-free error when any address is SSRF-sensitive.
fn ssrf_validate(addrs: &[SocketAddr], allow_private: bool) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let policy = AddressPolicy::from_allow_private(allow_private);
    for addr in addrs {
        if policy.blocks(&addr.ip()) {
            return Err(super::SSRF_BLOCK_REASON.into());
        }
    }
    Ok(())
}

/// Map a target-preparation failure to a credential-safe transport error.
fn map_prepare_error(error: &UrlTargetError) -> StreamableHttpError<McpTransportError> {
    match error {
        UrlTargetError::PolicyRejected(_) => StreamableHttpError::Client(McpTransportError::SsrfBlocked),
        _ => StreamableHttpError::Client(McpTransportError::Target),
    }
}

/// Whether a `Content-Type` value denotes JSON.
fn is_json_content_type(value: &str) -> bool {
    value
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .eq_ignore_ascii_case("application/json")
}

/// Parse a JSON-RPC error message from a response body, if it is one.
fn parse_json_rpc_error(body: &str) -> Option<ServerJsonRpcMessage> {
    match serde_json::from_str::<ServerJsonRpcMessage>(body) {
        Ok(message @ JsonRpcMessage::Error(_)) => Some(message),
        _ => None,
    }
}

/// Collect the concatenated `data:` payload of each SSE event in `text`.
///
/// Follows the SSE framing rules the transport needs: `data:` lines within an
/// event are joined with `\n`, and a blank line terminates the event.
fn sse_data_events(text: &str) -> Vec<String> {
    let mut events = Vec::new();
    let mut data = String::new();
    let mut has_data = false;
    for line in text.lines() {
        if line.is_empty() {
            if has_data {
                events.push(std::mem::take(&mut data));
                has_data = false;
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            if has_data {
                data.push('\n');
            }
            data.push_str(rest.strip_prefix(' ').unwrap_or(rest));
            has_data = true;
        }
    }
    if has_data {
        events.push(data);
    }
    events
}

/// Reparse a buffered SSE body to its terminal JSON-RPC message.
///
/// Returns the first `Response`/`Error` message (the terminal answer for a
/// request/response exchange), falling back to the last parseable message.
fn parse_buffered_sse_terminal(
    body: &[u8],
    parse_charge_limit: Option<usize>,
    signal: &Arc<OnceLock<TransportSignal>>,
) -> Result<Option<ServerJsonRpcMessage>, StreamableHttpError<McpTransportError>> {
    let Ok(text) = std::str::from_utf8(body) else {
        return Ok(None);
    };
    let mut last = None;
    for data in sse_data_events(text) {
        admit_json_parse_charge(data.as_bytes(), parse_charge_limit, signal)?;
        let Ok(message) = serde_json::from_str::<ServerJsonRpcMessage>(&data) else {
            continue;
        };
        if matches!(message, JsonRpcMessage::Response(_) | JsonRpcMessage::Error(_)) {
            return Ok(Some(message));
        }
        last = Some(message);
    }
    Ok(last)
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
    clippy::panic,
    reason = "tests"
)]
mod tests {
    use std::net::SocketAddr;

    use http::HeaderValue;
    use praxis_filter::builtins::TraceContextFilter;

    use super::*;
    use crate::test_utils::{make_filter_context, make_request};

    fn test_signal() -> Arc<OnceLock<TransportSignal>> {
        Arc::new(OnceLock::new())
    }

    #[test]
    fn only_broker_connector_entries_are_dialed_by_the_chain() {
        let callout = McpCallout::fabricated(false)
            .expect("fabricated callout")
            .with_broker_connectors(Arc::new(HashSet::from(["tools".to_owned()])));
        let dialed = |entry: serde_json::Value| {
            let client = McpSubrequestClient::control(
                callout.for_entry(&entry).into_owned(),
                Duration::from_secs(1),
                UrlResolutionPolicy::OperatorCached,
                None,
            );
            matches!(client.target, DialTarget::ChainSelects)
        };

        assert!(dialed(serde_json::json!({"connector_id": "tools"})));
        assert!(
            !dialed(serde_json::json!({"connector_id": "drive"})),
            "a URL connector dials by URL"
        );
        assert!(
            !dialed(serde_json::json!({"server_url": "http://mcp-broker.invalid/mcp"})),
            "a direct entry never selects chain dialing"
        );
    }

    #[tokio::test]
    async fn broker_connector_without_an_outbound_chain_fails_closed() {
        let callout = McpCallout::fabricated(false)
            .expect("fabricated callout")
            .with_broker_connectors(Arc::new(HashSet::from(["tools".to_owned()])));
        let client = McpSubrequestClient::control(
            callout
                .for_entry(&serde_json::json!({"connector_id": "tools"}))
                .into_owned(),
            Duration::from_secs(1),
            UrlResolutionPolicy::OperatorCached,
            None,
        );
        let signal = client.signal_handle();

        let prepared = client
            .prepare_staged_request(
                Method::POST,
                "http://mcp-broker.invalid/mcp",
                Bytes::new(),
                HeaderMap::new(),
                &signal,
            )
            .await;

        assert!(
            matches!(prepared, Err(StreamableHttpError::Client(McpTransportError::Setup))),
            "only a bound outbound_chain can select a broker connector's destination"
        );
    }

    #[test]
    fn mcp_resolution_policy_follows_target_provenance() {
        assert!(
            matches!(mcp_resolution_policy(true), UrlResolutionPolicy::OperatorCached),
            "an operator-configured connector must resolve through the shared cache"
        );
        assert!(
            matches!(mcp_resolution_policy(false), UrlResolutionPolicy::ClientPerCall),
            "a client-selected server_url must resolve per call, not through the operator cache"
        );
    }

    #[test]
    fn reusable_session_starts_each_exchange_with_a_pristine_signal() {
        let state = TransportSignalState::new(McpCallLimits::for_tool(1024, None));
        let prior = state.current();
        assert!(prior.set(TransportSignal::ResponseTooLarge { limit: 7 }).is_ok());

        let current = state.begin_exchange();
        assert!(
            current.get().is_none(),
            "a later call must not inherit an idle-stream or prior-call error"
        );
        assert!(
            matches!(prior.get(), Some(TransportSignal::ResponseTooLarge { limit: 7 })),
            "replacing the current generation must not mutate in-flight readers"
        );

        state.finish_exchange(&current);
        state.record_active(TransportSignal::SsrfBlocked);
        assert!(
            current.get().is_none(),
            "idle GET failures must not poison the completed call"
        );

        let next = state.begin_exchange();
        state.record_active(TransportSignal::TargetRejected);
        assert!(
            matches!(next.get(), Some(TransportSignal::TargetRejected)),
            "GET failures during a call must reach that active generation"
        );
    }

    // -- Reserved-header hygiene (codex finding: reserved MCP session header) ---

    #[test]
    fn reserved_streamable_http_headers_are_recognized_case_insensitively() {
        assert!(is_reserved_streamable_http_header(&http::header::ACCEPT));
        assert!(is_reserved_streamable_http_header(&HeaderName::from_static(
            "mcp-session-id"
        )));
        assert!(is_reserved_streamable_http_header(&HeaderName::from_static(
            "last-event-id"
        )));
        // MCP-Protocol-Version is intentionally caller-settable, not reserved.
        assert!(!is_reserved_streamable_http_header(&HeaderName::from_static(
            "mcp-protocol-version"
        )));
        assert!(!is_reserved_streamable_http_header(&HeaderName::from_static(
            "x-tenant"
        )));
    }

    #[test]
    fn build_request_headers_rejects_a_caller_supplied_session_id() {
        let mut custom = HashMap::new();
        custom.insert(
            HeaderName::from_static("mcp-session-id"),
            HeaderValue::from_static("attacker-fixed"),
        );
        let error = build_request_headers(None, custom).expect_err("reserved header must be rejected");
        assert!(
            matches!(error, StreamableHttpError::ReservedHeaderConflict(name) if name.eq_ignore_ascii_case("mcp-session-id")),
            "expected a ReservedHeaderConflict for mcp-session-id"
        );
    }

    #[test]
    fn build_request_headers_keeps_allowed_headers_and_injects_bearer() {
        let mut custom = HashMap::new();
        custom.insert(HeaderName::from_static("x-tenant"), HeaderValue::from_static("acme"));
        let headers = build_request_headers(Some("secret-token".to_owned()), custom).expect("allowed headers");
        assert_eq!(headers.get("x-tenant").unwrap(), "acme");
        assert_eq!(headers.get(http::header::AUTHORIZATION).unwrap(), "Bearer secret-token");
    }

    #[test]
    fn build_request_headers_without_auth_sets_no_authorization() {
        let headers = build_request_headers(None, HashMap::new()).expect("no headers");
        assert!(headers.get(http::header::AUTHORIZATION).is_none());
    }

    // -- SSE reparse (codex finding: SSE behavior untested by JSON path) --------

    #[test]
    fn sse_data_events_joins_multiline_data_and_splits_on_blank_lines() {
        let text = "data: line-one\ndata: line-two\n\ndata:second-event\n\n";
        assert_eq!(sse_data_events(text), vec!["line-one\nline-two", "second-event"]);
    }

    #[test]
    fn sse_data_events_emits_trailing_event_without_terminating_blank_line() {
        assert_eq!(sse_data_events("data: only\n"), vec!["only"]);
    }

    #[test]
    fn parse_buffered_sse_terminal_returns_first_response_message() {
        let body = concat!(
            "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{}}\n\n",
            "data: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n\n",
        );
        let message = parse_buffered_sse_terminal(body.as_bytes(), None, &test_signal())
            .expect("valid SSE")
            .expect("terminal response");
        assert!(matches!(message, JsonRpcMessage::Response(_)));
    }

    #[test]
    fn parse_buffered_sse_terminal_returns_error_message_as_terminal() {
        let body = "data: {\"jsonrpc\":\"2.0\",\"id\":1,\"error\":{\"code\":-32000,\"message\":\"boom\"}}\n\n";
        let message = parse_buffered_sse_terminal(body.as_bytes(), None, &test_signal())
            .expect("valid SSE")
            .expect("terminal error");
        assert!(matches!(message, JsonRpcMessage::Error(_)));
    }

    #[test]
    fn parse_buffered_sse_terminal_without_json_is_none() {
        assert!(
            parse_buffered_sse_terminal(b"data: not-json\n\n", None, &test_signal())
                .unwrap()
                .is_none()
        );
        assert!(
            parse_buffered_sse_terminal(b"", None, &test_signal())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn buffered_sse_checks_data_structure_even_when_comment_masks_raw_scan() {
        let payload = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{{\"values\":[{}]}}}}",
            vec!["0"; 100].join(",")
        );
        let body = format!(": \"\n\ndata: {payload}\n\n");
        let limit = mcp_result_charge(body.as_bytes()).unwrap();
        assert!(mcp_result_charge(payload.as_bytes()).unwrap() > limit);
        let signal = test_signal();
        assert!(matches!(
            parse_buffered_sse_terminal(body.as_bytes(), Some(limit), &signal),
            Err(StreamableHttpError::Client(McpTransportError::ResponseTooLarge))
        ));
        assert!(matches!(
            signal.get(),
            Some(TransportSignal::ResponseTooLarge { limit: actual }) if *actual == limit
        ));
    }

    // -- Content-type classification -------------------------------------------

    /// [RFC 9110 Section 8.3.1] defines media types as case-insensitive
    /// type/subtype tokens.
    ///
    /// [RFC 9110 Section 8.3.1]: https://datatracker.ietf.org/doc/html/rfc9110#section-8.3.1
    #[test]
    fn content_type_classification_is_case_insensitive_and_exact() {
        for value in [
            "application/json",
            " Application/JSON; charset=utf-8",
            "application/json ; charset=utf-8",
        ] {
            assert!(is_json_content_type(value), "expected JSON media type: {value}");
        }
        for value in ["application/jsonp", "application/json-patch+json", "text/event-stream"] {
            assert!(!is_json_content_type(value), "expected non-JSON media type: {value}");
        }

        for value in [
            "text/event-stream",
            " Text/Event-Stream; charset=utf-8",
            "text/event-stream ; charset=utf-8",
        ] {
            assert!(is_event_stream_content_type(value), "expected SSE media type: {value}");
        }
        for value in ["text/event-streamish", "text/event-stream+json", "application/json"] {
            assert!(
                !is_event_stream_content_type(value),
                "expected non-SSE media type: {value}"
            );
        }
    }

    // -- Response-limit tiers (codex finding: response-limit regressions) -------

    #[test]
    fn tool_result_wire_cap_expands_and_saturates() {
        assert_eq!(
            tool_result_wire_cap(2048),
            2048 * MAX_JSON_STRING_EXPANSION + MAX_TOOL_RESULT_ENVELOPE_BYTES
        );
        // Overflow saturates rather than wrapping to a tiny ceiling.
        assert_eq!(tool_result_wire_cap(usize::MAX), usize::MAX);
    }

    #[test]
    fn streaming_executor_backstop_doubles_and_saturates() {
        assert_eq!(streaming_executor_backstop(1000), 2000);
        assert_eq!(streaming_executor_backstop(usize::MAX), usize::MAX);
    }

    #[test]
    fn response_limit_uses_tool_cap_only_for_tools_call() {
        let client = McpSubrequestClient::for_tool(
            McpCallout::fabricated(false).expect("fabricated callout"),
            Duration::from_secs(5),
            2048,
            UrlResolutionPolicy::OperatorCached,
            None,
        );
        let call: ClientJsonRpcMessage = serde_json::from_str(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"x","arguments":{}}}"#,
        )
        .expect("deserialize tools/call");
        assert_eq!(client.response_limit(&call), tool_result_wire_cap(2048));

        let list: ClientJsonRpcMessage =
            serde_json::from_str(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
                .expect("deserialize tools/list");
        assert_eq!(client.response_limit(&list), MAX_CONTROL_RESPONSE_BYTES);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "control cap and structural preparse share one transport probe"
    )]
    fn budgeted_tool_transport_caps_control_and_rejects_sparse_json_before_parse() {
        let limits = McpBudgetedCallLimits {
            wire_limit: 1_024,
            parse_charge_limit: 32_768,
        };
        let client = McpSubrequestClient::for_tool_with_budget(
            McpCallout::fabricated(false).expect("fabricated callout"),
            Duration::from_secs(5),
            2_048,
            UrlResolutionPolicy::OperatorCached,
            Some(limits),
            None,
        );
        let call: ClientJsonRpcMessage = serde_json::from_str(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"x","arguments":{}}}"#,
        )
        .expect("deserialize tools/call");
        let initialize: ClientJsonRpcMessage = serde_json::from_str(
            r#"{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}"#,
        )
        .expect("deserialize initialize");
        assert_eq!(client.response_limit(&call), limits.wire_limit);
        assert_eq!(client.response_limit(&initialize), limits.wire_limit);

        let signal = test_signal();
        assert!(client.admit_json_parse(br#"{"result":"ok"}"#, &signal).is_ok());
        let sparse = format!("[{}0]", "0,".repeat(100));
        assert!(matches!(
            client.admit_json_parse(sparse.as_bytes(), &signal),
            Err(StreamableHttpError::Client(McpTransportError::ResponseTooLarge))
        ));
        assert!(matches!(
            signal.get(),
            Some(TransportSignal::ResponseTooLarge { limit: 32_768 })
        ));
    }

    #[tokio::test]
    #[expect(clippy::too_many_lines, reason = "end-to-end budgeted DELETE wire-cap assertion")]
    async fn budgeted_delete_response_uses_reserved_control_wire_cap() {
        let router = axum::Router::new().route("/mcp", axum::routing::delete(|| async { vec![b'x'; 2_048] }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind test server");
        let uri: Arc<str> = format!("http://{}/mcp", listener.local_addr().expect("server address")).into();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.expect("serve test server");
        });
        let limits = McpBudgetedCallLimits {
            wire_limit: 512,
            parse_charge_limit: 32_768,
        };
        let client = McpSubrequestClient::for_tool_with_budget(
            McpCallout::fabricated(true).expect("fabricated callout"),
            Duration::from_secs(5),
            2_048,
            UrlResolutionPolicy::OperatorCached,
            Some(limits),
            None,
        );
        let outcome = client
            .delete_session(uri, "session-1".into(), None, HashMap::new())
            .await;
        server.abort();
        assert!(
            matches!(
                outcome,
                Err(StreamableHttpError::Client(McpTransportError::ResponseTooLarge))
            ),
            "DELETE must reject a response larger than the request's reserved wire cap: {outcome:?}"
        );
    }

    #[test]
    fn control_client_never_exceeds_the_control_ceiling() {
        let client = McpSubrequestClient::control(
            McpCallout::fabricated(false).expect("fabricated callout"),
            Duration::from_secs(5),
            UrlResolutionPolicy::OperatorCached,
            None,
        );
        let call: ClientJsonRpcMessage = serde_json::from_str(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"x","arguments":{}}}"#,
        )
        .expect("deserialize tools/call");
        assert_eq!(client.response_limit(&call), MAX_CONTROL_RESPONSE_BYTES);
    }

    #[test]
    fn mcp_exchange_deadline_is_capped_by_parent_loop_deadline() {
        let now = Instant::now();
        let parent_deadline = now + Duration::from_millis(25);
        let callout = McpCallout::fabricated(false)
            .expect("fabricated callout")
            .with_parent_deadline_for_test(parent_deadline);

        assert_eq!(
            callout.deadline(now, Duration::from_secs(5)),
            parent_deadline,
            "initialize, list, and call exchanges must share the remaining IRR deadline"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "the test establishes trusted parent context and inspects one staged MCP exchange"
    )]
    async fn mcp_projects_trace_context_into_every_prepared_exchange() {
        let mut request = make_request(Method::POST, "/v1/responses");
        request
            .headers
            .insert("x-request-id", HeaderValue::from_static("request-parent"));
        request.headers.insert(
            "traceparent",
            HeaderValue::from_static("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"),
        );
        let mut context = make_filter_context(&request);
        let filter = TraceContextFilter::from_config(&serde_yaml::from_str("{}").expect("valid config"))
            .expect("trace_context filter");
        let _action = filter
            .on_request(&mut context)
            .await
            .expect("trace context established");
        let parent = context
            .extensions
            .get::<TraceContext>()
            .expect("typed trace context")
            .clone();
        let pipeline = build_bare_outbound_pipeline(true).expect("outbound pipeline");
        let callout = McpCallout::from_context(&context, pipeline, None).expect("MCP callout context");
        let client = McpSubrequestClient::control(
            callout,
            Duration::from_secs(5),
            UrlResolutionPolicy::OperatorCached,
            None,
        );
        let signal = client.signal_handle();

        let (_request, extensions, _deadline) = client
            .prepare_staged_request(
                Method::POST,
                "http://127.0.0.1:8321/mcp",
                Bytes::new(),
                HeaderMap::new(),
                &signal,
            )
            .await
            .expect("request prepares without dialing");
        let projected = extensions.get::<TraceContext>().expect("trace context projected");
        assert_eq!(projected.request_id(), parent.request_id());
        assert_eq!(projected.trace_id(), parent.trace_id());
        assert_eq!(projected.flags(), parent.flags());
    }

    /// Prepare one control exchange for `callout` without dialing.
    async fn prepared_request(callout: McpCallout, url: &str) -> SubRequest {
        let client = McpSubrequestClient::control(
            callout,
            Duration::from_secs(5),
            UrlResolutionPolicy::ClientPerCall,
            None,
        );
        let signal = client.signal_handle();
        let (request, _extensions, _deadline) = client
            .prepare_staged_request(Method::POST, url, Bytes::new(), HeaderMap::new(), &signal)
            .await
            .expect("request prepares without dialing");
        request
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "one callout, both entry kinds and their prepared exchanges"
    )]
    async fn request_named_entry_runs_the_client_server_chain_with_its_host() {
        let request = make_request(Method::POST, "/v1/responses");
        let context = make_filter_context(&request);
        let pipeline = build_bare_outbound_pipeline(true).expect("outbound pipeline");
        let client_chain = build_bare_outbound_pipeline(true).expect("client server chain");
        let callout = McpCallout::from_context(&context, Arc::clone(&pipeline), Some(&client_chain))
            .expect("MCP callout context");

        let direct = callout
            .for_entry(&serde_json::json!({"server_url": "http://127.0.0.1:8321/mcp"}))
            .into_owned();
        assert!(
            matches!(&direct.dispatch, McpDispatch::Pipeline { pipeline: chain, .. } if Arc::ptr_eq(chain, &client_chain)),
            "a request-named server runs the client_server_chain"
        );
        let sent = prepared_request(direct, "http://127.0.0.1:8321/mcp").await;
        assert_eq!(
            sent.headers.get(http::header::HOST).and_then(|v| v.to_str().ok()),
            Some("127.0.0.1:8321"),
            "policy in the client_server_chain sees the destination host"
        );

        let connector = callout
            .for_entry(&serde_json::json!({"server_url": "http://127.0.0.1:8321/mcp", "connector_id": "tools"}))
            .into_owned();
        assert!(
            matches!(&connector.dispatch, McpDispatch::Pipeline { pipeline: chain, .. } if Arc::ptr_eq(chain, &pipeline)),
            "a connector keeps the filter's own chain"
        );
        let sent = prepared_request(connector, "http://127.0.0.1:8321/mcp").await;
        assert!(
            sent.headers.get(http::header::HOST).is_none(),
            "connector exchanges are unchanged"
        );
    }

    #[tokio::test]
    async fn request_named_entry_without_a_client_server_chain_is_refused() {
        let request = make_request(Method::POST, "/v1/responses");
        let context = make_filter_context(&request);
        let pipeline = build_bare_outbound_pipeline(true).expect("outbound pipeline");
        let callout = McpCallout::from_context(&context, pipeline, None).expect("MCP callout context");
        let direct = callout
            .for_entry(&serde_json::json!({"server_url": "http://127.0.0.1:8321/mcp"}))
            .into_owned();
        assert!(matches!(direct.dispatch, McpDispatch::Refused));
        let client =
            McpSubrequestClient::control(direct, Duration::from_secs(5), UrlResolutionPolicy::ClientPerCall, None);
        let signal = client.signal_handle();
        let result = client
            .dispatch(
                Method::POST,
                "http://127.0.0.1:8321/mcp",
                Bytes::new(),
                HeaderMap::new(),
                1024,
                SubRequestResponseMode::Buffered,
                &signal,
            )
            .await;
        assert!(result.is_err(), "no chain carries a request-named server");
    }

    #[test]
    fn url_host_keeps_an_explicit_port_and_drops_userinfo() {
        assert_eq!(url_host("https://mcp.example.com/mcp").unwrap(), "mcp.example.com");
        assert_eq!(url_host("http://user:pw@127.0.0.1:9000/mcp").unwrap(), "127.0.0.1:9000");
    }

    // -- SSRF hook (codex finding: chain propagates real posture) --------------

    fn addr(literal: &str) -> SocketAddr {
        literal.parse().expect("socket addr")
    }

    #[test]
    fn ssrf_validate_gates_loopback_on_allow_private() {
        assert!(ssrf_validate(&[addr("127.0.0.1:443")], true).is_ok());
        assert!(ssrf_validate(&[addr("127.0.0.1:443")], false).is_err());
        assert!(ssrf_validate(&[addr("[::1]:443")], true).is_ok());
        assert!(ssrf_validate(&[addr("[::1]:443")], false).is_err());
    }

    #[test]
    fn ssrf_validate_always_blocks_metadata_but_allows_other_link_local_with_private_opt_in() {
        assert!(ssrf_validate(&[addr("169.254.169.254:80")], true).is_err());
        assert!(ssrf_validate(&[addr("169.254.1.1:80")], true).is_ok());
    }

    #[test]
    fn ssrf_validate_allows_public_addresses() {
        assert!(ssrf_validate(&[addr("93.184.216.34:443")], false).is_ok());
    }

    #[test]
    fn ssrf_validate_rejects_when_any_address_is_sensitive() {
        // A resolved set mixing a public and a metadata address must fail closed.
        assert!(ssrf_validate(&[addr("93.184.216.34:443"), addr("169.254.169.254:80")], true).is_err());
    }

    #[test]
    fn ssrf_validate_gates_rfc1918_ranges_on_allow_private() {
        // Codex finding (RFC1918 SSRF bypass): a pinned private literal must be
        // refused by ssrf_validate itself when private upstreams are disabled —
        // the executor's resolve_address_checked short-circuits an already
        // resolved address, so this hook is the only gate for pinned literals.
        for private in ["10.0.0.1:443", "172.16.5.4:443", "192.168.1.1:443"] {
            assert!(
                ssrf_validate(&[addr(private)], false).is_err(),
                "{private} must be blocked when private upstreams are disabled"
            );
            assert!(
                ssrf_validate(&[addr(private)], true).is_ok(),
                "{private} must be reachable when private upstreams are enabled"
            );
        }
    }

    #[test]
    fn ssrf_validate_gates_cgnat_and_zero_net_on_allow_private() {
        // CGNAT (100.64.0.0/10) and the 0.0.0.0/8 block are private ranges under
        // shared Praxis address classification, so they follow the same gate.
        for private in ["100.64.0.1:443", "0.1.2.3:443"] {
            assert!(
                ssrf_validate(&[addr(private)], false).is_err(),
                "{private} must be blocked when private upstreams are disabled"
            );
            assert!(
                ssrf_validate(&[addr(private)], true).is_ok(),
                "{private} must be reachable when private upstreams are enabled"
            );
        }
    }

    #[test]
    fn ssrf_validate_always_blocks_unspecified_ipv4_even_when_private_allowed() {
        // 0.0.0.0 is unspecified: connect(2) routes it to loopback, so it is
        // refused unconditionally rather than gated on allow_private.
        assert!(ssrf_validate(&[addr("0.0.0.0:443")], true).is_err());
        assert!(ssrf_validate(&[addr("0.0.0.0:443")], false).is_err());
    }

    // -- Callout depth resolution (codex finding: nested depth reset to zero) ---

    #[test]
    fn resolve_callout_depth_prefers_iteration_state_over_header() {
        let mut headers = HeaderMap::new();
        headers.insert(DEPTH_HEADER, HeaderValue::from_static("7"));
        // Inside an IRR step the iterative-router's depth is authoritative and
        // must win over any incoming header value.
        assert_eq!(resolve_callout_depth(Some(3), &headers), 3);
    }

    #[test]
    fn resolve_callout_depth_falls_back_to_reserved_header() {
        let mut headers = HeaderMap::new();
        headers.insert(DEPTH_HEADER, HeaderValue::from_static("4"));
        // Without IterationState, a nested sub-request carries its depth in the
        // reserved x-praxis-iterative-depth header so the callout does not reset
        // to zero and under-report its nesting.
        assert_eq!(resolve_callout_depth(None, &headers), 4);
    }

    #[test]
    fn resolve_callout_depth_defaults_to_zero_for_top_level_request() {
        assert_eq!(resolve_callout_depth(None, &HeaderMap::new()), 0);
    }

    #[test]
    fn resolve_callout_depth_defaults_to_zero_on_unparsable_header() {
        for raw in ["not-a-number", "256", "-1", ""] {
            let mut headers = HeaderMap::new();
            headers.insert(DEPTH_HEADER, HeaderValue::from_str(raw).unwrap());
            assert_eq!(
                resolve_callout_depth(None, &headers),
                0,
                "malformed depth {raw:?} must fall back to 0"
            );
        }
    }

    // -- Origin-form target derivation -----------------------------------------

    #[test]
    fn origin_form_extracts_path_and_query() {
        assert_eq!(
            origin_form("https://mcp.example/mcp?cursor=2").unwrap(),
            "/mcp?cursor=2"
        );
    }

    #[test]
    fn origin_form_defaults_to_root_when_path_absent() {
        assert_eq!(origin_form("https://mcp.example").unwrap(), "/");
    }

    // -- JSON-RPC error extraction ---------------------------------------------

    #[test]
    fn parse_json_rpc_error_returns_only_error_messages() {
        assert!(parse_json_rpc_error(r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"x"}}"#).is_some());
        assert!(parse_json_rpc_error(r#"{"jsonrpc":"2.0","id":1,"result":{}}"#).is_none());
        assert!(parse_json_rpc_error("not json").is_none());
    }

    // -- Chainless pipeline -----------------------------------------------------

    #[test]
    fn chainless_pipeline_holds_only_the_unconditional_selector() {
        let pipeline = build_bare_outbound_pipeline(false).expect("chainless pipeline");
        let filters = pipeline.introspection();
        assert_eq!(filters.len(), 1);
        assert_eq!(filters[0].filter, "openai_mcp_streaming_selector");
        assert!(filters[0].conditions.is_empty());
    }

    // -- Stream caps (cumulative GET backstop, Task 4 / F3) --------------------

    #[test]
    fn control_client_caps_are_control_per_event_and_5mib_cumulative() {
        let client = McpSubrequestClient::control(
            McpCallout::fabricated(false).expect("fabricated callout"),
            Duration::from_secs(1),
            UrlResolutionPolicy::OperatorCached,
            None,
        );
        // per-event GET cap == the client's tool-result wire cap, which for the
        // control client is the 1 MiB control ceiling.
        assert_eq!(client.wire_cap(), MAX_CONTROL_RESPONSE_BYTES);
        // cumulative GET cap == 4 MiB listing budget + 1 MiB control budget = 5 MiB.
        assert_eq!(
            client.stream_cumulative_cap(),
            crate::mcp_client::MAX_LISTING_RESPONSE_BYTES + MAX_CONTROL_RESPONSE_BYTES
        );
        assert_eq!(client.stream_cumulative_cap(), 5 * 1024 * 1024);
    }

    #[test]
    fn tool_client_cumulative_cap_is_wire_cap_plus_control() {
        let max_result_bytes = 2 * 1024 * 1024;
        let client = McpSubrequestClient::for_tool(
            McpCallout::fabricated(false).expect("fabricated callout"),
            Duration::from_secs(1),
            max_result_bytes,
            UrlResolutionPolicy::OperatorCached,
            None,
        );
        let expected_wire = tool_result_wire_cap(max_result_bytes);
        assert_eq!(client.wire_cap(), expected_wire);
        assert_eq!(
            client.stream_cumulative_cap(),
            expected_wire + MAX_CONTROL_RESPONSE_BYTES
        );
    }

    // -- Streaming POST path (Task 6) --

    fn sub_response(status: u16, content_type: Option<&str>, body: &'static [u8]) -> SubResponse {
        let mut headers = HeaderMap::new();
        if let Some(ct) = content_type {
            headers.insert(http::header::CONTENT_TYPE, HeaderValue::from_str(ct).unwrap());
        }
        SubResponse {
            status,
            version: http::Version::HTTP_11,
            headers,
            body: Bytes::from_static(body),
        }
    }

    fn client() -> McpSubrequestClient {
        McpSubrequestClient::for_tool(
            McpCallout::fabricated(false).expect("fabricated callout"),
            Duration::from_secs(5),
            1024,
            UrlResolutionPolicy::OperatorCached,
            None,
        )
    }

    #[tokio::test]
    async fn streaming_post_forwards_event_stream_as_sse() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body = Box::new(crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks(
            [Bytes::from_static(
                b"data: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n\n",
            )],
            Arc::clone(&cancelled),
        ));
        let response = sub_response(200, Some("text/event-stream"), b"");
        let out = client()
            .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, test_signal())
            .await
            .unwrap();
        assert!(matches!(out, StreamableHttpPostResponse::Sse(_, _)));
        // The body is forwarded to the adapter, not cancelled.
        assert!(!cancelled.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn streaming_post_cancels_body_on_202_ack() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body = Box::new(crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks(
            [],
            Arc::clone(&cancelled),
        ));
        let response = sub_response(202, None, b"");
        let out = client()
            .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, test_signal())
            .await
            .unwrap();
        assert!(matches!(out, StreamableHttpPostResponse::Accepted));
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "non-forward branch cancels the body"
        );
    }

    #[tokio::test]
    async fn streaming_post_cancels_and_maps_401_to_auth_required() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut response = sub_response(401, None, b"");
        response.headers.insert(
            http::header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer realm=\"mcp\""),
        );
        let body = Box::new(crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks(
            [],
            Arc::clone(&cancelled),
        ));
        let err = client()
            .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, test_signal())
            .await
            .unwrap_err();
        assert!(matches!(err, StreamableHttpError::AuthRequired(_)));
        assert!(cancelled.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn streaming_post_buffers_and_cancels_json_body() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body = Box::new(crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks(
            [Bytes::from_static(br#"{"jsonrpc":"2.0","id":1,"result":{}}"#)],
            Arc::clone(&cancelled),
        ));
        let response = sub_response(200, Some("application/json"), b"");
        let out = client()
            .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, test_signal())
            .await
            .unwrap();
        assert!(matches!(out, StreamableHttpPostResponse::Json(_, _)));
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "collect_body must cancel after buffering"
        );
    }

    #[test]
    fn classify_buffered_post_response_parses_json() {
        let message: ClientJsonRpcMessage = serde_json::from_value(serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "x"}
        }))
        .unwrap();
        let response = sub_response(
            200,
            Some("application/json"),
            br#"{"jsonrpc":"2.0","id":1,"result":{}}"#,
        );
        let out = classify_buffered_post_response(response, &message, false, None, &test_signal()).unwrap();
        assert!(matches!(out, StreamableHttpPostResponse::Json(_, _)));
    }

    #[test]
    fn buffered_post_selects_only_exact_json_and_sse_media_types() {
        let message: ClientJsonRpcMessage = serde_json::from_value(serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "x"}
        }))
        .unwrap();

        let json = sub_response(
            200,
            Some(" Application/JSON; charset=utf-8"),
            br#"{"jsonrpc":"2.0","id":1,"result":{}}"#,
        );
        let out = classify_buffered_post_response(json, &message, false, None, &test_signal()).unwrap();
        assert!(matches!(out, StreamableHttpPostResponse::Json(_, _)));

        let sse = sub_response(
            200,
            Some(" Text/Event-Stream; charset=utf-8"),
            b"data: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n\n",
        );
        let out = classify_buffered_post_response(sse, &message, false, None, &test_signal()).unwrap();
        assert!(matches!(out, StreamableHttpPostResponse::Json(_, _)));

        for content_type in ["application/jsonp", "text/event-streamish"] {
            let response = sub_response(200, Some(content_type), br#"{"jsonrpc":"2.0","id":1,"result":{}}"#);
            let error = classify_buffered_post_response(response, &message, false, None, &test_signal()).unwrap_err();
            assert!(
                matches!(error, StreamableHttpError::UnexpectedContentType(Some(actual)) if actual == content_type),
                "expected exact media-type rejection for {content_type}"
            );
        }
    }

    #[tokio::test]
    async fn streaming_post_selects_only_exact_json_and_sse_media_types() {
        let (body, _) = fake_body([Bytes::from_static(br#"{"jsonrpc":"2.0","id":1,"result":{}}"#)]);
        let response = sub_response(200, Some(" Application/JSON; charset=utf-8"), b"");
        let out = client()
            .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, test_signal())
            .await
            .unwrap();
        assert!(matches!(out, StreamableHttpPostResponse::Json(_, _)));

        let (body, cancelled) = fake_body([Bytes::from_static(
            b"data: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n\n",
        )]);
        let response = sub_response(200, Some(" Text/Event-Stream; charset=utf-8"), b"");
        let out = client()
            .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, test_signal())
            .await
            .unwrap();
        assert!(matches!(out, StreamableHttpPostResponse::Sse(_, _)));
        assert!(!cancelled.load(std::sync::atomic::Ordering::SeqCst));

        for content_type in ["application/jsonp", "text/event-streamish"] {
            let (body, cancelled) = fake_body([Bytes::from_static(br#"{"jsonrpc":"2.0","id":1,"result":{}}"#)]);
            let response = sub_response(200, Some(content_type), b"");
            let error = client()
                .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, test_signal())
                .await
                .unwrap_err();
            assert!(
                matches!(error, StreamableHttpError::UnexpectedContentType(Some(actual)) if actual == content_type),
                "expected exact media-type rejection for {content_type}"
            );
            assert!(cancelled.load(std::sync::atomic::Ordering::SeqCst));
        }
    }

    // -- collect_body fail-closed (F4) --

    fn fake_body(
        chunks: impl IntoIterator<Item = Bytes>,
    ) -> (Box<dyn StreamingResponseBody>, Arc<std::sync::atomic::AtomicBool>) {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body: Box<dyn StreamingResponseBody> = Box::new(
            crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks(chunks, Arc::clone(&cancelled)),
        );
        (body, cancelled)
    }

    fn erroring_body(
        chunks: impl IntoIterator<Item = Bytes>,
    ) -> (Box<dyn StreamingResponseBody>, Arc<std::sync::atomic::AtomicBool>) {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body: Box<dyn StreamingResponseBody> = Box::new(
            crate::mcp_client::sse_adapter::FakeStreamingBody::erroring_after(chunks, Arc::clone(&cancelled)),
        );
        (body, cancelled)
    }

    #[tokio::test]
    async fn collect_body_fails_closed_on_next_chunk_error() {
        // erroring_after yields all chunks, then next_chunk() returns Err — the
        // praxis-withheld-oversize simulation. collect_body must fail closed with
        // a typed 413, record the signal, cancel, and NOT return the partial buffer.
        let (mut body, cancelled) = erroring_body([Bytes::from_static(b"partial")]);
        let signal = Arc::new(OnceLock::new());
        let result = collect_body(&mut body, 1024, &signal).await;
        assert!(matches!(
            result,
            Err(StreamableHttpError::Client(McpTransportError::ResponseTooLarge))
        ));
        assert!(
            matches!(signal.get(), Some(TransportSignal::ResponseTooLarge { limit: 1024 })),
            "a next_chunk error on the armed drain records a 413 signal at the cap"
        );
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "collect_body must cancel the body on failure"
        );
    }

    #[tokio::test]
    async fn collect_body_fails_closed_when_buffer_exceeds_cap() {
        // Two 4-byte chunks exceed a 6-byte cap on the second chunk.
        let (mut body, cancelled) = fake_body([Bytes::from_static(b"aaaa"), Bytes::from_static(b"bbbb")]);
        let signal = Arc::new(OnceLock::new());
        let result = collect_body(&mut body, 6, &signal).await;
        assert!(matches!(
            result,
            Err(StreamableHttpError::Client(McpTransportError::ResponseTooLarge))
        ));
        assert!(
            matches!(signal.get(), Some(TransportSignal::ResponseTooLarge { limit: 6 })),
            "an over-cap buffer records a 413 signal at the local cap"
        );
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "cap breach cancels the body"
        );
    }

    #[tokio::test]
    async fn collect_body_returns_bytes_on_clean_eof() {
        let (mut body, cancelled) = fake_body([Bytes::from_static(b"hello "), Bytes::from_static(b"world")]);
        let signal = Arc::new(OnceLock::new());
        let bytes = collect_body(&mut body, 1024, &signal)
            .await
            .expect("clean body collects");
        assert_eq!(bytes.as_ref(), b"hello world");
        assert!(signal.get().is_none(), "a clean body records no size signal");
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "collect_body cancels the body after a clean EOF"
        );
    }

    // -- JSON-parse failure for a Request fails closed, never Accepted (F4) --

    #[tokio::test]
    async fn streaming_post_unparseable_json_is_unexpected_server_response_not_accepted() {
        let (body, _cancelled) = fake_body([Bytes::from_static(b"{not json")]);
        let response = sub_response(200, Some("application/json"), b"");
        let result = client()
            .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, test_signal())
            .await;
        assert!(
            matches!(result, Err(StreamableHttpError::UnexpectedServerResponse(_))),
            "an unparseable streaming JSON Request response must be a typed error, not Ok(Accepted)"
        );
        assert!(
            !matches!(result, Ok(StreamableHttpPostResponse::Accepted)),
            "Accepted is reserved for one-way messages, never a Request"
        );
    }

    #[test]
    fn classify_buffered_post_response_unparseable_json_is_unexpected_server_response() {
        let message: ClientJsonRpcMessage = serde_json::from_value(serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "x"}
        }))
        .unwrap();
        let response = sub_response(200, Some("application/json"), b"{not json");
        let result = classify_buffered_post_response(response, &message, false, None, &test_signal());
        assert!(
            matches!(result, Err(StreamableHttpError::UnexpectedServerResponse(_))),
            "an unparseable buffered JSON Request response must be a typed error (was Accepted)"
        );
    }

    // -- R4 regression: one-way acks still classify as Accepted --

    #[test]
    fn classify_buffered_post_response_empty_200_notification_is_accepted() {
        // A framing-only success for a one-way notification is an ack, not an error.
        let notification: ClientJsonRpcMessage =
            serde_json::from_value(serde_json::json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
                .expect("deserialize notification");
        assert!(matches!(notification, ClientJsonRpcMessage::Notification(_)));
        let response = sub_response(200, None, b"");
        let out = classify_buffered_post_response(response, &notification, false, None, &test_signal()).unwrap();
        assert!(
            matches!(out, StreamableHttpPostResponse::Accepted),
            "an empty-200 notification ack must stay Accepted (R4)"
        );
    }

    #[test]
    fn classify_buffered_post_response_202_is_accepted() {
        let message: ClientJsonRpcMessage = serde_json::from_value(serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "x"}
        }))
        .unwrap();
        let response = sub_response(202, None, b"");
        let out = classify_buffered_post_response(response, &message, false, None, &test_signal()).unwrap();
        assert!(
            matches!(out, StreamableHttpPostResponse::Accepted),
            "a 202 ack must stay Accepted (R4)"
        );
    }

    // -- collect_capped: bounded error-body collect, no size signal (F5) --

    #[tokio::test]
    async fn collect_capped_returns_bytes_within_cap() {
        let (mut body, cancelled) = fake_body([Bytes::from_static(b"err"), Bytes::from_static(b"or")]);
        let out = collect_capped(&mut body, 1024).await;
        assert_eq!(out.as_deref(), Some(b"error".as_ref()));
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "a clean error-body collect cancels the body"
        );
    }

    #[tokio::test]
    async fn collect_capped_returns_none_when_over_cap() {
        // Two 4-byte chunks exceed a 6-byte cap; the error body is discarded so the
        // caller falls back to the HTTP status rather than a spurious 413. By
        // construction collect_capped takes no signal handle, so it cannot record one.
        let (mut body, cancelled) = fake_body([Bytes::from_static(b"aaaa"), Bytes::from_static(b"bbbb")]);
        assert!(collect_capped(&mut body, 6).await.is_none());
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "an over-cap error body cancels the body"
        );
    }

    #[tokio::test]
    async fn collect_capped_returns_none_on_transport_error() {
        let (mut body, cancelled) = erroring_body([Bytes::from_static(b"partial")]);
        assert!(collect_capped(&mut body, 1024).await.is_none());
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "a transport error on the error path cancels the body"
        );
    }

    // -- non-2xx streaming arm surfaces a structured JSON-RPC error (F5) --

    #[tokio::test]
    async fn streaming_post_non_2xx_json_rpc_error_is_surfaced_as_json() {
        // The buffered path parses a structured JSON-RPC error out of a non-2xx
        // JSON body; the streaming path must do the same instead of collapsing the
        // reply to a generic "HTTP 500".
        let (body, _cancelled) = fake_body([Bytes::from(
            r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"boom"}}"#.to_owned(),
        )]);
        let response = sub_response(500, Some("application/json"), b"");
        let out = client()
            .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, test_signal())
            .await
            .expect("a JSON-RPC error is a valid reply, surfaced as Json");
        assert!(matches!(
            out,
            StreamableHttpPostResponse::Json(JsonRpcMessage::Error(_), _)
        ));
    }

    #[tokio::test]
    async fn streaming_post_non_2xx_non_jsonrpc_body_falls_back_to_status() {
        let (body, _cancelled) = fake_body([Bytes::from_static(b"internal error, not json-rpc")]);
        let response = sub_response(500, Some("application/json"), b"");
        let client = client();
        let result = client
            .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, test_signal())
            .await;
        let Err(StreamableHttpError::UnexpectedServerResponse(msg)) = result else {
            panic!("expected UnexpectedServerResponse for a non-JSON-RPC 500 body");
        };
        assert!(msg.contains("HTTP 500"), "should surface the HTTP status, got {msg}");
        assert!(
            client.signal_handle().get().is_none(),
            "an unparseable error body must never record a 413 size signal"
        );
    }

    #[tokio::test]
    async fn streaming_post_non_2xx_non_json_content_type_falls_back_to_status() {
        let (body, cancelled) = fake_body([Bytes::from_static(b"boom")]);
        let response = sub_response(503, Some("text/plain"), b"");
        let result = client()
            .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, test_signal())
            .await;
        assert!(matches!(result, Err(StreamableHttpError::UnexpectedServerResponse(_))));
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "a non-JSON error body is drained and cancelled"
        );
    }

    // -- non-2xx oversized error body falls back to status, never a 413 (F5) --

    #[test]
    fn classify_buffered_post_non_2xx_oversized_json_falls_back_to_status_without_signal() {
        // A valid JSON-RPC error whose output charge exceeds the parse-charge limit
        // must be left unparsed: the reply falls back to its upstream HTTP status and
        // records no 413 size signal, so a genuine upstream failure is never masked
        // by a spurious ResponseTooLarge.
        let message: ClientJsonRpcMessage = serde_json::from_value(serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "x"}
        }))
        .unwrap();
        let response = sub_response(
            500,
            Some("application/json"),
            br#"{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"boom"}}"#,
        );
        let signal = test_signal();
        let out = classify_buffered_post_response(response, &message, false, Some(1), &signal);
        let Err(StreamableHttpError::UnexpectedServerResponse(msg)) = out else {
            panic!("an oversized non-2xx error body must fall back to the HTTP status");
        };
        assert!(msg.contains("HTTP 500"), "should surface the HTTP status, got {msg}");
        assert!(
            signal.get().is_none(),
            "an oversized error body must record no 413 size signal"
        );
    }

    #[test]
    fn classify_buffered_post_non_2xx_within_limit_surfaces_json_rpc_error() {
        // The in-limit counterpart still parses and surfaces the structured error.
        let message: ClientJsonRpcMessage = serde_json::from_value(serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "x"}
        }))
        .unwrap();
        let response = sub_response(
            500,
            Some("application/json"),
            br#"{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"boom"}}"#,
        );
        let signal = test_signal();
        let out = classify_buffered_post_response(response, &message, false, Some(1_000_000), &signal)
            .expect("a JSON-RPC error within budget is a valid reply");
        assert!(matches!(
            out,
            StreamableHttpPostResponse::Json(JsonRpcMessage::Error(_), _)
        ));
        assert!(signal.get().is_none(), "a parsed error body records no size signal");
    }

    #[tokio::test]
    async fn streaming_post_non_2xx_oversized_json_falls_back_to_status_without_signal() {
        // The streaming arm mirrors the buffered one: an oversized non-2xx JSON-RPC
        // error body is left unparsed and falls back to the HTTP status.
        let limits = McpBudgetedCallLimits {
            wire_limit: 1_024,
            parse_charge_limit: 1,
        };
        let client = McpSubrequestClient::for_tool_with_budget(
            McpCallout::fabricated(false).expect("fabricated callout"),
            Duration::from_secs(5),
            2_048,
            UrlResolutionPolicy::OperatorCached,
            Some(limits),
            None,
        );
        let (body, _cancelled) = fake_body([Bytes::from(
            r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"boom"}}"#.to_owned(),
        )]);
        let response = sub_response(500, Some("application/json"), b"");
        let signal = test_signal();
        let result = client
            .classify_streaming_post_response(response, body, false, 1024, 16 * 1024 * 1024, Arc::clone(&signal))
            .await;
        let Err(StreamableHttpError::UnexpectedServerResponse(msg)) = result else {
            panic!("an oversized streaming error body must fall back to the HTTP status");
        };
        assert!(msg.contains("HTTP 500"), "should surface the HTTP status, got {msg}");
        assert!(
            signal.get().is_none(),
            "an oversized streaming error body must record no 413 size signal"
        );
    }

    // -- GET SSE stream path (Task 7) --

    #[tokio::test]
    async fn get_stream_forwards_event_stream() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body: Box<dyn StreamingResponseBody> =
            Box::new(crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks(
                [Bytes::from_static(b"data: {\"jsonrpc\":\"2.0\"}\n\n")],
                cancelled,
            ));
        let response = sub_response(200, Some("text/event-stream"), b"");
        let stream = client()
            .classify_get_stream_response(response, Some(body), test_signal().into())
            .await
            .unwrap();
        let mut stream = stream;
        let first = futures::StreamExt::next(&mut stream).await.expect("event").expect("ok");
        assert_eq!(first.data.as_deref(), Some("{\"jsonrpc\":\"2.0\"}"));
    }

    // -- F6: rmcp's max_sse_event_size backstop must never clamp below the wire cap --

    /// rmcp always passes its `config.max_sse_event_size` (16 MiB default) into
    /// the sized-variant overrides, so a client whose wire cap exceeds that
    /// default would have had every event wrongly rejected. The transport must
    /// raise the backstop to the in-play wire tier before handing it to the SSE
    /// adapter. This test drives the pathology directly: `max_sse_event_size = 8`
    /// is far below both the event's retained bytes and the `client()` wire cap
    /// (`tool_result_wire_cap(1024)`), so pre-fix the clamp rejected the event and
    /// post-fix the wire cap wins and the event forwards.
    #[tokio::test]
    async fn get_stream_backstop_never_clamps_below_wire_cap() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body: Box<dyn StreamingResponseBody> =
            Box::new(crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks(
                [Bytes::from_static(b"data: {\"jsonrpc\":\"2.0\"}\n\n")],
                cancelled,
            ));
        let response = sub_response(200, Some("text/event-stream"), b"");
        let mut stream = client()
            .classify_get_stream_response(response, Some(body), test_signal().into())
            .await
            .unwrap();
        let first = futures::StreamExt::next(&mut stream).await.expect("event").expect("ok");
        assert_eq!(first.data.as_deref(), Some("{\"jsonrpc\":\"2.0\"}"));
    }

    /// A pooled session's GET stream outlives the call that opened it. A later
    /// call that installs a tighter budget must bound the stream's next event,
    /// including one already open when the limits change.
    #[tokio::test]
    async fn open_get_stream_applies_the_current_call_limits() {
        let event = Bytes::from(format!("data: {{\"pad\":\"{}\"}}\n\n", "x".repeat(200)));
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let chunks = [event.clone(), event];
        let body = Box::new(crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks(
            chunks, cancelled,
        ));
        let (client, signal) = (client(), test_signal());
        let response = sub_response(200, Some("text/event-stream"), b"");
        let get = client.classify_get_stream_response(response, Some(body), Arc::clone(&signal).into());
        let mut stream = get.await.unwrap();
        let first = futures::StreamExt::next(&mut stream).await.expect("event");
        assert!(first.is_ok(), "the opening call's limits admit the first event");

        let budget = McpBudgetedCallLimits {
            wire_limit: 64,
            parse_charge_limit: 64,
        };
        let limits = McpCallLimits::for_tool(1024, Some(budget));
        client.signal_state.install_limits(limits);

        assert!(
            futures::StreamExt::next(&mut stream).await.expect("event").is_err(),
            "the same event shape now exceeds the current call's budget"
        );
        assert!(matches!(
            signal.get(),
            Some(TransportSignal::ResponseTooLarge { limit: 64 })
        ));
    }

    /// The cumulative GET-stream cap charges each call only for the bytes
    /// delivered while it is current, so traffic from an earlier call cannot
    /// exhaust a later call's smaller budget.
    #[tokio::test]
    async fn open_get_stream_counts_only_the_current_calls_bytes() {
        let event = Bytes::from(format!("data: {{\"pad\":\"{}\"}}\n\n", "x".repeat(200)));
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let chunks = [event.clone(), event.clone(), event];
        let body = Box::new(crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks(
            chunks, cancelled,
        ));
        let (client, signal) = (client(), test_signal());
        let response = sub_response(200, Some("text/event-stream"), b"");
        let get = client.classify_get_stream_response(response, Some(body), Arc::clone(&signal).into());
        let mut stream = get.await.unwrap();
        for _ in 0..2 {
            let earlier = futures::StreamExt::next(&mut stream).await.expect("event");
            assert!(earlier.is_ok(), "the opening call's limits admit its events");
        }

        let budget = McpBudgetedCallLimits {
            wire_limit: 300,
            parse_charge_limit: 16_384,
        };
        client
            .signal_state
            .install_limits(McpCallLimits::for_tool(1024, Some(budget)));

        let next = futures::StreamExt::next(&mut stream).await.expect("event");
        assert!(next.is_ok(), "one event fits the later call's budget");
        assert!(signal.get().is_none(), "no ceiling was recorded");
    }

    /// Streaming-POST twin: a tiny `max_sse_event_size` must not clamp the
    /// per-event bound below the per-message cap the caller passes in.
    #[tokio::test]
    async fn streaming_post_backstop_never_clamps_below_per_message_cap() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body = Box::new(crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks(
            [Bytes::from_static(
                b"data: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n\n",
            )],
            Arc::clone(&cancelled),
        ));
        let response = sub_response(200, Some("text/event-stream"), b"");
        let out = client()
            .classify_streaming_post_response(response, body, false, 1024, 8, test_signal())
            .await
            .unwrap();
        let StreamableHttpPostResponse::Sse(mut stream, _) = out else {
            panic!("expected an SSE post response");
        };
        let first = futures::StreamExt::next(&mut stream).await.expect("event").expect("ok");
        assert_eq!(
            first.data.as_deref(),
            Some("{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}")
        );
    }

    #[tokio::test]
    async fn get_stream_405_is_no_sse_support() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body: Box<dyn StreamingResponseBody> = Box::new(
            crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks([], Arc::clone(&cancelled)),
        );
        let response = sub_response(405, None, b"");
        let result = client()
            .classify_get_stream_response(response, Some(body), test_signal().into())
            .await;
        assert!(matches!(result, Err(StreamableHttpError::ServerDoesNotSupportSse)));
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "non-forward branch cancels the body"
        );
    }

    #[tokio::test]
    async fn classify_get_stream_none_body_is_server_does_not_support_sse() {
        let response = sub_response(200, Some("text/event-stream"), b"");
        let result = client()
            .classify_get_stream_response(response, None, test_signal().into())
            .await;
        assert!(
            matches!(result, Err(StreamableHttpError::ServerDoesNotSupportSse)),
            "200 + text/event-stream + buffered (None) body has no stream to forward"
        );
    }

    #[test]
    fn get_stream_headers_reject_caller_last_event_id() {
        let mut custom = HashMap::new();
        custom.insert(HeaderName::from_static("last-event-id"), HeaderValue::from_static("42"));
        let err = client().build_get_stream_headers(None, custom, None, None).unwrap_err();
        assert!(matches!(err, StreamableHttpError::ReservedHeaderConflict(_)));
    }

    #[test]
    fn get_stream_headers_set_internal_last_event_id() {
        let headers = client()
            .build_get_stream_headers(None, HashMap::new(), None, Some("99"))
            .unwrap();
        assert_eq!(headers.get(HEADER_LAST_EVENT_ID).unwrap(), "99");
        assert_eq!(headers.get(http::header::ACCEPT).unwrap(), "text/event-stream");
    }

    #[test]
    fn get_stream_headers_carry_session_id() {
        let session: Arc<str> = Arc::from("mock-mcp-session-1");
        let headers = client()
            .build_get_stream_headers(None, HashMap::new(), Some(&session), None)
            .unwrap();
        assert_eq!(headers.get(session_id_header()).unwrap(), "mock-mcp-session-1");
        assert_eq!(headers.get(http::header::ACCEPT).unwrap(), "text/event-stream");
    }

    // -- GET stream auth handling (F3) --

    #[tokio::test]
    async fn get_stream_401_with_www_authenticate_is_auth_required() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body: Box<dyn StreamingResponseBody> = Box::new(
            crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks([], Arc::clone(&cancelled)),
        );
        let mut response = sub_response(401, None, b"");
        response.headers.insert(
            http::header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer realm=\"mcp\""),
        );
        let result = client()
            .classify_get_stream_response(response, Some(body), test_signal().into())
            .await;
        assert!(
            matches!(result, Err(StreamableHttpError::AuthRequired(_))),
            "401 + WWW-Authenticate must surface as AuthRequired"
        );
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "the body must be cancelled on auth failure"
        );
    }

    #[tokio::test]
    async fn get_stream_403_with_www_authenticate_is_insufficient_scope() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body: Box<dyn StreamingResponseBody> = Box::new(
            crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks([], Arc::clone(&cancelled)),
        );
        let mut response = sub_response(403, None, b"");
        response.headers.insert(
            http::header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer scope=\"admin\""),
        );
        let result = client()
            .classify_get_stream_response(response, Some(body), test_signal().into())
            .await;
        assert!(
            matches!(result, Err(StreamableHttpError::InsufficientScope(_))),
            "403 + WWW-Authenticate must surface as InsufficientScope"
        );
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "the body must be cancelled on auth failure"
        );
    }

    #[tokio::test]
    async fn get_stream_401_without_www_authenticate_is_server_does_not_support_sse() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body: Box<dyn StreamingResponseBody> = Box::new(
            crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks([], Arc::clone(&cancelled)),
        );
        let response = sub_response(401, None, b"");
        let result = client()
            .classify_get_stream_response(response, Some(body), test_signal().into())
            .await;
        assert!(
            matches!(result, Err(StreamableHttpError::ServerDoesNotSupportSse)),
            "401 without WWW-Authenticate falls through to ServerDoesNotSupportSse"
        );
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "the body is still cancelled"
        );
    }

    #[tokio::test]
    async fn get_stream_405_remains_server_does_not_support_sse() {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let body: Box<dyn StreamingResponseBody> = Box::new(
            crate::mcp_client::sse_adapter::FakeStreamingBody::from_chunks([], Arc::clone(&cancelled)),
        );
        let response = sub_response(405, None, b"");
        let result = client()
            .classify_get_stream_response(response, Some(body), test_signal().into())
            .await;
        assert!(
            matches!(result, Err(StreamableHttpError::ServerDoesNotSupportSse)),
            "405 continues to map to ServerDoesNotSupportSse (regression guard)"
        );
        assert!(
            cancelled.load(std::sync::atomic::Ordering::SeqCst),
            "the body is cancelled"
        );
    }
}
