// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! MCP static catalog filter: static tool catalog, prefix management, broker
//! behavior for `tools/list`, current-profile `initialize`, `ping`, and
//! `notifications`, stateless-profile `tools/call` routing, and
//! current-profile `tools/call` routing over lazily initialized backend
//! sessions.

mod backend;
pub(crate) mod config;
mod discovery;
#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "tests"
)]
mod discovery_tests;
mod gateway;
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
mod session_tests;
mod sessions;
mod stage;

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::err_expect,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::needless_raw_strings,
    clippy::needless_raw_string_hashes,
    reason = "tests"
)]
mod tests;

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use base64::Engine as _;
use bytes::Bytes;
use praxis_ai_apis::{
    RecordAiMetadata as _, mcp_session::DISCOVERY_FAILURES_META_KEY, promotion::contains_control_chars,
};
use praxis_core::{
    config::{ChainRef, FilterEntry, InsecureOptions},
    subrequest::{DEPTH_HEADER, SubRequestClient},
};
use praxis_filter::{
    AuthenticatedIdentity, AuthorizedMcpTool, BodyAccess, BodyMode, BodyRequirement, ChainBindingContext, FilterAction,
    FilterError, FilterPipeline, HttpFilter, HttpFilterContext, IterationState, PreparedMcpTool, Rejection,
    RequestPolicyStage, SelectedUpstreamBodyOutcome, SubrequestRuntime, TraceContext,
    builtins::http::payload_processing::{
        MAX_DYNAMIC_VALUE_LEN,
        json_rpc::{
            config::JsonRpcConfig,
            envelope::{JsonRpcEnvelope, JsonRpcIdKind, JsonRpcKind, parse_json_rpc_value},
        },
    },
    parse_filter_config,
};
use tracing::{debug, trace, warn};

use self::{
    backend::{
        BackendCallout, BackendClusters, BackendInit, BackendTarget, FilteredMcpBackendClient, IssuedSession,
        MCP_PROTOCOL_VERSION, MCP_SESSION_ID, McpBackendClient, McpBackendError,
    },
    config::{CacheScope, CatalogTool, McpBrokerConfig, McpServerConfig, ValidatedBackendSessions, build_config},
    discovery::{
        BrokerView, CallerCatalog, CalloutSettings, Discovery, DiscoveryError, DiscoveryRun, McpToolPages, RunScope,
        ServerFailure, ServerTools,
    },
    gateway::GatewaySessions,
    sessions::{
        BackendSessionKey, BackendSessionStore, BoundSession, Publish, RetiredSession, SessionSlot, SlotUnavailable,
        credential_fingerprint,
    },
};
use super::protocol::ProtocolProfile;

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Server name reported in MCP responses.
const SERVER_NAME: &str = "praxis";

/// Server version reported in MCP responses.
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// JSON-RPC error code for stateless header mismatch.
const ERR_HEADER_MISMATCH: i32 = -32020;

/// JSON-RPC error code for unsupported protocol version.
const ERR_UNSUPPORTED_VERSION: i32 = -32022;

/// JSON-RPC error code for invalid params.
const ERR_INVALID_PARAMS: i32 = -32602;

/// MCP `=?base64?` sentinel prefix.
const BASE64_SENTINEL_PREFIX: &str = "=?base64?";

/// MCP `=?base64?` sentinel suffix.
const BASE64_SENTINEL_SUFFIX: &str = "?=";

/// JSON-RPC error code for invalid requests.
const ERR_INVALID_REQUEST: i32 = -32600;

/// Message for a gateway `Mcp-Session-Id` that was never issued or has ended.
const UNKNOWN_GATEWAY_SESSION: &str = "unknown or ended Mcp-Session-Id";

/// JSON-RPC error code for internal errors (backend session failures).
const ERR_INTERNAL: i32 = -32603;

/// Maximum accepted gateway `Mcp-Session-Id` length.
const MAX_GATEWAY_SESSION_ID_LEN: usize = 256;

/// Name of the generated backend handshake chain.
const BACKEND_CHAIN_NAME: &str = "mcp-backend-sessions";

/// Name of the generated stateless-profile discovery chain.
const DISCOVERY_CHAIN_NAME: &str = "mcp-discovery";

// -----------------------------------------------------------------------------
// Backend Sessions
// -----------------------------------------------------------------------------

/// Routing facts for one configured backend server.
#[derive(Debug)]
struct BrokerServer {
    /// Top-level cluster name.
    cluster: Arc<str>,
    /// Configured server name.
    name: String,
    /// Backend MCP endpoint path.
    path: String,
    /// Prefix added to every exposed tool name.
    tool_prefix: Option<String>,
}

/// Most retired backend sessions terminated concurrently; beyond that the
/// backend's own idle expiry applies.
const MAX_CONCURRENT_CLEANUPS: usize = 16;

/// Current-profile backend session runtime.
struct BackendSessions {
    /// Bounds concurrent background terminations of retired sessions.
    cleanup: Arc<tokio::sync::Semaphore>,
    /// Lifecycle callout client.
    client: Arc<dyn McpBackendClient>,
    /// Transport used when the request context exposes no shared client.
    fallback_client: Option<SubRequestClient>,
    /// Client headers copied onto handshake exchanges.
    forward_headers: Vec<http::HeaderName>,
    /// Issued and ended gateway session ids.
    gateway: GatewaySessions,
    /// Deadline for one handshake exchange.
    handshake_timeout: Duration,
    /// Gateway → backend session map.
    store: BackendSessionStore,
    /// Whether gateway IDs are scoped to the resolving subject.
    subject_scoped: bool,
    /// Protocol versions a backend may negotiate.
    supported_versions: Vec<String>,
}

/// Per-request record of a forwarded current-profile `tools/call`, read by
/// `on_response` (backend answered) or `on_request_complete` (it never did)
/// to invalidate a session that expired or whose endpoint is unreachable.
struct ForwardedCall {
    /// Whether a backend response arrived.
    answered: bool,
    /// The client's JSON-RPC request id, for an error the broker writes in
    /// the response phase, where the request body is gone.
    id: serde_json::Value,
    /// Session map key.
    key: BackendSessionKey,
    /// The slot this call uses, held until the request completes so capacity
    /// pressure or idle expiry cannot evict the mapping mid-call and let an
    /// overlapping call open a second backend session. Dropping the request
    /// context releases it on every path.
    slot: Arc<SessionSlot>,
    /// Backend session id sent upstream, `None` when the backend issued none.
    session_id: Option<http::HeaderValue>,
    /// Endpoint the backend session lives on.
    ///
    /// The broker resolves the session in the request-body phase, but core
    /// rebuilds `pinned_endpoint_address` empty for every phase, so the pin is
    /// carried here and applied in the header phase that runs the
    /// `load_balancer`.
    endpoint: Option<Arc<str>>,
}

/// The exact catalog target this `require_policy: true` instance resolved
/// for one request's `tools/call`, held in this instance's own filter state
/// from `on_request_body` until `on_selected_upstream_request_body` finishes
/// the call once a downstream authorization stage has approved it.
///
/// Lives in `filter_state`, not request extensions: the same instance
/// resolves and finishes a given request, so no other instance needs to read
/// it. [`PreparedMcpTool`] is still published to request extensions, since
/// that is what the separate authorization stage reads.
struct PendingToolCall {
    /// Listing snapshot and target selected before authorization.
    tool: discovery::ToolRef,
    /// Client-visible name used to resolve the selected catalog entry.
    exposed_name: String,
    /// JSON-RPC request id binding this resolution to one invocation.
    request_id: serde_json::Value,
    /// Current-profile backend handshake completed during resolution, so
    /// finishing forwards on the session already pinned instead of acquiring
    /// one itself. `None` in the stateless profile, which has no sessions.
    current: Option<BackendInit>,
}

// -----------------------------------------------------------------------------
// McpBrokerFilter
// -----------------------------------------------------------------------------

/// MCP static catalog filter that aggregates tool catalogs from multiple backend
/// MCP servers and handles `tools/list`, `tools/call`, and current-profile
/// broker methods (`initialize`, `ping`, and `notifications/initialized`).
///
/// In the stateless profile, `tools/call` routes to the configured backend
/// cluster by exposed tool name, stripping the public prefix from `params.name`
/// and repairing the forwarded `Mcp-Name` header before forwarding.
///
/// In the current profile, `tools/call` returns `-32601` unless
/// `backend_sessions` is configured. With it, the broker lazily runs the
/// backend `initialize` / `notifications/initialized` handshake once per
/// `(Mcp-Session-Id, server)` pair at the server's top-level cluster, keeping
/// every later exchange on the endpoint `initialize` reached, then forwards
/// the call to that
/// cluster with the backend `Mcp-Session-Id`. A backend `404` means that
/// backend session expired: the broker drops the mapping, answers the call
/// with a `-32603` JSON-RPC error whose `data.reason` is `session_expired`,
/// and reinitializes on the next call. A `404` from a backend that issued no
/// session is answered with `data.reason` `rejected` instead. The gateway
/// session stays valid. The broker answers a request the server sends on an
/// open response stream, such as `ping`, within that stream's
/// `max_connections` slot; every other exchange needs a free slot.
/// Server clusters must be declared in top-level `clusters:`; an undeclared
/// one fails config load.
///
/// With `backend_sessions`, `initialize` issues signed gateway session ids,
/// and a request carrying a well-formed id the broker did not issue, or one
/// a `DELETE` ended, gets HTTP `404` on every method; the client sends a new
/// `initialize` without the header. A malformed header (empty, too long, or
/// with characters outside visible ASCII) gets `400`. A `DELETE` that would end a session still holding backend
/// sessions created with other credentials answers `409` and leaves it usable.
/// Ownership follows the forwarded credential, so a caller whose token was
/// refreshed or re-minted gets `409` on its own session until the older
/// backend sessions expire.
///
/// A server with `discover: true` contributes the tools its own `tools/list`
/// returns instead of `tools:`. In the current profile the listing runs inside
/// the caller's backend session (which needs `backend_sessions`). Stateless
/// discovery forwards no client headers. With `require_policy: true`, it shares
/// cached listings across authenticated callers only when the discovery chain
/// has no filters. An outbound filter can read caller context, so a nonempty
/// chain discovers afresh. A `tool_overrides` entry replaces a listed tool's
/// description or hides it (`hidden: true`), and never adds a tool. A listing
/// older than `discovery.max_age_ms` is rediscovered before use; a failure
/// keeps it for at most 30 seconds more, and a backend `401` or `403` drops it.
///
/// When every server discovers its tools and none has a listing for the
/// caller because each discovery failed, `tools/list` answers JSON-RPC
/// `-32603` `tool discovery failed` instead of an empty list, with HTTP `200`
/// in the current profile and `502` in the stateless profile.
/// `error.data.servers` names each failed server with a reason label, such as
/// `timeout`, `transport`, or `rejected`. A static server, a surviving
/// listing, or a server that lists no tools keeps the answer a success.
/// A successful list includes `result._meta["io.github.praxis-proxy/discoveryFailures"]`
/// when discovery failed for any server, using the same `{server, reason}`
/// entries. This includes failed refreshes while an aged listing is still served.
///
/// # YAML
///
/// ```yaml
/// filter: mcp
/// path: /mcp
/// max_body_bytes: 65536
/// servers:
///   - name: weather
///     cluster: weather-mcp
///     path: /mcp
///     tool_prefix: weather_
///     tools:
///       - name: get_weather
///         description: Get current weather
///   - name: calendar
///     cluster: calendar-mcp
///     path: /mcp
///     tool_prefix: cal_
///     tools:
///       - name: create_event
///         description: Create a calendar event
/// ```
pub(crate) struct McpBrokerFilter {
    /// Current-profile backend session runtime, when configured.
    backend: Option<BackendSessions>,
    /// Cache scope for stateless responses.
    cache_scope: CacheScope,
    /// Cache TTL in milliseconds for stateless responses.
    cache_ttl_ms: u64,
    /// Require a downstream request-policy authorization stage to approve
    /// this instance's resolved `tools/call` target before it is forwarded.
    require_policy: bool,
    /// Protocol version the broker uses in responses.
    default_version: String,
    /// Per-caller runtime tool discovery, when any server discovers.
    discovery: Option<Discovery>,
    /// Shared JSON-RPC parser configuration.
    json_rpc_config: JsonRpcConfig,
    /// Maximum body bytes for `StreamBuffer`.
    max_body_bytes: usize,
    /// Configured protocol profile.
    protocol_profile: ProtocolProfile,
    /// Public path this MCP broker handles (e.g. `/mcp`).
    public_path: String,
    /// Configured servers in configuration order.
    servers: Vec<BrokerServer>,
    /// The catalog every caller sees without discovery.
    static_catalog: CallerCatalog,
    /// Each server's static tools, in configuration order.
    static_tools: Vec<ServerTools>,
    /// Implemented versions used for protocol version negotiation.
    supported_versions: Vec<String>,
}

impl McpBrokerFilter {
    /// Return true when this MCP config selects static catalog behavior.
    pub(crate) fn matches_config(config: &serde_yaml::Value) -> bool {
        config.get("servers").is_some()
    }

    /// Create a filter from parsed YAML config.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is invalid or if
    /// the static tool catalog cannot be serialized.
    #[cfg(test)]
    pub(crate) fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        Self::from_config_with_binding(config, None, None)
    }

    /// Create a filter, resolving server clusters and binding the backend
    /// outbound chain when `backend_sessions` is configured.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the config is invalid, if
    /// `backend_sessions` is configured without a chain-binding context, if a
    /// server cluster is not declared, or if the outbound chain cannot be
    /// bound.
    #[expect(
        clippy::too_many_lines,
        reason = "binds the session and discovery transports in one place"
    )]
    pub(crate) fn from_config_with_binding(
        config: &serde_yaml::Value,
        binding: Option<&ChainBindingContext<'_>>,
        fallback_client: Option<SubRequestClient>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: McpBrokerConfig = parse_filter_config("mcp", config)?;
        let handshake_filters = cfg
            .backend_sessions
            .as_ref()
            .map(|sessions| sessions.outbound_filters.clone());
        let discovery_filters = cfg
            .discovery
            .as_ref()
            .and_then(|discovery| discovery.outbound_filters.clone())
            .unwrap_or_default();
        let servers_cfg = cfg.servers.clone();
        let (validated, catalog) = build_config(cfg)?;
        let backend = match (validated.backend_sessions.as_ref(), handshake_filters) {
            (Some(settings), Some(filters)) => {
                let Some(binding) = binding else {
                    return Err("mcp: backend_sessions requires chain-binding registration".into());
                };
                let (pipeline, clusters) = bind_backend_chain(BACKEND_CHAIN_NAME, &servers_cfg, filters, binding)?;
                let client = Arc::new(FilteredMcpBackendClient::new(
                    pipeline,
                    clusters,
                    settings.max_response_bytes,
                    settings.handshake_timeout,
                ));
                Some(BackendSessions::new(
                    client,
                    fallback_client.clone(),
                    settings,
                    validated.supported_versions.clone(),
                    validated.require_policy,
                )?)
            },
            _ => None,
        };
        let discovery = match validated.discovery.as_ref() {
            Some(settings) => {
                // Discovery inside a backend session lists through that
                // session's client; only the stateless profile binds its own
                // chain.
                let stateless_pages = match (backend.is_some(), settings.stateless.as_ref()) {
                    (true, _) => None,
                    (false, Some(stateless)) => {
                        let Some(binding) = binding else {
                            return Err("mcp: discover requires chain-binding registration".into());
                        };
                        let (pipeline, clusters) =
                            bind_backend_chain(DISCOVERY_CHAIN_NAME, &servers_cfg, discovery_filters, binding)?;
                        let pages: Arc<dyn McpToolPages> = Arc::new(FilteredMcpBackendClient::new(
                            pipeline,
                            clusters,
                            stateless.max_response_bytes,
                            settings.timeout,
                        ));
                        Some(pages)
                    },
                    (false, None) => return Err("mcp: discover requires backend_sessions".into()),
                };
                Some(Discovery::new(settings, stateless_pages, fallback_client))
            },
            None => None,
        };
        Ok(Self::build(&validated, catalog, &servers_cfg, backend, discovery))
    }

    /// Allocate the filter from validated parts, outside the binding stack frame.
    #[expect(
        clippy::too_many_lines,
        reason = "initializes the broker from validated config in one allocation"
    )]
    fn build(
        validated: &config::ValidatedBrokerConfig,
        catalog: Vec<CatalogTool>,
        servers: &[McpServerConfig],
        backend: Option<BackendSessions>,
        discovery: Option<Discovery>,
    ) -> Box<Self> {
        let json_rpc_config = super::build_json_rpc_config(validated.max_body_bytes);
        let static_tools = group_by_server(catalog, servers.len());
        let static_catalog = CallerCatalog::assemble(&static_tools);

        Box::new(Self {
            backend,
            // Discovered tools are per caller, so no intermediary may share
            // a stateless listing between callers.
            cache_scope: if discovery.is_some() {
                CacheScope::Private
            } else {
                validated.cache_scope
            },
            cache_ttl_ms: validated.cache_ttl_ms,
            require_policy: validated.require_policy,
            default_version: validated.default_version.clone(),
            discovery,
            json_rpc_config,
            max_body_bytes: validated.max_body_bytes,
            protocol_profile: validated.protocol_profile,
            public_path: validated.path.clone(),
            servers: servers
                .iter()
                .map(|server| BrokerServer {
                    cluster: Arc::from(server.cluster.as_str()),
                    name: server.name.clone(),
                    path: server.path.clone(),
                    tool_prefix: server.tool_prefix.clone(),
                })
                .collect(),
            static_catalog,
            static_tools,
            supported_versions: validated.supported_versions.clone(),
        })
    }

    /// The backend chains this broker owns: the session chain, which
    /// current-profile discovery shares, and the stateless discovery chain.
    fn backend_chains(&self) -> impl Iterator<Item = &FilterPipeline> {
        let session = self.backend.as_ref().and_then(|backend| backend.client.chain());
        let discovery = self.discovery.as_ref().and_then(Discovery::stateless_chain);
        session.into_iter().chain(discovery)
    }

    // -------------------------------------------------------------------------
    // Method Dispatch
    // -------------------------------------------------------------------------

    /// Maps a JSON-RPC method to the MCP handler that owns it.
    #[expect(clippy::too_many_arguments, reason = "body reference needed for tools/call mutation")]
    async fn dispatch_method(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        value: &mut serde_json::Value,
        envelope: &JsonRpcEnvelope,
        method_str: &str,
        body: &mut Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        match self.protocol_profile {
            ProtocolProfile::Current => self.dispatch_current(ctx, value, envelope, method_str, body).await,
            ProtocolProfile::Stateless => Ok(self.dispatch_stateless(ctx, value, envelope, method_str, body).await),
        }
    }

    /// Current-profile dispatch.
    #[expect(clippy::too_many_arguments, reason = "body reference needed for tools/call mutation")]
    async fn dispatch_current(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        value: &mut serde_json::Value,
        envelope: &JsonRpcEnvelope,
        method_str: &str,
        body: &mut Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        if method_str.starts_with("notifications/") {
            return Ok(handle_notification(envelope));
        }

        if !has_valid_request_id(envelope) {
            return Ok(invalid_request_action(envelope));
        }

        let action = match method_str {
            "initialize" => self.handle_initialize(ctx, value, envelope),
            "tools/list" => match self.caller_catalog(ctx, envelope, None).await {
                Ok(catalog) => match catalog.outage() {
                    Some(failed) => discovery_outage_action(envelope, 200, failed),
                    None => handle_tools_list(&catalog, envelope),
                },
                Err(action) => action,
            },
            "tools/call" => self.handle_current_tools_call(ctx, value, envelope, body).await,
            "ping" => handle_ping(envelope),
            _ => {
                debug!(method_len = method_str.len(), "unsupported MCP method");
                json_rpc_error_action(envelope, -32601, "method not found")
            },
        };

        Ok(action)
    }

    /// Stateless-profile dispatch: validates stateless headers, then dispatches.
    #[expect(clippy::too_many_arguments, reason = "body reference needed for tools/call mutation")]
    #[expect(clippy::too_many_lines, reason = "linear dispatch with early returns")]
    async fn dispatch_stateless(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        value: &serde_json::Value,
        envelope: &JsonRpcEnvelope,
        method_str: &str,
        body: &mut Option<Bytes>,
    ) -> FilterAction {
        let is_notification = method_str.starts_with("notifications/");
        let tool_name = match self.validate_stateless_request(value, &ctx.request.headers, envelope, method_str) {
            Ok(tool_name) => tool_name,
            Err(action) => return action,
        };

        if is_notification {
            return json_rpc_error_action_with_status(envelope, 404, -32601, "method not found");
        }

        match method_str {
            "server/discover" => self.handle_server_discover(envelope),
            "tools/list" => self.handle_stateless_tools_list(ctx, envelope).await,
            "tools/call" => {
                let Some(tool_name) = tool_name else {
                    return FilterAction::Reject(Rejection::status(500));
                };
                if self.require_policy {
                    self.resolve_stateless_tools_call(ctx, envelope, tool_name).await
                } else {
                    self.handle_stateless_tools_call(ctx, value, envelope, tool_name, body)
                        .await
                }
            },
            "initialize" => json_rpc_error_action_with_status(
                envelope,
                404,
                -32601,
                "method not found: use server/discover for stateless profiles",
            ),
            _ => {
                debug!(method_len = method_str.len(), "unsupported MCP method");
                json_rpc_error_action_with_status(envelope, 404, -32601, "method not found")
            },
        }
    }

    /// Generates a new MCP session and returns MCP capabilities.
    ///
    /// With `backend_sessions`, the id is signed so later requests can prove
    /// the broker issued it.
    fn handle_initialize(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        value: &serde_json::Value,
        envelope: &JsonRpcEnvelope,
    ) -> FilterAction {
        record_client_protocol_version(ctx, value);
        let response_version = negotiate_protocol_version(value, &self.supported_versions, &self.default_version);
        let subject_id = authenticated_subject_id(ctx);
        let session_id = match self
            .backend
            .as_ref()
            .map(|backend| backend.issue_gateway_id(subject_id))
        {
            Some(Ok(id)) => id,
            Some(Err(error)) => {
                warn!(%error, "mcp gateway session issuance failed");
                return json_rpc_error_action(envelope, ERR_INTERNAL, "internal error");
            },
            None => format!("mcp-{}", ctx.id_generator.generate(ctx.time_source)),
        };

        debug!(session_id_len = session_id.len(), "MCP initialize");
        ctx.record_ai_metadata("mcp.session_id", session_id.clone());

        FilterAction::Reject(
            Rejection::status(200)
                .with_header("content-type", "application/json")
                .with_header("mcp-session-id", &session_id)
                .with_body(Bytes::from(
                    initialize_response_body(envelope, response_version).to_string(),
                )),
        )
    }

    /// Profile-aware DELETE handler.
    async fn handle_delete(&self, ctx: &HttpFilterContext<'_>) -> FilterAction {
        match self.protocol_profile {
            ProtocolProfile::Current => match self.backend.as_ref() {
                Some(backend) => self.end_gateway_session(ctx, backend).await,
                None => handle_delete_current(ctx),
            },
            ProtocolProfile::Stateless => FilterAction::Reject(Rejection::status(405)),
        }
    }

    // -------------------------------------------------------------------------
    // Current-Profile Backend Sessions
    // -------------------------------------------------------------------------

    /// Resolves the catalog target and acquires its backend session before
    /// either forwarding immediately or saving the target for dispatch.
    async fn acquire_current_call_session(
        &self,
        ctx: &HttpFilterContext<'_>,
        value: &serde_json::Value,
        envelope: &JsonRpcEnvelope,
        backend: &BackendSessions,
    ) -> Result<(discovery::ToolRef, BackendSessionKey, Arc<SessionSlot>, BackendInit), FilterAction> {
        let tool = self.find_call_tool(ctx, value, envelope).await?;
        let (server, key, version) = self.current_call_route(ctx, &tool, envelope)?;
        let Some(callout) = backend.callout(ctx) else {
            return Err(backend_error_action(
                envelope,
                &tool.server_name,
                &McpBackendError::Transport,
            ));
        };
        let target = BackendTarget {
            cluster: &server.cluster,
            path: &server.path,
        };
        let session = backend
            .ensure_session(&key, target, version, &callout, authenticated_subject_id(ctx))
            .await;
        backend.retire(&self.servers, &callout);
        let (slot, init) = session.map_err(|error| session_failure_action(envelope, &tool.server_name, &error))?;
        Ok((tool, key, slot, init))
    }

    /// Acquire a backend session and either forward now or defer to dispatch
    /// after policy. This instance owns session completion in both cases.
    async fn handle_current_tools_call(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        value: &mut serde_json::Value,
        envelope: &JsonRpcEnvelope,
        body: &mut Option<Bytes>,
    ) -> FilterAction {
        if self.require_policy
            && let Err(action) = require_verified_identity(ctx)
        {
            return action;
        }
        let Some(backend) = self.backend.as_ref() else {
            return json_rpc_error_action(envelope, -32601, "method not yet supported");
        };
        let (tool, key, slot, init) = match self.acquire_current_call_session(ctx, value, envelope, backend).await {
            Ok(acquired) => acquired,
            Err(action) => return action,
        };
        record_forwarded_call(ctx, id_value(envelope), key, slot, &init);
        if self.require_policy {
            if let Err(action) = publish_prepared_tool(ctx, &tool) {
                return action;
            }
            stage_cluster(ctx, &tool);
            ctx.insert_filter_state(PendingToolCall {
                exposed_name: tool.exposed_name.clone(),
                request_id: id_value(envelope),
                tool,
                current: Some(init),
            });
            FilterAction::Continue
        } else {
            forward_current_tools_call(ctx, value, body, &tool, &init);
            FilterAction::Release
        }
    }

    /// The catalog the caller sees.
    ///
    /// Servers whose listing for this caller is missing or older than
    /// `max_age` are discovered first, all at once within
    /// `discovery.timeout_ms`. In the current profile each listing runs in
    /// the caller's backend session for that server. With `wanted`, only the
    /// server owning that name is refreshed when the cached catalog exposes
    /// it, so a `tools/call` neither waits on other servers nor routes on an
    /// aged listing. A server that fails keeps the caller's previous listing
    /// for a short grace, unless the backend refused the caller.
    ///
    /// # Errors
    ///
    /// Returns the action rejecting a request discovery cannot run for,
    /// before any cached listing is read: a current-profile request without
    /// a gateway session (HTTP 400) or with an unsupported protocol version.
    #[expect(
        clippy::too_many_lines,
        reason = "cache read, discovery, and fallbacks share one owner"
    )]
    async fn caller_catalog(
        &self,
        ctx: &HttpFilterContext<'_>,
        envelope: &JsonRpcEnvelope,
        wanted: Option<&str>,
    ) -> Result<CallerCatalog, FilterAction> {
        let Some(discovery) = self.discovery.as_ref() else {
            return Ok(self.static_catalog.clone());
        };
        if self.require_policy {
            require_verified_identity(ctx)?;
        }
        let view = BrokerView {
            servers: &self.servers,
            static_tools: &self.static_tools,
        };
        let settings = match (discovery.stateless_transport(), self.backend.as_ref()) {
            (Some(settings), _) => settings,
            (None, Some(backend)) => CalloutSettings {
                fallback_client: backend.fallback_client.as_ref(),
                forward_headers: &backend.forward_headers,
                budget: discovery.timeout(),
            },
            (None, None) => return Ok(self.static_catalog.clone()),
        };
        let scope = self.discovery_scope(ctx, envelope)?;
        let callout = request_callout(ctx, settings.fallback_client, settings.forward_headers, settings.budget);
        let mut listings = match (self.require_policy, self.protocol_profile, scope) {
            (true, ProtocolProfile::Current, RunScope::Session { gateway, .. }) => {
                discovery.cached_for_gateway_session(gateway)
            },
            (true, ProtocolProfile::Stateless, _) => {
                // Stateless discovery sends no client headers, but a bound
                // outbound filter can still read downstream context. Only
                // share a listing when there are no outbound filters.
                if discovery.stateless_chain().is_some_and(FilterPipeline::is_empty) {
                    discovery.cached(&http::HeaderMap::new())
                } else {
                    discovery.uncached()
                }
            },
            _ => {
                let forwarded = callout.as_ref().map_or_else(
                    || copy_forwarded_headers(settings.forward_headers, &ctx.request.headers),
                    |callout| callout.forwarded_headers.clone(),
                );
                discovery.cached(&forwarded)
            },
        };
        if let Some(owner) = wanted.and_then(|name| listings.owner_of(view, name)) {
            listings.only(owner);
        }
        if listings.needed.is_empty() {
            return Ok(discovery.catalog(view, &listings, wanted.is_none()));
        }
        let Some(callout) = callout else {
            discovery.fail_needed(
                view,
                &mut listings,
                &DiscoveryError::Backend(McpBackendError::Transport),
            );
            return Ok(discovery.catalog(view, &listings, wanted.is_none()));
        };
        let run = DiscoveryRun { callout, scope };
        Box::pin(discovery.discover(view, &run, &mut listings)).await;
        if let RunScope::Session { backend, .. } = run.scope {
            backend.retire(&self.servers, &run.callout);
        }
        Ok(discovery.catalog(view, &listings, wanted.is_none()))
    }

    /// Where this request's discoveries run, or the action rejecting it.
    fn discovery_scope<'a>(
        &'a self,
        ctx: &'a HttpFilterContext<'_>,
        envelope: &JsonRpcEnvelope,
    ) -> Result<RunScope<'a>, FilterAction> {
        let (ProtocolProfile::Current, Some(backend)) = (self.protocol_profile, self.backend.as_ref()) else {
            // Stateless dispatch has validated the header.
            let version = header_str(&ctx.request.headers, "mcp-protocol-version").unwrap_or(&self.default_version);
            return Ok(RunScope::Stateless { version });
        };
        let gateway = gateway_session_id(ctx).ok_or_else(|| {
            json_rpc_error_action_with_status(envelope, 400, ERR_INVALID_REQUEST, "missing or invalid Mcp-Session-Id")
        })?;
        let subject_id = authenticated_subject_id(ctx);
        if !backend.gateway_id_is_live(gateway, subject_id) {
            return Err(json_rpc_error_action_with_status(
                envelope,
                404,
                ERR_INVALID_REQUEST,
                UNKNOWN_GATEWAY_SESSION,
            ));
        }
        let version = self.requested_backend_version(ctx, envelope)?;
        Ok(RunScope::Session {
            backend,
            gateway,
            subject_id,
            version,
        })
    }

    /// The caller's catalog tool a `tools/call` names, or the error to
    /// return. A name the catalog does not hold gets `unknown tool`: a
    /// JSON-RPC error with HTTP 200 in the current profile, HTTP 400 in the
    /// stateless profile.
    async fn find_call_tool(
        &self,
        ctx: &HttpFilterContext<'_>,
        value: &serde_json::Value,
        envelope: &JsonRpcEnvelope,
    ) -> Result<discovery::ToolRef, FilterAction> {
        let invalid = |detail: &str| match self.protocol_profile {
            ProtocolProfile::Current => json_rpc_error_action(envelope, ERR_INVALID_PARAMS, detail),
            ProtocolProfile::Stateless => invalid_params_action(envelope, detail),
        };
        let tool_name = extract_tool_name(value).map_err(invalid)?;
        self.find_call_tool_named(ctx, envelope, tool_name).await
    }

    /// Resolve the named tool from this request's catalog.
    async fn find_call_tool_named(
        &self,
        ctx: &HttpFilterContext<'_>,
        envelope: &JsonRpcEnvelope,
        tool_name: &str,
    ) -> Result<discovery::ToolRef, FilterAction> {
        let invalid = |detail: &str| match self.protocol_profile {
            ProtocolProfile::Current => json_rpc_error_action(envelope, ERR_INVALID_PARAMS, detail),
            ProtocolProfile::Stateless => invalid_params_action(envelope, detail),
        };
        self.caller_catalog(ctx, envelope, Some(tool_name))
            .await?
            .find(tool_name)
            .ok_or_else(|| invalid("unknown tool"))
    }

    /// Resolve the server, the session map key, and the backend protocol
    /// version for a current-profile `tools/call` of `tool`, or the error to
    /// return.
    fn current_call_route(
        &self,
        ctx: &HttpFilterContext<'_>,
        tool: &CatalogTool,
        envelope: &JsonRpcEnvelope,
    ) -> Result<(&BrokerServer, BackendSessionKey, &str), FilterAction> {
        let gateway = gateway_session_id(ctx).ok_or_else(|| {
            json_rpc_error_action_with_status(envelope, 400, ERR_INVALID_REQUEST, "missing or invalid Mcp-Session-Id")
        })?;
        let server = self
            .servers
            .get(tool.server_index)
            .ok_or_else(|| json_rpc_error_action(envelope, ERR_INTERNAL, "unknown backend server"))?;
        let key = BackendSessionKey {
            gateway_session: Box::from(gateway),
            server: tool.server_index,
        };
        let version = self.requested_backend_version(ctx, envelope)?;
        Ok((server, key, version))
    }

    /// Configured name of the server at `index`. Read from the server list
    /// because a discovering server has no static catalog entry.
    fn server_name(&self, index: usize) -> &str {
        self.servers.get(index).map_or("", |server| server.name.as_str())
    }

    /// Answer for a forwarded call whose backend returned `404`. Passed
    /// through, that status would tell the client that its gateway session is
    /// gone (MCP Streamable HTTP, session management item 4), so the broker
    /// answers the call itself.
    fn backend_not_found_action(&self, call: &ForwardedCall) -> FilterAction {
        let server = self.server_name(call.key.server);
        if call.session_id.is_some() {
            backend_session_error_action(&call.id, "backend session expired", server, "session_expired", None)
        } else {
            backend_session_error_action(&call.id, "backend rejected the call", server, "rejected", Some(404))
        }
    }

    /// Protocol version offered to the backend: the client's
    /// `MCP-Protocol-Version`, or the broker default when the header is absent.
    /// A present but unsupported or undecodable version is rejected with
    /// HTTP 400.
    fn requested_backend_version(
        &self,
        ctx: &HttpFilterContext<'_>,
        envelope: &JsonRpcEnvelope,
    ) -> Result<&str, FilterAction> {
        let Some(value) = ctx.request.headers.get("mcp-protocol-version") else {
            return Ok(self.default_version.as_str());
        };
        // The raw bytes are not echoed back.
        let requested = value
            .to_str()
            .map_err(|_invalid| unsupported_version_action(envelope, "", &self.supported_versions))?;
        self.supported_versions
            .iter()
            .find(|v| v.as_str() == requested)
            .map(String::as_str)
            .ok_or_else(|| unsupported_version_action(envelope, requested, &self.supported_versions))
    }

    /// Parse a complete POST body into its JSON value and JSON-RPC envelope,
    /// or return the action answering the request instead.
    ///
    /// An unknown or ended session id wins over body errors, so the client
    /// always learns to reinitialize (MCP Streamable HTTP, session management
    /// items 3 and 4).
    fn parse_request_body(
        &self,
        ctx: &HttpFilterContext<'_>,
        body: Option<&Bytes>,
    ) -> Result<(serde_json::Value, JsonRpcEnvelope), FilterAction> {
        let gateway_rejection = self.gateway_session_rejection(ctx);
        let body_error =
            || FilterAction::Reject(Rejection::status(gateway_rejection.map_or(400, |(status, _)| status)));
        let Some(chunk) = body else {
            return Err(gateway_rejection.map_or(FilterAction::Continue, |_| body_error()));
        };
        let value = serde_json::from_slice::<serde_json::Value>(chunk).map_err(|_invalid| body_error())?;
        let Ok(Some(envelope)) = parse_json_rpc_value(&value, &self.json_rpc_config) else {
            return Err(body_error());
        };
        if let Some((status, message)) = gateway_rejection {
            return Err(json_rpc_error_action_with_status(
                &envelope,
                status,
                ERR_INVALID_REQUEST,
                message,
            ));
        }
        Ok((value, envelope))
    }

    /// The status and message rejecting a request whose gateway
    /// `Mcp-Session-Id` this broker did not issue or that a `DELETE` ended
    /// (HTTP 404, so the client sends a new `initialize`), or whose header is
    /// malformed (HTTP 400). Applies to every method, `initialize` included.
    /// Requests without the header, and brokers without `backend_sessions`,
    /// pass.
    fn gateway_session_rejection(&self, ctx: &HttpFilterContext<'_>) -> Option<(u16, &'static str)> {
        let backend = self.backend.as_ref()?;
        ctx.request.headers.get(&MCP_SESSION_ID)?;
        let Some(gateway) = gateway_session_id(ctx) else {
            return Some((400, "missing or invalid Mcp-Session-Id"));
        };
        if backend.gateway_id_is_live(gateway, authenticated_subject_id(ctx)) {
            return None;
        }
        debug!("mcp gateway session unknown or ended");
        Some((404, UNKNOWN_GATEWAY_SESSION))
    }

    /// Current-profile `DELETE` with `backend_sessions`: end a live gateway
    /// session and terminate the backend sessions the caller created in it.
    ///
    /// When backend sessions or handshakes created with other credentials
    /// remain, the caller's own sessions are still terminated but the gateway
    /// session stays usable and the answer is `409`: presenting the id alone
    /// must not end a session someone else is using.
    async fn end_gateway_session(&self, ctx: &HttpFilterContext<'_>, backend: &BackendSessions) -> FilterAction {
        if ctx.request.headers.get(&MCP_SESSION_ID).is_none() {
            return FilterAction::Reject(Rejection::status(400));
        }
        if let Some((status, _)) = self.gateway_session_rejection(ctx) {
            return FilterAction::Reject(Rejection::status(status));
        }
        let Some(gateway) = gateway_session_id(ctx) else {
            return FilterAction::Reject(Rejection::status(400));
        };
        let callout = backend.callout(ctx);
        let credential = match callout.as_ref() {
            Some(callout) => credential_fingerprint(&callout.forwarded_headers),
            None => credential_fingerprint(&backend.forwarded_headers(&ctx.request.headers)),
        };
        let subject_id = authenticated_subject_id(ctx);
        // Ending the id under the map lock orders it with every handshake
        // start: a later handshake sees the id ended and opens nothing.
        let removal = backend.store.remove_gateway(
            gateway,
            &credential,
            || backend.gateway_id_is_live(gateway, subject_id),
            || backend.end_gateway_id(gateway, subject_id),
        );
        let status = match (removal.foreign, removal.ended) {
            (true, _) => 409,
            // A concurrent DELETE ended it first.
            (false, false) => 404,
            (false, true) => 204,
        };
        self.terminate_retired(backend, callout.as_ref(), removal.retired).await;
        FilterAction::Reject(Rejection::status(status))
    }

    /// Best-effort termination of backend sessions removed by a `DELETE`,
    /// with the caller's credentials. Without a transport they are queued as
    /// retired so a later request terminates them.
    async fn terminate_retired(
        &self,
        backend: &BackendSessions,
        callout: Option<&BackendCallout>,
        retired: Vec<RetiredSession>,
    ) {
        let Some(callout) = callout else {
            for session in retired {
                backend.store.push_retired(session);
            }
            return;
        };
        for session in retired {
            let Some(server) = self.servers.get(session.server) else {
                continue;
            };
            let target = BackendTarget {
                cluster: &server.cluster,
                path: &server.path,
            };
            if let Err(error) = backend.client.terminate(target, &session.session.init, callout).await {
                debug!(reason = error.reason(), "mcp backend session termination failed");
            }
        }
        backend.retire(&self.servers, callout);
    }

    // -------------------------------------------------------------------------
    // Stateless Header Validation
    // -------------------------------------------------------------------------

    /// Validate a complete stateless request in the same order used for
    /// dispatch, returning its client-visible tool name when it is a call.
    fn validate_stateless_request<'a>(
        &self,
        value: &'a serde_json::Value,
        request_headers: &http::HeaderMap,
        envelope: &JsonRpcEnvelope,
        method_str: &str,
    ) -> Result<Option<&'a str>, FilterAction> {
        if method_str.starts_with("notifications/") {
            if let Some(action) = self.validate_stateless_headers(value, request_headers, envelope, method_str) {
                return Err(action);
            }
            return Ok(None);
        }

        if !has_valid_request_id(envelope) {
            return Err(invalid_request_action(envelope));
        }

        let tool_name = if method_str == "tools/call" {
            Some(extract_tool_name(value).map_err(|detail| invalid_params_action(envelope, detail))?)
        } else {
            None
        };
        if let Some(action) = self.validate_stateless_headers(value, request_headers, envelope, method_str) {
            return Err(action);
        }
        Ok(tool_name)
    }

    /// Validates stateless request metadata headers.
    ///
    /// Returns `Some(FilterAction)` if validation fails, `None` if it passes.
    fn validate_stateless_headers(
        &self,
        value: &serde_json::Value,
        request_headers: &http::HeaderMap,
        envelope: &JsonRpcEnvelope,
        method_str: &str,
    ) -> Option<FilterAction> {
        let header_method = header_str(request_headers, "mcp-method");
        let header_name = header_str(request_headers, "mcp-name");
        let params_meta = value.get("params").and_then(|p| p.get("_meta"));

        if let Some(action) = self.validate_protocol_version(params_meta, request_headers, envelope) {
            return Some(action);
        }

        if let Some(action) = validate_mcp_method(header_method, envelope, method_str) {
            return Some(action);
        }

        if let Some(msg) = validate_params_meta(params_meta) {
            return Some(header_mismatch_action(envelope, msg));
        }

        validate_mcp_name_header(value, envelope, method_str, header_name)
    }

    /// Validates `MCP-Protocol-Version` header and `params._meta` version.
    fn validate_protocol_version(
        &self,
        params_meta: Option<&serde_json::Value>,
        request_headers: &http::HeaderMap,
        envelope: &JsonRpcEnvelope,
    ) -> Option<FilterAction> {
        let header_version = header_str(request_headers, "mcp-protocol-version");

        let body_version = params_meta
            .and_then(|m| m.get("io.modelcontextprotocol/protocolVersion"))
            .and_then(|v| v.as_str());

        let Some(header_version) = header_version else {
            return Some(header_mismatch_action(envelope, "missing MCP-Protocol-Version header"));
        };

        let Some(body_version) = body_version else {
            return Some(header_mismatch_action(
                envelope,
                "missing params._meta[\"io.modelcontextprotocol/protocolVersion\"]",
            ));
        };

        if header_version != body_version {
            return Some(header_mismatch_action(
                envelope,
                "MCP-Protocol-Version header does not match body _meta protocol version",
            ));
        }

        if !self.supported_versions.iter().any(|v| v == header_version) {
            return Some(unsupported_version_action(
                envelope,
                header_version,
                &self.supported_versions,
            ));
        }

        None
    }

    // -------------------------------------------------------------------------
    // Stateless Response Builders
    // -------------------------------------------------------------------------

    /// `server/discover` response for the stateless profile.
    fn handle_server_discover(&self, envelope: &JsonRpcEnvelope) -> FilterAction {
        let response = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id_value(envelope),
            "result": {
                "cacheScope": self.cache_scope.as_str(),
                "capabilities": {
                    "tools": { "listChanged": false },
                },
                "resultType": "complete",
                "serverInfo": {
                    "name": SERVER_NAME,
                    "version": SERVER_VERSION,
                },
                "supportedVersions": self.supported_versions,
                "ttlMs": self.cache_ttl_ms,
            },
        });

        trace!("serving server/discover");

        FilterAction::Reject(
            Rejection::status(200)
                .with_header("content-type", "application/json")
                .with_body(Bytes::from(response.to_string())),
        )
    }

    /// Route a stateless `tools/call` to the configured backend cluster.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatch passes the validated name and optional resolved target"
    )]
    async fn handle_stateless_tools_call(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        value: &serde_json::Value,
        envelope: &JsonRpcEnvelope,
        exposed_name: &str,
        body: &mut Option<Bytes>,
    ) -> FilterAction {
        let tool = match self.find_call_tool_named(ctx, envelope, exposed_name).await {
            Ok(tool) => tool,
            Err(action) => return action,
        };
        finalize_stateless_call(ctx, value, body, &tool);
        FilterAction::Release
    }

    /// Resolves a stateless `tools/call`'s target without forwarding it, for
    /// `require_policy: true`. The stateless profile has no backend
    /// sessions, so unlike the current profile there is nothing further to
    /// acquire.
    async fn resolve_stateless_tools_call(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        envelope: &JsonRpcEnvelope,
        exposed_name: &str,
    ) -> FilterAction {
        if let Err(action) = require_verified_identity(ctx) {
            return action;
        }
        let tool = match self.find_call_tool_named(ctx, envelope, exposed_name).await {
            Ok(tool) => tool,
            Err(action) => return action,
        };
        if let Err(action) = publish_prepared_tool(ctx, &tool) {
            return action;
        }
        stage_cluster(ctx, &tool);
        ctx.insert_filter_state(PendingToolCall {
            exposed_name: tool.exposed_name.clone(),
            request_id: id_value(envelope),
            tool,
            current: None,
        });
        FilterAction::Continue
    }

    /// `tools/list` response for the stateless profile with cache metadata.
    async fn handle_stateless_tools_list(
        &self,
        ctx: &HttpFilterContext<'_>,
        envelope: &JsonRpcEnvelope,
    ) -> FilterAction {
        let catalog = match self.caller_catalog(ctx, envelope, None).await {
            Ok(catalog) => catalog,
            Err(action) => return action,
        };
        if let Some(failed) = catalog.outage() {
            return discovery_outage_action(envelope, 502, failed);
        }
        let mut result = tools_list_result(&catalog);
        result.insert("cacheScope".to_owned(), serde_json::json!(self.cache_scope.as_str()));
        result.insert("resultType".to_owned(), serde_json::json!("complete"));
        // A catalog served from an aged listing must not be reused.
        result.insert(
            "ttlMs".to_owned(),
            serde_json::json!(if catalog.is_stale() { 0 } else { self.cache_ttl_ms }),
        );
        let response = serde_json::Value::Object(serde_json::Map::from_iter([
            ("jsonrpc".to_owned(), serde_json::json!("2.0")),
            ("id".to_owned(), id_value(envelope)),
            ("result".to_owned(), serde_json::Value::Object(result)),
        ]));

        trace!(tool_count = catalog.len(), "serving stateless tools/list");

        FilterAction::Reject(
            Rejection::status(200)
                .with_header("content-type", "application/json")
                .with_body(Bytes::from(response.to_string())),
        )
    }
}

#[async_trait]
impl HttpFilter for McpBrokerFilter {
    fn name(&self) -> &'static str {
        "mcp"
    }

    /// Install server runtime resources (the endpoint health registry and the
    /// private-upstream posture among them) in the backend session and
    /// stateless discovery chains, so their exchanges select and dial
    /// endpoints the way the main proxy path does.
    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        if let Some(backend) = self.backend.as_mut() {
            backend.visit_nested_pipelines(visitor);
        }
        if let Some(discovery) = self.discovery.as_mut() {
            discovery.visit_nested_pipelines(visitor);
        }
    }

    /// Files the operator's backend `outbound_filters` read, so editing one
    /// reloads the configuration.
    fn referenced_files(&self) -> Vec<std::path::PathBuf> {
        self.backend_chains()
            .flat_map(FilterPipeline::referenced_files)
            .collect()
    }

    fn apply_insecure_options(&self, options: &InsecureOptions) {
        for chain in self.backend_chains() {
            chain.apply_insecure_options(options);
        }
    }

    fn selects_cluster(&self) -> bool {
        self.protocol_profile == ProtocolProfile::Stateless || self.backend.is_some()
    }

    fn selected_clusters(&self) -> Vec<String> {
        if !self.selects_cluster() {
            return Vec::new();
        }

        self.servers.iter().map(|server| server.cluster.to_string()).collect()
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(BodyRequirement::Optional)
    }

    /// Declares that a verified identity must exist before this instance's
    /// body phase resolves a `tools/call` target, so Core can validate the
    /// chain carries an authorization stage that authenticates ahead of it.
    /// A standalone instance (the default) participates in no such chain and
    /// declares none.
    fn request_policy_stage(&self) -> Option<RequestPolicyStage> {
        self.require_policy.then_some(RequestPolicyStage::Resolve)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer {
            max_bytes: Some(self.max_body_bytes),
        }
    }

    /// `require_policy: true` defers a resolved `tools/call`'s body rewrite
    /// to `on_selected_upstream_request_body`, so the rewrite that selects
    /// the backend tool never runs before a request-policy authorization
    /// stage has approved it. A standalone instance already finishes the
    /// rewrite in its own body phase and needs no further access here.
    fn selected_upstream_request_body_access(&self) -> BodyAccess {
        if self.require_policy {
            BodyAccess::ReadWrite(BodyRequirement::Optional)
        } else {
            BodyAccess::None
        }
    }

    /// Finishes a `tools/call` this instance resolved earlier in its own
    /// body phase, once authorization has approved it and the load balancer
    /// has selected its cluster.
    ///
    /// Returns [`SelectedUpstreamBodyOutcome::Continue`] with nothing further
    /// to do when no [`PendingToolCall`] is pending: an intentional skip, not
    /// a failure, for a method this instance never resolves a `tools/call`
    /// for (it already answered locally in its own body phase, so no cluster
    /// is ever selected and this hook never runs for it), and for a
    /// conditional-branch instance whose request conditions this request did
    /// not match (Core calls this hook only for a filter that executed
    /// during the request phase, so a nonparticipating instance's hook never
    /// runs regardless of how later request-phase filters change headers).
    ///
    /// Otherwise rewrites the tool name on the current request body, not a
    /// value cached at resolution time, so a filter that enriched the body
    /// between resolution and this hook (such as prompt enrichment) is
    /// preserved rather than overwritten. Fails closed when: the selected
    /// cluster no longer matches the resolved target; the current body no
    /// longer names `tools/call` or no longer carries the resolved request
    /// id or exposed tool name, as a rewrite that changed the call's
    /// identity would; or no `AuthorizedMcpTool` extension matches the
    /// resolved target, including a skipped authorization stage.
    async fn on_selected_upstream_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<SelectedUpstreamBodyOutcome, FilterError> {
        let Some(pending) = ctx.remove_filter_state::<PendingToolCall>() else {
            return Ok(SelectedUpstreamBodyOutcome::Continue);
        };
        let prepared = PreparedMcpTool {
            name: pending.tool.original_name.clone(),
            server_id: pending.tool.server_name.clone(),
        };
        let authorized = ctx
            .extensions
            .get::<AuthorizedMcpTool>()
            .is_some_and(|authorized| authorized.matches(&prepared));
        let cluster_matches = ctx.cluster.as_deref() == Some(pending.tool.cluster.as_str());
        if !authorized || !cluster_matches {
            debug!(authorized, cluster_matches, "resolved MCP call cannot be forwarded");
            return Ok(SelectedUpstreamBodyOutcome::Reject(Rejection::status(500)));
        }
        if finalize_pending_call(ctx, body, &pending).is_err() {
            debug!("buffered MCP request no longer matches the authorized call");
            return Ok(SelectedUpstreamBodyOutcome::Reject(Rejection::status(500)));
        }
        Ok(SelectedUpstreamBodyOutcome::Continue)
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if !request_path_matches(&ctx.request.uri, &self.public_path) {
            return Ok(FilterAction::Reject(Rejection::status(404)));
        }

        match ctx.request.method {
            http::Method::POST => {
                // With a pre-read body the body phase already resolved the
                // backend session; pin its endpoint for the load_balancer that
                // runs later in this phase.
                let pinned = ctx
                    .get_filter_state::<ForwardedCall>()
                    .and_then(|call| call.endpoint.clone());
                if pinned.is_some() {
                    ctx.pinned_endpoint_address = pinned;
                }
                Ok(FilterAction::Continue)
            },
            http::Method::DELETE => Ok(self.handle_delete(ctx).await),
            // A reconnecting client's GET with an ended id must learn the
            // session is gone; a live id keeps the 405.
            _ => Ok(FilterAction::Reject(Rejection::status(
                self.gateway_session_rejection(ctx).map_or(405, |(status, _)| status),
            ))),
        }
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if ctx.request.method != http::Method::POST {
            return Ok(FilterAction::Continue);
        }

        if !request_path_matches(&ctx.request.uri, &self.public_path) {
            return Ok(FilterAction::Reject(Rejection::status(404)));
        }

        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }

        let (mut value, envelope) = match self.parse_request_body(ctx, body.as_ref()) {
            Ok(parsed) => parsed,
            Err(action) => return Ok(action),
        };

        let Some(method_str) = &envelope.method else {
            return Ok(FilterAction::Reject(Rejection::status(400)));
        };

        record_mcp_method(ctx, method_str);

        self.dispatch_method(ctx, &mut value, &envelope, method_str, body).await
    }

    async fn on_response(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        // Without response headers no backend answered (core runs this hook
        // during cleanup after an upstream failure); `on_request_complete`
        // settles the call with the status the client received.
        let Some(status) = ctx.response_header.as_ref().map(|response| response.status) else {
            return Ok(FilterAction::Continue);
        };
        // The record stays until completion: it holds the session slot.
        let Some(call) = ctx.get_filter_state_mut::<ForwardedCall>() else {
            return Ok(FilterAction::Continue);
        };
        call.answered = true;
        // 404: the backend forgot the session. 502: an intermediary reports
        // the pinned endpoint unreachable; the session cannot move elsewhere.
        if !matches!(status, http::StatusCode::NOT_FOUND | http::StatusCode::BAD_GATEWAY) {
            return Ok(FilterAction::Continue);
        }
        let Some(backend) = self.backend.as_ref() else {
            return Ok(FilterAction::Continue);
        };
        if let Some(session_id) = call.session_id.as_ref() {
            backend.invalidate_forwarded(
                &call.key,
                session_id,
                "mcp backend session expired or unreachable; mapping invalidated",
            );
        }
        if status == http::StatusCode::BAD_GATEWAY {
            return Ok(FilterAction::Continue);
        }
        Ok(self.backend_not_found_action(call))
    }

    fn observes_request_completion(&self) -> bool {
        self.backend.is_some()
    }

    fn on_request_complete(&self, ctx: &mut HttpFilterContext<'_>, status: u16) {
        // Completion releases the call's slot. A call no backend answered
        // that ends in a proxy 502 or 504 could not reach its pinned endpoint
        // (refused, reset, TLS failure, or timed out), so the session it holds
        // is unusable; local rejections keep it. The mapping is invalidated
        // before the slot is released, so no other call can pick up the dead
        // session in between.
        let Some(ForwardedCall {
            answered,
            key,
            slot,
            session_id,
            ..
        }) = ctx.remove_filter_state::<ForwardedCall>()
        else {
            return;
        };
        let Some(backend) = self.backend.as_ref() else {
            return;
        };
        if !answered
            && matches!(status, 502 | 504)
            && let Some(session_id) = session_id.as_ref()
        {
            backend.invalidate_forwarded(
                &key,
                session_id,
                "mcp backend endpoint unreachable; mapping invalidated",
            );
        }
        backend.store.release(&key, slot);
    }
}

impl BackendSessions {
    /// Build the runtime from validated settings, drawing a fresh gateway
    /// session signing key.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the signing key cannot be generated.
    fn new(
        client: Arc<dyn McpBackendClient>,
        fallback_client: Option<SubRequestClient>,
        settings: &ValidatedBackendSessions,
        supported_versions: Vec<String>,
        subject_scoped: bool,
    ) -> Result<Self, FilterError> {
        Ok(Self {
            cleanup: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_CLEANUPS)),
            client,
            fallback_client,
            forward_headers: settings.forward_headers.clone(),
            gateway: GatewaySessions::new().map_err(|error| format!("mcp: backend_sessions: {error}"))?,
            handshake_timeout: settings.handshake_timeout,
            store: BackendSessionStore::new(settings.max_sessions, settings.idle_timeout),
            subject_scoped,
            supported_versions,
        })
    }

    /// The client's `tools/list` pages, for discovery inside a session.
    fn pages(&self) -> &dyn McpToolPages {
        &*self.client
    }

    /// Visit the backend session chain. Discovery inside a session runs
    /// through it too.
    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        if let Some(client) = Arc::get_mut(&mut self.client) {
            client.visit_nested_pipelines(visitor);
        } else {
            debug_assert!(
                false,
                "mcp backend session client must be uniquely owned during configuration"
            );
        }
    }

    /// Drop the mapping a forwarded call used, if it still holds that session.
    fn invalidate_forwarded(&self, key: &BackendSessionKey, session_id: &http::HeaderValue, message: &'static str) {
        if self.store.invalidate(key, session_id) {
            debug!(server = key.server, "{message}");
        }
    }

    /// Capture request-scoped callout resources, or `None` without a transport.
    fn callout(&self, ctx: &HttpFilterContext<'_>) -> Option<BackendCallout> {
        request_callout(
            ctx,
            self.fallback_client.as_ref(),
            &self.forward_headers,
            self.handshake_timeout,
        )
    }

    /// Copy the allowlisted client headers onto a handshake exchange.
    fn forwarded_headers(&self, request_headers: &http::HeaderMap) -> http::HeaderMap {
        copy_forwarded_headers(&self.forward_headers, request_headers)
    }

    /// Issue a gateway ID in this broker's configured identity scope.
    fn issue_gateway_id(&self, subject_id: Option<&str>) -> Result<String, gateway::IssueError> {
        if self.subject_scoped {
            self.gateway.issue_scoped(subject_id)
        } else {
            self.gateway.issue()
        }
    }

    /// Check a gateway ID in this broker's configured identity scope.
    fn gateway_id_is_live(&self, id: &str, subject_id: Option<&str>) -> bool {
        if self.subject_scoped {
            self.gateway.is_live_scoped(id, subject_id)
        } else {
            self.gateway.is_live(id)
        }
    }

    /// End a gateway ID in this broker's configured identity scope.
    fn end_gateway_id(&self, id: &str, subject_id: Option<&str>) -> bool {
        if self.subject_scoped {
            self.gateway.end_scoped(id, subject_id)
        } else {
            self.gateway.end(id)
        }
    }

    /// Return the backend session for `key`, running the handshake when the
    /// key has none or when the caller's credentials differ from the ones
    /// that created it. Concurrent callers for one key share one handshake.
    #[expect(
        clippy::too_many_arguments,
        reason = "session acquisition checks the verified gateway subject under lock"
    )]
    async fn ensure_session(
        &self,
        key: &BackendSessionKey,
        target: BackendTarget<'_>,
        protocol_version: &str,
        callout: &BackendCallout,
        subject_id: Option<&str>,
    ) -> Result<(Arc<SessionSlot>, BackendInit), McpBackendError> {
        let credential = credential_fingerprint(&callout.forwarded_headers);
        let slot = self
            .store
            .slot(key, || self.gateway_id_is_live(&key.gateway_session, subject_id))?;
        if let Some(init) = slot.current(&credential) {
            return Ok((slot, init));
        }
        let (outcome, init) = self
            .serialized_handshake(key, &slot, target, protocol_version, callout, subject_id)
            .await?;
        match outcome {
            None => Ok((slot, init)),
            Some(Publish::Published(replaced)) => {
                if let Some(session) = replaced {
                    self.store.push_retired(RetiredSession {
                        server: key.server,
                        session,
                    });
                }
                Ok((slot, init))
            },
            Some(Publish::Cancelled(session)) => {
                self.abandon(target, &session.init, callout).await;
                Err(McpBackendError::SessionClosed)
            },
        }
    }

    /// Run the handshake under the slot's permit. Returns `None` for the
    /// outcome when a concurrent caller published a usable session first.
    #[expect(
        clippy::too_many_arguments,
        reason = "the key gates the start on its gateway session"
    )]
    async fn serialized_handshake(
        &self,
        key: &BackendSessionKey,
        slot: &SessionSlot,
        target: BackendTarget<'_>,
        protocol_version: &str,
        callout: &BackendCallout,
        subject_id: Option<&str>,
    ) -> Result<(Option<Publish>, BackendInit), McpBackendError> {
        let live = || self.gateway_id_is_live(&key.gateway_session, subject_id);
        // A call that waited for the permit while a DELETE ended the gateway
        // session stops here, before any backend I/O or session reuse.
        let _permit = tokio::time::timeout_at(callout.deadline.into(), slot.handshake_permit())
            .await
            .map_err(|_elapsed| {
                if live() {
                    McpBackendError::Timeout
                } else {
                    McpBackendError::GatewayEnded
                }
            })?
            .map_err(|_closed| McpBackendError::SessionClosed)?;
        if !live() {
            return Err(McpBackendError::GatewayEnded);
        }
        let credential = credential_fingerprint(&callout.forwarded_headers);
        if let Some(init) = slot.current(&credential) {
            return Ok((None, init));
        }
        // Declared after the permit so it drops first: a dropped handshake
        // clears its marker before the next caller can begin.
        let Some(_pending) = self.store.begin(slot, credential, live) else {
            return Err(McpBackendError::GatewayEnded);
        };
        let init = self.handshake(target, protocol_version, callout).await?;
        let outcome = slot.publish(BoundSession::new(&callout.forwarded_headers, init.clone()));
        Ok((Some(outcome), init))
    }

    /// Terminate the sessions the map retired (evicted, expired, or replaced
    /// after a credential change) in the background, each with the
    /// credentials that created it.
    fn retire(&self, servers: &[BrokerServer], callout: &BackendCallout) {
        for retired in self.store.take_retired() {
            self.spawn_terminate(servers, callout, retired);
        }
    }

    /// A callout outliving the request, carrying the retired session's own
    /// credentials and a fresh per-exchange deadline.
    fn detached_callout(&self, callout: &BackendCallout, forwarded_headers: http::HeaderMap) -> BackendCallout {
        let now = Instant::now();
        BackendCallout {
            client: callout.client.clone(),
            deadline: now.checked_add(self.handshake_timeout).unwrap_or(now),
            depth: callout.depth,
            downstream: callout.downstream.clone(),
            forwarded_headers,
            trace_context: callout.trace_context.clone(),
        }
    }

    /// Spawn one bounded best-effort termination.
    fn spawn_terminate(&self, servers: &[BrokerServer], callout: &BackendCallout, retired: RetiredSession) {
        let Some(server) = servers.get(retired.server) else {
            return;
        };
        let Ok(permit) = Arc::clone(&self.cleanup).try_acquire_owned() else {
            debug!(
                server = retired.server,
                "mcp backend session cleanup saturated; backend expiry applies"
            );
            return;
        };
        let cleanup = self.detached_callout(callout, retired.session.credentials);
        let client = Arc::clone(&self.client);
        let cluster = Arc::clone(&server.cluster);
        let path = server.path.clone();
        let init = retired.session.init;
        drop(tokio::spawn(async move {
            let target = BackendTarget {
                cluster: &cluster,
                path: &path,
            };
            if let Err(error) = client.terminate(target, &init, &cleanup).await {
                debug!(
                    reason = error.reason(),
                    "mcp backend retired session termination failed"
                );
            }
            drop(permit);
        }));
    }

    /// Run `initialize` and `notifications/initialized` for a new session.
    ///
    /// A backend that answers `initialize` with a version outside
    /// `supported_versions` is never confirmed: its session is terminated and
    /// no call is forwarded. A session the backend issued in an `initialize`
    /// that then failed is terminated too.
    async fn handshake(
        &self,
        target: BackendTarget<'_>,
        protocol_version: &str,
        callout: &BackendCallout,
    ) -> Result<BackendInit, McpBackendError> {
        let init = match self.client.initialize(target, protocol_version, callout).await {
            Ok(init) => init,
            Err(failure) => {
                if let Some(issued) = failure.issued.as_ref() {
                    self.abandon_issued(target, issued, callout).await;
                }
                return Err(failure.error);
            },
        };
        if !self
            .supported_versions
            .iter()
            .any(|v| v.as_str() == &*init.protocol_version)
        {
            self.abandon(target, &init, callout).await;
            return Err(McpBackendError::UnsupportedVersion);
        }
        if let Err(error) = self.client.send_initialized(target, &init, callout).await {
            self.abandon(target, &init, callout).await;
            return Err(error);
        }
        Ok(init)
    }

    /// Best-effort termination of a backend session that will not be used.
    ///
    /// Runs with a fresh deadline: the handshake that failed may have used up
    /// the request's.
    async fn abandon(&self, target: BackendTarget<'_>, init: &BackendInit, callout: &BackendCallout) {
        let cleanup = self.detached_callout(callout, callout.forwarded_headers.clone());
        if let Err(cleanup) = self.client.terminate(target, init, &cleanup).await {
            debug!(reason = cleanup.reason(), "mcp backend session cleanup failed");
        }
    }

    /// Best-effort termination of a session a failed `initialize` left on the
    /// backend, with a fresh deadline as in [`Self::abandon`].
    async fn abandon_issued(&self, target: BackendTarget<'_>, issued: &IssuedSession, callout: &BackendCallout) {
        let cleanup = self.detached_callout(callout, callout.forwarded_headers.clone());
        if let Err(cleanup) = self.client.terminate_issued(target, issued, &cleanup).await {
            debug!(reason = cleanup.reason(), "mcp backend session cleanup failed");
        }
    }
}

// -----------------------------------------------------------------------------
// Backend Session Helpers
// -----------------------------------------------------------------------------

/// Capture request-scoped resources for backend exchanges that forward
/// `forward_headers` and share `budget`, or `None` without a transport.
fn request_callout(
    ctx: &HttpFilterContext<'_>,
    fallback_client: Option<&SubRequestClient>,
    forward_headers: &[http::HeaderName],
    budget: Duration,
) -> Option<BackendCallout> {
    let client = ctx.subrequest_client.or(fallback_client)?.clone();
    let iteration_state = ctx.extensions.get::<IterationState>();
    let now = Instant::now();
    let step_deadline = now.checked_add(budget).unwrap_or(now);
    let deadline = iteration_state
        .map(IterationState::deadline)
        .map_or(step_deadline, |parent| parent.min(step_deadline));
    Some(BackendCallout {
        client,
        deadline,
        depth: callout_depth(iteration_state, &ctx.request.headers),
        downstream: SubrequestRuntime::from_context(ctx),
        forwarded_headers: copy_forwarded_headers(forward_headers, &ctx.request.headers),
        trace_context: ctx.extensions.get::<TraceContext>().cloned(),
    })
}

/// Copy the allowlisted client headers onto a backend exchange.
fn copy_forwarded_headers(names: &[http::HeaderName], request_headers: &http::HeaderMap) -> http::HeaderMap {
    let mut forwarded = http::HeaderMap::new();
    for name in names {
        for value in request_headers.get_all(name) {
            forwarded.append(name.clone(), value.clone());
        }
    }
    forwarded
}

/// Group catalog entries by server index, one listing per configured server.
fn group_by_server(catalog: Vec<CatalogTool>, server_count: usize) -> Vec<ServerTools> {
    let mut grouped: Vec<Vec<CatalogTool>> = (0..server_count).map(|_| Vec::new()).collect();
    for tool in catalog {
        if let Some(server) = grouped.get_mut(tool.server_index) {
            server.push(tool);
        }
    }
    grouped.into_iter().map(Arc::from).collect()
}

/// Bind a backend callout chain of the operator's `outbound_filters`. Each
/// exchange stages its server's cluster and its response mode, so the chain
/// selects neither; the clusters are resolved here so an undeclared one fails
/// config load.
fn bind_backend_chain(
    name: &str,
    servers: &[McpServerConfig],
    outbound_filters: Vec<FilterEntry>,
    binding: &ChainBindingContext<'_>,
) -> Result<(Arc<FilterPipeline>, BackendClusters), FilterError> {
    if servers.is_empty() {
        return Err("mcp: backend_sessions requires at least one server".into());
    }
    let mut clusters = BackendClusters::with_capacity(servers.len());
    for server in servers {
        if clusters.contains_key(server.cluster.as_str()) {
            continue;
        }
        let cluster = binding.cluster(&server.cluster).map_err(|e| {
            FilterError::from(format!(
                "mcp: {name} cannot reach server '{}' (declare cluster '{}' in top-level `clusters:`): {e}",
                server.name, server.cluster
            ))
        })?;
        clusters.insert(Arc::from(server.cluster.as_str()), cluster);
    }

    let pipeline = binding
        .bind_chain(&ChainRef::Inline {
            name: name.to_owned(),
            filters: outbound_filters,
        })
        .map_err(|e| FilterError::from(format!("mcp: {name} chain failed to bind: {e}")))?;
    Ok((Arc::new(pipeline), clusters))
}

/// Sub-request nesting depth, preferring IRR-owned state over the framework
/// header (which ingress strips from client requests).
fn callout_depth(iteration_state: Option<&IterationState>, headers: &http::HeaderMap) -> u8 {
    iteration_state.map_or_else(
        || {
            header_str(headers, DEPTH_HEADER)
                .and_then(|raw| raw.parse::<u8>().ok())
                .unwrap_or(0)
        },
        IterationState::depth,
    )
}

/// Stage the resolved backend cluster and path, shared by immediate
/// forwarding and `require_policy: true` resolution, which stages the
/// cluster before a downstream authorization stage runs so the
/// `load_balancer` later in this phase sees it either way.
fn stage_cluster(ctx: &mut HttpFilterContext<'_>, tool: &CatalogTool) {
    ctx.cluster = Some(Arc::from(tool.cluster.as_str()));
    ctx.rewritten_path = Some(tool.backend_path.clone());
}

/// Rewrite a `tools/call`'s `params.name` from the exposed catalog name to
/// its backend original, when they differ.
fn rewrite_call_tool_name(value: &mut serde_json::Value, body: &mut Option<Bytes>, tool: &CatalogTool) {
    if tool.original_name != tool.exposed_name {
        if let Some(p) = value.get_mut("params").and_then(|p| p.as_object_mut()) {
            p.insert("name".to_owned(), serde_json::Value::String(tool.original_name.clone()));
        }
        *body = Some(Bytes::from(value.to_string()));
    }
}

/// Set the backend session and protocol version headers a current-profile
/// handshake negotiated.
fn stage_current_session_headers(ctx: &mut HttpFilterContext<'_>, init: &BackendInit) {
    match init.session_id.as_ref() {
        Some(session_id) => ctx.request_headers_to_set.push((MCP_SESSION_ID, session_id.clone())),
        None => ctx.request_headers_to_remove.push(MCP_SESSION_ID),
    }
    if let Ok(version) = http::HeaderValue::from_str(&init.protocol_version) {
        ctx.request_headers_to_set.push((MCP_PROTOCOL_VERSION, version));
    }
}

/// Immediately forward a current-profile `tools/call`, rewriting it for its
/// backend and swapping the gateway session for the backend session. Used
/// only by a standalone instance; `require_policy: true` stages the cluster
/// at resolution and defers the rest to `on_selected_upstream_request_body`.
fn forward_current_tools_call(
    ctx: &mut HttpFilterContext<'_>,
    value: &mut serde_json::Value,
    body: &mut Option<Bytes>,
    tool: &CatalogTool,
    init: &BackendInit,
) {
    trace!(
        exposed = tool.exposed_name,
        original = tool.original_name,
        cluster = tool.cluster,
        server = tool.server_name,
        "routing current-profile tools/call"
    );
    stage_cluster(ctx, tool);
    rewrite_call_tool_name(value, body, tool);
    stage_current_session_headers(ctx, init);
}

/// Record a forwarded call so the header phase can pin its session's endpoint
/// and the response can invalidate an expired or unreachable session.
fn record_forwarded_call(
    ctx: &mut HttpFilterContext<'_>,
    id: serde_json::Value,
    key: BackendSessionKey,
    slot: Arc<SessionSlot>,
    init: &BackendInit,
) {
    // Only the two cheap, refcounted fields this instance's own completion
    // handling needs are cloned; the caller keeps `init` (and its
    // heap-allocated protocol version) to move elsewhere without copying it.
    let session_id = init.session_id.clone();
    // A backend that issued no session holds no endpoint state to pin to.
    let endpoint = session_id.as_ref().and_then(|_| init.endpoint.clone());
    ctx.insert_filter_state(ForwardedCall {
        answered: false,
        id,
        key,
        slot,
        session_id,
        endpoint,
    });
}

/// Immediately rewrite a stateless `tools/call` for its backend cluster.
/// Used only by a standalone instance; `require_policy: true` stages the
/// cluster at resolution and defers the rest to
/// `on_selected_upstream_request_body`.
fn finalize_stateless_call(
    ctx: &mut HttpFilterContext<'_>,
    value: &serde_json::Value,
    body: &mut Option<Bytes>,
    tool: &CatalogTool,
) {
    stage_cluster(ctx, tool);

    let mut mutated = value.clone();
    if let Some(p) = mutated.get_mut("params").and_then(|p| p.as_object_mut()) {
        p.insert("name".to_owned(), serde_json::Value::String(tool.original_name.clone()));
    }
    *body = Some(Bytes::from(mutated.to_string()));

    ctx.request_headers_to_set.push((
        http::header::HeaderName::from_static("mcp-name"),
        encode_mcp_name(&tool.original_name),
    ));

    trace!(
        exposed = tool.exposed_name,
        original = tool.original_name,
        cluster = tool.cluster,
        server = tool.server_name,
        "routing stateless tools/call"
    );
}

/// Publish the trusted [`PreparedMcpTool`] facts a request-policy
/// authorization stage reads, and the public exposed tool name as current
/// trusted metadata, for a `tools/call` this `require_policy: true` instance
/// resolved.
///
/// Fails closed when a resolution already published facts for this request:
/// a second resolver match (an operator misconfiguration a conditional
/// resolve chain should prevent) must never let authorization or
/// finalization evaluate a different target than the one it first published.
fn publish_prepared_tool(ctx: &mut HttpFilterContext<'_>, tool: &discovery::ToolRef) -> Result<(), FilterAction> {
    if ctx.extensions.get::<PreparedMcpTool>().is_some() {
        return Err(FilterAction::Reject(Rejection::status(500)));
    }
    ctx.extensions.insert(PreparedMcpTool {
        name: tool.original_name.clone(),
        server_id: tool.server_name.clone(),
    });
    if !contains_control_chars(&tool.exposed_name) && tool.exposed_name.len() <= MAX_DYNAMIC_VALUE_LEN {
        ctx.record_ai_metadata("mcp.name", tool.exposed_name.clone());
    }
    Ok(())
}

/// Rewrite a `tools/call`'s backend tool name on the current request body,
/// once authorization has approved [`PendingToolCall::tool`].
///
/// Parses the body passed in, not a value cached at resolution time, so a
/// filter that enriched the body between resolution and this call (such as
/// prompt enrichment) is preserved rather than overwritten. Fails when the
/// current body no longer names `tools/call`, or no longer carries the
/// resolved request id or exposed tool name, as a rewrite that changed the
/// call's identity would.
fn finalize_pending_body(body: &mut Option<Bytes>, pending: &PendingToolCall) -> Result<(), ()> {
    let mut value: serde_json::Value = body
        .as_ref()
        .and_then(|bytes| serde_json::from_slice(bytes).ok())
        .ok_or(())?;
    let method_matches = value.get("method").and_then(serde_json::Value::as_str) == Some("tools/call");
    let id_matches = value.get("id").is_some_and(|id| *id == pending.request_id);
    let name_matches = value
        .get("params")
        .and_then(|params| params.get("name"))
        .and_then(serde_json::Value::as_str)
        == Some(pending.exposed_name.as_str());
    if !method_matches || !id_matches || !name_matches {
        return Err(());
    }
    if let Some(params) = value.get_mut("params").and_then(|p| p.as_object_mut()) {
        params.insert(
            "name".to_owned(),
            serde_json::Value::String(pending.tool.original_name.clone()),
        );
    }
    *body = Some(Bytes::from(value.to_string()));
    Ok(())
}

/// Finishes a `tools/call` this instance resolved earlier in its own body
/// phase: rewrites the backend tool name on the current request body and
/// applies the session/protocol-version or `Mcp-Name` header the resolution
/// negotiated.
///
/// Does not check authorization: [`HttpFilter::on_selected_upstream_request_body`]
/// checks it before calling this, so finishing never runs on an
/// unauthorized target.
fn finalize_pending_call(
    ctx: &mut HttpFilterContext<'_>,
    body: &mut Option<Bytes>,
    pending: &PendingToolCall,
) -> Result<(), ()> {
    finalize_pending_body(body, pending)?;
    match &pending.current {
        Some(init) => stage_current_session_headers(ctx, init),
        None => ctx.request_headers_to_set.push((
            http::header::HeaderName::from_static("mcp-name"),
            encode_mcp_name(&pending.tool.original_name),
        )),
    }
    Ok(())
}

/// The client's gateway `Mcp-Session-Id`, when present and well formed.
fn gateway_session_id<'a>(ctx: &'a HttpFilterContext<'_>) -> Option<&'a str> {
    let value = ctx.request.headers.get(&MCP_SESSION_ID)?;
    let bytes = value.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_GATEWAY_SESSION_ID_LEN || !bytes.iter().all(|b| (0x21..=0x7E).contains(b))
    {
        return None;
    }
    value.to_str().ok()
}

/// The trusted normalized subject from the policy/authentication extension.
///
/// The extension is absent for anonymous requests; client headers are never
/// used as an identity source.
fn authenticated_subject_id<'a>(ctx: &'a HttpFilterContext<'_>) -> Option<&'a str> {
    ctx.extensions
        .get::<AuthenticatedIdentity>()
        .map(AuthenticatedIdentity::subject_id)
}

/// Require a verified identity before `require_policy: true` triggers any
/// discovery or backend handshake.
///
/// `RequestPolicyStage::Resolve` validates at config load that this chain
/// carries an authorization stage that authenticates ahead of it; this is
/// the request-time enforcement for it: an anonymous request reaching
/// resolution means that stage did not run (or ran only against a different
/// request), and resolution must not act on its behalf, including the
/// implicit "anonymous" scope subject-scoped sessions otherwise permit.
fn require_verified_identity(ctx: &HttpFilterContext<'_>) -> Result<(), FilterAction> {
    if ctx.extensions.get::<AuthenticatedIdentity>().is_some() {
        Ok(())
    } else {
        Err(FilterAction::Reject(Rejection::status(401)))
    }
}


impl From<SlotUnavailable> for McpBackendError {
    fn from(unavailable: SlotUnavailable) -> Self {
        match unavailable {
            SlotUnavailable::Ended => Self::GatewayEnded,
            SlotUnavailable::Full => Self::Capacity,
        }
    }
}

/// The answer to a `tools/call` whose backend session could not be obtained:
/// `404` when its gateway session ended while it waited for the handshake,
/// otherwise a structured backend error.
fn session_failure_action(envelope: &JsonRpcEnvelope, server: &str, error: &McpBackendError) -> FilterAction {
    if matches!(error, McpBackendError::GatewayEnded) {
        debug!("mcp gateway session ended while the call waited for its handshake");
        return json_rpc_error_action_with_status(envelope, 404, ERR_INVALID_REQUEST, UNKNOWN_GATEWAY_SESSION);
    }
    warn!(server = %server, reason = error.reason(), "mcp backend session handshake failed");
    backend_error_action(envelope, server, error)
}

/// JSON-RPC error for a failed backend handshake.
fn backend_error_action(envelope: &JsonRpcEnvelope, server: &str, error: &McpBackendError) -> FilterAction {
    let status = match error {
        McpBackendError::Rejected { status } => Some(*status),
        _ => None,
    };
    backend_session_error_action(
        &id_value(envelope),
        "backend session initialization failed",
        server,
        error.reason(),
        status,
    )
}

/// JSON-RPC error for a call its backend session could not serve. The
/// gateway session is unaffected, so the answer is never a `404`. `data`
/// carries only the server name, a fixed reason label, and the backend's
/// HTTP status when it rejected the handshake, never backend payloads.
fn backend_session_error_action(
    id: &serde_json::Value,
    message: &'static str,
    server: &str,
    reason: &'static str,
    status: Option<u16>,
) -> FilterAction {
    let mut data = serde_json::Map::new();
    data.insert("server".to_owned(), serde_json::Value::from(server));
    data.insert("reason".to_owned(), serde_json::Value::from(reason));
    if let Some(status) = status {
        data.insert("status".to_owned(), serde_json::Value::from(status));
    }
    let response = serde_json::json!({
        "jsonrpc": "2.0",
        "error": {
            "code": ERR_INTERNAL,
            "message": message,
            "data": data,
        },
        "id": id,
    });

    FilterAction::Reject(
        Rejection::status(200)
            .with_header("content-type", "application/json")
            .with_body(Bytes::from(response.to_string())),
    )
}

// -----------------------------------------------------------------------------
// Stateless Helpers
// -----------------------------------------------------------------------------

/// Extracts and validates the tool name from `params.name`.
fn extract_tool_name(value: &serde_json::Value) -> Result<&str, &'static str> {
    let Some(params) = value.get("params") else {
        return Err("missing params");
    };
    if params.is_null() {
        return Err("params is null");
    }
    let Some(params_obj) = params.as_object() else {
        return Err("params must be an object");
    };
    let Some(name) = params_obj.get("name") else {
        return Err("missing params.name");
    };
    name.as_str().ok_or("params.name must be a string")
}

/// Encode a tool name as an HTTP header value, using the MCP `=?base64?`
/// sentinel for values that contain non-visible-ASCII bytes.
#[expect(clippy::expect_used, reason = "base64 sentinel is always valid ASCII")]
fn encode_mcp_name(name: &str) -> http::header::HeaderValue {
    if name.is_ascii()
        && !name.bytes().any(|b| b < 0x20 || b == 0x7F)
        && let Ok(hv) = http::header::HeaderValue::from_str(name)
    {
        return hv;
    }

    let encoded = base64::engine::general_purpose::STANDARD.encode(name);
    let sentinel = format!("{BASE64_SENTINEL_PREFIX}{encoded}{BASE64_SENTINEL_SUFFIX}");
    http::header::HeaderValue::from_str(&sentinel).expect("base64 sentinel is valid ASCII")
}

/// Validates the `Mcp-Name` header for stateless requests.
#[expect(clippy::too_many_lines, reason = "linear validation with early returns")]
fn validate_mcp_name_header(
    value: &serde_json::Value,
    envelope: &JsonRpcEnvelope,
    method_str: &str,
    header_name: Option<&str>,
) -> Option<FilterAction> {
    let body_name = extract_body_name(value, method_str);
    let requires_name = method_requires_mcp_name(method_str);

    if requires_name {
        let Some(header_name_value) = header_name else {
            return Some(header_mismatch_action(
                envelope,
                "Mcp-Name header is required for this method",
            ));
        };

        let decoded = decode_mcp_name(header_name_value);
        let decoded_ref = match &decoded {
            Ok(Some(d)) => d.as_str(),
            Ok(None) => header_name_value,
            Err(_) => {
                return Some(header_mismatch_action(
                    envelope,
                    "malformed base64 sentinel in Mcp-Name",
                ));
            },
        };

        let Some(body_name_value) = body_name else {
            return Some(header_mismatch_action(
                envelope,
                "Mcp-Name header present but params.name/uri is missing in body",
            ));
        };

        if decoded_ref != body_name_value {
            return Some(header_mismatch_action(
                envelope,
                "Mcp-Name header does not match body params.name/uri",
            ));
        }
    } else if header_name.is_some() {
        return Some(header_mismatch_action(
            envelope,
            "Mcp-Name header must not be present for this method",
        ));
    }

    None
}

/// Validates the `Mcp-Method` transport header.
fn validate_mcp_method(
    header_method: Option<&str>,
    envelope: &JsonRpcEnvelope,
    method_str: &str,
) -> Option<FilterAction> {
    let Some(header_method) = header_method else {
        return Some(header_mismatch_action(envelope, "missing Mcp-Method header"));
    };

    if header_method != method_str {
        return Some(header_mismatch_action(
            envelope,
            "Mcp-Method header does not match JSON-RPC method",
        ));
    }

    None
}

/// Validates required `params._meta` client metadata fields.
fn validate_params_meta(params_meta: Option<&serde_json::Value>) -> Option<&'static str> {
    if let Some(msg) = validate_client_info(params_meta) {
        return Some(msg);
    }

    validate_client_capabilities(params_meta)
}

/// Validates `params._meta["io.modelcontextprotocol/clientInfo"]` is an object
/// with string `name` and `version` fields.
fn validate_client_info(params_meta: Option<&serde_json::Value>) -> Option<&'static str> {
    let Some(info) = params_meta.and_then(|m| m.get("io.modelcontextprotocol/clientInfo")) else {
        return Some("missing params._meta[\"io.modelcontextprotocol/clientInfo\"]");
    };

    let Some(obj) = info.as_object() else {
        return Some("params._meta[\"io.modelcontextprotocol/clientInfo\"] must be an object");
    };

    if !obj.get("name").is_some_and(serde_json::Value::is_string) {
        return Some("params._meta clientInfo.name must be a string");
    }

    if !obj.get("version").is_some_and(serde_json::Value::is_string) {
        return Some("params._meta clientInfo.version must be a string");
    }

    None
}

/// Validates `params._meta["io.modelcontextprotocol/clientCapabilities"]` is an object.
fn validate_client_capabilities(params_meta: Option<&serde_json::Value>) -> Option<&'static str> {
    let Some(caps) = params_meta.and_then(|m| m.get("io.modelcontextprotocol/clientCapabilities")) else {
        return Some("missing params._meta[\"io.modelcontextprotocol/clientCapabilities\"]");
    };

    if !caps.is_object() {
        return Some("params._meta[\"io.modelcontextprotocol/clientCapabilities\"] must be an object");
    }

    None
}

/// Returns `true` for methods that require the `Mcp-Name` header.
fn method_requires_mcp_name(method_str: &str) -> bool {
    matches!(method_str, "tools/call" | "resources/read" | "prompts/get")
}

/// Extracts the body-derived name for `Mcp-Name` comparison.
fn extract_body_name<'a>(value: &'a serde_json::Value, method_str: &str) -> Option<&'a str> {
    let params = value.get("params")?;
    match method_str {
        "resources/read" => params.get("uri").and_then(|v| v.as_str()),
        _ => params.get("name").and_then(|v| v.as_str()),
    }
}

/// Failure modes for MCP `=?base64?...?=` sentinel decoding.
enum McpNameDecodeError {
    /// Invalid base64 payload.
    Base64,
    /// Decoded bytes are not valid UTF-8.
    Utf8,
}

/// Decode MCP `=?base64?...?=` sentinel values.
///
/// Returns `Ok(Some(decoded))` for valid sentinels, `Ok(None)` for
/// non-sentinel values, and `Err` for malformed sentinels.
fn decode_mcp_name(value: &str) -> Result<Option<String>, McpNameDecodeError> {
    let Some(inner) = value
        .strip_prefix(BASE64_SENTINEL_PREFIX)
        .and_then(|rest| rest.strip_suffix(BASE64_SENTINEL_SUFFIX))
    else {
        return Ok(None);
    };

    let bytes = base64::engine::general_purpose::STANDARD
        .decode(inner)
        .map_err(|_e| McpNameDecodeError::Base64)?;

    String::from_utf8(bytes)
        .map(Some)
        .map_err(|_e| McpNameDecodeError::Utf8)
}

/// Gets a header value as a `&str`.
fn header_str<'a>(headers: &'a http::HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

// -----------------------------------------------------------------------------
// Error Response Builders
// -----------------------------------------------------------------------------

/// Builds an invalid-params error response (HTTP 400, JSON-RPC -32602).
fn invalid_params_action(envelope: &JsonRpcEnvelope, detail: &str) -> FilterAction {
    let response = serde_json::json!({
        "jsonrpc": "2.0",
        "error": { "code": ERR_INVALID_PARAMS, "message": detail },
        "id": id_value(envelope),
    });

    FilterAction::Reject(
        Rejection::status(400)
            .with_header("content-type", "application/json")
            .with_body(Bytes::from(response.to_string())),
    )
}

/// Builds a header-mismatch error response (HTTP 400, JSON-RPC -32020).
fn header_mismatch_action(envelope: &JsonRpcEnvelope, message: &str) -> FilterAction {
    let response = serde_json::json!({
        "jsonrpc": "2.0",
        "error": { "code": ERR_HEADER_MISMATCH, "message": message },
        "id": id_value(envelope),
    });

    FilterAction::Reject(
        Rejection::status(400)
            .with_header("content-type", "application/json")
            .with_body(Bytes::from(response.to_string())),
    )
}

/// Builds an unsupported-version error response (HTTP 400, JSON-RPC -32022).
fn unsupported_version_action(envelope: &JsonRpcEnvelope, requested: &str, supported: &[String]) -> FilterAction {
    let response = serde_json::json!({
        "jsonrpc": "2.0",
        "error": {
            "code": ERR_UNSUPPORTED_VERSION,
            "data": { "requested": requested, "supported": supported },
            "message": "unsupported protocol version",
        },
        "id": id_value(envelope),
    });

    FilterAction::Reject(
        Rejection::status(400)
            .with_header("content-type", "application/json")
            .with_body(Bytes::from(response.to_string())),
    )
}

// -----------------------------------------------------------------------------
// Current-Profile Request Handlers
// -----------------------------------------------------------------------------

/// MCP notifications are one-way messages.
fn handle_notification(envelope: &JsonRpcEnvelope) -> FilterAction {
    if matches!(envelope.kind, JsonRpcKind::Notification) && matches!(envelope.id_kind, JsonRpcIdKind::Missing) {
        FilterAction::Reject(Rejection::status(202))
    } else {
        invalid_request_action(envelope)
    }
}

/// Record the parsed protocol method as trusted request metadata.
fn record_mcp_method(ctx: &mut HttpFilterContext<'_>, method: &str) {
    if !contains_control_chars(method) {
        ctx.record_ai_metadata("json_rpc.method", method.to_owned());
        ctx.record_ai_metadata("mcp.method", method.to_owned());
    }
}

/// MCP request ids are narrower than JSON-RPC's parser accepts.
fn has_valid_request_id(envelope: &JsonRpcEnvelope) -> bool {
    matches!(envelope.id_kind, JsonRpcIdKind::String | JsonRpcIdKind::Integer)
}

/// Invalid request responses use id `null` when the client omitted or nulled
/// the request id, matching JSON-RPC error-envelope conventions.
fn invalid_request_action(envelope: &JsonRpcEnvelope) -> FilterAction {
    let id_json = match envelope.id_kind {
        JsonRpcIdKind::String | JsonRpcIdKind::Integer => format_id_json(envelope),
        JsonRpcIdKind::Number | JsonRpcIdKind::Null | JsonRpcIdKind::Missing => "null".to_owned(),
    };
    json_rpc_error_action_with_id(&id_json, -32600, "invalid request")
}

/// Returns 204 when a valid `Mcp-Session-Id` header is present, 400 otherwise.
fn handle_delete_current(ctx: &HttpFilterContext<'_>) -> FilterAction {
    if ctx
        .request
        .headers
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .is_some()
    {
        FilterAction::Reject(Rejection::status(204))
    } else {
        FilterAction::Reject(Rejection::status(400))
    }
}

/// Echoes the client's requested version when supported, otherwise falls back.
fn negotiate_protocol_version<'a>(
    value: &serde_json::Value,
    supported_versions: &'a [String],
    default_version: &'a str,
) -> &'a str {
    let requested = value
        .get("params")
        .and_then(|p| p.get("protocolVersion"))
        .and_then(|v| v.as_str());

    if let Some(req) = requested
        && let Some(matched) = supported_versions.iter().find(|v| v.as_str() == req)
    {
        return matched.as_str();
    }

    default_version
}

/// Persist the client's advertised MCP protocol version.
fn record_client_protocol_version(ctx: &mut HttpFilterContext<'_>, value: &serde_json::Value) {
    if let Some(version) = value
        .get("params")
        .and_then(|p| p.get("protocolVersion"))
        .and_then(|v| v.as_str())
        && !contains_control_chars(version)
    {
        ctx.record_ai_metadata("mcp.protocol_version", version.to_owned());
    }
}

/// Build the initialize response from the configured protocol version.
///
/// `serverInfo` intentionally omits `version` to preserve the established
/// current-profile response shape; stateless clients get version from
/// `server/discover` instead.
fn initialize_response_body(envelope: &JsonRpcEnvelope, protocol_version: &str) -> serde_json::Value {
    serde_json::json!({
        "jsonrpc": "2.0",
        "id": id_value(envelope),
        "result": {
            "protocolVersion": protocol_version,
            "capabilities": {
                "tools": {
                    "listChanged": false,
                },
            },
            "serverInfo": {
                "name": SERVER_NAME,
                "version": SERVER_VERSION,
            },
        },
    })
}

/// The `tools/list` answer when discovery left the caller no tools:
/// `-32603` naming each failed server and its reason label, never a
/// backend payload, so a client does not cache an outage as an empty list.
fn discovery_outage_action(envelope: &JsonRpcEnvelope, http_status: u16, failed: &[ServerFailure]) -> FilterAction {
    warn!(servers = failed.len(), "mcp tool discovery failed for every server");
    let response = serde_json::json!({
        "jsonrpc": "2.0",
        "error": {
            "code": ERR_INTERNAL,
            "message": "tool discovery failed",
            "data": { "servers": failed },
        },
        "id": id_value(envelope),
    });
    FilterAction::Reject(
        Rejection::status(http_status)
            .with_header("content-type", "application/json")
            .with_body(Bytes::from(response.to_string())),
    )
}

/// Returns the caller's aggregated catalog.
fn handle_tools_list(catalog: &CallerCatalog, envelope: &JsonRpcEnvelope) -> FilterAction {
    let result = serde_json::Value::Object(tools_list_result(catalog));
    let id_json = format_id_json(envelope);
    let response_body = format!(r#"{{"jsonrpc":"2.0","id":{id_json},"result":{result}}}"#);

    trace!(tool_count = catalog.len(), "serving aggregated tools/list");

    FilterAction::Reject(
        Rejection::status(200)
            .with_header("content-type", "application/json")
            .with_body(Bytes::from(response_body)),
    )
}

/// Build the result fields common to both protocol profiles.
fn tools_list_result(catalog: &CallerCatalog) -> serde_json::Map<String, serde_json::Value> {
    let mut result = serde_json::Map::new();
    result.insert(
        "tools".to_owned(),
        serde_json::Value::Array(catalog.tools().map(catalog_tool_to_json).collect()),
    );
    let failures = catalog.discovery_failures();
    if !failures.is_empty() {
        result.insert(
            "_meta".to_owned(),
            serde_json::json!({ DISCOVERY_FAILURES_META_KEY: failures }),
        );
    }
    result
}

/// Produces the MCP tool object shape expected by `tools/list` responses.
fn catalog_tool_to_json(tool: &CatalogTool) -> serde_json::Value {
    let mut obj = tool.extra.clone();
    obj.insert("name".to_owned(), serde_json::Value::String(tool.exposed_name.clone()));
    if let Some(desc) = &tool.description {
        obj.insert("description".to_owned(), serde_json::Value::String(desc.clone()));
    }
    obj.insert("inputSchema".to_owned(), tool.input_schema.clone());
    if let Some(annotations) = &tool.annotations {
        obj.insert("annotations".to_owned(), annotations.clone());
    }
    serde_json::Value::Object(obj)
}

/// Returns `{"result":{}}` with the caller's JSON-RPC id preserved.
fn handle_ping(envelope: &JsonRpcEnvelope) -> FilterAction {
    let id_json = format_id_json(envelope);
    let response_body = format!(r#"{{"jsonrpc":"2.0","id":{id_json},"result":{{}}}}"#);

    FilterAction::Reject(
        Rejection::status(200)
            .with_header("content-type", "application/json")
            .with_body(Bytes::from(response_body)),
    )
}

// -----------------------------------------------------------------------------
// JSON-RPC Helpers
// -----------------------------------------------------------------------------

/// Format the JSON-RPC `id` field for response serialization.
fn format_id_json(envelope: &JsonRpcEnvelope) -> String {
    let id = envelope.id.as_deref().unwrap_or("null");
    match envelope.id_kind {
        JsonRpcIdKind::String => serde_json::to_string(id).unwrap_or_else(|_| "null".to_owned()),
        JsonRpcIdKind::Integer | JsonRpcIdKind::Number => id.to_owned(),
        JsonRpcIdKind::Null | JsonRpcIdKind::Missing => "null".to_owned(),
    }
}

/// Convert the parsed JSON-RPC id into a response JSON value.
fn id_value(envelope: &JsonRpcEnvelope) -> serde_json::Value {
    let Some(id) = envelope.id.as_deref() else {
        return serde_json::Value::Null;
    };
    match envelope.id_kind {
        JsonRpcIdKind::String => serde_json::Value::String(id.to_owned()),
        JsonRpcIdKind::Integer | JsonRpcIdKind::Number => serde_json::from_str(id).unwrap_or(serde_json::Value::Null),
        JsonRpcIdKind::Null | JsonRpcIdKind::Missing => serde_json::Value::Null,
    }
}

/// Build a JSON-RPC error response (HTTP 200 for current-profile compatibility).
fn json_rpc_error_action(envelope: &JsonRpcEnvelope, code: i32, message: &str) -> FilterAction {
    let id_json = format_id_json(envelope);
    json_rpc_error_action_with_id(&id_json, code, message)
}

/// Build a JSON-RPC error response with a specific HTTP status code.
fn json_rpc_error_action_with_status(
    envelope: &JsonRpcEnvelope,
    http_status: u16,
    code: i32,
    message: &str,
) -> FilterAction {
    let response = serde_json::json!({
        "jsonrpc": "2.0",
        "error": { "code": code, "message": message },
        "id": id_value(envelope),
    });

    FilterAction::Reject(
        Rejection::status(http_status)
            .with_header("content-type", "application/json")
            .with_body(Bytes::from(response.to_string())),
    )
}

/// Build a JSON-RPC error response with an explicit id.
fn json_rpc_error_action_with_id(id_json: &str, code: i32, message: &str) -> FilterAction {
    let message_json = serde_json::to_string(message).unwrap_or_else(|_| "\"internal error\"".to_owned());
    let body = Bytes::from(format!(
        r#"{{"jsonrpc":"2.0","error":{{"code":{code},"message":{message_json}}},"id":{id_json}}}"#,
    ));
    FilterAction::Reject(
        Rejection::status(200)
            .with_header("content-type", "application/json")
            .with_body(body),
    )
}

// -----------------------------------------------------------------------------
// Path Matching
// -----------------------------------------------------------------------------

/// Returns `true` when the request URI path matches the configured MCP path.
fn request_path_matches(uri: &http::Uri, public_path: &str) -> bool {
    uri.path() == public_path
}
