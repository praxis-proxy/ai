// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! MCP backend callouts the broker issues itself.
//!
//! [`McpBackendClient`] isolates the backend session lifecycle exchanges
//! (`initialize`, `notifications/initialized`, and session `DELETE`), and
//! [`McpToolPages`] the `tools/list` pages tool discovery requests, on a
//! session or under the stateless profile. `tools/call` is not a callout: once a backend session
//! exists the broker forwards the client's request through the main proxy
//! path so streaming and every main-chain policy still apply.
//!
//! [`FilteredMcpBackendClient`] runs each exchange through
//! [`McpSessionClient`], the MCP client the hosted MCP paths share: `rmcp`
//! builds and decodes the JSON-RPC messages, and the filtered subrequest
//! transport stages them at the server's cluster and runs the broker's
//! outbound chain around them. Replies
//! are bounded before they are parsed, and an `initialize` reply on an SSE
//! stream completes when it arrives even if the backend keeps the stream open.

use std::{collections::HashMap, fmt, sync::Arc, time::Duration};

use async_trait::async_trait;
use http::{HeaderName, HeaderValue};
use praxis_ai_apis::mcp_session::{
    McpInitializeError, McpListKind, McpListingScope, McpSessionCallout, McpSessionClient, McpSessionError,
    McpSessionInit, McpToolPage,
};
use praxis_filter::{ClusterRef, FilterPipeline};
use tracing::warn;

use super::{
    discovery::{ListingScope, McpToolPages},
    stage::ClusterStage,
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// MCP session header.
pub(crate) const MCP_SESSION_ID: HeaderName = HeaderName::from_static("mcp-session-id");

/// MCP protocol version header.
pub(crate) const MCP_PROTOCOL_VERSION: HeaderName = HeaderName::from_static("mcp-protocol-version");

// -----------------------------------------------------------------------------
// Types
// -----------------------------------------------------------------------------

/// The backend MCP server a lifecycle exchange targets.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BackendTarget<'a> {
    /// Top-level cluster the exchange is staged at.
    pub cluster: &'a Arc<str>,
    /// Backend MCP endpoint path.
    pub path: &'a str,
}

/// Server clusters resolved at config load, by name.
pub(crate) type BackendClusters = HashMap<Arc<str>, ClusterRef>;

/// Request-scoped resources one backend exchange runs with.
pub(crate) type BackendCallout = McpSessionCallout;

/// Result of a successful backend `initialize`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct BackendInit {
    /// Protocol version the backend selected.
    pub protocol_version: Box<str>,
    /// Backend `Mcp-Session-Id`; `None` for a backend that issues no session.
    pub session_id: Option<HeaderValue>,
    /// Endpoint address that created the session. Later exchanges and the
    /// forwarded calls are pinned to it, because a backend session exists
    /// only on the endpoint that issued it. `None` when unknown.
    pub endpoint: Option<Arc<str>>,
}

/// A backend session an `initialize` created but the handshake never
/// confirmed, because the exchange failed after the backend issued it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct IssuedSession {
    /// Backend `Mcp-Session-Id` from the `initialize` response head.
    pub session_id: HeaderValue,
    /// Endpoint address that issued it. `None` when unknown.
    pub endpoint: Option<Arc<str>>,
}

/// A failed backend `initialize`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct InitializeFailure {
    /// Why the exchange failed.
    pub error: McpBackendError,
    /// Session the backend issued before the failure; the broker ends it.
    pub issued: Option<IssuedSession>,
}

impl From<McpBackendError> for InitializeFailure {
    fn from(error: McpBackendError) -> Self {
        Self { error, issued: None }
    }
}

/// Structured backend lifecycle failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum McpBackendError {
    /// The exchange exceeded its deadline.
    Timeout,
    /// The exchange could not be delivered or no transport is available.
    Transport,
    /// The backend response exceeded the configured ceiling.
    ResponseTooLarge {
        /// Ceiling that was exceeded.
        limit: usize,
    },
    /// The backend answered with a non-success HTTP status.
    Rejected {
        /// HTTP status returned by the backend.
        status: u16,
    },
    /// The backend answered `initialize` with a JSON-RPC error.
    JsonRpc {
        /// JSON-RPC error code.
        code: i64,
    },
    /// The backend response is not a valid MCP lifecycle reply.
    Malformed(&'static str),
    /// The backend negotiated a protocol version the broker does not support.
    UnsupportedVersion,
    /// Every session slot is busy with an in-flight exchange.
    Capacity,
    /// The gateway session was deleted while its handshake ran.
    SessionClosed,
    /// The gateway session was ended before the handshake started.
    GatewayEnded,
}

impl McpBackendError {
    /// Stable, credential-free reason label for responses and logs.
    pub(crate) fn reason(&self) -> &'static str {
        match self {
            Self::Timeout => "timeout",
            Self::Transport => "transport",
            Self::ResponseTooLarge { .. } => "response_too_large",
            Self::Rejected { .. } => "rejected",
            Self::JsonRpc { .. } => "json_rpc_error",
            Self::Malformed(_) => "malformed_response",
            Self::UnsupportedVersion => "unsupported_protocol_version",
            Self::Capacity => "session_capacity",
            Self::SessionClosed => "session_closed",
            Self::GatewayEnded => "gateway_session_ended",
        }
    }
}

impl fmt::Display for McpBackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout => f.write_str("backend exchange timed out"),
            Self::Transport => f.write_str("backend exchange failed"),
            Self::ResponseTooLarge { limit } => write!(f, "backend response exceeded {limit} bytes"),
            Self::Rejected { status } => write!(f, "backend rejected the exchange with HTTP {status}"),
            Self::JsonRpc { code } => write!(f, "backend returned JSON-RPC error {code}"),
            Self::Malformed(detail) => write!(f, "malformed backend response: {detail}"),
            Self::UnsupportedVersion => f.write_str("backend negotiated an unsupported protocol version"),
            Self::Capacity => f.write_str("backend session capacity exhausted"),
            Self::SessionClosed => f.write_str("gateway session closed during the backend handshake"),
            Self::GatewayEnded => f.write_str("gateway session ended before the backend handshake"),
        }
    }
}

impl From<McpSessionError> for McpBackendError {
    fn from(error: McpSessionError) -> Self {
        match error {
            McpSessionError::Timeout => Self::Timeout,
            McpSessionError::ResponseTooLarge { limit } => Self::ResponseTooLarge { limit },
            McpSessionError::Rejected { status } => Self::Rejected { status },
            McpSessionError::JsonRpc { code } => Self::JsonRpc { code },
            McpSessionError::Malformed(detail) => Self::Malformed(detail),
            McpSessionError::Transport => Self::Transport,
        }
    }
}

// -----------------------------------------------------------------------------
// McpBackendClient
// -----------------------------------------------------------------------------

/// Backend MCP session lifecycle callouts.
///
/// Implementations must bound every response they read and keep timeout,
/// transport, protocol, malformed-reply, and oversized-reply failures
/// distinct. Discovery inside a backend session lists tools through the same
/// client, so it also fetches `tools/list` pages.
#[async_trait]
pub(crate) trait McpBackendClient: McpToolPages {
    /// Send `initialize` and capture the backend session.
    async fn initialize(
        &self,
        target: BackendTarget<'_>,
        protocol_version: &str,
        callout: &BackendCallout,
    ) -> Result<BackendInit, InitializeFailure>;

    /// Send `notifications/initialized` on an initialized session.
    async fn send_initialized(
        &self,
        target: BackendTarget<'_>,
        session: &BackendInit,
        callout: &BackendCallout,
    ) -> Result<(), McpBackendError>;

    /// Terminate a backend session with HTTP `DELETE`.
    async fn terminate(
        &self,
        target: BackendTarget<'_>,
        session: &BackendInit,
        callout: &BackendCallout,
    ) -> Result<(), McpBackendError>;

    /// Terminate a session a failed `initialize` left on the backend.
    async fn terminate_issued(
        &self,
        target: BackendTarget<'_>,
        session: &IssuedSession,
        callout: &BackendCallout,
    ) -> Result<(), McpBackendError>;
}

// -----------------------------------------------------------------------------
// FilteredMcpBackendClient
// -----------------------------------------------------------------------------

/// [`McpBackendClient`] backed by [`McpSessionClient`], staging each
/// exchange at its server's cluster.
pub(crate) struct FilteredMcpBackendClient {
    /// The broker's bound outbound chain. Held here, not inside an
    /// [`McpSessionClient`], so configuration can reach it to install server
    /// runtime resources.
    pipeline: Arc<FilterPipeline>,
    /// Clusters the exchanges are staged at.
    clusters: BackendClusters,
    /// Response ceiling for each exchange.
    max_response_bytes: usize,
    /// Per-exchange timeout.
    step_timeout: Duration,
}

impl FilteredMcpBackendClient {
    /// Build a client over the bound outbound chain and resolved clusters.
    pub(crate) fn new(
        pipeline: Arc<FilterPipeline>,
        clusters: BackendClusters,
        max_response_bytes: usize,
        step_timeout: Duration,
    ) -> Self {
        Self {
            pipeline,
            clusters,
            max_response_bytes,
            step_timeout,
        }
    }

    /// The MCP client one exchange runs through.
    fn client(&self) -> McpSessionClient {
        McpSessionClient::new(Arc::clone(&self.pipeline), self.max_response_bytes, self.step_timeout)
    }

    /// Stage an exchange at `target`'s cluster, pinned to `endpoint` when a
    /// backend session already lives there.
    ///
    /// Every target comes from the server list the clusters were resolved
    /// from, so a miss is a broker bug; it fails the exchange.
    fn stage(&self, target: BackendTarget<'_>, endpoint: Option<Arc<str>>) -> Result<ClusterStage, McpBackendError> {
        let Some(cluster) = self.clusters.get(target.cluster) else {
            warn!(cluster = %target.cluster, "mcp: backend cluster was not resolved");
            return Err(McpBackendError::Transport);
        };
        Ok(ClusterStage::new(cluster, endpoint))
    }

    /// Fetch one page of the `kind` listing from `target`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the listing kind plus the page request McpToolPages takes"
    )]
    async fn list_page(
        &self,
        kind: McpListKind,
        target: BackendTarget<'_>,
        scope: ListingScope<'_>,
        cursor: Option<String>,
        callout: &BackendCallout,
    ) -> Result<McpToolPage<serde_json::Value>, McpBackendError> {
        let page = match scope {
            // A backend session exists only on the endpoint that issued it.
            ListingScope::Session(session) => {
                let stage = Arc::new(self.stage(target, session.endpoint.clone())?);
                let init = session_init(session);
                Box::pin(self.client().list(
                    kind,
                    target.path,
                    stage,
                    callout,
                    McpListingScope::Session(&init),
                    cursor,
                ))
                .await
            },
            ListingScope::Stateless { protocol_version } => {
                let stage = Arc::new(self.stage(target, None)?);
                Box::pin(self.client().list(
                    kind,
                    target.path,
                    stage,
                    callout,
                    McpListingScope::Stateless { protocol_version },
                    cursor,
                ))
                .await
            },
        };
        page.map_err(McpBackendError::from)
    }
}

#[async_trait]
impl McpBackendClient for FilteredMcpBackendClient {
    async fn initialize(
        &self,
        target: BackendTarget<'_>,
        protocol_version: &str,
        callout: &BackendCallout,
    ) -> Result<BackendInit, InitializeFailure> {
        // Unpinned: the cluster's strategy picks the endpoint, and the stage
        // records it so later exchanges reach the session's endpoint.
        let stage = Arc::new(self.stage(target, None)?);
        let init = Box::pin(self.client().initialize(
            target.path,
            Arc::<ClusterStage>::clone(&stage),
            callout,
            protocol_version,
        ))
        .await
        .map_err(|failure: McpInitializeError| InitializeFailure {
            error: failure.error.into(),
            issued: failure.issued_session.map(|session_id| IssuedSession {
                session_id,
                endpoint: stage.dialed(),
            }),
        })?;
        Ok(BackendInit {
            protocol_version: init.protocol_version,
            session_id: init.session_id,
            endpoint: stage.dialed(),
        })
    }

    async fn send_initialized(
        &self,
        target: BackendTarget<'_>,
        session: &BackendInit,
        callout: &BackendCallout,
    ) -> Result<(), McpBackendError> {
        let stage = Arc::new(self.stage(target, session.endpoint.clone())?);
        Box::pin(
            self.client()
                .send_initialized(target.path, stage, callout, &session_init(session)),
        )
        .await
        .map_err(McpBackendError::from)
    }

    async fn terminate(
        &self,
        target: BackendTarget<'_>,
        session: &BackendInit,
        callout: &BackendCallout,
    ) -> Result<(), McpBackendError> {
        let stage = Arc::new(self.stage(target, session.endpoint.clone())?);
        Box::pin(
            self.client()
                .terminate(target.path, stage, callout, &session_init(session)),
        )
        .await
        .map_err(McpBackendError::from)
    }

    async fn terminate_issued(
        &self,
        target: BackendTarget<'_>,
        session: &IssuedSession,
        callout: &BackendCallout,
    ) -> Result<(), McpBackendError> {
        let stage = Arc::new(self.stage(target, session.endpoint.clone())?);
        Box::pin(
            self.client()
                .terminate_issued(target.path, stage, callout, &session.session_id),
        )
        .await
        .map_err(McpBackendError::from)
    }
}

#[async_trait]
impl McpToolPages for FilteredMcpBackendClient {
    async fn list_tools_page(
        &self,
        target: BackendTarget<'_>,
        scope: ListingScope<'_>,
        cursor: Option<String>,
        callout: &BackendCallout,
    ) -> Result<McpToolPage<serde_json::Value>, McpBackendError> {
        Box::pin(self.list_page(McpListKind::Tools, target, scope, cursor, callout)).await
    }

    async fn list_prompts_page(
        &self,
        target: BackendTarget<'_>,
        scope: ListingScope<'_>,
        cursor: Option<String>,
        callout: &BackendCallout,
    ) -> Result<McpToolPage<serde_json::Value>, McpBackendError> {
        Box::pin(self.list_page(McpListKind::Prompts, target, scope, cursor, callout)).await
    }

    fn chain(&self) -> Option<&FilterPipeline> {
        Some(&self.pipeline)
    }

    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        // Configuration owns the chain uniquely until the filter is installed;
        // a shared handle would mean an exchange started before finalization.
        if let Some(pipeline) = Arc::get_mut(&mut self.pipeline) {
            visitor(pipeline);
        } else {
            debug_assert!(false, "mcp backend chain must be uniquely owned during configuration");
        }
    }
}

/// The client-side view of a broker backend session.
fn session_init(session: &BackendInit) -> McpSessionInit {
    McpSessionInit {
        protocol_version: session.protocol_version.clone(),
        session_id: session.session_id.clone(),
    }
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    #[test]
    fn session_errors_keep_their_class() {
        assert_eq!(
            McpBackendError::from(McpSessionError::ResponseTooLarge { limit: 7 }),
            McpBackendError::ResponseTooLarge { limit: 7 },
            "size limit must survive the mapping"
        );
        assert_eq!(
            McpBackendError::from(McpSessionError::Rejected { status: 401 }),
            McpBackendError::Rejected { status: 401 },
            "status must survive the mapping"
        );
        assert_eq!(
            McpBackendError::from(McpSessionError::JsonRpc { code: -32602 }),
            McpBackendError::JsonRpc { code: -32602 },
            "JSON-RPC code must survive the mapping"
        );
        assert_eq!(
            McpBackendError::from(McpSessionError::Timeout).reason(),
            "timeout",
            "timeouts stay distinct from transport failures"
        );
        assert_eq!(
            McpBackendError::from(McpSessionError::Transport).reason(),
            "transport",
            "transport failures keep their reason"
        );
    }

    #[test]
    fn error_reasons_are_distinct() {
        let reasons = [
            McpBackendError::Timeout.reason(),
            McpBackendError::Transport.reason(),
            McpBackendError::ResponseTooLarge { limit: 1 }.reason(),
            McpBackendError::Rejected { status: 500 }.reason(),
            McpBackendError::JsonRpc { code: 1 }.reason(),
            McpBackendError::Malformed("x").reason(),
        ];
        let unique: std::collections::HashSet<_> = reasons.iter().collect();
        assert_eq!(
            unique.len(),
            reasons.len(),
            "every failure class needs a distinct reason"
        );
    }

    /// A client over an empty chain with `clusters` resolved.
    fn client(clusters: &[&str]) -> FilteredMcpBackendClient {
        let resolved = clusters
            .iter()
            .map(|name| (Arc::from(*name), super::super::stage::test_cluster(name)))
            .collect();
        FilteredMcpBackendClient::new(
            Arc::new(FilterPipeline::build(&mut Vec::new(), &praxis_filter::FilterRegistry::with_builtins()).unwrap()),
            resolved,
            1024,
            Duration::from_secs(1),
        )
    }

    #[test]
    fn session_exchanges_are_staged_at_the_session_endpoint() {
        let cluster: Arc<str> = Arc::from("weather-mcp");
        let target = BackendTarget {
            cluster: &cluster,
            path: "/mcp",
        };
        let session = BackendInit {
            protocol_version: Box::from("2025-06-18"),
            session_id: Some(HeaderValue::from_static("s-1")),
            endpoint: Some(Arc::from("127.0.0.1:3001")),
        };
        let stage = client(&["weather-mcp"])
            .stage(target, session.endpoint.clone())
            .unwrap();
        assert_eq!(stage.cluster_name(), "weather-mcp", "the session's cluster is dialed");
        assert_eq!(
            stage.endpoint(),
            Some("127.0.0.1:3001"),
            "later exchanges reach the endpoint holding the session"
        );
        assert_eq!(
            session_init(&session).session_id.unwrap(),
            "s-1",
            "the session id is carried to the client"
        );
    }

    #[test]
    fn unresolved_cluster_fails_the_exchange() {
        let cluster: Arc<str> = Arc::from("other");
        let target = BackendTarget {
            cluster: &cluster,
            path: "/mcp",
        };
        assert_eq!(
            client(&["weather-mcp"]).stage(target, None).err(),
            Some(McpBackendError::Transport),
            "a cluster outside the resolved set must not be dialed"
        );
    }
}
