// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Intelligent route filter: selects an upstream cluster for the request
//! based on the inference model name or MCP tool name.
//!
//! **Lookup precedence:** if `mcp.method` filter metadata exists, the
//! filter attempts MCP tool routing first.  `tools/call` with a valid
//! `mcp.name` matches `mcp_tool` candidates.  Any other MCP method
//! returns `Continue` without routing.  When no `mcp.method` metadata
//! is present, the filter reads the configured model header and matches
//! `inference_model` candidates.
//!
//! MCP metadata takes precedence over the model header to prevent a
//! client-supplied model name from hijacking MCP routing.
//!
//! Candidate selection preserves deterministic ordering when no selection
//! policy is configured. A versioned overlay may define priority groups and a
//! local deterministic, random, or round-robin mode within the first viable
//! group.
//! The filter does not recompute source geography, load, or scoring.
//!
//! No request-time metrics or control-plane lookups are performed.

use std::{
    collections::BTreeSet,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use async_trait::async_trait;
use dashmap::DashMap;
use http::{HeaderName, HeaderValue};
use praxis_ai_apis::RecordAiMetadata as _;
use praxis_filter::{
    CredentialRequirement, FilterAction, FilterError, HttpFilter, HttpFilterContext, Rejection, RouteDecision,
    RouteDecisionPublisher, parse_filter_config,
};
use serde::Deserialize;

use super::{
    descriptor::{self, AdmissionState, CandidateConfig, CapabilityKind, INTELLIGENT_ROUTE, RouteCandidate},
    metadata::{
        OVERLAY_REVISION_HEADER, PROVIDER_HOP_REQUEST_ID_HEADER, ROUTE_ADMISSION_STATE, ROUTE_API_FORMAT,
        ROUTE_CANDIDATE_COUNT, ROUTE_CLUSTER, ROUTE_KIND, ROUTE_LOCAL_SITE, ROUTE_NAME, ROUTE_OUTCOME,
        ROUTE_OVERLAY_REVISION, ROUTE_PATH, ROUTE_PROVIDER_HOP_REQUEST_ID, ROUTE_RANK, ROUTE_SELECTION_GROUP,
        ROUTE_SELECTION_MODE, ROUTE_SELECTION_TIER, ROUTE_SITE, ROUTE_STABLE_ID, ROUTE_TARGET_MODEL,
        SELECTED_CANDIDATE_HEADER, set_credential_metadata,
    },
    metrics::{self, DecisionOutcome, SessionEvent},
    overlay::{self, ExpectedOverlayScope, OverlayReloadHandle, PickerPolicy, RouteSnapshot},
    picker,
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Maximum length for header values read from the request.
const MAX_HEADER_VALUE_LEN: usize = 256;

/// Maximum session bindings before eviction (single-process scope).
const MAX_BINDINGS: usize = 10_000;

/// Maximum session affinity TTL in seconds (24 hours).
const MAX_TTL_SECS: u64 = 86_400;

/// Maximum number of configured management-path skip prefixes.
const MAX_SKIP_PATHS: usize = 64;

/// Maximum length of a single management-path skip prefix.
const MAX_SKIP_PATH_LEN: usize = 256;

// -----------------------------------------------------------------------------
// Config
// -----------------------------------------------------------------------------

/// Deserialized YAML config for the intelligent route filter.
///
/// Supports two modes:
///
/// **Static mode** — candidates and `local_site` are specified inline:
///
/// ```yaml
/// filter: intelligent_route
/// local_site: site-a
/// model_header: x-model
/// candidates:
///   - kind: inference_model
///     name: local-model
///     site: site-a
///     cluster: local-inference
/// ```
///
/// **Overlay mode** — candidates are loaded from an overlay envelope:
///
/// ```yaml
/// filter: intelligent_route
/// overlay_file: /etc/praxis/routing/routing-overlay.json
/// model_header: x-model
/// clusters: [east-inference, west-provider-gateway]
/// expected_overlay_scope:
///   network: production-grid
///   gateway: public-edge
///   namespace: grid-system
///   local_site: east-edge
/// ```
///
/// `clusters` lists the clusters the downstream `load_balancer` declares.
/// When present it is authoritative: pipeline validation checks every entry
/// against the load balancer, and any overlay revision naming another
/// cluster is rejected.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct IntelligentRouteConfig {
    /// Static list of route candidates (mutually exclusive with `overlay_file`).
    candidates: Option<Vec<CandidateConfig>>,

    /// Clusters the downstream `load_balancer` declares for this filter.
    ///
    /// When set, the list is authoritative: pipeline validation checks every
    /// entry against the `load_balancer`, and a candidate (static or from any
    /// overlay revision) naming a cluster outside the list is rejected — at
    /// build for the initial snapshot, and on reload while retaining the
    /// previous snapshot. When unset, only the initial snapshot's clusters are
    /// reported to pipeline validation and overlay reloads are not checked.
    clusters: Option<Vec<String>>,

    /// Name of the local site (required in static mode, provided by overlay
    /// in overlay mode).
    local_site: Option<String>,

    /// Header name that carries the model name (default: `X-Model`).
    #[serde(default = "default_model_header")]
    model_header: String,

    /// Request-path prefixes that bypass model resolution entirely.
    ///
    /// Management and discovery endpoints (model listing, subscriptions,
    /// API-key management, health) carry no routable model; a matching request
    /// returns `Continue` before any model lookup. Defaults to the well-known
    /// OpenAI-style management paths; set an explicit list to override, or `[]`
    /// to disable path skipping. See `path_is_management` for the match rule.
    #[serde(default = "default_skip_paths")]
    skip_paths: Vec<String>,

    /// Cluster that serves skipped management/discovery paths.
    ///
    /// When set, a request whose path matches `skip_paths` has `ctx.cluster`
    /// set to this cluster and continues straight to `load_balancer`.
    /// When unset, skipped paths continue with the cluster untouched.
    /// Requires a non-empty `skip_paths`.
    management_cluster: Option<String>,

    /// Clusters that terminate the authenticated provider-hop protocol.
    ///
    /// A selected candidate emits the fixed routing context only when
    /// its cluster is present in this allowlist. Each named cluster must use an
    /// mTLS-authenticated Praxis provider gateway. Direct API/backend clusters
    /// remain absent.
    #[serde(default)]
    provider_hop_clusters: Vec<String>,

    /// Expected scope of the overlay envelope.
    ///
    /// When set, each specified field is validated against the
    /// envelope scope on load and every reload. Rejected on mismatch.
    /// Only relevant in overlay mode with envelope-format files.
    expected_overlay_scope: Option<ExpectedOverlayScope>,

    /// Path to a routing overlay JSON file (`routing-overlay.json` envelope or
    /// legacy `routing-config.json`).
    ///
    /// When set, candidates and `local_site` are read from the overlay
    /// instead of the YAML config.
    overlay_file: Option<PathBuf>,

    /// Hot reload configuration for overlay mode.
    ///
    /// Only valid when `overlay_file` is set.  Providing a `reload:`
    /// block with static `candidates` is rejected — static candidates
    /// are immutable for the lifetime of the filter.
    reload: Option<ReloadConfig>,

    /// Session affinity configuration (disabled by default).
    session_affinity: Option<SessionAffinityConfig>,
}

/// Hot reload settings for overlay file watching.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReloadConfig {
    /// Whether file watching is enabled (default: `true`).
    #[serde(default = "default_reload_enabled")]
    enabled: bool,

    /// Debounce window in milliseconds (default: 500).
    #[serde(default = "default_debounce_ms")]
    debounce_ms: u64,
}

impl Default for ReloadConfig {
    fn default() -> Self {
        Self {
            enabled: default_reload_enabled(),
            debounce_ms: default_debounce_ms(),
        }
    }
}

/// Session affinity configuration for binding sessions to stable candidates.
///
/// When enabled, the filter extracts a session key from the configured
/// header or cookie and binds it to a candidate's `stable_id`.
/// Subsequent requests with the same key reuse the bound candidate
/// as long as it remains eligible and the binding has not expired.
///
/// **Scope:** bindings are stored in the selected store. The only currently
/// supported store is in-memory (single-process).
/// They are not shared across gateway instances and are lost on
/// restart.  This is sufficient for the POC/demo scope.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, try_from = "RawSessionAffinityConfig")]
struct SessionAffinityConfig {
    /// Name of a cookie to extract the session key from.
    cookie: Option<String>,

    /// Whether session affinity is enabled (default: `false`).
    #[serde(default)]
    enabled: bool,

    /// Header name to extract the session key from.
    header: Option<String>,

    /// Storage backend for session bindings. Required when affinity is enabled.
    store: Option<SessionAffinityStore>,

    /// Binding TTL in seconds (default: 3600, max: 86400).
    #[serde(default = "default_ttl_secs")]
    ttl_secs: u64,
}

/// Storage backend selected for session-affinity bindings.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum SessionAffinityStore {
    /// Process-local storage backed by a concurrent map.
    Local,
}

/// Raw session-affinity YAML shape converted after checking the store invariant.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSessionAffinityConfig {
    /// Name of a cookie to extract the session key from.
    cookie: Option<String>,

    /// Whether session affinity is enabled (default: `false`).
    #[serde(default)]
    enabled: bool,

    /// Header name to extract the session key from.
    header: Option<String>,

    /// Storage backend for session bindings. Required when affinity is enabled.
    store: Option<SessionAffinityStore>,

    /// Binding TTL in seconds (default: 3600, max: 86400).
    #[serde(default = "default_ttl_secs")]
    ttl_secs: u64,
}

impl TryFrom<RawSessionAffinityConfig> for SessionAffinityConfig {
    type Error = String;

    fn try_from(raw: RawSessionAffinityConfig) -> Result<Self, Self::Error> {
        if raw.enabled && raw.store.is_none() {
            return Err(
                "intelligent_route: session_affinity.store is required when session affinity is enabled".into(),
            );
        }

        Ok(Self {
            cookie: raw.cookie,
            enabled: raw.enabled,
            header: raw.header,
            store: raw.store,
            ttl_secs: raw.ttl_secs,
        })
    }
}

/// Default session affinity TTL (1 hour).
fn default_ttl_secs() -> u64 {
    3600
}

/// Default model header name.
fn default_model_header() -> String {
    "X-Model".to_owned()
}

/// Default management/discovery path prefixes that bypass model resolution.
///
/// Mirrors the endpoints excluded from the routing chain in the reference
/// gateway deployment (`/v1/models`, `/v1/subscriptions`, `/v1/api-keys`, and
/// health). See praxis-proxy/ai#1039.
fn default_skip_paths() -> Vec<String> {
    ["/v1/models", "/v1/subscriptions", "/v1/api-keys", "/health"]
        .into_iter()
        .map(str::to_owned)
        .collect()
}

/// Default reload enabled state.
fn default_reload_enabled() -> bool {
    true
}

/// Default debounce window in milliseconds.
fn default_debounce_ms() -> u64 {
    overlay::DEFAULT_DEBOUNCE_MS
}

// -----------------------------------------------------------------------------
// Session Affinity (runtime)
// -----------------------------------------------------------------------------

/// In-memory session affinity state (single-process scope).
struct SessionAffinity {
    /// Session key → bound candidate mapping.
    bindings: DashMap<String, Binding>,

    /// Cookie name to extract the session key from.
    cookie: Option<Arc<str>>,

    /// Header name to extract the session key from.
    header: Option<HeaderName>,

    /// Binding time-to-live.
    ttl: Duration,
}

impl std::fmt::Debug for SessionAffinity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionAffinity")
            .field("bindings_len", &self.bindings.len())
            .field("cookie", &self.cookie)
            .field("header", &self.header)
            .field("ttl", &self.ttl)
            .finish()
    }
}

impl Drop for SessionAffinity {
    fn drop(&mut self) {
        metrics::session_table_shrank(self.bindings.len());
    }
}

/// A single session binding.
struct Binding {
    /// When this binding expires.
    expires: Instant,

    /// Capability kind the session was bound for.
    kind: CapabilityKind,

    /// Capability name the session was bound for.
    name: Arc<str>,

    /// Stable ID of the bound candidate.
    stable_id: Arc<str>,
}

/// Result of a session affinity lookup.
enum AffinityOutcome<'a> {
    /// No affinity configured.
    Inactive,

    /// Affinity enabled but no session key in request.
    NoKey,

    /// Session key found but no binding exists.
    New,

    /// Binding existed but candidate is gone, expired, or excluded.
    Failover,

    /// Bound candidate is still eligible.
    Reused(&'a RouteCandidate),
}

// -----------------------------------------------------------------------------
// IntelligentRouteFilter
// -----------------------------------------------------------------------------

/// Selects an upstream cluster from a site/capability descriptor
/// by matching either an inference model name or MCP tool name.
///
/// This filter is registered by the AI proxy (not Praxis core) because it
/// encodes AI-specific routing semantics: ordered candidate consumption,
/// admission-state filtering, session affinity, and MCP tool-call routing.
/// Praxis core provides the generic filter runtime; this filter adds the intelligent routing
/// candidate model on top.
///
/// **Modes:**
/// - **Static:** candidates are declared inline in the YAML config.
/// - **Overlay:** candidates are loaded from an overlay file (`routing-overlay.json` envelope or legacy
///   `routing-config.json`) and hot-reloaded via [`ArcSwap`] when the file changes.
///
/// **Behavior:**
/// - If the request path matches a configured `skip_paths` prefix (management and discovery endpoints), the filter
///   returns `Continue` before any model lookup, setting `ctx.cluster` to `management_cluster` when one is configured.
/// - If `ctx.cluster` is already set by an earlier filter, the selection is preserved and no metadata is written.
/// - If no routing source is present, the filter returns `Continue` without routing.
/// - If the model header or MCP tool name is blank, oversized, or invalid, the filter rejects with 400.
/// - If a matching candidate is found, `ctx.cluster` is set and bounded route-decision metadata is written.
/// - If no matching candidate is found, the filter rejects with 404.
///
/// **Selection:** session affinity is resolved first. New requests use the
/// overlay's selection mode within the first viable producer-defined group.
/// Missing group or policy metadata uses deterministic first-admitted ordering.
/// Praxis AI does not recompute source geography, load, or score.
/// `weightedRandom` is overlay-only: every non-empty weighted candidate list
/// must supply a selection group and an integer `traffic_weight` from 1 through
/// 1000. Weights are applied only among candidates in the first viable group.
/// Inline static candidates cannot enable weighted selection. A validated
/// versioned overlay may have no candidates in any selection mode; matching
/// requests are rejected with HTTP 404. Static candidate lists and legacy
/// flat overlays remain non-empty.
/// `admission_state=none` is never eligible. `existing_only` is eligible only
/// through an already-bound session affinity entry.
///
/// **Route decision:** a selection also publishes a typed decision: the
/// cluster, the candidate's stable ID, the credential it needs and the
/// overlay revision. A `policy` filter placed after this one can bind that
/// credential. A preserved cluster publishes nothing; a management path
/// publishes a decision that needs no credential, and only in a pipeline that
/// reads the logical upstream binding.
///
/// **Metadata:** every request leaves `intelligent_route.outcome` in the
/// in-process filter metadata: `routed`, `reused`, `no_candidate`, `invalid`,
/// `skipped`, `management`, or `preserved`. When a capability lookup happened,
/// `intelligent_route.candidate_count` records how many candidates the serving
/// snapshot carries for it before admission filtering. On successful
/// selection, bounded metadata is written under the same namespace (`kind`,
/// `name`, `site`, `cluster`, `local_site`, `stable_id`, `admission_state`, and
/// optionally `rank`, `selection_group`, `selection_mode`, and
/// `selection_tier`). When session affinity is enabled,
/// `session.bound`, `session.reused`, and `session.failover` keys are also
/// written. All keys are available to the access log as `metadata.<key>`,
/// including on 400 and 404 rejections. When the selected cluster is present in `provider_hop_clusters`,
/// client-supplied `x-ai-routing-candidate`,
/// `x-ai-routing-request-id`, and `x-ai-routing-revision` values
/// are removed and replaced with the selected stable ID, a generated
/// provider-hop request ID, and the serving overlay revision (envelope mode
/// only). These AI-owned, non-reserved headers are sent only to an
/// mTLS-authenticated provider gateway; the provider must run
/// `peer_identity_trust` before consuming them.
/// No credential reference or value is forwarded. No request-time database,
/// control-plane, or metrics lookups are performed.
///
/// **Metrics:** the filter exports Prometheus series through the shared
/// recorder. Label values come from closed vocabularies or from the bounded
/// snapshot contract, never from client input, and candidate `stable_id`
/// values are never used as labels.
///
/// - `praxis_ai_intelligent_route_decisions_total{outcome, kind}` — one per request; `outcome` uses the metadata
///   vocabulary above and `kind` is `inference_model`, `mcp_tool`, or `none` before a lookup exists.
/// - `praxis_ai_intelligent_route_selected_total{cluster, site, selection_mode}` — one per fresh selection (session
///   reuse is not a selection).
/// - `praxis_ai_intelligent_route_session_total{event}` — `bound`, `reused`, or `failover`, when session affinity is
///   enabled.
/// - `praxis_ai_intelligent_route_session_table_entries` — entries in the session tables of every instance in this
///   process, including expired entries not yet evicted; instances add up and a dropped instance subtracts its table.
/// - `praxis_ai_intelligent_route_snapshot_candidates` — candidates in the serving snapshot, published by the instance
///   serving requests and cleared when it is dropped.
/// - `praxis_ai_intelligent_route_snapshot_reloads_total{result}` — `accepted`, `unchanged`, `rejected`, or
///   `read_error`, per overlay reload attempt.
///
/// Decision latency is covered by the core
/// `praxis_filter_duration_seconds{filter="intelligent_route"}` histogram,
/// which the proxy records only when `metrics.filter_duration: true` is set.
///
/// **MCP lookup:** if `mcp.method` filter metadata is set to `tools/call`
/// and `mcp.name` is present, `mcp_tool` candidates are matched.
/// Other MCP methods (`initialize`, `notifications/*`, etc.) skip routing.
///
/// **Hot reload:** when `reload.enabled` is `true` (the default in overlay
/// mode), the filter watches the overlay file's parent directory for
/// filesystem events. On change, the file is re-read, SHA-256 hashed, parsed,
/// validated, and atomically swapped in when its semantic revision changes
/// via `ArcSwap`.  In-flight requests continue using their previously
/// loaded snapshot.  Unreadable or invalid files retain the previous
/// snapshot.  Kubernetes `ConfigMap` projected volumes use atomic symlink
/// replacement (`..data`), which the watcher detects as a Create/Modify
/// event on the parent directory.  The overlay `ConfigMap` **must not**
/// use `subPath` volume mounts — `subPath` bypasses the `..data` symlink
/// mechanism and the watcher will not detect updates.
///
/// **Envelope contract:** The configuration producer publishes
/// `routing-overlay.json` as a versioned, content-addressed envelope alongside
/// the legacy `routing-config.json` payload. The AI-owned v1 shape is:
///
/// ```text
/// {
///   "schema_version": "1.0.0",
///   "revision": {
///     "kind": "content_addressed",
///     "algorithm": "sha256",
///     "value": "<64 lowercase hex characters>"
///   },
///   "content_digest": {
///     "algorithm": "sha256",
///     "value": "<same value as revision>"
///   },
///   "scope": {
///     "network": "<routing network>",
///     "gateway": "<destination gateway>",
///     "namespace": "<destination namespace>",
///     "local_site": "<gateway site>"
///   },
///   "provenance": {
///     "producer": "<producer name>",
///     "producer_version": "<producer version>",
///     "source_name": "<same value as scope.network>",
///     "source_uid": "<opaque source-resource identity>",
///     "source_generation": 1,
///     "rendered_at": "<RFC 3339 timestamp>"
///   },
///   "overlay": {
///     "network": "<same value as scope.network>",
///     "local_site": "<same value as scope.local_site>",
///     "candidates": []
///   }
/// }
/// ```
///
/// `source_generation` is a positive monotonic generation of the source
/// resource. Unknown additive envelope, provenance, and candidate fields are
/// accepted for forward compatibility; credential objects reject unknown
/// fields to prevent secret material from entering the overlay.
///
/// Any reserved envelope field selects strict envelope parsing; malformed
/// envelopes never fall back to legacy. When `expected_overlay_scope` is
/// configured, legacy payloads are rejected so scope validation cannot be
/// bypassed. Praxis AI recomputes the RFC 8785 canonical SHA-256 digest over
/// `network`, `local_site`, and the ordered candidate list before accepting a
/// snapshot.
///
/// The revision lifecycle is observable as:
/// - **rendered:** The producer constructed the envelope.
/// - **distributed:** The producer applied it to the destination `ConfigMap`.
/// - **accepted:** Praxis AI parsed, scope-checked, and digest-verified it.
/// - **serving:** the active snapshot used for new routing decisions, including an authoritative no-route decision from
///   an empty candidate list.
///
/// Invalid cold-start envelopes fail filter construction. Invalid reloads
/// retain the same-process last-known-good snapshot. Envelope-mode provider
/// hops carry the serving revision from the same immutable snapshot used for
/// candidate selection.
///
/// **Scope:** overlay hot reload swaps the candidate list and `local_site`
/// only. It cannot add or remove `load_balancer` clusters or change cluster
/// endpoints or TLS configuration; those changes require a full pipeline
/// reload or pod restart. Overlay files never carry credential values. An
/// already-configured projected credential resolver can use a newly selected,
/// already-mounted Secret without rebuilding the filter pipeline.
/// Every cluster name that may appear in any overlay version must
/// already be configured in the downstream `load_balancer` filter.
/// Pipeline validation checks the clusters this filter reports: the
/// `clusters` list when configured, otherwise static candidates (they live in
/// the same configuration), always plus `management_cluster`. Overlay
/// candidates are never reported on their own, so an overlay revision the
/// running gateway accepted cannot fail the next restart. With `clusters`
/// configured, a reload naming a cluster outside the list is rejected and the
/// previous snapshot is retained; without it, such a reload is accepted and
/// the request fails when the `load_balancer` cannot resolve the cluster.
///
/// [`ArcSwap`]: arc_swap::ArcSwap
pub struct IntelligentRouteFilter {
    /// Clusters allowed to receive authenticated provider-hop context.
    provider_hop_clusters: BTreeSet<String>,
    /// Header that carries the model name.
    model_header: HeaderName,
    /// Management/discovery path prefixes that bypass model resolution.
    skip_paths: Vec<Arc<str>>,
    /// Decision for skipped management paths (None = leave the cluster
    /// untouched).
    management_decision: Option<RouteDecision>,
    /// Publishes the selected candidate's decision.
    publisher: RouteDecisionPublisher,
    /// Watcher handle for overlay hot reload (None in static mode).
    _reload_handle: Option<OverlayReloadHandle>,
    /// In-memory session affinity (None when disabled).
    session_affinity: Option<SessionAffinity>,
    /// Atomic snapshot of routing state (candidates + `local_site`).
    snapshot: Arc<ArcSwap<RouteSnapshot>>,
    /// Clusters reported to pipeline validation; see `selected_clusters`.
    reported_clusters: Vec<String>,
    /// This instance's claim on the snapshot-size gauge, shared with the
    /// overlay watcher so an accepted reload republishes only while this
    /// instance serves.
    snapshot_gauge: Arc<metrics::SnapshotOwner>,
}

impl IntelligentRouteFilter {
    /// Resolve one capability and retain the policy's verified pool binding.
    fn route_lookup(&self, ctx: &mut HttpFilterContext<'_>, snap: &RouteSnapshot) -> Result<FilterAction, FilterError> {
        let (kind, name) = match extract_lookup(ctx, &self.model_header) {
            Lookup::Route { kind, name } => (kind, name),
            Lookup::Skip => {
                record_outcome(ctx, DecisionOutcome::Skipped, None);
                return Ok(FilterAction::Continue);
            },
            Lookup::Invalid => {
                record_outcome(ctx, DecisionOutcome::Invalid, None);
                return Ok(FilterAction::Reject(Rejection::status(400)));
            },
        };

        let action = self.select_and_route(ctx, snap, kind, &name)?;
        #[cfg(feature = "complexity-policy")]
        crate::inference::complexity_policy::mark_route_binding(ctx, &action);
        Ok(action)
    }

    /// Create an intelligent route filter from parsed YAML config.
    ///
    /// In **overlay mode** (`overlay_file` set), reads the overlay file,
    /// builds an initial snapshot, and optionally spawns a background
    /// watcher for hot reload.
    ///
    /// In **static mode** (`candidates` set), validates the inline
    /// candidates and builds a static snapshot with no watcher.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if:
    /// - both `overlay_file` and `candidates` are set
    /// - neither `overlay_file` nor `candidates` is set
    /// - the overlay file cannot be read or parsed
    /// - static or legacy candidates are empty, or any candidate is invalid
    /// - the model header is invalid
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let mut cfg: IntelligentRouteConfig = parse_filter_config("intelligent_route", config)?;
        let model_header = descriptor::validate_model_header(&cfg.model_header)?;
        let skip_paths = validate_skip_paths(&cfg.skip_paths)?;
        let management_decision = management_decision(cfg.management_cluster.as_deref(), &skip_paths)?;
        let allowed_clusters = validate_clusters(cfg.clusters.take())?;
        let static_mode = cfg.candidates.is_some();
        let snapshot_gauge = Arc::new(metrics::SnapshotOwner::new());
        let (snapshot, reload_handle) = build_route_snapshot(&mut cfg, allowed_clusters.as_ref(), &snapshot_gauge)?;
        let reported_clusters = reported_clusters(
            allowed_clusters.as_deref(),
            static_mode.then(|| snapshot.load()),
            management_decision.as_ref().map(RouteDecision::cluster),
        );
        let session_affinity = build_session_affinity(cfg.session_affinity)?;
        let provider_hop_clusters = validate_provider_hop_clusters(cfg.provider_hop_clusters)?;

        Ok(Box::new(Self {
            model_header,
            skip_paths,
            management_decision,
            publisher: RouteDecisionPublisher::new(),
            _reload_handle: reload_handle,
            provider_hop_clusters,
            session_affinity,
            snapshot,
            reported_clusters,
            snapshot_gauge,
        }))
    }

    /// Claim the snapshot-size gauge for this serving instance.
    fn claim_snapshot_gauge(&self) {
        self.snapshot_gauge.claim(|| self.snapshot.load().candidates.len());
    }

    /// Handle a management/discovery path that bypasses model resolution.
    ///
    /// Returns `Some(Continue)` when the request path matches a configured
    /// `skip_paths` prefix, setting `ctx.cluster` to `management_cluster` when
    /// one is configured. A cluster already chosen by an earlier filter is
    /// preserved (never overwritten), matching the non-management path. Returns
    /// `None` for non-management paths, which continue to model resolution.
    ///
    /// When the pipeline reads the logical upstream binding, the management
    /// cluster is published as a decision that needs no credential. Otherwise
    /// the request leaves without a decision.
    fn try_management_skip(&self, ctx: &mut HttpFilterContext<'_>) -> Result<Option<FilterAction>, FilterError> {
        let path = ctx.rewritten_path.as_deref().unwrap_or_else(|| ctx.request.uri.path());
        if !path_is_management(path, &self.skip_paths) {
            return Ok(None);
        }
        if ctx.cluster.is_some() {
            tracing::debug!(path = %path, "intelligent_route: management path but cluster already set; preserving");
            return Ok(Some(FilterAction::Continue));
        }
        if let Some(decision) = &self.management_decision {
            tracing::debug!(
                path = %path,
                cluster = decision.cluster(),
                "intelligent_route: management path; routing to management_cluster"
            );
            if self.binds_upstream() {
                self.publisher.publish(ctx, decision.clone())?;
            } else {
                ctx.cluster = Some(Arc::from(decision.cluster()));
            }
        } else {
            tracing::debug!(path = %path, "intelligent_route: management path; skipping model resolution");
        }
        Ok(Some(FilterAction::Continue))
    }

    /// Core routing path: session affinity lookup, admission filtering,
    /// candidate selection, metadata output.
    #[expect(clippy::too_many_lines, reason = "sequential affinity/selection/metadata pipeline")]
    fn select_and_route(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        snap: &RouteSnapshot,
        kind: CapabilityKind,
        name: &str,
    ) -> Result<FilterAction, FilterError> {
        ctx.record_ai_metadata(ROUTE_CANDIDATE_COUNT, candidate_count(snap, kind, name).to_string());
        let session_key = self.session_affinity.as_ref().and_then(|a| extract_session_key(a, ctx));
        let outcome = resolve_affinity(
            self.session_affinity.as_ref(),
            session_key.as_deref(),
            &snap.candidates,
            kind,
            name,
        );
        if let AffinityOutcome::Reused(c) = outcome {
            self.publisher.publish(ctx, c.decision.clone())?;
            record_outcome(ctx, DecisionOutcome::Reused, Some(kind));
            metrics::record_session_event(SessionEvent::Reused);
            return apply_reused(
                ctx,
                &snap.local_site,
                c,
                &self.provider_hop_clusters,
                snap.semantic_revision.as_ref(),
                snap.selection_mode,
            );
        }
        let failover = matches!(outcome, AffinityOutcome::Failover);
        let Some((c, selection_group)) =
            picker::select_candidate(&snap.candidates, &snap.group_index, kind, name, snap.selection_mode)
        else {
            tracing::debug!(kind = kind.as_str(), name = %name, "intelligent_route: no candidate");
            record_outcome(ctx, DecisionOutcome::NoCandidate, Some(kind));
            return Ok(FilterAction::Reject(Rejection::status(404)));
        };
        self.publisher.publish(ctx, c.decision.clone())?;
        record_outcome(ctx, DecisionOutcome::Routed, Some(kind));
        metrics::record_selected(c, snap.selection_mode);
        apply_route(
            ctx,
            &snap.local_site,
            c,
            &self.provider_hop_clusters,
            snap.semantic_revision.as_ref(),
            selection_group,
            snap.selection_mode,
        )?;
        if let Some(aff) = &self.session_affinity {
            record_session(aff, ctx, c, session_key.as_deref(), failover);
        }
        Ok(FilterAction::Continue)
    }
}

/// Return type for snapshot builders: shared snapshot + optional watcher.
type SnapshotResult = Result<(Arc<ArcSwap<RouteSnapshot>>, Option<OverlayReloadHandle>), FilterError>;

/// The optional authoritative cluster allowlist, shared with the overlay watcher.
type ClusterAllowlist = Option<Arc<BTreeSet<Arc<str>>>>;

/// Select and build the routing snapshot from the two mutually exclusive
/// sources: an overlay file (hot-reloadable) or an inline static candidate
/// list. Consumes the relevant fields out of `cfg`.
fn build_route_snapshot(
    cfg: &mut IntelligentRouteConfig,
    allowed_clusters: Option<&Arc<BTreeSet<Arc<str>>>>,
    snapshot_gauge: &Arc<metrics::SnapshotOwner>,
) -> SnapshotResult {
    if cfg.overlay_file.is_some() && cfg.candidates.is_some() {
        return Err("intelligent_route: cannot set both overlay_file and candidates".into());
    }
    if cfg.overlay_file.is_none() && cfg.expected_overlay_scope.is_some() {
        return Err("intelligent_route: expected_overlay_scope requires envelope overlay_file mode".into());
    }
    if let Some(path) = cfg.overlay_file.take() {
        let reload = cfg.reload.take().unwrap_or_default();
        build_overlay_snapshot(
            path,
            &reload,
            cfg.expected_overlay_scope.take(),
            allowed_clusters,
            snapshot_gauge,
        )
    } else if let Some(candidates_raw) = cfg.candidates.take() {
        if cfg.reload.is_some() {
            return Err("intelligent_route: reload block is not valid with static candidates".into());
        }
        build_static_snapshot(candidates_raw, cfg.local_site.take(), allowed_clusters)
    } else {
        Err("intelligent_route: either overlay_file or candidates must be set".into())
    }
}

/// Build an overlay-backed snapshot with optional watcher.
fn build_overlay_snapshot(
    path: PathBuf,
    reload: &ReloadConfig,
    expected_scope: Option<ExpectedOverlayScope>,
    allowed_clusters: Option<&Arc<BTreeSet<Arc<str>>>>,
    snapshot_gauge: &Arc<metrics::SnapshotOwner>,
) -> SnapshotResult {
    let content = overlay::read_overlay_bounded(&path)
        .map_err(|e| format!("intelligent_route: failed to read overlay file {}: {e}", path.display()))?;
    let snap = RouteSnapshot::from_overlay_with_scope(&content, expected_scope.as_ref())?;
    accept_initial_snapshot(&snap, allowed_clusters)?;
    tracing::info!(
        path = %path.display(),
        contract_format = ?snap.contract_format,
        schema_version = snap.schema_version.as_deref().unwrap_or("none"),
        accepted_revision = snap.semantic_revision.as_deref().unwrap_or("none"),
        serving_revision = snap.semantic_revision.as_deref().unwrap_or("none"),
        candidate_count = snap.candidates.len(),
        "intelligent_route: overlay snapshot initialized"
    );
    let shared = Arc::new(ArcSwap::from_pointee(snap));
    let handle = if reload.enabled {
        Some(overlay::spawn_overlay_watcher_with_scope(
            path,
            Arc::clone(&shared),
            reload.debounce_ms,
            expected_scope,
            allowed_clusters.map(Arc::clone),
            Some(Arc::clone(snapshot_gauge)),
        )?)
    } else {
        None
    };
    Ok((shared, handle))
}

/// Build a static snapshot from inline candidates.
fn build_static_snapshot(
    candidates_raw: Vec<CandidateConfig>,
    local_site: Option<String>,
    allowed_clusters: Option<&Arc<BTreeSet<Arc<str>>>>,
) -> SnapshotResult {
    let local_site_str = local_site
        .ok_or_else(|| FilterError::from("intelligent_route: local_site is required when candidates is set"))?;
    descriptor::validate_local_site(&local_site_str)?;
    if candidates_raw
        .iter()
        .any(|candidate| candidate.traffic_weight.is_some())
    {
        return Err(
            "intelligent_route: traffic_weight requires overlay mode with selection_policy.mode=weightedRandom".into(),
        );
    }
    let candidates = descriptor::validate_candidates(candidates_raw)?;
    let snap = RouteSnapshot::from_static(candidates, Arc::from(local_site_str.as_str()));
    accept_initial_snapshot(&snap, allowed_clusters)?;
    Ok((Arc::new(ArcSwap::from_pointee(snap)), None))
}

/// Check the initial snapshot against the allowlist.
///
/// Its size is not published here: a reload builds a replacement instance
/// before deciding whether to serve it, so the gauge follows the first
/// request instead (see [`metrics::SnapshotOwner`]).
fn accept_initial_snapshot(
    snap: &RouteSnapshot,
    allowed_clusters: Option<&Arc<BTreeSet<Arc<str>>>>,
) -> Result<(), FilterError> {
    if let Some(allowed) = allowed_clusters {
        overlay::validate_snapshot_clusters(snap, allowed)?;
    }
    Ok(())
}

/// Clusters to report to pipeline validation (see `selected_clusters`).
fn reported_clusters(
    allowed: Option<&BTreeSet<Arc<str>>>,
    static_snapshot: Option<arc_swap::Guard<Arc<RouteSnapshot>>>,
    management_cluster: Option<&str>,
) -> Vec<String> {
    let mut clusters: BTreeSet<String> = match (allowed, static_snapshot) {
        (Some(allowed), _) => allowed.iter().map(ToString::to_string).collect(),
        (None, Some(snapshot)) => snapshot
            .candidates
            .iter()
            .map(|candidate| candidate.cluster.to_string())
            .collect(),
        (None, None) => BTreeSet::new(),
    };
    if let Some(management) = management_cluster {
        clusters.insert(management.to_owned());
    }
    clusters.into_iter().collect()
}

/// Validate and deduplicate the optional authoritative cluster allowlist.
fn validate_clusters(clusters: Option<Vec<String>>) -> Result<ClusterAllowlist, FilterError> {
    let Some(clusters) = clusters else {
        return Ok(None);
    };
    let mut validated: BTreeSet<Arc<str>> = BTreeSet::new();
    for cluster in clusters {
        descriptor::validate_name("clusters", &cluster)?;
        if !validated.insert(Arc::from(cluster.as_str())) {
            return Err(format!("intelligent_route: duplicate clusters entry '{cluster}'").into());
        }
    }
    Ok(Some(Arc::new(validated)))
}

/// Build the runtime [`SessionAffinity`] from config, if enabled.
fn build_session_affinity(config: Option<SessionAffinityConfig>) -> Result<Option<SessionAffinity>, FilterError> {
    let Some(cfg) = config else {
        return Ok(None);
    };
    if !cfg.enabled {
        return Ok(None);
    }
    if !matches!(cfg.store, Some(SessionAffinityStore::Local)) {
        return Err("intelligent_route: session_affinity.store is required when session affinity is enabled".into());
    }
    validate_session_affinity_config(&cfg)?;
    let header = cfg
        .header
        .as_deref()
        .filter(|h| !h.trim().is_empty())
        .map(str::parse::<HeaderName>)
        .transpose()
        .map_err(|e| -> FilterError { format!("intelligent_route: invalid session_affinity.header: {e}").into() })?;
    let cookie = cfg.cookie.as_deref().filter(|c| !c.trim().is_empty()).map(Arc::from);
    Ok(Some(SessionAffinity {
        bindings: DashMap::new(),
        cookie,
        header,
        ttl: Duration::from_secs(cfg.ttl_secs),
    }))
}

/// Validate and deduplicate the bounded provider-hop cluster allowlist.
fn validate_provider_hop_clusters(clusters: Vec<String>) -> Result<BTreeSet<String>, FilterError> {
    let mut validated = BTreeSet::new();
    for cluster in clusters {
        descriptor::validate_name("provider_hop_clusters", &cluster)?;
        if !validated.insert(cluster) {
            return Err("intelligent_route: duplicate provider_hop_clusters entry".into());
        }
    }
    Ok(validated)
}

/// Build the decision for the optional management-path cluster.
///
/// A `management_cluster` routes skipped paths to a backend directly, so it is
/// only meaningful alongside a non-empty `skip_paths`. The cluster name is
/// validated like any other cluster reference.
fn management_decision(
    management_cluster: Option<&str>,
    skip_paths: &[Arc<str>],
) -> Result<Option<RouteDecision>, FilterError> {
    let Some(cluster) = management_cluster else {
        return Ok(None);
    };
    descriptor::validate_name("management_cluster", cluster)?;
    if skip_paths.is_empty() {
        return Err("intelligent_route: management_cluster requires a non-empty skip_paths".into());
    }
    RouteDecision::new(
        INTELLIGENT_ROUTE,
        cluster,
        "management",
        CredentialRequirement::NotRequired,
    )
    .map(Some)
    .map_err(|error| format!("intelligent_route: management_cluster: {error}").into())
}

/// Validate, normalize, and deduplicate the management-path skip prefixes.
///
/// Each prefix must be an absolute path (leading `/`), bounded, free of
/// whitespace/control characters, and carry no query or fragment. Trailing
/// slashes are stripped so matching is segment-boundary consistent. An empty
/// list is valid and disables path skipping.
fn validate_skip_paths(raw: &[String]) -> Result<Vec<Arc<str>>, FilterError> {
    if raw.len() > MAX_SKIP_PATHS {
        return Err(format!("intelligent_route: skip_paths must not exceed {MAX_SKIP_PATHS} entries").into());
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(raw.len());
    for path in raw {
        if path.is_empty() || path.len() > MAX_SKIP_PATH_LEN {
            return Err(format!("intelligent_route: skip_paths entry must be 1-{MAX_SKIP_PATH_LEN} characters").into());
        }
        if !path.starts_with('/') {
            return Err(format!("intelligent_route: skip_paths entry '{path}' must start with '/'").into());
        }
        if path
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || c == '?' || c == '#')
        {
            return Err(format!(
                "intelligent_route: skip_paths entry '{path}' must not contain whitespace, control characters, '?', or '#'"
            )
            .into());
        }
        // Normalize a trailing slash away so "/v1/models" and "/v1/models/"
        // are equivalent prefixes (Gateway-API semantics).
        let normalized = path.strip_suffix('/').unwrap_or(path.as_str());
        if seen.insert(normalized.to_owned()) {
            out.push(Arc::from(normalized));
        }
    }
    Ok(out)
}

/// Return `true` if `path` falls under any configured management-path prefix.
///
/// Uses Gateway-API segment-boundary semantics: a prefix matches when the
/// request path equals it exactly or continues with a `/` separator, so
/// `/v1/models` matches `/v1/models` and `/v1/models/x` but not
/// `/v1/models-beta`. Prefixes are pre-normalized without a trailing slash.
fn path_is_management(path: &str, skip_paths: &[Arc<str>]) -> bool {
    skip_paths
        .iter()
        .any(|prefix| match path.strip_prefix(prefix.as_ref()) {
            Some(rest) => rest.is_empty() || rest.starts_with('/'),
            None => false,
        })
}

/// Validate session affinity config constraints.
fn validate_session_affinity_config(cfg: &SessionAffinityConfig) -> Result<(), FilterError> {
    let has_header = cfg.header.as_deref().is_some_and(|h| !h.trim().is_empty());
    let has_cookie = cfg.cookie.as_deref().is_some_and(|c| !c.trim().is_empty());
    if !has_header && !has_cookie {
        return Err("intelligent_route: session_affinity requires at least one of header or cookie".into());
    }
    if cfg.ttl_secs == 0 || cfg.ttl_secs > MAX_TTL_SECS {
        return Err(format!("intelligent_route: session_affinity.ttl_secs must be 1-{MAX_TTL_SECS}").into());
    }
    Ok(())
}

#[async_trait]
impl HttpFilter for IntelligentRouteFilter {
    fn name(&self) -> &'static str {
        "intelligent_route"
    }

    fn route_decision_publisher(&self) -> Option<&RouteDecisionPublisher> {
        Some(&self.publisher)
    }

    /// `intelligent_route` selects `ctx.cluster` from configured candidates.
    ///
    /// Returning `true` here tells the Praxis pipeline validator that this
    /// filter satisfies the "cluster-selecting filter before `load_balancer`"
    /// requirement.  Without this, the validator would reject pipelines that
    /// use `intelligent_route → load_balancer` without an intervening `router`.
    fn selects_cluster(&self) -> bool {
        true
    }

    /// The clusters pipeline validation checks against the `load_balancer`.
    ///
    /// A configured `clusters` list is authoritative. Without one, static
    /// candidates are reported because they live in the same configuration,
    /// but overlay candidates are not: an overlay revision the running
    /// gateway accepted must not be able to fail the next restart. The
    /// `management_cluster` is always included.
    fn selected_clusters(&self) -> Vec<String> {
        self.reported_clusters.clone()
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        self.claim_snapshot_gauge();
        // A policy-validated public model cannot use another publication revision
        // or bypass this router through an earlier cluster / management shortcut.
        let snap = self.snapshot.load();
        #[cfg(feature = "complexity-policy")]
        if let Err(rejection) =
            crate::inference::complexity_policy::validate_route_binding(ctx, &snap, &self.model_header)
        {
            return Ok(FilterAction::Reject(rejection));
        }
        // Client-supplied routing protocol context is never allowed to survive an
        // edge routing decision.
        ctx.request_headers_to_remove
            .push(HeaderName::from_static(SELECTED_CANDIDATE_HEADER));
        ctx.request_headers_to_remove
            .push(HeaderName::from_static(PROVIDER_HOP_REQUEST_ID_HEADER));
        ctx.request_headers_to_remove
            .push(HeaderName::from_static(OVERLAY_REVISION_HEADER));

        // Management and discovery endpoints bypass model resolution entirely.
        if let Some(action) = self.try_management_skip(ctx)? {
            record_outcome(ctx, DecisionOutcome::Management, None);
            return Ok(action);
        }

        if ctx.cluster.is_some() {
            tracing::debug!("intelligent_route: cluster already set; preserving");
            record_outcome(ctx, DecisionOutcome::Preserved, None);
            return Ok(FilterAction::Continue);
        }

        self.route_lookup(ctx, &snap)
    }
}

/// Record a published, session-affinity-bound candidate.
#[expect(
    clippy::too_many_arguments,
    reason = "route application requires immutable snapshot context"
)]
fn apply_reused(
    ctx: &mut HttpFilterContext<'_>,
    local_site: &Arc<str>,
    candidate: &RouteCandidate,
    provider_hop_clusters: &BTreeSet<String>,
    semantic_revision: Option<&Arc<str>>,
    mode: PickerPolicy,
) -> Result<FilterAction, FilterError> {
    record_route_decision(ctx, local_site, candidate, semantic_revision);
    write_provider_context(ctx, candidate, provider_hop_clusters, semantic_revision)?;
    #[cfg(feature = "opentelemetry")]
    crate::opentelemetry::record_routing_selection(candidate, local_site, semantic_revision);
    record_selection_metadata(ctx, candidate.selection_group, mode);
    ctx.record_ai_metadata("intelligent_route.session.bound", "true");
    ctx.record_ai_metadata("intelligent_route.session.reused", "true");
    ctx.record_ai_metadata("intelligent_route.session.failover", "false");
    Ok(FilterAction::Continue)
}

/// Record the metadata of a published candidate.
#[expect(
    clippy::too_many_arguments,
    reason = "route application requires immutable snapshot context"
)]
fn apply_route(
    ctx: &mut HttpFilterContext<'_>,
    local_site: &Arc<str>,
    candidate: &RouteCandidate,
    provider_hop_clusters: &BTreeSet<String>,
    semantic_revision: Option<&Arc<str>>,
    selection_group: Option<u32>,
    mode: PickerPolicy,
) -> Result<(), FilterError> {
    record_route_decision(ctx, local_site, candidate, semantic_revision);
    write_provider_context(ctx, candidate, provider_hop_clusters, semantic_revision)?;
    #[cfg(feature = "opentelemetry")]
    crate::opentelemetry::record_routing_selection(candidate, local_site, semantic_revision);
    record_selection_metadata(ctx, selection_group, mode);
    Ok(())
}

/// Record session-affinity metadata and store a binding.
fn record_session(
    affinity: &SessionAffinity,
    ctx: &mut HttpFilterContext<'_>,
    candidate: &RouteCandidate,
    session_key: Option<&str>,
    failover: bool,
) {
    let bound = session_key.is_some_and(|key| store_binding(affinity, key, candidate));
    if bound {
        metrics::record_session_event(if failover {
            SessionEvent::Failover
        } else {
            SessionEvent::Bound
        });
    }
    ctx.record_ai_metadata("intelligent_route.session.bound", if bound { "true" } else { "false" });
    ctx.record_ai_metadata("intelligent_route.session.reused", "false");
    ctx.record_ai_metadata(
        "intelligent_route.session.failover",
        if failover { "true" } else { "false" },
    );
}

// -----------------------------------------------------------------------------
// Lookup Extraction
// -----------------------------------------------------------------------------

/// Result of extracting a routable capability from the request.
enum Lookup {
    /// A routable capability was found.
    Route {
        /// Capability kind.
        kind: CapabilityKind,
        /// Capability name.
        name: String,
    },
    /// No routable capability; continue without routing.
    Skip,
    /// Input is present but invalid; fail closed.
    Invalid,
}

/// Extract the routable capability from request context.
///
/// MCP metadata takes precedence over the model header: if `mcp.method`
/// metadata is present (set by an upstream MCP classifier filter), the
/// filter dispatches to MCP tool lookup.  Otherwise it falls back to the
/// configured model header.
fn extract_lookup(ctx: &HttpFilterContext<'_>, model_header: &HeaderName) -> Lookup {
    if let Some(mcp_method) = ctx.filter_metadata.get("mcp.method") {
        return extract_mcp_lookup(ctx, mcp_method);
    }
    extract_model_lookup(ctx, model_header)
}

/// Extract an MCP tool lookup from filter metadata.
///
/// Only `tools/call` is routable.  Any other MCP method continues without
/// routing even if a model header is present — the request is an MCP
/// protocol message, not an inference request.
fn extract_mcp_lookup(ctx: &HttpFilterContext<'_>, method: &str) -> Lookup {
    if method != "tools/call" {
        tracing::debug!(
            method = method,
            "intelligent_route: non-tools/call MCP method; skipping"
        );
        return Lookup::Skip;
    }
    let Some(name) = ctx.filter_metadata.get("mcp.name") else {
        tracing::debug!("intelligent_route: tools/call without mcp.name; rejecting");
        return Lookup::Invalid;
    };
    if name.trim().is_empty() || name.len() > MAX_HEADER_VALUE_LEN {
        tracing::debug!("intelligent_route: mcp.name blank or oversized; rejecting");
        return Lookup::Invalid;
    }
    Lookup::Route {
        kind: CapabilityKind::McpTool,
        name: name.to_owned(),
    }
}

/// Extract an inference model lookup from the promoted model header.
fn extract_model_lookup(ctx: &HttpFilterContext<'_>, model_header: &HeaderName) -> Lookup {
    let Some(value) = ctx.request.headers.get(model_header) else {
        tracing::debug!("intelligent_route: no model header; skipping");
        return Lookup::Skip;
    };
    let Ok(model) = value.to_str() else {
        tracing::debug!("intelligent_route: model header is not valid UTF-8; rejecting");
        return Lookup::Invalid;
    };
    if model.trim().is_empty() || model.len() > MAX_HEADER_VALUE_LEN {
        tracing::debug!("intelligent_route: model header blank or oversized; rejecting");
        return Lookup::Invalid;
    }
    Lookup::Route {
        kind: CapabilityKind::InferenceModel,
        name: model.to_owned(),
    }
}

// -----------------------------------------------------------------------------
// Session Affinity Helpers
// -----------------------------------------------------------------------------

/// Extract a session key from the request using the configured sources.
///
/// Checks the header first, then falls back to the cookie.
fn extract_session_key(affinity: &SessionAffinity, ctx: &HttpFilterContext<'_>) -> Option<String> {
    if let Some(header_name) = &affinity.header
        && let Some(v) = ctx.request.headers.get(header_name)
        && let Ok(s) = v.to_str()
    {
        let s = s.trim();
        if !s.is_empty() && s.len() <= MAX_HEADER_VALUE_LEN {
            return Some(s.to_owned());
        }
    }
    affinity
        .cookie
        .as_deref()
        .and_then(|name| extract_cookie_value(ctx, name))
}

/// Extract a named cookie value from the `Cookie` header.
fn extract_cookie_value(ctx: &HttpFilterContext<'_>, name: &str) -> Option<String> {
    let cookie_hdr = ctx.request.headers.get(http::header::COOKIE)?;
    let cookie_str = cookie_hdr.to_str().ok()?;
    let prefix = format!("{name}=");
    for part in cookie_str.split(';') {
        let trimmed = part.trim();
        if let Some(value) = trimmed.strip_prefix(&prefix)
            && !value.is_empty()
            && value.len() <= MAX_HEADER_VALUE_LEN
        {
            return Some(value.to_owned());
        }
    }
    None
}

/// Resolve session affinity state for the current request.
fn resolve_affinity<'a>(
    affinity: Option<&SessionAffinity>,
    session_key: Option<&str>,
    candidates: &'a [RouteCandidate],
    kind: CapabilityKind,
    name: &str,
) -> AffinityOutcome<'a> {
    let Some(aff) = affinity else {
        return AffinityOutcome::Inactive;
    };
    let Some(key) = session_key else {
        return AffinityOutcome::NoKey;
    };
    lookup_binding(aff, key, candidates, kind, name)
}

/// Look up an existing binding and find its candidate.
fn lookup_binding<'a>(
    affinity: &SessionAffinity,
    key: &str,
    candidates: &'a [RouteCandidate],
    kind: CapabilityKind,
    name: &str,
) -> AffinityOutcome<'a> {
    let Some(binding) = affinity.bindings.get(key) else {
        return AffinityOutcome::New;
    };
    if binding.expires < Instant::now() {
        drop(binding);
        if affinity.bindings.remove(key).is_some() {
            metrics::session_table_shrank(1);
        }
        return AffinityOutcome::New;
    }
    if binding.kind != kind || &*binding.name != name {
        // A session asking for another capability starts a new binding; it is
        // not a failover of the one it holds.
        return AffinityOutcome::New;
    }
    let stable = Arc::clone(&binding.stable_id);
    drop(binding);
    for c in candidates {
        if c.kind != kind || &*c.name != name || *c.stable_id != *stable {
            continue;
        }
        if c.admission_state == AdmissionState::Excluded {
            return AffinityOutcome::Failover;
        }
        return AffinityOutcome::Reused(c);
    }
    AffinityOutcome::Failover
}

/// Store or update a session binding; `false` when the table is full.
fn store_binding(affinity: &SessionAffinity, key: &str, candidate: &RouteCandidate) -> bool {
    if affinity.bindings.len() >= MAX_BINDINGS {
        evict_expired(affinity);
    }
    if affinity.bindings.len() >= MAX_BINDINGS {
        tracing::warn!("intelligent_route: session binding table full; routing without binding");
        return false;
    }
    let previous = affinity.bindings.insert(
        key.to_owned(),
        Binding {
            expires: Instant::now() + affinity.ttl,
            kind: candidate.kind,
            name: Arc::clone(&candidate.name),
            stable_id: Arc::clone(&candidate.stable_id),
        },
    );
    if previous.is_none() {
        metrics::session_table_grew(1);
    }
    true
}

/// Remove all expired bindings.
///
/// Removals are counted inside `retain`, since the table is shared and
/// another request may be inserting or evicting concurrently.
fn evict_expired(affinity: &SessionAffinity) {
    let now = Instant::now();
    let mut removed = 0;
    affinity.bindings.retain(|_, b| {
        let keep = b.expires > now;
        if !keep {
            removed += 1;
        }
        keep
    });
    metrics::session_table_shrank(removed);
}

// -----------------------------------------------------------------------------
// Decision Record
// -----------------------------------------------------------------------------

/// Record how the request left the filter, as metadata and as a metric.
///
/// Written on every path, including rejections, so access logs and
/// dashboards see the same vocabulary.
fn record_outcome(ctx: &mut HttpFilterContext<'_>, outcome: DecisionOutcome, kind: Option<CapabilityKind>) {
    ctx.record_ai_metadata(ROUTE_OUTCOME, outcome.as_str());
    metrics::record_decision(outcome, kind);
}

/// Candidates the snapshot carries for `(kind, name)`, before admission.
///
/// Grouped capabilities are counted from the precomputed index; ungrouped
/// snapshots fall back to the same linear scan the legacy picker performs.
fn candidate_count(snap: &RouteSnapshot, kind: CapabilityKind, name: &str) -> usize {
    snap.group_index
        .get(&kind)
        .and_then(|by_name| by_name.get(name))
        .map_or_else(
            || {
                snap.candidates
                    .iter()
                    .filter(|candidate| candidate.kind == kind && &*candidate.name == name)
                    .count()
            },
            |groups| groups.iter().map(|group| group.candidate_indexes.len()).sum(),
        )
}

// -----------------------------------------------------------------------------
// Selection Evidence
// -----------------------------------------------------------------------------

/// Record bounded request metadata without changing forwarding headers.
fn record_selection_metadata(ctx: &mut HttpFilterContext<'_>, group: Option<u32>, mode: PickerPolicy) {
    if let Some(group) = group {
        ctx.record_ai_metadata(ROUTE_SELECTION_GROUP, group.to_string());
        ctx.record_ai_metadata(ROUTE_SELECTION_MODE, mode.as_str());
    }
}

// -----------------------------------------------------------------------------
// Route Decision Metadata
// -----------------------------------------------------------------------------

/// Write bounded route-decision metadata on successful selection.
///
/// Keys use `intelligent_route.` namespace. All values are bounded by the
/// existing `FilterMetadata::insert` limits.  No HTTP forwarding headers are
/// written by this function.
fn record_route_decision(
    ctx: &mut HttpFilterContext<'_>,
    local_site: &Arc<str>,
    candidate: &RouteCandidate,
    semantic_revision: Option<&Arc<str>>,
) {
    ctx.record_ai_metadata(ROUTE_ADMISSION_STATE, candidate.admission_state.as_str());
    ctx.record_ai_metadata(ROUTE_CLUSTER, &*candidate.cluster);
    ctx.record_ai_metadata(ROUTE_KIND, candidate.kind.as_str());
    ctx.record_ai_metadata(ROUTE_LOCAL_SITE, &**local_site);
    ctx.record_ai_metadata(ROUTE_NAME, &*candidate.name);
    ctx.record_ai_metadata(ROUTE_SITE, &*candidate.site);
    ctx.record_ai_metadata(ROUTE_STABLE_ID, &*candidate.stable_id);
    if let Some(profile) = &candidate.provider_profile {
        ctx.record_ai_metadata(ROUTE_API_FORMAT, profile.api_format.as_str());
        ctx.record_ai_metadata(ROUTE_PATH, profile.path.as_ref());
        ctx.record_ai_metadata(ROUTE_TARGET_MODEL, profile.target_model.as_ref());
    }
    if let Some(revision) = semantic_revision {
        ctx.record_ai_metadata(ROUTE_OVERLAY_REVISION, revision.as_ref());
    }
    if let Some(rank) = candidate.rank {
        ctx.record_ai_metadata(ROUTE_RANK, rank.to_string());
    }
    if let Some(tier) = &candidate.selection_tier {
        ctx.record_ai_metadata(ROUTE_SELECTION_TIER, &**tier);
    }
    set_credential_metadata(ctx, candidate.credential.as_ref());
}

/// Emit the minimal AI-owned edge-to-provider context.
///
/// These non-reserved headers survive the Praxis upstream boundary. This
/// function uses remove-and-overwrite semantics so a client value cannot become
/// peer context. The fields are routing context, not an authorization grant;
/// the provider pipeline must authenticate and authorize the mTLS peer before
/// consuming them.
#[expect(clippy::too_many_lines, reason = "writes all provider-hop headers in one sequence")]
fn write_provider_context(
    ctx: &mut HttpFilterContext<'_>,
    candidate: &RouteCandidate,
    provider_hop_clusters: &BTreeSet<String>,
    semantic_revision: Option<&Arc<str>>,
) -> Result<(), FilterError> {
    if !provider_hop_clusters.contains(candidate.cluster.as_ref()) {
        return Ok(());
    }
    if candidate.stable_id.trim().is_empty() || candidate.stable_id.len() > MAX_HEADER_VALUE_LEN {
        return Err(format!(
            "intelligent_route: selected candidate ID must be 1-{MAX_HEADER_VALUE_LEN} non-blank bytes"
        )
        .into());
    }

    let candidate_id = HeaderValue::from_str(candidate.stable_id.as_ref()).map_err(|e| {
        FilterError::from(format!(
            "intelligent_route: selected candidate ID is not a valid header value: {e}"
        ))
    })?;
    let hop_request_id = ctx.id_generator.generate(ctx.time_source);
    let request_id_value = HeaderValue::from_str(&hop_request_id).map_err(|e| {
        FilterError::from(format!(
            "intelligent_route: generated provider-hop request ID is invalid: {e}"
        ))
    })?;

    ctx.request_headers_to_set
        .push((HeaderName::from_static(SELECTED_CANDIDATE_HEADER), candidate_id));
    ctx.request_headers_to_set.push((
        HeaderName::from_static(PROVIDER_HOP_REQUEST_ID_HEADER),
        request_id_value,
    ));
    if let Some(rev) = semantic_revision {
        let rev_value = HeaderValue::from_str(rev).map_err(|error| {
            FilterError::from(format!("intelligent_route: invalid serving overlay revision: {error}"))
        })?;
        ctx.request_headers_to_set
            .push((HeaderName::from_static(OVERLAY_REVISION_HEADER), rev_value));
    }
    ctx.record_ai_metadata(ROUTE_PROVIDER_HOP_REQUEST_ID, hop_request_id);
    Ok(())
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests {
    use std::future::Future;

    use http::Method;
    use praxis_ai_apis::hash::{Sha256, hex};

    use super::*;

    fn versioned_envelope(candidates: &serde_json::Value) -> String {
        let overlay = serde_json::json!({
            "network": "test-net",
            "local_site": "site-a",
            "candidates": candidates,
        });
        let semantic = serde_json::json!({
            "candidates": overlay["candidates"],
            "local_site": overlay["local_site"],
            "network": overlay["network"],
        });
        let canonical = serde_json_canonicalizer::to_vec(&semantic).unwrap();
        let digest = hex(&Sha256::digest(&canonical));
        serde_json::to_string(&serde_json::json!({
            "schema_version": "1.0.0",
            "revision": {
                "kind": "content_addressed",
                "algorithm": "sha256",
                "value": digest,
            },
            "content_digest": {
                "algorithm": "sha256",
                "value": digest,
            },
            "scope": {
                "network": "test-net",
                "gateway": "gw",
                "namespace": "ns",
                "local_site": "site-a",
            },
            "provenance": {
                "producer": "test",
                "producer_version": "0.1.0",
                "source_name": "test-net",
                "source_uid": "test-uid",
                "source_generation": 1,
                "rendered_at": "2026-10-02T00:00:00Z",
            },
            "overlay": overlay,
        }))
        .unwrap()
    }

    // ---- Config validation ----

    #[test]
    fn valid_minimal_config() {
        let yaml = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf\n    fresh: true\n";
        assert!(parse(yaml).is_ok(), "minimal valid config should parse");
    }

    #[test]
    fn static_candidates_reject_ignored_traffic_weights() {
        let err = parse_err(
            "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf\n    traffic_weight: 70\n",
        );
        assert!(
            err.to_string().contains("traffic_weight requires overlay mode"),
            "static weights must fail clearly instead of being ignored: {err}"
        );
    }

    #[test]
    fn inline_selection_policy_is_rejected() {
        let error = parse_err("local_site: site-a\nselection_policy:\n  mode: weightedRandom\ncandidates: []\n");
        assert!(
            error.to_string().contains("selection_policy"),
            "selection policy must be supplied by the overlay: {error}"
        );
    }

    #[tokio::test]
    async fn default_model_header_is_x_model() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "default model header X-Model should route"
        );
        assert_eq!(ctx.cluster.as_deref(), Some("inf"), "cluster should be set");
    }

    #[test]
    fn blank_local_site_rejected() {
        let err = parse_err(
            "local_site: \"\"\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\n",
        );
        assert!(
            err.to_string().contains("blank") || err.to_string().contains("non-blank"),
            "blank local_site should be rejected: {err}"
        );
    }

    #[test]
    fn missing_candidates_rejected() {
        let err = parse_err("local_site: site-a\ncandidates: []\n");
        assert!(
            err.to_string().contains("empty"),
            "empty candidates should be rejected: {err}"
        );
    }

    #[tokio::test]
    async fn cold_start_with_empty_versioned_overlay_rejects_without_selecting_cluster() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-overlay.json");
        std::fs::write(&path, versioned_envelope(&serde_json::json!([]))).unwrap();
        let config = serde_json::json!({
            "overlay_file": path.to_string_lossy(),
            "reload": { "enabled": false },
        });
        let filter = IntelligentRouteFilter::from_config(&serde_yaml::to_value(config).unwrap()).unwrap();
        let (action, cluster) = route_path_model(filter.as_ref(), "/v1/chat/completions", "llama-3").await;

        assert!(matches!(action, FilterAction::Reject(rejection) if rejection.status == 404));
        assert!(cluster.is_none(), "cold empty overlay must not select a backend");
    }

    #[tokio::test]
    async fn versioned_overlay_hot_reload_withdraws_and_restores_candidate() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-overlay.json");
        let candidate = serde_json::json!([{
            "kind": "inference_model",
            "name": "llama-3",
            "site": "site-a",
            "cluster": "provider-a",
            "fresh": true,
            "stable_id": "provider-a-llama-3"
        }]);
        std::fs::write(&path, versioned_envelope(&candidate)).unwrap();
        let config = serde_json::json!({
            "overlay_file": path.to_string_lossy(),
            "reload": { "enabled": true, "debounce_ms": 10 },
            "session_affinity": { "enabled": true, "store": "local", "header": "x-session-id" },
        });
        let filter = IntelligentRouteFilter::from_config(&serde_yaml::to_value(config).unwrap()).unwrap();

        let mut request = crate::test_utils::make_request(Method::POST, "/v1/chat/completions");
        request.headers.insert("X-Model", HeaderValue::from_static("llama-3"));
        request
            .headers
            .insert("x-session-id", HeaderValue::from_static("session-1"));
        let mut context = crate::test_utils::make_filter_context(&request);
        let action = filter.on_request(&mut context).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(context.cluster.as_deref(), Some("provider-a"));

        std::fs::write(&path, versioned_envelope(&serde_json::json!([]))).unwrap();
        let withdrawn = poll_request_until(
            filter.as_ref(),
            "llama-3",
            "session-1",
            |action| matches!(action, FilterAction::Reject(rejection) if rejection.status == 404),
        )
        .await;
        assert!(
            withdrawn.1.is_none(),
            "withdrawn affinity binding must not resurrect the old backend"
        );

        std::fs::write(&path, "{ malformed").unwrap();
        // The watcher waits for the configured 10 ms debounce before parsing
        // the update; allow it to retain the last-known-good snapshot first.
        tokio::time::sleep(Duration::from_millis(300)).await;
        let retained = route_path_model_with_session(filter.as_ref(), "llama-3", "session-1").await;
        assert!(matches!(retained.0, FilterAction::Reject(rejection) if rejection.status == 404));
        assert!(
            retained.1.is_none(),
            "invalid update must retain the empty last-known-good snapshot"
        );

        std::fs::write(&path, versioned_envelope(&candidate)).unwrap();
        let restored = poll_request_until(filter.as_ref(), "llama-3", "session-1", |action| {
            matches!(action, FilterAction::Continue)
        })
        .await;
        assert!(matches!(restored.0, FilterAction::Continue));
        assert_eq!(restored.1.as_deref(), Some("provider-a"));
    }

    #[tokio::test]
    async fn withdrawing_one_model_keeps_other_models_routable() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-overlay.json");
        let candidates = serde_json::json!([
            {"kind": "inference_model", "name": "model-a", "site": "site-a", "cluster": "provider-a", "fresh": true},
            {"kind": "inference_model", "name": "model-b", "site": "site-a", "cluster": "provider-b", "fresh": true}
        ]);
        std::fs::write(&path, versioned_envelope(&candidates)).unwrap();
        let config = serde_json::json!({
            "overlay_file": path.to_string_lossy(),
            "reload": { "enabled": true, "debounce_ms": 10 },
        });
        let filter = IntelligentRouteFilter::from_config(&serde_yaml::to_value(config).unwrap()).unwrap();
        let before = route_path_model(filter.as_ref(), "/v1/chat/completions", "model-a").await;
        assert_eq!(before.1.as_deref(), Some("provider-a"));

        let remaining = serde_json::json!([
            {"kind": "inference_model", "name": "model-b", "site": "site-a", "cluster": "provider-b", "fresh": true}
        ]);
        std::fs::write(&path, versioned_envelope(&remaining)).unwrap();
        let withdrawn = poll_request_until(
            filter.as_ref(),
            "model-a",
            "session-model-a",
            |action| matches!(action, FilterAction::Reject(rejection) if rejection.status == 404),
        )
        .await;
        assert!(withdrawn.1.is_none(), "removed model has no selected backend");
        let retained = route_path_model(filter.as_ref(), "/v1/chat/completions", "model-b").await;
        assert!(matches!(retained.0, FilterAction::Continue));
        assert_eq!(retained.1.as_deref(), Some("provider-b"));
    }

    #[test]
    fn blank_model_header_rejected() {
        let err = parse_err(
            "local_site: site-a\nmodel_header: \"\"\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\n",
        );
        assert!(
            err.to_string().contains("blank") || err.to_string().contains("empty"),
            "blank model_header should be rejected: {err}"
        );
    }

    #[test]
    fn reserved_model_header_rejected() {
        let err = parse_err(
            "local_site: site-a\nmodel_header: x-praxis-foo\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\n",
        );
        assert!(
            err.to_string().contains("reserved"),
            "reserved model_header should be rejected: {err}"
        );
    }

    #[test]
    fn invalid_candidate_rejected() {
        let err = parse_err(
            "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: \"\"\n    site: s\n    cluster: c\n    fresh: true\n",
        );
        assert!(
            err.to_string().contains("blank") || err.to_string().contains("non-blank"),
            "blank candidate name should be rejected: {err}"
        );
    }

    // ---- Model header extraction ----

    #[tokio::test]
    async fn absent_model_header_continues() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let req = crate::test_utils::make_request(Method::POST, "/chat");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "absent model header should continue without routing"
        );
        assert!(ctx.cluster.is_none(), "no cluster should be set");
        assert_no_route_metadata(&ctx);
    }

    // ---- Management-path skip list (praxis-proxy/ai#1039) ----

    /// Build a filter from candidates plus an explicit `skip_paths` YAML block.
    fn make_filter_with_skip(candidates: &[(&str, &str, &str, &str)], skip_paths_yaml: &str) -> Box<dyn HttpFilter> {
        use std::fmt::Write as _;
        let mut yaml = String::from("local_site: site-a\n");
        yaml.push_str(skip_paths_yaml);
        yaml.push_str("candidates:\n");
        for (kind, name, site, cluster) in candidates {
            writeln!(
                yaml,
                "  - kind: {kind}\n    name: {name}\n    site: {site}\n    cluster: {cluster}\n    fresh: true"
            )
            .expect("String write is infallible");
        }
        parse(&yaml).unwrap()
    }

    /// Drive `on_request` for `path` with `X-Model: model` and return the action.
    async fn route_path_model(filter: &dyn HttpFilter, path: &str, model: &str) -> (FilterAction, Option<String>) {
        let mut req = crate::test_utils::make_request(Method::POST, path);
        req.headers.insert("X-Model", HeaderValue::from_str(model).unwrap());
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let action = filter.on_request(&mut ctx).await.unwrap();
        (action, ctx.cluster.as_deref().map(str::to_owned))
    }

    async fn route_path_model_with_session(
        filter: &dyn HttpFilter,
        model: &str,
        session: &str,
    ) -> (FilterAction, Option<String>) {
        let mut req = crate::test_utils::make_request(Method::POST, "/v1/chat/completions");
        req.headers.insert("X-Model", HeaderValue::from_str(model).unwrap());
        req.headers
            .insert("x-session-id", HeaderValue::from_str(session).unwrap());
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let action = filter.on_request(&mut ctx).await.unwrap();
        (action, ctx.cluster.as_deref().map(str::to_owned))
    }

    async fn poll_request_until<F>(
        filter: &dyn HttpFilter,
        model: &str,
        session: &str,
        predicate: F,
    ) -> (FilterAction, Option<String>)
    where
        F: Fn(&FilterAction) -> bool,
    {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let result = route_path_model_with_session(filter, model, session).await;
            if predicate(&result.0) {
                return result;
            }
            assert!(Instant::now() < deadline, "overlay did not converge before timeout");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    #[tokio::test]
    async fn management_path_skips_unknown_model_instead_of_failing_closed() {
        // Default skip_paths include /v1/models. An unknown model on that path
        // must NOT fail closed (404); it bypasses model resolution.
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let (action, cluster) = route_path_model(f.as_ref(), "/v1/models", "gpt-4o-not-configured").await;
        assert!(
            matches!(action, FilterAction::Continue),
            "management path must skip model resolution, got {action:?}"
        );
        assert!(
            cluster.is_none(),
            "skip must leave the cluster unset for a downstream router"
        );
    }

    #[tokio::test]
    async fn management_path_skips_even_a_matching_model() {
        // Even a model that WOULD match a candidate must not steer a management
        // path; the skip happens before any lookup.
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let (action, cluster) = route_path_model(f.as_ref(), "/v1/api-keys", "llama").await;
        assert!(matches!(action, FilterAction::Continue), "got {action:?}");
        assert!(
            cluster.is_none(),
            "management path must not be routed to a matching cluster"
        );
    }

    #[tokio::test]
    async fn management_prefix_matches_subpaths_on_segment_boundary() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let (action, _) = route_path_model(f.as_ref(), "/v1/models/gpt-4", "unknown").await;
        assert!(
            matches!(action, FilterAction::Continue),
            "a sub-path under a skip prefix must skip, got {action:?}"
        );
    }

    #[tokio::test]
    async fn skip_prefix_does_not_match_across_a_non_boundary() {
        // "/v1/models-beta" shares a textual prefix with "/v1/models" but is a
        // different segment: it must still be resolved (and fail closed here).
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let (action, _) = route_path_model(f.as_ref(), "/v1/models-beta", "unknown").await;
        assert!(
            matches!(action, FilterAction::Reject(_)),
            "non-boundary prefix overlap must not skip, got {action:?}"
        );
    }

    #[tokio::test]
    async fn inference_path_still_fails_closed_on_unknown_model() {
        // The skip is path-scoped: a real inference path with an unknown model
        // must still fail closed.
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let (action, _) = route_path_model(f.as_ref(), "/v1/chat/completions", "unknown").await;
        assert!(
            matches!(action, FilterAction::Reject(_)),
            "unknown model on an inference path must fail closed, got {action:?}"
        );
    }

    #[tokio::test]
    async fn empty_skip_paths_disables_skipping() {
        let f = make_filter_with_skip(&[("inference_model", "llama", "site-a", "inf")], "skip_paths: []\n");
        let (action, _) = route_path_model(f.as_ref(), "/v1/models", "unknown").await;
        assert!(
            matches!(action, FilterAction::Reject(_)),
            "with skipping disabled, /v1/models resolves and fails closed, got {action:?}"
        );
    }

    #[tokio::test]
    async fn custom_skip_paths_override_defaults() {
        let f = make_filter_with_skip(
            &[("inference_model", "llama", "site-a", "inf")],
            "skip_paths:\n  - /healthz\n",
        );
        // Default /v1/models is no longer skipped.
        let (models, _) = route_path_model(f.as_ref(), "/v1/models", "unknown").await;
        assert!(
            matches!(models, FilterAction::Reject(_)),
            "overridden defaults must not skip, got {models:?}"
        );
        // The configured /healthz is.
        let (health, _) = route_path_model(f.as_ref(), "/healthz", "unknown").await;
        assert!(
            matches!(health, FilterAction::Continue),
            "configured skip path must skip, got {health:?}"
        );
    }

    #[tokio::test]
    async fn management_cluster_routes_skipped_path_to_itself() {
        // With a management_cluster set, a skipped path is pointed straight at
        // it so load_balancer can serve it — no downstream router needed.
        let f = parse(
            "local_site: site-a\nmanagement_cluster: management-api\nskip_paths:\n  - /v1/models\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf\n    fresh: true\n",
        )
        .unwrap();
        let (action, cluster) = route_path_model(f.as_ref(), "/v1/models", "gpt-4o-not-configured").await;
        assert!(matches!(action, FilterAction::Continue), "got {action:?}");
        assert_eq!(
            cluster.as_deref(),
            Some("management-api"),
            "skipped path must be routed to the management cluster"
        );
    }

    #[tokio::test]
    async fn without_an_upstream_binding_a_management_path_publishes_no_decision() {
        let filter = parse(
            "local_site: site-a\nmanagement_cluster: management-api\nskip_paths: [/v1/models]\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf\n",
        )
        .unwrap();
        let request = crate::test_utils::make_request(Method::GET, "/v1/models");
        let mut ctx = crate::test_utils::make_filter_context(&request);

        let _action = filter.on_request(&mut ctx).await.unwrap();

        assert_eq!(ctx.cluster.as_deref(), Some("management-api"));
        assert_eq!(ctx.route_decision(), None);
    }

    #[tokio::test]
    async fn the_published_decision_matches_the_legacy_keys() {
        let filter = parse(
            "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: keyed\n    credential:\n      strategy: apikey\n      secretRef: { name: provider-token, namespace: grid-system, key: token }\n  - kind: inference_model\n    name: granite\n    site: site-a\n    cluster: keyless\n",
        )
        .unwrap();
        for model in ["llama", "granite"] {
            let mut request = crate::test_utils::make_request(Method::POST, "/chat");
            request.headers.insert("X-Model", HeaderValue::from_static(model));
            let mut ctx = crate::test_utils::make_filter_context(&request);

            let _action = filter.on_request(&mut ctx).await.unwrap();

            let decision = ctx.route_decision().expect("a decision").clone();
            assert_eq!(decision.router(), "intelligent_route");
            assert_eq!(
                Some(decision.cluster()),
                ctx.filter_metadata.get(ROUTE_CLUSTER),
                "{model}"
            );
            assert_eq!(Some(decision.cluster()), ctx.cluster.as_deref(), "{model}");
            assert_eq!(
                Some(decision.candidate()),
                ctx.filter_metadata.get(ROUTE_STABLE_ID),
                "{model}"
            );
            crate::test_utils::assert_decision_matches_legacy_credential(&ctx);
        }
    }

    #[tokio::test]
    async fn management_cluster_does_not_capture_inference_paths() {
        // The management cluster only applies to skipped paths; a real
        // inference request still resolves to its model's cluster.
        let f = parse(
            "local_site: site-a\nmanagement_cluster: management-api\nskip_paths:\n  - /v1/models\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf\n    fresh: true\n",
        )
        .unwrap();
        let (action, cluster) = route_path_model(f.as_ref(), "/v1/chat/completions", "llama").await;
        assert!(matches!(action, FilterAction::Continue), "got {action:?}");
        assert_eq!(
            cluster.as_deref(),
            Some("inf"),
            "inference path must resolve to the model's cluster, not the management cluster"
        );
    }

    #[tokio::test]
    async fn management_cluster_preserves_cluster_set_by_earlier_filter() {
        // A cluster chosen by a filter before intelligent_route wins even on a
        // management path: try_management_skip must not overwrite it, matching
        // the non-management preserve path. See praxis-proxy/ai#1180 review.
        let f = parse(
            "local_site: site-a\nmanagement_cluster: management-api\nskip_paths:\n  - /v1/models\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf\n    fresh: true\n",
        )
        .unwrap();
        let req = crate::test_utils::make_request(Method::POST, "/v1/models");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.cluster = Some(Arc::from("pre-set-cluster"));

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue), "got {action:?}");
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("pre-set-cluster"),
            "management skip must not overwrite a cluster set by an earlier filter"
        );
    }

    #[test]
    fn management_cluster_requires_skip_paths() {
        let err = parse_err(
            "local_site: site-a\nmanagement_cluster: management-api\nskip_paths: []\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\n",
        );
        assert!(
            err.to_string()
                .contains("management_cluster requires a non-empty skip_paths"),
            "got: {err}"
        );
    }

    #[test]
    fn management_cluster_blank_name_rejected() {
        let err = parse_err(
            "local_site: site-a\nmanagement_cluster: \"\"\nskip_paths:\n  - /v1/models\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\n",
        );
        assert!(err.to_string().contains("management_cluster"), "got: {err}");
    }

    #[test]
    fn skip_paths_without_leading_slash_rejected() {
        let err = parse_err(
            "local_site: site-a\nskip_paths:\n  - v1/models\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\n",
        );
        assert!(err.to_string().contains("must start with '/'"), "got: {err}");
    }

    #[test]
    fn skip_paths_with_whitespace_rejected() {
        let err = parse_err(
            "local_site: site-a\nskip_paths:\n  - \"/v1/mo dels\"\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\n",
        );
        assert!(err.to_string().contains("whitespace"), "got: {err}");
    }

    #[tokio::test]
    async fn blank_model_header_rejects() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static(""));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 400),
            "blank model header should reject 400"
        );
        assert_no_route_metadata(&ctx);
    }

    #[tokio::test]
    async fn oversized_model_header_rejects_no_metadata() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        let big = "a".repeat(MAX_HEADER_VALUE_LEN + 1);
        req.headers.insert("X-Model", HeaderValue::from_str(&big).unwrap());
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 400),
            "oversized model header should reject 400"
        );
        assert_no_route_metadata(&ctx);
    }

    #[tokio::test]
    async fn invalid_utf8_model_header_rejects_no_metadata() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers
            .insert("X-Model", HeaderValue::from_bytes(b"\xff\xfe").unwrap());
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 400),
            "non-UTF-8 model header should reject 400"
        );
        assert_no_route_metadata(&ctx);
    }

    // ---- Candidate selection ----

    #[tokio::test]
    async fn unknown_model_rejects_404() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("unknown-model"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 404),
            "unknown model should reject 404"
        );
        assert_no_route_metadata(&ctx);
    }

    #[tokio::test]
    async fn local_inference_sets_cluster() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "local-inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(ctx.cluster.as_deref(), Some("local-inf"), "cluster should be set");
    }

    #[tokio::test]
    async fn remote_inference_sets_gateway_cluster() {
        let f = make_filter(&[("inference_model", "llama", "site-b", "remote-gw")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(ctx.cluster.as_deref(), Some("remote-gw"));
    }

    // ---- MCP tool routing ----

    #[tokio::test]
    async fn mcp_tools_call_routes_to_matching_tool() {
        let f = make_filter(&[
            ("mcp_tool", "weather", "site-c", "grid-site-c"),
            ("inference_model", "llama", "site-a", "local-inf"),
        ]);
        let req = crate::test_utils::make_request(Method::POST, "/mcp");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.record_ai_metadata("mcp.method", "tools/call");
        ctx.record_ai_metadata("mcp.name", "weather");

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue), "valid MCP tool should route");
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("grid-site-c"),
            "cluster should be mcp_tool cluster"
        );
        assert_eq!(ctx.filter_metadata.get("intelligent_route.kind"), Some("mcp_tool"));
        assert_eq!(ctx.filter_metadata.get("intelligent_route.name"), Some("weather"));
    }

    #[tokio::test]
    async fn mcp_tools_call_beats_model_header() {
        let f = make_filter(&[
            ("mcp_tool", "weather", "site-c", "mcp-cluster"),
            ("inference_model", "llama", "site-a", "inf-cluster"),
        ]);
        let mut req = crate::test_utils::make_request(Method::POST, "/mcp");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.record_ai_metadata("mcp.method", "tools/call");
        ctx.record_ai_metadata("mcp.name", "weather");

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("mcp-cluster"),
            "MCP metadata must win over model header"
        );
    }

    #[tokio::test]
    async fn mcp_non_tools_call_skips_even_with_model_header() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf-cluster")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/mcp");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.record_ai_metadata("mcp.method", "initialize");

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Continue),
            "non-tools/call MCP method must skip without routing"
        );
        assert!(ctx.cluster.is_none(), "no cluster should be set for non-tools/call");
        assert_no_route_metadata(&ctx);
    }

    #[tokio::test]
    async fn mcp_tools_call_missing_name_rejects_400() {
        let f = make_filter(&[("mcp_tool", "weather", "site-c", "c")]);
        let req = crate::test_utils::make_request(Method::POST, "/mcp");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.record_ai_metadata("mcp.method", "tools/call");
        // mcp.name not set

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 400),
            "missing mcp.name must reject 400"
        );
        assert_no_route_metadata(&ctx);
    }

    #[tokio::test]
    async fn mcp_tools_call_blank_name_rejects_400() {
        let f = make_filter(&[("mcp_tool", "weather", "site-c", "c")]);
        let req = crate::test_utils::make_request(Method::POST, "/mcp");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.record_ai_metadata("mcp.method", "tools/call");
        ctx.record_ai_metadata("mcp.name", "");

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 400),
            "blank mcp.name must reject 400"
        );
        assert_no_route_metadata(&ctx);
    }

    #[tokio::test]
    async fn unknown_mcp_tool_rejects_404() {
        let f = make_filter(&[("mcp_tool", "weather", "site-c", "c")]);
        let req = crate::test_utils::make_request(Method::POST, "/mcp");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.record_ai_metadata("mcp.method", "tools/call");
        ctx.record_ai_metadata("mcp.name", "unknown-tool");

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 404),
            "unknown mcp_tool must reject 404"
        );
        assert_no_route_metadata(&ctx);
    }

    #[tokio::test]
    async fn inference_candidate_not_matched_by_mcp_lookup() {
        // Only inference_model candidates configured; MCP tools/call should not match them.
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let req = crate::test_utils::make_request(Method::POST, "/mcp");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.record_ai_metadata("mcp.method", "tools/call");
        ctx.record_ai_metadata("mcp.name", "llama");

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 404),
            "inference_model candidates must not match MCP lookup"
        );
    }

    #[tokio::test]
    async fn mcp_tool_uses_configured_order() {
        let f = make_filter_with_fresh(&[
            ("mcp_tool", "weather", "site-b", "remote-mcp", true),
            ("mcp_tool", "weather", "site-a", "local-mcp", true),
        ]);
        let req = crate::test_utils::make_request(Method::POST, "/mcp");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.record_ai_metadata("mcp.method", "tools/call");
        ctx.record_ai_metadata("mcp.name", "weather");

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("remote-mcp"),
            "first matching MCP tool candidate should win"
        );
    }

    // ---- Cluster preservation ----

    #[tokio::test]
    async fn preserves_existing_cluster() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.cluster = Some(Arc::from("pre-set-cluster"));

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("pre-set-cluster"),
            "pre-set cluster should be preserved"
        );
        assert_no_route_metadata(&ctx);
    }

    // ---- Ordered selection ----

    #[tokio::test]
    async fn configured_order_beats_locality() {
        let f = make_filter(&[
            ("inference_model", "llama", "site-b", "remote-inf"),
            ("inference_model", "llama", "site-a", "local-inf"),
        ]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("remote-inf"),
            "first configured candidate must win; intelligent_route does not recompute locality"
        );
    }

    #[tokio::test]
    async fn configured_order_selects_first_matching_candidate() {
        let f = make_filter(&[
            ("inference_model", "llama", "site-b", "first-remote"),
            ("inference_model", "llama", "site-c", "second-remote"),
        ]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("first-remote"),
            "first configured candidate wins"
        );
    }

    #[tokio::test]
    async fn configured_order_preserves_stale_candidate_position() {
        let f = make_filter_with_fresh(&[
            ("inference_model", "llama", "site-b", "stale-remote", false),
            ("inference_model", "llama", "site-c", "fresh-remote", true),
        ]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("stale-remote"),
            "freshness must not reorder candidates; the source owns overlay ordering"
        );
    }

    #[tokio::test]
    async fn configured_order_beats_freshness_and_locality() {
        let f = make_filter_with_fresh(&[
            ("inference_model", "llama", "site-a", "stale-local", false),
            ("inference_model", "llama", "site-b", "fresh-remote", true),
        ]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("stale-local"),
            "intelligent_route must preserve overlay/config order after admission filtering"
        );
    }

    #[tokio::test]
    async fn configured_order_beats_stale_locality() {
        let f = make_filter_with_fresh(&[
            ("inference_model", "llama", "site-b", "stale-remote", false),
            ("inference_model", "llama", "site-a", "stale-local", false),
        ]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("stale-remote"),
            "locality must not reorder candidates"
        );
    }

    // ---- Route metadata ----

    #[tokio::test]
    async fn route_metadata_reflects_ordered_winner() {
        let f = make_filter(&[
            ("inference_model", "llama", "site-b", "remote-inf"),
            ("inference_model", "llama", "site-a", "local-inf"),
        ]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.filter_metadata.get("intelligent_route.cluster"), Some("remote-inf"));
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.kind"),
            Some("inference_model")
        );
        assert_eq!(ctx.filter_metadata.get("intelligent_route.name"), Some("llama"));
        assert_eq!(ctx.filter_metadata.get("intelligent_route.site"), Some("site-b"));
        assert_eq!(ctx.filter_metadata.get("intelligent_route.local_site"), Some("site-a"));
    }

    #[tokio::test]
    async fn local_route_writes_metadata() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "local-inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.filter_metadata.get("intelligent_route.cluster"), Some("local-inf"));
        assert_eq!(ctx.filter_metadata.get("intelligent_route.local_site"), Some("site-a"));
    }

    #[tokio::test]
    async fn remote_route_writes_metadata() {
        let f = make_filter(&[("inference_model", "llama", "site-b", "remote-gw")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.filter_metadata.get("intelligent_route.cluster"), Some("remote-gw"));
        assert_eq!(ctx.filter_metadata.get("intelligent_route.site"), Some("site-b"));
    }

    #[tokio::test]
    async fn unknown_model_writes_no_metadata() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("unknown"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_no_route_metadata(&ctx);
    }

    #[tokio::test]
    async fn blank_model_writes_no_metadata() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static(""));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_no_route_metadata(&ctx);
    }

    #[tokio::test]
    async fn missing_header_writes_no_metadata() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let req = crate::test_utils::make_request(Method::POST, "/chat");
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_no_route_metadata(&ctx);
    }

    #[tokio::test]
    async fn preserved_cluster_writes_no_metadata() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let req = crate::test_utils::make_request(Method::POST, "/chat");
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.cluster = Some(Arc::from("pre-set"));

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert!(
            ctx.filter_metadata.get("intelligent_route.kind").is_none(),
            "preserved cluster path should not write route metadata"
        );
    }

    // ---- Overlay config validation ----

    #[test]
    fn from_config_overlay_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-config.json");
        std::fs::write(
            &path,
            r#"{"local_site":"site-a","candidates":[{"kind":"inference_model","name":"llama","site":"site-a","cluster":"local","fresh":true}]}"#,
        )
        .unwrap();
        let yaml = format!("overlay_file: {}\nreload:\n  enabled: false\n", path.display());
        assert!(parse(&yaml).is_ok(), "overlay_file config should parse");
    }

    #[test]
    fn a_startup_overlay_with_an_unusable_secret_name_fails_the_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-config.json");
        let overlay = |name: &str| {
            format!(
                r#"{{"local_site":"a","candidates":[{{"kind":"inference_model","name":"m","site":"s","cluster":"c","credential":{{"strategy":"bearer_token","secretRef":{{"name":"{name}","namespace":"n","key":"k"}}}}}}]}}"#
            )
        };
        let yaml = format!("overlay_file: {}\nreload:\n  enabled: false\n", path.display());

        std::fs::write(&path, overlay("openai-provider")).unwrap();
        assert!(parse(&yaml).is_ok(), "a Kubernetes name loads");

        std::fs::write(&path, overlay("OpenAI_Provider")).unwrap();
        let err = parse_err(&yaml);
        assert!(err.to_string().contains("secretRef"), "{err}");
    }

    #[test]
    fn from_config_overlay_file_missing() {
        let yaml = "overlay_file: /nonexistent/routing-config.json\nreload:\n  enabled: false\n";
        let err = parse_err(yaml);
        assert!(
            err.to_string().contains("failed to read"),
            "missing overlay file should error: {err}"
        );
    }

    #[test]
    fn from_config_both_candidates_and_overlay() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-config.json");
        std::fs::write(
            &path,
            r#"{"local_site":"a","candidates":[{"kind":"inference_model","name":"m","site":"s","cluster":"c","fresh":true}]}"#,
        )
        .unwrap();
        let yaml = format!(
            "overlay_file: {}\nlocal_site: site-a\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\n",
            path.display()
        );
        let err = parse_err(&yaml);
        assert!(
            err.to_string().contains("cannot set both"),
            "both overlay_file and candidates should be rejected: {err}"
        );
    }

    #[test]
    fn from_config_neither_candidates_nor_overlay() {
        let yaml = "model_header: X-Model\n";
        let err = parse_err(yaml);
        assert!(
            err.to_string().contains("either overlay_file or candidates"),
            "neither source should be rejected: {err}"
        );
    }

    #[test]
    fn from_config_static_backwards_compat() {
        let yaml = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf\n    fresh: true\n";
        assert!(parse(yaml).is_ok(), "existing static config should still work");
    }

    #[tokio::test]
    async fn on_request_after_snapshot_swap() {
        let shared = Arc::new(ArcSwap::from_pointee(make_snapshot("cluster-v1")));
        let filter = IntelligentRouteFilter {
            model_header: HeaderName::from_static("x-model"),
            _reload_handle: None,
            skip_paths: Vec::new(),
            management_decision: None,
            publisher: RouteDecisionPublisher::new(),
            provider_hop_clusters: BTreeSet::new(),
            session_affinity: None,
            snapshot: Arc::clone(&shared),
            reported_clusters: Vec::new(),
            snapshot_gauge: Arc::new(metrics::SnapshotOwner::new()),
        };

        assert_eq!(route_model(&filter, "llama").await.as_deref(), Some("cluster-v1"));

        shared.store(Arc::new(make_snapshot("cluster-v2")));

        assert_eq!(route_model(&filter, "llama").await.as_deref(), Some("cluster-v2"));
    }

    #[test]
    fn reload_config_defaults() {
        let cfg: ReloadConfig = serde_yaml::from_str("{}").unwrap();
        assert!(cfg.enabled, "default enabled should be true");
        assert_eq!(cfg.debounce_ms, overlay::DEFAULT_DEBOUNCE_MS, "default debounce_ms");
    }

    #[test]
    fn reload_config_custom_debounce() {
        let cfg: ReloadConfig = serde_yaml::from_str("debounce_ms: 1000\n").unwrap();
        assert_eq!(cfg.debounce_ms, 1000);
    }

    #[test]
    fn reload_disabled_no_watcher() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-config.json");
        std::fs::write(
            &path,
            r#"{"local_site":"site-a","candidates":[{"kind":"inference_model","name":"m","site":"s","cluster":"c","fresh":true}]}"#,
        )
        .unwrap();
        let yaml = format!("overlay_file: {}\nreload:\n  enabled: false\n", path.display());
        let _filter = parse(&yaml).unwrap();
    }

    // ---- Static/dynamic config matrix (item 6) ----

    #[test]
    fn reload_block_with_static_candidates_rejected() {
        let yaml = "local_site: site-a\nreload:\n  enabled: true\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\n";
        let err = parse_err(yaml);
        assert!(
            err.to_string()
                .contains("reload block is not valid with static candidates"),
            "reload block with static candidates should be rejected: {err}"
        );
    }

    #[test]
    fn reload_block_disabled_with_static_candidates_rejected() {
        let yaml = "local_site: site-a\nreload:\n  enabled: false\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\n";
        let err = parse_err(yaml);
        assert!(
            err.to_string()
                .contains("reload block is not valid with static candidates"),
            "reload block with static candidates should be rejected even if enabled=false: {err}"
        );
    }

    #[test]
    fn overlay_without_reload_block_uses_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-config.json");
        std::fs::write(
            &path,
            r#"{"local_site":"a","candidates":[{"kind":"inference_model","name":"m","site":"s","cluster":"c","fresh":true}]}"#,
        )
        .unwrap();
        let yaml = format!("overlay_file: {}\n", path.display());
        assert!(parse(&yaml).is_ok(), "overlay without reload block should use defaults");
    }

    #[test]
    fn overlay_with_reload_enabled_false() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-config.json");
        std::fs::write(
            &path,
            r#"{"local_site":"a","candidates":[{"kind":"inference_model","name":"m","site":"s","cluster":"c","fresh":true}]}"#,
        )
        .unwrap();
        let yaml = format!("overlay_file: {}\nreload:\n  enabled: false\n", path.display());
        assert!(parse(&yaml).is_ok(), "overlay with reload disabled should work");
    }

    #[test]
    fn overlay_with_reload_enabled_true() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-config.json");
        std::fs::write(
            &path,
            r#"{"local_site":"a","candidates":[{"kind":"inference_model","name":"m","site":"s","cluster":"c","fresh":true}]}"#,
        )
        .unwrap();
        let yaml = format!(
            "overlay_file: {}\nreload:\n  enabled: true\n  debounce_ms: 100\n",
            path.display()
        );
        assert!(parse(&yaml).is_ok(), "overlay with reload enabled should work");
    }

    #[test]
    fn static_candidates_no_reload_block() {
        let yaml = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\n";
        assert!(
            parse(yaml).is_ok(),
            "static candidates without reload block should work"
        );
    }

    #[test]
    fn overlay_with_custom_debounce() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-config.json");
        std::fs::write(
            &path,
            r#"{"local_site":"a","candidates":[{"kind":"inference_model","name":"m","site":"s","cluster":"c","fresh":true}]}"#,
        )
        .unwrap();
        let yaml = format!(
            "overlay_file: {}\nreload:\n  enabled: false\n  debounce_ms: 2000\n",
            path.display()
        );
        assert!(parse(&yaml).is_ok(), "overlay with custom debounce should work");
    }

    #[test]
    fn neither_source_no_reload_rejected() {
        let yaml = "model_header: X-Model\nreload:\n  enabled: true\n";
        let err = parse_err(yaml);
        assert!(
            err.to_string().contains("either overlay_file or candidates"),
            "no source + reload should still be rejected: {err}"
        );
    }

    // ---- Selection contract (item 7) ----

    #[tokio::test]
    async fn reorder_after_reload_changes_selection() {
        let shared = Arc::new(ArcSwap::from_pointee(make_two_candidate_snapshot(
            "cluster-a",
            "site-b",
            "cluster-b",
            "site-a",
        )));
        let filter = IntelligentRouteFilter {
            model_header: HeaderName::from_static("x-model"),
            _reload_handle: None,
            skip_paths: Vec::new(),
            management_decision: None,
            publisher: RouteDecisionPublisher::new(),
            provider_hop_clusters: BTreeSet::new(),
            session_affinity: None,
            snapshot: Arc::clone(&shared),
            reported_clusters: Vec::new(),
            snapshot_gauge: Arc::new(metrics::SnapshotOwner::new()),
        };
        assert_eq!(route_model(&filter, "llama").await.as_deref(), Some("cluster-a"));

        shared.store(Arc::new(make_two_candidate_snapshot(
            "cluster-c",
            "site-c",
            "cluster-a",
            "site-a",
        )));
        assert_eq!(route_model(&filter, "llama").await.as_deref(), Some("cluster-c"));
    }

    #[tokio::test]
    async fn stale_first_preserved_when_source_orders_it_first() {
        let f = make_filter_with_fresh(&[
            ("inference_model", "llama", "site-a", "stale-local", false),
            ("inference_model", "llama", "site-b", "fresh-remote", true),
        ]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("stale-local"),
            "intelligent_route must preserve input order; the source is responsible for freshness ordering"
        );
    }

    // ---- Overlay bounded read at startup (item 3) ----

    #[test]
    fn from_config_overlay_oversized() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-config.json");
        let content = vec![b'x'; (overlay::MAX_OVERLAY_SIZE + 1) as usize];
        std::fs::write(&path, &content).unwrap();
        let yaml = format!("overlay_file: {}\nreload:\n  enabled: false\n", path.display());
        let err = parse_err(&yaml);
        assert!(
            err.to_string().contains("exceeds"),
            "oversized overlay at startup should be rejected: {err}"
        );
    }

    // ---- Admission filtering ----

    #[tokio::test]
    async fn excluded_always_skipped() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-a"), ("none", "c-b")]);
        let filter = make_affinity_filter(Arc::new(ArcSwap::from_pointee(snap)), None);
        assert_eq!(route_model(&filter, "llama").await.as_deref(), Some("c-a"));
    }

    #[tokio::test]
    async fn new_session_skips_existing_only() {
        let snap = make_overlay_snapshot(&[("existing_only", "c-a"), ("new_and_existing", "c-b")]);
        let filter = make_affinity_filter(Arc::new(ArcSwap::from_pointee(snap)), Some(make_test_affinity()));
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers.insert("x-session-id", HeaderValue::from_static("new-key"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("c-b"),
            "new session must skip existing_only"
        );
    }

    #[tokio::test]
    async fn affinity_disabled_skips_existing_only() {
        let snap = make_overlay_snapshot(&[("existing_only", "c-a"), ("new_and_existing", "c-b")]);
        let filter = make_affinity_filter(Arc::new(ArcSwap::from_pointee(snap)), None);
        assert_eq!(
            route_model(&filter, "llama").await.as_deref(),
            Some("c-b"),
            "without affinity every request is a new request and must skip existing_only"
        );
    }

    #[tokio::test]
    async fn no_session_key_skips_existing_only() {
        let snap = make_overlay_snapshot(&[("existing_only", "c-a"), ("new_and_existing", "c-b")]);
        let filter = make_affinity_filter(Arc::new(ArcSwap::from_pointee(snap)), Some(make_test_affinity()));
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("c-b"),
            "affinity-enabled request without a key must skip existing_only"
        );
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.bound"),
            Some("false")
        );
    }

    #[tokio::test]
    async fn existing_session_can_use_existing_only() {
        let snap = make_overlay_snapshot(&[("existing_only", "c-drain"), ("new_and_existing", "c-new")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = make_test_affinity();
        affinity.bindings.insert(
            "returning-user".to_owned(),
            Binding {
                expires: Instant::now() + Duration::from_secs(300),
                kind: CapabilityKind::InferenceModel,
                name: Arc::from("llama"),
                stable_id: Arc::from("inference_model/llama/s/c-drain"),
            },
        );
        let filter = make_affinity_filter(shared, Some(affinity));
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers
            .insert("x-session-id", HeaderValue::from_static("returning-user"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("c-drain"),
            "existing session reuses bound candidate"
        );
        assert_eq!(ctx.filter_metadata.get("intelligent_route.session.bound"), Some("true"));
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.reused"),
            Some("true")
        );
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.failover"),
            Some("false")
        );
    }

    #[tokio::test]
    async fn failover_skips_existing_only_candidate() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-old")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = make_test_affinity();
        affinity.bindings.insert(
            "sess-1".to_owned(),
            Binding {
                expires: Instant::now() + Duration::from_secs(300),
                kind: CapabilityKind::InferenceModel,
                name: Arc::from("llama"),
                stable_id: Arc::from("inference_model/llama/s/c-old"),
            },
        );
        let filter = make_affinity_filter(Arc::clone(&shared), Some(affinity));

        let snap_v2 = make_overlay_snapshot(&[("existing_only", "c-drain"), ("new_and_existing", "c-new")]);
        shared.store(Arc::new(snap_v2));

        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers.insert("x-session-id", HeaderValue::from_static("sess-1"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("c-new"),
            "failover must choose a new_and_existing candidate, not another existing_only candidate"
        );
        assert_eq!(ctx.filter_metadata.get("intelligent_route.session.bound"), Some("true"));
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.reused"),
            Some("false")
        );
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.failover"),
            Some("true")
        );
    }

    #[tokio::test]
    async fn no_new_and_existing_returns_404() {
        let snap = make_overlay_snapshot(&[("existing_only", "c-a"), ("none", "c-b")]);
        let filter = make_affinity_filter(Arc::new(ArcSwap::from_pointee(snap)), Some(make_test_affinity()));
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers
            .insert("x-session-id", HeaderValue::from_static("brand-new"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            matches!(action, FilterAction::Reject(r) if r.status == 404),
            "new session with only existing_only/excluded must get 404"
        );
    }

    // ---- Session affinity ----

    #[tokio::test]
    async fn first_request_creates_binding() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-a")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = make_test_affinity();
        let filter = make_affinity_filter(Arc::clone(&shared), Some(affinity));
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers.insert("x-session-id", HeaderValue::from_static("sess-1"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.cluster.as_deref(), Some("c-a"));
        assert_eq!(ctx.filter_metadata.get("intelligent_route.session.bound"), Some("true"));
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.reused"),
            Some("false")
        );
        assert!(
            filter
                .session_affinity
                .as_ref()
                .unwrap()
                .bindings
                .contains_key("sess-1"),
            "binding should be created"
        );
    }

    #[tokio::test]
    async fn second_request_reuses_stable_id() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-a"), ("new_and_existing", "c-b")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = make_test_affinity();
        affinity.bindings.insert(
            "sess-1".to_owned(),
            Binding {
                expires: Instant::now() + Duration::from_secs(300),
                kind: CapabilityKind::InferenceModel,
                name: Arc::from("llama"),
                stable_id: Arc::from("inference_model/llama/s/c-a"),
            },
        );
        let filter = make_affinity_filter(shared, Some(affinity));
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers.insert("x-session-id", HeaderValue::from_static("sess-1"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.cluster.as_deref(), Some("c-a"));
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.reused"),
            Some("true")
        );
    }

    #[tokio::test]
    async fn different_session_key_independent() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-a")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = make_test_affinity();
        let filter = make_affinity_filter(shared, Some(affinity));

        for key in &["sess-a", "sess-b"] {
            let mut req = crate::test_utils::make_request(Method::POST, "/chat");
            req.headers.insert("X-Model", HeaderValue::from_static("llama"));
            req.headers.insert("x-session-id", HeaderValue::from_str(key).unwrap());
            let mut ctx = crate::test_utils::make_filter_context(&req);
            let _unused = filter.on_request(&mut ctx).await.unwrap();
        }
        let aff = filter.session_affinity.as_ref().unwrap();
        assert!(aff.bindings.contains_key("sess-a"), "sess-a should be bound");
        assert!(aff.bindings.contains_key("sess-b"), "sess-b should be bound");
    }

    #[tokio::test]
    async fn expired_binding_treated_as_new() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-a")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = make_test_affinity();
        affinity.bindings.insert(
            "expired-sess".to_owned(),
            Binding {
                expires: Instant::now() - Duration::from_secs(1),
                kind: CapabilityKind::InferenceModel,
                name: Arc::from("llama"),
                stable_id: Arc::from("old-id"),
            },
        );
        let filter = make_affinity_filter(shared, Some(affinity));
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers
            .insert("x-session-id", HeaderValue::from_static("expired-sess"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.cluster.as_deref(), Some("c-a"));
        assert_eq!(ctx.filter_metadata.get("intelligent_route.session.bound"), Some("true"));
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.reused"),
            Some("false")
        );
    }

    #[tokio::test]
    async fn binding_survives_reload_with_same_stable_id() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-a")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = make_test_affinity();
        let filter = make_affinity_filter(Arc::clone(&shared), Some(affinity));

        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers.insert("x-session-id", HeaderValue::from_static("sticky"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.cluster.as_deref(), Some("c-a"));

        let snap_v2 = make_overlay_snapshot(&[("new_and_existing", "c-a")]);
        shared.store(Arc::new(snap_v2));

        let mut req2 = crate::test_utils::make_request(Method::POST, "/chat");
        req2.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req2.headers.insert("x-session-id", HeaderValue::from_static("sticky"));
        let mut ctx2 = crate::test_utils::make_filter_context(&req2);
        let _unused = filter.on_request(&mut ctx2).await.unwrap();
        assert_eq!(ctx2.cluster.as_deref(), Some("c-a"));
        assert_eq!(
            ctx2.filter_metadata.get("intelligent_route.session.reused"),
            Some("true")
        );
    }

    #[tokio::test]
    async fn missing_candidate_after_reload_fails_over() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-a"), ("new_and_existing", "c-b")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = make_test_affinity();
        affinity.bindings.insert(
            "sess-1".to_owned(),
            Binding {
                expires: Instant::now() + Duration::from_secs(300),
                kind: CapabilityKind::InferenceModel,
                name: Arc::from("llama"),
                stable_id: Arc::from("inference_model/llama/s/c-a"),
            },
        );
        let filter = make_affinity_filter(Arc::clone(&shared), Some(affinity));

        let snap_v2 = make_overlay_snapshot(&[("new_and_existing", "c-b")]);
        shared.store(Arc::new(snap_v2));

        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers.insert("x-session-id", HeaderValue::from_static("sess-1"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("c-b"),
            "should fail over to remaining candidate"
        );
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.reused"),
            Some("false")
        );
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.failover"),
            Some("true")
        );
    }

    #[tokio::test]
    async fn no_session_key_no_binding() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-a")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = make_test_affinity();
        let filter = make_affinity_filter(shared, Some(affinity));
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.cluster.as_deref(), Some("c-a"));
        assert!(
            filter.session_affinity.as_ref().unwrap().bindings.is_empty(),
            "no session key means no binding stored"
        );
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.bound"),
            Some("false")
        );
    }

    #[tokio::test]
    async fn capacity_limit_does_not_grow_unbounded() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-a")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = make_test_affinity();
        for i in 0..MAX_BINDINGS {
            affinity.bindings.insert(
                format!("fill-{i}"),
                Binding {
                    expires: Instant::now() + Duration::from_secs(3600),
                    kind: CapabilityKind::InferenceModel,
                    name: Arc::from("llama"),
                    stable_id: Arc::from("x"),
                },
            );
        }
        let filter = make_affinity_filter(shared, Some(affinity));
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers.insert("x-session-id", HeaderValue::from_static("overflow"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(
            ctx.cluster.as_deref(),
            Some("c-a"),
            "routing should succeed even at capacity"
        );
        let aff = filter.session_affinity.as_ref().unwrap();
        assert!(aff.bindings.len() <= MAX_BINDINGS, "bindings must not exceed capacity");
    }

    // ---- Session affinity config validation ----

    #[test]
    fn session_affinity_default_disabled() {
        let yaml = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\nsession_affinity:\n  enabled: false\n";
        assert!(parse(yaml).is_ok(), "disabled session_affinity should parse");
    }

    #[test]
    fn session_affinity_enabled_requires_source() {
        let yaml = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\nsession_affinity:\n  enabled: true\n  store: local\n";
        let err = parse_err(yaml);
        assert!(
            err.to_string().contains("requires at least one"),
            "enabled without source should be rejected: {err}"
        );
    }

    #[test]
    fn session_affinity_enabled_requires_store() {
        let yaml = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\nsession_affinity:\n  enabled: true\n  header: x-session-id\n";
        let err = parse_err(yaml);
        assert!(
            err.to_string().contains("session_affinity.store is required"),
            "enabled affinity without a store should be rejected: {err}"
        );
    }

    #[test]
    fn session_affinity_rejects_unsupported_store() {
        let yaml = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\nsession_affinity:\n  enabled: true\n  store: redis\n  header: x-session-id\n";
        let err = parse_err(yaml);
        let message = err.to_string();
        assert!(
            message.contains("unknown variant `redis`") && message.contains("expected `local`"),
            "unsupported affinity store should be rejected: {err}"
        );
    }

    #[test]
    fn session_affinity_blank_header_rejected() {
        let yaml = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\nsession_affinity:\n  enabled: true\n  store: local\n  header: \"   \"\n";
        let err = parse_err(yaml);
        assert!(
            err.to_string().contains("requires at least one"),
            "blank header should be rejected: {err}"
        );
    }

    #[test]
    fn session_affinity_ttl_bounds() {
        let yaml_zero = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\nsession_affinity:\n  enabled: true\n  store: local\n  header: x-session-id\n  ttl_secs: 0\n";
        let err = parse_err(yaml_zero);
        assert!(
            err.to_string().contains("ttl_secs must be"),
            "zero ttl should be rejected: {err}"
        );

        let yaml_high = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\nsession_affinity:\n  enabled: true\n  store: local\n  header: x-session-id\n  ttl_secs: 100000\n";
        let err2 = parse_err(yaml_high);
        assert!(
            err2.to_string().contains("ttl_secs must be"),
            "over-max ttl should be rejected: {err2}"
        );
    }

    #[test]
    fn session_affinity_valid_with_header() {
        let yaml = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\nsession_affinity:\n  enabled: true\n  store: local\n  header: x-session-id\n";
        assert!(parse(yaml).is_ok(), "valid session_affinity with header should parse");
    }

    #[test]
    fn session_affinity_valid_with_cookie() {
        let yaml = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: m\n    site: s\n    cluster: c\n    fresh: true\nsession_affinity:\n  enabled: true\n  store: local\n  cookie: session_id\n";
        assert!(parse(yaml).is_ok(), "valid session_affinity with cookie should parse");
    }

    // ---- Route metadata with new fields ----

    #[tokio::test]
    async fn route_metadata_includes_stable_id_and_admission() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "local-inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert!(ctx.filter_metadata.get("intelligent_route.stable_id").is_some());
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.admission_state"),
            Some("new_and_existing")
        );
    }

    #[tokio::test]
    async fn grouped_selection_metadata_is_recorded_for_new_and_reused_sessions() {
        let json = r#"{
            "local_site":"site-a",
            "selection_policy":{"mode":"roundRobin"},
            "candidates":[
                {"kind":"inference_model","name":"llama","site":"a","cluster":"a","selection_group":0},
                {"kind":"inference_model","name":"llama","site":"b","cluster":"b","selection_group":0}
            ]
        }"#;
        let snapshot = RouteSnapshot::from_overlay(json.as_bytes()).unwrap();
        let filter = make_affinity_filter(Arc::new(ArcSwap::from_pointee(snapshot)), Some(make_test_affinity()));

        for expected_reused in ["false", "true"] {
            let mut req = crate::test_utils::make_request(Method::POST, "/chat");
            req.headers.insert("X-Model", HeaderValue::from_static("llama"));
            req.headers
                .insert("x-session-id", HeaderValue::from_static("sticky-session"));
            let mut ctx = crate::test_utils::make_filter_context(&req);

            let action = filter.on_request(&mut ctx).await.unwrap();

            assert!(matches!(action, FilterAction::Continue));
            assert_eq!(ctx.cluster.as_deref(), Some("a"));
            assert_eq!(ctx.filter_metadata.get("intelligent_route.selection_group"), Some("0"));
            assert_eq!(
                ctx.filter_metadata.get("intelligent_route.selection_mode"),
                Some("round_robin")
            );
            assert_eq!(
                ctx.filter_metadata.get("intelligent_route.session.reused"),
                Some(expected_reused)
            );
        }
    }

    #[tokio::test]
    async fn cookie_session_key_extraction() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-a")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = SessionAffinity {
            bindings: DashMap::new(),
            cookie: Some(Arc::from("sid")),
            header: None,
            ttl: Duration::from_secs(3600),
        };
        let filter = make_affinity_filter(shared, Some(affinity));
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers.insert(
            http::header::COOKIE,
            HeaderValue::from_static("other=x; sid=my-session; trail=y"),
        );
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.cluster.as_deref(), Some("c-a"));
        assert!(
            filter
                .session_affinity
                .as_ref()
                .unwrap()
                .bindings
                .contains_key("my-session"),
            "cookie-extracted session key should create binding"
        );
    }

    #[tokio::test]
    async fn oversized_cookie_session_key_is_ignored() {
        let snap = make_overlay_snapshot(&[("new_and_existing", "c-a")]);
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let affinity = SessionAffinity {
            bindings: DashMap::new(),
            cookie: Some(Arc::from("sid")),
            header: None,
            ttl: Duration::from_secs(3600),
        };
        let filter = make_affinity_filter(shared, Some(affinity));
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let cookie = format!("sid={}", "x".repeat(MAX_HEADER_VALUE_LEN + 1));
        req.headers
            .insert(http::header::COOKIE, HeaderValue::from_str(&cookie).unwrap());
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.cluster.as_deref(), Some("c-a"));
        assert!(
            filter.session_affinity.as_ref().unwrap().bindings.is_empty(),
            "oversized cookie value must not be stored as a session key"
        );
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.bound"),
            Some("false")
        );
    }

    // ---- Provider-hop context ----

    #[tokio::test]
    async fn provider_context_disabled_strips_spoofed_headers_without_setting_replacements() {
        let filter = make_provider_context_filter(false);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers.insert(
            HeaderName::from_static(SELECTED_CANDIDATE_HEADER),
            HeaderValue::from_static("spoofed-candidate"),
        );
        req.headers.insert(
            HeaderName::from_static(PROVIDER_HOP_REQUEST_ID_HEADER),
            HeaderValue::from_static("spoofed-request"),
        );
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        assert_provider_headers_removed(&ctx);
        assert!(ctx.request_headers_to_set.is_empty());
    }

    #[tokio::test]
    async fn provider_context_enabled_overwrites_spoofed_headers() {
        let filter = make_provider_context_filter(true);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers.insert(
            HeaderName::from_static(SELECTED_CANDIDATE_HEADER),
            HeaderValue::from_static("spoofed-candidate"),
        );
        req.headers.insert(
            HeaderName::from_static(PROVIDER_HOP_REQUEST_ID_HEADER),
            HeaderValue::from_static("spoofed-request"),
        );
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        assert_provider_headers_removed(&ctx);
        assert_eq!(
            pending_header(&ctx, SELECTED_CANDIDATE_HEADER),
            Some("inference_model/llama/site-b/provider-gateway")
        );
        let request_id = pending_header(&ctx, PROVIDER_HOP_REQUEST_ID_HEADER);
        assert!(request_id.is_some_and(|value| value != "spoofed-request"));
        assert_eq!(
            ctx.request_headers_to_set.len(),
            2,
            "only fixed peer-context headers may be set"
        );
    }

    #[tokio::test]
    async fn provider_context_contains_no_credential_or_provider_output_fields() {
        let filter = make_provider_context_filter(true);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        let emitted = ctx
            .request_headers_to_set
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            emitted,
            [SELECTED_CANDIDATE_HEADER, PROVIDER_HOP_REQUEST_ID_HEADER],
            "edge may emit only the two fixed peer-context fields"
        );
        for (_, value) in &ctx.request_headers_to_set {
            let value = value.to_str().unwrap();
            assert!(!value.contains("credential"));
            assert!(!value.contains("secret"));
        }
    }

    #[tokio::test]
    async fn provider_context_allowlist_excludes_direct_cluster() {
        let filter = parse(
            "local_site: site-a\n\
             provider_hop_clusters: [provider-gateway]\n\
             candidates:\n\
             \x20 - kind: inference_model\n\
             \x20   name: llama\n\
             \x20   site: site-a\n\
             \x20   cluster: direct-backend\n",
        )
        .unwrap();
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = filter.on_request(&mut ctx).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(ctx.cluster.as_deref(), Some("direct-backend"));
        assert_provider_headers_removed(&ctx);
        assert!(
            ctx.request_headers_to_set.is_empty(),
            "direct candidates must not receive provider-hop context"
        );
    }

    #[test]
    fn provider_hop_cluster_allowlist_rejects_blank_and_duplicates() {
        let candidate = "candidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: provider-gateway\n";
        for list in ["['']", "[provider-gateway, provider-gateway]"] {
            let yaml = format!("local_site: site-a\nprovider_hop_clusters: {list}\n{candidate}");
            assert!(parse(&yaml).is_err(), "invalid allowlist must fail: {list}");
        }
    }

    #[tokio::test]
    async fn preselected_cluster_still_strips_spoofed_provider_context() {
        let filter = make_provider_context_filter(true);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert(
            HeaderName::from_static(SELECTED_CANDIDATE_HEADER),
            HeaderValue::from_static("spoofed-candidate"),
        );
        req.headers.insert(
            HeaderName::from_static(PROVIDER_HOP_REQUEST_ID_HEADER),
            HeaderValue::from_static("spoofed-request"),
        );
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.cluster = Some(Arc::from("already-selected"));

        let action = filter.on_request(&mut ctx).await.unwrap();

        assert!(matches!(action, FilterAction::Continue));
        assert_provider_headers_removed(&ctx);
        assert!(ctx.request_headers_to_set.is_empty());
    }

    #[test]
    fn provider_context_rejects_empty_and_oversized_stable_ids() {
        for stable_id in [String::new(), "x".repeat(MAX_HEADER_VALUE_LEN + 1)] {
            let mut snapshot = make_snapshot("provider-gateway");
            snapshot.candidates[0].stable_id = Arc::from(stable_id.as_str());
            let req = crate::test_utils::make_request(Method::POST, "/chat");
            let mut ctx = crate::test_utils::make_filter_context(&req);
            let allowlist = BTreeSet::from(["provider-gateway".to_owned()]);
            let error = write_provider_context(&mut ctx, &snapshot.candidates[0], &allowlist, None)
                .expect_err("invalid candidate ID must fail closed");
            assert!(error.to_string().contains("candidate ID"));
        }
    }

    #[tokio::test]
    async fn affinity_reuse_preserves_candidate_id_and_rotates_hop_request_id() {
        let snapshot = Arc::new(ArcSwap::from_pointee(make_overlay_snapshot(&[(
            "new_and_existing",
            "provider-gateway",
        )])));
        let filter = IntelligentRouteFilter {
            model_header: HeaderName::from_static("x-model"),
            _reload_handle: None,
            skip_paths: Vec::new(),
            management_decision: None,
            publisher: RouteDecisionPublisher::new(),
            provider_hop_clusters: BTreeSet::from(["provider-gateway".to_owned()]),
            session_affinity: Some(make_test_affinity()),
            snapshot,
            reported_clusters: Vec::new(),
            snapshot_gauge: Arc::new(metrics::SnapshotOwner::new()),
        };

        let mut first = crate::test_utils::make_request(Method::POST, "/chat");
        first.headers.insert("X-Model", HeaderValue::from_static("llama"));
        first
            .headers
            .insert("x-session-id", HeaderValue::from_static("provider-session"));
        let mut first_ctx = crate::test_utils::make_filter_context(&first);
        let _first_action = filter.on_request(&mut first_ctx).await.unwrap();

        let mut second = crate::test_utils::make_request(Method::POST, "/chat");
        second.headers.insert("X-Model", HeaderValue::from_static("llama"));
        second
            .headers
            .insert("x-session-id", HeaderValue::from_static("provider-session"));
        let mut second_ctx = crate::test_utils::make_filter_context(&second);
        let _second_action = filter.on_request(&mut second_ctx).await.unwrap();

        assert_eq!(
            pending_header(&first_ctx, SELECTED_CANDIDATE_HEADER),
            pending_header(&second_ctx, SELECTED_CANDIDATE_HEADER)
        );
        assert_ne!(
            pending_header(&first_ctx, PROVIDER_HOP_REQUEST_ID_HEADER),
            pending_header(&second_ctx, PROVIDER_HOP_REQUEST_ID_HEADER)
        );
        assert_eq!(
            second_ctx.filter_metadata.get("intelligent_route.session.reused"),
            Some("true")
        );
    }

    #[tokio::test]
    async fn weighted_affinity_keeps_binding_when_overlay_weights_change() {
        let shared = Arc::new(ArcSwap::from_pointee(make_weighted_snapshot(90, 10)));
        let filter = make_affinity_filter(Arc::clone(&shared), Some(make_test_affinity()));

        let mut first = crate::test_utils::make_request(Method::POST, "/chat");
        first.headers.insert("X-Model", HeaderValue::from_static("llama"));
        first.headers.insert("x-session-id", HeaderValue::from_static("sticky"));
        let mut first_ctx = crate::test_utils::make_filter_context(&first);
        let _unused = filter.on_request(&mut first_ctx).await.unwrap();
        let first_cluster = first_ctx.cluster.clone().expect("weighted route selects a candidate");

        shared.store(Arc::new(make_weighted_snapshot(10, 90)));

        let mut second = crate::test_utils::make_request(Method::POST, "/chat");
        second.headers.insert("X-Model", HeaderValue::from_static("llama"));
        second
            .headers
            .insert("x-session-id", HeaderValue::from_static("sticky"));
        let mut second_ctx = crate::test_utils::make_filter_context(&second);
        let _unused = filter.on_request(&mut second_ctx).await.unwrap();

        assert_eq!(
            second_ctx.cluster.as_deref(),
            Some(first_cluster.as_ref()),
            "affinity must preserve the selected cluster when overlay weights change"
        );
        assert_eq!(
            second_ctx.filter_metadata.get("intelligent_route.session.reused"),
            Some("true"),
            "the existing affinity binding must be reused"
        );
    }

    #[tokio::test]
    async fn empty_weighted_overlay_does_not_reuse_an_existing_affinity_binding() {
        let shared = Arc::new(ArcSwap::from_pointee(make_weighted_snapshot(90, 10)));
        let filter = make_affinity_filter(Arc::clone(&shared), Some(make_test_affinity()));

        let mut first = crate::test_utils::make_request(Method::POST, "/chat");
        first.headers.insert("X-Model", HeaderValue::from_static("llama"));
        first.headers.insert("x-session-id", HeaderValue::from_static("sticky"));
        let mut first_ctx = crate::test_utils::make_filter_context(&first);
        let first_action = filter.on_request(&mut first_ctx).await.unwrap();
        assert!(
            matches!(first_action, FilterAction::Continue),
            "the initial weighted route must continue"
        );
        assert!(first_ctx.cluster.is_some(), "initial route selects a provider");
        assert_eq!(
            first_ctx.filter_metadata.get("intelligent_route.session.bound"),
            Some("true"),
            "the initial route must create an affinity binding"
        );
        assert_eq!(
            first_ctx.filter_metadata.get("intelligent_route.session.reused"),
            Some("false"),
            "the initial route must not report a reused binding"
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-overlay.json");
        std::fs::write(&path, make_empty_weighted_envelope_json()).unwrap();
        overlay::handle_overlay_reload(&path, &shared, None, None, None);

        let serving = shared.load();
        assert!(
            serving.candidates.is_empty(),
            "the empty overlay must withdraw every candidate"
        );

        let mut bound = crate::test_utils::make_request(Method::POST, "/chat");
        bound.headers.insert("X-Model", HeaderValue::from_static("llama"));
        bound.headers.insert("x-session-id", HeaderValue::from_static("sticky"));
        let mut bound_ctx = crate::test_utils::make_filter_context(&bound);
        let action = filter.on_request(&mut bound_ctx).await.unwrap();

        assert!(
            matches!(action, FilterAction::Reject(rejection) if rejection.status == 404),
            "an existing affinity binding must not route through an empty serving revision"
        );
        assert!(
            bound_ctx.cluster.is_none(),
            "the withdrawn provider must not be selected from stale affinity"
        );
    }

    #[tokio::test]
    async fn empty_weighted_overlay_reload_advances_revision_and_denies_new_requests() {
        let initial = include_bytes!("../../../tests/fixtures/overlay-contract/v1/valid-minimal.json");
        let initial_snapshot = RouteSnapshot::from_overlay(initial).unwrap();
        let initial_revision = initial_snapshot
            .semantic_revision
            .as_deref()
            .expect("fixture has semantic revision")
            .to_owned();
        let shared = Arc::new(ArcSwap::from_pointee(initial_snapshot));
        let filter = make_affinity_filter(Arc::clone(&shared), None);

        let mut before_req = crate::test_utils::make_request(Method::POST, "/chat");
        before_req
            .headers
            .insert("X-Model", HeaderValue::from_static("model-a"));
        let mut before_ctx = crate::test_utils::make_filter_context(&before_req);
        let before_action = filter.on_request(&mut before_ctx).await.unwrap();
        assert!(
            matches!(before_action, FilterAction::Continue),
            "the initial overlay must route requests"
        );
        assert!(
            before_ctx.cluster.is_some(),
            "the initial overlay must select a provider"
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-overlay.json");
        std::fs::write(&path, make_empty_weighted_envelope_json()).unwrap();
        overlay::handle_overlay_reload(&path, &shared, None, None, None);

        let serving = shared.load();
        let serving_revision = serving.semantic_revision.as_deref().expect("new envelope revision");
        assert_ne!(
            serving_revision, initial_revision,
            "the empty overlay must advance the serving revision"
        );
        assert!(
            serving.candidates.is_empty(),
            "the new serving revision must withdraw all candidates"
        );

        let mut after_req = crate::test_utils::make_request(Method::POST, "/chat");
        after_req.headers.insert("X-Model", HeaderValue::from_static("model-a"));
        let mut after_ctx = crate::test_utils::make_filter_context(&after_req);
        let after_action = filter.on_request(&mut after_ctx).await.unwrap();
        assert!(
            matches!(after_action, FilterAction::Reject(rejection) if rejection.status == 404),
            "requests after withdrawal must receive 404"
        );
        assert!(
            after_ctx.cluster.is_none(),
            "withdrawn requests must not select a provider"
        );
    }

    // ---- Overlay revision header ----

    #[tokio::test]
    async fn envelope_snapshot_emits_revision_header() {
        let fixture = include_bytes!("../../../tests/fixtures/overlay-contract/v1/valid-minimal.json");
        let snap = RouteSnapshot::from_overlay(fixture).unwrap();
        let expected_rev = snap.semantic_revision.clone().unwrap();
        let shared = Arc::new(ArcSwap::from_pointee(snap));
        let filter = IntelligentRouteFilter {
            model_header: HeaderName::from_static("x-model"),
            _reload_handle: None,
            skip_paths: Vec::new(),
            management_decision: None,
            publisher: RouteDecisionPublisher::new(),
            provider_hop_clusters: BTreeSet::from(["cluster-a".to_owned()]),
            session_affinity: None,
            snapshot: shared,
            reported_clusters: Vec::new(),
            snapshot_gauge: Arc::new(metrics::SnapshotOwner::new()),
        };
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("model-a"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(
            pending_header(&ctx, OVERLAY_REVISION_HEADER),
            Some(expected_rev.as_ref()),
            "envelope revision must be emitted as a request header"
        );
    }

    #[tokio::test]
    async fn legacy_snapshot_does_not_emit_revision_header() {
        let filter = make_provider_context_filter(true);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            pending_header(&ctx, OVERLAY_REVISION_HEADER).is_none(),
            "legacy/static snapshots must not emit overlay revision header"
        );
    }

    #[tokio::test]
    async fn client_supplied_revision_header_stripped() {
        let filter = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers.insert(
            HeaderName::from_static(OVERLAY_REVISION_HEADER),
            HeaderValue::from_static("spoofed-revision"),
        );
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        assert!(
            ctx.request_headers_to_remove
                .contains(&HeaderName::from_static(OVERLAY_REVISION_HEADER)),
            "client-supplied revision header must be stripped"
        );
    }

    // ---- Overlay envelope config ----

    #[test]
    fn expected_overlay_scope_accepted_in_config() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-overlay.json");
        std::fs::write(
            &path,
            include_str!("../../../tests/fixtures/overlay-contract/v1/valid-minimal.json"),
        )
        .unwrap();
        let yaml = format!(
            "overlay_file: {}\nreload:\n  enabled: false\nexpected_overlay_scope:\n  network: test-net\n  gateway: gw\n  namespace: ns\n  local_site: site-a\n",
            path.display()
        );
        assert!(parse(&yaml).is_ok(), "valid expected_overlay_scope should parse");
    }

    #[test]
    fn expected_overlay_scope_mismatch_fails_at_startup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-overlay.json");
        std::fs::write(
            &path,
            include_str!("../../../tests/fixtures/overlay-contract/v1/valid-minimal.json"),
        )
        .unwrap();
        let yaml = format!(
            "overlay_file: {}\nreload:\n  enabled: false\nexpected_overlay_scope:\n  network: wrong-network\n",
            path.display()
        );
        let err = parse_err(&yaml);
        assert!(
            err.to_string().contains("expected scope.network"),
            "scope mismatch at startup should be rejected: {err}"
        );
    }

    #[test]
    fn expected_overlay_scope_rejected_with_static_candidates() {
        let yaml = "local_site: site-a\n\
                    expected_overlay_scope:\n\
                    \x20 network: test-net\n\
                    candidates:\n\
                    \x20 - kind: inference_model\n\
                    \x20   name: model-a\n\
                    \x20   site: site-a\n\
                    \x20   cluster: cluster-a\n";
        let error = parse_err(yaml);
        assert!(
            error
                .to_string()
                .contains("expected_overlay_scope requires envelope overlay_file mode"),
            "unexpected static scope error: {error}"
        );
    }

    // ---- Test utilities ----

    // ---- Decision record (praxis-proxy/ai#74 Phase 0) ----

    #[tokio::test]
    async fn routed_decision_records_outcome_and_candidate_count() {
        let f = make_filter(&[
            ("inference_model", "llama", "site-a", "inf-a"),
            ("inference_model", "llama", "site-b", "inf-b"),
            ("inference_model", "granite", "site-a", "inf-c"),
        ]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(ctx.filter_metadata.get(ROUTE_OUTCOME), Some("routed"));
        assert_eq!(
            ctx.filter_metadata.get(ROUTE_CANDIDATE_COUNT),
            Some("2"),
            "candidate_count counts every candidate for the looked-up capability"
        );
    }

    #[tokio::test]
    async fn unknown_model_records_no_candidate_outcome() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("unknown"));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Reject(r) if r.status == 404));
        assert_eq!(ctx.filter_metadata.get(ROUTE_OUTCOME), Some("no_candidate"));
        assert_eq!(ctx.filter_metadata.get(ROUTE_CANDIDATE_COUNT), Some("0"));
        assert_no_route_metadata(&ctx);
    }

    #[tokio::test]
    async fn blank_model_records_invalid_outcome_without_candidate_count() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static(""));
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let action = f.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Reject(r) if r.status == 400));
        assert_eq!(ctx.filter_metadata.get(ROUTE_OUTCOME), Some("invalid"));
        assert!(
            ctx.filter_metadata.get(ROUTE_CANDIDATE_COUNT).is_none(),
            "no lookup happened, so no candidate count is defined"
        );
    }

    #[tokio::test]
    async fn absent_model_header_records_skipped_outcome() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let req = crate::test_utils::make_request(Method::POST, "/chat");
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.filter_metadata.get(ROUTE_OUTCOME), Some("skipped"));
    }

    #[tokio::test]
    async fn management_path_records_management_outcome() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let req = crate::test_utils::make_request(Method::GET, "/v1/models");
        let mut ctx = crate::test_utils::make_filter_context(&req);

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.filter_metadata.get(ROUTE_OUTCOME), Some("management"));
    }

    #[tokio::test]
    async fn preset_cluster_records_preserved_outcome() {
        let f = make_filter(&[("inference_model", "llama", "site-a", "inf")]);
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        ctx.cluster = Some(Arc::from("earlier"));

        let _unused = f.on_request(&mut ctx).await.unwrap();
        assert_eq!(ctx.cluster.as_deref(), Some("earlier"));
        assert_eq!(ctx.filter_metadata.get(ROUTE_OUTCOME), Some("preserved"));
    }

    #[tokio::test]
    async fn reused_session_records_reused_outcome() {
        let f = parse(
            "local_site: site-a\nsession_affinity:\n  enabled: true\n  store: local\n  header: x-session-id\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf-a\n    fresh: true\n",
        )
        .unwrap();
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_static("llama"));
        req.headers
            .insert("x-session-id", HeaderValue::from_static("session-1"));

        let mut first = crate::test_utils::make_filter_context(&req);
        let _unused = f.on_request(&mut first).await.unwrap();
        assert_eq!(first.filter_metadata.get(ROUTE_OUTCOME), Some("routed"));

        let mut second = crate::test_utils::make_filter_context(&req);
        let _unused = f.on_request(&mut second).await.unwrap();
        assert_eq!(second.filter_metadata.get(ROUTE_OUTCOME), Some("reused"));
    }

    // ---- Metrics ----

    #[test]
    fn decision_metrics_count_outcomes_selections_and_sessions() {
        let (_filter_kept_alive, snapshot) = metrics_emitted_by(async {
            let f = parse(
                "local_site: site-a\nsession_affinity:\n  enabled: true\n  store: local\n  header: x-session-id\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf-a\n    fresh: true\n  - kind: inference_model\n    name: granite\n    site: site-a\n    cluster: inf-b\n    fresh: true\n",
            )
            .unwrap();
            let _first = route_path_model_with_session(f.as_ref(), "llama", "session-1").await;
            let _second = route_path_model_with_session(f.as_ref(), "llama", "session-1").await;
            let _unknown = route_path_model(f.as_ref(), "/chat", "unknown").await;
            let _invalid = route_path_model(f.as_ref(), "/chat", "").await;
            let bare = crate::test_utils::make_request(Method::POST, "/chat");
            let mut skipped = crate::test_utils::make_filter_context(&bare);
            let _unused = f.on_request(&mut skipped).await.unwrap();
            let models = crate::test_utils::make_request(Method::GET, "/v1/models");
            let mut management = crate::test_utils::make_filter_context(&models);
            let _unused = f.on_request(&mut management).await.unwrap();
            f
        });

        let decisions = |outcome: &str, kind: &str| {
            counter_value(
                &snapshot,
                metrics::DECISIONS_TOTAL,
                &[("outcome", outcome), ("kind", kind)],
            )
        };
        assert_eq!(decisions("routed", "inference_model"), Some(1));
        assert_eq!(decisions("reused", "inference_model"), Some(1));
        assert_eq!(decisions("no_candidate", "inference_model"), Some(1));
        assert_eq!(decisions("invalid", "none"), Some(1));
        assert_eq!(decisions("skipped", "none"), Some(1));
        assert_eq!(decisions("management", "none"), Some(1));
        assert_eq!(
            counter_value(
                &snapshot,
                metrics::SELECTED_TOTAL,
                &[
                    ("cluster", "inf-a"),
                    ("site", "site-a"),
                    ("selection_mode", "deterministic")
                ],
            ),
            Some(1),
            "only the fresh selection counts; a reused binding is not a new selection"
        );
        assert_eq!(
            counter_value(&snapshot, metrics::SESSION_TOTAL, &[("event", "bound")]),
            Some(1)
        );
        assert_eq!(
            counter_value(&snapshot, metrics::SESSION_TOTAL, &[("event", "reused")]),
            Some(1)
        );
        assert_eq!(
            gauge_value(&snapshot, metrics::SESSION_TABLE_ENTRIES, &[]),
            Some(1.0),
            "one session entry was added and none removed"
        );
        assert_eq!(
            gauge_value(&snapshot, metrics::SNAPSHOT_CANDIDATES, &[]),
            Some(2.0),
            "the static snapshot carries two candidates"
        );
    }

    #[test]
    fn affinity_failover_is_counted_as_a_session_event() {
        let (_filter_kept_alive, snapshot) = metrics_emitted_by(async {
            let snap = make_overlay_snapshot(&[("new_and_existing", "c-a"), ("new_and_existing", "c-b")]);
            let shared = Arc::new(ArcSwap::from_pointee(snap));
            let affinity = make_test_affinity();
            affinity.bindings.insert(
                "sess-1".to_owned(),
                Binding {
                    expires: Instant::now() + Duration::from_secs(300),
                    kind: CapabilityKind::InferenceModel,
                    name: Arc::from("llama"),
                    stable_id: Arc::from("inference_model/llama/s/c-a"),
                },
            );
            let filter = make_affinity_filter(Arc::clone(&shared), Some(affinity));
            shared.store(Arc::new(make_overlay_snapshot(&[("new_and_existing", "c-b")])));

            let routed = route_path_model_with_session(&filter, "llama", "sess-1").await;
            assert_eq!(
                routed.1.as_deref(),
                Some("c-b"),
                "the session fails over to the remaining candidate"
            );
            filter
        });
        assert_eq!(
            counter_value(&snapshot, metrics::SESSION_TOTAL, &[("event", "failover")]),
            Some(1)
        );
        assert_eq!(
            counter_value(&snapshot, metrics::SESSION_TOTAL, &[("event", "bound")]),
            None,
            "a failover re-binds the session without counting a fresh binding"
        );
    }

    #[tokio::test]
    async fn switching_capability_starts_a_new_binding_rather_than_a_failover() {
        let f = parse(
            "local_site: site-a\nsession_affinity:\n  enabled: true\n  store: local\n  header: x-session-id\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf-a\n    fresh: true\n  - kind: inference_model\n    name: granite\n    site: site-a\n    cluster: inf-b\n    fresh: true\n",
        )
        .unwrap();
        let _first = route_path_model_with_session(f.as_ref(), "llama", "sess-1").await;

        let mut req = crate::test_utils::make_request(Method::POST, "/v1/chat/completions");
        req.headers.insert("X-Model", HeaderValue::from_static("granite"));
        req.headers.insert("x-session-id", HeaderValue::from_static("sess-1"));
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = f.on_request(&mut ctx).await.unwrap();

        assert_eq!(ctx.cluster.as_deref(), Some("inf-b"));
        assert_eq!(
            ctx.filter_metadata.get("intelligent_route.session.failover"),
            Some("false")
        );
        assert_eq!(ctx.filter_metadata.get("intelligent_route.session.bound"), Some("true"));
    }

    #[test]
    fn session_table_gauge_adds_up_across_instances_and_shrinks_on_drop() {
        let (_first_kept_alive, snapshot) = metrics_emitted_by(async {
            let yaml = "local_site: site-a\nsession_affinity:\n  enabled: true\n  store: local\n  header: x-session-id\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf-a\n    fresh: true\n";
            let first = parse(yaml).unwrap();
            let second = parse(yaml).unwrap();
            let _unused = route_path_model_with_session(first.as_ref(), "llama", "sess-1").await;
            let _unused = route_path_model_with_session(first.as_ref(), "llama", "sess-1").await;
            let _unused = route_path_model_with_session(second.as_ref(), "llama", "sess-2").await;
            let _unused = route_path_model_with_session(second.as_ref(), "llama", "sess-3").await;
            drop(second);
            first
        });
        assert_eq!(
            gauge_value(&snapshot, metrics::SESSION_TABLE_ENTRIES, &[]),
            Some(1.0),
            "three distinct sessions were added across two instances and two left with the dropped instance"
        );
    }

    const TWO_CANDIDATES_YAML: &str = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf-a\n    fresh: true\n  - kind: inference_model\n    name: granite\n    site: site-a\n    cluster: inf-b\n    fresh: true\n";
    const ONE_CANDIDATE_YAML: &str = "local_site: site-a\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf-a\n    fresh: true\n";

    #[test]
    fn a_replacement_that_never_serves_leaves_the_snapshot_gauge_alone() {
        let (_serving, snapshot) = metrics_emitted_by(async {
            let serving = parse(TWO_CANDIDATES_YAML).unwrap();
            let _unused = route_path_model(serving.as_ref(), "/v1/chat/completions", "llama").await;
            let rejected = parse(ONE_CANDIDATE_YAML).unwrap();
            drop(rejected);
            serving
        });
        assert_eq!(
            gauge_value(&snapshot, metrics::SNAPSHOT_CANDIDATES, &[]),
            Some(2.0),
            "a replacement built for a rejected reload never served, so the serving instance's count stands"
        );
    }

    #[test]
    fn the_snapshot_gauge_follows_the_instance_that_serves() {
        let (_successor, snapshot) = metrics_emitted_by(async {
            let old = parse(TWO_CANDIDATES_YAML).unwrap();
            let _unused = route_path_model(old.as_ref(), "/v1/chat/completions", "llama").await;
            let new = parse(ONE_CANDIDATE_YAML).unwrap();
            let _unused = route_path_model(new.as_ref(), "/v1/chat/completions", "llama").await;
            drop(old);
            new
        });
        assert_eq!(
            gauge_value(&snapshot, metrics::SNAPSHOT_CANDIDATES, &[]),
            Some(1.0),
            "the replaced instance no longer owns the gauge, so dropping it must not clear the successor's count"
        );
    }

    /// Uses an isolated gauge slot: other tests in this process serve requests
    /// concurrently and would otherwise take the process-wide slot between the
    /// claim and the drop.
    #[test]
    fn dropping_the_serving_instance_clears_the_snapshot_gauge() {
        let ((), snapshot) = metrics_emitted_by(async {
            let serving = IntelligentRouteFilter {
                model_header: HeaderName::from_static("x-model"),
                _reload_handle: None,
                skip_paths: Vec::new(),
                management_decision: None,
                publisher: RouteDecisionPublisher::new(),
                provider_hop_clusters: BTreeSet::new(),
                session_affinity: None,
                snapshot: Arc::new(ArcSwap::from_pointee(make_snapshot("inf-a"))),
                reported_clusters: Vec::new(),
                snapshot_gauge: Arc::new(metrics::SnapshotOwner::isolated()),
            };
            let _unused = route_path_model(&serving, "/v1/chat/completions", "llama").await;
            drop(serving);
        });
        assert_eq!(
            gauge_value(&snapshot, metrics::SNAPSHOT_CANDIDATES, &[]),
            Some(0.0),
            "no instance serves, so no snapshot size may be reported"
        );
    }

    #[test]
    fn concurrent_eviction_shrinks_the_session_gauge_by_each_removed_entry_once() {
        const EXPIRED: usize = 4_000;
        const EXPIRED_F64: f64 = 4_000.0;
        const LIVE: usize = 100;
        const THREADS: usize = 8;
        let recorder = metrics_util::debugging::DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        let affinity = make_test_affinity();
        let expired_at = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
        for i in 0..EXPIRED {
            affinity
                .bindings
                .insert(format!("expired-{i}"), test_binding(expired_at));
        }
        for i in 0..LIVE {
            affinity.bindings.insert(
                format!("live-{i}"),
                test_binding(Instant::now() + Duration::from_secs(3600)),
            );
        }
        let barrier = std::sync::Barrier::new(THREADS);
        std::thread::scope(|scope| {
            for _ in 0..THREADS {
                scope.spawn(|| {
                    ::metrics::with_local_recorder(&recorder, || {
                        barrier.wait();
                        evict_expired(&affinity);
                    });
                });
            }
        });
        assert_eq!(
            affinity.bindings.len(),
            LIVE,
            "every expired entry is gone and every live one kept"
        );
        let samples: Vec<_> = snapshotter
            .snapshot()
            .into_vec()
            .into_iter()
            .map(|(key, _, _, value)| (key, value))
            .collect();
        assert_eq!(
            gauge_value(&samples, metrics::SESSION_TABLE_ENTRIES, &[]),
            Some(-EXPIRED_F64),
            "concurrent evictions must each account only for the entries they removed"
        );
    }

    #[test]
    fn a_full_table_reports_no_binding_and_counts_no_session_event() {
        let ((bound, cluster), samples) = metrics_emitted_by(async {
            let snap = make_overlay_snapshot(&[("new_and_existing", "c-a")]);
            let affinity = make_test_affinity();
            for i in 0..MAX_BINDINGS {
                affinity.bindings.insert(
                    format!("fill-{i}"),
                    test_binding(Instant::now() + Duration::from_secs(3600)),
                );
            }
            let filter = make_affinity_filter(Arc::new(ArcSwap::from_pointee(snap)), Some(affinity));
            let mut req = crate::test_utils::make_request(Method::POST, "/chat");
            req.headers.insert("X-Model", HeaderValue::from_static("llama"));
            req.headers.insert("x-session-id", HeaderValue::from_static("overflow"));
            let mut ctx = crate::test_utils::make_filter_context(&req);
            let _unused = filter.on_request(&mut ctx).await.unwrap();
            (
                ctx.filter_metadata
                    .get("intelligent_route.session.bound")
                    .map(str::to_owned),
                ctx.cluster.as_deref().map(str::to_owned),
            )
        });
        assert_eq!(cluster.as_deref(), Some("c-a"), "routing still succeeds at capacity");
        assert_eq!(
            bound.as_deref(),
            Some("false"),
            "nothing was stored, so nothing is bound"
        );
        for event in ["bound", "failover"] {
            assert_eq!(
                counter_value(&samples, metrics::SESSION_TOTAL, &[("event", event)]),
                None,
                "a binding the table refused must not be counted as {event}"
            );
        }
    }

    // ---- Cluster validation ----

    #[test]
    fn selected_clusters_reports_static_candidate_clusters_and_management_cluster() {
        let f = parse(
            "local_site: site-a\nskip_paths: [/v1/models]\nmanagement_cluster: mgmt\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf-b\n    fresh: true\n  - kind: inference_model\n    name: granite\n    site: site-a\n    cluster: inf-a\n    fresh: true\n",
        )
        .unwrap();
        assert_eq!(f.selected_clusters(), vec!["inf-a", "inf-b", "mgmt"]);
    }

    #[test]
    fn overlay_mode_without_clusters_reports_only_the_management_cluster() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-overlay.json");
        let candidate = serde_json::json!([{
            "kind": "inference_model", "name": "llama-3", "site": "site-a", "cluster": "provider-a", "fresh": true
        }]);
        std::fs::write(&path, versioned_envelope(&candidate)).unwrap();
        let config = serde_json::json!({
            "overlay_file": path.to_string_lossy(),
            "reload": { "enabled": false },
            "skip_paths": ["/v1/models"],
            "management_cluster": "mgmt",
        });
        let filter = IntelligentRouteFilter::from_config(&serde_yaml::to_value(config).unwrap()).unwrap();
        assert_eq!(
            filter.selected_clusters(),
            vec!["mgmt"],
            "an accepted overlay revision must not be able to fail the next restart"
        );
    }

    #[test]
    fn clusters_allowlist_is_reported_as_selected_clusters() {
        let f = parse(
            "local_site: site-a\nclusters: [spare, inf-a]\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf-a\n    fresh: true\n",
        )
        .unwrap();
        assert_eq!(
            f.selected_clusters(),
            vec!["inf-a", "spare"],
            "an explicit allowlist is authoritative, so core validates every listed cluster"
        );
    }

    #[test]
    fn static_candidate_outside_clusters_allowlist_is_rejected() {
        let err = parse_err(
            "local_site: site-a\nclusters: [inf-a]\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf-b\n    fresh: true\n",
        );
        assert!(
            err.to_string().contains("inf-b") && err.to_string().contains("clusters"),
            "candidate cluster outside the allowlist must be rejected at build: {err}"
        );
    }

    #[test]
    fn duplicate_clusters_entry_rejected() {
        let err = parse_err(
            "local_site: site-a\nclusters: [inf-a, inf-a]\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf-a\n    fresh: true\n",
        );
        assert!(err.to_string().contains("duplicate"), "{err}");
    }

    #[test]
    fn blank_clusters_entry_rejected() {
        let err = parse_err(
            "local_site: site-a\nclusters: [\"\"]\ncandidates:\n  - kind: inference_model\n    name: llama\n    site: site-a\n    cluster: inf-a\n    fresh: true\n",
        );
        assert!(
            err.to_string().contains("blank") || err.to_string().contains("non-blank"),
            "{err}"
        );
    }

    #[test]
    fn cold_start_overlay_outside_clusters_allowlist_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-overlay.json");
        let candidate = serde_json::json!([{
            "kind": "inference_model", "name": "llama-3", "site": "site-a", "cluster": "provider-a", "fresh": true
        }]);
        std::fs::write(&path, versioned_envelope(&candidate)).unwrap();
        let config = serde_json::json!({
            "overlay_file": path.to_string_lossy(),
            "reload": { "enabled": false },
            "clusters": ["provider-b"],
        });
        let err = IntelligentRouteFilter::from_config(&serde_yaml::to_value(config).unwrap())
            .err()
            .expect("overlay naming a cluster outside the allowlist must fail construction");
        assert!(err.to_string().contains("provider-a"), "{err}");
    }

    #[tokio::test]
    async fn overlay_reload_outside_clusters_allowlist_retains_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("routing-overlay.json");
        let allowed = serde_json::json!([{
            "kind": "inference_model", "name": "llama-3", "site": "site-a", "cluster": "provider-a", "fresh": true
        }]);
        std::fs::write(&path, versioned_envelope(&allowed)).unwrap();
        let config = serde_json::json!({
            "overlay_file": path.to_string_lossy(),
            "reload": { "enabled": true, "debounce_ms": 10 },
            "clusters": ["provider-a"],
        });
        let filter = IntelligentRouteFilter::from_config(&serde_yaml::to_value(config).unwrap()).unwrap();
        assert_eq!(filter.selected_clusters(), vec!["provider-a"]);
        let before = route_path_model(filter.as_ref(), "/v1/chat/completions", "llama-3").await;
        assert_eq!(before.1.as_deref(), Some("provider-a"));

        let foreign = serde_json::json!([{
            "kind": "inference_model", "name": "llama-3", "site": "site-a", "cluster": "provider-b", "fresh": true
        }]);
        std::fs::write(&path, versioned_envelope(&foreign)).unwrap();
        // The watcher waits for the 10 ms debounce before parsing; allow it to
        // reject the update and retain the last-known-good snapshot first.
        tokio::time::sleep(Duration::from_millis(300)).await;
        let after = route_path_model(filter.as_ref(), "/v1/chat/completions", "llama-3").await;
        assert!(matches!(after.0, FilterAction::Continue));
        assert_eq!(
            after.1.as_deref(),
            Some("provider-a"),
            "a reload naming a cluster outside the allowlist must be rejected"
        );
    }

    // ---- Metrics test utilities ----

    /// Run `scenario` on the current thread with a local metrics recorder and
    /// return every metric it emitted.
    fn metrics_emitted_by<T, F>(
        scenario: F,
    ) -> (
        T,
        Vec<(metrics_util::CompositeKey, metrics_util::debugging::DebugValue)>,
    )
    where
        F: Future<Output = T>,
    {
        let recorder = metrics_util::debugging::DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let output = ::metrics::with_local_recorder(&recorder, || runtime.block_on(scenario));
        let samples = snapshotter
            .snapshot()
            .into_vec()
            .into_iter()
            .map(|(key, _, _, value)| (key, value))
            .collect();
        (output, samples)
    }

    fn metric_value<'a>(
        snapshot: &'a [(metrics_util::CompositeKey, metrics_util::debugging::DebugValue)],
        name: &str,
        labels: &[(&str, &str)],
    ) -> Option<&'a metrics_util::debugging::DebugValue> {
        snapshot
            .iter()
            .find(|(key, _)| {
                key.key().name() == name
                    && labels.iter().all(|(label, expected)| {
                        key.key()
                            .labels()
                            .any(|candidate| candidate.key() == *label && candidate.value() == *expected)
                    })
            })
            .map(|(_, value)| value)
    }

    fn counter_value(
        snapshot: &[(metrics_util::CompositeKey, metrics_util::debugging::DebugValue)],
        name: &str,
        labels: &[(&str, &str)],
    ) -> Option<u64> {
        match metric_value(snapshot, name, labels) {
            Some(metrics_util::debugging::DebugValue::Counter(value)) => Some(*value),
            _ => None,
        }
    }

    fn gauge_value(
        snapshot: &[(metrics_util::CompositeKey, metrics_util::debugging::DebugValue)],
        name: &str,
        labels: &[(&str, &str)],
    ) -> Option<f64> {
        match metric_value(snapshot, name, labels) {
            Some(metrics_util::debugging::DebugValue::Gauge(value)) => Some(value.into_inner()),
            _ => None,
        }
    }

    fn assert_no_route_metadata(ctx: &HttpFilterContext<'_>) {
        for key in &[
            "intelligent_route.admission_state",
            "intelligent_route.cluster",
            "intelligent_route.kind",
            "intelligent_route.local_site",
            "intelligent_route.name",
            "intelligent_route.site",
            "intelligent_route.stable_id",
        ] {
            assert!(ctx.filter_metadata.get(key).is_none(), "{key} should be absent");
        }
    }

    fn parse(yaml: &str) -> Result<Box<dyn HttpFilter>, FilterError> {
        let val: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        IntelligentRouteFilter::from_config(&val)
    }

    fn parse_err(yaml: &str) -> FilterError {
        parse(yaml).err().expect("config should have been rejected")
    }

    fn make_filter(candidates: &[(&str, &str, &str, &str)]) -> Box<dyn HttpFilter> {
        let with_fresh: Vec<(&str, &str, &str, &str, bool)> =
            candidates.iter().map(|(k, n, s, c)| (*k, *n, *s, *c, true)).collect();
        make_filter_with_fresh(&with_fresh)
    }

    fn make_filter_with_fresh(candidates: &[(&str, &str, &str, &str, bool)]) -> Box<dyn HttpFilter> {
        use std::fmt::Write as _;

        let mut yaml = String::from("local_site: site-a\ncandidates:\n");
        for (kind, name, site, cluster, fresh) in candidates {
            writeln!(
                yaml,
                "  - kind: {kind}\n    name: {name}\n    site: {site}\n    cluster: {cluster}\n    fresh: {fresh}"
            )
            .expect("String write is infallible");
        }
        parse(&yaml).unwrap()
    }

    fn make_provider_context_filter(enabled: bool) -> Box<dyn HttpFilter> {
        let provider_hop_clusters = if enabled {
            "provider_hop_clusters: [provider-gateway]\n"
        } else {
            ""
        };
        parse(&format!(
            "local_site: site-a\n\
             {provider_hop_clusters}\
             candidates:\n\
             \x20 - kind: inference_model\n\
             \x20   name: llama\n\
             \x20   site: site-b\n\
             \x20   cluster: provider-gateway\n"
        ))
        .unwrap()
    }

    fn assert_provider_headers_removed(ctx: &HttpFilterContext<'_>) {
        for name in [
            SELECTED_CANDIDATE_HEADER,
            PROVIDER_HOP_REQUEST_ID_HEADER,
            OVERLAY_REVISION_HEADER,
        ] {
            assert!(
                ctx.request_headers_to_remove.contains(&HeaderName::from_static(name)),
                "{name} must be removed"
            );
        }
    }

    fn pending_header<'a>(ctx: &'a HttpFilterContext<'_>, name: &'static str) -> Option<&'a str> {
        ctx.request_headers_to_set
            .iter()
            .find(|(header, _)| header == name)
            .and_then(|(_, value)| value.to_str().ok())
    }

    fn make_two_candidate_snapshot(cluster1: &str, site1: &str, cluster2: &str, site2: &str) -> RouteSnapshot {
        RouteSnapshot::from_static(
            descriptor::validate_candidates(vec![
                CandidateConfig {
                    cluster: cluster1.to_owned(),
                    credential: None,
                    fresh: true,
                    kind: CapabilityKind::InferenceModel,
                    name: "llama".to_owned(),
                    site: site1.to_owned(),
                    traffic_weight: None,
                },
                CandidateConfig {
                    cluster: cluster2.to_owned(),
                    credential: None,
                    fresh: true,
                    kind: CapabilityKind::InferenceModel,
                    name: "llama".to_owned(),
                    site: site2.to_owned(),
                    traffic_weight: None,
                },
            ])
            .unwrap(),
            Arc::from("site-a"),
        )
    }

    fn make_snapshot(cluster: &str) -> RouteSnapshot {
        RouteSnapshot::from_static(
            descriptor::validate_candidates(vec![CandidateConfig {
                cluster: cluster.to_owned(),
                credential: None,
                fresh: true,
                kind: CapabilityKind::InferenceModel,
                name: "llama".to_owned(),
                site: "site-a".to_owned(),
                traffic_weight: None,
            }])
            .unwrap(),
            Arc::from("site-a"),
        )
    }

    async fn route_model(filter: &IntelligentRouteFilter, model: &str) -> Option<String> {
        let mut req = crate::test_utils::make_request(Method::POST, "/chat");
        req.headers.insert("X-Model", HeaderValue::from_str(model).unwrap());
        let mut ctx = crate::test_utils::make_filter_context(&req);
        let _unused = filter.on_request(&mut ctx).await.unwrap();
        ctx.cluster.as_deref().map(str::to_owned)
    }

    fn make_test_affinity() -> SessionAffinity {
        SessionAffinity {
            bindings: DashMap::new(),
            cookie: None,
            header: Some(HeaderName::from_static("x-session-id")),
            ttl: Duration::from_secs(3600),
        }
    }

    fn test_binding(expires: Instant) -> Binding {
        Binding {
            expires,
            kind: CapabilityKind::InferenceModel,
            name: Arc::from("llama"),
            stable_id: Arc::from("x"),
        }
    }

    fn make_affinity_filter(
        snapshot: Arc<ArcSwap<RouteSnapshot>>,
        session_affinity: Option<SessionAffinity>,
    ) -> IntelligentRouteFilter {
        IntelligentRouteFilter {
            model_header: HeaderName::from_static("x-model"),
            _reload_handle: None,
            skip_paths: Vec::new(),
            management_decision: None,
            publisher: RouteDecisionPublisher::new(),
            provider_hop_clusters: BTreeSet::new(),
            session_affinity,
            snapshot,
            reported_clusters: Vec::new(),
            snapshot_gauge: Arc::new(metrics::SnapshotOwner::new()),
        }
    }

    fn make_overlay_snapshot(candidates: &[(&str, &str)]) -> RouteSnapshot {
        let mut route_candidates = Vec::new();
        for (admission_str, cluster) in candidates {
            route_candidates.push(RouteCandidate {
                admission_state: AdmissionState::from_overlay_str(admission_str).unwrap(),
                cluster: Arc::from(*cluster),
                credential: None,
                decision: descriptor::uncredentialed_decision(cluster, cluster),
                fresh: true,
                kind: CapabilityKind::InferenceModel,
                name: Arc::from("llama"),
                rank: None,
                selection_group: None,
                traffic_weight: None,
                selection_tier: None,
                site: Arc::from("s"),
                stable_id: descriptor::default_stable_id(CapabilityKind::InferenceModel, "llama", "s", cluster),
                provider_profile: None,
            });
        }
        RouteSnapshot::from_static(route_candidates, Arc::from("site-a"))
    }

    fn make_weighted_snapshot(weight_a: u32, weight_b: u32) -> RouteSnapshot {
        let json = serde_json::json!({
            "local_site": "site-a",
            "selection_policy": {"mode": "weightedRandom"},
            "candidates": [
                {"kind": "inference_model", "name": "llama", "site": "site-a", "cluster": "c-a", "selection_group": 0, "traffic_weight": weight_a},
                {"kind": "inference_model", "name": "llama", "site": "site-b", "cluster": "c-b", "selection_group": 0, "traffic_weight": weight_b}
            ]
        });
        RouteSnapshot::from_overlay(serde_json::to_vec(&json).unwrap().as_slice()).unwrap()
    }

    fn make_empty_weighted_envelope_json() -> String {
        let overlay_payload = serde_json::json!({
            "local_site": "site-a",
            "network": "test-net",
            "selection_policy": {"mode": "weightedRandom"},
            "candidates": []
        });
        let digest = overlay::compute_semantic_digest(&overlay_payload).unwrap();
        serde_json::to_string(&serde_json::json!({
            "schema_version": "1.0.0",
            "revision": {"kind": "content_addressed", "algorithm": "sha256", "value": digest},
            "content_digest": {"algorithm": "sha256", "value": digest},
            "scope": {
                "network": "test-net",
                "gateway": "gw",
                "namespace": "ns",
                "local_site": "site-a"
            },
            "provenance": {
                "producer": "test",
                "producer_version": "0.1.0",
                "source_name": "test-net",
                "source_uid": "test-uid",
                "source_generation": 1,
                "rendered_at": "2026-10-01T00:00:00Z"
            },
            "overlay": overlay_payload
        }))
        .unwrap()
    }
}
