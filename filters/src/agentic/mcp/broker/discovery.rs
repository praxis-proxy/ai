// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Per-caller tool discovery for the `mcp` broker.
//!
//! A server with `discover: true` contributes the tools its own `tools/list`
//! returns, cached per `(caller, server)`. Servers can show different tools
//! to different callers, so every caller has its own catalog.
//!
//! Each listed tool is checked before any client sees it: it needs a name and
//! an object input schema. Which tools a caller may see and call is a policy
//! decision, made outside the broker (#2191 Phase 4). A `tool_overrides` entry
//! with the same name then replaces the description or hides the tool; it
//! never adds a tool the server did not list. Exposed names keep the server's
//! `tool_prefix`; a later server exposing a name an earlier one already
//! exposes is left out of that caller's catalog.
//!
//! A listing older than `max_age` is rediscovered before it is used again,
//! by `tools/list` and by a `tools/call` naming one of its tools. A transient
//! failure keeps serving the caller's previous listing for at most
//! [`STALE_GRACE`] more; a backend `401` or `403` drops it at once. Failures
//! are logged and counted. Cached listings are replaced whole, so `tools/list`
//! and `tools/call` routing always read one consistent listing per server.

use std::{
    collections::{HashMap, HashSet},
    ops::Deref,
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use http::HeaderMap;
use metrics::counter;
use praxis_ai_apis::mcp_session::{
    MAX_LISTING_RESPONSE_BYTES, McpListingError, McpListingLimits, McpToolPage, paginate_tools,
};
use praxis_core::subrequest::SubRequestClient;
use praxis_filter::FilterPipeline;
use tracing::{debug, warn};

use super::{
    BackendSessions, BrokerServer,
    backend::{BackendCallout, BackendInit, BackendTarget, McpBackendError},
    config::{CatalogTool, InvalidToolPolicy, ServerDiscovery, ValidatedDiscovery, validate_schema_object},
    sessions::{BackendSessionKey, CredentialFingerprint, credential_fingerprint},
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Counter of failed discoveries, labeled by server name and reason.
pub(crate) const METRIC_DISCOVERY_FAILURES_TOTAL: &str = "praxis_ai_mcp_broker_discovery_failures_total";

/// Longest wait before a caller's failed discovery of a server is retried,
/// so requests do not each wait out the deadline on a server that is down.
/// Capped by `discovery.max_age_ms`.
const FAILURE_RETRY_INTERVAL: Duration = Duration::from_secs(30);

/// How long past `max_age` a listing is still served while its rediscovery
/// fails. Reads and retries do not extend it.
pub(crate) const STALE_GRACE: Duration = Duration::from_secs(30);

// -----------------------------------------------------------------------------
// CatalogCaller
// -----------------------------------------------------------------------------

/// Whose catalog a discovered listing belongs to.
///
/// Today this is the fingerprint of the forwarded credential headers, the
/// same value backend sessions are bound to. Once the policy filter publishes
/// a verified identity (#2191 Phase 4), build it from that identity instead,
/// so a refreshed or re-minted token keeps the caller's catalog.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct CatalogCaller(CredentialFingerprint);

impl CatalogCaller {
    /// The caller presenting `forwarded` credential headers.
    pub(crate) fn from_forwarded(forwarded: &HeaderMap) -> Self {
        Self(credential_fingerprint(forwarded))
    }
}

// -----------------------------------------------------------------------------
// Catalog Snapshots
// -----------------------------------------------------------------------------

/// One server's tools as one caller sees them, in listing order.
pub(crate) type ServerTools = Arc<[CatalogTool]>;

/// A catalog tool that keeps its server's listing alive.
pub(crate) struct ToolRef {
    /// The listing holding the tool.
    tools: ServerTools,
    /// Index of the tool in `tools`.
    index: usize,
}

impl Deref for ToolRef {
    type Target = CatalogTool;

    #[expect(
        clippy::indexing_slicing,
        reason = "the index comes from a search of the same listing"
    )]
    fn deref(&self) -> &CatalogTool {
        &self.tools[self.index]
    }
}

/// The tools one caller sees, grouped by server in configuration order.
#[derive(Clone, Debug, Default)]
pub(crate) struct CallerCatalog {
    /// Each contributing server's listing.
    servers: Vec<ServerTools>,
    /// Whether a listing is older than `max_age`, served while its
    /// rediscovery fails.
    stale: bool,
    /// Servers whose most recent discovery for the caller failed.
    discovery_failures: Vec<ServerFailure>,
    /// Every server discovers its tools and failed with no usable listing.
    outage: bool,
}

/// A discovering server whose last discovery for the caller failed.
#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct ServerFailure {
    /// Configured server name.
    pub server: String,
    /// Stable reason label, as logged and counted.
    pub reason: &'static str,
}

impl CallerCatalog {
    /// Assemble a catalog from per-server listings in configuration order.
    ///
    /// A server exposing a name an earlier server already exposes is left
    /// out, and the collision is logged with both server names and counted.
    pub(crate) fn assemble(listings: &[ServerTools]) -> Self {
        Self {
            servers: without_collisions(listings, "tool"),
            stale: false,
            discovery_failures: Vec::new(),
            outage: false,
        }
    }

    /// Whether a listing is older than `max_age`.
    pub(crate) fn is_stale(&self) -> bool {
        self.stale
    }

    /// The failed servers when every server discovers its tools and each
    /// one's discovery failed for this caller with no listing left to serve.
    /// A server answering with an empty list is not a failure.
    pub(crate) fn outage(&self) -> Option<&[ServerFailure]> {
        self.outage.then_some(self.discovery_failures())
    }

    /// Failed discoveries for this `tools/list` response, in configuration order.
    pub(crate) fn discovery_failures(&self) -> &[ServerFailure] {
        &self.discovery_failures
    }

    /// Every tool, server by server.
    pub(crate) fn tools(&self) -> impl Iterator<Item = &CatalogTool> {
        self.servers.iter().flat_map(|listing| listing.iter())
    }

    /// Number of tools.
    pub(crate) fn len(&self) -> usize {
        self.servers.iter().map(|listing| listing.len()).sum()
    }

    /// The tool exposed as `name`.
    pub(crate) fn find(&self, name: &str) -> Option<ToolRef> {
        self.servers.iter().find_map(|listing| {
            listing
                .iter()
                .position(|tool| tool.exposed_name == name)
                .map(|index| ToolRef {
                    tools: Arc::clone(listing),
                    index,
                })
        })
    }
}

/// A listed item exposed to clients under a server-prefixed name.
pub(crate) trait Exposed {
    /// The name clients use.
    fn exposed_name(&self) -> &str;
    /// The configured name of the owning server.
    fn server_name(&self) -> &str;
}

impl Exposed for CatalogTool {
    fn exposed_name(&self) -> &str {
        &self.exposed_name
    }

    fn server_name(&self) -> &str {
        &self.server_name
    }
}

/// Keep the listings, in configuration order, whose names no earlier kept
/// listing exposes. A colliding server is left out whole, and the collision
/// is logged with both server names and counted.
fn without_collisions<T: Exposed>(listings: &[Arc<[T]>], kind: &'static str) -> Vec<Arc<[T]>> {
    let mut exposed: HashMap<&str, &str> = HashMap::new();
    let mut kept = Vec::with_capacity(listings.len());
    for listing in listings {
        let collision = listing
            .iter()
            .find_map(|item| exposed.get(item.exposed_name()).map(|owner| (*owner, item)));
        if let Some((earlier, item)) = collision {
            warn!(
                server = %item.server_name(),
                conflicting_server = %earlier,
                kind,
                "mcp discovered name already exposed by another server; server left out of the catalog"
            );
            count_failure(item.server_name(), "name_collision");
            continue;
        }
        for item in listing.iter() {
            exposed.insert(item.exposed_name(), item.server_name());
        }
        kept.push(Arc::clone(listing));
    }
    kept
}

// -----------------------------------------------------------------------------
// Prompts
// -----------------------------------------------------------------------------

/// One server's prompts as one caller sees them, in listing order.
pub(crate) type ServerPrompts = Arc<[CatalogPrompt]>;

/// A prompt discovered from a server's `prompts/list`.
#[derive(Clone, Debug)]
pub(crate) struct CatalogPrompt {
    /// Backend MCP endpoint path.
    pub backend_path: String,
    /// Backend cluster name.
    pub cluster: String,
    /// Exposed (prefixed) prompt name visible to clients.
    pub exposed_name: String,
    /// Other fields of the prompt definition (`title`, `description`,
    /// `arguments`, ...), served unchanged.
    pub fields: serde_json::Map<String, serde_json::Value>,
    /// Original prompt name on the backend.
    pub original_name: String,
    /// Backend server name from config.
    pub server_name: String,
}

impl Exposed for CatalogPrompt {
    fn exposed_name(&self) -> &str {
        &self.exposed_name
    }

    fn server_name(&self) -> &str {
        &self.server_name
    }
}

impl CatalogPrompt {
    /// The prompt as a `prompts/list` entry, under its exposed name.
    pub(crate) fn to_json(&self) -> serde_json::Value {
        let mut definition = self.fields.clone();
        definition.insert("name".to_owned(), serde_json::Value::String(self.exposed_name.clone()));
        serde_json::Value::Object(definition)
    }
}

/// The prompts one caller sees, grouped by server in configuration order.
#[derive(Clone, Debug, Default)]
pub(crate) struct PromptCatalog {
    /// Each contributing server's listing.
    servers: Vec<ServerPrompts>,
    /// Whether a listing is older than `max_age`, served while its
    /// rediscovery fails.
    pub stale: bool,
    /// Servers whose most recent discovery for the caller failed.
    pub failures: Vec<ServerFailure>,
}

impl PromptCatalog {
    /// Every prompt, server by server.
    pub(crate) fn prompts(&self) -> impl Iterator<Item = &CatalogPrompt> {
        self.servers.iter().flat_map(|listing| listing.iter())
    }

    /// The prompt exposed as `name`.
    pub(crate) fn find(&self, name: &str) -> Option<&CatalogPrompt> {
        self.prompts().find(|prompt| prompt.exposed_name == name)
    }

    /// Whether no server contributed a listing and at least one failed.
    pub(crate) fn is_outage(&self) -> bool {
        self.servers.is_empty() && !self.failures.is_empty()
    }
}

/// Build the caller-visible prompts of one server from its listing.
///
/// A prompt without a non-empty string `name`, or with a `description` that
/// is not a string or `arguments` that is not an array of objects, is left
/// out; a name listed twice fails the listing.
///
/// # Errors
///
/// Returns [`DiscoveryError::DuplicateTool`] for a name listed twice.
pub(crate) fn build_server_prompts(
    server: ListedServer<'_>,
    listing: Vec<serde_json::Value>,
) -> Result<ServerPrompts, DiscoveryError> {
    let mut seen = HashSet::with_capacity(listing.len());
    let mut prompts = Vec::with_capacity(listing.len());
    for definition in listing {
        let Some(prompt) = vet_prompt(server, definition) else {
            debug!(server = %server.name, "mcp discovered prompt left out: invalid definition");
            continue;
        };
        if !seen.insert(prompt.original_name.clone()) {
            return Err(DiscoveryError::DuplicateTool);
        }
        prompts.push(prompt);
    }
    Ok(Arc::from(prompts))
}

/// Vet one listed prompt and turn it into a catalog entry.
fn vet_prompt(server: ListedServer<'_>, definition: serde_json::Value) -> Option<CatalogPrompt> {
    let serde_json::Value::Object(mut fields) = definition else {
        return None;
    };
    let serde_json::Value::String(name) = fields.remove("name")? else {
        return None;
    };
    let valid_description = fields.get("description").is_none_or(serde_json::Value::is_string);
    let valid_arguments = fields.get("arguments").is_none_or(|arguments| {
        arguments
            .as_array()
            .is_some_and(|arguments| arguments.iter().all(serde_json::Value::is_object))
    });
    if name.is_empty() || !valid_description || !valid_arguments {
        return None;
    }
    Some(CatalogPrompt {
        backend_path: server.path.to_owned(),
        cluster: server.cluster.to_owned(),
        exposed_name: server
            .tool_prefix
            .map_or_else(|| name.clone(), |prefix| format!("{prefix}{name}")),
        fields,
        original_name: name,
        server_name: server.name.to_owned(),
    })
}

// -----------------------------------------------------------------------------
// DiscoveryCache
// -----------------------------------------------------------------------------

/// One cached listing of `T` items.
#[derive(Debug)]
struct CacheEntry<T> {
    /// When the listing was discovered.
    discovered_at: Instant,
    /// Last time a request read it, for eviction when the cache is full.
    last_used: Instant,
    /// No rediscovery before this instant, set after a failure.
    retry_at: Option<Instant>,
    /// The last good listing; `None` when no discovery has succeeded or a
    /// backend refused the caller.
    tools: Option<Arc<[T]>>,
    /// Reason the last discovery failed; `None` after a success.
    failure: Option<&'static str>,
}

/// State behind the cache lock.
#[derive(Debug)]
struct CacheInner<T> {
    /// Listings by caller and server index.
    entries: HashMap<(CatalogCaller, usize), CacheEntry<T>>,
    /// Last sweep of unusable entries.
    last_sweep: Instant,
}

/// A cached listing and whether it needs rediscovery.
pub(crate) struct Cached<T = CatalogTool> {
    /// The listing, while it may still be served.
    pub tools: Option<Arc<[T]>>,
    /// Whether it was discovered less than `max_age` ago, or a recent
    /// failure defers the next attempt.
    pub fresh: bool,
    /// Whether `tools` is older than `max_age`.
    pub stale: bool,
    /// Reason the last discovery failed, when no listing may be served.
    pub failure: Option<&'static str>,
    /// When `tools` may no longer be served.
    pub served_until: Option<Instant>,
}

/// Bounded per-caller listing cache.
///
/// A listing older than `max_age` is rediscovered on the caller's next
/// request. A failed rediscovery defers the next attempt by
/// [`FAILURE_RETRY_INTERVAL`], at most `max_age`, and keeps serving the
/// listing until [`STALE_GRACE`] past `max_age`. Entries that can no longer be
/// served or retried are swept. Inserting into a full cache drops the least
/// recently read listing. The cache is per filter instance, so a reload
/// starts empty.
#[derive(Debug)]
pub(crate) struct DiscoveryCache<T = CatalogTool> {
    /// Entries and sweep bookkeeping.
    inner: Mutex<CacheInner<T>>,
    /// Rediscovery age.
    max_age: Duration,
    /// Maximum number of entries.
    max_entries: usize,
}

impl<T> DiscoveryCache<T> {
    /// Create an empty cache.
    pub(crate) fn new(max_entries: usize, max_age: Duration) -> Self {
        Self {
            inner: Mutex::new(CacheInner {
                entries: HashMap::new(),
                last_sweep: Instant::now(),
            }),
            max_age,
            max_entries,
        }
    }

    /// The caller's listing for `server`, marking it used.
    pub(crate) fn get(&self, caller: CatalogCaller, server: usize, now: Instant) -> Option<Cached<T>> {
        let mut inner = self.lock();
        self.sweep(&mut inner, now);
        let entry = inner.entries.get_mut(&(caller, server))?;
        entry.last_used = entry.last_used.max(now);
        let age = now.saturating_duration_since(entry.discovered_at);
        let usable = entry.tools.is_some() && age < self.max_age.saturating_add(STALE_GRACE);
        let cached = Cached {
            tools: entry.tools.as_ref().filter(|_| usable).map(Arc::clone),
            fresh: entry.retry_at.is_some_and(|retry_at| now < retry_at)
                || (entry.tools.is_some() && age < self.max_age),
            stale: usable && age >= self.max_age,
            failure: entry.failure.filter(|_| !usable),
            served_until: usable
                .then(|| {
                    entry
                        .discovered_at
                        .checked_add(self.max_age.saturating_add(STALE_GRACE))
                })
                .flatten(),
        };
        drop(inner);
        Some(cached)
    }

    /// Replace the caller's listing for `server`.
    pub(crate) fn store(&self, caller: CatalogCaller, server: usize, tools: Arc<[T]>, now: Instant) {
        let mut inner = self.lock();
        self.make_room(&mut inner, (caller, server), now);
        inner.entries.insert(
            (caller, server),
            CacheEntry {
                discovered_at: now,
                last_used: now,
                retry_at: None,
                tools: Some(tools),
                failure: None,
            },
        );
    }

    /// Record a failed discovery and defer the caller's next attempt for
    /// `server`. With `revoked`, the backend refused the caller, so its
    /// listing is dropped; otherwise the last good listing is kept.
    pub(crate) fn defer(&self, caller: CatalogCaller, server: usize, error: &DiscoveryError, now: Instant) {
        let revoked = error.revokes();
        let retry_at = now.checked_add(FAILURE_RETRY_INTERVAL.min(self.max_age));
        let mut inner = self.lock();
        self.make_room(&mut inner, (caller, server), now);
        let entry = inner.entries.entry((caller, server)).or_insert(CacheEntry {
            discovered_at: now,
            last_used: now,
            retry_at: None,
            tools: None,
            failure: None,
        });
        entry.retry_at = retry_at;
        entry.failure = Some(error.reason());
        if revoked {
            entry.tools = None;
        }
        drop(inner);
    }

    /// Sweep unusable entries, then free one entry when `key` is new and the
    /// cache is full, dropping the least recently read listing.
    fn make_room(&self, inner: &mut CacheInner<T>, key: (CatalogCaller, usize), now: Instant) {
        self.sweep(inner, now);
        if inner.entries.contains_key(&key) || inner.entries.len() < self.max_entries {
            return;
        }
        let oldest = inner
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, _)| *key);
        if let Some(oldest) = oldest {
            inner.entries.remove(&oldest);
        }
    }

    /// Number of cached listings.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lock().entries.len()
    }

    /// Drop entries that can no longer be served and defer no retry, at
    /// most once per `max_age`.
    fn sweep(&self, inner: &mut CacheInner<T>, now: Instant) {
        if now.saturating_duration_since(inner.last_sweep) < self.max_age {
            return;
        }
        inner.last_sweep = now;
        let served_for = self.max_age.saturating_add(STALE_GRACE);
        inner.entries.retain(|_, entry| {
            entry.retry_at.is_some_and(|retry_at| now < retry_at)
                || (entry.tools.is_some() && now.saturating_duration_since(entry.discovered_at) < served_for)
        });
    }

    /// Lock the entries, recovering from a poisoned lock: every mutation
    /// completes before any fallible step.
    fn lock(&self) -> MutexGuard<'_, CacheInner<T>> {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

// -----------------------------------------------------------------------------
// Errors
// -----------------------------------------------------------------------------

/// Why one server's discovery failed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum DiscoveryError {
    /// The session or a `tools/list` exchange failed.
    Backend(McpBackendError),
    /// The server listed more tools than `discovery.max_tools`, or did not
    /// finish within the page cap.
    TooManyTools,
    /// The listing exceeded the cumulative byte cap.
    ListingTooLarge,
    /// The server listed one tool name twice.
    DuplicateTool,
    /// A listed tool is invalid under `invalid_tool_policy: reject_server`.
    InvalidTool,
}

impl DiscoveryError {
    /// Whether the backend refused the caller's credential, so the caller's
    /// listing must not be served any longer.
    pub(crate) fn revokes(&self) -> bool {
        matches!(self, Self::Backend(McpBackendError::Rejected { status: 401 | 403 }))
    }

    /// Stable, credential-free reason label for logs and metrics.
    pub(crate) fn reason(&self) -> &'static str {
        match self {
            Self::Backend(error) => error.reason(),
            Self::TooManyTools => "too_many_tools",
            Self::ListingTooLarge => "listing_too_large",
            Self::DuplicateTool => "duplicate_tool",
            Self::InvalidTool => "invalid_tool",
        }
    }
}

impl From<McpListingError<McpBackendError>> for DiscoveryError {
    fn from(error: McpListingError<McpBackendError>) -> Self {
        match error {
            McpListingError::Page(error) => Self::Backend(error),
            McpListingError::TooManyTools { .. } => Self::TooManyTools,
            McpListingError::TooLarge { .. } => Self::ListingTooLarge,
        }
    }
}

/// Log and count one failed discovery.
pub(crate) fn record_failure(server: &str, error: &DiscoveryError) {
    if error.revokes() {
        warn!(
            server = %server,
            reason = error.reason(),
            "mcp tool discovery refused; the caller's tools for the server are dropped"
        );
    } else {
        warn!(
            server = %server,
            reason = error.reason(),
            "mcp tool discovery failed; the caller keeps its previous tools for the server briefly, if any"
        );
    }
    count_failure(server, error.reason());
}

/// Count one failed discovery.
fn count_failure(server: &str, reason: &'static str) {
    counter!(METRIC_DISCOVERY_FAILURES_TOTAL, "server" => server.to_owned(), "reason" => reason).increment(1);
}

// -----------------------------------------------------------------------------
// Listing
// -----------------------------------------------------------------------------

/// How a `tools/list` page is sent.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ListingScope<'a> {
    /// Inside the caller's backend session (current profile).
    Session(&'a BackendInit),
    /// Without a session, at the given protocol version (stateless profile).
    Stateless {
        /// Protocol version the request declares.
        protocol_version: &'a str,
    },
}

/// Fetches one `tools/list` page from a backend server.
///
/// Implementations must bound every response they read. Each tool is
/// returned as its JSON object.
#[async_trait]
pub(crate) trait McpToolPages: Send + Sync {
    /// Request the page at `cursor` (`None` for the first page).
    async fn list_tools_page(
        &self,
        target: BackendTarget<'_>,
        scope: ListingScope<'_>,
        cursor: Option<String>,
        callout: &BackendCallout,
    ) -> Result<McpToolPage<serde_json::Value>, McpBackendError>;

    /// Request the `prompts/list` page at `cursor` (`None` for the first
    /// page). Each prompt is returned as its JSON object in `tools`.
    async fn list_prompts_page(
        &self,
        target: BackendTarget<'_>,
        scope: ListingScope<'_>,
        cursor: Option<String>,
        callout: &BackendCallout,
    ) -> Result<McpToolPage<serde_json::Value>, McpBackendError>;

    /// The outbound chain the pages are fetched through; `None` for a
    /// transport without one.
    fn chain(&self) -> Option<&FilterPipeline> {
        None
    }

    /// Visit the outbound chain the pages are fetched through, so server
    /// runtime resources reach it. Called only during configuration.
    fn visit_nested_pipelines(&mut self, _visitor: &mut dyn FnMut(&mut FilterPipeline)) {}
}

/// Fetch a server's complete listing within `limits`.
pub(crate) async fn list_server_tools(
    pages: &dyn McpToolPages,
    target: BackendTarget<'_>,
    scope: ListingScope<'_>,
    callout: &BackendCallout,
    limits: McpListingLimits,
) -> Result<Vec<serde_json::Value>, DiscoveryError> {
    let fetch_page = |cursor| pages.list_tools_page(target, scope, cursor, callout);
    Box::pin(paginate_tools(limits, fetch_page))
        .await
        .map_err(DiscoveryError::from)
}

/// Fetch a server's complete `prompts/list` listing within `limits`.
pub(crate) async fn list_server_prompts(
    pages: &dyn McpToolPages,
    target: BackendTarget<'_>,
    scope: ListingScope<'_>,
    callout: &BackendCallout,
    limits: McpListingLimits,
) -> Result<Vec<serde_json::Value>, DiscoveryError> {
    let fetch_page = |cursor| pages.list_prompts_page(target, scope, cursor, callout);
    Box::pin(paginate_tools(limits, fetch_page))
        .await
        .map_err(DiscoveryError::from)
}

/// Run `discover` for every server index at once, so each one has the whole
/// deadline. Fan-out is bounded by the configured server count.
pub(crate) async fn discover_concurrently<F, Fut, T>(servers: Vec<usize>, discover: F) -> Vec<(usize, T)>
where
    F: Fn(usize) -> Fut + Send + Sync,
    Fut: Future<Output = T> + Send,
    T: Send,
{
    futures::future::join_all(servers.into_iter().map(|server| {
        let run = discover(server);
        async move { (server, run.await) }
    }))
    .await
}

// -----------------------------------------------------------------------------
// Vetting
// -----------------------------------------------------------------------------

/// Identity of the server a listing came from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ListedServer<'a> {
    /// Index in configuration order.
    pub index: usize,
    /// Configured server name.
    pub name: &'a str,
    /// Backend cluster.
    pub cluster: &'a str,
    /// Backend MCP path.
    pub path: &'a str,
    /// Prefix added to every exposed name.
    pub tool_prefix: Option<&'a str>,
}

/// Build the caller-visible tools of one server from its listing.
///
/// Checks each listed tool and applies the overrides. Invalid and hidden
/// tools are left out; an invalid tool fails the whole listing under
/// `invalid_tool_policy: reject_server`, and a name listed twice always does.
///
/// # Errors
///
/// Returns [`DiscoveryError::DuplicateTool`] or
/// [`DiscoveryError::InvalidTool`].
pub(crate) fn build_server_tools(
    server: ListedServer<'_>,
    settings: &ServerDiscovery,
    listing: Vec<serde_json::Value>,
) -> Result<ServerTools, DiscoveryError> {
    let mut seen = HashSet::with_capacity(listing.len());
    let mut tools = Vec::with_capacity(listing.len());
    for definition in listing {
        let tool = match vet_tool(server, settings, definition) {
            Ok(tool) => tool,
            Err(rejection) => {
                debug!(server = %server.name, reason = rejection.reason(), "mcp discovered tool left out");
                if matches!(rejection, ToolRejection::Invalid(_))
                    && settings.invalid_tool_policy == InvalidToolPolicy::RejectServer
                {
                    return Err(DiscoveryError::InvalidTool);
                }
                if let ToolRejection::Hidden(name) = rejection {
                    // Still a listed name: a later duplicate must fail.
                    if !seen.insert(name) {
                        return Err(DiscoveryError::DuplicateTool);
                    }
                }
                continue;
            },
        };
        if !seen.insert(tool.original_name.clone()) {
            return Err(DiscoveryError::DuplicateTool);
        }
        tools.push(tool);
    }
    Ok(Arc::from(tools))
}

/// Why a listed tool is left out.
enum ToolRejection {
    /// The definition is not a valid MCP tool.
    Invalid(&'static str),
    /// An override hides it.
    Hidden(String),
}

impl ToolRejection {
    /// Stable reason label for logs.
    fn reason(&self) -> &'static str {
        match self {
            Self::Invalid(reason) => reason,
            Self::Hidden(_) => "hidden",
        }
    }
}

/// Vet one listed tool and turn it into a catalog entry.
#[expect(clippy::too_many_lines, reason = "linear field checks with early returns")]
fn vet_tool(
    server: ListedServer<'_>,
    settings: &ServerDiscovery,
    definition: serde_json::Value,
) -> Result<CatalogTool, ToolRejection> {
    let serde_json::Value::Object(mut fields) = definition else {
        return Err(ToolRejection::Invalid("tool_not_object"));
    };
    let Some(serde_json::Value::String(name)) = fields.remove("name") else {
        return Err(ToolRejection::Invalid("missing_name"));
    };
    if name.is_empty() {
        return Err(ToolRejection::Invalid("missing_name"));
    }
    let override_entry = settings.overrides.get(&name);
    if override_entry.is_some_and(|entry| entry.hidden) {
        return Err(ToolRejection::Hidden(name));
    }
    let Some(input_schema) = fields.remove("inputSchema") else {
        return Err(ToolRejection::Invalid("missing_input_schema"));
    };
    if validate_schema_object("inputSchema", &input_schema).is_err() {
        return Err(ToolRejection::Invalid("invalid_input_schema"));
    }
    let listed_description = match fields.remove("description") {
        None => None,
        Some(serde_json::Value::String(description)) => Some(description),
        Some(_) => return Err(ToolRejection::Invalid("invalid_description")),
    };
    let annotations = fields.remove("annotations");
    let exposed_name = server
        .tool_prefix
        .map_or_else(|| name.clone(), |prefix| format!("{prefix}{name}"));
    Ok(CatalogTool {
        annotations,
        backend_path: server.path.to_owned(),
        cluster: server.cluster.to_owned(),
        description: override_entry
            .and_then(|entry| entry.description.clone())
            .or(listed_description),
        exposed_name,
        extra: fields,
        input_schema,
        original_name: name,
        server_index: server.index,
        server_name: server.name.to_owned(),
    })
}

// -----------------------------------------------------------------------------
// Discovery
// -----------------------------------------------------------------------------

/// Per-caller discovery runtime of one broker instance.
pub(crate) struct Discovery {
    /// Cached listings.
    cache: DiscoveryCache,
    /// Cached prompt listings, for servers with `discover_prompts`.
    prompt_cache: DiscoveryCache<CatalogPrompt>,
    /// Bounds on one server's listing.
    limits: McpListingLimits,
    /// Per-server settings in configuration order; `None` without discovery.
    servers: Vec<Option<ServerDiscovery>>,
    /// Stateless-profile transport settings.
    stateless: Option<StatelessTransport>,
    /// Deadline for one request's discovery of every server it needs.
    timeout: Duration,
}

/// Stateless-profile discovery transport. Current-profile discovery lists
/// through the backend session runtime's client instead.
struct StatelessTransport {
    /// Transport used when the request context exposes no shared client.
    fallback_client: Option<SubRequestClient>,
    /// Fetches `tools/list` pages through the discovery chain.
    pages: Arc<dyn McpToolPages>,
}

/// How a request's discovery callout is built.
#[derive(Clone, Copy)]
pub(crate) struct CalloutSettings<'a> {
    /// Transport used when the request context exposes no shared client.
    pub fallback_client: Option<&'a SubRequestClient>,
    /// Client headers copied onto discovery exchanges.
    pub forward_headers: &'a [http::HeaderName],
    /// Deadline shared by every discovery of the request.
    pub budget: Duration,
}

/// The parts of the broker a discovery run reads.
#[derive(Clone, Copy)]
pub(crate) struct BrokerView<'a> {
    /// Configured servers in configuration order.
    pub servers: &'a [BrokerServer],
    /// Each server's static tools, in configuration order.
    pub static_tools: &'a [ServerTools],
}

/// Request-scoped facts discovery runs with.
pub(crate) struct DiscoveryRun<'a> {
    /// Callout carrying the caller's forwarded credential and the deadline.
    pub callout: BackendCallout,
    /// Profile-specific scope.
    pub scope: RunScope<'a>,
}

/// Where a request's discoveries run.
#[derive(Clone, Copy)]
pub(crate) enum RunScope<'a> {
    /// In the caller's backend sessions of `gateway`.
    Session {
        /// Backend session runtime.
        backend: &'a BackendSessions,
        /// Client gateway session id.
        gateway: &'a str,
        /// Protocol version offered to backends.
        version: &'a str,
    },
    /// Without a session, at the request's protocol version.
    Stateless {
        /// Protocol version the request declares.
        version: &'a str,
    },
}

/// The caller's current listings and the servers that need discovery.
pub(crate) struct CallerListings {
    /// Whose listings these are.
    caller: CatalogCaller,
    /// Each server's cached listing, in configuration order.
    listings: Vec<Option<ServerTools>>,
    /// Discovering servers with no listing younger than `max_age`.
    pub needed: Vec<usize>,
    /// Servers whose listing is older than `max_age`.
    stale: Vec<usize>,
    /// Each server's last discovery failure while it has no listing, in
    /// configuration order.
    failures: Vec<Option<&'static str>>,
    /// When each server's listing may no longer be served, in configuration
    /// order.
    served_until: Vec<Option<Instant>>,
}

impl Discovery {
    /// Build the runtime from validated settings. `stateless_pages` fetches
    /// stateless-profile listings and is ignored without stateless settings.
    pub(crate) fn new(
        settings: &ValidatedDiscovery,
        stateless_pages: Option<Arc<dyn McpToolPages>>,
        fallback_client: Option<SubRequestClient>,
    ) -> Self {
        Self {
            cache: DiscoveryCache::new(settings.max_entries, settings.max_age),
            prompt_cache: DiscoveryCache::new(settings.max_entries, settings.max_age),
            limits: McpListingLimits {
                max_tools: settings.max_tools,
                max_bytes: MAX_LISTING_RESPONSE_BYTES,
            },
            servers: settings.servers.clone(),
            stateless: settings
                .stateless
                .as_ref()
                .and(stateless_pages)
                .map(|pages| StatelessTransport { fallback_client, pages }),
            timeout: settings.timeout,
        }
    }

    /// Visit the stateless discovery chain. Current-profile discovery runs
    /// through the backend session chain, which the backend runtime visits.
    pub(crate) fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        let Some(stateless) = self.stateless.as_mut() else {
            return;
        };
        if let Some(pages) = Arc::get_mut(&mut stateless.pages) {
            pages.visit_nested_pipelines(visitor);
        } else {
            debug_assert!(false, "mcp discovery chain must be uniquely owned during configuration");
        }
    }

    /// The stateless discovery chain, when this broker binds one.
    pub(crate) fn stateless_chain(&self) -> Option<&FilterPipeline> {
        self.stateless.as_ref()?.pages.chain()
    }

    /// Deadline for one request's discovery of every server it needs.
    pub(crate) fn timeout(&self) -> Duration {
        self.timeout
    }

    /// The stateless-profile callout settings: no forwarded client header,
    /// the discovery deadline, and the transport used when the request
    /// exposes none. `None` for the current profile, whose discovery runs
    /// with `backend_sessions`.
    pub(crate) fn stateless_transport(&self) -> Option<CalloutSettings<'_>> {
        self.stateless.as_ref().map(|stateless| CalloutSettings {
            fallback_client: stateless.fallback_client.as_ref(),
            forward_headers: &[],
            budget: self.timeout,
        })
    }

    /// The caller's cached listings, marking them used.
    pub(crate) fn cached(&self, forwarded: &HeaderMap) -> CallerListings {
        let caller = CatalogCaller::from_forwarded(forwarded);
        let now = Instant::now();
        let mut listings = Vec::with_capacity(self.servers.len());
        let mut failures = Vec::with_capacity(self.servers.len());
        let mut served_until = Vec::with_capacity(self.servers.len());
        let mut needed = Vec::new();
        let mut stale = Vec::new();
        for (index, settings) in self.servers.iter().enumerate() {
            let cached = settings.as_ref().and_then(|_| self.cache.get(caller, index, now));
            if settings.is_some() && !cached.as_ref().is_some_and(|cached| cached.fresh) {
                needed.push(index);
            }
            if cached.as_ref().is_some_and(|cached| cached.stale) {
                stale.push(index);
            }
            failures.push(cached.as_ref().and_then(|cached| cached.failure));
            served_until.push(cached.as_ref().and_then(|cached| cached.served_until));
            listings.push(cached.and_then(|cached| cached.tools));
        }
        CallerListings {
            caller,
            listings,
            needed,
            stale,
            failures,
            served_until,
        }
    }

    /// Discover every needed server at once and cache each listing that
    /// passes vetting. A failure is logged and counted; the server keeps its
    /// previous listing within [`STALE_GRACE`], unless the backend refused
    /// the caller.
    pub(crate) async fn discover(&self, view: BrokerView<'_>, run: &DiscoveryRun<'_>, listings: &mut CallerListings) {
        let needed = std::mem::take(&mut listings.needed);
        let results = discover_concurrently(needed, |index| self.discover_server(view, run, index)).await;
        let now = Instant::now();
        for (index, result) in results {
            match result.and_then(|listing| self.vet_listing(view, index, listing)) {
                Ok(tools) => {
                    self.cache.store(listings.caller, index, Arc::clone(&tools), now);
                    listings.stale.retain(|stale| *stale != index);
                    if let Some(slot) = listings.listings.get_mut(index) {
                        *slot = Some(tools);
                    }
                    listings.set_failure(index, None);
                },
                Err(error) => {
                    self.cache.defer(listings.caller, index, &error, now);
                    if error.revokes() || listings.expired(index, now) {
                        listings.drop_listing(index);
                    }
                    listings.set_failure(index, Some(error.reason()));
                    record_server_failure(view, index, &error);
                },
            }
        }
    }

    /// Log, count, and defer every needed server as failed with `error`.
    pub(crate) fn fail_needed(&self, view: BrokerView<'_>, listings: &mut CallerListings, error: &DiscoveryError) {
        let now = Instant::now();
        for index in std::mem::take(&mut listings.needed) {
            self.cache.defer(listings.caller, index, error, now);
            if error.revokes() || listings.expired(index, now) {
                listings.drop_listing(index);
            }
            listings.set_failure(index, Some(error.reason()));
            record_server_failure(view, index, error);
        }
    }

    /// The caller's catalog. A `tools/list` response also reports discovery failures.
    pub(crate) fn catalog(
        &self,
        view: BrokerView<'_>,
        listings: &CallerListings,
        report_failures: bool,
    ) -> CallerCatalog {
        let mut catalog = listings.catalog(view);
        if report_failures {
            catalog.discovery_failures = listings.discovery_failures(view);
            catalog.outage = self.servers.iter().all(Option::is_some)
                && listings.listings.iter().all(Option::is_none)
                && catalog.discovery_failures.len() == view.servers.len();
        }
        catalog
    }

    /// Discover one server's listing.
    #[expect(clippy::too_many_lines, reason = "one match over the two profiles")]
    async fn discover_server(
        &self,
        view: BrokerView<'_>,
        run: &DiscoveryRun<'_>,
        index: usize,
    ) -> Result<Vec<serde_json::Value>, DiscoveryError> {
        let server = view
            .servers
            .get(index)
            .ok_or(DiscoveryError::Backend(McpBackendError::Transport))?;
        let target = BackendTarget {
            cluster: &server.cluster,
            path: &server.path,
        };
        match run.scope {
            RunScope::Session {
                backend,
                gateway,
                version,
            } => {
                let key = BackendSessionKey {
                    gateway_session: Box::from(gateway),
                    server: index,
                };
                let session = SessionListing {
                    backend,
                    key: &key,
                    version,
                };
                Box::pin(session.list(backend.pages(), target, &run.callout, self.limits)).await
            },
            RunScope::Stateless { version } => {
                let scope = ListingScope::Stateless {
                    protocol_version: version,
                };
                let stateless = self
                    .stateless
                    .as_ref()
                    .ok_or(DiscoveryError::Backend(McpBackendError::Transport))?;
                list_server_tools(&*stateless.pages, target, scope, &run.callout, self.limits).await
            },
        }
    }

    /// Whether any server discovers its prompts.
    pub(crate) fn lists_prompts(&self) -> bool {
        self.servers.iter().flatten().any(|settings| settings.prompts)
    }

    /// The prompts the caller of `run` sees.
    ///
    /// Servers with `discover_prompts` whose listing for the caller is
    /// missing or older than `max_age` are discovered first, all at once.
    /// With `wanted`, only the server exposing that name is refreshed when
    /// the cached prompts expose it. A failed rediscovery keeps the previous
    /// listing for the cache's grace, unless the backend refused the caller.
    pub(crate) async fn prompts(
        &self,
        view: BrokerView<'_>,
        run: &PromptRun<'_>,
        wanted: Option<&str>,
    ) -> PromptCatalog {
        let mut listings = self.cached_prompts(view, run.caller);
        if let Some(owner) = wanted.and_then(|name| listings.owner_of(name)) {
            listings.needed.retain(|index| *index == owner);
        }
        let needed = std::mem::take(&mut listings.needed);
        let results = discover_concurrently(needed, |index| self.discover_prompts(view, run, index)).await;
        for (index, result) in results {
            self.record_prompts(view, &mut listings, index, result);
        }
        listings.catalog()
    }

    /// Cache and apply the outcome of discovering the prompts of `index`.
    fn record_prompts(
        &self,
        view: BrokerView<'_>,
        listings: &mut PromptListings,
        index: usize,
        result: Result<Vec<serde_json::Value>, DiscoveryError>,
    ) {
        let (caller, now) = (listings.caller, Instant::now());
        let server = view.servers.get(index).map(|server| server.name.as_str());
        listings
            .failures
            .retain(|earlier| server != Some(earlier.server.as_str()));
        match result.and_then(|listing| vet_prompts(view, index, listing)) {
            Ok(prompts) => {
                self.prompt_cache.store(caller, index, Arc::clone(&prompts), now);
                listings.set(index, Some(prompts));
            },
            Err(error) => {
                self.prompt_cache.defer(caller, index, &error, now);
                if error.revokes() {
                    listings.set(index, None);
                }
                let failure = server_failure(view, index, error.reason());
                warn!(server = %failure.server, reason = failure.reason, "mcp prompt discovery failed");
                count_failure(&failure.server, failure.reason);
                listings.failures.push(failure);
            },
        }
    }

    /// The caller's cached prompt listings and the servers needing discovery.
    fn cached_prompts(&self, view: BrokerView<'_>, caller: CatalogCaller) -> PromptListings {
        let now = Instant::now();
        let mut listings = PromptListings {
            caller,
            listings: vec![None; self.servers.len()],
            stale: vec![false; self.servers.len()],
            failures: Vec::new(),
            needed: Vec::new(),
        };
        let prompt_servers = self
            .servers
            .iter()
            .enumerate()
            .filter(|(_, s)| s.as_ref().is_some_and(|s| s.prompts));
        for (index, _) in prompt_servers {
            let cached = self.prompt_cache.get(caller, index, now);
            if let Some(cached) = &cached {
                listings.set(index, cached.tools.clone());
                if let Some(stale) = listings.stale.get_mut(index) {
                    *stale = cached.stale;
                }
                listings
                    .failures
                    .extend(cached.failure.map(|reason| server_failure(view, index, reason)));
            }
            if !cached.is_some_and(|cached| cached.fresh) {
                listings.needed.push(index);
            }
        }
        listings
    }

    /// Fetch the `prompts/list` listing of server `index`.
    async fn discover_prompts(
        &self,
        view: BrokerView<'_>,
        run: &PromptRun<'_>,
        index: usize,
    ) -> Result<Vec<serde_json::Value>, DiscoveryError> {
        let (Some(callout), Some(server), Some(stateless)) =
            (run.callout, view.servers.get(index), self.stateless.as_ref())
        else {
            return Err(DiscoveryError::Backend(McpBackendError::Transport));
        };
        let target = BackendTarget {
            cluster: &server.cluster,
            path: &server.path,
        };
        let scope = ListingScope::Stateless {
            protocol_version: run.version,
        };
        list_server_prompts(&*stateless.pages, target, scope, callout, self.limits).await
    }

    /// Vet a server's listing into its caller-visible tools.
    fn vet_listing(
        &self,
        view: BrokerView<'_>,
        index: usize,
        listing: Vec<serde_json::Value>,
    ) -> Result<ServerTools, DiscoveryError> {
        let (Some(server), Some(Some(settings))) = (view.servers.get(index), self.servers.get(index)) else {
            return Err(DiscoveryError::Backend(McpBackendError::Transport));
        };
        let listed = ListedServer {
            index,
            name: &server.name,
            cluster: &server.cluster,
            path: &server.path,
            tool_prefix: server.tool_prefix.as_deref(),
        };
        build_server_tools(listed, settings, listing)
    }
}

impl CallerListings {
    /// The first server, in configuration order, whose listing or static
    /// tools expose `name`. Unlike [`Self::catalog`], it does not resolve
    /// collisions, so it neither logs nor counts them.
    pub(crate) fn owner_of(&self, view: BrokerView<'_>, name: &str) -> Option<usize> {
        view.static_tools
            .iter()
            .zip(&self.listings)
            .position(|(static_tools, listing)| {
                listing
                    .as_ref()
                    .unwrap_or(static_tools)
                    .iter()
                    .any(|tool| tool.exposed_name == name)
            })
    }

    /// Limit discovery to `server`, when it needs one: a `tools/call` waits
    /// only on the server that owns the tool it names.
    pub(crate) fn only(&mut self, server: usize) {
        self.needed.retain(|needed| *needed == server);
    }

    /// Whether any listing in the catalog is older than `max_age`.
    pub(crate) fn has_stale(&self) -> bool {
        !self.stale.is_empty()
    }

    /// Whether the listing of `server` read at the start of the request has
    /// outlived its grace by `now`, while its rediscovery ran.
    fn expired(&self, server: usize, now: Instant) -> bool {
        self.served_until
            .get(server)
            .copied()
            .flatten()
            .is_some_and(|until| now >= until)
    }

    /// Record the outcome of the latest discovery of `server`.
    fn set_failure(&mut self, server: usize, reason: Option<&'static str>) {
        if let Some(slot) = self.failures.get_mut(server) {
            *slot = reason;
        }
    }

    /// Failed discoveries, including attempts deferred during the retry interval.
    fn discovery_failures(&self, view: BrokerView<'_>) -> Vec<ServerFailure> {
        view.servers
            .iter()
            .zip(&self.failures)
            .filter_map(|(server, failure)| {
                failure.map(|reason| ServerFailure {
                    server: server.name.clone(),
                    reason,
                })
            })
            .collect()
    }

    /// Stop serving the listing of `server`.
    fn drop_listing(&mut self, server: usize) {
        if let Some(slot) = self.listings.get_mut(server) {
            *slot = None;
        }
        self.stale.retain(|stale| *stale != server);
    }

    /// The catalog from these listings. A server without discovery
    /// contributes its static tools; a discovering server without a usable
    /// listing contributes none.
    pub(crate) fn catalog(&self, view: BrokerView<'_>) -> CallerCatalog {
        let listings: Vec<ServerTools> = view
            .static_tools
            .iter()
            .zip(&self.listings)
            .map(|(static_tools, listing)| Arc::clone(listing.as_ref().unwrap_or(static_tools)))
            .collect();
        CallerCatalog {
            stale: self.has_stale(),
            ..CallerCatalog::assemble(&listings)
        }
    }
}

/// Request-scoped facts a prompt discovery runs with.
pub(crate) struct PromptRun<'a> {
    /// Whose listings these are.
    pub caller: CatalogCaller,
    /// Callout carrying the caller's forwarded headers and the deadline;
    /// `None` when no transport is available.
    pub callout: Option<&'a BackendCallout>,
    /// Protocol version the request declares.
    pub version: &'a str,
}

/// A caller's prompt listings during one request, in configuration order.
struct PromptListings {
    /// Whose listings these are.
    caller: CatalogCaller,
    /// Each server's listing, while it may be served.
    listings: Vec<Option<ServerPrompts>>,
    /// Whether each server's listing is older than `max_age`.
    stale: Vec<bool>,
    /// Servers whose latest discovery failed.
    failures: Vec<ServerFailure>,
    /// Servers to discover.
    needed: Vec<usize>,
}

impl PromptListings {
    /// Replace the listing of `server`; a new listing is fresh.
    fn set(&mut self, server: usize, listing: Option<ServerPrompts>) {
        if let (Some(slot), Some(stale)) = (self.listings.get_mut(server), self.stale.get_mut(server)) {
            *slot = listing;
            *stale = false;
        }
    }

    /// The first server whose listing exposes `name`.
    fn owner_of(&self, name: &str) -> Option<usize> {
        self.listings
            .iter()
            .position(|listing| listing.iter().flat_map(|l| l.iter()).any(|p| p.exposed_name == name))
    }

    /// The catalog from these listings.
    fn catalog(self) -> PromptCatalog {
        let stale = self
            .listings
            .iter()
            .zip(&self.stale)
            .any(|(listing, stale)| listing.is_some() && *stale);
        let listings: Vec<ServerPrompts> = self.listings.into_iter().flatten().collect();
        PromptCatalog {
            servers: without_collisions(&listings, "prompt"),
            stale,
            failures: self.failures,
        }
    }
}

/// Vet the prompt listing of server `index` into its caller-visible prompts.
fn vet_prompts(
    view: BrokerView<'_>,
    index: usize,
    listing: Vec<serde_json::Value>,
) -> Result<ServerPrompts, DiscoveryError> {
    let server = view
        .servers
        .get(index)
        .ok_or(DiscoveryError::Backend(McpBackendError::Transport))?;
    let listed = ListedServer {
        index,
        name: &server.name,
        cluster: &server.cluster,
        path: &server.path,
        tool_prefix: server.tool_prefix.as_deref(),
    };
    build_server_prompts(listed, listing)
}

/// A failure of server `index` for a discovery response.
fn server_failure(view: BrokerView<'_>, index: usize, reason: &'static str) -> ServerFailure {
    ServerFailure {
        server: view
            .servers
            .get(index)
            .map_or_else(String::new, |server| server.name.clone()),
        reason,
    }
}

/// Log and count a failed discovery of server `index`.
fn record_server_failure(view: BrokerView<'_>, index: usize, error: &DiscoveryError) {
    let name = view.servers.get(index).map_or("", |server| server.name.as_str());
    record_failure(name, error);
}

/// A listing run inside the caller's backend session for one server.
struct SessionListing<'a> {
    /// Backend session runtime.
    backend: &'a BackendSessions,
    /// Session map key.
    key: &'a BackendSessionKey,
    /// Protocol version offered when a session is opened.
    version: &'a str,
}

impl SessionListing<'_> {
    /// List the server's tools in the session, opening it when there is
    /// none.
    ///
    /// A backend answering `404` has ended the session: the mapping is
    /// dropped and the listing retried once on a new session.
    async fn list(
        &self,
        pages: &dyn McpToolPages,
        target: BackendTarget<'_>,
        callout: &BackendCallout,
        limits: McpListingLimits,
    ) -> Result<Vec<serde_json::Value>, DiscoveryError> {
        let mut retried = false;
        loop {
            let (slot, init) = self
                .backend
                .ensure_session(self.key, target, self.version, callout)
                .await
                .map_err(DiscoveryError::Backend)?;
            let result = list_server_tools(pages, target, ListingScope::Session(&init), callout, limits).await;
            self.backend.store.release(self.key, slot);
            match (&result, init.session_id.as_ref()) {
                (Err(DiscoveryError::Backend(McpBackendError::Rejected { status: 404 })), Some(session_id))
                    if !retried =>
                {
                    self.backend.invalidate_forwarded(
                        self.key,
                        session_id,
                        "mcp backend session expired during discovery; mapping invalidated",
                    );
                    retried = true;
                },
                _ => return result,
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::agentic::mcp::broker::config::ToolOverride;

    const WEATHER: ListedServer<'static> = ListedServer {
        index: 0,
        name: "weather",
        cluster: "weather-mcp",
        path: "/mcp",
        tool_prefix: Some("weather_"),
    };

    fn settings() -> ServerDiscovery {
        ServerDiscovery {
            invalid_tool_policy: InvalidToolPolicy::FilterOut,
            overrides: HashMap::new(),
            prompts: false,
        }
    }

    fn tool(name: &str) -> serde_json::Value {
        json!({"name": name, "description": "listed", "inputSchema": {"type": "object"}})
    }

    fn names(tools: &ServerTools) -> Vec<&str> {
        tools.iter().map(|tool| tool.exposed_name.as_str()).collect()
    }

    #[test]
    fn listed_tools_keep_the_server_prefix_and_extra_fields() {
        let mut listed = tool("get");
        listed["outputSchema"] = json!({"type": "object"});
        listed["title"] = json!("Get");
        let tools = build_server_tools(WEATHER, &settings(), vec![listed]).unwrap();
        assert_eq!(names(&tools), ["weather_get"]);
        assert_eq!(tools[0].original_name, "get");
        assert_eq!(tools[0].description.as_deref(), Some("listed"));
        assert_eq!(tools[0].extra["title"], "Get");
        assert!(tools[0].extra.contains_key("outputSchema"));
        assert!(!tools[0].extra.contains_key("name"), "the backend name is not served");
    }

    #[test]
    fn invalid_tools_are_left_out_or_fail_the_listing() {
        let listing = || {
            vec![
                tool("ok"),
                json!({"name": "no_schema"}),
                json!({"name": "array", "inputSchema": {"type": "array"}}),
                json!({"inputSchema": {"type": "object"}}),
                json!("not a tool"),
            ]
        };
        let tools = build_server_tools(WEATHER, &settings(), listing()).unwrap();
        assert_eq!(names(&tools), ["weather_ok"]);

        let strict = ServerDiscovery {
            invalid_tool_policy: InvalidToolPolicy::RejectServer,
            ..settings()
        };
        assert_eq!(
            build_server_tools(WEATHER, &strict, listing()).unwrap_err(),
            DiscoveryError::InvalidTool
        );
    }

    #[test]
    fn a_name_listed_twice_fails_the_listing() {
        let error = build_server_tools(WEATHER, &settings(), vec![tool("get"), tool("get")]).unwrap_err();
        assert_eq!(error, DiscoveryError::DuplicateTool);
    }

    #[test]
    fn overrides_change_description_and_visibility_of_listed_tools_only() {
        let mut overrides = settings();
        overrides.overrides.insert(
            "get".to_owned(),
            ToolOverride {
                description: Some("operator".to_owned()),
                hidden: false,
            },
        );
        overrides.overrides.insert(
            "secret".to_owned(),
            ToolOverride {
                description: None,
                hidden: true,
            },
        );
        overrides.overrides.insert(
            "unlisted".to_owned(),
            ToolOverride {
                description: Some("never listed".to_owned()),
                hidden: false,
            },
        );
        let tools = build_server_tools(WEATHER, &overrides, vec![tool("get"), tool("secret"), tool("plain")]).unwrap();
        assert_eq!(
            names(&tools),
            ["weather_get", "weather_plain"],
            "an override never adds a tool the server did not list"
        );
        assert_eq!(
            tools[0].description.as_deref(),
            Some("operator"),
            "the override description wins"
        );
        assert_eq!(
            tools[1].description.as_deref(),
            Some("listed"),
            "no override keeps the listed one"
        );
    }

    #[test]
    fn a_hidden_name_listed_twice_still_fails() {
        let mut hidden = settings();
        hidden.overrides.insert(
            "get".to_owned(),
            ToolOverride {
                description: None,
                hidden: true,
            },
        );
        assert_eq!(
            build_server_tools(WEATHER, &hidden, vec![tool("get"), tool("get")]).unwrap_err(),
            DiscoveryError::DuplicateTool
        );
    }

    fn listing(server: usize, server_name: &str, names: &[&str]) -> ServerTools {
        let listed = ListedServer {
            index: server,
            name: server_name,
            cluster: "c",
            path: "/mcp",
            tool_prefix: None,
        };
        let tools = names.iter().map(|name| tool(name)).collect();
        build_server_tools(listed, &settings(), tools).unwrap()
    }

    #[test]
    fn a_later_server_colliding_with_an_earlier_one_is_left_out() {
        let recorder = metrics_util::debugging::DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        let catalog = metrics::with_local_recorder(&recorder, || {
            CallerCatalog::assemble(&[
                listing(0, "first", &["search"]),
                listing(1, "second", &["fetch", "search"]),
                listing(2, "third", &["fetch"]),
            ])
        });
        let exposed: Vec<(&str, &str)> = catalog
            .tools()
            .map(|tool| (tool.server_name.as_str(), tool.exposed_name.as_str()))
            .collect();
        assert_eq!(exposed, [("first", "search"), ("third", "fetch")]);
        assert_eq!(catalog.len(), 2);
        assert_eq!(catalog.find("fetch").unwrap().server_name, "third");
        assert!(catalog.find("missing").is_none());
        let collisions: Vec<_> = snapshotter
            .snapshot()
            .into_vec()
            .into_iter()
            .filter(|(key, ..)| key.key().name() == METRIC_DISCOVERY_FAILURES_TOTAL)
            .map(|(key, ..)| {
                key.key()
                    .labels()
                    .map(|label| format!("{}={}", label.key(), label.value()))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(collisions, [["server=second", "reason=name_collision"]]);
    }

    fn caller(token: &str) -> CatalogCaller {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", token.parse().unwrap());
        CatalogCaller::from_forwarded(&headers)
    }

    #[test]
    fn a_listing_that_outlives_its_grace_during_a_failed_rediscovery_is_dropped() {
        let max_age = Duration::from_secs(1);
        let cache = DiscoveryCache::new(8, max_age);
        let start = Instant::now();
        cache.store(caller("Bearer a"), 0, listing(0, "s", &[]), start);
        let read_at = start + max_age + STALE_GRACE - Duration::from_millis(100);
        let cached = cache.get(caller("Bearer a"), 0, read_at).unwrap();
        assert!(cached.tools.is_some(), "the empty listing is still served when read");
        let listings = CallerListings {
            caller: caller("Bearer a"),
            listings: vec![cached.tools],
            needed: Vec::new(),
            stale: vec![0],
            failures: vec![None],
            served_until: vec![cached.served_until],
        };

        assert!(!listings.expired(0, read_at), "within the grace");
        let failed_at = start + max_age + STALE_GRACE + Duration::from_millis(900);
        assert!(
            listings.expired(0, failed_at),
            "past the grace when the rediscovery failed, so it cannot hide an outage"
        );
    }

    #[test]
    fn cache_is_per_caller_and_serves_an_aged_listing_only_within_the_grace() {
        let cache = DiscoveryCache::new(8, Duration::from_secs(60));
        let start = Instant::now();
        cache.store(caller("Bearer a"), 0, listing(0, "s", &["a"]), start);
        assert!(
            cache.get(caller("Bearer b"), 0, start).is_none(),
            "another caller sees nothing"
        );
        assert!(
            cache.get(caller("Bearer a"), 1, start).is_none(),
            "another server sees nothing"
        );
        let cached = cache.get(caller("Bearer a"), 0, start).unwrap();
        assert!(cached.fresh && !cached.stale);
        assert_eq!(names(cached.tools.as_ref().unwrap()), ["a"]);

        let before = cache
            .get(caller("Bearer a"), 0, start + Duration::from_secs(59))
            .unwrap();
        assert!(before.fresh && !before.stale);
        let aged = cache
            .get(caller("Bearer a"), 0, start + Duration::from_secs(61))
            .unwrap();
        assert!(!aged.fresh, "a listing past max_age is rediscovered");
        assert!(aged.stale && aged.tools.is_some(), "and served within the grace");
        let expired = cache
            .get(caller("Bearer a"), 0, start + Duration::from_secs(60) + STALE_GRACE)
            .unwrap();
        assert!(!expired.fresh);
        assert!(
            expired.tools.is_none() && !expired.stale,
            "reads never extend a listing past the grace"
        );
    }

    #[test]
    fn a_failure_defers_the_next_attempt_and_keeps_the_listing_within_the_grace() {
        let cache = DiscoveryCache::new(8, Duration::from_secs(60));
        let start = Instant::now();
        cache.defer(
            caller("Bearer a"),
            0,
            &DiscoveryError::Backend(McpBackendError::Timeout),
            start,
        );
        let first = cache
            .get(caller("Bearer a"), 0, start + Duration::from_secs(1))
            .unwrap();
        assert!(first.fresh, "a failure defers the next attempt");
        assert!(first.tools.is_none(), "no listing was ever good");
        let retry = cache
            .get(caller("Bearer a"), 0, start + Duration::from_secs(31))
            .unwrap();
        assert!(!retry.fresh, "the attempt is retried after the interval");

        cache.store(caller("Bearer b"), 0, listing(0, "s", &["b"]), start);
        let later = start + Duration::from_secs(61);
        cache.defer(
            caller("Bearer b"),
            0,
            &DiscoveryError::Backend(McpBackendError::Timeout),
            later,
        );
        let kept = cache.get(caller("Bearer b"), 0, later).unwrap();
        assert!(kept.fresh && kept.stale);
        assert_eq!(
            names(kept.tools.as_ref().unwrap()),
            ["b"],
            "the previous listing stays within the grace"
        );
        let past = cache
            .get(caller("Bearer b"), 0, start + Duration::from_secs(60) + STALE_GRACE)
            .unwrap();
        assert!(past.tools.is_none(), "a deferred retry does not extend the grace");

        let short: DiscoveryCache = DiscoveryCache::new(8, Duration::from_secs(5));
        short.defer(
            caller("Bearer a"),
            0,
            &DiscoveryError::Backend(McpBackendError::Timeout),
            start,
        );
        assert!(
            short
                .get(caller("Bearer a"), 0, start + Duration::from_secs(6))
                .is_none_or(|cached| !cached.fresh),
            "the retry interval never exceeds max_age"
        );
    }

    #[test]
    fn a_refusal_drops_the_listing_at_once() {
        let cache = DiscoveryCache::new(8, Duration::from_secs(60));
        let start = Instant::now();
        cache.store(caller("Bearer a"), 0, listing(0, "s", &["a"]), start);
        cache.defer(
            caller("Bearer a"),
            0,
            &DiscoveryError::Backend(McpBackendError::Rejected { status: 403 }),
            start + Duration::from_secs(1),
        );
        let refused = cache
            .get(caller("Bearer a"), 0, start + Duration::from_secs(2))
            .unwrap();
        assert!(refused.tools.is_none(), "a refused caller keeps no tools");
        assert!(refused.fresh, "and the retry is still deferred");

        for (status, revokes) in [(401, true), (403, true), (404, false), (500, false)] {
            assert_eq!(
                DiscoveryError::Backend(McpBackendError::Rejected { status }).revokes(),
                revokes,
                "status {status}"
            );
        }
        assert!(!DiscoveryError::Backend(McpBackendError::Timeout).revokes());
    }

    #[test]
    fn unusable_entries_are_swept_and_the_least_recently_read_is_evicted() {
        let cache = DiscoveryCache::new(2, Duration::from_secs(10));
        let start = Instant::now();
        cache.store(caller("Bearer a"), 0, listing(0, "s", &["a"]), start);
        cache.store(
            caller("Bearer b"),
            0,
            listing(0, "s", &["b"]),
            start + Duration::from_secs(1),
        );
        cache
            .get(caller("Bearer a"), 0, start + Duration::from_secs(2))
            .unwrap();
        cache.store(
            caller("Bearer c"),
            0,
            listing(0, "s", &["c"]),
            start + Duration::from_secs(3),
        );
        assert_eq!(cache.len(), 2);
        let at = start + Duration::from_secs(4);
        assert!(
            cache.get(caller("Bearer b"), 0, at).is_none(),
            "least recently read is evicted"
        );
        assert!(cache.get(caller("Bearer a"), 0, at).is_some());

        let beyond = start + Duration::from_secs(10) + STALE_GRACE + Duration::from_secs(3);
        assert!(
            cache.get(caller("Bearer c"), 0, beyond).is_none(),
            "an entry that can no longer be served is swept"
        );
        assert_eq!(cache.len(), 0);
    }

    /// Pages served in order; records each requested cursor.
    struct ScriptedPages {
        pages: Mutex<Vec<Result<McpToolPage<serde_json::Value>, McpBackendError>>>,
        cursors: Mutex<Vec<Option<String>>>,
    }

    #[async_trait]
    impl McpToolPages for ScriptedPages {
        async fn list_tools_page(
            &self,
            _target: BackendTarget<'_>,
            scope: ListingScope<'_>,
            cursor: Option<String>,
            _callout: &BackendCallout,
        ) -> Result<McpToolPage<serde_json::Value>, McpBackendError> {
            assert!(matches!(scope, ListingScope::Stateless { protocol_version: "v" }));
            self.cursors.lock().unwrap().push(cursor);
            self.pages.lock().unwrap().remove(0)
        }

        async fn list_prompts_page(
            &self,
            target: BackendTarget<'_>,
            scope: ListingScope<'_>,
            cursor: Option<String>,
            callout: &BackendCallout,
        ) -> Result<McpToolPage<serde_json::Value>, McpBackendError> {
            self.list_tools_page(target, scope, cursor, callout).await
        }
    }

    fn callout() -> BackendCallout {
        BackendCallout {
            client: crate::isolated_subrequest_client(1),
            deadline: Instant::now() + Duration::from_secs(5),
            depth: 0,
            downstream: praxis_filter::SubrequestRuntime::new(None, false, None, Instant::now()),
            forwarded_headers: HeaderMap::new(),
            trace_context: None,
        }
    }

    #[tokio::test]
    async fn listing_follows_cursors_and_maps_bounds() {
        let cluster: Arc<str> = Arc::from("c");
        let target = BackendTarget {
            cluster: &cluster,
            path: "/mcp",
        };
        let scope = ListingScope::Stateless { protocol_version: "v" };
        let limits = McpListingLimits {
            max_tools: 2,
            max_bytes: 1 << 20,
        };
        let pages = ScriptedPages {
            pages: Mutex::new(vec![
                Ok(McpToolPage {
                    tools: vec![tool("a")],
                    next_cursor: Some("next".to_owned()),
                }),
                Ok(McpToolPage {
                    tools: vec![tool("b")],
                    next_cursor: None,
                }),
            ]),
            cursors: Mutex::new(Vec::new()),
        };
        let tools = list_server_tools(&pages, target, scope, &callout(), limits)
            .await
            .unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(*pages.cursors.lock().unwrap(), [None, Some("next".to_owned())]);

        let too_many = ScriptedPages {
            pages: Mutex::new(vec![Ok(McpToolPage {
                tools: vec![tool("a"), tool("b"), tool("c")],
                next_cursor: None,
            })]),
            cursors: Mutex::new(Vec::new()),
        };
        assert_eq!(
            list_server_tools(&too_many, target, scope, &callout(), limits)
                .await
                .unwrap_err(),
            DiscoveryError::TooManyTools
        );

        let failing = ScriptedPages {
            pages: Mutex::new(vec![Err(McpBackendError::Timeout)]),
            cursors: Mutex::new(Vec::new()),
        };
        let error = list_server_tools(&failing, target, scope, &callout(), limits)
            .await
            .unwrap_err();
        assert_eq!(error.reason(), "timeout");
    }

    #[tokio::test]
    async fn every_server_is_discovered_at_once() {
        let running = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let results = discover_concurrently((0..6).collect(), |server| {
            let running = Arc::clone(&running);
            let peak = Arc::clone(&peak);
            async move {
                let now = running.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                peak.fetch_max(now, std::sync::atomic::Ordering::SeqCst);
                tokio::task::yield_now().await;
                running.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                server * 10
            }
        })
        .await;
        let mut results = results;
        results.sort_unstable();
        assert_eq!(results, [(0, 0), (1, 10), (2, 20), (3, 30), (4, 40), (5, 50)]);
        assert_eq!(
            peak.load(std::sync::atomic::Ordering::SeqCst),
            6,
            "no server waits for another to finish"
        );
    }
}
