// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Per-caller tool discovery for the `mcp` broker.
//!
//! A server with `discover: true` contributes the tools its own `tools/list`
//! returns. Listings are cached per `(caller, server)` when discovery has no
//! outbound filters. An outbound chain runs for each request's discovery.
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
//! by `tools/list` and by a `tools/call` naming one of its tools. Concurrent
//! requests that can reuse a listing share a background discovery.
//! Each request waits only until its own deadline, and a request-specific job
//! uses that deadline too. A transient failure keeps
//! serving the caller's previous listing for at most [`STALE_GRACE`] more;
//! a backend `401` or `403` drops it at once. Each failed discovery is logged
//! and counted once. The cache bounds both entry count and serialized bytes
//! and replaces whole listings so each request sees one listing per server.

use std::{
    collections::{HashMap, HashSet},
    ops::Deref,
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use futures::future::{BoxFuture, FutureExt as _, Shared};
use http::HeaderMap;
use metrics::counter;
use praxis_ai_apis::mcp_session::{
    MAX_LISTING_RESPONSE_BYTES, McpListingError, McpListingLimits, McpToolPage, paginate_tools,
};
use praxis_core::subrequest::SubRequestClient;
use praxis_filter::{
    FilterPipeline,
    json_size::{JsonSizeError, serialized_len},
};
use tokio::sync::Semaphore;
use tracing::{Instrument as _, debug, warn};

use super::{
    BackendSessions, BrokerServer, HandshakeCleanup, SessionToTerminate,
    backend::{BackendCallout, BackendInit, BackendTarget, McpBackendError},
    config::{CatalogTool, InvalidToolPolicy, ServerDiscovery, ValidatedDiscovery, validate_schema_object},
    sessions::{BackendSessionKey, CredentialFingerprint, credential_fingerprint},
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Counter of failed discoveries, labeled by server name and reason.
pub(crate) const METRIC_DISCOVERY_FAILURES_TOTAL: &str = "praxis_ai_mcp_broker_discovery_failures_total";

/// Concurrent jobs per broker, increased if needed to admit one full catalog.
const DISCOVERY_CONCURRENCY: usize = 128;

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

/// Borrowed `tools/list` tool object. Match `catalog_tool_to_json` in the broker.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct CatalogToolJson<'a> {
    /// Exposed tool name, including the configured prefix.
    name: &'a str,
    /// Optional description after overrides.
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
    /// MCP input schema.
    input_schema: &'a serde_json::Value,
    /// Optional tool annotations.
    #[serde(skip_serializing_if = "Option::is_none")]
    annotations: Option<&'a serde_json::Value>,
    /// Remaining MCP tool fields served unchanged.
    #[serde(flatten)]
    extra: &'a serde_json::Map<String, serde_json::Value>,
}

/// Measure the compact JSON size of the tool objects without copying them.
fn listing_bytes(tools: &ServerTools) -> Result<usize, JsonSizeError> {
    tools.iter().try_fold(0_usize, |total, tool| {
        let view = CatalogToolJson {
            name: &tool.exposed_name,
            description: tool.description.as_deref(),
            input_schema: &tool.input_schema,
            annotations: tool.annotations.as_ref(),
            extra: &tool.extra,
        };
        total
            .checked_add(serialized_len(&view)?)
            .ok_or(JsonSizeError::LengthOverflow)
    })
}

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
        let mut exposed: HashMap<&str, &str> = HashMap::new();
        let mut kept = Vec::with_capacity(listings.len());
        for listing in listings {
            let collision = listing
                .iter()
                .find_map(|tool| exposed.get(tool.exposed_name.as_str()).map(|owner| (*owner, tool)));
            if let Some((earlier, tool)) = collision {
                warn!(
                    server = %tool.server_name,
                    conflicting_server = %earlier,
                    "mcp discovered tool name already exposed by another server; server left out of the catalog"
                );
                count_failure(&tool.server_name, "name_collision");
                continue;
            }
            for tool in listing.iter() {
                exposed.insert(tool.exposed_name.as_str(), tool.server_name.as_str());
            }
            kept.push(Arc::clone(listing));
        }
        drop(exposed);
        Self {
            servers: kept,
            stale: false,
            discovery_failures: Vec::new(),
            outage: false,
        }
    }

    /// Whether the catalog is fresh and local discovery capacity was available.
    pub(crate) fn is_cacheable(&self) -> bool {
        !self.stale && !self.at_capacity()
    }

    /// Whether discovery admission left this catalog incomplete.
    pub(crate) fn at_capacity(&self) -> bool {
        self.discovery_failures
            .iter()
            .any(|failure| failure.reason == DiscoveryError::AtCapacity.reason())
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

// -----------------------------------------------------------------------------
// DiscoveryCache
// -----------------------------------------------------------------------------

/// A caller and the index of the server whose listing they requested.
type CacheKey = (CatalogCaller, usize);

/// The listing or failure produced by one discovery job.
type DiscoveryResult = Result<ServerTools, DiscoveryError>;
/// Every waiter receives the same result from the background job.
type SharedDiscovery = Shared<BoxFuture<'static, DiscoveryResult>>;

/// A running discovery and the generation it started with.
#[derive(Debug)]
struct InFlight {
    /// Identifies this job if the cache key is reused.
    generation: u64,
    /// Result of the background job.
    outcome: SharedDiscovery,
}

/// A discovery to wait for, or a cache entry that became fresh in the meantime.
enum DiscoveryLookup {
    /// Wait for the running job.
    InFlight(SharedDiscovery),
    /// Use a fresh entry that was applied while the request prepared to wait.
    Cached(Cached),
    /// The broker cannot admit another job yet.
    AtCapacity,
}

/// One cached listing.
#[derive(Debug)]
struct CacheEntry {
    /// Generation of the newest success or refusal, or zero before either.
    generation: u64,
    /// When the listing was discovered.
    discovered_at: Instant,
    /// Last time a request read it, for eviction when the cache is full.
    last_used: Instant,
    /// No rediscovery before this instant, set after a failure.
    retry_at: Option<Instant>,
    /// The last good listing; `None` when no discovery has succeeded or a
    /// backend refused the caller.
    tools: Option<ServerTools>,
    /// Serialized size of `tools`, or zero for a failure without tools.
    bytes: usize,
    /// Reason the last discovery failed; `None` after a success.
    failure: Option<&'static str>,
}

/// State behind the cache lock.
#[derive(Debug)]
struct CacheInner {
    /// Listings by caller and server index.
    entries: HashMap<CacheKey, CacheEntry>,
    /// Running discoveries by caller and server index.
    in_flight: HashMap<CacheKey, InFlight>,
    /// Generation to hand out when the next discovery starts.
    next_generation: u64,
    /// Last sweep of unusable entries.
    last_sweep: Instant,
    /// Total serialized bytes held by the entries.
    total_bytes: usize,
}

impl CacheInner {
    /// Assign a generation before a server's discovery starts.
    fn begin(&mut self) -> u64 {
        let generation = self.next_generation;
        self.next_generation += 1;
        generation
    }

    /// Remove a running discovery only if it still has this generation.
    fn remove_in_flight(&mut self, key: CacheKey, generation: u64) {
        if self.in_flight.get(&key).is_some_and(|job| job.generation == generation) {
            self.in_flight.remove(&key);
        }
    }

    /// Remove an entry and release its bytes.
    fn remove(&mut self, key: CacheKey) {
        if let Some(entry) = self.entries.remove(&key) {
            self.total_bytes -= entry.bytes;
        }
    }
}

/// A cached listing and whether it needs rediscovery.
pub(crate) struct Cached {
    /// The listing, while it may still be served.
    pub tools: Option<ServerTools>,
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
/// served or retried are swept. Inserting evicts the least recently read
/// entries as needed to meet both the entry and byte caps. An entry ignores
/// outcomes from discoveries started before its newest success or refusal.
/// Concurrent requests share the same running discovery for each caller and
/// server. Completion saves the outcome and removes the job under one lock.
/// The cache is per filter instance, so a reload starts empty.
#[derive(Debug)]
pub(crate) struct DiscoveryCache {
    /// Entries, running discoveries, and sweep bookkeeping.
    inner: Mutex<CacheInner>,
    /// Per-instance cache time for tests; backend deadlines keep their real clock.
    #[cfg(test)]
    cache_clock: Mutex<Option<Instant>>,
    /// Admission for jobs with and without a cache key.
    admission: Arc<Semaphore>,
    /// Rediscovery age.
    max_age: Duration,
    /// Maximum number of entries.
    max_entries: usize,
    /// Maximum serialized bytes held by the entries.
    max_cache_bytes: usize,
}

impl DiscoveryCache {
    /// Create an empty cache.
    #[cfg(test)]
    pub(crate) fn new(max_entries: usize, max_cache_bytes: usize, max_age: Duration) -> Self {
        Self::with_concurrency(max_entries, max_cache_bytes, max_age, DISCOVERY_CONCURRENCY)
    }

    /// Create an empty cache with the broker's discovery admission limit.
    fn with_concurrency(max_entries: usize, max_cache_bytes: usize, max_age: Duration, concurrency: usize) -> Self {
        Self {
            inner: Mutex::new(CacheInner {
                entries: HashMap::new(),
                in_flight: HashMap::new(),
                next_generation: 1,
                last_sweep: Instant::now(),
                total_bytes: 0,
            }),
            #[cfg(test)]
            cache_clock: Mutex::new(None),
            admission: Arc::new(Semaphore::new(concurrency)),
            max_age,
            max_entries,
            max_cache_bytes,
        }
    }

    /// Assign a generation before a server's discovery starts.
    fn begin(&self) -> u64 {
        self.lock().begin()
    }

    /// The caller's listing for `server`, marking it used.
    pub(crate) fn get(&self, caller: CatalogCaller, server: usize, now: Instant) -> Option<Cached> {
        self.read(&mut self.lock(), (caller, server), now)
    }

    /// Read and mark a listing used while the cache is locked.
    fn read(&self, inner: &mut CacheInner, key: CacheKey, now: Instant) -> Option<Cached> {
        self.sweep(inner, now);
        let entry = inner.entries.get_mut(&key)?;
        entry.last_used = entry.last_used.max(now);
        let age = now.saturating_duration_since(entry.discovered_at);
        let usable = entry.tools.is_some() && age < self.max_age.saturating_add(STALE_GRACE);
        Some(Cached {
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
        })
    }

    /// Reuse a running discovery or start one while holding the cache lock.
    #[expect(
        clippy::too_many_lines,
        reason = "the cache decision and job registration share one lock"
    )]
    fn join_or_start(self: &Arc<Self>, key: Option<CacheKey>, job: impl FnOnce() -> DiscoveryJob) -> DiscoveryLookup {
        let mut inner = self.lock();
        if let Some(key) = key {
            if let Some(job) = inner.in_flight.get(&key) {
                return DiscoveryLookup::InFlight(job.outcome.clone());
            }
            // A job may have finished since the request read the cache.
            if let Some(cached) = self.read(&mut inner, key, self.cache_time()).filter(|cached| cached.fresh) {
                return DiscoveryLookup::Cached(cached);
            }
        }
        let Ok(permit) = Arc::clone(&self.admission).try_acquire_owned() else {
            return DiscoveryLookup::AtCapacity;
        };

        let registered = key.map(|key| (key, inner.begin()));
        let job = job();
        let cache = Arc::clone(self);
        let task = tokio::spawn(
            async move {
                let mut abandoned = None;
                let result = job.run(&mut abandoned).await;
                if let Some((key, generation)) = registered {
                    cache.finish(key, generation, result.as_ref().map(Arc::clone), cache.cache_time());
                }
                if let Err(error) = &result {
                    record_server_failure(&job.servers, job.index, error);
                }
                if let JobScope::Session { backend, .. } = &job.run.scope {
                    backend.retire(&job.servers, &job.run.callout);
                }
                if let Some(session) = abandoned {
                    // Keep this job's admission slot until its cleanup finishes.
                    drop(tokio::spawn(
                        async move {
                            job.terminate_abandoned(session).await;
                            drop(permit);
                        }
                        .in_current_span(),
                    ));
                } else {
                    drop(permit);
                }
                result
            }
            .in_current_span(),
        );
        let cache = Arc::downgrade(self);
        let outcome = async move {
            task.await.unwrap_or_else(|error| {
                if let Some((key, generation)) = registered
                    && let Some(cache) = cache.upgrade()
                {
                    cache.lock().remove_in_flight(key, generation);
                }
                debug!(
                    cancelled = error.is_cancelled(),
                    "mcp discovery task ended without an outcome"
                );
                Err(DiscoveryError::Backend(McpBackendError::Transport))
            })
        }
        .boxed()
        .shared();
        if let Some((key, generation)) = registered {
            inner.in_flight.insert(
                key,
                InFlight {
                    generation,
                    outcome: outcome.clone(),
                },
            );
        }
        drop(inner);
        DiscoveryLookup::InFlight(outcome)
    }

    /// Apply an outcome and remove its job in the same locked step.
    fn finish(&self, key: CacheKey, generation: u64, result: Result<ServerTools, &DiscoveryError>, now: Instant) {
        let listing = result.map(|tools| {
            let bytes = listing_bytes(&tools);
            (tools, bytes)
        });
        let mut inner = self.lock();
        if self.accepts_outcome(&mut inner, key, generation, now) {
            match listing {
                Ok(listing) => self.store_listing(&mut inner, key, generation, listing, now),
                Err(error) => self.defer_listing(&mut inner, key, generation, error, now),
            }
        }
        inner.remove_in_flight(key, generation);
        drop(inner);
    }

    /// Read the production clock unless this test instance supplies cache time.
    #[cfg_attr(
        not(test),
        expect(clippy::unused_self, reason = "only test builds override cache time per instance")
    )]
    fn cache_time(&self) -> Instant {
        #[cfg(test)]
        if let Some(now) = *self.cache_clock.lock().unwrap() {
            return now;
        }
        Instant::now()
    }

    /// Replace the listing for `key` if it fits the byte cap.
    #[expect(
        clippy::too_many_arguments,
        reason = "the caller supplies the cache lock and outcome metadata"
    )]
    fn store_listing(
        &self,
        inner: &mut CacheInner,
        key: CacheKey,
        generation: u64,
        (tools, size): (ServerTools, Result<usize, JsonSizeError>),
        now: Instant,
    ) {
        inner.remove(key);
        let max_cache_bytes = self.max_cache_bytes;
        let bytes = match size {
            Ok(bytes) if bytes <= max_cache_bytes => bytes,
            Ok(bytes) => {
                warn!(bytes, max_cache_bytes, "mcp discovery listing exceeds byte cap");
                return;
            },
            Err(error) => {
                warn!(%error, "could not measure mcp tool listing for the discovery cache");
                return;
            },
        };
        self.make_room(inner, bytes);
        let entry = CacheEntry {
            generation,
            discovered_at: now,
            last_used: now,
            retry_at: None,
            tools: Some(tools),
            bytes,
            failure: None,
        };
        inner.entries.insert(key, entry);
        inner.total_bytes += bytes;
    }

    /// Record a failed discovery for `key` and defer the next attempt.
    /// A refusal drops the listing. Other failures keep the last good listing.
    #[expect(
        clippy::too_many_arguments,
        reason = "the caller supplies the cache lock and outcome metadata"
    )]
    fn defer_listing(
        &self,
        inner: &mut CacheInner,
        key: CacheKey,
        generation: u64,
        error: &DiscoveryError,
        now: Instant,
    ) {
        let retry_at = now.checked_add(FAILURE_RETRY_INTERVAL.min(self.max_age));
        if !inner.entries.contains_key(&key) {
            self.make_room(inner, 0);
        }
        let entry = inner.entries.entry(key).or_insert(CacheEntry {
            generation: 0,
            discovered_at: now,
            last_used: now,
            retry_at: None,
            tools: None,
            bytes: 0,
            failure: None,
        });
        entry.retry_at = retry_at;
        entry.failure = Some(error.reason());
        if error.revokes() {
            entry.generation = generation;
            entry.tools = None;
            let bytes = std::mem::take(&mut entry.bytes);
            inner.total_bytes -= bytes;
        }
    }

    /// Evict the least recently read entries until one more entry fits.
    #[expect(
        clippy::too_many_lines,
        reason = "handles one eviction without sorting or allocating"
    )]
    fn make_room(&self, inner: &mut CacheInner, bytes: usize) {
        let byte_headroom = self.max_cache_bytes - bytes;
        let fits = |cache: &CacheInner| cache.entries.len() < self.max_entries && cache.total_bytes <= byte_headroom;
        if fits(inner) {
            return;
        }
        let initial_count = inner.entries.len();
        let initial_bytes = inner.total_bytes;
        let oldest = inner
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, _)| *key);
        if let Some(oldest) = oldest {
            inner.remove(oldest);
        }
        if !fits(inner) {
            let mut candidates: Vec<_> = inner
                .entries
                .iter()
                .map(|(key, entry)| (*key, entry.last_used))
                .collect();
            candidates.sort_unstable_by_key(|(_, last_used)| *last_used);
            for (key, _) in candidates {
                inner.remove(key);
                if fits(inner) {
                    break;
                }
            }
        }
        if initial_bytes > byte_headroom {
            debug!(
                entries_evicted = initial_count - inner.entries.len(),
                bytes_freed = initial_bytes - inner.total_bytes,
                "mcp discovery cache evicted entries to meet the byte cap"
            );
        }
    }

    /// Number of cached listings.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lock().entries.len()
    }

    /// Serialized bytes of the cached listings.
    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.lock().total_bytes
    }

    /// Apply a successful outcome in a cache test.
    #[cfg(test)]
    fn store(&self, key: CacheKey, generation: u64, tools: ServerTools, now: Instant) {
        self.finish(key, generation, Ok(tools), now);
    }

    /// Apply a failed outcome in a cache test.
    #[cfg(test)]
    fn defer(&self, key: CacheKey, generation: u64, error: &DiscoveryError, now: Instant) {
        self.finish(key, generation, Err(error), now);
    }

    /// Drop entries that can no longer be served and defer no retry, at
    /// most once per `max_age`.
    fn sweep(&self, inner: &mut CacheInner, now: Instant) {
        if now.saturating_duration_since(inner.last_sweep) < self.max_age {
            return;
        }
        inner.last_sweep = now;
        let served_for = self.max_age.saturating_add(STALE_GRACE);
        let total_bytes = &mut inner.total_bytes;
        inner.entries.retain(|_, entry| {
            let keep = entry.retry_at.is_some_and(|retry_at| now < retry_at)
                || (entry.tools.is_some() && now.saturating_duration_since(entry.discovered_at) < served_for);
            if !keep {
                *total_bytes -= entry.bytes;
            }
            keep
        });
    }

    /// Lock the entries, recovering from a poisoned lock: every mutation
    /// completes before any fallible step.
    fn lock(&self) -> MutexGuard<'_, CacheInner> {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Sweep the cache if the outcome is current enough to apply.
    fn accepts_outcome(&self, inner: &mut CacheInner, key: CacheKey, generation: u64, now: Instant) -> bool {
        if let Some(entry) = inner.entries.get(&key)
            && entry.generation > generation
        {
            debug!(
                server_index = key.1,
                generation,
                cached_generation = entry.generation,
                "ignoring older mcp discovery outcome"
            );
            return false;
        }
        self.sweep(inner, now);
        true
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
    /// The broker is already running as many discovery jobs as it can admit.
    AtCapacity,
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
            Self::AtCapacity => "discovery_capacity",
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

/// Wait for every server's discovery at once, so each one has the whole
/// deadline. Fan-out is bounded by the configured server count.
async fn discover_concurrently<T: Send>(servers: Vec<(usize, impl Future<Output = T> + Send)>) -> Vec<(usize, T)> {
    futures::future::join_all(
        servers
            .into_iter()
            .map(|(server, run)| async move { (server, run.await) }),
    )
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
    cache: Arc<DiscoveryCache>,
    /// Bounds on one server's listing.
    limits: McpListingLimits,
    /// Per-server settings in configuration order; `None` without discovery.
    servers: Vec<Option<Arc<ServerDiscovery>>>,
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
    pub servers: &'a Arc<[BrokerServer]>,
    /// Each server's static tools, in configuration order.
    pub static_tools: &'a [ServerTools],
}

/// Where a request's discoveries run.
#[derive(Clone, Copy)]
pub(crate) enum RunScope<'a> {
    /// In the caller's backend sessions of `gateway`.
    Session {
        /// Backend session runtime.
        backend: &'a Arc<BackendSessions>,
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

/// Request inputs shared by all of its discovery jobs.
struct DiscoveryRun {
    /// Callout carrying the caller's forwarded credential and deadline.
    callout: BackendCallout,
    /// Profile-specific scope.
    scope: JobScope,
}

/// Owned profile inputs for a discovery job.
enum JobScope {
    /// Discover inside the caller's backend session.
    Session {
        /// Backend session runtime.
        backend: Arc<BackendSessions>,
        /// Client gateway session id.
        gateway: Box<str>,
        /// Protocol version offered to backends.
        version: Box<str>,
    },
    /// Discover without a backend session.
    Stateless {
        /// Transport for stateless `tools/list` pages.
        pages: Arc<dyn McpToolPages>,
        /// Protocol version the request declares.
        version: Box<str>,
    },
}

/// One server's complete discovery, from fetching pages to vetting tools.
struct DiscoveryJob {
    /// Configured servers in configuration order.
    servers: Arc<[BrokerServer]>,
    /// Index of the server being discovered.
    index: usize,
    /// Tool validation and overrides for this server.
    settings: Arc<ServerDiscovery>,
    /// Bounds on this server's listing.
    limits: McpListingLimits,
    /// Owned request inputs for the network exchanges.
    run: Arc<DiscoveryRun>,
}

/// The caller's current listings and the servers that need discovery.
pub(crate) struct CallerListings {
    /// Whose listings these are, when discovery results can be reused.
    caller: Option<CatalogCaller>,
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
    /// Admission permits held by the saturation tests.
    #[cfg(test)]
    pub(super) fn admission(&self) -> &Semaphore {
        &self.cache.admission
    }

    /// Build the runtime from validated settings. `stateless_pages` fetches
    /// stateless-profile listings and is ignored without stateless settings.
    pub(crate) fn new(
        settings: &ValidatedDiscovery,
        stateless_pages: Option<Arc<dyn McpToolPages>>,
        fallback_client: Option<SubRequestClient>,
    ) -> Self {
        Self {
            cache: Arc::new(DiscoveryCache::with_concurrency(
                settings.max_entries,
                settings.max_cache_bytes,
                settings.max_age,
                DISCOVERY_CONCURRENCY.max(settings.servers.iter().flatten().count()),
            )),
            limits: McpListingLimits {
                max_tools: settings.max_tools,
                max_bytes: MAX_LISTING_RESPONSE_BYTES,
            },
            servers: settings
                .servers
                .iter()
                .cloned()
                .map(|server| server.map(Arc::new))
                .collect(),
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

    /// The caller's cached listings, marking them used. No caller means the
    /// request runs discovery through its own outbound chain.
    pub(crate) fn cached(&self, caller: Option<CatalogCaller>) -> CallerListings {
        let now = self.cache.cache_time();
        let mut listings = Vec::with_capacity(self.servers.len());
        let mut failures = Vec::with_capacity(self.servers.len());
        let mut served_until = Vec::with_capacity(self.servers.len());
        let mut needed = Vec::new();
        let mut stale = Vec::new();
        for (index, settings) in self.servers.iter().enumerate() {
            let cached = settings.as_ref().and_then(|_| self.cache.get(caller?, index, now));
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

    /// Join or start discovery for every needed server and wait until this
    /// request's deadline. A timeout while waiting only affects this request.
    #[expect(
        clippy::too_many_lines,
        reason = "builds the profile-specific jobs and applies their outcomes to the request"
    )]
    pub(crate) async fn discover(
        &self,
        view: BrokerView<'_>,
        scope: RunScope<'_>,
        mut callout: BackendCallout,
        listings: &mut CallerListings,
    ) {
        let scope = match scope {
            RunScope::Session {
                backend,
                gateway,
                version,
            } => JobScope::Session {
                backend: Arc::clone(backend),
                gateway: Box::from(gateway),
                version: Box::from(version),
            },
            RunScope::Stateless { version } => {
                let Some(stateless) = self.stateless.as_ref() else {
                    self.fail_needed(view, listings, &DiscoveryError::Backend(McpBackendError::Transport));
                    return;
                };
                JobScope::Stateless {
                    pages: Arc::clone(&stateless.pages),
                    version: Box::from(version),
                }
            },
        };
        let wait_deadline = callout.deadline;
        if listings.caller.is_some() {
            let now = Instant::now();
            callout.deadline = now.checked_add(self.timeout).unwrap_or(now);
        }
        // Move the credential headers already copied from the request. The
        // background jobs share this owned callout.
        let run = Arc::new(DiscoveryRun { callout, scope });
        let mut waiting = Vec::new();
        let mut at_capacity = Vec::new();
        for index in std::mem::take(&mut listings.needed) {
            let Some(settings) = self.servers.get(index).and_then(Option::as_ref) else {
                let error = DiscoveryError::Backend(McpBackendError::Transport);
                listings.apply_failure(index, &error, self.cache.cache_time());
                record_server_failure(view.servers, index, &error);
                continue;
            };
            let lookup = self
                .cache
                .join_or_start(listings.caller.map(|caller| (caller, index)), || DiscoveryJob {
                    servers: Arc::clone(view.servers),
                    index,
                    settings: Arc::clone(settings),
                    limits: self.limits,
                    run: Arc::clone(&run),
                });
            match lookup {
                DiscoveryLookup::InFlight(outcome) => {
                    waiting.push((index, tokio::time::timeout_at(wait_deadline.into(), outcome)));
                },
                DiscoveryLookup::Cached(cached) => listings.apply_cached(index, cached),
                DiscoveryLookup::AtCapacity => {
                    record_server_failure(view.servers, index, &DiscoveryError::AtCapacity);
                    at_capacity.push(index);
                },
            }
        }
        let results = discover_concurrently(waiting).await;
        let now = self.cache.cache_time();
        for index in at_capacity {
            listings.apply_failure(index, &DiscoveryError::AtCapacity, now);
        }
        for (index, result) in results {
            match result.unwrap_or(Err(DiscoveryError::Backend(McpBackendError::Timeout))) {
                Ok(tools) => {
                    listings.stale.retain(|stale| *stale != index);
                    if let Some(slot) = listings.listings.get_mut(index) {
                        *slot = Some(tools);
                    }
                    listings.set_failure(index, None);
                },
                Err(error) => listings.apply_failure(index, &error, now),
            }
        }
    }

    /// Log, count, and defer every needed server as failed with `error`.
    pub(crate) fn fail_needed(&self, view: BrokerView<'_>, listings: &mut CallerListings, error: &DiscoveryError) {
        let now = self.cache.cache_time();
        for index in std::mem::take(&mut listings.needed) {
            if let Some(caller) = listings.caller {
                let generation = self.cache.begin();
                self.cache.finish((caller, index), generation, Err(error), now);
            }
            listings.apply_failure(index, error, now);
            record_server_failure(view.servers, index, error);
        }
    }

    /// Advance cache age and retry windows without depending on test scheduling.
    #[cfg(test)]
    pub(super) fn set_cache_time(&mut self, now: Instant) {
        *self.cache.cache_clock.lock().unwrap() = Some(now);
    }

    /// The caller's catalog and the discovery failures relevant to this request.
    pub(crate) fn catalog(
        &self,
        view: BrokerView<'_>,
        listings: &CallerListings,
        report_failures: bool,
    ) -> CallerCatalog {
        let mut catalog = listings.catalog(view);
        catalog.discovery_failures = listings.discovery_failures(view, report_failures);
        if report_failures {
            catalog.outage = self.servers.iter().all(Option::is_some)
                && listings.listings.iter().all(Option::is_none)
                && catalog.discovery_failures.len() == view.servers.len();
        }
        catalog
    }
}

impl DiscoveryJob {
    /// Fetch and vet the listing for this server.
    #[expect(clippy::too_many_lines, reason = "lists tools in either profile before vetting")]
    async fn run(&self, abandoned: &mut Option<SessionToTerminate>) -> DiscoveryResult {
        let server = self
            .servers
            .get(self.index)
            .ok_or(DiscoveryError::Backend(McpBackendError::Transport))?;
        let target = BackendTarget {
            cluster: &server.cluster,
            path: &server.path,
        };
        let listing = match &self.run.scope {
            JobScope::Session {
                backend,
                gateway,
                version,
            } => {
                let key = BackendSessionKey {
                    gateway_session: Box::from(gateway.as_ref()),
                    server: self.index,
                };
                let session = SessionListing {
                    backend,
                    key: &key,
                    version,
                };
                Box::pin(session.list(target, &self.run.callout, self.limits, abandoned)).await
            },
            JobScope::Stateless { pages, version } => {
                let scope = ListingScope::Stateless {
                    protocol_version: version,
                };
                list_server_tools(&**pages, target, scope, &self.run.callout, self.limits).await
            },
        }?;
        let listed = ListedServer {
            index: self.index,
            name: &server.name,
            cluster: &server.cluster,
            path: &server.path,
            tool_prefix: server.tool_prefix.as_deref(),
        };
        build_server_tools(listed, &self.settings, listing)
    }

    /// Wait for room in the cleanup pool before terminating the failed handshake's session.
    #[expect(clippy::expect_used, reason = "the private cleanup semaphore is never closed")]
    async fn terminate_abandoned(&self, session: SessionToTerminate) {
        if let JobScope::Session { backend, .. } = &self.run.scope
            && let Some(server) = self.servers.get(self.index)
        {
            let _permit = backend.cleanup.acquire().await.expect("cleanup pool is open");
            let target = BackendTarget {
                cluster: &server.cluster,
                path: &server.path,
            };
            backend.terminate_abandoned(target, session, &self.run.callout).await;
        }
    }
}

impl CallerListings {
    /// Use a cache entry completed while this request was starting discovery.
    fn apply_cached(&mut self, index: usize, cached: Cached) {
        if let Some(slot) = self.listings.get_mut(index) {
            *slot = cached.tools;
        }
        self.stale.retain(|stale| *stale != index);
        if cached.stale {
            self.stale.push(index);
        }
        self.set_failure(index, cached.failure);
    }

    /// Keep the request's previous listing within its grace unless refused.
    fn apply_failure(&mut self, index: usize, error: &DiscoveryError, now: Instant) {
        if error.revokes() || self.expired(index, now) {
            self.drop_listing(index);
        }
        self.set_failure(index, Some(error.reason()));
    }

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

    /// Failed discoveries. A tool lookup only needs failures due to local capacity.
    fn discovery_failures(&self, view: BrokerView<'_>, report_all: bool) -> Vec<ServerFailure> {
        view.servers
            .iter()
            .zip(&self.failures)
            .filter_map(|(server, failure)| {
                failure
                    .filter(|&reason| report_all || reason == DiscoveryError::AtCapacity.reason())
                    .map(|reason| ServerFailure {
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

/// Log and count a failed discovery of server `index`.
fn record_server_failure(servers: &[BrokerServer], index: usize, error: &DiscoveryError) {
    let name = servers.get(index).map_or("", |server| server.name.as_str());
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
        target: BackendTarget<'_>,
        callout: &BackendCallout,
        limits: McpListingLimits,
        abandoned: &mut Option<SessionToTerminate>,
    ) -> Result<Vec<serde_json::Value>, DiscoveryError> {
        let pages = self.backend.pages();
        let mut cleanup = HandshakeCleanup::Deferred(abandoned);
        let mut retried = false;
        loop {
            let (slot, init) = self
                .backend
                .ensure_session(self.key, target, self.version, callout, &mut cleanup)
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
    fn listing_bytes_matches_the_served_json() {
        let tools = build_server_tools(
            WEATHER,
            &settings(),
            vec![
                json!({"name": "plain", "inputSchema": {"type": "object"}}),
                json!({
                    "name": "get",
                    "description": "Weather in \"Zürich\"\n",
                    "inputSchema": {"type": "object"},
                    "annotations": {"readOnlyHint": true},
                    "outputSchema": {"type": "object"},
                    "title": "Get weather"
                }),
            ],
        )
        .unwrap();
        let expected: usize = tools
            .iter()
            .map(|tool| {
                serde_json::to_vec(&super::super::catalog_tool_to_json(tool))
                    .unwrap()
                    .len()
            })
            .sum();
        assert_eq!(listing_bytes(&tools).unwrap(), expected);
        assert_eq!(listing_bytes(&listing(0, "s", &[])).unwrap(), 0);
    }

    #[test]
    fn the_byte_cap_evicts_the_least_recently_read_listings() {
        let small = listing(0, "s", &["a"]);
        let cap = 4 * listing_bytes(&small).unwrap();
        let cache = DiscoveryCache::new(8, cap, Duration::from_secs(60));
        let start = Instant::now();
        let a = caller("Bearer a");
        let b = caller("Bearer b");
        let c = caller("Bearer c");
        let d = caller("Bearer d");
        cache.store((a, 0), cache.begin(), small, start);
        cache.store(
            (b, 0),
            cache.begin(),
            listing(0, "s", &["b"]),
            start + Duration::from_secs(1),
        );
        cache.store(
            (c, 0),
            cache.begin(),
            listing(0, "s", &["c"]),
            start + Duration::from_secs(2),
        );
        cache.get(a, 0, start + Duration::from_secs(3)).unwrap();

        let at = start + Duration::from_secs(4);
        cache.store((d, 0), cache.begin(), listing(0, "s", &["d", "e", "f"]), at);
        assert!(cache.get(a, 0, at).is_some(), "the entry just read survives");
        assert!(cache.get(b, 0, at).is_none(), "the oldest entry is evicted");
        assert!(cache.get(c, 0, at).is_none(), "the next oldest entry is evicted");
        assert!(cache.get(d, 0, at).is_some(), "the new entry fits");
        assert_eq!(cache.bytes(), cap);
    }

    #[test]
    fn a_listing_larger_than_the_cap_is_not_cached_and_drops_the_older_one() {
        let small = listing(0, "s", &["a"]);
        let small_bytes = listing_bytes(&small).unwrap();
        let cap = 2 * small_bytes;
        let cache = DiscoveryCache::new(8, cap, Duration::from_secs(60));
        let start = Instant::now();
        let a = caller("Bearer a");
        let b = caller("Bearer b");
        cache.store((a, 0), cache.begin(), small, start);
        cache.store((b, 0), cache.begin(), listing(0, "s", &["b"]), start);

        let at = start + Duration::from_secs(1);
        cache.store((a, 0), cache.begin(), listing(0, "s", &[&"x".repeat(cap)]), at);
        assert!(cache.get(a, 0, at).is_none(), "neither version stays in the cache");
        assert!(cache.get(b, 0, at).is_some(), "no other entry is evicted");
        assert_eq!(cache.bytes(), small_bytes);
    }

    #[test]
    fn removed_listings_release_their_bytes() {
        let max_age = Duration::from_secs(60);
        let cache = DiscoveryCache::new(8, MAX_LISTING_RESPONSE_BYTES, max_age);
        let start = Instant::now();
        let a = caller("Bearer a");
        let small = listing(0, "s", &["a"]);
        let small_bytes = listing_bytes(&small).unwrap();

        cache.store((a, 0), cache.begin(), listing(0, "s", &["a", "b"]), start);
        assert_eq!(cache.bytes(), 2 * small_bytes);
        cache.store((a, 0), cache.begin(), Arc::clone(&small), start);
        assert_eq!(cache.bytes(), small_bytes, "replacing releases the previous listing");

        cache.defer(
            (a, 0),
            cache.begin(),
            &DiscoveryError::Backend(McpBackendError::Timeout),
            start,
        );
        assert_eq!(cache.bytes(), small_bytes, "a transient failure retains the listing");
        cache.defer(
            (a, 0),
            cache.begin(),
            &DiscoveryError::Backend(McpBackendError::Rejected { status: 401 }),
            start,
        );
        assert_eq!(cache.bytes(), 0, "a refusal releases the listing");
        assert_eq!(cache.len(), 1, "the retry record stays");

        cache.store((a, 0), cache.begin(), small, start);
        assert!(
            cache.get(a, 0, start + max_age + STALE_GRACE).is_none(),
            "the expired entry is swept"
        );
        assert_eq!(cache.bytes(), 0, "the sweep releases the listing");
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn a_listing_that_outlives_its_grace_during_a_failed_rediscovery_is_dropped() {
        let max_age = Duration::from_secs(1);
        let cache = DiscoveryCache::new(8, MAX_LISTING_RESPONSE_BYTES, max_age);
        let start = Instant::now();
        cache.store((caller("Bearer a"), 0), cache.begin(), listing(0, "s", &[]), start);
        let read_at = start + max_age + STALE_GRACE - Duration::from_millis(100);
        let cached = cache.get(caller("Bearer a"), 0, read_at).unwrap();
        assert!(cached.tools.is_some(), "the empty listing is still served when read");
        let listings = CallerListings {
            caller: Some(caller("Bearer a")),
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
        let cache = DiscoveryCache::new(8, MAX_LISTING_RESPONSE_BYTES, Duration::from_secs(60));
        let start = Instant::now();
        cache.store((caller("Bearer a"), 0), cache.begin(), listing(0, "s", &["a"]), start);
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
        let cache = DiscoveryCache::new(8, MAX_LISTING_RESPONSE_BYTES, Duration::from_secs(60));
        let start = Instant::now();
        cache.defer(
            (caller("Bearer a"), 0),
            cache.begin(),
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

        cache.store((caller("Bearer b"), 0), cache.begin(), listing(0, "s", &["b"]), start);
        let later = start + Duration::from_secs(61);
        cache.defer(
            (caller("Bearer b"), 0),
            cache.begin(),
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

        let short = DiscoveryCache::new(8, MAX_LISTING_RESPONSE_BYTES, Duration::from_secs(5));
        short.defer(
            (caller("Bearer a"), 0),
            short.begin(),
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
        let cache = DiscoveryCache::new(8, MAX_LISTING_RESPONSE_BYTES, Duration::from_secs(60));
        let start = Instant::now();
        cache.store((caller("Bearer a"), 0), cache.begin(), listing(0, "s", &["a"]), start);
        cache.defer(
            (caller("Bearer a"), 0),
            cache.begin(),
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
    fn an_older_success_never_replaces_a_newer_one() {
        let cache = DiscoveryCache::new(8, MAX_LISTING_RESPONSE_BYTES, Duration::from_secs(60));
        let caller = caller("Bearer a");
        let older = cache.begin();
        let newer = cache.begin();
        let start = Instant::now();
        cache.store((caller, 0), newer, listing(0, "s", &["new"]), start);

        let later = start + Duration::from_secs(1);
        cache.store((caller, 0), older, listing(0, "s", &["old", "extra"]), later);

        let cached = cache.get(caller, 0, later).unwrap();
        assert_eq!(names(cached.tools.as_ref().unwrap()), ["new"]);
        assert_eq!(cache.bytes(), listing_bytes(cached.tools.as_ref().unwrap()).unwrap());
    }

    #[test]
    fn an_older_success_never_revives_a_refused_caller() {
        let cache = DiscoveryCache::new(8, MAX_LISTING_RESPONSE_BYTES, Duration::from_secs(60));
        let caller = caller("Bearer a");
        let older = cache.begin();
        let newer = cache.begin();
        let start = Instant::now();
        let refusal = DiscoveryError::Backend(McpBackendError::Rejected { status: 403 });
        cache.defer((caller, 0), newer, &refusal, start);

        let later = start + Duration::from_secs(1);
        cache.store((caller, 0), older, listing(0, "s", &["old"]), later);

        let cached = cache.get(caller, 0, later).unwrap();
        assert!(cached.tools.is_none());
        assert_eq!(cached.failure, Some(refusal.reason()));
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn an_older_refusal_never_drops_a_newer_listing() {
        let cache = DiscoveryCache::new(8, MAX_LISTING_RESPONSE_BYTES, Duration::from_secs(60));
        let caller = caller("Bearer a");
        let older = cache.begin();
        let newer = cache.begin();
        let start = Instant::now();
        cache.store((caller, 0), newer, listing(0, "s", &["new"]), start);
        let bytes = cache.bytes();

        let later = start + Duration::from_secs(1);
        let refusal = DiscoveryError::Backend(McpBackendError::Rejected { status: 401 });
        cache.defer((caller, 0), older, &refusal, later);

        let cached = cache.get(caller, 0, later).unwrap();
        assert_eq!(names(cached.tools.as_ref().unwrap()), ["new"]);
        assert_eq!(cache.bytes(), bytes);
    }

    #[test]
    fn an_older_success_after_a_newer_timeout_is_saved() {
        let cache = DiscoveryCache::new(8, MAX_LISTING_RESPONSE_BYTES, Duration::from_secs(60));
        let caller = caller("Bearer a");
        let older = cache.begin();
        let newer = cache.begin();
        let start = Instant::now();
        let timeout = DiscoveryError::Backend(McpBackendError::Timeout);
        cache.defer((caller, 0), newer, &timeout, start);

        let later = start + Duration::from_secs(1);
        cache.store((caller, 0), older, listing(0, "s", &["old"]), later);

        let cached = cache.get(caller, 0, later).unwrap();
        assert_eq!(names(cached.tools.as_ref().unwrap()), ["old"]);
    }

    #[test]
    fn an_older_timeout_after_a_newer_success_changes_nothing() {
        let max_age = Duration::from_secs(60);
        let cache = DiscoveryCache::new(8, MAX_LISTING_RESPONSE_BYTES, max_age);
        let caller = caller("Bearer a");
        let older = cache.begin();
        let newer = cache.begin();
        let start = Instant::now();
        cache.store((caller, 0), newer, listing(0, "s", &["new"]), start);

        let later = start + max_age;
        let timeout = DiscoveryError::Backend(McpBackendError::Timeout);
        cache.defer((caller, 0), older, &timeout, later);

        let cached = cache.get(caller, 0, later).unwrap();
        assert!(!cached.fresh, "an older timeout cannot defer the next discovery");
        assert_eq!(names(cached.tools.as_ref().unwrap()), ["new"]);
    }

    #[test]
    fn unusable_entries_are_swept_and_the_least_recently_read_is_evicted() {
        let cache = DiscoveryCache::new(2, MAX_LISTING_RESPONSE_BYTES, Duration::from_secs(10));
        let start = Instant::now();
        cache.store((caller("Bearer a"), 0), cache.begin(), listing(0, "s", &["a"]), start);
        cache.store(
            (caller("Bearer b"), 0),
            cache.begin(),
            listing(0, "s", &["b"]),
            start + Duration::from_secs(1),
        );
        cache
            .get(caller("Bearer a"), 0, start + Duration::from_secs(2))
            .unwrap();
        cache.store(
            (caller("Bearer c"), 0),
            cache.begin(),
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

    #[test]
    fn discovery_job_future_is_send_and_static() {
        fn assert_send_and_static<F: Future + Send + 'static>(_: fn(DiscoveryJob) -> F) {}
        assert_send_and_static(|job| async move { job.run(&mut None).await });
    }

    #[tokio::test]
    async fn full_admission_allows_joining_and_releases_capacity_after_completion() {
        let cache = Arc::new(DiscoveryCache::with_concurrency(
            8,
            MAX_LISTING_RESPONSE_BYTES,
            Duration::from_secs(60),
            1,
        ));
        let pages = Arc::new(ScriptedPages {
            pages: Mutex::new(vec![
                Ok(McpToolPage {
                    tools: vec![],
                    next_cursor: None,
                }),
                Ok(McpToolPage {
                    tools: vec![],
                    next_cursor: None,
                }),
            ]),
            cursors: Mutex::new(Vec::new()),
        });
        let make_job = || DiscoveryJob {
            servers: Arc::from([BrokerServer {
                cluster: Arc::from("c"),
                name: "s".to_owned(),
                path: "/mcp".to_owned(),
                tool_prefix: None,
            }]),
            index: 0,
            settings: Arc::new(settings()),
            limits: McpListingLimits {
                max_tools: 2,
                max_bytes: MAX_LISTING_RESPONSE_BYTES,
            },
            run: Arc::new(DiscoveryRun {
                callout: callout(),
                scope: JobScope::Stateless {
                    pages: Arc::<ScriptedPages>::clone(&pages),
                    version: Box::from("v"),
                },
            }),
        };
        let key = Some((caller("Bearer a"), 0));
        let DiscoveryLookup::InFlight(first) = cache.join_or_start(key, make_job) else {
            panic!("the first job has a slot");
        };
        let DiscoveryLookup::InFlight(waiter) = cache.join_or_start(key, || panic!("start only once")) else {
            panic!("a waiter can join at capacity");
        };
        assert!(matches!(
            cache.join_or_start(Some((caller("Bearer b"), 0)), || panic!("no second slot")),
            DiscoveryLookup::AtCapacity
        ));
        assert!(matches!(
            cache.join_or_start(None, || panic!("no uncached slot")),
            DiscoveryLookup::AtCapacity
        ));

        let (first, waiter) = tokio::join!(first, waiter);
        assert!(Arc::ptr_eq(&first.unwrap(), &waiter.unwrap()));
        let DiscoveryLookup::InFlight(uncached) = cache.join_or_start(None, make_job) else {
            panic!("a finished job releases its slot");
        };
        uncached.await.unwrap();
        assert_eq!(cache.len(), 1, "the uncached listing stays out of the cache");
        assert_eq!(pages.cursors.lock().unwrap().len(), 2);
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
        let servers = (0..6).map(|server| {
            let running = Arc::clone(&running);
            let peak = Arc::clone(&peak);
            let run = async move {
                let now = running.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                peak.fetch_max(now, std::sync::atomic::Ordering::SeqCst);
                tokio::task::yield_now().await;
                running.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                server * 10
            };
            (server, run)
        });
        let results = discover_concurrently(servers.collect()).await;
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
