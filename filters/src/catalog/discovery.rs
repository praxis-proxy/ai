// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Upstream model discovery with stale-while-revalidate caching.
//!
//! Every model list request is staged at a top-level cluster and runs through
//! the bound outbound chain, so credentials come from the chain (for example
//! `credential_injection` keyed by cluster) rather than from catalog config.
//!
//! Shared upstreams are cached. There is no long-lived background task: the
//! first catalog request fetches them inline. After that, a request that finds
//! the snapshot due for refresh is still answered from it and starts one
//! background refresh, so catalog requests never wait on a shared upstream once
//! warm. Each shared upstream has its own refresh deadline: one that fails
//! keeps its last known list and is retried sooner, without refreshing the
//! healthy upstreams early.
//!
//! Upstreams with a `user_credential` are fetched per request with the
//! caller's credential and never cached, so one caller's list is never served
//! to another.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use arc_swap::ArcSwapOption;
use bytes::Bytes;
use http::{HeaderMap, HeaderName, Method, uri::PathAndQuery};
use praxis_ai_apis::{CalloutCredentials, subrequest::SubRequestClient};
use praxis_filter::{
    CalloutOutcome, CalloutResponse, ChainBindingContext, ClusterRef, DeferredCredential, FilterError, FilterPipeline,
    FilteredSubrequestExecutor, PendingCredentials, RequestExtensions, StagedCluster, SubRequest, SubrequestRuntime,
};
use secrecy::{ExposeSecret as _, SecretString};
use serde::Deserialize;
use tokio::{sync::Mutex, time::Instant};
use tracing::{debug, warn};

use super::{
    config::{ModelCatalogConfig, UnconfiguredModels, UpstreamConfig, validate_id},
    listing::{Catalog, Overlay, UpstreamModel},
};

/// Budget for one upstream model list round trip.
const FETCH_TIMEOUT: Duration = Duration::from_secs(10);

/// Largest upstream model list page accepted.
const MAX_LIST_BYTES: usize = 4 * 1024 * 1024;

/// Most pages followed for one paginated upstream list.
pub(super) const MAX_PAGES: usize = 20;

/// Page size requested from paginated (Anthropic-shaped) upstreams.
const PAGE_LIMIT: u32 = 1000;

/// Upper bound on the delay before retrying after a failed refresh.
const FAILURE_RETRY: Duration = Duration::from_secs(5);

/// Builds the downstream attributes forwarded into each sub-request.
pub(super) type Runtime = dyn Fn() -> SubrequestRuntime + Send + Sync;

/// One known list per upstream, indexed like [`Discovery::upstreams`].
type Lists = Vec<Option<Arc<[UpstreamModel]>>>;

// -----------------------------------------------------------------------------
// Discovery
// -----------------------------------------------------------------------------

/// Upstream model lists and the catalog built from them.
pub(super) struct Discovery {
    /// Entries that decorate discovered models.
    overlay: Arc<Overlay>,
    /// Sub-request transport for model list fetches.
    client: SubRequestClient,
    /// Chain every model list request runs through.
    outbound: Arc<FilterPipeline>,
    /// Upstreams in config order; earlier upstreams win duplicate IDs.
    upstreams: Vec<Upstream>,
    /// Whether any upstream is fetched per request.
    has_caller_scoped: bool,
    /// Delay between successful refreshes.
    refresh_interval: Duration,
    /// Whether upstream models without an entry are listed.
    show_unconfigured: bool,
    /// Latest snapshot of shared upstreams; `None` until the first refresh.
    snapshot: ArcSwapOption<Snapshot>,
    /// Serializes refreshes so concurrent requests trigger one fetch.
    refresh_lock: Mutex<()>,
    /// Whether a background refresh is already scheduled.
    refreshing: AtomicBool,
}

/// One upstream cluster's model list endpoint.
struct Upstream {
    /// Cluster handle the request is staged at.
    cluster: ClusterRef,
    /// Model list path and any endpoint query.
    path: PathAndQuery,
    /// Caller credential, for upstreams fetched per request.
    user_credential: Option<UserCredential>,
}

/// Where a caller-scoped upstream reads and sends the caller's credential.
struct UserCredential {
    /// `callout_credentials` slot.
    slot: String,
    /// Authority the credential is bound to.
    authority: String,
    /// Header that carries it.
    header: HeaderName,
}

/// Shared upstream lists as of one refresh, and the catalog built from them.
pub(super) struct Snapshot {
    /// Catalog to serve; `None` while no shared upstream has ever answered.
    pub catalog: Option<Arc<Catalog>>,
    /// Last known list per upstream; always `None` for caller-scoped ones.
    lists: Lists,
    /// When each upstream is due for refresh; `None` for caller-scoped ones.
    due: Vec<Option<Instant>>,
    /// When the earliest upstream is due for refresh.
    refresh_at: Instant,
}

/// Why a catalog cannot be served for this request.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Unavailable {
    /// No upstream has returned a model list.
    NoList,
    /// A caller-scoped upstream needs a credential slot the caller lacks.
    MissingCredential(String),
}

/// Caller context for one catalog request.
pub(super) struct CallerContext<'a> {
    /// The caller's per-user credentials, when established.
    pub credentials: Option<&'a CalloutCredentials>,
    /// Downstream attributes forwarded into each sub-request.
    pub runtime: &'a Runtime,
}

/// Body of an OpenAI- or Anthropic-shaped model list response.
#[derive(Deserialize)]
struct ModelList {
    /// Listed models.
    data: Vec<UpstreamModel>,
    /// Whether another page follows (Anthropic).
    #[serde(default)]
    has_more: bool,
    /// Cursor for the next page (Anthropic).
    #[serde(default)]
    last_id: Option<String>,
}

impl Discovery {
    /// Resolve each upstream's cluster and keep the bound outbound chain.
    pub(super) fn new(
        cfg: &mut ModelCatalogConfig,
        overlay: Arc<Overlay>,
        client: SubRequestClient,
        outbound: Arc<FilterPipeline>,
        binding: &ChainBindingContext<'_>,
    ) -> Result<Self, FilterError> {
        let upstreams: Vec<Upstream> = std::mem::take(&mut cfg.upstreams)
            .into_iter()
            .map(|upstream| Upstream::new(upstream, binding))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            overlay,
            client,
            outbound,
            has_caller_scoped: upstreams.iter().any(Upstream::is_caller_scoped),
            upstreams,
            refresh_interval: Duration::from_secs(cfg.refresh_interval_secs),
            show_unconfigured: cfg.unconfigured_models == UnconfiguredModels::Show,
            snapshot: ArcSwapOption::empty(),
            refresh_lock: Mutex::new(()),
            refreshing: AtomicBool::new(false),
        })
    }

    /// Move every refresh deadline `by` earlier, as if that much time had
    /// passed (tests only).
    #[cfg(test)]
    pub(super) fn age_snapshot(&self, by: Duration) {
        let Some(snapshot) = self.snapshot.load_full() else {
            return;
        };
        let earlier = |instant: Instant| instant.checked_sub(by).unwrap_or(instant);
        self.snapshot.store(Some(Arc::new(Snapshot {
            catalog: snapshot.catalog.clone(),
            lists: snapshot.lists.clone(),
            due: snapshot.due.iter().map(|due| due.map(earlier)).collect(),
            refresh_at: earlier(snapshot.refresh_at),
        })));
    }

    /// Override the refresh interval (tests only).
    #[cfg(test)]
    pub(super) fn set_refresh_interval(&mut self, interval: Duration) {
        self.refresh_interval = interval;
    }

    /// Current snapshot without triggering a refresh (tests only).
    #[cfg(test)]
    pub(super) fn current(&self) -> Option<Arc<Snapshot>> {
        self.snapshot.load_full()
    }

    /// Catalog for one request: the shared snapshot, plus a per-request fetch
    /// of every caller-scoped upstream.
    ///
    /// Fails closed before contacting any upstream when a caller-scoped
    /// upstream's credential slot is missing.
    pub(super) async fn catalog(self: &Arc<Self>, caller: &CallerContext<'_>) -> Result<Arc<Catalog>, Unavailable> {
        if !self.has_caller_scoped {
            return self
                .snapshot()
                .await
                .and_then(|snapshot| snapshot.catalog.clone())
                .ok_or(Unavailable::NoList);
        }

        let secrets = self.caller_secrets(caller.credentials)?;
        let snapshot = self.snapshot().await;
        let mut lists: Lists = snapshot
            .as_ref()
            .map_or_else(|| vec![None; self.upstreams.len()], |snapshot| snapshot.lists.clone());
        self.fetch_caller_lists(&mut lists, &secrets, caller).await;
        self.build_catalog(&lists).ok_or(Unavailable::NoList)
    }

    /// Fetch every caller-scoped upstream concurrently into `lists`.
    async fn fetch_caller_lists(
        &self,
        lists: &mut Lists,
        secrets: &[Option<&SecretString>],
        caller: &CallerContext<'_>,
    ) {
        let fetches = self
            .upstreams
            .iter()
            .zip(secrets)
            .enumerate()
            .filter_map(|(index, (upstream, secret))| {
                secret
                    .as_ref()
                    .map(|secret| async move { (index, upstream.fetch(self, caller.runtime, Some(secret)).await) })
            });
        for (index, result) in futures::future::join_all(fetches).await {
            match result {
                Ok(models) => {
                    if let Some(slot) = lists.get_mut(index) {
                        *slot = Some(Arc::from(models));
                    }
                },
                Err(error) => self.log_failure(index, &error),
            }
        }
    }

    /// The caller's secret for each caller-scoped upstream, `None` for shared
    /// ones.
    fn caller_secrets<'c>(
        &self,
        credentials: Option<&'c CalloutCredentials>,
    ) -> Result<Vec<Option<&'c SecretString>>, Unavailable> {
        self.upstreams
            .iter()
            .map(|upstream| {
                let Some(credential) = &upstream.user_credential else {
                    return Ok(None);
                };
                credentials
                    .and_then(|credentials| credentials.get(&credential.slot))
                    .filter(|secret| !secret.expose_secret().is_empty())
                    .map(Some)
                    .ok_or_else(|| Unavailable::MissingCredential(credential.slot.clone()))
            })
            .collect()
    }

    /// Current shared snapshot, fetching inline only when none exists yet.
    pub(super) async fn snapshot(self: &Arc<Self>) -> Option<Arc<Snapshot>> {
        if let Some(snapshot) = self.snapshot.load_full() {
            if Instant::now() >= snapshot.refresh_at {
                self.spawn_refresh();
            }
            return Some(snapshot);
        }
        self.refresh_if_due().await;
        self.snapshot.load_full()
    }

    /// Start one background refresh unless one is already scheduled.
    fn spawn_refresh(self: &Arc<Self>) {
        if self.refreshing.swap(true, Ordering::AcqRel) {
            return;
        }
        let discovery = Arc::clone(self);
        drop(tokio::spawn(async move {
            discovery.refresh_if_due().await;
            discovery.refreshing.store(false, Ordering::Release);
        }));
    }

    /// Refresh unless another caller did while this one waited for the lock.
    pub(super) async fn refresh_if_due(&self) {
        let _guard = self.refresh_lock.lock().await;
        let previous = self.snapshot.load_full();
        if previous
            .as_ref()
            .is_some_and(|snapshot| Instant::now() < snapshot.refresh_at)
        {
            return;
        }
        let snapshot = self.refresh(previous.as_deref()).await;
        self.snapshot.store(Some(Arc::new(snapshot)));
    }

    /// Fetch every due shared upstream and rebuild the shared catalog.
    async fn refresh(&self, previous: Option<&Snapshot>) -> Snapshot {
        let (lists, due) = self.fetch_shared_lists(previous).await;
        let catalog = self
            .build_catalog(&lists)
            .or_else(|| previous.and_then(|p| p.catalog.clone()));
        let refresh_at = due
            .iter()
            .flatten()
            .min()
            .copied()
            .unwrap_or_else(|| Instant::now() + self.refresh_interval);
        Snapshot {
            catalog,
            lists,
            due,
            refresh_at,
        }
    }

    /// Fetch every shared upstream that is due, keeping the last known list of
    /// any that is not due or fails. Returns the lists and each upstream's next
    /// deadline.
    async fn fetch_shared_lists(&self, previous: Option<&Snapshot>) -> (Lists, Vec<Option<Instant>>) {
        let mut lists = Vec::with_capacity(self.upstreams.len());
        let mut due = Vec::with_capacity(self.upstreams.len());
        for (index, upstream) in self.upstreams.iter().enumerate() {
            if upstream.is_caller_scoped() {
                lists.push(None);
                due.push(None);
                continue;
            }
            let last = previous.and_then(|snapshot| snapshot.lists.get(index).cloned().flatten());
            let deadline = previous.and_then(|snapshot| snapshot.due.get(index).copied().flatten());
            let (list, deadline) = match deadline.filter(|deadline| Instant::now() < *deadline) {
                Some(deadline) => (last, deadline),
                None => self.fetch_shared(index, upstream, last).await,
            };
            lists.push(list);
            due.push(Some(deadline));
        }
        (lists, due)
    }

    /// Fetch one shared upstream, falling back to `last` on failure. The next
    /// deadline is the refresh interval after a success and the shorter retry
    /// delay after a failure.
    async fn fetch_shared(
        &self,
        index: usize,
        upstream: &Upstream,
        last: Option<Arc<[UpstreamModel]>>,
    ) -> (Option<Arc<[UpstreamModel]>>, Instant) {
        match upstream.fetch(self, &detached_runtime, None).await {
            Ok(models) => (Some(Arc::from(models)), Instant::now() + self.refresh_interval),
            Err(error) => {
                self.log_failure(index, &error);
                (last, Instant::now() + FAILURE_RETRY.min(self.refresh_interval))
            },
        }
    }

    /// Log a failed fetch without its credential.
    fn log_failure(&self, index: usize, error: &str) {
        let cluster = self.upstreams.get(index).map_or("", |upstream| upstream.cluster.name());
        warn!(%cluster, %error, "model_catalog: model list fetch failed");
    }

    /// Build a catalog from the known lists, or `None` when there are none.
    fn build_catalog(&self, lists: &[Option<Arc<[UpstreamModel]>>]) -> Option<Arc<Catalog>> {
        let listings: Vec<&[UpstreamModel]> = lists.iter().filter_map(Option::as_deref).collect();
        if listings.is_empty() {
            return None;
        }
        match Catalog::from_upstreams(&self.overlay, &listings, self.show_unconfigured) {
            Ok(catalog) => Some(Arc::new(catalog)),
            Err(error) => {
                warn!(%error, "model_catalog: failed to build catalog from upstream lists");
                None
            },
        }
    }
}

/// Runtime for a shared refresh, which no single caller owns.
fn detached_runtime() -> SubrequestRuntime {
    SubrequestRuntime::new(None, false, None, std::time::Instant::now())
}

// -----------------------------------------------------------------------------
// Upstream
// -----------------------------------------------------------------------------

impl Upstream {
    /// Resolve the cluster and validate the caller credential binding.
    fn new(cfg: UpstreamConfig, binding: &ChainBindingContext<'_>) -> Result<Self, FilterError> {
        let cluster = binding.cluster(&cfg.cluster).map_err(|error| -> FilterError {
            format!("model_catalog: upstream cluster '{}': {error}", cfg.cluster).into()
        })?;
        let user_credential = cfg
            .user_credential
            .map(|credential| -> Result<UserCredential, FilterError> {
                let header = HeaderName::try_from(credential.header.as_str())
                    .map_err(|error| -> FilterError { format!("model_catalog: {error}").into() })?;
                // Validate the binding now so a bad authority fails config load.
                DeferredCredential::new(&credential.authority, header.clone(), "placeholder").map_err(
                    |error| -> FilterError {
                        format!("model_catalog: user_credential for upstream '{}': {error}", cfg.cluster).into()
                    },
                )?;
                Ok(UserCredential {
                    slot: credential.slot,
                    authority: credential.authority,
                    header,
                })
            })
            .transpose()?;
        let path = cfg.path.parse().map_err(|error| -> FilterError {
            format!("model_catalog: path for upstream '{}' is invalid: {error}", cfg.cluster).into()
        })?;
        Ok(Self {
            cluster,
            path,
            user_credential,
        })
    }

    /// Whether this upstream is fetched per request.
    fn is_caller_scoped(&self) -> bool {
        self.user_credential.is_some()
    }

    /// Fetch every page of the model list.
    ///
    /// A list that still advertises another page after [`MAX_PAGES`] pages is
    /// an error, so an incomplete list never replaces the last complete one.
    async fn fetch(
        &self,
        discovery: &Discovery,
        runtime: &Runtime,
        secret: Option<&SecretString>,
    ) -> Result<Vec<UpstreamModel>, String> {
        let mut models = Vec::new();
        let mut after_id: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let uri = self.page_uri(after_id.as_deref())?;
            let body = self.fetch_page(discovery, runtime(), uri, secret).await?;
            let page = self.parse(&body)?;
            models.extend(page.data);
            match (page.has_more, page.last_id) {
                (true, Some(cursor)) => after_id = Some(cursor),
                _ => return Ok(models),
            }
        }
        Err(format!("model list has more than {MAX_PAGES} pages"))
    }

    /// URI of one model list page. Pages after the first replace any endpoint
    /// `limit` and `after_id` parameters and keep every other one.
    fn page_uri(&self, after_id: Option<&str>) -> Result<http::Uri, String> {
        let Some(cursor) = after_id else {
            return Ok(http::Uri::from(self.path.clone()));
        };
        let mut query = String::new();
        for pair in self.path.query().unwrap_or_default().split('&') {
            let name = pair.split_once('=').map_or(pair, |(name, _)| name);
            if !pair.is_empty() && name != "limit" && name != "after_id" {
                query.push_str(pair);
                query.push('&');
            }
        }
        format!(
            "{}?{query}limit={PAGE_LIMIT}&after_id={}",
            self.path.path(),
            encode_query(cursor)
        )
        .parse()
        .map_err(|error| format!("invalid model list path: {error}"))
    }

    /// Run one model list request through the outbound chain.
    #[expect(
        clippy::large_stack_frames,
        reason = "the filtered subrequest executor future is boxed; the frame holds the staged request"
    )]
    async fn fetch_page(
        &self,
        discovery: &Discovery,
        runtime: SubrequestRuntime,
        uri: http::Uri,
        secret: Option<&SecretString>,
    ) -> Result<Bytes, String> {
        let request = SubRequest {
            method: Method::GET,
            uri,
            headers: HeaderMap::new(),
            body: Bytes::new(),
        };
        let extensions = self.stage(secret)?;
        let deadline = std::time::Instant::now() + FETCH_TIMEOUT;
        let executor = FilteredSubrequestExecutor::for_callout(
            discovery.client.clone(),
            runtime,
            0,
            MAX_LIST_BYTES,
            FETCH_TIMEOUT,
        );
        let outcome = Box::pin(executor.run_classified(&discovery.outbound, &request, extensions, deadline))
            .await
            .map_err(|error| format!("request failed: {error}"))?;
        successful_body(outcome)
    }

    /// Stage this upstream's cluster and, for a caller-scoped upstream, the
    /// caller's credential.
    fn stage(&self, secret: Option<&SecretString>) -> Result<RequestExtensions, String> {
        let mut extensions = RequestExtensions::default();
        extensions.insert(StagedCluster::new(&self.cluster));
        if let (Some(credential), Some(secret)) = (&self.user_credential, secret) {
            // Core injects the caller's credential only after the chain
            // resolves this exact authority, and drops it otherwise.
            let mut pending = PendingCredentials::new();
            pending.push(
                DeferredCredential::new(&credential.authority, credential.header.clone(), secret.expose_secret())
                    .map_err(|error| error.to_string())?,
            );
            extensions.insert(pending);
        }
        Ok(extensions)
    }

    /// Parse a model list page, dropping IDs the catalog cannot serve.
    fn parse(&self, body: &[u8]) -> Result<ModelList, String> {
        let mut list: ModelList =
            serde_json::from_slice(body).map_err(|error| format!("invalid model list: {error}"))?;
        list.data.retain(|model| {
            let valid = validate_id(&model.id).is_ok();
            if !valid {
                debug!(cluster = %self.cluster.name(), "model_catalog: skipping upstream model with an unroutable id");
            }
            valid
        });
        Ok(list)
    }
}

/// The body of a successful buffered model list response.
fn successful_body(outcome: CalloutOutcome) -> Result<Bytes, String> {
    let response = match outcome {
        CalloutOutcome::Response(CalloutResponse::Buffered(response)) => response,
        CalloutOutcome::ResponseTooLarge { limit, .. } => return Err(format!("model list exceeded {limit} bytes")),
        _ => return Err("unsupported model list response".to_owned()),
    };
    if !(200..300).contains(&response.status) {
        return Err(format!("upstream returned HTTP status {}", response.status));
    }
    Ok(response.body)
}

/// Percent-encode a pagination cursor for a query string.
fn encode_query(value: &str) -> String {
    url::form_urlencoded::byte_serialize(value.as_bytes()).collect()
}
