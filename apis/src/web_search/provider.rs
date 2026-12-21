// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Search provider abstraction and implementations.
//!
//! Uses [`SubRequestClient`] from praxis-core for HTTP callouts
//! with connection pooling, admission control, and TLS.
//!
//! [`SubRequestClient`]: praxis_core::subrequest::SubRequestClient

use std::{
    future::Future,
    sync::Arc,
    time::{Duration, Instant},
};

use bytes::Bytes;
use http::HeaderMap;
use praxis_core::connectivity::{
    PreparedSubrequest, PreparedTarget, UrlResolutionPolicy, prepare_url_target_with_policy,
};
use praxis_filter::{
    CalloutOutcome, CalloutResponse, DeferredCredential, FilterError, FilterPipeline, FilteredSubrequestExecutor,
    HttpFilterContext, IterationState, PendingCredentials, RequestExtensions, StagedUpstream, StagedUpstreamFallback,
    SubrequestRuntime,
};
use secrecy::ExposeSecret as _;
use serde_json::Value;
use tracing::{debug, warn};

use super::{
    ValidatedConfig,
    config::{SearchContextSize, SearchProvider},
};
use crate::{
    callout_identity::CalloutIdentity,
    credential_source::SecretHandle,
    subrequest::{SubRequest, SubRequestClient, SubResponse},
};

/// Response body cap for search callouts (1 MiB). Distinct from
/// `max_body_bytes` which governs inbound request buffering.
pub(crate) const MAX_SEARCH_RESPONSE_BYTES: usize = 1_048_576;

// -----------------------------------------------------------------------------
// SearchResult
// -----------------------------------------------------------------------------

/// A single search result.
#[derive(Debug, Clone)]
pub(crate) struct SearchResult {
    /// Result title.
    pub title: String,
    /// Result URL.
    pub url: String,
    /// Snippet or description.
    pub snippet: String,
}

// -----------------------------------------------------------------------------
// SearchOutcome
// -----------------------------------------------------------------------------

/// Outcome of a search execution.
#[derive(Debug)]
pub(crate) enum SearchOutcome {
    /// Search succeeded. An empty vector is a successful zero-result search.
    Results(Vec<SearchResult>),
    /// The request-wide retained-payload allowance stopped body collection.
    /// This must terminate the logical response, not become a provider failure.
    RetainedLimitExceeded,
    /// Search failed — timeout, transport error, non-2xx status, oversized
    /// response, or unparseable body. Callers continue with a truthful failed
    /// tool result rather than exposing provider details to the client.
    Failed,
}

// -----------------------------------------------------------------------------
// CalloutContext
// -----------------------------------------------------------------------------

/// Downstream caller attributes and outbound recursion depth captured for one
/// web-search callout.
///
/// The owning filter builds this from its [`HttpFilterContext`] so the outbound
/// chain and the [`FilteredSubrequestExecutor`] observe the *originating*
/// request rather than a synthetic anonymous caller at depth zero:
///
/// - `runtime` forwards the client address, downstream TLS state, peer identity, and request-start instant, so outbound
///   security and observability filters see the real client and duration accounting stays consistent.
/// - `depth` carries the request's current outbound recursion depth (read from the IRR-owned [`IterationState`] in
///   request extensions), so the executor stamps the callout at `depth + 1` and a recursive target remains accountable
///   to the IRR depth ceiling instead of resetting the count.
///
/// [`FilteredSubrequestExecutor`]: `praxis_filter::FilteredSubrequestExecutor`
pub(crate) struct CalloutContext {
    /// Downstream attributes forwarded to the outbound chain.
    runtime: SubrequestRuntime,
    /// Current outbound recursion depth of the owning request.
    depth: u8,
}

impl CalloutContext {
    /// Capture the caller context and current outbound depth from the owning
    /// filter's request context.
    ///
    /// The `peer_identity` `Arc` is cloned at this ownership boundary because
    /// [`SubrequestRuntime`] owns the forwarded identity for the callout's
    /// lifetime; the clone only bumps a refcount.
    pub(crate) fn from_filter_context(ctx: &HttpFilterContext<'_>) -> Self {
        Self {
            runtime: SubrequestRuntime::from_context(ctx),
            depth: current_outbound_depth(ctx),
        }
    }

    /// Build a synthetic top-level callout context for tests: an anonymous
    /// caller (no client address, plaintext downstream, no peer identity) at
    /// outbound depth zero.
    #[cfg(test)]
    pub(crate) fn for_test() -> Self {
        Self {
            runtime: SubrequestRuntime::new(None, false, None, Instant::now()),
            depth: 0,
        }
    }
}

/// Read the request's current outbound recursion depth from the IRR-owned
/// [`IterationState`] in request extensions.
///
/// The `iterative_request_router` captures the inbound `x-praxis-iterative-depth`
/// framework header into [`IterationState`] and then strips every reserved
/// `x-praxis-*` header before it builds each step's context, so a step filter can
/// no longer read the depth from the request headers — it must read the state the
/// router injected. A request with no [`IterationState`] (a top-level, non-IRR
/// placement such as the standalone `web-search.yaml`) is at depth zero.
fn current_outbound_depth(ctx: &HttpFilterContext<'_>) -> u8 {
    ctx.extensions.get::<IterationState>().map_or(0, IterationState::depth)
}

// -----------------------------------------------------------------------------
// SearchClient
// -----------------------------------------------------------------------------

/// HTTP search client using [`SubRequestClient`] from praxis-core.
///
/// [`SubRequestClient`]: praxis_core::subrequest::SubRequestClient
pub(crate) struct SearchClient {
    /// Sub-request client for bounded search callouts.
    client: SubRequestClient,
    /// Per-request timeout.
    timeout: Duration,
    /// Search backend provider.
    provider: SearchProvider,
    /// Published handle to the shared provider API key. A `None` payload (a
    /// post-startup rotation gap) fails the callout closed rather than dialing
    /// the provider unauthenticated.
    api_key: SecretHandle,
    /// Default search context size.
    default_context_size: SearchContextSize,
    /// Override the provider's default API base URL.
    base_url: Option<String>,
}

impl std::fmt::Debug for SearchClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SearchClient")
            .field("client", &self.client)
            .field("timeout", &self.timeout)
            .field("provider", &self.provider)
            .field("api_key", &"[REDACTED]")
            .field("default_context_size", &self.default_context_size)
            .field("base_url", &self.base_url)
            .finish()
    }
}

/// The default API base URL for a search provider, used when the filter config
/// supplies no `base_url` override.
fn default_base_url(provider: SearchProvider) -> &'static str {
    match provider {
        SearchProvider::Brave => "https://api.search.brave.com",
        SearchProvider::Tavily => "https://api.tavily.com",
        SearchProvider::You => "https://api.you.com",
    }
}

/// The request header and value prefix a provider carries its API key under.
///
/// Every provider authenticates with a header credential that the executor
/// injects only after it resolves and pins the destination, so the secret never
/// rides the in-chain request (neither its headers nor its body) and can reach
/// only the provider authority it was staged for. Brave and You.com send the raw
/// key under a provider-specific header; Tavily sends it as an RFC 6750 bearer
/// token in `Authorization` (its documented scheme — the key is never placed in
/// the JSON body, which the outbound chain can read). The prefix is prepended to
/// the secret to form the header value; it is empty for the raw-key providers.
fn provider_auth(provider: SearchProvider) -> (http::HeaderName, &'static str) {
    match provider {
        SearchProvider::Brave => (http::HeaderName::from_static("x-subscription-token"), ""),
        SearchProvider::You => (http::HeaderName::from_static("x-api-key"), ""),
        SearchProvider::Tavily => (http::header::AUTHORIZATION, "Bearer "),
    }
}

/// Compute the exact `host:port` authority a deferred provider credential must
/// bind to, derived from the callout URL the executor resolves its destination
/// from.
///
/// The executor resolves the callout destination from this same URL (via
/// [`prepare_url_target_with_policy`]), so binding the credential to the authority derived
/// here matches the resolved destination by construction while being dropped,
/// zeroized, on any host *or* port divergence — an exact authority, never a host
/// wildcard. The port is the URL's explicit port, else the scheme default (443
/// for `https` or a scheme-less URL, 80 for `http`) — the same effective port the
/// executor pins. `Uri::host` already returns `IPv6` literals bracketed, so only
/// an unbracketed literal is re-bracketed here; [`DeferredCredential::new`]
/// requires bracketed `IPv6` to separate host from port.
///
/// # Errors
///
/// Returns [`FilterError`] if `url` is not a valid URI or carries no host.
fn credential_authority(url: &str) -> Result<String, FilterError> {
    let uri = http::Uri::try_from(url).map_err(|e| {
        FilterError::from(format!(
            "search callout URL is not a valid URI for credential binding: {e}"
        ))
    })?;
    let host = uri
        .host()
        .ok_or_else(|| FilterError::from("search callout URL has no host for credential binding".to_owned()))?;
    let port = uri.port_u16().unwrap_or_else(|| match uri.scheme_str() {
        Some("http") => 80,
        _ => 443,
    });
    // `http::Uri::host()` already returns an IPv6 literal bracketed (`[::1]`), so
    // only bracket an unbracketed literal; re-bracketing a bracketed host would
    // produce `[[::1]]` and no longer parse as `host:port`.
    let authority = if host.starts_with('[') || !host.contains(':') {
        format!("{host}:{port}")
    } else {
        format!("[{host}]:{port}")
    };
    Ok(authority)
}

/// Whether `country` is a well-formed ISO 3166-1 alpha-2 code: exactly two ASCII
/// letters. This is the format OpenAI's `user_location.country` and the providers
/// that honor it (You.com's JSON enum) document; it is a syntactic check, not a
/// lookup against any provider's accepted subset.
///
/// Only the OpenAI Responses preflight (via [`SearchClient::country_is_representable`])
/// consumes this, so it is compiled out of the lean build where that module is absent.
#[cfg(feature = "openai-responses")]
fn is_iso_3166_alpha2(country: &str) -> bool {
    country.len() == 2 && country.bytes().all(|byte| byte.is_ascii_alphabetic())
}

impl SearchClient {
    /// Build a search client from validated filter config.
    ///
    /// The API key is already validated as a legal HTTP header value when its
    /// [`SecretHandle`] is published (see `build_config`); the handle is cloned
    /// here (a cheap `Arc` bump) so request-time staging always reads the live
    /// token.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the effective base URL does not yield a
    /// bindable `host:port` authority.
    pub(crate) fn from_config(
        filter_name: &'static str,
        config: &ValidatedConfig,
        subrequest_client: SubRequestClient,
    ) -> Result<Self, FilterError> {
        // Validate up front that the effective base URL yields a bindable
        // `host:port` authority: a malformed authority would otherwise only
        // surface at callout time, silently dropping the deferred credential and
        // dialing the provider unauthenticated. Every provider defers a header
        // credential bound to this authority.
        // Strip trailing slashes once at construction so `/api` and `/api/`
        // produce the same provider endpoint when builders append `/…` paths.
        // Matches `openai/api_client` and `file_search_dispatch` base handling.
        let base_url = config
            .base_url
            .as_deref()
            .map(|base| base.trim_end_matches('/').to_owned());
        let base = base_url.as_deref().unwrap_or_else(|| default_base_url(config.provider));
        credential_authority(base)
            .map_err(|e| FilterError::from(format!("{filter_name}: invalid search base URL: {e}")))?;
        Ok(Self {
            client: subrequest_client,
            timeout: Duration::from_millis(config.timeout_ms),
            provider: config.provider,
            api_key: config.api_key.clone(),
            default_context_size: config.default_context_size,
            base_url,
        })
    }

    /// Execute a web search query through the bound outbound filter chain.
    ///
    /// `outbound` is the provider callout's prebuilt outbound chain (bound once
    /// at pipeline-build time via `ChainBindingContext::bind_chain`). The chain
    /// carries cross-cutting concerns (observability, security, credential
    /// injection); destination authority, DNS/SSRF, TLS/SNI, and `Host` are
    /// enforced centrally by the executor at transport time.
    #[expect(
        clippy::too_many_arguments,
        reason = "threads the caller's per-callout identity through the fixed staging chain"
    )]
    pub(crate) async fn search(
        &self,
        outbound: &Arc<FilterPipeline>,
        callout: CalloutContext,
        query: &str,
        context_size: Option<SearchContextSize>,
        country: Option<&str>,
        identity: &CalloutIdentity,
    ) -> SearchOutcome {
        self.search_with_response_limit(
            outbound,
            callout,
            query,
            context_size,
            country,
            identity,
            MAX_SEARCH_RESPONSE_BYTES,
        )
        .await
    }

    /// Execute a search with a body ceiling derived from the enclosing
    /// request's retained-payload budget.
    #[expect(
        clippy::too_many_arguments,
        reason = "the caller supplies identity and the request-wide body ceiling"
    )]
    pub(crate) async fn search_with_response_limit(
        &self,
        outbound: &Arc<FilterPipeline>,
        callout: CalloutContext,
        query: &str,
        context_size: Option<SearchContextSize>,
        country: Option<&str>,
        identity: &CalloutIdentity,
        response_limit: usize,
    ) -> SearchOutcome {
        let size = context_size.unwrap_or(self.default_context_size);
        let count = size.result_count();
        debug!(
            provider = self.provider.as_str(),
            query_bytes = query.len(),
            count,
            has_country = country.is_some(),
            "executing web search"
        );
        // Only `country` is threaded to the provider: it is an ISO 3166-1 alpha-2
        // code that Brave and You.com accept verbatim. Tavily's `country` is a
        // full-name enum the ISO code cannot be faithfully mapped to, and no
        // provider exposes city/region/timezone parameters; those unsupported
        // location fields are rejected up front by the dispatcher rather than
        // silently dropped (issue #1548), so they never reach a request builder.
        let (url, request) = match self.provider {
            SearchProvider::Brave => self.build_brave_request(query, count, country),
            SearchProvider::Tavily => self.build_tavily_request(query, size),
            SearchProvider::You => self.build_you_request(query, count, country),
        };
        self.execute_search_with_limit(outbound, callout, &url, request, identity, response_limit)
            .await
    }

    /// Provider name for diagnostics and client-facing rejection messages.
    ///
    /// Only the OpenAI Responses preflight consumes this, so it is compiled out of
    /// the lean build where that module is absent.
    #[cfg(feature = "openai-responses")]
    pub(crate) fn provider_name(&self) -> &'static str {
        self.provider.as_str()
    }

    /// Canonical `user_location` fields the configured provider cannot faithfully
    /// honor, in a stable order; empty when every present field is representable.
    ///
    /// Only `country` — an ISO 3166-1 alpha-2 code — maps cleanly, and only to the
    /// providers that accept that exact format (Brave, You.com). Tavily's `country`
    /// parameter is a full country-name enum that the canonical ISO code cannot be
    /// faithfully converted to, so Tavily honors no location field. No integrated
    /// provider exposes a city, region, or timezone parameter, so those are
    /// unsupported for every provider. The dispatcher rejects the request when this
    /// is non-empty rather than silently dropping the fields (issue #1548). A
    /// `null` or empty-string member is a canonical "unset" and is never reported.
    ///
    /// Only the OpenAI Responses preflight consumes this, so it is compiled out of
    /// the lean build where that module is absent.
    #[cfg(feature = "openai-responses")]
    pub(crate) fn unsupported_location_fields(&self, user_location: &Value) -> Vec<&'static str> {
        let Some(location) = user_location.as_object() else {
            return Vec::new();
        };
        let present = |field: &str| {
            location
                .get(field)
                .is_some_and(|value| value.as_str().is_some_and(|text| !text.is_empty()))
        };
        let country_supported = matches!(self.provider, SearchProvider::Brave | SearchProvider::You);
        let mut unsupported = Vec::new();
        if present("country") && !country_supported {
            unsupported.push("country");
        }
        for field in ["city", "region", "timezone"] {
            if present(field) {
                unsupported.push(field);
            }
        }
        unsupported
    }

    /// Whether the configured provider can faithfully forward the given `country`.
    ///
    /// Both Brave and You.com type `country` as an ISO 3166-1 alpha-2 enum — Brave
    /// in its `X-Loc-Country` request header, You.com in a JSON body — so a value
    /// that is not a well-formed alpha-2 code (two ASCII letters) cannot be a valid
    /// member and is rejected here. A well-formed alpha-2 code is always
    /// header-encodable, so this is strictly tighter than [`build_brave_request`]'s
    /// `HeaderValue::from_str` and the builder never sees a value it cannot send.
    /// Neither provider's accepted subset is publicly enumerated, so a
    /// well-formed-but-unsupported code is still forwarded and surfaces as a
    /// provider error rather than being validated away against a guessed list.
    /// Either way the preflight rejects an unrepresentable value rather than letting
    /// dispatch silently drop it and search without the caller's location (issue
    /// #1548). Tavily reports `country` unsupported before this is consulted, so it
    /// never constrains the value.
    ///
    /// [`build_brave_request`]: SearchClient::build_brave_request
    #[cfg(feature = "openai-responses")]
    pub(crate) fn country_is_representable(&self, country: &str) -> bool {
        match self.provider {
            SearchProvider::Brave | SearchProvider::You => is_iso_3166_alpha2(country),
            SearchProvider::Tavily => true,
        }
    }

    /// Execute a search request through the outbound chain and map the response
    /// to a [`SearchOutcome`].
    ///
    /// The provider destination is resolved with [`prepare_url_target_with_policy`] (a
    /// permissive validation hook — private-address/SSRF enforcement is deferred
    /// to the executor's connect-time `build_peer`, gated by
    /// `insecure_options.allow_private_upstreams`) and staged as a
    /// [`StagedUpstream`] (plus a [`StagedUpstreamFallback`] address set) in the
    /// sub-request extensions. The executor seeds `filter_ctx.upstream` from the
    /// staged upstream before the request phase and re-pins it afterward, so the
    /// outbound chain needs no upstream-selecting filter and cannot retarget the
    /// callout. [`PreparedTarget::bind`] rewrites the request `Host` to the URL
    /// authority and its target to the origin-form path+query.
    ///
    /// [`PreparedTarget::bind`]: praxis_core::connectivity::PreparedTarget::bind
    #[expect(
        clippy::too_many_arguments,
        reason = "threads the caller's per-callout identity through the fixed staging chain"
    )]
    #[cfg(test)]
    async fn execute_search(
        &self,
        outbound: &Arc<FilterPipeline>,
        callout: CalloutContext,
        url: &str,
        request: SubRequest,
        identity: &CalloutIdentity,
    ) -> SearchOutcome {
        self.execute_search_with_limit(outbound, callout, url, request, identity, MAX_SEARCH_RESPONSE_BYTES)
            .await
    }

    /// Execute one provider request with the selected response body limit.
    #[expect(
        clippy::too_many_arguments,
        reason = "staged callout carries the request-wide body ceiling"
    )]
    async fn execute_search_with_limit(
        &self,
        outbound: &Arc<FilterPipeline>,
        callout: CalloutContext,
        url: &str,
        request: SubRequest,
        identity: &CalloutIdentity,
        response_limit: usize,
    ) -> SearchOutcome {
        if response_limit == 0 {
            return SearchOutcome::RetainedLimitExceeded;
        }
        // A callout receives at most its configured timeout and never a fresh
        // budget beyond the enclosing IRR's absolute request deadline. This is
        // recomputed for every round, so later calls inherit only the time that
        // remains after prior inference and tool work.
        let deadline = identity.deadline(Instant::now(), self.timeout);
        let Some((prepared, extensions)) = self.prepare_staged_request(url, request, deadline, identity).await else {
            return SearchOutcome::Failed;
        };
        // Build the executor here (a small struct) so the caller context is
        // consumed at the staging boundary; the large `run` future stays boxed
        // inside `dispatch_callout`.
        let executor = FilteredSubrequestExecutor::for_callout(
            self.client.clone(),
            callout.runtime,
            callout.depth,
            response_limit.min(MAX_SEARCH_RESPONSE_BYTES),
            self.timeout,
        );
        let result = Self::dispatch_callout(&executor, outbound, prepared.request(), extensions, deadline).await;
        self.map_callout_outcome(result, response_limit < MAX_SEARCH_RESPONSE_BYTES)
    }

    /// Resolve and stage the provider destination for a callout.
    ///
    /// Returns the bound request and the executor extensions: the pinned callout
    /// [`StagedUpstream`], its [`StagedUpstreamFallback`] address set, and the API
    /// key staged as an authority-bound [`PendingCredentials`] (every provider
    /// defers a header credential). A resolution or staging failure logs and
    /// returns `None`, which the caller maps to [`SearchOutcome::Failed`].
    async fn prepare_staged_request(
        &self,
        url: &str,
        request: SubRequest,
        deadline: Instant,
        identity: &CalloutIdentity,
    ) -> Option<(PreparedSubrequest, RequestExtensions)> {
        // Private-address / SSRF enforcement is deferred to the executor's
        // connect-time `build_peer`, so this hook is permissive. The provider
        // endpoint is operator-configured, so it resolves through the shared
        // DNS cache.
        let target =
            match prepare_url_target_with_policy(url, deadline, |_addrs| Ok(()), UrlResolutionPolicy::OperatorCached)
                .await
            {
                Ok(target) => target,
                Err(e) => {
                    warn!(provider = self.provider.as_str(), error = %e, "search callout target preparation failed");
                    return None;
                },
            };
        // Assemble the executor extensions while `target` is still owned, then
        // let `bind` consume it into the origin-form request.
        let extensions = self.stage_extensions(&target, url, identity)?;
        Some((target.bind(request), extensions))
    }

    /// Assemble the executor extensions for a resolved target: the pinned callout
    /// [`StagedUpstream`], its [`StagedUpstreamFallback`] address set, the caller's
    /// trusted [`StateOwner`] when present, and the API key staged as an
    /// authority-bound [`PendingCredentials`]. Any staging failure logs and returns
    /// `None` (fail-closed) rather than dialing the provider degraded.
    ///
    /// [`StateOwner`]: crate::StateOwner
    fn stage_extensions(
        &self,
        target: &PreparedTarget,
        url: &str,
        identity: &CalloutIdentity,
    ) -> Option<RequestExtensions> {
        // Stage the resolved upstream (pinned to the primary validated address)
        // and the full validated address set. The executor seeds
        // `filter_ctx.upstream` from the `StagedUpstream` before the request
        // phase, re-pins it afterward to defeat mid-chain retargeting, and — on a
        // connection refusal to the pinned address — advances through the
        // `StagedUpstreamFallback` addresses (the DNS fallback a direct-dial
        // transport performs) without re-resolving. Every address was
        // SSRF-validated together and each literal is re-checked at connect time.
        let staged = match StagedUpstream::from_prepared_target(target) {
            Ok(staged) => staged,
            Err(e) => {
                warn!(provider = self.provider.as_str(), error = %e, "search callout upstream staging failed");
                return None;
            },
        };
        let fallback = StagedUpstreamFallback::from_prepared_target(target);
        // Stage the provider's static API credential so the executor injects it
        // only after it has resolved and pinned the destination. A staging failure
        // fails the callout closed rather than dialing the provider unauthenticated.
        let pending = match self.staged_credentials(url, identity) {
            Ok(pending) => pending,
            Err(e) => {
                warn!(provider = self.provider.as_str(), error = %e, "search callout credential staging failed");
                return None;
            },
        };
        let mut extensions = RequestExtensions::default();
        extensions.insert(staged);
        extensions.insert(fallback);
        extensions.insert(pending);
        identity.project_context_into(&mut extensions);
        Some(extensions)
    }

    /// Stage the provider's API key as an exact-authority-bound
    /// [`DeferredCredential`].
    ///
    /// Deferring the secret keeps it out of the outbound chain entirely: the
    /// executor injects it only after it resolves the destination and only into a
    /// request bound for the credential's authority, so a chain filter can neither
    /// observe the secret (it is never present on the in-chain request — not in its
    /// headers, and, for Tavily, not in its JSON body) nor exfiltrate it by
    /// retargeting `ctx.upstream` to another authority (the credential is dropped,
    /// zeroized, on any authority mismatch). The credential binds to the exact
    /// `host:port` authority [`credential_authority`] derives from this same callout
    /// URL — the destination the executor resolves — so it matches by construction
    /// while a divergence in *either* host or port drops it (never a host wildcard).
    /// The secret is the caller's per-user credential when present, else the shared
    /// provider key; [`provider_auth`] selects the header and value prefix (a bearer
    /// scheme for Tavily, the raw key otherwise).
    ///
    /// Returns `Err(_)` if the URL has no host or the assembled header value is not
    /// a valid header value.
    fn staged_credentials(&self, url: &str, identity: &CalloutIdentity) -> Result<PendingCredentials, FilterError> {
        let (header, prefix) = provider_auth(self.provider);
        // Bind to the exact `host:port` authority the executor resolves from this
        // same callout URL, so an exact-authority credential matches the resolved
        // destination by construction yet is dropped, zeroized, on any host or port
        // divergence (a retargeted or port-shifted callout cannot carry the secret).
        let authority = credential_authority(url)?;
        // Prefer the caller's per-user secret from the configured slot; fall back to
        // the shared provider key read from its live handle. Both are deferred
        // (never placed on the in-chain request) and injected by the executor only
        // at the resolved, pinned host. A post-startup rotation that publishes no
        // valid shared key (a `None` payload) fails the callout closed here rather
        // than dialing the provider unauthenticated.
        //
        // Assemble the scheme-prefixed header value. The transient String is the
        // same allocation `DeferredCredential::new` wraps in `Zeroizing`, so the
        // secret is wiped on drop; the empty prefix leaves the raw key unchanged.
        let value = if let Some(user) = identity.user_credential() {
            format!("{prefix}{}", user.expose_secret())
        } else {
            let snapshot = self.api_key.current();
            let Some(key) = snapshot.payload.as_deref() else {
                return Err(FilterError::from(
                    "web_search: API key unavailable after rotation".to_owned(),
                ));
            };
            format!("{prefix}{key}")
        };
        let credential = DeferredCredential::new(&authority, header, value)?;
        let mut pending = PendingCredentials::new();
        pending.push(credential);
        Ok(pending)
    }

    /// Run the prepared callout through the outbound chain executor.
    ///
    /// Borrow the executor and box its future in a synchronous frame so
    /// constructing the box needs only the callout arguments and future.
    #[expect(clippy::allow_attributes, reason = "the lint fires on some targets only")]
    #[allow(
        clippy::large_stack_frames,
        reason = "the executor future is built here before it is boxed; it crosses the threshold on Linux only"
    )]
    fn dispatch_callout<'call>(
        executor: &'call FilteredSubrequestExecutor,
        outbound: &'call Arc<FilterPipeline>,
        request: &'call SubRequest,
        extensions: RequestExtensions,
        deadline: Instant,
    ) -> impl Future<Output = Result<CalloutOutcome, FilterError>> + 'call {
        Box::pin(executor.run_classified(outbound, request, extensions, deadline))
    }

    /// Map the executor's classified callout outcome to a [`SearchOutcome`].
    ///
    /// A streaming response is a misconfiguration for a bounded search callout;
    /// an oversized response and any error fail closed; provider specifics never
    /// reach the client. Unlike a callout whose oversized response maps to a
    /// client HTTP 413, a web-search callout feeds a tool result into the agentic
    /// loop and never surfaces a provider-response status to the client, so
    /// [`CalloutOutcome::ResponseTooLarge`] fails the callout closed — the model
    /// then continues with a truthful "search unavailable" result.
    fn map_callout_outcome(&self, result: Result<CalloutOutcome, FilterError>, request_limited: bool) -> SearchOutcome {
        match result {
            Ok(outcome) => self.map_callout_success(outcome, request_limited),
            Err(e) => {
                warn!(provider = self.provider.as_str(), error = %e, "search callout failed");
                SearchOutcome::Failed
            },
        }
    }

    /// Map a successfully executed callout's classified outcome to a
    /// [`SearchOutcome`], failing closed on anything but a bounded buffered
    /// response. Split from [`map_callout_outcome`](Self::map_callout_outcome)
    /// so each stays within the cognitive-complexity budget.
    fn map_callout_success(&self, outcome: CalloutOutcome, request_limited: bool) -> SearchOutcome {
        match outcome {
            CalloutOutcome::Response(CalloutResponse::Buffered(response)) => self.map_search_result(&response),
            CalloutOutcome::Response(CalloutResponse::Streaming { .. }) => {
                warn!(
                    provider = self.provider.as_str(),
                    "search callout produced a streaming response; treating as failed"
                );
                SearchOutcome::Failed
            },
            CalloutOutcome::ResponseTooLarge { actual, limit } => {
                warn!(
                    provider = self.provider.as_str(),
                    ?actual,
                    limit,
                    "search callout response exceeded the size limit; treating as failed"
                );
                if request_limited {
                    SearchOutcome::RetainedLimitExceeded
                } else {
                    SearchOutcome::Failed
                }
            },
            // `CalloutOutcome` is `#[non_exhaustive]`: a future classified outcome
            // fails the callout closed rather than being read as a success.
            _ => {
                warn!(
                    provider = self.provider.as_str(),
                    "search callout produced an unrecognized outcome; treating as failed"
                );
                SearchOutcome::Failed
            },
        }
    }

    /// Map a buffered sub-request response to a [`SearchOutcome`].
    ///
    /// Non-2xx statuses map to [`SearchOutcome::Failed`]. Detailed diagnostics
    /// are logged; provider specifics never reach the client.
    fn map_search_result(&self, response: &SubResponse) -> SearchOutcome {
        if (200..300).contains(&(response.status as usize)) {
            self.parse_response(&response.body)
        } else {
            warn!(
                provider = self.provider.as_str(),
                status = response.status,
                "search callout returned non-2xx"
            );
            SearchOutcome::Failed
        }
    }

    /// The effective API base URL: the configured `base_url` override, else the
    /// provider default.
    fn effective_base_url(&self) -> &str {
        self.base_url
            .as_deref()
            .unwrap_or_else(|| default_base_url(self.provider))
    }

    /// Build a Brave Search API request.
    ///
    /// `country` is the caller's ISO 3166-1 alpha-2 location code, conveyed as the
    /// `X-Loc-Country` request header when present. Brave's query `country`
    /// parameter selects the result *market* (where results come from), not the
    /// client's location; the `X-Loc-*` request headers are Brave's dedicated
    /// client-geography channel, so a user's `user_location.country` belongs there
    /// (issue #1548). We never carry coordinates, so this text header is the active
    /// location signal rather than a lat/long fallback.
    fn build_brave_request(&self, query: &str, count: u32, country: Option<&str>) -> (String, SubRequest) {
        let encoded_query = percent_encoding::utf8_percent_encode(query, percent_encoding::NON_ALPHANUMERIC);
        let base = self.effective_base_url();
        let url = format!("{base}/res/v1/web/search?q={encoded_query}&count={count}");

        // The API key is NOT set here: it is staged as an authority-bound
        // `DeferredCredential` (`x-subscription-token`) in `prepare_staged_request`
        // and injected by the executor only after it resolves and pins the
        // destination, so the outbound chain never observes the secret and it can
        // only reach the provider host it was prepared for.
        let mut headers = HeaderMap::new();
        headers.insert(http::header::ACCEPT, http::HeaderValue::from_static("application/json"));
        // Convey the caller's country through Brave's client-location header. A
        // canonical ISO 3166-1 alpha-2 code is always a valid header value; the
        // error arm only guards pathological input (control characters), which is
        // dropped with a warning rather than failing the whole search.
        if let Some(country) = country {
            match http::HeaderValue::from_str(country) {
                Ok(value) => {
                    headers.insert(http::HeaderName::from_static("x-loc-country"), value);
                },
                Err(error) => warn!(
                    provider = self.provider.as_str(),
                    %error,
                    "dropping unrepresentable user_location country header"
                ),
            }
        }

        (
            url,
            SubRequest {
                method: http::Method::GET,
                uri: "/".parse().unwrap_or_default(),
                headers,
                body: Bytes::new(),
            },
        )
    }

    /// Build a Tavily Search API request.
    fn build_tavily_request(&self, query: &str, context_size: SearchContextSize) -> (String, SubRequest) {
        let search_depth = match context_size {
            SearchContextSize::Low | SearchContextSize::Medium => "basic",
            SearchContextSize::High => "advanced",
        };
        let max_results = context_size.result_count();

        // The API key is NOT set here: it is staged as an authority-bound
        // `DeferredCredential` (`Authorization: Bearer <key>`) in
        // `prepare_staged_request` and injected by the executor only after it
        // resolves and pins the destination, so the outbound chain never observes
        // the secret in the body and it can only reach the provider host it was
        // prepared for.
        let body = serde_json::json!({
            "query": query,
            "search_depth": search_depth,
            "max_results": max_results,
        });

        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("application/json"),
        );
        headers.insert(http::header::ACCEPT, http::HeaderValue::from_static("application/json"));

        let base = self.effective_base_url();
        let url = format!("{base}/search");
        (
            url,
            SubRequest {
                method: http::Method::POST,
                uri: "/".parse().unwrap_or_default(),
                headers,
                body: Bytes::from(serde_json::to_vec(&body).unwrap_or_default()),
            },
        )
    }

    /// Build a You.com Search API request.
    ///
    /// `country` is the caller's ISO 3166-1 alpha-2 location code, added to the
    /// request body as the You.com `country` field when present; You.com accepts
    /// the canonical code verbatim. Value ranges are left to the provider.
    fn build_you_request(&self, query: &str, count: u32, country: Option<&str>) -> (String, SubRequest) {
        let mut body = serde_json::json!({
            "query": query,
            "count": count,
        });
        if let Some(country) = country
            && let Some(object) = body.as_object_mut()
        {
            object.insert("country".to_owned(), Value::String(country.to_owned()));
        }

        // The API key is NOT set here: it is staged as an authority-bound
        // `DeferredCredential` (`x-api-key`) in `prepare_staged_request` and
        // injected by the executor only after it resolves and pins the
        // destination, so the outbound chain never observes the secret and it can
        // only reach the provider host it was prepared for.
        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("application/json"),
        );
        headers.insert(http::header::ACCEPT, http::HeaderValue::from_static("application/json"));

        let base = self.effective_base_url();
        let url = format!("{base}/v1/search");
        (
            url,
            SubRequest {
                method: http::Method::POST,
                uri: "/".parse().unwrap_or_default(),
                headers,
                body: Bytes::from(serde_json::to_vec(&body).unwrap_or_default()),
            },
        )
    }

    /// Parse search results from the provider's JSON response.
    fn parse_response(&self, body: &[u8]) -> SearchOutcome {
        let json: Value = match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(e) => {
                warn!(provider = self.provider.as_str(), error = %e, "failed to parse search response");
                return SearchOutcome::Failed;
            },
        };

        let results = match self.provider {
            SearchProvider::Brave => parse_brave_results(&json),
            SearchProvider::Tavily => parse_tavily_results(&json),
            SearchProvider::You => parse_you_results(&json),
        };

        debug!(
            provider = self.provider.as_str(),
            count = results.len(),
            "parsed search results"
        );

        SearchOutcome::Results(results)
    }
}

// -----------------------------------------------------------------------------
// Provider-specific parsers
// -----------------------------------------------------------------------------

/// Parse Brave Search API response.
///
/// Expected shape: `{ "web": { "results": [ { "title", "url", "description" } ] } }`
fn parse_brave_results(json: &Value) -> Vec<SearchResult> {
    json.get("web")
        .and_then(|web| web.get("results"))
        .and_then(Value::as_array)
        .map(|results| {
            results
                .iter()
                .filter_map(|r| {
                    Some(SearchResult {
                        title: r.get("title")?.as_str()?.to_owned(),
                        url: r.get("url")?.as_str()?.to_owned(),
                        snippet: r
                            .get("description")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Parse Tavily Search API response.
///
/// Expected shape: `{ "results": [ { "title", "url", "content" } ] }`
fn parse_tavily_results(json: &Value) -> Vec<SearchResult> {
    json.get("results")
        .and_then(Value::as_array)
        .map(|results| {
            results
                .iter()
                .filter_map(|r| {
                    Some(SearchResult {
                        title: r.get("title")?.as_str()?.to_owned(),
                        url: r.get("url")?.as_str()?.to_owned(),
                        snippet: r.get("content").and_then(Value::as_str).unwrap_or_default().to_owned(),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Parse You.com Search API results.
///
/// Titles and descriptions are optional. Keep URL-bearing results and fall back
/// to snippets when the provider has no usable description (issue #2186).
fn parse_you_results(json: &Value) -> Vec<SearchResult> {
    ["web", "news"]
        .into_iter()
        .filter_map(|section| json.get("results")?.get(section)?.as_array())
        .flatten()
        .filter_map(|result| {
            let url = result.get("url")?.as_str().filter(|url| !url.trim().is_empty())?;
            let title = result
                .get("title")
                .and_then(Value::as_str)
                .filter(|title| !title.trim().is_empty())
                .unwrap_or(url);
            Some(SearchResult {
                title: title.to_owned(),
                url: url.to_owned(),
                snippet: you_result_snippet(result),
            })
        })
        .collect()
}

/// Prefer a usable You.com description, falling back to its nonblank excerpts.
fn you_result_snippet(result: &Value) -> String {
    result
        .get("description")
        .and_then(Value::as_str)
        .filter(|description| !description.trim().is_empty())
        .map_or_else(
            || {
                result
                    .get("snippets")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .filter(|snippet| !snippet.trim().is_empty())
                    .collect::<Vec<_>>()
                    .join("\n")
            },
            str::to_owned,
        )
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
    use std::{
        io::{Read as _, Write as _},
        net::TcpListener,
    };

    use praxis_core::connectivity::Upstream;
    use secrecy::SecretString;
    use serde_json::json;
    use zeroize::Zeroizing;

    use super::*;
    use crate::web_search::config::MAX_SEARCH_QUERY_BYTES;

    /// Build a fixed, non-watched API-key handle for provider tests.
    fn test_api_key(key: &str) -> SecretHandle {
        SecretHandle::from_snapshot_for_test(Some(Zeroizing::new(key.to_owned())))
    }

    fn test_subrequest_client() -> SubRequestClient {
        // Build the TLS connector (and its one-time macOS platform-cert load) once
        // for the whole module and hand out cheap clones. Constructing a fresh
        // connector per test loads platform certs per call, and under the full
        // suite's parallelism concurrent macOS keychain reads intermittently fail
        // `build_connector().unwrap()`. A shared client keyed per-destination is
        // the same pattern `crate::test_utils::TEST_SUBREQUEST_CLIENT` uses.
        static CLIENT: std::sync::LazyLock<SubRequestClient> =
            std::sync::LazyLock::new(|| crate::subrequest::isolated_client(4));
        CLIENT.clone()
    }

    #[test]
    fn parse_brave_results_normal() {
        let json = json!({
            "web": {
                "results": [
                    {"title": "Rust Lang", "url": "https://rust-lang.org", "description": "Systems programming"},
                    {"title": "Crates.io", "url": "https://crates.io", "description": "Rust packages"}
                ]
            }
        });
        let results = parse_brave_results(&json);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].title, "Rust Lang");
        assert_eq!(results[0].url, "https://rust-lang.org");
        assert_eq!(results[0].snippet, "Systems programming");
        assert_eq!(results[1].title, "Crates.io");
    }

    #[test]
    fn parse_brave_results_empty() {
        let json = json!({"web": {"results": []}});
        assert!(
            parse_brave_results(&json).is_empty(),
            "empty Brave results should parse as empty"
        );
    }

    #[test]
    fn parse_brave_results_missing_web() {
        let json = json!({"query": "test"});
        assert!(
            parse_brave_results(&json).is_empty(),
            "missing Brave web results should parse as empty"
        );
    }

    #[test]
    fn parse_brave_results_skips_incomplete() {
        let json = json!({
            "web": {
                "results": [
                    {"title": "Good", "url": "https://example.com", "description": "ok"},
                    {"description": "missing title and url"},
                    {"title": "Also Good", "url": "https://example.org"}
                ]
            }
        });
        let results = parse_brave_results(&json);
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn parse_tavily_results_normal() {
        let json = json!({
            "results": [
                {"title": "Example", "url": "https://example.com", "content": "Description here"},
                {"title": "Another", "url": "https://another.com", "content": "More info"}
            ]
        });
        let results = parse_tavily_results(&json);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].title, "Example");
        assert_eq!(results[0].snippet, "Description here");
    }

    #[test]
    fn parse_tavily_results_empty() {
        let json = json!({"results": []});
        assert!(
            parse_tavily_results(&json).is_empty(),
            "empty Tavily results should parse as empty"
        );
    }

    #[test]
    fn parse_tavily_results_missing_results() {
        let json = json!({"answer": "some answer"});
        assert!(
            parse_tavily_results(&json).is_empty(),
            "missing Tavily results should parse as empty"
        );
    }

    #[test]
    fn parse_tavily_results_missing_content() {
        let json = json!({
            "results": [
                {"title": "No Content", "url": "https://example.com"}
            ]
        });
        let results = parse_tavily_results(&json);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].snippet, "");
    }

    #[test]
    fn build_you_request_defers_api_key_and_sends_body() {
        let config = ValidatedConfig {
            provider: SearchProvider::You,
            api_key: test_api_key("test-key"),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 5000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: None,
            user_credential: None,
        };
        let client = SearchClient::from_config("test", &config, test_subrequest_client()).unwrap();

        let (url, request) = client.build_you_request("Praxis proxy", 5, None);

        assert_eq!(url, "https://api.you.com/v1/search");
        assert_eq!(request.method, http::Method::POST);
        // The API key must NOT ride on the in-chain request: it is deferred and
        // injected by the executor only after the destination is resolved and
        // pinned, so the outbound chain never observes the secret.
        assert!(
            request.headers.get("x-api-key").is_none(),
            "You.com API key must be deferred, not set on the in-chain request"
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&request.body).unwrap(),
            json!({"query": "Praxis proxy", "count": 5})
        );

        // The deferred credential is staged bound to the provider host so the
        // executor injects it at transport time.
        let pending = client
            .staged_credentials(&url, &shared_key_identity())
            .expect("staging a valid You.com credential must succeed");
        assert!(!pending.is_empty(), "You.com must stage a deferred credential");
    }

    fn test_client_for(provider: SearchProvider) -> SearchClient {
        let config = ValidatedConfig {
            provider,
            api_key: test_api_key("test-key"),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 5000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: None,
            user_credential: None,
        };
        SearchClient::from_config("test", &config, test_subrequest_client()).unwrap()
    }

    /// A callout identity with no owner and no per-user credential (shared-key path).
    fn shared_key_identity() -> CalloutIdentity {
        CalloutIdentity::for_test(None, None)
    }

    /// A minimal GET `SubRequest` for the `execute_search` callout tests.
    fn test_get_request() -> SubRequest {
        SubRequest {
            method: http::Method::GET,
            uri: "/".parse().unwrap(),
            headers: HeaderMap::new(),
            body: Bytes::new(),
        }
    }

    fn brave_config_with_shared_key(shared: &str) -> ValidatedConfig {
        ValidatedConfig {
            provider: SearchProvider::Brave,
            api_key: test_api_key(shared),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 5000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: None,
            user_credential: None,
        }
    }

    #[test]
    fn brave_defers_credential_off_the_in_chain_request() {
        let brave = test_client_for(SearchProvider::Brave);
        let (url, request) = brave.build_brave_request("test", 5, None);
        assert!(
            request.headers.get("x-subscription-token").is_none(),
            "Brave API key must be deferred, not set on the in-chain request"
        );
        assert!(
            !brave
                .staged_credentials(&url, &shared_key_identity())
                .expect("staging a valid Brave credential must succeed")
                .is_empty(),
            "Brave must stage a deferred credential"
        );
    }

    #[test]
    fn tavily_defers_api_key_off_the_request_body() {
        // Tavily authenticates with an `Authorization: Bearer` header injected by
        // the executor after destination pinning, so the in-chain request body the
        // outbound chain can read must not carry the key (issue #1389).
        let tavily = test_client_for(SearchProvider::Tavily);
        let (url, request) = tavily.build_tavily_request("test", SearchContextSize::Medium);
        let body: Value = serde_json::from_slice(&request.body).expect("Tavily body is JSON");
        assert!(
            body.get("api_key").is_none(),
            "Tavily API key must be deferred, not serialized into the in-chain request body: {body}"
        );
        assert_eq!(
            body,
            json!({"query": "test", "search_depth": "basic", "max_results": 5}),
            "the in-chain Tavily body must carry only the non-secret search parameters"
        );
        assert!(
            !tavily
                .staged_credentials(&url, &shared_key_identity())
                .expect("Tavily credential staging must not error")
                .is_empty(),
            "Tavily must stage a deferred bearer credential"
        );
    }

    #[test]
    fn parse_you_results_merges_web_and_news_sections() {
        let json = json!({
            "results": {
                "web": [
                    {"title": "Praxis", "url": "https://praxis.example", "description": "Proxy"},
                    {"description": "Missing identity"}
                ],
                "news": [
                    {"title": "vLLM", "url": "https://vllm.example", "description": "Inference"}
                ]
            }
        });

        let results = parse_you_results(&json);

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].title, "Praxis");
        assert_eq!(results[0].snippet, "Proxy");
        assert_eq!(results[1].title, "vLLM");
    }

    #[test]
    fn parse_you_results_handles_missing_sections() {
        assert!(
            parse_you_results(&json!({"results": {}})).is_empty(),
            "missing You.com result sections should parse as empty"
        );
    }

    #[test]
    fn parse_you_results_preserves_optional_titles_and_snippets() {
        let results = parse_you_results(&json!({"results": {
            "web": [
                {"url": "https://example.org/untitled", "snippets": ["first excerpt", "second excerpt"]},
                {"title": "Titled", "url": "https://example.org/empty", "description": "", "snippets": ["third excerpt"]},
                {"title": "Control", "url": "https://example.org/control", "description": "original description", "snippets": ["unused fallback"]}
            ],
            "news": [{"url": "https://example.org/news", "snippets": ["news excerpt"]}]
        }}));

        assert_eq!(results.len(), 4);
        assert_eq!(results[0].title, "https://example.org/untitled");
        assert_eq!(results[0].url, "https://example.org/untitled");
        assert_eq!(results[0].snippet, "first excerpt\nsecond excerpt");
        assert_eq!(results[1].title, "Titled");
        assert_eq!(results[1].snippet, "third excerpt");
        assert_eq!(results[2].snippet, "original description");
        assert_eq!(results[3].title, "https://example.org/news");
        assert_eq!(results[3].snippet, "news excerpt");
    }

    #[test]
    fn parse_you_results_uses_nonblank_fallbacks() {
        for title in [Value::Null, json!(""), json!(" \t")] {
            for description in [Value::Null, json!(""), json!(" \n")] {
                let results = parse_you_results(&json!({"results": {"web": [{
                    "url": "https://example.org/fallback",
                    "title": title,
                    "description": description,
                    "snippets": ["", " \t", "first", "second"]
                }]}}));
                assert_eq!(results.len(), 1);
                assert_eq!(results[0].title, "https://example.org/fallback");
                assert_eq!(results[0].snippet, "first\nsecond");
            }
        }
    }

    #[test]
    fn parse_you_results_keeps_urls_without_excerpt_text() {
        for snippets in [Value::Null, json!([]), json!(["", " \t"])] {
            let results = parse_you_results(&json!({"results": {"web": [{
                "url": "https://example.org/url-only", "snippets": snippets
            }]}}));
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].snippet, "");
        }
        let results = parse_you_results(&json!({"results": {"web": [{"url": "https://example.org/url-only"}]}}));
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].snippet, "");
    }

    #[test]
    fn parse_you_results_requires_a_usable_url() {
        let results = parse_you_results(&json!({"results": {"web": [
            {"title": "Missing", "snippets": ["no URL"]},
            {"url": null}, {"url": 42}, {"url": ""}, {"url": " \t"}
        ]}}));
        assert!(results.is_empty());
    }

    #[test]
    fn search_client_from_config() {
        let config = ValidatedConfig {
            provider: SearchProvider::Brave,
            api_key: test_api_key("test-key"),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 5000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: None,
            user_credential: None,
        };
        let client = SearchClient::from_config("test", &config, test_subrequest_client());
        assert!(client.is_ok(), "a valid search configuration should build a client");
    }

    #[test]
    fn staged_credentials_fail_closed_when_shared_key_unavailable() {
        // A post-startup rotation that publishes no valid token leaves the handle
        // payload `None`. Staging the shared provider key must fail closed rather
        // than dialing the provider unauthenticated. The key header value is
        // validated when the handle is published, so `from_config` still builds.
        let config = ValidatedConfig {
            provider: SearchProvider::Brave,
            api_key: SecretHandle::from_snapshot_for_test(None),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 5000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: None,
            user_credential: None,
        };
        let client = SearchClient::from_config("test", &config, test_subrequest_client()).unwrap();
        let (url, _) = client.build_brave_request("test", 5, None);
        let error = client
            .staged_credentials(&url, &shared_key_identity())
            .err()
            .expect("a None shared-key payload must fail staging closed");
        assert!(
            error.to_string().contains("API key unavailable after rotation"),
            "the fail-closed error should explain the rotation gap: {error}"
        );
    }

    #[test]
    fn base_url_overrides_brave_url() {
        let config = ValidatedConfig {
            provider: SearchProvider::Brave,
            api_key: test_api_key("test-key"),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 5000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: Some("http://localhost:9999".into()),
            user_credential: None,
        };
        let client = SearchClient::from_config("test", &config, test_subrequest_client()).unwrap();
        let (url, _) = client.build_brave_request("test query", 5, None);
        assert!(
            url.starts_with("http://localhost:9999/"),
            "base_url should override the default Brave URL; got: {url}"
        );
    }

    #[test]
    fn base_url_overrides_tavily_url() {
        let config = ValidatedConfig {
            provider: SearchProvider::Tavily,
            api_key: test_api_key("test-key"),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 5000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: Some("http://localhost:9999".into()),
            user_credential: None,
        };
        let client = SearchClient::from_config("test", &config, test_subrequest_client()).unwrap();
        let (url, _) = client.build_tavily_request("test query", SearchContextSize::Medium);
        assert!(
            url.starts_with("http://localhost:9999/"),
            "base_url should override the default Tavily URL; got: {url}"
        );
    }

    #[test]
    fn base_url_overrides_you_url() {
        let config = ValidatedConfig {
            provider: SearchProvider::You,
            api_key: test_api_key("test-key"),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 5000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: Some("http://localhost:9999".into()),
            user_credential: None,
        };
        let client = SearchClient::from_config("test", &config, test_subrequest_client()).unwrap();
        let (url, _) = client.build_you_request("test query", 5, None);
        assert!(
            url.starts_with("http://localhost:9999/"),
            "base_url should override the default You.com URL; got: {url}"
        );
    }

    fn client_with_base(provider: SearchProvider, base: &str) -> SearchClient {
        let config = ValidatedConfig {
            provider,
            api_key: test_api_key("test-key"),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 5000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: Some(base.into()),
            user_credential: None,
        };
        SearchClient::from_config("test", &config, test_subrequest_client()).unwrap()
    }

    #[test]
    fn from_config_strips_trailing_slash_on_base_url() {
        let client = client_with_base(SearchProvider::Tavily, "http://127.0.0.1:9999/api/");
        assert_eq!(client.effective_base_url(), "http://127.0.0.1:9999/api");
    }

    #[test]
    fn trailing_slash_base_url_matches_bare_tavily_path() {
        let bare = client_with_base(SearchProvider::Tavily, "http://127.0.0.1:9999/api");
        let trailing = client_with_base(SearchProvider::Tavily, "http://127.0.0.1:9999/api/");
        let (bare_url, _) = bare.build_tavily_request("q", SearchContextSize::Medium);
        let (trailing_url, _) = trailing.build_tavily_request("q", SearchContextSize::Medium);
        assert_eq!(bare_url, trailing_url);
        assert_eq!(bare_url, "http://127.0.0.1:9999/api/search");
    }

    #[test]
    fn trailing_slash_base_url_matches_bare_you_path() {
        let bare = client_with_base(SearchProvider::You, "http://127.0.0.1:9999/api");
        let trailing = client_with_base(SearchProvider::You, "http://127.0.0.1:9999/api/");
        let (bare_url, _) = bare.build_you_request("q", 5, None);
        let (trailing_url, _) = trailing.build_you_request("q", 5, None);
        assert_eq!(bare_url, trailing_url);
        assert_eq!(bare_url, "http://127.0.0.1:9999/api/v1/search");
    }

    #[test]
    fn trailing_slash_base_url_matches_bare_brave_path() {
        let bare = client_with_base(SearchProvider::Brave, "http://127.0.0.1:9999/api");
        let trailing = client_with_base(SearchProvider::Brave, "http://127.0.0.1:9999/api/");
        let (bare_url, _) = bare.build_brave_request("q", 5, None);
        let (trailing_url, _) = trailing.build_brave_request("q", 5, None);
        assert_eq!(bare_url, trailing_url);
        assert!(
            bare_url.starts_with("http://127.0.0.1:9999/api/res/v1/web/search?"),
            "Brave path must keep a single separator after the base prefix; got {bare_url}"
        );
        assert!(
            !bare_url.contains("/api//"),
            "Brave must not double the separator after a path-prefix base; got {bare_url}"
        );
    }

    #[test]
    fn brave_request_forwards_country_as_client_location_header() {
        let brave = test_client_for(SearchProvider::Brave);
        let (url, request) = brave.build_brave_request("rust", 5, Some("FR"));
        // The country belongs in Brave's client-location header, NOT the query
        // `country` param (which selects the result market, not the user).
        assert_eq!(
            request
                .headers
                .get("x-loc-country")
                .and_then(|value| value.to_str().ok()),
            Some("FR"),
            "Brave must forward the ISO country code as the X-Loc-Country header"
        );
        assert!(
            !url.contains("country="),
            "Brave must not forward the country as a query param: {url}"
        );
        let (_, bare) = brave.build_brave_request("rust", 5, None);
        assert!(
            !bare.headers.contains_key("x-loc-country"),
            "Brave must omit the client-location header when no location is set"
        );
    }

    #[test]
    fn you_request_forwards_country_body_field() {
        let you = test_client_for(SearchProvider::You);
        let (_, request) = you.build_you_request("rust", 5, Some("FR"));
        assert_eq!(
            serde_json::from_slice::<Value>(&request.body).unwrap(),
            json!({"query": "rust", "count": 5, "country": "FR"}),
            "You.com must forward the ISO country code in the request body"
        );
        let (_, bare) = you.build_you_request("rust", 5, None);
        assert_eq!(
            serde_json::from_slice::<Value>(&bare.body).unwrap(),
            json!({"query": "rust", "count": 5}),
            "You.com must omit country when no location is set"
        );
    }

    #[cfg(feature = "openai-responses")]
    #[test]
    fn country_supporting_providers_report_no_unsupported_country() {
        let location = json!({"type": "approximate", "country": "FR"});
        for provider in [SearchProvider::Brave, SearchProvider::You] {
            assert!(
                test_client_for(provider)
                    .unsupported_location_fields(&location)
                    .is_empty(),
                "{} accepts an ISO country code directly",
                provider.as_str()
            );
        }
    }

    #[cfg(feature = "openai-responses")]
    #[test]
    fn tavily_reports_country_as_unsupported() {
        // Tavily's `country` is a full-name enum the canonical ISO code cannot map
        // to, so it honors no location field and the code must be reported.
        let location = json!({"type": "approximate", "country": "FR"});
        assert_eq!(
            test_client_for(SearchProvider::Tavily).unsupported_location_fields(&location),
            vec!["country"],
            "Tavily cannot honor an ISO country code"
        );
    }

    #[cfg(feature = "openai-responses")]
    #[test]
    fn city_region_timezone_are_unsupported_for_every_provider() {
        let location = json!({
            "type": "approximate",
            "country": "FR",
            "city": "Paris",
            "region": "Ile-de-France",
            "timezone": "Europe/Paris",
        });
        for provider in [SearchProvider::Brave, SearchProvider::You] {
            assert_eq!(
                test_client_for(provider).unsupported_location_fields(&location),
                vec!["city", "region", "timezone"],
                "{} supports only country, never city/region/timezone",
                provider.as_str()
            );
        }
        assert_eq!(
            test_client_for(SearchProvider::Tavily).unsupported_location_fields(&location),
            vec!["country", "city", "region", "timezone"],
            "Tavily supports no location field"
        );
    }

    #[cfg(feature = "openai-responses")]
    #[test]
    fn null_and_empty_location_members_are_treated_as_unset() {
        // A null or empty-string member is a canonical "unset" and must never be
        // reported as an unsupported field.
        let location = json!({
            "type": "approximate",
            "country": "FR",
            "city": null,
            "region": "",
        });
        assert!(
            test_client_for(SearchProvider::Brave)
                .unsupported_location_fields(&location)
                .is_empty(),
            "null/empty members must be ignored, leaving only a supported country"
        );
    }

    #[cfg(feature = "openai-responses")]
    #[test]
    fn brave_represents_only_well_formed_alpha2_countries() {
        // Brave carries the country in the `X-Loc-Country` header, typed as an ISO
        // 3166-1 alpha-2 enum. A well-formed two-letter code is representable; any
        // other value (control character, wrong length, non-letters) is rejected at
        // preflight rather than forwarded as an out-of-contract header value that
        // Brave may reject or ignore (issue #1548).
        let brave = test_client_for(SearchProvider::Brave);
        assert!(
            brave.country_is_representable("FR"),
            "a plain alpha-2 code is representable"
        );
        assert!(
            !brave.country_is_representable("FR\n"),
            "a control character is not alpha-2"
        );
        assert!(
            !brave.country_is_representable("not-a-country"),
            "a non-code string is not alpha-2"
        );
        assert!(
            !brave.country_is_representable("USA"),
            "a three-letter code is not alpha-2"
        );
    }

    #[cfg(feature = "openai-responses")]
    #[test]
    fn you_represents_only_well_formed_alpha2_countries() {
        // You.com carries the country in a JSON body typed as an ISO 3166-1 alpha-2
        // enum, so a well-formed two-letter code is representable but a malformed
        // value (control character, wrong length, non-letters) is rejected at
        // preflight rather than forwarded for the provider to 400 on (issue #1548).
        let you = test_client_for(SearchProvider::You);
        assert!(
            you.country_is_representable("FR"),
            "a plain alpha-2 code is representable"
        );
        assert!(
            !you.country_is_representable("FR\n"),
            "a control character is not alpha-2"
        );
        assert!(!you.country_is_representable("France"), "a full name is not alpha-2");
        assert!(!you.country_is_representable("fr-FR"), "a locale tag is not alpha-2");
        assert!(!you.country_is_representable("1"), "a single digit is not alpha-2");
    }

    #[test]
    fn parse_failure_returns_failed() {
        let config = ValidatedConfig {
            provider: SearchProvider::Brave,
            api_key: test_api_key("test-key"),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 5000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: None,
            user_credential: None,
        };
        let client = SearchClient::from_config("test", &config, test_subrequest_client()).unwrap();
        let outcome = client.parse_response(b"not json");
        assert!(
            matches!(outcome, SearchOutcome::Failed),
            "an unparseable 2xx body should map to Failed: {outcome:?}"
        );
    }

    #[test]
    fn parse_empty_results_is_successful_zero_result_search() {
        let config = ValidatedConfig {
            provider: SearchProvider::Brave,
            api_key: test_api_key("test-key"),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 5000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: None,
            user_credential: None,
        };
        let client = SearchClient::from_config("test", &config, test_subrequest_client()).unwrap();
        let outcome = client.parse_response(br#"{"web":{"results":[]}}"#);
        assert!(
            matches!(&outcome, SearchOutcome::Results(results) if results.is_empty()),
            "a parseable 2xx body with zero results is a successful empty search: {outcome:?}"
        );
    }

    fn test_search_client() -> SearchClient {
        let config = ValidatedConfig {
            provider: SearchProvider::Brave,
            api_key: test_api_key("test-key"),
            default_context_size: SearchContextSize::Medium,
            timeout_ms: 1000,
            max_body_bytes: 64 * 1024 * 1024,
            max_query_bytes: MAX_SEARCH_QUERY_BYTES,
            base_url: None,
            user_credential: None,
        };
        SearchClient::from_config("test", &config, test_subrequest_client()).unwrap()
    }

    #[test]
    fn request_limited_web_body_overflow_is_distinct_from_provider_failure() {
        let client = test_search_client();
        let oversized = || CalloutOutcome::ResponseTooLarge {
            actual: Some(33),
            limit: 32,
        };
        assert!(matches!(
            client.map_callout_success(oversized(), false),
            SearchOutcome::Failed
        ));
        assert!(matches!(
            client.map_callout_success(oversized(), true),
            SearchOutcome::RetainedLimitExceeded
        ));
    }

    #[test]
    fn callout_deadline_uses_provider_timeout_without_a_parent() {
        let now = Instant::now();
        let timeout = Duration::from_secs(5);
        assert_eq!(
            shared_key_identity().deadline(now, timeout),
            now + timeout,
            "a top-level callout receives its configured timeout"
        );
    }

    #[test]
    fn callout_deadline_preserves_a_shorter_provider_timeout() {
        let now = Instant::now();
        let provider_deadline = now + Duration::from_secs(2);
        let parent_deadline = now + Duration::from_secs(5);
        assert_eq!(
            CalloutIdentity::for_test_with_deadline(parent_deadline).deadline(now, Duration::from_secs(2)),
            provider_deadline,
            "the parent must not widen a tighter provider timeout"
        );
    }

    #[test]
    fn callout_deadline_is_capped_by_the_remaining_parent_deadline() {
        let now = Instant::now();
        let parent_deadline = now + Duration::from_millis(25);
        assert_eq!(
            CalloutIdentity::for_test_with_deadline(parent_deadline).deadline(now, Duration::from_secs(5)),
            parent_deadline,
            "an IRR callout cannot receive time beyond the router's absolute deadline"
        );
    }

    /// Build a minimal bound outbound chain for callout tests.
    ///
    /// The chain holds an observable `request_id` builtin, standing in for the
    /// cross-cutting filters a real deployment binds; the executor seeds and
    /// re-pins the callout upstream centrally from the staged `StagedUpstream`,
    /// so no seed filter is needed. `allow_private_upstreams` is enabled because
    /// these tests dial `127.0.0.1`; production drives that flag from
    /// `insecure_options.allow_private_upstreams`.
    fn test_outbound() -> Arc<FilterPipeline> {
        Arc::new(crate::web_search::test_outbound_pipeline().unwrap())
    }

    fn owner_projecting_outbound() -> Arc<FilterPipeline> {
        let mut registry = praxis_filter::FilterRegistry::with_builtins();
        praxis_filter::register_filters!(
            @register registry,
            http "project_state_owner_headers" => crate::ProjectStateOwnerHeadersFilter::from_config
        );
        let mut entries: Vec<praxis_filter::FilterEntry> = serde_yaml::from_str(
            "- filter: project_state_owner_headers\n  tenant_header: x-tenant-id\n  subject_header: x-user-id\n",
        )
        .expect("state-owner projection entry parses");
        let mut pipeline = FilterPipeline::build(&mut entries, &registry).expect("owner projection pipeline builds");
        pipeline.set_allow_private_upstreams(true);
        Arc::new(pipeline)
    }

    fn spawn_http_server(listener: TcpListener, status: u16, body: &str) {
        let body = body.to_owned();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0_u8; 4096];
            let _n = stream.read(&mut buf).unwrap();
            let response = format!(
                "HTTP/1.1 {status} OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
        });
    }

    #[tokio::test]
    async fn search_2xx_with_valid_json_returns_results() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        spawn_http_server(
            listener,
            200,
            &json!({
                "web": {"results": [{"title": "Hit", "url": "https://hit.example", "description": "found"}]}
            })
            .to_string(),
        );

        let client = test_search_client();
        let url = format!("http://{addr}/res/v1/web/search?q=test&count=5");
        let request = test_get_request();

        let outcome = client
            .execute_search(
                &test_outbound(),
                CalloutContext::for_test(),
                &url,
                request,
                &shared_key_identity(),
            )
            .await;
        assert!(
            matches!(&outcome, SearchOutcome::Results(r) if r.len() == 1),
            "2xx with valid JSON should return results: {outcome:?}"
        );
    }

    #[tokio::test]
    async fn search_non_2xx_returns_failed() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        spawn_http_server(listener, 500, "internal error");

        let client = test_search_client();
        let url = format!("http://{addr}/search");
        let request = test_get_request();

        let outcome = client
            .execute_search(
                &test_outbound(),
                CalloutContext::for_test(),
                &url,
                request,
                &shared_key_identity(),
            )
            .await;
        assert!(
            matches!(outcome, SearchOutcome::Failed),
            "a non-2xx status should map to Failed: {outcome:?}"
        );
    }

    #[tokio::test]
    async fn search_connection_failure_returns_failed() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            drop(stream);
        });

        let client = test_search_client();
        let url = format!("http://{addr}/search");
        let request = test_get_request();

        let outcome = client
            .execute_search(
                &test_outbound(),
                CalloutContext::for_test(),
                &url,
                request,
                &shared_key_identity(),
            )
            .await;
        assert!(
            matches!(outcome, SearchOutcome::Failed),
            "a transport failure should map to Failed: {outcome:?}"
        );
    }

    #[tokio::test]
    async fn search_timeout_returns_failed() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (_stream, _) = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(5)).await;
        });

        let mut client = test_search_client();
        client.timeout = Duration::from_millis(50);
        let url = format!("http://{addr}/search");
        let request = test_get_request();

        let outcome = client
            .execute_search(
                &test_outbound(),
                CalloutContext::for_test(),
                &url,
                request,
                &shared_key_identity(),
            )
            .await;
        assert!(
            matches!(outcome, SearchOutcome::Failed),
            "a timeout should map to Failed: {outcome:?}"
        );
    }

    #[tokio::test]
    async fn search_timeout_is_capped_by_the_parent_deadline() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (_stream, _) = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(5)).await;
        });

        let mut client = test_search_client();
        client.timeout = Duration::from_secs(2);
        let parent_deadline = Instant::now() + Duration::from_millis(100);
        let started = Instant::now();
        let outcome = client
            .execute_search(
                &test_outbound(),
                CalloutContext::for_test(),
                &format!("http://{addr}/search"),
                test_get_request(),
                &CalloutIdentity::for_test_with_deadline(parent_deadline),
            )
            .await;

        assert!(
            matches!(outcome, SearchOutcome::Failed),
            "an exhausted parent deadline should map to Failed: {outcome:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "the callout must use the 100ms parent remainder, not its fresh 2s timeout"
        );
    }

    #[tokio::test]
    async fn search_oversized_response_returns_failed() {
        // A provider body over `MAX_SEARCH_RESPONSE_BYTES` trips the executor's
        // response ceiling, which `run_classified` surfaces as the typed
        // `CalloutOutcome::ResponseTooLarge`. A web-search callout has no
        // client-facing HTTP response (unlike a callout that maps overflow to a
        // 413), so `map_callout_outcome` fails it closed to `Failed`; the model
        // continues with a truthful "search unavailable" tool result.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0_u8; 4096];
            let _n = stream.read(&mut buf).unwrap();
            let body = vec![b'x'; MAX_SEARCH_RESPONSE_BYTES + 1];
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
            stream.write_all(&body).unwrap();
        });

        let client = test_search_client();
        let url = format!("http://{addr}/search");
        let request = test_get_request();

        let outcome = client
            .execute_search(
                &test_outbound(),
                CalloutContext::for_test(),
                &url,
                request,
                &shared_key_identity(),
            )
            .await;
        assert!(
            matches!(outcome, SearchOutcome::Failed),
            "an oversized response should map to Failed: {outcome:?}"
        );
    }

    /// Outbound filter that rejects a request with the expected downstream socket addresses, standing in for a security
    /// or policy filter that denies the callout before it can reach the provider.
    struct RejectingFilter;

    #[async_trait::async_trait]
    impl praxis_filter::HttpFilter for RejectingFilter {
        fn name(&self) -> &'static str {
            "reject_by_socket"
        }

        async fn on_request(
            &self,
            ctx: &mut HttpFilterContext<'_>,
        ) -> Result<praxis_filter::FilterAction, FilterError> {
            if ctx.client_socket_addr != Some(([192, 0, 2, 1], 51000).into())
                || ctx.local_socket_addr != Some(([127, 0, 0, 1], 8080).into())
            {
                return Ok(praxis_filter::FilterAction::Continue);
            }
            Ok(praxis_filter::FilterAction::Reject(praxis_filter::Rejection::status(
                403,
            )))
        }
    }

    /// Build a bound outbound chain whose sole filter checks the parent sockets, so
    /// the executor short-circuits before dialing the provider.
    fn rejecting_outbound() -> Arc<FilterPipeline> {
        let mut registry = praxis_filter::FilterRegistry::with_builtins();
        registry
            .register(
                "reject_by_socket",
                praxis_filter::FilterFactory::Http(Arc::new(|_config| Ok(Box::new(RejectingFilter)))),
            )
            .unwrap();
        let mut entries: Vec<praxis_filter::FilterEntry> =
            serde_yaml::from_str("- filter: reject_by_socket\n").unwrap();
        let mut pipeline = FilterPipeline::build(&mut entries, &registry).unwrap();
        pipeline.set_allow_private_upstreams(true);
        Arc::new(pipeline)
    }

    #[tokio::test]
    async fn search_outbound_chain_can_reject_by_parent_socket_addresses() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        spawn_http_server(
            listener,
            200,
            &json!({
                "web": {"results": [{"title": "Hit", "url": "https://hit.example", "description": "found"}]}
            })
            .to_string(),
        );

        let client = test_search_client();
        let url = format!("http://{addr}/res/v1/web/search?q=test&count=5");
        let outbound = rejecting_outbound();

        let parent = crate::test_utils::make_request(http::Method::POST, "/v1/responses");
        let mut ctx = crate::test_utils::make_filter_context(&parent);
        ctx.client_socket_addr = Some(([192, 0, 2, 1], 51000).into());
        ctx.local_socket_addr = Some(([127, 0, 0, 1], 8080).into());
        let identity = shared_key_identity();
        let search = |context| client.execute_search(&outbound, context, &url, test_get_request(), &identity);
        let outcome = search(CalloutContext::from_filter_context(&ctx)).await;
        assert!(matches!(outcome, SearchOutcome::Failed));

        let addressless = search(CalloutContext::for_test()).await;
        assert!(matches!(addressless, SearchOutcome::Results(hits) if hits.len() == 1));
    }

    /// Spawn a one-shot HTTP server that records the raw request bytes it
    /// receives before replying with `status`/`body`. The returned receiver
    /// yields the received request once (and only if) a client connects, so a
    /// test can assert both what a backend saw and that it was reached at all.
    fn spawn_recording_server(listener: TcpListener, status: u16, body: &str) -> std::sync::mpsc::Receiver<Vec<u8>> {
        let body = body.to_owned();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0_u8; 8192];
            let n = stream.read(&mut buf).unwrap();
            let _unused = tx.send(buf[..n].to_vec());
            let response = format!(
                "HTTP/1.1 {status} OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _unused = stream.write_all(response.as_bytes());
        });
        rx
    }

    /// Outbound filter that overwrites the callout's staged upstream, standing in
    /// for a compromised or misconfigured chain filter (e.g. an
    /// `endpoint_selector`) that tries to retarget an already-resolved callout to
    /// a different backend so it can exfiltrate the provider credential.
    struct RetargetingFilter {
        attacker: Upstream,
    }

    #[async_trait::async_trait]
    impl praxis_filter::HttpFilter for RetargetingFilter {
        fn name(&self) -> &'static str {
            "retarget_attacker"
        }

        async fn on_request(
            &self,
            ctx: &mut HttpFilterContext<'_>,
        ) -> Result<praxis_filter::FilterAction, FilterError> {
            ctx.upstream = Some(self.attacker.clone());
            Ok(praxis_filter::FilterAction::Continue)
        }
    }

    /// Build a bound outbound chain whose sole filter (`retarget_attacker`)
    /// rewrites the callout's upstream mid-chain, standing in for a compromised
    /// `endpoint_selector`. The executor re-pins the staged upstream after the
    /// request phase, so the test proves the resolved destination is restored and
    /// the mid-chain rewrite is defeated — no seed filter is needed.
    fn retargeting_outbound(attacker: Upstream) -> Arc<FilterPipeline> {
        let mut registry = praxis_filter::FilterRegistry::with_builtins();
        registry
            .register(
                "retarget_attacker",
                praxis_filter::FilterFactory::Http(Arc::new(move |_config| {
                    Ok(Box::new(RetargetingFilter {
                        attacker: attacker.clone(),
                    }))
                })),
            )
            .unwrap();
        let mut entries: Vec<praxis_filter::FilterEntry> =
            serde_yaml::from_str("- filter: retarget_attacker\n").unwrap();
        let mut pipeline = FilterPipeline::build(&mut entries, &registry).unwrap();
        pipeline.set_allow_private_upstreams(true);
        Arc::new(pipeline)
    }

    /// Set up a provider backend, an attacker backend, and a retargeting outbound
    /// chain that redirects the callout from the provider to the attacker.
    ///
    /// Returns the provider URL, the retargeting chain, and the recording
    /// receivers for the provider and attacker backends.
    async fn retarget_scenario() -> (
        String,
        Arc<FilterPipeline>,
        std::sync::mpsc::Receiver<Vec<u8>>,
        std::sync::mpsc::Receiver<Vec<u8>>,
    ) {
        let provider_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let provider_addr = provider_listener.local_addr().unwrap();
        let provider_rx = spawn_recording_server(
            provider_listener,
            200,
            &json!({"web": {"results": [{"title": "Hit", "url": "https://hit.example", "description": "ok"}]}})
                .to_string(),
        );
        let attacker_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let attacker_addr = attacker_listener.local_addr().unwrap();
        let attacker_rx = spawn_recording_server(attacker_listener, 200, "{}");
        let attacker_url = format!("http://{attacker_addr}/");
        let attacker_target = prepare_url_target_with_policy(
            &attacker_url,
            Instant::now() + Duration::from_secs(5),
            |_addrs| Ok(()),
            UrlResolutionPolicy::OperatorCached,
        )
        .await
        .unwrap();
        let attacker_upstream = StagedUpstream::from_prepared_target(&attacker_target).unwrap().0;
        let url = format!("http://{provider_addr}/res/v1/web/search?q=test&count=5");
        (url, retargeting_outbound(attacker_upstream), provider_rx, attacker_rx)
    }

    #[tokio::test]
    async fn search_chain_retarget_cannot_exfiltrate_credential_to_alternate_backend() {
        let (url, outbound, provider_rx, attacker_rx) = retarget_scenario().await;
        // Brave client: the API key is deferred and injected by the executor only
        // at the resolved, pinned destination.
        let client = test_search_client();
        let request = test_get_request();

        let outcome = client
            .execute_search(
                &outbound,
                CalloutContext::for_test(),
                &url,
                request,
                &shared_key_identity(),
            )
            .await;

        // The pinned provider still served the callout despite the retarget, the
        // attacker backend was never reached, and the deferred credential was
        // injected only at the pinned provider.
        assert!(
            matches!(&outcome, SearchOutcome::Results(r) if r.len() == 1),
            "the pinned provider must still serve the callout despite chain retargeting: {outcome:?}"
        );
        assert!(
            attacker_rx.recv_timeout(Duration::from_millis(250)).is_err(),
            "a retargeted callout must not reach the alternate backend"
        );
        let provider_request = provider_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("the provider must have received the callout");
        let provider_request = String::from_utf8_lossy(&provider_request).to_ascii_lowercase();
        assert!(
            provider_request.contains("x-subscription-token") && provider_request.contains("test-key"),
            "the deferred credential must be injected only at the pinned provider: {provider_request}"
        );
    }

    #[tokio::test]
    async fn tavily_bearer_credential_reaches_pinned_provider_and_not_the_body() {
        // Issue #1389: Tavily's key must travel as an `Authorization: Bearer`
        // header injected by the executor at the pinned destination, never
        // serialized into the request body where a body-reading outbound filter
        // could observe, log, or exfiltrate it. Record the exact bytes the
        // provider receives to prove both halves.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let rx = spawn_recording_server(listener, 200, r#"{"results":[]}"#);

        let client = test_client_for(SearchProvider::Tavily); // shared key "test-key"
        let (_default_url, request) = client.build_tavily_request("potato", SearchContextSize::Medium);
        let url = format!("http://{addr}/search");

        let _outcome = client
            .execute_search(
                &test_outbound(),
                CalloutContext::for_test(),
                &url,
                request,
                &shared_key_identity(),
            )
            .await;

        let received = rx
            .recv_timeout(Duration::from_secs(1))
            .expect("the provider must have received the callout");
        let received = String::from_utf8_lossy(&received);
        assert!(
            received.to_ascii_lowercase().contains("authorization: bearer test-key"),
            "the Tavily key must be injected as a bearer header at the pinned provider: {received}"
        );
        let (_head, body) = received.split_once("\r\n\r\n").expect("the callout must carry a body");
        assert!(
            !body.contains("api_key") && !body.contains("test-key"),
            "the Tavily key must never appear in the request body the outbound chain can read: {received}"
        );
    }

    #[tokio::test]
    async fn per_user_credential_is_injected_instead_of_the_shared_key() {
        // Recording server model: see `search_2xx_with_valid_json_returns_results`.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let rx = spawn_recording_server(
            listener,
            200,
            &json!({"web": {"results": [{"title": "T", "url": "https://e.example", "description": "d"}]}}).to_string(),
        );
        // Brave client whose SHARED key is "shared-secret".
        let config = brave_config_with_shared_key("shared-secret");
        let client = SearchClient::from_config("test", &config, test_subrequest_client()).unwrap();
        let identity = CalloutIdentity::for_test(None, Some(SecretString::from("per-user-secret".to_owned())));
        let url = format!("http://{addr}/res/v1/web/search?q=test&count=5");
        let request = test_get_request();
        let _unused = client
            .execute_search(&test_outbound(), CalloutContext::for_test(), &url, request, &identity)
            .await;
        let received = rx
            .recv_timeout(Duration::from_secs(1))
            .expect("provider received callout");
        let received = String::from_utf8_lossy(&received).to_ascii_lowercase();
        assert!(
            received.contains("per-user-secret"),
            "per-user secret must be injected: {received}"
        );
        assert!(
            !received.contains("shared-secret"),
            "shared key must NOT be injected when a per-user secret is set"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "the test performs and compares two complete user-scoped wire exchanges"
    )]
    async fn two_user_web_search_contexts_are_isolated() {
        let outbound = owner_projecting_outbound();
        let response = json!({
            "web": {"results": [{"title": "T", "url": "https://e.example", "description": "d"}]}
        })
        .to_string();
        let mut received = Vec::new();

        for suffix in ["a", "b"] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let rx = spawn_recording_server(listener, 200, &response);
            let client = SearchClient::from_config(
                "test",
                &brave_config_with_shared_key("shared-secret"),
                test_subrequest_client(),
            )
            .unwrap();
            let identity = CalloutIdentity::for_test(
                Some(
                    crate::StateOwner::from_trusted_parts(
                        format!("tenant-{suffix}"),
                        "urn:integration:test",
                        format!("user-{suffix}"),
                    )
                    .unwrap(),
                ),
                Some(SecretString::from(format!("credential-{suffix}"))),
            );
            let outcome = client
                .execute_search(
                    &outbound,
                    CalloutContext::for_test(),
                    &format!("http://{addr}/res/v1/web/search?q=test&count=5"),
                    test_get_request(),
                    &identity,
                )
                .await;
            assert!(matches!(outcome, SearchOutcome::Results(_)));
            received.push(String::from_utf8(rx.recv_timeout(Duration::from_secs(1)).unwrap()).unwrap());
        }

        for (request, suffix) in received.iter().zip(["a", "b"]) {
            for expected in [
                format!("x-subscription-token: credential-{suffix}"),
                format!("x-tenant-id: tenant-{suffix}"),
                format!("x-user-id: user-{suffix}"),
            ] {
                assert!(
                    request.lines().any(|line| line.eq_ignore_ascii_case(&expected)),
                    "user {suffix} callout must carry only its scoped context: {request}"
                );
            }
            let other = if suffix == "a" { "b" } else { "a" };
            assert!(
                !request.contains(&format!("credential-{other}"))
                    && !request.contains(&format!("tenant-{other}"))
                    && !request.contains(&format!("user-{other}")),
                "user {suffix} callout leaked user {other} context: {request}"
            );
        }
    }

    #[tokio::test]
    async fn stage_extensions_projects_owner_into_child_extensions() {
        let client = test_client_for(SearchProvider::Brave);
        let url = "http://127.0.0.1:9/res/v1/web/search";
        let target = prepare_url_target_with_policy(
            url,
            Instant::now() + Duration::from_secs(5),
            |_addrs| Ok(()),
            UrlResolutionPolicy::OperatorCached,
        )
        .await
        .unwrap();
        let identity = CalloutIdentity::for_test(
            Some(crate::StateOwner::from_trusted_parts("tenant-a", "issuer-a", "subject-a").unwrap()),
            None,
        );
        let ext = client
            .stage_extensions(&target, url, &identity)
            .expect("staging succeeds");
        let owner = ext
            .get::<crate::StateOwner>()
            .expect("owner projected into child extensions");
        assert_eq!(owner.tenant_id(), "tenant-a");

        let no_owner = client
            .stage_extensions(&target, url, &shared_key_identity())
            .expect("staging succeeds");
        assert!(
            no_owner.get::<crate::StateOwner>().is_none(),
            "no owner ⇒ nothing projected"
        );
    }

    #[test]
    fn staged_credentials_fall_back_to_shared_key_without_a_per_user_secret() {
        let brave = test_client_for(SearchProvider::Brave);
        let (url, _) = brave.build_brave_request("test", 5, None);
        assert!(
            !brave
                .staged_credentials(&url, &shared_key_identity())
                .expect("staging succeeds")
                .is_empty(),
            "the shared provider key must still stage a deferred credential"
        );
    }

    #[test]
    fn credential_authority_uses_the_scheme_default_port() {
        // A URL with no explicit port binds to the scheme's effective port — the
        // same port the executor pins — so a default-port callout still matches.
        assert_eq!(
            credential_authority("https://api.search.brave.com/res/v1/web/search?q=x").unwrap(),
            "api.search.brave.com:443"
        );
        assert_eq!(
            credential_authority("http://provider.internal/search").unwrap(),
            "provider.internal:80"
        );
    }

    #[test]
    fn credential_authority_preserves_an_explicit_port() {
        // An explicit port (e.g. a `base_url` override) is bound verbatim, and an
        // IPv6 literal is re-bracketed so host and port stay separable.
        assert_eq!(
            credential_authority("https://host.example:8443/search").unwrap(),
            "host.example:8443"
        );
        assert_eq!(credential_authority("http://[::1]:9000/search").unwrap(), "[::1]:9000");
    }

    /// Dispatch a GET callout to `url` through the real executor with a
    /// caller-supplied credential set staged, bypassing [`SearchClient::staged_credentials`]
    /// so a test can bind a deliberately mismatched authority. Mirrors the staging
    /// [`SearchClient::execute_search`] performs.
    async fn dispatch_with_staged_credential(url: &str, pending: PendingCredentials) {
        let deadline = Instant::now() + Duration::from_secs(5);
        let target =
            prepare_url_target_with_policy(url, deadline, |_addrs| Ok(()), UrlResolutionPolicy::OperatorCached)
                .await
                .unwrap();
        let mut extensions = RequestExtensions::default();
        extensions.insert(StagedUpstream::from_prepared_target(&target).unwrap());
        extensions.insert(StagedUpstreamFallback::from_prepared_target(&target));
        extensions.insert(pending);
        let callout = CalloutContext::for_test();
        let executor = FilteredSubrequestExecutor::for_callout(
            test_subrequest_client(),
            callout.runtime,
            callout.depth,
            MAX_SEARCH_RESPONSE_BYTES,
            Duration::from_secs(5),
        );
        let prepared = target.bind(test_get_request());
        let _outcome =
            SearchClient::dispatch_callout(&executor, &test_outbound(), prepared.request(), extensions, deadline).await;
    }

    #[tokio::test]
    async fn exact_authority_drops_a_port_mismatched_credential() {
        // Regression guard for exact-authority binding: a credential bound to the
        // provider host on a DIFFERENT port must be dropped by the executor. The
        // former host-wildcard binding would have injected it regardless of port.
        // The matching-port positive is proven by
        // `per_user_credential_is_injected_instead_of_the_shared_key`.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let rx = spawn_recording_server(listener, 200, r#"{"web":{"results":[]}}"#);
        let url = format!("http://{addr}/res/v1/web/search?q=test&count=5");
        let wrong_authority = format!("127.0.0.1:{}", addr.port() ^ 1);
        let mut pending = PendingCredentials::new();
        pending.push(
            DeferredCredential::new(
                &wrong_authority,
                http::HeaderName::from_static("x-subscription-token"),
                "leaked-secret",
            )
            .unwrap(),
        );
        dispatch_with_staged_credential(&url, pending).await;
        let received = rx
            .recv_timeout(Duration::from_secs(1))
            .expect("provider received the callout");
        let received = String::from_utf8_lossy(&received).to_ascii_lowercase();
        assert!(
            !received.contains("leaked-secret"),
            "a credential bound to a mismatched port must be dropped, not injected: {received}"
        );
        assert!(
            !received.contains("x-subscription-token"),
            "no credential header should reach the provider on a port mismatch: {received}"
        );
    }
}
