// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! HTTP callout filter.
//!
//! Provides an [`HttpFilter`] that makes outbound HTTP requests during
//! request processing, extracts results from the response via `JSONPath`,
//! and feeds them into [`FilterResultSet`] for branch-chain evaluation.
//!
//! **Experimental.** Requires the `http-callout-filter` cargo feature, which
//! is off by default and activates the `experimental` marker feature. The
//! filter is a work in progress and its configuration surface may change
//! between releases.
//!
//! [`HttpFilter`]: praxis_filter::HttpFilter
//! [`FilterResultSet`]: praxis_filter::FilterResultSet

mod config;
mod extract;

#[cfg(test)]
mod tests;

use std::{
    borrow::Cow,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use bytes::Bytes;
use config::{HttpCalloutConfig, Phase, expand_env_vars};
use extract::{BodyShaper, CompiledExtraction};
use http::HeaderMap;
use praxis_ai_apis::{
    callout_headers::{effective_body_callout_headers, effective_request_callout_headers},
    callout_policy::{OnFailure, validate_status_on_error},
    http_hop::{connection_nominates_header, is_hop_by_hop},
};
use praxis_core::{
    circuit::CircuitBreakerConfig as CoreCircuitBreakerConfig,
    subrequest::{
        DEPTH_HEADER, SubRequest, SubRequestClient, SubRequestConnector, SubRequestConnectorOptions, SubResponse,
    },
};
use praxis_filter::{
    BodyAccess, BodyMode, CalloutOutcome, CalloutResponse, ChainBindingContext, ClusterRef, FilterAction, FilterError,
    FilterPipeline, FilteredSubrequestExecutor, HttpFilter, HttpFilterContext, Rejection, RequestExtensions,
    StagedCluster, SubrequestRuntime, parse_filter_config,
};
use tracing::{debug, info, warn};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Filter type name.
const FILTER_NAME: &str = "http_callout";

/// Maximum allowed value for `max_body_bytes` (100 MiB).
const MAX_BODY_BYTES: usize = 104_857_600; // 100 MiB

/// Default HTTP status when the callout fails.
const DEFAULT_STATUS_ON_ERROR: u16 = 403;
// -----------------------------------------------------------------------------
// HttpCalloutFilter
// -----------------------------------------------------------------------------

/// Calls an external HTTP service during request processing and feeds its response into branch-chain evaluation.
///
/// Experimental: requires the `http-callout-filter` cargo feature,
/// which is off by default and activates the `experimental` marker.
/// This filter is a work in progress and its configuration surface
/// may change between releases.
///
/// Makes an outbound HTTP request during request processing,
/// optionally forwarding the request body and downstream headers.
/// Extracts values from the callout response via `JSONPath` and
/// writes them to [`FilterResultSet`] for branch-chain evaluation.
///
/// [`FilterResultSet`]: praxis_filter::FilterResultSet
pub struct HttpCalloutFilter {
    /// Configured destination, resolved during pipeline construction.
    cluster: ClusterRef,
    /// Origin-form request target within the cluster.
    path: http::Uri,
    /// Chain applied to each callout.
    outbound: Arc<FilterPipeline>,

    /// Pre-compiled body shaper for reshaping the callout body.
    body_shaper: BodyShaper,

    /// Reusable HTTP client for sub-request execution.
    client: SubRequestClient,

    /// Pre-compiled `JSONPath` extraction rules.
    extractions: Vec<CompiledExtraction>,

    /// Behavior on callout failure.
    on_failure: OnFailure,

    /// Downstream headers to copy into the callout request.
    forward_headers: Vec<http::HeaderName>,

    /// Static headers to send with every callout.
    headers: Vec<(http::HeaderName, http::HeaderValue)>,

    /// Callout response headers to inject into the upstream
    /// request on success.
    inject_headers: Vec<http::HeaderName>,

    /// Maximum request body bytes to buffer.
    max_body_bytes: usize,

    /// Maximum callout depth for loop prevention.
    max_depth: u32,

    /// When the callout fires.
    phase: Phase,

    /// HTTP status code returned when rejecting on failure.
    status_on_error: u16,

    /// Request timeout covering DNS, connect, and I/O.
    timeout: Duration,
}

impl HttpCalloutFilter {
    /// Construct the filter from a YAML config value.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if config parsing, cluster or chain binding,
    /// env-var expansion, `JSONPath` compilation, or client
    /// construction fails.
    #[expect(
        clippy::too_many_lines,
        reason = "validates and binds all configured callout resources at construction"
    )]
    pub fn from_config(
        config: &serde_yaml::Value,
        binding: &ChainBindingContext<'_>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        if config.get("target").is_some_and(|target| target.get("url").is_some()) {
            return Err("http_callout: target.url was removed; configure target.cluster and target.path".into());
        }
        let cfg: HttpCalloutConfig = parse_filter_config(FILTER_NAME, config)?;
        let cluster = binding.cluster(&cfg.target.cluster).map_err(|error| {
            FilterError::from(format!(
                "http_callout: target cluster '{}': {error}",
                cfg.target.cluster
            ))
        })?;
        let path = &cfg.target.path;
        if !path.starts_with('/') || path.contains(['?', '#']) {
            return Err(format!(
                "http_callout: path for cluster '{}' must start with / and contain no query or fragment",
                cluster.name()
            )
            .into());
        }
        let path = path.parse::<http::uri::PathAndQuery>().map_err(|error| {
            FilterError::from(format!(
                "http_callout: invalid path for cluster '{}': {error}",
                cluster.name()
            ))
        })?;
        let outbound = Arc::new(binding.bind_chain(&cfg.outbound_chain)?);
        validate_max_body_bytes(cfg.request.max_body_bytes)?;
        let status_on_error = validate_status_on_error(FILTER_NAME, cfg.status_on_error, DEFAULT_STATUS_ON_ERROR)?;

        let body_shaper = BodyShaper::compile(&cfg.target.body)?;
        let headers = parse_static_headers(&cfg)?;
        let forward_headers = parse_header_names(&cfg.target.forward_headers, "forward_header")?;
        warn_on_disallowed_forward_headers(&forward_headers);
        let extractions = compile_extractions(&cfg)?;
        let inject_headers = parse_header_names(&cfg.response.inject_headers, "inject_header")?;

        let client = build_subrequest_client(&cfg);

        Ok(Box::new(Self {
            cluster,
            path: path.into(),
            outbound,
            body_shaper,
            client,
            extractions,
            on_failure: cfg.on_failure,
            forward_headers,
            headers,
            inject_headers,
            max_body_bytes: cfg.request.max_body_bytes,
            max_depth: cfg.max_depth.unwrap_or(1),
            phase: cfg.request.phase,
            status_on_error,
            timeout: cfg.target.timeout,
        }))
    }

    /// Assemble the callout request headers: static configured headers,
    /// and safely forwarded client headers.
    fn build_callout_headers(&self, ctx: &HttpFilterContext<'_>) -> HeaderMap {
        let mut headers = HeaderMap::new();
        let request_headers = match self.phase {
            Phase::RequestHeaders => effective_request_callout_headers(ctx, Cow::Borrowed(&ctx.request.headers)),
            Phase::RequestBody => effective_body_callout_headers(ctx, Cow::Borrowed(&ctx.request.headers)),
        };

        // Static configured headers.
        for (name, value) in &self.headers {
            headers.append(name.clone(), value.clone());
        }

        // Forward allowed client headers, skipping hop-by-hop/sensitive ones.
        for name in &self.forward_headers {
            if is_disallowed_forward_header(name) || connection_nominates_header(&request_headers, name) {
                continue;
            }
            if let Some(value) = request_headers.get(name) {
                headers.insert(name.clone(), value.clone());
            }
        }

        // Core derives Host from the staged cluster endpoint.
        headers.remove(http::header::HOST);
        headers
    }

    /// Process a successful callout response: extract results and
    /// inject headers.
    fn handle_success(&self, response: &SubResponse, ctx: &mut HttpFilterContext<'_>) -> FilterAction {
        if !self.extractions.is_empty() {
            if let Ok(json) = serde_json::from_slice::<serde_json::Value>(&response.body) {
                let results = ctx.filter_results.entry(self.name()).or_default();
                for extraction in &self.extractions {
                    extraction.evaluate(&json, results);
                }
                debug!(results = ?results, "extracted callout results");
            } else {
                warn!("callout response body is not valid JSON; skipping extraction");
            }
        }

        // Inject with set (overwrite) semantics: a header taken from the
        // trusted callout response replaces any client-supplied header of
        // the same name rather than being appended alongside it.
        for name in &self.inject_headers {
            if let Some(value) = response.headers.get(name) {
                ctx.request_headers_to_set.push((name.clone(), value.clone()));
            }
        }

        FilterAction::Continue
    }

    /// Build a rejection response.
    // TODO: add response headers to `core::callout::Rejection` so
    // on-denied headers can be forwarded through the callout layer.
    fn build_rejection(status: u16) -> FilterAction {
        FilterAction::Reject(Rejection::status(status))
    }

    /// Apply body shaping if configured, otherwise pass through.
    fn shape_body(&self, body: Option<&Bytes>) -> Bytes {
        let Some(raw) = body else {
            return Bytes::new();
        };
        if !self.body_shaper.is_empty() {
            if let Some(shaped) = self.body_shaper.shape(raw) {
                return Bytes::from(shaped);
            }
            warn!(cluster = %self.cluster.name(), "body shaping failed (not valid JSON); forwarding raw body");
        }
        // Share the downstream buffer with the independently owned subrequest.
        raw.clone()
    }

    /// The action to take when the callout itself fails (DNS, connect,
    /// I/O), per the configured failure mode.
    fn failure_action(&self) -> FilterAction {
        match self.on_failure {
            OnFailure::Open => FilterAction::Continue,
            OnFailure::Closed => Self::build_rejection(self.status_on_error),
        }
    }

    /// Process a completed callout response by status.
    fn handle_response(&self, response: &SubResponse, ctx: &mut HttpFilterContext<'_>) -> FilterAction {
        if !(200..300).contains(&response.status) {
            info!(cluster = %self.cluster.name(), status = response.status, "callout rejected request");
            return Self::build_rejection(response.status);
        }

        info!(cluster = %self.cluster.name(), status = response.status, "callout succeeded");
        self.handle_success(response, ctx)
    }

    /// Resolve the peer and perform the network round-trip.
    ///
    /// Returns the response on success, or `None` when the callout
    /// itself failed (DNS/connect/I/O) and the caller should apply
    /// [`Self::failure_action`].
    #[expect(
        clippy::large_stack_frames,
        reason = "the boxed executor future and staged request are assembled here"
    )]
    async fn perform_callout(&self, ctx: &HttpFilterContext<'_>, body: Bytes, depth: u32) -> Option<SubResponse> {
        let request = SubRequest {
            method: http::Method::POST,
            uri: self.path.clone(),
            headers: self.build_callout_headers(ctx),
            body,
        };
        let mut extensions = RequestExtensions::default();
        extensions.insert(StagedCluster::new(&self.cluster));
        extensions.insert(praxis_filter::StagedResponseMode(
            praxis_filter::SubRequestResponseMode::Buffered,
        ));
        let executor = FilteredSubrequestExecutor::for_callout(
            self.client.clone(),
            SubrequestRuntime::from_context(ctx),
            u8::try_from(depth).unwrap_or(u8::MAX),
            self.max_body_bytes,
            self.timeout,
        );
        let outcome = Box::pin(executor.run_classified_detailed(
            &self.outbound,
            &request,
            extensions,
            Instant::now().checked_add(self.timeout)?,
        ))
        .await;
        self.buffered_response(outcome)
    }

    /// Keep a completed HTTP result distinct from a synthetic transport response.
    fn buffered_response(&self, outcome: Result<praxis_filter::ClassifiedCallout, FilterError>) -> Option<SubResponse> {
        match outcome {
            Ok(praxis_filter::ClassifiedCallout {
                outcome: CalloutOutcome::Response(CalloutResponse::Buffered(response)),
                transport_failure: None,
                ..
            }) => Some(response),
            Ok(praxis_filter::ClassifiedCallout {
                transport_failure: Some(failure),
                ..
            }) => {
                warn!(cluster = %self.cluster.name(), ?failure, "callout transport failed");
                None
            },
            Ok(_) => {
                warn!(cluster = %self.cluster.name(), max_bytes = self.max_body_bytes, "callout did not return a bounded buffered response");
                None
            },
            Err(_) => {
                warn!(cluster = %self.cluster.name(), "outbound chain failed");
                None
            },
        }
    }

    /// Execute the callout and process the result.
    async fn execute_callout(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: Option<&Bytes>,
    ) -> Result<FilterAction, FilterError> {
        let depth = request_depth(ctx);
        if depth >= self.max_depth {
            info!(cluster = %self.cluster.name(), depth, max_depth = self.max_depth, "callout depth exceeded");
            return Ok(Self::build_rejection(self.status_on_error));
        }

        let body_len = body.map_or(0, Bytes::len);
        let callout_body = self.shape_body(body);

        debug!(cluster = %self.cluster.name(), body_bytes = body_len, "executing callout");

        let action = match Box::pin(self.perform_callout(ctx, callout_body, depth)).await {
            Some(response) => self.handle_response(&response, ctx),
            None => self.failure_action(),
        };
        Ok(action)
    }
}

/// Extract the current callout depth from the framework depth header.
fn request_depth(ctx: &HttpFilterContext<'_>) -> u32 {
    ctx.request
        .headers
        .get(DEPTH_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0)
}

// -----------------------------------------------------------------------------
// Config Parsing Helpers
// -----------------------------------------------------------------------------

/// Reject a `max_body_bytes` value above [`MAX_BODY_BYTES`].
///
/// # Errors
///
/// Returns [`FilterError`] if `n` exceeds the allowed limit.
fn validate_max_body_bytes(n: usize) -> Result<(), FilterError> {
    if n > MAX_BODY_BYTES {
        return Err(format!("http_callout: max_body_bytes ({n}) exceeds limit ({MAX_BODY_BYTES})").into());
    }
    Ok(())
}

/// Parse static header entries with env-var expansion.
fn parse_static_headers(cfg: &HttpCalloutConfig) -> Result<Vec<(http::HeaderName, http::HeaderValue)>, FilterError> {
    cfg.target
        .headers
        .iter()
        .map(|h| {
            let expanded = expand_env_vars(&h.value)?;
            let name: http::HeaderName = h.name.parse().map_err(|e| -> FilterError {
                format!("http_callout: invalid header name '{}': {e}", h.name).into()
            })?;
            let value: http::HeaderValue = expanded.parse().map_err(|e| -> FilterError {
                format!("http_callout: invalid header value for '{}': {e}", h.name).into()
            })?;
            Ok((name, value))
        })
        .collect()
}

/// Parse a list of header name strings.
fn parse_header_names(names: &[String], context: &str) -> Result<Vec<http::HeaderName>, FilterError> {
    names
        .iter()
        .map(|h| {
            h.parse::<http::HeaderName>()
                .map_err(|e| -> FilterError { format!("http_callout: invalid {context} '{h}': {e}").into() })
        })
        .collect()
}

/// Warn about configured forward headers that will never be forwarded.
///
/// Hop-by-hop and sensitive headers are silently skipped at request time.
/// Surfacing them at config time tells the operator their entry is a no-op
/// instead of leaving them to wonder why the header never reaches the
/// callout target.
fn warn_on_disallowed_forward_headers(forward_headers: &[http::HeaderName]) {
    for name in forward_headers {
        if is_disallowed_forward_header(name) {
            warn!(
                header = %name,
                "http_callout: forward_header '{name}' is a hop-by-hop or sensitive header \
                 and will not be forwarded to the callout target"
            );
        }
    }
}

/// Hop-by-hop names plus `Host` and `Content-Length`, which must not be
/// copied from the client onto a newly constructed callout request.
fn is_disallowed_forward_header(name: &http::HeaderName) -> bool {
    *name == http::header::HOST || *name == http::header::CONTENT_LENGTH || is_hop_by_hop(name.as_str())
}

/// Compile `JSONPath` extraction rules from config.
fn compile_extractions(cfg: &HttpCalloutConfig) -> Result<Vec<CompiledExtraction>, FilterError> {
    cfg.response
        .extract
        .iter()
        .map(|e| CompiledExtraction::compile(&e.json_path, e.result_key.clone()))
        .collect()
}

/// Build a [`SubRequestClient`] from parsed config.
fn build_subrequest_client(cfg: &HttpCalloutConfig) -> SubRequestClient {
    let circuit_breaker = cfg.circuit_breaker.as_ref().map(|cb| CoreCircuitBreakerConfig {
        threshold: cb.failure_threshold,
        recovery_window: cb.recovery_timeout,
        half_open_timeout: cb.recovery_timeout,
    });

    praxis_tls::provider::install();
    let connector = SubRequestConnector::with_options(SubRequestConnectorOptions {
        keepalive_pool_size: 16,
        max_connections: None,
        circuit_breaker,
    });

    // Cap buffered response bytes at the configured `max_body_bytes`.
    // `execute` uses `min(per_call_limit, client_ceiling)`, so leaving the
    // client at its 64 MiB default would silently clamp any configured
    // `max_body_bytes` above 64 MiB. Setting the ceiling here keeps the
    // effective response limit equal to the operator's configured value.
    SubRequestClient::with_max_response_bytes(connector, cfg.request.max_body_bytes)
}

// -----------------------------------------------------------------------------
// HttpFilter Implementation
// -----------------------------------------------------------------------------

#[async_trait]
impl HttpFilter for HttpCalloutFilter {
    fn name(&self) -> &'static str {
        // Literal required: `cargo xtask generate-filter-docs` discovers
        // filter anchors by the string literal returned from `name()`.
        // Kept in sync with `FILTER_NAME` by `name_matches_filter_name`.
        "http_callout"
    }

    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        if let Some(pipeline) = Arc::get_mut(&mut self.outbound) {
            visitor(pipeline);
        }
    }

    fn referenced_files(&self) -> Vec<std::path::PathBuf> {
        self.outbound.referenced_files()
    }

    fn apply_insecure_options(&self, options: &praxis_core::config::InsecureOptions) {
        self.outbound.apply_insecure_options(options);
    }

    fn request_body_access(&self) -> BodyAccess {
        match self.phase {
            Phase::RequestBody => BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional),
            Phase::RequestHeaders => BodyAccess::None,
        }
    }

    fn request_body_mode(&self) -> BodyMode {
        match self.phase {
            Phase::RequestBody => BodyMode::StreamBuffer {
                max_bytes: Some(self.max_body_bytes),
            },
            Phase::RequestHeaders => BodyMode::Stream,
        }
    }

    fn needs_request_context(&self) -> bool {
        true
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if self.phase != Phase::RequestHeaders {
            return Ok(FilterAction::Continue);
        }

        Box::pin(self.execute_callout(ctx, None)).await
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if self.phase != Phase::RequestBody || !end_of_stream {
            return Ok(FilterAction::Continue);
        }

        Box::pin(self.execute_callout(ctx, body.as_ref())).await
    }
}
