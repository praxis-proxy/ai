// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Principal-aware model catalog for the OpenAI and Anthropic Models APIs,
//! discovered from upstream clusters or configured statically.

mod config;
mod discovery;
mod listing;
mod visibility;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use http::{HeaderMap, HeaderValue, header};
use percent_encoding::percent_decode_str;
use praxis_ai_apis::{CalloutCredentials, operation_classifier::AiOperationMatch, subrequest::SubRequestClient};
use praxis_filter::{
    AuthenticatedIdentity, ChainBindingContext, FilterAction, FilterError, FilterPipeline, HttpFilter,
    HttpFilterContext, SubrequestRuntime, TerminalResponse,
};

use self::{
    config::{ModelCatalogConfig, validate_config},
    discovery::{CallerContext, Discovery, Unavailable},
    listing::{Catalog, Format, Overlay, Page},
    visibility::PrincipalView,
};

/// Default Anthropic list page size.
const ANTHROPIC_DEFAULT_LIMIT: usize = 20;

/// Largest Anthropic list page size.
const ANTHROPIC_MAX_LIMIT: usize = 1000;

// -----------------------------------------------------------------------------
// ModelCatalogFilter
// -----------------------------------------------------------------------------

/// Serves `GET /v1/models` and `GET /v1/models/{id}` filtered per principal,
/// in the OpenAI or Anthropic format the client speaks.
///
/// Requires an earlier `ai_operation` filter: the catalog answers only
/// requests it classified as `openai_models` or `anthropic_models`, and uses
/// that protocol for the response body, Anthropic pagination
/// (`after_id`, `before_id`, `limit`), and errors. Other requests pass through
/// untouched. An Anthropic cursor that names no model this principal can list
/// gets `400 invalid_request_error`, so an `after_id` a refresh or a
/// visibility rule removed is never answered as the end of the list.
///
/// With `upstreams` configured, the models those clusters report decide what
/// exists. Each model list request is staged at the named top-level cluster
/// and runs through `outbound_chain`, so credentials come from filters such as
/// `credential_injection` rather than from catalog config. Both OpenAI- and
/// Anthropic-shaped upstream lists are accepted. Discovery sends no headers of
/// its own: an upstream that speaks the native Claude API needs its
/// `anthropic-version` header, and its key, added by `outbound_chain`; the
/// downstream client's headers are never forwarded. Shared lists are fetched
/// on first use, and `refresh_interval_secs` is how long a snapshot is served
/// before it is eligible for refresh: the first catalog request after that
/// starts one background refresh and is still answered from the previous
/// snapshot. A failing upstream keeps its last known list. An upstream with a
/// `user_credential` is fetched on every request with the caller's
/// `callout_credentials` secret and never cached; a caller without that
/// secret gets `401` and no upstream is contacted.
///
/// Configured `models` entries only overlay client-facing IDs, aliases, and
/// visibility; an entry no upstream reports is not listed. Without
/// `upstreams`, the configured entries are the catalog. Each entry may
/// restrict visibility to authenticated subjects, roles, or teams. Hidden and
/// unknown models both return the same `404`, so callers cannot probe for
/// models they cannot see. Model metadata is never declared in config:
/// `created`/`created_at`, `owned_by`, and `display_name` come from the
/// upstream. When the upstream omits one, `created` is `0` (the Unix epoch in
/// `created_at`), `owned_by` is `praxis`, and `display_name` is the model ID.
/// Anthropic `capabilities`, `max_input_tokens`, and `max_tokens` are passed
/// through to Anthropic-format responses and are `null` when the upstream
/// reports none. Aliases appear under a `praxis` key that clients ignore.
/// OpenAI lists keep upstream order; Anthropic lists are newest first.
pub struct ModelCatalogFilter {
    /// Configured entries and visibility rules.
    overlay: Arc<Overlay>,
    /// Where listed models come from.
    source: CatalogSource,
}

/// Where the catalog's models come from.
enum CatalogSource {
    /// Configured entries, built once.
    Static(Arc<Catalog>),
    /// Upstream model lists.
    Discovered(Arc<Discovery>),
}

impl ModelCatalogFilter {
    /// Build the filter from YAML config, resolving upstream clusters and the
    /// outbound chain through `binding`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] when the config is malformed or invalid, an
    /// upstream cluster is not declared, or the outbound chain cannot be bound.
    pub fn from_config_with_binding(
        config: &serde_yaml::Value,
        binding: &ChainBindingContext<'_>,
        client: SubRequestClient,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        Ok(Box::new(Self::build(config, binding, client)?))
    }

    /// Parse, validate, and compile config into an overlay and catalog source.
    fn build(
        config: &serde_yaml::Value,
        binding: &ChainBindingContext<'_>,
        client: SubRequestClient,
    ) -> Result<Self, FilterError> {
        let mut cfg: ModelCatalogConfig = praxis_filter::parse_filter_config("model_catalog", config)?;
        validate_config(&cfg)?;
        let overlay = Arc::new(Overlay::new(std::mem::take(&mut cfg.models), cfg.default_visibility));
        let source = if cfg.upstreams.is_empty() {
            CatalogSource::Static(Arc::new(Catalog::from_entries(&overlay)?))
        } else {
            let outbound: Arc<FilterPipeline> = Arc::new(binding.bind_chain(&cfg.outbound_chain)?);
            CatalogSource::Discovered(Arc::new(Discovery::new(
                &mut cfg,
                Arc::clone(&overlay),
                client,
                outbound,
                binding,
            )?))
        };
        Ok(Self { overlay, source })
    }

    /// Answer a catalog route from `catalog`.
    fn respond(
        &self,
        catalog: &Catalog,
        route: &CatalogRoute<'_>,
        principal: Option<PrincipalView<'_>>,
    ) -> TerminalResponse {
        match &route.kind {
            RouteKind::List(None) => json_response(200, catalog.list_body(&self.overlay, principal)),
            RouteKind::List(Some(page)) => match catalog.anthropic_page(&self.overlay, principal, page) {
                Ok(body) => json_response(200, body),
                Err(cursor) => error_response(
                    Format::Anthropic,
                    ErrorKind::InvalidRequest,
                    &format!("{}: no model in this list has this ID", cursor.param()),
                ),
            },
            RouteKind::Retrieve(raw_id) => self.retrieve(catalog, route.format, raw_id, principal),
        }
    }

    /// Respond to a lookup, hiding unknown and invisible models alike.
    fn retrieve(
        &self,
        catalog: &Catalog,
        format: Format,
        raw_id: &str,
        principal: Option<PrincipalView<'_>>,
    ) -> TerminalResponse {
        let id = percent_decode_str(raw_id).decode_utf8_lossy();
        match catalog.get(id.as_ref()) {
            Some(object) if self.overlay.visible(object, principal) => json_response(200, object.json(format).clone()),
            _ => error_response(format, ErrorKind::NotFound, &format!("The model '{id}' does not exist")),
        }
    }

    /// Resolve the catalog for this request.
    async fn catalog(&self, ctx: &HttpFilterContext<'_>) -> Result<Arc<Catalog>, Unavailable> {
        match &self.source {
            CatalogSource::Static(catalog) => Ok(Arc::clone(catalog)),
            CatalogSource::Discovered(discovery) => {
                let runtime = {
                    let (addr, tls, peer, start) = (
                        ctx.client_addr,
                        ctx.downstream_tls,
                        ctx.peer_identity.clone(),
                        ctx.request_start,
                    );
                    move || SubrequestRuntime::new(addr, tls, peer.clone(), start)
                };
                let caller = CallerContext {
                    credentials: ctx.extensions.get::<CalloutCredentials>(),
                    runtime: &runtime,
                };
                discovery.catalog(&caller).await
            },
        }
    }
}

#[async_trait]
impl HttpFilter for ModelCatalogFilter {
    fn name(&self) -> &'static str {
        "model_catalog"
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        let route = match CatalogRoute::classify(ctx) {
            None => return Ok(FilterAction::Continue),
            Some(Ok(route)) => route,
            // Reject bad list parameters before any upstream is contacted.
            Some(Err((format, message))) => {
                let response = error_response(format, ErrorKind::InvalidRequest, &message);
                return Ok(FilterAction::TerminalResponse(Box::new(response)));
            },
        };
        let response = match self.catalog(ctx).await {
            Ok(catalog) => {
                let principal = ctx.extensions.get::<AuthenticatedIdentity>().map(PrincipalView::from);
                self.respond(&catalog, &route, principal)
            },
            Err(Unavailable::NoList) => error_response(
                route.format,
                ErrorKind::Unavailable,
                "The model catalog is unavailable: no upstream model list has been retrieved",
            ),
            Err(Unavailable::MissingCredential(slot)) => error_response(
                route.format,
                ErrorKind::Unauthenticated,
                &format!("The model catalog requires the '{slot}' credential, which was not provided"),
            ),
        };
        Ok(FilterAction::TerminalResponse(Box::new(response)))
    }
}

// -----------------------------------------------------------------------------
// Routes
// -----------------------------------------------------------------------------

/// A request the catalog answers.
#[derive(Debug)]
struct CatalogRoute<'p> {
    /// Client response format.
    format: Format,
    /// List or retrieve.
    kind: RouteKind<'p>,
}

/// Which Models operation was requested.
#[derive(Debug)]
enum RouteKind<'p> {
    /// List models, with the requested page for Anthropic clients.
    List(Option<Page<'p>>),
    /// Retrieve one model by its raw (still percent-encoded) ID.
    Retrieve(&'p str),
}

impl<'p> CatalogRoute<'p> {
    /// Read the Models operation `ai_operation` classified, if any. An
    /// Anthropic list with invalid pagination yields the client format and
    /// the error message.
    fn classify(ctx: &HttpFilterContext<'p>) -> Option<Result<Self, (Format, String)>> {
        let matched = ctx.extensions.get::<AiOperationMatch>()?;
        let uri = &ctx.request.uri;
        let path = uri
            .path_and_query()
            .map_or_else(|| uri.path(), http::uri::PathAndQuery::as_str);
        let (format, param) = match matched.application_protocol.as_str() {
            "openai_models" => (Format::OpenAi, "model"),
            "anthropic_models" => (Format::Anthropic, "model_id"),
            _ => return None,
        };
        let kind = match (matched.path_parameters.get(path, param), format) {
            (Some(raw_id), _) => RouteKind::Retrieve(raw_id),
            (None, Format::OpenAi) => RouteKind::List(None),
            (None, Format::Anthropic) => match anthropic_page(uri.query()) {
                Ok(page) => RouteKind::List(Some(page)),
                Err(message) => return Some(Err((format, message))),
            },
        };
        Some(Ok(Self { format, kind }))
    }
}

/// Parse and percent-decode Anthropic list pagination parameters.
fn anthropic_page(query: Option<&str>) -> Result<Page<'_>, String> {
    let mut page = Page {
        limit: ANTHROPIC_DEFAULT_LIMIT,
        ..Page::default()
    };
    for (name, value) in url::form_urlencoded::parse(query.unwrap_or_default().as_bytes()) {
        match name.as_ref() {
            "after_id" => page.after_id = Some(value),
            "before_id" => page.before_id = Some(value),
            "limit" => {
                page.limit = value
                    .parse()
                    .ok()
                    .filter(|limit| (1..=ANTHROPIC_MAX_LIMIT).contains(limit))
                    .ok_or_else(|| format!("limit: must be between 1 and {ANTHROPIC_MAX_LIMIT}"))?;
            },
            _ => {},
        }
    }
    if page.after_id.is_some() && page.before_id.is_some() {
        return Err("after_id and before_id cannot both be set".to_owned());
    }
    Ok(page)
}

// -----------------------------------------------------------------------------
// Responses
// -----------------------------------------------------------------------------

/// Proxy-generated catalog errors.
#[derive(Debug, Clone, Copy)]
enum ErrorKind {
    /// Malformed list parameters.
    InvalidRequest,
    /// Caller lacks a required credential.
    Unauthenticated,
    /// Unknown or hidden model.
    NotFound,
    /// No upstream list retrieved.
    Unavailable,
}

/// Build an error response in the client's format.
fn error_response(format: Format, kind: ErrorKind, message: &str) -> TerminalResponse {
    let (status, openai_type, openai_code, anthropic_type) = match kind {
        ErrorKind::InvalidRequest => (400, "invalid_request_error", None, "invalid_request_error"),
        ErrorKind::Unauthenticated => (401, "authentication_error", None, "authentication_error"),
        ErrorKind::NotFound => (404, "invalid_request_error", Some("model_not_found"), "not_found_error"),
        ErrorKind::Unavailable => (503, "server_error", Some("model_catalog_unavailable"), "api_error"),
    };
    let body = match format {
        Format::OpenAi => serde_json::json!({
            "error": {"message": message, "type": openai_type, "param": null, "code": openai_code}
        }),
        Format::Anthropic => serde_json::json!({
            "type": "error",
            "error": {"type": anthropic_type, "message": message}
        }),
    };
    json_response(status, Bytes::from(body.to_string()))
}

/// Build a JSON terminal response that must not be cached across principals.
fn json_response(status: u16, body: Bytes) -> TerminalResponse {
    let mut headers = HeaderMap::with_capacity(2);
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("private, no-store"));
    TerminalResponse::new(status).with_headers(headers).with_body(body)
}
