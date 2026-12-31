// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Unit tests for the model catalog filter.

#![expect(clippy::expect_used, clippy::panic, clippy::indexing_slicing, reason = "tests")]

use std::{
    collections::{BTreeSet, HashMap},
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use bytes::Bytes;
use http::{HeaderValue, Method};
use praxis_ai_apis::{CalloutCredentials, operation_classifier::AiOperationFilter};
use praxis_core::config::{Cluster, InsecureOptions};
use praxis_filter::{
    ChainBindingContext, FilterAction, FilterEntry, FilterError, FilterPipeline, FilterRegistry, HttpFilter,
    HttpFilterContext, TerminalResponse,
};
use secrecy::SecretString;
use serde_json::{Value, json};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{header, method, path, query_param},
};

use super::{
    CatalogSource, ModelCatalogFilter,
    config::{DefaultVisibility, ModelCatalogConfig, validate_config},
    discovery::{Discovery, MAX_PAGES},
    listing::{Catalog, Format},
    visibility::{PrincipalView, Visibility},
};
use crate::test_utils::{make_filter_context, make_request};

const CATALOG: &str = "
models:
  - id: gpt-4o
    aliases: [gpt4o]
  - id: meta-llama/Llama-3.1-8B
  - id: claude-sonnet-4-5
    visible_to:
      subjects: [alice]
      roles: [ml-eng]
      teams: [research]
";

// -----------------------------------------------------------------------------
// Harness
// -----------------------------------------------------------------------------

/// Delegates to a catalog the test keeps a handle to.
struct Shared(Arc<ModelCatalogFilter>);

#[async_trait]
impl HttpFilter for Shared {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        self.0.on_request(ctx).await
    }
}

/// Slot the test registry's factory stores the built catalog in.
type CatalogSlot = Arc<Mutex<Option<Arc<ModelCatalogFilter>>>>;

/// A registry whose `model_catalog` factory hands the built catalog to `slot`.
fn capturing_registry(slot: &CatalogSlot) -> FilterRegistry {
    let mut registry = FilterRegistry::with_builtins();
    let captured = Arc::clone(slot);
    registry
        .register_chain_binding(
            "model_catalog",
            Arc::new(move |config: &serde_yaml::Value, ctx: &ChainBindingContext<'_>| {
                let filter = Arc::new(ModelCatalogFilter::build(
                    config,
                    ctx,
                    crate::isolated_subrequest_client(2),
                )?);
                *captured.lock().expect("slot") = Some(Arc::clone(&filter));
                let shared: Box<dyn HttpFilter> = Box::new(Shared(filter));
                Ok(shared)
            }),
        )
        .expect("register");
    registry
}

/// Build a catalog the way a listener pipeline would, with `clusters`
/// declared at top level and `chains` available to `outbound_chain`.
fn try_build_with(yaml: &str, clusters: &str, chains: &str) -> Result<Arc<ModelCatalogFilter>, FilterError> {
    let slot = CatalogSlot::default();
    let registry = capturing_registry(&slot);
    let mut config: serde_yaml::Value = serde_yaml::from_str(yaml).expect("catalog yaml");
    if let serde_yaml::Value::Mapping(map) = &mut config {
        map.insert("filter".into(), "model_catalog".into());
    }
    let mut entries: Vec<FilterEntry> = vec![serde_yaml::from_value(config).expect("filter entry")];
    let clusters: Vec<Cluster> = serde_yaml::from_str(clusters).expect("clusters yaml");
    let chain_map: HashMap<String, Vec<FilterEntry>> = serde_yaml::from_str(chains).expect("chains yaml");
    let chains: HashMap<&str, &[FilterEntry]> = chain_map.iter().map(|(k, v)| (k.as_str(), v.as_slice())).collect();
    let insecure = InsecureOptions {
        allow_private_endpoints: true,
        allow_private_upstreams: true,
        ..InsecureOptions::default()
    };
    FilterPipeline::build_with_chains(&mut entries, &registry, &chains, &insecure, &clusters)?;
    let filter = slot.lock().expect("slot").take().expect("catalog was built");
    Ok(filter)
}

fn build_with(yaml: &str, clusters: &str, chains: &str) -> Arc<ModelCatalogFilter> {
    try_build_with(yaml, clusters, chains).expect("catalog builds")
}

fn build(yaml: &str) -> Arc<ModelCatalogFilter> {
    build_with(yaml, "[]", "{}")
}

fn parse(yaml: &str) -> ModelCatalogConfig {
    serde_yaml::from_str(yaml).expect("valid catalog yaml")
}

impl ModelCatalogFilter {
    fn static_catalog(&self) -> &Catalog {
        match &self.source {
            CatalogSource::Static(catalog) => catalog,
            CatalogSource::Discovered(_) => panic!("expected a static catalog"),
        }
    }

    fn list_body(&self, principal: Option<PrincipalView<'_>>) -> Bytes {
        self.static_catalog().list_body(&self.overlay, principal)
    }

    fn discovery(&self) -> &Arc<Discovery> {
        match &self.source {
            CatalogSource::Discovered(discovery) => discovery,
            CatalogSource::Static(_) => panic!("expected a discovered catalog"),
        }
    }
}

/// Make every refresh due immediately.
fn refresh_always(mut filter: Arc<ModelCatalogFilter>) -> Arc<ModelCatalogFilter> {
    let inner = Arc::get_mut(&mut filter).expect("catalog is not shared");
    if let CatalogSource::Discovered(discovery) = &mut inner.source {
        Arc::get_mut(discovery)
            .expect("discovery is not shared yet")
            .set_refresh_interval(Duration::ZERO);
    }
    filter
}

fn validation_error(yaml: &str) -> String {
    validate_config(&parse(yaml))
        .expect_err("config should be rejected")
        .to_string()
}

fn build_error(yaml: &str, clusters: &str) -> String {
    match try_build_with(yaml, clusters, "{}") {
        Ok(_) => panic!("{yaml}: expected a build error"),
        Err(error) => error.to_string(),
    }
}

fn body_json(response: &TerminalResponse) -> Value {
    serde_json::from_slice(response.body.as_ref().expect("response body")).expect("json body")
}

fn listed_ids(response: &TerminalResponse) -> Vec<String> {
    body_json(response)["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|model| model["id"].as_str().expect("id").to_owned())
        .collect()
}

fn principal<'a>(subject: &'a str, roles: &'a BTreeSet<String>, teams: &'a BTreeSet<String>) -> PrincipalView<'a> {
    PrincipalView { subject, roles, teams }
}

fn set(values: &[&str]) -> BTreeSet<String> {
    values.iter().map(|&value| value.to_owned()).collect()
}

/// Client request shape.
#[derive(Clone, Copy)]
enum Client {
    /// No `anthropic-version` header.
    OpenAi,
    /// Sends `anthropic-version`.
    Anthropic,
}

/// Classify with `ai_operation`, then run the catalog.
async fn send(
    filter: &ModelCatalogFilter,
    client: Client,
    method: Method,
    uri: &str,
    credentials: Option<CalloutCredentials>,
) -> FilterAction {
    let mut request = make_request(method, uri);
    if matches!(client, Client::Anthropic) {
        request
            .headers
            .insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
    }
    let mut ctx = make_filter_context(&request);
    if let Some(credentials) = credentials {
        ctx.extensions.insert(credentials);
    }
    let classifier = AiOperationFilter::from_config(&serde_yaml::Value::Mapping(serde_yaml::Mapping::new()))
        .expect("ai_operation builds");
    let classified = classifier.on_request_head(&mut ctx).await.expect("classify");
    assert!(
        matches!(classified, FilterAction::Continue),
        "ai_operation never terminates"
    );
    filter.on_request(&mut ctx).await.expect("on_request")
}

async fn respond(filter: &ModelCatalogFilter, client: Client, uri: &str) -> TerminalResponse {
    terminal(send(filter, client, Method::GET, uri, None).await)
}

fn terminal(action: FilterAction) -> TerminalResponse {
    match action {
        FilterAction::TerminalResponse(response) => *response,
        _ => panic!("expected a terminal response"),
    }
}

// -----------------------------------------------------------------------------
// Routing
// -----------------------------------------------------------------------------

#[tokio::test]
async fn unclassified_requests_continue() {
    let filter = build(CATALOG);
    for (method, uri) in [
        (Method::POST, "/v1/chat/completions"),
        (Method::POST, "/v1/models"),
        (Method::GET, "/v1/modelsx"),
    ] {
        assert!(
            matches!(
                send(&filter, Client::OpenAi, method, uri, None).await,
                FilterAction::Continue
            ),
            "{uri}"
        );
    }
}

#[tokio::test]
async fn requests_without_ai_operation_continue() {
    let filter = build(CATALOG);
    let request = make_request(Method::GET, "/v1/models");
    let mut ctx = make_filter_context(&request);
    assert!(
        matches!(
            filter.on_request(&mut ctx).await.expect("on_request"),
            FilterAction::Continue
        ),
        "the catalog relies on ai_operation to classify Models requests"
    );
}

// -----------------------------------------------------------------------------
// OpenAI format
// -----------------------------------------------------------------------------

#[tokio::test]
async fn anonymous_list_shows_only_public_models() {
    let filter = build(CATALOG);
    let response = respond(&filter, Client::OpenAi, "/v1/models").await;
    assert_eq!(response.status, 200);
    assert_eq!(response.headers["content-type"], "application/json");
    assert_eq!(response.headers["cache-control"], "private, no-store");
    assert_eq!(body_json(&response)["object"], "list");
    assert_eq!(listed_ids(&response), ["gpt-4o", "gpt4o", "meta-llama/Llama-3.1-8B"]);
}

#[test]
fn list_includes_restricted_models_for_matching_principal() {
    let filter = build(CATALOG);
    let empty = set(&[]);
    let body = filter.list_body(Some(principal("alice", &empty, &empty)));
    assert_eq!(
        listed_ids(&TerminalResponse::new(200).with_body(body)),
        ["gpt-4o", "gpt4o", "meta-llama/Llama-3.1-8B", "claude-sonnet-4-5"]
    );
}

#[test]
fn list_serializes_openai_shape_and_catalog_metadata() {
    let filter = build(CATALOG);
    let body = body_json(&TerminalResponse::new(200).with_body(filter.list_body(None)));

    let gpt = &body["data"][0];
    assert_eq!(gpt["object"], "model");
    assert_eq!(gpt["created"], 0, "static entries have no upstream to report created");
    assert_eq!(gpt["owned_by"], "praxis");
    assert_eq!(gpt["praxis"], json!({"aliases": ["gpt4o"]}));

    let alias = &body["data"][1];
    assert_eq!(alias["praxis"]["alias_of"], "gpt-4o");
    assert!(alias["praxis"].get("aliases").is_none(), "aliases do not list aliases");

    assert!(
        body["data"][2].get("praxis").is_none(),
        "entries without metadata omit the praxis key"
    );
}

#[tokio::test]
async fn retrieve_returns_visible_model_and_decodes_path() {
    let filter = build(CATALOG);
    let response = respond(&filter, Client::OpenAi, "/v1/models/gpt4o").await;
    assert_eq!(response.status, 200);
    assert_eq!(body_json(&response)["id"], "gpt4o");

    let encoded = respond(&filter, Client::OpenAi, "/v1/models/meta-llama%2FLlama-3.1-8B").await;
    assert_eq!(encoded.status, 200);
    assert_eq!(body_json(&encoded)["id"], "meta-llama/Llama-3.1-8B");
}

#[tokio::test]
async fn hidden_and_unknown_models_return_identical_404() {
    let filter = build(CATALOG);
    let hidden = respond(&filter, Client::OpenAi, "/v1/models/claude-sonnet-4-5").await;
    let unknown = respond(&filter, Client::OpenAi, "/v1/models/no-such-model").await;
    assert_eq!(hidden.status, 404);
    assert_eq!(unknown.status, 404);

    let hidden = body_json(&hidden);
    let unknown = body_json(&unknown);
    assert_eq!(hidden["error"]["code"], "model_not_found");
    assert_eq!(
        hidden["error"]["message"],
        "The model 'claude-sonnet-4-5' does not exist"
    );
    assert_eq!(
        unknown["error"]["message"], "The model 'no-such-model' does not exist",
        "each 404 echoes the ID the caller asked for"
    );
    assert_eq!(
        without_id(&hidden, "claude-sonnet-4-5"),
        without_id(&unknown, "no-such-model"),
        "hidden and unknown models differ only in the echoed ID"
    );
}

/// `body` with every occurrence of `id` replaced by one placeholder.
fn without_id(body: &Value, id: &str) -> Value {
    serde_json::from_str(&body.to_string().replace(id, "<id>")).expect("json body")
}

#[test]
fn retrieve_restricted_model_for_matching_principal() {
    let filter = build(CATALOG);
    let empty = set(&[]);
    let response = filter.retrieve(
        filter.static_catalog(),
        Format::OpenAi,
        "claude-sonnet-4-5",
        Some(principal("alice", &empty, &empty)),
    );
    assert_eq!(response.status, 200);
}

// -----------------------------------------------------------------------------
// Anthropic format
// -----------------------------------------------------------------------------

#[tokio::test]
async fn anthropic_clients_get_anthropic_model_objects() {
    let filter = build(CATALOG);
    let response = respond(&filter, Client::Anthropic, "/v1/models").await;
    assert_eq!(response.status, 200);
    let body = body_json(&response);
    assert!(body.get("object").is_none(), "Anthropic lists have no object field");
    assert_eq!(body["first_id"], "gpt-4o");
    assert_eq!(body["last_id"], "meta-llama/Llama-3.1-8B");
    assert_eq!(body["has_more"], false);
    assert_eq!(
        body["data"][0],
        json!({
            "id": "gpt-4o",
            "type": "model",
            "display_name": "gpt-4o",
            "created_at": "1970-01-01T00:00:00Z",
            "capabilities": null,
            "max_input_tokens": null,
            "max_tokens": null,
            "praxis": {"aliases": ["gpt4o"]},
        }),
        "unknown display_name and created_at fall back to the ID and the epoch; \
         capabilities, max_input_tokens, and max_tokens are required and null"
    );

    let retrieved = respond(&filter, Client::Anthropic, "/v1/models/gpt4o").await;
    assert_eq!(body_json(&retrieved)["type"], "model");
}

#[tokio::test]
async fn anthropic_list_paginates() {
    let filter = build(CATALOG);
    let first = body_json(&respond(&filter, Client::Anthropic, "/v1/models?limit=2").await);
    assert_eq!(first["data"].as_array().expect("data").len(), 2);
    assert_eq!(first["first_id"], "gpt-4o");
    assert_eq!(first["last_id"], "gpt4o");
    assert_eq!(first["has_more"], true);

    let second = body_json(&respond(&filter, Client::Anthropic, "/v1/models?limit=2&after_id=gpt4o").await);
    assert_eq!(second["first_id"], "meta-llama/Llama-3.1-8B");
    assert_eq!(second["has_more"], false);

    let before = body_json(
        &respond(
            &filter,
            Client::Anthropic,
            "/v1/models?limit=1&before_id=meta-llama/Llama-3.1-8B",
        )
        .await,
    );
    assert_eq!(before["first_id"], "gpt4o");
    assert_eq!(before["has_more"], true);

    let encoded = body_json(
        &respond(
            &filter,
            Client::Anthropic,
            "/v1/models?limit=1&before_id=meta-llama%2FLlama-3.1-8B",
        )
        .await,
    );
    assert_eq!(encoded["first_id"], "gpt4o", "cursors are percent-decoded");
}

#[tokio::test]
async fn anthropic_invalid_pagination_is_rejected() {
    let filter = build(CATALOG);
    for uri in [
        "/v1/models?limit=0",
        "/v1/models?limit=1001",
        "/v1/models?limit=x",
        "/v1/models?after_id=a&before_id=b",
    ] {
        let response = respond(&filter, Client::Anthropic, uri).await;
        assert_eq!(response.status, 400, "{uri}");
        assert_eq!(body_json(&response)["error"]["type"], "invalid_request_error", "{uri}");
    }
}

#[tokio::test]
async fn anthropic_pagination_rejects_cursors_that_are_not_listed() {
    let filter = build(CATALOG);
    for (uri, param) in [
        ("/v1/models?after_id=no-such-model", "after_id"),
        ("/v1/models?after_id=claude-sonnet-4-5", "after_id"),
        ("/v1/models?before_id=no-such-model", "before_id"),
        ("/v1/models?before_id=claude-sonnet-4-5", "before_id"),
    ] {
        let response = respond(&filter, Client::Anthropic, uri).await;
        assert_eq!(response.status, 400, "{uri}");
        let body = body_json(&response);
        assert_eq!(body["error"]["type"], "invalid_request_error", "{uri}");
        assert_eq!(
            body["error"]["message"],
            format!("{param}: no model in this list has this ID"),
            "{uri}"
        );
    }

    let unknown = body_json(&respond(&filter, Client::Anthropic, "/v1/models?after_id=no-such-model").await);
    let hidden = body_json(&respond(&filter, Client::Anthropic, "/v1/models?after_id=claude-sonnet-4-5").await);
    assert_eq!(
        hidden, unknown,
        "a cursor for a hidden model is indistinguishable from an unknown one"
    );
}

#[tokio::test]
async fn anthropic_errors_use_the_anthropic_envelope() {
    let filter = build(CATALOG);
    let hidden = respond(&filter, Client::Anthropic, "/v1/models/claude-sonnet-4-5").await;
    assert_eq!(hidden.status, 404);
    assert_eq!(
        body_json(&hidden),
        json!({
            "type": "error",
            "error": {"type": "not_found_error", "message": "The model 'claude-sonnet-4-5' does not exist"},
        })
    );
}

// -----------------------------------------------------------------------------
// Visibility
// -----------------------------------------------------------------------------

#[test]
fn restricted_visibility_matches_subject_role_or_team() {
    let rule = Visibility::compile(
        parse("models: [{id: m, visible_to: {subjects: [alice], roles: [ml-eng], teams: [research]}}]")
            .models
            .pop()
            .and_then(|entry| entry.visible_to),
        DefaultVisibility::Public,
    );
    let empty = set(&[]);
    let role = set(&["ml-eng"]);
    let team = set(&["research"]);
    let other = set(&["sales"]);

    assert!(rule.allows(Some(principal("alice", &empty, &empty))));
    assert!(rule.allows(Some(principal("bob", &role, &empty))));
    assert!(rule.allows(Some(principal("bob", &empty, &team))));
    assert!(!rule.allows(Some(principal("bob", &other, &other))));
    assert!(!rule.allows(None));
}

#[test]
fn authenticated_default_visibility_requires_identity() {
    let filter = build("default_visibility: authenticated\nmodels: [{id: m}]");
    let empty = set(&[]);
    let anonymous = TerminalResponse::new(200).with_body(filter.list_body(None));
    let signed_in = TerminalResponse::new(200).with_body(filter.list_body(Some(principal("bob", &empty, &empty))));
    assert!(listed_ids(&anonymous).is_empty());
    assert_eq!(listed_ids(&signed_in), ["m"]);
}

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

#[test]
fn unknown_fields_are_rejected() {
    for yaml in [
        "models: [{id: m, colour: blue}]",
        "list_path: /v1/models\nmodels: [{id: m}]",
        "upstreams: [{cluster: a, url: 'http://h/v1/models'}]",
        "upstreams: [{cluster: a, provider: openai}]",
        "upstreams: [{cluster: a, bearer_token_env_var: KEY}]",
    ] {
        assert!(
            serde_yaml::from_str::<ModelCatalogConfig>(yaml).is_err(),
            "{yaml}: should be rejected"
        );
    }
}

#[test]
fn per_model_metadata_is_not_configurable() {
    for yaml in [
        "created: 1700000000\nmodels: [{id: m}]",
        "models: [{id: m, created: 1700000000}]",
        "models: [{id: m, owned_by: openai}]",
        "models: [{id: m, provider: openai}]",
        "models: [{id: m, display_name: M}]",
        "models: [{id: m, capabilities: [chat_completions]}]",
    ] {
        assert!(
            serde_yaml::from_str::<ModelCatalogConfig>(yaml).is_err(),
            "{yaml}: metadata must come from upstreams, not config"
        );
    }
}

#[test]
fn validation_rejects_invalid_catalogs() {
    for (yaml, expected) in [
        (
            "models: []",
            "models must not be empty when no upstreams are configured",
        ),
        (
            "models: [{id: m, upstream_id: n}]",
            "upstream_id for 'm' requires upstreams",
        ),
        ("models: [{id: ''}]", "must not be empty"),
        ("models: [{id: 'a b'}]", "cannot appear in a path"),
        ("models: [{id: m}, {id: m}]", "duplicate model id 'm'"),
        ("models: [{id: m, aliases: [n]}, {id: n}]", "duplicate model id 'n'"),
        ("models: [{id: m, visible_to: {}}]", "must list at least one"),
    ] {
        let error = validation_error(yaml);
        assert!(error.contains(expected), "{yaml}: expected '{expected}' in '{error}'");
    }
}

#[test]
fn validation_rejects_invalid_upstreams() {
    for (yaml, expected) in [
        (
            "upstreams: [{cluster: a}]\nunconfigured_models: hide",
            "requires at least one models entry",
        ),
        (
            "upstreams: [{cluster: a}, {cluster: a}]",
            "duplicate upstream cluster 'a'",
        ),
        ("upstreams: [{cluster: ''}]", "cluster names must not be empty"),
        ("upstreams: [{cluster: a, path: v1/models}]", "must start with '/'"),
        (
            "upstreams: [{cluster: a, path: '/v1/model list'}]",
            "path for upstream 'a' is invalid",
        ),
        (
            "upstreams: [{cluster: a}]\nmodels: [{id: m, upstream_id: x}, {id: n, upstream_id: x}]",
            "upstream id 'x' is claimed by more than one entry",
        ),
    ] {
        let error = validation_error(yaml);
        assert!(error.contains(expected), "{yaml}: expected '{expected}' in '{error}'");
    }
}

#[test]
fn refresh_interval_is_rejected_at_parse_time_when_upstreams_are_configured() {
    for yaml in [
        "upstreams: [{cluster: a}]\nrefresh_interval_secs: 0",
        "upstreams: [{cluster: a}]\nrefresh_interval_secs: 86401",
        "upstreams: [{cluster: a}]\nrefresh_interval_secs: 18446744073709551615",
    ] {
        let error = serde_yaml::from_str::<ModelCatalogConfig>(yaml)
            .expect_err("an unusable refresh interval should be rejected")
            .to_string();
        assert!(
            error.contains("refresh_interval_secs must be between 1 and 86400"),
            "{yaml}: {error}"
        );
    }
    assert!(
        serde_yaml::from_str::<ModelCatalogConfig>("models: [{id: m}]\nrefresh_interval_secs: 0").is_ok(),
        "a static catalog never refreshes, so any interval stays accepted"
    );
}

#[test]
fn validation_rejects_invalid_user_credentials() {
    for (yaml, expected) in [
        (
            "upstreams: [{cluster: a, user_credential: {slot: '', authority: 'h:1'}}]",
            "slot for upstream 'a' must not be empty",
        ),
        (
            "upstreams: [{cluster: a, user_credential: {slot: s, authority: 'h:1', header: 'bad header'}}]",
            "header for upstream 'a' is invalid",
        ),
    ] {
        let error = validation_error(yaml);
        assert!(error.contains(expected), "{yaml}: expected '{expected}' in '{error}'");
    }
}

#[test]
fn upstreams_must_name_declared_clusters() {
    let error = build_error("upstreams: [{cluster: missing}]", "[]");
    assert!(error.contains("unknown cluster 'missing'"), "{error}");
}

#[test]
fn user_credential_authority_must_be_host_and_port() {
    let error = build_error(
        "upstreams: [{cluster: a, user_credential: {slot: s, authority: 'no-port'}}]",
        "[{name: a, endpoints: ['127.0.0.1:1']}]",
    );
    assert!(error.contains("user_credential for upstream 'a'"), "{error}");
}

// -----------------------------------------------------------------------------
// Upstream discovery
// -----------------------------------------------------------------------------

/// Serve `body` from `GET /v1/models` on a fresh mock upstream.
async fn upstream(body: Value) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .mount(&server)
        .await;
    server
}

/// OpenAI-shaped list body.
fn openai_list(models: &Value) -> Value {
    json!({"object": "list", "data": models})
}

/// Top-level cluster declarations pointing at mock servers.
fn clusters(servers: &[(&str, &MockServer)]) -> String {
    let entries: Vec<Value> = servers
        .iter()
        .map(|(name, server)| json!({"name": name, "endpoints": [server.address().to_string()]}))
        .collect();
    serde_json::to_string(&entries).expect("clusters json")
}

async fn list_ids(filter: &ModelCatalogFilter) -> Vec<String> {
    let response = respond(filter, Client::OpenAi, "/v1/models").await;
    assert_eq!(response.status, 200, "list should succeed: {:?}", response.body);
    listed_ids(&response)
}

/// OpenAI- and Anthropic-shaped upstreams overlaid by gpt-4o (with an alias),
/// a restricted llama entry mapped by `upstream_id`, and an entry no upstream
/// reports. The servers are returned so they outlive the filter's fetches.
async fn overlay_fixture() -> (MockServer, MockServer, Arc<ModelCatalogFilter>) {
    let openai = upstream(openai_list(&json!([
        {"id": "gpt-4o", "object": "model", "created": 1_715_000_000, "owned_by": "system"},
        {"id": "meta-llama/Llama-3.1-70B-Instruct", "object": "model", "owned_by": "vllm"},
    ])))
    .await;
    let anthropic = upstream(anthropic_fixture_list()).await;
    let filter = build_with(
        "
upstreams:
  - cluster: openai
  - cluster: anthropic
models:
  - id: gpt-4o
    aliases: [gpt4o]
  - id: llama-70b
    upstream_id: meta-llama/Llama-3.1-70B-Instruct
    visible_to: {subjects: [alice]}
  - id: retired-model
",
        &clusters(&[("openai", &openai), ("anthropic", &anthropic)]),
        "{}",
    );
    (openai, anthropic, filter)
}

/// Anthropic-shaped list repeating `gpt-4o`, which the OpenAI upstream wins.
fn anthropic_fixture_list() -> Value {
    json!({
        "data": [
            {"id": "claude-sonnet-4-5", "type": "model", "display_name": "Claude Sonnet 4.5",
             "created_at": "2025-09-29T00:00:00Z",
             "capabilities": anthropic_capabilities(),
             "max_input_tokens": 200_000_u64,
             "max_tokens": 64_000_u64},
            {"id": "gpt-4o", "type": "model", "display_name": "Duplicate", "created_at": "2025-01-01T00:00:00Z"},
        ],
        "has_more": false,
        "first_id": "claude-sonnet-4-5",
        "last_id": "gpt-4o",
    })
}

/// Capability details shaped like the pinned Anthropic schema.
fn anthropic_capabilities() -> Value {
    json!({
        "batch": {"supported": true},
        "citations": {"supported": true},
        "code_execution": {"supported": false},
        "context_management": {
            "supported": true,
            "clear_thinking_20251015": {"supported": true},
            "clear_tool_uses_20250919": {"supported": true},
            "compact_20260112": null,
        },
        "effort": {
            "supported": true,
            "low": {"supported": true},
            "medium": {"supported": true},
            "high": {"supported": true},
            "max": {"supported": false},
            "xhigh": null,
        },
        "image_input": {"supported": true},
        "pdf_input": {"supported": true},
        "structured_outputs": {"supported": true},
        "thinking": {"supported": true, "types": {"enabled": {"supported": true}, "adaptive": {"supported": false}}},
    })
}

/// The discovered OpenAI list body as `alice` sees it.
async fn alice_list(filter: &ModelCatalogFilter) -> Value {
    let snapshot = filter.discovery().snapshot().await.expect("snapshot");
    let catalog = snapshot.catalog.as_deref().expect("catalog");
    let empty = set(&[]);
    body_json(
        &TerminalResponse::new(200)
            .with_body(catalog.list_body(&filter.overlay, Some(principal("alice", &empty, &empty)))),
    )
}

#[tokio::test]
async fn discovered_catalog_merges_openai_and_anthropic_upstreams() {
    let (_openai, _anthropic, filter) = overlay_fixture().await;
    assert_eq!(
        list_ids(&filter).await,
        ["gpt-4o", "gpt4o", "claude-sonnet-4-5"],
        "restricted entries are hidden, unreported entries are dropped, and the first upstream wins duplicates"
    );
    let alice = alice_list(&filter).await;
    let ids: Vec<&str> = alice["data"]
        .as_array()
        .expect("data")
        .iter()
        .map(|model| model["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids, ["gpt-4o", "gpt4o", "llama-70b", "claude-sonnet-4-5"]);
}

#[tokio::test]
async fn upstream_metadata_maps_into_both_formats() {
    let (_openai, _anthropic, filter) = overlay_fixture().await;
    let openai = alice_list(&filter).await;

    let gpt = &openai["data"][0];
    assert_eq!(gpt["created"], 1_715_000_000, "created comes from the upstream");
    assert_eq!(gpt["owned_by"], "system", "owned_by comes from the upstream");
    assert_eq!(
        gpt["praxis"],
        json!({"aliases": ["gpt4o"]}),
        "no provider label is invented"
    );

    let claude = &openai["data"][3];
    assert_eq!(claude["created"], 1_759_104_000, "Anthropic created_at becomes created");
    assert_eq!(claude["owned_by"], "praxis", "an owner the upstream omits falls back");
    assert_eq!(claude["praxis"]["display_name"], "Claude Sonnet 4.5");

    let anthropic = body_json(&respond(&filter, Client::Anthropic, "/v1/models").await);
    let gpt = &anthropic["data"][1];
    assert_eq!(
        gpt["created_at"], "2024-05-06T12:53:20Z",
        "OpenAI created becomes created_at"
    );
    assert_eq!(gpt["display_name"], "gpt-4o");
    assert!(gpt.get("owned_by").is_none());
    let claude = &anthropic["data"][0];
    assert_eq!(claude["display_name"], "Claude Sonnet 4.5");
    assert_eq!(claude["created_at"], "2025-09-29T00:00:00Z");
    assert!(
        claude.get("praxis").is_none(),
        "display_name is native in Anthropic format"
    );
}

#[tokio::test]
async fn anthropic_capabilities_and_token_limits_are_preserved_or_null() {
    let (_openai, _anthropic, filter) = overlay_fixture().await;
    let body = body_json(&respond(&filter, Client::Anthropic, "/v1/models").await);

    let claude = &body["data"][0];
    assert_eq!(
        claude["capabilities"],
        anthropic_capabilities(),
        "capabilities are passed through as the upstream reports them"
    );
    assert_eq!(claude["max_input_tokens"], 200_000);
    assert_eq!(claude["max_tokens"], 64_000);

    let gpt = &body["data"][1];
    for field in ["capabilities", "max_input_tokens", "max_tokens"] {
        assert!(
            gpt.get(field).is_some_and(Value::is_null),
            "the Anthropic schema requires {field} to be present and null when unknown"
        );
    }

    let openai = alice_list(&filter).await;
    for field in ["capabilities", "max_input_tokens", "max_tokens"] {
        assert!(
            openai["data"][3].get(field).is_none(),
            "OpenAI model objects have no {field} field, and optional metadata is omitted"
        );
    }
}

/// An OpenAI-shaped and an Anthropic-shaped upstream whose models overlap in
/// age and include unknown and Unix-epoch timestamps.
async fn timestamp_fixture() -> (MockServer, MockServer, Arc<ModelCatalogFilter>) {
    let openai = upstream(openai_list(&json!([
        {"id": "unknown"},
        {"id": "old", "created": 1_600_000_000},
        {"id": "tie-a", "created": 1_700_000_000},
        {"id": "tie-b", "created": 1_700_000_000},
        {"id": "epoch", "created": 0},
    ])))
    .await;
    let anthropic = upstream(json!({
        "data": [{"id": "new", "type": "model", "created_at": "2025-01-01T00:00:00Z"}],
        "has_more": false,
    }))
    .await;
    let filter = build_with(
        "upstreams: [{cluster: openai}, {cluster: anthropic}]",
        &clusters(&[("openai", &openai), ("anthropic", &anthropic)]),
        "{}",
    );
    (openai, anthropic, filter)
}

#[tokio::test]
async fn openai_lists_keep_upstream_order() {
    let (_openai, _anthropic, filter) = timestamp_fixture().await;
    assert_eq!(
        list_ids(&filter).await,
        ["unknown", "old", "tie-a", "tie-b", "epoch", "new"]
    );
}

#[tokio::test]
async fn anthropic_lists_are_newest_first() {
    let (_openai, _anthropic, filter) = timestamp_fixture().await;
    let first = body_json(&respond(&filter, Client::Anthropic, "/v1/models?limit=1").await);
    assert_eq!(first["first_id"], "new", "the newest model leads the first page");
    let all = listed_ids(&respond(&filter, Client::Anthropic, "/v1/models").await);
    assert_eq!(
        all,
        ["new", "tie-a", "tie-b", "old", "epoch", "unknown"],
        "ties keep listing order, and a model that reports no time sorts after one that reports the Unix epoch"
    );
}

#[tokio::test]
async fn claimed_upstream_ids_and_unreported_entries_are_not_listed() {
    let (_openai, _anthropic, filter) = overlay_fixture().await;
    let raw = respond(
        &filter,
        Client::OpenAi,
        "/v1/models/meta-llama%2FLlama-3.1-70B-Instruct",
    )
    .await;
    assert_eq!(raw.status, 404, "upstream ids claimed by an entry are not listed");
    let retired = respond(&filter, Client::OpenAi, "/v1/models/retired-model").await;
    assert_eq!(retired.status, 404, "entries no upstream reports are not listed");
}

#[tokio::test]
async fn hidden_unconfigured_models_are_not_listed() {
    let server = upstream(openai_list(&json!([{"id": "a"}, {"id": "b"}]))).await;
    let filter = build_with(
        "upstreams: [{cluster: u}]\nunconfigured_models: hide\nmodels: [{id: b}]\n",
        &clusters(&[("u", &server)]),
        "{}",
    );
    assert_eq!(list_ids(&filter).await, ["b"]);
}

#[tokio::test]
async fn paginated_upstream_lists_are_followed() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(query_param("after_id", "a"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "b", "type": "model"}], "has_more": false, "last_id": "b"
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "a", "type": "model"}], "has_more": true, "last_id": "a"
        })))
        .mount(&server)
        .await;
    let filter = build_with("upstreams: [{cluster: u}]", &clusters(&[("u", &server)]), "{}");
    assert_eq!(list_ids(&filter).await, ["a", "b"]);
}

#[tokio::test]
async fn later_pages_keep_the_endpoint_query() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(query_param("view", "tenant"))
        .and(query_param("after_id", "a"))
        .and(query_param("limit", "1000"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "b", "type": "model"}], "has_more": false, "last_id": "b"
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "a", "type": "model"}], "has_more": true, "last_id": "a"
        })))
        .mount(&server)
        .await;
    let yaml = "upstreams: [{cluster: u, path: '/v1/models?view=tenant&limit=5'}]";
    let filter = build_with(yaml, &clusters(&[("u", &server)]), "{}");
    assert_eq!(list_ids(&filter).await, ["a", "b"]);
    let requests = server.received_requests().await.expect("recorded");
    let queries: Vec<Option<&str>> = requests.iter().map(|request| request.url.query()).collect();
    assert_eq!(
        queries,
        [Some("view=tenant&limit=5"), Some("view=tenant&limit=1000&after_id=a")],
        "endpoint parameters are kept and pagination parameters replaced"
    );
}

#[tokio::test]
async fn lists_longer_than_the_page_cap_are_not_served_truncated() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "a", "type": "model"}], "has_more": true, "last_id": "a"
        })))
        .mount(&server)
        .await;
    let filter = build_with("upstreams: [{cluster: u}]", &clusters(&[("u", &server)]), "{}");
    let response = respond(&filter, Client::OpenAi, "/v1/models").await;
    assert_eq!(response.status, 503, "an incomplete list is a failed fetch");
    assert_eq!(
        server.received_requests().await.expect("recorded").len(),
        MAX_PAGES,
        "discovery follows the repeated cursor until the page cap and then fails"
    );
}

#[tokio::test]
async fn outbound_chain_credentials_reach_only_their_cluster() {
    let keyed = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("x-api-key", "keyed-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_list(&json!([{"id": "keyed-model"}]))))
        .mount(&keyed)
        .await;
    let open = upstream(openai_list(&json!([{"id": "open-model"}]))).await;
    let filter = build_with(
        "upstreams: [{cluster: keyed}, {cluster: open}]\noutbound_chain: discovery\n",
        &clusters(&[("keyed", &keyed), ("open", &open)]),
        "
discovery:
  - filter: credential_injection
    clusters:
      - name: keyed
        header: x-api-key
        value: keyed-secret
",
    );
    assert_eq!(list_ids(&filter).await, ["keyed-model", "open-model"]);

    let open_requests = open.received_requests().await.expect("recorded");
    assert!(
        open_requests
            .iter()
            .all(|request| !request.headers.contains_key("x-api-key")),
        "a credential injected for one cluster never reaches another"
    );
}

#[tokio::test]
async fn caller_scoped_upstreams_use_the_callers_credential() {
    let tenant = MockServer::start().await;
    for (token, model) in [("Bearer alice-token", "alice-model"), ("Bearer bob-token", "bob-model")] {
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("authorization", token))
            .respond_with(ResponseTemplate::new(200).set_body_json(openai_list(&json!([{"id": model}]))))
            .mount(&tenant)
            .await;
    }
    let shared = upstream(openai_list(&json!([{"id": "shared-model"}]))).await;
    let yaml = format!(
        "upstreams:\n  - cluster: shared\n  - cluster: tenant\n    user_credential: {{slot: tenant, authority: '{}'}}\n",
        tenant.address()
    );
    let filter = build_with(&yaml, &clusters(&[("shared", &shared), ("tenant", &tenant)]), "{}");

    for (token, model) in [("Bearer alice-token", "alice-model"), ("Bearer bob-token", "bob-model")] {
        let mut credentials = CalloutCredentials::new();
        credentials.insert("tenant".to_owned(), SecretString::from(token));
        let response = terminal(send(&filter, Client::OpenAi, Method::GET, "/v1/models", Some(credentials)).await);
        assert_eq!(
            listed_ids(&response),
            ["shared-model", model],
            "each caller sees its own list"
        );
    }
}

#[tokio::test]
async fn caller_scoped_discovery_fails_closed_without_credentials() {
    let tenant = upstream(openai_list(&json!([{"id": "tenant-model"}]))).await;
    let yaml = format!(
        "upstreams: [{{cluster: tenant, user_credential: {{slot: tenant, authority: '{}'}}}}]",
        tenant.address()
    );
    let filter = build_with(&yaml, &clusters(&[("tenant", &tenant)]), "{}");

    let openai = terminal(send(&filter, Client::OpenAi, Method::GET, "/v1/models", None).await);
    assert_eq!(openai.status, 401);
    assert_eq!(body_json(&openai)["error"]["type"], "authentication_error");
    let anthropic = respond(&filter, Client::Anthropic, "/v1/models/tenant-model").await;
    assert_eq!(anthropic.status, 401);
    assert_eq!(body_json(&anthropic)["error"]["type"], "authentication_error");

    assert!(
        tenant.received_requests().await.expect("recorded").is_empty(),
        "no upstream request is sent without the caller's credential"
    );
}

#[tokio::test]
async fn caller_credential_is_dropped_for_another_authority() {
    let tenant = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_list(&json!([{"id": "m"}]))))
        .mount(&tenant)
        .await;
    let filter = build_with(
        "upstreams: [{cluster: tenant, user_credential: {slot: tenant, authority: 'elsewhere.example:443'}}]",
        &clusters(&[("tenant", &tenant)]),
        "{}",
    );
    let mut credentials = CalloutCredentials::new();
    credentials.insert("tenant".to_owned(), SecretString::from("Bearer secret"));
    drop(send(&filter, Client::OpenAi, Method::GET, "/v1/models", Some(credentials)).await);
    let requests = tenant.received_requests().await.expect("recorded");
    assert!(!requests.is_empty(), "the model list is still requested");
    assert!(
        requests
            .iter()
            .all(|request| !request.headers.contains_key("authorization")),
        "a credential bound to another authority is never sent"
    );
}

#[tokio::test]
async fn catalog_is_unavailable_until_an_upstream_answers() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&server)
        .await;
    let filter = build_with("upstreams: [{cluster: u}]", &clusters(&[("u", &server)]), "{}");

    for uri in ["/v1/models", "/v1/models/m"] {
        let response = respond(&filter, Client::OpenAi, uri).await;
        assert_eq!(response.status, 503, "{uri}");
        let body = body_json(&response);
        assert_eq!(body["error"]["code"], "model_catalog_unavailable");
        assert_eq!(body["error"]["type"], "server_error");
    }
    let anthropic = respond(&filter, Client::Anthropic, "/v1/models").await;
    assert_eq!(anthropic.status, 503);
    assert_eq!(body_json(&anthropic)["error"]["type"], "api_error");

    let requests = server.received_requests().await.expect("recorded").len();
    let invalid = respond(&filter, Client::Anthropic, "/v1/models?limit=0").await;
    assert_eq!(invalid.status, 400, "list parameters are validated before discovery");
    assert_eq!(
        server.received_requests().await.expect("recorded").len(),
        requests,
        "an invalid list request contacts no upstream"
    );
}

#[tokio::test]
async fn failed_refresh_keeps_last_known_list_and_removals_apply() {
    let server = upstream_sequence(vec![
        ResponseTemplate::new(200).set_body_json(openai_list(&json!([{"id": "a"}, {"id": "b"}]))),
        ResponseTemplate::new(503),
        ResponseTemplate::new(200).set_body_json(openai_list(&json!([{"id": "a"}]))),
    ])
    .await;
    let filter = refresh_always(build_with(
        "upstreams: [{cluster: u}]",
        &clusters(&[("u", &server)]),
        "{}",
    ));
    let discovery = filter.discovery();

    discovery.refresh_if_due().await;
    assert_eq!(snapshot_ids(&filter), ["a", "b"]);

    discovery.refresh_if_due().await;
    assert_eq!(
        snapshot_ids(&filter),
        ["a", "b"],
        "a failed refresh keeps the last known list"
    );

    discovery.refresh_if_due().await;
    assert_eq!(
        snapshot_ids(&filter),
        ["a"],
        "models the upstream stops reporting are dropped"
    );
}

#[tokio::test]
async fn a_failing_upstream_is_retried_without_refreshing_healthy_ones() {
    let healthy = upstream(openai_list(&json!([{"id": "a"}]))).await;
    let failing = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(503))
        .mount(&failing)
        .await;
    let filter = build_with(
        "upstreams: [{cluster: healthy}, {cluster: failing}]",
        &clusters(&[("healthy", &healthy), ("failing", &failing)]),
        "{}",
    );
    let discovery = filter.discovery();
    let requests = async |server: &MockServer| server.received_requests().await.expect("recorded").len();

    discovery.refresh_if_due().await;
    assert_eq!((requests(&healthy).await, requests(&failing).await), (1, 1));

    discovery.age_snapshot(Duration::from_secs(6));
    discovery.refresh_if_due().await;
    assert_eq!(
        (requests(&healthy).await, requests(&failing).await),
        (1, 2),
        "only the failed upstream is retried early"
    );
    assert_eq!(snapshot_ids(&filter), ["a"]);

    discovery.age_snapshot(Duration::from_secs(60));
    discovery.refresh_if_due().await;
    assert_eq!(
        (requests(&healthy).await, requests(&failing).await),
        (2, 3),
        "the healthy upstream refreshes at its interval"
    );
}

#[tokio::test]
async fn stale_snapshot_is_served_while_refreshing_in_background() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_list(&json!([{"id": "old"}]))))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openai_list(&json!([{"id": "new"}]))))
        .mount(&server)
        .await;
    let filter = refresh_always(build_with(
        "upstreams: [{cluster: u}]",
        &clusters(&[("u", &server)]),
        "{}",
    ));

    assert_eq!(list_ids(&filter).await, ["old"], "the first request fetches inline");
    assert_eq!(
        list_ids(&filter).await,
        ["old"],
        "a due snapshot is still served while the refresh runs"
    );

    for _ in 0..200 {
        if snapshot_ids(&filter) == ["new"] {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the background refresh never replaced the snapshot");
}

/// Answer successive `GET /v1/models` requests with `responses`, in order.
async fn upstream_sequence(responses: Vec<ResponseTemplate>) -> MockServer {
    let server = MockServer::start().await;
    for response in responses {
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(response)
            .up_to_n_times(1)
            .mount(&server)
            .await;
    }
    server
}

/// IDs in the current discovered snapshot, without triggering a refresh.
fn snapshot_ids(filter: &ModelCatalogFilter) -> Vec<String> {
    let snapshot = filter.discovery().current().expect("snapshot");
    let catalog = snapshot.catalog.as_deref().expect("catalog");
    listed_ids(&TerminalResponse::new(200).with_body(catalog.list_body(&filter.overlay, None)))
}
