// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Deserialized YAML configuration for the model catalog filter.

use std::collections::HashSet;

use praxis_core::config::ChainRef;
use praxis_filter::FilterError;
use serde::Deserialize;

/// Default path requested from each upstream cluster.
const DEFAULT_UPSTREAM_PATH: &str = "/v1/models";

/// Default seconds between upstream model list refreshes.
const DEFAULT_REFRESH_INTERVAL_SECS: u64 = 60;

/// Longest accepted refresh interval: one day.
const MAX_REFRESH_INTERVAL_SECS: u64 = 86_400;

/// YAML config for the `model_catalog` filter.
///
/// ```yaml
/// filter: model_catalog
/// default_visibility: public     # public | authenticated
/// refresh_interval_secs: 60      # default
/// unconfigured_models: show      # show | hide
/// outbound_chain: model_discovery
/// upstreams:
///   - cluster: openai
///   - cluster: anthropic
///   - cluster: tenant-vllm
///     path: /v1/models           # default
///     user_credential:
///       slot: tenant_vllm
///       authority: vllm.tenant.svc:8000
/// models:
///   - id: gpt-4o
///     aliases: [gpt4o]
///   - id: llama-70b
///     upstream_id: meta-llama/Llama-3.1-70B-Instruct
///     visible_to:
///       subjects: [alice]
///       roles: [ml-eng]
///       teams: [research]
/// ```
// `deny_unknown_fields` is inert next to `try_from`, which parses the raw
// shape instead; it stays because the generated filter docs find the config
// struct by it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, try_from = "RawModelCatalogConfig")]
pub(super) struct ModelCatalogConfig {
    /// Who may see entries that have no `visible_to` rule.
    #[serde(default)]
    pub default_visibility: DefaultVisibility,

    /// Top-level clusters whose model lists decide which models exist. When
    /// set, `models` entries only overlay IDs, aliases, and visibility.
    #[serde(default)]
    pub upstreams: Vec<UpstreamConfig>,

    /// Filter chain every model list request runs through, for example
    /// `credential_injection` keyed by cluster. Defaults to an empty chain.
    #[serde(default = "default_outbound_chain")]
    pub outbound_chain: ChainRef,

    /// Seconds a shared upstream model list is served before it is eligible
    /// for refresh, from 1 to 86400. The first catalog request after the
    /// interval starts one background refresh and is still answered from the
    /// previous snapshot.
    #[serde(default = "default_refresh_interval_secs")]
    pub refresh_interval_secs: u64,

    /// Whether upstream models without a `models` entry are listed.
    #[serde(default)]
    pub unconfigured_models: UnconfiguredModels,

    /// Catalog entries. IDs should be the client-facing model IDs that
    /// inference routing accepts. Required when `upstreams` is empty.
    #[serde(default)]
    pub models: Vec<ModelEntryConfig>,
}

/// Raw YAML shape, converted after checking the refresh interval invariant.
///
/// `refresh_interval_secs: 0` is accepted here and rejected in
/// [`ModelCatalogConfig::try_from`] only when a discovered catalog would be
/// created from it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawModelCatalogConfig {
    /// Who may see entries that have no `visible_to` rule.
    #[serde(default)]
    default_visibility: DefaultVisibility,

    /// Top-level clusters whose model lists decide which models exist. When
    /// set, `models` entries only overlay IDs, aliases, and visibility.
    #[serde(default)]
    upstreams: Vec<UpstreamConfig>,

    /// Filter chain every model list request runs through, for example
    /// `credential_injection` keyed by cluster. Defaults to an empty chain.
    #[serde(default = "default_outbound_chain")]
    outbound_chain: ChainRef,

    /// Seconds a shared upstream model list is served before it is eligible
    /// for refresh, from 1 to 86400. The first catalog request after the
    /// interval starts one background refresh and is still answered from the
    /// previous snapshot.
    #[serde(default = "default_refresh_interval_secs")]
    refresh_interval_secs: u64,

    /// Whether upstream models without a `models` entry are listed.
    #[serde(default)]
    unconfigured_models: UnconfiguredModels,

    /// Catalog entries. IDs should be the client-facing model IDs that
    /// inference routing accepts. Required when `upstreams` is empty.
    #[serde(default)]
    models: Vec<ModelEntryConfig>,
}

impl TryFrom<RawModelCatalogConfig> for ModelCatalogConfig {
    type Error = String;

    fn try_from(raw: RawModelCatalogConfig) -> Result<Self, Self::Error> {
        // No upstream means nothing ever refreshes, so a static catalog keeps
        // accepting any value; discovery needs an interval it can schedule.
        if !raw.upstreams.is_empty() && !(1..=MAX_REFRESH_INTERVAL_SECS).contains(&raw.refresh_interval_secs) {
            return Err(format!(
                "refresh_interval_secs must be between 1 and {MAX_REFRESH_INTERVAL_SECS} when upstreams are configured"
            ));
        }
        Ok(Self {
            default_visibility: raw.default_visibility,
            upstreams: raw.upstreams,
            outbound_chain: raw.outbound_chain,
            refresh_interval_secs: raw.refresh_interval_secs,
            unconfigured_models: raw.unconfigured_models,
            models: raw.models,
        })
    }
}

/// One top-level cluster that serves an OpenAI- or Anthropic-shaped model list.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct UpstreamConfig {
    /// Top-level cluster the model list request is staged at.
    pub cluster: String,

    /// Path of the cluster's model list endpoint.
    #[serde(default = "default_upstream_path")]
    pub path: String,

    /// Send the caller's credential from this `callout_credentials` slot.
    /// The list is then fetched per request and never shared between callers.
    #[serde(default)]
    pub user_credential: Option<UserCredentialConfig>,
}

/// Caller credential sent with a per-request model list fetch.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct UserCredentialConfig {
    /// `callout_credentials` slot holding the complete header value.
    pub slot: String,

    /// `host:port` the cluster resolves to. The credential is dropped when the
    /// request is sent anywhere else.
    pub authority: String,

    /// Header that carries the credential.
    #[serde(default = "default_credential_header")]
    pub header: String,
}

/// Listing policy for upstream models that have no `models` entry.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum UnconfiguredModels {
    /// List them with `default_visibility` and the upstream's provider.
    #[default]
    Show,
    /// List only models that have an entry.
    Hide,
}

/// One model advertised by the catalog.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ModelEntryConfig {
    /// Client-facing model ID.
    pub id: String,

    /// ID the upstream reports for this model. Defaults to `id`. Only used
    /// with `upstreams`; the upstream ID itself is not listed.
    #[serde(default)]
    pub upstream_id: Option<String>,

    /// Additional IDs listed as their own objects with the same visibility.
    #[serde(default)]
    pub aliases: Vec<String>,

    /// Restrict visibility to matching principals. Absent uses
    /// `default_visibility`.
    #[serde(default)]
    pub visible_to: Option<VisibleToConfig>,
}

/// Principals allowed to see an entry. A caller matching any list sees it.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct VisibleToConfig {
    /// Authenticated subject IDs.
    #[serde(default)]
    pub subjects: Vec<String>,

    /// Authenticated roles.
    #[serde(default)]
    pub roles: Vec<String>,

    /// Authenticated teams.
    #[serde(default)]
    pub teams: Vec<String>,
}

impl ModelEntryConfig {
    /// ID matched against upstream model lists.
    pub(super) fn upstream_id(&self) -> &str {
        self.upstream_id.as_deref().unwrap_or(&self.id)
    }
}

impl VisibleToConfig {
    /// Whether no principal could ever match this rule.
    fn is_empty(&self) -> bool {
        self.subjects.is_empty() && self.roles.is_empty() && self.teams.is_empty()
    }
}

/// Visibility of entries without a `visible_to` rule.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum DefaultVisibility {
    /// Visible to every caller.
    #[default]
    Public,
    /// Visible only to callers with an authenticated identity.
    Authenticated,
}

/// Validate config at construction time.
pub(super) fn validate_config(cfg: &ModelCatalogConfig) -> Result<(), FilterError> {
    if cfg.upstreams.is_empty() {
        if cfg.models.is_empty() {
            return Err("model_catalog: models must not be empty when no upstreams are configured".into());
        }
        if let Some(entry) = cfg.models.iter().find(|entry| entry.upstream_id.is_some()) {
            return Err(format!("model_catalog: upstream_id for '{}' requires upstreams", entry.id).into());
        }
    } else {
        validate_upstreams(cfg)?;
    }
    validate_entries(&cfg.models)
}

/// Validate every entry and reject IDs claimed twice.
fn validate_entries(entries: &[ModelEntryConfig]) -> Result<(), FilterError> {
    let mut seen = HashSet::new();
    let mut upstream_ids = HashSet::new();
    for entry in entries {
        validate_entry(entry, &mut seen)?;
        if let Some(upstream_id) = &entry.upstream_id {
            validate_id(upstream_id)?;
        }
        if !upstream_ids.insert(entry.upstream_id()) {
            return Err(format!(
                "model_catalog: upstream id '{}' is claimed by more than one entry; use aliases instead",
                entry.upstream_id()
            )
            .into());
        }
    }
    Ok(())
}

/// Validate discovery settings and each upstream endpoint.
fn validate_upstreams(cfg: &ModelCatalogConfig) -> Result<(), FilterError> {
    if cfg.unconfigured_models == UnconfiguredModels::Hide && cfg.models.is_empty() {
        return Err("model_catalog: unconfigured_models: hide requires at least one models entry".into());
    }
    let mut names = HashSet::new();
    for upstream in &cfg.upstreams {
        if !names.insert(upstream.cluster.as_str()) {
            return Err(format!("model_catalog: duplicate upstream cluster '{}'", upstream.cluster).into());
        }
        validate_upstream(upstream)?;
    }
    Ok(())
}

/// Validate one upstream's settings.
fn validate_upstream(upstream: &UpstreamConfig) -> Result<(), FilterError> {
    if upstream.cluster.is_empty() {
        return Err("model_catalog: upstream cluster names must not be empty".into());
    }
    validate_path(upstream)?;
    if let Some(credential) = &upstream.user_credential {
        if credential.slot.is_empty() {
            return Err(format!(
                "model_catalog: user_credential slot for upstream '{}' must not be empty",
                upstream.cluster
            )
            .into());
        }
        http::HeaderName::try_from(credential.header.as_str()).map_err(|error| -> FilterError {
            format!(
                "model_catalog: user_credential header for upstream '{}' is invalid: {error}",
                upstream.cluster
            )
            .into()
        })?;
    }
    Ok(())
}

/// Require an origin-form path, with an optional query, that parses as a URI.
fn validate_path(upstream: &UpstreamConfig) -> Result<(), FilterError> {
    if !upstream.path.starts_with('/') {
        return Err(format!(
            "model_catalog: path for upstream '{}' must start with '/'",
            upstream.cluster
        )
        .into());
    }
    upstream
        .path
        .parse::<http::uri::PathAndQuery>()
        .map(drop)
        .map_err(|error| {
            format!(
                "model_catalog: path for upstream '{}' is invalid: {error}",
                upstream.cluster
            )
            .into()
        })
}

/// Validate one entry, recording its IDs in `seen` to reject duplicates.
fn validate_entry<'a>(entry: &'a ModelEntryConfig, seen: &mut HashSet<&'a str>) -> Result<(), FilterError> {
    for id in std::iter::once(&entry.id).chain(&entry.aliases) {
        validate_id(id)?;
        if !seen.insert(id.as_str()) {
            return Err(format!("model_catalog: duplicate model id '{id}'").into());
        }
    }
    if entry.visible_to.as_ref().is_some_and(VisibleToConfig::is_empty) {
        return Err(format!(
            "model_catalog: visible_to for '{}' must list at least one subject, role, or team",
            entry.id
        )
        .into());
    }
    Ok(())
}

/// Reject IDs that cannot round-trip through `/v1/models/{id}`.
pub(super) fn validate_id(id: &str) -> Result<(), FilterError> {
    if id.is_empty() {
        return Err("model_catalog: model ids must not be empty".into());
    }
    if id
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || c == '?' || c == '#')
    {
        return Err(format!("model_catalog: model id '{id}' contains a character that cannot appear in a path").into());
    }
    Ok(())
}

/// Serde default for `path`.
fn default_upstream_path() -> String {
    DEFAULT_UPSTREAM_PATH.to_owned()
}

/// Serde default for `user_credential.header`.
fn default_credential_header() -> String {
    http::header::AUTHORIZATION.as_str().to_owned()
}

/// Serde default for `outbound_chain`: an empty inline chain.
fn default_outbound_chain() -> ChainRef {
    ChainRef::Inline {
        name: "model_catalog_outbound".to_owned(),
        filters: Vec::new(),
    }
}

/// Serde default for `refresh_interval_secs`.
fn default_refresh_interval_secs() -> u64 {
    DEFAULT_REFRESH_INTERVAL_SECS
}
