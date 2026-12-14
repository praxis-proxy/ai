// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Static site/capability descriptor model for gateway-to-gateway routing.
//!
//! Defines the local routing records consumed by the `intelligent_route`
//! filter. Records are validated at parse time and read immutably
//! during request handling.
//!
//! This module defines the data model only. Scoring and route
//! extraction logic live in the `intelligent_route` sibling module.

use std::{collections::HashSet, sync::Arc};

use praxis_ai_apis::hash::{self, Sha256};
use praxis_filter::{
    CredentialReference, CredentialRequirement, CredentialStrategy, FilterError, RouteDecision, RouteDecisionError,
};
use serde::Deserialize;

use super::metadata::{CandidateCredential, STRATEGY_APIKEY, STRATEGY_BEARER_TOKEN};

/// Maximum number of route candidates.
const MAX_CANDIDATES: usize = 1024;

/// Router name the candidates' decisions carry.
pub(crate) const INTELLIGENT_ROUTE: &str = "intelligent_route";

/// Maximum length for identifier strings.
const MAX_NAME_LEN: usize = 256;

/// Header prefixes reserved for internal gateway/protocol metadata.
pub(crate) const RESERVED_HEADER_PREFIXES: &[&str] = &["x-praxis-", "x-mcp-"];

// -----------------------------------------------------------------------------
// CapabilityKind
// -----------------------------------------------------------------------------

/// Capability kind for descriptor matching.
///
/// Categorises what a route candidate offers. The route filter
/// uses this to decide which request metadata can match a candidate.
///
/// `InferenceModel` is matched by the model request header.
/// `McpTool` is matched by `mcp.method`=`tools/call` + `mcp.name`
/// metadata, which takes precedence over the model header.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CapabilityKind {
    /// OpenAI-compatible inference model.
    InferenceModel,

    /// MCP tool, matched by `mcp.method`=`tools/call` + `mcp.name` metadata.
    McpTool,
}

// -----------------------------------------------------------------------------
// AdmissionState
// -----------------------------------------------------------------------------

/// Producer-assigned admission state for a routing candidate.
///
/// Controls whether a candidate accepts new sessions, existing
/// sessions only, or is excluded from routing entirely.  Unknown
/// values from the overlay are rejected so hot reload retains the
/// last-known-good snapshot.
///
/// [`NewAndExisting`]: AdmissionState::NewAndExisting
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum AdmissionState {
    /// Accepts both new and existing sessions.
    #[default]
    NewAndExisting,

    /// Accepts only existing sessions (bound via session affinity).
    ExistingOnly,

    /// Excluded from routing entirely.
    Excluded,
}

impl AdmissionState {
    /// Short string for metadata output.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::NewAndExisting => "new_and_existing",
            Self::ExistingOnly => "existing_only",
            Self::Excluded => "none",
        }
    }

    /// Parse an admission state from an overlay string.
    ///
    /// Returns an error on unknown values so the overlay is rejected
    /// and hot reload retains the last-known-good snapshot.
    pub(crate) fn from_overlay_str(s: &str) -> Result<Self, String> {
        match s {
            "new_and_existing" => Ok(Self::NewAndExisting),
            "existing_only" => Ok(Self::ExistingOnly),
            "none" => Ok(Self::Excluded),
            other => Err(format!("unknown admission_state: {other}")),
        }
    }
}

impl CapabilityKind {
    /// Short string for diagnostics and route metadata.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::InferenceModel => "inference_model",
            Self::McpTool => "mcp_tool",
        }
    }

    /// Parse a kind string from a routing overlay document.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the kind string is not recognised.
    pub(crate) fn from_overlay_str(s: &str) -> Result<Self, FilterError> {
        match s {
            "inference_model" => Ok(Self::InferenceModel),
            "mcp_tool" => Ok(Self::McpTool),
            other => Err(format!("routing: unknown candidate kind: {other}").into()),
        }
    }
}

// -----------------------------------------------------------------------------
// CandidateConfig (serde)
// -----------------------------------------------------------------------------

/// A single route candidate as written in YAML config.
///
/// ```yaml
/// candidates:
///   - kind: inference_model
///     name: llama-3.1-8b
///     site: site-b
///     cluster: grid-site-b
///   - kind: mcp_tool
///     name: weather-lookup
///     site: site-c
///     cluster: grid-site-c
/// ```
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CandidateConfig {
    /// Cluster name to select when this candidate is chosen.
    pub cluster: String,

    /// Optional final-hop credential reference.
    #[serde(default)]
    pub credential: Option<CandidateCredential>,

    /// Whether this candidate is fresh (default: `true`).
    #[serde(default = "default_fresh")]
    pub fresh: bool,

    /// Capability kind.
    pub kind: CapabilityKind,

    /// Capability name (model name, tool name, or agent name).
    pub name: String,

    /// Site that owns this capability.
    pub site: String,

    /// Optional weight for an overlay using `selection_policy.mode: weightedRandom`.
    /// Inline static candidates cannot use traffic weights.
    #[serde(default)]
    pub traffic_weight: Option<u32>,
}

/// Default freshness state for candidates.
fn default_fresh() -> bool {
    true
}

// -----------------------------------------------------------------------------
// RouteCandidate (validated)
// -----------------------------------------------------------------------------

/// A validated route candidate ready for runtime matching.
///
/// Created by [`validate_candidates`] from raw config entries.
/// All string fields are bounded and non-blank.  Overlay-specific
/// fields (`admission_state`, `rank`, `selection_group`, `selection_tier`,
/// `stable_id`)
/// are populated by [`enrich_from_overlay`] after validation.
///
/// [`enrich_from_overlay`]: super::overlay::enrich_from_overlay
#[derive(Debug)]
pub(crate) struct RouteCandidate {
    /// Producer-assigned admission state.
    pub admission_state: AdmissionState,

    /// Cluster name to select.
    pub cluster: Arc<str>,

    /// Optional final-hop credential reference.
    pub credential: Option<CandidateCredential>,

    /// The decision published when this candidate is selected.
    pub decision: RouteDecision,

    /// Whether this candidate is fresh. Preserved from overlay/static config;
    /// the configuration producer owns freshness ordering.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "preserved from overlay/static config; producer owns freshness ordering"
        )
    )]
    pub fresh: bool,

    /// Capability kind.
    pub kind: CapabilityKind,

    /// Capability name.
    pub name: Arc<str>,

    /// Producer-assigned rank within the overlay (lower is better).
    pub rank: Option<u32>,

    /// Producer-assigned priority group (lower is preferred).
    pub selection_group: Option<u32>,

    /// Explicit positive traffic weight for weighted selection.
    pub traffic_weight: Option<u32>,

    /// Producer-assigned locality tier (e.g. `"same_region"`).
    pub selection_tier: Option<Arc<str>>,

    /// Site that owns this capability.
    pub site: Arc<str>,

    /// Deterministic identifier for session affinity binding.
    pub stable_id: Arc<str>,

    /// Complete provider routing profile from a trusted, versioned overlay.
    pub provider_profile: Option<ProviderProfile>,
}

/// API dialect for a trusted provider route profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ProviderApiFormat {
    /// OpenAI Chat Completions-compatible provider.
    OpenAiChat,
    /// Anthropic Messages provider.
    Messages,
}

impl ProviderApiFormat {
    /// Return the stable external metadata spelling.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiChat => "openai-chat",
            Self::Messages => "messages",
        }
    }
}

/// Fields that must be selected and validated as one provider route profile.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ProviderProfile {
    /// Provider request dialect.
    pub api_format: ProviderApiFormat,
    /// Provider request path.
    pub path: Arc<str>,
    /// Provider target model name.
    pub target_model: Arc<str>,
}

// -----------------------------------------------------------------------------
// Validation
// -----------------------------------------------------------------------------

/// Build a deterministic stable ID from candidate identity fields.
///
/// Used as a fallback when the overlay does not provide an
/// explicit `stable_id`.
pub(crate) fn default_stable_id(kind: CapabilityKind, name: &str, site: &str, cluster: &str) -> Arc<str> {
    let readable = format!("{}/{}/{}/{}", kind.as_str(), name, site, cluster);
    if readable.len() <= 256 && readable.parse::<http::HeaderValue>().is_ok() {
        return Arc::from(readable);
    }

    let mut digest = Sha256::new();
    for field in [kind.as_str(), name, site, cluster] {
        digest.update(&field.len().to_be_bytes());
        digest.update(field.as_bytes());
    }
    Arc::from(format!("sha256:{}", hash::hex(&digest.finish())))
}

/// Validate and build the candidate list from raw config entries.
///
/// # Errors
///
/// Returns [`FilterError`] if:
/// - the static or legacy candidate list is empty or exceeds [`MAX_CANDIDATES`]
/// - any name/site/cluster field is blank or oversized
/// - duplicate (kind, name, site, cluster) tuples exist
pub(crate) fn validate_candidates(raw: Vec<CandidateConfig>) -> Result<Vec<RouteCandidate>, FilterError> {
    validate_candidates_with_empty(raw, false)
}

/// Validate candidates from the versioned routing-overlay contract, where an
/// empty list is an authoritative no-route revision.
pub(crate) fn validate_overlay_candidates(raw: Vec<CandidateConfig>) -> Result<Vec<RouteCandidate>, FilterError> {
    validate_candidates_with_empty(raw, true)
}

/// Apply the shared candidate invariants with an explicit empty-list policy.
#[expect(clippy::too_many_lines, reason = "candidate validation is one cohesive pass")]
fn validate_candidates_with_empty(
    raw: Vec<CandidateConfig>,
    allow_empty: bool,
) -> Result<Vec<RouteCandidate>, FilterError> {
    if raw.is_empty() && !allow_empty {
        return Err("routing: candidates list must not be empty".into());
    }
    if raw.len() > MAX_CANDIDATES {
        return Err(format!("routing: candidates exceeds maximum of {MAX_CANDIDATES}").into());
    }

    let mut candidates = Vec::with_capacity(raw.len());
    let mut seen: HashSet<(CapabilityKind, String, String, String)> = HashSet::with_capacity(raw.len());

    for (i, c) in raw.into_iter().enumerate() {
        validate_name(&format!("candidates[{i}].name"), &c.name)?;
        validate_name(&format!("candidates[{i}].site"), &c.site)?;
        validate_name(&format!("candidates[{i}].cluster"), &c.cluster)?;
        let requirement = credential_requirement(&format!("routing: candidates[{i}]"), c.credential.as_ref())?;

        if !seen.insert((c.kind, c.name.clone(), c.site.clone(), c.cluster.clone())) {
            return Err(format!(
                "routing: duplicate candidate '{}/{}/{}:{}'",
                c.kind.as_str(),
                c.name,
                c.site,
                c.cluster
            )
            .into());
        }

        let stable_id = default_stable_id(c.kind, &c.name, &c.site, &c.cluster);
        let decision = RouteDecision::new(INTELLIGENT_ROUTE, &c.cluster, &stable_id, requirement)
            .map_err(|error| FilterError::from(format!("routing: candidates[{i}]: {error}")))?;
        candidates.push(RouteCandidate {
            admission_state: AdmissionState::default(),
            cluster: Arc::from(c.cluster.as_str()),
            credential: c.credential,
            decision,
            fresh: c.fresh,
            kind: c.kind,
            name: Arc::from(c.name.as_str()),
            rank: None,
            selection_group: None,
            traffic_weight: c.traffic_weight,
            selection_tier: None,
            site: Arc::from(c.site.as_str()),
            stable_id,
            provider_profile: None,
        });
    }

    Ok(candidates)
}

/// The typed form of a configured credential reference.
///
/// `owner` starts every error, so it names the entry being loaded.
///
/// # Errors
///
/// Returns [`FilterError`] if the strategy is unsupported or a `secretRef`
/// field is not a name Kubernetes accepts.
pub(crate) fn credential_requirement(
    owner: &str,
    credential: Option<&CandidateCredential>,
) -> Result<CredentialRequirement, FilterError> {
    let Some(credential) = credential else {
        return Ok(CredentialRequirement::NotRequired);
    };
    let strategy = match credential.strategy.as_str() {
        STRATEGY_APIKEY => CredentialStrategy::ApiKey,
        STRATEGY_BEARER_TOKEN => CredentialStrategy::Bearer,
        _ => return Err(format!("{owner}.credential.strategy is unsupported").into()),
    };
    let secret = &credential.secret_ref;
    let reference =
        CredentialReference::kubernetes_secret(&secret.name, &secret.namespace, &secret.key).map_err(|error| {
            let field = match error {
                RouteDecisionError::InvalidField { field } => format!(".{field}"),
                _ => String::new(),
            };
            FilterError::from(format!(
                "{owner}.credential.secretRef{field} is not a name Kubernetes accepts"
            ))
        })?;
    Ok(CredentialRequirement::Required { reference, strategy })
}

/// Validate the promoted model header name.
///
/// Rejects blank, unparseable, or reserved-prefix header names.
pub(crate) fn validate_model_header(raw: &str) -> Result<http::header::HeaderName, FilterError> {
    if raw.trim().is_empty() {
        return Err("routing: model_header must not be empty".into());
    }
    let header: http::header::HeaderName = raw
        .parse()
        .map_err(|e| -> FilterError { format!("routing: invalid model_header: {e}").into() })?;
    if RESERVED_HEADER_PREFIXES.iter().any(|p| header.as_str().starts_with(p)) {
        return Err("routing: model_header must not use a reserved internal header prefix".into());
    }
    Ok(header)
}

/// Validate a local site identifier.
pub(crate) fn validate_local_site(value: &str) -> Result<(), FilterError> {
    validate_name("local_site", value)
}

/// Validate a bounded, non-blank identifier.
pub(crate) fn validate_name(field: &str, value: &str) -> Result<(), FilterError> {
    if value.trim().is_empty() || value.len() > MAX_NAME_LEN {
        return Err(format!("routing: {field} must be 1-{MAX_NAME_LEN} non-blank characters").into());
    }
    Ok(())
}

/// A decision for `candidate` in `cluster` that needs no credential.
#[cfg(test)]
#[expect(clippy::expect_used, reason = "tests pass valid names")]
pub(crate) fn uncredentialed_decision(cluster: &str, candidate: &str) -> RouteDecision {
    RouteDecision::new(
        INTELLIGENT_ROUTE,
        cluster,
        candidate,
        CredentialRequirement::NotRequired,
    )
    .expect("test names are valid")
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
    use super::*;
    use crate::routing::metadata::{CredentialRef, STRATEGY_APIKEY, STRATEGY_BEARER_TOKEN};

    // -------------------------------------------------------------------------
    // Valid Configs
    // -------------------------------------------------------------------------

    #[test]
    fn valid_minimal_inference_candidate() {
        let candidates =
            validate_candidates(vec![candidate("inference_model", "llama", "site-a", "gateway-a")]).unwrap();
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].kind, CapabilityKind::InferenceModel);
        assert_eq!(&*candidates[0].name, "llama");
        assert_eq!(&*candidates[0].site, "site-a");
        assert_eq!(&*candidates[0].cluster, "gateway-a");
        assert!(candidates[0].fresh);
    }

    #[test]
    fn multiple_candidates_accepted() {
        let candidates = validate_candidates(vec![
            candidate("inference_model", "llama", "site-a", "c1"),
            candidate("inference_model", "granite", "site-b", "c2"),
        ])
        .unwrap();
        assert_eq!(candidates.len(), 2);
    }

    #[test]
    fn fresh_defaults_to_true() {
        let candidates = validate_candidates(vec![candidate("inference_model", "m", "s", "c")]).unwrap();
        assert!(candidates[0].fresh);
    }

    #[test]
    fn stale_candidate_preserved() {
        let mut c = candidate("inference_model", "m", "s", "c");
        c.fresh = false;
        let candidates = validate_candidates(vec![c]).unwrap();
        assert!(!candidates[0].fresh);
    }

    // -------------------------------------------------------------------------
    // Rejections
    // -------------------------------------------------------------------------

    #[test]
    fn empty_candidates_rejected() {
        let err = validate_candidates(vec![]).expect_err("should fail");
        assert!(err.to_string().contains("must not be empty"), "{err}");
    }

    #[test]
    fn blank_name_rejected() {
        let err = validate_candidates(vec![candidate("inference_model", "", "s", "c")]).expect_err("should fail");
        assert!(err.to_string().contains("name must be"), "{err}");
    }

    #[test]
    fn whitespace_name_rejected() {
        let err = validate_candidates(vec![candidate("inference_model", "   ", "s", "c")]).expect_err("should fail");
        assert!(err.to_string().contains("name must be"), "{err}");
    }

    #[test]
    fn blank_site_rejected() {
        let err = validate_candidates(vec![candidate("inference_model", "m", "", "c")]).expect_err("should fail");
        assert!(err.to_string().contains("site must be"), "{err}");
    }

    #[test]
    fn blank_cluster_rejected() {
        let err = validate_candidates(vec![candidate("inference_model", "m", "s", "")]).expect_err("should fail");
        assert!(err.to_string().contains("cluster must be"), "{err}");
    }

    #[test]
    fn oversized_name_rejected() {
        let long = "a".repeat(MAX_NAME_LEN + 1);
        let err = validate_candidates(vec![candidate("inference_model", &long, "s", "c")]).expect_err("should fail");
        assert!(err.to_string().contains("name must be"), "{err}");
    }

    #[test]
    fn oversized_site_rejected() {
        let long = "a".repeat(MAX_NAME_LEN + 1);
        let err = validate_candidates(vec![candidate("inference_model", "m", &long, "c")]).expect_err("should fail");
        assert!(err.to_string().contains("site must be"), "{err}");
    }

    #[test]
    fn oversized_cluster_rejected() {
        let long = "a".repeat(MAX_NAME_LEN + 1);
        let err = validate_candidates(vec![candidate("inference_model", "m", "s", &long)]).expect_err("should fail");
        assert!(err.to_string().contains("cluster must be"), "{err}");
    }

    #[test]
    fn duplicate_candidate_rejected() {
        let err = validate_candidates(vec![
            candidate("inference_model", "llama", "site-a", "c1"),
            candidate("inference_model", "llama", "site-a", "c1"),
        ])
        .expect_err("should fail");
        assert!(err.to_string().contains("duplicate candidate"), "{err}");
    }

    #[test]
    fn same_name_same_site_different_cluster_not_duplicate() {
        let result = validate_candidates(vec![
            candidate("inference_model", "llama", "site-a", "c1"),
            candidate("inference_model", "llama", "site-a", "c2"),
        ]);
        assert!(
            result.is_ok(),
            "same model on same site with different clusters is not a duplicate"
        );
    }

    #[test]
    fn same_name_different_site_not_duplicate() {
        let result = validate_candidates(vec![
            candidate("inference_model", "llama", "site-a", "c1"),
            candidate("inference_model", "llama", "site-b", "c2"),
        ]);
        assert!(result.is_ok());
    }

    #[test]
    fn oversized_default_stable_id_is_bounded_header_value() {
        let field = "a".repeat(MAX_NAME_LEN);
        let stable_id = default_stable_id(CapabilityKind::InferenceModel, &field, &field, &field);

        assert!(stable_id.starts_with("sha256:"));
        assert!(stable_id.len() <= 256);
        assert!(stable_id.parse::<http::HeaderValue>().is_ok());
    }

    #[test]
    fn hashed_default_stable_id_preserves_field_boundaries() {
        let padding = "a".repeat(MAX_NAME_LEN);
        let first = default_stable_id(CapabilityKind::InferenceModel, &padding, "b/c", "d");
        let second = default_stable_id(CapabilityKind::InferenceModel, &padding, "b", "c/d");

        assert_ne!(first, second);
    }

    #[test]
    fn unknown_capability_kind_rejected() {
        let yaml = "- kind: unknown_thing\n  name: x\n  site: s\n  cluster: c";
        let err: Result<Vec<CandidateConfig>, _> = serde_yaml::from_str(yaml);
        assert!(err.is_err(), "unknown capability kind should be rejected by serde");
    }

    #[test]
    fn mcp_tool_candidate_valid() {
        let candidates = validate_candidates(vec![candidate("mcp_tool", "weather", "site-b", "gateway-b")]).unwrap();
        assert_eq!(candidates[0].kind, CapabilityKind::McpTool, "mcp_tool should parse");
        assert_eq!(&*candidates[0].name, "weather");
    }

    #[test]
    fn unsupported_capability_kind_rejected() {
        let yaml = "- kind: unsupported_kind\n  name: x\n  site: s\n  cluster: c";
        let err: Result<Vec<CandidateConfig>, _> = serde_yaml::from_str(yaml);
        assert!(err.is_err(), "unsupported capability kind is not supported");
    }

    #[test]
    fn mcp_and_inference_candidates_can_coexist() {
        let candidates = validate_candidates(vec![
            candidate("inference_model", "llama", "site-a", "c1"),
            candidate("mcp_tool", "weather", "site-b", "c2"),
        ])
        .unwrap();
        assert_eq!(candidates.len(), 2, "inference and mcp candidates can coexist");
    }

    #[test]
    fn deny_unknown_fields_on_candidate() {
        let yaml = "- kind: inference_model\n  name: x\n  site: s\n  cluster: c\n  extra: bad";
        let err: Result<Vec<CandidateConfig>, _> = serde_yaml::from_str(yaml);
        assert!(err.is_err(), "unknown fields should be rejected");
    }

    // -------------------------------------------------------------------------
    // Credential Reference Validation
    // -------------------------------------------------------------------------

    #[test]
    fn supported_credential_strategies_accepted() {
        for strategy in [STRATEGY_BEARER_TOKEN, STRATEGY_APIKEY] {
            let mut entry = candidate("inference_model", "llama", "site-a", "c1");
            entry.credential = Some(CandidateCredential {
                strategy: strategy.to_owned(),
                secret_ref: CredentialRef {
                    name: "provider-token".to_owned(),
                    namespace: "grid-system".to_owned(),
                    key: "token".to_owned(),
                },
            });
            validate_candidates(vec![entry]).unwrap_or_else(|err| panic!("{strategy} credential must validate: {err}"));
        }
    }

    #[test]
    fn unsupported_credential_strategy_rejected() {
        let mut entry = candidate("inference_model", "llama", "site-a", "c1");
        entry.credential = Some(CandidateCredential {
            strategy: "oauth2".to_owned(),
            secret_ref: CredentialRef {
                name: "provider-token".to_owned(),
                namespace: "grid-system".to_owned(),
                key: "token".to_owned(),
            },
        });
        let err = validate_candidates(vec![entry]).expect_err("oauth2 credential must be rejected");
        assert!(
            err.to_string().contains("credential.strategy is unsupported"),
            "unsupported strategy must report the unsupported error: {err}"
        );
    }

    #[test]
    fn credential_secret_ref_fields_must_be_valid_names() {
        for field_value in ["", &"x".repeat(MAX_NAME_LEN + 1)] {
            for field in ["name", "namespace", "key"] {
                let mut secret_ref = CredentialRef {
                    name: "provider-token".to_owned(),
                    namespace: "grid-system".to_owned(),
                    key: "token".to_owned(),
                };
                match field {
                    "name" => secret_ref.name = field_value.to_owned(),
                    "namespace" => secret_ref.namespace = field_value.to_owned(),
                    _ => secret_ref.key = field_value.to_owned(),
                }
                let mut entry = candidate("inference_model", "llama", "site-a", "c1");
                entry.credential = Some(CandidateCredential {
                    strategy: STRATEGY_APIKEY.to_owned(),
                    secret_ref,
                });
                let err = validate_candidates(vec![entry]).expect_err("invalid secretRef field must be rejected");
                assert!(
                    err.to_string().contains(&format!("credential.secretRef.{field}")),
                    "error must name the invalid field {field}: {err}"
                );
            }
        }
    }

    #[test]
    fn credential_secret_ref_must_be_a_kubernetes_name() {
        for (name, namespace, key, field) in [
            ("OpenAI_Provider", "grid-system", "token", "name"),
            ("provider-token", "grid.system", "token", "namespace"),
            ("provider-token", "grid-system", "..token", "key"),
        ] {
            let mut entry = candidate("inference_model", "llama", "site-a", "c1");
            entry.credential = Some(CandidateCredential {
                strategy: STRATEGY_BEARER_TOKEN.to_owned(),
                secret_ref: CredentialRef {
                    name: name.to_owned(),
                    namespace: namespace.to_owned(),
                    key: key.to_owned(),
                },
            });
            let error = validate_candidates(vec![entry]).expect_err("Kubernetes would refuse the name");
            assert_eq!(
                error.to_string(),
                format!("routing: candidates[0].credential.secretRef.{field} is not a name Kubernetes accepts")
            );
        }
    }

    // -------------------------------------------------------------------------
    // Model Header Validation
    // -------------------------------------------------------------------------

    #[test]
    fn valid_model_header() {
        assert!(validate_model_header("X-Model").is_ok());
    }

    #[test]
    fn blank_model_header_rejected() {
        let err = validate_model_header("").expect_err("should fail");
        assert!(err.to_string().contains("must not be empty"), "{err}");
    }

    #[test]
    fn reserved_prefix_model_header_rejected() {
        let err = validate_model_header("x-praxis-model").expect_err("should fail");
        assert!(err.to_string().contains("reserved"), "{err}");
    }

    // -------------------------------------------------------------------------
    // Local Site Validation
    // -------------------------------------------------------------------------

    #[test]
    fn valid_local_site() {
        assert!(validate_local_site("site-a").is_ok());
    }

    #[test]
    fn blank_local_site_rejected() {
        let err = validate_local_site("").expect_err("should fail");
        assert!(err.to_string().contains("local_site must be"), "{err}");
    }

    // -------------------------------------------------------------------------
    // Test Utilities
    // -------------------------------------------------------------------------

    fn candidate(kind_str: &str, name: &str, site: &str, cluster: &str) -> CandidateConfig {
        let kind: CapabilityKind = serde_yaml::from_str(&format!("\"{kind_str}\"")).unwrap();
        CandidateConfig {
            cluster: cluster.to_owned(),
            credential: None,
            fresh: true,
            kind,
            name: name.to_owned(),
            site: site.to_owned(),
            traffic_weight: None,
        }
    }
}
