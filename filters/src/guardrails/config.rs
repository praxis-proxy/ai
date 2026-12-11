// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Deserialized YAML configuration types for the AI guardrails filter.

use std::collections::{BTreeMap, HashSet};

use praxis_core::config::ChainRef;
use serde::{Deserialize, Deserializer, de};

/// Maximum request or response body size buffered for guardrail evaluation (1 MiB).
pub(super) const DEFAULT_MAX_BODY_BYTES: usize = 1_048_576;

/// How checks in [`AiGuardrailsConfig::checks`] are selected per request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelectionMode {
    /// Single-provider YAML normalized into a 1-provider, 1-check catalog:
    /// always evaluates check `0` without requiring [`GuardrailSelection`].
    ///
    /// [`GuardrailSelection`]: super::GuardrailSelection
    Static,
    /// Explicit catalog YAML: evaluates the checks named in
    /// [`GuardrailSelection`], failing closed (`500`) if the extension is
    /// absent.
    ///
    /// [`GuardrailSelection`]: super::GuardrailSelection
    Dynamic,
}

/// Normalized YAML config for the `ai_guardrails` filter.
///
/// Accepts two mutually exclusive YAML input shapes and normalizes both into
/// a single catalog representation:
///
/// 1. **Single-provider YAML** (existing schema, normalized to a 1-provider / 1-check catalog with
///    [`SelectionMode::Static`]):
/// ```yaml
/// filter: ai_guardrails
/// outbound_chain: nemo-outbound # optional; defaults to an empty chain
/// provider:
///   type: nemo
///   endpoint: "https://nemo.default.svc:8443/v1/checks"
///   guardrails:
///     config_ids: ["your-config"]
///   timeout_ms: 5000
/// phase:
///   request: true
///   response: false
///   tool_results: false
/// ```
///
/// 2. **Catalog YAML** (per-request check selection via [`GuardrailSelection`] with [`SelectionMode::Dynamic`]):
/// ```yaml
/// filter: ai_guardrails
/// outbound_chain: default-outbound # optional default for providers
/// providers:
///   nemo-default:
///     type: nemo
///     outbound_chain: nemo-outbound # optional per-provider override
///     endpoint: "https://nemo.nemo-infra.svc:8443/v1/checks"
///     tls:
///       ca_file: /var/run/secrets/nemo/service-ca.crt
///     token_file: /var/run/secrets/nemo/token
///     timeout_ms: 5000
/// checks:
///   - id: "check-input-pii"
///     provider_ref: "nemo-default"
///     config_ids: ["pii-v1"]
///     phase:
///       request: true
///       response: false
///   - id: "check-unavailable"
///     unavailable: true
/// ```
///
/// [`GuardrailSelection`]: super::GuardrailSelection
#[derive(Debug)]
pub(crate) struct AiGuardrailsConfig {
    /// Default outbound filter chain inherited by providers without an explicit
    /// `outbound_chain`.
    pub default_outbound_chain: ChainRef,
    /// Named provider definitions sharing peer TLS, rotating tokens, and bound
    /// outbound chains across checks that reference the same provider.
    pub providers: BTreeMap<String, CatalogProviderConfig>,
    /// Ordered guardrail checks evaluated in forward declaration order.
    pub checks: Vec<CatalogCheckConfig>,
    /// Whether check selection is static (normalized single-provider YAML) or
    /// dynamic (`GuardrailSelection` request extension).
    pub selection_mode: SelectionMode,
}

/// Raw wire deserialization shape preserving strict `deny_unknown_fields`
/// diagnostics across both single-provider and catalog modes.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UnparsedAiGuardrailsConfig {
    /// Optional top-level outbound chain.
    #[serde(default = "default_outbound_chain")]
    outbound_chain: ChainRef,

    /// Single-provider mode provider config.
    #[serde(default)]
    provider: Option<ProviderConfig>,

    /// Single-provider mode phase config.
    #[serde(default)]
    phase: Option<PhaseConfig>,

    /// Catalog mode named providers.
    #[serde(default)]
    providers: Option<BTreeMap<String, CatalogProviderConfig>>,

    /// Catalog mode ordered checks.
    #[serde(default)]
    checks: Option<Vec<CatalogCheckConfig>>,
}

impl<'de> Deserialize<'de> for AiGuardrailsConfig {
    #[expect(
        clippy::too_many_lines,
        reason = "normalizes both legacy single-provider and catalog YAML shapes"
    )]
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let unparsed = UnparsedAiGuardrailsConfig::deserialize(deserializer)?;
        let has_single = unparsed.provider.is_some();
        let has_catalog = unparsed.providers.is_some() || unparsed.checks.is_some();

        if has_single && has_catalog {
            return Err(de::Error::custom(
                "cannot combine 'provider' with catalog fields ('providers', 'checks')",
            ));
        }

        if let Some(provider) = unparsed.provider {
            let mut providers = BTreeMap::new();
            providers.insert(
                "default".to_owned(),
                CatalogProviderConfig {
                    provider_type: provider.provider_type,
                    outbound_chain: None,
                    config: provider.config,
                },
            );
            let checks = vec![CatalogCheckConfig {
                id: "default".to_owned(),
                unavailable: false,
                provider_ref: Some("default".to_owned()),
                config_ids: None,
                phase: Some(unparsed.phase.unwrap_or_default()),
                timeout_ms: None,
            }];
            return Ok(Self {
                default_outbound_chain: unparsed.outbound_chain,
                providers,
                checks,
                selection_mode: SelectionMode::Static,
            });
        }

        if has_catalog {
            if unparsed.phase.is_some() {
                return Err(de::Error::custom(
                    "top-level 'phase' is not allowed in catalog mode; configure 'phase' per check",
                ));
            }
            let Some(checks) = unparsed.checks else {
                return Err(de::Error::custom("'checks' is required when 'providers' is set"));
            };
            let providers = unparsed.providers.unwrap_or_default();
            validate_catalog_config(&providers, &checks).map_err(de::Error::custom)?;
            return Ok(Self {
                default_outbound_chain: unparsed.outbound_chain,
                providers,
                checks,
                selection_mode: SelectionMode::Dynamic,
            });
        }

        Err(de::Error::custom(
            "missing required field 'provider' (single-provider mode) or 'checks' (catalog mode)",
        ))
    }
}

/// Validate catalog-mode provider names, check IDs, references, and field exclusivity.
#[expect(
    clippy::too_many_lines,
    reason = "enforces all startup catalog errors with field-specific reasons"
)]
fn validate_catalog_config(
    providers: &BTreeMap<String, CatalogProviderConfig>,
    checks: &[CatalogCheckConfig],
) -> Result<(), String> {
    for name in providers.keys() {
        if name.trim().is_empty() {
            return Err("provider name in 'providers' must not be empty".to_owned());
        }
    }

    let mut seen_ids = HashSet::with_capacity(checks.len());
    for check in checks {
        if check.id.trim().is_empty() {
            return Err("check 'id' must not be empty".to_owned());
        }
        if !seen_ids.insert(check.id.as_str()) {
            return Err(format!("duplicate check id '{}'", check.id));
        }

        if check.unavailable {
            if check.provider_ref.is_some()
                || check.config_ids.is_some()
                || check.phase.is_some()
                || check.timeout_ms.is_some()
            {
                return Err(format!(
                    "unavailable check '{}' must not specify 'provider_ref', 'config_ids', 'phase', or 'timeout_ms'",
                    check.id
                ));
            }
            continue;
        }

        let Some(provider_ref) = check.provider_ref.as_deref() else {
            return Err(format!(
                "check '{}' must specify 'provider_ref' or 'unavailable: true'",
                check.id
            ));
        };
        if !providers.contains_key(provider_ref) {
            return Err(format!(
                "check '{}' references unknown provider '{provider_ref}'",
                check.id
            ));
        }
        if check.config_ids.as_ref().is_some_and(Vec::is_empty) {
            return Err(format!(
                "check '{}' 'config_ids' must not be empty; omit 'config_ids' to inherit the provider default",
                check.id
            ));
        }
        if check.timeout_ms == Some(0) {
            return Err(format!("check '{}' 'timeout_ms' must be greater than zero", check.id));
        }
        let phase = check.phase.clone().unwrap_or_default();
        if !phase.request && !phase.response && !phase.tool_results {
            return Err(format!(
                "check '{}' must enable at least one phase (request, response, or tool_results)",
                check.id
            ));
        }
    }

    Ok(())
}

/// Default `outbound_chain` when the field is omitted: an empty inline chain.
pub(in crate::guardrails) fn default_outbound_chain() -> ChainRef {
    ChainRef::Inline {
        name: "ai_guardrails_outbound".to_owned(),
        filters: Vec::new(),
    }
}

/// Supported external guardrail provider types.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ProviderType {
    /// NVIDIA `NeMo` Guardrails via `/v1/checks`.
    Nemo,
}

/// Provider type selector and opaque provider-specific configuration.
///
/// The `type` field selects the provider. All remaining fields are
/// captured via `#[serde(flatten)]` and passed to the provider's
/// own `from_config` for parsing and validation.
#[derive(Debug, Deserialize)]
pub(crate) struct ProviderConfig {
    /// Provider type selector.
    #[serde(rename = "type")]
    pub provider_type: ProviderType,

    /// Provider-specific fields (parsed by each provider's `from_config`).
    #[serde(flatten)]
    pub config: serde_yaml::Value,
}

/// Named provider definition in catalog mode.
#[derive(Debug, Deserialize)]
pub(crate) struct CatalogProviderConfig {
    /// Provider type selector.
    #[serde(rename = "type")]
    pub provider_type: ProviderType,

    /// Optional per-provider outbound chain overriding the top-level default.
    #[serde(default)]
    pub outbound_chain: Option<ChainRef>,

    /// Provider-specific fields (parsed by each provider's `from_config`).
    #[serde(flatten)]
    pub config: serde_yaml::Value,
}

/// Single ordered check entry in catalog mode.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CatalogCheckConfig {
    /// Unique check identifier (e.g. SHA-256 `CheckID` from `ai-gateway-controller`).
    pub id: String,

    /// Marks a known check as closed/unavailable. Selecting this ID fails closed
    /// with `403 guardrail_unavailable` before dialing any model or provider.
    #[serde(default)]
    pub unavailable: bool,

    /// Reference to a key in `providers:`. Required unless `unavailable: true`.
    #[serde(default)]
    pub provider_ref: Option<String>,

    /// Optional `NeMo` `config_ids` override for this check.
    #[serde(default)]
    pub config_ids: Option<Vec<String>>,

    /// Phases evaluated by this check. Defaults to `request: true, response: false`.
    #[serde(default)]
    pub phase: Option<PhaseConfig>,

    /// Optional per-check callout timeout override in milliseconds.
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

/// Controls which phases the filter (or catalog check) evaluates.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "request, response, and tool-result checks are independently selectable phases"
)]
pub(crate) struct PhaseConfig {
    /// Evaluate client requests before forwarding to the upstream.
    #[serde(default = "default_true")]
    pub request: bool,

    /// Evaluate upstream responses before forwarding to the client.
    #[serde(default)]
    pub response: bool,

    /// Evaluate newly produced local Responses tool results before the next
    /// inference round. Intended for placement inside an IRR step after its
    /// local dispatchers and before `openai_agentic_loop`.
    #[serde(default)]
    pub tool_results: bool,
}

impl Default for PhaseConfig {
    fn default() -> Self {
        Self {
            request: true,
            response: false,
            tool_results: false,
        }
    }
}

/// Returns `true` for serde default fields.
fn default_true() -> bool {
    true
}
