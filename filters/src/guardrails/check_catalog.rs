// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Guardrail check catalog, per-request check selection, and shared guardrail
//! status and error-response helpers for `ai_guardrails`.

use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use bytes::Bytes;
use praxis_core::{config::InsecureOptions, subrequest::SubRequestClient};
use praxis_filter::{FilterAction, FilterError, FilterPipeline, HttpFilterContext, Rejection};

use super::{
    config::{AiGuardrailsConfig, CatalogCheckConfig, CatalogProviderConfig, PhaseConfig, ProviderType, SelectionMode},
    http_checks::{
        ResponseScreening, build_error_json, is_chat_completions_request, replace_body_with_error_json,
        request_asks_for_structured_json,
    },
    providers::{GuardPhase, nemo},
    selection::GuardrailSelection,
};

/// One configured guardrail provider paired with its outbound filter chain and
/// default timeout.
pub(super) struct ConfiguredProvider {
    /// `NeMo` provider client (shares TLS config, rotating token, and HTTP client
    /// across all checks that reference this provider).
    pub provider: nemo::NemoProvider,
    /// Outbound filter chain that runs on every call to this provider.
    pub outbound: Arc<FilterPipeline>,
    /// Default timeout for calls to this provider when a check does not set one.
    pub default_timeout: Duration,
}

/// One guardrail check defined in the catalog.
pub(super) enum CatalogCheck {
    /// Ready to run using a provider from [`CheckCatalog::providers`].
    Enabled {
        /// Position of the provider in [`CheckCatalog::providers`].
        provider_index: usize,
        /// Optional `NeMo` `config_ids` that override the provider's default list.
        config_ids: Option<Vec<String>>,
        /// Which stages (request, response, tool results) this check runs on.
        phase: PhaseConfig,
        /// Optional timeout that overrides the provider's default timeout.
        timeout: Option<Duration>,
    },
    /// Marked unavailable in config; selecting this check rejects the request
    /// with `403 guardrail_unavailable`.
    Unavailable,
}

/// Holds all configured guardrail providers and checks, and decides which
/// checks run for each incoming request.
///
/// Both single-provider configs (`SelectionMode::Static`) and multi-check
/// catalogs (`SelectionMode::Dynamic`) use this same representation.
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independently enabled guardrail stages across catalog checks"
)]
pub(super) struct CheckCatalog {
    /// Whether checks are fixed at startup (`Static`) or chosen per request (`Dynamic`).
    pub selection_mode: SelectionMode,
    /// Configured providers in table order.
    pub providers: Vec<ConfiguredProvider>,
    /// Configured checks in the exact order they appear in YAML.
    pub checks: Vec<CatalogCheck>,
    /// Maps a check ID to its position in `checks`.
    pub check_index: HashMap<String, usize>,
    /// True if at least one enabled check runs on incoming requests.
    pub any_request_phase: bool,
    /// True if at least one enabled check runs on model responses.
    pub any_response_phase: bool,
    /// True if at least one enabled check runs on local tool results.
    pub any_tool_results_phase: bool,
}

/// Which stages are enabled across the checks selected for one request.
#[cfg_attr(
    feature = "openai-responses",
    expect(
        clippy::struct_excessive_bools,
        reason = "request, response, and tool-result stages are independently enabled"
    )
)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct EnabledPhases {
    /// At least one selected check screens the request body.
    pub request: bool,
    /// At least one selected check screens the response body.
    pub response: bool,
    /// At least one selected check screens local tool results.
    #[cfg(feature = "openai-responses")]
    pub tool_results: bool,
}

/// Result of choosing which catalog checks apply to a single request.
pub(super) enum SelectedChecks {
    /// Run these check positions in order (may be empty if no checks apply).
    Selected(Vec<usize>),
    /// Reject the request immediately (for example, missing selection or unavailable check).
    Rejected(Rejection),
}

/// Per-request check plan saved in `ctx.filter_state` so later request and
/// response hooks reuse the already-validated list of checks.
#[derive(Debug, Clone)]
pub(super) struct RequestCheckPlan {
    /// Sorted positions into [`CheckCatalog::checks`] (runs in YAML declaration order).
    pub check_indices: Vec<usize>,
    /// True if at least one selected check needs to screen the response body.
    pub screens_response: bool,
    /// How the response should be screened (stored here because `ctx.insert_filter_state`
    /// keeps one value per filter).
    pub response_mode: ResponseScreening,
}

/// One enabled check paired with its provider, ready to execute.
#[derive(Clone, Copy)]
pub(super) struct CheckToRun<'a> {
    /// Provider that executes this check.
    pub provider: &'a ConfiguredProvider,
    /// Optional `NeMo` `config_ids` override for this check.
    pub config_ids: Option<&'a [String]>,
    /// Optional timeout override for this check.
    pub timeout: Option<Duration>,
}

/// Built provider list and name-to-position lookup table.
struct BuiltProviders {
    /// Configured providers in table order.
    providers: Vec<ConfiguredProvider>,
    /// Maps each provider name from YAML to its position in `providers`.
    indices: HashMap<String, usize>,
}

/// Built check list and summary of which stages are enabled anywhere in the catalog.
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independently enabled guardrail stages across catalog checks"
)]
struct BuiltChecks {
    /// Checks in YAML declaration order.
    checks: Vec<CatalogCheck>,
    /// Maps each check ID to its position in `checks`.
    check_index: HashMap<String, usize>,
    /// True if any enabled check screens requests.
    any_request_phase: bool,
    /// True if any enabled check screens responses.
    any_response_phase: bool,
    /// True if any enabled check screens local tool results.
    any_tool_results_phase: bool,
}

impl CheckCatalog {
    /// Build a check catalog from config, creating one outbound filter chain per
    /// named provider so each provider is validated independently and shares its
    /// TLS and token settings across all checks that use it.
    pub(super) fn build<F>(
        config: AiGuardrailsConfig,
        bind_chain: F,
        client: &SubRequestClient,
    ) -> Result<Self, FilterError>
    where
        F: FnMut(&praxis_core::config::ChainRef) -> Result<Arc<FilterPipeline>, FilterError>,
    {
        let built_providers = build_providers(config.providers, &config.default_outbound_chain, bind_chain, client)?;
        let built_checks = build_checks(config.checks, &built_providers.indices)?;

        Ok(Self {
            selection_mode: config.selection_mode,
            providers: built_providers.providers,
            checks: built_checks.checks,
            check_index: built_checks.check_index,
            any_request_phase: built_checks.any_request_phase,
            any_response_phase: built_checks.any_response_phase,
            any_tool_results_phase: built_checks.any_tool_results_phase,
        })
    }

    /// Pass each provider's outbound filter chain to `visitor` during startup validation.
    pub(super) fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        for provider in &mut self.providers {
            if let Some(pipeline) = Arc::get_mut(&mut provider.outbound) {
                visitor(pipeline);
            } else {
                debug_assert!(false, "outbound pipeline must be uniquely owned during configuration");
            }
        }
    }

    /// Return all file paths referenced by every provider's outbound chain and TLS/token config.
    pub(super) fn referenced_files(&self) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for provider in &self.providers {
            files.extend(provider.outbound.referenced_files());
            files.extend(provider.provider.referenced_files().iter().cloned());
        }
        files
    }

    /// Apply insecure-mode overrides to every provider's outbound filter chain.
    pub(super) fn apply_insecure_options(&self, options: &InsecureOptions) {
        for provider in &self.providers {
            provider.outbound.apply_insecure_options(options);
        }
    }

    /// Look up every check ID in `selection` and return their positions sorted
    /// in YAML declaration order, rejecting unknown or unavailable checks.
    pub(super) fn match_selection(&self, selection: &GuardrailSelection) -> Result<Vec<usize>, Rejection> {
        let mut indices = Vec::with_capacity(selection.len());
        for id in selection.check_ids() {
            let Some(&idx) = self.check_index.get(id) else {
                tracing::warn!(check_id = %id, "ai_guardrails: selected guardrail check is not in catalog");
                return Err(guardrail_unavailable_rejection());
            };
            match self.checks.get(idx) {
                Some(CatalogCheck::Enabled { .. }) => indices.push(idx),
                Some(CatalogCheck::Unavailable) | None => {
                    tracing::warn!(check_id = %id, "ai_guardrails: selected guardrail check is marked unavailable");
                    return Err(guardrail_unavailable_rejection());
                },
            }
        }
        indices.sort_unstable();
        Ok(indices)
    }

    /// Decide which checks should run for this request.
    ///
    /// In `Static` mode this always selects the single configured check (if any
    /// stage is enabled). In `Dynamic` mode it reads [`GuardrailSelection`] from
    /// request extensions and fails closed if the selection is missing or names
    /// an unknown/unavailable check.
    pub(super) fn select_checks_for_request(
        &self,
        ctx: &mut HttpFilterContext<'_>,
    ) -> Result<SelectedChecks, FilterError> {
        match self.selection_mode {
            SelectionMode::Static => {
                if !self.any_request_phase && !self.any_response_phase && !self.any_tool_results_phase {
                    return Ok(SelectedChecks::Selected(Vec::new()));
                }
                Ok(SelectedChecks::Selected(vec![0]))
            },
            SelectionMode::Dynamic => {
                let Some(selection) = ctx.extensions.get::<GuardrailSelection>() else {
                    tracing::error!("ai_guardrails: catalog mode requires GuardrailSelection extension (fail closed)");
                    record_guardrail_status(ctx, "error")?;
                    return Ok(SelectedChecks::Rejected(json_error_rejection(
                        500,
                        "Guardrail selection state is missing",
                        "guardrail_error",
                        "selection_missing",
                    )));
                };

                match self.match_selection(selection) {
                    Ok(indices) => Ok(SelectedChecks::Selected(indices)),
                    Err(rejection) => {
                        record_guardrail_status(ctx, "guardrail_unavailable")?;
                        Ok(SelectedChecks::Rejected(rejection))
                    },
                }
            },
        }
    }

    /// Return which stages are enabled by at least one check in `check_indices`.
    pub(super) fn enabled_phases_for(&self, check_indices: &[usize]) -> EnabledPhases {
        let mut phases = EnabledPhases::default();
        for &idx in check_indices {
            if let Some(CatalogCheck::Enabled { phase, .. }) = self.checks.get(idx) {
                phases.request |= phase.request;
                phases.response |= phase.response;
                #[cfg(feature = "openai-responses")]
                {
                    phases.tool_results |= phase.tool_results;
                }
            }
        }
        phases
    }

    /// Look up check `idx` if it is enabled and runs in the stage matched by `phase_matches`.
    pub(super) fn check_for_phase(
        &self,
        idx: usize,
        phase_matches: fn(&PhaseConfig) -> bool,
    ) -> Result<Option<CheckToRun<'_>>, FilterError> {
        let Some(CatalogCheck::Enabled {
            provider_index,
            config_ids,
            phase,
            timeout,
        }) = self.checks.get(idx)
        else {
            return Ok(None);
        };
        if !phase_matches(phase) {
            return Ok(None);
        }
        let Some(provider) = self.providers.get(*provider_index) else {
            return Err("ai_guardrails: catalog provider index out of bounds".into());
        };
        Ok(Some(CheckToRun {
            provider,
            config_ids: config_ids.as_deref(),
            timeout: *timeout,
        }))
    }
}

/// Build each named provider from config along with its outbound filter chain.
fn build_providers<F>(
    raw_providers: BTreeMap<String, CatalogProviderConfig>,
    default_outbound_chain: &praxis_core::config::ChainRef,
    mut bind_chain: F,
    client: &SubRequestClient,
) -> Result<BuiltProviders, FilterError>
where
    F: FnMut(&praxis_core::config::ChainRef) -> Result<Arc<FilterPipeline>, FilterError>,
{
    let mut providers = Vec::with_capacity(raw_providers.len());
    let mut indices = HashMap::with_capacity(raw_providers.len());

    for (name, provider_cfg) in raw_providers {
        let chain_ref = provider_cfg.outbound_chain.as_ref().unwrap_or(default_outbound_chain);
        let outbound = bind_chain(chain_ref)?;
        let (provider, default_timeout) = match provider_cfg.provider_type {
            ProviderType::Nemo => {
                let provider = nemo::NemoProvider::from_config(&provider_cfg.config, client.clone())?;
                let timeout = provider.callout_timeout();
                (provider, timeout)
            },
        };
        let idx = providers.len();
        providers.push(ConfiguredProvider {
            provider,
            outbound,
            default_timeout,
        });
        indices.insert(name, idx);
    }

    Ok(BuiltProviders { providers, indices })
}

/// Build all catalog checks in YAML order and record which stages are enabled.
fn build_checks(
    raw_checks: Vec<CatalogCheckConfig>,
    provider_indices: &HashMap<String, usize>,
) -> Result<BuiltChecks, FilterError> {
    let mut checks = Vec::with_capacity(raw_checks.len());
    let mut check_index = HashMap::with_capacity(raw_checks.len());
    let mut any_request_phase = false;
    let mut any_response_phase = false;
    let mut any_tool_results_phase = false;

    for check in raw_checks {
        let idx = checks.len();
        let id = check.id.clone();
        let built = build_single_check(check, provider_indices)?;
        if let CatalogCheck::Enabled { phase, .. } = &built {
            any_request_phase |= phase.request;
            any_response_phase |= phase.response;
            any_tool_results_phase |= phase.tool_results;
        }
        check_index.insert(id, idx);
        checks.push(built);
    }

    Ok(BuiltChecks {
        checks,
        check_index,
        any_request_phase,
        any_response_phase,
        any_tool_results_phase,
    })
}

/// Convert one raw YAML check entry into a [`CatalogCheck`].
fn build_single_check(
    check: CatalogCheckConfig,
    provider_indices: &HashMap<String, usize>,
) -> Result<CatalogCheck, FilterError> {
    if check.unavailable {
        return Ok(CatalogCheck::Unavailable);
    }
    let provider_ref = check
        .provider_ref
        .as_deref()
        .ok_or_else(|| -> FilterError { format!("ai_guardrails: check '{}' missing provider_ref", check.id).into() })?;
    let &provider_index = provider_indices.get(provider_ref).ok_or_else(|| -> FilterError {
        format!(
            "ai_guardrails: check '{}' references unknown provider '{provider_ref}'",
            check.id
        )
        .into()
    })?;
    let phase = check.phase.unwrap_or_default();
    #[cfg(not(feature = "openai-responses"))]
    if phase.tool_results {
        return Err("ai_guardrails: phase.tool_results requires the openai-responses feature".into());
    }
    Ok(CatalogCheck::Enabled {
        provider_index,
        config_ids: check.config_ids,
        phase,
        timeout: check.timeout_ms.map(Duration::from_millis),
    })
}

/// Record the guardrail outcome (`passed`, `blocked`, `redacted`, `error`, etc.)
/// in `ctx.filter_results` for routing and logging.
pub(super) fn record_guardrail_status(
    ctx: &mut HttpFilterContext<'_>,
    status: &'static str,
) -> Result<(), FilterError> {
    ctx.filter_results
        .entry("ai_guardrails")
        .or_default()
        .set("status", status)?;
    Ok(())
}

/// Build an OpenAI-style JSON error rejection with `Content-Type: application/json`.
pub(super) fn json_error_rejection(status: u16, message: &str, error_type: &str, code: &str) -> Rejection {
    Rejection::status(status)
        .with_header("content-type", "application/json")
        .with_body(build_error_json(message, error_type, code))
}

/// Return a `403 guardrail_unavailable` rejection when a selected check does not
/// exist or is marked unavailable.
pub(super) fn guardrail_unavailable_rejection() -> Rejection {
    json_error_rejection(
        403,
        "Selected guardrails are unavailable",
        "guardrail_unavailable",
        "guardrail_unavailable",
    )
}

/// Return a `422` rejection when guardrails are requested for an unsupported API operation.
pub(super) fn unsupported_operation_rejection() -> Rejection {
    json_error_rejection(
        422,
        "Guardrails are not supported for this API operation",
        "unsupported_operation",
        "unsupported_guardrail_operation",
    )
}

/// Save an empty check plan in filter state so later hooks skip response screening.
pub(super) fn mark_no_checks_selected(ctx: &mut HttpFilterContext<'_>, mode: SelectionMode) {
    if mode == SelectionMode::Dynamic {
        ctx.insert_filter_state(RequestCheckPlan {
            check_indices: Vec::new(),
            screens_response: false,
            response_mode: ResponseScreening::Skip,
        });
    }
}

/// Save the chosen checks and response-screening mode for later hooks to read.
pub(super) fn save_request_check_plan(
    ctx: &mut HttpFilterContext<'_>,
    check_indices: &[usize],
    has_response_check: bool,
    non_empty_body: Option<&Bytes>,
) {
    let response_mode = match (has_response_check, non_empty_body) {
        (true, Some(bytes)) if !is_chat_completions_request(ctx) && request_asks_for_structured_json(bytes) => {
            ResponseScreening::ScreenStructured
        },
        (true, Some(_)) => ResponseScreening::Screen,
        _ => ResponseScreening::Skip,
    };
    ctx.insert_filter_state(RequestCheckPlan {
        check_indices: check_indices.to_vec(),
        screens_response: has_response_check && non_empty_body.is_some(),
        response_mode,
    });
}

/// Record the final status (`passed` or `redacted`) once all checks in a phase finish.
pub(super) fn record_final_phase_status(
    ctx: &mut HttpFilterContext<'_>,
    phase: GuardPhase,
    any_redacted: bool,
) -> Result<FilterAction, FilterError> {
    let status = if any_redacted { "redacted" } else { "passed" };
    record_guardrail_status(ctx, status)?;
    tracing::debug!(verdict = status, phase = phase.label(), "ai_guardrails: verdict");
    Ok(FilterAction::Continue)
}

/// Replace the response body with an `evaluation_failed` JSON error and continue forwarding.
pub(super) fn replace_response_with_error(body: &mut Option<Bytes>, message: &str) -> FilterAction {
    replace_body_with_error_json(body, message, "guardrail_error", "evaluation_failed");
    FilterAction::Continue
}

/// Enforce a `Block` verdict: reject requests with HTTP 403, or replace response bodies
/// with a `content_blocked` JSON error.
pub(super) fn apply_block_decision(
    body: &mut Option<Bytes>,
    reason: String,
    phase: GuardPhase,
    status: &str,
) -> FilterAction {
    let phase_label = phase.label();
    match phase {
        GuardPhase::Request => {
            tracing::warn!(verdict = status, phase = phase_label, %reason, "ai_guardrails: verdict");
            FilterAction::Reject(Rejection::status(403).with_body(reason))
        },
        GuardPhase::Response => {
            tracing::warn!(
                verdict = status,
                phase = phase_label,
                %reason,
                "ai_guardrails: verdict - replacing body"
            );
            replace_body_with_error_json(
                body,
                &format!("Response blocked by guardrails: {reason}"),
                "guardrail_violation",
                "content_blocked",
            );
            FilterAction::Continue
        },
    }
}
