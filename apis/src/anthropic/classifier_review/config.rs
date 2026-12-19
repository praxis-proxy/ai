// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Configuration for the `anthropic_classifier_review` filter.

use std::num::{NonZeroU64, NonZeroUsize};

use praxis_core::config::ChainRef;
use praxis_filter::FilterError;
use serde::Deserialize;

/// Registered filter name.
pub(super) const FILTER_NAME: &str = "anthropic_classifier_review";

/// Default classifier callout timeout.
///
/// Claude Code 2.1.332 gives its own classifier model requests 60 seconds per
/// attempt. A timeout denies the turn's calls, so the default matches the
/// client rather than cutting a slower classifier model short.
const DEFAULT_TIMEOUT_MS: NonZeroU64 = match NonZeroU64::new(60_000) {
    Some(value) => value,
    // The default is non-zero, so this arm is unreachable.
    None => NonZeroU64::MIN,
};

/// Default bound on a buffered response, one SSE event, and the accumulated
/// tool-call input of one response.
///
/// Matches the 16 MiB event and body bounds of
/// `openai_chat_completions_to_anthropic` and the MCP SSE transport.
const DEFAULT_MAX_BODY_BYTES: NonZeroUsize = match NonZeroUsize::new(16 * 1024 * 1024) {
    Some(value) => value,
    // The default is non-zero, so this arm is unreachable.
    None => NonZeroUsize::MIN,
};

/// Default bound on the serialized classifier prompt.
///
/// Claude Code 2.1.332 budgets `classifier_context` alone to 256,000 bytes
/// and withholds it above 1,040,000 bytes, so 1 MiB holds the largest context
/// the client sends; the user text and tool calls share what remains.
const DEFAULT_MAX_CLASSIFIER_INPUT_BYTES: NonZeroUsize = match NonZeroUsize::new(1024 * 1024) {
    Some(value) => value,
    // The default is non-zero, so this arm is unreachable.
    None => NonZeroUsize::MIN,
};

/// Default bound on the classifier's buffered response.
///
/// Matches the 1 MiB bound on the other model-backed callouts, Responses
/// compaction and the `NeMo` guardrails provider.
const DEFAULT_MAX_CLASSIFIER_RESPONSE_BYTES: NonZeroUsize = match NonZeroUsize::new(1024 * 1024) {
    Some(value) => value,
    // The default is non-zero, so this arm is unreachable.
    None => NonZeroUsize::MIN,
};

// -----------------------------------------------------------------------------
// Raw Config
// -----------------------------------------------------------------------------

/// Raw YAML config, deserialized then validated.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ClassifierReviewConfig {
    /// Top-level cluster serving the classifier backend.
    pub cluster: String,

    /// Classifier backend and its settings, selected by `type`.
    pub backend: BackendConfig,

    /// Inline filter chain or named chain applied to each classifier request.
    /// Use credential injection here for operator authentication.
    #[serde(default = "default_outbound_chain")]
    pub outbound_chain: ChainRef,

    /// Classifier callout timeout in milliseconds, greater than 0. Defaults to
    /// 60000.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: NonZeroU64,

    /// What the client is told when the classifier gives no usable answer.
    #[serde(default)]
    pub on_failure: ReviewFailure,

    /// Size bound, greater than 0, with three outcomes. A buffered JSON
    /// response larger than this is forwarded unchanged, without
    /// `safeguard_results`. A streamed response whose tool-call input adds up
    /// to more gets `input_too_long` verdicts without a classifier call. A
    /// stream with a larger single event, or whose tool-call ids alone exceed
    /// it, ends with an Anthropic `error` event. Defaults to 16 MiB.
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: NonZeroUsize,

    /// Bound on the serialized classifier request, greater than 0. Recent user
    /// text fills what the context, tool definitions, and calls leave; a
    /// review whose context, definitions, and calls exceed it is reported to
    /// the client as `input_too_long` without a callout. Defaults to 1 MiB.
    #[serde(default = "default_max_classifier_input_bytes")]
    pub max_classifier_input_bytes: NonZeroUsize,

    /// Bound on the classifier's response body, greater than 0. A larger
    /// response counts as a classifier failure. Defaults to 1 MiB.
    #[serde(default = "default_max_classifier_response_bytes")]
    pub max_classifier_response_bytes: NonZeroUsize,
}

/// Classifier backend, selected by `type`.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum BackendConfig {
    /// `NeMo` Guardrails `IORails` `/v1/checks`, running its `tool_call` rails.
    Nemo(NemoBackendConfig),
}

/// Settings for the `nemo` backend.
///
/// The judging policy lives in the `NeMo` Guardrails configuration as
/// `tool_call` rails, not in Praxis.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NemoBackendConfig {
    /// Absolute request path on the classifier cluster, without a query or
    /// fragment. Defaults to `/v1/checks`.
    #[serde(default = "default_nemo_path")]
    pub path: String,

    /// Value of the request's `model` field, which `/v1/checks` requires but a
    /// tool check does not use. Defaults to `""`.
    #[serde(default)]
    pub model: String,

    /// `NeMo` Guardrails configuration IDs to run. When omitted, the service
    /// uses its default configuration. The configuration must define
    /// `tool_call` rails; otherwise `NeMo` refuses the check and the review
    /// follows `on_failure`.
    #[serde(default)]
    pub config_ids: Option<Vec<String>>,
}

/// Classifier failure policy.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(super) enum ReviewFailure {
    /// Report that the review does not run for this session (`unsupported`).
    /// Claude Code stops asking for the review for the rest of the session.
    #[default]
    Unsupported,

    /// Report each call as `unavailable` with reason `error`. Claude Code
    /// refuses those calls and asks for the review again on the next turn.
    Unavailable,
}

/// Default `NeMo` Guardrails check endpoint on the cluster.
fn default_nemo_path() -> String {
    "/v1/checks".to_owned()
}

/// Serde default for [`ClassifierReviewConfig::timeout_ms`].
const fn default_timeout_ms() -> NonZeroU64 {
    DEFAULT_TIMEOUT_MS
}

/// Serde default for [`ClassifierReviewConfig::max_body_bytes`].
const fn default_max_body_bytes() -> NonZeroUsize {
    DEFAULT_MAX_BODY_BYTES
}

/// Serde default for [`ClassifierReviewConfig::max_classifier_input_bytes`].
const fn default_max_classifier_input_bytes() -> NonZeroUsize {
    DEFAULT_MAX_CLASSIFIER_INPUT_BYTES
}

/// Serde default for [`ClassifierReviewConfig::max_classifier_response_bytes`].
const fn default_max_classifier_response_bytes() -> NonZeroUsize {
    DEFAULT_MAX_CLASSIFIER_RESPONSE_BYTES
}

/// Run the cluster callout even when no outbound filters are configured.
fn default_outbound_chain() -> ChainRef {
    ChainRef::Inline {
        name: "anthropic_classifier_review_outbound".to_owned(),
        filters: Vec::new(),
    }
}

// -----------------------------------------------------------------------------
// Validated Config
// -----------------------------------------------------------------------------

/// Validated configuration.
#[derive(Debug)]
pub(super) struct ValidatedConfig {
    /// Origin-form path on the classifier cluster.
    pub path: http::Uri,
    /// Validated backend settings.
    pub backend: Backend,
    /// Callout timeout.
    pub timeout: std::time::Duration,
    /// Failure policy.
    pub on_failure: ReviewFailure,
    /// Response, event, and tool-input bound.
    pub max_body_bytes: usize,
    /// Classifier request bound.
    pub max_classifier_input_bytes: usize,
    /// Classifier response bound.
    pub max_classifier_response_bytes: usize,
}

/// Validated backend settings.
#[derive(Debug)]
pub(super) enum Backend {
    /// `NeMo` Guardrails `/v1/checks`.
    Nemo {
        /// Request `model` value.
        model: String,
        /// Configuration IDs, or `None` for the service default.
        config_ids: Option<Vec<String>>,
    },
}

/// Validate raw config.
///
/// # Errors
///
/// Returns [`FilterError`] when the cluster is empty, the path is not
/// origin-form, or `config_ids` is empty or holds an empty ID.
pub(super) fn build_config(raw: ClassifierReviewConfig) -> Result<ValidatedConfig, FilterError> {
    if raw.cluster.trim().is_empty() {
        return Err(format!("{FILTER_NAME}: cluster must name a top-level cluster").into());
    }
    let (path, backend) = match raw.backend {
        BackendConfig::Nemo(nemo) => {
            validate_config_ids(nemo.config_ids.as_deref())?;
            (
                validate_path(&nemo.path, &raw.cluster)?,
                Backend::Nemo {
                    model: nemo.model,
                    config_ids: nemo.config_ids,
                },
            )
        },
    };
    Ok(ValidatedConfig {
        path,
        backend,
        timeout: std::time::Duration::from_millis(raw.timeout_ms.get()),
        on_failure: raw.on_failure,
        max_body_bytes: raw.max_body_bytes.get(),
        max_classifier_input_bytes: raw.max_classifier_input_bytes.get(),
        max_classifier_response_bytes: raw.max_classifier_response_bytes.get(),
    })
}

/// Reject an empty `config_ids` list or an empty ID; omit the field to use
/// the service default.
fn validate_config_ids(ids: Option<&[String]>) -> Result<(), FilterError> {
    match ids {
        Some([]) => Err(format!(
            "{FILTER_NAME}: backend.config_ids must not be empty; omit it to use the service default"
        )
        .into()),
        Some(ids) if ids.iter().any(|id| id.trim().is_empty()) => {
            Err(format!("{FILTER_NAME}: backend.config_ids must not contain an empty ID").into())
        },
        _ => Ok(()),
    }
}

/// Parse an origin-form request path for the configured cluster.
fn validate_path(path: &str, cluster: &str) -> Result<http::Uri, FilterError> {
    let invalid = || {
        FilterError::from(format!(
            "{FILTER_NAME}: cluster '{cluster}': backend.path must start with / and contain no query or fragment"
        ))
    };
    if !path.starts_with('/') || path.contains(['?', '#']) {
        return Err(invalid());
    }
    path.parse().map_err(|_invalid_uri| invalid())
}
