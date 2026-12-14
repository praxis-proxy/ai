// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Configuration for the `anthropic_classifier_review` filter.

use praxis_core::config::ChainRef;
use praxis_filter::FilterError;
use serde::Deserialize;

use crate::callout_policy;

/// Registered filter name.
pub(super) const FILTER_NAME: &str = "anthropic_classifier_review";

/// Default classifier callout timeout.
const DEFAULT_TIMEOUT_MS: u64 = 15_000;

/// Default bound on the buffered request, a buffered response, one SSE event,
/// and the accumulated tool-call input of one response.
const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Default bound on the serialized classifier prompt.
const DEFAULT_MAX_CLASSIFIER_INPUT_BYTES: usize = 256 * 1024;

/// Default bound on the classifier's buffered response.
const DEFAULT_MAX_CLASSIFIER_RESPONSE_BYTES: usize = 64 * 1024;

// -----------------------------------------------------------------------------
// Raw Config
// -----------------------------------------------------------------------------

/// Raw YAML config, deserialized then validated.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ClassifierReviewConfig {
    /// Top-level cluster serving the classifier model's Chat Completions API.
    pub cluster: String,

    /// Absolute request path on the classifier cluster, without a query or
    /// fragment. Defaults to `/v1/chat/completions`.
    #[serde(default = "default_path")]
    pub path: String,

    /// Model name sent to the classifier cluster.
    pub model: String,

    /// Inline filter chain or named chain applied to each classifier request.
    /// Use credential injection here for operator authentication.
    #[serde(default = "default_outbound_chain")]
    pub outbound_chain: ChainRef,

    /// Replaces the built-in classifier policy prompt. The prompt must ask for
    /// the JSON verdict object the filter parses.
    #[serde(default)]
    pub system_prompt: Option<String>,

    /// Classifier callout timeout in milliseconds. Defaults to 15000.
    #[serde(default)]
    pub timeout_ms: Option<u64>,

    /// What the client is told when the classifier gives no usable answer.
    #[serde(default)]
    pub on_failure: ReviewFailure,

    /// Bound on the buffered request, a buffered response, one SSE event, and
    /// the tool-call input of one response. Defaults to 16 MiB.
    #[serde(default)]
    pub max_body_bytes: Option<usize>,

    /// Bound on the serialized classifier prompt. Larger reviews are reported
    /// to the client as `input_too_long` without a callout. Defaults to 256 KiB.
    #[serde(default)]
    pub max_classifier_input_bytes: Option<usize>,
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

/// Default Chat Completions endpoint on the cluster.
fn default_path() -> String {
    "/v1/chat/completions".to_owned()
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

/// Validated configuration with defaults applied.
#[derive(Debug)]
pub(super) struct ValidatedConfig {
    /// Origin-form path on the classifier cluster.
    pub path: http::Uri,
    /// Classifier model name.
    pub model: String,
    /// Classifier policy prompt.
    pub system_prompt: String,
    /// Callout timeout.
    pub timeout: std::time::Duration,
    /// Failure policy.
    pub on_failure: ReviewFailure,
    /// Body, event, and tool-input bound.
    pub max_body_bytes: usize,
    /// Classifier prompt bound.
    pub max_classifier_input_bytes: usize,
    /// Classifier response bound.
    pub max_classifier_response_bytes: usize,
}

/// Validate raw config and apply defaults.
///
/// # Errors
///
/// Returns [`FilterError`] when the cluster or model is empty, the path is not
/// origin-form, `timeout_ms` is zero, or a byte bound is zero.
pub(super) fn build_config(raw: &ClassifierReviewConfig) -> Result<ValidatedConfig, FilterError> {
    validate_names(raw)?;
    let path = validate_path(&raw.path, &raw.cluster)?;
    let timeout_ms = callout_policy::validate_timeout_ms(FILTER_NAME, raw.timeout_ms, DEFAULT_TIMEOUT_MS)?;
    let max_body_bytes = nonzero("max_body_bytes", raw.max_body_bytes, DEFAULT_MAX_BODY_BYTES)?;
    let max_classifier_input_bytes = nonzero(
        "max_classifier_input_bytes",
        raw.max_classifier_input_bytes,
        DEFAULT_MAX_CLASSIFIER_INPUT_BYTES,
    )?;
    Ok(ValidatedConfig {
        path,
        model: raw.model.clone(),
        system_prompt: raw
            .system_prompt
            .clone()
            .unwrap_or_else(|| super::classify::DEFAULT_SYSTEM_PROMPT.to_owned()),
        timeout: std::time::Duration::from_millis(timeout_ms),
        on_failure: raw.on_failure,
        max_body_bytes,
        max_classifier_input_bytes,
        max_classifier_response_bytes: DEFAULT_MAX_CLASSIFIER_RESPONSE_BYTES,
    })
}

/// Reject an empty cluster, model, or replacement prompt.
fn validate_names(raw: &ClassifierReviewConfig) -> Result<(), FilterError> {
    if raw.cluster.trim().is_empty() {
        return Err(format!("{FILTER_NAME}: cluster must name a top-level cluster").into());
    }
    if raw.model.trim().is_empty() {
        return Err(format!("{FILTER_NAME}: model must not be empty").into());
    }
    if raw
        .system_prompt
        .as_deref()
        .is_some_and(|prompt| prompt.trim().is_empty())
    {
        return Err(format!("{FILTER_NAME}: system_prompt must not be empty when set").into());
    }
    Ok(())
}

/// Apply a default and reject zero.
fn nonzero(field: &str, raw: Option<usize>, default: usize) -> Result<usize, FilterError> {
    match raw.unwrap_or(default) {
        0 => Err(format!("{FILTER_NAME}: {field} must be greater than 0").into()),
        value => Ok(value),
    }
}

/// Parse an origin-form request path for the configured cluster.
fn validate_path(path: &str, cluster: &str) -> Result<http::Uri, FilterError> {
    let invalid = || {
        FilterError::from(format!(
            "{FILTER_NAME}: cluster '{cluster}': path must start with / and contain no query or fragment"
        ))
    };
    if !path.starts_with('/') || path.contains(['?', '#']) {
        return Err(invalid());
    }
    path.parse().map_err(|_invalid_uri| invalid())
}
