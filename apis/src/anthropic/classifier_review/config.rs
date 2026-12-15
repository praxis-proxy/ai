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
///
/// Claude Code 2.1.332 gives its own classifier model requests 60 seconds per
/// attempt. A timeout denies the turn's calls, so the default matches the
/// client rather than cutting a slower classifier model short.
const DEFAULT_TIMEOUT_MS: u64 = 60_000;

/// Default bound on a buffered response, one SSE event, and the accumulated
/// tool-call input of one response.
///
/// Matches the 16 MiB event and body bounds of
/// `openai_chat_completions_to_anthropic` and the MCP SSE transport.
const DEFAULT_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Default bound on the serialized classifier prompt.
///
/// Claude Code 2.1.332 budgets `classifier_context` alone to 256,000 bytes
/// and withholds it above 1,040,000 bytes, so 1 MiB holds the largest context
/// the client sends; the user text and tool calls share what remains.
const DEFAULT_MAX_CLASSIFIER_INPUT_BYTES: usize = 1024 * 1024;

/// Default bound on the classifier's buffered response.
///
/// Matches the 1 MiB bound on the other model-backed callouts, Responses
/// compaction and the `NeMo` guardrails provider.
const DEFAULT_MAX_CLASSIFIER_RESPONSE_BYTES: usize = 1024 * 1024;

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

    /// Classifier policy prompt, sent as the system message. It decides which
    /// calls run without approval, and must ask for the JSON verdict object
    /// the filter parses.
    pub system_prompt: String,

    /// Classifier callout timeout in milliseconds. Defaults to 60000.
    #[serde(default)]
    pub timeout_ms: Option<u64>,

    /// What the client is told when the classifier gives no usable answer.
    #[serde(default)]
    pub on_failure: ReviewFailure,

    /// Bound on a buffered response, one SSE event, and the tool-call input of
    /// one response. A larger response is forwarded without
    /// `safeguard_results`. Defaults to 16 MiB.
    #[serde(default)]
    pub max_body_bytes: Option<usize>,

    /// Bound on the serialized classifier prompt. Recent user text fills what
    /// the context and tool calls leave; a review whose context and calls
    /// exceed it is reported to the client as `input_too_long` without a
    /// callout. Size it to the classifier model's context window. Defaults to
    /// 1 MiB.
    #[serde(default)]
    pub max_classifier_input_bytes: Option<usize>,

    /// Bound on the classifier's response body. A larger response counts as a
    /// classifier failure. Defaults to 1 MiB.
    #[serde(default)]
    pub max_classifier_response_bytes: Option<usize>,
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
    /// Response, event, and tool-input bound.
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
/// Returns [`FilterError`] when the cluster, model, or system prompt is empty,
/// the path is not origin-form, `timeout_ms` is zero, or a byte bound is zero.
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
    let max_classifier_response_bytes = nonzero(
        "max_classifier_response_bytes",
        raw.max_classifier_response_bytes,
        DEFAULT_MAX_CLASSIFIER_RESPONSE_BYTES,
    )?;
    Ok(ValidatedConfig {
        path,
        model: raw.model.clone(),
        system_prompt: raw.system_prompt.clone(),
        timeout: std::time::Duration::from_millis(timeout_ms),
        on_failure: raw.on_failure,
        max_body_bytes,
        max_classifier_input_bytes,
        max_classifier_response_bytes,
    })
}

/// Reject an empty cluster, model, or system prompt.
fn validate_names(raw: &ClassifierReviewConfig) -> Result<(), FilterError> {
    if raw.cluster.trim().is_empty() {
        return Err(format!("{FILTER_NAME}: cluster must name a top-level cluster").into());
    }
    if raw.model.trim().is_empty() {
        return Err(format!("{FILTER_NAME}: model must not be empty").into());
    }
    if raw.system_prompt.trim().is_empty() {
        return Err(format!("{FILTER_NAME}: system_prompt must not be empty").into());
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
