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

    /// Bound on the serialized classifier prompt, greater than 0. Recent user
    /// text fills what the context and tool calls leave; a review whose
    /// context and calls exceed it is reported to the client as
    /// `input_too_long` without a callout. Size it to the classifier model's
    /// context window. Defaults to 1 MiB.
    #[serde(default = "default_max_classifier_input_bytes")]
    pub max_classifier_input_bytes: NonZeroUsize,

    /// Bound on the classifier's response body, greater than 0. A larger
    /// response counts as a classifier failure. Defaults to 1 MiB.
    #[serde(default = "default_max_classifier_response_bytes")]
    pub max_classifier_response_bytes: NonZeroUsize,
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

/// Validate raw config.
///
/// # Errors
///
/// Returns [`FilterError`] when the cluster, model, or system prompt is empty
/// or the path is not origin-form.
pub(super) fn build_config(raw: &ClassifierReviewConfig) -> Result<ValidatedConfig, FilterError> {
    validate_names(raw)?;
    let path = validate_path(&raw.path, &raw.cluster)?;
    Ok(ValidatedConfig {
        path,
        model: raw.model.clone(),
        system_prompt: raw.system_prompt.clone(),
        timeout: std::time::Duration::from_millis(raw.timeout_ms.get()),
        on_failure: raw.on_failure,
        max_body_bytes: raw.max_body_bytes.get(),
        max_classifier_input_bytes: raw.max_classifier_input_bytes.get(),
        max_classifier_response_bytes: raw.max_classifier_response_bytes.get(),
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
