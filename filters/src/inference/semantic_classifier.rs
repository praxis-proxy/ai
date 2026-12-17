// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! In-process complexity producer. Policy and routing remain downstream owners.

mod input;
mod resident;
mod result;
#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "test assertion conveniences")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "tests"
)]
mod tests;

use std::{
    num::{NonZeroU64, NonZeroUsize},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use bytes::Bytes;
use llm_d_sc::classify::ContextCompleteness;
use praxis_ai_apis::RecordAiMetadata as _;
use praxis_filter::{
    BodyAccess, BodyMode, BodyRequirement, FilterAction, FilterError, HttpFilter, HttpFilterContext,
    parse_filter_config,
};
use resident::Resident;
use serde::Deserialize;

use super::complexity_policy::{
    ClassificationCause, ClassificationFailure, ClassificationRequestBudget, ComplexityEvidence,
};

/// Read-only, experimental classifier for text Chat Completions.
///
/// Native Candle inference runs on bounded dedicated threads in this process;
/// no gRPC service is called. Configure method/path conditions and use separate
/// chains for requests that must bypass inference. This producer never chooses
/// a model, rejects a request, or changes request/response bytes. It publishes
/// `ComplexityEvidence` for the existing policy and bounded metadata for logs.
///
/// # YAML configuration
///
/// ```yaml
/// filter: semantic_classifier
/// conditions:
///   - when: {methods: [POST], path: /v1/chat/completions}
/// model_dir: /models/complexity
/// expected_digest: "blake3:<verified-modelcar-digest>"
/// workers: 4
/// queue_bound: 4 # TOTAL running plus queued, not an extra queue
/// timeout_ms: 100
/// context_completeness: unspecified # full requires the caller's complete history
/// ```
///
/// `chat-text-v1` retains ordered text messages (system, developer, user,
/// assistant), with `role: content` separated by blank lines. A single user
/// message is bare trimmed text, matching the upstream adapter's model input.
/// Messages support only role/content fields; other message fields decline input.
/// Text content arrays are joined with newlines. Tools, multimodal content,
/// empty input, more than 16 KiB of serialized text, and tokens beyond the
/// artifact's tokenizer limit yield explicit not-attempted evidence. Nothing
/// is silently truncated. History support is serialization, not a model-quality
/// guarantee. `delta` deliberately abstains through the native library.
///
/// Limits must be positive and workers cannot exceed total admission. The finite
/// classifier cutoff includes extraction and queue wait and honors an earlier
/// trusted request deadline. Cancellation drops the native receiver: queued
/// canceled/expired jobs never start; running inference finishes in the background
/// and retains its admission slot. Pin `RAYON_NUM_THREADS` in the deployment.
///
/// Startup verifies and warms the local `ModelCar`. Reload re-verifies artifacts
/// and reuses one resident runtime. Artifact, worker, and admission changes
/// require a restart; rejected reloads leave the previous pipeline serving.
/// This feature does not establish a supported target image or FIPS profile.
pub struct SemanticClassifierFilter {
    /// Shared, already warmed native runtime.
    resident: Arc<Resident>,
    /// Finite local cutoff, independent of policy fallback.
    timeout: Duration,
    /// Administrator's statement about the supplied conversation.
    completeness: ContextCompleteness,
}

/// Startup-only configuration. Request data cannot change these limits.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    /// Mounted immutable `ModelCar` directory.
    model_dir: PathBuf,
    /// Expected content-derived identity, checked on every build/reload.
    expected_digest: String,
    /// Native worker width, not Tokio concurrency.
    workers: NonZeroUsize,
    /// Maximum running plus queued native requests.
    queue_bound: NonZeroUsize,
    /// Local classifier budget, not an ordinary-route latency objective.
    timeout_ms: NonZeroU64,
    /// Completeness is never inferred from a conversation's length.
    #[serde(default)]
    context_completeness: Completeness,
}

/// Transport-independent input completeness vocabulary.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Completeness {
    /// Caller supplied no completeness assertion.
    #[default]
    Unspecified,
    /// Caller supplied all semantically necessary history.
    Full,
    /// Follow-up without full history; cannot yield ranked evidence.
    Delta,
}

impl From<Completeness> for ContextCompleteness {
    fn from(value: Completeness) -> Self {
        match value {
            Completeness::Unspecified => Self::Unspecified,
            Completeness::Full => Self::Full,
            Completeness::Delta => Self::Delta,
        }
    }
}

impl SemanticClassifierFilter {
    /// Verify and warm a pinned artifact, or reuse the identical resident model.
    ///
    /// # Errors
    /// Invalid limits, corrupt artifacts, unavailable models, or conflicting
    /// resident settings fail construction before the pipeline is installed.
    pub fn from_config(value: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: Config = parse_filter_config("semantic_classifier", value)?;
        if cfg.workers > cfg.queue_bound
            || Instant::now()
                .checked_add(Duration::from_millis(cfg.timeout_ms.get()))
                .is_none()
        {
            return Err("semantic_classifier: invalid worker/admission limits or deadline".into());
        }
        let resident = Resident::get(&cfg)?;
        Ok(Box::new(Self {
            resident,
            timeout: Duration::from_millis(cfg.timeout_ms.get()),
            completeness: cfg.context_completeness.into(),
        }))
    }

    /// Apply the earliest trusted cutoff without inventing a caller budget.
    fn deadline(&self, ctx: &HttpFilterContext<'_>, started: Instant) -> Instant {
        let local = started + self.timeout;
        match ctx.extensions.get::<ClassificationRequestBudget>() {
            Some(ClassificationRequestBudget::Deadline(caller)) => local.min(*caller),
            _ => local,
        }
    }

    /// Publish bounded observations; request text and identifiers are never labels.
    fn observe(&self, ctx: &mut HttpFilterContext<'_>, evidence: &ComplexityEvidence, started: Instant) {
        let outcome = result::outcome(evidence);
        if let ComplexityEvidence::Classified(value) = evidence
            && let Some(top) = value.ranked().first()
        {
            ctx.record_ai_metadata("semantic_classifier.label", top.label.as_str());
        }
        ctx.record_ai_metadata("semantic_classifier.outcome", outcome);
        ctx.record_ai_metadata(
            "semantic_classifier.usable",
            if matches!(evidence, ComplexityEvidence::Classified(_)) {
                "true"
            } else {
                "false"
            },
        );
        ctx.record_ai_metadata(
            "semantic_classifier.elapsed_us",
            started.elapsed().as_micros().to_string(),
        );
        metrics::counter!("praxis_ai_classifier_outcomes_total", "outcome" => outcome).increment(1);
        metrics::histogram!("praxis_ai_classifier_seconds", "outcome" => outcome)
            .record(started.elapsed().as_secs_f64());
        self.resident.observe(ctx);
    }
}

#[async_trait]
impl HttpFilter for SemanticClassifierFilter {
    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    fn name(&self) -> &'static str {
        "semantic_classifier"
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(BodyRequirement::Required)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer { max_bytes: None }
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream
            || ctx.request.method != http::Method::POST
            || ctx.request.uri.path() != "/v1/chat/completions"
        {
            return Ok(FilterAction::Continue);
        }
        let started = Instant::now();
        let deadline = self.deadline(ctx, started);
        let evidence = if deadline <= started {
            result::failure(ClassificationFailure::Timeout, ClassificationCause::LocalDeadline)
        } else {
            match input::extract(body.as_deref().unwrap_or_default()) {
                Ok(text) => self.resident.classify(text, self.completeness, deadline).await,
                Err(reason) => ComplexityEvidence::NotAttempted(reason),
            }
        };
        self.observe(ctx, &evidence, started);
        ctx.extensions.insert(evidence);
        Ok(FilterAction::Continue)
    }
}
