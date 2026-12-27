// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! In-process complexity producer. Policy and routing remain downstream owners.

mod execution;
mod executor;
mod input;
mod resident;
mod result;
#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "native producer assertions cover malformed inputs, configuration and real-model failures"
)]
mod tests;

use std::{
    num::{NonZeroU64, NonZeroUsize},
    ops::ControlFlow,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use bytes::Bytes;
use llm_d_sc::classify::{ContextCompleteness, RuntimeMetadata};
use praxis_ai_apis::RecordAiMetadata as _;
use praxis_filter::{
    BodyAccess, BodyMode, BodyRequirement, FilterAction, FilterError, HttpFilter, HttpFilterContext,
    parse_filter_config,
};
use resident::Resident;
pub use resident::qualified_model_revision;
use serde::Deserialize;
use tracing::{Instrument as _, field::Empty};

use super::complexity_policy::{
    ClassificationCause, ClassificationFailure, ClassificationRequestBudget, ClassificationSpan, ComplexityEvidence,
    NotAttemptedReason,
};

/// Read-only, experimental classifier for text Chat Completions.
///
/// Native Candle inference runs on bounded dedicated threads in this process;
/// no gRPC service is called. Configure method/path conditions and use separate
/// chains for requests that must bypass inference. This producer never chooses
/// a model, rejects a request, or changes request/response bytes. It publishes
/// `ComplexityEvidence` for the existing policy and bounded metadata for logs.
///
/// `chat-text-v1` retains ordered text messages (system, developer, user,
/// assistant), with `role: content` separated by blank lines. A single user
/// message is bare trimmed text, matching the upstream adapter's model input.
/// Messages support role/content and an optional string `name`, ignored only for
/// classification text. Original forwarded messages retain their names. Other
/// message fields decline input.
/// Text content arrays are joined with newlines. Top-level `tools` or `functions`
/// fields (even empty), multimodal content,
/// empty input, more than 128 KiB of raw JSON, more than 16 KiB of serialized text,
/// and tokens beyond the
/// artifact's tokenizer limit (256 including special tokens in the pinned fixture)
/// yield explicit not-attempted evidence. Nothing
/// is silently truncated. History support is serialization, not a model-quality
/// guarantee. `delta` deliberately abstains through the native library.
/// The raw-body cap is checked before admission; exceeding it publishes input-limit
/// evidence. JSON extraction and native inference share a bounded worker pool;
/// neither runs on a Tokio network worker. Core's HTTP admission ceiling and the
/// forwarded body are unchanged.
///
/// Limits must be positive; workers cannot exceed total admission, and admission
/// cannot exceed `tokio::sync::Semaphore::MAX_PERMITS`. The finite
/// classifier cutoff includes extraction and queue wait and honors an earlier
/// trusted request deadline. Queued canceled/expired jobs never start extraction.
/// A started parse or inference retains admission until it finishes, even after
/// its caller stops waiting. Cancellation/expiry after parsing prevents a later
/// forward. Pin `RAYON_NUM_THREADS` in the deployment.
///
/// Startup verifies and warms the local `ModelCar`. Reload re-verifies artifacts
/// and reuses the runtime owned by existing pipelines. Conflicting artifact,
/// worker or admission settings require a restart while that runtime is owned.
/// Worker creation is fallible: partial startup closes and joins the unpublished
/// pool, returning a construction error. Rejected candidates release their
/// ownership; the previous pipeline keeps serving.
/// Re-enablement is refused while an old native service is draining, preventing a
/// second admission pool before already-running inference completes.
/// This feature does not establish a supported target image or FIPS profile.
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
    /// `unspecified` (default), `full`, or `delta`; never inferred from history length.
    #[serde(default, with = "Completeness")]
    context_completeness: ContextCompleteness,
}

/// Transport-independent input completeness vocabulary.
#[derive(Deserialize)]
#[serde(remote = "ContextCompleteness", rename_all = "snake_case")]
enum Completeness {
    /// Caller supplied no completeness assertion.
    Unspecified,
    /// Caller supplied all semantically necessary history.
    Full,
    /// Follow-up without full history; cannot yield ranked evidence.
    Delta,
}

impl SemanticClassifierFilter {
    /// Verify and warm a pinned artifact, or reuse the identical resident model.
    ///
    /// # Errors
    /// Invalid limits, corrupt artifacts, unavailable models, or conflicting
    /// resident settings fail construction before the pipeline is installed.
    pub fn from_config(value: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: Config = parse_filter_config("semantic_classifier", value)?;
        let timeout = Duration::from_millis(cfg.timeout_ms.get());
        if cfg.workers > cfg.queue_bound
            || cfg.queue_bound.get() > tokio::sync::Semaphore::MAX_PERMITS
            || Instant::now().checked_add(timeout).is_none()
        {
            return Err("semantic_classifier: invalid worker/admission limits or deadline".into());
        }
        if cfg.expected_digest != resident::QUALIFIED_DIGEST {
            return Err("semantic_classifier: unqualified ModelCar digest".into());
        }
        let resident = Resident::get(&cfg)?;
        Ok(Box::new(Self {
            resident,
            timeout,
            completeness: cfg.context_completeness,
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
    fn observe(&self, ctx: &mut HttpFilterContext<'_>, evidence: &ComplexityEvidence, elapsed: Duration) {
        let outcome = record_classifier_metrics(evidence, elapsed);
        if let ComplexityEvidence::Classified(value) = evidence {
            ctx.record_ai_metadata("semantic_classifier.label", value.top.as_str());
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
        ctx.record_ai_metadata("semantic_classifier.elapsed_us", elapsed.as_micros().to_string());
        self.resident.observe(ctx);
    }
}

/// Record metrics and return the bounded outcome used in access-log metadata.
fn record_classifier_metrics(evidence: &ComplexityEvidence, elapsed: Duration) -> &'static str {
    let outcome = result::outcome(evidence);
    metrics::counter!("praxis_ai_classifier_outcomes_total", "outcome" => outcome).increment(1);
    metrics::histogram!("praxis_ai_classifier_seconds", "outcome" => outcome).record(elapsed.as_secs_f64());
    outcome
}

/// Create a child span with only verified identity and bounded result fields.
pub(super) fn classification_span(model: &RuntimeMetadata) -> tracing::Span {
    tracing::info_span!(
        "semantic_classify",
        classifier_id = model.classifier_id.as_str(),
        model_revision = model.model_revision.as_str(),
        taxonomy_revision = model.taxonomy_revision.as_str(),
        artifact_digest = model.artifact_digest.as_deref(),
        top_label = Empty,
        margin = Empty,
        classify_ms = Empty,
        outcome = Empty,
        degrade_reason = Empty,
    )
}

/// Record classifier time once and leave ranking fields empty for unranked outcomes.
pub(super) fn record_classification(span: &tracing::Span, evidence: &ComplexityEvidence, elapsed: Duration) {
    span.record("classify_ms", elapsed.as_secs_f64() * 1_000.0);
    span.record("outcome", result::outcome(evidence));
    if let ComplexityEvidence::Classified(value) = evidence {
        span.record("top_label", value.top.as_str());
        span.record("margin", value.margin);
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
        let span = classification_span(self.resident.metadata());
        let evidence = async {
            if deadline <= started {
                result::failure(ClassificationFailure::Timeout, ClassificationCause::LocalDeadline)
            } else if body.as_deref().unwrap_or_default().len() > input::MAX_BODY_BYTES {
                ComplexityEvidence::NotAttempted(NotAttemptedReason::InputLimit)
            } else {
                // A worker may outlive this request; Bytes shares its immutable allocation.
                self.resident
                    .classify(body.as_ref().cloned().unwrap_or_default(), self.completeness, deadline)
                    .await
            }
        }
        .instrument(span.clone())
        .await;
        let elapsed = started.elapsed();
        record_classification(&span, &evidence, elapsed);
        if !span.is_disabled() {
            ctx.extensions.insert(ClassificationSpan(span));
        }
        self.observe(ctx, &evidence, elapsed);
        ctx.extensions.insert(evidence);
        Ok(FilterAction::Continue)
    }
}

/// Deadline expiry takes precedence even when extraction declines the input.
fn checked_extraction(
    extracted: Result<String, NotAttemptedReason>,
    deadline: Instant,
) -> ControlFlow<ComplexityEvidence, String> {
    match extracted {
        _ if Instant::now() >= deadline => ControlFlow::Break(result::failure(
            ClassificationFailure::Timeout,
            ClassificationCause::LocalDeadline,
        )),
        Ok(text) => ControlFlow::Continue(text),
        Err(reason) => ControlFlow::Break(ComplexityEvidence::NotAttempted(reason)),
    }
}
