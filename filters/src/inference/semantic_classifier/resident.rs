// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! One verified, warmed native runtime; the library owns scheduling and caching.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, Weak},
    time::Instant,
};

use llm_d_sc::{
    classify::{
        CandleClassifier, ClassificationInput, ClassificationResult, ClassifierRuntime, ClassifyError,
        ContextCompleteness, Embedding, RuntimeMetadata, ServiceCore,
    },
    handoff::InferenceExecutor,
    metrics::{LatencyStage, Metrics},
    taxonomy::ClassifierDefinition,
};
use praxis_ai_apis::RecordAiMetadata as _;
use praxis_filter::{FilterError, HttpFilterContext};

use super::{Config, result};
use crate::inference::complexity_policy::{
    ClassificationCause, ClassificationFailure, ComplexityEvidence, NotAttemptedReason,
};

/// Pipelines own residency; a rejected candidate cannot retain a global commitment.
pub(super) static RESIDENT: Mutex<Weak<Resident>> = Mutex::new(Weak::new());

/// Native tokenizer preflight error, kept internal and never matched from clients.
const INPUT_LIMIT: &str = "praxis_chat_text_token_limit";

/// Resident resources are shared, never duplicated on pipeline reload.
pub(super) struct Resident {
    /// Library executor bounds queued plus running jobs.
    executor: InferenceExecutor<ServiceCore<Preflight>>,
    /// Library counters and latency decomposition.
    metrics: Metrics,
    /// Identity of the loaded model, not just configured revision strings.
    metadata: RuntimeMetadata,
}

impl Resident {
    /// Verify the mounted content even when reusing the previous warmed runtime.
    pub(super) fn get(cfg: &Config) -> Result<Arc<Self>, FilterError> {
        let digest = llm_d_sc::runtime::modelcar_digest(
            &cfg.model_dir,
            llm_d_sc::runtime::modelcar_required_files(&cfg.model_dir),
        )
        .map_err(FilterError::from)?;
        if digest != cfg.expected_digest {
            return Err("semantic_classifier: ModelCar digest mismatch".into());
        }
        let mut slot = RESIDENT
            .lock()
            .map_err(|_poisoned| FilterError::from("semantic_classifier: resident lock poisoned"))?;
        if let Some(resident) = slot.upgrade() {
            if resident.metadata.artifact_digest.as_deref() != Some(digest.as_str())
                || resident.executor.workers() != cfg.workers.get()
                || resident.executor.bound() != cfg.queue_bound.get()
            {
                return Err("semantic_classifier: changing resident model/workers/admission requires restart".into());
            }
            tracing::info!("semantic_classifier_model_reused");
            return Ok(resident);
        }
        let resident = Arc::new(Self::load(cfg)?);
        *slot = Arc::downgrade(&resident);
        Ok(resident)
    }

    /// Load and warm synchronously during pipeline construction, before serving.
    fn load(cfg: &Config) -> Result<Self, FilterError> {
        let runtime = Preflight::load(cfg)?;
        let metadata = runtime.metadata();
        let metrics = runtime.classifier.metrics();
        let core = ServiceCore::with_metrics(runtime, metrics.clone());
        let executor =
            InferenceExecutor::spawn_with_workers(core, metrics.clone(), cfg.queue_bound.get(), cfg.workers.get());
        tracing::info!(model_revision = %metadata.model_revision, ranking_mode = metadata.ranking_mode.as_str(), artifact_digest = ?metadata.artifact_digest, "semantic_classifier_model_warmed");
        Ok(Self {
            executor,
            metrics,
            metadata,
        })
    }

    /// Wait without occupying proxy workers; dropping this future cancels queued work.
    pub(super) async fn classify(
        &self,
        text: String,
        completeness: ContextCompleteness,
        deadline: Instant,
    ) -> ComplexityEvidence {
        if Instant::now() >= deadline {
            return result::failure(ClassificationFailure::Timeout, ClassificationCause::LocalDeadline);
        }
        let Ok(receiver) = self
            .executor
            .try_enqueue_with_deadline(input(text, completeness), Some(deadline))
        else {
            return result::failure(ClassificationFailure::Overload, ClassificationCause::LocalAdmission);
        };
        let answer = tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), receiver).await;
        if Instant::now() >= deadline {
            return result::failure(ClassificationFailure::Timeout, ClassificationCause::LocalDeadline);
        }
        match answer {
            Ok(Ok(Ok(answer))) => result::validate(answer, &self.metadata),
            Ok(Ok(Err(ClassifyError::Unavailable(reason)))) if reason == INPUT_LIMIT => {
                ComplexityEvidence::NotAttempted(NotAttemptedReason::InputLimit)
            },
            Err(_) | Ok(Ok(Err(ClassifyError::RequestExpired))) => {
                result::failure(ClassificationFailure::Timeout, ClassificationCause::LocalDeadline)
            },
            _ => result::failure(ClassificationFailure::Unavailable, ClassificationCause::Runtime),
        }
    }

    /// Surface native counters without adding a second queue or sampler thread.
    pub(super) fn observe(&self, ctx: &mut HttpFilterContext<'_>) {
        let snapshot = self.metrics.snapshot();
        for (key, value) in [
            ("cache_hits", snapshot.cache_hits),
            ("cache_misses", snapshot.cache_misses),
            ("queued_cancelled", snapshot.queued_cancelled),
            ("queued_expired", snapshot.queued_expired),
        ] {
            ctx.record_ai_metadata(format!("semantic_classifier.{key}"), value.to_string());
        }
        ctx.record_ai_metadata(
            "semantic_classifier.max_admitted",
            self.executor.max_admitted().to_string(),
        );
        let queue = self.metrics.stage_percentiles(LatencyStage::Queue);
        ctx.record_ai_metadata("semantic_classifier.queue_p99_us", queue.p99.as_micros().to_string());
    }
}

/// Verify and warm the actual loaded model before starting any executor threads.
fn load_classifier(cfg: &Config) -> Result<Box<CandleClassifier>, FilterError> {
    let definition = ClassifierDefinition::resolve("complexity").map_err(|e| FilterError::from(e.to_string()))?;
    let classifier = CandleClassifier::from_modelcar_with(&cfg.model_dir, definition)
        .map_err(|e| FilterError::from(e.to_string()))?;
    let metadata = classifier.metadata();
    if metadata.artifact_digest.as_deref() != Some(cfg.expected_digest.as_str()) {
        return Err("semantic_classifier: ModelCar changed while loading".into());
    }
    let warmup = classifier
        .classify(input(
            "What is the capital of France?".to_owned(),
            ContextCompleteness::Full,
        ))
        .map_err(|e| FilterError::from(e.to_string()))?;
    validate_warmup(warmup, &metadata)?;
    Ok(Box::new(classifier))
}

/// Construct input identically for warmup and request inference.
fn input(text: String, context_completeness: ContextCompleteness) -> ClassificationInput {
    ClassificationInput {
        text,
        requested_signals: vec!["complexity".to_owned()],
        session_metadata: HashMap::default(),
        context_completeness,
    }
}

/// No-truncation preflight runs inside native admission, never on proxy workers.
struct Preflight {
    /// Heap-resident real model; the outer `ServiceCore` owns caching/single-flight.
    classifier: Box<CandleClassifier>,
    /// Untruncated tokenizer using the same vocabulary as the loaded model.
    tokenizer: tokenizers::Tokenizer,
    /// Maximum including special tokens, read from the artifact tokenizer.
    max_tokens: usize,
}

impl Preflight {
    /// Preserve the tokenizer's declared cap while disabling silent truncation.
    fn load(cfg: &Config) -> Result<Self, FilterError> {
        let classifier = load_classifier(cfg)?;
        let dir = &cfg.model_dir;
        let mut tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| FilterError::from(e.to_string()))?;
        let max_tokens = tokenizer
            .get_truncation()
            .map(|v| v.max_length)
            .filter(|v| *v > 0)
            .ok_or_else(|| FilterError::from("semantic_classifier: tokenizer must declare a finite token limit"))?;
        tokenizer
            .with_truncation(None)
            .map_err(|e| FilterError::from(e.to_string()))?;
        Ok(Self {
            classifier,
            tokenizer,
            max_tokens,
        })
    }
}

impl ClassifierRuntime for Preflight {
    fn metadata(&self) -> RuntimeMetadata {
        self.classifier.metadata()
    }

    fn embed(&self, input: &ClassificationInput) -> Result<Embedding, ClassifyError> {
        let encoded = self
            .tokenizer
            .encode(input.text.as_str(), true)
            .map_err(|e| ClassifyError::Tokenizer(e.to_string()))?;
        if encoded.len() > self.max_tokens {
            return Err(ClassifyError::Unavailable(INPUT_LIMIT.to_owned()));
        }
        self.classifier.embed(input)
    }

    fn rank(&self, embedding: &Embedding, input: &ClassificationInput) -> Result<ClassificationResult, ClassifyError> {
        self.classifier.rank(embedding, input)
    }
}


/// Warmup is a readiness gate for policy-usable evidence, not just a successful call.
pub(super) fn validate_warmup(answer: ClassificationResult, metadata: &RuntimeMetadata) -> Result<(), FilterError> {
    match result::validate(answer, metadata) {
        ComplexityEvidence::Classified(_) => Ok(()),
        _ => Err("semantic_classifier: warmup did not produce usable complexity evidence".into()),
    }
}
