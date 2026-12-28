// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! One verified, warmed native runtime with upstream inference and caching.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, Weak},
    time::Instant,
};

use bytes::Bytes;
use llm_d_sc::{
    classify::{
        CandleClassifier, ClassificationInput, ClassificationResult, ClassifierRuntime, ClassifyError,
        ContextCompleteness, Embedding, RuntimeMetadata, ServiceCore,
    },
    metrics::{LatencyStage, Metrics},
    taxonomy::ClassifierDefinition,
};
use praxis_ai_apis::RecordAiMetadata as _;
use praxis_filter::{FilterError, HttpFilterContext};

use super::{Config, execution, executor::Executor, result};
use crate::inference::complexity_policy::{
    ClassificationCause, ClassificationFailure, ClassifierRevision, ComplexityEvidence,
};

/// Pipelines own residency; a rejected candidate cannot retain a global commitment.
pub(super) static RESIDENT: Mutex<(Weak<Resident>, Weak<()>)> = Mutex::new((Weak::new(), Weak::new()));

/// Qualified artifact identity; a new entry requires model/policy qualification.
pub(super) const QUALIFIED_DIGEST: &str = "blake3:d6a7f9582d3af81a88673f53c9512427c6d13c35f9fc93ec574840d4841cf995";
/// Model and tokenizer source revision qualified with the mounted digest.
const MODEL_REVISION: &str = "c5f55ef419d268ba843c544dc00988d1e9878044";
/// Anchor taxonomy qualified with the mounted digest.
const TAXONOMY_REVISION: &str = "scr-default-anchors-v1";

/// Return the revision tuple the embedded classifier requires for this artifact.
///
/// Loading the model verifies the runtime metadata against this same tuple.
#[must_use]
pub fn qualified_model_revision(artifact_digest: &str) -> Option<ClassifierRevision> {
    (artifact_digest == QUALIFIED_DIGEST).then(|| ClassifierRevision {
        classifier_id: "complexity".to_owned(),
        model_revision: MODEL_REVISION.to_owned(),
        tokenizer_revision: MODEL_REVISION.to_owned(),
        taxonomy_revision: TAXONOMY_REVISION.to_owned(),
        score_semantics: result::score_semantics(llm_d_sc::classify::RankingMode::AnchorCosine).to_owned(),
    })
}

/// Deterministic native-forward entry and release signals for the reload test.
#[cfg(test)]
type ForwardGate = (Arc<std::sync::atomic::AtomicBool>, Arc<std::sync::Barrier>);

#[cfg(test)]
pub(super) static FORWARD_GATE: Mutex<Option<ForwardGate>> = Mutex::new(None);

/// Bounded identity series: only the compile-time qualified artifact can reach it.
pub(super) fn model_info(value: f64) {
    metrics::gauge!("praxis_ai_classifier_model_info", "model_revision" => MODEL_REVISION,
        "tokenizer_revision" => MODEL_REVISION, "taxonomy_revision" => TAXONOMY_REVISION,
        "artifact_digest" => QUALIFIED_DIGEST)
    .set(value);
}

/// Native tokenizer preflight error, kept internal and never matched from clients.
pub(super) const INPUT_LIMIT: &str = "praxis_chat_text_token_limit";

/// Resident resources are shared, never duplicated on pipeline reload.
pub(super) struct Resident {
    /// One fallible executor bounds queued, parsing and running jobs.
    executor: Executor,
    /// Library counters and latency decomposition.
    metrics: Metrics,
    /// Identity of the loaded model, not just configured revision strings.
    metadata: RuntimeMetadata,
}

impl Resident {
    /// Identity of the verified artifact, including on declined requests.
    pub(super) fn metadata(&self) -> &RuntimeMetadata {
        &self.metadata
    }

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
        if let Some(resident) = slot.0.upgrade() {
            if resident.metadata.artifact_digest.as_deref() != Some(digest.as_str())
                || resident.executor.workers() != cfg.workers.get()
                || resident.executor.bound() != cfg.queue_bound.get()
            {
                return Err("semantic_classifier: changing resident model/workers/admission requires restart".into());
            }
            tracing::info!("semantic_classifier_model_reused");
            return Ok(resident);
        }
        if slot.1.upgrade().is_some() {
            return Err("semantic_classifier: previous workers are draining; retry enable after completion".into());
        }
        let lease = Arc::new(());
        let resident = Arc::new(Self::load(cfg, Arc::clone(&lease))?);
        *slot = (Arc::downgrade(&resident), Arc::downgrade(&lease));
        Ok(resident)
    }

    /// Load and warm synchronously during pipeline construction, before serving.
    fn load(cfg: &Config, lease: Arc<()>) -> Result<Self, FilterError> {
        let runtime = Preflight::load(cfg, lease)?;
        let metadata = runtime.metadata();
        let metrics = runtime.classifier.metrics();
        let core = ServiceCore::with_metrics(runtime, metrics.clone());
        let executor = Executor::spawn(core, metrics.clone(), cfg.queue_bound.get(), cfg.workers.get())
            .map_err(|error| FilterError::from(format!("semantic_classifier: cannot start workers: {error}")))?;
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
        body: Bytes,
        completeness: ContextCompleteness,
        deadline: Instant,
    ) -> ComplexityEvidence {
        if Instant::now() >= deadline {
            return result::failure(ClassificationFailure::Timeout, ClassificationCause::LocalDeadline);
        }
        let Ok(receiver) = self.executor.try_enqueue(body, completeness, deadline) else {
            return result::failure(ClassificationFailure::Overload, ClassificationCause::LocalAdmission);
        };
        let answer = tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), receiver).await;
        if Instant::now() >= deadline {
            return result::failure(ClassificationFailure::Timeout, ClassificationCause::LocalDeadline);
        }
        match answer {
            Ok(Ok(evidence)) => evidence,
            Err(_) => result::failure(ClassificationFailure::Timeout, ClassificationCause::LocalDeadline),
            _ => result::failure(ClassificationFailure::Unavailable, ClassificationCause::Runtime),
        }
    }

    /// Surface native counters without adding a second queue or sampler thread.
    pub(super) fn observe(&self, ctx: &mut HttpFilterContext<'_>) {
        model_info(1.0);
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
        ctx.record_ai_metadata("semantic_classifier.admitted", self.executor.admitted().to_string());
        ctx.record_ai_metadata("semantic_classifier.queued", self.executor.queued().to_string());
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
    if qualified_model_revision(&cfg.expected_digest) != Some(result::revision(&metadata)) {
        return Err("semantic_classifier: qualified artifact revision tuple mismatch".into());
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
pub(super) fn input(text: String, context_completeness: ContextCompleteness) -> ClassificationInput {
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
    /// Fallibly initialized before loading; all tokenizer/model work uses it.
    parallel: rayon::ThreadPool,
    /// Dropped last, after the old model and every detached forward are released.
    _lease: Arc<()>,
}

impl Preflight {
    /// Preserve the tokenizer's declared cap while disabling silent truncation.
    fn load(cfg: &Config, lease: Arc<()>) -> Result<Self, FilterError> {
        let parallel = rayon::ThreadPoolBuilder::new()
            .thread_name(|index| format!("classifier-rayon-{index}"))
            .build()
            .map_err(|error| FilterError::from(format!("semantic_classifier: cannot start Rayon pool: {error}")))?;
        let (classifier, tokenizer, max_tokens) = parallel.install(|| Self::load_model(cfg))?;
        Ok(Self {
            _lease: lease,
            classifier,
            tokenizer,
            max_tokens,
            parallel,
        })
    }

    /// This entire loader runs inside the private Rayon registry, including warmup.
    fn load_model(cfg: &Config) -> Result<(Box<CandleClassifier>, tokenizers::Tokenizer, usize), FilterError> {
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
        Ok((classifier, tokenizer, max_tokens))
    }

    /// Preflight and native forward share the same fallibly initialized registry.
    fn embed_in_pool(&self, input: &ClassificationInput) -> Result<Embedding, ClassifyError> {
        let encoded = self
            .tokenizer
            .encode(input.text.as_str(), true)
            .map_err(|e| ClassifyError::Tokenizer(e.to_string()))?;
        if encoded.len() > self.max_tokens {
            return Err(ClassifyError::Unavailable(INPUT_LIMIT.to_owned()));
        }
        #[cfg(test)]
        if input.text == "native-drain-regression" {
            let gate = FORWARD_GATE.lock().ok().and_then(|gate| gate.clone());
            if let Some((entered, release)) = gate {
                entered.store(true, std::sync::atomic::Ordering::SeqCst);
                release.wait();
            }
        }
        execution::check()?;
        self.classifier.embed(input)
    }
}

impl ClassifierRuntime for Preflight {
    fn metadata(&self) -> RuntimeMetadata {
        self.classifier.metadata()
    }

    fn embed(&self, input: &ClassificationInput) -> Result<Embedding, ClassifyError> {
        execution::run(&self.parallel, || self.embed_in_pool(input))
    }

    fn rank(&self, embedding: &Embedding, input: &ClassificationInput) -> Result<ClassificationResult, ClassifyError> {
        execution::run(&self.parallel, || self.classifier.rank(embedding, input))
    }
}


/// Warmup is a readiness gate for policy-usable evidence, not just a successful call.
pub(super) fn validate_warmup(answer: ClassificationResult, metadata: &RuntimeMetadata) -> Result<(), FilterError> {
    match result::validate(answer, metadata) {
        ComplexityEvidence::Classified(_) => Ok(()),
        _ => Err("semantic_classifier: warmup did not produce usable complexity evidence".into()),
    }
}


impl Drop for Resident {
    fn drop(&mut self) {
        model_info(0.0);
    }
}
