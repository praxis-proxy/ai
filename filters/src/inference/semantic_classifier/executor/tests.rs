// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Controlled extraction, inference and startup failures in the actual AI pool.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::indexing_slicing,
    reason = "controlled native pool failures and request-boundary assertions"
)]

use std::{sync::Barrier, time::Duration};

use llm_d_sc::classify::{ClassificationInput, ClassificationResult, ClassifyError, Embedding};

use super::*;
use crate::inference::semantic_classifier::tests::{answer, metadata};

mod boundaries;

/// A controlled model forward, independent of the caller and async executor.
struct Runtime {
    /// Actual calls crossing the native-forward boundary.
    starts: Arc<AtomicUsize>,
    /// Optional rendezvous holds running inference after waiter cancellation.
    gate: Option<(Arc<Barrier>, Arc<Barrier>)>,
    /// Weak observations prove failed startup releases the model owner.
    owner: Arc<()>,
}

impl ClassifierRuntime for Runtime {
    fn metadata(&self) -> RuntimeMetadata {
        metadata()
    }

    fn embed(&self, _input: &ClassificationInput) -> Result<Embedding, ClassifyError> {
        Err(ClassifyError::Unavailable("unused test embedding".into()))
    }

    fn rank(
        &self,
        _embedding: &Embedding,
        _input: &ClassificationInput,
    ) -> Result<ClassificationResult, ClassifyError> {
        Ok(answer())
    }

    fn classify(&self, input: ClassificationInput) -> Result<ClassificationResult, ClassifyError> {
        self.starts.fetch_add(1, Ordering::SeqCst);
        if input.text == "blocking"
            && let Some((entered, release)) = &self.gate
        {
            entered.wait();
            release.wait();
        }
        Ok(answer())
    }
}

/// Independent observations for one concrete pool; no global tests share state.
struct Fixture {
    /// Native forwards started by the shared mock runtime.
    starts: Arc<AtomicUsize>,
    /// Extractor entry count distinguishes admission from work that ran.
    parsed: Arc<AtomicUsize>,
    /// Expected workers and test rendezvous at the forward boundary.
    entered: Arc<Barrier>,
    /// Releases the controlled forward or parse after assertions.
    release: Arc<Barrier>,
    /// Real native counters, shared with the pool being tested.
    metrics: Metrics,
}

impl Fixture {
    /// Size both rendezvous points to the intended number of active workers.
    fn new(workers: usize) -> Self {
        Self {
            starts: Arc::new(AtomicUsize::new(0)),
            parsed: Arc::new(AtomicUsize::new(0)),
            entered: Arc::new(Barrier::new(workers + 1)),
            release: Arc::new(Barrier::new(workers + 1)),
            metrics: Metrics::new(),
        }
    }

    /// Keep model lifetime and forward control independent of request waiters.
    fn runtime(&self, blocked: bool) -> Runtime {
        Runtime {
            starts: Arc::clone(&self.starts),
            gate: blocked.then(|| (Arc::clone(&self.entered), Arc::clone(&self.release))),
            owner: Arc::new(()),
        }
    }

    /// Use the production extractor while observing whether it ever starts.
    fn pool(&self, bound: usize, workers: usize) -> Executor {
        let parsed = Arc::clone(&self.parsed);
        Executor::start(
            self.runtime(true),
            self.metrics.clone(),
            Limits { bound, workers },
            move |raw| {
                parsed.fetch_add(1, Ordering::SeqCst);
                input::extract(raw)
            },
            spawn_worker,
        )
        .unwrap()
    }
}

/// Reuse actual JSON extraction; the body retains normal message semantics.
fn body(text: &str) -> Bytes {
    serde_json::to_vec(&serde_json::json!({"messages":[{"role":"user","content":text}]}))
        .unwrap()
        .into()
}

/// Admit a normal full-context request with enough budget for controlled gates.
fn enqueue(pool: &Executor, text: &str) -> Result<oneshot::Receiver<ComplexityEvidence>, Full> {
    pool.try_enqueue(
        body(text),
        ContextCompleteness::Full,
        Instant::now() + Duration::from_secs(5),
    )
}

/// Bound failure waits without using timing as a performance assertion.
async fn capacity(pool: &Executor, expected: usize) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while pool.permits.available_permits() != expected {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn four_running_forwards_retain_admission_after_waiter_cancellation() {
    let f = Fixture::new(4);
    let pool = f.pool(4, 4);
    let receivers: Vec<_> = (0..4).map(|_| enqueue(&pool, "blocking").unwrap()).collect();
    f.entered.wait();
    drop(receivers);
    assert_eq!(f.starts.load(Ordering::SeqCst), 4);
    assert_eq!(pool.workers(), 4);
    assert_eq!(pool.bound(), 4);
    assert_eq!(pool.max_admitted(), 4);
    assert!(enqueue(&pool, "excess").is_err());
    f.release.wait();
    capacity(&pool, 4).await;
    assert!(matches!(
        enqueue(&pool, "recovered").unwrap().await.unwrap(),
        ComplexityEvidence::Classified(_)
    ));
    drop(pool);
}

#[tokio::test(flavor = "current_thread")]
async fn canceled_queued_jobs_never_parse_or_run_inference() {
    let f = Fixture::new(1);
    let pool = f.pool(4, 1);
    let running = enqueue(&pool, "blocking").unwrap();
    f.entered.wait();
    let queued: Vec<_> = (0..3).map(|_| enqueue(&pool, "queued").unwrap()).collect();
    assert_eq!(pool.admitted(), 4);
    assert_eq!(pool.queued(), 3);
    assert!(enqueue(&pool, "excess").is_err());
    drop(queued);
    f.release.wait();
    running.await.unwrap();
    capacity(&pool, 4).await;
    assert_eq!(pool.admitted(), 0);
    assert_eq!(pool.queued(), 0);
    assert_eq!(f.metrics.snapshot().queued_cancelled, 3);
    assert_eq!(f.parsed.load(Ordering::SeqCst), 1);
    assert_eq!(f.starts.load(Ordering::SeqCst), 1);
    drop(pool);
}

#[tokio::test(flavor = "current_thread")]
async fn expired_queued_job_never_parses_or_runs_inference() {
    let f = Fixture::new(1);
    let pool = f.pool(2, 1);
    let running = enqueue(&pool, "blocking").unwrap();
    f.entered.wait();
    let deadline = Instant::now() + Duration::from_millis(5);
    let queued = pool
        .try_enqueue(body("expired"), ContextCompleteness::Full, deadline)
        .unwrap();
    tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)).await;
    f.release.wait();
    assert!(matches!(
        queued.await.unwrap(),
        ComplexityEvidence::Failed {
            failure: ClassificationFailure::Timeout,
            ..
        }
    ));
    running.await.unwrap();
    capacity(&pool, 2).await;
    assert_eq!(f.metrics.snapshot().queued_expired, 1);
    assert_eq!(f.parsed.load(Ordering::SeqCst), 1);
    assert_eq!(f.starts.load(Ordering::SeqCst), 1);
    drop(pool);
}

/// Test-only ownership of a controlled extraction boundary.
type TestExtraction = Box<dyn Fn(&[u8]) -> Result<String, NotAttemptedReason> + Send + Sync>;

/// Blocks precisely the first extraction and signals entry without Tokio work.
fn blocked_extractor(f: &Fixture) -> (TestExtraction, oneshot::Receiver<()>) {
    let (entered, observed) = oneshot::channel();
    let entered = Mutex::new(Some(entered));
    let release = Arc::clone(&f.release);
    let parsed = Arc::clone(&f.parsed);
    (
        Box::new(move |raw| {
            if parsed.fetch_add(1, Ordering::SeqCst) == 0 {
                entered.lock().unwrap().take().unwrap().send(()).unwrap();
                release.wait();
            }
            input::extract(raw)
        }),
        observed,
    )
}

#[tokio::test(flavor = "current_thread")]
async fn blocked_parse_allows_unrelated_work_and_retains_permit_past_deadline() {
    let f = Fixture::new(1);
    let (extract, entered) = blocked_extractor(&f);
    let pool = Executor::start(
        f.runtime(false),
        f.metrics.clone(),
        Limits { bound: 1, workers: 1 },
        extract,
        spawn_worker,
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(1);
    let receiver = pool
        .try_enqueue(body("parse"), ContextCompleteness::Full, deadline)
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), entered)
        .await
        .unwrap()
        .unwrap();
    // The parser is still blocked, yet an unrelated task on the only Tokio thread runs.
    assert_eq!(tokio::spawn(async { 7 }).await.unwrap(), 7);
    assert!(
        tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), receiver)
            .await
            .is_err()
    );
    assert_eq!(pool.permits.available_permits(), 0);
    assert!(enqueue(&pool, "excess").is_err());
    f.release.wait();
    capacity(&pool, 1).await;
    assert_eq!(f.starts.load(Ordering::SeqCst), 0);
    assert!(matches!(
        enqueue(&pool, "retry").unwrap().await.unwrap(),
        ComplexityEvidence::Classified(_)
    ));
    drop(pool);
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_during_parse_does_not_release_admission_or_start_a_forward() {
    let f = Fixture::new(1);
    let (extract, entered) = blocked_extractor(&f);
    let pool = Executor::start(
        f.runtime(false),
        f.metrics.clone(),
        Limits { bound: 1, workers: 1 },
        extract,
        spawn_worker,
    )
    .unwrap();
    let receiver = enqueue(&pool, "parse").unwrap();
    entered.await.unwrap();
    drop(receiver);
    assert_eq!(pool.permits.available_permits(), 0);
    assert!(enqueue(&pool, "excess").is_err());
    f.release.wait();
    capacity(&pool, 1).await;
    assert_eq!(f.starts.load(Ordering::SeqCst), 0);
    assert!(matches!(
        enqueue(&pool, "retry").unwrap().await.unwrap(),
        ComplexityEvidence::Classified(_)
    ));
    drop(pool);
}

#[tokio::test(flavor = "current_thread")]
async fn declined_extraction_releases_capacity_without_calling_the_model() {
    let f = Fixture::new(1);
    let pool = f.pool(1, 1);
    let receiver = pool
        .try_enqueue(
            Bytes::from_static(b"not JSON"),
            ContextCompleteness::Full,
            Instant::now() + Duration::from_secs(1),
        )
        .unwrap();
    assert!(matches!(
        receiver.await.unwrap(),
        ComplexityEvidence::NotAttempted(NotAttemptedReason::UnsupportedInput)
    ));
    assert_eq!(f.starts.load(Ordering::SeqCst), 0);
    assert_eq!(pool.permits.available_permits(), 1);
    assert!(matches!(
        enqueue(&pool, "retry").unwrap().await.unwrap(),
        ComplexityEvidence::Classified(_)
    ));
    drop(pool);
}

#[test]
fn second_worker_failure_joins_partial_pool_releases_model_and_allows_retry() {
    let f = Fixture::new(1);
    let runtime = f.runtime(false);
    let owner = Arc::downgrade(&runtime.owner);
    let finished = Arc::new(AtomicUsize::new(0));
    let completed = Arc::clone(&finished);
    let error = Executor::start(
        runtime,
        f.metrics.clone(),
        Limits { bound: 4, workers: 4 },
        input::extract,
        move |index, work| {
            if index == 1 {
                return Err(io::Error::other("injected second worker failure"));
            }
            let completed = Arc::clone(&completed);
            spawn_worker(
                index,
                Box::new(move || {
                    work();
                    completed.fetch_add(1, Ordering::SeqCst);
                }),
            )
        },
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("second worker failure"));
    assert_eq!(finished.load(Ordering::SeqCst), 1);
    assert!(
        owner.upgrade().is_none(),
        "failed startup retained the model or a worker"
    );
    let retried = Executor::spawn(f.runtime(false), f.metrics.clone(), 4, 4).unwrap();
    assert_eq!(retried.workers(), 4);
    drop(retried);
}

/// A concrete previous pipeline still returns its normal terminal response.
struct Previous;

#[async_trait::async_trait]
impl praxis_filter::HttpFilter for Previous {
    fn name(&self) -> &'static str {
        "test_previous"
    }

    async fn on_request(
        &self,
        _ctx: &mut praxis_filter::HttpFilterContext<'_>,
    ) -> Result<praxis_filter::FilterAction, praxis_filter::FilterError> {
        Ok(praxis_filter::FilterAction::TerminalResponse(Box::new(
            praxis_filter::TerminalResponse::new(200).with_body("previous"),
        )))
    }
}

/// The real-model regression uses the real registry/pipeline builder and runtime.
pub(in crate::inference::semantic_classifier) fn previous_pipeline()
-> (praxis_filter::FilterRegistry, praxis_filter::FilterPipeline) {
    use praxis_filter::{FilterEntry, FilterFactory, FilterPipeline, FilterRegistry};
    let mut registry = FilterRegistry::with_builtins();
    registry
        .register(
            "test_previous",
            FilterFactory::Http(Arc::new(|_| Ok(Box::new(Previous)))),
        )
        .unwrap();
    registry
        .register(
            "semantic_classifier",
            FilterFactory::Http(Arc::new(super::super::SemanticClassifierFilter::from_config)),
        )
        .unwrap();
    let mut previous: Vec<FilterEntry> = serde_yaml::from_str("- filter: test_previous").unwrap();
    let previous = FilterPipeline::build(&mut previous, &registry).unwrap();
    (registry, previous)
}

/// A rejected candidate must leave the previously built pipeline usable.
pub(in crate::inference::semantic_classifier) async fn assert_previous_serves(
    previous: &praxis_filter::FilterPipeline,
) {
    let request = crate::test_utils::make_request(http::Method::GET, "/ordinary");
    let mut ctx = crate::test_utils::make_filter_context(&request);
    let praxis_filter::FilterAction::TerminalResponse(response) =
        previous.execute_http_request(&mut ctx).await.unwrap()
    else {
        panic!("previous pipeline stopped serving")
    };
    assert_eq!(response.status, 200);
    assert_eq!(response.body.as_deref(), Some(b"previous".as_slice()));
}

/// The real-model regression rejects partial workers and retries pipeline enable.
pub(in crate::inference::semantic_classifier) async fn assert_failed_enable_preserves_pipeline(
    cfg: &serde_yaml::Value,
) {
    use praxis_filter::{FilterEntry, FilterPipeline};
    let (registry, previous) = previous_pipeline();
    let mut candidate = cfg.clone();
    candidate["filter"] = "semantic_classifier".into();
    let mut candidate: Vec<FilterEntry> = vec![serde_yaml::from_value(candidate).unwrap()];
    FAIL_START_AT.set(Some(1));
    let failed = FilterPipeline::build(&mut candidate, &registry);
    FAIL_START_AT.set(None);
    let error = failed.err().unwrap().to_string();
    assert!(
        error.contains("cannot start workers") && error.contains("injected worker startup failure"),
        "{error}"
    );
    assert_previous_serves(&previous).await;
    {
        let slot = resident::RESIDENT.lock().unwrap();
        assert!(slot.0.upgrade().is_none() && slot.1.upgrade().is_none());
        drop(slot);
    }
    let retried = FilterPipeline::build(&mut candidate, &registry).unwrap();
    assert!(retried.contains_filter("semantic_classifier"));
    drop(retried);
    tokio::time::timeout(Duration::from_secs(5), async {
        while resident::RESIDENT.lock().unwrap().1.upgrade().is_some() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}
