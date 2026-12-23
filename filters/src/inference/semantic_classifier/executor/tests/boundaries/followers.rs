// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Real upstream single-flight failures must respect each follower's own budget.

use std::path::PathBuf;

use llm_d_sc::classify::ServiceCore;

use super::*;

/// Observe the synchronous cache entry and pause only the first live retry.
struct Observed {
    /// The unmodified production cache/single-flight implementation.
    core: ServiceCore<Guarded>,
    /// Initial leader, initial follower, then retry and cache-hit calls.
    calls: Arc<AtomicUsize>,
    /// Confirms a shared expiry reached a request whose own budget was live.
    shared_expired: Arc<AtomicUsize>,
    /// Native follower thread, observed before entering the actual core.
    follower: std::sync::mpsc::Sender<PathBuf>,
    /// Announces a retry without blocking the async observer.
    retry: mpsc::UnboundedSender<()>,
    /// The test can inspect admission before allowing the retry to continue.
    resume: Option<Mutex<std::sync::mpsc::Receiver<()>>>,
}

impl ClassifierRuntime for Observed {
    fn metadata(&self) -> RuntimeMetadata {
        self.core.metadata()
    }

    fn embed(&self, input: &ClassificationInput) -> Result<Embedding, ClassifyError> {
        self.core.embed(input)
    }

    fn rank(&self, embedding: &Embedding, input: &ClassificationInput) -> Result<ClassificationResult, ClassifyError> {
        self.core.rank(embedding, input)
    }

    fn classify(&self, input: ClassificationInput) -> Result<ClassificationResult, ClassifyError> {
        let attempt = self.calls.fetch_add(1, Ordering::SeqCst);
        if attempt == 1 {
            self.follower
                .send(std::fs::read_link("/proc/thread-self").unwrap())
                .unwrap();
        }
        if attempt == 2
            && let Some(resume) = &self.resume
        {
            self.retry.send(()).unwrap();
            let resumed = resume.lock().unwrap().recv_timeout(Duration::from_secs(3));
            if resumed.is_err() {
                return Err(ClassifyError::RequestExpired);
            }
        }
        let answer = self.core.classify(input);
        if matches!(answer, Err(ClassifyError::RequestExpired)) && execution::check().is_ok() {
            self.shared_expired.fetch_add(1, Ordering::SeqCst);
        }
        answer
    }
}

/// Always release occupied Rayon capacity, including when a regression assertion fails.
struct Occupied(Option<Arc<Barrier>>);

impl Occupied {
    /// Release the test-only blocker once.
    fn release(&mut self) {
        if let Some(gate) = self.0.take() {
            gate.wait();
        }
    }
}

impl Drop for Occupied {
    fn drop(&mut self) {
        self.release();
    }
}

/// This core has no other blocking path before its follower condvar; verify coalescing again afterward.
async fn joined_flight(thread: PathBuf) {
    let stat = std::path::Path::new("/proc").join(thread).join("stat");
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let row = std::fs::read_to_string(&stat).unwrap();
            if row.rsplit_once(") ").unwrap().1.split_whitespace().next() == Some("S") {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

/// Preserve each endpoint's original cutoff while inducing one shared leader failure.
struct Flight {
    /// Real executor and upstream single-flight core.
    pool: Executor,
    /// Leader receiver stays open for deadline-only scenarios.
    leader: Option<oneshot::Receiver<ComplexityEvidence>>,
    /// Live or stopped follower of the exact same uncached input.
    follower: Option<oneshot::Receiver<ComplexityEvidence>>,
    /// Leader's original absolute cutoff.
    leader_deadline: Instant,
    /// Follower's separate original absolute cutoff.
    follower_deadline: Instant,
    /// Release Rayon even if the assertion path fails.
    occupied: Occupied,
    /// Native forwards, excluding canceled attempts before execution.
    embeds: Arc<AtomicUsize>,
    /// Number of calls entering the actual `ServiceCore`.
    calls: Arc<AtomicUsize>,
    /// Shared expiry observed while the follower was still live.
    shared_expired: Arc<AtomicUsize>,
    /// Proves an actual coalesced result was consumed.
    metrics: Metrics,
    /// Observe and then resume the follower's retry.
    retry: mpsc::UnboundedReceiver<()>,
    /// Sending resumes the paused live retry; dropping also releases it.
    resume: std::sync::mpsc::Sender<()>,
    /// Retain the backend's arrival receiver across its retry.
    _arrived: std::sync::mpsc::Receiver<()>,
}

impl Flight {
    /// Fill Rayon, admit the leader, then wait until the second request joins its real flight.
    async fn new(leader_stop: Stop, follower_stop: bool) -> Self {
        let case = Case::new(Stage::Embed);
        let occupied = Occupied(Some(Arc::clone(&case.runtime.release)));
        let embeds = Arc::clone(&case.runtime.embeds);
        let calls = Arc::new(AtomicUsize::new(0));
        let shared_expired = Arc::new(AtomicUsize::new(0));
        let metrics = Metrics::new();
        let (thread_tx, thread_rx) = std::sync::mpsc::channel();
        let (retry_tx, retry) = mpsc::unbounded_channel();
        let (resume, resume_rx) = std::sync::mpsc::channel();
        let core = Observed {
            core: ServiceCore::with_metrics(case.runtime, metrics.clone()),
            calls: Arc::clone(&calls),
            shared_expired: Arc::clone(&shared_expired),
            follower: thread_tx,
            retry: retry_tx,
            resume: (!follower_stop).then(|| Mutex::new(resume_rx)),
        };
        let pool = Executor::spawn(core, metrics.clone(), 2, 2).unwrap();
        let now = Instant::now();
        let leader_deadline = now
            + match leader_stop {
                Stop::Cancel => Duration::from_secs(10),
                Stop::Deadline => Duration::from_millis(500),
            };
        let follower_deadline = now
            + if follower_stop {
                Duration::from_millis(500)
            } else {
                Duration::from_secs(10)
            };
        let leader = Some(
            pool.try_enqueue(body("blocked"), ContextCompleteness::Full, leader_deadline)
                .unwrap(),
        );
        case.arrived.recv_timeout(Duration::from_secs(3)).unwrap();
        let follower = Some(
            pool.try_enqueue(body("blocked"), ContextCompleteness::Full, follower_deadline)
                .unwrap(),
        );
        joined_flight(thread_rx.recv_timeout(Duration::from_secs(3)).unwrap()).await;
        assert_eq!(pool.admitted(), 2);
        assert!(enqueue(&pool, "excess").is_err());
        Self {
            pool,
            leader,
            follower,
            leader_deadline,
            follower_deadline,
            occupied,
            embeds,
            calls,
            shared_expired,
            metrics,
            retry,
            resume,
            _arrived: case.arrived,
        }
    }

    /// Stop one endpoint without changing its control deadline or replacing its permit.
    async fn stop(receiver: &mut Option<oneshot::Receiver<ComplexityEvidence>>, cutoff: Instant, stop: Stop) {
        match stop {
            Stop::Cancel => drop(receiver.take()),
            Stop::Deadline => assert!(
                tokio::time::timeout_at(tokio::time::Instant::from_std(cutoff), receiver.as_mut().unwrap())
                    .await
                    .is_err()
            ),
        }
    }

    /// An open expired receiver must receive a timeout, independent of disconnect.
    async fn check_stopped(receiver: Option<oneshot::Receiver<ComplexityEvidence>>) {
        if let Some(receiver) = receiver {
            assert!(matches!(
                receiver.await.unwrap(),
                ComplexityEvidence::Failed {
                    failure: ClassificationFailure::Timeout,
                    ..
                }
            ));
        }
    }
}

/// A live follower must recover from either cancellation or expiry of its flight leader.
async fn live_follower(leader_stop: Stop) {
    let mut flight = Flight::new(leader_stop, false).await;
    Flight::stop(&mut flight.leader, flight.leader_deadline, leader_stop).await;
    flight.occupied.release();
    tokio::time::timeout(Duration::from_secs(3), async {
        tokio::select! {
            signal = flight.retry.recv() => assert_eq!(signal, Some(())),
            result = flight.follower.as_mut().unwrap() => panic!("live follower completed before retry: {result:?}"),
        }
    })
    .await
    .unwrap();
    Flight::check_stopped(flight.leader.take()).await;
    capacity(&flight.pool, 1).await;
    assert_eq!(
        flight.pool.admitted(),
        1,
        "retry must retain the follower's existing slot"
    );
    assert_eq!(flight.pool.max_admitted(), 2);
    flight.resume.send(()).unwrap();
    assert!(matches!(
        flight.follower.take().unwrap().await.unwrap(),
        ComplexityEvidence::Classified(_)
    ));
    capacity(&flight.pool, 2).await;
    assert_eq!(flight.shared_expired.load(Ordering::SeqCst), 1);
    assert!(flight.metrics.snapshot().cache_coalesced >= 1);
    assert_eq!(flight.embeds.load(Ordering::SeqCst), 1);
    assert!(matches!(
        enqueue(&flight.pool, "blocked").unwrap().await.unwrap(),
        ComplexityEvidence::Classified(_)
    ));
    assert_eq!(
        flight.embeds.load(Ordering::SeqCst),
        1,
        "healthy follower result must populate the cache"
    );
    drop(flight);
}

#[tokio::test]
async fn cancelled_leader_does_not_timeout_live_follower() {
    live_follower(Stop::Cancel).await;
}

#[tokio::test]
async fn expired_leader_does_not_timeout_live_follower() {
    live_follower(Stop::Deadline).await;
}

#[tokio::test]
async fn stopped_followers_do_not_retry_cancelled_leader() {
    for stop in [Stop::Cancel, Stop::Deadline] {
        let mut flight = Flight::new(Stop::Cancel, true).await;
        Flight::stop(&mut flight.leader, flight.leader_deadline, Stop::Cancel).await;
        Flight::stop(&mut flight.follower, flight.follower_deadline, stop).await;
        flight.occupied.release();
        Flight::check_stopped(flight.follower.take()).await;
        capacity(&flight.pool, 2).await;
        assert_eq!(flight.calls.load(Ordering::SeqCst), 2);
        assert_eq!(flight.embeds.load(Ordering::SeqCst), 0);
        assert!(flight.metrics.snapshot().cache_coalesced >= 1);
        drop(flight);
    }
}

/// Inject repeated shared expiry or an unrelated permanent error at the service boundary.
struct Failing {
    /// Count attempts independently of whether an error reaches a waiter.
    calls: Arc<AtomicUsize>,
    /// Only the shared-expiry error is eligible for retry.
    expired: bool,
}

impl ClassifierRuntime for Failing {
    fn metadata(&self) -> RuntimeMetadata {
        metadata()
    }

    fn embed(&self, _input: &ClassificationInput) -> Result<Embedding, ClassifyError> {
        Err(ClassifyError::NotReady)
    }

    fn rank(
        &self,
        _embedding: &Embedding,
        _input: &ClassificationInput,
    ) -> Result<ClassificationResult, ClassifyError> {
        Err(ClassifyError::NotReady)
    }

    fn classify(&self, _input: ClassificationInput) -> Result<ClassificationResult, ClassifyError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(if self.expired {
            ClassifyError::RequestExpired
        } else {
            ClassifyError::Unavailable("injected failure".into())
        })
    }
}

#[tokio::test]
async fn repeated_shared_expiry_stops_at_original_deadline() {
    let calls = Arc::new(AtomicUsize::new(0));
    let pool = Executor::spawn(
        Failing {
            calls: Arc::clone(&calls),
            expired: true,
        },
        Metrics::new(),
        1,
        1,
    )
    .unwrap();
    let cutoff = Instant::now() + Duration::from_millis(200);
    let result = pool
        .try_enqueue(body("retry"), ContextCompleteness::Full, cutoff)
        .unwrap();
    assert!(matches!(
        tokio::time::timeout(Duration::from_secs(2), result)
            .await
            .unwrap()
            .unwrap(),
        ComplexityEvidence::Failed {
            failure: ClassificationFailure::Timeout,
            ..
        }
    ));
    assert!(calls.load(Ordering::SeqCst) > 1);
    capacity(&pool, 1).await;
    drop(pool);
}

#[tokio::test]
async fn other_runtime_errors_are_not_retried() {
    let calls = Arc::new(AtomicUsize::new(0));
    let pool = Executor::spawn(
        Failing {
            calls: Arc::clone(&calls),
            expired: false,
        },
        Metrics::new(),
        1,
        1,
    )
    .unwrap();
    assert!(matches!(
        enqueue(&pool, "error").unwrap().await.unwrap(),
        ComplexityEvidence::Failed {
            failure: ClassificationFailure::Unavailable,
            ..
        }
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    drop(pool);
}
