// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Exercise the production job control at distinct private-Rayon boundaries.

use super::*;
use crate::inference::semantic_classifier::execution;

#[cfg(target_os = "linux")]
mod followers;

/// A controlled wait before model work or inside a forward that already started.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// Another task occupies the only Rayon thread before embedding.
    Embed,
    /// Another task occupies Rayon after embedding, before ranking.
    Rank,
    /// Tokenization is running but the model forward has not started.
    Tokenize,
    /// Model execution already started and cannot be interrupted.
    Forward,
}

/// Receiver closure and an absolute cutoff are independent stop conditions.
#[derive(Clone, Copy)]
enum Stop {
    /// Simulate disconnect by dropping the existing oneshot receiver.
    Cancel,
    /// Leave the receiver alive so expiry alone must prevent model work.
    Deadline,
}

/// A real shared Rayon pool surrounds controlled embedding and ranking operations.
struct Guarded {
    /// One actual Rayon worker makes the scheduling wait deterministic.
    parallel: Arc<rayon::ThreadPool>,
    /// Which boundary the test holds.
    stage: Stage,
    /// Announces that the admitted job reached the intended boundary.
    arrived: std::sync::mpsc::Sender<()>,
    /// Releases occupied Rayon capacity, tokenization or a started forward.
    release: Arc<Barrier>,
    /// Actual model-forward calls, excluding tokenization and queueing.
    embeds: Arc<AtomicUsize>,
    /// Actual ranking calls.
    ranks: Arc<AtomicUsize>,
}

impl Guarded {
    /// Hold the only Rayon thread before a later install can run.
    fn occupy(&self) {
        let entered = Arc::new(Barrier::new(2));
        let signal = Arc::clone(&entered);
        let release = Arc::clone(&self.release);
        self.parallel.spawn(move || {
            signal.wait();
            release.wait();
        });
        entered.wait();
    }

    /// Tokenization completes before the second check and the native forward.
    fn forward(&self, blocked: bool) -> Result<Embedding, ClassifyError> {
        if blocked && self.stage == Stage::Tokenize {
            self.arrived.send(()).unwrap();
            self.release.wait();
        }
        execution::check()?;
        self.embeds.fetch_add(1, Ordering::SeqCst);
        if blocked && self.stage == Stage::Forward {
            self.arrived.send(()).unwrap();
            self.release.wait();
        }
        Ok(Embedding::new(vec![1.0]))
    }
}

impl ClassifierRuntime for Guarded {
    fn metadata(&self) -> RuntimeMetadata {
        metadata()
    }

    fn embed(&self, input: &ClassificationInput) -> Result<Embedding, ClassifyError> {
        let blocked = input.text == "blocked";
        if blocked && self.stage == Stage::Embed {
            self.arrived.send(()).unwrap();
        }
        let embedding = execution::run(&self.parallel, || self.forward(blocked))?;
        if blocked && self.stage == Stage::Rank {
            self.occupy();
        }
        Ok(embedding)
    }

    fn rank(&self, _embedding: &Embedding, input: &ClassificationInput) -> Result<ClassificationResult, ClassifyError> {
        if input.text == "blocked" && self.stage == Stage::Rank {
            self.arrived.send(()).unwrap();
        }
        execution::run(&self.parallel, || {
            self.ranks.fetch_add(1, Ordering::SeqCst);
            Ok(answer())
        })
    }
}

/// Keep observations independent of the runtime owned by the actual executor.
struct Case {
    /// Runtime enters a real one-thread Rayon context like the production adapter.
    runtime: Guarded,
    /// Bounded wait avoids a hanging test when execution does not reach the gate.
    arrived: std::sync::mpsc::Receiver<()>,
}

impl Case {
    /// Occupy capacity before enqueueing only for the embedding-wait scenario.
    fn new(stage: Stage) -> Self {
        let (sender, arrived) = std::sync::mpsc::channel();
        let runtime = Guarded {
            parallel: Arc::new(rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap()),
            stage,
            arrived: sender,
            release: Arc::new(Barrier::new(2)),
            embeds: Arc::new(AtomicUsize::new(0)),
            ranks: Arc::new(AtomicUsize::new(0)),
        };
        if stage == Stage::Embed {
            runtime.occupy();
        }
        Self { runtime, arrived }
    }
}

/// Expiry is tested with a live receiver, cancellation with a future cutoff.
async fn stop_waiter(
    receiver: oneshot::Receiver<ComplexityEvidence>,
    deadline: Instant,
    stop: Stop,
    release: &Barrier,
    pool: &Executor,
) {
    match stop {
        Stop::Cancel => {
            drop(receiver);
            assert_eq!(pool.admitted(), 1);
            assert!(enqueue(pool, "excess").is_err());
            release.wait();
        },
        Stop::Deadline => {
            let mut receiver = receiver;
            assert!(
                tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), &mut receiver)
                    .await
                    .is_err()
            );
            assert_eq!(pool.admitted(), 1);
            assert!(enqueue(pool, "excess").is_err());
            release.wait();
            assert!(matches!(
                receiver.await.unwrap(),
                ComplexityEvidence::Failed {
                    failure: ClassificationFailure::Timeout,
                    ..
                }
            ));
        },
    }
}

/// Both Rayon installs and the post-tokenizer forward boundary share job control.
async fn check_boundary(stage: Stage, stop: Stop) {
    let case = Case::new(stage);
    let embeds = Arc::clone(&case.runtime.embeds);
    let ranks = Arc::clone(&case.runtime.ranks);
    let release = Arc::clone(&case.runtime.release);
    let metrics = Metrics::new();
    let service = llm_d_sc::classify::ServiceCore::with_metrics(case.runtime, metrics.clone());
    let pool = Executor::spawn(service, metrics, 1, 1).unwrap();
    let budget = match stop {
        Stop::Cancel => Duration::from_secs(5),
        Stop::Deadline => Duration::from_millis(200),
    };
    let deadline = Instant::now() + budget;
    let receiver = pool
        .try_enqueue(body("blocked"), ContextCompleteness::Full, deadline)
        .unwrap();
    case.arrived.recv_timeout(Duration::from_secs(3)).unwrap();
    assert_eq!(pool.admitted(), 1);
    assert!(enqueue(&pool, "excess").is_err());
    stop_waiter(receiver, deadline, stop, &release, &pool).await;
    capacity(&pool, 1).await;
    assert_eq!(
        embeds.load(Ordering::SeqCst),
        usize::from(matches!(stage, Stage::Rank | Stage::Forward))
    );
    assert_eq!(ranks.load(Ordering::SeqCst), 0);
    assert!(matches!(
        enqueue(&pool, "recovered").unwrap().await.unwrap(),
        ComplexityEvidence::Classified(_)
    ));
    let forwards = embeds.load(Ordering::SeqCst);
    assert!(matches!(
        enqueue(&pool, "recovered").unwrap().await.unwrap(),
        ComplexityEvidence::Classified(_)
    ));
    assert_eq!(
        embeds.load(Ordering::SeqCst),
        forwards,
        "cache hit repeated a native forward"
    );
    drop(pool);
}

#[tokio::test]
async fn cancellation_skips_embed_rank_and_post_tokenizer_work() {
    for stage in [Stage::Embed, Stage::Rank, Stage::Tokenize] {
        check_boundary(stage, Stop::Cancel).await;
    }
}

#[tokio::test]
async fn expiry_skips_embed_rank_and_post_tokenizer_work() {
    for stage in [Stage::Embed, Stage::Rank, Stage::Tokenize] {
        check_boundary(stage, Stop::Deadline).await;
    }
}

#[tokio::test]
async fn running_rayon_forward_retains_admission_after_cancel_or_expiry() {
    for stop in [Stop::Cancel, Stop::Deadline] {
        check_boundary(Stage::Forward, stop).await;
    }
}
