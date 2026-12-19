// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Exercise the real native executor, controlling when forwards enter and leave.
#![cfg(feature = "llmd-semantic-classifier")]

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "test assertion conveniences")]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests")]
mod tests {

    use std::{
        collections::HashMap,
        sync::{
            Arc, Barrier,
            atomic::{AtomicUsize, Ordering},
        },
        time::{Duration, Instant},
    };

    use llm_d_sc::{
        classify::{
            ClassificationInput, ClassificationResult, ClassifierRuntime, ClassifyError, ClassifyService,
            ContextCompleteness, Embedding, RuntimeMetadata,
        },
        handoff::InferenceExecutor,
        metrics::Metrics,
    };

    /// A real native worker is held at an observable forward boundary.
    struct Controlled {
        /// Notifies the test when all expected workers entered inference.
        entered: Arc<Barrier>,
        /// Stops a running forward independently of its request waiter.
        release: Arc<Barrier>,
        /// Counts inference starts, excluding native queued skips.
        starts: Arc<AtomicUsize>,
        /// Weight-free backend, with the actual native executor around it.
        inner: ClassifyService,
    }

    impl ClassifierRuntime for Controlled {
        fn metadata(&self) -> RuntimeMetadata {
            self.inner.metadata()
        }

        fn embed(&self, input: &ClassificationInput) -> Result<Embedding, ClassifyError> {
            self.inner.embed(input)
        }

        fn rank(
            &self,
            embedding: &Embedding,
            input: &ClassificationInput,
        ) -> Result<ClassificationResult, ClassifyError> {
            self.inner.rank(embedding, input)
        }

        fn classify(&self, input: ClassificationInput) -> Result<ClassificationResult, ClassifyError> {
            self.starts.fetch_add(1, Ordering::SeqCst);
            if input.text == "blocking" {
                self.entered.wait();
                self.release.wait();
            }
            self.inner.classify(input)
        }
    }

    /// Test-owned barriers and counters; no scheduling sleeps are required.
    struct Fixture {
        /// Inference entry rendezvous, including the test thread.
        entered: Arc<Barrier>,
        /// Inference release rendezvous, including the test thread.
        release: Arc<Barrier>,
        /// Actual forward starts, not admitted requests.
        starts: Arc<AtomicUsize>,
        /// Native queued-cancel and queued-expiry counters.
        metrics: Metrics,
    }

    impl Fixture {
        /// Construct a controlled native worker pool and its independent controls.
        fn new(bound: usize, workers: usize) -> (Self, InferenceExecutor<Controlled>) {
            let fixture = Self {
                entered: Arc::new(Barrier::new(workers + 1)),
                release: Arc::new(Barrier::new(workers + 1)),
                starts: Arc::new(AtomicUsize::new(0)),
                metrics: Metrics::new(),
            };
            let runtime = Controlled {
                entered: Arc::clone(&fixture.entered),
                release: Arc::clone(&fixture.release),
                starts: Arc::clone(&fixture.starts),
                inner: ClassifyService::from_synthetic_fixtures(),
            };
            let executor = InferenceExecutor::spawn_with_workers(runtime, fixture.metrics.clone(), bound, workers);
            (fixture, executor)
        }
    }

    /// Use text as the synthetic job identity, without request/session metadata.
    fn input(text: &str) -> ClassificationInput {
        ClassificationInput {
            text: text.to_owned(),
            requested_signals: vec!["sensitivity".to_owned()],
            session_metadata: HashMap::default(),
            context_completeness: ContextCompleteness::Full,
        }
    }

    /// Fail promptly when a native worker transition never occurs.
    fn wait_until(condition: impl Fn() -> bool) {
        let cutoff = Instant::now() + Duration::from_secs(5);
        while !condition() {
            assert!(Instant::now() < cutoff, "worker transition timed out");
            std::thread::yield_now();
        }
    }

    #[test]
    fn four_parallel_running_jobs_retain_capacity_after_waiters_cancel() {
        let (fixture, executor) = Fixture::new(4, 4);
        let receivers: Vec<_> = (0..4)
            .map(|_| executor.try_enqueue(input("blocking")).unwrap())
            .collect();
        fixture.entered.wait();
        drop(receivers);
        assert_eq!(executor.workers(), 4);
        assert_eq!(fixture.starts.load(Ordering::SeqCst), 4);
        assert!(executor.try_enqueue(input("excess")).is_err());
        assert_eq!(executor.max_admitted(), 4);
        fixture.release.wait();
    }

    #[test]
    fn canceled_queued_jobs_never_start_and_capacity_recovers() {
        let (fixture, executor) = Fixture::new(4, 1);
        let running = executor.try_enqueue(input("blocking")).unwrap();
        fixture.entered.wait();
        let queued: Vec<_> = (0..3).map(|_| executor.try_enqueue(input("queued")).unwrap()).collect();
        assert!(executor.try_enqueue(input("excess")).is_err());
        drop(queued);
        fixture.release.wait();
        wait_until(|| fixture.metrics.snapshot().queued_cancelled == 3);
        assert_eq!(fixture.starts.load(Ordering::SeqCst), 1);
        drop(running);
        assert!(executor.try_enqueue(input("recovered")).is_ok());
    }

    #[test]
    fn expired_queued_job_reports_deadline_without_starting_inference() {
        let (fixture, executor) = Fixture::new(2, 1);
        let running = executor.try_enqueue(input("blocking")).unwrap();
        fixture.entered.wait();
        let expired = executor
            .try_enqueue_with_deadline(input("expired"), Some(Instant::now() - Duration::from_millis(1)))
            .unwrap();
        fixture.release.wait();
        let result = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(expired)
            .unwrap();
        assert!(matches!(result, Err(ClassifyError::RequestExpired)));
        wait_until(|| fixture.metrics.snapshot().queued_expired == 1);
        assert_eq!(fixture.starts.load(Ordering::SeqCst), 1);
        drop(running);
    }
}
