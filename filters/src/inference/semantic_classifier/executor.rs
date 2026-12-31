// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Fallible bounded execution of extraction and native inference off Tokio.

#[cfg(test)]
pub(super) mod tests;

#[cfg(test)]
std::thread_local! {
    /// Per-construction-thread fault injection cannot affect parallel tests.
    static FAIL_START_AT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

use std::{
    io,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::Instant,
};

use bytes::Bytes;
use llm_d_sc::{
    classify::{ClassifierRuntime, ClassifyError, ContextCompleteness, RuntimeMetadata},
    metrics::{LatencyStage, Metrics},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

use super::{checked_extraction, execution::Control, input, resident, result};
use crate::inference::complexity_policy::{
    ClassificationCause, ClassificationFailure, ComplexityEvidence, NotAttemptedReason,
};

/// A single budget covers queued, parsing and running inference jobs.
pub(super) struct Executor {
    /// Closing the last sender lets existing workers drain and release residency.
    sender: mpsc::Sender<Job>,
    /// Native work retains admission even after its caller stops waiting.
    permits: Arc<Semaphore>,
    /// RAII accounting is independent of response delivery and cancellation.
    counters: Arc<Counters>,
    /// Runtime identity used to reject incompatible reloads.
    workers: usize,
    /// Total admitted work, including jobs currently running.
    bound: usize,
    /// Normal drop detaches; failed construction joins unpublished idle workers.
    _threads: Vec<JoinHandle<()>>,
}

/// Admission was rejected before any extraction or inference began.
#[derive(Debug)]
pub(super) struct Full;

/// Execution width and total admission form one validated runtime identity.
struct Limits {
    /// Maximum queued plus started jobs.
    bound: usize,
    /// Dedicated threads performing extraction and inference.
    workers: usize,
}

/// Fully started resources are published together only on success.
struct StartedWorkers {
    /// Admits work after every thread has started.
    sender: mpsc::Sender<Job>,
    /// Already-started thread handles owned by the completed executor.
    threads: Vec<JoinHandle<()>>,
}

/// No request data or unbounded labels enter these counters.
#[derive(Default)]
struct Counters {
    /// Jobs holding a permit, including canceled work that has already started.
    current: AtomicUsize,
    /// Maximum observed total admitted work.
    max: AtomicUsize,
}

/// Decrement exactly once on every completion, decline and channel error.
struct Admission {
    /// Dropped after the matching counter is decremented.
    _permit: OwnedSemaphorePermit,
    /// Shared with the runtime's bounded observations.
    counters: Arc<Counters>,
}

impl Admission {
    /// Acquire capacity before incrementing counters or publishing a job.
    fn acquire(permits: &Arc<Semaphore>, counters: &Arc<Counters>) -> Result<Self, Full> {
        let admission = Self {
            _permit: Arc::clone(permits).try_acquire_owned().map_err(|_full| Full)?,
            counters: Arc::clone(counters),
        };
        let count = counters.current.fetch_add(1, Ordering::SeqCst) + 1;
        counters.max.fetch_max(count, Ordering::SeqCst);
        Ok(admission)
    }
}

impl Drop for Admission {
    fn drop(&mut self) {
        self.counters.current.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Owned Bytes shares the immutable body allocation with the forwarding path.
struct Job {
    /// Shared immutable HTTP payload, kept alive if its waiter is canceled.
    body: Bytes,
    /// The caller's supported conversation-history contract.
    completeness: ContextCompleteness,
    /// Admission time for the existing native queue-wait histogram.
    queued_at: Instant,
    /// One deadline and reply-closure signal survive internal Rayon scheduling.
    control: Control,
    /// Released only after this job's started work finishes.
    admission: Admission,
}

impl Job {
    /// Work is finished before publishing its result and admitting the next job.
    fn complete(self, evidence: ComplexityEvidence) {
        let Self { control, admission, .. } = self;
        drop(admission);
        control.complete(evidence);
    }
}

impl Executor {
    /// Construction failure leaves no executor threads or model owners behind.
    pub(super) fn spawn<R>(service: R, metrics: Metrics, bound: usize, workers: usize) -> io::Result<Self>
    where
        R: ClassifierRuntime + Send + Sync + 'static,
    {
        Self::start(
            service,
            metrics,
            Limits { bound, workers },
            input::extract,
            spawn_worker,
        )
    }

    /// Dependency injection is limited to construction and the extraction boundary.
    fn start<R, E, F>(
        service: R,
        metrics: Metrics,
        Limits { bound, workers }: Limits,
        extract: E,
        spawn: F,
    ) -> io::Result<Self>
    where
        R: ClassifierRuntime + Send + Sync + 'static,
        E: Fn(&[u8]) -> Result<String, NotAttemptedReason> + Send + Sync + 'static,
        F: FnMut(usize, Box<dyn FnOnce() + Send>) -> io::Result<JoinHandle<()>>,
    {
        if workers == 0 || workers > bound || bound > Semaphore::MAX_PERMITS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid classifier worker/admission bounds",
            ));
        }
        let permits = Arc::new(Semaphore::new(bound));
        let counters = Arc::new(Counters::default());
        let (sender, receiver) = mpsc::channel(bound);
        let worker = Arc::new(Worker::new(service, metrics, extract));
        let StartedWorkers { sender, threads } =
            spawn_workers(&worker, &Arc::new(Mutex::new(receiver)), sender, workers, spawn)?;
        Ok(Self {
            sender,
            permits,
            counters,
            workers,
            bound,
            _threads: threads,
        })
    }

    /// Nonblocking admission owns the same absolute deadline throughout the job.
    pub(super) fn try_enqueue(
        &self,
        body: Bytes,
        completeness: ContextCompleteness,
        deadline: Instant,
    ) -> Result<oneshot::Receiver<ComplexityEvidence>, Full> {
        let admission = Admission::acquire(&self.permits, &self.counters)?;
        let (control, receiver) = Control::new(deadline);
        self.sender
            .try_send(Job {
                body,
                completeness,
                queued_at: Instant::now(),
                control,
                admission,
            })
            .map_err(|_closed| Full)?;
        Ok(receiver)
    }

    /// Configured parallelism, independent of deployment node count.
    pub(super) const fn workers(&self) -> usize {
        self.workers
    }

    /// Total admitted jobs, including extraction and native forwards.
    pub(super) const fn bound(&self) -> usize {
        self.bound
    }

    /// High-water accounting cannot exceed the semaphore's configured capacity.
    pub(super) fn max_admitted(&self) -> usize {
        self.counters.max.load(Ordering::SeqCst)
    }

    /// Includes queued jobs and started work whose caller has stopped waiting.
    pub(super) fn admitted(&self) -> usize {
        self.counters.current.load(Ordering::SeqCst)
    }

    /// Jobs still in the handoff, including canceled jobs awaiting discard.
    pub(super) fn queued(&self) -> usize {
        self.sender.max_capacity() - self.sender.capacity()
    }
}

/// Thread creation remains fallible under the release panic=abort profile.
fn spawn_worker(index: usize, work: Box<dyn FnOnce() + Send>) -> io::Result<JoinHandle<()>> {
    #[cfg(test)]
    if FAIL_START_AT.get() == Some(index) {
        return Err(io::Error::other("injected worker startup failure"));
    }
    thread::Builder::new()
        .name(format!("inference-executor-{index}"))
        .spawn(work)
}

/// No work is published until every worker has started successfully.
fn spawn_workers<R, E, F>(
    worker: &Arc<Worker<R, E>>,
    receiver: &Arc<Mutex<mpsc::Receiver<Job>>>,
    sender: mpsc::Sender<Job>,
    count: usize,
    mut spawn: F,
) -> io::Result<StartedWorkers>
where
    R: ClassifierRuntime + Send + Sync + 'static,
    E: Fn(&[u8]) -> Result<String, NotAttemptedReason> + Send + Sync + 'static,
    F: FnMut(usize, Box<dyn FnOnce() + Send>) -> io::Result<JoinHandle<()>>,
{
    let mut threads = Vec::new();
    threads.try_reserve_exact(count).map_err(io::Error::other)?;
    for index in 0..count {
        let worker = Arc::clone(worker);
        let receiver = Arc::clone(receiver);
        match spawn(index, Box::new(move || worker.serve(&receiver))) {
            Ok(thread) => threads.push(thread),
            Err(error) => {
                drop(sender);
                for thread in threads {
                    let _finished = thread.join();
                }
                return Err(error);
            },
        }
    }
    Ok(StartedWorkers { sender, threads })
}

/// Reuse upstream inference/cache behavior; only scheduling belongs to Praxis.
struct Worker<R, E> {
    /// Unchanged upstream `ServiceCore` owns model inference and cache sharing.
    service: R,
    /// Validate evidence against the actual loaded service's identity.
    metadata: RuntimeMetadata,
    /// Reuse native latency and queued-outcome observations.
    metrics: Metrics,
    /// Real extraction in production; a controlled boundary in regression tests.
    extract: E,
}

impl<R, E> Worker<R, E>
where
    R: ClassifierRuntime,
    E: Fn(&[u8]) -> Result<String, NotAttemptedReason>,
{
    /// Capture the identity of the same service that will perform inference.
    fn new(service: R, metrics: Metrics, extract: E) -> Self {
        Self {
            metadata: service.metadata(),
            service,
            metrics,
            extract,
        }
    }

    /// The receive lock is released before either extraction or inference runs.
    fn serve(&self, receiver: &Mutex<mpsc::Receiver<Job>>) {
        while let Some(job) = receive(receiver) {
            self.run(job);
        }
    }

    /// Canceled or expired queued work never starts parsing or model execution.
    fn run(&self, job: Job) {
        if job.control.is_closed() {
            if Instant::now() >= job.control.deadline() {
                self.metrics.record_queued_expired();
            } else {
                self.metrics.record_queued_cancelled();
            }
            return;
        }
        if Instant::now() >= job.control.deadline() {
            self.metrics.record_queued_expired();
            job.complete(expired());
            return;
        }
        self.metrics.record_stage(LatencyStage::Queue, job.queued_at.elapsed());
        if let Some(evidence) = self.evaluate(&job) {
            job.complete(evidence);
        }
    }

    /// A started parse retains admission; cancellation prevents a later forward.
    fn evaluate(&self, job: &Job) -> Option<ComplexityEvidence> {
        loop {
            if !job.control.is_live() {
                return (!job.control.is_closed()).then(expired);
            }
            let extracted = (self.extract)(&job.body);
            if job.control.is_closed() {
                return None;
            }
            let text = match checked_extraction(extracted, job.control.deadline()) {
                std::ops::ControlFlow::Break(evidence) => return Some(evidence),
                std::ops::ControlFlow::Continue(text) => text,
            };
            let answer = job
                .control
                .scope(|| self.service.classify(resident::input(text, job.completeness)));
            if matches!(answer, Err(ClassifyError::RequestExpired)) && job.control.is_live() {
                // Only shared expiry retries: re-extract immutable bytes rather than clone every request's text.
                thread::yield_now();
                continue;
            }
            return Some(if Instant::now() >= job.control.deadline() {
                expired()
            } else {
                result::from_runtime(answer, &self.metadata)
            });
        }
    }
}

/// The queue mutex guard is gone before the caller evaluates a received job.
fn receive(receiver: &Mutex<mpsc::Receiver<Job>>) -> Option<Job> {
    receiver.lock().ok()?.blocking_recv()
}

/// A single failure vocabulary covers queue, extraction and inference expiry.
fn expired() -> ComplexityEvidence {
    result::failure(ClassificationFailure::Timeout, ClassificationCause::LocalDeadline)
}
