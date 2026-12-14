// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! PPE check and report worker. Durable reservations use the ledger's recovery path.
//! A managed socket can disappear between dispatch and the terminal event,
//! or while its debit is in flight. The same worker owns the subject gate
//! and both PPE calls, independent of the lifetime of that socket.

use std::{sync::Arc, thread};

use anyhow::Result;
use futures::{StreamExt as _, stream::FuturesUnordered};
use tokio::sync::{OwnedMutexGuard, mpsc, oneshot};

use super::quota::QuotaDenial;

/// Result shared by the admission and reporting phases.
type Decision<T> = Result<T, QuotaDenial>;

/// Asynchronous policy boundary used by the settlement worker.
#[async_trait::async_trait]
pub(crate) trait Policy: Send + Sync + 'static {
    /// Check the available budget before opening the provider stream.
    async fn check(&self, subject: &str) -> Decision<()>;
    /// Submit recorded or fallback usage for one admitted turn.
    async fn report(&self, subject: &str, tokens: Option<u32>) -> Decision<()>;
}

/// Transfer exclusive subject access to the policy worker.
struct Job {
    /// Verified principal used for both hooks.
    subject: Arc<str>,
    /// Prevents another admission before the debit is reported.
    gate: OwnedMutexGuard<()>,
    /// One-shot channel returning a permit or denial.
    checked: oneshot::Sender<Decision<Permit>>,
}

/// Before dispatch, dropping this permit releases the gate without a charge.
/// Once armed, cancellation sends the fallback synchronously. Taking the
/// sender before waiting for the result prevents a second debit on drop.
pub(crate) struct Permit {
    /// Whether a write may have reached the provider.
    armed: bool,
    /// Send exactly one final usage result, including cancellation.
    usage: Option<oneshot::Sender<Option<u32>>>,
    /// Wait for settlement before releasing the terminal event.
    receipt: oneshot::Receiver<Decision<()>>,
}

impl Permit {
    /// Mark the point after which cancellation incurs a fallback charge.
    pub fn arm(&mut self) {
        self.armed = true;
    }

    /// Consume the permit and wait for its report.
    pub async fn settle(mut self, tokens: Option<u32>) -> Decision<()> {
        self.usage
            .take()
            .ok_or(QuotaDenial::Unavailable)?
            .send(tokens)
            .map_err(|_error| QuotaDenial::Unavailable)?;
        (&mut self.receipt).await.unwrap_or(Err(QuotaDenial::Unavailable))
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        if self.armed
            && let Some(usage) = self.usage.take()
        {
            let _notification = usage.send(None);
        }
    }
}

/// Retain the subject gate while either hook is running.
async fn process(policy: &impl Policy, job: Job) {
    let Job { subject, gate, checked } = job;
    if let Err(denial) = policy.check(&subject).await {
        drop(gate);
        let _notification = checked.send(Err(denial));
        return;
    }
    let (usage, submitted) = oneshot::channel();
    let (done, receipt) = oneshot::channel();
    let permit = Permit {
        armed: false,
        usage: Some(usage),
        receipt,
    };
    if checked.send(Ok(permit)).is_err() {
        return;
    }
    let Ok(tokens) = submitted.await else {
        return; // Upstream connection failed or the socket closed before dispatch.
    };
    let result = policy.report(&subject, tokens).await;
    // PPE retains any failed transport debit and reconciles it on the next check.
    drop(gate);
    if done.send(result).is_err_and(|result| result.is_err()) {
        tracing::error!("Quota hook failed after WebSocket cancellation");
    }
}

/// Dedicated runtime for reports that can outlive a socket.
pub(crate) struct Worker {
    /// Bounded inbox closed on shutdown.
    jobs: Option<mpsc::Sender<Job>>,
    /// Join handle for draining outstanding reports.
    thread: Option<thread::JoinHandle<()>>,
}

impl Worker {
    /// Start a bounded queue serviced by an independent reactor.
    pub fn new(policy: impl Policy, subjects: usize) -> Result<Self> {
        // Each job owns its subject's only gate. Both queued and running
        // work together are bounded by the validated subject allowlist.
        let (jobs, mut inbox) = mpsc::channel(subjects);
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        let thread = thread::Builder::new().name("websocket-quota".into()).spawn(move || {
            runtime.block_on(async {
                let mut active = FuturesUnordered::new();
                loop {
                    tokio::select! {
                        job = inbox.recv() => match job {
                            Some(job) => active.push(process(&policy, job)),
                            None => break,
                        },
                        _ = active.next(), if !active.is_empty() => {},
                    }
                }
                while active.next().await.is_some() {}
            });
        })?;
        Ok(Self {
            jobs: Some(jobs),
            thread: Some(thread),
        })
    }

    /// Transfer the gate and wait for the admission decision.
    pub async fn admit(&self, subject: Arc<str>, gate: OwnedMutexGuard<()>) -> Decision<Permit> {
        let (checked, result) = oneshot::channel();
        self.jobs
            .as_ref()
            .ok_or(QuotaDenial::Unavailable)?
            .try_send(Job { subject, gate, checked })
            .map_err(|_error| QuotaDenial::Unavailable)?;
        result.await.unwrap_or(Err(QuotaDenial::Unavailable))
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Last filter/session owner only. The independent reactor can finish
        // bounded PPE I/O even while Pingora shuts down its own runtimes.
        drop(self.jobs.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("WebSocket quota worker terminated unexpectedly");
        }
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "assertions on controlled test fixtures")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "fixture assertions and complete lifecycle tests"
)]
mod tests {
    use std::time::Duration;

    use tokio::{sync::Mutex, time::timeout};

    use super::*;

    const LIMIT: Duration = Duration::from_secs(2);
    type Report = (Option<u32>, oneshot::Sender<()>);

    // Hold the report open until the test releases it. A real backend may
    // receive a debit even if the downstream disappears before its reply.
    struct DelayedPolicy(mpsc::UnboundedSender<Report>);

    #[async_trait::async_trait]
    impl Policy for DelayedPolicy {
        async fn check(&self, _: &str) -> Decision<()> {
            Ok(())
        }

        async fn report(&self, _: &str, tokens: Option<u32>) -> Decision<()> {
            let (release, waiting) = oneshot::channel();
            self.0
                .send((tokens, release))
                .map_err(|_error| QuotaDenial::Unavailable)?;
            timeout(LIMIT, waiting).await.unwrap().unwrap();
            Ok(())
        }
    }

    #[tokio::test]
    async fn before_dispatch_cancellation_releases_gate_without_debit() {
        let (tx, mut reports) = mpsc::unbounded_channel();
        let worker = Worker::new(DelayedPolicy(tx), 1).unwrap();
        let gate = Arc::new(Mutex::new(()));
        let permit = worker
            .admit("user".into(), Arc::clone(&gate).lock_owned().await)
            .await
            .unwrap();
        drop(permit);
        drop(timeout(LIMIT, gate.lock()).await.unwrap());
        drop(worker);
        assert!(reports.recv().await.is_none());
    }

    #[tokio::test]
    async fn cancellation_after_dispatch_blocks_reentry_until_fallback_completes() {
        let (tx, mut reports) = mpsc::unbounded_channel();
        let worker = Worker::new(DelayedPolicy(tx), 2).unwrap();
        let gate = Arc::new(Mutex::new(()));
        let mut permit = worker
            .admit("user".into(), Arc::clone(&gate).lock_owned().await)
            .await
            .unwrap();
        permit.arm();
        drop(permit);
        let (tokens, release) = timeout(LIMIT, reports.recv()).await.unwrap().unwrap();
        assert_eq!(tokens, None);
        assert!(gate.try_lock().is_err());
        drop(
            timeout(
                LIMIT,
                worker.admit("other".into(), Arc::new(Mutex::new(())).lock_owned().await),
            )
            .await
            .unwrap()
            .unwrap(),
        );
        release.send(()).unwrap();
        drop(timeout(LIMIT, gate.lock()).await.unwrap());
        drop(worker);
        assert!(reports.recv().await.is_none());
    }

    #[tokio::test]
    async fn cancelling_while_settling_preserves_actual_usage_without_second_debit() {
        let (tx, mut reports) = mpsc::unbounded_channel();
        let worker = Worker::new(DelayedPolicy(tx), 1).unwrap();
        let gate = Arc::new(Mutex::new(()));
        let mut permit = worker
            .admit("user".into(), Arc::clone(&gate).lock_owned().await)
            .await
            .unwrap();
        permit.arm();
        let pending = tokio::spawn(permit.settle(Some(7)));
        let (tokens, release) = timeout(LIMIT, reports.recv()).await.unwrap().unwrap();
        assert_eq!(tokens, Some(7));
        pending.abort();
        assert!(pending.await.unwrap_err().is_cancelled());
        assert!(gate.try_lock().is_err());
        release.send(()).unwrap();
        // The last worker owner drains the report during teardown.
        drop(worker);
        assert!(gate.try_lock().is_ok());
        assert!(reports.recv().await.is_none());
    }
}
