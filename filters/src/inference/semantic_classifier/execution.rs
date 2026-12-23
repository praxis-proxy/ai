// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Preserve one request budget across the upstream synchronous runtime callbacks.

use std::{
    cell::RefCell,
    sync::{Arc, Mutex},
    time::Instant,
};

use llm_d_sc::classify::ClassifyError;
use tokio::sync::oneshot;

use crate::inference::complexity_policy::ComplexityEvidence;

std::thread_local! {
    /// Scoped to the current classification; never part of model input or cache keys.
    static CURRENT: RefCell<Option<Control>> = const { RefCell::new(None) };
}

/// Share reply state across library callbacks without copying request data.
#[derive(Clone)]
pub(super) struct Control {
    /// The original absolute cutoff, including all queues and tokenization.
    deadline: Instant,
    /// Receiver closure is the existing authoritative cancellation signal.
    reply: Arc<Mutex<Option<oneshot::Sender<ComplexityEvidence>>>>,
}

/// Restore nested scope on every return or unwind; workers are reused by other jobs.
struct Restore(Option<Control>);

impl Drop for Restore {
    fn drop(&mut self) {
        drop(CURRENT.replace(self.0.take()));
    }
}

impl Control {
    /// The original oneshot receiver remains the caller's timeout/disconnect handle.
    pub(super) fn new(deadline: Instant) -> (Self, oneshot::Receiver<ComplexityEvidence>) {
        let (sender, receiver) = oneshot::channel();
        (
            Self {
                deadline,
                reply: Arc::new(Mutex::new(Some(sender))),
            },
            receiver,
        )
    }

    /// Read the same immutable cutoff at each execution boundary.
    pub(super) const fn deadline(&self) -> Instant {
        self.deadline
    }

    /// Fail closed if reply ownership was consumed or its lock was poisoned.
    pub(super) fn is_closed(&self) -> bool {
        self.reply
            .lock()
            .map_or(true, |reply| reply.as_ref().is_none_or(oneshot::Sender::is_closed))
    }

    /// A shared leader failure must not replace this request's own stop conditions.
    pub(super) fn is_live(&self) -> bool {
        Instant::now() < self.deadline && !self.is_closed()
    }

    /// Publish after the job releases admission, even if a waiter has disappeared.
    pub(super) fn complete(self, evidence: ComplexityEvidence) {
        let sender = self.reply.lock().ok().and_then(|mut reply| reply.take());
        if let Some(sender) = sender {
            let _discarded = sender.send(evidence);
        }
    }

    /// Bridge the unchanged upstream runtime trait; no control enters user metadata.
    pub(super) fn scope<T>(&self, work: impl FnOnce() -> T) -> T {
        let _restore = Restore(CURRENT.replace(Some(self.clone())));
        work()
    }

    /// Cancellation and expiry prevent a model stage from starting, not interrupt it.
    fn check(&self) -> Result<(), ClassifyError> {
        if self.is_live() {
            Ok(())
        } else {
            Err(ClassifyError::RequestExpired)
        }
    }
}

/// Recheck immediately before a forward, including time spent tokenizing.
pub(super) fn check() -> Result<(), ClassifyError> {
    CURRENT.with_borrow(|current| current.as_ref().map_or(Ok(()), Control::check))
}

/// Capture on the native worker and check inside Rayon after its scheduling wait.
pub(super) fn run<T: Send>(
    pool: &rayon::ThreadPool,
    work: impl FnOnce() -> Result<T, ClassifyError> + Send,
) -> Result<T, ClassifyError> {
    let control = CURRENT.with_borrow(Clone::clone);
    pool.install(move || match control {
        Some(control) => control.scope(|| {
            control.check()?;
            work()
        }),
        None => work(),
    })
}
