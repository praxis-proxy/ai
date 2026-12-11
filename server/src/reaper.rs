// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Background reaper tasks for persisted-state backends.
//!
//! Two kinds run here: the TTL reaper of the response and conversations stores
//! (below), and the files cleanup reaper, which purges deleted and expired
//! files from the catalog and the byte store (see [`ReaperJob::FileCleanup`]).
//! Both share the interval, cancellation and shutdown skeleton in [`drive`].
//!
//! One reaper runs per distinct backend identity (the factory's effective config
//! key, which the backend cache also uses to deduplicate cached backends 1:1, so
//! every backend is swept and none is dropped). It wakes on a fixed interval
//! and deletes records older than the configured TTL in bounded, per-batch
//! committed sweeps. The [`StoreProvisionService`] owns the reapers and
//! reconciles them to the committed generation (see
//! [`crate::store_provision`]); this module only holds the task itself.
//!
//! The task runs on the serving runtime, where the sqlx pool is bound, so it
//! must never spawn a private runtime (unlike the health and circuit helpers).
//!
//! [`StoreProvisionService`]: crate::store_provision::StoreProvisionService

#![cfg(feature = "_store-backend")]

use std::{
    future::Future,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use pingora_core::server::ShutdownWatch;
#[cfg(feature = "openai-files")]
use praxis_ai_apis::openai::files::{FileCatalog, FileCleanupPolicy, FileStore, run_cleanup_pass};
use praxis_ai_store::{EffectiveConfigKey, PersistedStateBackend, ReaperPolicy};
#[cfg(feature = "openai-files")]
use tokio::sync::watch;
use tokio::{task::JoinHandle, time::MissedTickBehavior};
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

/// Upper bound on a single sweep batch's database round-trip.
///
/// Wrapping each batch in a timeout keeps awaiting cancellation or shutdown from
/// hanging on a stuck query: a batch that exceeds this is abandoned and retried
/// on the next interval, with already-committed batches preserved.
const DB_WAIT_BOUND: Duration = Duration::from_secs(30);

/// Which reaper a task is. One backend can run both kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ReaperKind {
    /// Age-based sweep of a response or conversations store.
    Ttl,
    /// Purge of deleted, expired and failed files.
    #[cfg(feature = "openai-files")]
    FileCleanup,
}

/// Identity of a reaper task: the backend it works on and its kind.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ReaperKey {
    /// The backend's effective config key.
    pub(crate) backend: EffectiveConfigKey,
    /// The kind of reaper.
    pub(crate) kind: ReaperKind,
}

/// What a running reaper task works on, kept so a reload can tell an
/// unchanged job (keep the task) from a changed one (hand off).
pub(crate) enum ReaperJob {
    /// TTL sweep.
    ///
    /// The backend is the exact handle the task sweeps. A reload that changes
    /// only `pool`/`compression` keeps the policy but rebuilds the backend pool
    /// under a new `effective_key`; comparing the handle by `Arc` identity
    /// makes the coordinator re-spawn the task on the live backend instead of
    /// letting it sweep a closed pool forever.
    Ttl {
        /// Policy the task sweeps under.
        policy: ReaperPolicy,
        /// Backend handle the task sweeps.
        backend: Arc<dyn PersistedStateBackend>,
    },
    /// Files cleanup.
    #[cfg(feature = "openai-files")]
    FileCleanup {
        /// Policy the task runs under.
        policy: FileCleanupPolicy,
        /// Catalog the task purges, compared by `Arc` identity.
        catalog: Arc<dyn FileCatalog>,
        /// Sends the byte store every committed generation builds. The task
        /// holds the receiver and reads the current store at the start of each
        /// pass, so a reload swaps the store without restarting the task.
        store: watch::Sender<Arc<dyn FileStore>>,
    },
}

/// What the committed generation wants a reaper to do, before any task state.
pub(crate) enum DesiredReaper {
    /// TTL sweep of one backend.
    Ttl {
        /// Policy to sweep under.
        policy: ReaperPolicy,
        /// Backend to sweep.
        backend: Arc<dyn PersistedStateBackend>,
    },
    /// Files cleanup of one catalog.
    #[cfg(feature = "openai-files")]
    FileCleanup {
        /// Policy to run under.
        policy: FileCleanupPolicy,
        /// Catalog to purge.
        catalog: Arc<dyn FileCatalog>,
        /// The byte store this generation built for the sweep to delete from.
        store: Arc<dyn FileStore>,
    },
}

impl DesiredReaper {
    /// The kind of reaper this asks for.
    pub(crate) const fn kind(&self) -> ReaperKind {
        match self {
            Self::Ttl { .. } => ReaperKind::Ttl,
            #[cfg(feature = "openai-files")]
            Self::FileCleanup { .. } => ReaperKind::FileCleanup,
        }
    }

    /// Fold another binding of the same [`ReaperKey`] into this one.
    ///
    /// TTL keeps the first value: conflicting policies were rejected when the
    /// plans were validated. Files keeps the first binding's store and takes the
    /// largest `abandon_after`: it follows each filter's upload timeouts and only
    /// delays failing a dead upload, so the longest one is the safe choice. The
    /// sweep keys were validated to agree.
    pub(crate) fn merge(&mut self, other: &Self) {
        match (self, other) {
            #[cfg(feature = "openai-files")]
            (
                Self::FileCleanup { policy, .. },
                Self::FileCleanup {
                    policy: other_policy, ..
                },
            ) => {
                policy.abandon_after = policy.abandon_after.max(other_policy.abandon_after);
            },
            // TTL: first wins. Kinds never mix: they are part of the key.
            _ => {},
        }
    }
}

impl ReaperJob {
    /// Whether the running job already does what `desired` asks.
    ///
    /// The files byte store is not compared: [`Self::refresh`] swaps it on every
    /// committed generation instead.
    pub(crate) fn same_as(&self, desired: &DesiredReaper) -> bool {
        match (self, desired) {
            (
                Self::Ttl { policy, backend },
                DesiredReaper::Ttl {
                    policy: desired_policy,
                    backend: desired_backend,
                },
            ) => policy == desired_policy && Arc::ptr_eq(backend, desired_backend),
            #[cfg(feature = "openai-files")]
            (
                Self::FileCleanup { policy, catalog, .. },
                DesiredReaper::FileCleanup {
                    policy: desired_policy,
                    catalog: desired_catalog,
                    ..
                },
            ) => policy == desired_policy && Arc::ptr_eq(catalog, desired_catalog),
            #[cfg(feature = "openai-files")]
            _ => false,
        }
    }

    /// Hand a kept job whatever of `desired` it takes without a restart.
    ///
    /// Nothing for TTL. A files job takes the byte store the committed
    /// generation built, so a reload picks up a changed `store:` config, changed
    /// cluster endpoints and rotated credentials without restarting the task or
    /// blocking the commit loop. A pass in progress finishes on the old store:
    /// deletes are idempotent, and the claim token stops a late
    /// `complete_cleanup` from releasing quota twice.
    pub(crate) fn refresh(&self, desired: &DesiredReaper) {
        match (self, desired) {
            #[cfg(feature = "openai-files")]
            (Self::FileCleanup { store, .. }, DesiredReaper::FileCleanup { store: fresh, .. }) => {
                store.send_replace(Arc::clone(fresh));
            },
            _ => {},
        }
    }
}

/// A running reaper task and the control it answers to.
///
/// The coordinator cancels [`Self::cancel`] and awaits [`Self::join`] to stop a
/// reaper cooperatively (it finishes its current batch first).
pub(crate) struct ReaperHandle {
    /// Cooperative stop signal, checked between batches and in the wait loop.
    pub(crate) cancel: CancellationToken,
    /// Join handle for the spawned task, awaited during a handoff or shutdown.
    pub(crate) join: JoinHandle<()>,
    /// The job this task runs.
    pub(crate) job: ReaperJob,
}

impl ReaperHandle {
    /// Spawn the reaper `desired` asks for on the serving runtime.
    pub(crate) fn spawn(desired: DesiredReaper, shutdown: &ShutdownWatch) -> Self {
        let cancel = CancellationToken::new();
        let (join, job) = match desired {
            DesiredReaper::Ttl { policy, backend } => {
                let join = tokio::spawn(run_reaper(
                    Arc::clone(&backend),
                    policy,
                    cancel.clone(),
                    shutdown.clone(),
                ));
                (join, ReaperJob::Ttl { policy, backend })
            },
            #[cfg(feature = "openai-files")]
            DesiredReaper::FileCleanup { policy, catalog, store } => {
                let (sender, receiver) = watch::channel(store);
                let join = tokio::spawn(run_file_cleanup_reaper(
                    Arc::clone(&catalog),
                    receiver,
                    policy,
                    cancel.clone(),
                    shutdown.clone(),
                ));
                (
                    join,
                    ReaperJob::FileCleanup {
                        policy,
                        catalog,
                        store: sender,
                    },
                )
            },
        };
        Self { cancel, join, job }
    }
}

/// Current wall-clock time as whole seconds since the Unix epoch.
///
/// A clock before the epoch yields `0`; a value beyond `i64::MAX` saturates.
/// Both are inert for a cutoff comparison against stored `created_at` seconds.
fn now_unix_secs() -> i64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    i64::try_from(secs).unwrap_or(i64::MAX)
}

/// TTL as whole seconds, saturating a pathologically large duration.
fn ttl_secs(ttl: Duration) -> i64 {
    i64::try_from(ttl.as_secs()).unwrap_or(i64::MAX)
}

/// Run bounded, cancellation-checked delete batches for one interval tick.
///
/// Loops until a batch deletes fewer than `batch_size` rows (every table
/// exhausted), a batch fails or exceeds [`DB_WAIT_BOUND`], or the sweep is
/// cancelled between batches. Each batch commits on its own inside the backend,
/// so an interrupted sweep keeps its progress and simply resumes next interval.
async fn sweep_once(backend: &dyn PersistedStateBackend, policy: ReaperPolicy, cancel: &CancellationToken) {
    let cutoff = now_unix_secs().saturating_sub(ttl_secs(policy.ttl));
    let batch_size = policy.batch_size.get();
    loop {
        if cancel.is_cancelled() {
            return;
        }
        match tokio::time::timeout(DB_WAIT_BOUND, backend.sweep_expired(cutoff, batch_size)).await {
            Ok(Ok(stats)) => {
                if stats.max_table() < u64::from(batch_size) {
                    return;
                }
            },
            Ok(Err(error)) => {
                warn!(%error, "ttl reaper: sweep batch failed; retrying next interval");
                return;
            },
            Err(_elapsed) => {
                warn!("ttl reaper: sweep batch exceeded the bounded database wait; retrying next interval");
                return;
            },
        }
    }
}

/// Run `tick` on a fixed interval until cancelled or shut down.
///
/// The first tick fires immediately, so a freshly committed policy takes effect
/// at once rather than after one full interval. Missed ticks are skipped so a
/// slow pass does not queue a backlog of catch-up passes. Both `cancel` and
/// `shutdown` stop the loop; a tick in flight is never interrupted.
async fn drive<F, Fut>(interval: Duration, cancel: &CancellationToken, mut shutdown: ShutdownWatch, mut tick: F)
where
    F: FnMut() -> Fut,
    Fut: Future<Output = ()>,
{
    let mut interval = tokio::time::interval(interval);
    interval.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            _ = interval.tick() => tick().await,
            () = cancel.cancelled() => break,
            _ = shutdown.changed() => break,
        }
    }
}

/// Drive one physical store's TTL reaper until cancelled or shut down.
pub(crate) async fn run_reaper(
    backend: Arc<dyn PersistedStateBackend>,
    policy: ReaperPolicy,
    cancel: CancellationToken,
    shutdown: ShutdownWatch,
) {
    drive(policy.sweep_interval, &cancel, shutdown, || {
        sweep_once(backend.as_ref(), policy, &cancel)
    })
    .await;
    debug!("ttl reaper: stopped");
}

/// Drive one catalog's files cleanup until cancelled or shut down.
///
/// Each pass reads the current store from `store` and releases the borrow
/// before awaiting: a `watch::Ref` held across an await would block the
/// sender. A pass in progress finishes on the store it started with.
#[cfg(feature = "openai-files")]
pub(crate) async fn run_file_cleanup_reaper(
    catalog: Arc<dyn FileCatalog>,
    mut store: watch::Receiver<Arc<dyn FileStore>>,
    policy: FileCleanupPolicy,
    cancel: CancellationToken,
    shutdown: ShutdownWatch,
) {
    drive(policy.sweep_interval, &cancel, shutdown, || {
        let current = Arc::clone(&store.borrow_and_update());
        let catalog = Arc::clone(&catalog);
        let cancel = cancel.clone();
        async move {
            run_cleanup_pass(catalog.as_ref(), current.as_ref(), &policy, &cancel).await;
        }
    })
    .await;
    debug!("file cleanup reaper: stopped");
}
