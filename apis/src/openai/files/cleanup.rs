// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! The Files cleanup sweep.
//!
//! One [`run_cleanup_pass`] marks expired files, fails abandoned uploads and
//! purges every failed or deletion-pending row: delete the bytes, then release
//! the quota. The catalog's leases and claim tokens let any number of replicas
//! run it concurrently. Scheduling and shutdown belong to the caller.
//!
//! Logs carry counts, the phase, an error variant and at most a file `id`. They
//! never carry a storage key, a filename or error text from the store.

use std::{
    future::Future,
    time::{Duration, Instant},
};

use futures::future::join_all;
use praxis_ai_store::{CatalogError, CleanupClaim, FileCatalog, FileCleanupPolicy};
use praxis_filter::{FilterError, parse_filter_config};
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use super::{FILES_FILTER_NAME, FileStore, FileStoreError, config::FilesConfig, service::FileServiceLimits};

/// Bound on each catalog call, so a stuck database cannot hold up shutdown.
const CATALOG_WAIT_BOUND: Duration = Duration::from_secs(30);

/// Claim lease of the sweep. It is the crash-recovery window and the retry
/// delay after a failed byte deletion.
pub(crate) const CLEANUP_LEASE: Duration = Duration::from_mins(5);

/// Bound on one byte-store deletion.
pub(crate) const STORE_DELETE_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum number of deletions one reaper can run at once.
const MAX_CONCURRENT_DELETES: u32 = 4;

/// Extra time beyond the longest upload any listener or replica can accept.
const ABANDON_MARGIN: Duration = Duration::from_mins(30);

/// Shared cutoff for pending rows, including uploads started before a reload.
const ABANDON_AFTER: Duration = FileServiceLimits::MAX_UPLOAD_DURATION.saturating_add(ABANDON_MARGIN);

/// Resolve the cleanup policy of one filter entry.
///
/// `sweep_interval` and `sweep_batch_size` come from the config.
/// The lease and the byte-delete bound are constants.
///
/// # Errors
///
/// Returns [`FilterError`] when the config does not parse, `sweep_interval` is
/// zero or the upload timeouts are out of range.
pub fn cleanup_policy_from_files(filter_config: &serde_yaml::Value) -> Result<FileCleanupPolicy, FilterError> {
    let cfg: FilesConfig = parse_filter_config(FILES_FILTER_NAME, filter_config)?;
    validate_cleanup(&cfg)?;
    Ok(FileCleanupPolicy {
        sweep_interval: cfg.sweep_interval,
        batch_size: cfg.sweep_batch_size,
        lease: CLEANUP_LEASE,
        store_delete_timeout: STORE_DELETE_TIMEOUT,
    })
}

/// Validate the cleanup keys of a parsed config.
///
/// # Errors
///
/// Returns [`FilterError`] when `sweep_interval` is zero or the upload
/// timeouts are out of range.
pub(crate) fn validate_cleanup(cfg: &FilesConfig) -> Result<(), FilterError> {
    if cfg.sweep_interval.is_zero() {
        return Err(format!("{FILES_FILTER_NAME}: 'sweep_interval' must be greater than zero").into());
    }
    FileServiceLimits::new(cfg.upload_timeout, cfg.reconciliation_timeout, cfg.max_file_bytes)
        .map(|_| ())
        .map_err(|error| FilterError::from(format!("{FILES_FILTER_NAME}: {error}")))
}

/// What one [`run_cleanup_pass`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CleanupStats {
    /// Expired ready files newly marked for deletion.
    pub marked_expired: u64,
    /// Abandoned pending uploads newly failed.
    pub failed_abandoned: u64,
    /// Rows purged by this pass, with their quota released.
    pub purged: u64,
    /// Rows whose bytes were deleted but that another worker had already
    /// reclaimed or purged, so nothing was released here.
    pub skipped: u64,
    /// Byte deletions that failed or timed out. The rows stay for a retry.
    pub store_failures: u64,
    /// The pass ended early on a catalog error or timeout.
    pub catalog_failed: bool,
}

/// Run one cleanup pass.
///
/// A catalog error, timeout, or cancellation stops new batches. Deletes in
/// progress finish with their catalog completions. A byte-store failure leaves
/// its row for the lease to retry. If a whole batch fails, the pass ends after
/// it and the next tick retries.
pub async fn run_cleanup_pass(
    catalog: &dyn FileCatalog,
    store: &dyn FileStore,
    policy: &FileCleanupPolicy,
    cancel: &CancellationToken,
) -> CleanupStats {
    let mut stats = CleanupStats::default();
    let batch = policy.batch_size.get();

    let ok = drain("mark_expired", batch, cancel, &mut stats.marked_expired, || {
        catalog.mark_expired_for_deletion(batch)
    })
    .await
        && drain("fail_abandoned", batch, cancel, &mut stats.failed_abandoned, || {
            catalog.fail_abandoned_uploads(ABANDON_AFTER, batch)
        })
        .await
        && purge(catalog, store, policy, cancel, &mut stats).await;
    stats.catalog_failed = !ok;

    debug!(
        marked_expired = stats.marked_expired,
        failed_abandoned = stats.failed_abandoned,
        purged = stats.purged,
        skipped = stats.skipped,
        store_failures = stats.store_failures,
        catalog_failed = stats.catalog_failed,
        "file cleanup pass finished"
    );
    stats
}

/// Call a batch-marking operation until it returns fewer than `batch` rows,
/// adding the rows to `total`. Returns `false` if the catalog failed.
async fn drain<F, Fut>(
    phase: &'static str,
    batch: u32,
    cancel: &CancellationToken,
    total: &mut u64,
    mut call: F,
) -> bool
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<u32, CatalogError>>,
{
    while !cancel.is_cancelled() {
        let Some(n) = catalog_call(phase, call()).await else {
            return false;
        };
        *total += u64::from(n);
        if n < batch {
            break;
        }
    }
    true
}

/// Claim and purge rows until a short batch, cancellation, a catalog failure,
/// or a batch with failures and no successful delete (the byte store is down).
/// Returns `false` only if the catalog failed.
async fn purge(
    catalog: &dyn FileCatalog,
    store: &dyn FileStore,
    policy: &FileCleanupPolicy,
    cancel: &CancellationToken,
    stats: &mut CleanupStats,
) -> bool {
    let batch = policy.batch_size.get().min(MAX_CONCURRENT_DELETES);
    while !cancel.is_cancelled() {
        let Some(claims) = catalog_call("claim", catalog.claim_cleanup(policy.lease, batch)).await else {
            return false;
        };
        let full = claims.len() >= batch as usize;
        // Start no deletes after half the lease, so the last one and its
        // `complete_cleanup` finish before the lease expires. If it expires
        // anyway, another worker may delete the object again (idempotent), and
        // the claim token turns our `complete_cleanup` into a no-op.
        let deadline = Instant::now().checked_add(policy.lease / 2);
        let failures_before = stats.store_failures;
        let successes_before = stats.purged + stats.skipped;
        let deletes = claims
            .iter()
            .map(|claim| purge_one(catalog, store, policy, claim, cancel, deadline));
        let mut catalog_failed = false;
        for outcome in join_all(deletes).await {
            catalog_failed |= outcome.record(stats);
        }
        if catalog_failed {
            return false;
        }
        // A skipped claim counts as a success: the store worked. Failed rows
        // return when their lease expires, so claiming again during an outage
        // would never end the pass.
        let no_progress = stats.store_failures > failures_before && stats.purged + stats.skipped == successes_before;
        if !full || no_progress {
            break;
        }
    }
    true
}

/// Outcome of processing one claim in a batch.
enum PurgeOutcome {
    /// The sweep ended or the delete window closed before the delete began.
    NotStarted,
    /// The bytes were deleted and the row released.
    Purged,
    /// The row was already gone or its claim was superseded.
    Skipped,
    /// The byte store failed or timed out; the row keeps its claim until the lease expires.
    StoreFailed,
    /// The catalog failed while releasing the row.
    CatalogFailed,
}

impl PurgeOutcome {
    /// Add this outcome to `stats`. Returns `true` if the catalog failed.
    fn record(self, stats: &mut CleanupStats) -> bool {
        match self {
            Self::NotStarted => {},
            Self::Purged => stats.purged += 1,
            Self::Skipped => stats.skipped += 1,
            Self::StoreFailed => stats.store_failures += 1,
            Self::CatalogFailed => return true,
        }
        false
    }
}

/// Start a deletion if the sweep is still active, then release the row on
/// success. An unstarted or failed deletion keeps the claim until its lease
/// expires.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is an independent borrow of the sweep"
)]
async fn purge_one(
    catalog: &dyn FileCatalog,
    store: &dyn FileStore,
    policy: &FileCleanupPolicy,
    claim: &CleanupClaim,
    cancel: &CancellationToken,
    deadline: Option<Instant>,
) -> PurgeOutcome {
    if cancel.is_cancelled() || deadline.is_some_and(|d| Instant::now() >= d) {
        return PurgeOutcome::NotStarted;
    }
    match tokio::time::timeout(policy.store_delete_timeout, store.delete(&claim.storage_key)).await {
        Ok(Ok(())) => {},
        Ok(Err(e)) => {
            warn!(file_id = %claim.id, error = store_error_variant(&e), "file byte deletion failed; will retry");
            return PurgeOutcome::StoreFailed;
        },
        Err(_elapsed) => {
            warn!(file_id = %claim.id, error = "timeout", "file byte deletion failed; will retry");
            return PurgeOutcome::StoreFailed;
        },
    }
    match catalog_call("complete", catalog.complete_cleanup(claim)).await {
        Some(true) => PurgeOutcome::Purged,
        Some(false) => PurgeOutcome::Skipped,
        None => PurgeOutcome::CatalogFailed,
    }
}

/// Run one catalog call under [`CATALOG_WAIT_BOUND`]. A failure is logged and
/// returns `None`.
async fn catalog_call<T>(phase: &'static str, call: impl Future<Output = Result<T, CatalogError>>) -> Option<T> {
    match tokio::time::timeout(CATALOG_WAIT_BOUND, call).await {
        Ok(Ok(value)) => Some(value),
        Ok(Err(e)) => {
            warn!(
                phase,
                error = catalog_error_variant(&e),
                "file cleanup catalog call failed"
            );
            None
        },
        Err(_elapsed) => {
            warn!(phase, error = "timeout", "file cleanup catalog call failed");
            None
        },
    }
}

/// Variant name of a catalog error, never its text.
const fn catalog_error_variant(error: &CatalogError) -> &'static str {
    match error {
        CatalogError::Conflict => "conflict",
        CatalogError::QuotaExceeded => "quota_exceeded",
        CatalogError::InvalidCursor => "invalid_cursor",
        CatalogError::Backend(_) => "backend",
        _ => "other",
    }
}

/// Variant name of a store error, never its text.
const fn store_error_variant(error: &FileStoreError) -> &'static str {
    match error {
        FileStoreError::UploadTooLarge => "upload_too_large",
        FileStoreError::Backend(_) => "backend",
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::tests_outside_test_module,
    reason = "tests"
)]
mod sweep_tests {
    //! The cleanup sweep against a scripted catalog and byte store, so every
    //! branch runs without a database. The `PostgreSQL` suite is in `tests`.

    use std::{
        collections::VecDeque,
        io,
        num::NonZeroU32,
        sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use async_trait::async_trait;
    use praxis_ai_store::{
        CatalogError, CleanupClaim, CleanupState, FileCatalog, FileCleanupPolicy, FileCompletion, FileListQuery,
        FileRecord, FileRecordPage, NewFile, StateOwner, StoredFile,
    };
    use tokio_util::sync::CancellationToken;

    use super::{CleanupStats, catalog_error_variant, run_cleanup_pass, store_error_variant};
    use crate::openai::files::{FileStore, FileStoreError, FileStoreWriter, FileStream};

    /// One scripted catalog answer; `Hang` never resolves.
    enum Step<T> {
        Ok(T),
        Err(CatalogError),
        Hang,
    }

    /// Catalog answering each cleanup call from a queue, then with its idle
    /// answer (nothing to do). Other operations are unused by the sweep.
    #[derive(Default)]
    struct ScriptedCatalog {
        mark: Mutex<VecDeque<Step<u32>>>,
        fail: Mutex<VecDeque<Step<u32>>>,
        claims: Mutex<VecDeque<Step<Vec<CleanupClaim>>>>,
        complete: Mutex<VecDeque<Step<bool>>>,
        claim_calls: AtomicUsize,
        complete_calls: AtomicUsize,
    }

    impl ScriptedCatalog {
        fn script<T>(queue: &Mutex<VecDeque<Step<T>>>, steps: Vec<Step<T>>) {
            queue.lock().unwrap().extend(steps);
        }

        async fn answer<T>(queue: &Mutex<VecDeque<Step<T>>>, idle: T) -> Result<T, CatalogError> {
            let step = queue.lock().unwrap().pop_front();
            match step {
                None => Ok(idle),
                Some(Step::Ok(value)) => Ok(value),
                Some(Step::Err(error)) => Err(error),
                Some(Step::Hang) => std::future::pending().await,
            }
        }
    }

    #[async_trait]
    impl FileCatalog for ScriptedCatalog {
        async fn create_pending(&self, _file: &NewFile) -> Result<u64, CatalogError> {
            Err(CatalogError::Conflict)
        }

        async fn complete_upload(
            &self,
            _owner: &StateOwner,
            _id: &str,
            _completion: FileCompletion,
        ) -> Result<FileRecord, CatalogError> {
            Err(CatalogError::Conflict)
        }

        async fn fail_upload(&self, _owner: &StateOwner, _id: &str) -> Result<(), CatalogError> {
            Err(CatalogError::Conflict)
        }

        async fn get_ready(&self, _owner: &StateOwner, _id: &str) -> Result<Option<StoredFile>, CatalogError> {
            Err(CatalogError::Conflict)
        }

        async fn list_ready(
            &self,
            _owner: &StateOwner,
            _query: &FileListQuery,
        ) -> Result<FileRecordPage, CatalogError> {
            Err(CatalogError::Conflict)
        }

        async fn mark_for_deletion(&self, _owner: &StateOwner, _id: &str) -> Result<bool, CatalogError> {
            Err(CatalogError::Conflict)
        }

        async fn mark_expired_for_deletion(&self, _limit: u32) -> Result<u32, CatalogError> {
            Self::answer(&self.mark, 0).await
        }

        async fn fail_abandoned_uploads(&self, _after: Duration, _limit: u32) -> Result<u32, CatalogError> {
            Self::answer(&self.fail, 0).await
        }

        async fn claim_cleanup(&self, _lease: Duration, _limit: u32) -> Result<Vec<CleanupClaim>, CatalogError> {
            self.claim_calls.fetch_add(1, Ordering::SeqCst);
            Self::answer(&self.claims, Vec::new()).await
        }

        async fn complete_cleanup(&self, _claim: &CleanupClaim) -> Result<bool, CatalogError> {
            self.complete_calls.fetch_add(1, Ordering::SeqCst);
            Self::answer(&self.complete, true).await
        }
    }

    /// How the byte store answers a delete.
    #[derive(Clone, Copy)]
    enum Delete {
        Succeed,
        Fail,
        Hang,
    }

    /// Byte store that records deleted keys and optionally cancels on delete.
    struct ScriptedStore {
        delete: Delete,
        deleted: Mutex<Vec<String>>,
        cancel_on_delete: Option<CancellationToken>,
    }

    impl ScriptedStore {
        fn new(delete: Delete) -> Self {
            Self {
                delete,
                deleted: Mutex::new(Vec::new()),
                cancel_on_delete: None,
            }
        }

        fn deleted(&self) -> Vec<String> {
            self.deleted.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl FileStore for ScriptedStore {
        async fn begin_write(
            &self,
            _key: &str,
            _reserved_bytes: u64,
        ) -> Result<Box<dyn FileStoreWriter + 'static>, FileStoreError> {
            Err(FileStoreError::Backend(Box::new(io::Error::other("unused"))))
        }

        async fn read(&self, _key: &str) -> Result<FileStream<FileStoreError>, FileStoreError> {
            Err(FileStoreError::Backend(Box::new(io::Error::other("unused"))))
        }

        async fn delete(&self, key: &str) -> Result<(), FileStoreError> {
            if let Some(cancel) = &self.cancel_on_delete {
                cancel.cancel();
            }
            match self.delete {
                Delete::Succeed => {
                    self.deleted.lock().unwrap().push(key.to_owned());
                    Ok(())
                },
                Delete::Fail => Err(FileStoreError::Backend(Box::new(io::Error::other("marker")))),
                Delete::Hang => std::future::pending().await,
            }
        }
    }

    fn claim(key: &str) -> CleanupClaim {
        CleanupClaim {
            id: format!("file_{key}"),
            owner: StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap(),
            storage_key: key.to_owned(),
            state: CleanupState::DeletionPending,
            claim_token: "token".to_owned(),
        }
    }

    fn policy(batch: u32) -> FileCleanupPolicy {
        FileCleanupPolicy {
            sweep_interval: Duration::from_secs(1),
            batch_size: NonZeroU32::new(batch).unwrap(),
            lease: Duration::from_mins(5),
            store_delete_timeout: Duration::from_secs(1),
        }
    }

    async fn pass(catalog: &ScriptedCatalog, store: &ScriptedStore, batch: u32) -> CleanupStats {
        run_cleanup_pass(catalog, store, &policy(batch), &CancellationToken::new()).await
    }

    #[tokio::test]
    async fn marking_repeats_until_a_short_batch() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(&catalog.mark, vec![Step::Ok(2), Step::Ok(2), Step::Ok(1)]);
        ScriptedCatalog::script(&catalog.fail, vec![Step::Ok(2), Step::Ok(0)]);
        let stats = pass(&catalog, &ScriptedStore::new(Delete::Succeed), 2).await;
        assert_eq!(stats.marked_expired, 5, "full batches repeat");
        assert_eq!(stats.failed_abandoned, 2, "a short batch stops the drain");
        assert!(!stats.catalog_failed);
    }

    #[tokio::test]
    async fn marking_failure_ends_the_pass_before_later_phases() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(&catalog.mark, vec![Step::Err(CatalogError::Conflict)]);
        let stats = pass(&catalog, &ScriptedStore::new(Delete::Succeed), 10).await;
        assert!(stats.catalog_failed);
        assert_eq!(catalog.claim_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn abandoned_upload_failure_ends_the_pass_before_purging() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(
            &catalog.fail,
            vec![Step::Err(CatalogError::Backend(Box::new(io::Error::other("x"))))],
        );
        let stats = pass(&catalog, &ScriptedStore::new(Delete::Succeed), 10).await;
        assert!(stats.catalog_failed);
        assert_eq!(catalog.claim_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn claim_failure_fails_the_pass() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(&catalog.claims, vec![Step::Err(CatalogError::QuotaExceeded)]);
        let stats = pass(&catalog, &ScriptedStore::new(Delete::Succeed), 10).await;
        assert!(stats.catalog_failed);
    }

    #[tokio::test(start_paused = true)]
    async fn catalog_call_timeout_fails_the_pass() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(&catalog.claims, vec![Step::Hang]);
        let stats = pass(&catalog, &ScriptedStore::new(Delete::Succeed), 10).await;
        assert!(stats.catalog_failed, "a hung catalog call is bounded");
    }

    #[tokio::test]
    async fn purge_deletes_bytes_then_releases_the_row() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(&catalog.claims, vec![Step::Ok(vec![claim("a"), claim("b")])]);
        let store = ScriptedStore::new(Delete::Succeed);
        let stats = pass(&catalog, &store, 10).await;
        assert_eq!(stats.purged, 2);
        assert_eq!(store.deleted(), vec!["a".to_owned(), "b".to_owned()]);
        assert_eq!(catalog.complete_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn full_claim_batches_repeat_until_a_short_one() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(
            &catalog.claims,
            vec![Step::Ok(vec![claim("a")]), Step::Ok(vec![claim("b")]), Step::Ok(vec![])],
        );
        let stats = pass(&catalog, &ScriptedStore::new(Delete::Succeed), 1).await;
        assert_eq!(stats.purged, 2);
        assert_eq!(catalog.claim_calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn superseded_claim_counts_as_skipped() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(&catalog.claims, vec![Step::Ok(vec![claim("a")])]);
        ScriptedCatalog::script(&catalog.complete, vec![Step::Ok(false)]);
        let stats = pass(&catalog, &ScriptedStore::new(Delete::Succeed), 10).await;
        assert_eq!((stats.purged, stats.skipped), (0, 1));
    }

    #[tokio::test]
    async fn completion_failure_fails_the_pass() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(&catalog.claims, vec![Step::Ok(vec![claim("a")])]);
        ScriptedCatalog::script(&catalog.complete, vec![Step::Err(CatalogError::Conflict)]);
        let stats = pass(&catalog, &ScriptedStore::new(Delete::Succeed), 10).await;
        assert!(stats.catalog_failed);
        assert_eq!(stats.purged, 0);
    }

    #[tokio::test]
    async fn store_failure_keeps_the_row_and_stops_claiming() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(
            &catalog.claims,
            vec![Step::Ok(vec![claim("a")]), Step::Ok(vec![claim("a")])],
        );
        let stats = pass(&catalog, &ScriptedStore::new(Delete::Fail), 1).await;
        assert_eq!(stats.store_failures, 1);
        assert_eq!(
            catalog.complete_calls.load(Ordering::SeqCst),
            0,
            "the row keeps its claim"
        );
        assert_eq!(catalog.claim_calls.load(Ordering::SeqCst), 1, "an outage ends the pass");
        assert!(!stats.catalog_failed);
    }

    #[tokio::test(start_paused = true)]
    async fn store_delete_timeout_counts_as_a_failure() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(&catalog.claims, vec![Step::Ok(vec![claim("a")])]);
        let stats = pass(&catalog, &ScriptedStore::new(Delete::Hang), 10).await;
        assert_eq!(stats.store_failures, 1);
        assert_eq!(catalog.complete_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn cancelled_sweep_starts_nothing() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(&catalog.mark, vec![Step::Ok(5)]);
        let cancel = CancellationToken::new();
        cancel.cancel();
        let stats = run_cleanup_pass(&catalog, &ScriptedStore::new(Delete::Succeed), &policy(10), &cancel).await;
        assert_eq!(stats, CleanupStats::default());
        assert_eq!(catalog.claim_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn cancellation_mid_batch_skips_deletes_not_yet_started() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(&catalog.claims, vec![Step::Ok(vec![claim("a"), claim("b")])]);
        let cancel = CancellationToken::new();
        let mut store = ScriptedStore::new(Delete::Succeed);
        store.cancel_on_delete = Some(cancel.clone());
        let stats = run_cleanup_pass(&catalog, &store, &policy(10), &cancel).await;
        assert_eq!(stats.purged, 1, "the started delete finishes");
        assert_eq!(store.deleted(), vec!["a".to_owned()], "the second never starts");
    }

    #[tokio::test]
    async fn closed_delete_window_starts_nothing() {
        let catalog = ScriptedCatalog::default();
        ScriptedCatalog::script(&catalog.claims, vec![Step::Ok(vec![claim("a")])]);
        let store = ScriptedStore::new(Delete::Succeed);
        let zero_lease = FileCleanupPolicy {
            lease: Duration::ZERO,
            ..policy(1)
        };
        let stats = run_cleanup_pass(&catalog, &store, &zero_lease, &CancellationToken::new()).await;
        assert_eq!(stats.purged, 0);
        assert!(store.deleted().is_empty(), "the window closed before the delete");
    }

    #[test]
    fn error_variants_never_carry_text() {
        assert_eq!(catalog_error_variant(&CatalogError::Conflict), "conflict");
        assert_eq!(catalog_error_variant(&CatalogError::QuotaExceeded), "quota_exceeded");
        assert_eq!(catalog_error_variant(&CatalogError::InvalidCursor), "invalid_cursor");
        assert_eq!(
            catalog_error_variant(&CatalogError::Backend(Box::new(io::Error::other("secret")))),
            "backend"
        );
        assert_eq!(store_error_variant(&FileStoreError::UploadTooLarge), "upload_too_large");
        assert_eq!(
            store_error_variant(&FileStoreError::Backend(Box::new(io::Error::other("secret")))),
            "backend"
        );
    }
}

#[cfg(test)]
#[cfg(feature = "_store-postgres")]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::tests_outside_test_module,
    reason = "tests"
)]
mod tests {
    //! The cleanup sweep against a real `PostgreSQL` catalog and a recording
    //! in-memory byte store.
    //!
    //! Every test needs a disposable `PostgreSQL` via `DATABASE_URL` and is
    //! `#[ignore]`d (`make test-postgres-unit` runs them).

    use std::{
        io,
        num::NonZeroU32,
        sync::{
            Arc, Mutex,
            atomic::{AtomicU32, Ordering},
        },
        time::Duration,
    };

    use async_trait::async_trait;
    use praxis_ai_store::{FileCatalog as _, FileCompletion, NewFile, SslMode, StateOwner};
    use praxis_ai_store_backends::{PgTlsConfig, PostgresFileCatalog};
    use sqlx::{AssertSqlSafe, PgPool};
    use tokio::sync::Semaphore;
    use tokio_util::sync::CancellationToken;

    use super::{CleanupStats, FileCleanupPolicy, run_cleanup_pass};
    use crate::openai::files::{FileStore, FileStoreError, FileStoreWriter, FileStream};

    /// Per-tenant quota, far above anything the tests store.
    const LIMIT: u64 = 1_000_000;

    /// Lets a test observe when deletes start and control when they finish.
    struct DeleteGate {
        started: Semaphore,
        finish: Semaphore,
    }

    /// Byte store that records successful deletions and can fail or cancel.
    #[derive(Default)]
    struct FakeStore {
        /// Keys deleted successfully, in order.
        deleted: Mutex<Vec<String>>,
        /// Deletions still to fail before succeeding.
        failures: AtomicU32,
        /// Token cancelled on the first deletion, to stop a pass midway.
        cancel_on_delete: Option<CancellationToken>,
        /// Gate for holding deletes in flight.
        delete_gate: Option<DeleteGate>,
    }

    impl FakeStore {
        fn deleted(&self) -> Vec<String> {
            self.deleted.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl FileStore for FakeStore {
        async fn begin_write(
            &self,
            _key: &str,
            _reserved_bytes: u64,
        ) -> Result<Box<dyn FileStoreWriter + 'static>, FileStoreError> {
            Err(FileStoreError::Backend(Box::new(io::Error::other("unused"))))
        }

        async fn read(&self, _key: &str) -> Result<FileStream<FileStoreError>, FileStoreError> {
            Err(FileStoreError::Backend(Box::new(io::Error::other("unused"))))
        }

        async fn delete(&self, key: &str) -> Result<(), FileStoreError> {
            if let Some(cancel) = &self.cancel_on_delete {
                cancel.cancel();
            }
            if let Some(gate) = &self.delete_gate {
                gate.started.add_permits(1);
                gate.finish.acquire().await.unwrap().forget();
            }
            if self
                .failures
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_ok()
            {
                return Err(FileStoreError::Backend(Box::new(io::Error::other(
                    "marker-store-error",
                ))));
            }
            self.deleted.lock().unwrap().push(key.to_owned());
            Ok(())
        }
    }

    /// A catalog and a side pool for fixture SQL.
    struct Fixture {
        /// Catalog under test.
        catalog: Arc<PostgresFileCatalog>,
        /// Side connection for backdating rows.
        pool: PgPool,
        /// Catalog table name.
        table: String,
    }

    impl Fixture {
        async fn new() -> Self {
            let url = std::env::var("DATABASE_URL").expect("disposable test database");
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let table = format!("files_cleanup_{nanos}");
            let tls = PgTlsConfig {
                ssl_mode: Some(SslMode::Disable),
                ..PgTlsConfig::default()
            };
            let catalog = Arc::new(
                PostgresFileCatalog::new(&url, &table, &tls, None, LIMIT, "s3:b/")
                    .await
                    .unwrap(),
            );
            let pool = PgPool::connect(&url).await.unwrap();
            Self { catalog, pool, table }
        }

        async fn exec(&self, sql: &str) {
            let sql = sql.replace("{f}", &self.table);
            sqlx::query(AssertSqlSafe(sql)).execute(&self.pool).await.unwrap();
        }

        async fn scalar(&self, sql: &str) -> i64 {
            let sql = sql.replace("{f}", &self.table);
            sqlx::query_scalar::<_, i64>(AssertSqlSafe(sql))
                .fetch_one(&self.pool)
                .await
                .unwrap()
        }

        /// Rows left in the catalog table.
        async fn rows(&self) -> i64 {
            self.scalar("SELECT COUNT(*) FROM {f}").await
        }

        /// Charged bytes, which equal the tenant usage (catalog invariant 3).
        async fn usage(&self) -> i64 {
            self.scalar("SELECT COALESCE(SUM(bytes), 0)::bigint FROM {f}").await
        }

        /// Create a ready file of `bytes` bytes.
        async fn ready(&self, id: &str, bytes: u64) {
            let a = owner();
            self.catalog.create_pending(&new_file(id, &a, bytes)).await.unwrap();
            self.catalog
                .complete_upload(
                    &a,
                    id,
                    FileCompletion {
                        bytes,
                        purpose: "batch".to_owned(),
                        expires_after: None,
                    },
                )
                .await
                .unwrap();
        }

        /// Create a ready file that a user then deleted.
        async fn deleted(&self, id: &str, bytes: u64) {
            self.ready(id, bytes).await;
            assert!(self.catalog.mark_for_deletion(&owner(), id).await.unwrap());
        }

        async fn pass(&self, store: &FakeStore, policy: &FileCleanupPolicy) -> CleanupStats {
            run_cleanup_pass(self.catalog.as_ref(), store, policy, &CancellationToken::new()).await
        }
    }

    fn owner() -> StateOwner {
        StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap()
    }

    fn new_file(id: &str, owner: &StateOwner, max_bytes: u64) -> NewFile {
        NewFile {
            id: id.to_owned(),
            owner: owner.clone(),
            storage_key: format!("key-{id}"),
            filename: format!("{id}.txt"),
            max_bytes,
        }
    }

    fn policy(batch: u32) -> FileCleanupPolicy {
        FileCleanupPolicy {
            sweep_interval: Duration::from_mins(1),
            batch_size: NonZeroU32::new(batch).unwrap(),
            lease: Duration::from_mins(5),
            store_delete_timeout: Duration::from_secs(5),
        }
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn expired_file_is_purged_and_quota_released() {
        let f = Fixture::new().await;
        f.ready("f1", 10).await;
        f.ready("keep", 5).await;
        f.exec("UPDATE {f} SET expires_at = 1 WHERE id = 'f1'").await;

        let store = FakeStore::default();
        let stats = f.pass(&store, &policy(100)).await;

        assert_eq!(
            stats,
            CleanupStats {
                marked_expired: 1,
                purged: 1,
                ..CleanupStats::default()
            }
        );
        assert_eq!(store.deleted(), ["key-f1"]);
        assert_eq!(f.rows().await, 1);
        assert_eq!(f.usage().await, 5);
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn abandoned_pending_upload_is_failed_then_purged() {
        let f = Fixture::new().await;
        f.catalog.create_pending(&new_file("old", &owner(), 100)).await.unwrap();
        f.catalog
            .create_pending(&new_file("recent", &owner(), 50))
            .await
            .unwrap();
        f.exec("UPDATE {f} SET created_at = EXTRACT(EPOCH FROM now())::bigint - 91 * 60 WHERE id = 'old'")
            .await;
        f.exec("UPDATE {f} SET created_at = EXTRACT(EPOCH FROM now())::bigint - 89 * 60 WHERE id = 'recent'")
            .await;

        let store = FakeStore::default();
        let stats = f.pass(&store, &policy(100)).await;

        assert_eq!(
            stats,
            CleanupStats {
                failed_abandoned: 1,
                purged: 1,
                ..CleanupStats::default()
            }
        );
        assert_eq!(store.deleted(), ["key-old"]);
        assert_eq!(
            f.usage().await,
            50,
            "a row younger than 90 minutes keeps its reservation"
        );
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn store_failure_keeps_the_row_until_the_lease_expires() {
        let f = Fixture::new().await;
        f.deleted("f1", 10).await;
        let store = FakeStore {
            failures: AtomicU32::new(1),
            ..FakeStore::default()
        };

        let first = f.pass(&store, &policy(100)).await;
        assert_eq!((first.store_failures, first.purged), (1, 0));
        assert!(!first.catalog_failed, "a store failure is not a catalog failure");
        assert_eq!((f.rows().await, f.usage().await), (1, 10));

        let leased = f.pass(&store, &policy(100)).await;
        assert_eq!(leased, CleanupStats::default(), "the lease is the retry backoff");

        f.exec("UPDATE {f} SET lease_until = 1").await;
        let retried = f.pass(&store, &policy(100)).await;
        assert_eq!(retried.purged, 1);
        assert_eq!(store.deleted(), ["key-f1"]);
        assert_eq!((f.rows().await, f.usage().await), (0, 0));
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn pass_ends_after_a_batch_with_no_successful_delete() {
        let f = Fixture::new().await;
        for i in 0..3 {
            f.deleted(&format!("f{i}"), 10).await;
        }
        let store = FakeStore {
            failures: AtomicU32::new(2),
            ..FakeStore::default()
        };

        let stats = f.pass(&store, &policy(2)).await;

        assert_eq!((stats.store_failures, stats.purged), (2, 0));
        assert!(!stats.catalog_failed);
        assert!(store.deleted().is_empty());
        assert_eq!(f.rows().await, 3, "no second claim after the failed batch");
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn pass_continues_past_a_partly_failed_batch() {
        let f = Fixture::new().await;
        for i in 0..3 {
            f.deleted(&format!("f{i}"), 10).await;
        }
        let store = FakeStore {
            failures: AtomicU32::new(1),
            ..FakeStore::default()
        };

        let stats = f.pass(&store, &policy(2)).await;

        assert_eq!((stats.store_failures, stats.purged), (1, 2));
        assert!(!stats.catalog_failed);
        assert_eq!(f.rows().await, 1, "only the failed, leased row is left");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn concurrent_passes_purge_each_row_once() {
        const FILES: u64 = 24;
        let f = Fixture::new().await;
        for i in 0..FILES {
            f.deleted(&format!("f{i}"), 10).await;
        }
        let store = Arc::new(FakeStore::default());

        let mut tasks = tokio::task::JoinSet::new();
        for _ in 0..3 {
            let catalog = Arc::clone(&f.catalog);
            let store = Arc::clone(&store);
            tasks.spawn(async move {
                run_cleanup_pass(catalog.as_ref(), store.as_ref(), &policy(5), &CancellationToken::new()).await
            });
        }
        let mut purged = 0;
        while let Some(stats) = tasks.join_next().await {
            let stats = stats.unwrap();
            assert!(!stats.catalog_failed);
            assert_eq!(stats.skipped, 0);
            purged += stats.purged;
        }

        assert_eq!(purged, FILES, "every row is purged by exactly one pass");
        let mut deleted = store.deleted();
        deleted.sort();
        deleted.dedup();
        assert_eq!(deleted.len() as u64, FILES, "every object is deleted once");
        assert_eq!((f.rows().await, f.usage().await), (0, 0));
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    #[expect(clippy::too_many_lines, reason = "one scenario across two gated batches")]
    async fn claims_only_one_batch_of_concurrent_deletes_at_a_time() {
        let f = Fixture::new().await;
        for i in 0..10 {
            f.deleted(&format!("f{i}"), 10).await;
        }
        let store = FakeStore {
            delete_gate: Some(DeleteGate {
                started: Semaphore::new(0),
                finish: Semaphore::new(0),
            }),
            ..FakeStore::default()
        };
        let gate = store.delete_gate.as_ref().unwrap();
        let cancel = CancellationToken::new();
        let policy = policy(100);
        let due_rows = "SELECT COUNT(*) FROM {f} WHERE lease_until <= extract(epoch FROM now())::bigint";
        let (stats, ()) = tokio::time::timeout(Duration::from_secs(15), async {
            tokio::join!(run_cleanup_pass(f.catalog.as_ref(), &store, &policy, &cancel), async {
                gate.started.acquire_many(4).await.unwrap().forget();
                assert_eq!(f.scalar(due_rows).await, 6, "only four rows were claimed");
                gate.finish.add_permits(4);

                gate.started.acquire_many(4).await.unwrap().forget();
                assert_eq!(f.scalar(due_rows).await, 2, "the next four rows were claimed");
                cancel.cancel();
                gate.finish.add_permits(4);
            })
        })
        .await
        .expect("both batches should start four concurrent deletes");

        assert_eq!(stats.purged, 8, "all in-flight deletes finish on cancellation");
        assert_eq!((f.rows().await, f.usage().await), (2, 20));
        assert_eq!(f.scalar(due_rows).await, 2, "the remaining rows are still available");
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn cancellation_stops_between_claims_and_batches() {
        let f = Fixture::new().await;
        for i in 0..6 {
            f.deleted(&format!("f{i}"), 10).await;
        }
        let cancel = CancellationToken::new();
        let store = FakeStore {
            cancel_on_delete: Some(cancel.clone()),
            ..FakeStore::default()
        };

        let stats = run_cleanup_pass(f.catalog.as_ref(), &store, &policy(2), &cancel).await;

        assert_eq!(stats.purged, 1, "the claim in flight finishes; the rest wait");
        assert_eq!(store.deleted().len(), 1);
        assert_eq!(f.rows().await, 5);

        let stats = run_cleanup_pass(f.catalog.as_ref(), &store, &policy(2), &cancel).await;
        assert_eq!(stats, CleanupStats::default(), "a cancelled token starts no work");
    }
}
