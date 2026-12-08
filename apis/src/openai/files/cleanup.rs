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
    num::NonZeroU32,
    time::{Duration, Instant},
};

use praxis_ai_store::{CatalogError, CleanupClaim, FileCatalog};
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

/// Resolved settings of the cleanup sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileCleanupPolicy {
    /// Time between passes.
    pub sweep_interval: Duration,
    /// Rows handled by one catalog call.
    pub batch_size: NonZeroU32,
    /// Age after which a pending upload counts as abandoned. It must exceed
    /// the maximum active upload duration.
    pub abandon_after: Duration,
    /// Claim lease. It is also the retry delay after a failed byte deletion.
    /// A pass stops handing out deletes half a lease after the claim.
    pub lease: Duration,
    /// Bound on one byte-store deletion.
    pub store_delete_timeout: Duration,
}

/// Margin added to the longest upload duration before a pending upload counts
/// as abandoned.
const ABANDON_MARGIN: Duration = Duration::from_mins(15);

/// Resolve the cleanup policy of one filter entry.
///
/// `sweep_interval` and `sweep_batch_size` come from the config.
/// `abandon_after` is derived from the upload limits, so it always exceeds the
/// longest active upload. The lease and the byte-delete bound are constants.
///
/// # Errors
///
/// Returns [`FilterError`] when the config does not parse, `sweep_interval` is
/// zero or the upload timeouts are out of range.
pub fn cleanup_policy_from_files(filter_config: &serde_yaml::Value) -> Result<FileCleanupPolicy, FilterError> {
    let cfg: FilesConfig = parse_filter_config(FILES_FILTER_NAME, filter_config)?;
    validate_cleanup(&cfg)?;
    cleanup_policy(&cfg)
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
    derive_abandon_after(cfg)?;
    Ok(())
}

/// Derive how long a pending upload may sit before it counts as abandoned: the
/// longest active upload plus [`ABANDON_MARGIN`].
fn derive_abandon_after(cfg: &FilesConfig) -> Result<Duration, FilterError> {
    let limits = FileServiceLimits::new(cfg.upload_timeout, cfg.reconciliation_timeout, cfg.max_file_bytes)
        .map_err(|error| FilterError::from(format!("{FILES_FILTER_NAME}: {error}")))?;
    limits
        .max_upload_duration()
        .checked_add(ABANDON_MARGIN)
        .ok_or_else(|| FilterError::from(format!("{FILES_FILTER_NAME}: upload timeouts are out of range")))
}

/// Resolve the cleanup policy of a parsed config.
///
/// # Errors
///
/// Returns [`FilterError`] when the upload timeouts are out of range.
pub(crate) fn cleanup_policy(cfg: &FilesConfig) -> Result<FileCleanupPolicy, FilterError> {
    let abandon_after = derive_abandon_after(cfg)?;
    Ok(FileCleanupPolicy {
        sweep_interval: cfg.sweep_interval,
        batch_size: cfg.sweep_batch_size,
        abandon_after,
        lease: CLEANUP_LEASE,
        store_delete_timeout: STORE_DELETE_TIMEOUT,
    })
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
/// A catalog error or timeout ends the pass, and the next tick retries.
/// Cancellation is checked between batches and between claims. A byte-store
/// failure leaves its row for the lease to retry. If a whole batch fails, the
/// pass ends after it and the next tick retries.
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
            catalog.fail_abandoned_uploads(policy.abandon_after, batch)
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
    let batch = policy.batch_size.get();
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
        for claim in &claims {
            if cancel.is_cancelled() || deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            if !purge_one(catalog, store, policy, claim, stats).await {
                return false;
            }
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

/// Delete one claim's bytes, then release its row.
///
/// The return value says whether the pass may continue, not whether this claim
/// was purged:
///
/// - `true`: continue. This covers a purge, a skipped claim, and a failed or timed-out byte deletion. After a deletion
///   failure the row is neither completed nor released; its lease is the retry delay, and one bad object must not block
///   the rest of the batch.
/// - `false`: the catalog failed in `complete_cleanup`, so the pass ends and the next tick retries.
async fn purge_one(
    catalog: &dyn FileCatalog,
    store: &dyn FileStore,
    policy: &FileCleanupPolicy,
    claim: &CleanupClaim,
    stats: &mut CleanupStats,
) -> bool {
    match tokio::time::timeout(policy.store_delete_timeout, store.delete(&claim.storage_key)).await {
        Ok(Ok(())) => {},
        Ok(Err(e)) => {
            stats.store_failures += 1;
            warn!(file_id = %claim.id, error = store_error_variant(&e), "file byte deletion failed; will retry");
            return true;
        },
        Err(_elapsed) => {
            stats.store_failures += 1;
            warn!(file_id = %claim.id, error = "timeout", "file byte deletion failed; will retry");
            return true;
        },
    }
    match catalog_call("complete", catalog.complete_cleanup(claim)).await {
        Some(true) => stats.purged += 1,
        Some(false) => stats.skipped += 1,
        None => return false,
    }
    true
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
    use tokio_util::sync::CancellationToken;

    use super::{CleanupStats, FileCleanupPolicy, run_cleanup_pass};
    use crate::openai::files::{FileStore, FileStoreError, FileStoreWriter, FileStream};

    /// Per-tenant quota, far above anything the tests store.
    const LIMIT: u64 = 1_000_000;

    /// Byte store that records successful deletions and can fail or cancel.
    #[derive(Default)]
    struct FakeStore {
        /// Keys deleted successfully, in order.
        deleted: Mutex<Vec<String>>,
        /// Deletions still to fail before succeeding.
        failures: AtomicU32,
        /// Token cancelled on the first deletion, to stop a pass midway.
        cancel_on_delete: Option<CancellationToken>,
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
            abandon_after: Duration::from_mins(1),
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
        f.catalog.create_pending(&new_file("live", &owner(), 50)).await.unwrap();
        f.exec("UPDATE {f} SET created_at = 1 WHERE id = 'old'").await;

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
        assert_eq!(f.usage().await, 50, "a live upload keeps its reservation");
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
