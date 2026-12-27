// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Default implementation of the Files service.

mod upload;

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use futures::TryStreamExt as _;
use praxis_ai_store::{FileCatalog, StateOwner, StoredFile};

use super::{FileDownload, FileService, FileServiceError, FileUploadSession};
use crate::openai::files::{FileInfo, FileList, FilePage, FileStore};

/// Invalid configuration for the default Files service.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum FileServiceConfigError {
    /// The main upload deadline must allow time for the upload to run.
    #[error("upload_timeout must be greater than zero")]
    ZeroUploadTimeout,
    /// The combined timeouts exceed 60 minutes.
    #[error("upload_timeout plus reconciliation_timeout must be at most 60 minutes")]
    UploadDeadlineOutOfRange,
}

/// Per-upload limits of [`DefaultFileService`], validated once at construction
/// so that building a service from them cannot fail.
#[derive(Debug, Clone, Copy)]
pub struct FileServiceLimits {
    /// Time allowed for reservation, streaming, publication, and normal completion.
    upload_timeout: Duration,
    /// Time allowed for catalog completion recovery or failed upload cleanup.
    reconciliation_timeout: Duration,
    /// Combined upload and reconciliation budget.
    max_upload_duration: Duration,
    /// Maximum size of one file in bytes.
    max_file_bytes: u64,
}

impl FileServiceLimits {
    /// Upper bound on the combined upload and reconciliation time across all Files services.
    pub(crate) const MAX_UPLOAD_DURATION: Duration = Duration::from_mins(60);

    /// Maximum active upload duration, including reconciliation.
    pub const fn max_upload_duration(&self) -> Duration {
        self.max_upload_duration
    }

    /// Validate the limits.
    ///
    /// `upload_timeout` covers reservation through normal catalog completion.
    /// `reconciliation_timeout` extends that deadline for retrying a timed-out
    /// catalog completion. Cleanup has one reconciliation window from its
    /// first attempt, capped at the extended upload deadline. A zero value
    /// skips the retry and leaves cleanup to the reaper.
    /// `max_file_bytes` caps each upload's quota request and bytes.
    ///
    /// # Errors
    ///
    /// Returns [`FileServiceConfigError`] if `upload_timeout` is zero or the
    /// combined timeouts exceed 60 minutes.
    pub fn new(
        upload_timeout: Duration,
        reconciliation_timeout: Duration,
        max_file_bytes: u64,
    ) -> Result<Self, FileServiceConfigError> {
        if upload_timeout.is_zero() {
            return Err(FileServiceConfigError::ZeroUploadTimeout);
        }
        let max_upload_duration = upload_timeout
            .checked_add(reconciliation_timeout)
            .filter(|&duration| duration <= Self::MAX_UPLOAD_DURATION)
            .ok_or(FileServiceConfigError::UploadDeadlineOutOfRange)?;
        Ok(Self {
            upload_timeout,
            reconciliation_timeout,
            max_upload_duration,
            max_file_bytes,
        })
    }
}

/// Default implementation of the Files service.
pub struct DefaultFileService {
    /// Metadata catalog.
    catalog: Arc<dyn FileCatalog>,
    /// Byte store.
    store: Arc<dyn FileStore>,
    /// Per-upload limits.
    limits: FileServiceLimits,
}

impl DefaultFileService {
    /// Create a service with a catalog, a byte store, and validated per-upload limits.
    pub fn new(catalog: Arc<dyn FileCatalog>, store: Arc<dyn FileStore>, limits: FileServiceLimits) -> Self {
        Self { catalog, store, limits }
    }

    /// Maximum active upload duration, including reconciliation.
    /// The reaper's abandonment threshold must exceed this by a safety margin.
    pub const fn max_upload_duration(&self) -> Duration {
        self.limits.max_upload_duration()
    }

    /// Look up a ready file visible to the caller's tenant.
    async fn get_ready(&self, owner: &StateOwner, id: &str) -> Result<StoredFile, FileServiceError> {
        self.catalog
            .get_ready(owner, id)
            .await?
            .ok_or(FileServiceError::NotFound)
    }
}

#[async_trait]
impl FileService for DefaultFileService {
    async fn begin_upload(
        &self,
        owner: &StateOwner,
        filename: String,
        size_hint: Option<u64>,
    ) -> Result<Box<dyn FileUploadSession + 'static>, FileServiceError> {
        let session = upload::Upload::begin(self, owner, filename, size_hint).await?;
        Ok(Box::new(session))
    }

    async fn retrieve(&self, owner: &StateOwner, id: &str) -> Result<FileInfo, FileServiceError> {
        let stored = self.get_ready(owner, id).await?;
        Ok(FileInfo::try_from(stored.record)?)
    }

    async fn list(&self, owner: &StateOwner, options: &FileList) -> Result<FilePage, FileServiceError> {
        let page = self.catalog.list_ready(owner, &options.into()).await?;
        Ok(FilePage::try_from(page)?)
    }

    async fn content(&self, owner: &StateOwner, id: &str) -> Result<FileDownload, FileServiceError> {
        let StoredFile { record, storage_key } = self.get_ready(owner, id).await?;
        let info = FileInfo::try_from(record)?;
        let content = self.store.read(&storage_key).await?.map_err(FileServiceError::from);
        Ok(FileDownload {
            info,
            content: Box::pin(content),
        })
    }

    async fn delete(&self, owner: &StateOwner, id: &str) -> Result<(), FileServiceError> {
        // A file already marked for deletion is reported as not found, like
        // every other hidden file: only the call that hides it succeeds.
        if self.catalog.mark_for_deletion(owner, id).await? {
            Ok(())
        } else {
            Err(FileServiceError::NotFound)
        }
    }
}

#[cfg(all(test, feature = "_store-postgres", feature = "openai-files-s3"))]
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
    //! `DefaultFileService` against a real `PostgreSQL` catalog and an in-memory
    //! object store.
    //!
    //! Every test needs a disposable `PostgreSQL` via `DATABASE_URL` and is
    //! `#[ignore]`d (`make test-postgres-unit` runs them).

    use std::{sync::Arc, time::Duration};

    use bytes::Bytes;
    use futures::TryStreamExt as _;
    use object_store::memory::InMemory;
    use praxis_ai_store::{CleanupState, FileCatalog as _, FileCompletion, NewFile, SslMode, StateOwner};
    use praxis_ai_store_backends::{PgTlsConfig, PostgresFileCatalog};
    use sqlx::{AssertSqlSafe, PgPool};

    use super::{DefaultFileService, FileServiceLimits};
    use crate::openai::files::{
        FileInfo, FileList, FileListOrder, FilePurpose, FileService as _, FileServiceError, FileStore as _,
        FileUploadMetadata, UploadPurpose, store::object_store_adapter::ObjectStoreFileStore,
    };

    /// Distinguish fixtures created in the same clock tick.
    static NEXT_TABLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Per-tenant quota, far above anything the tests store.
    const LIMIT: u64 = 1_000_000;

    /// A catalog, a service over it, and a side pool for fixture SQL.
    struct Fixture {
        /// Catalog used to create fixture files.
        catalog: Arc<PostgresFileCatalog>,
        /// Service under test.
        service: DefaultFileService,
        /// Byte store used to verify publication and cleanup.
        store: Arc<ObjectStoreFileStore>,
        /// Side connection for backdating rows.
        pool: PgPool,
        /// Catalog table name.
        table: String,
    }

    /// A catalog table name unique to this process, instant and call.
    fn unique_table_name() -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let sequence = NEXT_TABLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let pid = std::process::id();
        format!("files_svc_{pid:x}_{nanos:x}_{sequence:x}")
    }

    impl Fixture {
        async fn new() -> Self {
            Self::with_max_file_bytes(512 * 1024 * 1024).await
        }

        async fn with_max_file_bytes(max_file_bytes: u64) -> Self {
            let url = std::env::var("DATABASE_URL").expect("disposable test database");
            let table = unique_table_name();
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
            let store = Arc::new(ObjectStoreFileStore::new(InMemory::new()));
            let limits =
                FileServiceLimits::new(Duration::from_mins(15), Duration::from_secs(10), max_file_bytes).unwrap();
            let service = DefaultFileService::new(
                Arc::<PostgresFileCatalog>::clone(&catalog),
                Arc::<ObjectStoreFileStore>::clone(&store),
                limits,
            );
            Self {
                catalog,
                service,
                store,
                pool,
                table,
            }
        }

        /// Create a ready file with `bytes` bytes and `purpose`.
        async fn ready(&self, owner: &StateOwner, id: &str, bytes: u64, purpose: &str) {
            self.catalog.create_pending(&new_file(id, owner, bytes)).await.unwrap();
            self.catalog
                .complete_upload(owner, id, completion(bytes, purpose, None))
                .await
                .unwrap();
        }

        /// Force `created_at` so ordering does not depend on the clock.
        async fn set_created_at(&self, id: &str, created_at: i64) {
            let sql = format!("UPDATE {} SET created_at = {created_at} WHERE id = '{id}'", self.table);
            sqlx::query(AssertSqlSafe(sql)).execute(&self.pool).await.unwrap();
        }

        async fn list_ids(&self, owner: &StateOwner, list: &FileList) -> (Vec<String>, bool) {
            let page = self.service.list(owner, list).await.unwrap();
            (page.data.into_iter().map(|f| f.id).collect(), page.has_more)
        }
    }

    fn owner(tenant: &str) -> StateOwner {
        StateOwner::from_trusted_parts(tenant, "issuer", "subject").unwrap()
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

    fn completion(bytes: u64, purpose: &str, expires_after: Option<Duration>) -> FileCompletion {
        FileCompletion {
            bytes,
            purpose: purpose.to_owned(),
            expires_after,
        }
    }

    fn list(limit: u32, order: FileListOrder) -> FileList {
        FileList {
            purpose: None,
            limit,
            order,
            after: None,
        }
    }

    fn ids(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| (*s).to_owned()).collect()
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    #[expect(clippy::too_many_lines, reason = "linear upload visibility and quota assertions")]
    async fn upload_publishes_bytes_and_settles_quota() {
        let f = Fixture::new().await;
        let a = owner("a");
        let filename = "../client-\u{00e9}.jsonl";
        let mut upload = f.service.begin_upload(&a, filename.to_owned(), None).await.unwrap();
        upload.write_chunk(Bytes::from_static(b"abc")).await.unwrap();
        assert_eq!(f.list_ids(&a, &list(10, FileListOrder::Asc)).await, (vec![], false));
        assert!(matches!(
            f.service.begin_upload(&a, "another".to_owned(), Some(1)).await,
            Err(FileServiceError::QuotaExceeded)
        ));

        upload.write_chunk(Bytes::from_static(b"def")).await.unwrap();
        let info = upload
            .finish(FileUploadMetadata {
                purpose: UploadPurpose::Batch,
                expires_after: None,
            })
            .await
            .unwrap();
        assert_eq!(info.filename, filename);
        assert_eq!(info.bytes, 6);
        assert_eq!(info.purpose, FilePurpose::Batch);
        assert_eq!(info.expires_at, Some(info.created_at + 2_592_000));
        assert_eq!(f.service.retrieve(&a, &info.id).await.unwrap(), info);
        assert!(matches!(
            f.service.retrieve(&owner("b"), &info.id).await,
            Err(FileServiceError::NotFound)
        ));

        let stored = f.catalog.get_ready(&a, &info.id).await.unwrap().unwrap();
        assert!(!stored.storage_key.contains("client"));
        let chunks: Vec<Bytes> = f
            .store
            .read(&stored.storage_key)
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(chunks.concat(), b"abcdef");
        f.service
            .begin_upload(&a, filename.to_owned(), Some(1))
            .await
            .unwrap()
            .abort()
            .await
            .unwrap();
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn upload_enforces_the_configured_file_size_limit() {
        let f = Fixture::with_max_file_bytes(3).await;
        let a = owner("a");
        let mut upload = f.service.begin_upload(&a, "large".to_owned(), Some(100)).await.unwrap();
        upload.write_chunk(Bytes::from_static(b"abc")).await.unwrap();
        assert!(matches!(
            upload.write_chunk(Bytes::from_static(b"d")).await,
            Err(FileServiceError::UploadTooLarge)
        ));
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn quota_rejection_keeps_reservation_until_cleanup() {
        let f = Fixture::new().await;
        let a = owner("a");
        f.ready(&a, "existing", LIMIT - 4, "assistants").await;
        let mut upload = f.service.begin_upload(&a, "large".to_owned(), Some(6)).await.unwrap();
        upload.write_chunk(Bytes::from_static(b"abc")).await.unwrap();
        assert!(matches!(
            upload.write_chunk(Bytes::from_static(b"defg")).await,
            Err(FileServiceError::QuotaExceeded)
        ));
        assert!(matches!(
            f.service.begin_upload(&a, "another".to_owned(), Some(1)).await,
            Err(FileServiceError::QuotaExceeded)
        ));

        let claims = f.catalog.claim_cleanup(Duration::from_secs(60), 10).await.unwrap();
        let [claim] = claims.as_slice() else {
            panic!("expected exactly one failed upload");
        };
        assert_eq!(claim.state, CleanupState::Failed);
        assert!(f.store.read(&claim.storage_key).await.is_err());
        f.store.delete(&claim.storage_key).await.unwrap();
        assert!(f.catalog.complete_cleanup(claim).await.unwrap());
        f.service
            .begin_upload(&a, "retry".to_owned(), Some(4))
            .await
            .unwrap()
            .abort()
            .await
            .unwrap();
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn concurrent_fixtures_keep_files_separate() {
        let (first, second) = tokio::join!(Fixture::new(), Fixture::new());
        let tenant = owner("a");
        let options = list(10, FileListOrder::Asc);

        first.ready(&tenant, "shared", 1, "assistants").await;
        assert_eq!(second.list_ids(&tenant, &options).await, (vec![], false));

        second.ready(&tenant, "shared", 1, "assistants").await;
        first.service.delete(&tenant, "shared").await.unwrap();
        assert_eq!(first.list_ids(&tenant, &options).await, (vec![], false));
        assert_eq!(second.list_ids(&tenant, &options).await, (ids(&["shared"]), false));
    }

    // ---- retrieve ----

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn retrieve_returns_ready_file() {
        let f = Fixture::new().await;
        let a = owner("a");
        f.catalog.create_pending(&new_file("f1", &a, 10)).await.unwrap();
        let record = f
            .catalog
            .complete_upload(&a, "f1", completion(7, "batch", Some(Duration::from_secs(3_600))))
            .await
            .unwrap();

        let info = f.service.retrieve(&a, "f1").await.unwrap();
        assert_eq!(
            info,
            FileInfo {
                id: "f1".to_owned(),
                bytes: 7,
                created_at: record.created_at,
                expires_at: Some(record.created_at + 3_600),
                filename: "f1.txt".to_owned(),
                purpose: FilePurpose::Batch,
            }
        );
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    #[expect(
        clippy::too_many_lines,
        reason = "covers catalog visibility for both read operations"
    )]
    async fn reads_hide_every_non_visible_file() {
        let f = Fixture::new().await;
        let a = owner("a");
        let b = owner("b");

        f.ready(&a, "ready", 1, "assistants").await;
        f.catalog.create_pending(&new_file("pending", &a, 1)).await.unwrap();
        f.catalog.create_pending(&new_file("failed", &a, 1)).await.unwrap();
        f.catalog.fail_upload(&a, "failed").await.unwrap();
        f.ready(&a, "deleting", 1, "assistants").await;
        f.catalog.mark_for_deletion(&a, "deleting").await.unwrap();
        f.catalog.create_pending(&new_file("expired", &a, 1)).await.unwrap();
        f.catalog
            .complete_upload(&a, "expired", completion(1, "assistants", Some(Duration::ZERO)))
            .await
            .unwrap();

        f.service.retrieve(&a, "ready").await.unwrap();
        for (tenant, id) in [
            (&a, "missing"),
            (&a, "pending"),
            (&a, "failed"),
            (&a, "deleting"),
            (&a, "expired"),
            (&b, "ready"),
        ] {
            assert!(
                matches!(f.service.retrieve(tenant, id).await, Err(FileServiceError::NotFound)),
                "{id}"
            );
            assert!(
                matches!(f.service.content(tenant, id).await, Err(FileServiceError::NotFound)),
                "{id}"
            );
        }
    }

    // ---- download ----

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn content_reads_the_catalog_storage_key_for_the_tenant() {
        let f = Fixture::new().await;
        let a = owner("a");
        let file = new_file("file_download", &a, 4);
        let bytes = Bytes::from_static(b"a\x00\xffz");
        f.catalog.create_pending(&file).await.unwrap();
        let mut writer = f.service.store.begin_write(&file.storage_key, 4).await.unwrap();
        writer.write_chunk(bytes.slice(..2)).await.unwrap();
        writer.write_chunk(bytes.slice(2..)).await.unwrap();
        let len = writer.finish().await.unwrap();
        f.catalog
            .complete_upload(&a, &file.id, completion(len, "user_data", None))
            .await
            .unwrap();

        let tenant_peer = StateOwner::from_trusted_parts("a", "issuer", "another-subject").unwrap();
        let download = f.service.content(&tenant_peer, &file.id).await.unwrap();
        assert_eq!(download.info, f.service.retrieve(&a, &file.id).await.unwrap());
        let body: Vec<Bytes> = download.content.try_collect().await.unwrap();
        assert_eq!(body.concat(), bytes.as_ref());

        f.service.store.delete(&file.storage_key).await.unwrap();
        assert!(matches!(
            f.service.content(&a, &file.id).await,
            Err(FileServiceError::Store(_))
        ));
    }

    // ---- list ----

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn list_orders_by_created_at_then_id() {
        let f = Fixture::new().await;
        let a = owner("a");
        for id in ["c", "a", "b", "d"] {
            f.ready(&a, id, 1, "assistants").await;
        }
        // `a`, `b` and `c` tie on created_at; `d` is newer.
        for id in ["a", "b", "c"] {
            f.set_created_at(id, 100).await;
        }
        f.set_created_at("d", 200).await;

        let (asc, has_more) = f.list_ids(&a, &list(10, FileListOrder::Asc)).await;
        assert_eq!(asc, ids(&["a", "b", "c", "d"]));
        assert!(!has_more);
        let (desc, _) = f.list_ids(&a, &list(10, FileListOrder::Desc)).await;
        assert_eq!(desc, ids(&["d", "c", "b", "a"]));
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn list_limit_and_has_more() {
        let f = Fixture::new().await;
        let a = owner("a");
        for (id, ts) in ["a", "b", "c"].into_iter().zip(100_i64..) {
            f.ready(&a, id, 1, "assistants").await;
            f.set_created_at(id, ts).await;
        }

        assert_eq!(
            f.list_ids(&a, &list(2, FileListOrder::Asc)).await,
            (ids(&["a", "b"]), true)
        );
        // A page that exactly drains the list has no successor.
        assert_eq!(
            f.list_ids(&a, &list(3, FileListOrder::Asc)).await,
            (ids(&["a", "b", "c"]), false)
        );
        assert_eq!(
            f.list_ids(&owner("empty"), &list(10, FileListOrder::Asc)).await,
            (vec![], false)
        );
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn list_filters_by_purpose() {
        let f = Fixture::new().await;
        let a = owner("a");
        f.ready(&a, "x", 1, "assistants").await;
        f.ready(&a, "y", 1, "batch").await;
        f.set_created_at("x", 100).await;
        f.set_created_at("y", 101).await;

        let query = FileList {
            purpose: Some("batch".to_owned()),
            ..list(10, FileListOrder::Asc)
        };
        assert_eq!(f.list_ids(&a, &query).await, (ids(&["y"]), false));
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn list_after_cursor_pages_through_all_files() {
        let f = Fixture::new().await;
        let a = owner("a");
        for (id, i) in ["a", "b", "c", "d", "e"].into_iter().zip(0_i64..) {
            f.ready(&a, id, 1, "assistants").await;
            // Pairs tie on created_at so the cursor must break ties by id.
            f.set_created_at(id, 100 + i / 2).await;
        }

        let mut seen = Vec::new();
        let mut after = None;
        loop {
            let query = FileList {
                after: after.clone(),
                ..list(2, FileListOrder::Asc)
            };
            let page = f.service.list(&a, &query).await.unwrap();
            seen.extend(page.data.iter().map(|file| file.id.clone()));
            if !page.has_more {
                break;
            }
            after = page.data.last().map(|file| file.id.clone());
        }
        assert_eq!(seen, ids(&["a", "b", "c", "d", "e"]));
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn list_missing_cursor_is_not_found() {
        let f = Fixture::new().await;
        let a = owner("a");
        f.ready(&a, "mine", 1, "assistants").await;
        f.ready(&owner("b"), "theirs", 1, "assistants").await;

        for cursor in ["missing", "theirs"] {
            let query = FileList {
                after: Some(cursor.to_owned()),
                ..list(10, FileListOrder::Asc)
            };
            assert!(
                matches!(f.service.list(&a, &query).await, Err(FileServiceError::CursorNotFound)),
                "{cursor}"
            );
        }
    }
    // ---- delete ----

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn delete_hides_the_file_immediately() {
        let f = Fixture::new().await;
        let a = owner("a");
        f.ready(&a, "gone", 1, "assistants").await;
        f.ready(&a, "kept", 1, "assistants").await;

        f.service.delete(&a, "gone").await.unwrap();

        assert!(matches!(
            f.service.retrieve(&a, "gone").await,
            Err(FileServiceError::NotFound)
        ));
        assert_eq!(
            f.list_ids(&a, &list(10, FileListOrder::Asc)).await,
            (ids(&["kept"]), false)
        );
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn delete_twice_is_not_found() {
        let f = Fixture::new().await;
        let a = owner("a");
        f.ready(&a, "f1", 1, "assistants").await;

        f.service.delete(&a, "f1").await.unwrap();
        assert!(matches!(
            f.service.delete(&a, "f1").await,
            Err(FileServiceError::NotFound)
        ));
    }

    #[tokio::test]
    #[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
    async fn delete_rejects_every_non_visible_file() {
        let f = Fixture::new().await;
        let a = owner("a");
        let b = owner("b");

        f.ready(&a, "ready", 1, "assistants").await;
        f.catalog.create_pending(&new_file("pending", &a, 1)).await.unwrap();
        f.catalog.create_pending(&new_file("failed", &a, 1)).await.unwrap();
        f.catalog.fail_upload(&a, "failed").await.unwrap();
        f.catalog.create_pending(&new_file("expired", &a, 1)).await.unwrap();
        f.catalog
            .complete_upload(&a, "expired", completion(1, "assistants", Some(Duration::ZERO)))
            .await
            .unwrap();

        for id in ["missing", "pending", "failed", "expired"] {
            assert!(
                matches!(f.service.delete(&a, id).await, Err(FileServiceError::NotFound)),
                "{id}"
            );
        }
        assert!(
            matches!(f.service.delete(&b, "ready").await, Err(FileServiceError::NotFound)),
            "other tenant"
        );
        // The rejected attempts left the owner's file untouched.
        f.service.retrieve(&a, "ready").await.unwrap();
    }
}
