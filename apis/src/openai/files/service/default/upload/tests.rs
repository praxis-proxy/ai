// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Upload service tests with controllable catalog and byte-store failures.

use std::{future::pending, pin::pin, sync::Mutex};

use praxis_ai_store::{CleanupClaim, FileListQuery, FileRecordPage, StoredFile};

use super::*;
use crate::openai::files::{
    FileExpiration, FileService as _, FileServiceConfigError, FileServiceLimits, FileStore, FileStoreError, FileStream,
};

/// Upload deadline used by the service fixture.
const UPLOAD_TIMEOUT: Duration = Duration::from_secs(2);
/// Time allowed for reconciliation in the service fixture.
const RECONCILIATION_TIMEOUT: Duration = Duration::from_secs(3);
/// Per-file size limit used by the service fixture.
const MAX_FILE_BYTES: u64 = 6;

/// Operations the service performs on the two backends.
#[derive(Debug, PartialEq, Eq)]
enum Call {
    Reserve(NewFile),
    Open(String, u64),
    Write(Bytes),
    Publish,
    Complete(String, FileCompletion),
    Abort,
    Fail(String),
}

/// A simulated backend failure.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    LostReservationReply,
    StalledReservationReply,
    StalledReservationAndFailureMark,
    Open,
    OpenWithStalledFailureMark,
    Write,
    StalledWrite,
    StalledAbort,
    StalledFailureMark,
    Publish,
    PublishWithStalledFailureMark,
    YieldBeforePublish,
    LostCompletion,
    StalledCompletionReply,
    StalledSecondCompletionReply,
    StalledCompletions,
    CatalogUnavailable,
}

/// Both ports share a call log so tests can check operation ordering.
struct Backend {
    calls: Mutex<Vec<Call>>,
    quota: u64,
    fault: Fault,
}

impl Backend {
    fn new(quota: u64, fault: Fault) -> Arc<Self> {
        Arc::new(Self {
            calls: Mutex::default(),
            quota,
            fault,
        })
    }

    fn setup(quota: u64, fault: Fault) -> (Arc<Self>, DefaultFileService, StateOwner) {
        let backend = Self::new(quota, fault);
        let service = backend.service(UPLOAD_TIMEOUT, RECONCILIATION_TIMEOUT).unwrap();
        let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
        (backend, service, owner)
    }

    fn service(
        self: &Arc<Self>,
        upload_timeout: Duration,
        reconciliation_timeout: Duration,
    ) -> Result<DefaultFileService, FileServiceConfigError> {
        let limits = FileServiceLimits::new(upload_timeout, reconciliation_timeout, MAX_FILE_BYTES)?;
        Ok(DefaultFileService::new(
            Arc::<Self>::clone(self),
            Arc::new(StubStore(Arc::clone(self))),
            limits,
        ))
    }

    fn push(&self, call: Call) {
        self.calls.lock().unwrap().push(call);
    }

    fn take_calls(&self) -> Vec<Call> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }
}

#[async_trait]
impl FileCatalog for Backend {
    async fn create_pending(&self, file: &NewFile) -> Result<u64, CatalogError> {
        self.push(Call::Reserve(file.clone()));
        let reserved = self.quota.min(file.max_bytes);
        match self.fault {
            Fault::LostReservationReply => Err(CatalogError::Backend("lost reservation reply".into())),
            Fault::StalledReservationReply | Fault::StalledReservationAndFailureMark => pending().await,
            _ if reserved == 0 => Err(CatalogError::QuotaExceeded),
            _ => Ok(reserved),
        }
    }

    async fn complete_upload(
        &self,
        _owner: &StateOwner,
        id: &str,
        completion: FileCompletion,
    ) -> Result<FileRecord, CatalogError> {
        let record = FileRecord {
            id: id.to_owned(),
            bytes: completion.bytes,
            created_at: 100,
            expires_at: completion
                .expires_after
                .map(|duration| 100 + i64::try_from(duration.as_secs()).unwrap()),
            filename: "fixture".to_owned(),
            purpose: completion.purpose.clone(),
        };
        let previous_attempts = {
            let mut calls = self.calls.lock().unwrap();
            let previous_attempts = calls.iter().filter(|call| matches!(call, Call::Complete(..))).count();
            calls.push(Call::Complete(id.to_owned(), completion));
            previous_attempts
        };
        match (self.fault, previous_attempts) {
            (Fault::CatalogUnavailable, _) | (Fault::LostCompletion | Fault::StalledSecondCompletionReply, 0) => {
                Err(CatalogError::Backend("injected catalog failure".into()))
            },
            (Fault::StalledCompletionReply, 0)
            | (Fault::StalledSecondCompletionReply, 1)
            | (Fault::StalledCompletions, _) => pending().await,
            _ => Ok(record),
        }
    }

    async fn fail_upload(&self, _owner: &StateOwner, id: &str) -> Result<(), CatalogError> {
        self.push(Call::Fail(id.to_owned()));
        if matches!(
            self.fault,
            Fault::StalledFailureMark
                | Fault::StalledReservationAndFailureMark
                | Fault::OpenWithStalledFailureMark
                | Fault::PublishWithStalledFailureMark
        ) {
            pending::<()>().await;
        }
        Ok(())
    }

    async fn get_ready(&self, _owner: &StateOwner, _id: &str) -> Result<Option<StoredFile>, CatalogError> {
        unimplemented!()
    }

    async fn list_ready(&self, _owner: &StateOwner, _query: &FileListQuery) -> Result<FileRecordPage, CatalogError> {
        unimplemented!()
    }

    async fn mark_for_deletion(&self, _owner: &StateOwner, _id: &str) -> Result<bool, CatalogError> {
        unimplemented!()
    }

    async fn mark_expired_for_deletion(&self, _limit: u32) -> Result<u32, CatalogError> {
        unimplemented!()
    }

    async fn fail_abandoned_uploads(&self, _abandon_after: Duration, _limit: u32) -> Result<u32, CatalogError> {
        unimplemented!()
    }

    async fn claim_cleanup(&self, _lease: Duration, _limit: u32) -> Result<Vec<CleanupClaim>, CatalogError> {
        unimplemented!()
    }

    async fn complete_cleanup(&self, _claim: &CleanupClaim) -> Result<bool, CatalogError> {
        unimplemented!()
    }
}

/// A byte store that records calls and can inject store errors.
struct StubStore(Arc<Backend>);

/// Writer and its byte count.
struct StubWriter {
    backend: Arc<Backend>,
    bytes: u64,
}

#[async_trait]
impl FileStore for StubStore {
    async fn begin_write(
        &self,
        key: &str,
        reserved_bytes: u64,
    ) -> Result<Box<dyn FileStoreWriter + 'static>, FileStoreError> {
        self.0.push(Call::Open(key.to_owned(), reserved_bytes));
        if matches!(self.0.fault, Fault::Open | Fault::OpenWithStalledFailureMark) {
            return Err(store_error());
        }
        Ok(Box::new(StubWriter {
            backend: Arc::clone(&self.0),
            bytes: 0,
        }))
    }

    async fn read(&self, _key: &str) -> Result<FileStream<FileStoreError>, FileStoreError> {
        unimplemented!()
    }

    async fn delete(&self, _key: &str) -> Result<(), FileStoreError> {
        unimplemented!()
    }
}

#[async_trait]
impl FileStoreWriter for StubWriter {
    async fn write_chunk(&mut self, chunk: Bytes) -> Result<(), FileStoreError> {
        self.bytes += u64::try_from(chunk.len()).unwrap();
        self.backend.push(Call::Write(chunk));
        if self.backend.fault == Fault::Write {
            return Err(store_error());
        }
        if matches!(
            self.backend.fault,
            Fault::StalledWrite | Fault::StalledAbort | Fault::StalledFailureMark
        ) {
            pending::<()>().await;
        }
        Ok(())
    }

    async fn finish(self: Box<Self>) -> Result<u64, FileStoreError> {
        if self.backend.fault == Fault::YieldBeforePublish {
            tokio::task::yield_now().await;
        }
        self.backend.push(Call::Publish);
        if matches!(
            self.backend.fault,
            Fault::Publish | Fault::PublishWithStalledFailureMark
        ) {
            return Err(store_error());
        }
        Ok(self.bytes)
    }

    async fn abort(self: Box<Self>) -> Result<(), FileStoreError> {
        self.backend.push(Call::Abort);
        match self.backend.fault {
            Fault::StalledAbort => pending::<()>().await,
            // Consume some of the shared budget before the catalog call stalls.
            Fault::StalledFailureMark => tokio::time::sleep(RECONCILIATION_TIMEOUT / 2).await,
            _ => (),
        }
        Ok(())
    }
}

fn store_error() -> FileStoreError {
    FileStoreError::Backend("injected store failure".into())
}

fn metadata(expires_after: Option<u32>) -> FileUploadMetadata {
    FileUploadMetadata {
        purpose: UploadPurpose::UserData,
        expires_after: expires_after.map(|seconds| FileExpiration { seconds }),
    }
}

#[test]
fn rejects_invalid_timeouts_at_construction() {
    let backend = Backend::new(10, Fault::None);
    assert!(matches!(
        backend.service(Duration::ZERO, RECONCILIATION_TIMEOUT),
        Err(FileServiceConfigError::ZeroUploadTimeout)
    ));
    assert!(backend.service(Duration::from_mins(59), Duration::from_mins(1)).is_ok());
    for (upload_timeout, reconciliation_timeout) in [
        (Duration::from_mins(60), Duration::from_nanos(1)),
        (Duration::MAX, Duration::ZERO),
        (UPLOAD_TIMEOUT, Duration::MAX),
    ] {
        assert!(matches!(
            backend.service(upload_timeout, reconciliation_timeout),
            Err(FileServiceConfigError::UploadDeadlineOutOfRange)
        ));
    }
}

#[tokio::test]
async fn clamps_hint_and_retries_completion_with_the_same_fields() {
    let (backend, service, owner) = Backend::setup(u64::MAX, Fault::LostCompletion);
    let mut upload = service
        .begin_upload(&owner, "fixture".to_owned(), Some(u64::MAX))
        .await
        .unwrap();
    upload.write_chunk(Bytes::from_static(b"abc")).await.unwrap();
    let info = upload.finish(metadata(Some(3_600))).await.unwrap();
    assert_eq!(info.bytes, 3);
    assert_eq!(info.expires_at, Some(3_700));
    assert!(matches!(
        backend.take_calls().as_slice(),
        [Call::Reserve(file), Call::Open(key, MAX_FILE_BYTES), Call::Write(_), Call::Publish,
         Call::Complete(id, first), Call::Complete(retry_id, retry)]
            if file.max_bytes == MAX_FILE_BYTES && file.owner == owner && file.filename == "fixture"
                && key == &file.storage_key && id == retry_id && id == &file.id && id == &info.id
                && first == retry && first.bytes == 3 && first.purpose == "user_data"
    ));
}

#[tokio::test(start_paused = true)]
async fn reconciles_timed_out_reservations_within_the_maximum_upload_duration() {
    for fault in [Fault::StalledReservationReply, Fault::StalledReservationAndFailureMark] {
        let (backend, service, owner) = Backend::setup(MAX_FILE_BYTES, fault);
        let max_duration = service.max_upload_duration();
        let wait = max_duration + Duration::from_millis(100);
        let started = Instant::now();
        let result = tokio::time::timeout(wait, service.begin_upload(&owner, "fixture".to_owned(), None))
            .await
            .unwrap();
        assert!(matches!(result, Err(FileServiceError::UploadTimedOut)));
        if fault == Fault::StalledReservationAndFailureMark {
            assert!(started.elapsed() >= max_duration);
        }
        assert!(matches!(
            backend.take_calls().as_slice(),
            [Call::Reserve(file), Call::Fail(id)] if id == &file.id
        ));
    }
}

#[tokio::test]
async fn reconciles_a_reservation_after_a_backend_error() {
    let (backend, service, owner) = Backend::setup(MAX_FILE_BYTES, Fault::LostReservationReply);
    let result = service.begin_upload(&owner, "fixture".to_owned(), None).await;
    assert!(matches!(
        result,
        Err(FileServiceError::Catalog(CatalogError::Backend(_)))
    ));
    assert!(matches!(
        backend.take_calls().as_slice(),
        [Call::Reserve(file), Call::Fail(id)] if id == &file.id
    ));
}

#[tokio::test]
async fn skips_reconciliation_when_the_catalog_rejects_the_reservation() {
    let (backend, service, owner) = Backend::setup(0, Fault::None);
    let result = service.begin_upload(&owner, "fixture".to_owned(), None).await;
    assert!(matches!(result, Err(FileServiceError::QuotaExceeded)));
    assert!(matches!(backend.take_calls().as_slice(), [Call::Reserve(_)]));
}

#[tokio::test(start_paused = true)]
async fn retries_a_timed_out_catalog_completion_with_the_same_fields() {
    for (fault, expected_attempts) in [
        (Fault::StalledCompletionReply, 2),
        (Fault::StalledSecondCompletionReply, 3),
    ] {
        let (backend, service, owner) = Backend::setup(10, fault);
        let mut upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
        upload.write_chunk(Bytes::from_static(b"abc")).await.unwrap();
        let info = upload.finish(metadata(Some(3_600))).await.unwrap();
        assert_eq!(info.bytes, 3);
        assert_eq!(info.expires_at, Some(3_700));
        let completion = FileCompletion {
            bytes: 3,
            purpose: "user_data".to_owned(),
            expires_after: Some(Duration::from_secs(3_600)),
        };
        assert!(matches!(
            backend.take_calls().as_slice(),
            [Call::Reserve(file), Call::Open(..), Call::Write(_), Call::Publish, attempts @ ..]
                if file.id == info.id && attempts.len() == expected_attempts
                    && attempts.iter().all(|call| matches!(call, Call::Complete(id, fields)
                        if id == &file.id && fields == &completion))
        ));
    }
}

#[tokio::test(start_paused = true)]
async fn zero_reconciliation_timeout_disables_the_extra_retry_window() {
    let backend = Backend::new(10, Fault::StalledCompletionReply);
    let service = backend.service(UPLOAD_TIMEOUT, Duration::ZERO).unwrap();
    let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
    assert_eq!(service.max_upload_duration(), UPLOAD_TIMEOUT);
    let upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
    assert!(matches!(
        upload.finish(metadata(None)).await,
        Err(FileServiceError::UploadTimedOut)
    ));
    assert!(matches!(
        backend.take_calls().as_slice(),
        [Call::Reserve(_), Call::Open(..), Call::Publish, Call::Complete(..)]
    ));
}

#[tokio::test(start_paused = true)]
async fn stalled_catalog_recovery_stops_within_the_maximum_upload_duration() {
    let (backend, service, owner) = Backend::setup(10, Fault::StalledCompletions);
    let max_duration = UPLOAD_TIMEOUT + RECONCILIATION_TIMEOUT;
    assert_eq!(service.max_upload_duration(), max_duration);
    let started = Instant::now();
    let upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
    let wait = max_duration + Duration::from_millis(100);
    let result = tokio::time::timeout(wait, upload.finish(metadata(None))).await.unwrap();
    assert!(matches!(result, Err(FileServiceError::UploadTimedOut)));
    assert!(started.elapsed() >= max_duration);
    assert!(matches!(
        backend.take_calls().as_slice(),
        [Call::Reserve(file), Call::Open(..), Call::Publish, Call::Complete(id, first), Call::Complete(retry_id, retry)]
            if id == &file.id && retry_id == id && first == retry
    ));
}

#[tokio::test]
async fn rejects_crossing_the_bound_before_forwarding_the_chunk() {
    for (quota, expected_quota_error) in [(4, true), (10, false)] {
        let (backend, service, owner) = Backend::setup(quota, Fault::None);
        let mut upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
        upload.write_chunk(Bytes::from_static(b"abc")).await.unwrap();
        let error = upload.write_chunk(Bytes::from_static(b"defg")).await.unwrap_err();
        if expected_quota_error {
            assert!(matches!(error, FileServiceError::QuotaExceeded));
        } else {
            assert!(matches!(error, FileServiceError::UploadTooLarge));
        }
        upload.abort().await.unwrap();
        assert!(matches!(
            backend.take_calls().as_slice(),
            [Call::Reserve(file), Call::Open(_, bound), Call::Write(chunk), Call::Abort, Call::Fail(id)]
                if *bound == quota.min(MAX_FILE_BYTES) && chunk.as_ref() == b"abc" && id == &file.id
        ));
    }
}

#[tokio::test]
async fn abort_and_invalid_expiration_close_without_publication() {
    for expires_after in [None, Some(3_599), Some(2_592_001)] {
        let (backend, service, owner) = Backend::setup(10, Fault::None);
        let mut upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
        upload.write_chunk(Bytes::from_static(b"abc")).await.unwrap();
        if let Some(seconds) = expires_after {
            assert!(matches!(
                upload.finish(metadata(Some(seconds))).await,
                Err(FileServiceError::InvalidInput(_))
            ));
        } else {
            upload.abort().await.unwrap();
        }
        assert!(matches!(
            backend.take_calls().as_slice(),
            [Call::Reserve(file), Call::Open(_, MAX_FILE_BYTES), Call::Write(_), Call::Abort, Call::Fail(id)]
                if file.max_bytes == MAX_FILE_BYTES && id == &file.id
        ));
    }
}

#[tokio::test(start_paused = true)]
async fn zero_reconciliation_timeout_leaves_aborted_upload_cleanup_to_the_reaper() {
    let backend = Backend::new(10, Fault::None);
    let service = backend.service(UPLOAD_TIMEOUT, Duration::ZERO).unwrap();
    let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
    let upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
    assert!(matches!(upload.abort().await, Err(FileServiceError::UploadTimedOut)));
    assert!(matches!(
        backend.take_calls().as_slice(),
        [Call::Reserve(_), Call::Open(..)]
    ));
}

#[tokio::test(start_paused = true)]
async fn abort_and_invalid_expiration_bound_cleanup() {
    let wait = RECONCILIATION_TIMEOUT + Duration::from_millis(100);
    for expires_after in [None, Some(3_599)] {
        let (backend, service, owner) = Backend::setup(10, Fault::StalledFailureMark);
        let upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
        let result = tokio::time::timeout(wait, async {
            if expires_after.is_some() {
                upload.finish(metadata(expires_after)).await.map(|_| ())
            } else {
                upload.abort().await
            }
        })
        .await
        .unwrap();
        assert!(matches!(
            (expires_after, result),
            (Some(_), Err(FileServiceError::InvalidInput(_))) | (None, Err(FileServiceError::UploadTimedOut))
        ));
        assert!(matches!(
            backend.take_calls().as_slice(),
            [Call::Reserve(file), Call::Open(..), Call::Abort, Call::Fail(id)] if id == &file.id
        ));
    }
}

#[tokio::test(start_paused = true)]
#[expect(clippy::too_many_lines, reason = "checks cleanup call order for each store failure")]
async fn store_errors_record_cleanup() {
    let wait = RECONCILIATION_TIMEOUT + Duration::from_millis(100);
    for fault in [
        Fault::Open,
        Fault::OpenWithStalledFailureMark,
        Fault::Write,
        Fault::Publish,
        Fault::PublishWithStalledFailureMark,
    ] {
        let (backend, service, owner) = Backend::setup(10, fault);
        let result = tokio::time::timeout(wait, async {
            let mut upload = service.begin_upload(&owner, "fixture".to_owned(), None).await?;
            if fault == Fault::Write {
                upload.write_chunk(Bytes::from_static(b"abc")).await
            } else {
                upload.finish(metadata(None)).await.map(|_| ())
            }
        })
        .await
        .unwrap();
        assert!(matches!(result, Err(FileServiceError::Store(_))));
        let calls = backend.take_calls();
        assert!(match fault {
            Fault::Open | Fault::OpenWithStalledFailureMark => {
                matches!(calls.as_slice(), [Call::Reserve(_), Call::Open(..), Call::Fail(_)])
            },
            Fault::Write => matches!(
                calls.as_slice(),
                [
                    Call::Reserve(_),
                    Call::Open(..),
                    Call::Write(_),
                    Call::Abort,
                    Call::Fail(_)
                ]
            ),
            Fault::Publish | Fault::PublishWithStalledFailureMark => matches!(
                calls.as_slice(),
                [Call::Reserve(_), Call::Open(..), Call::Publish, Call::Fail(_)]
            ),
            _ => false,
        });
    }
}

#[tokio::test]
async fn exhausted_catalog_retry_marks_the_upload_for_cleanup() {
    let (backend, service, owner) = Backend::setup(10, Fault::CatalogUnavailable);
    let upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
    assert!(matches!(
        upload.finish(metadata(None)).await,
        Err(FileServiceError::Catalog(_))
    ));
    assert!(matches!(
        backend.take_calls().as_slice(),
        [
            Call::Reserve(_),
            Call::Open(..),
            Call::Publish,
            Call::Complete(..),
            Call::Complete(..),
            Call::Fail(_)
        ]
    ));
}

#[tokio::test(start_paused = true)]
async fn deadline_aborts_an_idle_upload_before_publication() {
    let (backend, service, owner) = Backend::setup(10, Fault::None);
    let mut upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
    upload.write_chunk(Bytes::from_static(b"abc")).await.unwrap();
    tokio::time::advance(UPLOAD_TIMEOUT).await;
    assert!(matches!(
        upload.finish(metadata(None)).await,
        Err(FileServiceError::UploadTimedOut)
    ));
    assert!(matches!(
        backend.take_calls().as_slice(),
        [Call::Reserve(file), Call::Open(..), Call::Write(_), Call::Abort, Call::Fail(id)] if id == &file.id
    ));
}

#[tokio::test(start_paused = true)]
async fn deadline_prevents_resuming_a_pending_publication() {
    let (backend, service, owner) = Backend::setup(10, Fault::YieldBeforePublish);
    let mut upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
    upload.write_chunk(Bytes::from_static(b"abc")).await.unwrap();
    let mut finish = pin!(upload.finish(metadata(None)));
    assert!(futures::poll!(finish.as_mut()).is_pending());

    tokio::time::advance(UPLOAD_TIMEOUT + Duration::from_millis(1)).await;
    assert!(matches!(finish.await, Err(FileServiceError::UploadTimedOut)));
    assert!(matches!(
        backend.take_calls().as_slice(),
        [Call::Reserve(_), Call::Open(..), Call::Write(_)]
    ));
}

#[tokio::test(start_paused = true)]
async fn retry_after_a_cancelled_write_stops_the_writer_before_returning() {
    let (backend, service, owner) = Backend::setup(10, Fault::StalledWrite);
    let mut upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
    {
        let mut write = pin!(upload.write_chunk(Bytes::from_static(b"abc")));
        assert!(futures::poll!(write.as_mut()).is_pending());
    }
    assert!(matches!(
        upload.write_chunk(Bytes::new()).await,
        Err(FileServiceError::InvalidInput(_))
    ));
    assert!(matches!(
        backend.take_calls().as_slice(),
        [Call::Reserve(file), Call::Open(..), Call::Write(_), Call::Abort, Call::Fail(id)] if id == &file.id
    ));
    assert!(matches!(
        upload.write_chunk(Bytes::new()).await,
        Err(FileServiceError::InvalidInput(_))
    ));
    assert!(backend.take_calls().is_empty());
}

#[tokio::test(start_paused = true)]
async fn finish_after_a_cancelled_write_rejects_publication_and_cleans_up() {
    let (backend, service, owner) = Backend::setup(10, Fault::StalledWrite);
    let mut upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
    {
        let mut write = pin!(upload.write_chunk(Bytes::from_static(b"abc")));
        assert!(futures::poll!(write.as_mut()).is_pending());
    }
    assert!(matches!(
        upload.finish(metadata(None)).await,
        Err(FileServiceError::InvalidInput(_))
    ));
    assert!(matches!(
        backend.take_calls().as_slice(),
        [Call::Reserve(file), Call::Open(..), Call::Write(_), Call::Abort, Call::Fail(id)] if id == &file.id
    ));
}

#[tokio::test]
async fn abort_after_a_cancelled_write_stops_the_writer_before_marking_failed() {
    let (backend, service, owner) = Backend::setup(10, Fault::StalledWrite);
    let mut upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
    {
        let mut write = pin!(upload.write_chunk(Bytes::from_static(b"abc")));
        assert!(futures::poll!(write.as_mut()).is_pending());
    }
    upload.abort().await.unwrap();
    assert!(matches!(
        backend.take_calls().as_slice(),
        [Call::Reserve(file), Call::Open(..), Call::Write(_), Call::Abort, Call::Fail(id)] if id == &file.id
    ));
}

#[tokio::test(start_paused = true)]
async fn write_timeout_bounds_both_cleanup_waits() {
    for fault in [Fault::StalledWrite, Fault::StalledAbort, Fault::StalledFailureMark] {
        let (backend, service, owner) = Backend::setup(10, fault);
        // Allow for timer granularity while still detecting a fresh budget on abort.
        let cutoff = Instant::now() + service.max_upload_duration() + Duration::from_millis(100);
        let mut upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
        assert!(matches!(
            timeout_at(cutoff, upload.write_chunk(Bytes::from_static(b"abc"))).await,
            Ok(Err(FileServiceError::UploadTimedOut))
        ));
        assert!(matches!(
            upload.write_chunk(Bytes::new()).await,
            Err(FileServiceError::InvalidInput(_))
        ));
        let abort = timeout_at(cutoff, upload.abort()).await.unwrap();
        assert!(match fault {
            Fault::StalledWrite => abort.is_ok(),
            _ => matches!(abort, Err(FileServiceError::UploadTimedOut)),
        });

        let calls = backend.take_calls();
        if fault == Fault::StalledAbort {
            assert!(matches!(
                calls.as_slice(),
                [Call::Reserve(_), Call::Open(..), Call::Write(_), Call::Abort]
            ));
        } else {
            assert!(matches!(
                calls.as_slice(),
                [Call::Reserve(file), Call::Open(..), Call::Write(_), Call::Abort, Call::Fail(id)] if id == &file.id
            ));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn abort_after_an_oversized_chunk_reuses_the_first_cleanup_window() {
    let (backend, service, owner) = Backend::setup(10, Fault::StalledFailureMark);
    let mut upload = service.begin_upload(&owner, "fixture".to_owned(), None).await.unwrap();
    let wait = RECONCILIATION_TIMEOUT + Duration::from_millis(100);
    let abort = tokio::time::timeout(wait, async {
        assert!(matches!(
            upload.write_chunk(Bytes::from_static(b"oversized")).await,
            Err(FileServiceError::UploadTooLarge)
        ));
        upload.abort().await
    })
    .await
    .unwrap();
    assert!(matches!(abort, Err(FileServiceError::UploadTimedOut)));
    assert!(matches!(
        backend.take_calls().as_slice(),
        [Call::Reserve(file), Call::Open(..), Call::Abort, Call::Fail(id)] if id == &file.id
    ));
}
