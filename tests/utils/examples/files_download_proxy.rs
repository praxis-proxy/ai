// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Test proxy for exercising the Files download route through an SDK.

use std::{path::Path, sync::Arc, time::Duration};

use async_trait::async_trait;
use bytes::Bytes;
use futures::{StreamExt as _, stream};
use praxis_ai_apis::{
    StateOwner,
    openai::files::{
        FileDownload, FileInfo, FileList, FilePage, FilePurpose, FileService, FileServiceError, FileStoreError,
        FileUploadSession, OpenaiFilesFilter,
    },
};
use praxis_filter::{
    BodyAccess, BodyRequirement, FilterAction, FilterError, FilterFactory, HttpFilter, HttpFilterContext,
};

/// Masks a byte in the second chunk when the SDK test enables this policy.
struct DownloadBodyPolicy;

#[async_trait]
impl HttpFilter for DownloadBodyPolicy {
    fn name(&self) -> &'static str {
        "test_download_body_policy"
    }

    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    fn response_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(BodyRequirement::Optional)
    }

    async fn on_response_body(
        &self,
        _ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        _end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if body.as_deref() == Some(b"\xffz") {
            *body = Some(Bytes::from_static(b"*z"));
        }
        Ok(FilterAction::Continue)
    }
}

/// Seeded file content and metadata for the SDK fixture.
struct FixtureFile {
    /// The SDK test creates this file to trigger the next chunk's read failure.
    fail_read_signal: Option<Arc<Path>>,
}

#[async_trait]
impl FileService for FixtureFile {
    async fn begin_upload(
        &self,
        _owner: &StateOwner,
        _filename: String,
        _size_hint: Option<u64>,
    ) -> Result<Box<dyn FileUploadSession>, FileServiceError> {
        Err(FileServiceError::NotFound)
    }

    async fn retrieve(&self, owner: &StateOwner, id: &str) -> Result<FileInfo, FileServiceError> {
        let available = match id {
            "file-download" => true,
            "file-download-fails" => self.fail_read_signal.is_some(),
            _ => false,
        };
        if owner.tenant_id() != "sdk-tenant" || !available {
            return Err(FileServiceError::NotFound);
        }
        Ok(FileInfo {
            id: id.to_owned(),
            bytes: 4,
            created_at: 1,
            expires_at: None,
            filename: "COM¹.report?.bin".to_owned(),
            purpose: FilePurpose::UserData,
        })
    }

    async fn list(&self, _owner: &StateOwner, _options: &FileList) -> Result<FilePage, FileServiceError> {
        Ok(FilePage {
            data: Vec::new(),
            has_more: false,
        })
    }

    async fn content(&self, owner: &StateOwner, id: &str) -> Result<FileDownload, FileServiceError> {
        let info = self.retrieve(owner, id).await?;
        let signal = self
            .fail_read_signal
            .as_ref()
            .filter(|_| id == "file-download-fails")
            .map(Arc::clone);
        let first = stream::iter([Ok(Bytes::from_static(b"a\x00"))]);
        let second = stream::once(async move {
            if let Some(signal) = signal {
                while !tokio::fs::try_exists(&*signal)
                    .await
                    .map_err(|error| FileStoreError::Backend(error.into()))?
                {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                return Err(FileStoreError::Backend("injected read failure".into()).into());
            }
            Ok(Bytes::from_static(b"\xffz"))
        });
        Ok(FileDownload {
            info,
            content: Box::pin(first.chain(second)),
        })
    }

    async fn delete(&self, _owner: &StateOwner, _id: &str) -> Result<(), FileServiceError> {
        Err(FileServiceError::NotFound)
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .unwrap_or_else(|| "examples/configs/openai/files/download.yaml".to_owned());
    let fail_read_signal = args.next().map(|path| Arc::from(Path::new(&path)));
    let service: Arc<dyn FileService> = Arc::new(FixtureFile { fail_read_signal });
    let config = praxis_ai::load_config(Some(&path)).unwrap_or_else(|error| praxis_ai::fatal(&error));
    let _tracing_guard = praxis_ai::init_tracing(&config).unwrap_or_else(|error| praxis_ai::fatal(&error));
    let client = praxis_ai::create_subrequest_client(&config).unwrap_or_else(|error| praxis_ai::fatal(&error));
    let mut registry = praxis_ai::build_full_registry(&client);
    registry
        .register(
            "test_download_body_policy",
            FilterFactory::Http(Arc::new(|_| Ok(Box::new(DownloadBodyPolicy)))),
        )
        .unwrap_or_else(|error| praxis_ai::fatal(error.as_ref()));
    registry
        .register(
            "openai_files",
            FilterFactory::Http(Arc::new(move |_| {
                Ok(Box::new(OpenaiFilesFilter::with_service(Arc::clone(&service))))
            })),
        )
        .unwrap_or_else(|error| praxis_ai::fatal(error.as_ref()));
    praxis_ai::run_server_with_registry(config, registry, None)
}
