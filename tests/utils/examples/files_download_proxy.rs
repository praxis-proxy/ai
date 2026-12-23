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
use praxis_core::subrequest::SubRequestClient;
use praxis_filter::{
    BodyAccess, BodyRequirement, ChainBindingContext, FilterAction, FilterError, FilterFactory, HttpFilter,
    HttpFilterContext,
};
#[cfg(feature = "openai-files-s3")]
use s3::filter as s3_filter;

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

/// Explain how to run the S3 case with an otherwise Files-only binary.
#[cfg(not(feature = "openai-files-s3"))]
fn s3_filter(_: &ChainBindingContext<'_>, _: SubRequestClient, _: &str) -> Result<Box<dyn HttpFilter>, FilterError> {
    Err("build files_download_proxy with --features openai-files-s3".into())
}

/// Serve one catalog entry through the cluster-bound S3 store.
#[cfg(feature = "openai-files-s3")]
mod s3 {
    use object_store::{RetryConfig, aws::AmazonS3Builder};
    use praxis_ai_apis::openai::files::{DefaultFileService, FileServiceLimits, S3FileStore, SubRequestHttpConnector};
    use praxis_ai_store::{FileRecord, StoredFile, StubCatalog};
    use praxis_core::config::ChainRef;
    use praxis_filter::FilterPipeline;

    use super::*;

    /// Expose the injected service's outbound pipeline to the listener.
    struct S3Files {
        /// Handles the normal Files route, owner check and streaming reply.
        filter: OpenaiFilesFilter,
        /// Shares the store's pipeline so it inherits the listener's upstream policy.
        transport: SubRequestHttpConnector,
    }

    #[async_trait]
    impl HttpFilter for S3Files {
        fn name(&self) -> &'static str {
            self.filter.name()
        }

        async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
            self.filter.on_request(ctx).await
        }

        fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
            self.transport.visit_outbound_pipeline(visitor);
        }
    }

    /// Map the public file ID to the key served by the SDK test.
    fn catalog() -> StubCatalog {
        StubCatalog::found(StoredFile {
            record: FileRecord {
                id: "file-s3".to_owned(),
                bytes: 4,
                created_at: 1,
                expires_at: None,
                filename: "download.bin".to_owned(),
                purpose: "user_data".to_owned(),
            },
            storage_key: "objects/download".to_owned(),
        })
    }

    /// Bind the S3 transport to the proxy's client and the test endpoint.
    pub(super) fn filter(
        ctx: &ChainBindingContext<'_>,
        client: SubRequestClient,
        cluster: &str,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let chain = ChainRef::Inline {
            name: "openai_files_store".to_owned(),
            filters: Vec::new(),
        };
        let transport = SubRequestHttpConnector::bind(ctx, client, cluster, &chain)?;
        let store = S3FileStore::new(
            AmazonS3Builder::new()
                .with_bucket_name("sdk-files")
                .with_access_key_id("test-access-key")
                .with_secret_access_key("test-secret-key")
                .with_endpoint(transport.signing_endpoint().to_string())
                .with_allow_http(true)
                .with_retry(RetryConfig {
                    max_retries: 0,
                    ..Default::default()
                })
                .with_http_connector(transport.clone()),
        )?;
        let limits = FileServiceLimits::new(Duration::from_mins(1), Duration::ZERO, 4)?;
        let service = DefaultFileService::new(Arc::new(catalog()), Arc::new(store), limits);
        Ok(Box::new(S3Files {
            filter: OpenaiFilesFilter::with_service(Arc::new(service)),
            transport,
        }))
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
    let client = praxis_ai::create_subrequest_client(&config);
    let mut registry = praxis_ai::build_full_registry(&client);
    registry
        .register(
            "test_download_body_policy",
            FilterFactory::Http(Arc::new(|_| Ok(Box::new(DownloadBodyPolicy)))),
        )
        .unwrap_or_else(|error| praxis_ai::fatal(error.as_ref()));
    registry
        .register_chain_binding(
            "openai_files",
            Arc::new(move |cfg, ctx| {
                if let Some(cluster) = cfg.get("s3_cluster").and_then(serde_yaml::Value::as_str) {
                    return s3_filter(ctx, client.clone(), cluster);
                }
                Ok(Box::new(OpenaiFilesFilter::with_service(Arc::clone(&service))))
            }),
        )
        .unwrap_or_else(|error| praxis_ai::fatal(error.as_ref()));
    praxis_ai::run_server_with_registry(config, registry, None)
}
