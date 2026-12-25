// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! The Files route registry classifies requests from their headers and URI,
//! so [`OpenaiFilesFilter`] works without `ai_operation`.

use std::{borrow::Cow, sync::Arc};

use async_trait::async_trait;
use praxis_ai_store::FileCatalog;
#[cfg(feature = "openai-files-s3")]
use praxis_core::config::ChainRef;
#[cfg(feature = "openai-files-s3")]
use praxis_filter::FilterPipeline;
use praxis_filter::{
    ChainBindingContext, FilterAction, FilterError, HttpFilter, HttpFilterContext, TerminalResponse,
    parse_filter_config,
};
use tracing::{debug, warn};

#[cfg(feature = "openai-files-s3")]
use super::store::{SubRequestHttpConnector, s3::build::build_s3_file_store};
use super::{
    DefaultFileService, FILE_CATALOG_NAME, FileList, FileService, FileServiceError, FileStore,
    config::{FILES_FILTER_NAME, FilesConfig, validate_config},
    contracts::{DeleteFileResponse, ListFilesResponse, OpenAiFile},
    handlers,
    routes::{FilesOperation, MatchedFilesRoute, match_route},
    service::FileServiceLimits,
};
use crate::{
    openai::query::decode_path_segment,
    state_owner::{StateOwner, require_state_owner},
    store::ResponseStoreRegistry,
    subrequest::SubRequestClient,
};

// -----------------------------------------------------------------------------
// OpenaiFilesFilter
// -----------------------------------------------------------------------------

/// Serves Files metadata, downloads, and deletion for the caller's tenant.
///
/// `GET /v1/files`, `GET /v1/files/{file_id}` and `DELETE /v1/files/{file_id}`
/// use the file catalog. With an injected Files service,
/// `GET /v1/files/{file_id}/content` streams the file as `application/octet-stream`
/// after a catalog lookup, with `X-Content-Type-Options: nosniff` and
/// `Content-Disposition: attachment` using a sanitized catalog filename.
/// Uploads continue down the pipeline, as do downloads when the filter is
/// built from YAML.
///
/// To support transfers up to the Files maximum, set the top-level
/// `body_limits.max_response_bytes` to at least the maximum file size. Set
/// `body_limits.max_request_bytes` high enough for the full multipart upload,
/// including the file, form fields, and multipart overhead. Both limits default
/// to 10 MiB. If a stored file exceeds the response limit, its download can be
/// cut off after it starts. See [Praxis body limits](https://praxis.fast/praxis/v0.8.0/operating/configuration/#payload-size-limits).
///
/// A delete hides the file at once and marks it for physical deletion. The
/// background cleanup that removes the bytes is not implemented yet. Only the
/// delete that hides the file succeeds.
///
/// Place `state_owner` earlier in the chain to establish a trusted owner.
/// Local requests without one return 401. Missing, expired, pending, failed,
/// deleted and other tenants' files return 404. Invalid request parameters
/// return 400. Catalog and byte-store failures before streaming return a
/// generic 500. A failure during streaming terminates the response.
///
/// Registration of the filter is tracked in #504.
///
/// The `store` identity is `s3:{bucket}/{prefix}`. The catalog binds to it on
/// first start, and a start or reload with a different bucket or prefix against
/// the same `files_table` fails. The S3 cluster requires a fixed
/// `http.authority` for signing and a root HTTP path. Configure `tls` on the
/// cluster unless you explicitly set `store.s3.allow_http: true`. The cluster
/// controls private endpoint policy and transport retries. If S3 returns HTTP
/// 200 with a transient XML error, the store retries multipart completion once.
/// The bucket must be unversioned and have a lifecycle rule that aborts
/// incomplete multipart uploads.
///
/// # YAML
///
/// ```yaml
/// - filter: state_owner
///   mode: single_tenant
///   tenant_id: development
/// - filter: openai_files
///   catalog:
///     postgres:
///       database_url: "${DATABASE_URL}"
///       files_table: openai_files # optional, default openai_files
///       tenant_quota_bytes: 10737418240
///       # optional: pool, ssl_mode, ssl_root_cert, ssl_client_cert, ssl_client_key,
///       #           require_certificate_authentication, allow_private_database_url
///   store:
///     s3:
///       cluster: s3 # a top-level `clusters:` entry
///       bucket: praxis-files
///       prefix: files/ # optional; with the bucket, identifies the store
///       region: us-east-1
///       multipart_lifecycle_configured: true # required attestation
///       credentials: # each: value | env_var | file
///         access_key_id: { env_var: S3_ACCESS_KEY_ID }
///         secret_access_key: { file: /run/secrets/s3/secret_access_key }
///         session_token: { env_var: S3_SESSION_TOKEN } # optional
/// ```
///
/// `max_file_bytes` (default 512 MiB), `upload_timeout` (default `5m`) and
/// `reconciliation_timeout` (default `10s`) are optional filter-level settings.
pub struct OpenaiFilesFilter {
    /// Source of the Files service used to handle requests locally.
    service: ServiceSource,
}

/// Determines whether the filter uses an injected Files service or builds one with the listener's catalog.
enum ServiceSource {
    /// Supplied Files service that enables local downloads.
    Injected(Arc<dyn FileService>),
    /// Configured byte store paired with the catalog from each request's listener.
    Configured(ConfiguredService),
}

/// Byte store and limits used with the listener's catalog.
struct ConfiguredService {
    /// Byte store, shared by every request's service.
    store: Arc<dyn FileStore>,
    /// The S3 transport owns the outbound pipeline that Core configures.
    #[cfg(feature = "openai-files-s3")]
    transport: Option<Box<SubRequestHttpConnector>>,
    /// Service limits, validated once at build.
    limits: FileServiceLimits,
}

/// Name of the empty inline chain the store callout runs through.
#[cfg(feature = "openai-files-s3")]
const STORE_CHAIN_NAME: &str = "openai_files_store";

impl OpenaiFilesFilter {
    /// Create a filter from parsed YAML config, resolving the store's cluster
    /// and credentials through the chain-binding context.
    ///
    /// An unknown cluster, an unresolvable credential source and invalid
    /// service limits all fail here, so config load and hot reload reject them
    /// rather than a request.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the config is invalid, the cluster is
    /// unknown, a credential cannot be resolved, or the crate was built without
    /// `openai-files-s3`.
    pub fn from_config_with_binding(
        config: &serde_yaml::Value,
        ctx: &ChainBindingContext<'_>,
        client: SubRequestClient,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: FilesConfig = parse_filter_config(FILES_FILTER_NAME, config)?;
        validate_config(&cfg)?;
        let limits = FileServiceLimits::new(cfg.upload_timeout, cfg.reconciliation_timeout, cfg.max_file_bytes)
            .map_err(|error| FilterError::from(format!("{FILES_FILTER_NAME}: {error}")))?;
        let configured = build_configured_service(&cfg, ctx, client, limits)?;
        Ok(Box::new(Self {
            service: ServiceSource::Configured(configured),
        }))
    }

    /// Create a filter with the supplied Files service.
    #[must_use]
    pub fn with_service(service: Arc<dyn FileService>) -> Self {
        Self {
            service: ServiceSource::Injected(service),
        }
    }
}

/// Build the file service over an S3 store bound to the configured cluster.
#[cfg(feature = "openai-files-s3")]
fn build_configured_service(
    cfg: &FilesConfig,
    ctx: &ChainBindingContext<'_>,
    client: SubRequestClient,
    limits: FileServiceLimits,
) -> Result<ConfiguredService, FilterError> {
    let super::config::StoreConfig::S3(store) = &cfg.store;
    // The SDK signs before dispatch, so the internal chain leaves the request intact.
    let chain = ChainRef::Inline {
        name: STORE_CHAIN_NAME.to_owned(),
        filters: Vec::new(),
    };
    let transport = SubRequestHttpConnector::bind(ctx, client, &store.cluster, &chain)?;
    let store = build_s3_file_store(store, transport.signing_endpoint().to_string(), transport.clone())?;
    Ok(ConfiguredService {
        store,
        transport: Some(Box::new(transport)),
        limits,
    })
}

/// Without `openai-files-s3` there is no store to build.
#[cfg(not(feature = "openai-files-s3"))]
fn build_configured_service(
    _cfg: &FilesConfig,
    _ctx: &ChainBindingContext<'_>,
    _client: SubRequestClient,
    _limits: FileServiceLimits,
) -> Result<ConfiguredService, FilterError> {
    Err(format!("{FILES_FILTER_NAME}: the byte store requires a build with the 'openai-files-s3' feature").into())
}

#[async_trait]
impl HttpFilter for OpenaiFilesFilter {
    fn name(&self) -> &'static str {
        "openai_files"
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        let path = ctx.request.uri.path();
        let Some(route) = match_route(ctx.request.method.as_str(), path) else {
            return Ok(FilterAction::Continue);
        };
        let operation = route.spec.operation;
        // Uploads are pending (#500). Only injected services handle downloads (#504).
        if operation == FilesOperation::CreateFile
            || (operation == FilesOperation::DownloadFile && matches!(self.service, ServiceSource::Configured(_)))
        {
            return Ok(FilterAction::Continue);
        }
        let owner = match require_state_owner(ctx) {
            Ok(owner) => owner,
            Err(action) => return Ok(action),
        };
        let query = ctx.request.uri.query();
        let configured = match &self.service {
            ServiceSource::Injected(service) => return serve(service.as_ref(), owner, &route, query).await,
            ServiceSource::Configured(configured) => configured,
        };
        let Some(catalog) = provisioned_catalog(ctx) else {
            warn!(operation = ?operation, status = 503_u16, "files service unavailable");
            return terminal(handlers::unavailable_response());
        };
        // The catalog is provisioned after the filter is built and changes on reload.
        let service = DefaultFileService::new(catalog, Arc::clone(&configured.store), configured.limits);
        serve(&service, owner, &route, query).await
    }

    /// Give the store outbound pipeline Core's runtime selection context.
    #[cfg(feature = "openai-files-s3")]
    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        if let ServiceSource::Configured(configured) = &self.service
            && let Some(transport) = &configured.transport
        {
            transport.visit_outbound_pipeline(visitor);
        }
    }
}

/// The file catalog provisioned for this request's listener, if any.
fn provisioned_catalog(ctx: &HttpFilterContext<'_>) -> Option<Arc<dyn FileCatalog>> {
    ctx.extensions
        .get::<ResponseStoreRegistry>()
        .and_then(|registry| registry.file_catalog(FILE_CATALOG_NAME))
}

// -----------------------------------------------------------------------------
// Dispatch
// -----------------------------------------------------------------------------

/// Serve a matched route that is implemented locally.
async fn serve(
    service: &dyn FileService,
    owner: &StateOwner,
    route: &MatchedFilesRoute<'_>,
    query: Option<&str>,
) -> Result<FilterAction, FilterError> {
    let response = match route.spec.operation {
        FilesOperation::RetrieveFile => match file_id(route)? {
            Ok(id) => retrieve(service, owner, &id).await,
            Err(invalid) => handlers::invalid_query_response(&invalid),
        },
        FilesOperation::DeleteFile => match file_id(route)? {
            Ok(id) => delete(service, owner, &id).await,
            Err(invalid) => handlers::invalid_query_response(&invalid),
        },
        FilesOperation::ListFiles => list(service, owner, query).await,
        FilesOperation::DownloadFile => {
            return match file_id(route)? {
                Ok(id) => download(service, owner, &id).await,
                Err(invalid) => terminal(handlers::invalid_query_response(&invalid)),
            };
        },
        FilesOperation::CreateFile => return Ok(FilterAction::Continue),
    };
    terminal(response)
}

/// The percent-decoded `file_id` path parameter of a matched single-file
/// route. The outer error is a routing bug; the inner one is a client error
/// for a segment that is not valid UTF-8.
fn file_id<'path>(
    route: &MatchedFilesRoute<'path>,
) -> Result<Result<Cow<'path, str>, handlers::InvalidQuery>, FilterError> {
    let raw = route
        .params
        .get("file_id")
        .ok_or_else(|| FilterError::from("openai_files: matched route missing file id"))?;
    Ok(
        decode_path_segment("file id", raw).map_err(|message| handlers::InvalidQuery {
            param: Some("file_id".to_owned()),
            message,
        }),
    )
}

/// Wrap a rendered response as the filter's terminal action.
fn terminal(response: Result<TerminalResponse, FilterError>) -> Result<FilterAction, FilterError> {
    response.map(|response| FilterAction::TerminalResponse(Box::new(response)))
}

/// Serve `retrieveFile`.
async fn retrieve(service: &dyn FileService, owner: &StateOwner, id: &str) -> Result<TerminalResponse, FilterError> {
    match service.retrieve(owner, id).await {
        Ok(info) => {
            debug!(operation = "retrieveFile", status = 200_u16, "files request served");
            handlers::json_response(200, &OpenAiFile::from(info))
        },
        Err(error) => {
            log_failure("retrieveFile", &error);
            handlers::error_response(&error, Some(id))
        },
    }
}

/// Serve `downloadFile`.
async fn download(service: &dyn FileService, owner: &StateOwner, id: &str) -> Result<FilterAction, FilterError> {
    match service.content(owner, id).await {
        Ok(download) => {
            debug!(operation = "downloadFile", status = 200_u16, "files request served");
            Ok(FilterAction::StreamingTerminalResponse(Box::new(
                handlers::content_response(download)?,
            )))
        },
        Err(error) => {
            log_failure("downloadFile", &error);
            terminal(handlers::content_error_response(&error, id))
        },
    }
}

/// Serve `deleteFile`.
async fn delete(service: &dyn FileService, owner: &StateOwner, id: &str) -> Result<TerminalResponse, FilterError> {
    match service.delete(owner, id).await {
        Ok(()) => {
            debug!(operation = "deleteFile", status = 200_u16, "files request served");
            handlers::json_response(200, &DeleteFileResponse::deleted(id))
        },
        Err(error) => {
            log_failure("deleteFile", &error);
            handlers::error_response(&error, Some(id))
        },
    }
}

/// Serve `listFiles`.
async fn list(
    service: &dyn FileService,
    owner: &StateOwner,
    query: Option<&str>,
) -> Result<TerminalResponse, FilterError> {
    let query = match handlers::parse_list_query(query) {
        Ok(query) => query,
        Err(invalid) => {
            debug!(operation = "listFiles", status = 400_u16, "files query rejected");
            return handlers::invalid_query_response(&invalid);
        },
    };
    match service.list(owner, &FileList::from(query)).await {
        Ok(page) => {
            debug!(
                operation = "listFiles",
                status = 200_u16,
                has_more = page.has_more,
                page_size = page.data.len(),
                "files request served"
            );
            handlers::json_response(200, &ListFilesResponse::from(page))
        },
        Err(error) => {
            log_failure("listFiles", &error);
            handlers::error_response(&error, None)
        },
    }
}

/// Log a failed operation with a fixed code per variant. `InvalidInput`
/// carries free text that may echo request content, so it is never logged.
fn log_failure(operation: &'static str, error: &FileServiceError) {
    if let Some(code) = client_error_code(error) {
        debug!(operation, code, "files request failed");
    } else {
        warn!(operation, error = %error, "files request failed");
    }
}

/// Fixed code for errors caused by the request, `None` for server faults.
const fn client_error_code(error: &FileServiceError) -> Option<&'static str> {
    match error {
        FileServiceError::NotFound => Some("not_found"),
        FileServiceError::CursorNotFound => Some("cursor_not_found"),
        FileServiceError::InvalidInput(_) => Some("invalid_input"),
        _ => None,
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unimplemented,
    reason = "tests"
)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use bytes::Bytes;
    use futures::stream;
    use http::Method;
    use praxis_ai_store::{
        BackendHandle, CatalogError, FileRecord, StoreRegistry, StoredFile, StubCatalog, memory::InMemoryStore,
    };
    #[cfg(all(feature = "_store-postgres", feature = "openai-files-s3"))]
    use praxis_filter::FilterRegistry;
    use serde_json::{Value, json};

    use super::*;
    use crate::{
        openai::files::{FileStoreError, FileStoreWriter, FileStream},
        test_utils::{capture_log_output, make_filter_context, make_request},
    };

    /// A filter that uses the listener's catalog and a stub byte store.
    fn configured_filter() -> OpenaiFilesFilter {
        let limits = FileServiceLimits::new(Duration::from_mins(1), Duration::ZERO, 1024).unwrap();
        OpenaiFilesFilter {
            service: ServiceSource::Configured(ConfiguredService {
                store: Arc::new(DownloadStore(Outcome::Found)),
                #[cfg(feature = "openai-files-s3")]
                transport: None,
                limits,
            }),
        }
    }

    /// Outcomes of catalog lookups and byte-store reads.
    #[derive(Clone, Copy)]
    enum Outcome {
        Found,
        Missing,
        InvalidCursor,
        CatalogDown,
        StoreDown,
    }

    fn record() -> FileRecord {
        FileRecord {
            id: "file_1".to_owned(),
            bytes: 3,
            created_at: 10,
            expires_at: None,
            filename: "marker-filename".to_owned(),
            purpose: "assistants".to_owned(),
        }
    }

    /// A catalog that answers retrieve, list and delete per [`Outcome`].
    fn catalog(outcome: Outcome) -> StubCatalog {
        match outcome {
            Outcome::Found | Outcome::StoreDown => StubCatalog::found(StoredFile {
                record: record(),
                storage_key: "key".to_owned(),
            }),
            Outcome::Missing => StubCatalog::missing(),
            Outcome::InvalidCursor => StubCatalog::failing_with(|| CatalogError::InvalidCursor),
            Outcome::CatalogDown => StubCatalog::failing_with(|| CatalogError::Backend("secret-dsn".into())),
        }
    }

    fn register(handle: BackendHandle) -> StoreRegistry {
        let registry = StoreRegistry::new();
        registry.register_handle(&Arc::from(FILE_CATALOG_NAME), handle).unwrap();
        registry
    }

    /// A registry holding a files backend whose catalog answers per `outcome`.
    fn registry(outcome: Outcome) -> StoreRegistry {
        register(BackendHandle::file_catalog(Arc::new(catalog(outcome))))
    }

    struct DownloadStore(Outcome);

    #[async_trait]
    impl FileStore for DownloadStore {
        async fn begin_write(
            &self,
            _key: &str,
            _reserved_bytes: u64,
        ) -> Result<Box<dyn FileStoreWriter>, FileStoreError> {
            unimplemented!()
        }

        async fn read(&self, _key: &str) -> Result<FileStream<FileStoreError>, FileStoreError> {
            if matches!(self.0, Outcome::StoreDown) {
                return Err(FileStoreError::Backend("secret-object-key".into()));
            }
            Ok(Box::pin(stream::iter([
                Ok(Bytes::from_static(b"\x00\xff")),
                Ok(Bytes::from_static(b"\n")),
            ])))
        }

        async fn delete(&self, _key: &str) -> Result<(), FileStoreError> {
            unimplemented!()
        }
    }

    async fn run_download(outcome: Outcome, uri: &str, owned: bool) -> FilterAction {
        let limits = FileServiceLimits::new(Duration::from_mins(1), Duration::ZERO, 1024).unwrap();
        let service = DefaultFileService::new(Arc::new(catalog(outcome)), Arc::new(DownloadStore(outcome)), limits);
        let filter = OpenaiFilesFilter::with_service(Arc::new(service));
        run_with(&filter, None, Method::GET, uri, owned).await
    }

    /// Run the filter against `registry`; `owned` installs a trusted owner first.
    async fn run(registry: &StoreRegistry, method: Method, uri: &str, owned: bool) -> FilterAction {
        run_with(&configured_filter(), Some(registry), method, uri, owned).await
    }

    /// Like [`run`], with no registry at all when `registry` is `None`.
    async fn run_with(
        filter: &OpenaiFilesFilter,
        registry: Option<&StoreRegistry>,
        method: Method,
        uri: &str,
        owned: bool,
    ) -> FilterAction {
        let request = make_request(method, uri);
        let mut ctx = make_filter_context(&request);
        if owned {
            ctx.extensions
                .insert(StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap());
        }
        if let Some(registry) = registry {
            ctx.extensions.insert(ResponseStoreRegistry::from(registry.clone()));
        }
        filter.on_request(&mut ctx).await.unwrap()
    }

    #[tokio::test]
    async fn missing_or_wrong_kind_backend_is_503() {
        let filter = configured_filter();
        let wrong_kind = register(BackendHandle::persisted_state(Arc::new(InMemoryStore::new())));
        for registry in [Some(&StoreRegistry::new()), Some(&wrong_kind), None] {
            let (status, body) = terminal_parts(run_with(&filter, registry, Method::GET, "/v1/files", true).await);
            assert_eq!(status, 503);
            assert_eq!(body["error"]["type"], "server_error");
        }
    }

    fn terminal_parts(action: FilterAction) -> (u16, Value) {
        let FilterAction::TerminalResponse(response) = action else {
            panic!("expected a terminal response, got {action:?}");
        };
        (
            response.status,
            serde_json::from_slice(response.body.as_ref().unwrap()).unwrap(),
        )
    }

    #[tokio::test]
    async fn retrieve_and_list_are_served_locally() {
        let (status, body) =
            terminal_parts(run(&registry(Outcome::Found), Method::GET, "/v1/files/file_1", true).await);
        assert_eq!(status, 200);
        assert_eq!(body["id"], "file_1");
        assert_eq!(body["status"], "processed");

        let (status, body) =
            terminal_parts(run(&registry(Outcome::Found), Method::GET, "/v1/files?limit=5", true).await);
        assert_eq!(status, 200);
        assert_eq!(body["object"], "list");
        assert_eq!(body["first_id"], "file_1");
        assert_eq!(body["has_more"], false);
    }

    #[tokio::test]
    async fn delete_is_served_locally() {
        let (status, body) =
            terminal_parts(run(&registry(Outcome::Found), Method::DELETE, "/v1/files/file_1", true).await);
        assert_eq!(status, 200);
        assert_eq!(body, json!({"id": "file_1", "object": "file", "deleted": true}));
    }

    #[tokio::test]
    async fn download_streams_binary_chunks() {
        let action = run_download(Outcome::Found, "/v1/files/file_1/content", true).await;
        let FilterAction::StreamingTerminalResponse(mut response) = action else {
            panic!("expected a streaming response, got {action:?}");
        };
        assert_eq!(response.status, 200);
        assert_eq!(response.headers[http::header::CONTENT_TYPE], "application/octet-stream");
        assert_eq!(response.headers[http::header::CACHE_CONTROL], "no-store");
        assert_eq!(response.body.next_chunk().await.unwrap().unwrap(), b"\x00\xff"[..]);
        assert_eq!(response.body.next_chunk().await.unwrap().unwrap(), b"\n"[..]);
        assert!(response.body.next_chunk().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn download_service_errors_prevent_caching() {
        for (outcome, status, error_type) in [
            (Outcome::Missing, 404, "invalid_request_error"),
            (Outcome::StoreDown, 500, "server_error"),
        ] {
            let action = run_download(outcome, "/v1/files/file_1/content", true).await;
            let FilterAction::TerminalResponse(response) = action else {
                panic!("expected a terminal response, got {action:?}");
            };
            assert_eq!(response.headers[http::header::CACHE_CONTROL], "no-store");
            assert_eq!(response.status, status);
            let body: Value = serde_json::from_slice(response.body.as_ref().unwrap()).unwrap();
            assert_eq!(body["error"]["type"], error_type);
            assert!(!body.to_string().contains("secret-object-key"));
        }
    }

    #[tokio::test]
    async fn download_requires_an_owner() {
        let FilterAction::Reject(rejection) = run_download(Outcome::Found, "/v1/files/file_1/content", false).await
        else {
            panic!("expected a rejection");
        };
        assert_eq!(rejection.status, 401);
    }

    #[tokio::test]
    async fn missing_owner_is_401_and_never_reaches_the_service() {
        for (method, uri) in [
            (Method::GET, "/v1/files"),
            (Method::GET, "/v1/files/file_1"),
            (Method::DELETE, "/v1/files/file_1"),
        ] {
            let action = run(&registry(Outcome::Found), method.clone(), uri, false).await;
            let FilterAction::Reject(rejection) = action else {
                panic!("expected a rejection for {method} {uri}");
            };
            assert_eq!(rejection.status, 401);
        }
    }

    #[tokio::test]
    async fn service_errors_map_to_statuses() {
        let cases = [
            (Outcome::Missing, "/v1/files/file_1", 404, "invalid_request_error"),
            (
                Outcome::InvalidCursor,
                "/v1/files?after=x",
                404,
                "invalid_request_error",
            ),
            (Outcome::CatalogDown, "/v1/files/file_1", 500, "server_error"),
            (Outcome::CatalogDown, "/v1/files", 500, "server_error"),
        ];
        for (outcome, uri, expected, error_type) in cases {
            assert_error(outcome, Method::GET, uri, expected, error_type).await;
        }
    }

    #[tokio::test]
    async fn delete_errors_map_to_statuses() {
        assert_error(
            Outcome::Missing,
            Method::DELETE,
            "/v1/files/file_1",
            404,
            "invalid_request_error",
        )
        .await;
        assert_error(
            Outcome::CatalogDown,
            Method::DELETE,
            "/v1/files/file_1",
            500,
            "server_error",
        )
        .await;
    }

    /// Assert the status and error type of a failed request, and that no
    /// backend error text reaches the body.
    async fn assert_error(outcome: Outcome, method: Method, uri: &str, expected: u16, error_type: &str) {
        let (status, body) = terminal_parts(run(&registry(outcome), method.clone(), uri, true).await);
        assert_eq!(status, expected, "{method} {uri}");
        assert_eq!(body["error"]["type"], error_type);
        assert!(!body.to_string().contains("secret-dsn"));
    }

    #[tokio::test]
    async fn invalid_limit_is_400_naming_the_field() {
        for query in ["limit=0", "limit=10001"] {
            let uri = format!("/v1/files?{query}");
            let (status, body) = terminal_parts(run(&registry(Outcome::Found), Method::GET, &uri, true).await);
            assert_eq!(status, 400);
            assert_eq!(body["error"]["param"], json!("limit"));
        }
    }

    #[tokio::test]
    async fn delete_not_found_names_the_file() {
        let (_status, body) =
            terminal_parts(run(&registry(Outcome::Missing), Method::DELETE, "/v1/files/file_9", true).await);
        assert_eq!(
            body,
            json!({"error": {"code": null, "message": "No such File object: file_9",
                             "param": "id", "type": "invalid_request_error"}})
        );
    }

    #[tokio::test]
    async fn percent_encoded_file_id_is_decoded() {
        for method in [Method::GET, Method::DELETE] {
            let (status, body) =
                terminal_parts(run(&registry(Outcome::Missing), method, "/v1/files/file%2D1%20x", true).await);
            assert_eq!(status, 404);
            assert_eq!(body["error"]["message"], "No such File object: file-1 x");
        }
        let (status, body) =
            terminal_parts(run_download(Outcome::Missing, "/v1/files/file%2D1%20x/content", true).await);
        assert_eq!(status, 404);
        assert_eq!(body["error"]["message"], "No such File object: file-1 x");
    }

    #[tokio::test]
    async fn non_utf8_file_id_is_400() {
        for method in [Method::GET, Method::DELETE] {
            let (status, body) = terminal_parts(run(&registry(Outcome::Found), method, "/v1/files/%FF%FE", true).await);
            assert_eq!(status, 400);
            assert_eq!(body["error"]["param"], json!("file_id"));
        }
        let (status, body) = terminal_parts(run_download(Outcome::Found, "/v1/files/%FF%FE/content", true).await);
        assert_eq!(status, 400);
        assert_eq!(body["error"]["param"], json!("file_id"));
    }

    #[tokio::test]
    async fn unprovisioned_catalog_is_503() {
        let filter = configured_filter();
        for (method, uri) in [(Method::GET, "/v1/files"), (Method::DELETE, "/v1/files/file_1")] {
            let (status, body) = terminal_parts(run_with(&filter, None, method.clone(), uri, true).await);
            assert_eq!(status, 503, "{method} {uri}");
            assert_eq!(body["error"]["type"], "server_error");
        }
    }

    #[tokio::test]
    async fn other_requests_continue_to_the_pipeline() {
        let registry = registry(Outcome::Found);
        for (method, uri) in [
            (Method::POST, "/v1/files"),
            (Method::GET, "/v1/files/file_1/content"),
            (Method::HEAD, "/v1/files/file_1/content"),
            (Method::GET, "/v1/models"),
            (Method::POST, "/v1/responses"),
        ] {
            // Owner-less on purpose: passthrough must not demand one.
            let action = run(&registry, method.clone(), uri, false).await;
            assert!(matches!(action, FilterAction::Continue), "{method} {uri}");
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers log redaction for all local Files operations"
    )]
    fn logs_carry_no_filenames_ids_or_error_text() {
        let output = capture_log_output(|| {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
                .block_on(async {
                    for (outcome, method, uri) in [
                        (Outcome::Found, Method::GET, "/v1/files"),
                        (Outcome::Found, Method::GET, "/v1/files/marker-id"),
                        (Outcome::Missing, Method::GET, "/v1/files/marker-id"),
                        (Outcome::CatalogDown, Method::GET, "/v1/files?after=marker-cursor"),
                        (Outcome::Found, Method::DELETE, "/v1/files/marker-id"),
                        (Outcome::Missing, Method::DELETE, "/v1/files/marker-id"),
                        (Outcome::CatalogDown, Method::DELETE, "/v1/files/marker-id"),
                    ] {
                        drop(run(&registry(outcome), method, uri, true).await);
                    }
                    for outcome in [Outcome::Found, Outcome::StoreDown] {
                        drop(run_download(outcome, "/v1/files/marker-id/content", true).await);
                    }
                    log_failure(
                        "retrieveFile",
                        &FileServiceError::InvalidInput("marker-input".to_owned()),
                    );
                });
        });
        assert!(output.contains("operation"), "expected events: {output}");
        for forbidden in [
            "marker-filename",
            "marker-id",
            "marker-cursor",
            "marker-input",
            "secret-dsn",
            "secret-object-key",
        ] {
            assert!(!output.contains(forbidden), "{forbidden} leaked into logs: {output}");
        }
    }

    /// Config for the filter with the given `store:` cluster and credentials.
    #[cfg(all(feature = "_store-postgres", feature = "openai-files-s3"))]
    fn filter_yaml(cluster: &str, access_key: &str) -> String {
        format!(
            "filter: openai_files\ncatalog:\n  postgres:\n    database_url: postgres://u:p@127.0.0.1/db\n    \
             allow_private_database_url: true\n    tenant_quota_bytes: 1024\nstore:\n  s3:\n    \
             cluster: {cluster}\n    bucket: praxis-files\n    region: us-east-1\n    \
             multipart_lifecycle_configured: true\n    credentials:\n      access_key_id: {access_key}\n      \
             secret_access_key: {{ value: secret }}\n"
        )
    }

    /// Build a pipeline with `openai_files` registered the way the server will,
    /// with TLS and plaintext S3 clusters.
    #[cfg(all(feature = "_store-postgres", feature = "openai-files-s3"))]
    fn build_pipeline(yaml: &str) -> Result<FilterPipeline, FilterError> {
        let clusters = [
            "name: s3\nendpoints: ['s3.example.com:443']\nhttp: { authority: s3.example.com }\ntls: {}",
            "name: s3-http\nendpoints: ['s3.example.com:80']\nhttp: { authority: s3.example.com }",
        ]
        .map(|cluster| serde_yaml::from_str(cluster).unwrap());
        let mut registry = FilterRegistry::with_builtins();
        registry
            .register_chain_binding(
                "openai_files",
                Arc::new(|config, ctx| {
                    OpenaiFilesFilter::from_config_with_binding(config, ctx, crate::subrequest::isolated_client(1))
                }),
            )
            .unwrap();
        let mut entries = vec![serde_yaml::from_str(yaml).unwrap()];
        FilterPipeline::build_with_chains(
            &mut entries,
            &registry,
            &std::collections::HashMap::new(),
            &praxis_core::config::InsecureOptions::default(),
            &clusters,
        )
    }

    #[cfg(all(feature = "_store-postgres", feature = "openai-files-s3"))]
    #[test]
    fn builds_with_a_known_cluster_and_resolvable_credentials() {
        build_pipeline(&filter_yaml("s3", "{ value: AKIA }")).unwrap();
    }

    #[cfg(all(feature = "_store-postgres", feature = "openai-files-s3"))]
    #[test]
    fn plaintext_s3_cluster_requires_http_opt_in() {
        let yaml = filter_yaml("s3-http", "{ value: AKIA }");
        let error = build_pipeline(&yaml).err().expect("reject plaintext S3").to_string();
        assert!(error.contains("store.s3.allow_http"), "{error}");
        build_pipeline(&format!("{yaml}    allow_http: true\n")).unwrap();
    }

    #[cfg(all(feature = "_store-postgres", feature = "openai-files-s3"))]
    #[test]
    fn unknown_cluster_fails_config_load() {
        let error = build_pipeline(&filter_yaml("missing", "{ value: AKIA }"))
            .err()
            .expect("unknown cluster")
            .to_string();
        assert!(error.contains("unknown cluster 'missing'"), "{error}");
    }

    #[cfg(all(feature = "_store-postgres", feature = "openai-files-s3"))]
    #[test]
    fn unresolvable_credential_fails_config_load() {
        let error = build_pipeline(&filter_yaml("s3", "{ env_var: PRAXIS_TEST_FILES_UNSET_VARIABLE }"))
            .err()
            .expect("unset variable")
            .to_string();
        assert!(error.contains("PRAXIS_TEST_FILES_UNSET_VARIABLE"), "{error}");
        assert!(error.contains("store.credentials.access_key_id"), "{error}");
    }

    #[cfg(all(feature = "_store-postgres", feature = "openai-files-s3"))]
    #[test]
    fn invalid_service_limits_fail_config_load() {
        let yaml = format!("{}upload_timeout: 0s\n", filter_yaml("s3", "{ value: AKIA }"));
        let error = build_pipeline(&yaml).err().expect("zero timeout").to_string();
        assert!(error.contains("upload_timeout"), "{error}");
    }
}
