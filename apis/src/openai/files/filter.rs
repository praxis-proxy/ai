// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! [`OpenaiFilesFilter`] serves `GET /v1/files`, `GET /v1/files/{file_id}` and
//! `DELETE /v1/files/{file_id}` locally via `FilterAction::TerminalResponse`.
//!
//! The filter classifies from the request head with the Files route registry,
//! so it works without `ai_operation`. Upload and content are not implemented
//! locally yet and pass through unchanged.

use std::{borrow::Cow, sync::Arc, time::Duration};

use async_trait::async_trait;
use praxis_ai_store::FileCatalog;
use praxis_filter::{FilterAction, FilterError, HttpFilter, HttpFilterContext, TerminalResponse, parse_filter_config};
use tracing::{debug, warn};

use super::{
    DefaultFileService, FILE_CATALOG_NAME, FileList, FileService, FileServiceError, FileStore,
    config::{FILES_FILTER_NAME, FilesConfig, validate_config},
    contracts::{DeleteFileResponse, ListFilesResponse, OpenAiFile},
    handlers,
    routes::{FilesOperation, MatchedFilesRoute, match_route},
    store::UnprovisionedStore,
};
use crate::{
    openai::query::decode_path_segment,
    state_owner::{StateOwner, require_state_owner},
    store::ResponseStoreRegistry,
};

// -----------------------------------------------------------------------------
// OpenaiFilesFilter
// -----------------------------------------------------------------------------

/// Handles the local Files metadata and deletion endpoints.
///
/// `GET /v1/files`, `GET /v1/files/{file_id}` and `DELETE /v1/files/{file_id}`
/// are answered from the owner-scoped file catalog and never reach upstream.
/// Every other request, including the not yet implemented upload and content
/// operations, continues down the pipeline.
///
/// A delete hides the file at once and marks it for physical deletion. The
/// background cleanup that removes the bytes is not implemented yet. Only the
/// delete that hides the file succeeds.
///
/// The three local operations require a trusted owner: place `state_owner`
/// earlier in the chain. Such a request without one is rejected with 401.
/// Missing, expired, pending, failed, deleted and other tenants' files all
/// return the same 404, for retrieve and delete alike. Query errors return 400 and catalog failures a
/// generic 500; catalog error text never reaches the client or the logs.
///
/// Not yet available: the filter is not registered, so the pipeline rejects it
/// until catalog provisioning and registration land (#504).
///
/// # YAML
///
/// ```yaml
/// - filter: state_owner
///   mode: single_tenant
///   tenant_id: development
/// - filter: openai_files
///   catalog:
///     backend: postgres
///     database_url: "${DATABASE_URL}"
///     files_table: openai_files # optional, default openai_files
///     tenant_quota_bytes: 10737418240
///     # optional: pool, ssl_mode, ssl_root_cert, ssl_client_cert, ssl_client_key,
///     #           require_certificate_authentication, allow_private_database_url
/// ```
#[derive(Default)]
pub struct OpenaiFilesFilter;

impl OpenaiFilesFilter {
    /// Create a filter from parsed YAML config.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is invalid.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let config: FilesConfig = parse_filter_config(FILES_FILTER_NAME, config)?;
        validate_config(&config)?;
        Ok(Box::new(Self))
    }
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
        // Temporary: upload and content (#500, #501) pass through without an
        // owner. Delete this guard when the last of them is served locally;
        // every matched route then needs the owner below.
        if matches!(operation, FilesOperation::CreateFile | FilesOperation::DownloadFile) {
            return Ok(FilterAction::Continue);
        }
        let owner = match require_state_owner(ctx) {
            Ok(owner) => owner,
            Err(action) => return Ok(action),
        };
        let query = ctx.request.uri.query();
        let Some(catalog) = provisioned_catalog(ctx) else {
            warn!(operation = ?operation, status = 503_u16, "files service unavailable");
            return terminal(handlers::unavailable_response());
        };
        // Built per request, not cached: the catalog is provisioned after the
        // filter is built and changes on reload. Costs `Arc` clones only.
        let store: Arc<dyn FileStore> = Arc::new(UnprovisionedStore);
        let service = DefaultFileService::new(catalog, store, UPLOAD_TIMEOUT, Duration::ZERO, u64::MAX)
            .map_err(|error| FilterError::from(format!("openai_files: invalid file service config: {error}")))?;
        serve(&service, owner, &route, query).await
    }
}

/// Upload deadline for the placeholder service; uploads are not served yet.
const UPLOAD_TIMEOUT: Duration = Duration::from_secs(60);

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
        FilesOperation::CreateFile | FilesOperation::DownloadFile => {
            return Ok(FilterAction::Continue);
        },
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
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unimplemented,
    reason = "tests"
)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use http::Method;
    use praxis_ai_store::{
        BackendHandle, CatalogError, CleanupClaim, FileCatalog, FileCompletion, FileListQuery, FileRecord,
        FileRecordPage, NewFile, StoreRegistry, StoredFile, memory::InMemoryStore,
    };
    use serde_json::{Value, json};

    use super::*;
    use crate::test_utils::{capture_log_output, make_filter_context, make_request};

    /// What the fake catalog returns for retrieve, list and delete.
    #[derive(Clone, Copy)]
    enum Outcome {
        Found,
        Missing,
        InvalidCursor,
        CatalogDown,
    }

    /// A catalog that answers retrieve, list and delete per [`Outcome`].
    struct FakeCatalog(Outcome);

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

    impl FakeCatalog {
        /// The catalog failure this outcome stands for, if any.
        fn failure(&self) -> Result<(), CatalogError> {
            match self.0 {
                Outcome::Found | Outcome::Missing => Ok(()),
                Outcome::InvalidCursor => Err(CatalogError::InvalidCursor),
                Outcome::CatalogDown => Err(CatalogError::Backend("secret-dsn".into())),
            }
        }
    }

    #[async_trait]
    impl FileCatalog for FakeCatalog {
        async fn create_pending(&self, _file: &NewFile) -> Result<u64, CatalogError> {
            unimplemented!()
        }

        async fn complete_upload(
            &self,
            _owner: &StateOwner,
            _id: &str,
            _completion: FileCompletion,
        ) -> Result<FileRecord, CatalogError> {
            unimplemented!()
        }

        async fn fail_upload(&self, _owner: &StateOwner, _id: &str) -> Result<(), CatalogError> {
            unimplemented!()
        }

        async fn get_ready(&self, _owner: &StateOwner, _id: &str) -> Result<Option<StoredFile>, CatalogError> {
            self.failure()?;
            Ok(matches!(self.0, Outcome::Found).then(|| StoredFile {
                record: record(),
                storage_key: "key".to_owned(),
            }))
        }

        async fn list_ready(
            &self,
            _owner: &StateOwner,
            _query: &FileListQuery,
        ) -> Result<FileRecordPage, CatalogError> {
            self.failure()?;
            Ok(FileRecordPage {
                data: if matches!(self.0, Outcome::Found) {
                    vec![record()]
                } else {
                    Vec::new()
                },
                has_more: false,
            })
        }

        async fn mark_for_deletion(&self, _owner: &StateOwner, _id: &str) -> Result<bool, CatalogError> {
            self.failure()?;
            Ok(matches!(self.0, Outcome::Found))
        }

        async fn mark_expired_for_deletion(&self, _limit: u32) -> Result<u32, CatalogError> {
            unimplemented!()
        }

        async fn fail_abandoned_uploads(&self, _after: Duration, _limit: u32) -> Result<u32, CatalogError> {
            unimplemented!()
        }

        async fn claim_cleanup(&self, _lease: Duration, _limit: u32) -> Result<Vec<CleanupClaim>, CatalogError> {
            unimplemented!()
        }

        async fn complete_cleanup(&self, _claim: &CleanupClaim) -> Result<bool, CatalogError> {
            unimplemented!()
        }
    }

    fn register(handle: BackendHandle) -> StoreRegistry {
        let registry = StoreRegistry::new();
        registry.register_handle(&Arc::from(FILE_CATALOG_NAME), handle).unwrap();
        registry
    }

    /// A registry holding a files backend whose catalog answers per `outcome`.
    fn registry(outcome: Outcome) -> StoreRegistry {
        register(BackendHandle::file_catalog(Arc::new(FakeCatalog(outcome))))
    }

    /// Run the filter against `registry`; `owned` installs a trusted owner first.
    async fn run(registry: &StoreRegistry, method: Method, uri: &str, owned: bool) -> FilterAction {
        run_with(Some(registry), method, uri, owned).await
    }

    /// Like [`run`], with no registry at all when `registry` is `None`.
    async fn run_with(registry: Option<&StoreRegistry>, method: Method, uri: &str, owned: bool) -> FilterAction {
        let request = make_request(method, uri);
        let mut ctx = make_filter_context(&request);
        if owned {
            ctx.extensions
                .insert(StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap());
        }
        if let Some(registry) = registry {
            ctx.extensions.insert(ResponseStoreRegistry::from(registry.clone()));
        }
        OpenaiFilesFilter.on_request(&mut ctx).await.unwrap()
    }

    #[tokio::test]
    async fn missing_or_wrong_kind_backend_is_503() {
        let wrong_kind = register(BackendHandle::persisted_state(Arc::new(InMemoryStore::new())));
        for registry in [Some(&StoreRegistry::new()), Some(&wrong_kind), None] {
            let (status, body) = terminal_parts(run_with(registry, Method::GET, "/v1/files", true).await);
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
    }

    #[tokio::test]
    async fn non_utf8_file_id_is_400() {
        for method in [Method::GET, Method::DELETE] {
            let (status, body) = terminal_parts(run(&registry(Outcome::Found), method, "/v1/files/%FF%FE", true).await);
            assert_eq!(status, 400);
            assert_eq!(body["error"]["param"], json!("file_id"));
        }
    }

    #[tokio::test]
    async fn unprovisioned_catalog_is_503() {
        for (method, uri) in [(Method::GET, "/v1/files"), (Method::DELETE, "/v1/files/file_1")] {
            let (status, body) = terminal_parts(run_with(None, method.clone(), uri, true).await);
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
            (Method::GET, "/v1/models"),
            (Method::POST, "/v1/responses"),
        ] {
            // Owner-less on purpose: passthrough must not demand one.
            let action = run(&registry, method.clone(), uri, false).await;
            assert!(matches!(action, FilterAction::Continue), "{method} {uri}");
        }
    }

    #[test]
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
                });
        });
        assert!(output.contains("operation"), "expected events: {output}");
        for forbidden in ["marker-filename", "marker-id", "marker-cursor", "secret-dsn"] {
            assert!(!output.contains(forbidden), "{forbidden} leaked into logs: {output}");
        }
    }
}
