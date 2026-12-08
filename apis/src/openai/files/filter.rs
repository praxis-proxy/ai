// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! The Files route registry classifies requests from their headers and URI,
//! so [`OpenaiFilesFilter`] works without `ai_operation`.

use std::{borrow::Cow, sync::Arc};

use async_trait::async_trait;
use praxis_filter::{FilterAction, FilterError, HttpFilter, HttpFilterContext, TerminalResponse, parse_filter_config};
use tracing::{debug, warn};

use super::{
    FileList, FileService, FileServiceError,
    config::FilesConfig,
    contracts::{DeleteFileResponse, ListFilesResponse, OpenAiFile},
    handlers,
    routes::{FilesOperation, MatchedFilesRoute, match_route},
};
use crate::{
    openai::query::decode_path_segment,
    state_owner::{StateOwner, require_state_owner},
};

// -----------------------------------------------------------------------------
// OpenaiFilesFilter
// -----------------------------------------------------------------------------

/// Serves Files metadata, downloads, and deletion for the caller's tenant.
///
/// `GET /v1/files`, `GET /v1/files/{file_id}` and `DELETE /v1/files/{file_id}`
/// use the file catalog. `GET /v1/files/{file_id}/content` streams the file
/// as `application/octet-stream` from the byte store after a catalog lookup,
/// with `X-Content-Type-Options: nosniff` and `Content-Disposition: attachment`
/// using a sanitized catalog filename. Upload requests continue down the pipeline.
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
/// Production registration and storage provisioning are tracked in #504.
///
/// # YAML
///
/// ```yaml
/// - filter: state_owner
///   mode: single_tenant
///   tenant_id: development
/// - filter: openai_files
/// ```
#[derive(Default)]
pub struct OpenaiFilesFilter {
    /// Service answering the local operations; `None` until a catalog is
    /// provisioned, which yields a 503.
    service: Option<Arc<dyn FileService>>,
}

impl OpenaiFilesFilter {
    /// Create a filter from parsed YAML config.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the YAML config is invalid.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let _config: FilesConfig = parse_filter_config("openai_files", config)?;
        Ok(Box::new(Self::default()))
    }

    /// Create a filter with the supplied Files service.
    #[must_use]
    pub fn with_service(service: Arc<dyn FileService>) -> Self {
        Self { service: Some(service) }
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
        // Upload passes through without an owner until it is served locally (#500).
        if operation == FilesOperation::CreateFile {
            return Ok(FilterAction::Continue);
        }
        let owner = match require_state_owner(ctx) {
            Ok(owner) => owner,
            Err(action) => return Ok(action),
        };
        let Some(service) = self.service.as_deref() else {
            warn!(operation = ?operation, status = 503_u16, "files service unavailable");
            return terminal(handlers::unavailable_response());
        };
        serve(service, owner, &route, ctx.request.uri.query()).await
    }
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
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unimplemented,
    reason = "tests"
)]
mod tests {
    use bytes::Bytes;
    use futures::stream;
    use http::Method;
    use praxis_ai_store::CatalogError;
    use serde_json::{Value, json};

    use super::*;
    use crate::{
        openai::files::{FileDownload, FileInfo, FilePage, FilePurpose, FileStoreError, FileUploadSession},
        test_utils::{capture_log_output, make_filter_context, make_request},
    };

    /// What the fake service returns for local operations.
    #[derive(Clone, Copy)]
    enum Outcome {
        Found,
        Missing,
        InvalidCursor,
        InvalidInput,
        CatalogDown,
        StoreDown,
    }

    struct FakeService(Outcome);

    fn info(filename: &str) -> FileInfo {
        FileInfo {
            id: "file_1".to_owned(),
            bytes: 3,
            created_at: 10,
            expires_at: None,
            filename: filename.to_owned(),
            purpose: FilePurpose::Assistants,
        }
    }

    impl FakeService {
        fn outcome<T>(&self, found: T) -> Result<T, FileServiceError> {
            match self.0 {
                Outcome::Found => Ok(found),
                Outcome::Missing => Err(FileServiceError::NotFound),
                Outcome::InvalidCursor => Err(CatalogError::InvalidCursor.into()),
                Outcome::InvalidInput => Err(FileServiceError::InvalidInput("marker-input".to_owned())),
                Outcome::CatalogDown => Err(CatalogError::Backend("secret-dsn".into()).into()),
                Outcome::StoreDown => Err(FileStoreError::Backend("secret-object-key".into()).into()),
            }
        }
    }

    #[async_trait]
    impl FileService for FakeService {
        async fn begin_upload(
            &self,
            _owner: &StateOwner,
            _filename: String,
            _size_hint: Option<u64>,
        ) -> Result<Box<dyn FileUploadSession + 'static>, FileServiceError> {
            unimplemented!()
        }

        async fn retrieve(&self, _owner: &StateOwner, _id: &str) -> Result<FileInfo, FileServiceError> {
            self.outcome(info("marker-filename"))
        }

        async fn list(&self, _owner: &StateOwner, _options: &FileList) -> Result<FilePage, FileServiceError> {
            self.outcome(FilePage {
                data: vec![info("marker-filename")],
                has_more: false,
            })
        }

        async fn content(&self, _owner: &StateOwner, _id: &str) -> Result<FileDownload, FileServiceError> {
            self.outcome(FileDownload {
                info: info("marker-filename"),
                content: Box::pin(stream::iter([
                    Ok(Bytes::from_static(b"\x00\xff")),
                    Ok(Bytes::from_static(b"\n")),
                ])),
            })
        }

        async fn delete(&self, _owner: &StateOwner, _id: &str) -> Result<(), FileServiceError> {
            self.outcome(())
        }
    }

    fn filter(outcome: Outcome) -> OpenaiFilesFilter {
        OpenaiFilesFilter::with_service(Arc::new(FakeService(outcome)))
    }

    /// Run the filter; `owned` installs a trusted owner first.
    async fn run(filter: &OpenaiFilesFilter, method: Method, uri: &str, owned: bool) -> FilterAction {
        let request = make_request(method, uri);
        let mut ctx = make_filter_context(&request);
        if owned {
            ctx.extensions
                .insert(StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap());
        }
        filter.on_request(&mut ctx).await.unwrap()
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
        let (status, body) = terminal_parts(run(&filter(Outcome::Found), Method::GET, "/v1/files/file_1", true).await);
        assert_eq!(status, 200);
        assert_eq!(body["id"], "file_1");
        assert_eq!(body["status"], "processed");

        let (status, body) = terminal_parts(run(&filter(Outcome::Found), Method::GET, "/v1/files?limit=5", true).await);
        assert_eq!(status, 200);
        assert_eq!(body["object"], "list");
        assert_eq!(body["first_id"], "file_1");
        assert_eq!(body["has_more"], false);
    }

    #[tokio::test]
    async fn delete_is_served_locally() {
        let (status, body) =
            terminal_parts(run(&filter(Outcome::Found), Method::DELETE, "/v1/files/file_1", true).await);
        assert_eq!(status, 200);
        assert_eq!(body, json!({"id": "file_1", "object": "file", "deleted": true}));
    }

    #[tokio::test]
    async fn download_streams_binary_chunks() {
        let action = run(&filter(Outcome::Found), Method::GET, "/v1/files/file_1/content", true).await;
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
        for outcome in [Outcome::Missing, Outcome::StoreDown] {
            let action = run(&filter(outcome), Method::GET, "/v1/files/file_1/content", true).await;
            let FilterAction::TerminalResponse(response) = action else {
                panic!("expected a terminal response, got {action:?}");
            };
            assert_eq!(response.headers[http::header::CACHE_CONTROL], "no-store");
        }
    }

    #[tokio::test]
    async fn missing_owner_is_401_and_never_reaches_the_service() {
        for (method, uri) in [
            (Method::GET, "/v1/files"),
            (Method::GET, "/v1/files/file_1"),
            (Method::GET, "/v1/files/file_1/content"),
            (Method::DELETE, "/v1/files/file_1"),
        ] {
            let action = run(&filter(Outcome::Found), method.clone(), uri, false).await;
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
                Outcome::Missing,
                "/v1/files/file_1/content",
                404,
                "invalid_request_error",
            ),
            (
                Outcome::InvalidCursor,
                "/v1/files?after=x",
                404,
                "invalid_request_error",
            ),
            (Outcome::CatalogDown, "/v1/files/file_1", 500, "server_error"),
            (Outcome::CatalogDown, "/v1/files", 500, "server_error"),
            (Outcome::StoreDown, "/v1/files/file_1/content", 500, "server_error"),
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
        let (status, body) = terminal_parts(run(&filter(outcome), method.clone(), uri, true).await);
        assert_eq!(status, expected, "{method} {uri}");
        assert_eq!(body["error"]["type"], error_type);
        assert!(!body.to_string().contains("secret-dsn"));
        assert!(!body.to_string().contains("secret-object-key"));
    }

    #[tokio::test]
    async fn invalid_limit_is_400_naming_the_field() {
        for query in ["limit=0", "limit=10001"] {
            let uri = format!("/v1/files?{query}");
            let (status, body) = terminal_parts(run(&filter(Outcome::Found), Method::GET, &uri, true).await);
            assert_eq!(status, 400);
            assert_eq!(body["error"]["param"], json!("limit"));
        }
    }

    #[tokio::test]
    async fn delete_not_found_names_the_file() {
        let (_status, body) =
            terminal_parts(run(&filter(Outcome::Missing), Method::DELETE, "/v1/files/file_9", true).await);
        assert_eq!(
            body,
            json!({"error": {"code": null, "message": "No such File object: file_9",
                             "param": "id", "type": "invalid_request_error"}})
        );
    }

    #[tokio::test]
    async fn percent_encoded_file_id_is_decoded() {
        for (method, uri) in [
            (Method::GET, "/v1/files/file%2D1%20x"),
            (Method::DELETE, "/v1/files/file%2D1%20x"),
            (Method::GET, "/v1/files/file%2D1%20x/content"),
        ] {
            let (status, body) = terminal_parts(run(&filter(Outcome::Missing), method, uri, true).await);
            assert_eq!(status, 404);
            assert_eq!(body["error"]["message"], "No such File object: file-1 x");
        }
    }

    #[tokio::test]
    async fn non_utf8_file_id_is_400() {
        for (method, uri) in [
            (Method::GET, "/v1/files/%FF%FE"),
            (Method::DELETE, "/v1/files/%FF%FE"),
            (Method::GET, "/v1/files/%FF%FE/content"),
        ] {
            let (status, body) = terminal_parts(run(&filter(Outcome::Found), method, uri, true).await);
            assert_eq!(status, 400);
            assert_eq!(body["error"]["param"], json!("file_id"));
        }
    }

    #[tokio::test]
    async fn unprovisioned_catalog_is_503() {
        for (method, uri) in [
            (Method::GET, "/v1/files"),
            (Method::GET, "/v1/files/file_1/content"),
            (Method::DELETE, "/v1/files/file_1"),
        ] {
            let (status, body) = terminal_parts(run(&OpenaiFilesFilter::default(), method.clone(), uri, true).await);
            assert_eq!(status, 503, "{method} {uri}");
            assert_eq!(body["error"]["type"], "server_error");
        }
    }

    #[tokio::test]
    async fn other_requests_continue_to_the_pipeline() {
        let filter = filter(Outcome::Found);
        for (method, uri) in [
            (Method::POST, "/v1/files"),
            (Method::HEAD, "/v1/files/file_1/content"),
            (Method::GET, "/v1/models"),
            (Method::POST, "/v1/responses"),
        ] {
            // Owner-less on purpose: passthrough must not demand one.
            let action = run(&filter, method.clone(), uri, false).await;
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
                        (Outcome::InvalidInput, Method::GET, "/v1/files/marker-id"),
                        (Outcome::Found, Method::DELETE, "/v1/files/marker-id"),
                        (Outcome::Missing, Method::DELETE, "/v1/files/marker-id"),
                        (Outcome::CatalogDown, Method::DELETE, "/v1/files/marker-id"),
                        (Outcome::Found, Method::GET, "/v1/files/marker-id/content"),
                        (Outcome::StoreDown, Method::GET, "/v1/files/marker-id/content"),
                    ] {
                        drop(run(&filter(outcome), method, uri, true).await);
                    }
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
}
