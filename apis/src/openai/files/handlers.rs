// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Query parsing and response rendering for the local Files handlers.
//!
//! The DTO-to-wire conversions live in `mapping.rs`.

use async_trait::async_trait;
use bytes::Bytes;
use futures::StreamExt as _;
use http::{
    HeaderMap, HeaderValue,
    header::{CACHE_CONTROL, CONTENT_DISPOSITION, CONTENT_TYPE, X_CONTENT_TYPE_OPTIONS},
};
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};
use praxis_filter::{FilterError, StreamingResponseBody, StreamingTerminalResponse, TerminalResponse};
use serde::{Deserialize as _, Serialize};
use serde_json::{Map, Value};

use super::{
    FILES_FILTER_NAME, FileDownload, FileServiceError, FileStream, contracts::ListFilesQuery,
    routes::BINARY_CONTENT_TYPE,
};
use crate::openai::{error::ErrorResponse, query::decode_query_component_strict};

/// Prevent caches from storing tenant-scoped file downloads and download errors.
const DOWNLOAD_CACHE_CONTROL: &str = "no-store";

/// The RFC 3986 unreserved characters are all valid in an RFC 8187 parameter.
const FILENAME_ENCODE_SET: &AsciiSet = &NON_ALPHANUMERIC.remove(b'-').remove(b'.').remove(b'_').remove(b'~');

/// Bound the download name before percent encoding it into a header.
const MAX_DOWNLOAD_FILENAME_BYTES: usize = 255;

/// A rejected query parameter.
#[derive(Debug, Eq, PartialEq)]
pub(super) struct InvalidQuery {
    /// Offending parameter, or `None` when the query string itself is malformed.
    pub(super) param: Option<String>,
    /// Client-facing explanation.
    pub(super) message: String,
}

/// Parse the `listFiles` query string. Unknown parameters are ignored and
/// the last occurrence of a repeated parameter wins. `limit` must be an
/// integer in 1..=10000.
pub(super) fn parse_list_query(query: Option<&str>) -> Result<ListFilesQuery, InvalidQuery> {
    let fields = collect_fields(query)?;
    ListFilesQuery::deserialize(Value::Object(fields)).map_err(|error| rejected(query, &error))
}

/// Decode the known parameters; the last occurrence of each wins. A
/// non-integer `limit` is rejected here: serde would not name the field.
fn collect_fields(query: Option<&str>) -> Result<Map<String, Value>, InvalidQuery> {
    let mut fields = Map::new();
    for pair in query.unwrap_or_default().split('&').filter(|pair| !pair.is_empty()) {
        let (raw_key, raw_value) = pair.split_once('=').unwrap_or((pair, ""));
        let key = decode_query_component_strict(raw_key).map_err(malformed)?;
        if !matches!(key.as_ref(), "purpose" | "limit" | "order" | "after") {
            continue;
        }
        let value = decode_query_component_strict(raw_value).map_err(malformed)?;
        fields.insert(key.into_owned(), Value::String(value.into_owned()));
    }
    // Convert after the loop so only the final `limit` occurrence is checked.
    if let Some(Value::String(raw)) = fields.get("limit") {
        let limit = raw.parse::<u32>().map_err(|_e| InvalidQuery {
            param: Some("limit".to_owned()),
            message: format!("Invalid value for 'limit': '{raw}' is not a valid integer."),
        })?;
        fields.insert("limit".to_owned(), Value::from(limit));
    }
    Ok(fields)
}

/// Build the error for a query serde rejected. Only this path decodes the
/// query a second time, to name the offending parameter: serde errors do not
/// name the field, and the success path moves its fields instead of keeping a
/// copy.
fn rejected(query: Option<&str>, error: &serde_json::Error) -> InvalidQuery {
    let param = collect_fields(query).ok().and_then(|fields| {
        fields
            .into_iter()
            .find_map(|(key, value)| single_field_fails(&key, value).then_some(key))
    });
    InvalidQuery {
        param,
        message: error.to_string(),
    }
}

/// Build the error for an undecodable query string.
fn malformed(message: String) -> InvalidQuery {
    InvalidQuery { param: None, message }
}

/// Whether the query is rejected with only this field present.
fn single_field_fails(key: &str, value: Value) -> bool {
    let single = Map::from_iter([(key.to_owned(), value)]);
    ListFilesQuery::deserialize(Value::Object(single)).is_err()
}

/// Render a rejected query as a 400.
pub(super) fn invalid_query_response(invalid: &InvalidQuery) -> Result<TerminalResponse, FilterError> {
    json_response(
        400,
        &ErrorResponse::new(
            &invalid.message,
            "invalid_request_error",
            None,
            invalid.param.as_deref(),
        ),
    )
}

/// Render a service failure. `file_id` names the requested file on single-file operations.
pub(super) fn error_response(error: &FileServiceError, file_id: Option<&str>) -> Result<TerminalResponse, FilterError> {
    let (status, message, kind, param) = match error {
        FileServiceError::NotFound => (
            404,
            file_id.map_or_else(
                || "No such File object.".to_owned(),
                |id| format!("No such File object: {id}"),
            ),
            "invalid_request_error",
            Some("id"),
        ),
        // The pinned listFiles contract answers an unknown `after` cursor with
        // 404, not 400. The cursor value is not echoed.
        FileServiceError::CursorNotFound => (
            404,
            "No such File object for the 'after' cursor.".to_owned(),
            "invalid_request_error",
            Some("after"),
        ),
        FileServiceError::InvalidInput(message) => (400, message.clone(), "invalid_request_error", None),
        // Upload-specific failures have no client status on these operations.
        FileServiceError::Catalog(_)
        | FileServiceError::Store(_)
        | FileServiceError::IdGeneration(_)
        | FileServiceError::UploadTimedOut
        | FileServiceError::UploadTooLarge
        | FileServiceError::QuotaExceeded
        | FileServiceError::Stream(_) => (500, "Internal server error.".to_owned(), "server_error", None),
    };
    json_response(status, &ErrorResponse::new(&message, kind, None, param))
}

/// Render a missing or unprovisioned catalog as a 503.
pub(super) fn unavailable_response() -> Result<TerminalResponse, FilterError> {
    json_response(
        503,
        &ErrorResponse::new("Files service unavailable.", "server_error", None, None),
    )
}

/// Serialize `body` as a buffered JSON response.
pub(super) fn json_response<T: Serialize>(status: u16, body: &T) -> Result<TerminalResponse, FilterError> {
    let bytes = serde_json::to_vec(body)
        .map_err(|error| FilterError::from(format!("{FILES_FILTER_NAME}: serialize failed: {error}")))?;
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    Ok(TerminalResponse::new(status).with_headers(headers).with_body(bytes))
}

/// Stream raw bytes from the store and keep the tenant's file out of shared caches.
pub(super) fn content_response(download: FileDownload) -> Result<StreamingTerminalResponse, FilterError> {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static(BINARY_CONTENT_TYPE));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static(DOWNLOAD_CACHE_CONTROL));
    headers.insert(X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    headers.insert(CONTENT_DISPOSITION, attachment_disposition(&download.info.filename)?);
    let body = DownloadBody {
        content: Some(download.content),
        remaining: download.info.bytes,
    };
    Ok(StreamingTerminalResponse::new(200, Box::new(body)).with_headers(headers))
}

/// Encode the catalog filename as an attachment header.
fn attachment_disposition(filename: &str) -> Result<HeaderValue, FilterError> {
    let clean = sanitize_attachment_filename(filename);
    let filename = if clean.is_empty() { "download" } else { clean.as_str() };

    // Legacy clients get a quoted ASCII fallback without escapes. Clients
    // that support filename* get the cleaned name with its Unicode intact.
    let fallback: String = filename
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, ' ' | '-' | '.' | '_') {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let encoded = utf8_percent_encode(filename, FILENAME_ENCODE_SET);
    HeaderValue::try_from(format!(
        "attachment; filename=\"{fallback}\"; filename*=UTF-8''{encoded}"
    ))
    .map_err(|error| FilterError::from(format!("openai_files: invalid attachment disposition: {error}")))
}

/// Clean and bound the catalog filename's last path component.
fn sanitize_attachment_filename(filename: &str) -> String {
    let basename = filename.rsplit(['/', '\\']).next().unwrap_or_default();
    let mut clean = String::new();
    for ch in basename
        .chars()
        .filter(|ch| !ch.is_control())
        .skip_while(|ch| ch.is_whitespace())
    {
        if clean.len() + ch.len_utf8() > MAX_DOWNLOAD_FILENAME_BYTES {
            break;
        }
        clean.push(match ch {
            '"' | '*' | ':' | '<' | '>' | '?' | '|' => '_',
            _ => ch,
        });
    }
    clean.truncate(clean.trim_end_matches(|ch: char| ch == '.' || ch.is_whitespace()).len());
    if is_windows_device_name(&clean) {
        // Device names begin with an ASCII letter. Replacing it preserves the extension and byte limit.
        clean.replace_range(..1, "_");
    }
    clean
}

/// Check for a Windows device name, including legacy forms with extensions.
fn is_windows_device_name(filename: &str) -> bool {
    let stem = filename.split('.').next().unwrap_or_default().trim_end_matches(' ');
    if ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"]
        .iter()
        .any(|name| stem.eq_ignore_ascii_case(name))
    {
        return true;
    }
    let Some((prefix, suffix)) = stem.split_at_checked(3) else {
        return false;
    };
    (prefix.eq_ignore_ascii_case("COM") || prefix.eq_ignore_ascii_case("LPT"))
        && matches!(
            suffix,
            "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
        )
}

/// Render a download failure and prevent caches from reusing a tenant-scoped 404.
pub(super) fn content_error_response(error: &FileServiceError, file_id: &str) -> Result<TerminalResponse, FilterError> {
    let mut response = error_response(error, Some(file_id))?;
    response
        .headers
        .insert(CACHE_CONTROL, HeaderValue::from_static(DOWNLOAD_CACHE_CONTROL));
    Ok(response)
}

/// Pull download chunks directly from the store. Core streams without a
/// `Content-Length`, so check the catalog size before reporting clean EOF.
struct DownloadBody {
    /// The source, released on completion, failure, or cancellation.
    content: Option<FileStream<FileServiceError>>,
    /// Bytes still expected according to the ready catalog entry.
    remaining: u64,
}

#[async_trait]
impl StreamingResponseBody for DownloadBody {
    async fn next_chunk(&mut self) -> Result<Option<Bytes>, FilterError> {
        let Some(content) = self.content.as_mut() else {
            return Ok(None);
        };
        let result = loop {
            match content.next().await {
                Some(Ok(chunk)) if chunk.is_empty() => (),
                Some(Ok(chunk)) => {
                    if let Some(remaining) = self.remaining.checked_sub(chunk.len() as u64) {
                        self.remaining = remaining;
                        return Ok(Some(chunk));
                    }
                    break Err("openai_files: download exceeded the catalog size".into());
                },
                // Core logs this error after response headers have been sent.
                Some(Err(_)) => break Err("openai_files: download stream failed".into()),
                None if self.remaining == 0 => break Ok(None),
                None => break Err("openai_files: download ended before the catalog size".into()),
            }
        };
        self.content = None;
        result
    }

    async fn suppress(&mut self) -> Result<(), FilterError> {
        self.cancel().await;
        Ok(())
    }

    async fn cancel(&mut self) {
        self.content = None;
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use futures::stream;
    use serde_json::json;

    use super::*;
    use crate::openai::files::{FileList, FileListOrder, FileStoreError};

    fn body(response: &TerminalResponse) -> Value {
        serde_json::from_slice(response.body.as_ref().unwrap()).unwrap()
    }

    #[test]
    fn attachment_disposition_encodes_catalog_filenames() {
        for (filename, fallback, encoded) in [
            ("../private/report.txt", "report.txt", "report.txt"),
            (r"C:\private\report.txt", "report.txt", "report.txt"),
            ("C:report.txt", "C_report.txt", "C_report.txt"),
            ("a\"b';%.txt", "a_b___.txt", "a_b%27%3B%25.txt"),
            (r#"a"*:<>?|z.txt"#, "a_______z.txt", "a_______z.txt"),
            ("nUl .txt", "_Ul .txt", "_Ul%20.txt"),
            ("PRN", "_RN", "_RN"),
            ("CoM¹.txt", "_oM_.txt", "_oM%C2%B9.txt"),
            ("LPT9.tar.gz", "_PT9.tar.gz", "_PT9.tar.gz"),
            ("ConOut$.txt", "_onOut_.txt", "_onOut%24.txt"),
            ("COM10.txt", "COM10.txt", "COM10.txt"),
            (" \r\nreport\0\t\x1f\x7f\u{85}.txt ", "report.txt", "report.txt"),
            ("café 雪.txt", "caf_ _.txt", "caf%C3%A9%20%E9%9B%AA.txt"),
            ("folder/..", "download", "download"),
            ("folder/", "download", "download"),
        ] {
            let disposition = attachment_disposition(filename).unwrap();
            assert_eq!(
                disposition,
                format!("attachment; filename=\"{fallback}\"; filename*=UTF-8''{encoded}"),
                "{filename:?}"
            );
        }
    }

    #[test]
    fn attachment_disposition_bounds_filename_at_a_utf8_boundary() {
        let filename = "é".repeat(128);
        let fallback = "_".repeat(127);
        let encoded = "%C3%A9".repeat(127);
        assert_eq!(
            attachment_disposition(&filename).unwrap(),
            format!("attachment; filename=\"{fallback}\"; filename*=UTF-8''{encoded}")
        );
    }

    #[tokio::test]
    async fn download_reports_late_store_failure_without_backend_details() {
        let first = Bytes::from_static(b"first");
        let error = FileStoreError::Backend("secret-object-key".into());
        let mut body = DownloadBody {
            content: Some(Box::pin(stream::iter([Ok(first), Err(error.into())]))),
            remaining: 10,
        };
        assert_eq!(body.next_chunk().await.unwrap().unwrap(), b"first"[..]);
        assert_eq!(
            body.next_chunk().await.unwrap_err().to_string(),
            "openai_files: download stream failed"
        );
        assert!(body.content.is_none());
    }

    #[tokio::test]
    async fn download_checks_catalog_size_at_eof_and_before_forwarding() {
        for remaining in [1, 3] {
            let mut body = DownloadBody {
                content: Some(Box::pin(stream::iter([Ok(Bytes::from_static(b"ab"))]))),
                remaining,
            };
            if remaining == 3 {
                assert_eq!(body.next_chunk().await.unwrap().unwrap(), b"ab"[..]);
            }
            assert!(body.next_chunk().await.is_err());
            assert!(body.content.is_none());
        }
    }

    #[tokio::test]
    async fn download_completes_empty_files_and_releases_the_source_on_cancellation() {
        let mut empty = DownloadBody {
            content: Some(Box::pin(stream::iter([Ok(Bytes::new())]))),
            remaining: 0,
        };
        assert!(empty.next_chunk().await.unwrap().is_none());
        assert!(empty.content.is_none());

        let mut pending = DownloadBody {
            content: Some(Box::pin(stream::pending())),
            remaining: 1,
        };
        pending.cancel().await;
        pending.cancel().await;
        assert!(pending.content.is_none());
    }

    #[test]
    fn query_defaults_and_values() {
        let options = FileList::from(parse_list_query(None).unwrap());
        assert_eq!(
            options,
            FileList {
                purpose: None,
                limit: 10_000,
                order: FileListOrder::Desc,
                after: None
            }
        );
        let options =
            FileList::from(parse_list_query(Some("limit=5&order=asc&purpose=batch&after=file%5F1&unknown=x")).unwrap());
        assert_eq!(
            options,
            FileList {
                purpose: Some("batch".to_owned()),
                limit: 5,
                order: FileListOrder::Asc,
                after: Some("file_1".to_owned())
            }
        );
    }

    #[test]
    fn invalid_query_names_the_field() {
        for (query, param) in [
            ("limit=0", Some("limit")),
            ("limit=10001", Some("limit")),
            ("limit=-1", Some("limit")),
            ("limit=abc", Some("limit")),
            ("order=sideways", Some("order")),
            ("purpose=batch&order=up&limit=5", Some("order")),
            ("after=%FF", None),
        ] {
            let invalid = parse_list_query(Some(query)).unwrap_err();
            assert_eq!(invalid.param.as_deref(), param, "{query}");
            let response = invalid_query_response(&invalid).unwrap();
            assert_eq!(response.status, 400);
            let value = body(&response);
            assert_eq!(value["error"]["type"], "invalid_request_error");
            assert_eq!(value["error"]["param"], json!(param));
        }
        assert!(parse_list_query(Some("limit=1")).is_ok());
        assert!(parse_list_query(Some("limit=abc&limit=5")).is_ok());
        assert_eq!(
            parse_list_query(Some("limit=5&limit=abc"))
                .unwrap_err()
                .param
                .as_deref(),
            Some("limit")
        );
        assert!(parse_list_query(Some("limit=10000")).is_ok());
    }

    #[test]
    fn error_statuses_and_bodies() {
        let not_found = error_response(&FileServiceError::NotFound, Some("file_x")).unwrap();
        assert_eq!(not_found.status, 404);
        assert_eq!(
            body(&not_found),
            json!({"error": {"code": null, "message": "No such File object: file_x",
                             "param": "id", "type": "invalid_request_error"}})
        );
        assert_eq!(not_found.headers.get(CONTENT_TYPE).unwrap(), "application/json");

        let cursor = error_response(&FileServiceError::CursorNotFound, None).unwrap();
        assert_eq!(cursor.status, 404);
        assert_eq!(body(&cursor)["error"]["param"], "after");
        assert_eq!(body(&cursor)["error"]["type"], "invalid_request_error");

        let invalid = error_response(&FileServiceError::InvalidInput("bad".to_owned()), None).unwrap();
        assert_eq!(invalid.status, 400);
        assert_eq!(body(&invalid)["error"]["type"], "invalid_request_error");

        let secret = "postgres-secret";
        let internal = [
            FileServiceError::Catalog(praxis_ai_store::CatalogError::Backend(secret.into())),
            FileServiceError::Store(FileStoreError::Backend(secret.into())),
            FileServiceError::QuotaExceeded,
        ];
        for error in &internal {
            let response = error_response(error, None).unwrap();
            assert_eq!(response.status, 500);
            let value = body(&response);
            assert_eq!(value["error"]["type"], "server_error");
            assert_eq!(value["error"]["message"], "Internal server error.");
            assert!(!String::from_utf8_lossy(response.body.as_ref().unwrap()).contains("hunter2"));
        }
    }
}
