// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Query parsing and error rendering for the local Files handlers.
//!
//! The DTO-to-wire conversions live in `mapping.rs`.

use http::{HeaderMap, HeaderValue, header::CONTENT_TYPE};
use praxis_filter::{FilterError, TerminalResponse};
use serde::{Deserialize as _, Serialize};
use serde_json::{Map, Value};

use super::{FILES_FILTER_NAME, FileServiceError, contracts::ListFilesQuery};
use crate::openai::{error::ErrorResponse, query::decode_query_component_strict};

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

/// Render a service failure. `file_id` names the requested file for retrieve
/// and delete.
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
        // Upload, quota and stream failures cannot occur for list, retrieve or
        // delete; fail closed rather than invent a client status for them.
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

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::openai::files::{FileList, FileListOrder};

    fn body(response: &TerminalResponse) -> Value {
        serde_json::from_slice(response.body.as_ref().unwrap()).unwrap()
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
            FileServiceError::Store(super::super::FileStoreError::Backend(secret.into())),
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
