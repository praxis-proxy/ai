// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Conformance and domain checks for the Vector Stores contract.
//!
//! Each `conformance_vector_stores_*` test ends with the sentinel line that
//! `cargo xtask openai-conformance` requires in its output.

use std::{collections::BTreeMap, error::Error as _};

use http::StatusCode;
use serde_json::{Value, json};

use super::{
    Change, ChunkSizes, CreateStore, DownloadError, FileLookupError, IntegerIn, Operation, Ranker, RequestedChunking,
    Score, SearchPage, SearchRequest, ServiceError, SourceFile, UpdateStore, ValidationProblem,
    contracts::{
        AttributeValue, DeleteVectorStoreFileResponse, DeleteVectorStoreResponse, ListVectorStoreFilesResponse,
        ListVectorStoresResponse, VectorStoreFileAttributes, VectorStoreFileContentItem,
        VectorStoreFileContentResponse, VectorStoreFileCounts, VectorStoreFileError, VectorStoreFileErrorCode,
        VectorStoreFileObject, VectorStoreFileStatus, VectorStoreObject, VectorStoreSearchResultContentObject,
        VectorStoreSearchResultItem, VectorStoreSearchResultsPage, VectorStoreStatus,
    },
    implementation_openapi_json,
    routes::{VectorStoresOperationSpec, operation_specs},
};
use crate::{
    openai::{
        error::ErrorResponse,
        operation::conformance::{
            OperationKey, assert_matches_schema, generated_operation_keys, generated_response_schemas,
            schema_matches_value,
        },
    },
    operation::Transport,
    operation_classifier::classify,
};

/// Upstream reference shared by the response schema checks.
const PINNED_SPEC: &str = include_str!("../../../../docs/conformance/specs/openai-openapi.yaml");

/// Generated Vector Stores document as JSON.
fn generated_openapi_spec() -> Value {
    serde_json::from_str(&implementation_openapi_json().unwrap()).unwrap()
}

/// Operations that declare a contract.
fn contracted_specs() -> impl Iterator<Item = &'static VectorStoresOperationSpec> {
    operation_specs().iter().filter(|spec| spec.owned_contract().is_some())
}

/// Contracted registry operation keys, sorted.
fn route_operation_keys() -> Vec<OperationKey> {
    let mut keys = contracted_specs()
        .map(|spec| OperationKey::new(spec.method().as_str(), spec.spec_path))
        .collect::<Vec<_>>();
    keys.sort();
    keys
}

/// Runtime path for `spec` with fixed IDs.
fn runtime_path(spec: &VectorStoresOperationSpec) -> String {
    spec.runtime_path()
        .replace("{vector_store_id}", "vs_sync")
        .replace("{batch_id}", "vsfb_sync")
        .replace("{file_id}", "file_sync")
}

/// Serialize a DTO for schema validation.
fn payload(value: &impl serde::Serialize) -> Value {
    serde_json::to_value(value).unwrap()
}

/// Success payloads built through the DTO constructors, keyed by operation.
///
/// Handlers will replace these instances with real handler output.
fn success_payloads() -> BTreeMap<OperationKey, Vec<Value>> {
    let minimal_store = VectorStoreObject::new(
        "vs_min",
        "docs",
        1_700_000_000,
        0,
        VectorStoreFileCounts::new(0, 0, 0, 0),
        VectorStoreStatus::Completed,
    );
    let full_store = VectorStoreObject::new(
        "vs_full",
        "",
        1_700_000_000,
        42,
        VectorStoreFileCounts::new(1, 2, 3, 4),
        VectorStoreStatus::InProgress,
    )
    .with_description("Support articles")
    .with_expires_at(1_700_003_600)
    .with_last_active_at(1_700_000_100);
    let minimal_file =
        VectorStoreFileObject::new("file_min", "vs_min", 1_700_000_000, 3, VectorStoreFileStatus::Completed);
    let full_file = VectorStoreFileObject::new("file_full", "vs_min", 1_700_000_000, 3, VectorStoreFileStatus::Failed)
        .with_last_error(VectorStoreFileError::new(
            VectorStoreFileErrorCode::InvalidFile,
            "unreadable",
        ))
        .with_attributes(VectorStoreFileAttributes::null());

    let stores = |ops: Vec<Value>| ops;
    let mut payloads = BTreeMap::new();
    payloads.insert(
        OperationKey::new("GET", "/vector_stores"),
        vec![
            payload(&ListVectorStoresResponse::new(
                vec![minimal_store.clone(), full_store.clone()],
                true,
            )),
            payload(&ListVectorStoresResponse::new(Vec::new(), false)),
        ],
    );
    let store_payloads = stores(vec![payload(&minimal_store), payload(&full_store)]);
    for (method, path) in [
        ("POST", "/vector_stores"),
        ("GET", "/vector_stores/{vector_store_id}"),
        ("POST", "/vector_stores/{vector_store_id}"),
    ] {
        payloads.insert(OperationKey::new(method, path), store_payloads.clone());
    }
    payloads.insert(
        OperationKey::new("DELETE", "/vector_stores/{vector_store_id}"),
        vec![payload(&DeleteVectorStoreResponse::deleted("vs_min"))],
    );
    payloads.insert(
        OperationKey::new("POST", "/vector_stores/{vector_store_id}/search"),
        vec![
            payload(&VectorStoreSearchResultsPage::new(
                vec!["query".to_owned()],
                vec![VectorStoreSearchResultItem::new(
                    "file_min",
                    "a.txt",
                    0.5,
                    VectorStoreFileAttributes::new(BTreeMap::from([(
                        "team".to_owned(),
                        AttributeValue::String("search".to_owned()),
                    )])),
                    vec![VectorStoreSearchResultContentObject::text("hit")],
                )],
                Some("next".to_owned()),
            )),
            payload(&VectorStoreSearchResultsPage::new(Vec::new(), Vec::new(), None)),
        ],
    );
    payloads.insert(
        OperationKey::new("GET", "/vector_stores/{vector_store_id}/files"),
        vec![
            payload(&ListVectorStoreFilesResponse::new(
                vec![minimal_file.clone(), full_file.clone()],
                true,
            )),
            payload(&ListVectorStoreFilesResponse::new(Vec::new(), false)),
        ],
    );
    let file_payloads = vec![payload(&minimal_file), payload(&full_file)];
    for (method, path) in [
        ("POST", "/vector_stores/{vector_store_id}/files"),
        ("GET", "/vector_stores/{vector_store_id}/files/{file_id}"),
        ("POST", "/vector_stores/{vector_store_id}/files/{file_id}"),
    ] {
        payloads.insert(OperationKey::new(method, path), file_payloads.clone());
    }
    payloads.insert(
        OperationKey::new("DELETE", "/vector_stores/{vector_store_id}/files/{file_id}"),
        vec![payload(&DeleteVectorStoreFileResponse::deleted("file_min"))],
    );
    payloads.insert(
        OperationKey::new("GET", "/vector_stores/{vector_store_id}/files/{file_id}/content"),
        vec![
            payload(&VectorStoreFileContentResponse::new(
                vec![VectorStoreFileContentItem::text("body")],
                Some("next".to_owned()),
            )),
            payload(&VectorStoreFileContentResponse::new(Vec::new(), None)),
        ],
    );
    payloads
}

#[test]
fn conformance_vector_stores_routes_match_runtime_registry() {
    let spec = generated_openapi_spec();
    assert_eq!(
        generated_operation_keys(&spec),
        route_operation_keys(),
        "generated OpenAPI paths must exactly match contracted Vector Stores operation_specs()"
    );

    // Includes the uncontracted `file_batches` operations: runtime
    // classification covers every registry entry.
    for operation in operation_specs() {
        let path = runtime_path(operation);
        let matched = classify(
            operation.method().as_str(),
            &path,
            Transport::Http,
            &http::HeaderMap::new(),
        )
        .unwrap_or_else(|| panic!("ai_operation did not classify {} {path}", operation.method().as_str()));
        assert_eq!(matched.operation_id, operation.operation_id());
        assert_eq!(
            matched.application_protocol.as_str(),
            "openai_vector_stores",
            "classifier registry identity drifted for {} {path}",
            operation.method().as_str()
        );
        assert_eq!(matched.request_body, operation.request_body());
        for (name, value) in [("vector_store_id", "vs_sync"), ("file_id", "file_sync")] {
            assert_eq!(
                matched.path_parameters.get(&path, name),
                operation
                    .runtime_path()
                    .contains(&format!("{{{name}}}"))
                    .then_some(value),
                "{name} for {} {path}",
                operation.method().as_str()
            );
        }
    }
    println!("PRAXIS_CONFORMANCE_OK vector_stores route_dispatch");
}

/// The conformance report groups added properties under one drift detail.
/// Only the optional description is covered by the store response exceptions.
fn assert_store_description_schema(spec: &Value) {
    let pinned: serde_yaml::Value = serde_yaml::from_str(PINNED_SPEC).unwrap();
    let upstream = pinned["components"]["schemas"]["VectorStoreObject"]["properties"]
        .as_mapping()
        .unwrap();
    let store = &spec["components"]["schemas"]["VectorStoreObject"];
    let properties = store["properties"].as_object().unwrap();
    let added: Vec<_> = properties
        .keys()
        .map(String::as_str)
        .filter(|name| !upstream.contains_key(*name))
        .collect();
    assert_eq!(added, ["description"]);
    assert_eq!(properties["description"]["type"], "string");
    assert!(!store["required"].as_array().unwrap().contains(&json!("description")));
}

#[test]
fn conformance_vector_stores_success_payloads_match_generated_response_schemas() {
    let spec = generated_openapi_spec();
    assert_store_description_schema(&spec);
    let schemas = generated_response_schemas(&spec, "application/json");
    let payloads = success_payloads();

    let schema_operations: Vec<_> = schemas.keys().collect();
    let payload_operations: Vec<_> = payloads.keys().collect();
    assert_eq!(
        payload_operations, schema_operations,
        "success payloads should cover every generated JSON response schema"
    );
    assert_eq!(schemas.len(), 12, "all 12 operations return a JSON 200");

    for (operation, schema) in &schemas {
        for (index, value) in payloads[operation].iter().enumerate() {
            assert_matches_schema(
                &spec,
                &format!("{} response #{index}", operation.label()),
                schema,
                value,
            );
        }
    }
    println!("PRAXIS_CONFORMANCE_OK vector_stores success_response_contract");
}

/// Error bodies with `code`/`param` null and set.
fn error_samples() -> [Value; 2] {
    [
        payload(&ErrorResponse::new("bad request", "invalid_request_error", None, None)),
        payload(&ErrorResponse::new(
            "no such store",
            "invalid_request_error",
            Some("vector_store_not_found"),
            Some("vector_store_id"),
        )),
    ]
}

/// Relevant portion of the pinned `OpenAPI` reference.
#[derive(serde::Deserialize)]
struct PinnedReference {
    /// Pinned paths by template and lowercase method.
    paths: BTreeMap<String, BTreeMap<String, Value>>,
}

#[test]
fn conformance_vector_stores_error_responses_match_pinned_contract() {
    let pinned: PinnedReference = serde_yaml::from_str(PINNED_SPEC).unwrap();
    let spec = generated_openapi_spec();
    let samples = error_samples();

    for operation in contracted_specs() {
        let method = operation.method().as_str().to_lowercase();
        let label = format!("{method} {}", operation.spec_path);
        let pinned_responses = pinned.paths[operation.spec_path][&method]["responses"]
            .as_object()
            .unwrap();
        let generated_responses = spec["paths"][operation.spec_path][&method]["responses"]
            .as_object()
            .unwrap();
        assert_eq!(
            pinned_responses.keys().collect::<Vec<_>>(),
            generated_responses.keys().collect::<Vec<_>>(),
            "{label}: generated statuses must equal the pinned statuses"
        );
        for (status, response) in generated_responses.iter().filter(|(status, _)| *status != "200") {
            let schema = &response["content"]["application/json"]["schema"];
            assert!(schema.is_object(), "{label} {status} must declare a JSON error schema");
            for value in &samples {
                assert_matches_schema(&spec, &format!("{label} {status}"), schema, value);
            }
        }
    }
    println!("PRAXIS_CONFORMANCE_OK vector_stores error_response_contract");
}

#[test]
fn conformance_vector_stores_generated_schema_check_rejects_invalid_payload() {
    let spec = generated_openapi_spec();
    for (name, valid) in [
        (
            "VectorStoreObject",
            payload(&VectorStoreObject::new(
                "vs_1",
                "docs",
                1,
                0,
                VectorStoreFileCounts::new(0, 0, 0, 0),
                VectorStoreStatus::Completed,
            )),
        ),
        (
            "VectorStoreFileObject",
            payload(&VectorStoreFileObject::new(
                "file_1",
                "vs_1",
                1,
                3,
                VectorStoreFileStatus::Completed,
            )),
        ),
    ] {
        let schema = spec
            .pointer(&format!("/components/schemas/{name}"))
            .unwrap_or_else(|| panic!("generated OpenAPI missing {name}"));
        assert!(
            schema_matches_value(&spec, schema, &valid),
            "{name} baseline must match"
        );

        let mut wrong_object = valid.clone();
        wrong_object["object"] = json!("wrong");
        assert!(
            !schema_matches_value(&spec, schema, &wrong_object),
            "{name}: schema check must reject a wrong object discriminator"
        );

        let mut missing_status = valid;
        missing_status.as_object_mut().unwrap().remove("status");
        assert!(
            !schema_matches_value(&spec, schema, &missing_status),
            "{name}: schema check must reject a missing required status"
        );
    }
    println!("PRAXIS_CONFORMANCE_OK vector_stores schema_check_sensitivity");
}

#[test]
fn response_matcher_enforces_score_bounds() {
    let spec = generated_openapi_spec();
    let schemas = generated_response_schemas(&spec, "application/json");
    let key = OperationKey::new("POST", "/vector_stores/{vector_store_id}/search");
    let schema = &schemas[&key];
    let mut payload = success_payloads()[&key][0].clone();
    assert!(payload["data"][0]["score"].is_number(), "fixture must carry a score");

    for (score, accepted) in [(0.5, true), (0.0, true), (1.0, true), (1.1, false), (-0.1, false)] {
        payload["data"][0]["score"] = json!(score);
        assert_eq!(schema_matches_value(&spec, schema, &payload), accepted, "score {score}");
    }
}

#[test]
fn store_requests_preserve_omission_and_explicit_clear() {
    let create = CreateStore::default();
    assert_eq!(create.chunking, RequestedChunking::Auto);
    assert!(create.file_ids.is_empty());

    let update = UpdateStore {
        name: Change::Clear,
        metadata: Change::Set(BTreeMap::new()),
        ..UpdateStore::default()
    };
    assert_eq!(update.name, Change::Clear);
    assert_eq!(update.metadata, Change::Set(BTreeMap::new()));
    assert_eq!(update.expiration, Change::Unchanged);
}

#[test]
fn search_contract_represents_empty_queries_and_an_empty_page() {
    let request = SearchRequest {
        queries: Vec::new(),
        filter: None,
        rewrite_query: false,
        ranker: Ranker::Auto,
        score_threshold: Score::default(),
        max_results: IntegerIn::new(10).unwrap(),
    };
    let page = SearchPage::default();
    assert_eq!(page.queries_used, request.queries);
    assert!(page.matches.is_empty());
}

#[test]
fn backend_errors_retain_their_source_without_displaying_it() {
    let error = ServiceError::Backend {
        operation: Operation::ListVectorStores,
        cause: "private detail".into(),
    };
    assert_eq!(error.source().unwrap().to_string(), "private detail");
    assert!(!error.to_string().contains("private detail"));
}

#[test]
fn admission_saves_verified_metadata_and_resolves_chunking() {
    let source = || SourceFile {
        id: "file_1".to_owned(),
        filename: "manual.txt".to_owned(),
    };
    let initial = source().into_attachment(None, RequestedChunking::Auto);
    assert_eq!(initial.file_id, "file_1");
    assert_eq!(initial.filename, "manual.txt");
    assert_eq!(initial.attributes, None);
    assert_eq!(initial.chunking, ChunkSizes::AUTO);

    let sizes = ChunkSizes::new(256, 64).unwrap();
    let attached = source().into_attachment(Some(BTreeMap::new()), RequestedChunking::Static(sizes));
    assert_eq!(attached.attributes, Some(BTreeMap::new()));
    assert_eq!(attached.chunking, sizes);
}

#[tokio::test]
async fn parser_receives_the_admitted_filename_for_identical_downloads() {
    use bytes::Bytes;
    use futures::{StreamExt as _, stream};
    use praxis_ai_store::{
        StateOwner,
        vector_stores::{IngestionClaim, IngestionInput, LeaseToken},
    };

    use super::{
        AttachmentKey, EmbeddingProfile, FileParser, GenerationKey, ModelId, ParseError, ParseResult, ProfileId,
        SourceStream, Stream, TextPart, TokenizerId, VectorStoreId,
    };

    struct ExpectFilename(&'static str);

    #[async_trait::async_trait]
    impl FileParser for ExpectFilename {
        async fn parse(&self, filename: &str, mut source: SourceStream) -> ParseResult<Stream<TextPart, ParseError>> {
            assert_eq!(filename, self.0);
            assert_eq!(source.next().await.unwrap().unwrap(), "<p>hello</p>");
            assert!(source.next().await.is_none());
            Ok(stream::empty().boxed())
        }
    }

    for filename in ["manual.txt", "manual.html"] {
        let file = SourceFile {
            id: "file_1".to_owned(),
            filename: filename.to_owned(),
        }
        .into_attachment(None, RequestedChunking::Auto);
        let claim = IngestionClaim {
            generation: GenerationKey::new("generation"),
            lease: LeaseToken::new("lease"),
            input: IngestionInput {
                owner: StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap(),
                key: AttachmentKey {
                    store_id: VectorStoreId::new("vs_1"),
                    file_id: file.file_id,
                },
                filename: file.filename,
                chunking: file.chunking,
                profile: EmbeddingProfile {
                    id: ProfileId("profile".to_owned()),
                    model: ModelId("model".to_owned()),
                    dimensions: 1,
                    tokenizer: TokenizerId("tokenizer".to_owned()),
                },
            },
        };
        let source = stream::iter([Ok(Bytes::from_static(b"<p>hello</p>"))]).boxed();
        let parser: &dyn FileParser = &ExpectFilename(filename);
        let mut parts = parser.parse(&claim.input.filename, source).await.unwrap();
        assert!(parts.next().await.is_none());
    }
}

#[test]
fn lookup_not_found_identifies_the_original_parameter_by_operation() {
    assert!(matches!(
        FileLookupError::NotFound.into_create_error(3),
        ServiceError::SourceFileNotFound { field } if field == "file_ids[3]"
    ));
    assert!(matches!(
        FileLookupError::NotFound.into_attach_error(),
        ServiceError::InvalidField { field, problem: ValidationProblem::InvalidValue } if field == "file_id"
    ));
}

#[test]
fn lookup_backend_failures_keep_the_operation_and_private_cause() {
    let failure = || FileLookupError::Backend("private detail".into());
    for (error, expected) in [
        (failure().into_create_error(3), Operation::CreateVectorStore),
        (failure().into_attach_error(), Operation::CreateVectorStoreFile),
    ] {
        assert!(matches!(&error, ServiceError::Backend { operation, .. } if *operation == expected));
        assert_eq!(error.source().unwrap().to_string(), "private detail");
        assert!(!error.to_string().contains("private detail"));
    }
}

#[test]
fn missing_download_is_terminal_but_transient_failures_can_retry() {
    assert!(!DownloadError::Status(StatusCode::NOT_FOUND).is_retryable());
    assert!(!DownloadError::Status(StatusCode::TEMPORARY_REDIRECT).is_retryable());
    assert!(DownloadError::Status(StatusCode::TOO_MANY_REQUESTS).is_retryable());
    assert!(DownloadError::Status(StatusCode::SERVICE_UNAVAILABLE).is_retryable());
    assert!(DownloadError::Timeout.is_retryable());
    assert!(DownloadError::Interrupted("early EOF".into()).is_retryable());
}
