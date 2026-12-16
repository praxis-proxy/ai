// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Vector Stores operation registry.
//!
//! Operation identity comes from the request head — method, path, and protocol
//! headers — rather than from body heuristics, so a request is recognized
//! before any payload is read.
//!
//! This family nests three levels deep and reuses `{file_id}` under a vector
//! store, where it names a vector-store file rather than a Files API upload.
//! Declaring every template explicitly is what keeps an unknown subresource
//! out of a matched route, which a path prefix cannot do.
//!
//! The 12 vector store and vector store file operations each declare their
//! contract (parameters, request body, success response, and pinned error
//! responses) once, and the runtime request-body shape is derived from that
//! same declaration so the two cannot diverge. Every operation stays
//! `Passthrough`: no filter serves them yet. Generation and conformance
//! comparison follow the declared contract, not the handling mode.
//!
//! The four `file_batches` operations are out of scope for this contract. They
//! declare only their runtime request-body shape and no `OwnedOperationContract`.
//!
//! Operation IDs are the official ones from the pinned OpenAI specification,
//! reproduced verbatim including upstream's casing.

use std::ops::Deref;

#[cfg(feature = "openai-vector-stores")]
use super::contracts::{
    CreateVectorStoreFileRequest, CreateVectorStoreRequest, DeleteVectorStoreFileResponse, DeleteVectorStoreResponse,
    ListVectorStoreFilesResponse, ListVectorStoresResponse, UpdateVectorStoreFileAttributesRequest,
    UpdateVectorStoreRequest, VectorStoreFileContentResponse, VectorStoreFileObject, VectorStoreObject,
    VectorStoreSearchRequest, VectorStoreSearchResultsPage, list_limit_schema, list_order_schema,
    vector_store_file_status_filter_schema,
};
#[cfg(feature = "openai-vector-stores")]
use crate::openai::error::ErrorResponse;
#[cfg(feature = "openai-vector-stores")]
use crate::openai::operation::{
    MediaTypeSpec, OwnedOperationContract, RequestBodySpec, ResponseHeaderSpec, ResponseSpec, path_parameter,
    query_parameter, retry_after_schema, schema_binding,
};
use crate::{
    openai::operation::OpenAiOperationSpec,
    operation::{
        ApplicationProtocol, HandlingMode, HttpMethod, OperationEntry, OperationSpec, RequestBody, RouteParams,
        Transport, match_operation,
    },
};

/// Application protocol these operations belong to.
///
/// Declared beside the registry that owns it, so registering a protocol never
/// edits a shared list.
const APPLICATION_PROTOCOL: ApplicationProtocol = ApplicationProtocol::new("openai_vector_stores");

/// Static metadata for one Vector Stores operation.
#[derive(Clone, Copy)]
pub struct VectorStoresOperationSpec {
    /// Runtime operation.
    pub operation: VectorStoresOperation,
    /// Shared operation metadata.
    pub definition: OpenAiOperationSpec,
}

impl Deref for VectorStoresOperationSpec {
    type Target = OpenAiOperationSpec;

    fn deref(&self) -> &Self::Target {
        &self.definition
    }
}

impl OperationEntry for VectorStoresOperationSpec {
    fn spec(&self) -> &OperationSpec {
        &self.definition.runtime
    }
}

/// JSON media type used by Vector Stores requests and responses.
#[cfg(feature = "openai-vector-stores")]
const JSON_CONTENT_TYPE: &str = "application/json";

/// Convert a registry request declaration into an optional schema binding.
#[cfg(feature = "openai-vector-stores")]
macro_rules! request_binding {
    ([none]) => {
        None
    };
    ([required json $schema:ty]) => {
        Some(RequestBodySpec {
            required: true,
            content: &[MediaTypeSpec::new(JSON_CONTENT_TYPE, schema_binding!($schema))],
        })
    };
}

/// Convert one registry error declaration into a response spec.
///
/// `json` statuses carry the shared error envelope. `retry` statuses add the
/// pinned `Retry-After` header: the specification declares it on `429` through
/// `TooManyRequests` and inline on the `409` conflict responses.
#[cfg(feature = "openai-vector-stores")]
macro_rules! error_response {
    (json $status:literal) => {
        ResponseSpec {
            status: $status,
            headers: &[],
            description: "Vector Stores error",
            content: &[MediaTypeSpec::new(
                JSON_CONTENT_TYPE,
                schema_binding!(ErrorResponse<'static>),
            )],
        }
    };
    (retry $status:literal) => {
        ResponseSpec {
            status: $status,
            headers: &[ResponseHeaderSpec {
                name: "Retry-After",
                description: "Minimum integer seconds to wait before retrying, when a delay can be computed.",
                schema: retry_after_schema,
            }],
            description: "Vector Stores error",
            content: &[MediaTypeSpec::new(
                JSON_CONTENT_TYPE,
                schema_binding!(ErrorResponse<'static>),
            )],
        }
    };
}

/// Convert a registry contract declaration into owned metadata.
///
/// `uncontracted` operations declare no contract and own nothing.
#[cfg(any(
    feature = "openai-vector-stores",
    feature = "openai-conversations",
    feature = "openai-files",
    feature = "openai-responses-openapi"
))]
macro_rules! operation_contract {
    (uncontracted { body: $body:tt $(,)? } $(,)?) => {
        None
    };
    (
        {
            parameters: [$($parameter:expr),* $(,)?],
            request: $request:tt,
            response: [json $response:ty],
            errors: [$($kind:ident $status:literal),* $(,)?] $(,)?
        } $(,)?
    ) => {{
        #[cfg(feature = "openai-vector-stores")]
        {
            Some(OwnedOperationContract {
                parameters: &[$($parameter),*],
                request: request_binding!($request),
                responses: &[
                    ResponseSpec {
                        status: "200",
                        headers: &[],
                        description: "OK",
                        content: &[MediaTypeSpec::new(JSON_CONTENT_TYPE, schema_binding!($response))],
                    },
                    $(error_response!($kind $status)),*
                ],
            })
        }
        #[cfg(not(feature = "openai-vector-stores"))]
        {
            None
        }
    }};
}

/// Derive the runtime request-body shape from a request declaration.
macro_rules! request_body_shape {
    ([none]) => {
        RequestBody::None
    };
    ([required json]) => {
        RequestBody::Json { required: true }
    };
    ([required json $schema:ty]) => {
        RequestBody::Json { required: true }
    };
}

/// Derive the runtime request-body shape from a contract declaration.
///
/// Reads the same `request:` token as `operation_contract!`, so the body shape
/// and the generated contract cannot drift apart. `uncontracted` operations
/// state their shape directly.
macro_rules! contract_request_body {
    (uncontracted { body: $body:tt $(,)? } $(,)?) => {
        request_body_shape!($body)
    };
    (
        {
            parameters:
            [$($parameter:expr),* $(,)?],request:
            $request:tt,response:
            $response:tt,errors:
            [$($kind:ident $status:literal),* $(,)?] $(,)?
        } $(,)?
    ) => {
        request_body_shape!($request)
    };
}

/// Pagination `limit` query parameter shared by the list operations.
#[cfg(feature = "openai-vector-stores")]
macro_rules! limit_parameter {
    () => {
        query_parameter!(
            "limit",
            schema_fn = list_limit_schema,
            "A limit on the number of objects to be returned. Limit can range between 1 and 100, and the default is 20."
        )
    };
}

/// Pagination `order` query parameter shared by the list operations.
#[cfg(feature = "openai-vector-stores")]
macro_rules! order_parameter {
    () => {
        query_parameter!(
            "order",
            schema_fn = list_order_schema,
            "Sort order by the `created_at` timestamp of the objects. `asc` for ascending order and `desc` for descending order."
        )
    };
}

/// Pagination `after` query parameter shared by the list operations.
#[cfg(feature = "openai-vector-stores")]
macro_rules! after_parameter {
    () => {
        query_parameter!(
            "after",
            String,
            "A cursor for use in pagination. `after` is an object ID that defines your place in the list. For instance, if you make a list request and receive 100 objects, ending with obj_foo, your subsequent call can include after=obj_foo in order to fetch the next page of the list."
        )
    };
}

/// Pagination `before` query parameter shared by the list operations.
#[cfg(feature = "openai-vector-stores")]
macro_rules! before_parameter {
    () => {
        query_parameter!(
            "before",
            String,
            "A cursor for use in pagination. `before` is an object ID that defines your place in the list. For instance, if you make a list request and receive 100 objects, starting with obj_foo, your subsequent call can include before=obj_foo in order to fetch the previous page of the list."
        )
    };
}

/// Declare each Vector Stores operation once and derive its runtime metadata.
macro_rules! vector_stores_operations {
    (
        $(
            $operation:ident {
                operation_id: $operation_id:literal,
                method: $method:ident,
                transport: $transport:ident,
                path: $path:literal,
                mode: $mode:ident,
                contract: $($contract:tt)+
            }
        ),+ $(,)?
    ) => {
        /// One Vector Stores operation recognized from the request head.
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum VectorStoresOperation {
            $(
                #[doc = concat!(stringify!($method), " /v1", $path)]
                $operation,
            )+
        }

        /// All Vector Stores operations recognized by Praxis.
        pub const OPERATION_SPECS: &[VectorStoresOperationSpec] = &[
            $(
                VectorStoresOperationSpec {
                    operation: VectorStoresOperation::$operation,
                    definition: OpenAiOperationSpec {
                        runtime: OperationSpec {
                            application_protocol: APPLICATION_PROTOCOL,
                            operation_id: $operation_id,
                            method: HttpMethod::$method,
                            transport: Transport::$transport,
                            runtime_path: concat!("/v1", $path),
                            mode: HandlingMode::$mode,
                            request_body: contract_request_body!($($contract)+),
                        },
                        spec_path: $path,
                        #[cfg(any(
                            feature = "openai-conversations",
                            feature = "openai-files",
                            feature = "openai-responses-openapi",
                            feature = "openai-vector-stores"
                        ))]
                        owned_contract: operation_contract!($($contract)+),
                    },
                },
            )+
        ];
    };
}

vector_stores_operations! {
    ListVectorStores {
        operation_id: "listVectorStores",
        method: Get,
        transport: Http,
        path: "/vector_stores",
        mode: Passthrough,
        contract: {
            parameters: [
                limit_parameter!(),
                order_parameter!(),
                after_parameter!(),
                before_parameter!(),
            ],
            request: [none],
            response: [json ListVectorStoresResponse],
            errors: [retry "429", json "503"],
        },
    },
    CreateVectorStore {
        operation_id: "createVectorStore",
        method: Post,
        transport: Http,
        path: "/vector_stores",
        mode: Passthrough,
        contract: {
            parameters: [],
            request: [required json CreateVectorStoreRequest],
            response: [json VectorStoreObject],
            errors: [json "400", json "404", retry "429"],
        },
    },
    GetVectorStore {
        operation_id: "getVectorStore",
        method: Get,
        transport: Http,
        path: "/vector_stores/{vector_store_id}",
        mode: Passthrough,
        contract: {
            parameters: [
                path_parameter!("vector_store_id", "The ID of the vector store to retrieve."),
            ],
            request: [none],
            response: [json VectorStoreObject],
            errors: [json "404", retry "429"],
        },
    },
    ModifyVectorStore {
        operation_id: "modifyVectorStore",
        method: Post,
        transport: Http,
        path: "/vector_stores/{vector_store_id}",
        mode: Passthrough,
        contract: {
            parameters: [
                path_parameter!("vector_store_id", "The ID of the vector store to modify."),
            ],
            request: [required json UpdateVectorStoreRequest],
            response: [json VectorStoreObject],
            errors: [json "400", json "403", json "404", retry "429"],
        },
    },
    DeleteVectorStore {
        operation_id: "deleteVectorStore",
        method: Delete,
        transport: Http,
        path: "/vector_stores/{vector_store_id}",
        mode: Passthrough,
        contract: {
            parameters: [
                path_parameter!("vector_store_id", "The ID of the vector store to delete."),
            ],
            request: [none],
            response: [json DeleteVectorStoreResponse],
            errors: [json "404", retry "409", retry "429"],
        },
    },
    SearchVectorStore {
        operation_id: "searchVectorStore",
        method: Post,
        transport: Http,
        path: "/vector_stores/{vector_store_id}/search",
        mode: Passthrough,
        contract: {
            parameters: [
                path_parameter!("vector_store_id", "The ID of the vector store to search."),
            ],
            request: [required json VectorStoreSearchRequest],
            response: [json VectorStoreSearchResultsPage],
            errors: [json "400", json "404", retry "429"],
        },
    },
    CreateVectorStoreFileBatch {
        operation_id: "createVectorStoreFileBatch",
        method: Post,
        transport: Http,
        path: "/vector_stores/{vector_store_id}/file_batches",
        mode: Passthrough,
        contract: uncontracted { body: [required json] },
    },
    GetVectorStoreFileBatch {
        operation_id: "getVectorStoreFileBatch",
        method: Get,
        transport: Http,
        path: "/vector_stores/{vector_store_id}/file_batches/{batch_id}",
        mode: Passthrough,
        contract: uncontracted { body: [none] },
    },
    CancelVectorStoreFileBatch {
        operation_id: "cancelVectorStoreFileBatch",
        method: Post,
        transport: Http,
        path: "/vector_stores/{vector_store_id}/file_batches/{batch_id}/cancel",
        mode: Passthrough,
        contract: uncontracted { body: [none] },
    },
    ListFilesInVectorStoreBatch {
        operation_id: "listFilesInVectorStoreBatch",
        method: Get,
        transport: Http,
        path: "/vector_stores/{vector_store_id}/file_batches/{batch_id}/files",
        mode: Passthrough,
        contract: uncontracted { body: [none] },
    },
    ListVectorStoreFiles {
        operation_id: "listVectorStoreFiles",
        method: Get,
        transport: Http,
        path: "/vector_stores/{vector_store_id}/files",
        mode: Passthrough,
        contract: {
            parameters: [
                path_parameter!("vector_store_id", "The ID of the vector store that the files belong to."),
                limit_parameter!(),
                order_parameter!(),
                after_parameter!(),
                before_parameter!(),
                query_parameter!(
                    "filter",
                    schema_fn = vector_store_file_status_filter_schema,
                    "Filter by file status. One of `in_progress`, `completed`, `failed`, `cancelled`."
                ),
            ],
            request: [none],
            response: [json ListVectorStoreFilesResponse],
            errors: [json "400", json "404", retry "429"],
        },
    },
    CreateVectorStoreFile {
        operation_id: "createVectorStoreFile",
        method: Post,
        transport: Http,
        path: "/vector_stores/{vector_store_id}/files",
        mode: Passthrough,
        contract: {
            parameters: [
                path_parameter!("vector_store_id", "The ID of the vector store for which to create a File."),
            ],
            request: [required json CreateVectorStoreFileRequest],
            response: [json VectorStoreFileObject],
            errors: [json "400", json "404", retry "409", retry "429", json "500"],
        },
    },
    GetVectorStoreFile {
        operation_id: "getVectorStoreFile",
        method: Get,
        transport: Http,
        path: "/vector_stores/{vector_store_id}/files/{file_id}",
        mode: Passthrough,
        contract: {
            parameters: [
                path_parameter!("vector_store_id", "The ID of the vector store that the file belongs to."),
                path_parameter!("file_id", "The ID of the file being retrieved."),
            ],
            request: [none],
            response: [json VectorStoreFileObject],
            errors: [json "404", retry "429", json "500"],
        },
    },
    UpdateVectorStoreFileAttributes {
        operation_id: "updateVectorStoreFileAttributes",
        method: Post,
        transport: Http,
        path: "/vector_stores/{vector_store_id}/files/{file_id}",
        mode: Passthrough,
        contract: {
            parameters: [
                path_parameter!("vector_store_id", "The ID of the vector store the file belongs to."),
                path_parameter!("file_id", "The ID of the file to update attributes."),
            ],
            request: [required json UpdateVectorStoreFileAttributesRequest],
            response: [json VectorStoreFileObject],
            errors: [json "400", json "404", retry "409", retry "429", json "500"],
        },
    },
    DeleteVectorStoreFile {
        operation_id: "deleteVectorStoreFile",
        method: Delete,
        transport: Http,
        path: "/vector_stores/{vector_store_id}/files/{file_id}",
        mode: Passthrough,
        contract: {
            parameters: [
                path_parameter!("vector_store_id", "The ID of the vector store that the file belongs to."),
                path_parameter!("file_id", "The ID of the file to delete."),
            ],
            request: [none],
            response: [json DeleteVectorStoreFileResponse],
            errors: [json "400", json "404", retry "409", retry "429", json "500"],
        },
    },
    RetrieveVectorStoreFileContent {
        operation_id: "retrieveVectorStoreFileContent",
        method: Get,
        transport: Http,
        path: "/vector_stores/{vector_store_id}/files/{file_id}/content",
        mode: Passthrough,
        contract: {
            parameters: [
                path_parameter!("vector_store_id", "The ID of the vector store."),
                path_parameter!("file_id", "The ID of the file within the vector store."),
            ],
            request: [none],
            response: [json VectorStoreFileContentResponse],
            errors: [json "400", json "404", retry "429", json "500"],
        },
    },
}

/// One matched Vector Stores route.
#[derive(Clone, Copy)]
pub(crate) struct MatchedVectorStoresRoute<'a> {
    /// Matched operation metadata.
    pub spec: &'static VectorStoresOperationSpec,
    /// Borrowed path parameters, captured by the shared matcher.
    pub(crate) params: RouteParams<'a>,
}

/// Return all Vector Stores operation specs.
#[must_use]
pub const fn operation_specs() -> &'static [VectorStoresOperationSpec] {
    OPERATION_SPECS
}

/// Match a request head to a Vector Stores operation.
///
/// Vector Stores is reached over plain HTTP only.
pub(crate) fn match_route<'a>(method: &str, path: &'a str) -> Option<MatchedVectorStoresRoute<'a>> {
    match_operation(OPERATION_SPECS, method, path, Transport::Http).map(|matched| MatchedVectorStoresRoute {
        spec: matched.spec,
        params: matched.params,
    })
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn registry_keys_and_operation_ids_are_unique() {
        let keys = OPERATION_SPECS
            .iter()
            .map(|spec| (spec.method(), spec.transport().as_str(), spec.spec_path))
            .collect::<BTreeSet<_>>();
        assert_eq!(keys.len(), OPERATION_SPECS.len(), "duplicate method/transport/path key");

        let ids = OPERATION_SPECS
            .iter()
            .map(|spec| spec.operation_id())
            .collect::<BTreeSet<_>>();
        assert_eq!(ids.len(), OPERATION_SPECS.len(), "duplicate operation ID");
    }

    #[test]
    fn every_registered_operation_resolves_from_its_own_template() {
        for spec in OPERATION_SPECS {
            let path = spec
                .runtime_path()
                .replace("{vector_store_id}", "vs_test")
                .replace("{batch_id}", "vsfb_test")
                .replace("{file_id}", "file_test");
            let matched = match_route(spec.method().as_str(), &path).unwrap();
            assert_eq!(
                matched.spec.operation,
                spec.operation,
                "{} {path} resolved to the wrong operation",
                spec.method().as_str()
            );
        }
    }

    /// Three sibling templates share the `files/{file_id}` prefix and differ
    /// only by method or by one trailing segment, which is exactly what a
    /// prefix route cannot separate.
    #[test]
    fn sibling_templates_resolve_to_distinct_operations() {
        use VectorStoresOperation as Op;

        for (method, path, expected) in [
            ("GET", "/v1/vector_stores/vs_1/files/file_1", Op::GetVectorStoreFile),
            (
                "POST",
                "/v1/vector_stores/vs_1/files/file_1",
                Op::UpdateVectorStoreFileAttributes,
            ),
            (
                "DELETE",
                "/v1/vector_stores/vs_1/files/file_1",
                Op::DeleteVectorStoreFile,
            ),
            (
                "GET",
                "/v1/vector_stores/vs_1/files/file_1/content",
                Op::RetrieveVectorStoreFileContent,
            ),
            ("GET", "/v1/vector_stores/vs_1/files", Op::ListVectorStoreFiles),
        ] {
            let matched = match_route(method, path);
            assert!(matched.is_some(), "{method} {path} should match");
            assert_eq!(matched.unwrap().spec.operation, expected, "{method} {path}");
        }
    }

    /// A prefix match would admit all of these.
    #[test]
    fn unsupported_methods_and_unknown_subresources_do_not_match() {
        for (method, path) in [
            ("PUT", "/v1/vector_stores"),
            ("DELETE", "/v1/vector_stores"),
            ("GET", "/v1/vector_stores/vs_1/unknown"),
            ("GET", "/v1/vector_stores/vs_1/files/file_1/unknown"),
            ("POST", "/v1/vector_stores/vs_1/file_batches/batch_1/files"),
            ("GET", "/v1/vector_stores/vs_1/file_batches/batch_1/cancel"),
            ("GET", "/v1/vector_stores_extra"),
            ("GET", "/v1/vector_stores/vs_1/files/file_1/content/extra"),
        ] {
            assert!(
                match_route(method, path).is_none(),
                "{method} {path} must not match a Vector Stores operation"
            );
        }
    }

    /// Runtime request-body shapes as classified before contracts existed.
    #[test]
    fn request_body_shapes_are_unchanged() {
        for spec in OPERATION_SPECS {
            let expected = match spec.operation_id() {
                "createVectorStore"
                | "modifyVectorStore"
                | "searchVectorStore"
                | "createVectorStoreFileBatch"
                | "createVectorStoreFile"
                | "updateVectorStoreFileAttributes" => RequestBody::Json { required: true },
                _ => RequestBody::None,
            };
            assert_eq!(
                spec.request_body(),
                expected,
                "runtime body shape changed for {}",
                spec.operation_id()
            );
        }
    }

    #[cfg(feature = "openai-vector-stores")]
    mod contract {
        use super::*;

        #[test]
        fn contracted_operations_do_not_own_their_contract() {
            for spec in OPERATION_SPECS.iter().filter(|spec| spec.owned_contract().is_some()) {
                assert!(
                    !spec.owns_contract(),
                    "{} is passthrough until a filter is registered and provisioned; flip it to Local together \
                     with handler-produced tests for every declared error status",
                    spec.operation_id()
                );
            }
        }

        #[test]
        fn exactly_the_file_batch_operations_are_uncontracted() {
            for spec in OPERATION_SPECS {
                assert_eq!(
                    spec.owned_contract().is_none(),
                    spec.spec_path.contains("/file_batches"),
                    "{} contract presence is wrong",
                    spec.operation_id()
                );
            }
        }

        #[test]
        fn declared_request_body_shape_matches_generated_contract() {
            for spec in OPERATION_SPECS.iter().filter(|spec| spec.owned_contract().is_some()) {
                let request = spec.owned_contract().and_then(|contract| contract.request);
                assert_eq!(
                    spec.request_body().is_present(),
                    request.is_some(),
                    "request_body shape drifted from the contract for {:?}",
                    spec.operation
                );
                if let Some(request) = request {
                    assert_eq!(spec.request_body().is_required(), request.required);
                }
            }
        }

        // Retry-After delay-seconds: RFC 9110 §10.2.3.
        #[test]
        fn retry_after_is_declared_on_429_and_409() {
            for spec in OPERATION_SPECS.iter().filter(|spec| spec.owned_contract().is_some()) {
                let contract = spec.owned_contract().unwrap();
                for response in contract
                    .responses
                    .iter()
                    .filter(|response| matches!(response.status, "429" | "409"))
                {
                    assert_eq!(
                        response.headers.iter().map(|header| header.name).collect::<Vec<_>>(),
                        ["Retry-After"],
                        "{} {} must declare Retry-After",
                        spec.operation_id(),
                        response.status
                    );
                    assert!(
                        !response.content.is_empty(),
                        "{} {} must declare the error body",
                        spec.operation_id(),
                        response.status
                    );
                }
                assert!(
                    contract.responses.iter().any(|response| response.status == "429"),
                    "{} must declare 429",
                    spec.operation_id()
                );
            }
        }
    }
}
