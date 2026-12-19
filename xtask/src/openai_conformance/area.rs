// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

use super::model::{ContractException, CoverageMode, OperationScope, RuntimeVerificationCheck, SupportedOperation};

/// Vendored OpenAI `OpenAPI` reference used by default.
pub(super) const OPENAI_REFERENCE_SPEC: &str = "docs/conformance/specs/openai-openapi.yaml";
/// Provenance pin for the vendored complete OpenAI reference.
pub(super) const OPENAI_REFERENCE_MANIFEST: &str = "docs/conformance/specs/openai-openapi-source.json";

/// Vendored Anthropic `OpenAPI` reference.
pub(super) const ANTHROPIC_REFERENCE_SPEC: &str = "docs/conformance/specs/anthropic-spec.json";
/// Provenance pin for the vendored Anthropic reference.
pub(super) const ANTHROPIC_REFERENCE_MANIFEST: &str = "docs/conformance/specs/anthropic-spec-source.json";

/// Conversations operations selected from the full OpenAI reference.
pub(super) const CONVERSATIONS_SCOPE: OperationScope =
    OperationScope::new("conversations", "Conversations", &["/conversations"]).without_inherited_security();

/// Responses operations selected from the full OpenAI reference.
pub(super) const RESPONSES_SCOPE: OperationScope =
    OperationScope::new("responses", "Responses", &["/responses"]).without_inherited_security();

/// Files operations selected from the full OpenAI reference.
///
/// Inherited security is excluded: the generated Files document declares none
/// because authentication is deployment-owned, as for Conversations.
pub(super) const FILES_SCOPE: OperationScope =
    OperationScope::new("files", "Files", &["/files"]).without_inherited_security();

/// Vector Stores operations selected from the full OpenAI reference.
///
/// `file_batches` is out of scope: it is routed but declares no contract.
/// Inherited security is excluded, as for Files.
pub(super) const VECTOR_STORES_SCOPE: OperationScope =
    OperationScope::new("vector_stores", "Vector Stores", &["/vector_stores"])
        .excluding(&["/vector_stores/{vector_store_id}/file_batches"])
        .without_inherited_security();

/// Runtime checks executed while generating the Conversations conformance report.
const CONVERSATIONS_RUNTIME_CHECKS: &[RuntimeVerificationCheck] = &[
    RuntimeVerificationCheck {
        kind: "storage_error_rollback",
        evidence: "openai::conversations::tests::conformance_conversations_storage_errors_roll_back_mutations",
        success_sentinel: "PRAXIS_CONFORMANCE_OK conversations storage_error_rollback",
    },
    RuntimeVerificationCheck {
        kind: "error_response_contract",
        evidence: "openai::conversations::tests::conformance_conversations_declared_errors_match_pinned_contract_and_preserve_owners",
        success_sentinel: "PRAXIS_CONFORMANCE_OK conversations error_response_contract",
    },
    RuntimeVerificationCheck {
        kind: "rate_limit_response_contract",
        evidence: "openai::conversations::tests::conformance_conversations_rate_limit_rejects_every_operation_before_store_access",
        success_sentinel: "PRAXIS_CONFORMANCE_OK conversations rate_limit_response_contract",
    },
    RuntimeVerificationCheck {
        kind: "route_dispatch",
        evidence: "openai::conversations::tests::conformance_conversations_routes_match_runtime_registry",
        success_sentinel: "PRAXIS_CONFORMANCE_OK conversations route_dispatch",
    },
    RuntimeVerificationCheck {
        kind: "success_response_contract",
        evidence: "openai::conversations::tests::conformance_conversations_success_payloads_match_generated_response_schemas",
        success_sentinel: "PRAXIS_CONFORMANCE_OK conversations success_response_contract",
    },
    RuntimeVerificationCheck {
        kind: "schema_check_sensitivity",
        evidence: "openai::conversations::tests::conformance_conversations_generated_schema_check_rejects_wrong_discriminator",
        success_sentinel: "PRAXIS_CONFORMANCE_OK conversations schema_check_sensitivity",
    },
    RuntimeVerificationCheck {
        kind: "request_item_contract",
        evidence: "openai::conversations::tests::conformance_conversations_item_requests_reject_unknown_and_malformed_contracts",
        success_sentinel: "PRAXIS_CONFORMANCE_OK conversations request_item_contract",
    },
];

/// Runtime checks executed while generating the Responses conformance report.
const RESPONSES_RUNTIME_CHECKS: &[RuntimeVerificationCheck] = &[
    RuntimeVerificationCheck {
        kind: "route_dispatch",
        evidence: "openai::responses::tests::conformance_responses_routes_match_runtime_registry",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses route_dispatch",
    },
    RuntimeVerificationCheck {
        kind: "success_response_contract",
        evidence: "openai::responses::tests::conformance_responses_success_payloads_match_generated_response_schemas",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses success_response_contract",
    },
    RuntimeVerificationCheck {
        kind: "sse_lifecycle_contract",
        evidence: "openai::responses::tests::conformance_responses_sse_lifecycle_events_match_schemas",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses sse_lifecycle_contract",
    },
    RuntimeVerificationCheck {
        kind: "schema_check_sensitivity",
        evidence: "openai::responses::tests::conformance_responses_generated_schema_check_rejects_incomplete_payloads",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses schema_check_sensitivity",
    },
    RuntimeVerificationCheck {
        kind: "persistence_default",
        evidence: "openai::responses::store::tests::conformance_responses_on_request_body_arms_persistence_for_persisted_response",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses persistence_default",
    },
    RuntimeVerificationCheck {
        kind: "persistence_opt_out",
        evidence: "openai::responses::store::tests::conformance_responses_on_request_body_does_not_arm_persistence_when_store_false",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses persistence_opt_out",
    },
    RuntimeVerificationCheck {
        kind: "persistence_buffered",
        evidence: "openai::responses::store::tests::conformance_responses_on_response_body_persists_valid_response",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses persistence_buffered",
    },
    RuntimeVerificationCheck {
        kind: "persistence_streamed",
        evidence: "openai::responses::store::tests::conformance_responses_on_response_body_persists_streaming_response_at_eos",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses persistence_streamed",
    },
    RuntimeVerificationCheck {
        kind: "lifecycle_retrieve",
        evidence: "openai::responses::store::tests::conformance_responses_get_response_returns_200_when_found",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses lifecycle_retrieve",
    },
    RuntimeVerificationCheck {
        kind: "lifecycle_missing",
        evidence: "openai::responses::store::tests::conformance_responses_get_response_returns_404_when_not_found",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses lifecycle_missing",
    },
    RuntimeVerificationCheck {
        kind: "lifecycle_owner_isolation",
        evidence: "openai::responses::store::tests::conformance_responses_response_endpoints_hide_same_tenant_cross_owner_resources",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses lifecycle_owner_isolation",
    },
    RuntimeVerificationCheck {
        kind: "lifecycle_input_items",
        evidence: "openai::responses::store::tests::conformance_responses_get_input_items_with_cursor",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses lifecycle_input_items",
    },
    RuntimeVerificationCheck {
        kind: "lifecycle_delete",
        evidence: "openai::responses::store::tests::conformance_responses_delete_existing_response_returns_200",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses lifecycle_delete",
    },
    RuntimeVerificationCheck {
        kind: "lifecycle_replay",
        evidence: "openai::responses::store::tests::conformance_responses_replay_returns_events_in_order_ending_with_terminal",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses lifecycle_replay",
    },
    RuntimeVerificationCheck {
        kind: "lifecycle_replay_cursor",
        evidence: "openai::responses::store::tests::conformance_responses_replay_starting_after_skips_earlier_events",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses lifecycle_replay_cursor",
    },
    RuntimeVerificationCheck {
        kind: "lifecycle_replay_owner",
        evidence: "openai::responses::store::tests::conformance_responses_replay_cross_owner_returns_404",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses lifecycle_replay_owner",
    },
    RuntimeVerificationCheck {
        kind: "rehydration_previous_response",
        evidence: "openai::responses::rehydrate::tests::conformance_responses_validates_previous_response_and_sets_metadata",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses rehydration_previous_response",
    },
    RuntimeVerificationCheck {
        kind: "rehydration_conversation",
        evidence: "openai::responses::rehydrate::tests::conformance_responses_rehydrates_from_conversation_string_id",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses rehydration_conversation",
    },
    RuntimeVerificationCheck {
        kind: "rehydration_conversation_object",
        evidence: "openai::responses::rehydrate::tests::conformance_responses_rehydrates_from_conversation_object_form",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses rehydration_conversation_object",
    },
    RuntimeVerificationCheck {
        kind: "rehydration_missing",
        evidence: "openai::responses::rehydrate::tests::conformance_responses_rejects_when_previous_response_not_found",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses rehydration_missing",
    },
    RuntimeVerificationCheck {
        kind: "rehydration_incomplete",
        evidence: "openai::responses::rehydrate::tests::conformance_responses_rejects_when_status_not_completed",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses rehydration_incomplete",
    },
    RuntimeVerificationCheck {
        kind: "rehydration_owner_isolation",
        evidence: "openai::responses::rehydrate::tests::conformance_responses_body_first_previous_response_lookup_is_exact_owner_scoped",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses rehydration_owner_isolation",
    },
    RuntimeVerificationCheck {
        kind: "rehydration_restore_json",
        evidence: "openai::responses::rehydrate::tests::conformance_responses_restores_previous_response_id_into_response_body",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses rehydration_restore_json",
    },
    RuntimeVerificationCheck {
        kind: "rehydration_restore_sse",
        evidence: "openai::responses::rehydrate::tests::conformance_responses_restores_streaming_across_chunk_boundary",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses rehydration_restore_sse",
    },
    RuntimeVerificationCheck {
        kind: "persistence_pipeline",
        evidence: "openai::responses::store::tests::conformance_responses_pipeline_persists_after_format_request_body_classification",
        success_sentinel: "PRAXIS_CONFORMANCE_OK responses persistence_pipeline",
    },
];

/// Runtime checks executed while generating the Files conformance report.
const FILES_RUNTIME_CHECKS: &[RuntimeVerificationCheck] = &[
    RuntimeVerificationCheck {
        kind: "route_dispatch",
        evidence: "openai::files::tests::conformance_files_routes_match_runtime_registry",
        success_sentinel: "PRAXIS_CONFORMANCE_OK files route_dispatch",
    },
    RuntimeVerificationCheck {
        kind: "success_response_contract",
        evidence: "openai::files::tests::conformance_files_success_payloads_match_generated_response_schemas",
        success_sentinel: "PRAXIS_CONFORMANCE_OK files success_response_contract",
    },
    RuntimeVerificationCheck {
        kind: "schema_check_sensitivity",
        evidence: "openai::files::tests::conformance_files_generated_schema_check_rejects_invalid_payload",
        success_sentinel: "PRAXIS_CONFORMANCE_OK files schema_check_sensitivity",
    },
    RuntimeVerificationCheck {
        kind: "error_response_contract",
        evidence: "openai::files::tests::conformance_files_error_responses_match_pinned_contract",
        success_sentinel: "PRAXIS_CONFORMANCE_OK files error_response_contract",
    },
];

/// Evidence-backed discrepancies for Files operations.
///
/// Two kinds, each on every operation returning `OpenAIFile` that oasdiff
/// reports: `evals` added to `OpenAIFile.purpose`, and an explicit
/// `type: object` the pinned schema leaves implicit.
const FILES_CONTRACT_EXCEPTIONS: &[ContractException] = &[
    files_purpose_exception(
        "GET",
        "/files",
        "responses.200.content.application/json.schema.properties.data.items.properties.purpose.enum.added",
    ),
    files_purpose_exception(
        "GET",
        "/files/{file_id}",
        "responses.200.content.application/json.schema.properties.purpose.enum.added",
    ),
    files_purpose_exception(
        "POST",
        "/files",
        "responses.200.content.application/json.schema.properties.purpose.enum.added",
    ),
    files_object_type_exception(
        "GET",
        "/files",
        "responses.200.content.application/json.schema.properties.data.items.type.added",
    ),
    files_object_type_exception(
        "GET",
        "/files/{file_id}",
        "responses.200.content.application/json.schema.type.added",
    ),
    files_object_type_exception(
        "POST",
        "/files",
        "responses.200.content.application/json.schema.type.added",
    ),
];

/// Declare one `OpenAIFile.purpose` exception.
const fn files_purpose_exception(method: &'static str, path: &'static str, detail: &'static str) -> ContractException {
    ContractException {
        kind: super::model::ContractDriftKind::Response,
        method: Some(method),
        path: Some(path),
        detail,
        rationale: "the pinned CreateFileRequest.purpose enum accepts evals as an upload purpose, so a round-tripped file can report it, while the pinned OpenAIFile.purpose enum omits it",
        evidence: "docs/conformance/specs/openai-openapi.yaml: CreateFileRequest.purpose enum includes evals; OpenAIFile.purpose enum omits it",
    }
}

/// Declare one `OpenAIFile` explicit object-type exception.
const fn files_object_type_exception(
    method: &'static str,
    path: &'static str,
    detail: &'static str,
) -> ContractException {
    ContractException {
        kind: super::model::ContractDriftKind::Response,
        method: Some(method),
        path: Some(path),
        detail,
        rationale: "the generated OpenAIFile schema states `type: object`, which the pinned schema leaves implicit; its properties already make it an object",
        evidence: "praxis-ai-apis/openai/files/contracts.rs: OpenAiFile derived schema",
    }
}

/// Runtime checks executed while generating the Vector Stores conformance report.
const VECTOR_STORES_RUNTIME_CHECKS: &[RuntimeVerificationCheck] = &[
    RuntimeVerificationCheck {
        kind: "route_dispatch",
        evidence: "openai::vector_stores::tests::conformance_vector_stores_routes_match_runtime_registry",
        success_sentinel: "PRAXIS_CONFORMANCE_OK vector_stores route_dispatch",
    },
    RuntimeVerificationCheck {
        kind: "success_response_contract",
        evidence: "openai::vector_stores::tests::conformance_vector_stores_success_payloads_match_generated_response_schemas",
        success_sentinel: "PRAXIS_CONFORMANCE_OK vector_stores success_response_contract",
    },
    RuntimeVerificationCheck {
        kind: "schema_check_sensitivity",
        evidence: "openai::vector_stores::tests::conformance_vector_stores_generated_schema_check_rejects_invalid_payload",
        success_sentinel: "PRAXIS_CONFORMANCE_OK vector_stores schema_check_sensitivity",
    },
    RuntimeVerificationCheck {
        kind: "error_response_contract",
        evidence: "openai::vector_stores::tests::conformance_vector_stores_error_responses_match_pinned_contract",
        success_sentinel: "PRAXIS_CONFORMANCE_OK vector_stores error_response_contract",
    },
];

/// Evidence-backed discrepancies for Vector Stores operations.
const VECTOR_STORES_CONTRACT_EXCEPTIONS: &[ContractException] = &[
    vector_store_description_exception(
        "GET",
        "/vector_stores",
        "responses.200.content.application/json.schema.properties.data.items.properties.added",
    ),
    vector_store_description_exception(
        "POST",
        "/vector_stores",
        "responses.200.content.application/json.schema.properties.added",
    ),
    vector_store_description_exception(
        "GET",
        "/vector_stores/{vector_store_id}",
        "responses.200.content.application/json.schema.properties.added",
    ),
    vector_store_description_exception(
        "POST",
        "/vector_stores/{vector_store_id}",
        "responses.200.content.application/json.schema.properties.added",
    ),
    ContractException {
        kind: super::model::ContractDriftKind::Request,
        method: Some("POST"),
        path: Some("/vector_stores/{vector_store_id}"),
        detail: "requestBody.content.application/json.schema.properties.expires_after.allOf.deleted",
        rationale: "intentional correction: the pin is already OpenAPI 3.1, where `allOf: [$ref, {nullable: true}]` ignores `nullable` and still requires an object, so null is rejected; the generated `anyOf: [$ref, {type: null}]` accepts null so a client can clear the expiration policy",
        evidence: "docs/conformance/specs/openai-openapi.yaml: UpdateVectorStoreRequest.expires_after is `allOf: [$ref VectorStoreExpirationAfter, {nullable: true}]`",
    },
    ContractException {
        kind: super::model::ContractDriftKind::Request,
        method: Some("POST"),
        path: Some("/vector_stores/{vector_store_id}"),
        detail: "requestBody.content.application/json.schema.properties.expires_after.anyOf.added",
        rationale: "intentional correction: the pin is already OpenAPI 3.1, where `allOf: [$ref, {nullable: true}]` ignores `nullable` and still requires an object, so null is rejected; the generated `anyOf: [$ref, {type: null}]` accepts null so a client can clear the expiration policy",
        evidence: "docs/conformance/specs/openai-openapi.yaml: UpdateVectorStoreRequest.expires_after is `allOf: [$ref VectorStoreExpirationAfter, {nullable: true}]`",
    },
    ContractException {
        kind: super::model::ContractDriftKind::Request,
        method: Some("POST"),
        path: Some("/vector_stores/{vector_store_id}/search"),
        detail: "requestBody.content.application/json.schema.properties.query.oneOf.modified",
        rationale: "the pin puts the array keyword `minItems: 1` on a string schema; Praxis reproduces it, but utoipa always serializes the array default `items: {}` beside it, which the pin omits",
        evidence: "docs/conformance/specs/openai-openapi.yaml: VectorStoreSearchRequest.query oneOf array branch declares `items: {type: string, minItems: 1}`",
    },
    ContractException {
        kind: super::model::ContractDriftKind::Response,
        method: Some("POST"),
        path: Some("/vector_stores/{vector_store_id}/search"),
        detail: "responses.200.content.application/json.schema.properties.search_query.items.items.schemaAdded",
        rationale: "the pin puts the array keyword `minItems: 1` on a string schema; Praxis reproduces it, but utoipa always serializes the array default `items: {}` beside it, which the pin omits",
        evidence: "docs/conformance/specs/openai-openapi.yaml: VectorStoreSearchResultsPage.search_query items declare `type: string, minItems: 1`",
    },
];

/// The store response conformance test checks that `description` is the only added property.
const fn vector_store_description_exception(
    method: &'static str,
    path: &'static str,
    detail: &'static str,
) -> ContractException {
    ContractException {
        kind: super::model::ContractDriftKind::Response,
        method: Some(method),
        path: Some(path),
        detail,
        rationale: "The pinned VectorStoreObject schema omits description. Praxis declares it as an optional string on the shared response object to match the upstream examples.",
        evidence: "docs/conformance/specs/openai-openapi.yaml includes description in CreateVectorStoreRequest and in the listVectorStores, createVectorStore and modifyVectorStore response examples.",
    }
}

/// Evidence-backed discrepancies for Responses operations.
const RESPONSES_CONTRACT_EXCEPTIONS: &[ContractException] = &[
    ContractException {
        kind: super::model::ContractDriftKind::Request,
        method: Some("POST"),
        path: Some("/responses"),
        detail: "requestBody.content.application/json.schema.allOf.deleted",
        rationale: "Praxis defines CreateResponseRequest directly rather than inheriting allOf branches",
        evidence: "praxis-ai-apis/openai/responses/contracts.rs: CreateResponseRequest schema",
    },
    ContractException {
        kind: super::model::ContractDriftKind::Request,
        method: Some("POST"),
        path: Some("/responses"),
        detail: "requestBody.content.application/json.schema.properties.added",
        rationale: "Praxis defines CreateResponseRequest properties directly rather than inheriting allOf branches",
        evidence: "praxis-ai-apis/openai/responses/contracts.rs: CreateResponseRequest properties",
    },
    ContractException {
        kind: super::model::ContractDriftKind::Request,
        method: Some("POST"),
        path: Some("/responses"),
        detail: "requestBody.content.application/json.schema.type.added",
        rationale: "Praxis explicitly marks CreateResponseRequest as object type",
        evidence: "praxis-ai-apis/openai/responses/contracts.rs: CreateResponseRequest type",
    },
    ContractException {
        kind: super::model::ContractDriftKind::Response,
        method: Some("POST"),
        path: Some("/responses"),
        detail: "responses.200.content.application/json.schema.allOf.deleted",
        rationale: "Praxis defines ResponseResource directly rather than inheriting allOf branches",
        evidence: "praxis-ai-apis/openai/responses/contracts.rs: ResponseResource schema",
    },
    ContractException {
        kind: super::model::ContractDriftKind::Response,
        method: Some("POST"),
        path: Some("/responses"),
        detail: "responses.200.content.application/json.schema.properties.added",
        rationale: "Praxis defines ResponseResource properties directly rather than inheriting allOf branches",
        evidence: "praxis-ai-apis/openai/responses/contracts.rs: ResponseResource properties",
    },
    ContractException {
        kind: super::model::ContractDriftKind::Response,
        method: Some("POST"),
        path: Some("/responses"),
        detail: "responses.200.content.application/json.schema.required.added",
        rationale: "Praxis explicitly marks required properties on ResponseResource",
        evidence: "praxis-ai-apis/openai/responses/contracts.rs: ResponseResource required fields",
    },
    ContractException {
        kind: super::model::ContractDriftKind::Response,
        method: Some("POST"),
        path: Some("/responses"),
        detail: "responses.200.content.application/json.schema.type.added",
        rationale: "Praxis explicitly marks ResponseResource as object type",
        evidence: "praxis-ai-apis/openai/responses/contracts.rs: ResponseResource type",
    },
    ContractException {
        kind: super::model::ContractDriftKind::Response,
        method: Some("POST"),
        path: Some("/responses"),
        detail: "responses.200.content.deleted",
        rationale: "Praxis registers application/json for transformed responses and omits text/event-stream from the OpenAPI 200 response schema",
        evidence: "praxis-ai-apis/openai/responses/routes/mod.rs: CreateResponse response spec",
    },
];

/// Evidence-backed discrepancies where the pinned upstream schema is incomplete
/// and the implementation follows the verified live OpenAI behavior instead.
///
/// Response metadata keeps Praxis's metadata-key constraint, which the
/// upstream response map does not spell out. The update request entries
/// record the required body and non-null metadata verified against the live
/// endpoint, which the upstream request schema still permits.
const CONVERSATIONS_CONTRACT_EXCEPTIONS: &[ContractException] = &[
    response_metadata_keys_exception("POST", "/conversations"),
    response_metadata_keys_exception("GET", "/conversations/{conversation_id}"),
    response_metadata_keys_exception("POST", "/conversations/{conversation_id}"),
    response_metadata_keys_exception("DELETE", "/conversations/{conversation_id}/items/{item_id}"),
    update_body_required_exception("requestBody.required.from"),
    update_body_required_exception("requestBody.required.to"),
    update_metadata_request_exception("requestBody.content.application/json.schema.properties.metadata.anyOf.deleted"),
    update_metadata_request_exception("requestBody.content.application/json.schema.properties.metadata.type.added"),
    update_metadata_request_exception(
        "requestBody.content.application/json.schema.properties.metadata.additionalProperties.schemaAdded",
    ),
    update_metadata_request_exception(
        "requestBody.content.application/json.schema.properties.metadata.propertyNames.schemaAdded",
    ),
    update_metadata_request_exception(
        "requestBody.content.application/json.schema.properties.metadata.listOfTypes.deleted",
    ),
];

/// Keep the implementation's metadata-key limit while the upstream response
/// schema documents a string map without its key constraint.
const fn response_metadata_keys_exception(method: &'static str, path: &'static str) -> ContractException {
    ContractException {
        kind: super::model::ContractDriftKind::Response,
        method: Some(method),
        path: Some(path),
        detail: "responses.200.content.application/json.schema.properties.metadata.propertyNames.schemaAdded",
        rationale: "Praxis constrains response metadata keys, while the upstream response map omits the key constraint",
        evidence: "api.openai.com probe on 2026-07-27: populated metadata round-tripped as a string map; OpenAI metadata limits remain documented in the request schema",
    }
}

/// One conformance area checked by `cargo xtask openai-conformance`.
pub(super) struct ApiArea {
    /// Operation scope loaded from the reference spec.
    pub(super) scope: OperationScope,

    /// Stable label for the generated implementation spec.
    pub(super) implementation_source: &'static str,

    /// Generate the implementation `OpenAPI` document for this area.
    pub(super) implementation_spec: fn() -> Result<String, String>,

    /// Return operations implemented locally for this area.
    pub(super) supported_operations: fn() -> Vec<SupportedOperation>,

    /// Focused test command run by the conformance task.
    pub(super) runtime_test_command: &'static str,

    /// Arguments passed to Cargo for the focused runtime checks.
    pub(super) runtime_test_args: &'static [&'static str],

    /// Runtime checks selected by the focused command.
    pub(super) runtime_checks: &'static [RuntimeVerificationCheck],

    /// Evidence-backed differences in the pinned upstream contract.
    pub(super) contract_exceptions: &'static [ContractException],
}

/// Declare one live-verified `updateConversation` required-body exception.
///
/// The pinned upstream omits `requestBody.required`, but the live endpoint
/// rejects an absent update body, so the implementation marks the body required.
const fn update_body_required_exception(detail: &'static str) -> ContractException {
    ContractException {
        kind: super::model::ContractDriftKind::Request,
        method: Some("POST"),
        path: Some("/conversations/{conversation_id}"),
        detail,
        rationale: "OpenAI's live update endpoint requires the request body, while the pinned upstream omits requestBody.required",
        evidence: "api.openai.com probe on 2026-07-27: update with no body or {} returned 400 missing_required_parameter for metadata",
    }
}

/// Declare one live-verified `updateConversation` metadata request exception.
///
/// The pinned upstream `Metadata` schema is nullable, but the live update
/// endpoint rejects null metadata, so the implementation emits a non-null
/// string-map object that matches the verified runtime contract.
const fn update_metadata_request_exception(detail: &'static str) -> ContractException {
    ContractException {
        kind: super::model::ContractDriftKind::Request,
        method: Some("POST"),
        path: Some("/conversations/{conversation_id}"),
        detail,
        rationale: "OpenAI's live update endpoint rejects null metadata, while the pinned upstream Metadata schema is nullable",
        evidence: "api.openai.com probe on 2026-07-27: update with null metadata returned 400 invalid_type, update with object metadata returned 200",
    }
}

/// Areas included in the current OpenAI conformance suite.
pub(super) const CONFORMANCE_AREAS: &[ApiArea] = &[
    ApiArea {
        scope: CONVERSATIONS_SCOPE,
        implementation_source: "generated:praxis-ai-apis/openai/conversations",
        implementation_spec: conversations_implementation_spec,
        supported_operations: conversations_supported_operations,
        runtime_test_command: "cargo test -p praxis-ai-apis --no-default-features --features openai-conversations,store-all --lib conformance_conversations_ -- --show-output",
        runtime_test_args: &[
            "test",
            "-p",
            "praxis-ai-apis",
            "--no-default-features",
            "--features",
            "openai-conversations,store-all",
            "--lib",
            "conformance_conversations_",
            "--",
            "--show-output",
        ],
        runtime_checks: CONVERSATIONS_RUNTIME_CHECKS,
        contract_exceptions: CONVERSATIONS_CONTRACT_EXCEPTIONS,
    },
    ApiArea {
        scope: RESPONSES_SCOPE,
        implementation_source: "generated:praxis-ai-apis/openai/responses",
        implementation_spec: responses_implementation_spec,
        supported_operations: responses_supported_operations,
        runtime_test_command: "cargo test -p praxis-ai-apis --no-default-features --features openai-responses,store-all --lib conformance_responses_ -- --show-output",
        runtime_test_args: &[
            "test",
            "-p",
            "praxis-ai-apis",
            "--no-default-features",
            "--features",
            "openai-responses,store-all",
            "--lib",
            "conformance_responses_",
            "--",
            "--show-output",
        ],
        runtime_checks: RESPONSES_RUNTIME_CHECKS,
        contract_exceptions: RESPONSES_CONTRACT_EXCEPTIONS,
    },
    ApiArea {
        scope: FILES_SCOPE,
        implementation_source: "generated:praxis-ai-apis/openai/files",
        implementation_spec: files_implementation_spec,
        supported_operations: files_supported_operations,
        runtime_test_command: "cargo test -p praxis-ai-apis --no-default-features --features openai-files --lib conformance_files_ -- --show-output",
        runtime_test_args: &[
            "test",
            "-p",
            "praxis-ai-apis",
            "--no-default-features",
            "--features",
            "openai-files",
            "--lib",
            "conformance_files_",
            "--",
            "--show-output",
        ],
        runtime_checks: FILES_RUNTIME_CHECKS,
        contract_exceptions: FILES_CONTRACT_EXCEPTIONS,
    },
    ApiArea {
        scope: VECTOR_STORES_SCOPE,
        implementation_source: "generated:praxis-ai-apis/openai/vector_stores",
        implementation_spec: vector_stores_implementation_spec,
        supported_operations: vector_stores_supported_operations,
        runtime_test_command: "cargo test -p praxis-ai-apis --no-default-features --features openai-vector-stores --lib conformance_vector_stores_ -- --show-output",
        runtime_test_args: &[
            "test",
            "-p",
            "praxis-ai-apis",
            "--no-default-features",
            "--features",
            "openai-vector-stores",
            "--lib",
            "conformance_vector_stores_",
            "--",
            "--show-output",
        ],
        runtime_checks: VECTOR_STORES_RUNTIME_CHECKS,
        contract_exceptions: VECTOR_STORES_CONTRACT_EXCEPTIONS,
    },
];

/// Generate the Conversations implementation spec from crate code.
fn conversations_implementation_spec() -> Result<String, String> {
    #[cfg(feature = "openai-all")]
    {
        praxis_ai_apis::openai::conversations_openapi_json()
            .map_err(|e| format!("failed to generate Conversations implementation OpenAPI spec: {e}"))
    }
    #[cfg(not(feature = "openai-all"))]
    {
        Err(
            "Conversations conformance requires the experimental APIs: use cargo xtask or cargo run -p xtask --features openai-all --"
                .to_owned(),
        )
    }
}

/// Return Conversations operations from the runtime route table.
fn conversations_supported_operations() -> Vec<SupportedOperation> {
    praxis_ai_apis::openai::conversations_operation_specs()
        .iter()
        .map(|spec| SupportedOperation {
            method: spec.method().as_str().to_owned(),
            path: spec.spec_path.to_owned(),
            area: "Conversations".to_owned(),
            mode: coverage_mode(spec.mode()),
            evidence: format!(
                "praxis_ai_apis::openai::conversations_operation_specs::{:?}",
                spec.operation
            ),
            contract_declared: spec.declares_contract(),
        })
        .collect()
}

/// Generate the Files implementation spec from crate code.
fn files_implementation_spec() -> Result<String, String> {
    #[cfg(feature = "openai-all")]
    {
        praxis_ai_apis::openai::files_openapi_json()
            .map_err(|e| format!("failed to generate Files implementation OpenAPI spec: {e}"))
    }
    #[cfg(not(feature = "openai-all"))]
    {
        Err(
            "Files conformance requires the experimental APIs: use cargo xtask or cargo run -p xtask --features openai-all --"
                .to_owned(),
        )
    }
}

/// Return Files operations from the runtime route table.
fn files_supported_operations() -> Vec<SupportedOperation> {
    praxis_ai_apis::openai::files_operation_specs()
        .iter()
        .map(|spec| SupportedOperation {
            method: spec.method().as_str().to_owned(),
            path: spec.spec_path.to_owned(),
            area: "Files".to_owned(),
            mode: coverage_mode(spec.mode()),
            evidence: format!("praxis_ai_apis::openai::files_operation_specs::{:?}", spec.operation),
            contract_declared: spec.declares_contract(),
        })
        .collect()
}

/// Generate the Vector Stores implementation spec from crate code.
fn vector_stores_implementation_spec() -> Result<String, String> {
    #[cfg(feature = "openai-all")]
    {
        praxis_ai_apis::openai::vector_stores_openapi_json()
            .map_err(|e| format!("failed to generate Vector Stores implementation OpenAPI spec: {e}"))
    }
    #[cfg(not(feature = "openai-all"))]
    {
        Err(
            "Vector Stores conformance requires the experimental APIs: use cargo xtask or cargo run -p xtask --features openai-all --"
                .to_owned(),
        )
    }
}

/// Return the contracted Vector Stores operations from the runtime route table.
///
/// Uncontracted routes (`file_batches`) are out of the pinned scope and not claimed.
fn vector_stores_supported_operations() -> Vec<SupportedOperation> {
    praxis_ai_apis::openai::vector_stores_operation_specs()
        .iter()
        .filter(|spec| VECTOR_STORES_SCOPE.matches(spec.spec_path))
        .map(|spec| SupportedOperation {
            method: spec.method().as_str().to_owned(),
            path: spec.spec_path.to_owned(),
            area: "Vector Stores".to_owned(),
            mode: coverage_mode(spec.mode()),
            evidence: format!(
                "praxis_ai_apis::openai::vector_stores_operation_specs::{:?}",
                spec.operation
            ),
            contract_declared: spec.declares_contract(),
        })
        .collect()
}

/// Generate the Responses implementation spec from crate code.
fn responses_implementation_spec() -> Result<String, String> {
    #[cfg(feature = "openai-all")]
    {
        praxis_ai_apis::openai::responses_openapi_json()
            .map_err(|e| format!("failed to generate Responses implementation OpenAPI spec: {e}"))
    }
    #[cfg(not(feature = "openai-all"))]
    {
        Err(
            "Responses conformance requires the experimental APIs: use cargo xtask or cargo run -p xtask --features openai-all --"
                .to_owned(),
        )
    }
}

/// Return Responses operations from the runtime route table.
fn responses_supported_operations() -> Vec<SupportedOperation> {
    praxis_ai_apis::openai::responses_operation_specs()
        .iter()
        .filter(|spec| {
            !praxis_ai_apis::openai::RESPONSES_PROTOCOL_EXTENSION_OPERATION_IDS.contains(&spec.operation_id())
        })
        .map(|spec| SupportedOperation {
            method: spec.method().as_str().to_owned(),
            path: spec.spec_path.to_owned(),
            area: "Responses".to_owned(),
            mode: coverage_mode(spec.mode()),
            evidence: format!(
                "praxis_ai_apis::openai::responses_operation_specs::{:?}",
                spec.operation
            ),
            contract_declared: spec.declares_contract(),
        })
        .collect()
}

/// Convert shared runtime handling metadata into the report model.
const fn coverage_mode(mode: praxis_ai_apis::operation::HandlingMode) -> CoverageMode {
    match mode {
        praxis_ai_apis::operation::HandlingMode::Passthrough => CoverageMode::Passthrough,
        praxis_ai_apis::operation::HandlingMode::Inspect => CoverageMode::Inspect,
        praxis_ai_apis::operation::HandlingMode::Transform => CoverageMode::Transform,
        praxis_ai_apis::operation::HandlingMode::Local => CoverageMode::Local,
    }
}
