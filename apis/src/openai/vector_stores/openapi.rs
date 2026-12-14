// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Generated `OpenAPI` description for the Praxis-owned Vector Stores contract.

use utoipa::openapi::OpenApi;

use super::routes::operation_specs;
use crate::openai::operation;

/// Generate the Vector Stores implementation `OpenAPI` document as pretty JSON.
///
/// # Errors
///
/// Returns an error if generated schemas cannot be assembled or serialized.
pub fn implementation_openapi_json() -> Result<String, String> {
    serde_json::to_string_pretty(&implementation_openapi())
        .map_err(|error| format!("failed to serialize Vector Stores OpenAPI: {error}"))
}

/// Build the Vector Stores implementation document from the operation
/// registry and its bound runtime contract types.
///
/// Uncontracted operations (`file_batches`) are skipped by the generator.
fn implementation_openapi() -> OpenApi {
    operation::implementation_openapi(
        "Praxis AI OpenAI Vector Stores implementation",
        "0.1.0",
        "Vector stores",
        operation_specs().iter().map(|spec| &spec.definition),
    )
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::Value;

    use super::*;
    use crate::openai::operation::collect_component_references;

    /// Generated document as JSON.
    fn document() -> Value {
        serde_json::from_str(&implementation_openapi_json().unwrap()).unwrap()
    }

    /// Strings in a JSON array.
    fn strings(value: &Value) -> BTreeSet<&str> {
        value.as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect()
    }

    /// Parameter names of an operation, in order.
    fn parameter_names(operation: &Value) -> Vec<&str> {
        operation["parameters"]
            .as_array()
            .map(|p| p.iter().map(|p| p["name"].as_str().unwrap()).collect())
            .unwrap_or_default()
    }

    /// `$ref` of the JSON schema at a response status.
    fn response_ref<'a>(operation: &'a Value, status: &str) -> &'a str {
        operation["responses"][status]["content"]["application/json"]["schema"]["$ref"]
            .as_str()
            .unwrap()
    }

    #[test]
    fn every_component_reference_resolves() {
        let document = document();
        let mut references = Vec::new();
        collect_component_references(&document, &mut references);
        assert!(!references.is_empty());
        for reference in references {
            assert!(
                document.pointer(reference.strip_prefix('#').unwrap()).is_some(),
                "unresolved reference: {reference}"
            );
        }
    }

    #[test]
    fn document_shape() {
        let document = document();
        assert_eq!(document["openapi"], "3.1.0");
        assert_eq!(document["tags"].as_array().unwrap().len(), 1);
        assert_eq!(document["tags"][0]["name"], "Vector stores");
        let mut count = 0;
        for (path, item) in document["paths"].as_object().unwrap() {
            assert!(!path.contains("file_batches"), "{path}");
            for (method, operation) in item.as_object().unwrap() {
                count += 1;
                assert!(operation["responses"].get("200").is_some(), "{method} {path}");
            }
        }
        assert_eq!(count, 12);
    }

    #[test]
    fn every_operation_declares_429_with_retry_after_and_body() {
        let document = document();
        for (path, item) in document["paths"].as_object().unwrap() {
            for (method, operation) in item.as_object().unwrap() {
                let response = &operation["responses"]["429"];
                assert!(response.is_object(), "{method} {path}");
                assert!(response["headers"]["Retry-After"].is_object(), "{method} {path}");
                assert!(
                    response["content"]["application/json"]["schema"].is_object(),
                    "{method} {path}"
                );
            }
        }
    }

    #[test]
    fn list_vector_stores_operation() {
        let document = document();
        let operation = &document["paths"]["/vector_stores"]["get"];
        assert_eq!(parameter_names(operation), ["limit", "order", "after", "before"]);
        for parameter in operation["parameters"].as_array().unwrap() {
            assert_eq!(parameter["in"], "query");
            assert_eq!(parameter["required"], false);
        }
        assert_eq!(
            response_ref(operation, "200"),
            "#/components/schemas/ListVectorStoresResponse"
        );
        assert!(operation["responses"]["503"].is_object());
        assert!(operation.get("requestBody").is_none());
    }

    #[test]
    fn create_and_modify_operations() {
        let document = document();
        let create = &document["paths"]["/vector_stores"]["post"];
        assert!(create.get("parameters").is_none());
        assert_eq!(create["requestBody"]["required"], true);
        assert_eq!(
            create["requestBody"]["content"]["application/json"]["schema"]["$ref"],
            "#/components/schemas/CreateVectorStoreRequest"
        );
        assert_eq!(response_ref(create, "200"), "#/components/schemas/VectorStoreObject");

        let modify = &document["paths"]["/vector_stores/{vector_store_id}"]["post"];
        assert_eq!(parameter_names(modify), ["vector_store_id"]);
        assert_eq!(
            modify["requestBody"]["content"]["application/json"]["schema"]["$ref"],
            "#/components/schemas/UpdateVectorStoreRequest"
        );
        assert!(modify["responses"]["403"].is_object());
    }

    /// Assert path parameters and the 200 schema of each listed operation.
    fn assert_id_operations(cases: &[(&str, &str, &str)]) {
        let document = document();
        for &(path, method, schema) in cases {
            let operation = &document["paths"][path][method];
            let parameters = operation["parameters"].as_array().unwrap();
            for parameter in parameters {
                assert_eq!(parameter["in"], "path", "{method} {path}");
                assert_eq!(parameter["required"], true);
                assert_eq!(parameter["schema"]["type"], "string");
            }
            assert_eq!(parameters[0]["name"], "vector_store_id");
            assert_eq!(
                response_ref(operation, "200"),
                format!("#/components/schemas/{schema}"),
                "{method} {path}"
            );
        }
    }

    #[test]
    fn vector_store_id_operations() {
        assert_id_operations(&[
            ("/vector_stores/{vector_store_id}", "get", "VectorStoreObject"),
            (
                "/vector_stores/{vector_store_id}",
                "delete",
                "DeleteVectorStoreResponse",
            ),
            (
                "/vector_stores/{vector_store_id}/search",
                "post",
                "VectorStoreSearchResultsPage",
            ),
            (
                "/vector_stores/{vector_store_id}/files",
                "post",
                "VectorStoreFileObject",
            ),
        ]);
    }

    #[test]
    fn file_id_operations() {
        let path = "/vector_stores/{vector_store_id}/files/{file_id}";
        assert_id_operations(&[
            (path, "get", "VectorStoreFileObject"),
            (path, "post", "VectorStoreFileObject"),
            (path, "delete", "DeleteVectorStoreFileResponse"),
            (
                "/vector_stores/{vector_store_id}/files/{file_id}/content",
                "get",
                "VectorStoreFileContentResponse",
            ),
        ]);
    }

    #[test]
    fn list_vector_store_files_operation() {
        let document = document();
        let operation = &document["paths"]["/vector_stores/{vector_store_id}/files"]["get"];
        assert_eq!(
            parameter_names(operation),
            ["vector_store_id", "limit", "order", "after", "before", "filter"]
        );
        let filter = &operation["parameters"][5];
        assert_eq!(filter["in"], "query");
        assert_eq!(filter["required"], false);
        assert_eq!(
            strings(&filter["schema"]["enum"]),
            BTreeSet::from(["in_progress", "completed", "failed", "cancelled"])
        );
        assert_eq!(
            response_ref(operation, "200"),
            "#/components/schemas/ListVectorStoreFilesResponse"
        );
    }

    #[test]
    fn request_bodies_on_file_operations() {
        let document = document();
        for (path, schema) in [
            ("/vector_stores/{vector_store_id}/files", "CreateVectorStoreFileRequest"),
            (
                "/vector_stores/{vector_store_id}/files/{file_id}",
                "UpdateVectorStoreFileAttributesRequest",
            ),
            ("/vector_stores/{vector_store_id}/search", "VectorStoreSearchRequest"),
        ] {
            let body = &document["paths"][path]["post"]["requestBody"];
            assert_eq!(body["required"], true, "{path}");
            assert_eq!(
                body["content"]["application/json"]["schema"]["$ref"],
                format!("#/components/schemas/{schema}")
            );
        }
    }

    #[test]
    fn key_components() {
        let document = document();
        let schemas = document["components"]["schemas"].as_object().unwrap();
        for name in [
            "VectorStoreObject",
            "VectorStoreFileObject",
            "CreateVectorStoreRequest",
            "UpdateVectorStoreRequest",
            "ComparisonFilter",
            "CompoundFilter",
            "ErrorResponse",
        ] {
            assert!(schemas.contains_key(name), "missing component {name}");
        }
        assert!(!schemas.keys().any(|k| k.contains("Batch")));
        assert_eq!(
            strings(&schemas["VectorStoreObject"]["properties"]["object"]["enum"]),
            BTreeSet::from(["vector_store"])
        );
    }

    #[test]
    fn filter_is_recursive() {
        let document = document();
        let items = &document["components"]["schemas"]["CompoundFilter"]["properties"]["filters"]["items"];
        let refs: Vec<_> = items["oneOf"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["$ref"].as_str().unwrap())
            .collect();
        assert_eq!(
            refs,
            [
                "#/components/schemas/ComparisonFilter",
                "#/components/schemas/CompoundFilter"
            ]
        );
    }

    #[test]
    fn chunking_strategy_is_inline_one_of() {
        let document = document();
        let property =
            &document["components"]["schemas"]["CreateVectorStoreRequest"]["properties"]["chunking_strategy"];
        assert_eq!(property["oneOf"].as_array().unwrap().len(), 2);
        assert!(property.get("$ref").is_none());
    }

    #[test]
    fn update_request_fields_are_nullable() {
        let document = document();
        let properties = &document["components"]["schemas"]["UpdateVectorStoreRequest"]["properties"];
        assert_eq!(properties["name"]["type"], serde_json::json!(["string", "null"]));
        let any_of = properties["expires_after"]["anyOf"].as_array().unwrap();
        assert!(any_of.iter().any(|v| v["type"] == "null"));
    }
}
