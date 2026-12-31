// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Three-way drift check for the Vector Stores operations.
//!
//! The registry is the runtime source of truth for Vector Stores operation
//! identity. This check compares `(method, path, operationId)` across three
//! sources and fails when any of them disagree:
//!
//! - **pinned**: the Vector Stores operations in the pinned OpenAI specification, minus the excluded `file_batches`
//!   routes;
//! - **runtime**: the registry operations that declare a contract;
//! - **generated**: the `OpenAPI` document generated from that registry.
//!
//! The excluded `file_batches` routes are routed but declare no contract. They
//! must be exactly the runtime operations without a contract, and their identity
//! must still match the pinned specification.
//!
//! Parameters, bodies, and response schemas are compared separately by
//! `cargo xtask openai-conformance` (oasdiff).

use super::{
    area::{OPENAI_REFERENCE_MANIFEST, OPENAI_REFERENCE_SPEC, VECTOR_STORES_SCOPE},
    model::{OperationScope, SpecOperation},
    registry_check::{OperationIds, compare_three_way, tally},
    spec::load_reference_source,
};

/// Only the excluded `file_batches` routes, for identity checks against the pin.
const FILE_BATCHES_SCOPE: OperationScope = OperationScope::new(
    "vector_stores_file_batches",
    "Vector Stores file batches",
    &["/vector_stores/{vector_store_id}/file_batches"],
);

/// Compare pinned, runtime, and generated Vector Stores operations.
pub(super) fn check() -> Result<String, String> {
    let reference = load_reference_source(OPENAI_REFERENCE_SPEC, Some(OPENAI_REFERENCE_MANIFEST))?;
    let mut failures = Vec::new();
    let pinned = pinned_operations(
        &reference.document.scoped_operations(VECTOR_STORES_SCOPE)?,
        &mut failures,
    );

    let specs = praxis_ai_apis::openai::vector_stores_operation_specs();
    let runtime: OperationIds = specs
        .iter()
        .filter(|spec| spec.declares_contract())
        .map(|spec| {
            (
                (spec.method().as_str().to_owned(), spec.spec_path.to_owned()),
                spec.operation_id().to_owned(),
            )
        })
        .collect();
    let generated = generated_operations()?;
    failures.extend(compare_three_way(&pinned, &runtime, &generated));

    let batch_operations = reference.document.scoped_operations(FILE_BATCHES_SCOPE)?;
    let excluded = check_excluded(specs, &batch_operations, &mut failures);

    if failures.is_empty() {
        Ok(format!(
            "vector stores registry, generated document, and pinned specification agree: {} operations checked, {excluded} excluded routes verified",
            runtime.len(),
        ))
    } else {
        Err(failures.join("\n"))
    }
}

/// Index the pinned operations by identity; operations without an `operationId` are failures.
fn pinned_operations(operations: &[SpecOperation], failures: &mut Vec<String>) -> OperationIds {
    let mut pinned = OperationIds::new();
    for operation in operations {
        let key = (operation.key.method.clone(), operation.key.path.clone());
        match &operation.operation_id {
            Some(id) => {
                pinned.insert(key, id.clone());
            },
            None => failures.push(format!("pinned operation {} {} has no operationId", key.0, key.1)),
        }
    }
    pinned
}

/// Verify the excluded routes: exactly the uncontracted runtime operations,
/// still matching the pin's identity. Returns how many were verified.
fn check_excluded(
    specs: &[praxis_ai_apis::openai::VectorStoresOperationSpec],
    batch_operations: &[SpecOperation],
    failures: &mut Vec<String>,
) -> usize {
    let excluded: Vec<_> = specs.iter().filter(|spec| !spec.declares_contract()).collect();
    for spec in &excluded {
        if VECTOR_STORES_SCOPE.matches(spec.spec_path) {
            failures.push(format!(
                "{} {} declares no contract but is inside the Vector Stores scope",
                spec.method().as_str(),
                spec.spec_path
            ));
        }
    }
    for spec in specs.iter().filter(|spec| spec.declares_contract()) {
        if FILE_BATCHES_SCOPE.matches(spec.spec_path) {
            failures.push(format!(
                "{} {} declares a contract but is under the excluded file_batches prefix",
                spec.method().as_str(),
                spec.spec_path
            ));
        }
    }
    failures.extend(tally(excluded.iter().copied(), &[], batch_operations).failures);
    check_batches_registered(&excluded, batch_operations, failures);
    excluded.len()
}

/// Every pinned `file_batches` operation must have a runtime registry entry.
fn check_batches_registered(
    excluded: &[&praxis_ai_apis::openai::VectorStoresOperationSpec],
    batch_operations: &[SpecOperation],
    failures: &mut Vec<String>,
) {
    for operation in batch_operations {
        let registered = excluded
            .iter()
            .any(|spec| spec.method().as_str() == operation.key.method && spec.spec_path == operation.key.path);
        if !registered {
            failures.push(format!(
                "{} is in the pinned file_batches routes but has no runtime registry entry",
                operation.key
            ));
        }
    }
}

/// Operation identities in the generated Vector Stores document.
fn generated_operations() -> Result<OperationIds, String> {
    #[cfg(feature = "openai-all")]
    {
        let json = praxis_ai_apis::openai::vector_stores_openapi_json()
            .map_err(|e| format!("failed to generate Vector Stores implementation OpenAPI spec: {e}"))?;
        super::registry_check::parse_operations("Vector Stores", &json)
    }
    #[cfg(not(feature = "openai-all"))]
    {
        Err(
            "Vector Stores registry check requires the experimental APIs: use cargo xtask or cargo run -p xtask --features openai-all --"
                .to_owned(),
        )
    }
}
