// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! SQL schema-object inventory, for offline collision checks.
//!
//! A factory that creates SQL objects lists their names through
//! [`StoreBackendFactory::schema_objects`](crate::StoreBackendFactory::schema_objects),
//! so planners compare configurations without knowing any backend's config
//! fields or naming scheme.

use serde_json::Value;

/// One table or index a configuration would create.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchemaObject {
    /// Human description used in collision errors.
    pub kind: &'static str,
    /// Object name as written in DDL.
    pub name: String,
}

impl SchemaObject {
    /// Describe one object.
    #[must_use]
    pub fn new(kind: &'static str, name: impl Into<String>) -> Self {
        Self {
            kind,
            name: name.into(),
        }
    }
}

/// Objects the Responses/Conversations SQL schema creates.
///
/// Must stay in lockstep with the names `store-backends` `schemas::generate_ddl`
/// emits, including every per-table `created_at` index, so a configured table
/// that shadows a generated name is caught offline rather than failing later at
/// `CREATE INDEX`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "linear inventory: one entry per configured table and every generated table and index name"
)]
pub fn responses_schema_objects(responses: &str, conversations: &str, items: Option<&str>) -> Vec<SchemaObject> {
    let mut objects = vec![
        SchemaObject::new("responses_table", responses),
        SchemaObject::new(
            "responses pending-approvals table",
            format!("{responses}_pending_approvals"),
        ),
        SchemaObject::new("responses schema-version table", format!("{responses}_schema_version")),
        SchemaObject::new("responses event-log table", format!("{responses}_events")),
        SchemaObject::new("responses created_at index", format!("idx_{responses}_created_at")),
        SchemaObject::new(
            "responses event-log created_at index",
            format!("idx_{responses}_events_created_at"),
        ),
        SchemaObject::new(
            "responses pending-approvals created_at index",
            format!("idx_{responses}_pending_approvals_created_at"),
        ),
        SchemaObject::new("conversations_table", conversations),
        SchemaObject::new("conversations tenant index", format!("idx_{conversations}_tenant_id")),
        SchemaObject::new(
            "conversations created_at index",
            format!("idx_{conversations}_created_at"),
        ),
    ];
    if let Some(items) = items {
        objects.extend([
            SchemaObject::new("items_table", items),
            SchemaObject::new("items conversation index", format!("idx_{items}_conversation")),
            SchemaObject::new("items position index", format!("idx_{items}_position")),
            SchemaObject::new("items created_at index", format!("idx_{items}_created_at")),
        ]);
    }
    objects
}

/// [`responses_schema_objects`] from a flat config mapping.
///
/// `None` unless both `responses_table` and `conversations_table` are strings.
/// For factories (and test fakes) whose config is the flat Responses shape.
#[must_use]
pub fn responses_schema_objects_from_config(config: &Value) -> Option<Vec<SchemaObject>> {
    let field = |name: &str| config.get(name).and_then(Value::as_str);
    Some(responses_schema_objects(
        field("responses_table")?,
        field("conversations_table")?,
        field("items_table"),
    ))
}
