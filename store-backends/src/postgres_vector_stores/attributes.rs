// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Shared `jsonb` bindings and validation for attachment attributes and search filters.

use praxis_ai_store::vector_stores::{AttributeFilter, AttributeValue, Attributes, CatalogError, MembershipValue};
use sqlx::{Row as _, postgres::PgRow, types::Json};

use super::{Result, valid_text};

/// Stored scalars and comparison operands share the same constraints. Our
/// `i64`, `u64` and finite `f64` values all fit in `numeric`.
fn valid_pair(key: &str, value: &AttributeValue) -> bool {
    valid_text(key)
        && match value {
            AttributeValue::Text(text) => valid_text(text),
            AttributeValue::Number(_) | AttributeValue::Boolean(_) => true,
        }
}

/// Validate before admission or replacement and bind absent maps as SQL NULL, not JSON null.
pub(super) fn encode(value: Option<&Attributes>) -> Result<Option<Json<&Attributes>>> {
    if value.is_some_and(|attrs| attrs.iter().any(|(key, value)| !valid_pair(key, value))) {
        return Err(CatalogError::InvalidAttributes.into());
    }
    Ok(value.map(Json))
}

/// Preserve the distinction between SQL NULL and `{}` on reads and search hits.
pub(super) fn decode(row: &PgRow) -> Result<Option<Attributes>> {
    Ok(row
        .try_get::<Option<Json<Attributes>>, _>("attributes")?
        .map(|Json(attrs)| attrs))
}

/// Keep the filter within the `serde_json` nesting limit, including the enclosing request.
const FILTER_JSON_DEPTH: u8 = 127 - 1;

/// `search::eligible` reserves three parameters for tenant, store and the generation array.
const FILTER_BINDS: u16 = u16::MAX - 3;

/// Return the unused parameters, or `None` for an invalid filter. Depth is per
/// path, but binds accumulate across all branches, even ones SQL might skip.
fn remaining_binds(filter: &AttributeFilter, depth: u8, binds: u16) -> Option<u16> {
    // Each variant has a tag object containing a field object or child array.
    let depth = depth.checked_sub(2)?;
    match filter {
        AttributeFilter::Compare { key, value, .. } => {
            let remaining = binds.checked_sub(4)?; // key twice, JSON type and operand
            valid_pair(key, value).then_some(remaining)
        },
        AttributeFilter::Membership { key, values, .. } => {
            // The values array needs another JSON level but binds as one parameter.
            let remaining = binds.checked_sub(2)?;
            let valid = depth > 0
                && valid_text(key)
                && values.iter().all(|value| match value {
                    MembershipValue::Text(text) => valid_text(text),
                    MembershipValue::Number(_) => true,
                });
            valid.then_some(remaining)
        },
        AttributeFilter::And(children) | AttributeFilter::Or(children) => children
            .iter()
            .try_fold(binds, |left, child| remaining_binds(child, depth, left)),
    }
}

/// Validate the filter once before capturing it in a prepared search.
pub(super) fn validate_filter(filter: Option<&AttributeFilter>) -> Result<()> {
    if filter.is_some_and(|filter| remaining_binds(filter, FILTER_JSON_DEPTH, FILTER_BINDS).is_none()) {
        return Err(CatalogError::InvalidFilter.into());
    }
    Ok(())
}
