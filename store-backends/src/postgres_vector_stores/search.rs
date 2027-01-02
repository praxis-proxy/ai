// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! A search scope is an internal value shared with the compatible index, not
//! an authorization credential. Finalization always checks the trusted tenant,
//! current store and actual published generations.

use std::collections::{HashMap, HashSet};

use praxis_ai_store::vector_stores::{
    AttributeFilter, AttributeValue, CatalogError, ComparisonOp, GenerationKey, MembershipOp, OnRevisionChange,
    PreparedSearch, SearchFileInfo, SearchScope,
};
use serde::{Deserialize, Serialize};
use sqlx::{AssertSqlSafe, Postgres, QueryBuilder, Row as _, types::Json};

use super::{NOW, PostgresVectorStoreCatalog as Catalog, Result, Tx, attributes};

/// No eligible generation list or mutable process-local state in a scope.
#[derive(Deserialize, Serialize)]
struct Scope {
    /// Tenant from the trusted owner.
    tenant: String,
    /// Store within that tenant.
    store: String,
    /// Search eligibility version, independent of activity.
    revision: i64,
    /// Exact predicate from preparation.
    filter: Option<AttributeFilter>,
}

/// Bind the filter and pinned profile to the current store snapshot.
pub(super) async fn prepare(
    c: &Catalog,
    tenant: &str,
    store: &str,
    filter: Option<&AttributeFilter>,
) -> Result<PreparedSearch> {
    attributes::validate_filter(filter)?;
    let mut tx = c.snapshot().await?;
    let revision = c.live(&mut tx, tenant, store).await?;
    let sql = format!("SELECT profile::text FROM {} WHERE tenant_id=$1 AND id=$2", c.stores);
    let profile: String = sqlx::query_scalar(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(store)
        .fetch_one(&mut *tx)
        .await?;
    tx.commit().await?;
    let scope = Scope {
        tenant: tenant.to_owned(),
        store: store.to_owned(),
        revision,
        filter: filter.cloned(),
    };
    Ok(PreparedSearch {
        scope: SearchScope::new(serde_json::to_string(&scope)?),
        profile: serde_json::from_str(&profile)?,
    })
}

/// Only these fixed SQL operators are interpolated. Both keys and operands
/// are bound, and `jsonb` compares numbers without converting them to floats.
fn operator(op: ComparisonOp) -> &'static str {
    match op {
        ComparisonOp::Eq => "=",
        ComparisonOp::Ne => "<>",
        ComparisonOp::Gt => ">",
        ComparisonOp::Gte => ">=",
        ComparisonOp::Lt => "<",
        ComparisonOp::Lte => "<=",
    }
}

/// Avoid the artificial cross-type ordering of `jsonb`.
fn compare(sql: &mut QueryBuilder<Postgres>, key: &str, op: ComparisonOp, value: &AttributeValue) {
    let kind = match value {
        AttributeValue::Text(_) => "string",
        AttributeValue::Number(_) => "number",
        AttributeValue::Boolean(_) => "boolean",
    };
    sql.push("jsonb_typeof(attributes -> ")
        .push_bind(key)
        .push(")=")
        .push_bind(kind)
        .push(" AND (attributes -> ")
        .push_bind(key)
        .push(") ")
        .push(operator(op))
        .push(" ")
        .push_bind(Json(value));
}

/// Missing attributes do not match, including for negative predicates.
fn predicate(sql: &mut QueryBuilder<Postgres>, filter: &AttributeFilter) {
    sql.push("(");
    match filter {
        AttributeFilter::Compare { key, op, value } => compare(sql, key, *op, value),
        AttributeFilter::Membership { key, op, values } => {
            if *op == MembershipOp::Nin {
                sql.push("NOT ");
            }
            sql.push("(")
                .push_bind(Json(values))
                .push(" @> (attributes -> ")
                .push_bind(key)
                .push("))");
        },
        AttributeFilter::And(children) | AttributeFilter::Or(children) => {
            let and = matches!(filter, AttributeFilter::And(_));
            sql.push(if and { "TRUE" } else { "FALSE" });
            for child in children {
                sql.push(if and { " AND " } else { " OR " });
                predicate(sql, child);
            }
        },
    }
    sql.push(")");
}

/// Intersect the supplied hits with the current publication set and predicate.
async fn eligible(
    c: &Catalog,
    tx: &mut Tx<'_>,
    scope: &Scope,
    hits: HashSet<GenerationKey>,
) -> Result<HashMap<GenerationKey, SearchFileInfo>> {
    if hits.is_empty() {
        return Ok(HashMap::new());
    }
    let mut sql = QueryBuilder::new(format!(
        "SELECT generation, file_id, filename, attributes FROM {}_attachments
        WHERE status='completed' AND tenant_id=",
        c.stores
    ));
    sql.push_bind(&scope.tenant)
        .push(" AND store_id=")
        .push_bind(&scope.store)
        .push(" AND generation=ANY(")
        .push_bind(hits.iter().map(GenerationKey::as_str).collect::<Vec<_>>())
        .push(")");
    if let Some(filter) = &scope.filter {
        sql.push(" AND ");
        predicate(&mut sql, filter);
    }
    let rows = sql.build().fetch_all(&mut **tx).await?;
    project(&rows)
}

/// Return the saved filename and current attributes, never source metadata.
fn project(rows: &[sqlx::postgres::PgRow]) -> Result<HashMap<GenerationKey, SearchFileInfo>> {
    let mut result = HashMap::with_capacity(rows.len());
    for row in rows {
        let key = GenerationKey::new(row.try_get::<String, _>("generation")?);
        result.insert(
            key,
            SearchFileInfo {
                file_id: row.try_get("file_id")?,
                filename: row.try_get("filename")?,
                attributes: attributes::decode(row)?,
            },
        );
    }
    Ok(result)
}

/// Check the deadline again when recording activity, including for zero hits.
pub(super) async fn finish(
    c: &Catalog,
    tenant: &str,
    scope: &SearchScope,
    hits: HashSet<GenerationKey>,
    on_change: OnRevisionChange,
) -> Result<HashMap<GenerationKey, SearchFileInfo>> {
    let scope: Scope = serde_json::from_str(scope.as_str())?;
    if scope.tenant != tenant {
        return Err(CatalogError::StoreMissing.into());
    }
    attributes::validate_filter(scope.filter.as_ref())?;
    let mut tx = c.write().await?;
    c.lock(&mut tx, tenant, &scope.store).await?;
    let revision = c.live(&mut tx, tenant, &scope.store).await?;
    if revision != scope.revision && on_change == OnRevisionChange::Retry {
        return Err(CatalogError::SearchRevisionChanged.into());
    }
    let result = eligible(c, &mut tx, &scope, hits).await?;
    let sql = format!(
        "UPDATE {} SET last_active_at={NOW} WHERE tenant_id=$1 AND id=$2
        AND NOT expired AND (expires_at IS NULL OR expires_at > {NOW})",
        c.stores
    );
    let updated = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(&scope.store)
        .execute(&mut *tx)
        .await?;
    if updated.rows_affected() == 0 {
        return Err(CatalogError::StoreExpired.into());
    }
    tx.commit().await?;
    Ok(result)
}
