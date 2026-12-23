// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Each search attempt shares one private, immutable context between the
//! generation stream opener and the final eligibility check.

use std::{collections::HashSet, sync::Arc};

use futures::StreamExt as _;
use praxis_ai_store::vector_stores::{
    AttributeFilter, AttributeValue, CatalogError, ComparisonOp, GenerationKey, GenerationSource, GenerationStream,
    MembershipOp, OnRevisionChange, PreparedSearch, SearchFileInfo, SearchFiles,
};
use sqlx::{AssertSqlSafe, Postgres, QueryBuilder, Row as _, types::Json};

use super::{NOW, PostgresVectorStoreCatalog as Catalog, Result, Tx, attributes, backend};
use crate::{postgres_retry::classify, postgres_transaction};

/// Bound at preparation, without holding a transaction open across queries.
struct Search {
    /// Shared pool and tables of the issuing catalog.
    catalog: Catalog,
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
    let search = Arc::new(Search {
        catalog: c.clone(),
        tenant: tenant.to_owned(),
        store: store.to_owned(),
        revision,
        filter: filter.cloned(),
    });
    let reader = Arc::clone(&search);
    let source = GenerationSource::new(move || {
        let reader = Arc::clone(&reader);
        async move { reader.catalog.finish(generations(&reader).await) }
    });
    Ok(PreparedSearch::new(
        serde_json::from_str(&profile)?,
        source,
        move |hits, on_change| async move { search.catalog.finish(finalize(&search, hits, on_change).await) },
    ))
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

/// Both the index's input and finalization use exactly this publication set.
fn published(sql: &mut QueryBuilder<Postgres>, search: &Search) {
    sql.push(" FROM ")
        .push(&search.catalog.stores)
        .push("_attachments WHERE status='completed' AND tenant_id=")
        .push_bind(&search.tenant)
        .push(" AND store_id=")
        .push_bind(&search.store);
    if let Some(filter) = &search.filter {
        sql.push(" AND ");
        predicate(sql, filter);
    }
}

/// Check liveness in the cursor's snapshot, without recording activity or
/// consuming the searcher's revision retry.
async fn generations(search: &Search) -> Result<GenerationStream> {
    let c = &search.catalog;
    let mut tx = c.snapshot().await?;
    c.live(&mut tx, &search.tenant, &search.store).await?;
    let rows = postgres_transaction::cursor(tx, |sql| {
        sql.push("SELECT generation");
        published(sql, search);
    })
    .await?;
    let url = Arc::clone(&c.redact_url);
    Ok(rows
        .map(move |row| {
            row.and_then(|r| r.try_get::<String, _>("generation"))
                .map(GenerationKey::new)
                .map_err(|e| CatalogError::Backend(Box::new(backend(&url, classify(&e), &e))))
        })
        .boxed())
}

/// Intersect the supplied hits with the current publication set and predicate.
async fn eligible(tx: &mut Tx<'_>, search: &Search, hits: HashSet<GenerationKey>) -> Result<SearchFiles> {
    if hits.is_empty() {
        return Ok(SearchFiles::new());
    }
    let mut sql = QueryBuilder::new("SELECT generation, file_id, filename, attributes");
    published(&mut sql, search);
    sql.push(" AND generation=ANY(")
        .push_bind(hits.iter().map(GenerationKey::as_str).collect::<Vec<_>>())
        .push(")");
    let rows = sql.build().fetch_all(&mut **tx).await?;
    project(&rows)
}

/// Return the saved filename and current attributes, never source metadata.
fn project(rows: &[sqlx::postgres::PgRow]) -> Result<SearchFiles> {
    let mut result = SearchFiles::with_capacity(rows.len());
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
async fn finalize(search: &Search, hits: HashSet<GenerationKey>, on_change: OnRevisionChange) -> Result<SearchFiles> {
    let c = &search.catalog;
    let tenant = &search.tenant;
    let mut tx = c.write().await?;
    c.lock(&mut tx, tenant, &search.store).await?;
    let revision = c.live(&mut tx, tenant, &search.store).await?;
    if revision != search.revision && on_change == OnRevisionChange::Retry {
        return Err(CatalogError::SearchRevisionChanged.into());
    }
    let result = eligible(&mut tx, search, hits).await?;
    let sql = format!(
        "UPDATE {} SET last_active_at={NOW} WHERE tenant_id=$1 AND id=$2
        AND NOT expired AND (expires_at IS NULL OR expires_at > {NOW})",
        c.stores
    );
    let updated = sqlx::query(AssertSqlSafe(sql))
        .bind(tenant)
        .bind(&search.store)
        .execute(&mut *tx)
        .await?;
    if updated.rows_affected() == 0 {
        return Err(CatalogError::StoreExpired.into());
    }
    tx.commit().await?;
    Ok(result)
}
