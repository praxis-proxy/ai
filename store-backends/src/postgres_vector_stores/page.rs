// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Keyset pagination shared by both lists. Resolve cursors before filtering
//! on status, in the same read snapshot as the page.

use praxis_ai_store::{
    SortDirection,
    vector_stores::{CatalogError, CursorSide, ListOptions, RecordPage},
};
use sqlx::{Postgres, QueryBuilder, postgres::PgRow};

use super::{Result, Tx, valid_text};

/// Visibility scope for both a list and its cursors. All SQL fragments are
/// internal; user-supplied values are always bound.
pub(super) struct Listing<'a> {
    /// Base table, aliased to `m` in the page query.
    pub table: &'a str,
    /// Tenant for the entire listing.
    pub tenant: &'a str,
    /// Parent store for an attachment listing only.
    pub store: Option<&'a str>,
    /// Optional attachment status, applied after cursor resolution.
    pub status: Option<&'a str>,
}

impl Listing<'_> {
    /// Secondary sort key.
    fn id(&self) -> &'static str {
        if self.store.is_some() { "m.file_id" } else { "m.id" }
    }

    /// Common tenant and parent restrictions.
    fn restrict(&self, sql: &mut QueryBuilder<Postgres>) {
        sql.push(" WHERE m.tenant_id=").push_bind(self.tenant);
        if let Some(store) = self.store {
            sql.push(" AND m.store_id=").push_bind(store);
        } else {
            sql.push(" AND NOT m.hidden");
        }
    }

    /// Resolve a cursor to its full ordering tuple, or report its side.
    async fn cursor(&self, tx: &mut Tx<'_>, id: &str, side: CursorSide) -> Result<i64> {
        if !valid_text(id) {
            return Err(CatalogError::InvalidCursor(side).into());
        }
        let mut sql = QueryBuilder::new(format!("SELECT m.created_at FROM {} m", self.table));
        self.restrict(&mut sql);
        sql.push(" AND ").push(self.id()).push("=").push_bind(id);
        Ok(sql
            .build_query_scalar()
            .fetch_optional(&mut **tx)
            .await?
            .ok_or(CatalogError::InvalidCursor(side))?)
    }

    /// Read the adjacent page by scanning backwards for `before`, removing
    /// the lookahead row before restoring the requested order.
    pub(super) async fn rows<Id: Sync>(
        &self,
        tx: &mut Tx<'_>,
        select: String,
        page: &ListOptions<Id>,
        id: fn(&Id) -> &str,
    ) -> Result<RecordPage<PgRow>> {
        let mut sql = QueryBuilder::new(select);
        self.restrict(&mut sql);
        if let Some(status) = self.status {
            sql.push(" AND m.status=").push_bind(status);
        }
        let asc = page.order == SortDirection::Asc;
        for (cursor, side, greater) in [
            (&page.before, CursorSide::Before, !asc),
            (&page.after, CursorSide::After, asc),
        ] {
            if let Some(cursor) = cursor {
                let key = id(cursor);
                let time = self.cursor(tx, key, side).await?;
                let op = if greater { ">" } else { "<" };
                sql.push(format!(" AND (m.created_at, {}) {op} (", self.id()))
                    .push_bind(time)
                    .push(",")
                    .push_bind(key)
                    .push(")");
            }
        }
        let reverse = page.before.is_some();
        let order = if asc == reverse { "DESC" } else { "ASC" };
        sql.push(format!(" ORDER BY m.created_at {order}, {} {order} LIMIT ", self.id()))
            .push_bind(i64::from(page.limit.get()) + 1);
        let items = sql.build().fetch_all(&mut **tx).await?;
        Ok(trim(items, page.limit.get() as usize, reverse))
    }
}

/// A backwards scan places its lookahead at the end, before reversal.
fn trim(mut items: Vec<PgRow>, limit: usize, reverse: bool) -> RecordPage<PgRow> {
    let has_more = items.len() > limit;
    if has_more {
        items.pop();
    }
    if reverse {
        items.reverse();
    }
    RecordPage { items, has_more }
}
