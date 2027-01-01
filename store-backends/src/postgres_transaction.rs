// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Bounded transactions and owned, backpressured readers for `PostgreSQL`.

use futures::{
    StreamExt as _, TryStreamExt as _,
    stream::{self, BoxStream},
};
use sqlx::{PgPool, Postgres, QueryBuilder, Transaction, postgres::PgRow};

/// The transaction owns its pooled connection, including across stream polls.
pub(crate) type Tx = Transaction<'static, Postgres>;

/// Read fresh state after acquiring a row lock.
pub(crate) async fn write(pool: &PgPool) -> Result<Tx, sqlx::Error> {
    begin(pool, "BEGIN ISOLATION LEVEL READ COMMITTED").await
}

/// A visibility check and subsequent reads must see the same rows.
pub(crate) async fn snapshot(pool: &PgPool) -> Result<Tx, sqlx::Error> {
    begin(pool, "BEGIN ISOLATION LEVEL REPEATABLE READ, READ ONLY").await
}

/// Bound both time spent waiting for locks and individual statements.
async fn begin(pool: &PgPool, statement: &'static str) -> Result<Tx, sqlx::Error> {
    let mut tx = Box::pin(pool.begin_with(statement)).await?;
    sqlx::query("SET LOCAL lock_timeout = '1s'").execute(&mut *tx).await?;
    sqlx::query("SET LOCAL statement_timeout = '30s'")
        .execute(&mut *tx)
        .await?;
    Ok(tx)
}

/// Open the SELECT in the caller's snapshot. FETCH keeps buffering bounded
/// even for a slow consumer. Dropping the stream rolls back and closes the
/// cursor; a failed FETCH or commit is a stream error, never clean EOF.
pub(crate) async fn cursor(
    mut tx: Tx,
    select: impl FnOnce(&mut QueryBuilder<Postgres>),
) -> Result<BoxStream<'static, Result<PgRow, sqlx::Error>>, sqlx::Error> {
    let mut sql = QueryBuilder::new("DECLARE praxis_rows NO SCROLL CURSOR FOR ");
    select(&mut sql);
    sql.build().execute(&mut *tx).await?;
    Ok(stream::try_unfold(tx, |mut tx| async move {
        let page = sqlx::query("FETCH FORWARD 64 FROM praxis_rows")
            .fetch_all(&mut *tx)
            .await?;
        if page.is_empty() {
            tx.commit().await?;
            return Ok::<_, sqlx::Error>(None);
        }
        Ok(Some((stream::iter(page.into_iter().map(Ok)), tx)))
    })
    .try_flatten()
    .boxed())
}
