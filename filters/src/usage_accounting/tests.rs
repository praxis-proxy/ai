// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Integration tests use an externally provisioned, disposable `PostgreSQL` database.

use uuid::Uuid;

use super::{postgres::PostgresLedger, *};

/// An independent backend for each simulated replica.
fn replica() -> PostgresLedger {
    PostgresLedger::new("PRAXIS_USAGE_DATABASE_URL".to_owned())
}

/// A small hierarchy permits testing each limit in isolation.
fn policy(db: &Uuid, tenant: &str, project: &str) -> AccountingConfig {
    AccountingConfig {
        ledger: std::sync::Arc::new(replica()),
        tenant: format!("{tenant}-{db}"),
        project: project.to_owned(),
        identity: IdentityRule::Claims {
            tenant_claim: "org".to_owned(),
            project_claim: "team".to_owned(),
            role: None,
        },
        budgets: Budgets {
            window_seconds: 86400,
            tenant: 14,
            project: 10,
            subject: 8,
        },
    }
}

/// Construct an independent inference attempt.
fn attempt(subject: &str, key: Uuid, units: u32) -> Operation<'_> {
    Operation {
        subject,
        protocol: "responses",
        key,
        resource: "model",
        charge: Charge::Reserved(units),
    }
}

/// Exercise a committed reservation surviving a lost connection and process restart.
#[tokio::test]
#[ignore = "requires a disposable PostgreSQL database with the accounting schema"]
async fn retries_and_settlement_survive_reopen() -> Result<()> {
    let db = Uuid::new_v4();
    let cfg = policy(&db, "a", "p");
    let key = Uuid::new_v4();
    let receipt = replica()
        .debit(&cfg, attempt("alice", key, 8))
        .await
        .expect("admission");
    let restarted = replica();
    assert_eq!(
        restarted.debit(&cfg, attempt("alice", key, 8)).await.unwrap_err(),
        Denial::Duplicate
    );
    assert_eq!(
        restarted
            .debit(&cfg, attempt("alice", Uuid::new_v4(), 1))
            .await
            .unwrap_err(),
        Denial::Exhausted
    );
    restarted.begin_dispatch(&cfg, receipt).await.unwrap();
    restarted.settle(&cfg, receipt, 3).await.expect("replace reservation");
    let reopened = replica();
    reopened.settle(&cfg, receipt, 3).await.expect("idempotent replay");
    assert_eq!(reopened.settle(&cfg, receipt, 1).await, Err(Denial::Duplicate));
    reopened
        .debit(&cfg, attempt("alice", Uuid::new_v4(), 5))
        .await
        .expect("exact remainder");
    assert_eq!(
        reopened
            .debit(&cfg, attempt("alice", Uuid::new_v4(), 1))
            .await
            .unwrap_err(),
        Denial::Exhausted
    );
    Ok(())
}

/// Failed child admissions must leave the parent balances intact.
#[tokio::test]
#[ignore = "requires a disposable PostgreSQL database with the accounting schema"]
async fn hierarchy_is_atomic_and_tenant_scoped() -> Result<()> {
    let db = Uuid::new_v4();
    let ledger = replica();
    let a = policy(&db, "a", "p");
    let b = policy(&db, "a", "other");
    let separate = policy(&db, "b", "p");
    let key = Uuid::new_v4();
    ledger.debit(&a, attempt("alice", key, 8)).await.expect("initial");
    assert_eq!(
        ledger.debit(&a, attempt("bob", key, 3)).await.unwrap_err(),
        Denial::Exhausted
    );
    ledger
        .debit(&a, attempt("bob", key, 2))
        .await
        .expect("project remainder");
    ledger
        .debit(&b, attempt("alice", key, 4))
        .await
        .expect("tenant remainder");
    assert_eq!(
        ledger.debit(&b, attempt("bob", key, 1)).await.unwrap_err(),
        Denial::Exhausted
    );
    ledger
        .debit(&separate, attempt("alice", key, 8))
        .await
        .expect("independent tenant");
    Ok(())
}

/// Two instances racing for a shared allowance cannot both win.
/// The fixed tool fee exercises the adapter for future Kuadrant MCP Gateway integration.
#[tokio::test]
#[ignore = "requires a disposable PostgreSQL database with the accounting schema"]
async fn competing_writers_and_cross_protocol_charges() -> Result<()> {
    let db = Uuid::new_v4();
    let cfg = policy(&db, "a", "p");
    let first = replica();
    let second = replica();
    let key = Uuid::new_v4();
    let op = || Operation {
        subject: "alice",
        protocol: "mcp",
        key,
        resource: "lookup",
        charge: Charge::Fixed(3),
    };
    first.debit(&cfg, op()).await.expect("tool");
    assert_eq!(second.debit(&cfg, op()).await.unwrap_err(), Denial::Duplicate);
    let (left, right) = tokio::join!(
        first.debit(&cfg, attempt("alice", key, 5)),
        second.debit(&cfg, attempt("alice", Uuid::new_v4(), 5))
    );
    assert!(matches!(
        (left, right),
        (Ok(_), Err(Denial::Exhausted)) | (Err(Denial::Exhausted), Ok(_))
    ));
    Ok(())
}

/// Verify both claims and reject invalid budgets before opening any store.
#[test]
fn unverified_or_cross_project_claims_are_rejected() -> Result<()> {
    let db = Uuid::new_v4();
    let cfg = policy(&db, "a", "p");
    cfg.validate(8)?;
    assert!(cfg.validate(9).is_err());
    assert!(cfg.subject(None).is_none());
    let mut claims = BTreeMap::from([
        ("org".to_owned(), cfg.tenant.clone()),
        ("team".to_owned(), "p".to_owned()),
    ]);
    assert!(cfg.matches_claims(&claims));
    claims.insert("org".to_owned(), "b".to_owned());
    assert!(!cfg.matches_claims(&claims));
    claims.remove("team");
    assert!(!cfg.matches_claims(&claims));
    Ok(())
}

/// TCP may never downgrade certificate checks.
#[test]
fn reject_plaintext_and_unverified_postgres() {
    for mode in ["prefer", "disable", "require", "verify-ca"] {
        assert!(postgres::connection_options(&format!("postgres://db.example/usage?sslmode={mode}")).is_err());
    }
    assert!(postgres::connection_options("postgres://db.example/usage?sslmode=verify-full").is_ok());
}

/// Simulate a crash between persisting the result and releasing the reservation.
#[tokio::test]
#[ignore = "requires a disposable PostgreSQL database with the accounting schema"]
async fn recovery_and_adjustments_preserve_history() -> Result<()> {
    let cfg = policy(&Uuid::new_v4(), "tenant", "p");
    let ledger = replica();
    let id = ledger.debit(&cfg, attempt("alice", Uuid::new_v4(), 8)).await.unwrap();
    let pool = ledger.pool(&cfg).await.unwrap().as_ref();
    ledger.begin_dispatch(&cfg, id).await.unwrap();
    assert!(ledger.settle(&cfg, id, 9).await.is_err());
    sqlx::query("SELECT praxis_usage.observe($1,$2,$3,3)")
        .bind(&cfg.tenant)
        .bind(&cfg.project)
        .bind(id.0)
        .execute(pool)
        .await?;
    let other = replica();
    other.pool(&cfg).await.unwrap();
    other.settle(&cfg, id, 3).await.unwrap();
    let next = other.debit(&cfg, attempt("alice", Uuid::new_v4(), 5)).await.unwrap();
    ledger.begin_dispatch(&cfg, next).await.unwrap();
    sqlx::query("UPDATE praxis_usage.operations SET created_at=now()-interval '6 minutes' WHERE id=$1")
        .bind(next.0)
        .execute(pool)
        .await?;
    assert_eq!(postgres::reconcile(pool, &cfg.tenant, &cfg.project).await.unwrap(), 1);
    let unresolved = || {
        sqlx::query_scalar::<_, bool>("SELECT EXISTS(SELECT FROM praxis_usage.review_required WHERE id=$1)")
            .bind(next.0)
            .fetch_one(pool)
    };
    assert!(unresolved().await?);
    let change = Uuid::new_v4().to_string();
    let correct = |amount: i64| {
        sqlx::query_scalar::<_, i64>("SELECT praxis_usage.adjust($1,$2,$3,1,$4,$5::text::uuid,'ticket 42')")
            .bind(&cfg.tenant)
            .bind(&cfg.project)
            .bind(next.0)
            .bind(amount)
            .bind(&change)
            .fetch_one(pool)
    };
    assert_eq!(correct(1).await?, 2);
    assert_eq!(correct(1).await?, 2);
    assert!(correct(2).await.is_err());
    assert!(!unresolved().await?);
    assert_eq!(
        sqlx::query_scalar::<_, i64>("SELECT count(*) FROM praxis_usage.audit WHERE operation_id=$1")
            .bind(next.0)
            .fetch_one(pool)
            .await?,
        3
    );
    other.debit(&cfg, attempt("alice", Uuid::new_v4(), 4)).await.unwrap();
    Ok(())
}

/// A terminated proxy can leave a hold on either side of the write boundary.
/// Only an unclaimed operation is safe to refund after a process restart.
#[tokio::test]
#[ignore = "requires a disposable PostgreSQL database with the accounting schema"]
async fn restart_distinguishes_unused_from_uncertain_writes() -> Result<()> {
    let cfg = policy(&Uuid::new_v4(), "restart", "p");
    let ledger = replica();
    let unused = ledger.debit(&cfg, attempt("alice", Uuid::new_v4(), 4)).await.unwrap();
    let partial = ledger.debit(&cfg, attempt("alice", Uuid::new_v4(), 4)).await.unwrap();
    ledger.begin_dispatch(&cfg, partial).await.unwrap();
    assert_eq!(ledger.begin_dispatch(&cfg, partial).await, Err(Denial::Duplicate));
    assert!(ledger.settle(&cfg, unused, 1).await.is_err());
    sqlx::query("UPDATE praxis_usage.operations SET created_at=now()-interval '6 minutes' WHERE tenant=$1")
        .bind(&cfg.tenant)
        .execute(ledger.pool(&cfg).await.unwrap().as_ref())
        .await?;
    let observer = std::sync::Arc::clone(ledger.pool(&cfg).await.unwrap());
    drop(ledger);
    // Emulate a freshly started replica with no traffic. Its monitor must
    // drain both abandoned operations before the first client request.
    let fresh = postgres::monitor::track("PRAXIS_USAGE_DATABASE_URL".to_owned(), &cfg.tenant, &cfg.project);
    let _status = refresh_accounting().await;
    let pool = observer.as_ref();
    let rows: Vec<(i64, bool)> =
        sqlx::query_as("SELECT charged,final FROM praxis_usage.operations WHERE tenant=$1 ORDER BY id")
            .bind(&cfg.tenant)
            .fetch_all(pool)
            .await?;
    assert_eq!(rows, vec![(0, true), (4, true)]);
    assert_eq!(fresh.begin_dispatch(&cfg, unused).await, Err(Denial::Duplicate));
    assert_eq!(postgres::reconcile(pool, &cfg.tenant, &cfg.project).await.unwrap(), 0);
    Ok(())
}

/// A rolling update must not disguise inconsistent limits as user exhaustion.
#[tokio::test]
#[ignore = "requires a disposable PostgreSQL database with the accounting schema"]
async fn mixed_policies_are_atomic_at_every_level() -> Result<()> {
    let name = Uuid::new_v4();
    let original = policy(&name, "mixed", "p");
    let ledger = replica();
    ledger
        .debit(&original, attempt("alice", Uuid::new_v4(), 1))
        .await
        .unwrap();
    let key = Uuid::new_v4();
    for level in 0..4 {
        let mut changed = policy(&name, "mixed", "p");
        match level {
            0 => changed.budgets.tenant += 1,
            1 => changed.budgets.project += 1,
            2 => changed.budgets.subject += 1,
            _ => changed.budgets.window_seconds += 1,
        }
        assert_eq!(
            ledger.debit(&changed, attempt("alice", key, 7)).await.unwrap_err(),
            Denial::PolicyConflict
        );
    }
    ledger.debit(&original, attempt("alice", key, 7)).await.unwrap();
    assert_eq!(
        ledger
            .debit(&original, attempt("alice", Uuid::new_v4(), 1))
            .await
            .unwrap_err(),
        Denial::Exhausted
    );
    Ok(())
}

/// Change duration after a real boundary and settle the original bucket late.
#[tokio::test]
#[ignore = "requires a disposable PostgreSQL database with the accounting schema"]
async fn rollover_preserves_old_settlements_and_retry_keys() -> Result<()> {
    let name = Uuid::new_v4();
    let mut old = policy(&name, "rollover", "p");
    old.budgets.window_seconds = 1;
    let ledger = replica();
    let key = Uuid::new_v4();
    let prior = ledger.debit(&old, attempt("alice", key, 8)).await.unwrap();
    ledger.begin_dispatch(&old, prior).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(1100)).await;
    assert_eq!(
        ledger.debit(&old, attempt("alice", key, 8)).await.unwrap_err(),
        Denial::Duplicate
    );
    let mut new = policy(&name, "rollover", "p");
    new.budgets.window_seconds = 60;
    new.budgets.subject = 9;
    let current = ledger.debit(&new, attempt("alice", Uuid::new_v4(), 9)).await.unwrap();
    ledger.settle(&old, prior, 2).await.unwrap();
    assert_eq!(
        ledger.debit(&new, attempt("alice", key, 8)).await.unwrap_err(),
        Denial::Duplicate
    );
    let pool = ledger.pool(&new).await.unwrap().as_ref();
    let rows: Vec<(i64,i64)> = sqlx::query_as("SELECT id,used FROM praxis_usage.balances JOIN praxis_usage.operations USING(tenant,project,subject,bucket) WHERE tenant=$1 ORDER BY id")
        .bind(&new.tenant).fetch_all(pool).await?;
    assert_eq!(rows, vec![(prior.0, 2), (current.0, 9)]);
    Ok(())
}

/// Explicit performance probe with durable commits enabled and no timing
/// threshold. Reports the complete debit and settlement latency to the caller.
#[tokio::test]
#[ignore = "run on the target storage class with --ignored --nocapture"]
#[expect(clippy::print_stderr, reason = "explicitly requested benchmark output")]
async fn durable_admission_latency() -> Result<()> {
    let db = Uuid::new_v4();
    let mut cfg = policy(&db, "a", "p");
    cfg.budgets = Budgets {
        tenant: 10000,
        project: 10000,
        subject: 10000,
        window_seconds: 86400,
    };
    let ledger = replica();
    let mut samples = Vec::with_capacity(500);
    for _ in 0..500 {
        let key = Uuid::new_v4();
        let start = std::time::Instant::now();
        let receipt = ledger.debit(&cfg, attempt("alice", key, 7)).await.unwrap();
        ledger.begin_dispatch(&cfg, receipt).await.unwrap();
        ledger.settle(&cfg, receipt, 3).await.unwrap();
        samples.push(start.elapsed().as_micros());
    }
    samples.sort_unstable();
    eprintln!(
        "500 durable operations in microseconds, p50 {} p95 {} p99 {}",
        samples[249], samples[474], samples[494]
    );
    Ok(())
}

/// Explicit fixture bootstrap for empty disposable test databases only.
#[tokio::test]
#[ignore = "install schema once in an empty disposable test database"]
async fn install_test_schema() -> Result<()> {
    let url = std::env::var("PRAXIS_USAGE_DATABASE_URL")?;
    let pool = sqlx::PgPool::connect_with(postgres::connection_options(&url).unwrap()).await?;
    // Verify both first installation and a repeatable operator rollout.
    for _ in 0..2 {
        sqlx::raw_sql(include_str!("schema.sql")).execute(&pool).await?;
    }
    sqlx::raw_sql(include_str!(
        "../../../tests/integration/fixtures/usage-accounting-roles.sql"
    ))
    .execute(&pool)
    .await?;
    Ok(())
}
