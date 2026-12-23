// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Run the database tests with `DATABASE_URL` set to a disposable `PostgreSQL`.

use std::{collections::HashSet, sync::Arc, time::Duration};

use futures::TryStreamExt as _;
use praxis_ai_store::{
    SortDirection, StateOwner, VectorIndex as _, VectorStoreCatalog,
    vector_stores::{
        AttachmentKey, AttachmentListQuery, AttachmentPolicy, AttachmentState, AttributeFilter, AttributeValue,
        Attributes, CatalogError, Change, Chunk, ChunkSizes, ComparisonOp, ContentManifest, CursorSide, EmbeddedChunk,
        EmbeddingProfile, ExpirationPolicy, FileStatus, IngestionFailure, IngestionFailureCode, IngestionOutcome,
        IntegerIn, LimitKind, ListOptions, MembershipOp, MembershipValue, ModelId, NewAttachment, NewStoreSettings,
        OnRevisionChange, ProfileId, SafeClientMessage, StoreChanges, StoreListQuery, StoreStatus, TokenizerId,
        VectorStoreId,
    },
};
use praxis_core::{id::IdGenerator, time::SystemTimeSource};
use sqlx::{AssertSqlSafe, types::Json};

use super::{Failure, NOW, PostgresVectorStoreCatalog as Catalog, attributes, schema};
use crate::{PgTlsConfig, PgVectorIndex, SslMode};

const LEASE: Duration = Duration::from_secs(60);
const MANIFEST: ContentManifest = ContentManifest {
    chunk_count: 2,
    parsed_text_bytes: 42,
};
const PUBLICATION: IngestionOutcome = IngestionOutcome::Publish {
    usage_bytes: 101,
    manifest: MANIFEST,
};

fn owner(tenant: &str) -> StateOwner {
    StateOwner::from_trusted_parts(tenant, "issuer", "subject").unwrap()
}

fn profile() -> EmbeddingProfile {
    EmbeddingProfile {
        id: ProfileId("profile".into()),
        model: ModelId("model".into()),
        dimensions: 128,
        tokenizer: TokenizerId("tok".into()),
    }
}

fn settings() -> NewStoreSettings {
    NewStoreSettings {
        name: "store".into(),
        description: Some("description".into()),
        metadata: Some([("metadata".into(), "value".into())].into()),
        expiration: None,
    }
}

fn file(id: &str) -> NewAttachment {
    NewAttachment {
        file_id: id.into(),
        filename: format!("{id}.txt"),
        attributes: None,
        chunking: ChunkSizes::AUTO,
    }
}

async fn connect(name: &str, capacity: u32) -> Catalog {
    let tls = PgTlsConfig {
        ssl_mode: Some(SslMode::Disable),
        ..PgTlsConfig::default()
    };
    let policy = AttachmentPolicy {
        max_ingestion_lifetime: 120.try_into().unwrap(),
        failed_attachment_retention: 60.try_into().unwrap(),
    };
    Catalog::new(
        &std::env::var("DATABASE_URL").unwrap(),
        name,
        &tls,
        None,
        capacity,
        policy,
    )
    .await
    .unwrap()
}

async fn catalog(capacity: u32) -> Catalog {
    let name = format!("vs_{}", IdGenerator::new().generate(&SystemTimeSource));
    connect(&name, capacity).await
}

#[tokio::test]
async fn initialization_rejects_unsafe_deadlines_before_connecting() {
    let max = u64::try_from(super::MAX_POLICY_SECONDS).unwrap();
    for (lifetime, retention, field) in [
        (10_000_000_000_000, 60, "max_ingestion_lifetime"),
        (max + 1, 60, "max_ingestion_lifetime"),
        (max, max + 1, "failed_attachment_retention"),
        (120, u64::MAX, "failed_attachment_retention"),
    ] {
        let policy = AttachmentPolicy {
            max_ingestion_lifetime: lifetime.try_into().unwrap(),
            failed_attachment_retention: retention.try_into().unwrap(),
        };
        let result = Catalog::new("not a database URL", "stores", &PgTlsConfig::default(), None, 1, policy).await;
        assert!(
            matches!(result, Err(CatalogError::Backend(source)) if source.to_string().contains(field)),
            "expected a configuration error for {field} with {policy:?}"
        );
    }
}

#[test]
fn validate_derived_identifiers() {
    schema::validate(&"a".repeat(46)).unwrap();
    for bad in ["UPPER", "bad name", "1", "abc;--", &"a".repeat(47)] {
        assert!(schema::validate(bad).is_err());
    }
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn admission_is_atomic_and_serializes_the_last_slot() {
    let c = catalog(2).await;
    let tenant = owner("one");
    let store = VectorStoreId::new("store");
    let create = |files| c.create_with_files(&tenant, &store, settings(), profile(), files);
    assert!(matches!(
        create(vec![file("a"); 501]).await,
        Err(CatalogError::LimitExceeded(LimitKind::InitialFiles))
    ));
    assert!(matches!(
        create(vec![file("a"); 3]).await,
        Err(CatalogError::LimitExceeded(LimitKind::StoreFiles))
    ));
    assert!(matches!(
        create(vec![file("a"), file("bad\0id")]).await,
        Err(CatalogError::AttachmentMissing)
    ));
    assert!(matches!(
        create(vec![file("a"); 2]).await,
        Err(CatalogError::Conflict { .. })
    ));
    assert!(matches!(
        c.get_store(&tenant, &store).await,
        Err(CatalogError::StoreMissing)
    ));
    assert!(c.claim_ingestion(LEASE).await.unwrap().is_none());
    let first = create(vec![file("a")]).await.unwrap();
    assert_eq!(first.status, StoreStatus::InProgress);
    assert_eq!(first.metadata, settings().metadata);
    assert_eq!(first.file_counts.in_progress, 1);
    assert!(matches!(
        c.attach_pending(&tenant, &store, file("a")).await,
        Err(CatalogError::Conflict { .. })
    ));
    assert!(matches!(
        c.get_store(&owner("other"), &store).await,
        Err(CatalogError::StoreMissing)
    ));
    let second = StateOwner::from_trusted_parts("one", "issuer-2", "another").unwrap();
    let (a, b) = tokio::join!(
        c.attach_pending(&second, &store, file("b")),
        c.attach_pending(&second, &store, file("c"))
    );
    assert!(matches!(
        (a, b),
        (Ok(_), Err(CatalogError::LimitExceeded(LimitKind::StoreFiles)))
            | (Err(CatalogError::LimitExceeded(LimitKind::StoreFiles)), Ok(_))
    ));
    assert_eq!(c.get_store(&tenant, &store).await.unwrap().file_counts.total, 2);
    for _ in 0..2 {
        let job = c.claim_ingestion(LEASE).await.unwrap().unwrap();
        assert_eq!(job.input.profile, profile());
        assert_eq!(
            &job.input.owner,
            if job.input.key.file_id == "a" { &tenant } else { &second }
        );
    }
    assert!(c.claim_ingestion(LEASE).await.unwrap().is_none());
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn admission_rechecks_expiry_after_counting_memberships() {
    let c = catalog(2).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    c.create_with_files(&user, &store, settings(), profile(), vec![file("a")])
        .await
        .unwrap();

    // Make the store due during the count, after the initial liveness check,
    // without sleeping or contending for the locked store row.
    let s = &c.stores;
    sqlx::raw_sql(AssertSqlSafe(format!(
        "ALTER TABLE {s}_attachments RENAME TO {s}_rows;
         CREATE FUNCTION {s}_expire() RETURNS boolean LANGUAGE SQL AS $$
             UPDATE {s} SET days=1, last_active_at={NOW}-86400 RETURNING true
         $$;
         CREATE VIEW {s}_attachments AS SELECT * FROM {s}_rows WHERE {s}_expire();"
    )))
    .execute(&c.pool)
    .await
    .unwrap();
    assert!(matches!(
        c.attach_pending(&user, &store, file("b")).await,
        Err(CatalogError::StoreExpired)
    ));

    // Expiry masks memberships, so verify rollback against the underlying rows.
    let sql = format!("SELECT revision, (SELECT count(*) FROM {s}_rows) FROM {s}");
    let state: (i64, i64) = sqlx::query_as(AssertSqlSafe(sql)).fetch_one(&c.pool).await.unwrap();
    assert_eq!(state, (1, 1));
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn attachment_mutations_recheck_expiry_after_liveness_check() {
    let c = catalog(1).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    c.create_with_files(&user, &store, settings(), profile(), vec![file("doc")])
        .await
        .unwrap();
    let job = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    let key = &job.input.key;

    // The liveness SELECT sees its original snapshot, but the next statement sees
    // a due store. Each rejected mutation rolls back the simulated expiry too.
    let s = &c.stores;
    sqlx::raw_sql(AssertSqlSafe(format!(
        "ALTER TABLE {s} RENAME TO {s}_rows;
         CREATE FUNCTION {s}_expire() RETURNS boolean LANGUAGE SQL AS $$
             UPDATE {s}_rows SET days=1, last_active_at={NOW}-86400 RETURNING true
         $$;
         CREATE VIEW {s} AS SELECT * FROM {s}_rows
         WHERE CASE WHEN current_query() LIKE 'SELECT revision,%' AND expires_at IS NULL
                    THEN {s}_expire() ELSE true END;"
    )))
    .execute(&c.pool)
    .await
    .unwrap();
    assert!(matches!(
        c.replace_attributes(&user, key, Some(Attributes::new())).await,
        Err(CatalogError::StoreExpired)
    ));
    assert!(matches!(
        c.replace_attributes(&user, key, None).await,
        Err(CatalogError::StoreExpired)
    ));
    assert!(matches!(
        c.hide_attachment(&user, key).await,
        Err(CatalogError::StoreExpired)
    ));

    let sql = format!(
        "SELECT revision, attributes IS NULL, cleanup_at IS NULL FROM {s}_rows
         CROSS JOIN {s}_attachments JOIN {s}_attempts USING (generation)"
    );
    let state: (i64, bool, bool) = sqlx::query_as(AssertSqlSafe(sql)).fetch_one(&c.pool).await.unwrap();
    assert_eq!(state, (1, true, true));
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn store_settings_reject_nul_without_applying_changes() {
    let c = catalog(1).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    for (name, description) in [("bad\0name", None), ("store", Some("bad\0description"))] {
        let bad = NewStoreSettings {
            name: name.into(),
            description: description.map(String::from),
            ..settings()
        };
        assert!(matches!(
            c.create_with_files(&user, &store, bad, profile(), vec![]).await,
            Err(CatalogError::InvalidSettings)
        ));
    }
    let valid = NewStoreSettings {
        name: r"literal\u0000".into(),
        ..settings()
    };
    let original = c
        .create_with_files(&user, &store, valid, profile(), vec![])
        .await
        .unwrap();
    assert_eq!(original.name, r"literal\u0000");
    let changes = StoreChanges {
        name: Change::Set("bad\0name".into()),
        metadata: Change::Clear,
        ..StoreChanges::default()
    };
    assert!(matches!(
        c.update_store(&user, &store, changes).await,
        Err(CatalogError::InvalidSettings)
    ));
    assert_eq!(c.get_store(&user, &store).await.unwrap(), original);
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn nul_store_ids_are_missing_for_reads_and_writes() {
    let c = catalog(1).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("foo\0bar");
    assert!(matches!(
        c.get_store(&user, &store).await,
        Err(CatalogError::StoreMissing)
    ));
    assert!(matches!(
        c.create_with_files(&user, &store, settings(), profile(), vec![]).await,
        Err(CatalogError::StoreMissing)
    ));
    assert!(matches!(
        c.update_store(&user, &store, StoreChanges::default()).await,
        Err(CatalogError::StoreMissing)
    ));
    assert!(matches!(
        c.hide_store(&user, &store).await,
        Err(CatalogError::StoreMissing)
    ));
    assert!(matches!(
        c.attach_pending(&user, &store, file("a")).await,
        Err(CatalogError::StoreMissing)
    ));
    let query = AttachmentListQuery {
        page: ListOptions::default(),
        status: None,
    };
    assert!(matches!(
        c.list_attachments(&user, &store, query).await,
        Err(CatalogError::StoreMissing)
    ));
    assert!(matches!(
        c.prepare_search(&user, &store, None).await,
        Err(CatalogError::StoreMissing)
    ));
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn nul_file_ids_are_missing_only_in_live_stores() {
    let c = catalog(2).await;
    let user = owner("tenant");
    let key = AttachmentKey {
        store_id: VectorStoreId::new(r"store\u0000"),
        file_id: "a\0b".into(),
    };
    let store = &key.store_id;
    let original = c
        .create_with_files(&user, store, settings(), profile(), vec![file("a")])
        .await
        .unwrap();
    assert!(matches!(
        c.get_attachment(&user, &key).await,
        Err(CatalogError::AttachmentMissing)
    ));
    assert!(matches!(
        c.published_content(&user, &key).await,
        Err(CatalogError::AttachmentMissing)
    ));
    assert!(matches!(
        c.replace_attributes(&user, &key, None).await,
        Err(CatalogError::AttachmentMissing)
    ));
    assert!(matches!(
        c.hide_attachment(&user, &key).await,
        Err(CatalogError::AttachmentMissing)
    ));
    assert!(matches!(
        c.attach_pending(&user, store, file(&key.file_id)).await,
        Err(CatalogError::AttachmentMissing)
    ));
    assert_eq!(c.get_store(&user, store).await.unwrap(), original);

    let mut claim = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    claim.input.key.file_id.push('\0');
    assert!(matches!(
        c.renew_ingestion(&claim, LEASE).await,
        Err(CatalogError::LeaseLost)
    ));
    assert!(matches!(
        c.finish_ingestion(&claim, PUBLICATION).await,
        Err(CatalogError::LeaseLost)
    ));

    assert!(matches!(
        c.get_attachment(&owner("other"), &key).await,
        Err(CatalogError::StoreMissing)
    ));
    execute(&c, "UPDATE {s} SET days=1, last_active_at=1").await;
    assert!(matches!(
        c.get_attachment(&user, &key).await,
        Err(CatalogError::StoreExpired)
    ));
    assert!(matches!(
        c.attach_pending(&user, store, file(&key.file_id)).await,
        Err(CatalogError::StoreExpired)
    ));
    c.hide_store(&user, store).await.unwrap();
    assert!(matches!(
        c.hide_attachment(&user, &key).await,
        Err(CatalogError::StoreMissing)
    ));
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn nul_cursors_report_their_side_for_stores_and_attachments() {
    let c = catalog(1).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    c.create_with_files(&user, &store, settings(), profile(), vec![file("file")])
        .await
        .unwrap();
    let stores = StoreListQuery {
        after: Some(VectorStoreId::new("store\0suffix")),
        ..StoreListQuery::default()
    };
    assert!(matches!(
        c.list_stores(&user, stores).await,
        Err(CatalogError::InvalidCursor(CursorSide::After))
    ));
    let attachments = AttachmentListQuery {
        page: ListOptions {
            before: Some("file\0suffix".into()),
            ..ListOptions::default()
        },
        status: None,
    };
    assert!(matches!(
        c.list_attachments(&user, &store, attachments).await,
        Err(CatalogError::InvalidCursor(CursorSide::Before))
    ));
}

#[test]
fn attribute_bindings_reject_nul_in_keys_and_values() {
    for json in [r#"{"bad\u0000key":true}"#, r#"{"color":"red","label":"a\u0000b"}"#] {
        let attrs: Attributes = serde_json::from_str(json).unwrap();
        assert!(matches!(
            attributes::encode(Some(&attrs)),
            Err(Failure::Catalog(CatalogError::InvalidAttributes))
        ));
    }
}

#[test]
fn attribute_bindings_preserve_absent_empty_and_literal_escapes() {
    assert_eq!(attributes::encode(None).unwrap(), None);
    for json in ["{}", r#"{"key\\u0000":"a\\u0000b","n":1,"active":true}"#] {
        let attrs: Attributes = serde_json::from_str(json).unwrap();
        assert_eq!(attributes::encode(Some(&attrs)).unwrap(), Some(Json(&attrs)));
    }
}

fn filter_leaves(key: &str, text: &str) -> [AttributeFilter; 2] {
    [
        AttributeFilter::Compare {
            key: key.into(),
            op: ComparisonOp::Eq,
            value: AttributeValue::Text(text.into()),
        },
        AttributeFilter::Membership {
            key: key.into(),
            op: MembershipOp::Nin,
            values: vec![MembershipValue::Number(1.into()), MembershipValue::Text(text.into())],
        },
    ]
}

fn nested_filters(key: &str, text: &str) -> [AttributeFilter; 2] {
    filter_leaves(key, text).map(|predicate| {
        // An empty conjunction is true, so SQL could skip the entire second branch.
        AttributeFilter::Or(vec![
            AttributeFilter::And(vec![]),
            AttributeFilter::And(vec![predicate]),
        ])
    })
}

#[test]
fn nested_filters_reject_nul_in_keys_and_operands() {
    for (key, text) in [("bad\0key", "red"), ("color", "bad\0value")] {
        for filter in nested_filters(key, text) {
            assert!(matches!(
                attributes::validate_filter(Some(&filter)),
                Err(Failure::Catalog(CatalogError::InvalidFilter))
            ));
        }
    }
}

#[test]
fn nested_filters_accept_literal_escapes_in_keys_and_operands() {
    for filter in nested_filters(r"key\u0000", r"a\u0000b") {
        attributes::validate_filter(Some(&filter)).unwrap();
    }
}

fn nested_and(leaf: AttributeFilter, levels: usize) -> AttributeFilter {
    (0..levels).fold(leaf, |child, _| AttributeFilter::And(vec![child]))
}

#[test]
fn filter_depth_accounts_for_request_and_membership_values() {
    let [compare, membership] = filter_leaves("color", "red");
    for (leaf, levels) in [(compare, 62), (membership, 61)] {
        let filter = nested_and(leaf, levels);
        attributes::validate_filter(Some(&filter)).unwrap();
        // One enclosing container, as in a JSON request.
        let json = serde_json::to_string(&[&filter]).unwrap();
        let [decoded] = serde_json::from_str::<[AttributeFilter; 1]>(&json).unwrap();
        assert_eq!(decoded, filter);

        let too_deep = AttributeFilter::Or(vec![filter]);
        assert!(matches!(
            attributes::validate_filter(Some(&too_deep)),
            Err(Failure::Catalog(CatalogError::InvalidFilter))
        ));
    }
}

#[test]
fn filter_binds_accumulate_across_branches_and_reserve_search_parameters() {
    let [compare, membership] = filter_leaves("color", "red");
    // 16,382 comparisons and two membership tests leave exactly three binds for the search.
    let filter = AttributeFilter::Or(vec![
        AttributeFilter::And(vec![compare; 16_382]),
        AttributeFilter::And(vec![membership.clone(); 2]),
    ]);
    attributes::validate_filter(Some(&filter)).unwrap();
    let too_many = AttributeFilter::And(vec![filter, membership]);
    assert!(matches!(
        attributes::validate_filter(Some(&too_many)),
        Err(Failure::Catalog(CatalogError::InvalidFilter))
    ));
}

fn decimal_attributes_and_filter() -> (Attributes, AttributeFilter) {
    // Without float_roundtrip, parsing this number rounds it to 0.1000000000000002.
    let value = AttributeValue::Number(serde_json::Number::from_f64(0.100_000_000_000_000_19).unwrap());
    let attrs = Attributes::from([("n".into(), value.clone())]);
    let filter = AttributeFilter::Compare {
        key: "n".into(),
        op: ComparisonOp::Eq,
        value,
    };
    (attrs, filter)
}

#[test]
fn decimal_attributes_and_filters_round_trip_through_json() {
    let (attrs, filter) = decimal_attributes_and_filter();
    let stored = serde_json::to_string(&attrs).unwrap();
    let predicate = serde_json::to_string(&filter).unwrap();
    assert_eq!(serde_json::from_str::<Attributes>(&stored).unwrap(), attrs);
    assert_eq!(serde_json::from_str::<AttributeFilter>(&predicate).unwrap(), filter);
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn decimal_attributes_survive_retrieval_and_match_equality_search() {
    let c = catalog(1).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    c.create_with_files(&user, &store, settings(), profile(), vec![])
        .await
        .unwrap();
    let (attrs, filter) = decimal_attributes_and_filter();
    let mut doc = file("doc");
    doc.attributes = Some(attrs.clone());
    let attached = c.attach_pending(&user, &store, doc).await.unwrap();
    assert_eq!(attached.attributes.as_ref(), Some(&attrs));
    let retrieved = c.get_attachment(&user, &attached.key).await.unwrap();
    assert_eq!(retrieved.attributes.as_ref(), Some(&attrs));

    let job = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    c.finish_ingestion(&job, PUBLICATION).await.unwrap();
    let ready = c.prepare_search(&user, &store, Some(&filter)).await.unwrap();
    c.replace_attributes(&user, &attached.key, Some(attrs)).await.unwrap();
    let hits = [job.generation.clone()].into();
    let found = ready.finish(hits, OnRevisionChange::Retry).await.unwrap();
    assert_eq!(found[&job.generation].attributes, attached.attributes);
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn initialization_preserves_quote_all_identifiers() {
    let url = std::env::var("DATABASE_URL").unwrap();
    // Run setup, initialization and the post-commit check on the same session.
    let pool = Box::pin(sqlx::postgres::PgPoolOptions::new().max_connections(1).connect(&url))
        .await
        .unwrap();
    sqlx::query("SET quote_all_identifiers = on")
        .execute(&pool)
        .await
        .unwrap();

    let name = format!("vs_{}", IdGenerator::new().generate(&SystemTimeSource));
    schema::initialize(&pool, &name).await.unwrap();

    let setting: String = sqlx::query_scalar("SHOW quote_all_identifiers")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(setting, "on");
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn initialization_rejects_missing_or_incorrect_expiry_expression() {
    let c = catalog(1).await;
    for alteration in [
        "ALTER TABLE {s} ALTER COLUMN expires_at DROP EXPRESSION",
        "ALTER TABLE {s} DROP COLUMN expires_at, ADD COLUMN expires_at BIGINT
         GENERATED ALWAYS AS (coalesce(created_at, last_active_at) + days * 86400) STORED",
    ] {
        execute(&c, alteration).await;
        let error = schema::initialize(&c.pool, &c.stores).await.unwrap_err();
        assert!(error.to_string().contains("expires_at"), "{error}");
    }
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn initialization_rejects_unsearchable_json_attributes() {
    let c = catalog(1).await;
    execute(&c, "ALTER TABLE {s}_attachments ALTER COLUMN attributes TYPE JSON").await;
    let error = schema::initialize(&c.pool, &c.stores).await.unwrap_err();
    assert!(error.to_string().contains("attributes has type 'json', expected JSONB"));
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn numeric_replacements_use_the_same_equality_as_search() {
    let c = catalog(1).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    c.create_with_files(&user, &store, settings(), profile(), vec![file("doc")])
        .await
        .unwrap();
    let job = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    c.finish_ingestion(&job, PUBLICATION).await.unwrap();
    let key = &job.input.key;
    // JSONB expands the exponent, so the number can come back as an integer.
    let float = |n| AttributeValue::Number(serde_json::Number::from_f64(n).unwrap());
    let large = 1_000_000_000_000_000_000_u64;
    let mut attrs = Attributes::from([
        ("n".into(), float(1e18)),
        ("unit".into(), AttributeValue::Number(1.into())),
    ]);
    let saved = c.replace_attributes(&user, key, Some(attrs.clone())).await.unwrap();
    assert_eq!(saved, c.get_attachment(&user, key).await.unwrap());
    let filter = AttributeFilter::Membership {
        key: "n".into(),
        op: MembershipOp::In,
        values: vec![MembershipValue::Number(large.into())],
    };
    let ready = c.prepare_search(&user, &store, Some(&filter)).await.unwrap();
    assert_eq!(
        c.replace_attributes(&user, key, Some(attrs.clone())).await.unwrap(),
        saved
    );
    attrs.insert("unit".into(), float(1.0));
    assert_eq!(
        c.replace_attributes(&user, key, Some(attrs.clone())).await.unwrap(),
        saved
    );
    let hits = || [job.generation.clone()].into();
    let found = ready.finish(hits(), OnRevisionChange::Retry).await.unwrap();
    assert_eq!(found[&job.generation].attributes, saved.attributes);

    // Adjacent integers at this magnitude would compare equal as f64.
    let prepared = c.prepare_search(&user, &store, Some(&filter)).await.unwrap();
    attrs.insert("n".into(), AttributeValue::Number((large + 1).into()));
    c.replace_attributes(&user, key, Some(attrs)).await.unwrap();
    assert!(matches!(
        prepared.finish(hits(), OnRevisionChange::Retry).await,
        Err(CatalogError::SearchRevisionChanged)
    ));
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn invalid_attributes_never_poison_unrelated_searches() {
    let c = catalog(2).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    let mut attrs = Attributes::from([
        ("color".into(), AttributeValue::Text("red".into())),
        ("other".into(), AttributeValue::Text(r"\u0000".into())),
    ]);
    let mut good = file("good");
    good.attributes = Some(attrs.clone());
    attrs.insert("other".into(), AttributeValue::Text("a\0b".into()));
    let mut bad = file("bad");
    bad.attributes = Some(attrs.clone());
    let create = |files| c.create_with_files(&user, &store, settings(), profile(), files);
    assert!(matches!(
        create(vec![good.clone(), bad]).await,
        Err(CatalogError::InvalidAttributes)
    ));
    create(vec![good]).await.unwrap();
    let job = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    c.finish_ingestion(&job, PUBLICATION).await.unwrap();
    let filter = AttributeFilter::Compare {
        key: "color".into(),
        op: ComparisonOp::Eq,
        value: AttributeValue::Text("red".into()),
    };
    let ready = c.prepare_search(&user, &store, Some(&filter)).await.unwrap();
    let mut bad = file("bad-key");
    bad.attributes = Some(Attributes::from([("bad\0key".into(), AttributeValue::Boolean(true))]));
    assert!(matches!(
        c.attach_pending(&user, &store, bad).await,
        Err(CatalogError::InvalidAttributes)
    ));
    assert!(matches!(
        c.replace_attributes(&user, &job.input.key, Some(attrs)).await,
        Err(CatalogError::InvalidAttributes)
    ));
    let hits = [job.generation.clone()].into();
    let found = ready.finish(hits, OnRevisionChange::Retry).await.unwrap();
    assert_eq!(
        found[&job.generation].attributes.as_ref().unwrap()["other"],
        AttributeValue::Text(r"\u0000".into())
    );
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn preparation_rejects_nul_in_nested_filter_keys_and_operands() {
    let c = catalog(1).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    c.create_with_files(&user, &store, settings(), profile(), vec![])
        .await
        .unwrap();
    for (key, text) in [("bad\0key", "red"), ("color", "bad\0value")] {
        for filter in nested_filters(key, text) {
            assert!(matches!(
                c.prepare_search(&user, &store, Some(&filter)).await,
                Err(CatalogError::InvalidFilter)
            ));
        }
    }
}

#[tokio::test]
async fn preparation_rejects_oversized_filters_before_database_access() {
    let c = Catalog {
        pool: sqlx::PgPool::connect_lazy_with(sqlx::postgres::PgConnectOptions::new()),
        stores: Arc::default(),
        capacity: 0,
        lifetime: 0,
        retention: 0,
        messages: Arc::default(),
        redact_url: Arc::default(),
    };
    c.close().await; // Any attempt to open a snapshot would return a backend error.
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    let [compare, membership] = filter_leaves("color", "red");
    for filter in [nested_and(membership, 64), AttributeFilter::And(vec![compare; 16_384])] {
        assert!(matches!(
            c.prepare_search(&user, &store, Some(&filter)).await,
            Err(CatalogError::InvalidFilter)
        ));
    }
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn publication_search_detach_and_replay() {
    let c = catalog(1).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    let key = AttachmentKey {
        store_id: store.clone(),
        file_id: "doc".into(),
    };
    let attrs = Attributes::from([
        ("n".into(), AttributeValue::Number(u64::MAX.into())),
        ("color".into(), AttributeValue::Text("red".into())),
    ]);
    let mut doc = file("doc");
    doc.attributes = Some(attrs.clone());
    c.create_with_files(&user, &store, settings(), profile(), vec![doc])
        .await
        .unwrap();
    assert!(matches!(
        c.published_content(&user, &key).await,
        Err(CatalogError::ContentNotReady(FileStatus::InProgress))
    ));
    let filter = AttributeFilter::And(vec![
        AttributeFilter::Compare {
            key: "n".into(),
            op: ComparisonOp::Gt,
            value: AttributeValue::Number((u64::MAX - 1).into()),
        },
        AttributeFilter::Or(vec![AttributeFilter::Membership {
            key: "color".into(),
            op: MembershipOp::In,
            values: vec![MembershipValue::Text("red".into())],
        }]),
    ]);
    let prepare = || c.prepare_search(&user, &store, Some(&filter));
    let stale = prepare().await.unwrap();
    let job = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    let mut pending = stale.generations().open().await.unwrap();
    c.renew_ingestion(&job, LEASE).await.unwrap();
    c.finish_ingestion(&job, PUBLICATION).await.unwrap();
    c.finish_ingestion(&job, PUBLICATION).await.unwrap();
    assert!(matches!(
        c.finish_ingestion(&job, IngestionOutcome::RetryAfter(Duration::ZERO))
            .await,
        Err(CatalogError::Conflict { .. })
    ));
    let content = c.published_content(&user, &key).await.unwrap();
    assert_eq!(content.generation, job.generation);
    assert_eq!(content.manifest, MANIFEST);
    // A second open sees the publication, but the first keeps its snapshot.
    let mut eligible = stale.generations().open().await.unwrap();
    assert_eq!(pending.try_next().await.unwrap(), None);
    assert_eq!(eligible.try_next().await.unwrap().as_ref(), Some(&job.generation));
    assert_eq!(eligible.try_next().await.unwrap(), None);
    assert!(matches!(
        stale.finish(HashSet::new(), OnRevisionChange::Retry).await,
        Err(CatalogError::SearchRevisionChanged)
    ));
    let published = c.get_store(&user, &store).await.unwrap();
    assert_eq!(published.last_active_at, None);
    assert_eq!(published.usage_bytes, 101);
    assert_eq!(published.file_counts.completed, 1);
    assert!(matches!(
        c.prepare_search(&owner("another"), &store, Some(&filter)).await,
        Err(CatalogError::StoreMissing)
    ));
    let ready = prepare().await.unwrap();
    assert_eq!(ready.profile, profile());
    let concurrent = prepare().await.unwrap();
    let hits = || [job.generation.clone()].into();
    c.replace_attributes(&user, &key, Some(attrs.clone())).await.unwrap();
    let found = ready.finish(hits(), OnRevisionChange::Retry).await.unwrap();
    assert_eq!(found[&job.generation].filename, "doc.txt");
    assert_eq!(found[&job.generation].attributes, Some(attrs));
    // A successful finish updates activity, not the search revision.
    assert_eq!(concurrent.finish(hits(), OnRevisionChange::Retry).await.unwrap(), found);

    let retry = prepare().await.unwrap();
    c.replace_attributes(&user, &key, None).await.unwrap();
    let mut filtered = retry.generations().open().await.unwrap();
    assert_eq!(filtered.try_next().await.unwrap(), None);
    assert!(
        retry
            .finish(hits(), OnRevisionChange::ReturnCurrentlyEligible)
            .await
            .unwrap()
            .is_empty()
    );
    c.hide_attachment(&user, &key).await.unwrap();
    assert!(matches!(
        c.published_content(&user, &key).await,
        Err(CatalogError::AttachmentMissing)
    ));
    let empty = c.get_store(&user, &store).await.unwrap();
    assert_eq!(empty.usage_bytes, 0);
    assert!(empty.last_active_at.is_some());
    let cleanup = c.claim_cleanup(LEASE).await.unwrap().unwrap();
    assert_eq!(cleanup.generation, job.generation);
    c.finish_cleanup(&cleanup).await.unwrap();
    c.finish_ingestion(&job, PUBLICATION).await.unwrap();
    assert!(c.claim_cleanup(LEASE).await.unwrap().is_none());
    assert_eq!(
        c.attach_pending(&user, &store, file("doc")).await.unwrap().state,
        AttachmentState::InProgress
    );
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL and pgvector"]
async fn pgvector_filters_before_ranking_with_independent_databases() {
    // Neither database needs access to the other's pool or schema.
    let c: Arc<dyn VectorStoreCatalog> = Arc::new(catalog(2).await);
    let name = format!("vi_{}", IdGenerator::new().generate(&SystemTimeSource));
    let index = PgVectorIndex::for_test(&name).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    let mut eligible = file("eligible");
    eligible.attributes = Some([("include".into(), AttributeValue::Boolean(true))].into());
    let profile = EmbeddingProfile {
        dimensions: 2,
        ..profile()
    };
    for (tenant, id) in [
        (&user, &store),
        (&user, &VectorStoreId::new("other")),
        (&owner("other"), &store),
    ] {
        c.create_with_files(
            tenant,
            id,
            settings(),
            profile.clone(),
            vec![eligible.clone(), file("excluded")],
        )
        .await
        .unwrap();
    }
    let key = AttachmentKey {
        store_id: store.clone(),
        file_id: eligible.file_id,
    };
    let query = vec![1.0, 0.0];
    let mut all_generations = HashSet::new();
    while let Some(job) = c.claim_ingestion(LEASE).await.unwrap() {
        all_generations.insert(job.generation.clone());
        // Every ineligible chunk is a better match than the only eligible one.
        let target = job.input.owner == user && job.input.key == key;
        let item = EmbeddedChunk {
            chunk: Chunk {
                ordinal: 0,
                start_byte: 0,
                text: "x".into(),
            },
            vector: if target { vec![0.0, 1.0] } else { query.clone() },
        };
        index.put_chunks(&job.generation, vec![item]).await.unwrap();
        let usage = index.seal(&job.generation).await.unwrap();
        let outcome = IngestionOutcome::Publish {
            usage_bytes: usage.bytes,
            manifest: ContentManifest {
                chunk_count: 1,
                parsed_text_bytes: 1,
            },
        };
        c.finish_ingestion(&job, outcome).await.unwrap();
    }
    let filter = AttributeFilter::Compare {
        key: "include".into(),
        op: ComparisonOp::Eq,
        value: AttributeValue::Boolean(true),
    };
    let prepared = c.prepare_search(&user, &store, Some(&filter)).await.unwrap();
    let hit = index.nearest(prepared.generations(), &query, 1).await.unwrap();
    assert_eq!(hit.len(), 1);
    let content = c.published_content(&user, &key).await.unwrap();
    assert_eq!(hit[0].generation, content.generation);
    assert_eq!(hit[0].score.get(), 0.5);
    let second = index.nearest(prepared.generations(), &vec![0.0, 1.0], 1).await.unwrap();
    assert_eq!(second[0].generation, content.generation);
    assert_eq!(second[0].score.get(), 1.0);
    // Even if given unrelated hits, the bound finalizer cannot disclose them.
    let found = prepared.finish(all_generations, OnRevisionChange::Retry).await.unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[&content.generation].file_id, key.file_id);
    let next = c.prepare_search(&user, &store, Some(&filter)).await.unwrap();
    c.replace_attributes(&user, &key, None).await.unwrap();
    assert!(index.nearest(next.generations(), &query, 1).await.unwrap().is_empty());
    assert_eq!(
        index
            .open_chunks(&content.generation)
            .await
            .unwrap()
            .try_next()
            .await
            .unwrap(),
        Some(hit[0].chunk.clone())
    );
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn publication_rejects_store_usage_overflow_atomically() {
    let c = catalog(2).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    c.create_with_files(&user, &store, settings(), profile(), vec![file("a"), file("b")])
        .await
        .unwrap();
    let publish = |usage_bytes| IngestionOutcome::Publish {
        usage_bytes,
        manifest: MANIFEST,
    };
    let first = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    let second = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    c.finish_ingestion(&first, publish(u64::MAX)).await.unwrap();
    let ready = c.prepare_search(&user, &store, None).await.unwrap();

    assert!(matches!(
        c.finish_ingestion(&second, publish(1)).await,
        Err(CatalogError::Backend(_))
    ));
    let record = c.get_store(&user, &store).await.unwrap();
    assert_eq!(record.usage_bytes, u64::MAX);
    assert_eq!(record.file_counts.completed, 1);
    assert_eq!(record.file_counts.in_progress, 1);
    let page = c.list_stores(&user, StoreListQuery::default()).await.unwrap();
    assert_eq!(page.items, [record]);
    // The failed publication did not advance the search revision.
    ready.finish(HashSet::new(), OnRevisionChange::Retry).await.unwrap();

    // No receipt was committed, so the same lease can publish a fitting outcome.
    c.finish_ingestion(&second, publish(0)).await.unwrap();
}

/// Set deadlines in the database rather than sleeping or substituting a process clock.
async fn execute(c: &Catalog, sql: &str) {
    sqlx::query(AssertSqlSafe(sql.replace("{s}", &c.stores)))
        .execute(&c.pool)
        .await
        .unwrap();
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn lease_loss_retry_and_failure_receipts_survive_reclaim_and_restart() {
    let c = catalog(1).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    c.create_with_files(&user, &store, settings(), profile(), vec![file("doc")])
        .await
        .unwrap();
    let lost = c.claim_ingestion(Duration::ZERO).await.unwrap().unwrap();
    assert!(matches!(
        c.renew_ingestion(&lost, LEASE).await,
        Err(CatalogError::LeaseLost)
    ));
    let retry = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    assert_ne!(lost.generation, retry.generation);
    assert!(matches!(
        c.finish_ingestion(&lost, PUBLICATION).await,
        Err(CatalogError::LeaseLost)
    ));
    let cleanup = c.claim_cleanup(Duration::ZERO).await.unwrap().unwrap();
    assert_eq!(cleanup.generation, lost.generation);
    let replacement = c.claim_cleanup(LEASE).await.unwrap().unwrap();
    assert_ne!(cleanup.lease, replacement.lease);
    assert!(matches!(c.finish_cleanup(&cleanup).await, Err(CatalogError::LeaseLost)));
    c.finish_cleanup(&replacement).await.unwrap();
    let backoff = IngestionOutcome::RetryAfter(LEASE);
    c.finish_ingestion(&retry, backoff.clone()).await.unwrap();
    assert!(c.claim_ingestion(LEASE).await.unwrap().is_none());
    execute(&c, "UPDATE {s}_attachments SET run_at=statement_timestamp()").await;
    let job = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    c.finish_ingestion(&retry, backoff).await.unwrap();
    let failure = IngestionFailure {
        code: IngestionFailureCode::InvalidFile,
        message: SafeClientMessage("Invalid document."),
    };
    c.finish_ingestion(&job, IngestionOutcome::Fail(failure)).await.unwrap();
    let other = connect(&c.stores, 1).await;
    other.register_failure_message(failure.message);
    let key = &job.input.key;
    assert_eq!(
        other.get_attachment(&user, key).await.unwrap().state,
        AttachmentState::Failed { last_error: failure }
    );
    assert!(matches!(
        other.attach_pending(&user, &store, file("another")).await,
        Err(CatalogError::LimitExceeded(LimitKind::StoreFiles))
    ));
    execute(&c, "UPDATE {s}_attachments SET detach_at=1").await;
    other
        .finish_ingestion(&job, IngestionOutcome::Fail(failure))
        .await
        .unwrap();
    assert_eq!(other.sweep_due_attachments(1).await.unwrap(), 1);
    assert!(matches!(
        c.get_attachment(&user, key).await,
        Err(CatalogError::AttachmentMissing)
    ));
    c.attach_pending(&user, &store, file("doc")).await.unwrap();
    let stale = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    c.hide_attachment(&user, key).await.unwrap();
    c.attach_pending(&user, &store, file("doc")).await.unwrap();
    assert!(matches!(
        c.finish_ingestion(&stale, PUBLICATION).await,
        Err(CatalogError::LeaseLost)
    ));
    assert_eq!(other.sweep_due_attachments(1).await.unwrap(), 0);
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn deadline_fences_ingestion_and_timeout_starts_fresh_retention() {
    let c = catalog(2).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    c.create_with_files(&user, &store, settings(), profile(), vec![file("a"), file("b")])
        .await
        .unwrap();
    let job = c.claim_ingestion(Duration::from_secs(1000)).await.unwrap().unwrap();
    let sql = format!(
        "SELECT bool_and(ingestion_deadline=created_at+120 AND run_at<=to_timestamp(ingestion_deadline)) FROM {}_attachments",
        c.stores
    );
    assert!(
        sqlx::query_scalar::<_, bool>(AssertSqlSafe(sql))
            .fetch_one(&c.pool)
            .await
            .unwrap()
    );
    execute(
        &c,
        "UPDATE {s}_attachments SET ingestion_deadline=CASE WHEN generation IS NULL THEN 2 ELSE 1 END",
    )
    .await;
    assert!(c.claim_ingestion(LEASE).await.unwrap().is_none());
    assert!(matches!(
        c.finish_ingestion(&job, PUBLICATION).await,
        Err(CatalogError::LeaseLost)
    ));
    assert!(matches!(
        c.finish_ingestion(&job, IngestionOutcome::RetryAfter(Duration::ZERO))
            .await,
        Err(CatalogError::LeaseLost)
    ));
    assert!(matches!(
        c.renew_ingestion(&job, LEASE).await,
        Err(CatalogError::LeaseLost)
    ));
    assert_eq!(c.sweep_due_attachments(0).await.unwrap(), 0);
    assert_eq!(c.sweep_due_attachments(1).await.unwrap(), 1);
    assert_eq!(
        c.get_attachment(&user, &job.input.key).await.unwrap().state,
        AttachmentState::Failed {
            last_error: IngestionFailure::TIMEOUT
        }
    );
    assert_eq!(
        c.claim_cleanup(LEASE).await.unwrap().unwrap().generation,
        job.generation
    );
    assert_eq!(c.sweep_due_attachments(10).await.unwrap(), 1);
    assert_eq!(c.sweep_due_attachments(10).await.unwrap(), 0);
    let full = c.get_store(&user, &store).await.unwrap();
    assert_eq!(full.status, StoreStatus::Completed);
    assert_eq!(full.file_counts.failed, 2);
    execute(&c, "UPDATE {s}_attachments SET detach_at=1").await;
    assert_eq!(c.sweep_due_attachments(2).await.unwrap(), 2);
    assert_eq!(c.get_store(&user, &store).await.unwrap().file_counts.total, 0);
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn expiry_masks_memberships_and_blocks_activity_before_sweep() {
    let c = catalog(2).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    let expiration = ExpirationPolicy {
        days: IntegerIn::new(1).unwrap(),
    };
    let mut initial = settings();
    initial.expiration = Some(expiration);
    let created = c
        .create_with_files(&user, &store, initial.clone(), profile(), vec![file("a"), file("b")])
        .await
        .unwrap();
    assert_eq!(created.expires_at, Some(created.created_at + 86400));
    let published = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    c.finish_ingestion(&published, PUBLICATION).await.unwrap();
    let pending = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    let prepared = c.prepare_search(&user, &store, None).await.unwrap();
    prepared.finish(HashSet::new(), OnRevisionChange::Retry).await.unwrap();
    let active = c.get_store(&user, &store).await.unwrap();
    assert_eq!(active.expires_at, Some(active.last_active_at.unwrap() + 86400));
    let in_flight = c.prepare_search(&user, &store, None).await.unwrap();
    execute(&c, "UPDATE {s} SET last_active_at=1").await;
    let overdue = c.get_store(&user, &store).await.unwrap();
    assert_eq!(overdue.status, StoreStatus::Expired);
    assert_eq!(overdue.usage_bytes, 0);
    assert_eq!(overdue.file_counts.total, 0);
    assert!(matches!(
        in_flight.generations().open().await,
        Err(CatalogError::StoreExpired)
    ));
    assert!(matches!(
        in_flight.finish(HashSet::new(), OnRevisionChange::Retry).await,
        Err(CatalogError::StoreExpired)
    ));
    assert!(matches!(
        c.published_content(&user, &published.input.key).await,
        Err(CatalogError::StoreExpired)
    ));
    assert!(matches!(
        c.attach_pending(&user, &store, file("c")).await,
        Err(CatalogError::StoreExpired)
    ));
    assert!(matches!(
        c.finish_ingestion(&pending, PUBLICATION).await,
        Err(CatalogError::LeaseLost)
    ));
    let revive = StoreChanges {
        name: Change::Clear,
        metadata: Change::Clear,
        expiration: Change::Clear,
    };
    assert!(matches!(
        c.update_store(&user, &store, revive).await,
        Err(CatalogError::StoreExpired)
    ));
    assert_eq!(c.get_store(&user, &store).await.unwrap(), overdue);
    assert_eq!(c.expire_due_stores(1).await.unwrap(), 0);
    for _ in 0..2 {
        c.claim_cleanup(LEASE).await.unwrap().unwrap();
    }
    assert!(c.claim_cleanup(LEASE).await.unwrap().is_none());
    c.hide_store(&user, &store).await.unwrap();
    assert!(matches!(
        c.hide_store(&user, &store).await,
        Err(CatalogError::StoreMissing)
    ));
    c.finish_ingestion(&published, PUBLICATION).await.unwrap();
    let another = VectorStoreId::new("another");
    c.create_with_files(&user, &another, settings(), profile(), vec![file("a")])
        .await
        .unwrap();
    c.create_with_files(&user, &VectorStoreId::new("sweep"), initial, profile(), vec![])
        .await
        .unwrap();
    execute(&c, "UPDATE {s} SET created_at=1").await;
    let patch = StoreChanges {
        name: Change::Clear,
        metadata: Change::Clear,
        expiration: Change::Set(expiration),
    };
    let changed = c.update_store(&user, &another, patch).await.unwrap();
    assert_eq!(changed.name, "");
    assert_eq!(changed.metadata, None);
    assert_eq!(changed.status, StoreStatus::Expired);
    assert_eq!(c.expire_due_stores(0).await.unwrap(), 0);
    assert_eq!(c.expire_due_stores(1).await.unwrap(), 1);
    assert_eq!(c.expire_due_stores(1).await.unwrap(), 0);
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn pages_are_adjacent_and_cursors_are_tenant_and_store_local() {
    let c = catalog(5).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("e");
    let ids = ["a", "b", "c", "d", "e"];
    for id in ids {
        let files = if id == "e" {
            ids.into_iter().map(file).collect()
        } else {
            vec![]
        };
        c.create_with_files(&user, &VectorStoreId::new(id), settings(), profile(), files)
            .await
            .unwrap();
    }
    c.create_with_files(&owner("other"), &store, settings(), profile(), vec![])
        .await
        .unwrap();
    let limit = IntegerIn::new(2).unwrap();
    let page = StoreListQuery {
        limit,
        order: SortDirection::Asc,
        before: Some(store.clone()),
        after: None,
    };
    let stores = c.list_stores(&user, page).await.unwrap();
    assert!(stores.has_more);
    assert_eq!(
        stores.items.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
        ["c", "d"]
    );
    let other = StoreListQuery {
        after: Some(VectorStoreId::new("c")),
        ..StoreListQuery::default()
    };
    assert!(matches!(
        c.list_stores(&owner("other"), other).await,
        Err(CatalogError::InvalidCursor(CursorSide::After))
    ));
    let page = ListOptions {
        limit,
        before: Some("a".into()),
        ..ListOptions::default()
    };
    let query = AttachmentListQuery {
        page,
        status: Some(FileStatus::InProgress),
    };
    assert!(matches!(
        c.list_attachments(&user, &VectorStoreId::new("d"), query.clone()).await,
        Err(CatalogError::InvalidCursor(CursorSide::Before))
    ));
    let members = c.list_attachments(&user, &store, query).await.unwrap();
    assert!(members.has_more);
    assert_eq!(
        members.items.iter().map(|m| m.key.file_id.as_str()).collect::<Vec<_>>(),
        ["c", "b"]
    );
    let job = c.claim_ingestion(LEASE).await.unwrap().unwrap();
    c.finish_ingestion(&job, PUBLICATION).await.unwrap();
    let query = AttachmentListQuery {
        page: ListOptions::default(),
        status: Some(FileStatus::Completed),
    };
    let only = c.list_attachments(&user, &store, query).await.unwrap();
    assert_eq!(only.items.len(), 1);
    assert_eq!(only.items[0].key, job.input.key);
    assert!(!only.has_more);
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL via DATABASE_URL"]
async fn detach_racing_publication_always_retires_the_generation() {
    let c = catalog(1).await;
    let user = owner("tenant");
    let store = VectorStoreId::new("store");
    c.create_with_files(&user, &store, settings(), profile(), vec![file("doc")])
        .await
        .unwrap();
    let (a, b) = tokio::join!(c.claim_ingestion(LEASE), c.claim_ingestion(LEASE));
    let (a, b) = (a.unwrap(), b.unwrap());
    assert_ne!(a.is_some(), b.is_some());
    let job = a.or(b).unwrap();
    let key = &job.input.key;
    let (published, detached) = tokio::join!(c.finish_ingestion(&job, PUBLICATION), c.hide_attachment(&user, key));
    detached.unwrap();
    assert!(matches!(published, Ok(()) | Err(CatalogError::LeaseLost)));
    assert!(matches!(
        c.published_content(&user, key).await,
        Err(CatalogError::AttachmentMissing)
    ));
    let empty = c.get_store(&user, &store).await.unwrap();
    assert_eq!(empty.file_counts.total, 0);
    assert_eq!(empty.usage_bytes, 0);
    let cleanup = c.claim_cleanup(LEASE).await.unwrap().unwrap();
    assert_eq!(cleanup.generation, job.generation);
    c.finish_cleanup(&cleanup).await.unwrap();
    assert!(c.claim_cleanup(LEASE).await.unwrap().is_none());
    let replacement = c.attach_pending(&user, &store, file("doc")).await.unwrap();
    let replay = c.finish_ingestion(&job, PUBLICATION).await;
    assert_eq!(replay.is_ok(), published.is_ok());
    assert_eq!(c.get_attachment(&user, key).await.unwrap(), replacement);
}
