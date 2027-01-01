// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Exercise the default search protocol across both database boundaries.

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use praxis_ai_store::{
    SslMode, StateOwner,
    vector_stores::{AttachmentPolicy, IngestionOutcome, NewStoreSettings},
};
use praxis_ai_store_backends::{PgTlsConfig, PgVectorIndex, PostgresVectorStoreCatalog};
use praxis_core::{id::IdGenerator, time::SystemTimeSource};

use crate::openai::vector_stores::{
    AttachmentKey, AttributeFilter, AttributeValue, Candidate, Chunk, ChunkSizes, ComparisonOp, ContentManifest,
    DefaultSearcher, EmbeddedChunk, Embedder, EmbeddingProfile, EmbeddingResult, EmbeddingVector, IntegerIn, ModelId,
    NewAttachment, NonEmptyList, Operation, ProfileId, Ranker, RerankError, RerankResult, Reranker, RewriteResult,
    Rewriter, Score, SearchLimits, SearchRequest, Searcher as _, ServiceError, TokenizerId, VectorIndex as _,
    VectorStoreCatalog, VectorStoreId,
};

/// The two queries retrieve different top hits, with one overlapping chunk.
struct Queries;

#[async_trait]
impl Embedder for Queries {
    async fn embed(&self, profile: &EmbeddingProfile, texts: &[&str]) -> EmbeddingResult<Vec<EmbeddingVector>> {
        assert_eq!(profile.dimensions, 2);
        match texts {
            ["one"] => Ok(vec![vec![1.0, 0.0]]),
            ["one", "two"] => Ok(vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
            _ => panic!("unexpected queries"),
        }
    }
}

/// Change eligibility after retrieval but before each attempt's finalization.
struct ChangeDuringRanking {
    catalog: Arc<dyn VectorStoreCatalog>,
    owner: StateOwner,
    store: VectorStoreId,
}

#[async_trait]
impl Reranker for ChangeDuringRanking {
    async fn rerank(&self, _: &NonEmptyList<String>, _: Ranker, candidates: &[Candidate]) -> RerankResult<Vec<Score>> {
        assert!(
            self.catalog
                .get_store(&self.owner, &self.store)
                .await
                .unwrap()
                .last_active_at
                .is_none()
        );
        assert!(candidates.iter().all(|hit| hit.score.get() == 1.0));
        let file_id = match candidates.len() {
            3 => "a", // The first attempt must retry without recording activity.
            2 => "b", // The retry must drop this hit, not retry again.
            _ => panic!("unexpected candidates or additional retry"),
        };
        let key = AttachmentKey {
            store_id: self.store.clone(),
            file_id: file_id.into(),
        };
        self.catalog.replace_attributes(&self.owner, &key, None).await.unwrap();
        Ok(candidates.iter().map(|hit| hit.score).collect())
    }
}

fn tls() -> PgTlsConfig<'static> {
    PgTlsConfig {
        ssl_mode: Some(SslMode::Disable),
        ..PgTlsConfig::default()
    }
}

async fn empty_index() -> Arc<PgVectorIndex> {
    let url = std::env::var("PGVECTOR_DATABASE_URL")
        .or_else(|_| std::env::var("DATABASE_URL"))
        .unwrap();
    let table = format!("vi_{}", IdGenerator::new().generate(&SystemTimeSource));
    Arc::new(PgVectorIndex::new(&url, &table, &tls(), None).await.unwrap())
}

/// Publish three files: `one` matches a, and `two` matches b and c.
async fn fixture() -> (DefaultSearcher, StateOwner, VectorStoreId, SearchRequest) {
    let url = std::env::var("DATABASE_URL").unwrap();
    let suffix = IdGenerator::new().generate(&SystemTimeSource);
    let policy = AttachmentPolicy {
        max_ingestion_lifetime: 120.try_into().unwrap(),
        failed_attachment_retention: 60.try_into().unwrap(),
    };
    let catalog: Arc<dyn VectorStoreCatalog> = Arc::new(
        PostgresVectorStoreCatalog::new(&url, &format!("vs_{suffix}"), &tls(), None, 3, policy)
            .await
            .unwrap(),
    );
    let index = empty_index().await;
    let owner = StateOwner::from_trusted_parts("tenant", "issuer", "subject").unwrap();
    let store = VectorStoreId::new("store");
    let settings = NewStoreSettings {
        name: "store".into(),
        description: None,
        metadata: None,
        expiration: None,
    };
    let profile = EmbeddingProfile {
        id: ProfileId("profile".into()),
        model: ModelId("model".into()),
        dimensions: 2,
        tokenizer: TokenizerId("tokenizer".into()),
    };
    let files = ["a", "b", "c"]
        .into_iter()
        .map(|id| NewAttachment {
            file_id: id.into(),
            filename: format!("{id}.txt"),
            attributes: Some([("visible".into(), AttributeValue::Boolean(true))].into()),
            chunking: ChunkSizes::AUTO,
        })
        .collect();
    catalog
        .create_with_files(&owner, &store, settings, profile, files)
        .await
        .unwrap();
    while let Some(job) = catalog.claim_ingestion(Duration::from_secs(60)).await.unwrap() {
        let text = job.input.key.file_id.clone();
        let item = EmbeddedChunk {
            vector: if text == "a" { vec![1.0, 0.0] } else { vec![0.0, 1.0] },
            chunk: Chunk {
                ordinal: 0,
                start_byte: 0,
                text,
            },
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
        catalog.finish_ingestion(&job, outcome).await.unwrap();
    }
    let searcher = DefaultSearcher {
        catalog,
        index,
        embedder: Arc::new(Queries),
        limits: SearchLimits::default(),
        rewriter: None,
        reranker: None,
    };
    let request = SearchRequest {
        queries: NonEmptyList::new(vec!["one".into(), "two".into()]).unwrap(),
        filter: Some(AttributeFilter::Compare {
            key: "visible".into(),
            op: ComparisonOp::Eq,
            value: AttributeValue::Boolean(true),
        }),
        rewrite_query: false,
        ranker: Ranker::Auto,
        score_threshold: Score::default(),
        max_results: IntegerIn::new(2).unwrap(),
    };
    (searcher, owner, store, request)
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL and pgvector"]
async fn wrong_index_prefix_fails_search_without_recording_activity() {
    let (mut searcher, owner, store, request) = fixture().await;
    searcher.index = empty_index().await;
    assert!(matches!(
        searcher.search(&owner, &store, request).await,
        Err(ServiceError::Backend { .. })
    ));
    assert!(
        searcher
            .catalog
            .get_store(&owner, &store)
            .await
            .unwrap()
            .last_active_at
            .is_none()
    );
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL and pgvector"]
async fn multi_query_search_reprepares_once_and_rechecks_the_ranked_hits() {
    let (mut searcher, owner, store, request) = fixture().await;
    searcher.reranker = Some(Arc::new(ChangeDuringRanking {
        catalog: Arc::clone(&searcher.catalog),
        owner: owner.clone(),
        store: store.clone(),
    }));
    let page = searcher.search(&owner, &store, request).await.unwrap();
    assert_eq!(page.queries_used.as_slice(), ["one", "two"]);
    assert_eq!(page.matches.len(), 1);
    assert_eq!(page.matches[0].file.filename, "c.txt");
    assert_eq!(page.matches[0].content[0].text, "c");
    assert!(
        searcher
            .catalog
            .get_store(&owner, &store)
            .await
            .unwrap()
            .last_active_at
            .is_some()
    );
}

/// Expand a single query. Oversized inputs must fail before reaching this stage.
struct Expand;

#[async_trait]
impl Rewriter for Expand {
    async fn rewrite(&self, queries: &NonEmptyList<String>) -> RewriteResult<NonEmptyList<String>> {
        assert_eq!(queries.as_slice(), ["one"]);
        Ok(NonEmptyList::new(vec!["one".into(), "two".into()]).unwrap())
    }
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL and pgvector"]
async fn both_limits_apply_before_and_after_rewriting() {
    let (mut searcher, owner, store, mut request) = fixture().await;
    searcher.rewriter = Some(Arc::new(Expand));
    request.rewrite_query = true;
    for (queries, candidates, field) in [(1, 4, "query"), (2, 3, "max_num_results")] {
        searcher.limits.max_queries = queries;
        searcher.limits.max_candidate_retrievals = candidates;
        for input in [vec!["one".into(), "two".into()], vec!["one".into()]] {
            request.queries = NonEmptyList::new(input).unwrap();
            let result = searcher.search(&owner, &store, request.clone()).await;
            assert!(matches!(result, Err(ServiceError::InvalidField { field: name, .. }) if name == field));
        }
    }
    assert!(
        searcher
            .catalog
            .get_store(&owner, &store)
            .await
            .unwrap()
            .last_active_at
            .is_none()
    );
}

/// Prefer a chunk outside the original top one.
struct PreferC;

#[async_trait]
impl Reranker for PreferC {
    async fn rerank(&self, _: &NonEmptyList<String>, _: Ranker, candidates: &[Candidate]) -> RerankResult<Vec<Score>> {
        assert_eq!(candidates.len(), 3);
        Ok(candidates
            .iter()
            .map(|hit| Score::new(if hit.chunk.text == "c" { 1.0 } else { 0.0 }).unwrap())
            .collect())
    }
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL and pgvector"]
async fn reranking_can_change_a_single_result() {
    let (mut searcher, owner, store, mut request) = fixture().await;
    request.queries = NonEmptyList::new(vec!["one".into()]).unwrap();
    request.max_results = IntegerIn::new(1).unwrap();
    searcher.limits.overfetch_multiplier = 3.try_into().unwrap();
    searcher.limits.max_candidate_retrievals = 3;
    searcher.reranker = Some(Arc::new(PreferC));
    let page = searcher.search(&owner, &store, request).await.unwrap();
    assert_eq!(page.matches.len(), 1);
    assert_eq!(page.matches[0].file.filename, "c.txt");
    assert_eq!(page.matches[0].content[0].text, "c");
    assert_eq!(page.matches[0].score.get(), 1.0);
}

/// Return fewer or more scores than the number of distinct chunks.
struct WrongScoreCount(usize);

#[async_trait]
impl Reranker for WrongScoreCount {
    async fn rerank(&self, _: &NonEmptyList<String>, _: Ranker, candidates: &[Candidate]) -> RerankResult<Vec<Score>> {
        assert_eq!(candidates.len(), 3);
        Ok(vec![Score::default(); self.0])
    }
}

#[tokio::test]
#[ignore = "requires disposable PostgreSQL and pgvector"]
async fn wrong_rerank_score_count_fails_search_without_recording_activity() {
    let (mut searcher, owner, store, request) = fixture().await;
    for count in [2, 4] {
        searcher.reranker = Some(Arc::new(WrongScoreCount(count)));
        assert!(matches!(
            searcher.search(&owner, &store, request.clone()).await,
            Err(ServiceError::Backend { operation: Operation::SearchVectorStore, cause })
                if matches!(cause.downcast_ref::<RerankError>(), Some(RerankError::InvalidResponse))
        ));
    }
    assert!(
        searcher
            .catalog
            .get_store(&owner, &store)
            .await
            .unwrap()
            .last_active_at
            .is_none()
    );
}
