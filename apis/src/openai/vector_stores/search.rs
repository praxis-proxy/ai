// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Normalized search inputs, results and pluggable search stages.

use std::{collections::BTreeMap, num::NonZeroU32, sync::Arc};

use async_trait::async_trait;
use praxis_ai_store::StateOwner;

use super::{
    AttributeFilter, Candidate, CatalogError, DependencyError, Embedder, EmbeddingError, IndexError, IntegerIn,
    OnRevisionChange, Operation, PreparedSearch, Score, SearchFileInfo, SearchFiles, ServiceError, ServiceResult,
    TextPart, ValidationProblem, VectorIndex, VectorStoreCatalog, VectorStoreId,
};

/// An ordered list with at least one item.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NonEmptyList<T>(Vec<T>);

impl<T> NonEmptyList<T> {
    /// Wrap the items if the list is nonempty.
    #[must_use]
    pub fn new(items: Vec<T>) -> Option<Self> {
        (!items.is_empty()).then_some(Self(items))
    }

    /// Borrow all items in order.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.0
    }

    /// Recover the items without copying them.
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.0
    }
}

/// Requested candidate ranking strategy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Ranker {
    /// Keep the index scores.
    None,
    /// Use the configured reranker if available.
    #[default]
    Auto,
    /// Require the named `default-2024-11-15` reranker.
    Default2024_11_15,
}

/// Validated search inputs after normalizing a single query or query array.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchRequest {
    /// One or more original queries.
    pub queries: NonEmptyList<String>,
    /// Optional predicate on attachment attributes.
    pub filter: Option<AttributeFilter>,
    /// Require rewriting before embedding. Defaults to false.
    pub rewrite_query: bool,
    /// Reranking policy, defaulting to automatic selection.
    pub ranker: Ranker,
    /// Minimum final score, defaulting to zero.
    pub score_threshold: Score,
    /// Final match limit, defaulting to ten.
    pub max_results: IntegerIn<1, 50>,
}

/// A surviving hit joined with the saved filename and current attachment attributes.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchMatch {
    /// File information returned by the catalog.
    pub file: SearchFileInfo,
    /// Final score after any reranking.
    pub score: Score,
    /// Full matching text, including overlap with other hits.
    pub content: Vec<TextPart>,
}

/// The complete bounded result of a search.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchPage {
    /// Queries actually embedded, after any rewriting.
    pub queries_used: NonEmptyList<String>,
    /// Eligible matches in descending score order with stable tie breaking.
    pub matches: Vec<SearchMatch>,
}

/// Search boundary used by the service.
#[async_trait]
pub trait Searcher: Send + Sync {
    /// Retrieve and rank candidates for the caller's store. Retry once on a
    /// revision change, then keep only currently eligible hits. Only successful
    /// finalization records activity, including for an empty result. Both
    /// preparation and finalization use the catalog without calling Files.
    ///
    /// # Errors
    ///
    /// Reports invalid search inputs, a missing or expired store, dependency
    /// failure, or an unsupported `rewrite_query` or `ranking_options.ranker`.
    async fn search(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        request: SearchRequest,
    ) -> ServiceResult<SearchPage>;
}

/// Result of rewriting search queries.
pub type RewriteResult<T> = Result<T, RewriteError>;

/// A configured query rewriter failed.
#[derive(Debug, thiserror::Error)]
#[error("query rewriting failed")]
pub struct RewriteError(#[source] pub DependencyError);

/// Optional query rewriting stage.
#[async_trait]
pub trait Rewriter: Send + Sync {
    /// Supply the queries to use for embedding, ranking and the response.
    ///
    /// # Errors
    ///
    /// Fails if the provider cannot produce a nonempty query list.
    async fn rewrite(&self, queries: &NonEmptyList<String>) -> RewriteResult<NonEmptyList<String>>;
}

/// Result of reranking a bounded candidate set.
pub type RerankResult<T> = Result<T, RerankError>;

/// Failures reported by a configured reranker.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RerankError {
    /// The requested named ranker is unavailable.
    #[error("unsupported ranker")]
    UnsupportedRanker,
    /// The provider returned the wrong number of scores.
    #[error("invalid reranking response")]
    InvalidResponse,
    /// The provider failed to rank the candidates.
    #[error("reranking failed")]
    Backend(#[source] DependencyError),
}

/// Optional scoring stage after deduplication by generation and chunk ordinal.
#[async_trait]
pub trait Reranker: Send + Sync {
    /// Return one score per candidate in input order, using the same queries
    /// that were embedded. The searcher applies the threshold, sorts the
    /// candidates and limits the results.
    ///
    /// # Errors
    ///
    /// Reports an unavailable ranker or a scoring failure.
    async fn rerank(
        &self,
        queries: &NonEmptyList<String>,
        ranker: Ranker,
        candidates: &[Candidate],
    ) -> RerankResult<Vec<Score>>;
}

/// Retrieval limits for one attempt, before deduplication and final ranking.
#[derive(Clone, Copy, Debug)]
pub struct SearchLimits {
    /// Maximum number of original or rewritten queries.
    pub max_queries: usize,
    /// Maximum sum of the per-query index limits across all queries.
    pub max_candidate_retrievals: usize,
    /// Multiply the per-query result limit only when a reranker will run.
    pub overfetch_multiplier: NonZeroU32,
}

impl Default for SearchLimits {
    fn default() -> Self {
        const MAX_QUERIES: usize = 64;
        const MAX_CANDIDATE_RETRIEVALS: usize = 1_024;
        const OVERFETCH_MULTIPLIER: NonZeroU32 = NonZeroU32::new(2).unwrap();
        Self {
            max_queries: MAX_QUERIES,
            max_candidate_retrievals: MAX_CANDIDATE_RETRIEVALS,
            overfetch_multiplier: OVERFETCH_MULTIPLIER,
        }
    }
}

/// Keep the index limit paired with the reranker that needs it across retries.
struct Retrieval<'a> {
    /// Maximum candidates to request from each index lookup.
    per_query: u32,
    /// Selected provider, if any.
    reranker: Option<&'a dyn Reranker>,
}

impl SearchLimits {
    /// Resolve the ranker and validate the original queries before any dependency calls.
    fn plan<'a>(self, request: &SearchRequest, configured: Option<&'a dyn Reranker>) -> ServiceResult<Retrieval<'a>> {
        let reranker = match request.ranker {
            Ranker::None => None,
            Ranker::Auto => configured,
            Ranker::Default2024_11_15 => Some(configured.ok_or_else(unsupported_ranker)?),
        };
        let multiplier = if reranker.is_some() {
            self.overfetch_multiplier.get()
        } else {
            1
        };
        let per_query = request
            .max_results
            .get()
            .checked_mul(multiplier)
            .ok_or_else(candidate_limit_exceeded)?;
        self.check(&request.queries, per_query)?;
        Ok(Retrieval { per_query, reranker })
    }

    /// Check the full cost even if queries may return the same chunks.
    fn check(self, queries: &NonEmptyList<String>, per_query: u32) -> ServiceResult<()> {
        let count = queries.as_slice().len();
        if count > self.max_queries {
            return Err(ServiceError::InvalidField {
                field: "query".into(),
                problem: ValidationProblem::TooManyItems,
            });
        }
        if count
            .checked_mul(per_query as usize)
            .is_none_or(|total| total > self.max_candidate_retrievals)
        {
            return Err(candidate_limit_exceeded());
        }
        Ok(())
    }
}

/// The requested result count is too high for this search's retrieval budget.
fn candidate_limit_exceeded() -> ServiceError {
    ServiceError::InvalidField {
        field: "max_num_results".into(),
        problem: ValidationProblem::OutOfRange,
    }
}

/// Dependencies of the default search protocol. Query rewriting and
/// reranking can be configured independently.
pub struct DefaultSearcher {
    /// Prepares an independent handle for each attempt.
    pub catalog: Arc<dyn VectorStoreCatalog>,
    /// Required only when rewriting is requested.
    pub rewriter: Option<Arc<dyn Rewriter>>,
    /// Embeds queries with the store's pinned profile.
    pub embedder: Arc<dyn Embedder>,
    /// Retrieves eligible chunks for each embedded query.
    pub index: Arc<dyn VectorIndex>,
    /// Optional for automatic ranking, required for a named ranker.
    pub reranker: Option<Arc<dyn Reranker>>,
    /// Bounds for both the original and rewritten query lists.
    pub limits: SearchLimits,
}

/// Keep dependency details internal to the search operation.
fn backend(cause: impl Into<DependencyError>) -> ServiceError {
    ServiceError::Backend {
        operation: Operation::SearchVectorStore,
        cause: cause.into(),
    }
}

/// The store can disappear or expire at preparation, stream open or finish.
fn catalog_error(error: CatalogError) -> ServiceError {
    match error {
        CatalogError::StoreMissing => ServiceError::StoreNotFound,
        CatalogError::StoreExpired => ServiceError::StoreExpired,
        CatalogError::InvalidFilter => ServiceError::InvalidField {
            field: "filters".into(),
            problem: ValidationProblem::InvalidValue,
        },
        other => backend(other),
    }
}

/// A named ranker must be both configured and supported by the provider.
fn unsupported_ranker() -> ServiceError {
    ServiceError::UnsupportedOption {
        field: "ranking_options.ranker".into(),
    }
}

/// Drop hits that no longer qualify before applying the final result limit.
fn project(ranked: Vec<Candidate>, files: &SearchFiles, limit: u32) -> Vec<SearchMatch> {
    ranked
        .into_iter()
        .filter_map(|hit| {
            Some(SearchMatch {
                file: files.get(&hit.generation)?.clone(),
                score: hit.score,
                content: vec![TextPart { text: hit.chunk.text }],
            })
        })
        .take(limit as usize)
        .collect()
}

impl DefaultSearcher {
    /// Open a fresh stream from the same source for each query and keep the
    /// best score for each chunk across all queries.
    async fn candidates(
        &self,
        prepared: &PreparedSearch,
        queries: &NonEmptyList<String>,
        per_query: u32,
    ) -> ServiceResult<Vec<Candidate>> {
        let texts: Vec<_> = queries.as_slice().iter().map(String::as_str).collect();
        let vectors = self.embedder.embed(&prepared.profile, &texts).await.map_err(backend)?;
        if vectors.len() != texts.len()
            || vectors.iter().any(|vector| {
                vector.len() != prepared.profile.dimensions as usize || !vector.iter().all(|v| v.is_finite())
            })
        {
            return Err(backend(EmbeddingError::InvalidResponse));
        }
        let mut best: BTreeMap<_, Candidate> = BTreeMap::new();
        for vector in vectors {
            let candidates = self
                .index
                .nearest(prepared.generations(), &vector, per_query)
                .await
                .map_err(|error| match error {
                    IndexError::Eligibility(cause) => catalog_error(cause),
                    other => backend(other),
                })?;
            for candidate in candidates.into_iter().take(per_query as usize) {
                let key = (candidate.generation.clone(), candidate.chunk.ordinal);
                if best.get(&key).is_none_or(|prior| candidate.score > prior.score) {
                    best.insert(key, candidate);
                }
            }
        }
        Ok(best.into_values().collect())
    }

    /// Rerank the merged candidates, then apply the threshold to final scores.
    async fn rank(
        &self,
        prepared: &PreparedSearch,
        request: &SearchRequest,
        retrieval: &Retrieval<'_>,
    ) -> ServiceResult<Vec<Candidate>> {
        let mut candidates = self.candidates(prepared, &request.queries, retrieval.per_query).await?;
        if let Some(reranker) = retrieval.reranker {
            let scores = reranker
                .rerank(&request.queries, request.ranker, &candidates)
                .await
                .map_err(|error| match error {
                    RerankError::UnsupportedRanker => unsupported_ranker(),
                    RerankError::InvalidResponse => backend(error),
                    RerankError::Backend(cause) => backend(cause),
                })?;
            if scores.len() != candidates.len() {
                return Err(backend(RerankError::InvalidResponse));
            }
            for (hit, score) in candidates.iter_mut().zip(scores) {
                hit.score = score;
            }
        }
        candidates.retain(|hit| hit.score >= request.score_threshold);
        candidates.sort_unstable_by(Candidate::rank_order);
        Ok(candidates)
    }
}

#[async_trait]
impl Searcher for DefaultSearcher {
    async fn search(
        &self,
        owner: &StateOwner,
        store: &VectorStoreId,
        mut request: SearchRequest,
    ) -> ServiceResult<SearchPage> {
        let retrieval = self.limits.plan(&request, self.reranker.as_deref())?;
        let prepare = || self.catalog.prepare_search(owner, store, request.filter.as_ref());
        let mut prepared = prepare().await.map_err(catalog_error)?;
        if request.rewrite_query {
            let rewriter = self.rewriter.as_ref().ok_or_else(|| ServiceError::UnsupportedOption {
                field: "rewrite_query".into(),
            })?;
            request.queries = rewriter.rewrite(&request.queries).await.map_err(backend)?;
            self.limits.check(&request.queries, retrieval.per_query)?;
        }

        let mut on_change = OnRevisionChange::Retry;
        let (ranked, files) = loop {
            let ranked = self.rank(&prepared, &request, &retrieval).await?;
            let hit_ids = ranked.iter().map(|hit| hit.generation.clone()).collect();
            match prepared.finish(hit_ids, on_change).await {
                Err(CatalogError::SearchRevisionChanged) if on_change == OnRevisionChange::Retry => {
                    prepared = prepare().await.map_err(catalog_error)?;
                    on_change = OnRevisionChange::ReturnCurrentlyEligible;
                },
                result => break (ranked, result.map_err(catalog_error)?),
            }
        };
        Ok(SearchPage {
            queries_used: request.queries,
            matches: project(ranked, &files, request.max_results.get()),
        })
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    /// Configured provider for testing which requests need overfetch.
    struct Rerank;

    #[async_trait]
    impl Reranker for Rerank {
        async fn rerank(
            &self,
            _: &NonEmptyList<String>,
            _: Ranker,
            candidates: &[Candidate],
        ) -> RerankResult<Vec<Score>> {
            Ok(candidates.iter().map(|hit| hit.score).collect())
        }
    }

    /// Duplicate queries still require separate index lookups.
    fn request(ranker: Ranker) -> SearchRequest {
        SearchRequest {
            queries: NonEmptyList::new(vec!["q".into(), "q".into()]).unwrap(),
            filter: None,
            rewrite_query: false,
            ranker,
            score_threshold: Score::default(),
            max_results: IntegerIn::new(5).unwrap(),
        }
    }

    #[test]
    fn query_count_and_total_retrieval_limits_are_inclusive() {
        let mut limits = SearchLimits {
            max_queries: 2,
            max_candidate_retrievals: 10,
            ..SearchLimits::default()
        };
        let request = request(Ranker::Auto);
        assert_eq!(limits.plan(&request, None).unwrap().per_query, 5);
        limits.max_queries = 1;
        assert!(matches!(limits.plan(&request, None), Err(ServiceError::InvalidField {
            field, problem: ValidationProblem::TooManyItems,
        }) if field == "query"));
        limits.max_queries = 2;
        limits.max_candidate_retrievals = 9;
        assert!(matches!(limits.plan(&request, None), Err(ServiceError::InvalidField {
            field, problem: ValidationProblem::OutOfRange,
        }) if field == "max_num_results"));
    }

    #[test]
    fn overfetch_counts_against_the_budget_only_with_an_active_reranker() {
        let mut limits = SearchLimits {
            max_candidate_retrievals: 30,
            overfetch_multiplier: NonZeroU32::new(3).unwrap(),
            ..SearchLimits::default()
        };
        for ranker in [Ranker::Auto, Ranker::Default2024_11_15] {
            assert_eq!(limits.plan(&request(ranker), Some(&Rerank)).unwrap().per_query, 15);
        }
        limits.max_candidate_retrievals = 29;
        assert!(limits.plan(&request(Ranker::Auto), Some(&Rerank)).is_err());
        assert_eq!(limits.plan(&request(Ranker::None), Some(&Rerank)).unwrap().per_query, 5);
        assert_eq!(limits.plan(&request(Ranker::Auto), None).unwrap().per_query, 5);
    }

    #[test]
    fn overflowing_index_limit_is_rejected() {
        let limits = SearchLimits {
            overfetch_multiplier: NonZeroU32::MAX,
            max_candidate_retrievals: usize::MAX,
            ..SearchLimits::default()
        };
        assert!(limits.plan(&request(Ranker::Auto), Some(&Rerank)).is_err());
    }
}
