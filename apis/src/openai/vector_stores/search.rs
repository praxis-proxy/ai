// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Normalized search inputs, results and pluggable search stages.

use std::sync::Arc;

use async_trait::async_trait;
use praxis_ai_store::StateOwner;

use super::{
    AttributeFilter, Candidate, DependencyError, Embedder, IntegerIn, Score, SearchFileInfo, ServiceResult, TextPart,
    VectorIndex, VectorStoreCatalog, VectorStoreId,
};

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
    /// Original queries in order. An empty array requests no matches.
    pub queries: Vec<String>,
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

/// The complete bounded result of a search. The default page represents
/// a successful search with no input queries.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SearchPage {
    /// Queries actually embedded, after any rewriting.
    pub queries_used: Vec<String>,
    /// Eligible matches in descending score order with stable tie breaking.
    pub matches: Vec<SearchMatch>,
}

/// Search boundary used by the service.
#[async_trait]
pub trait Searcher: Send + Sync {
    /// Retrieve and rank candidates in the caller's scope. Retry once on a
    /// revision change, then keep only currently eligible hits. Only successful
    /// finalization records activity, including for an empty result. Both
    /// preparation and finalization use the catalog without calling Files.
    ///
    /// For an empty query list, skip rewriting, embedding, retrieval and
    /// reranking. Prepare and finalize normally with no hits, then return
    /// the default [`SearchPage`].
    ///
    /// # Errors
    ///
    /// Reports a missing or expired store, dependency failure, or unsupported
    /// option on `rewrite_query` or `ranking_options.ranker`.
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
    /// Empty input yields no queries.
    ///
    /// # Errors
    ///
    /// Fails if the provider produces no queries for nonempty input.
    async fn rewrite(&self, queries: &[String]) -> RewriteResult<Vec<String>>;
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
    /// The provider failed to rank the candidates.
    #[error("reranking failed")]
    Backend(#[source] DependencyError),
}

/// Optional scoring stage after deduplication by generation and chunk ordinal.
#[async_trait]
pub trait Reranker: Send + Sync {
    /// Rescore candidates using the same queries that were embedded.
    /// With no queries, return no candidates. The searcher applies the
    /// threshold and final limit afterward.
    ///
    /// # Errors
    ///
    /// Reports an unavailable ranker or a scoring failure.
    async fn rerank(
        &self,
        queries: &[String],
        ranker: Ranker,
        candidates: Vec<Candidate>,
    ) -> RerankResult<Vec<Candidate>>;
}

/// Dependencies of the default search protocol. Query rewriting and
/// reranking can be configured independently.
pub struct DefaultSearcher {
    /// Search scope preparation and final eligibility checks.
    pub catalog: Arc<dyn VectorStoreCatalog>,
    /// Required only for rewriting a nonempty query list.
    pub rewriter: Option<Arc<dyn Rewriter>>,
    /// Embeds queries with the store's pinned profile.
    pub embedder: Arc<dyn Embedder>,
    /// Scoped retrieval for each embedded query.
    pub index: Arc<dyn VectorIndex>,
    /// Optional for automatic ranking, required for a named ranker on nonempty searches.
    pub reranker: Option<Arc<dyn Reranker>>,
}
