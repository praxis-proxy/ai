// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Search inputs and projections shared by the catalog, service and index.

use std::{
    collections::{HashMap, HashSet},
    pin::Pin,
};

use serde_json::Number;

use super::{AttributeValue, Attributes, CatalogError, CatalogResult, FileId, GenerationKey, Stream};

/// Identifier of a pinned embedding configuration.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct ProfileId(pub String);

/// Identifier of an embedding model.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct ModelId(pub String);

/// Identifier of the tokenizer used for chunk boundaries and token counts.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct TokenizerId(pub String);

/// Store-wide embedding configuration used for both ingestion and search.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct EmbeddingProfile {
    /// Pinned profile identifier.
    pub id: ProfileId,
    /// Model to embed document chunks and queries.
    pub model: ModelId,
    /// Expected number of components in each vector.
    pub dimensions: u32,
    /// Tokenizer compatible with the model.
    pub tokenizer: TokenizerId,
}

/// Scalar comparison on an attribute.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub enum ComparisonOp {
    /// Equal.
    Eq,
    /// Unequal.
    Ne,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Gte,
    /// Less than.
    Lt,
    /// Less than or equal.
    Lte,
}

/// Set comparison on an attribute.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub enum MembershipOp {
    /// Included in the supplied values.
    In,
    /// Excluded from the supplied values.
    Nin,
}

/// Membership tests accept only strings and numbers.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum MembershipValue {
    /// String operand.
    Text(String),
    /// Numeric operand.
    Number(Number),
}

/// Predicate applied to published attachments before candidate selection
/// and rechecked when finalizing the search.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
pub enum AttributeFilter {
    /// Compare against one scalar.
    Compare {
        /// Attribute name.
        key: String,
        /// Comparison operator.
        op: ComparisonOp,
        /// Right-hand operand.
        value: AttributeValue,
    },
    /// Test membership in a list.
    Membership {
        /// Attribute name.
        key: String,
        /// Inclusion or exclusion.
        op: MembershipOp,
        /// Permitted or excluded values.
        values: Vec<MembershipValue>,
    },
    /// All child predicates must match.
    And(Vec<Self>),
    /// At least one child predicate must match.
    Or(Vec<Self>),
}

/// A finite similarity score or threshold in the closed unit interval.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Score(f64);

impl Score {
    /// Reject non-finite or out-of-range scores.
    #[must_use]
    pub fn new(value: f64) -> Option<Self> {
        (0.0..=1.0).contains(&value).then_some(Self(value))
    }

    /// The validated score.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Attachment metadata for a generation eligible at search finalization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SearchFileInfo {
    /// Public source file identifier.
    pub file_id: FileId,
    /// Filename saved at admission, not fetched again during search.
    pub filename: String,
    /// Current attributes of this membership.
    pub attributes: Option<Attributes>,
}

/// How to finalize hits when the search revision has changed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OnRevisionChange {
    /// Report the revision change so the caller can prepare a new attempt.
    Retry,
    /// On the second attempt, keep only hits that remain eligible.
    ReturnCurrentlyEligible,
}

/// Published generations eligible for ranking in one catalog snapshot.
pub type GenerationStream = Stream<GenerationKey, CatalogError>;

/// Currently eligible hits and their attachment metadata.
pub type SearchFiles = HashMap<GenerationKey, SearchFileInfo>;

/// Owned catalog operation, independent of the borrow used to prepare it.
type CatalogFuture<T> = Pin<Box<dyn Future<Output = CatalogResult<T>> + Send + 'static>>;

/// Read-only access to the generations eligible for one search attempt.
/// Each query can open its own stream without recording activity or checking
/// the revision. Only the searcher holds the [finalizer](PreparedSearch::finish).
pub struct GenerationSource(Box<dyn Fn() -> CatalogFuture<GenerationStream> + Send + Sync>);

impl GenerationSource {
    /// Bind a reusable opener to the catalog's private search context.
    #[must_use]
    pub fn new<F>(open: impl Fn() -> F + Send + Sync + 'static) -> Self
    where
        F: Future<Output = CatalogResult<GenerationStream>> + Send + 'static,
    {
        Self(Box::new(move || Box::pin(open())))
    }

    /// Stream each currently published generation matching the bound tenant,
    /// live store and filter once, from a fresh snapshot.
    ///
    /// # Errors
    ///
    /// Reject missing or expired stores. Reads can also fail after opening.
    pub async fn open(&self) -> CatalogResult<GenerationStream> {
        (self.0)().await
    }
}

/// One-shot catalog operation bound to the same context as the generation source.
type FinalizeSearch = dyn FnOnce(HashSet<GenerationKey>, OnRevisionChange) -> CatalogFuture<SearchFiles> + Send + Sync;

/// Request-local handle for one search attempt. Dropping it without finishing
/// does not record activity. A revision retry requires a new handle.
///
/// ```compile_fail,E0382
/// # use praxis_ai_store::vector_stores::{OnRevisionChange, PreparedSearch};
/// # use std::collections::HashSet;
/// # async fn reuse(prepared: PreparedSearch) {
/// let _ = prepared.finish(HashSet::new(), OnRevisionChange::Retry).await;
/// // The first finish consumed the handle, even if it reported a revision change.
/// let _ = prepared.finish(HashSet::new(), OnRevisionChange::ReturnCurrentlyEligible).await;
/// # }
/// ```
pub struct PreparedSearch {
    /// Profile to use when embedding the queries.
    pub profile: EmbeddingProfile,
    /// The only part of the handle shared with the index.
    generations: GenerationSource,
    /// Recheck the ranked hits and record successful activity at most once.
    finalize: Box<FinalizeSearch>,
}

impl PreparedSearch {
    /// Pair a store profile and generation source with the issuing catalog's
    /// finalizer. Both operations must use the same trusted tenant, store and filter.
    #[must_use]
    pub fn new<F>(
        profile: EmbeddingProfile,
        generations: GenerationSource,
        finalize: impl FnOnce(HashSet<GenerationKey>, OnRevisionChange) -> F + Send + Sync + 'static,
    ) -> Self
    where
        F: Future<Output = CatalogResult<SearchFiles>> + Send + 'static,
    {
        Self {
            profile,
            generations,
            finalize: Box::new(move |hits, on_change| Box::pin(finalize(hits, on_change))),
        }
    }

    /// Borrow the reusable source for each [index query](super::VectorIndex::nearest).
    #[must_use]
    pub const fn generations(&self) -> &GenerationSource {
        &self.generations
    }

    /// Consume the attempt and recheck membership, publication and the filter
    /// for the supplied hits. Return saved filenames and current attributes.
    /// Only success records activity and resets the deadline, even for zero hits.
    /// Activity alone leaves the search revision unchanged.
    ///
    /// # Errors
    ///
    /// Fails for a missing or expired store. On a revision mismatch,
    /// [retry mode](OnRevisionChange::Retry) returns [`CatalogError::SearchRevisionChanged`].
    pub async fn finish(self, hits: HashSet<GenerationKey>, on_change: OnRevisionChange) -> CatalogResult<SearchFiles> {
        (self.finalize)(hits, on_change).await
    }
}
