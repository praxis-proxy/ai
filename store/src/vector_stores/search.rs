// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Search inputs and projections shared by the catalog, service and index.

use serde_json::Number;

use super::{AttributeValue, Attributes, FileId};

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
