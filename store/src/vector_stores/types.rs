// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Values shared by the catalog, index and Vector Stores service.

use std::collections::BTreeMap;

use serde_json::Number;

use super::{IngestionFailure, PositiveSeconds};
use crate::SortDirection;

/// Declare distinct opaque identifiers without imposing a backend's encoding.
macro_rules! identifier {
    ($(#[$attr:meta])* $name:ident) => {
        $(#[$attr])*
        #[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name(String);

        impl $name {
            /// Wrap the identifier without interpreting its contents.
            #[must_use]
            pub fn new(value: impl Into<String>) -> Self {
                Self(value.into())
            }

            /// The original identifier.
            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }
    };
}

identifier!(
    /// A public vector store identifier.
    VectorStoreId
);
identifier!(
    /// Identifies one tenant, store, attachment instance and ingestion attempt.
    GenerationKey
);
identifier!(
    /// Fences a single ingestion or cleanup lease.
    LeaseToken
);
identifier!(
    /// Catalog-issued handle binding the tenant, store, filter and revision.
    /// Only a compatible catalog and index interpret its representation.
    SearchScope
);

/// Public identifier of a Files resource.
pub type FileId = String;

/// Public address of a membership, reusable after detach and reattach.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct AttachmentKey {
    /// Containing store.
    pub store_id: VectorStoreId,
    /// Source file.
    pub file_id: FileId,
}

/// Store metadata, with at most 16 entries, 64 characters per key and 512 per value.
pub type Metadata = BTreeMap<String, String>;

/// Filterable membership attributes with the same key and string bounds as metadata.
pub type Attributes = BTreeMap<String, AttributeValue>;

/// Scalar attribute. Storage and filtering preserve numeric value, not the
/// spelling of a JSON number or whether it was written with an exponent.
#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum AttributeValue {
    /// String value.
    Text(String),
    /// Integer or floating-point value.
    Number(Number),
    /// Boolean value.
    Boolean(bool),
}

/// Three distinct update intents for a nullable setting.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum Change<T> {
    /// Field omitted.
    #[default]
    Unchanged,
    /// Explicit null.
    Clear,
    /// Replace the previous value.
    Set(T),
}

/// An unsigned input constrained to an inclusive range.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntegerIn<const MIN: u32, const MAX: u32>(u32);

impl<const MIN: u32, const MAX: u32> IntegerIn<MIN, MAX> {
    /// Return the bounded integer if it falls within the range.
    #[must_use]
    pub const fn new(value: u32) -> Option<Self> {
        if MIN <= value && value <= MAX {
            Some(Self(value))
        } else {
            None
        }
    }

    /// The validated value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Expiration relative to the last successful search or, initially, creation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpirationPolicy {
    /// Days after the activity anchor.
    pub days: IntegerIn<1, 365>,
}

/// Catalog-wide time limits for pending and failed attachments, measured on the catalog clock.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttachmentPolicy {
    /// Time from admission to the ingestion deadline, including queueing, retries and backoff.
    pub max_ingestion_lifetime: PositiveSeconds,
    /// Time from terminal failure to automatic detach, including for failures recorded by a late sweep.
    pub failed_attachment_retention: PositiveSeconds,
}

/// Effective token limits for a single attachment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkSizes {
    /// Upper bound on tokens per chunk.
    max_tokens: u32,
    /// Tokens shared with the preceding chunk.
    overlap_tokens: u32,
}

impl ChunkSizes {
    /// Current sizes selected for automatic chunking.
    pub const AUTO: Self = Self {
        max_tokens: 800,
        overlap_tokens: 400,
    };

    /// Require 100–4096 tokens and at most half that many overlapping tokens.
    #[must_use]
    pub const fn new(max_tokens: u32, overlap_tokens: u32) -> Option<Self> {
        if max_tokens < 100 || max_tokens > 4096 || overlap_tokens > max_tokens / 2 {
            return None;
        }
        Some(Self {
            max_tokens,
            overlap_tokens,
        })
    }

    /// Upper bound on tokens per chunk.
    #[must_use]
    pub const fn max_tokens(self) -> u32 {
        self.max_tokens
    }

    /// Tokens shared with the preceding chunk.
    #[must_use]
    pub const fn overlap_tokens(self) -> u32 {
        self.overlap_tokens
    }
}

/// Strategy reported for a stored attachment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReportedChunking {
    /// Resolved sizes, including automatically selected sizes.
    Static(ChunkSizes),
    /// Legacy strategy without known sizes.
    Other,
}

/// Effective status at the catalog's current time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StoreStatus {
    /// A live store with pending work.
    InProgress,
    /// A live store with no pending work, including an empty store.
    Completed,
    /// The deadline has passed or expiry is already committed.
    Expired,
}

/// Attachment status for list filters and readiness errors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FileStatus {
    /// Pending or claimed for ingestion.
    InProgress,
    /// Published for content reads and search.
    Completed,
    /// Terminal ingestion error.
    Failed,
    /// Ingestion cancelled.
    Cancelled,
}

/// Visible memberships grouped by status.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FileCounts {
    /// Pending or claimed.
    pub in_progress: u64,
    /// Published.
    pub completed: u64,
    /// Terminal failures.
    pub failed: u64,
    /// Cancelled jobs.
    pub cancelled: u64,
    /// Sum of the four status counts.
    pub total: u64,
}

/// State and the information specific to that state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AttachmentState {
    /// Ingestion is pending or underway.
    InProgress,
    /// A generation has been published.
    Completed {
        /// Bytes charged for indexed text and embeddings.
        usage_bytes: u64,
    },
    /// Ingestion failed permanently. The membership remains visible and occupies a slot until detached.
    Failed {
        /// Failure safe to return to the client.
        last_error: IngestionFailure,
    },
    /// Ingestion was cancelled.
    Cancelled,
}

/// A page ordered by creation time and identifier. Cursors are resolved
/// within the tenant and, for attachments, within the requested store.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ListOptions<Id> {
    /// Select the adjacent page preceding this identifier.
    pub before: Option<Id>,
    /// Select the page following this identifier.
    pub after: Option<Id>,
    /// Direction for both ordering keys.
    pub order: SortDirection,
    /// Maximum items in the page.
    pub limit: IntegerIn<1, 100>,
}

impl<Id> Default for ListOptions<Id> {
    fn default() -> Self {
        Self {
            before: None,
            after: None,
            order: SortDirection::Desc,
            limit: IntegerIn(20),
        }
    }
}
