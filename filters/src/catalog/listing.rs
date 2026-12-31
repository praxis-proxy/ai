// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Compiled catalog contents: configured overlay entries and the serialized
//! model objects built from them and from upstream model lists.
//!
//! Upstream metadata is normalized once and rendered in both client formats:
//!
//! | Catalog field      | OpenAI upstream | Anthropic upstream | OpenAI response       | Anthropic response                |
//! |--------------------|-----------------|--------------------|-----------------------|-----------------------------------|
//! | `created`          | `created`       | `created_at`       | `created` (0 unknown) | `created_at` (RFC 3339)           |
//! | `owned_by`         | `owned_by`      | (none)             | `owned_by`            | (omitted)                         |
//! | `display_name`     | (none)          | `display_name`     | `praxis.display_name` | `display_name` (ID if unknown)    |
//! | `capabilities`     | (none)          | `capabilities`     | (omitted)             | `capabilities` (null if unknown)  |
//! | `max_input_tokens` | (none)          | `max_input_tokens` | (omitted)             | `max_input_tokens` (null if unknown) |
//! | `max_tokens`       | (none)          | `max_tokens`       | (omitted)             | `max_tokens` (null if unknown)    |
//!
//! Other upstream fields are dropped. Nothing is filled from config; fields the
//! client SDK requires fall back as shown, and `owned_by` falls back to
//! `praxis`. The Anthropic format requires `capabilities`, `max_input_tokens`,
//! and `max_tokens` to be present, so they are `null` when the upstream
//! reported none rather than omitted.
//!
//! OpenAI lists keep upstream (or config) order. Anthropic lists are newest
//! first by `created`, with unknown times last and ties in listing order.

use std::{
    borrow::Cow,
    cmp::Reverse,
    collections::{HashMap, HashSet},
};

use bytes::{BufMut as _, Bytes, BytesMut};
use chrono::{DateTime, SecondsFormat};
use praxis_filter::FilterError;
use serde::{Deserialize, Serialize};

use super::{
    config::{DefaultVisibility, ModelEntryConfig},
    visibility::{PrincipalView, Visibility},
};

/// `owned_by` reported in OpenAI format when the upstream names no owner.
const DEFAULT_OWNED_BY: &str = "praxis";

/// `created` reported when the upstream does not report one.
const UNKNOWN_CREATED: u64 = 0;

// -----------------------------------------------------------------------------
// Overlay
// -----------------------------------------------------------------------------

/// Configured entries and their compiled visibility rules.
///
/// In static mode these entries are the whole catalog. In discovery mode they
/// only decorate the models upstreams report.
pub(super) struct Overlay {
    /// Entries with `visible_to` moved into [`Self::visibilities`].
    entries: Vec<ModelEntryConfig>,
    /// One rule per entry, then the default rule for unconfigured models.
    visibilities: Vec<Visibility>,
    /// Entry index by the ID upstreams report for it.
    by_upstream_id: HashMap<String, usize>,
    /// Every client-facing ID (entry IDs and aliases) the overlay claims.
    public_ids: HashSet<String>,
}

impl Overlay {
    /// Compile validated entries.
    pub(super) fn new(mut entries: Vec<ModelEntryConfig>, default: DefaultVisibility) -> Self {
        let mut visibilities = Vec::with_capacity(entries.len() + 1);
        let mut by_upstream_id = HashMap::with_capacity(entries.len());
        let mut public_ids = HashSet::new();
        for (index, entry) in entries.iter_mut().enumerate() {
            visibilities.push(Visibility::compile(entry.visible_to.take(), default));
            by_upstream_id.insert(entry.upstream_id().to_owned(), index);
            public_ids.insert(entry.id.clone());
            public_ids.extend(entry.aliases.iter().cloned());
        }
        visibilities.push(Visibility::compile(None, default));
        Self {
            entries,
            visibilities,
            by_upstream_id,
            public_ids,
        }
    }

    /// Index of the rule applied to upstream models without an entry.
    fn default_visibility(&self) -> usize {
        self.entries.len()
    }

    /// Whether `principal` may see `object`.
    pub(super) fn visible(&self, object: &CatalogObject, principal: Option<PrincipalView<'_>>) -> bool {
        self.visibilities
            .get(object.visibility)
            .is_some_and(|rule| rule.allows(principal))
    }
}

// -----------------------------------------------------------------------------
// Catalog
// -----------------------------------------------------------------------------

/// One model reported by an upstream model list, in either the OpenAI or the
/// Anthropic shape. Other fields are ignored.
#[derive(Debug, Deserialize)]
pub(super) struct UpstreamModel {
    /// Upstream model ID.
    pub id: String,
    /// Unix creation timestamp (OpenAI `created`).
    #[serde(default)]
    created: Option<u64>,
    /// RFC 3339 creation time (Anthropic `created_at`).
    #[serde(default)]
    created_at: Option<String>,
    /// Owning organization (OpenAI `owned_by`).
    #[serde(default)]
    owned_by: Option<String>,
    /// Human-readable name (Anthropic `display_name`).
    #[serde(default)]
    display_name: Option<String>,
    /// Capability details (Anthropic `capabilities`), preserved as reported.
    #[serde(default)]
    capabilities: Option<serde_json::Value>,
    /// Maximum input context window in tokens (Anthropic `max_input_tokens`).
    #[serde(default)]
    max_input_tokens: Option<u64>,
    /// Largest accepted `max_tokens` value (Anthropic `max_tokens`).
    #[serde(default)]
    max_tokens: Option<u64>,
}

impl UpstreamModel {
    /// Unix creation time from whichever field the upstream reported.
    fn created(&self) -> Option<u64> {
        self.created.or_else(|| {
            self.created_at
                .as_deref()
                .and_then(|value| DateTime::parse_from_rfc3339(value).ok())
                .and_then(|time| u64::try_from(time.timestamp()).ok())
        })
    }
}

/// Listed model objects, serialized once per build.
pub(super) struct Catalog {
    /// Listed objects (entries and aliases) in listing order.
    objects: Vec<CatalogObject>,
    /// Object indexes newest first, for Anthropic lists.
    newest_first: Vec<usize>,
    /// Object index by model ID.
    by_id: HashMap<String, usize>,
}

/// One listed model object, pre-serialized in each client format.
pub(super) struct CatalogObject {
    /// Index of the object's rule in [`Overlay::visibilities`].
    visibility: usize,
    /// Model ID, used as the Anthropic pagination cursor.
    pub id: String,
    /// Unix creation time, `None` when unknown.
    created: Option<u64>,
    /// Serialized OpenAI model object.
    pub openai: Bytes,
    /// Serialized Anthropic model object.
    pub anthropic: Bytes,
}

/// Client response format, chosen by `ai_operation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Format {
    /// OpenAI Models API.
    OpenAi,
    /// Anthropic Models API.
    Anthropic,
}

impl CatalogObject {
    /// The object serialized for `format`.
    pub(super) fn json(&self, format: Format) -> &Bytes {
        match format {
            Format::OpenAi => &self.openai,
            Format::Anthropic => &self.anthropic,
        }
    }
}

/// One page of an Anthropic model list.
#[derive(Debug, Clone, Default)]
pub(super) struct Page<'q> {
    /// Return objects after this decoded ID.
    pub after_id: Option<Cow<'q, str>>,
    /// Return objects before this decoded ID.
    pub before_id: Option<Cow<'q, str>>,
    /// Page size.
    pub limit: usize,
}

/// Pagination parameter naming a model this principal cannot page from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Cursor {
    /// `after_id` names no listed model.
    After,
    /// `before_id` names no listed model.
    Before,
}

impl Cursor {
    /// The parameter the client sent.
    pub(super) fn param(self) -> &'static str {
        match self {
            Self::After => "after_id",
            Self::Before => "before_id",
        }
    }
}

impl Page<'_> {
    /// The `start..end` slice of `visible` this page covers, and whether more
    /// objects lie beyond it in the paging direction.
    ///
    /// A cursor that names no model visible to this principal is rejected
    /// rather than treated as the end of the list, so a page a refresh or a
    /// visibility rule shortened is never reported as the final one. Hidden
    /// and unknown cursors fail alike.
    fn range(&self, visible: &[&CatalogObject]) -> Result<(usize, usize, bool), Cursor> {
        match (self.after_id.as_deref(), self.before_id.as_deref()) {
            (Some(after), _) => {
                let start = visible.iter().position(|o| o.id == after).ok_or(Cursor::After)? + 1;
                let end = start.saturating_add(self.limit).min(visible.len());
                Ok((start, end, end < visible.len()))
            },
            (None, Some(before)) => {
                let end = visible.iter().position(|o| o.id == before).ok_or(Cursor::Before)?;
                let start = end.saturating_sub(self.limit);
                Ok((start, end, start > 0))
            },
            (None, None) => {
                let end = self.limit.min(visible.len());
                Ok((0, end, end < visible.len()))
            },
        }
    }
}

impl Catalog {
    /// List every configured entry, in config order.
    pub(super) fn from_entries(overlay: &Overlay) -> Result<Self, FilterError> {
        let mut catalog = Self::empty();
        for index in 0..overlay.entries.len() {
            catalog.push_entry(overlay, index, None)?;
        }
        Ok(catalog.finish())
    }

    /// List the models upstreams report, in upstream order.
    ///
    /// A model with an entry takes that entry's ID, aliases, and visibility; entries no upstream reports are not
    /// listed. A model without an entry is listed as-is when `show_unconfigured` is set,
    /// unless an entry already claims its ID or an earlier upstream listed
    /// it.
    pub(super) fn from_upstreams(
        overlay: &Overlay,
        listings: &[&[UpstreamModel]],
        show_unconfigured: bool,
    ) -> Result<Self, FilterError> {
        let mut catalog = Self::empty();
        let mut listed_entries = HashSet::new();
        for models in listings {
            for model in *models {
                if let Some(&index) = overlay.by_upstream_id.get(&model.id) {
                    if listed_entries.insert(index) {
                        catalog.push_entry(overlay, index, Some(model))?;
                    }
                } else if show_unconfigured
                    && !overlay.public_ids.contains(&model.id)
                    && !catalog.by_id.contains_key(&model.id)
                {
                    catalog.push_unconfigured(overlay, model)?;
                }
            }
        }
        Ok(catalog.finish())
    }

    /// An empty catalog.
    fn empty() -> Self {
        Self {
            objects: Vec::new(),
            newest_first: Vec::new(),
            by_id: HashMap::new(),
        }
    }

    /// Record the Anthropic order once every object is pushed. The sort is
    /// stable, so equal and unknown times keep listing order, and an unknown
    /// time sorts after every reported one, the Unix epoch included.
    fn finish(mut self) -> Self {
        let mut order: Vec<usize> = (0..self.objects.len()).collect();
        order.sort_by_key(|&index| Reverse(self.objects.get(index).and_then(|o| o.created)));
        self.newest_first = order;
        self
    }

    /// Add an entry's canonical object and one object per alias.
    fn push_entry(
        &mut self,
        overlay: &Overlay,
        index: usize,
        upstream: Option<&UpstreamModel>,
    ) -> Result<(), FilterError> {
        let Some(entry) = overlay.entries.get(index) else {
            return Ok(());
        };
        let identity = Identity::from_upstream(upstream);
        let meta = CatalogMeta {
            aliases: &entry.aliases,
            ..CatalogMeta::EMPTY
        };
        self.push(&entry.id, index, &identity, &meta)?;

        let alias_meta = CatalogMeta {
            alias_of: Some(&entry.id),
            ..CatalogMeta::EMPTY
        };
        for alias in &entry.aliases {
            self.push(alias, index, &identity, &alias_meta)?;
        }
        Ok(())
    }

    /// Add an upstream model that has no entry.
    fn push_unconfigured(&mut self, overlay: &Overlay, model: &UpstreamModel) -> Result<(), FilterError> {
        let identity = Identity::from_upstream(Some(model));
        self.push(&model.id, overlay.default_visibility(), &identity, &CatalogMeta::EMPTY)
    }

    /// Serialize and record one object.
    fn push(
        &mut self,
        id: &str,
        visibility: usize,
        identity: &Identity<'_>,
        meta: &CatalogMeta<'_>,
    ) -> Result<(), FilterError> {
        let object = CatalogObject {
            visibility,
            id: id.to_owned(),
            created: identity.created,
            openai: serialize_openai(id, identity, meta)?,
            anthropic: serialize_anthropic(id, identity, meta)?,
        };
        self.by_id.insert(id.to_owned(), self.objects.len());
        self.objects.push(object);
        Ok(())
    }

    /// Look up a listed object by ID.
    pub(super) fn get(&self, id: &str) -> Option<&CatalogObject> {
        self.by_id.get(id).and_then(|&index| self.objects.get(index))
    }

    /// Assemble the OpenAI list body from the objects visible to `principal`.
    pub(super) fn list_body(&self, overlay: &Overlay, principal: Option<PrincipalView<'_>>) -> Bytes {
        let visible: Vec<&CatalogObject> = self
            .objects
            .iter()
            .filter(|object| overlay.visible(object, principal))
            .collect();
        join_objects(br#"{"object":"list","data":["#, &visible, Format::OpenAi, b"]}")
    }

    /// Assemble one Anthropic list page from the objects visible to
    /// `principal`, newest first. A cursor that names no visible model is
    /// rejected.
    pub(super) fn anthropic_page(
        &self,
        overlay: &Overlay,
        principal: Option<PrincipalView<'_>>,
        page: &Page<'_>,
    ) -> Result<Bytes, Cursor> {
        let visible: Vec<&CatalogObject> = self
            .newest_first
            .iter()
            .filter_map(|&index| self.objects.get(index))
            .filter(|object| overlay.visible(object, principal))
            .collect();
        let (start, end, has_more) = page.range(&visible)?;
        let objects = visible.get(start..end).unwrap_or_default();
        let suffix = serde_json::json!({
            "first_id": objects.first().map(|o| o.id.as_str()),
            "last_id": objects.last().map(|o| o.id.as_str()),
            "has_more": has_more,
        })
        .to_string();
        // Splice the pre-serialized objects in front of the pagination fields.
        let suffix = format!("],{}", suffix.strip_prefix('{').unwrap_or(&suffix));
        Ok(join_objects(
            br#"{"data":["#,
            objects,
            Format::Anthropic,
            suffix.as_bytes(),
        ))
    }
}

/// Concatenate pre-serialized objects between `prefix` and `suffix`.
fn join_objects(prefix: &[u8], objects: &[&CatalogObject], format: Format, suffix: &[u8]) -> Bytes {
    let len = prefix.len() + suffix.len() + objects.iter().map(|o| o.json(format).len() + 1).sum::<usize>();
    let mut body = BytesMut::with_capacity(len);
    body.put_slice(prefix);
    for (index, object) in objects.iter().enumerate() {
        if index > 0 {
            body.put_u8(b',');
        }
        body.put_slice(object.json(format));
    }
    body.put_slice(suffix);
    body.freeze()
}

// -----------------------------------------------------------------------------
// Serialization
// -----------------------------------------------------------------------------

/// Metadata the upstream reported for one model. Nothing is taken from config.
struct Identity<'a> {
    /// Unix creation time.
    created: Option<u64>,
    /// Owning organization.
    owned_by: Option<&'a str>,
    /// Human-readable name.
    display_name: Option<&'a str>,
    /// Capability details.
    capabilities: Option<&'a serde_json::Value>,
    /// Maximum input context window.
    max_input_tokens: Option<u64>,
    /// Largest accepted `max_tokens` value.
    max_tokens: Option<u64>,
}

impl<'a> Identity<'a> {
    /// Read what `upstream` reported; everything is unknown in static mode.
    fn from_upstream(upstream: Option<&'a UpstreamModel>) -> Self {
        Self {
            created: upstream.and_then(UpstreamModel::created),
            owned_by: upstream.and_then(|model| model.owned_by.as_deref()),
            display_name: upstream.and_then(|model| model.display_name.as_deref()),
            capabilities: upstream.and_then(|model| model.capabilities.as_ref()),
            max_input_tokens: upstream.and_then(|model| model.max_input_tokens),
            max_tokens: upstream.and_then(|model| model.max_tokens),
        }
    }
}

/// OpenAI model object with optional catalog metadata.
#[derive(Serialize)]
struct OpenAiModel<'a> {
    /// Model ID.
    id: &'a str,
    /// Always `model`.
    object: &'static str,
    /// Unix creation timestamp, `0` when unknown.
    created: u64,
    /// Owning organization.
    owned_by: &'a str,
    /// Catalog metadata, omitted when empty.
    #[serde(skip_serializing_if = "Option::is_none")]
    praxis: Option<&'a CatalogMeta<'a>>,
}

/// Anthropic model object with optional catalog metadata.
#[derive(Serialize)]
struct AnthropicModel<'a> {
    /// Model ID.
    id: &'a str,
    /// Always `model`.
    #[serde(rename = "type")]
    kind: &'static str,
    /// Human-readable name, the ID when unknown.
    display_name: &'a str,
    /// RFC 3339 creation time, the Unix epoch when unknown.
    created_at: String,
    /// Capability details, `null` when the upstream reports none.
    capabilities: Option<&'a serde_json::Value>,
    /// Maximum input context window, `null` when unknown.
    max_input_tokens: Option<u64>,
    /// Largest accepted `max_tokens` value, `null` when unknown.
    max_tokens: Option<u64>,
    /// Catalog metadata, omitted when empty.
    #[serde(skip_serializing_if = "Option::is_none")]
    praxis: Option<&'a CatalogMeta<'a>>,
}

/// Catalog metadata under the `praxis` key.
#[derive(Clone, Copy, Serialize)]
struct CatalogMeta<'a> {
    /// Upstream display name, in formats without a native field for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    display_name: Option<&'a str>,
    /// Alias IDs of a canonical entry.
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    aliases: &'a [String],
    /// Canonical ID of an alias object.
    #[serde(skip_serializing_if = "Option::is_none")]
    alias_of: Option<&'a str>,
}

impl CatalogMeta<'_> {
    /// Metadata with no fields set.
    const EMPTY: CatalogMeta<'static> = CatalogMeta {
        display_name: None,
        aliases: &[],
        alias_of: None,
    };

    /// Whether no metadata field would be serialized.
    fn is_empty(&self) -> bool {
        self.display_name.is_none() && self.aliases.is_empty() && self.alias_of.is_none()
    }
}

/// Serialize one OpenAI model object once, when the catalog is built.
fn serialize_openai(id: &str, identity: &Identity<'_>, meta: &CatalogMeta<'_>) -> Result<Bytes, FilterError> {
    let meta = CatalogMeta {
        display_name: identity.display_name,
        ..*meta
    };
    let object = OpenAiModel {
        id,
        object: "model",
        created: identity.created.unwrap_or(UNKNOWN_CREATED),
        owned_by: identity.owned_by.unwrap_or(DEFAULT_OWNED_BY),
        praxis: (!meta.is_empty()).then_some(&meta),
    };
    to_bytes(id, &object)
}

/// Serialize one Anthropic model object once, when the catalog is built.
fn serialize_anthropic(id: &str, identity: &Identity<'_>, meta: &CatalogMeta<'_>) -> Result<Bytes, FilterError> {
    let created = i64::try_from(identity.created.unwrap_or(UNKNOWN_CREATED)).unwrap_or_default();
    let object = AnthropicModel {
        id,
        kind: "model",
        display_name: identity.display_name.unwrap_or(id),
        created_at: DateTime::from_timestamp(created, 0)
            .unwrap_or_default()
            .to_rfc3339_opts(SecondsFormat::Secs, true),
        capabilities: identity.capabilities,
        max_input_tokens: identity.max_input_tokens,
        max_tokens: identity.max_tokens,
        praxis: (!meta.is_empty()).then_some(meta),
    };
    to_bytes(id, &object)
}

/// Serialize a model object.
fn to_bytes(id: &str, object: &impl Serialize) -> Result<Bytes, FilterError> {
    serde_json::to_vec(object)
        .map(Bytes::from)
        .map_err(|error| format!("model_catalog: failed to serialize model '{id}': {error}").into())
}
