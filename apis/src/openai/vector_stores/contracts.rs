// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Wire contracts for the OpenAI Vector Stores API.
//!
//! Component names match the pinned OpenAI specification so drift checks
//! compare like with like. The shared `ErrorResponse` envelope lives in
//! [`crate::openai::error`]. Serialization choices that the pin leaves open:
//!
//! - An empty list page reports `""` for `first_id` and `last_id`, because the pin requires both as non-null strings.
//! - Optional non-nullable fields are omitted when absent; required nullable fields (`last_active_at`, `last_error`,
//!   `metadata`, `next_page`, …) are always emitted.
//! - `minItems: 1` sits on the string *items* of `query` and `search_query` in the pin, which is a no-op. The schema
//!   reproduces it verbatim and the DTO does not enforce it.
//! - The `type` values of the two discriminators (`ChunkingStrategyRequestParam` and `CompoundFilter.filters`) are not
//!   schema names and carry no mapping in the pin. Serde dispatches on `type` (chunking) or by shape (filters).

#![expect(
    clippy::large_stack_frames,
    reason = "utoipa macro-generated schema builders allocate large temporary values"
)]
#![expect(
    unused_qualifications,
    reason = "utoipa's `inline` expansion qualifies the field type it inlines"
)]
#![expect(
    dead_code,
    reason = "wire types are consumed by handlers and the registry contracts added in follow-up changes"
)]

use std::{borrow::Cow, collections::BTreeMap};

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Number, Value};
use utoipa::{
    PartialSchema, ToSchema,
    openapi::{
        RefOr,
        schema::{
            AdditionalProperties, AnyOfBuilder, ArrayBuilder, Discriminator, Object, ObjectBuilder, OneOfBuilder, Ref,
            Schema, SchemaFormat, Type,
        },
    },
};

// -----------------------------------------------------------------------------
// Schema helpers
// -----------------------------------------------------------------------------

/// Wrap a built object as a schema.
fn inline(object: Object) -> RefOr<Schema> {
    RefOr::T(Schema::Object(object))
}

/// `{type: "null"}`.
fn null_schema() -> RefOr<Schema> {
    inline(ObjectBuilder::new().schema_type(Type::Null).build())
}

/// `anyOf: [inner, {type: "null"}]`, the nullable form the pin uses.
fn nullable_any_of(inner: RefOr<Schema>) -> RefOr<Schema> {
    RefOr::T(Schema::AnyOf(
        AnyOfBuilder::new().item(inner).item(null_schema()).build(),
    ))
}

/// A plain `type: string` builder.
fn string_builder() -> ObjectBuilder {
    ObjectBuilder::new().schema_type(Type::String)
}

/// A plain `type: integer` builder with no format.
fn integer_builder() -> ObjectBuilder {
    ObjectBuilder::new().schema_type(Type::Integer)
}

/// A string constrained to one value, as the pin's `enum` const discriminators are.
fn const_string(value: &'static str, description: Option<&'static str>) -> RefOr<Schema> {
    inline(
        string_builder()
            .enum_values(Some([value]))
            .description(description)
            .build(),
    )
}

/// Plain `type: integer` with no format or bounds.
fn integer_schema() -> RefOr<Schema> {
    inline(integer_builder().build())
}

/// `max_chunk_size_tokens`: 100 to 4096.
fn chunk_size_schema() -> RefOr<Schema> {
    inline(
        integer_builder()
            .minimum(Some(100))
            .maximum(Some(4096))
            .description(Some(
                "The maximum number of tokens in each chunk. The default value is `800`. \
                 The minimum value is `100` and the maximum value is `4096`.",
            ))
            .build(),
    )
}

/// `days`: 1 to 365.
fn expiration_days_schema() -> RefOr<Schema> {
    inline(
        integer_builder()
            .minimum(Some(1))
            .maximum(Some(365))
            .description(Some(
                "The number of days after the anchor time that the vector store will expire.",
            ))
            .build(),
    )
}

/// `max_num_results`: 1 to 50, default 10.
fn max_num_results_schema() -> RefOr<Schema> {
    inline(
        integer_builder()
            .minimum(Some(1))
            .maximum(Some(50))
            .default(Some(Value::from(10)))
            .description(Some(
                "The maximum number of results to return. This number should be between 1 and 50 inclusive.",
            ))
            .build(),
    )
}

/// An integer Unix timestamp (`format: unixtime`).
fn unixtime_builder() -> ObjectBuilder {
    integer_builder().format(Some(SchemaFormat::Custom("unixtime".to_owned())))
}

/// Deserialize a present value, wrapping it in `Some` so an explicit `null`
/// is distinguishable from an absent field (which stays `None` via `default`).
fn deserialize_present<'de, T, D>(deserializer: D) -> Result<Option<T>, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// Deserialize a field that must be present, even when its value may be `null`.
///
/// A transparent newtype over `Option` would otherwise treat a missing field
/// as `null`.
fn deserialize_required<'de, T, D>(deserializer: D) -> Result<T, D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    T::deserialize(deserializer)
}

// -----------------------------------------------------------------------------
// Metadata and attributes
// -----------------------------------------------------------------------------

/// Set of up to 16 string key-value pairs, or `null`.
///
/// Kept local rather than shared with Conversations, whose `Metadata` is
/// narrowed by a Conversations contract exception. The inner `Option` makes a
/// required field accept an explicit `null`.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(transparent)]
pub(crate) struct Metadata(Option<BTreeMap<String, String>>);

impl Metadata {
    /// Wrap a metadata map.
    #[must_use]
    pub(crate) const fn new(map: BTreeMap<String, String>) -> Self {
        Self(Some(map))
    }

    /// The `null` metadata value.
    #[must_use]
    pub(crate) const fn null() -> Self {
        Self(None)
    }

    /// Borrow the map, or `None` for `null`.
    #[must_use]
    pub(crate) const fn as_map(&self) -> Option<&BTreeMap<String, String>> {
        self.0.as_ref()
    }
}

impl PartialSchema for Metadata {
    fn schema() -> RefOr<Schema> {
        nullable_any_of(inline(
            ObjectBuilder::new()
                .description(Some(
                    "Set of 16 key-value pairs that can be attached to an object. This can be\n\
                     useful for storing additional information about the object in a structured\n\
                     format, and querying for objects via API or the dashboard.\n\n\
                     Keys are strings with a maximum length of 64 characters. Values are strings\n\
                     with a maximum length of 512 characters.\n",
                ))
                .additional_properties(Some(AdditionalProperties::RefOr(inline(string_builder().build()))))
                .build(),
        ))
    }
}

impl ToSchema for Metadata {
    fn name() -> Cow<'static, str> {
        Cow::Borrowed("Metadata")
    }
}

/// One attribute value: a string, number or boolean.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum AttributeValue {
    /// A string value (at most 512 characters upstream).
    String(String),
    /// A numeric value.
    Number(Number),
    /// A boolean value.
    Bool(bool),
}

/// Attributes attached to a vector store file, or `null`.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(transparent)]
pub(crate) struct VectorStoreFileAttributes(Option<BTreeMap<String, AttributeValue>>);

impl VectorStoreFileAttributes {
    /// Wrap an attribute map.
    #[must_use]
    pub(crate) const fn new(map: BTreeMap<String, AttributeValue>) -> Self {
        Self(Some(map))
    }

    /// The `null` attributes value.
    #[must_use]
    pub(crate) const fn null() -> Self {
        Self(None)
    }

    /// Borrow the map, or `None` for `null`.
    #[must_use]
    pub(crate) const fn as_map(&self) -> Option<&BTreeMap<String, AttributeValue>> {
        self.0.as_ref()
    }
}

impl PartialSchema for VectorStoreFileAttributes {
    fn schema() -> RefOr<Schema> {
        let value = RefOr::T(Schema::OneOf(
            OneOfBuilder::new()
                .item(inline(string_builder().max_length(Some(512)).build()))
                .item(inline(ObjectBuilder::new().schema_type(Type::Number).build()))
                .item(inline(ObjectBuilder::new().schema_type(Type::Boolean).build()))
                .build(),
        ));
        nullable_any_of(inline(
            ObjectBuilder::new()
                .description(Some(
                    "Set of 16 key-value pairs that can be attached to an object. This can be\n\
                     useful for storing additional information about the object in a structured\n\
                     format, and querying for objects via API or the dashboard. Keys are strings\n\
                     with a maximum length of 64 characters. Values are strings with a maximum\n\
                     length of 512 characters, booleans, or numbers.\n",
                ))
                .max_properties(Some(16))
                .property_names(Some(string_builder().max_length(Some(64))))
                .additional_properties(Some(AdditionalProperties::RefOr(value)))
                .build(),
        ))
    }
}

impl ToSchema for VectorStoreFileAttributes {
    fn name() -> Cow<'static, str> {
        Cow::Borrowed("VectorStoreFileAttributes")
    }
}

// -----------------------------------------------------------------------------
// Chunking strategies
// -----------------------------------------------------------------------------

/// Static chunking parameters.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct StaticChunkingStrategy {
    /// The maximum number of tokens in each chunk. The default value is `800`.
    /// The minimum value is `100` and the maximum value is `4096`.
    #[schema(schema_with = chunk_size_schema)]
    max_chunk_size_tokens: u32,
    /// The number of tokens that overlap between chunks. The default value is
    /// `400`.
    ///
    /// Note that the overlap must not exceed half of `max_chunk_size_tokens`.
    #[schema(schema_with = integer_schema)]
    chunk_overlap_tokens: u32,
}

impl StaticChunkingStrategy {
    /// Build static chunking parameters.
    #[must_use]
    pub(crate) const fn new(max_chunk_size_tokens: u32, chunk_overlap_tokens: u32) -> Self {
        Self {
            max_chunk_size_tokens,
            chunk_overlap_tokens,
        }
    }
}

/// Schema-only component for `{"type": "auto"}`.
#[derive(ToSchema)]
#[schema(title = "Auto Chunking Strategy")]
#[serde(deny_unknown_fields)]
pub(crate) struct AutoChunkingStrategyRequestParam {
    /// Always `auto`.
    #[schema(schema_with = auto_type_schema)]
    r#type: String,
}

/// Schema-only component for `{"type": "static", "static": {…}}` requests.
#[derive(ToSchema)]
#[schema(title = "Static Chunking Strategy")]
#[serde(deny_unknown_fields)]
pub(crate) struct StaticChunkingStrategyRequestParam {
    /// Always `static`.
    #[schema(schema_with = static_type_schema)]
    r#type: String,
    /// Chunk size and overlap.
    #[schema(rename = "static")]
    static_: StaticChunkingStrategy,
}

/// `{"type": "static", "static": {…}}` as returned on a file.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(title = "Static Chunking Strategy")]
pub(crate) struct StaticChunkingStrategyResponseParam {
    /// Always `static`.
    #[schema(schema_with = static_type_schema)]
    r#type: StaticTag,
    /// Chunk size and overlap.
    #[serde(rename = "static")]
    #[schema(rename = "static")]
    static_: StaticChunkingStrategy,
}

/// Returned when the chunking strategy is unknown, typically because the file
/// was indexed before `chunking_strategy` existed.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, ToSchema)]
#[schema(title = "Other Chunking Strategy")]
#[serde(deny_unknown_fields)]
pub(crate) struct OtherChunkingStrategyResponseParam {
    /// Always `other`.
    #[schema(schema_with = other_type_schema)]
    r#type: OtherTag,
}

/// The constant `"static"` tag.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum StaticTag {
    /// `"static"`.
    Static,
}

/// The constant `"other"` tag.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum OtherTag {
    /// `"other"`.
    Other,
}

/// Chunking strategy chosen on a request.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum ChunkingStrategyRequestParam {
    /// The default strategy: 800 tokens per chunk, 400 overlap.
    ///
    /// A struct variant so `deny_unknown_fields` rejects extra keys.
    Auto {},
    /// Caller-chosen chunk size and overlap.
    Static {
        /// Chunk size and overlap.
        #[serde(rename = "static")]
        static_: StaticChunkingStrategy,
    },
}

impl ChunkingStrategyRequestParam {
    /// Register the two variant components this union references.
    fn collect_variants(schemas: &mut Vec<(String, RefOr<Schema>)>) {
        schemas.push((
            <AutoChunkingStrategyRequestParam as ToSchema>::name().into_owned(),
            <AutoChunkingStrategyRequestParam as PartialSchema>::schema(),
        ));
        <AutoChunkingStrategyRequestParam as ToSchema>::schemas(schemas);
        schemas.push((
            <StaticChunkingStrategyRequestParam as ToSchema>::name().into_owned(),
            <StaticChunkingStrategyRequestParam as PartialSchema>::schema(),
        ));
        <StaticChunkingStrategyRequestParam as ToSchema>::schemas(schemas);
    }

    /// The `oneOf` of the two request variants.
    fn one_of() -> OneOfBuilder {
        OneOfBuilder::new()
            .item(Ref::from_schema_name("AutoChunkingStrategyRequestParam"))
            .item(Ref::from_schema_name("StaticChunkingStrategyRequestParam"))
    }
}

impl PartialSchema for ChunkingStrategyRequestParam {
    /// Component form with a discriminator, as `CreateVectorStoreFileRequest`
    /// references it.
    fn schema() -> RefOr<Schema> {
        RefOr::T(Schema::OneOf(
            Self::one_of()
                .description(Some(
                    "The chunking strategy used to chunk the file(s). If not set, will use the `auto` strategy.",
                ))
                .schema_type(Type::Object)
                .discriminator(Some(Discriminator::new("type")))
                .build(),
        ))
    }
}

impl ToSchema for ChunkingStrategyRequestParam {
    fn name() -> Cow<'static, str> {
        Cow::Borrowed("ChunkingStrategyRequestParam")
    }

    fn schemas(schemas: &mut Vec<(String, RefOr<Schema>)>) {
        Self::collect_variants(schemas);
    }
}

/// The create-store form of [`ChunkingStrategyRequestParam`]: inline, without a
/// discriminator, and described as applying only when `file_ids` is non-empty.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(transparent)]
pub(crate) struct CreateStoreChunkingStrategy(ChunkingStrategyRequestParam);

impl PartialSchema for CreateStoreChunkingStrategy {
    fn schema() -> RefOr<Schema> {
        RefOr::T(Schema::OneOf(
            ChunkingStrategyRequestParam::one_of()
                .description(Some(
                    "The chunking strategy used to chunk the file(s). If not set, will use the `auto` strategy. \
                     Only applicable if `file_ids` is non-empty.",
                ))
                .schema_type(Type::Object)
                .build(),
        ))
    }
}

impl ToSchema for CreateStoreChunkingStrategy {
    fn name() -> Cow<'static, str> {
        Cow::Borrowed("CreateStoreChunkingStrategy")
    }

    fn schemas(schemas: &mut Vec<(String, RefOr<Schema>)>) {
        ChunkingStrategyRequestParam::collect_variants(schemas);
    }
}

/// The chunking strategy reported on a vector store file.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum VectorStoreFileChunkingStrategy {
    /// Caller-chosen strategy.
    Static(StaticChunkingStrategyResponseParam),
    /// Unknown strategy.
    Other(OtherChunkingStrategyResponseParam),
}

impl PartialSchema for VectorStoreFileChunkingStrategy {
    fn schema() -> RefOr<Schema> {
        RefOr::T(Schema::OneOf(
            OneOfBuilder::new()
                .item(Ref::from_schema_name("StaticChunkingStrategyResponseParam"))
                .item(Ref::from_schema_name("OtherChunkingStrategyResponseParam"))
                .description(Some("The strategy used to chunk the file."))
                .schema_type(Type::Object)
                .build(),
        ))
    }
}

impl ToSchema for VectorStoreFileChunkingStrategy {
    fn name() -> Cow<'static, str> {
        Cow::Borrowed("VectorStoreFileChunkingStrategy")
    }

    fn schemas(schemas: &mut Vec<(String, RefOr<Schema>)>) {
        schemas.push((
            <StaticChunkingStrategyResponseParam as ToSchema>::name().into_owned(),
            <StaticChunkingStrategyResponseParam as PartialSchema>::schema(),
        ));
        <StaticChunkingStrategyResponseParam as ToSchema>::schemas(schemas);
        schemas.push((
            <OtherChunkingStrategyResponseParam as ToSchema>::name().into_owned(),
            <OtherChunkingStrategyResponseParam as PartialSchema>::schema(),
        ));
        <OtherChunkingStrategyResponseParam as ToSchema>::schemas(schemas);
    }
}

impl VectorStoreFileChunkingStrategy {
    /// A caller-chosen strategy.
    #[must_use]
    pub(crate) const fn static_(max_chunk_size_tokens: u32, chunk_overlap_tokens: u32) -> Self {
        Self::Static(StaticChunkingStrategyResponseParam {
            r#type: StaticTag::Static,
            static_: StaticChunkingStrategy::new(max_chunk_size_tokens, chunk_overlap_tokens),
        })
    }

    /// An unknown strategy.
    #[must_use]
    pub(crate) const fn other() -> Self {
        Self::Other(OtherChunkingStrategyResponseParam {
            r#type: OtherTag::Other,
        })
    }
}

/// `type: string, enum: [auto]`.
fn auto_type_schema() -> RefOr<Schema> {
    const_string("auto", Some("Always `auto`."))
}

/// `type: string, enum: [static]`.
fn static_type_schema() -> RefOr<Schema> {
    const_string("static", Some("Always `static`."))
}

/// `type: string, enum: [other]`.
fn other_type_schema() -> RefOr<Schema> {
    const_string("other", Some("Always `other`."))
}

// -----------------------------------------------------------------------------
// Filters
// -----------------------------------------------------------------------------

/// Comparison operator of a [`ComparisonFilter`].
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ComparisonType {
    /// Equals.
    Eq,
    /// Not equal.
    Ne,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Gte,
    /// Less than.
    Lt,
    /// Less than or equal.
    Lte,
    /// In.
    In,
    /// Not in.
    Nin,
}

/// Array element of a comparison `value`: a string or a number.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum ComparisonArrayItem {
    /// A string element.
    String(String),
    /// A numeric element.
    Number(Number),
}

/// The value a [`ComparisonFilter`] compares against.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum ComparisonValue {
    /// A string.
    String(String),
    /// A number.
    Number(Number),
    /// A boolean.
    Bool(bool),
    /// An array of strings or numbers.
    Array(Vec<ComparisonArrayItem>),
}

/// Compare an attribute key to a value with an operator.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize, ToSchema)]
#[schema(title = "Comparison Filter")]
#[serde(deny_unknown_fields)]
pub(crate) struct ComparisonFilter {
    /// Specifies the comparison operator: `eq`, `ne`, `gt`, `gte`, `lt`, `lte`,
    /// `in`, `nin`.
    #[serde(rename = "type")]
    #[schema(rename = "type", schema_with = comparison_type_schema)]
    comparison_type: ComparisonType,
    /// The key to compare against the value.
    key: String,
    /// The value to compare against the attribute key; supports string,
    /// number, or boolean types.
    #[schema(schema_with = comparison_value_schema)]
    value: ComparisonValue,
}

impl ComparisonFilter {
    /// Build a comparison.
    #[must_use]
    pub(crate) fn new(comparison_type: ComparisonType, key: impl Into<String>, value: ComparisonValue) -> Self {
        Self {
            comparison_type,
            key: key.into(),
            value,
        }
    }
}

/// Operator of a [`CompoundFilter`].
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CompoundType {
    /// All filters must match.
    And,
    /// Any filter may match.
    Or,
}

/// Combine multiple filters using `and` or `or`.
#[cfg_attr(
    not(test),
    expect(
        clippy::missing_docs_in_private_items,
        reason = "the pin gives these fields no description; a doc comment would wrap their `$ref` in `allOf`"
    )
)]
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize, ToSchema)]
#[schema(title = "Compound Filter")]
#[serde(deny_unknown_fields)]
pub(crate) struct CompoundFilter {
    /// Type of operation: `and` or `or`.
    #[serde(rename = "type")]
    #[schema(rename = "type", schema_with = compound_type_schema)]
    compound_type: CompoundType,
    // Array of filters to combine.
    #[schema(inline)]
    filters: CompoundFilterItems,
}

impl CompoundFilter {
    /// Build a compound filter.
    #[must_use]
    pub(crate) const fn new(compound_type: CompoundType, filters: Vec<Filter>) -> Self {
        Self {
            compound_type,
            filters: CompoundFilterItems(filters),
        }
    }
}

/// A comparison or a compound filter. Variants are told apart by shape
/// because the pin gives its discriminator no mapping.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum Filter {
    /// A leaf comparison.
    Comparison(ComparisonFilter),
    /// A recursive combination.
    Compound(CompoundFilter),
}

impl Filter {
    /// Register both members. [`CompoundFilter`] is pushed without recursing
    /// into its own `schemas`, which would loop back here.
    fn collect_members(schemas: &mut Vec<(String, RefOr<Schema>)>) {
        schemas.push((
            <ComparisonFilter as ToSchema>::name().into_owned(),
            <ComparisonFilter as PartialSchema>::schema(),
        ));
        <ComparisonFilter as ToSchema>::schemas(schemas);
        schemas.push((
            <CompoundFilter as ToSchema>::name().into_owned(),
            <CompoundFilter as PartialSchema>::schema(),
        ));
    }

    /// `oneOf: [$ref ComparisonFilter, $ref CompoundFilter]`.
    fn one_of() -> OneOfBuilder {
        OneOfBuilder::new()
            .item(Ref::from_schema_name("ComparisonFilter"))
            .item(Ref::from_schema_name("CompoundFilter"))
    }
}

impl PartialSchema for Filter {
    fn schema() -> RefOr<Schema> {
        RefOr::T(Schema::OneOf(Self::one_of().build()))
    }
}

impl ToSchema for Filter {
    fn name() -> Cow<'static, str> {
        Cow::Borrowed("Filter")
    }

    fn schemas(schemas: &mut Vec<(String, RefOr<Schema>)>) {
        Self::collect_members(schemas);
    }
}

/// The `filters` array of a [`CompoundFilter`], whose items carry the pin's
/// unmapped `type` discriminator.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(transparent)]
pub(crate) struct CompoundFilterItems(Vec<Filter>);

impl PartialSchema for CompoundFilterItems {
    fn schema() -> RefOr<Schema> {
        RefOr::T(Schema::Array(
            ArrayBuilder::new()
                .description(Some(
                    "Array of filters to combine. Items can be `ComparisonFilter` or `CompoundFilter`.",
                ))
                .items(RefOr::T(Schema::OneOf(
                    Filter::one_of().discriminator(Some(Discriminator::new("type"))).build(),
                )))
                .build(),
        ))
    }
}

impl ToSchema for CompoundFilterItems {
    fn name() -> Cow<'static, str> {
        Cow::Borrowed("CompoundFilterItems")
    }

    fn schemas(schemas: &mut Vec<(String, RefOr<Schema>)>) {
        Filter::collect_members(schemas);
    }
}

/// Inline comparison operator enum, default `eq`.
fn comparison_type_schema() -> RefOr<Schema> {
    inline(
        string_builder()
            .enum_values(Some(["eq", "ne", "gt", "gte", "lt", "lte", "in", "nin"]))
            .default(Some(Value::from("eq")))
            .description(Some(
                "Specifies the comparison operator: `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`, `nin`.",
            ))
            .build(),
    )
}

/// Inline `and`/`or` enum.
fn compound_type_schema() -> RefOr<Schema> {
    inline(
        string_builder()
            .enum_values(Some(["and", "or"]))
            .description(Some("Type of operation: `and` or `or`."))
            .build(),
    )
}

/// Inline comparison value: string, number, boolean, or an array of strings or numbers.
fn comparison_value_schema() -> RefOr<Schema> {
    let element = RefOr::T(Schema::OneOf(
        OneOfBuilder::new()
            .item(inline(string_builder().build()))
            .item(inline(ObjectBuilder::new().schema_type(Type::Number).build()))
            .build(),
    ));
    RefOr::T(Schema::OneOf(
        OneOfBuilder::new()
            .item(inline(string_builder().build()))
            .item(inline(ObjectBuilder::new().schema_type(Type::Number).build()))
            .item(inline(ObjectBuilder::new().schema_type(Type::Boolean).build()))
            .item(RefOr::T(Schema::Array(ArrayBuilder::new().items(element).build())))
            .description(Some(
                "The value to compare against the attribute key; supports string, number, or boolean types.",
            ))
            .build(),
    ))
}

// -----------------------------------------------------------------------------
// Shared objects
// -----------------------------------------------------------------------------

/// Anchor an expiration is measured from.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ExpirationAnchor {
    /// Measured from the last time the store was active.
    LastActiveAt,
}

/// The expiration policy for a vector store.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize, ToSchema)]
#[schema(title = "Vector store expiration policy")]
pub(crate) struct VectorStoreExpirationAfter {
    /// Anchor timestamp after which the expiration policy applies. Supported
    /// anchors: `last_active_at`.
    #[schema(schema_with = expiration_anchor_schema)]
    anchor: ExpirationAnchor,
    /// The number of days after the anchor time that the vector store will
    /// expire.
    #[schema(schema_with = expiration_days_schema)]
    days: u32,
}

impl VectorStoreExpirationAfter {
    /// Build an expiration policy anchored on `last_active_at`.
    #[must_use]
    pub(crate) const fn new(days: u32) -> Self {
        Self {
            anchor: ExpirationAnchor::LastActiveAt,
            days,
        }
    }
}

/// Inline `last_active_at` anchor enum.
fn expiration_anchor_schema() -> RefOr<Schema> {
    const_string(
        "last_active_at",
        Some("Anchor timestamp after which the expiration policy applies. Supported anchors: `last_active_at`."),
    )
}

// -----------------------------------------------------------------------------
// Requests
// -----------------------------------------------------------------------------

/// Body of `createVectorStore`.
#[cfg_attr(
    not(test),
    expect(
        clippy::missing_docs_in_private_items,
        reason = "the pin gives these fields no description; a doc comment would wrap their `$ref` in `allOf`"
    )
)]
#[derive(Clone, Debug, Default, Deserialize, PartialEq, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct CreateVectorStoreRequest {
    /// A list of File IDs that the vector store should use. Useful for tools
    /// like `file_search` that can access files.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(nullable = false, max_items = 500)]
    file_ids: Option<Vec<String>>,
    /// The name of the vector store.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(nullable = false)]
    name: Option<String>,
    /// A description for the vector store. Can be used to describe the vector
    /// store's purpose.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(nullable = false)]
    description: Option<String>,
    // The expiration policy for a vector store.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(nullable = false)]
    expires_after: Option<VectorStoreExpirationAfter>,
    // The chunking strategy used to chunk the file(s).
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(nullable = false, inline)]
    chunking_strategy: Option<CreateStoreChunkingStrategy>,
    // Metadata attached to the vector store.
    #[serde(default)]
    #[schema(nullable = false)]
    metadata: Option<Metadata>,
}

/// Body of `modifyVectorStore`. `Some(None)` is an explicit `null`; `None` is
/// an absent field.
#[cfg_attr(
    not(test),
    expect(
        clippy::missing_docs_in_private_items,
        reason = "the pin gives these fields no description; a doc comment would wrap their `$ref` in `allOf`"
    )
)]
#[expect(
    clippy::option_option,
    reason = "`Some(None)` is an explicit `null` and `None` an absent field, which the pin treats differently"
)]
#[derive(Clone, Debug, Default, Deserialize, PartialEq, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct UpdateVectorStoreRequest {
    /// The name of the vector store; `null` clears it.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(schema_with = nullable_name_schema)]
    name: Option<Option<String>>,
    // The expiration policy; `null` clears it.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(schema_with = nullable_expires_after_schema)]
    expires_after: Option<Option<VectorStoreExpirationAfter>>,
    // Metadata; `null` clears it.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(nullable = false)]
    metadata: Option<Metadata>,
}

/// `type: [string, null]` with the pin's description.
fn nullable_name_schema() -> RefOr<Schema> {
    inline(
        ObjectBuilder::new()
            .schema_type(utoipa::openapi::schema::SchemaType::from_iter([
                Type::String,
                Type::Null,
            ]))
            .description(Some("The name of the vector store."))
            .build(),
    )
}

/// `anyOf: [$ref VectorStoreExpirationAfter, null]`.
///
/// The pin writes `allOf [$ref, {nullable: true}]`, a 3.0 idiom with no effect
/// in a 3.1 document. This keeps the intended "clear the expiration" meaning.
fn nullable_expires_after_schema() -> RefOr<Schema> {
    nullable_any_of(Ref::from_schema_name("VectorStoreExpirationAfter").into())
}

/// Body of `searchVectorStore`.
#[cfg_attr(
    not(test),
    expect(
        clippy::missing_docs_in_private_items,
        reason = "the pin gives these fields no description; a doc comment would wrap their `$ref` in `allOf`"
    )
)]
#[derive(Clone, Debug, Deserialize, PartialEq, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct VectorStoreSearchRequest {
    /// A query string for a search.
    #[schema(schema_with = search_query_schema)]
    query: SearchQuery,
    /// Whether to rewrite the natural language query for vector search.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(nullable = false, default = false)]
    rewrite_query: Option<bool>,
    /// The maximum number of results to return. This number should be between
    /// 1 and 50 inclusive.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(schema_with = max_num_results_schema)]
    max_num_results: Option<u32>,
    // A filter to apply based on file attributes.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(nullable = false, inline)]
    filters: Option<Filter>,
    // Ranking options for search.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(nullable = false, inline)]
    ranking_options: Option<SearchRankingOptions>,
}

/// A search query: one string or an array of strings.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(untagged)]
pub(crate) enum SearchQuery {
    /// A single query.
    One(String),
    /// A possibly empty list of queries.
    Many(Vec<String>),
}

/// Inline `query` schema, reproducing the pin's `minItems` on the string items.
fn search_query_schema() -> RefOr<Schema> {
    RefOr::T(Schema::OneOf(
        OneOfBuilder::new()
            .item(inline(string_builder().build()))
            .item(RefOr::T(Schema::Array(
                ArrayBuilder::new().items(search_query_item_schema()).build(),
            )))
            .description(Some("A query string for a search"))
            .build(),
    ))
}

/// A query string carrying the pin's misplaced `minItems: 1` extension.
fn search_query_item_schema() -> RefOr<Schema> {
    min_items_string("A list of queries to search for.")
}

/// A string schema with the pin's misplaced `minItems: 1`.
///
/// `minItems` is an array keyword that applies to nothing on a string, so the
/// pin's authors evidently meant the array. It is reproduced verbatim to keep
/// the drift comparison exact and is not enforced.
fn min_items_string(description: &'static str) -> RefOr<Schema> {
    // `Object` has no `minItems`; an array builder retyped as a string does.
    // utoipa always serializes the array default `items: {}` beside it.
    RefOr::T(Schema::Array(
        ArrayBuilder::new()
            .schema_type(Type::String)
            .description(Some(description))
            .min_items(Some(1))
            .build(),
    ))
}

/// A number from 0 to 1 with no `format`, as the pin declares scores.
fn unit_number_builder() -> ObjectBuilder {
    ObjectBuilder::new()
        .schema_type(Type::Number)
        .minimum(Some(0))
        .maximum(Some(1))
}

/// `score_threshold`: 0 to 1, default 0.
fn score_threshold_schema() -> RefOr<Schema> {
    inline(unit_number_builder().default(Some(Value::from(0))).build())
}

/// `score`: the similarity score, 0 to 1.
fn score_schema() -> RefOr<Schema> {
    inline(
        unit_number_builder()
            .description(Some("The similarity score for the result."))
            .build(),
    )
}

/// Ranking options for a search.
#[derive(Clone, Debug, Deserialize, PartialEq, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct SearchRankingOptions {
    /// Enable re-ranking; set to `none` to disable, which can help reduce
    /// latency.
    #[serde(default)]
    #[schema(nullable = false, schema_with = ranker_schema)]
    ranker: Option<Ranker>,
    /// Minimum similarity score, 0 to 1.
    #[serde(default)]
    #[schema(nullable = false, schema_with = score_threshold_schema)]
    score_threshold: Option<f64>,
}

/// Re-ranker choice.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub(crate) enum Ranker {
    /// No re-ranking.
    #[serde(rename = "none")]
    None,
    /// Server-chosen ranker.
    #[serde(rename = "auto")]
    Auto,
    /// The dated default ranker.
    #[serde(rename = "default-2024-11-15")]
    Default,
}

/// Inline ranker enum, default `auto`.
fn ranker_schema() -> RefOr<Schema> {
    inline(
        string_builder()
            .enum_values(Some(["none", "auto", "default-2024-11-15"]))
            .default(Some(Value::from("auto")))
            .description(Some(
                "Enable re-ranking; set to `none` to disable, which can help reduce latency.",
            ))
            .build(),
    )
}

/// Body of `createVectorStoreFile`.
#[cfg_attr(
    not(test),
    expect(
        clippy::missing_docs_in_private_items,
        reason = "the pin gives these fields no description; a doc comment would wrap their `$ref` in `allOf`"
    )
)]
#[derive(Clone, Debug, Deserialize, PartialEq, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct CreateVectorStoreFileRequest {
    /// A File ID that the vector store should use.
    file_id: String,
    // The chunking strategy used to chunk the file.
    #[serde(default, deserialize_with = "deserialize_present")]
    #[schema(nullable = false)]
    chunking_strategy: Option<ChunkingStrategyRequestParam>,
    // Attributes attached to the file.
    #[serde(default)]
    #[schema(nullable = false)]
    attributes: Option<VectorStoreFileAttributes>,
}

/// Body of `updateVectorStoreFileAttributes`.
#[cfg_attr(
    not(test),
    expect(
        clippy::missing_docs_in_private_items,
        reason = "the pin gives these fields no description; a doc comment would wrap their `$ref` in `allOf`"
    )
)]
#[derive(Clone, Debug, Deserialize, PartialEq, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct UpdateVectorStoreFileAttributesRequest {
    // The new attributes; `null` clears them.
    #[serde(deserialize_with = "deserialize_required")]
    attributes: VectorStoreFileAttributes,
}

// -----------------------------------------------------------------------------
// Responses
// -----------------------------------------------------------------------------

// File counts by processing state. Plain comment: the pin gives the inline object no description.
#[cfg_attr(
    not(test),
    expect(
        clippy::missing_docs_in_private_items,
        reason = "the pin gives these fields no description; a doc comment would wrap their `$ref` in `allOf`"
    )
)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, ToSchema)]
pub(crate) struct VectorStoreFileCounts {
    /// The number of files that are currently being processed.
    #[schema(schema_with = integer_schema)]
    in_progress: u64,
    /// The number of files that have been successfully processed.
    #[schema(schema_with = integer_schema)]
    completed: u64,
    /// The number of files that have failed to process.
    #[schema(schema_with = integer_schema)]
    failed: u64,
    /// The number of files that were cancelled.
    #[schema(schema_with = integer_schema)]
    cancelled: u64,
    /// The total number of files.
    #[schema(schema_with = integer_schema)]
    total: u64,
}

impl VectorStoreFileCounts {
    /// Build counts; `total` is derived from the four states.
    #[must_use]
    pub(crate) const fn new(in_progress: u64, completed: u64, failed: u64, cancelled: u64) -> Self {
        Self {
            in_progress,
            completed,
            failed,
            cancelled,
            total: in_progress + completed + failed + cancelled,
        }
    }
}

/// Status of a vector store.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum VectorStoreStatus {
    /// The store expired.
    Expired,
    /// Files are still being processed.
    InProgress,
    /// The store is ready for use.
    Completed,
}

/// A collection of processed files usable by the `file_search` tool.
#[cfg_attr(
    not(test),
    expect(
        clippy::missing_docs_in_private_items,
        reason = "the pin gives these fields no description; a doc comment would wrap their `$ref` in `allOf`"
    )
)]
#[derive(Clone, Debug, Eq, PartialEq, Serialize, ToSchema)]
#[schema(title = "Vector store")]
pub(crate) struct VectorStoreObject {
    /// The identifier, which can be referenced in API endpoints.
    id: String,
    /// The object type, which is always `vector_store`.
    #[schema(schema_with = vector_store_object_schema)]
    object: &'static str,
    /// The Unix timestamp (in seconds) for when the vector store was created.
    #[schema(schema_with = unixtime_schema)]
    created_at: i64,
    /// The name of the vector store.
    name: String,
    /// Description supplied when the store was created.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(nullable = false)]
    description: Option<String>,
    /// The total number of bytes used by the files in the vector store.
    #[schema(schema_with = integer_schema)]
    usage_bytes: u64,
    // File counts by processing state.
    #[schema(inline)]
    file_counts: VectorStoreFileCounts,
    /// The status of the vector store.
    #[schema(schema_with = vector_store_status_schema)]
    status: VectorStoreStatus,
    // The expiration policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(nullable = false)]
    expires_after: Option<VectorStoreExpirationAfter>,
    /// The Unix timestamp (in seconds) for when the vector store will expire.
    #[schema(schema_with = nullable_unixtime_expires_at_schema)]
    expires_at: Option<i64>,
    /// The Unix timestamp (in seconds) for when the vector store was last
    /// active.
    #[schema(required = true, schema_with = nullable_unixtime_last_active_schema)]
    last_active_at: Option<i64>,
    // Metadata attached to the vector store.
    metadata: Metadata,
}

impl VectorStoreObject {
    /// Describe a vector store with no expiration and `null` metadata.
    #[must_use]
    #[expect(clippy::too_many_arguments, reason = "one argument per required wire field")]
    pub(crate) fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        created_at: i64,
        usage_bytes: u64,
        file_counts: VectorStoreFileCounts,
        status: VectorStoreStatus,
    ) -> Self {
        Self {
            id: id.into(),
            object: "vector_store",
            created_at,
            name: name.into(),
            description: None,
            usage_bytes,
            file_counts,
            status,
            expires_after: None,
            expires_at: None,
            last_active_at: None,
            metadata: Metadata::null(),
        }
    }

    /// Include the description supplied at creation.
    #[must_use]
    pub(crate) fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Set the expiration policy.
    #[must_use]
    pub(crate) const fn with_expires_after(mut self, expires_after: VectorStoreExpirationAfter) -> Self {
        self.expires_after = Some(expires_after);
        self
    }

    /// Set the expiry timestamp.
    #[must_use]
    pub(crate) const fn with_expires_at(mut self, expires_at: i64) -> Self {
        self.expires_at = Some(expires_at);
        self
    }

    /// Set the last-active timestamp.
    #[must_use]
    pub(crate) const fn with_last_active_at(mut self, last_active_at: i64) -> Self {
        self.last_active_at = Some(last_active_at);
        self
    }

    /// Set the metadata.
    #[must_use]
    pub(crate) fn with_metadata(mut self, metadata: Metadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// Vector store identifier.
    #[must_use]
    pub(crate) fn id(&self) -> &str {
        &self.id
    }
}

/// Fixed `vector_store` discriminator.
fn vector_store_object_schema() -> RefOr<Schema> {
    const_string("vector_store", Some("The object type, which is always `vector_store`."))
}

/// Inline vector store status enum.
fn vector_store_status_schema() -> RefOr<Schema> {
    inline(
        string_builder()
            .enum_values(Some(["expired", "in_progress", "completed"]))
            .description(Some(
                "The status of the vector store, which can be either `expired`, `in_progress`, or \
                 `completed`. A status of `completed` indicates that the vector store is ready for use.",
            ))
            .build(),
    )
}

/// `format: unixtime` integer.
fn unixtime_schema() -> RefOr<Schema> {
    inline(unixtime_builder().build())
}

/// `anyOf: [unixtime integer, null]`, described as the expiry time.
fn nullable_unixtime_expires_at_schema() -> RefOr<Schema> {
    nullable_any_of(inline(
        unixtime_builder()
            .description(Some(
                "The Unix timestamp (in seconds) for when the vector store will expire.",
            ))
            .build(),
    ))
}

/// `anyOf: [unixtime integer, null]`, described as the last-active time.
fn nullable_unixtime_last_active_schema() -> RefOr<Schema> {
    nullable_any_of(inline(
        unixtime_builder()
            .description(Some(
                "The Unix timestamp (in seconds) for when the vector store was last active.",
            ))
            .build(),
    ))
}

/// Result of deleting a vector store.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, ToSchema)]
pub(crate) struct DeleteVectorStoreResponse {
    /// Deleted vector store identifier.
    id: String,
    /// Whether the vector store was deleted.
    deleted: bool,
    /// Always `vector_store.deleted`.
    #[schema(schema_with = vector_store_deleted_schema)]
    object: &'static str,
}

impl DeleteVectorStoreResponse {
    /// Report a successful deletion of `id`.
    #[must_use]
    pub(crate) fn deleted(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            deleted: true,
            object: "vector_store.deleted",
        }
    }
}

/// Fixed `vector_store.deleted` discriminator.
fn vector_store_deleted_schema() -> RefOr<Schema> {
    const_string("vector_store.deleted", None)
}

/// Result of deleting a vector store file.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, ToSchema)]
pub(crate) struct DeleteVectorStoreFileResponse {
    /// Deleted file identifier.
    id: String,
    /// Whether the file was removed from the store.
    deleted: bool,
    /// Always `vector_store.file.deleted`.
    #[schema(schema_with = vector_store_file_deleted_schema)]
    object: &'static str,
}

impl DeleteVectorStoreFileResponse {
    /// Report a successful removal of `id`.
    #[must_use]
    pub(crate) fn deleted(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            deleted: true,
            object: "vector_store.file.deleted",
        }
    }
}

/// Fixed `vector_store.file.deleted` discriminator.
fn vector_store_file_deleted_schema() -> RefOr<Schema> {
    const_string("vector_store.file.deleted", None)
}

/// Processing status of a vector store file.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum VectorStoreFileStatus {
    /// Still being processed.
    InProgress,
    /// Ready for use.
    Completed,
    /// Processing was cancelled.
    Cancelled,
    /// Processing failed.
    Failed,
}

/// Failure code of a vector store file.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum VectorStoreFileErrorCode {
    /// Internal failure.
    ServerError,
    /// The file type is unsupported.
    UnsupportedFile,
    /// The file is invalid.
    InvalidFile,
}

/// The last error associated with a vector store file.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub(crate) struct VectorStoreFileError {
    /// Failure code.
    code: VectorStoreFileErrorCode,
    /// A human-readable description of the error.
    message: String,
}

impl VectorStoreFileError {
    /// Describe a failure.
    #[must_use]
    pub(crate) fn new(code: VectorStoreFileErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// A file attached to a vector store.
#[cfg_attr(
    not(test),
    expect(
        clippy::missing_docs_in_private_items,
        reason = "the pin gives these fields no description; a doc comment would wrap their `$ref` in `allOf`"
    )
)]
#[derive(Clone, Debug, PartialEq, Serialize, ToSchema)]
#[schema(title = "Vector store files")]
pub(crate) struct VectorStoreFileObject {
    /// The identifier, which can be referenced in API endpoints.
    id: String,
    /// The object type, which is always `vector_store.file`.
    #[schema(schema_with = vector_store_file_object_schema)]
    object: &'static str,
    /// The total vector store usage in bytes. Note that this may be different
    /// from the original file size.
    #[schema(schema_with = integer_schema)]
    usage_bytes: u64,
    /// The Unix timestamp (in seconds) for when the vector store file was
    /// created.
    #[schema(schema_with = unixtime_schema)]
    created_at: i64,
    /// The ID of the vector store that the file is attached to.
    vector_store_id: String,
    /// The status of the vector store file.
    #[schema(schema_with = vector_store_file_status_schema)]
    status: VectorStoreFileStatus,
    /// The last error associated with this file, or `null`.
    #[schema(required = true, schema_with = last_error_schema)]
    last_error: Option<VectorStoreFileError>,
    // The strategy used to chunk the file.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(nullable = false, inline)]
    chunking_strategy: Option<VectorStoreFileChunkingStrategy>,
    // Attributes attached to the file.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(nullable = false)]
    attributes: Option<VectorStoreFileAttributes>,
}

impl VectorStoreFileObject {
    /// Describe a file with no error, chunking strategy or attributes.
    #[must_use]
    pub(crate) fn new(
        id: impl Into<String>,
        vector_store_id: impl Into<String>,
        created_at: i64,
        usage_bytes: u64,
        status: VectorStoreFileStatus,
    ) -> Self {
        Self {
            id: id.into(),
            object: "vector_store.file",
            usage_bytes,
            created_at,
            vector_store_id: vector_store_id.into(),
            status,
            last_error: None,
            chunking_strategy: None,
            attributes: None,
        }
    }

    /// Record the last error.
    #[must_use]
    pub(crate) fn with_last_error(mut self, error: VectorStoreFileError) -> Self {
        self.last_error = Some(error);
        self
    }

    /// Record the chunking strategy.
    #[must_use]
    pub(crate) const fn with_chunking_strategy(mut self, strategy: VectorStoreFileChunkingStrategy) -> Self {
        self.chunking_strategy = Some(strategy);
        self
    }

    /// Record the attributes.
    #[must_use]
    pub(crate) fn with_attributes(mut self, attributes: VectorStoreFileAttributes) -> Self {
        self.attributes = Some(attributes);
        self
    }

    /// File identifier.
    #[must_use]
    pub(crate) fn id(&self) -> &str {
        &self.id
    }
}

/// Fixed `vector_store.file` discriminator.
fn vector_store_file_object_schema() -> RefOr<Schema> {
    const_string(
        "vector_store.file",
        Some("The object type, which is always `vector_store.file`."),
    )
}

/// Inline file status enum.
fn vector_store_file_status_schema() -> RefOr<Schema> {
    inline(
        string_builder()
            .enum_values(Some(["in_progress", "completed", "cancelled", "failed"]))
            .description(Some(
                "The status of the vector store file, which can be either `in_progress`, `completed`, \
                 `cancelled`, or `failed`. The status `completed` indicates that the vector store file \
                 is ready for use.",
            ))
            .build(),
    )
}

/// `anyOf: [{object, code, message}, null]`.
fn last_error_schema() -> RefOr<Schema> {
    nullable_any_of(inline(
        ObjectBuilder::new()
            .description(Some(
                "The last error associated with this vector store file. Will be `null` if there are no errors.",
            ))
            .property(
                "code",
                string_builder()
                    .enum_values(Some(["server_error", "unsupported_file", "invalid_file"]))
                    .description(Some("One of `server_error`, `unsupported_file`, or `invalid_file`.")),
            )
            .property(
                "message",
                string_builder().description(Some("A human-readable description of the error.")),
            )
            .required("code")
            .required("message")
            .build(),
    ))
}

/// One page of a list response. Both list schemas omit `type: object` in the pin.
macro_rules! list_response {
    ($(#[$meta:meta])* $name:ident, $item:ty, $first:literal, $last:literal) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq, Serialize)]
        pub(crate) struct $name {
            /// Always `list`.
            object: &'static str,
            /// Items in this page.
            data: Vec<$item>,
            /// First item ID, or the empty string when the page is empty.
            first_id: String,
            /// Last item ID, or the empty string when the page is empty.
            last_id: String,
            /// Whether more items follow this page.
            has_more: bool,
        }

        impl $name {
            /// Build a page, deriving `first_id` and `last_id` from `data`.
            ///
            /// The pin requires both as non-null strings, so an empty page
            /// reports `""` for each.
            #[must_use]
            pub(crate) fn new(data: Vec<$item>, has_more: bool) -> Self {
                // Cloned once per page boundary: the IDs outlive the move of `data`.
                let first_id = data.first().map(|item| item.id().to_owned()).unwrap_or_default();
                let last_id = data.last().map(|item| item.id().to_owned()).unwrap_or_default();
                Self {
                    object: "list",
                    data,
                    first_id,
                    last_id,
                    has_more,
                }
            }
        }

        impl PartialSchema for $name {
            fn schema() -> RefOr<Schema> {
                list_schema(stringify!($item), $first, $last)
            }
        }

        impl ToSchema for $name {
            fn name() -> Cow<'static, str> {
                Cow::Borrowed(stringify!($name))
            }

            fn schemas(schemas: &mut Vec<(String, RefOr<Schema>)>) {
                schemas.push((
                    <$item as ToSchema>::name().into_owned(),
                    <$item as PartialSchema>::schema(),
                ));
                <$item as ToSchema>::schemas(schemas);
            }
        }
    };
}

list_response!(
    /// One page of vector stores.
    ListVectorStoresResponse,
    VectorStoreObject,
    "vs_abc123",
    "vs_abc456"
);

list_response!(
    /// One page of vector store files.
    ListVectorStoreFilesResponse,
    VectorStoreFileObject,
    "file-abc123",
    "file-abc456"
);

/// Build a list schema without a top-level `type`, as the pin declares it.
#[expect(
    deprecated,
    reason = "the pin uses the 3.0 singular `example` keyword, which `examples` would not reproduce"
)]
fn list_schema(item: &str, first_example: &'static str, last_example: &'static str) -> RefOr<Schema> {
    let mut builder = ObjectBuilder::new().schema_type(utoipa::openapi::schema::SchemaType::AnyValue);
    builder = builder
        .property("object", string_builder().example(Some(Value::from("list"))))
        .property("data", ArrayBuilder::new().items(Ref::from_schema_name(item)))
        .property("first_id", string_builder().example(Some(Value::from(first_example))))
        .property("last_id", string_builder().example(Some(Value::from(last_example))))
        .property(
            "has_more",
            ObjectBuilder::new()
                .schema_type(Type::Boolean)
                .example(Some(Value::from(false))),
        );
    for field in ["object", "data", "first_id", "last_id", "has_more"] {
        builder = builder.required(field);
    }
    inline(builder.build())
}

/// Parsed content of a vector store file.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, ToSchema)]
pub(crate) struct VectorStoreFileContentResponse {
    /// The object type, which is always `vector_store.file_content.page`.
    #[schema(schema_with = file_content_object_schema)]
    object: &'static str,
    /// Parsed content of the file.
    #[schema(schema_with = file_content_data_schema)]
    data: Vec<VectorStoreFileContentItem>,
    /// Indicates if there are more content pages to fetch.
    has_more: bool,
    /// The token for the next page, if any.
    #[schema(required = true, schema_with = nullable_next_page_schema)]
    next_page: Option<String>,
}

/// One parsed content item. Both fields are always serialized.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub(crate) struct VectorStoreFileContentItem {
    /// The content type (currently only `"text"`).
    r#type: String,
    /// The text content.
    text: String,
}

impl VectorStoreFileContentItem {
    /// A `text` content item.
    #[must_use]
    pub(crate) fn text(text: impl Into<String>) -> Self {
        Self {
            r#type: "text".to_owned(),
            text: text.into(),
        }
    }
}

impl VectorStoreFileContentResponse {
    /// Build a content page.
    #[must_use]
    pub(crate) fn new(data: Vec<VectorStoreFileContentItem>, next_page: Option<String>) -> Self {
        Self {
            object: "vector_store.file_content.page",
            data,
            has_more: next_page.is_some(),
            next_page,
        }
    }
}

/// Fixed `vector_store.file_content.page` discriminator.
fn file_content_object_schema() -> RefOr<Schema> {
    const_string(
        "vector_store.file_content.page",
        Some("The object type, which is always `vector_store.file_content.page`"),
    )
}

/// Loose content items: free `type` and `text`, nothing required.
fn file_content_data_schema() -> RefOr<Schema> {
    RefOr::T(Schema::Array(
        ArrayBuilder::new()
            .description(Some("Parsed content of the file."))
            .items(inline(
                ObjectBuilder::new()
                    .property(
                        "type",
                        string_builder().description(Some("The content type (currently only `\"text\"`)")),
                    )
                    .property("text", string_builder().description(Some("The text content")))
                    .build(),
            ))
            .build(),
    ))
}

/// `anyOf: [string, null]` for `next_page`.
fn nullable_next_page_schema() -> RefOr<Schema> {
    nullable_any_of(inline(
        string_builder()
            .description(Some("The token for the next page, if any."))
            .build(),
    ))
}

/// One content chunk of a search result.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct VectorStoreSearchResultContentObject {
    /// The type of content.
    #[schema(schema_with = text_type_schema)]
    r#type: &'static str,
    /// The text content returned from search.
    text: String,
}

impl VectorStoreSearchResultContentObject {
    /// A `text` chunk.
    #[must_use]
    pub(crate) fn text(text: impl Into<String>) -> Self {
        Self {
            r#type: "text",
            text: text.into(),
        }
    }
}

/// `enum: [text]`.
fn text_type_schema() -> RefOr<Schema> {
    const_string("text", Some("The type of content."))
}

/// One search hit.
#[cfg_attr(
    not(test),
    expect(
        clippy::missing_docs_in_private_items,
        reason = "the pin gives these fields no description; a doc comment would wrap their `$ref` in `allOf`"
    )
)]
#[derive(Clone, Debug, PartialEq, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct VectorStoreSearchResultItem {
    /// The ID of the vector store file.
    file_id: String,
    /// The name of the vector store file.
    filename: String,
    /// The similarity score for the result.
    #[schema(schema_with = score_schema)]
    score: f64,
    // Attributes of the file.
    attributes: VectorStoreFileAttributes,
    /// Content chunks from the file.
    content: Vec<VectorStoreSearchResultContentObject>,
}

impl VectorStoreSearchResultItem {
    /// Build a hit.
    #[must_use]
    pub(crate) fn new(
        file_id: impl Into<String>,
        filename: impl Into<String>,
        score: f64,
        attributes: VectorStoreFileAttributes,
        content: Vec<VectorStoreSearchResultContentObject>,
    ) -> Self {
        Self {
            file_id: file_id.into(),
            filename: filename.into(),
            score,
            attributes,
            content,
        }
    }
}

/// One page of search results.
#[derive(Clone, Debug, PartialEq, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct VectorStoreSearchResultsPage {
    /// The object type, which is always `vector_store.search_results.page`.
    #[schema(schema_with = search_results_object_schema)]
    object: &'static str,
    /// The queries used for this search.
    #[schema(schema_with = search_query_list_schema)]
    search_query: Vec<String>,
    /// The list of search result items.
    data: Vec<VectorStoreSearchResultItem>,
    /// Indicates if there are more results to fetch.
    has_more: bool,
    /// The token for the next page, if any.
    #[schema(required = true, schema_with = nullable_next_page_schema)]
    next_page: Option<String>,
}

impl VectorStoreSearchResultsPage {
    /// Build a results page.
    #[must_use]
    pub(crate) fn new(
        search_query: Vec<String>,
        data: Vec<VectorStoreSearchResultItem>,
        next_page: Option<String>,
    ) -> Self {
        Self {
            object: "vector_store.search_results.page",
            search_query,
            data,
            has_more: next_page.is_some(),
            next_page,
        }
    }
}

/// Fixed `vector_store.search_results.page` discriminator.
fn search_results_object_schema() -> RefOr<Schema> {
    const_string(
        "vector_store.search_results.page",
        Some("The object type, which is always `vector_store.search_results.page`"),
    )
}

/// Array of strings, with the pin's misplaced `minItems` on the items.
fn search_query_list_schema() -> RefOr<Schema> {
    RefOr::T(Schema::Array(
        ArrayBuilder::new()
            .items(min_items_string("The query used for this search."))
            .build(),
    ))
}

// -----------------------------------------------------------------------------
// Query-parameter schemas
// -----------------------------------------------------------------------------

/// Emit the list `limit` query schema: integer, default 20.
pub(crate) fn list_limit_schema() -> RefOr<Schema> {
    inline(integer_builder().default(Some(Value::from(20))).build())
}

/// Emit the list `order` query schema: `asc` or `desc`, default `desc`.
pub(crate) fn list_order_schema() -> RefOr<Schema> {
    inline(
        string_builder()
            .enum_values(Some(["asc", "desc"]))
            .default(Some(Value::from("desc")))
            .build(),
    )
}

/// Emit the `listVectorStoreFiles` `filter` query schema.
pub(crate) fn vector_store_file_status_filter_schema() -> RefOr<Schema> {
    inline(
        string_builder()
            .enum_values(Some(["in_progress", "completed", "failed", "cancelled"]))
            .build(),
    )
}

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::indexing_slicing, reason = "tests")]
mod tests {
    use serde_json::json;

    use super::*;

    fn store(id: &str) -> VectorStoreObject {
        VectorStoreObject::new(
            id,
            "docs",
            1_700_000_000,
            10,
            VectorStoreFileCounts::new(1, 2, 3, 4),
            VectorStoreStatus::Completed,
        )
    }

    fn file(id: &str) -> VectorStoreFileObject {
        VectorStoreFileObject::new(id, "vs_1", 1_700_000_000, 5, VectorStoreFileStatus::Completed)
    }

    #[test]
    fn store_minimal_keeps_required_nullables() {
        assert_eq!(
            serde_json::to_value(store("vs_1")).unwrap(),
            json!({
                "id": "vs_1", "object": "vector_store", "created_at": 1_700_000_000, "name": "docs",
                "usage_bytes": 10,
                "file_counts": {"in_progress": 1, "completed": 2, "failed": 3, "cancelled": 4, "total": 10},
                "status": "completed", "expires_at": null, "last_active_at": null, "metadata": null
            })
        );
    }

    #[test]
    fn store_full_golden() {
        let metadata = Metadata::new(BTreeMap::from([("k".to_owned(), "v".to_owned())]));
        let full = store("vs_1")
            .with_description("Support articles")
            .with_expires_after(VectorStoreExpirationAfter::new(7))
            .with_expires_at(1_700_600_000)
            .with_last_active_at(1_700_000_100)
            .with_metadata(metadata);
        let value = serde_json::to_value(full).unwrap();
        assert_eq!(value["description"], "Support articles");
        assert_eq!(value["expires_after"], json!({"anchor": "last_active_at", "days": 7}));
        assert_eq!(value["expires_at"], 1_700_600_000);
        assert_eq!(value["last_active_at"], 1_700_000_100);
        assert_eq!(value["metadata"], json!({"k": "v"}));
    }

    #[test]
    fn file_minimal_omits_optionals_but_keeps_last_error() {
        let value = serde_json::to_value(file("file_1")).unwrap();
        let object = value.as_object().unwrap();
        assert!(!object.contains_key("chunking_strategy"));
        assert!(!object.contains_key("attributes"));
        assert_eq!(object["last_error"], Value::Null);
        assert_eq!(object["object"], "vector_store.file");
        assert_eq!(object["status"], "completed");
    }

    #[test]
    fn file_full_golden() {
        let attributes = VectorStoreFileAttributes::new(BTreeMap::from([
            ("a".to_owned(), AttributeValue::String("x".to_owned())),
            ("b".to_owned(), AttributeValue::Bool(true)),
            ("c".to_owned(), AttributeValue::Number(Number::from(3))),
        ]));
        let full = file("file_1")
            .with_last_error(VectorStoreFileError::new(
                VectorStoreFileErrorCode::UnsupportedFile,
                "nope",
            ))
            .with_chunking_strategy(VectorStoreFileChunkingStrategy::static_(800, 400))
            .with_attributes(attributes);
        let value = serde_json::to_value(full).unwrap();
        assert_eq!(
            value["last_error"],
            json!({"code": "unsupported_file", "message": "nope"})
        );
        assert_eq!(
            value["chunking_strategy"],
            json!({"type": "static", "static": {"max_chunk_size_tokens": 800, "chunk_overlap_tokens": 400}})
        );
        assert_eq!(value["attributes"], json!({"a": "x", "b": true, "c": 3}));
        let other =
            serde_json::to_value(file("f").with_chunking_strategy(VectorStoreFileChunkingStrategy::other())).unwrap();
        assert_eq!(other["chunking_strategy"], json!({"type": "other"}));
    }

    #[test]
    fn lists_derive_first_and_last_ids() {
        let value = serde_json::to_value(ListVectorStoresResponse::new(
            vec![store("a"), store("b"), store("c")],
            true,
        ))
        .unwrap();
        assert_eq!(value["object"], "list");
        assert_eq!(value["first_id"], "a");
        assert_eq!(value["last_id"], "c");
        assert_eq!(value["has_more"], true);
        let files = serde_json::to_value(ListVectorStoreFilesResponse::new(vec![file("x"), file("y")], false)).unwrap();
        assert_eq!(files["first_id"], "x");
        assert_eq!(files["last_id"], "y");
    }

    #[test]
    fn empty_lists_use_empty_string_ids() {
        let expected = json!({"object": "list", "data": [], "first_id": "", "last_id": "", "has_more": false});
        assert_eq!(
            serde_json::to_value(ListVectorStoresResponse::new(Vec::new(), false)).unwrap(),
            expected
        );
        assert_eq!(
            serde_json::to_value(ListVectorStoreFilesResponse::new(Vec::new(), false)).unwrap(),
            expected
        );
    }

    #[test]
    fn delete_goldens() {
        assert_eq!(
            serde_json::to_value(DeleteVectorStoreResponse::deleted("vs_1")).unwrap(),
            json!({"id": "vs_1", "deleted": true, "object": "vector_store.deleted"})
        );
        assert_eq!(
            serde_json::to_value(DeleteVectorStoreFileResponse::deleted("f_1")).unwrap(),
            json!({"id": "f_1", "deleted": true, "object": "vector_store.file.deleted"})
        );
    }

    #[test]
    fn file_content_golden() {
        let page =
            VectorStoreFileContentResponse::new(vec![VectorStoreFileContentItem::text("hi")], Some("tok".to_owned()));
        assert_eq!(
            serde_json::to_value(page).unwrap(),
            json!({
                "object": "vector_store.file_content.page",
                "data": [{"type": "text", "text": "hi"}], "has_more": true, "next_page": "tok"
            })
        );
        let last = serde_json::to_value(VectorStoreFileContentResponse::new(Vec::new(), None)).unwrap();
        assert_eq!(last["next_page"], Value::Null);
        assert_eq!(last["has_more"], false);
    }

    #[test]
    fn search_results_page_golden() {
        let item = VectorStoreSearchResultItem::new(
            "f_1",
            "a.txt",
            0.5,
            VectorStoreFileAttributes::null(),
            vec![VectorStoreSearchResultContentObject::text("chunk")],
        );
        let page = VectorStoreSearchResultsPage::new(vec!["q".to_owned()], vec![item], None);
        assert_eq!(
            serde_json::to_value(page).unwrap(),
            json!({
                "object": "vector_store.search_results.page", "search_query": ["q"],
                "data": [{
                    "file_id": "f_1", "filename": "a.txt", "score": 0.5, "attributes": null,
                    "content": [{"type": "text", "text": "chunk"}]
                }],
                "has_more": false, "next_page": null
            })
        );
    }

    #[test]
    fn search_pages_without_matches_preserve_the_queries_used() {
        for queries in [vec!["control".to_owned()], Vec::new()] {
            let page = VectorStoreSearchResultsPage::new(queries.clone(), Vec::new(), None);
            assert_eq!(
                serde_json::to_value(page).unwrap(),
                json!({
                    "object": "vector_store.search_results.page", "search_query": queries,
                    "data": [], "has_more": false, "next_page": null
                })
            );
        }
    }

    #[test]
    fn compound_filter_deserializes_recursively() {
        let filter: CompoundFilter = serde_json::from_value(json!({
            "type": "and",
            "filters": [
                {"type": "eq", "key": "a", "value": "x"},
                {"type": "or", "filters": [
                    {"type": "in", "key": "n", "value": [1, "two"]},
                    {"type": "gt", "key": "k", "value": 3.5}
                ]}
            ]
        }))
        .unwrap();
        assert_eq!(filter.compound_type, CompoundType::And);
        assert_eq!(filter.filters.0.len(), 2);
        assert!(matches!(filter.filters.0[1], Filter::Compound(_)));
        assert!(matches!(filter.filters.0[0], Filter::Comparison(_)));
    }

    #[test]
    fn filters_reject_unknown_fields_and_missing_type() {
        assert!(
            serde_json::from_value::<ComparisonFilter>(json!({"type": "eq", "key": "a", "value": true, "x": 1}))
                .is_err()
        );
        assert!(serde_json::from_value::<ComparisonFilter>(json!({"key": "a", "value": true})).is_err());
        assert!(serde_json::from_value::<CompoundFilter>(json!({"type": "xor", "filters": []})).is_err());
    }

    #[test]
    fn create_and_search_reject_explicit_null_but_allow_omission() {
        assert!(serde_json::from_value::<CreateVectorStoreRequest>(json!({})).is_ok());
        for field in ["file_ids", "name", "description", "expires_after", "chunking_strategy"] {
            assert!(
                serde_json::from_value::<CreateVectorStoreRequest>(json!({ field: null })).is_err(),
                "create accepted null {field}"
            );
        }
        assert!(serde_json::from_value::<VectorStoreSearchRequest>(json!({"query": "docs"})).is_ok());
        for field in ["rewrite_query", "max_num_results", "filters", "ranking_options"] {
            assert!(
                serde_json::from_value::<VectorStoreSearchRequest>(json!({"query": "docs", field: null})).is_err(),
                "search accepted null {field}"
            );
        }
    }

    #[test]
    fn chunking_strategies_deserialize() {
        let auto: ChunkingStrategyRequestParam = serde_json::from_value(json!({"type": "auto"})).unwrap();
        assert_eq!(auto, ChunkingStrategyRequestParam::Auto {});
        assert!(
            serde_json::from_value::<ChunkingStrategyRequestParam>(json!({"type": "auto", "bogus": true})).is_err()
        );
        let fixed: ChunkingStrategyRequestParam = serde_json::from_value(json!({
            "type": "static",
            "static": {"max_chunk_size_tokens": 200, "chunk_overlap_tokens": 50}
        }))
        .unwrap();
        assert_eq!(
            fixed,
            ChunkingStrategyRequestParam::Static {
                static_: StaticChunkingStrategy::new(200, 50)
            }
        );
        assert!(serde_json::from_value::<ChunkingStrategyRequestParam>(json!({"type": "other"})).is_err());
        assert!(serde_json::from_value::<ChunkingStrategyRequestParam>(json!({"type": "static"})).is_err());
    }

    #[test]
    fn search_query_accepts_string_and_array() {
        let one: VectorStoreSearchRequest = serde_json::from_value(json!({"query": "hello"})).unwrap();
        assert_eq!(one.query, SearchQuery::One("hello".to_owned()));
        let empty: VectorStoreSearchRequest = serde_json::from_value(json!({"query": []})).unwrap();
        assert_eq!(empty.query, SearchQuery::Many(Vec::new()));
        let many: VectorStoreSearchRequest = serde_json::from_value(json!({
            "query": ["a", "b"], "rewrite_query": true, "max_num_results": 5,
            "ranking_options": {"ranker": "default-2024-11-15", "score_threshold": 0.2},
            "filters": {"type": "eq", "key": "k", "value": "v"}
        }))
        .unwrap();
        assert_eq!(many.query, SearchQuery::Many(vec!["a".to_owned(), "b".to_owned()]));
        assert_eq!(many.ranking_options.unwrap().ranker, Some(Ranker::Default));
        assert!(matches!(many.filters, Some(Filter::Comparison(_))));
        assert!(serde_json::from_value::<VectorStoreSearchRequest>(json!({})).is_err());
    }

    #[test]
    fn update_request_distinguishes_absent_from_null() {
        let absent: UpdateVectorStoreRequest = serde_json::from_value(json!({})).unwrap();
        assert!(absent.name.is_none() && absent.expires_after.is_none() && absent.metadata.is_none());
        let nulls: UpdateVectorStoreRequest =
            serde_json::from_value(json!({"name": null, "expires_after": null, "metadata": null})).unwrap();
        assert_eq!(nulls.name, Some(None));
        assert_eq!(nulls.expires_after, Some(None));
        assert_eq!(nulls.metadata, Some(Metadata::null()));
        let set: UpdateVectorStoreRequest = serde_json::from_value(json!({
            "name": "n", "expires_after": {"anchor": "last_active_at", "days": 3}, "metadata": {"a": "b"}
        }))
        .unwrap();
        assert_eq!(set.name, Some(Some("n".to_owned())));
        assert_eq!(set.expires_after, Some(Some(VectorStoreExpirationAfter::new(3))));
        assert_eq!(set.metadata.unwrap().as_map().unwrap()["a"], "b");
    }

    #[test]
    fn create_request_parses_and_rejects_unknown_fields() {
        let request: CreateVectorStoreRequest = serde_json::from_value(json!({
            "file_ids": ["f1"], "name": "n", "chunking_strategy": {"type": "auto"},
            "expires_after": {"anchor": "last_active_at", "days": 1}, "metadata": {"a": "b"}
        }))
        .unwrap();
        assert_eq!(request.file_ids.unwrap(), ["f1"]);
        assert!(serde_json::from_value::<CreateVectorStoreRequest>(json!({"bogus": 1})).is_err());
        assert!(serde_json::from_value::<CreateVectorStoreFileRequest>(json!({"file_id": "f", "bogus": 1})).is_err());
        assert!(serde_json::from_value::<CreateVectorStoreFileRequest>(json!({})).is_err());
        assert!(
            serde_json::from_value::<CreateVectorStoreFileRequest>(json!({"file_id": "f", "chunking_strategy": null}))
                .is_err(),
            "explicit null is not the same as omission for a non-nullable field"
        );
    }

    #[test]
    fn file_attributes_requests() {
        let set: UpdateVectorStoreFileAttributesRequest =
            serde_json::from_value(json!({"attributes": {"a": 1, "b": "x", "c": false}})).unwrap();
        assert_eq!(set.attributes.as_map().unwrap().len(), 3);
        let cleared: UpdateVectorStoreFileAttributesRequest =
            serde_json::from_value(json!({"attributes": null})).unwrap();
        assert!(cleared.attributes.as_map().is_none());
        assert!(serde_json::from_value::<UpdateVectorStoreFileAttributesRequest>(json!({})).is_err());
        assert!(
            serde_json::from_value::<UpdateVectorStoreFileAttributesRequest>(json!({"attributes": {}, "x": 1}))
                .is_err()
        );
    }

    #[test]
    fn query_schemas_have_pinned_defaults() {
        let limit = serde_json::to_value(list_limit_schema()).unwrap();
        assert_eq!(limit, json!({"type": "integer", "default": 20}));
        let order = serde_json::to_value(list_order_schema()).unwrap();
        assert_eq!(order["enum"], json!(["asc", "desc"]));
        assert_eq!(order["default"], "desc");
        let status = serde_json::to_value(vector_store_file_status_filter_schema()).unwrap();
        assert_eq!(
            status["enum"],
            json!(["in_progress", "completed", "failed", "cancelled"])
        );
    }

    #[test]
    fn lists_emit_no_top_level_type() {
        for schema in [
            ListVectorStoresResponse::schema(),
            ListVectorStoreFilesResponse::schema(),
        ] {
            let value = serde_json::to_value(schema).unwrap();
            assert!(value.get("type").is_none(), "{value}");
            assert_eq!(value["required"].as_array().unwrap().len(), 5);
        }
    }

    #[test]
    fn min_items_is_reproduced_on_string_items() {
        let value = serde_json::to_value(search_query_list_schema()).unwrap();
        assert_eq!(value["items"]["type"], "string");
        assert_eq!(value["items"]["minItems"], 1);
    }
}
