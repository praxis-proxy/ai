// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Final-response citation extraction and OpenAI annotation rewriting.

#[cfg(feature = "store")]
use std::collections::HashSet;
use std::{collections::HashMap, fmt, mem::size_of};

use serde_json::{Map, Value};

#[cfg(feature = "store")]
use super::model_context::is_valid_filename;
use super::model_context::{MAX_FILE_ID_BYTES, MAX_FILENAME_BYTES, is_valid_file_id};
#[cfg(feature = "store")]
use crate::openai::responses::state::MAX_CITATION_FILES;

/// SSE name for a citation added to an output-text part.
pub(crate) const OUTPUT_TEXT_ANNOTATION_ADDED: &str = "response.output_text.annotation.added";

/// Build the shared native and Chat-backed annotation event payload.
pub(crate) fn annotation_event_payload(
    item_id: &str,
    output_index: usize,
    content_index: usize,
    annotation_index: usize,
    annotation: &Value,
) -> Map<String, Value> {
    Map::from_iter([
        ("item_id".to_owned(), Value::from(item_id)),
        ("output_index".to_owned(), Value::from(output_index)),
        ("content_index".to_owned(), Value::from(content_index)),
        ("annotation_index".to_owned(), Value::from(annotation_index)),
        ("annotation".to_owned(), annotation.clone()),
    ])
}

/// Private `response_object` key carrying the gateway-derived citation map
/// across stored continuations (#2036).
///
/// The buffered store path records the decoded upstream body, so the store
/// filter strips any upstream-supplied copy of this key before writing the
/// gateway's own map; request input never reaches `response_object`. Store
/// retrieval strips the key before a stored response is returned.
///
/// The map holds at most [`MAX_CITATION_FILES`] entries, each a file ID of at
/// most [`MAX_FILE_ID_BYTES`] and a filename of at most [`MAX_FILENAME_BYTES`],
/// so a stored record grows by at most about 1.6 MiB beyond the bridge context
/// bounded by `MAX_TOTAL_MODEL_CONTEXT_BYTES`.
#[cfg(feature = "store")]
pub(crate) const STORED_CITATION_FILES_KEY: &str = "_praxis_file_search_citation_files";

/// Record the request's citation map in a response about to be stored.
///
/// The map merges citations restored from `previous_response_id` with files
/// this exchange retrieved, so each stored link carries the chain. When the
/// merged map exceeds [`MAX_CITATION_FILES`], this exchange's entries are kept
/// first and restored entries fill the remainder in file-ID order. Entries are
/// emitted in file-ID order to keep stored bytes deterministic.
#[cfg(feature = "store")]
pub(crate) fn persist_citation_files(
    response_object: &mut Value,
    citation_files: &HashMap<String, String>,
    restored_file_ids: &HashSet<String>,
) {
    let Some(object) = response_object.as_object_mut() else {
        return;
    };
    if citation_files.is_empty() {
        object.remove(STORED_CITATION_FILES_KEY);
        return;
    }
    let mut entries: Vec<(&String, &String)> = citation_files.iter().collect();
    entries.sort_unstable_by_key(|(file_id, _)| (restored_file_ids.contains(*file_id), *file_id));
    entries.truncate(MAX_CITATION_FILES);
    entries.sort_unstable_by_key(|(file_id, _)| *file_id);
    let map = entries
        .into_iter()
        .map(|(file_id, filename)| (file_id.clone(), Value::String(filename.clone())))
        .collect();
    object.insert(STORED_CITATION_FILES_KEY.to_owned(), Value::Object(map));
}

/// Restore the citation map a stored response recorded, keeping only entries
/// that pass the same file-ID and filename checks as freshly retrieved files.
#[cfg(feature = "store")]
pub(crate) fn restore_citation_files(response_object: &Value) -> HashMap<String, String> {
    let Some(stored) = response_object
        .get(STORED_CITATION_FILES_KEY)
        .and_then(Value::as_object)
    else {
        return HashMap::new();
    };
    stored
        .iter()
        .filter_map(|(file_id, filename)| {
            let filename = filename.as_str()?;
            (file_id.len() <= MAX_FILE_ID_BYTES && is_valid_file_id(file_id) && is_valid_filename(filename))
                .then(|| (file_id.clone(), filename.to_owned()))
        })
        .take(MAX_CITATION_FILES)
        .collect()
}

/// Remove the private citation map before a stored response reaches a client.
#[cfg(feature = "store")]
pub(crate) fn strip_stored_citation_files(response_object: &mut Value) {
    if let Some(object) = response_object.as_object_mut() {
        object.remove(STORED_CITATION_FILES_KEY);
    }
}

/// Maximum marker candidates processed across one response.
const MAX_CITATION_MARKERS: usize = 4_096;

/// Maximum existing plus generated annotations processed in one response.
pub(crate) const MAX_CITATION_ANNOTATIONS: usize = 2_048;

/// Maximum complete citation marker length, including delimiters.
const MAX_CITATION_MARKER_BYTES: usize = MAX_FILE_ID_BYTES + "<||>".len();

/// A bounded citation rewrite could not be completed.
#[derive(Debug)]
pub(crate) struct CitationRewriteError {
    /// Name of the exhausted budget.
    budget: &'static str,

    /// Maximum entries allowed by that budget.
    limit: usize,
}

impl fmt::Display for CitationRewriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "citation {} count exceeds {} limit", self.budget, self.limit)
    }
}

impl std::error::Error for CitationRewriteError {}

/// Character range removed from the original text.
#[derive(Clone, Copy)]
struct RemovedRange {
    /// Inclusive original character offset.
    start: usize,
    /// Exclusive original character offset.
    end: usize,
}

/// Bounded citation extraction output.
struct CitationExtraction {
    /// New file citation annotations.
    annotations: Vec<Value>,
    /// Cleaned output text.
    cleaned: String,
    /// Original character ranges removed from the text.
    removals: Vec<RemovedRange>,
}

/// Offset changes retained for provider annotations if the structured closeout is interrupted.
pub(crate) struct CitationOffsets {
    /// Removed ranges in original character coordinates.
    removals: Vec<RemovedRange>,
    /// Original text length in characters.
    original_chars: usize,
}

impl CitationOffsets {
    /// Retained range storage after extraction drops its scratch buffers.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.removals.capacity().saturating_mul(size_of::<RemovedRange>())
    }

    /// Return false only if cleanup removed the entire cited span.
    pub(crate) fn remap(&self, annotation: &mut Value) -> bool {
        remap_annotation(annotation, &self.removals, self.original_chars)
    }
}

/// Bound both old and replacement buffers at a vector growth boundary.
fn vec_growth_peak_bytes<T>(len: usize) -> Option<usize> {
    if len == 0 {
        return Some(0);
    }
    len.checked_mul(3)?.max(4).checked_mul(size_of::<T>())
}

/// Preflight all citation rewrite allocations while output is still borrowed.
/// The returned charge covers the replacement text, generated JSON values,
/// annotation vectors, and offset ranges while the original output is live.
#[expect(single_use_lifetimes, reason = "iterator item references require named lifetimes")]
pub(crate) fn annotation_staging_bytes<'a>(
    output: impl IntoIterator<Item = &'a Value>,
    citation_files: &HashMap<String, String>,
) -> Result<usize, CitationRewriteError> {
    staging_bytes(output.into_iter().map(assistant_content), citation_files, true)
}

/// Estimate rewrite storage for a single text or content-part projection.
pub(crate) fn text_staging_bytes(
    part: &Value,
    citation_files: &HashMap<String, String>,
    include_annotations: bool,
) -> Result<usize, CitationRewriteError> {
    staging_bytes([std::slice::from_ref(part)], citation_files, include_annotations)
}

/// Preflight the text parts of one or more projections.
#[expect(
    clippy::too_many_lines,
    reason = "allocation-free mirror of the bounded citation scanner"
)]
#[expect(single_use_lifetimes, reason = "iterator item references require named lifetimes")]
fn staging_bytes<'a>(
    content: impl IntoIterator<Item = &'a [Value]>,
    citation_files: &HashMap<String, String>,
    include_annotations: bool,
) -> Result<usize, CitationRewriteError> {
    if citation_files.is_empty() {
        return Ok(0);
    }
    let overflow = || CitationRewriteError {
        budget: "payload byte",
        limit: usize::MAX,
    };
    let mut markers_remaining = MAX_CITATION_MARKERS;
    let mut annotations_remaining = MAX_CITATION_ANNOTATIONS;
    let mut staging = 0_usize;
    for parts in content {
        for part in parts {
            let Some(text) = part
                .get("text")
                .and_then(Value::as_str)
                .filter(|text| text.contains("<|file-"))
            else {
                continue;
            };
            // `extract_citations_bounded` allocates this buffer even when all
            // marker candidates prove malformed.
            staging = staging.checked_add(text.len()).ok_or_else(overflow)?;
            let mut remaining = text;
            let mut modified = false;
            let mut removed_count = 0_usize;
            let mut generated_count = 0_usize;
            while let Some(marker_start) = remaining.find("<|file-") {
                markers_remaining = markers_remaining.checked_sub(1).ok_or(CitationRewriteError {
                    budget: "marker",
                    limit: MAX_CITATION_MARKERS,
                })?;
                let candidate = remaining.get(marker_start..).unwrap_or_default();
                let Some((file_id, after_marker)) = split_marker(candidate) else {
                    remaining = candidate.get("<|file-".len()..).unwrap_or_default();
                    continue;
                };
                if !is_valid_file_id(file_id) {
                    remaining = candidate.get("<|file-".len()..).unwrap_or_default();
                    continue;
                }
                modified = true;
                removed_count = removed_count.checked_add(1).ok_or_else(overflow)?;
                if let Some(filename) = citation_files.get(file_id)
                    && filename.len() <= MAX_FILENAME_BYTES
                {
                    annotations_remaining = annotations_remaining.checked_sub(1).ok_or(CitationRewriteError {
                        budget: "annotation",
                        limit: MAX_CITATION_ANNOTATIONS,
                    })?;
                    if include_annotations {
                        generated_count = generated_count.checked_add(1).ok_or_else(overflow)?;
                        // A generated annotation retains its map, keys, strings, and vector slot.
                        let annotation_bytes = file_id
                            .len()
                            .checked_add(filename.len())
                            .and_then(|bytes| bytes.checked_add(512))
                            .ok_or_else(overflow)?;
                        staging = staging.checked_add(annotation_bytes).ok_or_else(overflow)?;
                    }
                }
                remaining = after_marker;
            }
            if !include_annotations {
                staging = staging
                    .checked_add(vec_growth_peak_bytes::<RemovedRange>(removed_count).ok_or_else(overflow)?)
                    .ok_or_else(overflow)?;
            }
            if modified && include_annotations {
                let existing = part.get("annotations").and_then(Value::as_array).map_or(0, Vec::len);
                annotations_remaining = annotations_remaining
                    .checked_sub(existing)
                    .ok_or(CitationRewriteError {
                        budget: "annotation",
                        limit: MAX_CITATION_ANNOTATIONS,
                    })?;
                let merge_count = existing.checked_add(generated_count).ok_or_else(overflow)?;
                let scratch = (if existing > 0 {
                    vec_growth_peak_bytes::<RemovedRange>(removed_count)
                } else {
                    Some(0)
                })
                .and_then(|bytes| bytes.checked_add(vec_growth_peak_bytes::<Value>(generated_count)?))
                .and_then(|bytes| {
                    if generated_count == 0 {
                        Some(bytes)
                    } else {
                        bytes.checked_add(vec_growth_peak_bytes::<Value>(merge_count)?)
                    }
                })
                .ok_or_else(overflow)?;
                staging = staging.checked_add(scratch).ok_or_else(overflow)?;
            }
        }
    }
    Ok(staging)
}

/// Borrow the content of an assistant message eligible for citation rewriting.
pub(in crate::openai::responses) fn assistant_content(item: &Value) -> &[Value] {
    if item.get("type").and_then(Value::as_str) != Some("message")
        || item.get("role").and_then(Value::as_str) != Some("assistant")
    {
        return &[];
    }
    item.get("content").and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

/// Response-wide allocation and work budget for citation rewriting.
#[derive(Clone, Copy)]
pub(crate) struct CitationBudget {
    /// Existing and generated annotations still allowed.
    annotations_remaining: usize,
    /// Marker candidates still allowed.
    markers_remaining: usize,
}

/// Citation allowance consumed by one structured text part.
pub(crate) struct CitationUsage {
    /// Existing and generated annotations counted by the rewrite.
    annotations: usize,
    /// Marker candidates scanned by the rewrite.
    markers: usize,
}

impl Default for CitationBudget {
    fn default() -> Self {
        Self {
            annotations_remaining: MAX_CITATION_ANNOTATIONS,
            markers_remaining: MAX_CITATION_MARKERS,
        }
    }
}

impl CitationBudget {
    /// Capture how much allowance a successful rewrite used.
    pub(crate) fn used_since(self, before: Self) -> CitationUsage {
        CitationUsage {
            annotations: before.annotations_remaining.saturating_sub(self.annotations_remaining),
            markers: before.markers_remaining.saturating_sub(self.markers_remaining),
        }
    }

    /// Let a terminal snapshot spend the allowance of the live part it replaces.
    pub(crate) fn reuse(&mut self, usage: &CitationUsage) {
        self.annotations_remaining = (self.annotations_remaining + usage.annotations).min(MAX_CITATION_ANNOTATIONS);
        self.markers_remaining = (self.markers_remaining + usage.markers).min(MAX_CITATION_MARKERS);
    }

    /// Keep the larger usage of the live output and its terminal replacement.
    pub(crate) fn keep_stricter(&mut self, other: Self) {
        self.annotations_remaining = self.annotations_remaining.min(other.annotations_remaining);
        self.markers_remaining = self.markers_remaining.min(other.markers_remaining);
    }

    /// Consume one entry from a named budget.
    fn consume(remaining: &mut usize, budget: &'static str, limit: usize) -> Result<(), CitationRewriteError> {
        *remaining = remaining.checked_sub(1).ok_or(CitationRewriteError { budget, limit })?;
        Ok(())
    }

    /// Account for one marker candidate.
    fn consume_marker(&mut self) -> Result<(), CitationRewriteError> {
        Self::consume(&mut self.markers_remaining, "marker", MAX_CITATION_MARKERS)
    }

    /// Account for one existing or generated annotation.
    fn consume_annotation(&mut self) -> Result<(), CitationRewriteError> {
        Self::consume(&mut self.annotations_remaining, "annotation", MAX_CITATION_ANNOTATIONS)
    }
}

/// Extract file markers, remove them from text, and build annotations.
///
/// Marker indices count Unicode scalar values in the cleaned text, matching
/// the provider behavior rather than using UTF-8 byte offsets. Syntactically
/// valid unknown markers are removed without producing an annotation.
#[cfg(test)]
fn extract_citations(text: &str, citation_files: &HashMap<String, String>) -> (String, Vec<Value>) {
    match extract_citations_bounded(
        text,
        citation_files,
        &mut CitationBudget::default(),
        CitationProjection::Annotations {
            collect_removals: false,
        },
    ) {
        Ok(extraction) => (extraction.cleaned, extraction.annotations),
        Err(_error) => (text.to_owned(), Vec::new()),
    }
}

/// Choose which projection to allocate while applying the same marker and annotation limits.
#[derive(Clone, Copy)]
enum CitationProjection {
    /// Produce finalized text alone.
    Text,
    /// Produce structured file citations and, when needed, ranges for remapping.
    Annotations {
        /// Existing annotations need the original marker offsets.
        collect_removals: bool,
    },
}

/// Extract citations while enforcing marker and annotation budgets.
#[expect(clippy::too_many_lines, reason = "bounded linear marker scanner")]
fn extract_citations_bounded(
    text: &str,
    citation_files: &HashMap<String, String>,
    budget: &mut CitationBudget,
    projection: CitationProjection,
) -> Result<CitationExtraction, CitationRewriteError> {
    let mut cleaned = String::with_capacity(text.len());
    let mut annotations = Vec::new();
    let mut removals = Vec::new();
    let mut remaining = text;
    let mut cleaned_chars = 0_usize;
    let mut original_chars = 0_usize;

    while let Some(marker_start) = remaining.find("<|file-") {
        budget.consume_marker()?;
        let (prefix, candidate) = remaining.split_at(marker_start);
        let prefix_chars = prefix.chars().count();
        let Some((file_id, after_marker)) = split_marker(candidate) else {
            cleaned.push_str(prefix);
            cleaned_chars = cleaned_chars.saturating_add(prefix_chars);
            let Some((rest, kept_chars)) = preserve_invalid_marker_prefix(candidate, &mut cleaned) else {
                cleaned.push_str(candidate);
                return Ok(CitationExtraction {
                    annotations,
                    cleaned,
                    removals,
                });
            };
            cleaned_chars = cleaned_chars.saturating_add(kept_chars);
            original_chars = original_chars.saturating_add(prefix_chars).saturating_add(kept_chars);
            remaining = rest;
            continue;
        };
        let marker_chars = candidate.len().saturating_sub(after_marker.len());
        let marker_chars = candidate.get(..marker_chars).map_or(0, |marker| marker.chars().count());

        if !is_valid_file_id(file_id) {
            cleaned.push_str(prefix);
            cleaned_chars = cleaned_chars.saturating_add(prefix_chars);
            let Some((rest, kept_chars)) = preserve_invalid_marker_prefix(candidate, &mut cleaned) else {
                cleaned.push_str(candidate);
                return Ok(CitationExtraction {
                    annotations,
                    cleaned,
                    removals,
                });
            };
            cleaned_chars = cleaned_chars.saturating_add(kept_chars);
            original_chars = original_chars.saturating_add(prefix_chars).saturating_add(kept_chars);
            remaining = rest;
            continue;
        }

        cleaned.push_str(prefix);
        cleaned_chars = cleaned_chars.saturating_add(prefix_chars);
        let marker_start = original_chars.saturating_add(prefix_chars);
        let trim_space = cleaned.ends_with(' ');
        if trim_space {
            cleaned.pop();
            cleaned_chars = cleaned_chars.saturating_sub(1);
            // A later marker can trim text after an earlier citation and shorten its cleaned prefix.
            for annotation in &mut annotations {
                let index = annotation
                    .get("index")
                    .and_then(Value::as_u64)
                    .and_then(|index| usize::try_from(index).ok());
                if index.is_some_and(|index| index > cleaned_chars) {
                    annotation["index"] = Value::from(cleaned_chars);
                }
            }
        }
        if !matches!(
            projection,
            CitationProjection::Annotations {
                collect_removals: false
            }
        ) {
            record_removed_range(&mut removals, marker_start, marker_chars, trim_space);
        }
        let annotations = matches!(projection, CitationProjection::Annotations { .. }).then_some(&mut annotations);
        record_valid_marker(file_id, citation_files, cleaned_chars, annotations, budget)?;
        original_chars = original_chars.saturating_add(prefix_chars).saturating_add(marker_chars);
        remaining = after_marker;
    }

    cleaned.push_str(remaining);
    Ok(CitationExtraction {
        annotations,
        cleaned,
        removals,
    })
}

/// Record a marker and any space that cleanup removed from the preceding text.
/// Coalesce adjacent ranges so each range represents uninterrupted removal.
fn record_removed_range(removals: &mut Vec<RemovedRange>, mut start: usize, len: usize, trim_space: bool) {
    let end = start.saturating_add(len);
    if let Some(previous) = removals.last()
        && previous.end == start
    {
        // With no original text between markers, the trimmed space precedes
        // the entire previous removal.
        start = previous.start;
        removals.pop();
    }
    let start = start.saturating_sub(usize::from(trim_space));
    if let Some(previous) = removals.last_mut()
        && previous.end == start
    {
        previous.end = end;
    } else {
        removals.push(RemovedRange { start, end });
    }
}

/// Retain enough of an invalid candidate to resume scanning after its prefix.
fn preserve_invalid_marker_prefix<'a>(candidate: &'a str, cleaned: &mut String) -> Option<(&'a str, usize)> {
    let keep_through = "<|file-".len();
    let (kept, rest) = candidate.get(..keep_through).zip(candidate.get(keep_through..))?;
    cleaned.push_str(kept);
    Some((rest, kept.chars().count()))
}

/// Append one resolved annotation when it fits the configured bounds.
fn record_valid_marker(
    file_id: &str,
    citation_files: &HashMap<String, String>,
    index: usize,
    annotations: Option<&mut Vec<Value>>,
    budget: &mut CitationBudget,
) -> Result<(), CitationRewriteError> {
    if file_id.len() <= MAX_FILE_ID_BYTES
        && let Some(filename) = citation_files.get(file_id)
        && filename.len() <= MAX_FILENAME_BYTES
    {
        budget.consume_annotation()?;
        if let Some(annotations) = annotations {
            annotations.push(serde_json::json!({
                "type": "file_citation",
                "file_id": file_id,
                "filename": filename,
                "index": index,
            }));
        }
    }
    Ok(())
}

/// Replace citation markers in every assistant output-text part.
///
/// Returns whether the response was modified.
pub(crate) fn annotate_response(
    response: &mut Value,
    citation_files: &HashMap<String, String>,
) -> Result<bool, CitationRewriteError> {
    if citation_files.is_empty() {
        return Ok(false);
    }
    let Some(output) = response.get_mut("output").and_then(Value::as_array_mut) else {
        return Ok(false);
    };
    annotate_output_items_with_budget(output, citation_files, &mut CitationBudget::default())
}

/// Replace citation markers in response output items.
#[expect(single_use_lifetimes, reason = "iterator item references require named lifetimes")]
pub(crate) fn annotate_output_items<'a>(
    output: impl IntoIterator<Item = &'a mut Value>,
    citation_files: &HashMap<String, String>,
) -> Result<bool, CitationRewriteError> {
    if citation_files.is_empty() {
        return Ok(false);
    }
    annotate_output_items_with_budget(output, citation_files, &mut CitationBudget::default())
}

/// Replace markers while sharing one response-wide allocation budget.
#[expect(single_use_lifetimes, reason = "iterator item references require named lifetimes")]
fn annotate_output_items_with_budget<'a>(
    output: impl IntoIterator<Item = &'a mut Value>,
    citation_files: &HashMap<String, String>,
    budget: &mut CitationBudget,
) -> Result<bool, CitationRewriteError> {
    let mut modified = false;
    for item in output {
        modified |= annotate_output_item(item, citation_files, budget)?;
    }
    Ok(modified)
}

/// Replace citation markers within one assistant message item.
fn annotate_output_item(
    item: &mut Value,
    citation_files: &HashMap<String, String>,
    budget: &mut CitationBudget,
) -> Result<bool, CitationRewriteError> {
    if item.get("type").and_then(Value::as_str) != Some("message")
        || item.get("role").and_then(Value::as_str) != Some("assistant")
    {
        return Ok(false);
    }
    let Some(content) = item.get_mut("content").and_then(Value::as_array_mut) else {
        return Ok(false);
    };
    let mut modified = false;
    for part in content {
        modified |= annotate_text_part(part, citation_files, budget)?;
    }
    Ok(modified)
}

/// Replace citation markers within one output-text part.
pub(crate) fn annotate_text_part(
    part: &mut Value,
    citation_files: &HashMap<String, String>,
    budget: &mut CitationBudget,
) -> Result<bool, CitationRewriteError> {
    if part.get("type").and_then(Value::as_str) != Some("output_text") {
        return Ok(false);
    }
    let Some(text) = part
        .get("text")
        .and_then(Value::as_str)
        .filter(|text| text.contains("<|file-"))
    else {
        return Ok(false);
    };
    let collect_removals = part
        .get("annotations")
        .and_then(Value::as_array)
        .is_some_and(|annotations| !annotations.is_empty());
    let extraction = extract_citations_bounded(
        text,
        citation_files,
        budget,
        CitationProjection::Annotations { collect_removals },
    )?;
    if extraction.cleaned == text {
        return Ok(false);
    }
    let original_chars = if collect_removals { text.chars().count() } else { 0 };
    if let Some(object) = part.as_object_mut() {
        apply_citation_extraction(object, extraction, original_chars, budget)?;
    }
    Ok(true)
}

/// Clean early text, keeping only the ranges needed to reconcile provider annotations on error.
pub(crate) fn annotate_text_done(
    payload: &mut Value,
    citation_files: &HashMap<String, String>,
    budget: &mut CitationBudget,
) -> Result<Option<CitationOffsets>, CitationRewriteError> {
    let Some(text) = payload
        .get("text")
        .and_then(Value::as_str)
        .filter(|text| text.contains("<|file-"))
    else {
        return Ok(None);
    };
    let extraction = extract_citations_bounded(text, citation_files, budget, CitationProjection::Text)?;
    if extraction.cleaned == text {
        return Ok(None);
    }
    let original_chars = text.chars().count();
    let Some(payload) = payload.as_object_mut() else {
        return Ok(None);
    };
    payload.insert("text".to_owned(), Value::String(extraction.cleaned));
    clear_rewritten_logprobs(payload);
    Ok(Some(CitationOffsets {
        removals: extraction.removals,
        original_chars,
    }))
}

/// Apply the cleaned text and remapped annotations to the output part.
fn apply_citation_extraction(
    object: &mut Map<String, Value>,
    extraction: CitationExtraction,
    original_chars: usize,
    budget: &mut CitationBudget,
) -> Result<(), CitationRewriteError> {
    let CitationExtraction {
        cleaned,
        annotations,
        removals,
    } = extraction;
    if let Some(existing) = object.get("annotations").and_then(Value::as_array) {
        for _annotation in existing {
            budget.consume_annotation()?;
        }
    }
    object.insert("text".to_owned(), Value::String(cleaned));
    let existing = object
        .entry("annotations".to_owned())
        .or_insert_with(|| Value::Array(Vec::new()));
    if !existing.is_array() {
        *existing = Value::Array(Vec::new());
    }
    if let Value::Array(existing) = existing {
        existing.retain_mut(|annotation| remap_annotation(annotation, &removals, original_chars));
        existing.extend(annotations);
    }
    clear_rewritten_logprobs(object);
    Ok(())
}

/// Drop token-level scores whose text was changed by marker cleanup.
fn clear_rewritten_logprobs(object: &mut Map<String, Value>) {
    if object.contains_key("logprobs") {
        object.insert("logprobs".to_owned(), Value::Array(Vec::new()));
    }
}

/// Shift existing offsets and discard URL citations that have lost their text.
fn remap_annotation(annotation: &mut Value, removals: &[RemovedRange], original_chars: usize) -> bool {
    let Some(object) = annotation.as_object_mut() else {
        return true;
    };
    let fields: &[&str] = match object.get("type").and_then(Value::as_str) {
        Some("file_citation") => &["index"],
        Some("url_citation") if url_citation_span_removed(object, removals, original_chars) => return false,
        Some("url_citation" | "container_file_citation") => &["start_index", "end_index"],
        _ => &[],
    };
    for field in fields {
        let Some(index) = object.get(*field).and_then(Value::as_u64) else {
            continue;
        };
        let index = usize::try_from(index).unwrap_or(usize::MAX);
        object.insert((*field).to_owned(), Value::from(remap_offset(index, removals)));
    }
    true
}

/// Test the largest possible cited span. Interior ends can be inclusive, while
/// an end at the original text length can only be exclusive.
fn url_citation_span_removed(citation: &Map<String, Value>, removals: &[RemovedRange], original_chars: usize) -> bool {
    let offset = |field| {
        citation
            .get(field)
            .and_then(Value::as_u64)
            .and_then(|index| usize::try_from(index).ok())
    };
    let (Some(start), Some(end)) = (offset("start_index"), offset("end_index")) else {
        return false;
    };
    if start > end || start >= original_chars || end > original_chars {
        return false;
    }
    let last_char = end.min(original_chars - 1);
    let range_index = removals.partition_point(|range| range.end <= start);
    removals
        .get(range_index)
        .is_some_and(|range| range.start <= start && last_char < range.end)
}

/// Map an original character offset into the cleaned text.
fn remap_offset(index: usize, removals: &[RemovedRange]) -> usize {
    let mut removed = 0_usize;
    for range in removals {
        if index >= range.end {
            removed = removed.saturating_add(range.end.saturating_sub(range.start));
        } else if index > range.start {
            return range.start.saturating_sub(removed);
        } else {
            break;
        }
    }
    index.saturating_sub(removed)
}

/// Split the first complete marker into its file ID and remaining text.
fn split_marker(candidate: &str) -> Option<(&str, &str)> {
    let delimiter = candidate
        .as_bytes()
        .windows(2)
        .take(MAX_CITATION_MARKER_BYTES.saturating_sub(1))
        .position(|bytes| bytes == b"|>")?;
    let marker_end = delimiter.saturating_add(2);
    let marker = candidate.get(..marker_end)?;
    let file_id = marker.strip_prefix("<|")?.strip_suffix("|>")?;
    Some((file_id, candidate.get(marker_end..)?))
}

/// Stage citations for the combined staging-peak fixture, returning owned
/// artifacts. `legacy` selects the former path that also collects removal
/// offset ranges; the optimized path skips them when no annotation remaps.
#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "combined-peak fixture stages test-controlled citation text"
)]
pub(super) fn stage_citations_owned(
    text: &str,
    citation_files: &HashMap<String, String>,
    legacy: bool,
) -> (String, Vec<Value>, usize) {
    let extraction = extract_citations_bounded(
        text,
        citation_files,
        &mut CitationBudget::default(),
        CitationProjection::Annotations {
            collect_removals: legacy,
        },
    )
    .expect("combined-peak fixture citation staging must succeed");
    let removal_count = extraction.removals.len();
    (extraction.cleaned, extraction.annotations, removal_count)
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::indexing_slicing, clippy::unwrap_used, reason = "tests")]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn text_done_rewrite_keeps_annotation_limit_without_allocating_annotations() {
        let files = HashMap::from([("file-a".to_owned(), "a".repeat(MAX_FILENAME_BYTES))]);
        let text = "A <|file-a|>";
        let mut done = json!({"text":text});
        let offsets_only = text_staging_bytes(&done, &files, false).unwrap();
        assert!(offsets_only > text.len());
        assert!(text_staging_bytes(&done, &files, true).unwrap() > offsets_only);

        let mut budget = CitationBudget {
            annotations_remaining: 1,
            ..CitationBudget::default()
        };
        let extraction = extract_citations_bounded(text, &files, &mut budget, CitationProjection::Text).unwrap();
        assert_eq!(extraction.cleaned, "A");
        assert!(extraction.annotations.is_empty());
        assert_eq!(budget.annotations_remaining, 0);
        assert!(annotate_text_done(&mut done, &files, &mut budget).is_err());
        assert_eq!(done["text"], text);
    }

    #[cfg(feature = "store")]
    #[test]
    fn stored_citation_files_round_trip_and_strip() {
        let files = HashMap::from([
            ("file-b".to_owned(), "b.txt".to_owned()),
            ("file-a".to_owned(), "a.txt".to_owned()),
        ]);
        let mut response = json!({"id": "resp_1", "output": []});
        persist_citation_files(&mut response, &files, &HashSet::new());
        assert_eq!(
            response[STORED_CITATION_FILES_KEY],
            json!({"file-a": "a.txt", "file-b": "b.txt"}),
            "entries are stored in deterministic file-ID order"
        );
        assert_eq!(restore_citation_files(&response), files);

        strip_stored_citation_files(&mut response);
        assert_eq!(response, json!({"id": "resp_1", "output": []}));
        assert!(restore_citation_files(&response).is_empty());
    }

    #[cfg(feature = "store")]
    #[test]
    fn empty_citation_files_clear_a_stale_stored_map() {
        let mut response = json!({STORED_CITATION_FILES_KEY: {"file-a": "a.txt"}});
        persist_citation_files(&mut response, &HashMap::new(), &HashSet::new());
        assert_eq!(response, json!({}));
    }

    #[cfg(feature = "store")]
    #[test]
    fn restored_citation_files_drop_invalid_entries() {
        let long_name = "n".repeat(MAX_FILENAME_BYTES + 1);
        let response = json!({STORED_CITATION_FILES_KEY: {
            "file-ok": "ok.txt",
            "not-a-file": "x.txt",
            "file-bad id": "x.txt",
            "file-long": long_name,
            "file-control": "bad\nname",
            "file-number": 7,
        }});
        assert_eq!(
            restore_citation_files(&response),
            HashMap::from([("file-ok".to_owned(), "ok.txt".to_owned())])
        );
        assert!(restore_citation_files(&json!({STORED_CITATION_FILES_KEY: []})).is_empty());
    }

    #[cfg(feature = "store")]
    #[test]
    fn restored_citation_files_are_bounded() {
        let map: Map<String, Value> = (0..MAX_CITATION_FILES + 10)
            .map(|index| (format!("file-{index}"), json!("f.txt")))
            .collect();
        let response = json!({STORED_CITATION_FILES_KEY: map});
        assert_eq!(restore_citation_files(&response).len(), MAX_CITATION_FILES);
    }

    #[cfg(feature = "store")]
    #[test]
    fn persisted_citation_files_keep_fresh_entries_at_the_cap() {
        let restored: HashSet<String> = (0..MAX_CITATION_FILES)
            .map(|index| format!("file-a{index:04}"))
            .collect();
        let mut files: HashMap<String, String> = restored
            .iter()
            .map(|file_id| (file_id.clone(), "old.txt".to_owned()))
            .collect();
        files.insert("file-z-fresh".to_owned(), "fresh.txt".to_owned());
        let mut response = json!({"id": "resp_1"});
        persist_citation_files(&mut response, &files, &restored);

        let stored = response[STORED_CITATION_FILES_KEY].as_object().unwrap();
        assert_eq!(stored.len(), MAX_CITATION_FILES, "the stored map stays bounded");
        assert_eq!(
            stored["file-z-fresh"], "fresh.txt",
            "this exchange's entry survives a full restored map"
        );
        assert!(
            !stored.contains_key("file-a1023"),
            "restored entries fill the remainder in file-ID order"
        );
        let keys: Vec<&String> = stored.keys().collect();
        assert!(keys.is_sorted(), "stored entries stay in file-ID order");
    }

    #[test]
    #[expect(clippy::print_stderr, reason = "record fixed-baseline allocation evidence")]
    fn citation_heavy_rewrite_skips_unused_offset_ranges() {
        let text = "source <|file-a|>\n".repeat(MAX_CITATION_ANNOTATIONS);
        let files = HashMap::from([("file-a".to_owned(), "a.txt".to_owned())]);
        let rewrite = |collect_removals| {
            let projection = CitationProjection::Annotations { collect_removals };
            extract_citations_bounded(&text, &files, &mut CitationBudget::default(), projection).unwrap()
        };
        let current = rewrite(false);
        let previous = rewrite(true);
        assert_eq!(current.cleaned, previous.cleaned);
        assert_eq!(current.annotations, previous.annotations);
        assert!(current.removals.is_empty());
        assert_eq!(previous.removals.len(), MAX_CITATION_ANNOTATIONS);

        let current_allocations = allocation_counter::measure(|| {
            std::hint::black_box(rewrite(false));
        });
        let previous_allocations = allocation_counter::measure(|| {
            std::hint::black_box(rewrite(true));
        });
        eprintln!(
            "hosted citation rewrite allocations: optimized={current_allocations:?}, baseline={previous_allocations:?}"
        );
        assert!(current_allocations.count_total < previous_allocations.count_total);
        assert!(current_allocations.bytes_max < previous_allocations.bytes_max);
    }

    #[test]
    fn extracts_provider_compatible_citations() {
        let text = "Start [not-a-file]. New source <|file-abc123|>. \
                    Other source <|file-def456|>? Repeat source <|file-abc123|>! No citation.";
        let files = HashMap::from([
            ("file-abc123".to_owned(), "doc1.pdf".to_owned()),
            ("file-def456".to_owned(), "doc2.txt".to_owned()),
        ]);

        let (cleaned, annotations) = extract_citations(text, &files);

        assert_eq!(
            cleaned,
            "Start [not-a-file]. New source. Other source? Repeat source! No citation."
        );
        assert_eq!(annotations.len(), 3);
        assert_eq!(
            annotations.first().and_then(|value| value.get("index")),
            Some(&json!(30))
        );
        assert_eq!(
            annotations.get(1).and_then(|value| value.get("index")),
            Some(&json!(44))
        );
        assert_eq!(
            annotations.get(2).and_then(|value| value.get("index")),
            Some(&json!(59))
        );
    }

    #[test]
    fn citation_index_counts_characters_not_utf8_bytes() {
        let files = HashMap::from([("file-a".to_owned(), "a.txt".to_owned())]);
        let (cleaned, annotations) = extract_citations("Café <|file-a|>.", &files);
        assert_eq!(cleaned, "Café.");
        assert_eq!(
            annotations.first().and_then(|value| value.get("index")),
            Some(&json!(4))
        );
    }

    #[test]
    fn adjacent_markers_keep_generated_citation_indices_in_cleaned_text() {
        let files = HashMap::from([
            ("file-x".to_owned(), "x.txt".to_owned()),
            ("file-y".to_owned(), "y.txt".to_owned()),
        ]);
        let mut output = [json!({
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": "A  <|file-x|><|file-y|>"
            }]
        })];

        assert!(
            annotate_output_items(&mut output, &files).unwrap(),
            "known adjacent markers should be rewritten"
        );

        let part = &output[0]["content"][0];
        assert_eq!(part["text"], "A", "both adjacent marker spaces should be trimmed");
        assert_eq!(
            part["annotations"][0]["index"], 1,
            "the first citation index must fit the final cleaned text"
        );
        assert_eq!(
            part["annotations"][1]["index"], 1,
            "the second citation index must fit the final cleaned text"
        );
    }

    #[test]
    fn unknown_valid_marker_is_removed_without_annotation() {
        let (cleaned, annotations) = extract_citations("Answer <|file-missing|>.", &HashMap::new());
        assert_eq!(cleaned, "Answer.");
        assert!(annotations.is_empty());
    }

    #[test]
    fn malformed_marker_is_preserved() {
        let (cleaned, annotations) = extract_citations("Keep <|file-bad.dot|> here", &HashMap::new());
        assert_eq!(cleaned, "Keep <|file-bad.dot|> here");
        assert!(annotations.is_empty());
    }

    #[test]
    fn malformed_existing_annotations_are_replaced_when_rewriting() {
        let files = HashMap::from([("file-a".to_owned(), "a.txt".to_owned())]);
        let mut output = vec![serde_json::json!({
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": "Source <|file-a|>.",
                "annotations": "invalid"
            }]
        })];

        assert!(annotate_output_items(&mut output, &files).unwrap());
        assert_eq!(
            output.first().and_then(|item| item.pointer("/content/0/text")),
            Some(&json!("Source."))
        );
        assert_eq!(
            output
                .first()
                .and_then(|item| item.pointer("/content/0/annotations/0/file_id")),
            Some(&json!("file-a"))
        );
    }

    #[test]
    fn overlong_marker_candidate_does_not_hide_later_valid_marker() {
        let malformed = format!("<|file-{}", "x".repeat(MAX_FILE_ID_BYTES));
        let text = format!("Keep {malformed} and cite <|file-a|>.");
        let files = HashMap::from([("file-a".to_owned(), "a.txt".to_owned())]);

        let (cleaned, annotations) = extract_citations(&text, &files);

        assert_eq!(cleaned, format!("Keep {malformed} and cite."));
        assert_eq!(annotations.len(), 1);
        assert_eq!(annotations[0]["file_id"], "file-a");
    }

    #[test]
    fn maximum_length_file_id_marker_is_accepted() {
        let file_id = format!("file-{}", "x".repeat(MAX_FILE_ID_BYTES - "file-".len()));
        let marker = format!("<|{file_id}|>");

        let parsed = split_marker(&marker);
        assert!(parsed.is_some(), "maximum-length marker should parse");
        let (parsed, remaining) = parsed.unwrap();

        assert_eq!(parsed, file_id);
        assert!(remaining.is_empty(), "the complete marker should have no suffix");
    }

    #[test]
    fn annotation_offsets_are_remapped_and_logprobs_cleared() {
        let files = HashMap::from([("file-a".to_owned(), "a.txt".to_owned())]);
        let mut output = vec![json!({
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": "A <|file-a|> B link",
                "annotations": [{
                    "type": "url_citation",
                    "start_index": 15,
                    "end_index": 19,
                    "url": "https://example.com",
                    "title": "existing"
                }],
                "logprobs": [{"token":"stale"}]
            }]
        })];

        assert!(annotate_output_items(&mut output, &files).unwrap());
        let part = output.first().and_then(|item| item.pointer("/content/0")).unwrap();
        assert_eq!(part["text"], "A B link");
        assert_eq!(part["annotations"][0]["start_index"], 4);
        assert_eq!(part["annotations"][0]["end_index"], 8);
        assert_eq!(part["annotations"][1]["index"], 1);
        assert_eq!(part["logprobs"], json!([]));
    }

    #[test]
    fn url_citations_survive_only_when_their_original_span_has_text() {
        let marker = "<|file-q4|>";
        let marker_len = marker.chars().count();
        for (text, start, end, cleaned, expected) in [
            (marker.to_owned(), 0, marker_len - 1, "", None),
            (marker.to_owned(), 0, marker_len, "", None),
            (format!("{marker}éB"), 0, marker_len - 1, "éB", None),
            (format!("{marker}éB"), 0, marker_len, "éB", Some((0, 0))),
            (format!("{marker}éB"), marker_len, marker_len, "éB", Some((0, 0))),
            (format!("{marker}éB"), marker_len, marker_len + 2, "éB", Some((0, 2))),
            // Removing the last marker trims the second space and joins two
            // previously separate removal ranges in original coordinates.
            (format!("é{marker}  {marker}{marker}B"), 1, 1 + marker_len, "éB", None),
        ] {
            assert_url_citation_cleanup(&text, start, end, cleaned, expected);
        }
    }

    fn assert_url_citation_cleanup(text: &str, start: usize, end: usize, cleaned: &str, expected: Option<(u64, u64)>) {
        let files = HashMap::from([("file-q4".to_owned(), "q4.txt".to_owned())]);
        let mut output = [json!({
            "type": "message",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": [{
                    "type": "url_citation", "start_index": start, "end_index": end,
                    "url": "https://example.test/q4", "title": "Source"
                }]
            }]
        })];
        assert!(annotate_output_items(&mut output, &files).unwrap());
        let part = &output[0]["content"][0];
        assert_eq!(part["text"], cleaned, "{text:?}");
        let annotations = part["annotations"].as_array().unwrap();
        let url = annotations.iter().find(|value| value["type"] == "url_citation");
        let remapped = url.map(|value| {
            (
                value["start_index"].as_u64().unwrap(),
                value["end_index"].as_u64().unwrap(),
            )
        });
        assert_eq!(remapped, expected, "{text:?} at {start}..{end}");
        assert!(annotations.iter().any(|value| value["type"] == "file_citation"));
    }

    #[test]
    fn empty_citation_map_leaves_literal_markers_unchanged() {
        let mut output = vec![json!({
            "type": "message",
            "role": "assistant",
            "content": [{"type":"output_text","text":"literal <|file-a|>"}]
        })];

        assert!(!annotate_output_items(&mut output, &HashMap::new()).unwrap());
        assert_eq!(
            output.first().and_then(|item| item.pointer("/content/0/text")),
            Some(&json!("literal <|file-a|>"))
        );
    }

    #[test]
    fn marker_budget_is_shared_across_response_parts() {
        let files = HashMap::from([("file-known".to_owned(), "known.txt".to_owned())]);
        let content: Vec<Value> = (0..=MAX_CITATION_MARKERS)
            .map(|_| json!({"type":"output_text","text":"x <|file-a|>"}))
            .collect();
        let mut output = vec![json!({
            "type": "message",
            "role": "assistant",
            "content": content
        })];

        let error = annotate_output_items(&mut output, &files).unwrap_err();
        assert!(error.to_string().contains("marker"));
    }

    #[test]
    fn marker_removal_preserves_file_path_index_semantics() {
        let mut annotations = vec![
            json!({"type":"file_path","file_id":"file-generated","index":7}),
            json!({"type":"file_citation","file_id":"file-a","filename":"a.txt","index":15}),
            json!({"type":"url_citation","url":"https://example.com","title":"source","start_index":12,"end_index":18}),
        ];
        let removals = [RemovedRange { start: 2, end: 12 }];

        annotations.retain_mut(|annotation| remap_annotation(annotation, &removals, 18));

        assert_eq!(annotations[0]["index"], 7, "file_path.index is a file-list index");
        assert_eq!(annotations[1]["index"], 5, "file citation text index must shift");
        assert_eq!(annotations[2]["start_index"], 2, "URL start offset must shift");
        assert_eq!(annotations[2]["end_index"], 8, "URL end offset must shift");
    }
}
