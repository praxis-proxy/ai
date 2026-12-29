// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Publish the file-search projection of native Responses closeout events.

use praxis_filter::HttpFilterContext;
use serde_json::Value;

use super::{encode_sse_event, normalize_logical_payload};
use crate::openai::responses::{
    file_search_dispatch::citations::{
        CitationBudget, MAX_CITATION_ANNOTATIONS, OUTPUT_TEXT_ANNOTATION_ADDED, annotate_output_item,
        annotate_text_done, annotate_text_part, annotation_event_payload,
    },
    state::ResponsesState,
};

/// Each closeout is a different projection of the same output and gets its
/// own rewrite budget. Nothing here retains a text or annotation payload.
#[derive(Default)]
pub(super) struct CitationCloseout {
    /// Text-only closeouts.
    text: CitationBudget,
    /// Content-part closeouts with annotations.
    parts: CitationBudget,
    /// Output-item closeouts with all content parts.
    items: CitationBudget,
    /// Number of annotation events emitted by this projection.
    annotation_events: usize,
}

impl CitationCloseout {
    /// Rewrite the frame in place and return whether to forward it. Provider
    /// annotations are replayed with their final indices at content-part close.
    pub(super) fn prepare(
        &mut self,
        ctx: &mut HttpFilterContext<'_>,
        event_type: &str,
        payload: &mut Value,
        output_index_offset: u64,
        output: &mut Vec<u8>,
    ) -> bool {
        if !matches!(
            event_type,
            OUTPUT_TEXT_ANNOTATION_ADDED
                | "response.output_text.done"
                | "response.content_part.done"
                | "response.output_item.done"
        ) {
            return true;
        }
        let Some(state) = ctx.extensions.get::<ResponsesState>() else {
            return true;
        };
        let item_id = payload
            .get("item_id")
            .or_else(|| payload.get("item").and_then(|item| item.get("id")))
            .and_then(Value::as_str);
        if state.citation_files.is_empty()
            || item_id.is_some_and(|id| state.streamed_file_citation_rewrites.contains(id))
        {
            return true;
        }

        let files = &state.citation_files;
        let result = match event_type {
            OUTPUT_TEXT_ANNOTATION_ADDED => return false,
            "response.output_text.done" => annotate_text_done(payload, files, &mut self.text),
            "response.content_part.done" => payload
                .get_mut("part")
                .map_or(Ok(false), |part| annotate_text_part(part, files, &mut self.parts)),
            "response.output_item.done" => payload
                .get_mut("item")
                .map_or(Ok(false), |item| annotate_output_item(item, files, &mut self.items)),
            _ => return true,
        };
        if let Err(error) = result {
            tracing::warn!(%error, "failed to annotate native stream closeout");
        }
        if event_type == "response.content_part.done" {
            self.emit_annotations(ctx, payload, output_index_offset, output);
        }
        true
    }

    /// Publish annotations in their final order before closing the content part.
    fn emit_annotations(
        &mut self,
        ctx: &mut HttpFilterContext<'_>,
        payload: &Value,
        output_index_offset: u64,
        output: &mut Vec<u8>,
    ) {
        let index = |key: &str| payload.get(key)?.as_u64().and_then(|index| usize::try_from(index).ok());
        let (Some(item_id), Some(output_index), Some(content_index), Some(part)) = (
            payload.get("item_id").and_then(Value::as_str),
            index("output_index"),
            index("content_index"),
            payload.get("part"),
        ) else {
            return;
        };
        if part.get("type").and_then(Value::as_str) != Some("output_text") {
            return;
        }
        let Some(annotations) = part.get("annotations").and_then(Value::as_array) else {
            return;
        };
        let remaining = MAX_CITATION_ANNOTATIONS.saturating_sub(self.annotation_events);
        for (annotation_index, annotation) in annotations.iter().take(remaining).enumerate() {
            let mut event =
                annotation_event_payload(item_id, output_index, content_index, annotation_index, annotation);
            event["type"] = Value::from(OUTPUT_TEXT_ANNOTATION_ADDED);
            normalize_logical_payload(ctx, &mut event, output_index_offset);
            encode_sse_event(OUTPUT_TEXT_ANNOTATION_ADDED, &event, output);
            self.annotation_events += 1;
        }
    }
}
