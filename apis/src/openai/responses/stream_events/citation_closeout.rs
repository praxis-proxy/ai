// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Publish the file-search projection of native Responses closeout events.

use std::collections::HashMap;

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

/// How to publish a frame after preparing its citation projection.
pub(super) enum CloseoutAction {
    /// Emit the frame.
    Forward,
    /// Publish the canonical annotation events before emitting the part closeout.
    PublishAnnotations,
    /// Skip the provider's annotation event in favor of the canonical event at closeout.
    SuppressProviderAnnotation,
}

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
    /// Rewrite the frame in place and decide how to publish it.
    pub(super) fn prepare(
        &mut self,
        ctx: &HttpFilterContext<'_>,
        event_type: &str,
        payload: &mut Value,
    ) -> CloseoutAction {
        let Some(files) = active_citation_files(ctx, event_type, payload) else {
            return CloseoutAction::Forward;
        };
        let result = match event_type {
            OUTPUT_TEXT_ANNOTATION_ADDED => return CloseoutAction::SuppressProviderAnnotation,
            "response.output_text.done" => annotate_text_done(payload, files, &mut self.text),
            "response.content_part.done" => payload
                .get_mut("part")
                .map_or(Ok(false), |part| annotate_text_part(part, files, &mut self.parts)),
            "response.output_item.done" => payload
                .get_mut("item")
                .map_or(Ok(false), |item| annotate_output_item(item, files, &mut self.items)),
            _ => return CloseoutAction::Forward,
        };
        if let Err(error) = result {
            tracing::warn!(%error, "failed to annotate native stream closeout");
        }
        if event_type == "response.content_part.done" {
            CloseoutAction::PublishAnnotations
        } else {
            CloseoutAction::Forward
        }
    }

    /// Publish annotations in their final order before closing the content part.
    pub(super) fn emit_annotations(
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
            let mut fields =
                annotation_event_payload(item_id, output_index, content_index, annotation_index, annotation);
            fields.insert("type".to_owned(), Value::from(OUTPUT_TEXT_ANNOTATION_ADDED));
            let mut event = Value::Object(fields);
            normalize_logical_payload(ctx, &mut event, output_index_offset);
            encode_sse_event(OUTPUT_TEXT_ANNOTATION_ADDED, &event, output);
            self.annotation_events += 1;
        }
    }
}

/// Select the native closeout frames that need Praxis file-search context.
fn active_citation_files<'a>(
    ctx: &'a HttpFilterContext<'_>,
    event_type: &str,
    payload: &Value,
) -> Option<&'a HashMap<String, String>> {
    if !matches!(
        event_type,
        OUTPUT_TEXT_ANNOTATION_ADDED
            | "response.output_text.done"
            | "response.content_part.done"
            | "response.output_item.done"
    ) {
        return None;
    }
    let state = ctx.extensions.get::<ResponsesState>()?;
    let item_id = payload
        .get("item_id")
        .or_else(|| payload.get("item").and_then(|item| item.get("id")))
        .and_then(Value::as_str);
    (!state.citation_files.is_empty() && !item_id.is_some_and(|id| state.streamed_file_citation_rewrites.contains(id)))
        .then_some(&state.citation_files)
}
