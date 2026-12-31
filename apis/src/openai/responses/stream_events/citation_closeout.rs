// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Prepare file-search citation projections before committing a stream chunk.

use std::{
    collections::{HashMap, HashSet, hash_map::DefaultHasher},
    hash::{Hash as _, Hasher as _},
};

use praxis_filter::HttpFilterContext;
use serde_json::Value;

use crate::openai::{
    responses::{
        bounded_json_size,
        file_search_dispatch::citations::{
            CitationBudget, CitationOffsets, CitationUsage, OUTPUT_TEXT_ANNOTATION_ADDED, annotate_text_done,
            annotate_text_part, annotation_event_payload, assistant_content, text_staging_bytes,
        },
        state::ResponsesState,
        value_node_count,
    },
    sse::{SseParseError, responses::ResponsesEvent},
};

/// Round-local output and content indices.
type PartIndex = (usize, usize);

/// Request-wide allowances. The early text event counts its own rewrite;
/// every structured part consumes its allowance only on first closeout.
#[derive(Default)]
pub(crate) struct ProjectionBudgets {
    /// Text-only closeouts, which can arrive before the annotation array.
    text: CitationBudget,
    /// Structured citation results, shared by part, item and response snapshots.
    parts: CitationBudget,
    /// Provider terminals were canonicalized before entering the round accumulator.
    pub(super) terminal_prepared: bool,
    /// Transient plus retained admission for the chunk being prepared.
    reserved: usize,
    /// Admitted bytes for rewritten item/response owners and the part cache.
    retained: usize,
    /// Admitted bytes moved or cloned into the accumulator even if publication fails.
    accumulated: usize,
    /// Admitted bytes for offsets passed on to the publication queue.
    offsets: usize,
    /// Newly generated annotation wire bytes still owned after render.
    wire: usize,
    /// Temporary admission carried while client-tool staging still owns envelopes.
    staged: usize,
}

/// The last ownership boundary reached by a chunk.
#[derive(Clone, Copy)]
pub(super) enum ChunkOutcome {
    /// No response state took ownership of the prepared frames.
    Rejected,
    /// Accumulation ran before a later delivery gate rejected publication.
    Accumulated,
    /// All gates passed and the frame was emitted or staged.
    Published,
}

impl ProjectionBudgets {
    /// Release scratch on every result, keeping only ownership that survived the chunk.
    pub(super) fn settle_chunk(
        &mut self,
        budget: &mut super::super::agentic_loop::budget::SimpleBudget,
        outcome: ChunkOutcome,
        staged: usize,
    ) -> bool {
        let reserved = std::mem::take(&mut self.reserved);
        let retained = std::mem::take(&mut self.retained);
        let accumulated = std::mem::take(&mut self.accumulated);
        let offsets = std::mem::take(&mut self.offsets);
        let wire = std::mem::take(&mut self.wire);
        let kept = match outcome {
            ChunkOutcome::Rejected => 0,
            ChunkOutcome::Accumulated => accumulated,
            ChunkOutcome::Published => retained.saturating_add(offsets).saturating_add(wire),
        };
        let Some(released) = reserved
            .checked_add(self.staged)
            .and_then(|total| total.checked_sub(staged))
        else {
            return false;
        };
        if !budget.settle_stream_citations(released, kept) {
            return false;
        }
        self.staged = staged;
        true
    }

    /// Refund any envelopes previously held behind a deferred client-tool opening.
    pub(super) fn release_staged(&mut self, budget: &mut super::super::agentic_loop::budget::SimpleBudget) -> bool {
        budget.settle_additional_input(std::mem::take(&mut self.staged), 0)
    }
}

/// Citation fields retained for later projections of the same finalized part.
struct CanonicalPart {
    /// Cleaned text.
    text: Value,
    /// Canonical file citations and surviving provider annotations.
    annotations: Value,
    /// Wire size of the canonical fields, for admission against the stream byte cap.
    wire_bytes: usize,
    /// Admission for a separate owner of the citation fields.
    copy_charge: Option<usize>,
    /// Count allowance that can be reapplied if the terminal replaces this part.
    usage: CitationUsage,
}

/// State of an output-text part from preflight through publication.
#[derive(Default)]
struct PartCloseout {
    /// Whether the early text projection removed a marker, for preflight validation.
    text_done: Option<bool>,
    /// Canonical fields saved during preflight after the first structured closeout.
    canonical: Option<CanonicalPart>,
    /// A prior structured snapshot scanned candidates and deliberately left them alone.
    unchanged_markers: bool,
    /// Whether the committed closeout changed offsets. Unknown until publication.
    rewritten: Option<bool>,
    /// Offsets from the committed text closeout, used only if structured closeout is missing.
    offsets: Option<CitationOffsets>,
    /// Only committed provider events can enter or leave this queue.
    pending: Vec<(usize, ResponsesEvent)>,
}

/// Round-local output item and its independently finalized content parts.
#[derive(Default)]
struct ItemCloseout {
    /// Stable identity shared by the item's cached parts.
    id: Option<String>,
    /// Open and finalized content parts, by provider index.
    parts: HashMap<usize, PartCloseout>,
}

/// Pending-annotation decision applied after all delivery gates.
#[derive(Default)]
pub(super) enum Publication {
    /// No pending-annotation changes are needed.
    #[default]
    Passthrough,
    /// Hold a provider annotation while its offsets are still unknown.
    ProviderAnnotation,
    /// Record the early text closeout and any offset changes.
    Text(Option<CitationOffsets>),
    /// Resolve this structured content part.
    Part {
        /// Whether to discard stale offsets.
        rewritten: bool,
    },
    /// Discard stale provider events for these parts before item/terminal delivery.
    Snapshot(Vec<PartIndex>),
}

/// Output and retention policy for an item or terminal snapshot.
struct SnapshotPlan<'a> {
    /// Synthesized events to publish before the snapshot.
    events: &'a mut Vec<DeliveryEvent>,
    /// Parts whose original annotation offsets are now stale.
    rewritten: Vec<PartIndex>,
    /// Number of additional owners for an item closeout, or zero for the terminal move.
    retained_copies: usize,
    /// Envelope admission for the enclosing snapshot if it enters staging.
    staging_charge: usize,
    /// Citations already emitted by live parts that the terminal reshaped or removed.
    published: HashMap<u64, usize>,
}

impl SnapshotPlan<'_> {
    /// Add only citations that still need an event in this snapshot.
    fn add_annotations(
        &mut self,
        state: &mut ResponsesState,
        id: &str,
        index: PartIndex,
        part: &Value,
    ) -> Result<(), SseParseError> {
        let annotations = part_annotations(part)
            .iter()
            .enumerate()
            .filter(|(_, annotation)| !take_published(&mut self.published, annotation));
        insert_annotations(state, id, index, annotations, self.events)
    }
}

/// One event and its publication decision, from parsing through staging.
pub(super) struct DeliveryEvent {
    /// Parsed or synthetic SSE event.
    pub(super) event: ResponsesEvent,
    /// Pending-annotation changes at publication.
    pub(super) publication: Publication,
    /// Additional envelope bytes to retain only while this event is staged.
    pub(super) staging_charge: usize,
}

impl From<ResponsesEvent> for DeliveryEvent {
    fn from(event: ResponsesEvent) -> Self {
        Self {
            event,
            publication: Publication::Passthrough,
            staging_charge: 0,
        }
    }
}

/// Citation state for a single inference round.
pub(super) struct CitationCloseout {
    /// Shared accumulation limit for input frames and retained citation fields.
    max_accumulated_bytes: usize,
    /// Canonical fields and pending events, grouped by output index for item closeout.
    items: HashMap<usize, ItemCloseout>,
    /// Arrival order across pending annotations from multiple parts.
    next_pending_order: usize,
}

impl CitationCloseout {
    /// Start a round using the stream's configured accumulation limit.
    pub(super) fn new(max_accumulated_bytes: usize) -> Self {
        Self {
            max_accumulated_bytes,
            items: HashMap::new(),
            next_pending_order: 0,
        }
    }

    /// Rewrite owned frames before accumulation, without changing the pending queue.
    pub(super) fn prepare_chunk(
        &mut self,
        ctx: &mut HttpFilterContext<'_>,
        events: Vec<DeliveryEvent>,
    ) -> Result<Vec<DeliveryEvent>, SseParseError> {
        let Some(state) = ctx.extensions.get_mut::<ResponsesState>() else {
            return Ok(events);
        };
        if state.citation_files.is_empty() {
            // Preserve unarmed earlier rounds when subsequent file searches grow the map.
            state.stream_citation_budgets.terminal_prepared |= events.iter().any(|frame| frame.event.is_terminal());
            return Ok(events);
        }
        if !events.iter().any(|frame| is_closeout_projection(&frame.event)) {
            return Ok(events);
        }
        let mut prepared = Vec::with_capacity(events.len());
        for frame in events {
            self.prepare_event(state, frame.event, &mut prepared)?;
        }
        Ok(prepared)
    }

    /// Find or open the state for one output-text part.
    fn part(&mut self, (item, content): PartIndex) -> &mut PartCloseout {
        self.items.entry(item).or_default().parts.entry(content).or_default()
    }

    /// Whether the structured part still needs its first citation events.
    fn is_first_projection(&self, index: Option<PartIndex>) -> bool {
        index
            .and_then(|(item, content)| self.items.get(&item)?.parts.get(&content))
            .is_none_or(|part| part.canonical.is_none())
    }

    /// Prepare the first applicable projection of the part.
    #[expect(clippy::too_many_lines, reason = "one dispatch for native stream lifecycle events")]
    fn prepare_event(
        &mut self,
        state: &mut ResponsesState,
        mut event: ResponsesEvent,
        prepared: &mut Vec<DeliveryEvent>,
    ) -> Result<(), SseParseError> {
        let index = part_index(event.payload());
        let (publication, staging_charge) =
            if !is_closeout_projection(&event) || already_rewritten(state, event.payload()) {
                (Publication::Passthrough, 0)
            } else {
                match &mut event {
                    ResponsesEvent::ContentPartAdded(_) | ResponsesEvent::OutputTextAnnotationAdded(_) => {
                        if let Some(index) = index {
                            self.part(index);
                        }
                        if matches!(event, ResponsesEvent::OutputTextAnnotationAdded(_)) {
                            (Publication::ProviderAnnotation, 0)
                        } else {
                            (Publication::Passthrough, 0)
                        }
                    },
                    ResponsesEvent::OutputTextDone(payload) => {
                        let original_text_bytes = payload.get("text").and_then(Value::as_str).map_or(0, str::len);
                        let offsets = if reserve_text_rewrite(state, payload, false)?.is_some() {
                            annotate_text_done(payload, &state.citation_files, &mut state.stream_citation_budgets.text)
                                .map_err(|_error| SseParseError::RetainedPayloadLimitExceeded)?
                        } else {
                            None
                        };
                        if let Some(index) = index {
                            if let Some(offsets) = &offsets {
                                let bytes = offsets.retained_bytes();
                                // Frame admission already covers the original text's bytes.
                                let expansion = bytes.saturating_sub(original_text_bytes);
                                super::admit_accumulated_bytes(state, self.max_accumulated_bytes, expansion)?;
                                if state.simple_budget.is_some() {
                                    state.stream_citation_budgets.offsets =
                                        state.stream_citation_budgets.offsets.saturating_add(bytes);
                                }
                            }
                            self.part(index).text_done = Some(offsets.is_some());
                        }
                        (Publication::Text(offsets), 0)
                    },
                    ResponsesEvent::ContentPartDone(payload) => self.prepare_part(state, payload, index, prepared)?,
                    ResponsesEvent::OutputItemDone(payload) => self.prepare_item(state, payload, prepared)?,
                    ResponsesEvent::ResponseCompleted(payload)
                    | ResponsesEvent::ResponseIncomplete(payload)
                    | ResponsesEvent::ResponseFailed(payload) => (self.prepare_terminal(state, payload, prepared)?, 0),
                    _ => (Publication::Passthrough, 0),
                }
            };
        prepared.push(DeliveryEvent {
            event,
            publication,
            staging_charge,
        });
        Ok(())
    }

    /// Publish, hold or discard a provider annotation based on committed text.
    pub(super) fn provider_annotation(&mut self, event: ResponsesEvent) -> Option<ResponsesEvent> {
        let Some(index) = part_index(event.payload()) else {
            return Some(event);
        };
        let order = self.next_pending_order;
        let part = self.part(index);
        match part.rewritten {
            Some(true) if part.offsets.is_none() => None,
            Some(false) => Some(event),
            _ => {
                part.pending.push((order, event));
                self.next_pending_order = self.next_pending_order.saturating_add(1);
                None
            },
        }
    }

    /// Release committed provider annotations before the corresponding closeout.
    pub(super) fn release_before(&mut self, event: &ResponsesEvent, publication: Publication) -> Vec<ResponsesEvent> {
        match publication {
            Publication::Text(offsets) => self.release_text(event, offsets),
            Publication::Part { rewritten } => {
                let Some(index) = part_index(event.payload()) else {
                    return Vec::new();
                };
                let part = self.part(index);
                part.rewritten = Some(rewritten);
                part.offsets = None;
                let pending = std::mem::take(&mut part.pending);
                if rewritten {
                    Vec::new()
                } else {
                    pending.into_iter().map(|(_, event)| event).collect()
                }
            },
            Publication::Snapshot(parts) => self.release_snapshot(event, parts),
            _ if event.is_terminal() || matches!(event, ResponsesEvent::Error(_)) => self.take_pending(),
            _ => Vec::new(),
        }
    }

    /// Pass through stable provider annotations or keep offsets until a structured closeout.
    fn release_text(&mut self, event: &ResponsesEvent, offsets: Option<CitationOffsets>) -> Vec<ResponsesEvent> {
        let Some(index) = part_index(event.payload()) else {
            return Vec::new();
        };
        let part = self.part(index);
        part.rewritten = Some(offsets.is_some());
        part.offsets = offsets;
        if part.rewritten == Some(false) {
            take_part_pending(part).map(|(_, event)| event).collect()
        } else {
            Vec::new()
        }
    }

    /// Suppress obsolete provider offsets before releasing a snapshot.
    fn release_snapshot(&mut self, event: &ResponsesEvent, rewritten_parts: Vec<PartIndex>) -> Vec<ResponsesEvent> {
        for index in rewritten_parts {
            let part = self.part(index);
            part.rewritten = Some(true);
            part.offsets = None;
            part.pending.clear();
        }
        if event.is_terminal() {
            return self.take_pending();
        }
        let parts = output_index(event.payload()).and_then(|item| self.items.get_mut(&item));
        in_arrival_order(
            parts
                .into_iter()
                .flat_map(|item| item.parts.values_mut())
                .flat_map(take_part_pending),
        )
    }

    /// A rejected chunk cannot use its prepared projection again.
    pub(super) fn discard_cached_parts(&mut self) {
        for item in self.items.values_mut() {
            item.id = None;
            for part in item.parts.values_mut() {
                part.canonical = None;
            }
        }
    }

    /// Flush committed annotations still lacking a canonical snapshot.
    pub(super) fn take_pending(&mut self) -> Vec<ResponsesEvent> {
        in_arrival_order(
            self.items
                .values_mut()
                .flat_map(|item| item.parts.values_mut())
                .flat_map(take_part_pending),
        )
    }

    /// Normalize and publish structured citations at the ordinary part boundary.
    fn prepare_part(
        &mut self,
        state: &mut ResponsesState,
        payload: &mut Value,
        index: Option<PartIndex>,
        prepared: &mut Vec<DeliveryEvent>,
    ) -> Result<(Publication, usize), SseParseError> {
        let Some((key, mut part)) = payload.as_object_mut().and_then(|object| object.remove_entry("part")) else {
            return Ok((Publication::Passthrough, 0));
        };
        let item_id = payload.get("item_id").and_then(Value::as_str);
        let first = self.is_first_projection(index);
        let (rewritten, staging_charge) = self.project_part(state, &mut part, (index, item_id), 1)?;
        if first
            && rewritten
            && let (Some(item_id), Some(index)) = (item_id, index)
        {
            insert_annotations(
                state,
                item_id,
                index,
                part_annotations(&part).iter().enumerate(),
                prepared,
            )?;
        }
        if let Some(payload) = payload.as_object_mut() {
            payload.insert(key, part);
        }
        Ok((Publication::Part { rewritten }, staging_charge))
    }

    /// Normalize complete items and use them as a fallback for missing part closeouts.
    fn prepare_item(
        &mut self,
        state: &mut ResponsesState,
        payload: &mut Value,
        prepared: &mut Vec<DeliveryEvent>,
    ) -> Result<(Publication, usize), SseParseError> {
        let mut plan = SnapshotPlan {
            events: prepared,
            rewritten: Vec::new(),
            retained_copies: 2,
            staging_charge: 0,
            published: HashMap::new(),
        };
        let output = output_index(payload).or_else(|| {
            let id = payload.pointer("/item/id")?.as_str()?;
            state
                .output_items()
                .iter()
                .position(|item| item.get("id").and_then(Value::as_str) == Some(id))
        });
        if let Some(item) = payload.get_mut("item") {
            self.project_item(state, (output, output), item, &mut plan)?;
        }
        Ok((Publication::Snapshot(plan.rewritten), plan.staging_charge))
    }

    /// Canonicalize the provider snapshot before it replaces the live accumulator.
    fn prepare_terminal(
        &mut self,
        state: &mut ResponsesState,
        payload: &mut Value,
        prepared: &mut Vec<DeliveryEvent>,
    ) -> Result<Publication, SseParseError> {
        let mut plan = SnapshotPlan {
            events: prepared,
            rewritten: Vec::new(),
            retained_copies: 0,
            staging_charge: 0,
            published: HashMap::new(),
        };
        let response = if payload.get("response").is_some() {
            payload.get_mut("response")
        } else {
            Some(payload)
        };
        if let Some(output) = response.and_then(|r| r.get_mut("output")).and_then(Value::as_array_mut) {
            self.project_terminal_output(state, output, &mut plan)?;
        }
        state.stream_citation_budgets.terminal_prepared = true;
        Ok(Publication::Snapshot(plan.rewritten))
    }

    /// Reconcile a terminal replacement against the live round's citation allowance.
    fn project_terminal_output(
        &mut self,
        state: &mut ResponsesState,
        output: &mut [Value],
        plan: &mut SnapshotPlan<'_>,
    ) -> Result<(), SseParseError> {
        let live_positions = self.terminal_live_positions(output);
        let live_budget = state.stream_citation_budgets.parts;
        self.reuse_replaced_parts(state, output, &live_positions, &mut plan.published);
        let result = output
            .iter_mut()
            .enumerate()
            .zip(live_positions)
            .try_for_each(|((index, item), live_index)| {
                if item
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| state.streamed_file_citation_rewrites.contains(id))
                {
                    return Ok(());
                }
                self.project_item(state, (Some(index), live_index), item, plan)
            });
        // The next round inherits the stricter of the two views of this output.
        state.stream_citation_budgets.parts.keep_stricter(live_budget);
        result
    }

    /// Transfer the allowance of live parts absent from the terminal. Keep a count
    /// of their citations so a merged or moved message can publish only new sources.
    fn reuse_replaced_parts(
        &self,
        state: &mut ResponsesState,
        output: &[Value],
        live_positions: &[Option<usize>],
        published: &mut HashMap<u64, usize>,
    ) {
        let mut retained = HashSet::new();
        for (item, live) in output.iter().zip(live_positions) {
            if let Some(live) = self.cache_position(*live, item.get("id").and_then(Value::as_str), true) {
                retained.extend(assistant_content(item).iter().enumerate().filter_map(|(index, part)| {
                    (part.get("type").and_then(Value::as_str) == Some("output_text")).then_some((live, index))
                }));
            }
        }
        for (&item, closeout) in &self.items {
            for (&content, part) in &closeout.parts {
                if !retained.contains(&(item, content))
                    && let Some(canonical) = &part.canonical
                {
                    state.stream_citation_budgets.parts.reuse(&canonical.usage);
                    for source in canonical
                        .annotations
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(annotation_source)
                    {
                        *published.entry(source).or_default() += 1;
                    }
                }
            }
        }
    }

    /// Match stable IDs first. A regenerated ID can refer to an unclaimed position,
    /// but cannot take the place of a live item matched elsewhere in the snapshot.
    fn terminal_live_positions(&self, output: &[Value]) -> Vec<Option<usize>> {
        let mut unmatched: HashMap<_, _> = self
            .items
            .iter()
            .filter_map(|(&index, item)| item.id.as_deref().map(|id| (id, index)))
            .collect();
        let mut positions: Vec<_> = output
            .iter()
            .map(|item| {
                item.get("id")
                    .and_then(Value::as_str)
                    .and_then(|id| unmatched.remove(id))
            })
            .collect();
        for (index, position) in positions.iter_mut().enumerate() {
            if position.is_none()
                && self
                    .items
                    .get(&index)
                    .and_then(|item| item.id.as_deref())
                    .is_none_or(|id| unmatched.contains_key(id))
            {
                *position = Some(index);
            }
        }
        positions
    }

    /// A regenerated terminal ID can cover merged text. Its live position can
    /// identify citations already sent, while the terminal supplies its own text.
    fn cache_position(&self, live_output: Option<usize>, id: Option<&str>, terminal: bool) -> Option<usize> {
        live_output.filter(|index| {
            !terminal
                || self
                    .items
                    .get(index)
                    .and_then(|item| item.id.as_deref())
                    .is_none_or(|saved| Some(saved) == id)
        })
    }

    /// Reuse earlier part results while preserving other item fields and provider order.
    fn project_item(
        &mut self,
        state: &mut ResponsesState,
        (output, live_output): (Option<usize>, Option<usize>),
        item: &mut Value,
        plan: &mut SnapshotPlan<'_>,
    ) -> Result<(), SseParseError> {
        if item.get("type").and_then(Value::as_str) != Some("message")
            || item.get("role").and_then(Value::as_str) != Some("assistant")
        {
            return Ok(());
        }
        let Some(item) = item.as_object_mut() else {
            return Ok(());
        };
        let Some((key, mut content)) = item.remove_entry("content") else {
            return Ok(());
        };
        if let Some(parts) = content.as_array_mut() {
            let id = item.get("id").and_then(Value::as_str);
            let cached_output = self.cache_position(live_output, id, plan.retained_copies == 0);
            for (content_index, part) in parts.iter_mut().enumerate() {
                let cached_index = cached_output.map(|output| (output, content_index));
                let first = self.is_first_projection(cached_index);
                let (rewritten, staging_charge) =
                    self.project_part(state, part, (cached_index, id), plan.retained_copies)?;
                plan.staging_charge = plan.staging_charge.saturating_add(staging_charge);
                if rewritten {
                    plan.rewritten.extend(cached_index);
                    if first && let (Some(id), Some(output)) = (id, output) {
                        plan.add_annotations(state, id, (output, content_index), part)?;
                    }
                }
            }
        }
        item.insert(key, content);
        Ok(())
    }

    /// Canonicalize once, then use the saved citation fields in later projections.
    #[expect(clippy::too_many_lines, reason = "keep the first rewrite and reuse paths together")]
    fn project_part(
        &mut self,
        state: &mut ResponsesState,
        part: &mut Value,
        (index, item_id): (Option<PartIndex>, Option<&str>),
        retained_copies: usize,
    ) -> Result<(bool, usize), SseParseError> {
        if part.get("type").and_then(Value::as_str) != Some("output_text") {
            return Ok((false, 0));
        }
        let mut staging_charge = 0;
        let mut item = index.and_then(|(item, _)| self.items.get_mut(&item));
        let known_id = item.as_ref().and_then(|item| item.id.as_deref());
        if known_id.zip(item_id).is_some_and(|(saved, actual)| saved != actual) {
            return Err(SseParseError::InconsistentCitationCloseout);
        }
        let id_bytes = if known_id.is_none() {
            item_id.map_or(0, str::len)
        } else {
            0
        };
        let mut projection = item.as_mut().and_then(|item| item.parts.get_mut(&index?.1));
        if let Some(canonical) = projection.as_mut().and_then(|p| p.canonical.as_mut()) {
            if retained_copies == 2 {
                // The input frame pays for its own fields. Only the replacement's growth is new.
                let expansion = canonical.wire_bytes.saturating_sub(citation_fields_size(part)?);
                super::admit_accumulated_bytes(state, self.max_accumulated_bytes, expansion)?;
            }
            if let Some(part) = part.as_object_mut() {
                // The last projection owns these fields directly; only earlier copies grow retained data.
                let (text, annotations) = if retained_copies == 0 {
                    (
                        std::mem::take(&mut canonical.text),
                        std::mem::take(&mut canonical.annotations),
                    )
                } else {
                    let retained = if retained_copies == 2 {
                        canonical.copy_charge.unwrap_or(0)
                    } else {
                        0
                    };
                    reserve(
                        state,
                        canonical
                            .copy_charge
                            .and_then(|charge| charge.checked_mul(retained_copies)),
                        retained,
                        retained,
                    )?;
                    staging_charge = canonical.copy_charge.unwrap_or(0);
                    (canonical.text.clone(), canonical.annotations.clone())
                };
                part.insert("text".to_owned(), text);
                part.insert("annotations".to_owned(), annotations);
                if let Some(logprobs) = part.get_mut("logprobs") {
                    *logprobs = Value::Array(Vec::new());
                }
            }
            return Ok((true, staging_charge));
        }
        if projection.as_ref().is_some_and(|p| p.unchanged_markers) {
            return Ok((false, 0));
        }
        let staging = reserve_text_rewrite(state, part, true)?;
        let original_bytes = if staging.is_some() {
            citation_fields_size(part)?
        } else {
            0
        };
        let before = state.stream_citation_budgets.parts;
        let rewritten = staging.is_some()
            && annotate_text_part(part, &state.citation_files, &mut state.stream_citation_budgets.parts)
                .map_err(|_error| SseParseError::RetainedPayloadLimitExceeded)?;
        if retained_copies > 0
            && projection
                .as_ref()
                .and_then(|p| p.text_done)
                .is_some_and(|text| text != rewritten)
        {
            return Err(SseParseError::InconsistentCitationCloseout);
        }
        if staging.is_some()
            && !rewritten
            && retained_copies > 0
            && let Some(index) = index
        {
            self.part(index).unchanged_markers = true;
        }
        if rewritten && let (Some(text), Some(annotations)) = (part.get("text"), part.get("annotations")) {
            let wire_bytes = citation_fields_size(part)?;
            // An item closeout can create a cached copy as well as populate the accumulator.
            let new_cache_bytes = if retained_copies == 2 && index.is_some() {
                wire_bytes.saturating_add(id_bytes)
            } else {
                0
            };
            let expansion = wire_bytes
                .saturating_sub(original_bytes)
                .saturating_add(new_cache_bytes);
            super::admit_accumulated_bytes(state, self.max_accumulated_bytes, expansion)?;
            let charge = if state.simple_budget.is_some() {
                wire_bytes.checked_mul(4).and_then(|size| {
                    let nodes = value_node_count(text)?.checked_add(value_node_count(annotations)?)?;
                    size.checked_add(nodes.checked_mul(512)?)
                })
            } else {
                Some(0)
            };
            let total = charge
                .and_then(|charge| charge.checked_mul(retained_copies.max(1)))
                .and_then(|charge| charge.checked_add(if retained_copies == 0 { 0 } else { id_bytes }));
            let accumulated = if retained_copies == 1 { 0 } else { charge.unwrap_or(0) };
            reserve(state, total, total.unwrap_or(0), accumulated)?;
            if retained_copies > 0 {
                // Raw frame admission covers the original fields. Keep only the rewritten
                // owner's share of the preflight charge if this event has to be staged.
                staging_charge = charge.unwrap_or(0).min(staging.unwrap_or(0));
            }
            if retained_copies > 0
                && let Some((output, content)) = index
            {
                let item = self.items.entry(output).or_default();
                if let (None, Some(id)) = (&item.id, item_id) {
                    item.id = Some(id.to_owned());
                }
                item.parts.entry(content).or_default().canonical = Some(CanonicalPart {
                    text: text.clone(),
                    annotations: annotations.clone(),
                    wire_bytes,
                    copy_charge: charge,
                    usage: state.stream_citation_budgets.parts.used_since(before),
                });
            }
        }
        Ok((rewritten, staging_charge))
    }
}

/// Reconcile committed provider offsets when structured closeout never arrived.
fn take_part_pending(part: &mut PartCloseout) -> impl Iterator<Item = (usize, ResponsesEvent)> + use<> {
    let offsets = part.offsets.take();
    let mut next_index = 0_usize;
    std::mem::take(&mut part.pending)
        .into_iter()
        .filter_map(move |(order, mut event)| {
            if let Some(offsets) = &offsets {
                let payload = event.payload_mut();
                if payload
                    .get_mut("annotation")
                    .is_some_and(|annotation| !offsets.remap(annotation))
                {
                    return None;
                }
                if let Some(index) = payload.get_mut("annotation_index") {
                    *index = Value::from(next_index);
                }
                next_index += 1;
            }
            Some((order, event))
        })
}

/// Merge annotations from different parts in their original order.
fn in_arrival_order(pending: impl Iterator<Item = (usize, ResponsesEvent)>) -> Vec<ResponsesEvent> {
    let mut pending: Vec<_> = pending.collect();
    pending.sort_unstable_by_key(|(order, _)| *order);
    pending.into_iter().map(|(_, event)| event).collect()
}

/// Borrow the annotation list of a structured text part.
fn part_annotations(part: &Value) -> &[Value] {
    part.get("annotations")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

/// Identify the source independently of its text offsets, which shift on a merge.
fn annotation_source(annotation: &Value) -> Option<u64> {
    let kind = annotation.get("type")?.as_str()?;
    let field = |name| annotation.get(name).and_then(Value::as_str);
    let (source, detail, container) = match kind {
        "file_citation" => (field("file_id")?, field("filename"), None),
        "url_citation" => (field("url")?, field("title"), None),
        "container_file_citation" => (field("file_id")?, field("filename"), field("container_id")),
        _ => return None,
    };
    let mut hasher = DefaultHasher::new();
    (kind, source, detail, container).hash(&mut hasher);
    Some(hasher.finish())
}

/// Consume one previously published occurrence of this source.
fn take_published(published: &mut HashMap<u64, usize>, annotation: &Value) -> bool {
    if published.is_empty() {
        return false;
    }
    let Some(count) = annotation_source(annotation).and_then(|source| published.get_mut(&source)) else {
        return false;
    };
    if *count == 0 {
        return false;
    }
    *count -= 1;
    true
}

/// Admit the canonical annotations before copying them into SSE envelopes.
/// The part rewrite budget already bounds their count across the response.
#[expect(single_use_lifetimes, reason = "iterator item references require a named lifetime")]
fn insert_annotations<'a>(
    state: &mut ResponsesState,
    item_id: &str,
    (output_index, content_index): PartIndex,
    annotations: impl Iterator<Item = (usize, &'a Value)>,
    prepared: &mut Vec<DeliveryEvent>,
) -> Result<(), SseParseError> {
    let mut annotations = annotations.peekable();
    let envelope = if state.simple_budget.is_some() && annotations.peek().is_some() {
        Some(json_size(item_id)?.saturating_add(320))
    } else {
        None
    };
    for (annotation_index, annotation) in annotations {
        let staging_charge = if let Some(envelope) = envelope {
            // Distribute the JSON array brackets and commas across its annotations.
            let delimiters = 1 + usize::from(annotation_index == 0);
            let wire = json_size(annotation)?
                .saturating_add(envelope)
                .saturating_add(delimiters);
            let charge = wire.checked_mul(4).ok_or(SseParseError::RetainedPayloadLimitExceeded)?;
            reserve(state, Some(charge), 0, 0)?;
            state.stream_citation_budgets.wire = state.stream_citation_budgets.wire.saturating_add(wire);
            // Wire admission is already retained by the round. Keep the envelope separately.
            charge - wire
        } else {
            0
        };
        let mut fields = annotation_event_payload(item_id, output_index, content_index, annotation_index, annotation);
        fields.insert("type".to_owned(), Value::from(OUTPUT_TEXT_ANNOTATION_ADDED));
        prepared.push(DeliveryEvent {
            event: ResponsesEvent::OutputTextAnnotationAdded(Value::Object(fields)),
            publication: Publication::Passthrough,
            staging_charge,
        });
    }
    Ok(())
}

/// Event types whose native citation representation can differ from the provider's.
fn is_closeout_projection(event: &ResponsesEvent) -> bool {
    event.is_terminal()
        || matches!(
            event,
            ResponsesEvent::ContentPartAdded(_)
                | ResponsesEvent::OutputTextAnnotationAdded(_)
                | ResponsesEvent::OutputTextDone(_)
                | ResponsesEvent::ContentPartDone(_)
                | ResponsesEvent::OutputItemDone(_)
        )
}

/// Parse the original output and content indices before logical offsetting.
fn part_index(payload: &Value) -> Option<PartIndex> {
    let content = usize::try_from(payload.get("content_index")?.as_u64()?).ok()?;
    Some((output_index(payload)?, content))
}

/// Read the raw output index before round offsetting.
fn output_index(payload: &Value) -> Option<usize> {
    usize::try_from(payload.get("output_index")?.as_u64()?).ok()
}

/// Chat-backed messages already carry their published canonical citation projection.
fn already_rewritten(state: &ResponsesState, payload: &Value) -> bool {
    payload
        .get("item_id")
        .or_else(|| payload.pointer("/item/id"))
        .and_then(Value::as_str)
        .is_some_and(|id| state.streamed_file_citation_rewrites.contains(id))
}

/// Reserve the text projection before extraction allocates a replacement.
fn reserve_text_rewrite(
    state: &mut ResponsesState,
    text: &Value,
    include_annotations: bool,
) -> Result<Option<usize>, SseParseError> {
    if !text
        .get("text")
        .and_then(Value::as_str)
        .is_some_and(|text| text.contains("<|file-"))
    {
        return Ok(None);
    }
    if state.simple_budget.is_some() {
        let charge = text_staging_bytes(text, &state.citation_files, include_annotations)
            .map_err(|_error| SseParseError::RetainedPayloadLimitExceeded)?;
        reserve(state, Some(charge), 0, 0)?;
        return Ok(Some(charge));
    }
    Ok(Some(0))
}

/// Borrow a value to count its JSON wire bytes without allocating an encoding.
fn json_size<T: serde::Serialize + ?Sized>(value: &T) -> Result<usize, SseParseError> {
    bounded_json_size(value, usize::MAX)
        .ok()
        .flatten()
        .ok_or(SseParseError::RetainedPayloadLimitExceeded)
}

/// Measure the retained fields that citation rewriting replaces.
fn citation_fields_size(part: &Value) -> Result<usize, SseParseError> {
    ["text", "annotations"]
        .into_iter()
        .filter_map(|key| part.get(key))
        .try_fold(0_usize, |size, field| Ok(size.saturating_add(json_size(field)?)))
}

/// Admit newly allocated owners through the logical response's retained-payload budget.
fn reserve(
    state: &mut ResponsesState,
    charge: Option<usize>,
    retained: usize,
    accumulated: usize,
) -> Result<(), SseParseError> {
    if let Some(budget) = &mut state.simple_budget {
        let bytes = charge.ok_or(SseParseError::RetainedPayloadLimitExceeded)?;
        if !budget.reserve_additional_input(bytes) {
            return Err(SseParseError::RetainedPayloadLimitExceeded);
        }
        state.stream_citation_budgets.reserved = state.stream_citation_budgets.reserved.saturating_add(bytes);
        state.stream_citation_budgets.retained = state.stream_citation_budgets.retained.saturating_add(retained);
        state.stream_citation_budgets.accumulated =
            state.stream_citation_budgets.accumulated.saturating_add(accumulated);
    }
    Ok(())
}
