// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Request-scoped state for the Responses API filter set.
//!
//! [`ResponsesState`] is stored in [`RequestExtensions`] and shared
//! across filter phases. It holds the heavy data needed by the
//! validate → rehydrate → `openai_tool_parse` → `openai_responses_proxy` →
//! `stream_events` → `openai_agentic_loop` pipeline.
//!
//! [`RequestExtensions`]: praxis_filter::RequestExtensions

use std::{
    borrow::Borrow,
    collections::{BTreeSet, HashMap, HashSet},
    fmt,
    ops::RangeInclusive,
    time::Duration,
};

#[cfg(any(test, feature = "openai-agentic-loop"))]
use bytes::Bytes;
#[cfg(any(test, feature = "openai-agentic-loop"))]
use praxis_filter::FilterAction;

#[cfg(any(test, feature = "openai-agentic-loop"))]
use super::{bounded_json_size, error::responses_error_rejection, file_search_dispatch::citations::annotate_response};
use super::{
    history::MessageHistory, openai_client_tool_compat::custom_input::CustomInputFormat, request_input::InputForm,
};
#[cfg(any(test, feature = "openai-agentic-loop"))]
use crate::json_body::MAX_JSON_BODY_BYTES;
#[cfg(feature = "openai-mcp-tools")]
use crate::mcp_core::classify::ApprovalFloor;

/// Internal persisted field identifying a Praxis-generated compaction item.
///
/// This field is stored only in the private rehydration history. The outbound
/// serializer removes it before any item reaches a provider or client.
pub(crate) const LOCAL_COMPACTION_MARKER: &str = "_praxis_local_compaction";

/// Mark a locally generated compaction item in private persisted history.
#[cfg(feature = "openai-compact")]
pub(crate) fn mark_local_compaction_item(item: &serde_json::Value) -> serde_json::Value {
    let mut marked = item.clone();
    if let Some(object) = marked.as_object_mut() {
        object.insert(LOCAL_COMPACTION_MARKER.to_owned(), serde_json::Value::Bool(true));
    }
    marked
}

/// Remove private provenance metadata before replaying a stored item.
#[cfg(feature = "store")]
pub(crate) fn strip_local_compaction_marker(mut item: serde_json::Value) -> serde_json::Value {
    if let Some(object) = item.as_object_mut() {
        object.remove(LOCAL_COMPACTION_MARKER);
    }
    item
}

/// Maximum citation file mappings retained during one response execution.
pub(crate) const MAX_CITATION_FILES: usize = 1_024;

/// Origin of a reconciled `file_search` item queued for EOS synthesis (#313 §4).
/// Captured at translate time (a `Private` item's opening was suppressed by
/// `stream_events` and must be reproduced; a `Native` item's opening already
/// streamed live, so only the tail is synthesized).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SynthesisKind {
    /// Translated from a private `function_call` this round; opening must be synthesized.
    Private,
    /// Native hybrid `file_search_call`; opening already streamed.
    #[cfg(any(test, feature = "openai-agentic-loop"))]
    Native,
}

/// One `file_search_call` the parse owner (`openai_agentic_loop`) accumulated
/// this round and handed to `openai_file_search_dispatch` for execution.
///
/// The owner is the sole parser: it appends the canonical `file_search_call`
/// output item to [`ResponsesState::accumulated_output`] and records its
/// absolute index here plus the synthesis origin (private-normalized vs native).
/// The dispatcher drains these at request-body EOS and mutates the indexed item
/// in place — setting `completed`/`incomplete`, adding public results, and
/// bridging model context — so the complete output item is never cloned into a
/// second owner (avoids the payload duplication the "keep `Vec<Value>`" interface
/// would incur; the recommended "store output indices" boundary).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileSearchAssignment {
    /// Absolute index into [`ResponsesState::accumulated_output`] of the
    /// `file_search_call` item the dispatcher must execute and reconcile.
    pub output_index: usize,
    /// Public ID used to reject a replaced or stale indexed item.
    pub item_id: String,
    /// Whether the item was normalized from a private `function_call` this round
    /// (`Private`, opening suppressed) or streamed natively (`Native`).
    pub synthesis: SynthesisKind,
}

impl FileSearchAssignment {
    /// Resolve only a still-pending item in the current round with the same public ID.
    pub(crate) fn resolve<'a>(&self, state: &'a ResponsesState) -> Option<&'a serde_json::Value> {
        let round_start = state.current_round_output_start.unwrap_or(0);
        if self.output_index < round_start {
            return None;
        }
        let item = state.accumulated_output.get(self.output_index)?;
        (item.get("type")?.as_str()? == "file_search_call"
            && item.get("id")?.as_str()? == self.item_id
            && is_pending_file_search_call(item))
        .then_some(item)
    }
}

/// A round-local dispatcher selection into the canonical public output.
/// The ID and type checks reject a stale index if a later rewrite replaces its
/// slot; the round check prevents redispatch after another inference step.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct OutputAssignment {
    /// Absolute position in the canonical public output.
    pub output_index: usize,
    /// Public item ID, used to reject a rewritten or displaced index.
    pub item_id: String,
}

impl OutputAssignment {
    /// Select a canonical output item without copying its payload.
    #[cfg(any(test, feature = "openai-agentic-loop"))]
    pub(crate) fn new(output_index: usize, item: &serde_json::Value) -> Option<Self> {
        Some(Self {
            output_index,
            item_id: item.get("id")?.as_str()?.to_owned(),
        })
    }

    /// Resolve a current-round item only when its index, ID, and type still match.
    pub(crate) fn resolve<'a>(
        &self,
        output: &'a [serde_json::Value],
        round_start: usize,
        expected_type: &str,
    ) -> Option<&'a serde_json::Value> {
        if self.output_index < round_start {
            return None;
        }
        let item = output.get(self.output_index)?;
        (item.get("id")?.as_str()? == self.item_id && item.get("type")?.as_str()? == expected_type).then_some(item)
    }
}

/// A terminal failure a request-phase dispatcher recorded in shared state.
///
/// A dispatcher (e.g. `openai_file_search_dispatch`) never rejects or rewrites a
/// response itself — that would make it a second terminal-response owner. Instead
/// it records the failure here and returns `Continue`; the parse owner
/// (`openai_agentic_loop`), which runs next in the same request phase, converts it
/// into a buffered JSON rejection before commitment or a logical-stream SSE error
/// after commitment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DispatchFailure {
    /// HTTP status for the buffered (pre-commitment) rejection envelope.
    pub status: u16,
    /// Stable error `code` for both the buffered envelope and the SSE error frame.
    pub code: &'static str,
    /// Human-readable, bounded failure message.
    pub message: String,
}

/// How a lowered private `function` call is restored to its canonical
/// client-owned typed output item on a function-only Responses backend (#1131).
///
/// Recorded by `openai_client_tool_compat` when it lowers a rich client tool
/// declaration (`custom`, `namespace` member, local `shell`, or
/// client-executed `tool_search`) to a private `function` tool on the outbound
/// request. The buffered and streaming restoration paths look up a returned
/// `function_call` by name to rebuild the exact typed item the client expects.
/// Praxis never executes these tools; restoration only re-types the model's call
/// before it reaches the client.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct LoweredClientTool {
    /// The canonical tool name the client declared, restored onto the output item.
    /// For a `namespace` member this is the bare MEMBER name (namespace stripped).
    pub original_name: String,
    /// The declared namespace to re-add for a `namespace` member; `None` otherwise.
    pub namespace: Option<String>,
    /// The typed output item the returned `function_call` must be restored to.
    pub restore: ClientToolRestore,
    /// The recognized input format of a lowered `custom`/`NamespaceCustom` tool,
    /// used to validate the decoded `input` before a `custom_tool_call` is exposed.
    /// Always [`CustomInputFormat::Text`] for the other restore kinds.
    pub format: CustomInputFormat,
}

/// The canonical output-item type a lowered `function` call restores to (#1131).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ClientToolRestore {
    /// A freeform `custom` tool: `function_call` → `custom_tool_call`, unwrapping
    /// the single string parameter into the plain-string `input` field.
    Custom,
    /// A `function` member of a `namespace`: keep `function_call`, restore the
    /// original member name and re-add the `namespace`.
    Namespace,
    /// A `custom` member of a `namespace`: `function_call` → `custom_tool_call`
    /// with the original member name, the re-added `namespace`, and the single
    /// string parameter unwrapped into the plain-string `input` field.
    NamespaceCustom,
    /// A local `shell` tool: `function_call` → `shell_call` with
    /// `environment.type == "local"`.
    Shell,
    /// A client-executed `tool_search` tool: `function_call` → `tool_search_call`
    /// with `execution == "client"`.
    ToolSearch,
}

/// Verbatim snapshot of the client-declared `tools`/`tool_choice` taken before
/// `openai_client_tool_compat` lowers rich client tools to private `function`
/// declarations (#1131).
///
/// The backend echoes the lowered request shape back in `response.tools` and
/// `response.tool_choice`. Restoring these two fields from the snapshot keeps
/// the canonical client-owned declarations (and private lowered names such as
/// `agentic_ns__{ns}__{member}`) out of client-visible output. Captured once on
/// the first lowered round and reused unchanged across IRR continuations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ClientToolEcho {
    /// The client's original `tools` array, verbatim.
    pub tools: Vec<serde_json::Value>,
    /// The client's original `tool_choice`, verbatim; `Null` when it was absent.
    pub tool_choice: serde_json::Value,
}

/// Return whether an output item consumes the response-wide built-in tool-call budget.
///
/// All local built-in dispatchers share this classifier so adding a provider
/// call type cannot make their `max_tool_calls` accounting disagree.
///
/// MCP calls (`mcp_call`, `mcp_approval_request`, `mcp_list_tools`) and the
/// pre-dispatch `function_call` items that encode them are deliberately absent:
/// the OpenAI Responses API scopes `max_tool_calls` to *built-in* tools and
/// keeps MCP tools on their own limits (see `openai_mcp_connector`'s
/// `max_calls_per_round`). Counting MCP here would let it silently starve the
/// built-in budget, which the provider contract forbids.
pub(crate) fn is_builtin_tool_call(item: &serde_json::Value) -> bool {
    matches!(
        item.get("type").and_then(serde_json::Value::as_str),
        Some(
            "apply_patch_call"
                | "code_interpreter_call"
                | "computer_call"
                | "custom_tool_call"
                | "file_search_call"
                | "image_generation_call"
                | "local_shell_call"
                | "multi_agent_call"
                | "shell_call"
                | "tool_search_call"
                | "web_search_call"
        )
    )
}

/// Return whether an output item requires a result from the API client.
///
/// These calls cannot share a completed model round with locally dispatched
/// MCP or web-search calls: continuing inference would treat the client-owned
/// call as resolved before its matching output exists.
pub(crate) fn is_client_executed_tool_call(item: &serde_json::Value) -> bool {
    match item.get("type").and_then(serde_json::Value::as_str) {
        Some("apply_patch_call" | "computer_call" | "custom_tool_call" | "local_shell_call") => true,
        Some("shell_call") => {
            item.get("environment")
                .and_then(|environment| environment.get("type"))
                .and_then(serde_json::Value::as_str)
                == Some("local")
        },
        Some("tool_search_call") => item.get("execution").and_then(serde_json::Value::as_str) == Some("client"),
        _ => false,
    }
}

/// Count calls consumed before the current model round began.
///
/// Current-round calls are admitted separately in model output order. This
/// helper therefore excludes the current suffix of `accumulated_output` while
/// still including prior file-search and web-search executions retained earlier
/// in `accumulated_output`.
pub(crate) fn consumed_builtin_tool_calls_before_current_round(state: &ResponsesState) -> usize {
    let prior_end = state
        .current_round_output_start
        .unwrap_or(state.accumulated_output.len());
    let prior_agentic_output = state.accumulated_output.get(..prior_end).unwrap_or_default();
    let owners = [prior_agentic_output];
    let web_calls = count_tool_call_occurrences(&owners, ToolCallClass::Web);
    web_calls.saturating_add(count_tool_call_occurrences(&owners, ToolCallClass::NonWeb))
}

/// Which locally supported model-call occurrences to count.
#[derive(Clone, Copy)]
enum ToolCallClass {
    /// Hosted web-search calls, regardless of execution outcome.
    Web,
    /// Every other built-in call after a local file-search placeholder advances.
    NonWeb,
}

/// Return whether an item belongs to one accounting class.
fn is_counted_tool_call(item: &serde_json::Value, item_type: &str, class: ToolCallClass) -> bool {
    match class {
        ToolCallClass::Web => item_type == "web_search_call",
        ToolCallClass::NonWeb => {
            item_type != "web_search_call" && is_builtin_tool_call(item) && !is_pending_file_search_call(item)
        },
    }
}

/// Count call occurrences without collapsing repeated IDs from separate rounds.
fn count_tool_call_occurrences(owners: &[&[serde_json::Value]], class: ToolCallClass) -> usize {
    let mut maximum_multiplicity: HashMap<(&str, &str), usize> = HashMap::new();
    let mut calls_without_ids = 0_usize;

    for items in owners {
        let mut owner_multiplicity: HashMap<(&str, &str), usize> = HashMap::new();
        for item in *items {
            let Some(item_type) = item.get("type").and_then(serde_json::Value::as_str) else {
                continue;
            };
            if !is_counted_tool_call(item, item_type, class) {
                continue;
            }
            let Some(id) = item.get("id").and_then(serde_json::Value::as_str) else {
                // Without an identity there is no safe way to prove that two
                // retained values are the same call. Conservatively count each.
                calls_without_ids = calls_without_ids.saturating_add(1);
                continue;
            };
            let count = owner_multiplicity.entry((item_type, id)).or_default();
            *count = count.saturating_add(1);
        }
        for (key, count) in owner_multiplicity {
            maximum_multiplicity
                .entry(key)
                .and_modify(|maximum| *maximum = (*maximum).max(count))
                .or_insert(count);
        }
    }

    maximum_multiplicity
        .into_values()
        .fold(calls_without_ids, usize::saturating_add)
}

/// Return whether a file-search call is waiting for local execution.
fn is_pending_file_search_call(item: &serde_json::Value) -> bool {
    item.get("type").and_then(serde_json::Value::as_str) == Some("file_search_call")
        && matches!(
            item.get("status").and_then(serde_json::Value::as_str),
            Some("searching" | "in_progress")
        )
}

/// Lifecycle state for MCP batches that must return after local execution.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg(any(
    feature = "openai-agentic-loop",
    all(test, feature = "openai-mcp-tools", feature = "store-sqlite")
))]
pub(crate) enum McpApprovalState {
    /// No deferred local response exists.
    #[default]
    None,
    /// Return approval requests after a sibling dispatcher finishes re-entry.
    #[cfg_attr(
        all(not(test), not(feature = "openai-mcp-tools")),
        expect(dead_code, reason = "only MCP dispatch defers approval responses")
    )]
    ApprovalPendingThenReturn,
    /// Execute ungated siblings, then return the pending approval response.
    #[cfg_attr(
        not(feature = "openai-mcp-tools"),
        expect(dead_code, reason = "only MCP dispatch defers approval responses")
    )]
    ExecuteUngatedThenReturn,
}

/// Peak transport and result capacity reserved for one MCP execution batch.
/// The reservation is settled to the retained result charge after dispatch.
#[cfg(feature = "openai-mcp-tools")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct McpExecutionBudget {
    /// Number of MCP calls admitted together.
    pub call_count: usize,
    /// Retained result limit passed to the dispatcher.
    pub result_limit: usize,
    /// Raw response ceiling applied before the MCP JSON parser.
    pub wire_limit: usize,
    /// Structural and wire charge allowed for one MCP response parse.
    pub parse_charge_limit: usize,
    /// Total peak capacity reserved in the request-wide ledger.
    pub reserved: usize,
    /// Argument parser capacity that is released with this batch.
    pub transient_argument_charge: usize,
}

/// Request-scoped state shared across Responses API filters.
///
/// Created by `openai_responses_request` for every Responses API
/// create request. When `previous_response_id` is present,
/// `openai_responses_rehydrate` replaces it with an enriched
/// version that includes conversation history. Uses
/// [`serde_json::Value`] for flexibility while the Responses API
/// types stabilize; can be refactored to typed structs later
/// without affecting external callers.
///
/// [`RequestExtensions`]: praxis_filter::RequestExtensions
#[expect(
    clippy::struct_excessive_bools,
    reason = "request-scoped state bag; the request, transport, and deferred \
              lifecycle bool flags (history_rehydrated, parallel_tool_calls, \
              store_persist_armed, previous_response_id_stream_restore_armed, \
              logical_stream_terminal_emitted) are independent request facts, \
              not a state machine or refactorable enum"
)]
pub(crate) struct ResponsesState {
    /// Conservative request-wide charge for the first plain Responses path.
    /// Set only when a listener has an agentic retained-payload policy.
    pub(crate) simple_budget: Option<super::agentic_loop::budget::SimpleBudget>,
    /// Maps file IDs to filenames for citation annotation extraction.
    pub citation_files: HashMap<String, String>,
    /// Message ids whose streamed closeout already applied file citation rewriting.
    pub(crate) streamed_file_citation_rewrites: HashSet<String>,
    /// Native closeout projection allowances shared across inference rounds.
    pub(crate) stream_citation_budgets: super::stream_events::ProjectionBudgets,
    /// File IDs in [`Self::citation_files`] restored from a stored
    /// `previous_response_id` record rather than retrieved by this exchange.
    ///
    /// Restored entries do not consume this exchange's [`MAX_CITATION_FILES`]
    /// budget for newly retrieved files, so a long continuation chain keeps
    /// rendering fresh results; persistence prefers this exchange's entries
    /// when the combined map exceeds the cap.
    pub(crate) restored_citation_file_ids: HashSet<String>,

    /// Truncation strategy for managing context window limits.
    ///
    /// Preserves the full object from the request so filters can
    /// inspect both the strategy type and any parameters.
    pub context_management: Option<serde_json::Value>,

    /// Conversation scope for multi-turn state.
    ///
    /// Can be a string ID or an object with `id`. Controls which
    /// stored conversation this request belongs to.
    pub conversation: Option<serde_json::Value>,

    /// Additional fields to include in the response.
    ///
    /// E.g. `["usage"]`, `["file_search_results"]`. Filters that
    /// construct the response object check this to decide which
    /// optional sections to populate.
    pub include: Vec<String>,

    /// Stable response ID used while several streamed inference rounds are
    /// exposed as one logical Responses stream.
    pub logical_stream_response_id: Option<String>,

    /// Next downstream sequence number for a logical Responses stream.
    pub logical_stream_sequence: u64,

    /// Whether the client-visible terminal `response.completed` event has been
    /// emitted as a *deferred, non-end-of-stream* chunk for this logical stream.
    ///
    /// #937: `openai_stream_events` defers the terminal frame until the inner
    /// IRR stream ends, then surfaces it to the pre-IRR `openai_responses_store`
    /// as an ordinary non-end-of-stream chunk — ahead of the empty
    /// end-of-stream callback where streaming persistence historically ran. Left
    /// uncoordinated, a client could observe `response.completed` for a record a
    /// later GET, DELETE, or `previous_response_id` continuation cannot find.
    ///
    /// [`emit_deferred_terminal`] sets this the moment it canonicalizes
    /// [`Self::response_object`] and appends that non-end-of-stream terminal
    /// frame, so the store awaits persistence before releasing the chunk
    /// (failing closed on error) and then skips the redundant end-of-stream
    /// persist. A request-phase local completion uses the separate
    /// `local_stream_terminal_emitted` flag because IRR can deliver its
    /// terminal body as a non-end-of-stream chunk too.
    ///
    /// [`emit_deferred_terminal`]: crate::openai::responses::stream_events
    pub logical_stream_terminal_emitted: bool,

    /// A request-phase dispatcher encoded a local `response.completed` frame.
    /// IRR can deliver this as a non-EOS chunk, so outer persistence filters
    /// must commit the canonical response before releasing that chunk.
    #[cfg(any(test, feature = "store", feature = "openai-agentic-loop"))]
    pub local_stream_terminal_emitted: bool,

    /// Index where the current model round begins in `accumulated_output`.
    ///
    /// Local dispatchers may append approval or result items before every
    /// sibling dispatcher has evaluated the round. Keeping the boundary
    /// explicitly prevents those local items from being mistaken for prior
    /// model output during response-wide tool-budget admission.
    pub current_round_output_start: Option<usize>,

    /// Whether stored history was successfully resolved into this state.
    ///
    /// The proxy uses this to distinguish locally consumed history identifiers
    /// from provider-owned identifiers that must pass through unchanged.
    pub history_rehydrated: bool,

    /// The current request's input items, immutable after construction.
    ///
    /// Preserved as-is so downstream filters can inspect what the
    /// client actually sent, independent of conversation history
    /// resolved by `rehydrate`.
    ///
    /// Shares each item's `Arc` payload with [`Self::messages`] at construction,
    /// so this immutable snapshot costs only a vector of handles rather than a
    /// second deep copy of the input (#1618). Mutating `messages` detaches only
    /// the edited item, leaving this view pointing at the original payload.
    pub input: MessageHistory,

    /// Index in [`Self::messages`] where the current-request input run begins.
    ///
    /// Rehydrate prepends stored history and compaction replaces the history
    /// prefix; both update this index so selected-input merge can find the
    /// agentic tool suffix without matching message content. Document and file
    /// preprocessing rewrite the current-input run in place and must leave this
    /// index unchanged — `state.input` stays the original client snapshot while
    /// the working history may diverge (#1907).
    pub current_input_start: usize,

    /// Original JSON shape of the request's `input` (missing/null/string/object/
    /// array), kept so the current-request view reproduces the client's form
    /// without retaining a second decoded copy in [`Self::request_body`] (#1618).
    ///
    /// Response synthesis echoes the client's `input` back onto the Responses
    /// resource and MCP tool discovery re-serializes the current request, so the
    /// original shape is tracked whenever the Responses API is built; input is
    /// stripped from `request_body` regardless of features.
    pub input_form: InputForm,

    /// Current agentic loop iteration (0-indexed). Incremented by
    /// `openai_agentic_loop` at the start of each new inference round.
    pub iteration: u32,

    /// Configured MCP connectors waiting for `tool_search` discovery.
    ///
    /// Populated by `openai_mcp_connector` when a request uses
    /// `connector_id` with `defer_loading: true`. Consumed by
    /// `openai_mcp_connector` on a later `tool_search_call` to load
    /// definitions from the internally resolved endpoint. Holds the
    /// pipeline-local URL and credentials; never serialized to the
    /// inference backend, client responses, or persisted records.
    #[cfg_attr(
        all(not(test), not(feature = "openai-mcp-tools")),
        expect(dead_code, reason = "deferred connectors are consumed only by MCP dispatch")
    )]
    pub deferred_mcp: Vec<DeferredMcpConnector>,

    /// Slot policy under which configured MCP connector state was resolved.
    ///
    /// `openai_mcp_connector` records this while building MCP state.
    /// `openai_mcp_connector` compares it with its own configuration before
    /// issuing a configured-connector callout, preventing discovery and
    /// execution from silently using different request-scoped credential or
    /// authorization slots. Direct `server_url` entries ignore this field.
    #[cfg(feature = "openai-mcp-tools")]
    pub mcp_connector_context_policy: McpConnectorContextPolicy,

    /// Operator metadata-admission decisions for this request (#1724).
    ///
    /// Stamped afresh by `openai_mcp_connector` from operator configuration
    /// (admission mode + connector tool policy), extended through deferred discovery, and
    /// re-enforced at dispatch. Verdicts are typed and operator-owned; client
    /// fields, cached definitions, and restored history never supply admission
    /// authority. Defaults to advisory (empty, no enforcement).
    #[cfg(feature = "openai-mcp-tools")]
    pub mcp_admission: crate::mcp_core::admission::McpAdmissionDecisions,

    /// Operator approval floor published by `openai_mcp_connector` during the
    /// request phase for the `openai_agentic_loop` owner to apply when it
    /// partitions approvals in the response phase of the same IRR iteration.
    ///
    /// Carried as typed request state (not step metadata) because the floor is a
    /// security control that must never be silently dropped: `FilterMetadata::insert` caps
    /// at a fixed number of entries and drops a new key once full, so a saturated
    /// metadata map could silently disable the floor and let a client
    /// `require_approval: "never"` call execute automatically. A struct field has
    /// no such ceiling and fails closed by construction.
    #[cfg(feature = "openai-mcp-tools")]
    pub mcp_operator_approval_floor: ApprovalFloor,

    /// Maximum number of built-in tool invocations.
    ///
    /// Enforced by built-in tool filters across retained output.
    /// `None` means no explicit limit was set by the client.
    pub max_tool_calls: Option<u32>,

    /// Resolved MCP tool definitions keyed by `(server_label,
    /// tool_name)`.
    ///
    /// Built by `openai_mcp_connector` from `tools/list` responses.
    /// Consumed by `mcp_tool` (#27) for dispatch routing.
    pub mcp_tool_map: HashMap<(String, String), serde_json::Value>,

    /// Reverse map from a lowered private `function` tool name to the canonical
    /// client-owned tool it restores to, for a function-only Responses backend.
    ///
    /// Populated by `openai_client_tool_compat` during request lowering (#1131)
    /// and read by its buffered restoration and by `openai_stream_events` on the
    /// streaming path. Empty for native passthrough. Bounded by the declared tool
    /// count. Private lowered names never leak to client output.
    pub client_tool_lowering: HashMap<String, LoweredClientTool>,

    /// Original client-declared `tools`/`tool_choice`, snapshotted before
    /// lowering so the echoed `response.tools`/`response.tool_choice` can be
    /// restored to their canonical shapes without leaking private `function`
    /// names into client-visible output (#1131). `None` for native passthrough
    /// (nothing lowered). Set once on the first lowered round and reused across
    /// IRR continuations.
    pub client_tool_echo: Option<ClientToolEcho>,

    /// Lifecycle state for an MCP batch that must return after execution.
    #[cfg(any(
        feature = "openai-agentic-loop",
        all(test, feature = "openai-mcp-tools", feature = "store-sqlite")
    ))]
    pub mcp_approval_state: McpApprovalState,

    /// Capacity already reserved before a durable approval batch was consumed.
    /// Request-side execution reuses it rather than charging twice.
    #[cfg(feature = "openai-mcp-tools")]
    pub(crate) mcp_execution_budget: Option<McpExecutionBudget>,

    /// Whether a local dispatcher exhausted the response-wide tool budget.
    ///
    /// Request filters run in pipeline order. Deferring the terminal response
    /// lets later dispatchers retain rejected sibling calls before the agentic
    /// loop completes the current response locally.
    pub deferred_tool_limit_completion: bool,

    /// Whether an upstream logical stream supplied a `[DONE]` sentinel.
    ///
    /// This survives filter-state re-arming between IRR request steps so a
    /// request-side local completion can preserve the original stream shape.
    pub deferred_stream_done: bool,

    /// Resolved conversation history sent to the backend.
    ///
    /// Initialized from the current request's input. When
    /// `previous_response_id` is set, `rehydrate` prepends stored
    /// history. `openai_agentic_loop` appends tool results during agentic
    /// loops. `openai_responses_proxy` reads this as the authoritative
    /// conversation to send to the backend. Output-only metadata
    /// items must be omitted from this field.
    pub messages: MessageHistory,

    /// Start of the newly appended local tool-result suffix that still needs
    /// guardrail evaluation before another inference request may be built.
    ///
    /// Dispatchers set this to the pre-append `messages` length. The guardrail
    /// handoff drains the marker exactly once and extracts only
    /// `function_call_output` items from that suffix, so prior conversation
    /// history is never rescanned. An index keeps the handoff payload-free: the
    /// canonical result remains owned only by [`Self::messages`].
    pub pending_local_tool_guardrail_start: Option<usize>,

    /// Number of leading messages already persisted by a provider-owned
    /// conversation. Internal continuations send only the remaining delta.
    pub provider_history_len: usize,

    /// IDs of compaction items that came from a provider response.
    ///
    /// Locally generated Praxis summaries use the same public JSON shape as a
    /// provider compaction item, so the outbound proxy must not infer native
    /// support from the item type alone. Rehydration populates this set from
    /// persisted provenance metadata; items absent from the set are translated.
    pub provider_compaction_ids: HashSet<String>,

    /// Whether tool calls may execute concurrently within an
    /// iteration. Defaults to `true` per the API spec.
    #[cfg_attr(
        all(not(test), not(feature = "openai-mcp-tools")),
        expect(dead_code, reason = "only MCP dispatch schedules concurrent tool calls")
    )]
    pub parallel_tool_calls: bool,

    /// Full message history to persist for future rehydration.
    ///
    /// This may include output-only metadata items omitted from
    /// [`Self::messages`] because it is not forwarded to backend
    /// inference.
    pub persisted_messages: MessageHistory,

    /// Whether this request needs an independently maintained history for a
    /// future durable response record. `store:false` disables that consumer;
    /// request-scoped `input` and `messages` remain available for translation,
    /// tools, streaming, and conversation append-back.
    pub(crate) persistence_history_enabled: bool,

    /// Server-owned pending MCP approvals emitted during this request.
    ///
    /// Populated by `mcp_connector` when it pauses on an
    /// `mcp_approval_request`, this is drained by the store filter and
    /// persisted as the authoritative record for correlating a later
    /// `mcp_approval_response`. Consent provenance lives here and in the
    /// store, never in the (client-influenced) conversation history.
    #[cfg(feature = "store")]
    pub pending_approvals: Vec<praxis_ai_store::PendingApprovalRecord>,

    /// Whether the store filter armed persistence for this exchange.
    ///
    /// Set by `openai_responses_store` during the request phase only after it
    /// initializes and registers a backend AND classifies this request as one
    /// whose response will be persisted. `mcp_connector` reads this
    /// exchange-scoped marker before emitting an `mcp_approval_request`: unlike
    /// pipeline-scoped registry membership, it proves the store filter actually
    /// ran and intends to persist THIS response, so it also catches a store
    /// filter that is absent, request-conditioned out, or ordered after
    /// dispatch. It cannot observe a response-phase persistence skip (a
    /// `response_conditions`-gated store filter, a non-2xx status, etc.); that
    /// narrower residual is unsupported for approval pipelines and still fails
    /// closed at resume.
    #[cfg_attr(
        all(not(test), not(feature = "store")),
        expect(dead_code, reason = "read only by the store, rehydrate, and MCP approval paths")
    )]
    pub store_persist_armed: bool,

    /// Whether the streaming `previous_response_id` wire rewrite was armed.
    ///
    /// Set in the response header phase by `openai_responses_rehydrate`
    /// (`arm_streaming_restore`) to the result of `eligible_previous_response_id_stream`:
    /// `true` only for a `200 OK`, identity-coded, validator-free event stream from
    /// a rehydrated turn carrying a caller id. The persistence source
    /// (`canonicalize_logical_response`) runs in the body phase, where the response
    /// header is gone, so it reads this precomputed flag to restore the id into the
    /// stored `response_object` on exactly the streams whose client-visible frames
    /// the wire path rewrote — never on a validator-bearing or non-200 stream the
    /// wire path left untouched, which would make a later GET disagree with the
    /// terminal frame (issue #1150 review).
    pub previous_response_id_stream_restore_armed: bool,

    /// ID of a previous response to continue from.
    ///
    /// When set, `rehydrate` fetches the stored conversation
    /// history for this response and prepends it to `messages`.
    pub previous_response_id: Option<String>,

    /// MCP tool listings recovered from the previous response.
    pub previous_tools: Vec<serde_json::Value>,

    /// Token usage reported by the previous response.
    pub previous_usage: Option<serde_json::Value>,

    /// Client-visible tool choice retained when an internal continuation
    /// resets [`Self::tool_choice`] to `"auto"` for later model rounds.
    pub original_tool_choice: Option<serde_json::Value>,

    /// Stable creation timestamp for the public response across iterations.
    pub response_created_at: Option<u64>,

    /// Stable public response ID assigned by request validation.
    ///
    /// Iterative router steps preserve extensions while resetting per-step
    /// metadata, so translated responses must also be able to read the ID here.
    pub response_id: Option<String>,

    /// Parsed request *parameters* as received from the client.
    ///
    /// The `input` member is moved out at construction into [`Self::input`] /
    /// `input_form` so the payload is decoded only once (#1618); this
    /// object holds everything else (model, tools, reasoning, store, etc.). Use
    /// [`Self::set_request_params`] rather than assigning this field directly so a
    /// later filter cannot reintroduce a duplicate `input` copy.
    pub request_body: serde_json::Value,

    /// Whether provider-visible request fields require outbound serialization.
    pub request_body_rebuild: RequestBodyRebuild,

    /// The constructed response object for the current iteration.
    pub response_object: serde_json::Value,

    /// Prior streamed terminal response retained across request-side re-entry.
    ///
    /// `openai_stream_events` invalidates [`Self::response_object`] before the
    /// next inference round so an upstream error cannot persist stale success.
    /// A dispatcher can instead complete locally before that inference starts
    /// (for example, an MCP approval or exhausted tool budget), so the prior
    /// response metadata is moved here until the new upstream response begins.
    /// Its output has already been drained into [`Self::accumulated_output`].
    pub local_completion_response_template: serde_json::Value,

    /// Tool calls from the current inference response only.
    ///
    /// Cleared by `openai_agentic_loop` at the start of each iteration
    /// before `stream_events` writes new ones. Without explicit
    /// clearing, stale tool calls from a previous iteration cause
    /// duplicate dispatch.
    pub tool_calls: Vec<OutputAssignment>,

    /// Approved calls resumed from Store have no item in this round's provider
    /// output, so they keep an independent owner until MCP dispatch completes.
    #[cfg(feature = "openai-mcp-tools")]
    pub approved_tool_calls: Vec<serde_json::Value>,

    /// `tool_search_call` items from the current inference response.
    ///
    /// Cleared by `openai_agentic_loop` at the start of each iteration.
    /// `openai_mcp_connector` consumes these to load deferred connector
    /// tools before the next inference round.
    #[cfg(any(test, feature = "openai-agentic-loop", feature = "openai-mcp-tools"))]
    pub tool_search_calls: Vec<OutputAssignment>,

    /// Web search calls from the current inference response only.
    ///
    /// Cleared by `openai_agentic_loop` at the start of each iteration.
    /// Stored separately from `tool_calls` because `web_search_call`
    /// items have a different shape (`action.query` instead of
    /// `name`/`arguments`) and are dispatched by a different filter.
    pub web_search_calls: Vec<OutputAssignment>,

    /// Cumulative web searches dispatched to the provider across all
    /// agentic-loop iterations.
    ///
    /// This is operational execution state, not `max_tool_calls` accounting:
    /// the response-wide API limit charges retained model-call admissions,
    /// including calls whose local execution is incomplete.
    pub web_search_calls_executed: u32,

    /// Absolute indices into [`Self::accumulated_output`] (+ synthesis origin)
    /// of the `file_search_call` items `openai_agentic_loop` accumulated this
    /// round for `openai_file_search_dispatch` to execute.
    ///
    /// The parse owner records one [`FileSearchAssignment`] per hosted file-search
    /// call it appended to `accumulated_output` (including private
    /// `function_call(name=file_search)` items it normalized into canonical
    /// `file_search_call` shape). The dispatcher drains these exactly once at
    /// request-body EOS and mutates the indexed item in place, so the call
    /// payload is never cloned into a second owner. Cleared by draining, mirroring
    /// [`Self::pending_local_tool_synthesis`].
    pub file_search_assignments: Vec<FileSearchAssignment>,

    /// Tool choice setting. Reset to `"auto"` by `openai_agentic_loop`
    /// after the first iteration; the original value from the
    /// request only applies to the first inference call.
    pub tool_choice: serde_json::Value,

    /// Processed tool definitions from the request.
    pub tools: Vec<serde_json::Value>,

    /// Token usage accumulated across all iterations within the
    /// request. `stream_events` merges per-iteration usage into
    /// the running total.
    pub usage: serde_json::Value,

    /// Output items accumulated across all agentic loop iterations.
    ///
    /// Each round's model output items and MCP execution results are
    /// appended here so the final response contains the complete
    /// trace. `openai_agentic_loop` writes model items, `mcp_connector`
    /// writes `mcp_call` and `mcp_approval_request` items.
    pub accumulated_output: Vec<serde_json::Value>,

    /// Absolute output ranges from the first item of a translated Chat turn to
    /// its late reasoning item. Rotate only these ranges when storing replay
    /// history; wire output stays in its announced order. Kept across IRR rounds
    /// so adjacent assistant turns cannot be mistaken for a single completion.
    pub translated_reasoning_replay: Vec<RangeInclusive<usize>>,

    /// Storage assembly uses these round boundaries to reconcile the duplicate
    /// append: a round's `accumulated_output` span and the `persisted_messages`
    /// window it occupied (captured BEFORE dispatch appended any tool result) let
    /// the rebuild drop already-collected items, reinsert the uncollected ones in
    /// their original round, and keep tool results in place. Empty means no
    /// collector ran (the non-agentic path), so assembly appends output verbatim.
    pub collected_rounds: Vec<CollectedRound>,

    /// `(accumulated_output index, persisted_messages index)` for each output item
    /// a collector persisted. This is the authoritative "already stored" signal.
    pub collected_output_provenance: Vec<(usize, usize)>,

    /// Aggregate wire bytes `openai_stream_events` has charged against its
    /// accumulation budget across every IRR round of this request.
    ///
    /// Request-wide (not per-round) because the memory it bounds —
    /// [`Self::accumulated_output`], [`Self::emitted_output_items`], and the
    /// terminal snapshot — persists across rounds: resetting the counter each
    /// round would let a multi-round stream accumulate unbounded state while no
    /// single round trips the cap. Monotonically non-decreasing, so once the
    /// budget is exceeded the stream stays failed closed. A fixed `usize`, so it
    /// contributes nothing meaningful to `max_state_bytes`.
    pub stream_accumulated_bytes: usize,

    /// Client-visible lifecycle progress of output items, keyed by item id.
    ///
    /// Tracked across IRR rounds so `stream_events` can synthesize incremental
    /// events for locally generated tool items (MCP calls and approvals, or web
    /// searches absent from the upstream stream): each milestone (`added`, the
    /// progress/outcome lifecycle, the last delivered content) exactly once,
    /// without duplicating an `output_item.added` the model already streamed,
    /// yet still re-emitting the outcome when the same item changes locally
    /// (e.g. a model `web_search_call` placeholder later completed under the
    /// same id, or gaining `action.sources` after local execution).
    pub emitted_output_items: HashMap<String, EmittedItem>,

    /// Last local SSE synthesis snapshot admitted for each absolute output index.
    /// Rechecking the same pending item at chunk and round finalization must not
    /// charge it twice; a changed item gets a fresh reservation before re-emission.
    pub stream_synthesis_reserved: HashMap<usize, u64>,

    /// Item ids of local tool calls a dispatch filter actually executed this
    /// request (execution provenance), keyed by the output item's `id`.
    ///
    /// `stream_events` synthesizes the client-visible progress/outcome lifecycle
    /// only for items recorded here, never for every tool-typed item that reaches
    /// [`Self::accumulated_output`]. A non-dispatchable round that aborts on a
    /// parse error still copies the model's `web_search_call` placeholder into
    /// `accumulated_output` (via `agentic_loop::collect_streaming_output_items`),
    /// so keying synthesis on item type alone would fabricate an
    /// `in_progress`/`searching`/`done` lifecycle for a search that never ran.
    /// `mcp_connector` records both the approval-request and result item ids;
    /// `web_search` records the id it replaces with executed results.
    pub locally_executed_output_items: HashSet<String>,

    /// Absolute `output_index` values into `accumulated_output` (+ origin) for the
    /// items `openai_file_search_dispatch` reconciled this round on the streaming
    /// path. Drained exactly once by `stream_events` at finalize (§4.2). Index + a
    /// 1-byte tag (no owned `Value`) so it needs no separate `continuation_state_fits` charge.
    pub pending_local_tool_synthesis: Vec<(usize, SynthesisKind)>,

    /// Provider `file_search_call` item ids whose terminal lifecycle
    /// `stream_events` already streamed live — a native hybrid whose terminal
    /// `output_item.done` passed through, cancelling EOS suppression (§6).
    /// The streaming reconcile reads this to skip re-queuing such a call for
    /// synthesis; a synthesized tail would emit a DUPLICATE terminal
    /// `output_item.done` (#313 P1). Recorded for ANY provider-terminal status
    /// (completed/failed/incomplete): the set membership — not the status — is
    /// authoritative. A callout-terminalized `incomplete` call is absent here
    /// (its live done was suppressed, never passed through) and still synthesizes.
    /// Keyed by item id (stable across the streamed done and the accumulated item).
    ///
    /// Lifecycle is one IRR round: `stream_events` records into it during the round's
    /// chunks, `file_search`'s EOS reconcile reads it, then `finalize_logical_stream`
    /// clears it (§6). The ids are stale after their round — they never re-match a later
    /// round's items — so clearing loses nothing and bounds the set. It is also charged
    /// against `max_state_bytes` in `continuation_state_fits` like every other
    /// request-scoped field (#313 P1 `DoS` bound).
    pub provider_streamed_terminal_ids: BTreeSet<String>,

    /// A terminal failure a request-phase dispatcher recorded for the parse owner
    /// to convert into the single client-facing rejection (buffered JSON before
    /// commitment, logical-stream SSE error after). `None` on the happy path.
    ///
    /// Keeping the terminal decision with `openai_agentic_loop` prevents a
    /// dispatcher from becoming a second terminal-response owner (see
    /// [`DispatchFailure`]).
    pub dispatch_failure: Option<DispatchFailure>,

    /// Whether a local-tool guardrail verdict rejected this round's tool results.
    ///
    /// The verdict runs after the dispatchers appended the results, so the
    /// terminal error path must not flush those same locally executed items to
    /// the client: emitting `mcp_call`/`web_search_call`/`file_search_call`
    /// output before the SSE error would leak the unscreened payload the
    /// guardrail rejected. Only the error frame may close the stream.
    pub suppress_local_tool_output: bool,

    /// A locally-detected security-context failure (e.g. a missing/invalid required per-user
    /// callout credential). Write-once via [`ResponsesState::record_security_failure`]; the
    /// agentic loop converts it into a terminal 401 BEFORE any generic [`Self::dispatch_failure`],
    /// so a security terminal always preempts a generic dispatch terminal.
    pub security_failure: Option<DispatchFailure>,
}

/// Which client-visible lifecycle milestones a locally generated output item has
/// already reached the client, so `stream_events` synthesizes each exactly once
/// yet re-emits the outcome when the item's content later changes.
///
/// The model backend streams at most `output_item.added`/`output_item.done` for
/// these items and often never the tool-specific progress events
/// (`*.in_progress`, `*.searching`, `*.completed`, `*.failed`), so tracking each
/// milestone separately from content lets the proxy fill in the missing progress
/// lifecycle even when local execution leaves the item's content byte-identical
/// to the model's placeholder.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct EmittedItem {
    /// `output_item.added` reached the client (model passthrough or synthesis).
    pub added: bool,
    /// The finalizing `output_item.done` envelope reached the client for this item
    /// (model passthrough that survived the premature-`done` check, or synthesis).
    ///
    /// Tracked separately from [`Self::added`] and the phase set: a backend may
    /// stream every tool-specific phase in-band yet be cut off before the `done`
    /// envelope, so a resumed round must still finalize the item with exactly one
    /// `done`. Conversely, once the envelope has been delivered it is re-emitted
    /// only when the item's content changes, never merely because a phase was
    /// synthesized.
    pub done_delivered: bool,
    /// The individual tool-specific progress and outcome events that have reached
    /// the client for this item (e.g. `response.web_search_call.in_progress`,
    /// `response.mcp_call.completed`), keyed by their event type.
    ///
    /// Each phase is tracked independently — they are distinct API lifecycle
    /// events, not one combined milestone. An entry is added only by observing an
    /// actual progress event (model passthrough) or by synthesizing one; never by
    /// `output_item.added`/`output_item.done` alone, which announce the item and
    /// carry its content but are no proof that any progress event was delivered.
    /// Tracking each phase separately lets the proxy fill in exactly the events a
    /// partial in-band lifecycle (e.g. `in_progress` then `done`) still owes,
    /// without duplicating the ones the model already streamed.
    pub streamed_phases: BTreeSet<String>,
    /// Fixed-size digest of the item content last delivered to the client,
    /// compared across rounds to re-emit the `output_item.done` envelope when the
    /// same item changes locally (e.g. gains `action.sources`).
    ///
    /// A digest rather than the full serialized item so retained state stays
    /// bounded: local tool payloads already live in `accumulated_output`, and an
    /// IRR response can reach tens of MiB across rounds, so keeping a second full
    /// copy per item here would be payload-scale memory amplification.
    pub content_digest: u64,
}

/// Boundaries of one agentic round an output collector processed, in both the
/// `accumulated_output` and `persisted_messages` coordinate spaces.
///
/// Recorded for every round the collector saw — including a round that persisted
/// no items — so storage assembly can tell an all-`message` round apart from a
/// round that was never collected. `persisted_end` is the length of
/// `persisted_messages` at the moment collection finished, captured BEFORE
/// dispatch appends this round's tool results, so the window names exactly the
/// round's own output items and reinserted messages land ahead of their results.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct CollectedRound {
    /// Start index of the round's items in `accumulated_output`.
    pub output_start: usize,
    /// End (exclusive) index of the round's items in `accumulated_output`.
    pub output_end: usize,
    /// Start index of the round's window in `persisted_messages`.
    pub persisted_start: usize,
    /// End (exclusive) index of the round's window in `persisted_messages`,
    /// captured before dispatch appends tool results.
    pub persisted_end: usize,
}

/// Internally resolved MCP connector waiting for deferred discovery.
///
/// The deferred `tools/list` callout is issued later by `openai_mcp_connector`,
/// so its private/loopback posture is governed by that filter's bound outbound
/// pipeline (via the per-request `McpCallout`) rather than a field captured here.
#[derive(Clone)]
pub(crate) struct DeferredMcpConnector {
    /// Request `authorization` forwarded to the MCP endpoint.
    pub authorization: Option<String>,

    /// Original `allowed_tools` filter from the request entry.
    pub allowed_tools: Option<serde_json::Value>,

    /// Pipeline-local connector identifier from the request.
    pub connector_id: String,

    /// Request `headers` forwarded to the MCP endpoint.
    pub headers: Option<serde_json::Value>,

    /// Maximum size of the provider-visible body after deferred expansion.
    pub max_rewritten_body_bytes: usize,

    /// Maximum tools accepted from a single `tools/list` response.
    pub max_tools: usize,

    /// Request `require_approval` policy preserved for later dispatch.
    pub require_approval: Option<serde_json::Value>,

    /// Public server label used in function-name encoding and dispatch.
    pub server_label: String,

    /// Configured MCP endpoint URL. Never written to backend requests,
    /// client-visible responses, logs, or persisted response state.
    #[cfg_attr(
        not(feature = "openai-mcp-tools"),
        expect(dead_code, reason = "only MCP dispatch dials deferred connectors")
    )]
    pub server_url: String,

    /// Per-server timeout for the deferred `tools/list` call.
    pub timeout: Duration,

    /// Operator tool policy stamped from connector configuration at resolve time.
    ///
    /// Deferred discovery runs inside `openai_mcp_connector`, which has no access
    /// to the resolver's connector configuration, so the policy is carried here —
    /// operator-owned and never derived from server, cached, or client data.
    #[cfg(feature = "openai-mcp-tools")]
    pub tool_policy: crate::mcp_core::admission::ConnectorToolPolicy,
}

/// Request-scoped slot policy bound to configured MCP connector state.
///
/// This contains slot identifiers only, never credential or assertion values.
#[cfg(feature = "openai-mcp-tools")]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct McpConnectorContextPolicy {
    /// Per-user bearer slot configured on the resolver.
    credential_slot: Option<String>,

    /// Opaque authorization-assertion slot configured on the resolver.
    authorization_slot: Option<String>,
}

#[cfg(feature = "openai-mcp-tools")]
impl McpConnectorContextPolicy {
    /// Snapshot a filter's configured connector-context slots.
    pub(crate) fn new(credential_slot: Option<&str>, authorization_slot: Option<&str>) -> Self {
        Self {
            credential_slot: credential_slot.map(str::to_owned),
            authorization_slot: authorization_slot.map(str::to_owned),
        }
    }
}

impl fmt::Debug for DeferredMcpConnector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeferredMcpConnector")
            .field("authorization", &self.authorization.as_ref().map(|_| "<redacted>"))
            .field("allowed_tools", &self.allowed_tools)
            .field("connector_id", &self.connector_id)
            .field("headers", &self.headers.as_ref().map(|_| "<redacted>"))
            .field("max_rewritten_body_bytes", &self.max_rewritten_body_bytes)
            .field("max_tools", &self.max_tools)
            .field("require_approval", &self.require_approval)
            .field("server_label", &self.server_label)
            .field("server_url", &"<redacted>")
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Whether the proxy can preserve the original request bytes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum RequestBodyRebuild {
    /// No provider-visible state has changed.
    #[default]
    PreserveOriginal,

    /// Provider-visible state must be serialized before inference.
    Required,
}

impl Default for ResponsesState {
    #[expect(clippy::too_many_lines, reason = "exhaustive struct field initialization")]
    fn default() -> Self {
        Self {
            simple_budget: None,
            citation_files: HashMap::new(),
            streamed_file_citation_rewrites: HashSet::new(),
            stream_citation_budgets: super::stream_events::ProjectionBudgets::default(),
            restored_citation_file_ids: HashSet::new(),
            context_management: None,
            conversation: None,
            include: Vec::new(),
            logical_stream_response_id: None,
            logical_stream_sequence: 0,
            logical_stream_terminal_emitted: false,
            #[cfg(any(test, feature = "store", feature = "openai-agentic-loop"))]
            local_stream_terminal_emitted: false,
            current_round_output_start: None,
            history_rehydrated: false,
            input: MessageHistory::default(),
            current_input_start: 0,
            input_form: InputForm::default(),
            iteration: 0,
            deferred_mcp: Vec::new(),
            #[cfg(feature = "openai-mcp-tools")]
            mcp_connector_context_policy: McpConnectorContextPolicy::default(),
            #[cfg(feature = "openai-mcp-tools")]
            mcp_admission: crate::mcp_core::admission::McpAdmissionDecisions::default(),
            #[cfg(feature = "openai-mcp-tools")]
            mcp_operator_approval_floor: ApprovalFloor::None,
            max_tool_calls: None,
            #[cfg(any(
                feature = "openai-agentic-loop",
                all(test, feature = "openai-mcp-tools", feature = "store-sqlite")
            ))]
            mcp_approval_state: McpApprovalState::None,
            #[cfg(feature = "openai-mcp-tools")]
            mcp_execution_budget: None,
            deferred_tool_limit_completion: false,
            deferred_stream_done: false,
            mcp_tool_map: HashMap::new(),
            client_tool_lowering: HashMap::new(),
            client_tool_echo: None,
            messages: MessageHistory::default(),
            pending_local_tool_guardrail_start: None,
            provider_history_len: 0,
            provider_compaction_ids: HashSet::new(),
            parallel_tool_calls: true,
            persisted_messages: MessageHistory::default(),
            persistence_history_enabled: true,
            #[cfg(feature = "store")]
            pending_approvals: Vec::new(),
            store_persist_armed: false,
            previous_response_id_stream_restore_armed: false,
            previous_response_id: None,
            previous_tools: Vec::new(),
            previous_usage: None,
            original_tool_choice: None,
            response_created_at: None,
            response_id: None,
            request_body: serde_json::Value::Null,
            request_body_rebuild: RequestBodyRebuild::PreserveOriginal,
            response_object: serde_json::Value::Null,
            local_completion_response_template: serde_json::Value::Null,
            tool_calls: Vec::new(),
            #[cfg(feature = "openai-mcp-tools")]
            approved_tool_calls: Vec::new(),
            #[cfg(any(test, feature = "openai-agentic-loop", feature = "openai-mcp-tools"))]
            tool_search_calls: Vec::new(),
            web_search_calls: Vec::new(),
            web_search_calls_executed: 0,
            file_search_assignments: Vec::new(),
            tool_choice: serde_json::Value::String("auto".to_owned()),
            tools: Vec::new(),
            usage: serde_json::Value::Null,
            accumulated_output: Vec::new(),
            translated_reasoning_replay: Vec::new(),
            collected_rounds: Vec::new(),
            collected_output_provenance: Vec::new(),
            stream_accumulated_bytes: 0,
            emitted_output_items: HashMap::new(),
            stream_synthesis_reserved: HashMap::new(),
            locally_executed_output_items: HashSet::new(),
            pending_local_tool_synthesis: Vec::new(),
            provider_streamed_terminal_ids: BTreeSet::new(),
            dispatch_failure: None,
            suppress_local_tool_output: false,
            security_failure: None,
        }
    }
}

impl ResponsesState {
    /// Borrow current-round canonical output selected by a dispatcher queue.
    #[cfg(any(test, feature = "openai-agentic-loop", feature = "openai-mcp-tools"))]
    fn selected_output<'a>(
        &'a self,
        assignments: &'a [OutputAssignment],
        expected_type: &'static str,
    ) -> impl Iterator<Item = &'a serde_json::Value> {
        let round_start = self.current_round_output_start.unwrap_or(0);
        assignments
            .iter()
            .filter_map(move |assignment| assignment.resolve(&self.accumulated_output, round_start, expected_type))
    }

    /// Borrow function calls selected for dispatch, including resumed approvals.
    #[cfg(any(feature = "openai-agentic-loop", feature = "openai-mcp-tools"))]
    pub(crate) fn selected_tool_calls(&self) -> Vec<&serde_json::Value> {
        #[cfg(feature = "openai-mcp-tools")]
        let mut selected: Vec<_> = self.selected_output(&self.tool_calls, "function_call").collect();
        #[cfg(not(feature = "openai-mcp-tools"))]
        let selected: Vec<_> = self.selected_output(&self.tool_calls, "function_call").collect();
        #[cfg(feature = "openai-mcp-tools")]
        selected.extend(self.approved_tool_calls.iter());
        selected
    }

    /// Borrow hosted tool-search calls selected in the current round.
    #[cfg(any(test, feature = "openai-agentic-loop", feature = "openai-mcp-tools"))]
    pub(crate) fn selected_tool_search_calls(&self) -> Vec<&serde_json::Value> {
        self.selected_output(&self.tool_search_calls, "tool_search_call")
            .collect()
    }

    /// Borrow web-search calls selected in the current round.
    #[cfg(any(test, feature = "openai-agentic-loop"))]
    pub(crate) fn selected_web_search_calls(&self) -> Vec<&serde_json::Value> {
        self.selected_output(&self.web_search_calls, "web_search_call")
            .collect()
    }

    /// Borrow web-search calls with their absolute canonical output positions.
    pub(crate) fn selected_web_search_outputs(&self) -> Vec<(usize, &serde_json::Value)> {
        let round_start = self.current_round_output_start.unwrap_or(0);
        self.web_search_calls
            .iter()
            .filter_map(|assignment| {
                assignment
                    .resolve(&self.accumulated_output, round_start, "web_search_call")
                    .map(|item| (assignment.output_index, item))
            })
            .collect()
    }

    /// Install an owned output item and its compact selection in unit fixtures.
    #[cfg(test)]
    #[expect(
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::panic,
        clippy::too_many_lines,
        reason = "test fixture builder reconciles explicit and pre-existing output items"
    )]
    pub(crate) fn select_test_output(&mut self, kind: &str, items: Vec<serde_json::Value>) {
        for mut item in items {
            let existing_index = self.accumulated_output.iter().position(|existing| existing == &item);
            if item.get("type").and_then(serde_json::Value::as_str).is_none() {
                item.as_object_mut()
                    .expect("test output item")
                    .insert("type".to_owned(), serde_json::Value::String(kind.to_owned()));
                if let Some(index) = existing_index {
                    self.accumulated_output[index]
                        .as_object_mut()
                        .expect("test output item")
                        .insert("type".to_owned(), serde_json::Value::String(kind.to_owned()));
                }
            }
            if item.get("id").and_then(serde_json::Value::as_str).is_none() {
                let id = format!(
                    "test_output_{}",
                    existing_index.unwrap_or(self.accumulated_output.len())
                );
                item.as_object_mut()
                    .expect("test output item")
                    .insert("id".to_owned(), serde_json::Value::String(id.clone()));
                if let Some(index) = existing_index {
                    self.accumulated_output[index]
                        .as_object_mut()
                        .expect("test output item")
                        .insert("id".to_owned(), serde_json::Value::String(id));
                }
            }
            let output_index = existing_index
                .or_else(|| self.accumulated_output.iter().position(|existing| existing == &item))
                .unwrap_or_else(|| {
                    let index = self.accumulated_output.len();
                    self.accumulated_output.push(item.clone());
                    index
                });
            self.current_round_output_start = Some(
                self.current_round_output_start
                    .map_or(output_index, |start| start.min(output_index)),
            );
            let assignment = OutputAssignment::new(output_index, &item).expect("test output id");
            match kind {
                "function_call" => self.tool_calls.push(assignment),
                "web_search_call" => self.web_search_calls.push(assignment),
                "tool_search_call" => self.tool_search_calls.push(assignment),
                _ => panic!("unknown test output selection {kind}"),
            }
        }
    }

    /// Create initial state from a parsed request body.
    #[cfg(test)]
    pub(crate) fn from_request_body(body: serde_json::Value) -> Self {
        Self::from_request_body_with_persistence(body, true)
    }

    /// Create state using the request's persistence eligibility.
    ///
    /// `store` defaults to true under the Responses API contract. A conversation
    /// can still append its request input and completed response when `store` is
    /// false; that path does not consume this durable rehydration history.
    pub(crate) fn from_managed_request_body(body: serde_json::Value) -> Self {
        let capture_persistence = Self::request_captures_persistence_history(&body);
        Self::from_request_body_with_persistence(body, capture_persistence)
    }

    /// Whether the Responses request contract requires a durable rehydration
    /// history. Omitted or malformed `store` values conservatively retain it.
    pub(crate) fn request_captures_persistence_history(body: &serde_json::Value) -> bool {
        body.get("store").and_then(serde_json::Value::as_bool) != Some(false)
    }

    /// Create initial state with explicit persistence-history capture.
    #[expect(clippy::too_many_lines, reason = "exhaustive struct field initialization")]
    fn from_request_body_with_persistence(mut body: serde_json::Value, capture_persistence: bool) -> Self {
        // Move `input` out of the parsed parameters so it is decoded exactly once
        // (#1618). Supported shapes (null/string/object/array) normalize into
        // shared items and leave `request_body` with parameters only; an
        // unsupported scalar can neither be normalized nor reconstructed, so it
        // stays in the parameters for existing validators (e.g. Chat-completions
        // translation) to reject. Cloning `MessageHistory` shares each item's
        // `Arc` payload, so the immutable snapshot and persistence view never
        // deep-copy the input; only `messages` detaches an item on later mutation.
        // Input has a separate owner; removing it must not permute retained parameters.
        let input_form = InputForm::classify(body.get("input"));
        let messages = if input_is_normalizable(body.get("input")) {
            let value = body
                .as_object_mut()
                .and_then(|object| object.shift_remove("input"))
                .unwrap_or(serde_json::Value::Null);
            MessageHistory::from(normalize_input_owned(value))
        } else {
            MessageHistory::default()
        };
        let input = messages.clone();
        // The persistence-only handle vector is absent for store:false. Keep the
        // original input and backend history alive: tools, translation, streaming,
        // and conversation append-back still consume those request-scoped views.
        let persisted_messages = if capture_persistence {
            messages.clone()
        } else {
            MessageHistory::default()
        };
        let provider_compaction_ids = Self::provider_compaction_ids_from_messages(&messages);
        let tool_choice = request_tool_choice_or_auto(&body);
        let tools = extract_array_field(&body, "tools");
        Self {
            context_management: body.get("context_management").cloned(),
            conversation: body.get("conversation").cloned(),
            include: extract_string_array(&body, "include"),
            input,
            input_form,
            max_tool_calls: extract_u32(&body, "max_tool_calls"),
            messages,
            provider_history_len: 0,
            provider_compaction_ids,
            parallel_tool_calls: extract_bool_or(&body, "parallel_tool_calls", true),
            persisted_messages,
            persistence_history_enabled: capture_persistence,
            previous_response_id: extract_string(&body, "previous_response_id"),
            // `input` was removed above; `request_body` now holds parameters only.
            request_body: body,
            tool_choice,
            tools,
            accumulated_output: Vec::new(),
            pending_local_tool_synthesis: Vec::new(),
            ..Default::default()
        }
    }

    /// Record where the current-request input run starts in [`Self::messages`].
    ///
    /// Call after layout changes that prepend or replace history around the
    /// immutable `input` length (rehydrate, compaction). Do not call after the
    /// agentic loop appends tool results — those sit after the current input and
    /// must not move this boundary.
    ///
    /// Only the store-backed rehydrate path and compaction rewrite that layout;
    /// a plain `openai-responses` build keeps the default start of `0`.
    #[cfg(any(feature = "store", feature = "openai-compact"))]
    pub(crate) fn sync_current_input_start(&mut self) {
        self.current_input_start = self.messages.len().saturating_sub(self.input.len());
    }

    /// Identify opaque provider compaction items already present in a stateless
    /// input array. Locally generated summaries use the `compact_` ID prefix or
    /// carry the private provenance marker and must still be translated.
    #[expect(
        single_use_lifetimes,
        reason = "generic item borrow keeps the signature usable for both contiguous slices and shared history"
    )]
    pub(crate) fn provider_compaction_ids_from_messages<'a>(
        messages: impl IntoIterator<Item = &'a serde_json::Value>,
    ) -> HashSet<String> {
        messages
            .into_iter()
            .filter(|item| item.get("type").and_then(serde_json::Value::as_str) == Some("compaction"))
            .filter(|item| item.get(LOCAL_COMPACTION_MARKER).and_then(serde_json::Value::as_bool) != Some(true))
            .filter_map(|item| item.get("id").and_then(serde_json::Value::as_str))
            .filter(|id| !id.starts_with("compact_"))
            .map(ToOwned::to_owned)
            .collect()
    }

    /// Record the first security-context failure; later calls are ignored (first wins).
    pub(crate) fn record_security_failure(&mut self, failure: DispatchFailure) {
        if self.security_failure.is_none() {
            self.security_failure = Some(failure);
        }
    }

    /// Store request parameters, dropping any `input` member so the parameter
    /// object never duplicates the shared current input (#1618).
    ///
    /// Filters that rewrite the body (file/document resolution, MCP tool
    /// expansion) call this instead of assigning [`Self::request_body`] directly;
    /// the current input remains owned by [`Self::input`] / `input_form`.
    pub(crate) fn set_request_params(&mut self, mut params: serde_json::Value) {
        // Strip only a normalizable `input`; an unsupported scalar is left in place
        // (as in `from_request_body`) so existing validators still reject it (#1618).
        if input_is_normalizable(params.get("input"))
            && let Some(object) = params.as_object_mut()
        {
            object.shift_remove("input");
        }
        self.request_body = params;
    }

    /// Require the proxy to serialize provider-visible request state.
    pub(crate) fn mark_request_body_for_rebuild(&mut self) {
        self.request_body_rebuild = RequestBodyRebuild::Required;
    }

    /// Citation-file slots left for files this exchange retrieves.
    ///
    /// Counts only entries this exchange added, so files restored from a
    /// stored continuation never starve a fresh search of citation metadata.
    pub(crate) fn new_citation_file_slots(&self) -> usize {
        let fresh = self
            .citation_files
            .len()
            .saturating_sub(self.restored_citation_file_ids.len());
        MAX_CITATION_FILES.saturating_sub(fresh)
    }

    /// Restore a stored continuation's citation map without charging it
    /// against this exchange's new-file budget.
    #[cfg(feature = "store")]
    pub(crate) fn restore_citation_files(&mut self, restored: HashMap<String, String>) {
        for (file_id, filename) in restored {
            if !self.citation_files.contains_key(&file_id) {
                self.restored_citation_file_ids.insert(file_id.clone());
                self.citation_files.insert(file_id, filename);
            }
        }
    }

    /// Mark a suffix containing newly appended local tool results.
    ///
    /// Multiple dispatchers run before the guardrail filter, so retain the
    /// earliest start and evaluate their combined suffix once.
    pub(crate) fn mark_local_tool_results_from(&mut self, start: usize) {
        self.pending_local_tool_guardrail_start = Some(
            self.pending_local_tool_guardrail_start
                .map_or(start, |current| current.min(start)),
        );
    }

    /// Persist one collected output item to the durable history, recording the
    /// `(accumulated_output index, persisted_messages index)` provenance in
    /// lockstep so storage assembly can drop the later wholesale append of the
    /// same item without guessing by value.
    #[cfg(feature = "openai-agentic-loop")]
    pub(crate) fn persist_collected_output(&mut self, accumulated_index: usize, item: &serde_json::Value) {
        if !self.persistence_history_enabled {
            return;
        }
        self.collected_output_provenance
            .push((accumulated_index, self.persisted_messages.len()));
        self.persisted_messages.push(item.clone());
    }

    /// Arc-sharing variant of [`Self::persist_collected_output`]: record the same
    /// `(accumulated_output index, persisted_messages index)` provenance while
    /// sharing a single allocation with the replay projection instead of cloning
    /// the item into durable history.
    #[cfg(feature = "openai-agentic-loop")]
    pub(crate) fn persist_collected_output_shared(
        &mut self,
        accumulated_index: usize,
        item: std::sync::Arc<serde_json::Value>,
    ) {
        if !self.persistence_history_enabled {
            return;
        }
        self.collected_output_provenance
            .push((accumulated_index, self.persisted_messages.len()));
        self.persisted_messages.push_shared(item);
    }

    /// Record one agentic round's boundaries after a collector finished it, before
    /// dispatch appends any tool result. `persisted_start`/`output_start` are the
    /// lengths captured when the round began collecting.
    #[cfg(feature = "openai-agentic-loop")]
    pub(crate) fn record_collected_round(&mut self, output_start: usize, persisted_start: usize) {
        if !self.persistence_history_enabled {
            return;
        }
        self.collected_rounds.push(CollectedRound {
            output_start,
            output_end: self.accumulated_output.len(),
            persisted_start,
            persisted_end: self.persisted_messages.len(),
        });
    }

    /// Whether this exchange retains a durable history for a later store write.
    pub(crate) fn captures_persistence_history(&self) -> bool {
        self.persistence_history_enabled
    }

    /// Borrow the durable history only when the request can persist it.
    pub(crate) fn persisted_messages_mut(&mut self) -> Option<&mut MessageHistory> {
        self.persistence_history_enabled.then_some(&mut self.persisted_messages)
    }

    /// Append locally executed tool-result items to the working history and,
    /// when this exchange persists, to the durable history, then mark them for
    /// the local-tool guardrail.
    ///
    /// The items land after the round's collected output, so a
    /// `previous_response_id` continuation and a later compaction replay the
    /// same call/result prefix the next inference round received (#2036). Both
    /// histories share one immutable payload per item, so persistence adds no
    /// copy; later working-history edits detach through `MessageHistory`'s
    /// copy-on-write. A non-persisting exchange moves the items unchanged.
    pub(crate) fn append_local_tool_results(&mut self, items: impl IntoIterator<Item = serde_json::Value>) {
        let result_start = self.messages.len();
        if self.persistence_history_enabled {
            for item in items {
                let item = std::sync::Arc::new(item);
                self.messages.push_shared(std::sync::Arc::clone(&item));
                self.persisted_messages.push_shared(item);
            }
        } else {
            self.messages.extend(items);
        }
        self.mark_local_tool_results_from(result_start);
    }

    /// Append a persistence-only item when durable history capture is enabled.
    #[cfg(any(feature = "openai-mcp-tools", test))]
    pub(crate) fn push_persisted_message(&mut self, item: serde_json::Value) {
        if self.persistence_history_enabled {
            self.persisted_messages.push(item);
        }
    }

    /// Prepend stored history when this request will produce a durable record.
    #[cfg(feature = "store")]
    pub(crate) fn prepend_persisted_messages(&mut self, history: MessageHistory) {
        if self.persistence_history_enabled {
            self.persisted_messages.prepend_shared(history);
        }
    }

    /// Borrow the public output owned by [`Self::response_object`].
    pub(crate) fn output_items(&self) -> &[serde_json::Value] {
        self.response_object
            .get("output")
            .and_then(serde_json::Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    /// Mutably borrow public output, creating a valid array when absent.
    pub(crate) fn output_items_mut(&mut self) -> &mut Vec<serde_json::Value> {
        if !self.response_object.is_object() {
            self.response_object = serde_json::Value::Object(serde_json::Map::new());
        }
        let serde_json::Value::Object(response) = &mut self.response_object else {
            unreachable!("response_object was normalized to an object")
        };
        let output = response
            .entry("output".to_owned())
            .or_insert_with(|| serde_json::Value::Array(Vec::new()));
        if !output.is_array() {
            *output = serde_json::Value::Array(Vec::new());
        }
        let serde_json::Value::Array(items) = output else {
            unreachable!("output was normalized to an array")
        };
        items
    }

    /// Return whether provider-visible request state requires serialization.
    pub(crate) fn request_body_requires_rebuild(&self) -> bool {
        self.request_body_rebuild == RequestBodyRebuild::Required
    }

    /// Borrow the **outbound** request tools that downstream translation emits.
    ///
    /// [`Self::request_body`] is the single lowered-tool view:
    /// `openai_client_tool_compat` lowers rich client tools into
    /// `request_body["tools"]` **only**, leaving canonical [`Self::tools`] holding
    /// the original rich types for response-side restore. Provider-body consumers
    /// (`openai_responses_proxy`, `openai_responses_to_chat_completions`) must read the
    /// outbound tools through this accessor so they translate the lowered view, not
    /// the canonical rich tools that a function-only backend cannot accept.
    ///
    /// Returns `request_body["tools"]` when present as an array, else falls back to
    /// canonical [`Self::tools`]. A present-but-non-array override is not trusted.
    /// Compat must keep **not** writing canonical [`Self::tools`]; this accessor is
    /// the contract that keeps the lowered view single-sourced (no duplicate field,
    /// no clone).
    pub(crate) fn request_tools(&self) -> &[serde_json::Value] {
        self.request_body
            .get("tools")
            .and_then(serde_json::Value::as_array)
            .map_or(self.tools.as_slice(), Vec::as_slice)
    }

    /// Borrow the **outbound** request `tool_choice` downstream translation emits.
    ///
    /// Mirrors [`Self::request_tools`]: returns `request_body["tool_choice"]` when
    /// the key is present, else canonical [`Self::tool_choice`]. The check is on key
    /// presence, not value shape, so it preserves `auto` omission — it never
    /// synthesizes a choice the caller or `openai_agentic_loop` did not set.
    pub(crate) fn request_tool_choice(&self) -> &serde_json::Value {
        self.request_body.get("tool_choice").unwrap_or(&self.tool_choice)
    }

    /// Finalize the response into [`Self::response_object`] and serialize it to
    /// `body`.
    ///
    /// Moves the full multi-round [`Self::accumulated_output`] into
    /// `response_object["output"]` via `mem::take` (avoiding a clone per the
    /// data-ownership rule), stamps accumulated usage, applies bounded citation
    /// annotation, enforces the JSON size bound, and writes the serialized bytes
    /// back to `body`. Reflecting the merged output in `response_object` keeps
    /// state-based consumers (streaming reader, persistence) consistent with the
    /// body bytes, instead of leaving `response_object` holding only the last
    /// round's output.
    ///
    /// Citation annotation is invoked **unconditionally**: the citations-present
    /// gate lives inside [`annotate_response`], which is a strict no-op when
    /// [`Self::citation_files`] is empty, so web- and MCP-only flows perform no
    /// annotation and need no caller-side conditional.
    ///
    /// This is a **terminal** finalizer: it consumes `accumulated_output`, so it
    /// must run only on a loop-exit transition, never on a loop-back round (a
    /// loop-back round's serialized body is discarded by the router, so it is not
    /// written at all).
    ///
    /// # Errors
    ///
    /// Returns a [`FilterAction::Reject`] carrying an HTTP 502 error envelope on
    /// citation-annotation failure, JSON size overflow, or serialization
    /// failure, closing the prior fail-open serialization gap.
    #[cfg(any(test, feature = "openai-agentic-loop"))]
    #[expect(
        clippy::too_many_lines,
        reason = "terminal output ownership and citation admission share one finalization transaction"
    )]
    pub(crate) fn finalize_response_body(&mut self, body: &mut Option<Bytes>) -> Result<(), FilterAction> {
        if !self.response_object.is_object() {
            return Ok(());
        }
        if let Some(obj) = self.response_object.as_object_mut() {
            if !self.accumulated_output.is_empty() {
                obj.insert(
                    "output".to_owned(),
                    serde_json::Value::Array(std::mem::take(&mut self.accumulated_output)),
                );
            }
            if !self.usage.is_null() {
                obj.insert("usage".to_owned(), self.usage.clone());
            }
        }
        if let Some(budget) = self.simple_budget.as_mut() {
            let staging = super::file_search_dispatch::citations::annotation_staging_bytes(
                self.response_object
                    .get("output")
                    .and_then(serde_json::Value::as_array)
                    .map_or(&[][..], Vec::as_slice),
                &self.citation_files,
            )
            .map_err(|error| {
                tracing::warn!(%error, "failed to preflight final response citations");
                finalize_rejection("failed to preflight final response citations")
            })?;
            if !budget.reserve_additional_input(staging) {
                return Err(finalize_rejection(
                    "retained payload exceeded during citation annotation",
                ));
            }
        }
        annotate_response(&mut self.response_object, &self.citation_files).map_err(|error| {
            tracing::warn!(%error, "failed to annotate final response");
            finalize_rejection("failed to annotate final response")
        })?;
        bounded_json_size(&self.response_object, MAX_JSON_BODY_BYTES)
            .ok()
            .flatten()
            .ok_or_else(|| finalize_rejection("final response exceeds the JSON response byte limit"))?;
        let serialized = serde_json::to_vec(&self.response_object).map_err(|error| {
            tracing::warn!(%error, "failed to encode final response");
            finalize_rejection("failed to encode final response")
        })?;
        *body = Some(Bytes::from(serialized));
        Ok(())
    }

    /// Move the pending local-tool synthesis queue out, leaving it empty.
    pub fn drain_pending_local_tool_synthesis(&mut self) -> Vec<(usize, SynthesisKind)> {
        std::mem::take(&mut self.pending_local_tool_synthesis)
    }

    /// Move the file-search assignment queue out, leaving it empty.
    ///
    /// `openai_file_search_dispatch` drains this exactly once at request-body EOS
    /// so each assigned `file_search_call` is executed and reconciled a single
    /// time (drain-once), mirroring [`Self::drain_pending_local_tool_synthesis`].
    pub fn drain_file_search_assignments(&mut self) -> Vec<FileSearchAssignment> {
        std::mem::take(&mut self.file_search_assignments)
    }
}

/// Build the HTTP 502 rejection returned by [`ResponsesState::finalize_response_body`]
/// when the terminal response cannot be annotated, size-bounded, or serialized.
#[cfg(any(test, feature = "openai-agentic-loop"))]
fn finalize_rejection(message: &str) -> FilterAction {
    FilterAction::Reject(responses_error_rejection(502, "server_error", message))
}

/// Return budget admission decisions for one kind of current-round built-in call.
///
/// Dispatch filters run independently on request re-entry, but the response-wide
/// `max_tool_calls` limit applies in model output order. Replaying the immutable
/// current response here prevents pipeline order from letting a later web search
/// displace an earlier built-in call (or vice versa). MCP calls are exempt from
/// this budget (see [`is_builtin_tool_call`]), so they never appear as budget
/// consumers even when interleaved with the target calls in model output order.
pub(crate) fn current_round_tool_call_admissions<T: Borrow<serde_json::Value>>(
    state: &ResponsesState,
    target_calls: &[T],
) -> Vec<bool> {
    current_round_tool_call_admissions_by(state, target_calls.len(), |index| {
        target_calls.get(index).map(Borrow::borrow)
    })
}

/// Return budget admission decisions for file-search assignments in model order.
///
/// File-search dispatch uses absolute accumulator indices rather than cloned
/// output items. Replaying those indices against the current-round suffix keeps
/// its admission decisions identical to web search even when a streamed round
/// has already been drained out of `response_object.output`.
#[expect(
    clippy::too_many_lines,
    reason = "ordered cross-dispatch admission is clearer as one linear model-output scan"
)]
#[cfg(any(test, feature = "openai-agentic-loop"))]
pub(crate) fn current_round_file_search_admissions(
    state: &ResponsesState,
    assignments: &[FileSearchAssignment],
) -> Vec<bool> {
    let previous_calls = consumed_builtin_tool_calls_before_current_round(state);
    let mut remaining = state.max_tool_calls.map_or(usize::MAX, |limit| {
        usize::try_from(limit)
            .unwrap_or(usize::MAX)
            .saturating_sub(previous_calls)
    });
    let mut admissions = Vec::with_capacity(assignments.len());
    let mut assignment_index = 0;
    let round_start = state
        .current_round_output_start
        .unwrap_or(state.accumulated_output.len());

    for (offset, item) in state
        .accumulated_output
        .get(round_start..)
        .unwrap_or_default()
        .iter()
        .enumerate()
    {
        let consumes_budget = is_builtin_tool_call(item);
        let admitted = !consumes_budget || remaining > 0;
        if consumes_budget {
            remaining = remaining.saturating_sub(1);
        }
        let absolute_index = round_start.saturating_add(offset);
        if assignments.get(assignment_index).is_some_and(|assignment| {
            assignment.output_index == absolute_index
                && item.get("type").and_then(serde_json::Value::as_str) == Some("file_search_call")
                && item.get("id").and_then(serde_json::Value::as_str) == Some(assignment.item_id.as_str())
                && is_pending_file_search_call(item)
        }) {
            admissions.push(admitted);
            assignment_index = assignment_index.saturating_add(1);
        }
    }
    admissions
}

/// Replay model output order against an arbitrary borrowed target-call view.
fn current_round_tool_call_admissions_by<'a>(
    state: &ResponsesState,
    target_count: usize,
    target_call: impl Fn(usize) -> Option<&'a serde_json::Value>,
) -> Vec<bool> {
    let previous_calls = consumed_builtin_tool_calls_before_current_round(state);
    let mut remaining = state.max_tool_calls.map_or(usize::MAX, |limit| {
        usize::try_from(limit)
            .unwrap_or(usize::MAX)
            .saturating_sub(previous_calls)
    });
    let mut admissions = Vec::new();
    let mut target_index = 0;

    let round_start = state
        .current_round_output_start
        .unwrap_or(state.accumulated_output.len());
    for item in state.accumulated_output.get(round_start..).unwrap_or_default() {
        let consumes_budget = is_builtin_tool_call(item);
        let admitted = !consumes_budget || remaining > 0;
        if consumes_budget {
            remaining = remaining.saturating_sub(1);
        }
        if target_index < target_count && target_call(target_index) == Some(item) {
            admissions.push(admitted);
            target_index = target_index.saturating_add(1);
        }
    }
    admissions
}

/// Whether a queued hosted `tool_search_call` may still consume built-in budget.
///
/// Deferred connector discovery is the server-side execution of that search, so
/// it must not run `tools/list` or start another inference round after
/// `max_tool_calls` is exhausted. An omitted limit leaves discovery allowed.
/// When the current round's output is not yet replayable, remaining prior-round
/// budget is the admission signal.
#[cfg(any(test, feature = "openai-agentic-loop", feature = "openai-mcp-tools"))]
pub(crate) fn tool_search_discovery_is_within_budget(state: &ResponsesState) -> bool {
    let selected = state.selected_tool_search_calls();
    if selected.is_empty() {
        return false;
    }
    let Some(max) = state.max_tool_calls else {
        return true;
    };
    let remaining = usize::try_from(max)
        .unwrap_or(usize::MAX)
        .saturating_sub(consumed_builtin_tool_calls_before_current_round(state));
    if remaining == 0 {
        return false;
    }
    current_round_tool_call_admissions(state, &selected)
        .into_iter()
        .any(|admitted| admitted)
}

/// Whether an `input` value normalizes into message items, and is therefore moved
/// out of `request_body` at construction.
///
/// Unsupported scalars (number/bool) return `false`: they cannot be normalized or
/// reconstructed, so they stay in the parameter object for existing validators to
/// reject, preserving prior behavior (#1618).
fn input_is_normalizable(input: Option<&serde_json::Value>) -> bool {
    matches!(
        input,
        Some(
            serde_json::Value::Null
                | serde_json::Value::String(_)
                | serde_json::Value::Object(_)
                | serde_json::Value::Array(_)
        )
    )
}

/// Normalize an owned `input` value without cloning array or object items.
pub(crate) fn normalize_input_owned(input: serde_json::Value) -> Vec<serde_json::Value> {
    match input {
        serde_json::Value::Array(items) => items,
        serde_json::Value::Object(item) => vec![serde_json::Value::Object(item)],
        serde_json::Value::String(s) => {
            vec![serde_json::json!({
                "type": "message",
                "role": "user",
                "content": s
            })]
        },
        _ => Vec::new(),
    }
}

/// Resolve the request's `tool_choice`, defaulting to `"auto"` when absent or null.
fn request_tool_choice_or_auto(body: &serde_json::Value) -> serde_json::Value {
    body.get("tool_choice")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| serde_json::Value::String("auto".to_owned()))
}

/// Extract a JSON array field by name, defaulting to empty.
fn extract_array_field(body: &serde_json::Value, field: &str) -> Vec<serde_json::Value> {
    body.get(field)
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default()
}

/// Extract a string field by name.
fn extract_string(body: &serde_json::Value, field: &str) -> Option<String> {
    body.get(field)
        .and_then(serde_json::Value::as_str)
        .map(ToOwned::to_owned)
}

/// Extract an array of strings by name, defaulting to empty.
fn extract_string_array(body: &serde_json::Value, field: &str) -> Vec<String> {
    body.get(field)
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Extract a `u32` field by name, logging when a value is present
/// but not representable as `u32`.
fn extract_u32(body: &serde_json::Value, field: &str) -> Option<u32> {
    let raw = body.get(field)?;
    let result = raw.as_u64().and_then(|v| u32::try_from(v).ok());
    if result.is_none() {
        // Log only the JSON type: a non-numeric value here is client-supplied
        // body content and must not reach logs.
        tracing::debug!(
            field,
            json_type = crate::openai::translation::chat_completions::json_type_name(raw),
            "ignoring non-u32 value"
        );
    }
    result
}

/// Extract a bool field by name, returning a default if absent.
fn extract_bool_or(body: &serde_json::Value, field: &str, default: bool) -> bool {
    body.get(field).and_then(serde_json::Value::as_bool).unwrap_or(default)
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "tests"
)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn non_numeric_u32_field_logs_type_not_value() {
        let secret = "PRAXIS-SECRET-7f3a91";
        let body = json!({ "max_tool_calls": secret });

        let logs = crate::test_utils::capture_log_output(|| {
            assert_eq!(extract_u32(&body, "max_tool_calls"), None, "string is not a u32");
        });

        assert!(
            logs.contains("json_type=\"string\""),
            "JSON type should be logged: {logs}"
        );
        assert!(
            !logs.contains(secret),
            "client-supplied value must not reach logs: {logs}"
        );
    }

    #[test]
    fn from_request_body_extracts_string_input() {
        let body = json!({
            "model": "gpt-4o",
            "input": "Hello, world!"
        });
        let state = ResponsesState::from_request_body(body);
        assert_eq!(state.input.len(), 1, "string input should produce one item");
        assert_eq!(
            state.input[0]["role"], "user",
            "string input should default to user role"
        );
        assert_eq!(
            state.input[0]["type"], "message",
            "string input should produce a Responses message item"
        );
        assert_eq!(state.input[0]["content"], "Hello, world!");
    }

    #[test]
    fn from_request_body_extracts_array_input() {
        let body = json!({
            "model": "gpt-4o",
            "input": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "second"}
            ]
        });
        let state = ResponsesState::from_request_body(body);
        assert_eq!(state.input.len(), 2, "array input should preserve all items");
    }

    #[test]
    fn from_request_body_records_provider_compaction_ids_for_stateless_chaining() {
        let provider_item = json!({
            "type": "compaction",
            "id": "cmp_provider",
            "encrypted_content": "opaque"
        });
        let state = ResponsesState::from_request_body(json!({
            "model": "gpt-4o",
            "input": [provider_item, {
                "type": "compaction",
                "id": "compact_local",
                "encrypted_content": "local"
            }]
        }));

        assert!(
            state.provider_compaction_ids.contains("cmp_provider"),
            "provider compaction IDs should include opaque provider item IDs"
        );
        assert!(
            !state.provider_compaction_ids.contains("compact_local"),
            "provider compaction IDs should exclude locally generated compaction IDs"
        );
    }

    #[test]
    fn from_request_body_wraps_object_input_as_single_item() {
        let input = json!({
            "type": "message",
            "role": "developer",
            "content": "Be terse."
        });
        let state = ResponsesState::from_request_body(json!({
            "model": "gpt-4o",
            "input": input
        }));

        assert_eq!(state.input, vec![input]);
        assert_eq!(state.messages, state.input);
        assert_eq!(state.persisted_messages, state.input);
    }

    /// Two-item body shared by the input-ownership tests below.
    fn two_item_state() -> ResponsesState {
        ResponsesState::from_request_body(json!({
            "model": "gpt-4o",
            "input": [
                {"type": "message", "role": "user", "content": "first"},
                {"type": "message", "role": "user", "content": "second"}
            ]
        }))
    }

    #[test]
    fn from_request_body_shares_input_payloads_with_histories() {
        // The immutable input snapshot shares each item's Arc payload with both
        // the backend and persistence histories, so no item is deep-copied at
        // construction (#1618).
        let state = two_item_state();
        assert!(
            state.input.shares_item_with(0, &state.messages, 0),
            "shares item 0 with messages"
        );
        assert!(
            state.input.shares_item_with(1, &state.messages, 1),
            "shares item 1 with messages"
        );
        assert!(
            state.input.shares_item_with(0, &state.persisted_messages, 0),
            "shares item 0 with persisted_messages"
        );
    }

    #[test]
    fn store_false_keeps_working_input_and_conversation_append_back_data() {
        let input = json!([{"type": "message", "role": "user", "content": "hello"}]);
        let mut state = ResponsesState::from_managed_request_body(json!({
            "model": "gpt-4o",
            "store": false,
            "conversation": "conv_123",
            "input": input,
        }));

        assert!(!state.captures_persistence_history());
        assert!(state.persisted_messages.is_empty());
        assert_eq!(
            state.input, state.messages,
            "the backend working history remains available"
        );
        assert_eq!(state.conversation, Some(json!("conv_123")));
        assert_eq!(
            super::super::request_input::input_echo_value(&state),
            Some(input),
            "conversation append-back still has the original client input"
        );

        state.push_persisted_message(json!({"type": "private"}));
        assert!(
            state.persisted_messages.is_empty(),
            "disabled capture must stay disabled"
        );
    }

    #[test]
    fn messages_mutation_detaches_only_the_edited_input_item() {
        let mut state = two_item_state();
        state.messages[0]["content"] = json!("changed");
        assert!(
            !state.input.shares_item_with(0, &state.messages, 0),
            "the edited message detaches from the input snapshot"
        );
        assert_eq!(
            state.input[0]["content"], "first",
            "the input snapshot keeps the original payload"
        );
        assert!(
            state.input.shares_item_with(1, &state.messages, 1),
            "an untouched item stays shared after an unrelated edit"
        );
    }

    #[test]
    fn from_request_body_input_snapshot_shares_large_text_without_deep_copy() {
        // Prepare both representations outside the measured closures so only the
        // input-snapshot clone is measured, never the parse (#1618 step 2).
        let large = "x".repeat(200_000);
        let body = json!({"model": "gpt-4o", "input": large});
        let normalized = normalize_input_owned(body.get("input").cloned().unwrap_or(serde_json::Value::Null));
        let history = MessageHistory::from(normalized.clone());

        // Legacy ownership kept a second *deep* copy of the normalized input.
        let legacy = allocation_counter::measure(|| {
            std::hint::black_box(normalized.clone());
        });
        // The new snapshot clones only Arc handles.
        let shared = allocation_counter::measure(|| {
            std::hint::black_box(history.clone());
        });

        assert!(
            legacy.bytes_total >= 200_000,
            "legacy input snapshot deep-copies the 200 KiB text, allocated {} bytes",
            legacy.bytes_total
        );
        assert!(
            shared.bytes_total < legacy.bytes_total,
            "shared input snapshot must not deep-copy the text: shared={} bytes, legacy={} bytes",
            shared.bytes_total,
            legacy.bytes_total
        );
    }

    #[test]
    fn from_request_body_input_snapshot_shares_many_small_messages_without_deep_copy() {
        // Many small objects: the shape the issue calls out as amplifying most.
        let items: Vec<_> = (0..2_000)
            .map(|i| json!({"type": "message", "role": "user", "content": format!("m{i}")}))
            .collect();
        let body = json!({"model": "gpt-4o", "input": items});
        let normalized = normalize_input_owned(body.get("input").cloned().unwrap_or(serde_json::Value::Null));
        let history = MessageHistory::from(normalized.clone());

        let legacy = allocation_counter::measure(|| {
            std::hint::black_box(normalized.clone());
        });
        let shared = allocation_counter::measure(|| {
            std::hint::black_box(history.clone());
        });

        assert!(
            legacy.count_total >= 2_000,
            "legacy input snapshot allocates per item, made {} allocations",
            legacy.count_total
        );
        assert!(
            shared.bytes_total < legacy.bytes_total,
            "shared input snapshot must not deep-copy each item: shared={} bytes, legacy={} bytes",
            shared.bytes_total,
            legacy.bytes_total
        );
        assert!(
            shared.count_total < legacy.count_total,
            "shared input snapshot allocates far fewer times: shared={}, legacy={}",
            shared.count_total,
            legacy.count_total
        );
    }

    #[test]
    fn from_request_body_does_not_deep_copy_input_payload_through_init() {
        // Measure the whole initialization, not just the snapshot clone: moving
        // input out of the parsed body and sharing it across input, messages, and
        // persisted_messages must never deep-copy the payload (#1618). Init cost is
        // therefore independent of payload size, so a 200 KiB payload allocates no
        // more than a tiny one. Bodies are built outside the measured closures so
        // only the init work is attributed.
        let make_body =
            |payload: usize| json!({"model": "gpt-4o", "input": [{"role": "user", "content": "x".repeat(payload)}]});
        let small_body = make_body(32);
        let large_body = make_body(200_000);

        let small = allocation_counter::measure(|| {
            std::hint::black_box(ResponsesState::from_request_body(std::hint::black_box(small_body)));
        });
        let large = allocation_counter::measure(|| {
            std::hint::black_box(ResponsesState::from_request_body(std::hint::black_box(large_body)));
        });

        assert!(
            large.bytes_total < small.bytes_total + 50_000,
            "init must not deep-copy the 200 KiB payload across the three histories: small={} bytes, large={} bytes",
            small.bytes_total,
            large.bytes_total
        );
    }

    #[test]
    fn from_request_body_empty_input() {
        let body = json!({"model": "gpt-4o"});
        let state = ResponsesState::from_request_body(body);
        assert!(state.input.is_empty(), "missing input should produce empty input");
    }

    #[test]
    fn input_and_messages_start_identical() {
        let body = json!({
            "model": "gpt-4o",
            "input": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"}
            ]
        });
        let state = ResponsesState::from_request_body(body);
        assert_eq!(
            state.input, state.messages,
            "input and messages should be identical at construction"
        );
        assert_eq!(
            state.input, state.persisted_messages,
            "input and persisted_messages should be identical at construction"
        );
    }

    #[test]
    fn from_request_body_extracts_tools() {
        let body = json!({
            "model": "gpt-4o",
            "input": "test",
            "tools": [{"type": "function", "name": "get_weather"}]
        });
        let state = ResponsesState::from_request_body(body);
        assert_eq!(state.tools.len(), 1, "should extract one tool");
    }

    #[test]
    fn from_request_body_default_tool_choice() {
        let body = json!({"model": "gpt-4o", "input": "test"});
        let state = ResponsesState::from_request_body(body);
        assert_eq!(state.tool_choice, json!("auto"), "default tool_choice should be auto");
    }

    #[test]
    fn from_request_body_explicit_tool_choice() {
        let body = json!({
            "model": "gpt-4o",
            "input": "test",
            "tool_choice": "required"
        });
        let state = ResponsesState::from_request_body(body);
        assert_eq!(
            state.tool_choice,
            json!("required"),
            "should preserve explicit tool_choice"
        );
    }

    #[test]
    fn initial_state_has_zero_iteration() {
        let body = json!({"model": "gpt-4o", "input": "test"});
        let state = ResponsesState::from_request_body(body);
        assert_eq!(state.iteration, 0, "initial iteration should be 0");
    }

    #[test]
    fn initial_state_has_empty_tool_calls() {
        let body = json!({"model": "gpt-4o", "input": "test"});
        let state = ResponsesState::from_request_body(body);
        assert!(state.tool_calls.is_empty(), "initial tool_calls should be empty");
    }

    #[test]
    fn initial_state_has_null_usage() {
        let body = json!({"model": "gpt-4o", "input": "test"});
        let state = ResponsesState::from_request_body(body);
        assert!(state.usage.is_null(), "initial usage should be null");
    }

    #[test]
    fn request_body_retains_parameters_without_input() {
        let body = json!({"model": "gpt-4o", "input": "hello", "temperature": 0.7});
        let state = ResponsesState::from_request_body(body);
        assert_eq!(
            state.request_body,
            json!({"model": "gpt-4o", "temperature": 0.7}),
            "request_body keeps parameters only; input is moved out of the parse (#1618)"
        );
        assert!(
            state.request_body.get("input").is_none(),
            "input must not be duplicated inside request_body"
        );
        assert_eq!(state.input[0]["content"], "hello", "the input is owned by state.input");
    }

    #[test]
    fn extracting_input_preserves_parameter_member_order() {
        let body: serde_json::Value = serde_json::from_str(
            r#"{"model":"m","input":[{"role":"user","content":"hi"}],"metadata":{"z":"last","a":"first"},"store":false,"stream":false}"#,
        )
        .unwrap();
        let mut state = ResponsesState::from_request_body(body.clone());
        let expected = r#"{"model":"m","metadata":{"z":"last","a":"first"},"store":false,"stream":false}"#;
        assert_eq!(state.request_body.to_string(), expected);
        state.set_request_params(body);
        assert_eq!(state.request_body.to_string(), expected);
    }

    #[test]
    fn set_request_params_strips_normalizable_input_but_keeps_scalar() {
        let mut state = ResponsesState::default();
        state.set_request_params(json!({"model": "m", "input": [{"role": "user", "content": "hi"}]}));
        assert!(
            state.request_body.get("input").is_none(),
            "a normalizable input is stripped from the parameters"
        );

        let mut state = ResponsesState::default();
        state.set_request_params(json!({"model": "m", "input": 42}));
        assert_eq!(
            state.request_body.get("input"),
            Some(&json!(42)),
            "an unsupported scalar stays in the parameters so validators still reject it (#1618)"
        );
    }

    #[test]
    fn extracts_previous_response_id() {
        let body = json!({"model": "gpt-4o", "input": "test", "previous_response_id": "resp_abc123"});
        let state = ResponsesState::from_request_body(body);
        assert_eq!(state.previous_response_id.as_deref(), Some("resp_abc123"));
    }

    #[test]
    fn previous_response_id_defaults_to_none() {
        let body = json!({"model": "gpt-4o", "input": "test"});
        let state = ResponsesState::from_request_body(body);
        assert!(state.previous_response_id.is_none());
    }

    #[test]
    fn extracts_conversation_string() {
        let body = json!({"model": "gpt-4o", "input": "test", "conversation": "conv_xyz"});
        let state = ResponsesState::from_request_body(body);
        assert_eq!(state.conversation, Some(json!("conv_xyz")));
    }

    #[test]
    fn extracts_conversation_object() {
        let body = json!({"model": "gpt-4o", "input": "test", "conversation": {"id": "conv_xyz"}});
        let state = ResponsesState::from_request_body(body);
        assert_eq!(state.conversation, Some(json!({"id": "conv_xyz"})));
    }

    #[test]
    fn extracts_context_management() {
        let body = json!({
            "model": "gpt-4o",
            "input": "test",
            "context_management": {"type": "truncation", "max_tokens": 4096}
        });
        let state = ResponsesState::from_request_body(body);
        assert_eq!(
            state.context_management,
            Some(json!({"type": "truncation", "max_tokens": 4096}))
        );
    }

    #[test]
    fn extracts_include() {
        let body = json!({"model": "gpt-4o", "input": "test", "include": ["usage", "file_search_results"]});
        let state = ResponsesState::from_request_body(body);
        assert_eq!(state.include, vec!["usage", "file_search_results"]);
    }

    #[test]
    fn include_defaults_to_empty() {
        let body = json!({"model": "gpt-4o", "input": "test"});
        let state = ResponsesState::from_request_body(body);
        assert!(state.include.is_empty());
    }

    #[test]
    fn extracts_max_tool_calls() {
        let body = json!({"model": "gpt-4o", "input": "test", "max_tool_calls": 5});
        let state = ResponsesState::from_request_body(body);
        assert_eq!(state.max_tool_calls, Some(5));
    }

    #[test]
    fn max_tool_calls_defaults_to_none() {
        let body = json!({"model": "gpt-4o", "input": "test"});
        let state = ResponsesState::from_request_body(body);
        assert!(state.max_tool_calls.is_none());
    }

    #[test]
    fn mcp_calls_are_exempt_while_builtins_admit_in_output_order() {
        let mcp = json!({
            "type":"function_call", "call_id":"mcp_1",
            "name":"utilities__weather", "status":"completed"
        });
        let web_first = json!({"type":"web_search_call", "id":"ws_1", "status":"completed"});
        let web_second = json!({"type":"web_search_call", "id":"ws_2", "status":"completed"});
        let state = ResponsesState {
            max_tool_calls: Some(1),
            current_round_output_start: Some(0),
            accumulated_output: vec![mcp.clone(), web_first.clone(), web_second.clone()],
            response_object: json!({"output":[mcp.clone(), web_first.clone(), web_second.clone()]}),
            ..ResponsesState::default()
        };

        // The MCP call precedes both built-ins in model output order but is
        // exempt from `max_tool_calls`, so it never spends the single built-in
        // slot. The first web search claims that slot and the second is
        // rejected in order.
        assert_eq!(current_round_tool_call_admissions(&state, &[mcp]), vec![true]);
        assert_eq!(current_round_tool_call_admissions(&state, &[web_first]), vec![true]);
        assert_eq!(current_round_tool_call_admissions(&state, &[web_second]), vec![false]);
    }

    #[test]
    fn first_streamed_round_is_not_counted_as_prior_budget() {
        let web = json!({"type":"web_search_call", "id":"ws_first", "status":"in_progress"});
        let state = ResponsesState {
            max_tool_calls: Some(1),
            current_round_output_start: Some(0),
            accumulated_output: vec![web.clone()],
            response_object: json!({"output": []}),
            ..ResponsesState::default()
        };

        assert_eq!(
            consumed_builtin_tool_calls_before_current_round(&state),
            0,
            "the explicit zero boundary keeps the first streamed round current"
        );
        assert_eq!(
            current_round_tool_call_admissions(&state, &[web]),
            vec![true],
            "the first streamed web call must receive the available slot"
        );
    }

    #[test]
    fn file_and_web_calls_share_one_model_order_admission() {
        let file = json!({"type":"file_search_call", "id":"fs_first", "status":"searching"});
        let web = json!({"type":"web_search_call", "id":"ws_second", "status":"in_progress"});
        let assignment = FileSearchAssignment {
            output_index: 0,
            item_id: "fs_first".to_owned(),
            synthesis: SynthesisKind::Native,
        };
        let state = ResponsesState {
            max_tool_calls: Some(1),
            current_round_output_start: Some(0),
            accumulated_output: vec![file, web.clone()],
            response_object: json!({"output": []}),
            ..ResponsesState::default()
        };

        assert_eq!(
            current_round_file_search_admissions(&state, &[assignment]),
            vec![true],
            "the earlier file call must receive the only built-in slot"
        );
        assert_eq!(
            current_round_tool_call_admissions(&state, &[web]),
            vec![false],
            "the later web call must be rejected after the file call"
        );
    }

    #[test]
    fn incomplete_web_call_remains_charged_in_later_rounds() {
        let next = json!({"type":"web_search_call", "id":"ws_next", "status":"in_progress"});
        let state = ResponsesState {
            max_tool_calls: Some(1),
            current_round_output_start: Some(1),
            accumulated_output: vec![
                json!({"type":"web_search_call", "id":"ws_malformed", "status":"incomplete"}),
                next.clone(),
            ],
            response_object: json!({"output":[next.clone()]}),
            ..ResponsesState::default()
        };

        assert_eq!(consumed_builtin_tool_calls_before_current_round(&state), 1);
        assert_eq!(
            current_round_tool_call_admissions(&state, &[next]),
            vec![false],
            "an admitted call stays charged even when local execution was incomplete"
        );
    }

    #[test]
    fn tool_search_discovery_rejects_exhausted_budget() {
        let search = json!({"type": "tool_search_call", "id": "tsc_1", "status": "completed"});
        let mut exhausted = ResponsesState {
            max_tool_calls: Some(0),
            ..ResponsesState::default()
        };
        exhausted.select_test_output("tool_search_call", vec![search.clone()]);
        assert!(
            !tool_search_discovery_is_within_budget(&exhausted),
            "a zero remaining budget must not admit deferred tools/list"
        );

        let mut admitted = ResponsesState {
            max_tool_calls: Some(1),
            ..ResponsesState::default()
        };
        admitted.select_test_output("tool_search_call", vec![search]);
        assert!(
            tool_search_discovery_is_within_budget(&admitted),
            "the first admitted hosted search may still list deferred connectors"
        );
    }

    #[test]
    fn tool_search_discovery_follows_current_round_admission_order() {
        let search = json!({"type": "tool_search_call", "id": "tsc_1", "status": "completed"});
        let web = json!({"type": "web_search_call", "id": "ws_1", "status": "completed"});
        let mut displaced = ResponsesState {
            max_tool_calls: Some(1),
            accumulated_output: vec![web.clone(), search.clone()],
            response_object: json!({"output": [web, search.clone()]}),
            ..ResponsesState::default()
        };
        displaced.select_test_output("tool_search_call", vec![search]);
        assert!(
            !tool_search_discovery_is_within_budget(&displaced),
            "an earlier current-round built-in call consumes the shared cap first"
        );
    }

    #[test]
    fn current_provider_execution_does_not_double_charge_round_admission() {
        let web_first = json!({"type":"web_search_call", "id":"ws_current", "status":"completed"});
        let web_second = json!({"type":"web_search_call", "id":"ws_second", "status":"completed"});
        let state = ResponsesState {
            max_tool_calls: Some(2),
            current_round_output_start: Some(0),
            web_search_calls_executed: 1,
            accumulated_output: vec![web_first.clone(), web_second.clone()],
            response_object: json!({"output":[web_first, web_second.clone()]}),
            ..ResponsesState::default()
        };

        // The cumulative execution counter must not shrink the current-round
        // budget: both built-in web calls fit under `max_tool_calls` even
        // though one already ran this round.
        assert_eq!(
            current_round_tool_call_admissions(&state, &[web_second]),
            vec![true],
            "the execution counter must not charge a current web call before ordered admission"
        );
    }

    #[test]
    fn repeated_file_search_ids_count_as_separate_occurrences() {
        let first = json!({"type":"file_search_call", "id":"fs_reused", "status":"completed"});
        let second = json!({"type":"file_search_call", "id":"fs_reused", "status":"incomplete"});
        let state = ResponsesState {
            accumulated_output: vec![first.clone(), second.clone()],
            // Echoes in the current response owner must not add two more calls.
            response_object: json!({"output": [first, second]}),
            current_round_output_start: Some(2),
            ..ResponsesState::default()
        };

        assert_eq!(
            consumed_builtin_tool_calls_before_current_round(&state),
            2,
            "same-ID calls from separate rounds remain separate budget occurrences"
        );
    }

    #[test]
    fn current_round_budget_ignores_locally_appended_approval_items() {
        let web = json!({"type":"web_search_call", "id":"ws_1", "status":"completed"});
        let gated = json!({
            "type":"function_call", "call_id":"mcp_gated",
            "name":"utilities__gated", "status":"completed"
        });
        let ungated = json!({
            "type":"function_call", "call_id":"mcp_ungated",
            "name":"utilities__ungated", "status":"completed"
        });
        let state = ResponsesState {
            max_tool_calls: Some(1),
            current_round_output_start: Some(0),
            accumulated_output: vec![
                web.clone(),
                gated.clone(),
                ungated.clone(),
                json!({"type":"mcp_approval_request", "id":"mcp_gated"}),
            ],
            response_object: json!({"output":[web.clone(), gated, ungated]}),
            ..ResponsesState::default()
        };

        // Admission replays model output, so the locally appended approval item
        // and the exempt MCP siblings never spend the single built-in slot the
        // web search claims.
        assert_eq!(current_round_tool_call_admissions(&state, &[web]), vec![true]);
    }

    #[test]
    fn parallel_tool_calls_defaults_to_true() {
        let body = json!({"model": "gpt-4o", "input": "test"});
        let state = ResponsesState::from_request_body(body);
        assert!(state.parallel_tool_calls);
    }

    #[test]
    fn default_produces_expected_values() {
        let state = ResponsesState::default();
        assert!(state.context_management.is_none());
        assert!(state.conversation.is_none());
        assert_eq!(state.iteration, 0);
        assert!(state.max_tool_calls.is_none());
        assert!(state.client_tool_lowering.is_empty());
        assert!(
            !state.logical_stream_terminal_emitted,
            "logical stream terminal must start unemitted"
        );
        assert!(state.parallel_tool_calls);
        assert!(state.persisted_messages.is_empty());
        assert!(!state.store_persist_armed);
        assert!(state.previous_response_id.is_none());
        assert!(state.previous_usage.is_none());
        assert!(state.request_body.is_null());
        assert!(state.response_object.is_null());
        assert_eq!(state.web_search_calls_executed, 0);
        assert!(
            state.file_search_assignments.is_empty(),
            "file-search assignments must start empty"
        );
        assert_eq!(state.tool_choice, json!("auto"));
        assert!(state.usage.is_null());
    }

    #[test]
    fn default_produces_empty_collections() {
        let state = ResponsesState::default();
        assert!(state.include.is_empty());
        assert!(state.input.is_empty());
        assert!(state.mcp_tool_map.is_empty());
        assert!(state.messages.is_empty());
        assert!(state.output_items().is_empty());
        assert!(state.persisted_messages.is_empty());
        assert!(state.previous_tools.is_empty());
        assert!(state.tool_calls.is_empty());
        assert!(state.tool_search_calls.is_empty());
        assert!(state.deferred_mcp.is_empty());
        assert!(state.web_search_calls.is_empty());
        assert!(state.tools.is_empty());
        assert!(state.accumulated_output.is_empty());
        assert!(state.emitted_output_items.is_empty());
        assert!(state.locally_executed_output_items.is_empty());
        assert!(state.dispatch_failure.is_none(), "dispatch failure must start unset");
    }

    #[test]
    fn parallel_tool_calls_explicit_false() {
        let body = json!({"model": "gpt-4o", "input": "test", "parallel_tool_calls": false});
        let state = ResponsesState::from_request_body(body);
        assert!(!state.parallel_tool_calls);
    }

    #[test]
    fn response_object_is_the_single_output_owner() {
        let first = json!({"type": "message", "id": "msg_1"});
        let second = json!({"type": "reasoning", "id": "rs_1"});
        let mut state = ResponsesState {
            response_object: json!({"id": "resp_1", "output": [first.clone()]}),
            ..Default::default()
        };

        state.output_items_mut().push(second.clone());
        assert_eq!(state.output_items(), &[first.clone(), second.clone()]);
        assert_eq!(state.response_object["output"], json!([first, second]));
        assert_eq!(state.response_object["id"], "resp_1");
    }

    #[test]
    fn mutable_output_normalizes_missing_or_malformed_response_output() {
        let mut state = ResponsesState {
            response_object: json!({"id": "resp_1", "output": "invalid"}),
            ..Default::default()
        };

        state.output_items_mut().push(json!({"type": "message"}));

        assert_eq!(state.output_items().len(), 1);
        assert!(state.response_object["output"].is_array());
        assert_eq!(state.response_object["id"], "resp_1");
    }

    #[test]
    fn default_has_empty_mcp_tool_map() {
        let state = ResponsesState::default();
        assert!(state.mcp_tool_map.is_empty(), "default mcp_tool_map should be empty");
    }

    #[test]
    fn from_request_body_has_empty_mcp_tool_map() {
        let body = json!({"model": "gpt-4o", "input": "test"});
        let state = ResponsesState::from_request_body(body);
        assert!(state.mcp_tool_map.is_empty(), "initial mcp_tool_map should be empty");
    }

    #[test]
    fn drain_pending_local_tool_synthesis_moves_and_empties() {
        let mut state = ResponsesState::default();
        state.pending_local_tool_synthesis.push((3, SynthesisKind::Native));
        state.pending_local_tool_synthesis.push((7, SynthesisKind::Private));
        let drained = state.drain_pending_local_tool_synthesis();
        assert_eq!(drained, vec![(3, SynthesisKind::Native), (7, SynthesisKind::Private)]);
        assert!(
            state.pending_local_tool_synthesis.is_empty(),
            "drain must leave the queue empty (drain-once)"
        );
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "drain fixture compares both indexed assignments")]
    fn drain_file_search_assignments_moves_and_empties() {
        let mut state = ResponsesState::default();
        state.file_search_assignments.push(FileSearchAssignment {
            output_index: 2,
            item_id: "fs_2".to_owned(),
            synthesis: SynthesisKind::Private,
        });
        state.file_search_assignments.push(FileSearchAssignment {
            output_index: 5,
            item_id: "fs_5".to_owned(),
            synthesis: SynthesisKind::Native,
        });
        let drained = state.drain_file_search_assignments();
        assert_eq!(
            drained,
            vec![
                FileSearchAssignment {
                    output_index: 2,
                    item_id: "fs_2".to_owned(),
                    synthesis: SynthesisKind::Private,
                },
                FileSearchAssignment {
                    output_index: 5,
                    item_id: "fs_5".to_owned(),
                    synthesis: SynthesisKind::Native,
                },
            ]
        );
        assert!(
            state.file_search_assignments.is_empty(),
            "drain must leave the queue empty (drain-once)"
        );
    }

    #[test]
    fn builtin_tool_call_classifier_covers_shared_dispatch_budget_types() {
        for call_type in [
            "apply_patch_call",
            "code_interpreter_call",
            "computer_call",
            "custom_tool_call",
            "file_search_call",
            "image_generation_call",
            "local_shell_call",
            "multi_agent_call",
            "shell_call",
            "tool_search_call",
            "web_search_call",
        ] {
            assert!(
                is_builtin_tool_call(&json!({"type":call_type})),
                "{call_type} must consume the shared built-in tool-call budget"
            );
        }
        // MCP calls are exempt from the built-in `max_tool_calls` budget; the
        // OpenAI Responses API keeps MCP tools on their own per-round limit.
        for call_type in ["mcp_call", "mcp_approval_request", "mcp_list_tools"] {
            assert!(
                !is_builtin_tool_call(&json!({"type":call_type})),
                "{call_type} must not consume the built-in tool-call budget"
            );
        }
        assert!(!is_builtin_tool_call(&json!({"type":"function_call"})));
        assert!(!is_builtin_tool_call(&json!({"type":"message"})));
    }

    #[test]
    fn client_executed_tool_call_classifier_covers_result_owned_types() {
        for call_type in [
            "apply_patch_call",
            "computer_call",
            "custom_tool_call",
            "local_shell_call",
        ] {
            assert!(
                is_client_executed_tool_call(&json!({"type":call_type})),
                "{call_type} requires a client-supplied result"
            );
        }
        assert!(is_client_executed_tool_call(
            &json!({"type":"tool_search_call", "execution":"client"})
        ));
        assert!(!is_client_executed_tool_call(
            &json!({"type":"tool_search_call", "execution":"server"})
        ));
        assert!(is_client_executed_tool_call(
            &json!({"type":"shell_call", "environment":{"type":"local"}})
        ));
        assert!(!is_client_executed_tool_call(
            &json!({"type":"shell_call", "environment":{"type":"container_reference", "container_id":"cntr_1"}})
        ));
        assert!(!is_client_executed_tool_call(&json!({"type":"web_search_call"})));
    }

    #[test]
    fn finalize_response_body_moves_accumulated_output_into_response_object() {
        let mut state = ResponsesState {
            response_object: json!({"object": "response", "id": "resp_1", "output": [{"type": "reasoning"}]}),
            accumulated_output: vec![
                json!({"type": "message", "role": "assistant", "content": "hi"}),
                json!({"type": "function_call", "name": "f"}),
            ],
            ..ResponsesState::default()
        };
        let mut body = None;
        state.finalize_response_body(&mut body).expect("finalize succeeds");

        assert!(
            state.accumulated_output.is_empty(),
            "accumulated_output must be moved out, not cloned"
        );
        let output = state.response_object["output"].as_array().unwrap();
        assert_eq!(output.len(), 2, "the full accumulated output replaces the last round");
        assert_eq!(output[0]["content"], "hi");
        let body_json: serde_json::Value = serde_json::from_slice(&body.expect("body written")).unwrap();
        assert_eq!(
            body_json, state.response_object,
            "body must serialize the finalized object"
        );
        assert_eq!(body_json["id"], "resp_1", "prior response metadata is preserved");
    }

    #[test]
    fn finalize_response_body_preserves_output_when_accumulated_empty() {
        // Empty-output guard: an empty accumulator must not overwrite the
        // existing `response_object["output"]`.
        let mut state = ResponsesState {
            response_object: json!({"object": "response", "output": [{"type": "message", "content": "kept"}]}),
            accumulated_output: Vec::new(),
            ..ResponsesState::default()
        };
        let mut body = None;
        state.finalize_response_body(&mut body).expect("finalize succeeds");

        let output = state.response_object["output"].as_array().unwrap();
        assert_eq!(output.len(), 1, "empty accumulated_output must not overwrite output");
        assert_eq!(output[0]["content"], "kept");
        assert!(body.is_some(), "the response is still serialized to the body");
    }

    #[test]
    fn finalize_response_body_stamps_accumulated_usage() {
        let mut state = ResponsesState {
            response_object: json!({"object": "response", "output": []}),
            accumulated_output: vec![json!({"type": "message"})],
            usage: json!({"input_tokens": 3, "output_tokens": 5}),
            ..ResponsesState::default()
        };
        let mut body = None;
        state.finalize_response_body(&mut body).expect("finalize succeeds");
        assert_eq!(state.response_object["usage"]["output_tokens"], 5);
    }

    #[test]
    fn finalize_response_body_noop_when_response_object_absent() {
        let mut state = ResponsesState {
            response_object: serde_json::Value::Null,
            accumulated_output: vec![json!({"type": "message"})],
            ..ResponsesState::default()
        };
        let mut body = None;
        state.finalize_response_body(&mut body).expect("finalize succeeds");
        assert!(body.is_none(), "a null response_object leaves the body untouched");
        assert_eq!(
            state.accumulated_output.len(),
            1,
            "nothing is moved when there is nothing to finalize"
        );
    }

    #[cfg(feature = "store")]
    #[test]
    fn restored_citation_files_leave_new_file_slots_untouched() {
        let mut state = ResponsesState::default();
        state.restore_citation_files(
            (0..MAX_CITATION_FILES)
                .map(|index| (format!("file-{index}"), "old.txt".to_owned()))
                .collect(),
        );
        assert_eq!(state.citation_files.len(), MAX_CITATION_FILES);
        assert_eq!(
            state.new_citation_file_slots(),
            MAX_CITATION_FILES,
            "a full restored map must not starve this exchange's search"
        );

        state
            .citation_files
            .insert("file-fresh".to_owned(), "fresh.txt".to_owned());
        assert_eq!(state.new_citation_file_slots(), MAX_CITATION_FILES - 1);
    }

    #[test]
    fn finalize_response_body_skips_citation_annotation_without_citation_files() {
        // The web/MCP-only path registers no citation files, so unconditional
        // annotation is a strict no-op and any marker-like text survives verbatim.
        let text = "see [ref:file-1]";
        let mut state = ResponsesState {
            response_object: json!({"object": "response", "output": []}),
            accumulated_output: vec![json!({
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            })],
            ..ResponsesState::default()
        };
        assert!(
            state.citation_files.is_empty(),
            "the no-citation regression requires an empty citation map"
        );
        let mut body = None;
        state.finalize_response_body(&mut body).expect("finalize succeeds");

        let part = &state.response_object["output"][0]["content"][0];
        assert_eq!(part["text"], text, "marker text is untouched without citation files");
        assert!(part.get("annotations").is_none(), "no annotations are added");
    }

    #[test]
    fn finalize_response_body_fails_closed_when_annotation_exceeds_budget() {
        // More citation markers than the bounded rewriter admits (its private
        // `MAX_CITATION_MARKERS` is 4096) must surface as an HTTP 502 rather than
        // silently emitting an un-annotated body. The registered citation file
        // deliberately does not match the marker id, so the *marker* budget is the
        // binding constraint and each part only consumes one marker.
        const OVER_MARKER_BUDGET: usize = 5_000;
        let content: Vec<serde_json::Value> = (0..OVER_MARKER_BUDGET)
            .map(|_| json!({"type": "output_text", "text": "x <|file-a|>"}))
            .collect();
        let mut state = ResponsesState {
            response_object: json!({"object": "response", "output": []}),
            accumulated_output: vec![json!({
                "type": "message",
                "role": "assistant",
                "content": content,
            })],
            citation_files: HashMap::from([("file-known".to_owned(), "known.txt".to_owned())]),
            ..ResponsesState::default()
        };
        let mut body = None;
        let FilterAction::Reject(rejection) = state
            .finalize_response_body(&mut body)
            .expect_err("annotation-budget overflow must fail closed")
        else {
            panic!("finalize must reject, not continue");
        };
        assert_eq!(rejection.status, 502, "annotation failure returns a server error");
        assert!(body.is_none(), "no body is written on a finalize failure");
    }

    #[test]
    fn final_citation_staging_obeys_exact_retained_budget_boundary() {
        use crate::openai::responses::agentic_loop::budget::SimpleBudget;

        let output = vec![json!({
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "source <|file-known|>"}]
        })];
        let citation_files = HashMap::from([("file-known".to_owned(), "known.txt".to_owned())]);
        let staging = crate::openai::responses::file_search_dispatch::citations::annotation_staging_bytes(
            &output,
            &citation_files,
        )
        .expect("valid marker has a bounded staging charge");
        assert!(staging > 0);
        for (extra, succeeds) in [(0, true), (1, false)] {
            let mut budget = SimpleBudget::new(1_048_576, 0).expect("test budget admits request");
            let remaining = budget.remaining_bytes().expect("budget has headroom");
            assert!(budget.reserve_additional_input(remaining - staging + extra));
            let mut state = ResponsesState {
                response_object: json!({"object": "response", "output": []}),
                accumulated_output: output.clone(),
                citation_files: citation_files.clone(),
                simple_budget: Some(budget),
                ..ResponsesState::default()
            };
            let mut body = None;
            let result = state.finalize_response_body(&mut body);
            assert_eq!(result.is_ok(), succeeds);
            assert_eq!(body.is_some(), succeeds);
        }
    }

    #[test]
    fn finalize_response_body_fails_closed_when_output_exceeds_byte_limit() {
        // A finalized response larger than `MAX_JSON_BODY_BYTES` must fail closed
        // with an HTTP 502 instead of serializing an over-limit body. The oversized
        // text carries no citation markers and no citation files are registered, so
        // annotation is a no-op and the byte-limit guard is what rejects.
        let oversized = "x".repeat(MAX_JSON_BODY_BYTES + 1);
        let mut state = ResponsesState {
            response_object: json!({"object": "response", "output": []}),
            accumulated_output: vec![json!({
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": oversized}],
            })],
            ..ResponsesState::default()
        };
        let mut body = None;
        let FilterAction::Reject(rejection) = state
            .finalize_response_body(&mut body)
            .expect_err("over-limit response must fail closed")
        else {
            panic!("finalize must reject, not continue");
        };
        assert_eq!(rejection.status, 502, "size overflow returns a server error");
        assert!(body.is_none(), "no body is written on a finalize failure");
    }

    #[test]
    fn record_security_failure_is_write_once() {
        let mut state = ResponsesState::default();
        assert!(state.security_failure.is_none(), "security failure must start unset");

        state.record_security_failure(DispatchFailure {
            status: 401,
            code: "missing_callout_context",
            message: "first".to_owned(),
        });
        state.record_security_failure(DispatchFailure {
            status: 500,
            code: "other",
            message: "second".to_owned(),
        });

        let f = state.security_failure.as_ref().expect("recorded");
        assert_eq!(f.status, 401);
        assert_eq!(f.code, "missing_callout_context");
        assert_eq!(f.message, "first", "first failure wins (write-once)");
    }

    #[test]
    fn request_tools_returns_lowered_request_body_tools_over_canonical() {
        // `openai_client_tool_compat` lowers rich client tools into
        // `request_body["tools"]` only, leaving canonical `state.tools` rich. The
        // accessor must return the lowered outbound view so downstream translation
        // (`openai_responses_to_chat_completions`) sees valid `function` tools.
        let mut state = ResponsesState::from_request_body(json!({
            "model": "m",
            "tools": [{"type": "custom", "name": "apply_patch"}],
        }));
        assert_eq!(
            state.tools,
            vec![json!({"type": "custom", "name": "apply_patch"})],
            "canonical tools start as the rich client types",
        );
        // Simulate compat lowering: rewrite only the outbound request body.
        state.request_body["tools"] = json!([{"type": "function", "name": "apply_patch"}]);

        assert_eq!(
            state.request_tools(),
            &[json!({"type": "function", "name": "apply_patch"})],
            "accessor returns the lowered outbound tools, not canonical rich tools",
        );
        assert_eq!(
            state.tools,
            vec![json!({"type": "custom", "name": "apply_patch"})],
            "accessor is read-only: canonical tools remain rich",
        );
    }

    #[test]
    fn request_tools_falls_back_to_canonical_when_key_absent() {
        // No outbound override present: the accessor must return canonical tools so
        // non-compat pipelines are byte-identical.
        let mut state = ResponsesState::from_request_body(json!({"model": "m"}));
        state.tools = vec![json!({"type": "function", "name": "lookup"})];
        state
            .request_body
            .as_object_mut()
            .expect("request body is an object")
            .remove("tools");

        assert_eq!(
            state.request_tools(),
            &[json!({"type": "function", "name": "lookup"})],
            "accessor falls back to canonical tools when request_body has no tools key",
        );
    }

    #[test]
    fn request_tools_falls_back_to_canonical_when_non_array() {
        // A present-but-malformed override must not be trusted; fall back to canonical.
        let mut state = ResponsesState::from_request_body(json!({"model": "m"}));
        state.tools = vec![json!({"type": "function", "name": "lookup"})];
        state.request_body["tools"] = json!("not-an-array");

        assert_eq!(
            state.request_tools(),
            &[json!({"type": "function", "name": "lookup"})],
            "accessor falls back to canonical tools when request_body tools is not an array",
        );
    }

    #[test]
    fn request_tool_choice_returns_lowered_request_body_value_over_canonical() {
        // Compat may lower a rich `tool_choice` (e.g. an `allowed_tools` object) into
        // the outbound body; the accessor must surface the lowered value.
        let mut state = ResponsesState::from_request_body(json!({
            "model": "m",
            "tool_choice": {"type": "allowed_tools", "tools": [{"type": "custom", "name": "apply_patch"}]},
        }));
        state.request_body["tool_choice"] = json!("required");

        assert_eq!(
            state.request_tool_choice(),
            &json!("required"),
            "accessor returns the lowered outbound tool_choice",
        );
        assert_eq!(
            state.tool_choice,
            json!({"type": "allowed_tools", "tools": [{"type": "custom", "name": "apply_patch"}]}),
            "accessor is read-only: canonical tool_choice remains rich",
        );
    }

    #[test]
    fn request_tool_choice_falls_back_to_canonical_when_key_absent() {
        // Preserve `auto` omission: when the outbound body carries no explicit
        // tool_choice, the accessor must return the canonical value unchanged rather
        // than synthesizing one.
        let mut state = ResponsesState::from_request_body(json!({"model": "m"}));
        state.tool_choice = json!("none");
        state
            .request_body
            .as_object_mut()
            .expect("request body is an object")
            .remove("tool_choice");

        assert_eq!(
            state.request_tool_choice(),
            &json!("none"),
            "accessor falls back to canonical tool_choice when request_body has no key",
        );
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "linear resolve-rejection assertions")]
    fn output_assignment_resolves_only_the_unchanged_current_round_item() {
        let item = json!({"id": "fc_1", "type": "function_call", "name": "t", "call_id": "c1"});
        let assignment = OutputAssignment::new(1, &item).expect("assignment from an item carrying an id");

        let output = vec![json!({"id": "prev", "type": "function_call"}), item.clone()];
        assert_eq!(
            assignment.resolve(&output, 1, "function_call"),
            Some(&output[1]),
            "a current-round item with matching id and type resolves",
        );

        assert!(
            assignment.resolve(&output, 2, "function_call").is_none(),
            "an index before round_start must not resolve",
        );

        let rewritten = vec![
            json!({"id": "prev", "type": "function_call"}),
            json!({"id": "other", "type": "function_call"}),
        ];
        assert!(
            assignment.resolve(&rewritten, 1, "function_call").is_none(),
            "a displaced or rewritten id at the index must not resolve",
        );

        let retyped = vec![
            json!({"id": "prev", "type": "function_call"}),
            json!({"id": "fc_1", "type": "message"}),
        ];
        assert!(
            assignment.resolve(&retyped, 1, "function_call").is_none(),
            "a changed item type at the index must not resolve",
        );

        assert!(
            assignment.resolve(&output[..1], 0, "function_call").is_none(),
            "an out-of-bounds index must not resolve",
        );
    }
}
