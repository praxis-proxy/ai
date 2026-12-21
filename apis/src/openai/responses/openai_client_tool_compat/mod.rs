// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Compatibility adapter that lets a rich Codex-style Responses client talk to a
//! function-only Responses backend (#1131).
//!
//! Some Responses backends (for example `vLLM` at `POST /v1/responses`) accept only
//! `type: "function"` tool declarations and only emit `function_call` output
//! items. A Codex client, however, declares richer *client-owned* tools —
//! freeform `custom` tools, `namespace` groupings, a local `shell`, and a
//! client-executed `tool_search` — and expects the matching typed output items
//! back. This filter bridges the two **without** routing through
//! `/v1/chat/completions` and **without** ever executing a client-owned tool
//! inside Praxis.
//!
//! # Request phase — lowering
//!
//! On the outbound request the filter rewrites the client's rich tool
//! declarations into private `function` declarations the backend understands:
//!
//! - `custom` → a `function` whose single string `input` parameter carries the freeform payload; the model-visible
//!   description preserves the declared contract.
//! - `namespace` members (both `function` and `custom`) → flat `function` tools named
//!   `agentic_ns__{namespace}__{member}` (hashed when longer than 64 chars, or when a component embeds the `__`
//!   delimiter and the verbatim name would re-split ambiguously — Codex names an MCP namespace `mcp__{server}`); a
//!   `custom` member keeps the single string `input` contract, and the namespace's required model-visible description
//!   is folded into every member so the group context survives flattening.
//! - local `shell` → a `shell` `function` tool whose description folds in any declared `environment.skills` (name,
//!   description, path) so the model still sees the available local skills.
//! - client-executed `tool_search` → a fixed `tool_search` `function` tool.
//!
//! Matching `tool_choice` selectors and prior typed client-owned items already in
//! the conversation history are lowered the same way so a continuation turn stays
//! valid for a function-only backend. A lowered client tool call's *output* item
//! (for example a `custom_tool_call_output` or `shell_call_output`) becomes a
//! `function_call_output` that carries every representation-compatible field the
//! backend can consume — the correlating `call_id`, the produced `output`, and any
//! schema-valid `id`, `status`, and `caller` — so continuation metadata is not
//! silently dropped. Typed client-executed history items with no lossless function
//! shape (`apply_patch_call`/`apply_patch_call_output`,
//! `computer_call`/`computer_call_output`, and `local_shell_call`/
//! `local_shell_call_output`) instead fail closed with an actionable 400 naming
//! the item type, so an earlier turn's unsupported call can never reach a
//! function-only backend unchanged on a continuation.
//!
//! A client-executed `tool_search` that already ran in an earlier turn reports the
//! tools it discovered in a `tool_search_output.tools` array. On a **buffered**
//! continuation those discovered definitions are themselves lowered and hoisted
//! into the outbound `function` set (subject to the same name-collision and
//! tool-cap checks) so the function-only backend can actually call a tool the
//! search surfaced; a discovered tool that collides with an existing name, exceeds
//! the cap, or is itself an unsupported kind fails closed with HTTP 400. A
//! `tool_search_output` whose `status` is `completed`, absent, or null contributes
//! its tools (the field is optional and nullable in the input schema, and a
//! client-supplied continuation history commonly omits it); an explicitly
//! non-terminal or unrecognized status is treated as not-yet-authoritative and
//! contributes nothing. A discovered tool is being loaded now, so its
//! Responses-only `defer_loading` hint is consumed and it becomes callable: a
//! discovered `function` (top level or a `namespace` member) is sanitized to the
//! backend-callable fields (a restrictive `allowed_callers` or malformed
//! `output_schema` fails closed) and a discovered `custom` gains its single-string
//! `input` contract. Conversely, on the rich/discovered lowering path a tool the
//! client declared with `defer_loading: true` — a top-level `function` or `custom`,
//! or a `namespace` member of either kind — is withheld from the outbound set until
//! a search hoists it, so its deferred declaration never collides with its own
//! discovered copy (a request whose rich tools are *all* deferred forwards an empty
//! callable set, its originals echoed back on the response). A request with no rich
//! client tool and no discovered tools instead takes the native passthrough path,
//! which forwards its `function` declarations — including any `defer_loading` hint a
//! function-only backend can honor or ignore — verbatim. The
//! same `(type, name)` redefined across searches with definitions that lower to
//! different backend declarations is ambiguous and fails closed with HTTP 400;
//! listings that differ only in a decorator lowering drops (for example
//! `defer_loading` or a `null` `output_schema`) reduce to one hoisted tool.
//!
//! The lowered names never leak to the client:
//! a per-request reverse map (`LoweredClientTool`) and a verbatim
//! `ClientToolEcho` snapshot of the original `tools`/`tool_choice` are recorded
//! in `ResponsesState` for the response phase.
//!
//! The filter fails closed with HTTP 400 **before any upstream request** on a
//! name collision, an unsupported custom format (a non-`text` constrained
//! `format`), an invalid lowered function name, a
//! `namespace` missing its required `name`/`description`/`tools` or whose member
//! is neither `function` nor `custom`, a local `shell` whose `environment.skills`
//! is `null` or not an array, declares more than the schema maximum of 200
//! entries, or contains a skill missing any of its required string
//! `name`/`description`/`path` fields, a hoisted namespace member or discovered
//! `function` that declares a restrictive `allowed_callers` or a malformed
//! (non-object, non-null) `output_schema`, or a `tool_choice` selector that names
//! an undeclared client tool or whose declared kind disagrees with the member it
//! selects. A rewrite that grows the outbound body past the configured
//! `max_rewritten_body_bytes` — including a history-only continuation whose escaped
//! inputs expand — fails closed with HTTP 413 before any upstream call.
//!
//! ## `local_shell` is not yet supported
//!
//! The legacy `local_shell` tool restores to a distinct `local_shell_call` output
//! shape this adapter does not yet reconstruct. A `local_shell` *declaration* (top
//! level or as a namespace member) fails closed with HTTP 400, and its typed
//! history items (`local_shell_call`/`local_shell_call_output`) are rejected the
//! same way so an earlier turn's unsupported call can never reach a function-only
//! backend unchanged on a continuation. Callers should declare the modern local
//! shell tool (`type: "shell"` with `environment.type: "local"`) instead. Full
//! `local_shell` lowering/restoration is a follow-up.
//!
//! # Response phase — restoration
//!
//! Running immediately before `openai_agentic_loop` on the buffered response, the
//! filter restores each returned `function_call` whose name is in the reverse map
//! back to its canonical typed item (`custom_tool_call`, a namespaced
//! `function_call`, a namespaced `custom_tool_call`, `shell_call`, or
//! `tool_search_call`) and restores
//! `response.tools`/`response.tool_choice` from the echo snapshot. It fails closed
//! with HTTP 502 **before emitting a successful terminal response** when a
//! `shell_call` or `tool_search_call` cannot be reconstructed losslessly
//! (malformed arguments, or a non-completed client tool call).
//!
//! # Streaming
//!
//! On the streaming Responses path (`stream: true`) the lowered client-tool calls
//! are restored **live in the SSE lifecycle** by the `openai_stream_events` logical
//! owner, not by this filter: this filter records the reverse lowering map and the
//! `tools`/`tool_choice` echo snapshot on the request, and `openai_stream_events`
//! re-types each lowered `function_call` as it streams (#1159).
//!
//! That hand-off requires `openai_stream_events` to be placed **before**
//! `openai_client_tool_compat` in the inference step: on the request it publishes a
//! marker arming streaming restoration, which this filter reads before lowering. If
//! a streaming request declares rich client tools (or carries `tool_search`-discovered
//! tools that would be hoisted) but no `openai_stream_events` owner is armed ahead of
//! it, the filter fails closed with **HTTP 500** — an operator misconfiguration —
//! **before any upstream call**, so a private lowered `function` name can never reach
//! an un-restored SSE stream. A streaming request that neither declares rich client
//! tools nor carries discovered tools stays a transparent passthrough.
//!
//! When the request declares no rich client tools and carries no discovered tools
//! the filter is a transparent passthrough, so native traffic is unchanged.

mod config;
pub(crate) mod custom_input;

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests;

use std::collections::{HashMap, HashSet};

use async_trait::async_trait;
use bytes::Bytes;
use praxis_filter::{
    BodyAccess, BodyMode, FilterAction, FilterError, HttpFilter, HttpFilterContext, parse_filter_config,
};
use serde_json::{Map, Value, json};
use tracing::debug;

use self::{
    config::{ClientToolCompatConfig, build_config},
    custom_input::{CustomInputFormat, CustomInputPatternEncoding},
};
use super::{
    agentic_loop::{AgenticBudgetPolicy, budget::output_charge},
    body_limits::reject_rewritten_body_too_large,
    bounded_json_size,
    error::responses_error_rejection,
    state::{ClientToolEcho, ClientToolRestore, LoweredClientTool, ResponsesState, is_client_executed_tool_call},
};
use crate::{
    RecordAiMetadata as _,
    json_body::{BoundedJsonBody, SerializedJson, serialize_json_body_within},
};

// -----------------------------------------------------------------------------
// Constants
// -----------------------------------------------------------------------------

/// Fixed private function name a local `shell` tool lowers to.
const SHELL_FUNCTION_NAME: &str = "shell";

/// Fixed private function name a client-executed `tool_search` tool lowers to.
const TOOL_SEARCH_NAME: &str = "tool_search";

/// Prefix applied to a flattened Codex namespace member function name.
const NAMESPACE_MEMBER_PREFIX: &str = "agentic_ns__";

/// Separator [`namespace_member_name`] uses to delimit the prefix, namespace, and
/// member components of a flattened wire name. A namespace or member name that
/// embeds it — or abuts it with a leading/trailing `_` — makes the verbatim
/// flattening ambiguous, so such a pair takes the hashed branch instead (see
/// [`verbatim_flattening_is_injective`]).
const NAMESPACE_NAME_DELIMITER: &str = "__";

/// Maximum length of a lowered, model-visible function name (OpenAI schema).
const MAX_FUNCTION_NAME_LEN: usize = 64;

/// Maximum number of `environment.skills` entries a local `shell` tool may
/// declare (`LocalEnvironmentParam.skills` `maxItems: 200`).
const MAX_LOCAL_SKILLS: usize = 200;

/// New declaration, reverse-map, echo, and outbound owners created by lowering.
const LOWERING_SOURCE_MULTIPLIER: usize = 32;
/// Fixed structural capacity for each independently lowered tool or history item.
const LOWERING_ITEM_RESERVE: usize = 2_048;
/// Parsed tool schemas can have many nodes relative to their wire size.
const LOWERING_NODE_RESERVE: usize = 8_192;
/// Nested tool arguments can contain another JSON tree inside an outer string.
const EMBEDDED_JSON_NODE_RESERVE: usize = 8_192;
/// Namespace and member names can be repeated in every restored output item.
const RESTORATION_NAME_MULTIPLIER: usize = 8;
/// Request-phase retained-payload rejection before rich-tool lowering allocates.
const LOWERING_BUDGET_MESSAGE: &str =
    "Client tool request processing exceeds a limit set by the platform administrator.";
/// Response-phase retained-payload rejection before buffered restore parses JSON.
const RESTORATION_BUDGET_MESSAGE: &str =
    "Client tool response processing exceeds a limit set by the platform administrator.";

/// Length of the `___{hash:016x}` suffix appended to a shortened or ambiguous
/// namespace name. The triple-underscore marker domain-separates the hashed shape
/// from every verbatim wire name (see [`namespace_member_name`]): `3 + 16 = 19`.
const HASHED_NAMESPACE_MEMBER_SUFFIX_LEN: usize = 19;

/// FNV-1a offset basis, matching the upstream stable name hash.
const FNV_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;

/// FNV-1a prime, matching the upstream stable name hash.
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Default freeform tool-search description when the client omits one.
const TOOL_SEARCH_DEFAULT_DESCRIPTION: &str = "Search the client tool catalog";

/// Default tool-search `query` parameter description.
const TOOL_SEARCH_DEFAULT_QUERY_DESCRIPTION: &str = "A concise description of the needed capabilities.";

/// Hosted-tool call NAMES a downstream filter silently re-routes by name, so a
/// client tool may not lower to any of them (see [`reject_reserved_hosted_tool_name`]).
/// A backend `function_call` named `file_search` is rewritten into a hosted
/// `file_search_call` (`agentic_loop` → `file_search_dispatch`); one named
/// `web_search` trips the Chat-Completions web-search collision reject and aliases
/// the proxy's synthesized web-search bridge. These mirror the un-centralized
/// sentinels in `translation/chat_completions.rs` and `file_search_dispatch`.
const RESERVED_HOSTED_TOOL_NAMES: [&str; 2] = ["file_search", "web_search"];

// -----------------------------------------------------------------------------
// ClientToolCompatFilter
// -----------------------------------------------------------------------------

/// Lowers rich client-owned tool declarations to private `function` tools for a
/// function-only Responses backend and restores the typed items on the way back.
///
/// # YAML
///
/// ```yaml
/// filter: openai_client_tool_compat
/// ```
///
/// # Full YAML
///
/// ```yaml
/// filter: openai_client_tool_compat
/// max_rewritten_body_bytes: 67108864
/// max_client_tools: 512
/// ```
///
/// Place the filter between `openai_agentic_loop` and the outbound serializer so
/// it lowers after history is prepared and before the outbound body is
/// serialized, and restores after the upstream body is captured and before the
/// agentic loop parses it. The outbound serializer is either:
///
/// - `openai_responses_proxy` for a native Responses backend — the proxy serializes its body from `state.request_body`,
///   which already holds the lowered tools; or
/// - `openai_responses_to_chat_completions` for a function-only **Chat Completions** backend (§ issue #1206) — r2c
///   reads the outbound tools through `ResponsesState::request_tools` / `request_tool_choice`, which return the lowered
///   `request_body` view, so the backend receives valid `function` declarations while canonical `state.tools` stays
///   rich for restore.
///
/// Two ordering invariants make the composition sound (praxis core performs no
/// dependency-graph reorder, so a config must honor them; both are test-locked):
///
/// - **After `openai_agentic_loop` on the request path** (so it restores *before* the loop parses on the response
///   path). `agentic_loop` rewrites a `function_call` named exactly `file_search` into a hosted `file_search_call` when
///   a hosted file-search tool is configured; restoring first keeps a client tool that lowered to a private `function`
///   name from being misclassified as a hosted call. `reject_reserved_hosted_tool_name` additionally reserves the
///   `file_search`/`web_search` bare names so isolation does not depend on this placement alone.
/// - **On the streaming path**, `openai_stream_events` must precede it so an SSE owner exists to restore the lowered
///   calls; without it the filter fails closed rather than stream private `function` shapes to the client.
pub struct ClientToolCompatFilter {
    /// Maximum size in bytes of a request or response body produced by lowering
    /// or restoration.
    max_rewritten_body_bytes: usize,

    /// Maximum number of client-owned tool declarations lowered per request.
    max_client_tools: usize,

    /// How the backend interprets a JSON-Schema `pattern`, deciding the encoding of
    /// the constraint emitted on a lowered grammar tool's `input`.
    custom_input_pattern_encoding: CustomInputPatternEncoding,
}

impl ClientToolCompatFilter {
    /// Build from parsed YAML config.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if the config is invalid.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: ClientToolCompatConfig = parse_filter_config("openai_client_tool_compat", config)?;
        let validated = build_config(cfg)?;
        Ok(Box::new(Self {
            max_rewritten_body_bytes: validated.max_rewritten_body_bytes,
            max_client_tools: validated.max_client_tools,
            custom_input_pattern_encoding: validated.custom_input_pattern_encoding,
        }))
    }

    /// Lower the request's rich client tools, `tool_choice`, and typed history to
    /// the private function shape a function-only backend accepts.
    ///
    /// Returns `Err` with a terminal rejection when lowering cannot proceed
    /// losslessly; the request body is left byte-identical so no upstream call is
    /// made with a partial rewrite.
    fn lower_request(
        &self,
        state: &mut ResponsesState,
        streaming: bool,
        stream_restoration_armed: bool,
    ) -> Result<(), FilterAction> {
        // A present `tools` that is neither an array nor `null` is structurally
        // malformed: this filter's whole contract treats `tools` as an array. Fail
        // closed uniformly here — before any lowering, discovery, or native
        // passthrough — rather than rejecting it only on the discovery path while
        // forwarding the identical malformed value on the passthrough path. An absent
        // or `null` `tools` is treated as "no tools" and left for the normal paths.
        if let Some(tools) = state.request_body.get("tools")
            && !tools.is_null()
            && !tools.is_array()
        {
            return Err(reject_bad_request("tools must be a JSON array"));
        }
        let has_rich = request_has_rich_client_tool(state);
        // Discovered tools are always collected (even for a streaming request) so
        // an ambiguous discovery — a conflicting redefinition of the same tool — is
        // caught before any upstream call rather than being silently ignored on the
        // streaming path.
        let discovered = collect_discovered_tools(&state.messages)?;
        // #1159: streaming restoration requires the openai_stream_events logical
        // owner to be present (it published the marker in on_request). Without it
        // there is no SSE owner to restore lowered calls, so fail closed rather than
        // stream private lowered `function` shapes to the client.
        if streaming && (has_rich || !discovered.is_empty()) && !stream_restoration_armed {
            return Err(reject_streaming_missing_owner());
        }
        if !has_rich && discovered.is_empty() {
            // Native passthrough: still lower any prior typed client-owned items
            // so a continuation turn stays valid for a function-only backend.
            return lower_history_only(state, self.max_rewritten_body_bytes);
        }

        self.lower_declared_and_discovered(state, &discovered)
    }

    /// Lower the declared rich client tools and hoist any discovered tools into the
    /// outbound `function` set, then commit. Restores the tools verbatim on any
    /// failure so no partially lowered state leaks to the backend.
    fn lower_declared_and_discovered(
        &self,
        state: &mut ResponsesState,
        discovered: &[Value],
    ) -> Result<(), FilterAction> {
        // Defense-in-depth idempotency invariant: if a prior lowering already
        // captured the canonical `tools`/`tool_choice` snapshot in `client_tool_echo`,
        // rebuild this lowering from that echo rather than from the request body. The
        // request body would by then carry the *lowered* private `function`
        // declarations, and lowering those as if they were a fresh client declaration
        // set would drop the rich tools' restoration recipes (a passthrough `function`
        // records none) and let `commit_lowering` overwrite the canonical echo with
        // the private lowered shapes, so the terminal response could no longer restore
        // the client's canonical tool contract (#1249). Lower the echoed originals
        // (plus the current discovered set) and keep the first echo unchanged (see
        // `commit_lowering`). Cloning the echoed originals is required — the echo must
        // survive as the immutable canonical snapshot.
        //
        // In the current runtime this branch is never reached with an echo already
        // set: after the first lowered round the persisted `ResponsesState` carries
        // the lowered request `tools` and its discovery-producing history is re-typed
        // away from the `tool_search` shapes, so an IRR continuation has neither a
        // rich tool nor a discovered tool and takes the history-only path instead. The
        // rebuild-from-echo keeps re-lowering idempotent regardless; #1249 is a
        // defense-in-depth guarantee, not a currently reachable failure.
        //
        // On the first lowered round the echo is absent, so take the tools straight
        // from the request body. `lower_request` already failed closed on a present,
        // non-null, non-array `tools`, so here `tools` is an array (the declared/rich
        // path) or absent / `null` (a discovery-only continuation, normalized by
        // `take_request_tools` to an empty array the discovered set is hoisted onto).
        let original_tools = match state.client_tool_echo.as_ref().map(|echo| echo.tools.clone()) {
            Some(canonical) => canonical,
            None => take_request_tools(state).unwrap_or_default(),
        };
        let mut lowering = Lowering::new(self.max_client_tools, self.custom_input_pattern_encoding);
        let (mut lowered_tools, lowered_any) = match lowering.lower_tools(&original_tools) {
            Ok(result) => result,
            Err(action) => {
                restore_tools(state, original_tools);
                return Err(action);
            },
        };
        if !lowered_any && discovered.is_empty() {
            return self.finish_without_lowered_or_discovered(state, lowering, original_tools, lowered_tools);
        }

        if let Err(action) = lowering.lower_discovered_tools(discovered, &mut lowered_tools) {
            restore_tools(state, original_tools);
            return Err(action);
        }

        commit_lowering(
            state,
            lowering,
            original_tools,
            lowered_tools,
            self.max_rewritten_body_bytes,
        )
    }

    /// Finish a request that lowered nothing rich and has nothing to hoist.
    ///
    /// When rich tools were deferred and withheld, commit the lowered set (the rich
    /// declarations removed) rather than restoring the originals: a withheld
    /// `custom`/`namespace` cannot be forwarded verbatim to a function-only backend,
    /// and the client's originals are still echoed back on the buffered response via
    /// `client_tool_echo`. Otherwise the `has_rich` scan over-matched but nothing was
    /// actually lowerable, so restore the tools verbatim and lower history only.
    fn finish_without_lowered_or_discovered(
        &self,
        state: &mut ResponsesState,
        lowering: Lowering,
        original_tools: Vec<Value>,
        lowered_tools: Vec<Value>,
    ) -> Result<(), FilterAction> {
        if lowering.withheld_any {
            return commit_lowering(
                state,
                lowering,
                original_tools,
                lowered_tools,
                self.max_rewritten_body_bytes,
            );
        }
        restore_tools(state, original_tools);
        lower_history_only(state, self.max_rewritten_body_bytes)
    }

    /// Restore lowered `function_call` items and echoed `tools`/`tool_choice` in a
    /// buffered response body.
    ///
    /// Returns `Ok(None)` when nothing needs rewriting (the body is not a buffered
    /// Responses object, or the request lowered nothing).
    fn restore_response(&self, state: &ResponsesState, bytes: &[u8]) -> Result<Option<SerializedJson>, FilterAction> {
        if state.client_tool_echo.is_none() {
            return Ok(None);
        }
        let Ok(mut response) = serde_json::from_slice::<Value>(bytes) else {
            // Streaming SSE or a non-JSON body: leave it for `openai_stream_events`.
            return Ok(None);
        };
        if response.get("object").and_then(Value::as_str) != Some("response") {
            return Ok(None);
        }

        if let Some(output) = response.get_mut("output").and_then(Value::as_array_mut) {
            for item in output.iter_mut() {
                restore_output_item(item, &state.client_tool_lowering)
                    .map_err(|failure| reject_lossy_restore(&failure))?;
            }
        }

        restore_snapshot_tools(&mut response, state.client_tool_echo.as_ref());

        match serialize_json_body_within(&response, self.max_rewritten_body_bytes)
            .map_err(|error| FilterAction::Reject(responses_error_rejection(502, "server_error", &error.to_string())))?
        {
            BoundedJsonBody::Fits(serialized) => Ok(Some(serialized)),
            BoundedJsonBody::TooLarge { actual } => {
                Err(reject_rewritten_body_too_large(actual, self.max_rewritten_body_bytes))
            },
        }
    }

    /// Ratchet the upstream response to a bounded `StreamBuffer` and strip the
    /// request's `Accept-Encoding` header so [`Self::restore_response`] sees a
    /// single, complete, uncompressed body.
    ///
    /// Both are armed only once lowering recorded a [`ClientToolEcho`]. Without
    /// buffering, a non-streaming response delivered in multiple chunks would let
    /// early chunks reach the client with lowered private function names un-restored
    /// (`restore_response` only rewrites the final end-of-stream chunk, and a
    /// partial chunk fails JSON parsing and passes through). Without the
    /// `Accept-Encoding` strip, a compressed body would likewise fail to parse and
    /// pass through with those names intact. The IRR clears `request_headers_to_remove`
    /// per inference iteration, so this re-strips the header on every continuation
    /// round that lowers. The buffer is bounded by the same rewrite cap
    /// `restore_response` enforces, failing closed rather than buffering an
    /// unbounded un-restored body.
    fn arm_restoration(&self, ctx: &mut HttpFilterContext<'_>) {
        if let Some(policy) = ctx.extensions.get::<AgenticBudgetPolicy>() {
            ctx.response_body_mode = BodyMode::StreamBuffer {
                max_bytes: Some(self.max_rewritten_body_bytes.min(policy.max_irr_response_bytes())),
            };
        } else {
            ctx.set_response_body_mode(BodyMode::StreamBuffer {
                max_bytes: Some(self.max_rewritten_body_bytes),
            });
        }
        ctx.request_headers_to_remove.push(http::header::ACCEPT_ENCODING);
    }
}

#[async_trait]
impl HttpFilter for ClientToolCompatFilter {
    fn name(&self) -> &'static str {
        "openai_client_tool_compat"
    }

    fn request_body_access(&self) -> BodyAccess {
        // Lowering mutates `ResponsesState`; the outbound body is serialized by
        // `openai_responses_proxy`. The raw request bytes are not needed here.
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        // The step already buffers for the proxy; only the end-of-stream signal
        // is required so lowering runs once on complete state.
        BodyMode::Stream
    }

    fn response_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn response_body_mode(&self) -> BodyMode {
        // Stream by default so a request that lowers nothing never pays to buffer
        // the response. When lowering records an echo, `on_request_body` ratchets
        // this up to a bounded `StreamBuffer` (see `arm_restoration`) so the whole
        // response is restored before any bytes reach the client. A streaming
        // response is never armed (an echo is only set on a buffered, non-streaming
        // request) and is handled by `openai_stream_events`.
        BodyMode::Stream
    }

    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        _body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }
        let streaming = request_is_streaming(ctx);
        let stream_restoration_armed = ctx
            .filter_metadata
            .get("responses.client_tool_stream_restoration")
            .is_some();
        let Some(state) = ctx.extensions.get_mut::<ResponsesState>() else {
            return Ok(FilterAction::Continue);
        };
        if !reserve_client_tool_lowering(state) {
            return Ok(FilterAction::Reject(responses_error_rejection(
                413,
                "invalid_request_error",
                LOWERING_BUDGET_MESSAGE,
            )));
        }
        if let Err(action) = self.lower_request(state, streaming, stream_restoration_armed) {
            return Ok(action);
        }
        // The `state` borrow above ends here. Re-read the echo flag before mutating
        // `ctx`: when lowering armed restoration, buffer the response and strip
        // `Accept-Encoding` so restoration sees a single, complete, uncompressed
        // body (see `arm_restoration`). On the streaming path, the stream owner
        // drives restoration, so the compat filter must not buffer.
        if !streaming && restoration_armed(ctx) {
            self.arm_restoration(ctx);
        }
        Ok(FilterAction::Continue)
    }

    async fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }
        let Some(bytes) = body.as_ref() else {
            return Ok(FilterAction::Continue);
        };
        let Some(state) = ctx.extensions.get_mut::<ResponsesState>() else {
            return Ok(FilterAction::Continue);
        };
        if !reserve_client_tool_restoration(state, bytes) {
            *body = None;
            ctx.record_ai_metadata("responses.skip_persist", "true");
            return Ok(FilterAction::Reject(responses_error_rejection(
                502,
                "server_error",
                RESTORATION_BUDGET_MESSAGE,
            )));
        }
        match self.restore_response(state, bytes) {
            Ok(Some(serialized)) => {
                serialized.commit(body, self.name(), "body");
                Ok(FilterAction::Continue)
            },
            Ok(None) => Ok(FilterAction::Continue),
            Err(action) => Ok(action),
        }
    }
}

// -----------------------------------------------------------------------------
// Request lowering
// -----------------------------------------------------------------------------

/// Reserve the declarations, typed history, reverse map, and canonical echo
/// before lowering creates any independently owned copy. The JSON counter
/// writes no payload and fails closed if a source exceeds the absolute cap.
#[expect(
    clippy::too_many_lines,
    reason = "the checked request-owner sum is one preflight transaction"
)]
fn reserve_client_tool_lowering(state: &mut ResponsesState) -> bool {
    if state.simple_budget.is_none() {
        return true;
    }
    let canonical_tools = state.client_tool_echo.as_ref().map_or_else(
        || state.request_body.get("tools").and_then(Value::as_array),
        |echo| Some(&echo.tools),
    );
    let has_rich = request_has_rich_client_tool(state);
    // Charge exactly the history entries `lower_history_items` rewrites: a plain
    // (non-namespaced, server-owned) `function_call`, or a container/server-owned
    // `shell_call`/`tool_search_call` and its output, is never lowered and so
    // creates no owned copy to reserve.
    let lowered_call_ids = client_executed_call_ids(state.messages.iter());
    let has_typed_history = state
        .messages
        .iter()
        .any(|item| history_item_is_lowered(item, &lowered_call_ids));
    if !has_rich && !has_typed_history {
        return true;
    }
    let charge = (|| {
        let tools = canonical_tools.map(Vec::as_slice).unwrap_or_default();
        let mut total = 0_usize;
        for tool in tools {
            total = total
                .checked_add(retained_value_charge(tool)?)?
                .checked_add(LOWERING_ITEM_RESERVE)?
                .checked_add(namespace_fanout_charge(tool)?)?;
        }
        for item in &state.messages {
            if history_item_is_lowered(item, &lowered_call_ids) {
                total = total
                    .checked_add(retained_value_charge(item)?)?
                    .checked_add(LOWERING_ITEM_RESERVE)?;
                if item.get("type").and_then(Value::as_str) == Some("tool_search_output") {
                    for tool in item.get("tools").and_then(Value::as_array).into_iter().flatten() {
                        total = total.checked_add(namespace_fanout_charge(tool)?)?;
                    }
                }
            }
        }
        if let Some(choice) = state.request_body.get("tool_choice") {
            total = total.checked_add(retained_value_charge(choice)?)?;
        }
        Some(total)
    })();
    charge.is_some_and(|charge| {
        state
            .simple_budget
            .as_mut()
            .is_some_and(|budget| budget.reserve_additional_input(charge))
    })
}

/// Bound copies of one already parsed source without serializing it into a buffer.
fn retained_value_charge(value: &Value) -> Option<usize> {
    let bytes = bounded_json_size(value, crate::json_body::MAX_JSON_BODY_BYTES)
        .ok()
        .flatten()?;
    bytes
        .checked_mul(LOWERING_SOURCE_MULTIPLIER)?
        .checked_add(value_node_count(value)?.checked_mul(LOWERING_NODE_RESERVE)?)
}

/// Count parsed JSON nodes and map keys without allocating an intermediate tree.
fn value_node_count(value: &Value) -> Option<usize> {
    match value {
        Value::Array(items) => items
            .iter()
            .try_fold(1_usize, |count, item| count.checked_add(value_node_count(item)?)),
        Value::Object(fields) => fields.iter().try_fold(1_usize, |count, (_, item)| {
            count.checked_add(1)?.checked_add(value_node_count(item)?)
        }),
        _ => Some(1),
    }
}

/// A namespace header is copied into each flattened member declaration.
fn namespace_fanout_charge(tool: &Value) -> Option<usize> {
    if tool.get("type").and_then(Value::as_str) != Some("namespace") {
        return Some(0);
    }
    let members = tool.get("tools").and_then(Value::as_array).map_or(0, Vec::len);
    let header = bounded_json_size(
        &(tool.get("name"), tool.get("description")),
        crate::json_body::MAX_JSON_BODY_BYTES,
    )
    .ok()
    .flatten()?;
    header.checked_mul(members)?.checked_mul(LOWERING_SOURCE_MULTIPLIER)
}

/// Identify the history entries [`lower_history_items`] rewrites into newly owned
/// lowered payloads, so the budget reserves exactly the copies lowering creates.
///
/// This is the single predicate both the lowering pass and its budget reservation
/// consult, so a charge can never be reserved for an item that is left untouched
/// (a plain `function_call`, or a container/server-owned `shell_call`/
/// `tool_search_call` and its output), nor skipped for one that is lowered.
fn history_item_is_lowered(item: &Value, lowered_call_ids: &HashSet<String>) -> bool {
    match item.get("type").and_then(Value::as_str) {
        Some("custom_tool_call" | "custom_tool_call_output") => true,
        Some("shell_call" | "tool_search_call") => is_client_executed_tool_call(item),
        Some("shell_call_output" | "tool_search_output") => output_call_was_lowered(item, lowered_call_ids),
        Some("function_call") => item
            .get("namespace")
            .and_then(Value::as_str)
            .is_some_and(|namespace| !namespace.is_empty()),
        _ => false,
    }
}

/// Buffering is already capped at the listener before this callback. Reserve
/// parsing and restored output copies before parsing the complete body.
#[expect(
    clippy::too_many_lines,
    reason = "the checked response-owner sum is one preflight transaction"
)]
fn reserve_client_tool_restoration(state: &mut ResponsesState, bytes: &[u8]) -> bool {
    let Some(echo) = state.client_tool_echo.as_ref() else {
        return true;
    };
    if state.simple_budget.is_none() {
        return true;
    }
    let charge = (|| {
        let echo_bytes = bounded_json_size(&echo.tools, crate::json_body::MAX_JSON_BODY_BYTES)
            .ok()
            .flatten()?
            .checked_add(
                bounded_json_size(&echo.tool_choice, crate::json_body::MAX_JSON_BODY_BYTES)
                    .ok()
                    .flatten()?,
            )?;
        let longest_name = state
            .client_tool_lowering
            .values()
            .try_fold(0_usize, |longest, lowered| {
                bounded_json_size(
                    &(&lowered.original_name, &lowered.namespace),
                    crate::json_body::MAX_JSON_BODY_BYTES,
                )
                .ok()
                .flatten()
                .map(|name_size| longest.max(name_size))
            })?;
        let object_count = bytes.iter().filter(|&&byte| byte == b'{').count();
        output_charge(bytes)?
            .checked_add(embedded_json_syntax_count(bytes)?.checked_mul(EMBEDDED_JSON_NODE_RESERVE)?)?
            .checked_add(
                object_count
                    .checked_mul(longest_name)?
                    .checked_mul(RESTORATION_NAME_MULTIPLIER)?,
            )?
            .checked_add(echo_bytes.checked_mul(8)?)?
            .checked_add(4_096)
    })();
    charge.is_some_and(|charge| {
        state
            .simple_budget
            .as_mut()
            .is_some_and(|budget| budget.reserve_additional_input(charge))
    })
}

/// Count punctuation inside outer JSON strings without allocating or decoding.
/// Escapes count too, since a `\u` sequence can hide JSON syntax in `arguments`.
fn embedded_json_syntax_count(bytes: &[u8]) -> Option<usize> {
    let mut in_string = false;
    let mut escaped = false;
    let mut count = 0_usize;
    for &byte in bytes {
        if !in_string {
            if byte == b'"' {
                in_string = true;
            }
        } else if escaped {
            escaped = false;
        } else if byte == b'\\' {
            count = count.checked_add(1)?;
            escaped = true;
        } else if byte == b'"' {
            in_string = false;
        } else if matches!(byte, b'{' | b'[' | b',' | b':') {
            count = count.checked_add(1)?;
        }
    }
    Some(count)
}

/// Restore an owned `tools` array back into the request body verbatim.
fn restore_tools(state: &mut ResponsesState, tools: Vec<Value>) {
    if let Some(obj) = state.request_body.as_object_mut() {
        obj.insert("tools".to_owned(), Value::Array(tools));
    }
}

/// Insert `field` under `key` in a JSON object value, ignoring non-objects.
fn insert_field(value: &mut Value, key: &str, field: Value) {
    if let Some(object) = value.as_object_mut() {
        object.insert(key.to_owned(), field);
    }
}

/// Take the request's `tools` array out of `state`, leaving no lowerable slot.
///
/// Returns `None` when `tools` is absent or is not an array, which the caller
/// treats as nothing to lower.
fn take_request_tools(state: &mut ResponsesState) -> Option<Vec<Value>> {
    let slot = state.request_body.get_mut("tools")?;
    if !slot.is_array() {
        // Leave a non-array `tools` untouched so the discovered-tool-only path does
        // not destroy a value it did not consume.
        return None;
    }
    match std::mem::take(slot) {
        Value::Array(tools) => Some(tools),
        _ => None,
    }
}

/// Apply a completed [`Lowering`] to the request body, lower any `tool_choice`
/// and typed history, and record the restoration state for the response phase.
///
/// On a `tool_choice` failure the original `tools` are restored verbatim so no
/// upstream call is made with a partial rewrite.
fn commit_lowering(
    state: &mut ResponsesState,
    lowering: Lowering,
    original_tools: Vec<Value>,
    lowered_tools: Vec<Value>,
    max_rewritten_body_bytes: usize,
) -> Result<(), FilterAction> {
    let parts = lowering.into_parts();
    let original_tool_choice = state.request_body.get("tool_choice").cloned().unwrap_or(Value::Null);
    let mut lowered_tool_choice = original_tool_choice.clone();
    if let Err(action) = lower_tool_choice(&mut lowered_tool_choice, &parts) {
        restore_tools(state, original_tools);
        return Err(action);
    }

    if let Some(obj) = state.request_body.as_object_mut() {
        obj.insert("tools".to_owned(), Value::Array(lowered_tools));
        if !original_tool_choice.is_null() {
            obj.insert("tool_choice".to_owned(), lowered_tool_choice);
        }
    }

    // Fail closed on an unsupported prior history item before committing, rolling
    // the request tools/tool_choice back so no partial rewrite is sent upstream.
    if let Err(action) = lower_history_items(&mut state.messages) {
        restore_request_tools_and_choice(state, original_tools, &original_tool_choice);
        return Err(action);
    }

    let original_tools = enforce_rewrite_cap(state, original_tools, &original_tool_choice, max_rewritten_body_bytes)?;

    debug!(
        lowered = parts.reverse.len(),
        "openai_client_tool_compat lowered client tools to private functions"
    );
    state.client_tool_lowering = parts.reverse;
    capture_canonical_echo(state, original_tools, original_tool_choice);
    state.mark_request_body_for_rebuild();
    Ok(())
}

/// Record the canonical `tools`/`tool_choice` snapshot exactly once, on the first
/// lowered round.
///
/// The capture-once guard is a defense-in-depth idempotency invariant: a repeat
/// lowering re-lowers from this same snapshot (see `lower_declared_and_discovered`),
/// so overwriting it with a later lowering's already-lowered `tools` and
/// `auto`-reset `tool_choice` would corrupt the client's canonical tool contract in
/// the terminal response (#1249). The reverse restoration map is rebuilt every round
/// instead, so it stays complete. In the current runtime the capturing path
/// (`commit_lowering`) runs at most once per request; the guard keeps the snapshot
/// correct regardless.
fn capture_canonical_echo(state: &mut ResponsesState, tools: Vec<Value>, tool_choice: Value) {
    if state.client_tool_echo.is_none() {
        state.client_tool_echo = Some(ClientToolEcho { tools, tool_choice });
    }
}

/// Enforce the operator-selected rewrite cap on the fully rebuilt outbound body.
///
/// The proxy's independent 64 MiB limit cannot honour a smaller configured cap,
/// and an expanded custom description can grow the request. On overflow or a
/// serialization failure, roll the request `tools`/`tool_choice` back to the
/// client's originals and fail closed before any upstream call so no partial
/// rewrite is sent. Returns `original_tools` on success so the caller can record
/// them in the echo snapshot.
fn enforce_rewrite_cap(
    state: &mut ResponsesState,
    original_tools: Vec<Value>,
    original_tool_choice: &Value,
    max_rewritten_body_bytes: usize,
) -> Result<Vec<Value>, FilterAction> {
    let outbound_len = match super::responses_proxy::serialized_outbound_body_len(state) {
        Ok(len) => len,
        Err(error) => {
            restore_request_tools_and_choice(state, original_tools, original_tool_choice);
            return Err(FilterAction::Reject(responses_error_rejection(
                500,
                "server_error",
                &format!("failed to measure rewritten request body: {error}"),
            )));
        },
    };
    if outbound_len > max_rewritten_body_bytes {
        restore_request_tools_and_choice(state, original_tools, original_tool_choice);
        return Err(reject_rewritten_body_too_large(outbound_len, max_rewritten_body_bytes));
    }
    Ok(original_tools)
}

/// Restore the request's `tools` and `tool_choice` to the client's originals,
/// used to roll back a rewrite that exceeded the configured body cap.
fn restore_request_tools_and_choice(state: &mut ResponsesState, tools: Vec<Value>, tool_choice: &Value) {
    if let Some(obj) = state.request_body.as_object_mut() {
        obj.insert("tools".to_owned(), Value::Array(tools));
        if tool_choice.is_null() {
            obj.remove("tool_choice");
        } else {
            obj.insert("tool_choice".to_owned(), tool_choice.clone());
        }
    }
}

/// Return the client's stream preference: the classifier metadata first, falling
/// back to the request body's `stream` flag.
fn request_is_streaming(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.filter_metadata.get("openai_responses_request.stream").map_or_else(
        || {
            ctx.extensions
                .get::<ResponsesState>()
                .and_then(|state| state.request_body.get("stream"))
                .and_then(Value::as_bool)
                .unwrap_or(false)
        },
        |value| value == "true",
    )
}

/// Return whether the request declares at least one rich client-owned tool.
fn request_has_rich_client_tool(state: &ResponsesState) -> bool {
    state
        .request_body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| tools.iter().any(is_rich_client_tool))
}

/// Whether lowering recorded a response-restoration echo for this request, i.e.
/// [`ClientToolCompatFilter::restore_response`] will rewrite the buffered response.
fn restoration_armed(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.extensions
        .get::<ResponsesState>()
        .is_some_and(|state| state.client_tool_echo.is_some())
}

/// Collect the `Tool` definitions a client-executed `tool_search` returned in
/// prior `tool_search_output` history items, deduplicated by `(type, name)` so a
/// tool re-listed across searches is hoisted once.
///
/// Only outputs correlated to a client-executed `tool_search_call` this turn
/// lowers are considered (the same gate used to lower the output itself), so a
/// server/container-owned search never contributes discovered tools.
///
/// Only a terminal `tool_search_output` contributes tools: `status` is optional
/// in `ToolSearchOutputItemParam` (`anyOf[FunctionCallItemStatus, null]`; only
/// `type` and `tools` are required), so a **missing or `null`** status is treated
/// as `completed` — a client-supplied continuation that omits the status still
/// carries an authoritative loaded-tool list. A well-formed non-terminal status
/// (`in_progress` still searching, `incomplete` with no authoritative list) has no
/// authoritative tool list yet, so its tools stay as history context rather than
/// being hoisted into the callable set. A **malformed** status — a non-string value
/// or an unknown string — fails closed with a 400 rather than silently dropping the
/// tools the client believes it loaded. See [`tool_search_output_is_hoistable`].
///
/// Dedup and conflict detection compare the *lowered* projection of each listing
/// (see [`discovered_conflict_repr`]), not the raw `Value`: two listings of the
/// same `(type, name)` that reduce to the same backend declaration are hoisted
/// once even when they differ only in a decorator lowering drops (for example one
/// carries `defer_loading: true` and the other omits it). Fails closed only when
/// the same `(type, name)` is redefined across searches with definitions that lower
/// to genuinely different backend declarations: the correct declaration is then
/// ambiguous, so lowering it silently could hoist the wrong contract onto the
/// backend.
fn collect_discovered_tools<'a>(
    messages: impl IntoIterator<Item = &'a Value> + Clone + 'a,
) -> Result<Vec<Value>, FilterAction> {
    let lowered_call_ids = client_executed_call_ids(messages.clone());
    let mut seen: HashMap<(String, String), Value> = HashMap::new();
    let mut discovered = Vec::new();
    for item in messages {
        if item.get("type").and_then(Value::as_str) != Some("tool_search_output") {
            continue;
        }
        if !output_call_was_lowered(item, &lowered_call_ids) {
            continue;
        }
        if !tool_search_output_is_hoistable(item)? {
            continue;
        }
        if let Some(tools) = item.get("tools").and_then(Value::as_array) {
            merge_discovered_tools(tools, &mut seen, &mut discovered)?;
        }
    }
    Ok(discovered)
}

/// Whether a `tool_search_output` history item's status permits hoisting its
/// discovered tools, failing closed on a status the schema does not define.
///
/// `status` is optional in `ToolSearchOutputItemParam` (`anyOf[FunctionCallItemStatus,
/// null]`), so a missing or `null` status is treated as `completed`: the item is
/// authoritative and its tools are hoisted (`Ok(true)`). A well-formed non-terminal
/// status — `in_progress` (still searching) or `incomplete` (no authoritative list
/// yet) — is a deliberate client signal that the list is not yet loaded, so its tools
/// stay as history context rather than being hoisted (`Ok(false)`).
///
/// A status outside the `FunctionCallItemStatus` domain — a non-string value, or an
/// unknown string — is malformed input the proxy cannot interpret. Silently treating
/// it as non-terminal would strip a capability the client believes it loaded, so it
/// **fails closed** with a 400 instead, mirroring [`restore_call_status`], which
/// already rejects the same malformed shapes on the authoritative call-restoration
/// path.
fn tool_search_output_is_hoistable(item: &Value) -> Result<bool, FilterAction> {
    match item.get("status") {
        None | Some(Value::Null) => Ok(true),
        Some(Value::String(status)) => match status.as_str() {
            "completed" => Ok(true),
            "in_progress" | "incomplete" => Ok(false),
            other => Err(reject_bad_request(&format!(
                "tool_search_output has an unrecognized status '{other}'; expected in_progress, completed, or incomplete"
            ))),
        },
        Some(_) => Err(reject_bad_request(
            "tool_search_output status must be a string (in_progress, completed, or incomplete)",
        )),
    }
}

/// Merge one completed `tool_search_output`'s discovered `tools` into the running
/// dedup map and hoist list. Deduplicates a `(type, name)` re-listed with an
/// identical lowered projection and fails closed on a genuine conflict; see
/// [`collect_discovered_tools`] for the full semantics.
fn merge_discovered_tools(
    tools: &[Value],
    seen: &mut HashMap<(String, String), Value>,
    discovered: &mut Vec<Value>,
) -> Result<(), FilterAction> {
    for tool in tools {
        let key = (
            tool.get("type").and_then(Value::as_str).unwrap_or_default().to_owned(),
            tool.get("name").and_then(Value::as_str).unwrap_or_default().to_owned(),
        );
        let repr = discovered_conflict_repr(tool);
        match seen.get(&key) {
            // A re-listing that lowers to the same backend declaration is hoisted once.
            Some(existing) if *existing == repr => {},
            Some(_) => return Err(reject_conflicting_discovery(&key.0, &key.1)),
            None => {
                seen.insert(key, repr);
                discovered.push(tool.clone());
            },
        }
    }
    Ok(())
}

/// The canonical identity of a `tool_search`-discovered tool for dedup and
/// conflict detection.
///
/// Two discovered listings of the same `(type, name)` describe the same tool when
/// they resolve to the same lowering *outcome* — the same backend declaration, or
/// the same fail-closed rejection. For a discovered `function` the identity keeps
/// the fields [`sanitize_backend_function`] copies verbatim (`name`, `description`,
/// `parameters`, `strict`, including a `null` value, since `null` and absent lower
/// differently) and drops the pure Responses-only decorator `defer_loading`, so two
/// listings that differ only in a dropped decorator or a `null`/absent optional
/// reduce to an identical `Value` and are deduplicated rather than falsely rejected.
///
/// It also preserves the fields that *gate* `sanitize_backend_function`'s
/// fail-closed checks — any non-`null` `allowed_callers` (restrictive callers are
/// rejected) and any non-`null` `output_schema` (a non-object schema is rejected) —
/// so a clean listing and a would-reject twin of the same `(type, name)` never
/// reduce to the same identity. Without this, dedup keeps whichever listing came
/// first, and a stricter/malformed twin arriving second would be silently dropped
/// instead of failing closed (the outcome would depend on listing order). A
/// `null`/absent `allowed_callers` and a `null`/absent `output_schema` lower to
/// omission, so they are dropped and a pure decorator difference still dedups.
///
/// Every other discovered kind (`custom`, `namespace`) is lowered by a dedicated
/// path, so its identity is built by [`nonfunction_conflict_identity`] to mirror that
/// lowering outcome — dropping the fields lowering consumes or ignores among accepted
/// values while preserving every reject-gating value, so a would-reject twin can
/// never dedup behind a clean one.
fn discovered_conflict_repr(tool: &Value) -> Value {
    if tool.get("type").and_then(Value::as_str) == Some("function") {
        return function_conflict_identity(tool);
    }
    nonfunction_conflict_identity(tool)
}

/// Build the conflict identity for a discovered `function` (a top-level discovered
/// function or a `namespace` function member — both are lowered by the same
/// [`sanitize_backend_function`]), so two listings that lower identically dedup and a
/// would-reject twin fails closed regardless of listing order.
///
/// The identity is the whitelist `sanitize_backend_function` copies verbatim
/// (`type`, `name`, `description`, `parameters`, `strict`) plus the reject-gating
/// `allowed_callers`/`output_schema` *only when non-`null`*: a `null`/absent value
/// lowers to omission (so it is dropped and a pure-decorator difference still dedups),
/// while a non-`null` value — a restrictive `allowed_callers`, or a malformed
/// non-object `output_schema` — is kept so a clean listing and a would-reject twin
/// never reduce to the same identity. Every field outside the whitelist (a pure
/// Responses-only `defer_loading` hint, or any unknown extra) is dropped exactly as
/// lowering drops it, so it never spuriously distinguishes two listings.
fn function_conflict_identity(tool: &Value) -> Value {
    let mut repr = Map::new();
    repr.insert("type".to_owned(), json!("function"));
    for field in ["name", "description", "parameters", "strict"] {
        if let Some(value) = tool.get(field) {
            repr.insert(field.to_owned(), value.clone());
        }
    }
    for field in ["allowed_callers", "output_schema"] {
        if let Some(value) = tool.get(field).filter(|value| !value.is_null()) {
            repr.insert(field.to_owned(), value.clone());
        }
    }
    Value::Object(repr)
}

/// Build the conflict identity for a discovered non-`function` tool (a `custom`,
/// `shell`, `tool_search`, or `namespace`), reflecting its lowering *outcome* so two
/// listings that lower identically dedup instead of falsely conflicting, while a
/// would-reject twin still fails closed regardless of listing order.
///
/// The top-level tool is normalized by [`normalize_conflict_identity_fields`]. Each
/// `namespace` member is reduced by its own lowering path: a `function` member uses
/// [`function_conflict_identity`] (it lowers through [`sanitize_backend_function`],
/// exactly like a top-level function), and any other member (a `custom`) uses
/// [`normalize_conflict_identity_fields`] (it lowers through a prose-folding path that
/// keeps most fields).
fn nonfunction_conflict_identity(tool: &Value) -> Value {
    let Value::Object(map) = tool else {
        return tool.clone();
    };
    let mut map = map.clone();
    normalize_conflict_identity_fields(&mut map);
    if let Some(Value::Array(members)) = map.get_mut("tools") {
        for member in members.iter_mut() {
            *member = member_conflict_identity(member);
        }
    }
    Value::Object(map)
}

/// Reduce one `namespace` member to its conflict identity via the lowering path that
/// member kind takes: a `function` member through [`function_conflict_identity`]
/// (whitelist, matching [`sanitize_backend_function`]); any other member through
/// [`normalize_conflict_identity_fields`] (prose-folding, matching the `custom`
/// member path). A non-object member is returned verbatim.
///
/// A `function` member differs from a top-level discovered function in one respect:
/// [`Lowering::lower_namespace_member`] OVERWRITES the sanitized description with the
/// trimmed, namespace-folded value (`null`/absent coerced to `""`), so the member's
/// raw description only matters as its trimmed contribution. The whitelist identity is
/// therefore canonicalized with [`folded_description`] so two members whose
/// descriptions lower identically (`null` vs absent, or a trailing-space delta) dedup
/// instead of falsely conflicting, while a materially different description still
/// distinguishes them.
fn member_conflict_identity(member: &Value) -> Value {
    if member.get("type").and_then(Value::as_str) == Some("function") {
        let mut repr = function_conflict_identity(member);
        if let Value::Object(map) = &mut repr {
            map.insert(
                "description".to_owned(),
                json!(folded_description(member.get("description"))),
            );
        }
        return repr;
    }
    let Value::Object(map) = member else {
        return member.clone();
    };
    let mut map = map.clone();
    normalize_conflict_identity_fields(&mut map);
    Value::Object(map)
}

/// Drop from a non-`function` tool/member object the fields lowering consumes or
/// ignores among *accepted* values, so its conflict identity matches its lowering
/// outcome. Each drop-condition mirrors the corresponding accept-condition exactly, so
/// a reject-worthy value stays in the identity and a would-reject twin can never dedup
/// behind a clean one (the fail-closed guarantee stays independent of listing order):
///
/// - `defer_loading` is a pure Responses-only hint that lowering consumes uniformly on the discovery path, so it never
///   distinguishes two listings.
/// - a `null`/absent `allowed_callers` is accepted and lowers to omission (only a non-`null` restriction fails closed,
///   per [`reject_if_restricted_callers`]), so it is dropped while a non-`null` restriction is kept verbatim.
/// - a *text* custom `format` (absent or `{"type":"text"}`) is only validated, never read afterwards
///   ([`custom_extra_fields`] excludes it), so it lowers identically and is dropped. A *grammar* `format` is kept
///   verbatim: two listings that differ only by grammar (base vs Environment-ID `apply_patch`) lower to materially
///   different `input` constraints, so their identities must stay distinct. A reject-worthy `format` is likewise kept.
///   Every other custom field (including `output_schema`) is folded into the lowered function's prose, so it stays.
/// - the `description` is canonicalized per kind by [`normalize_identity_description`] to mirror how that kind's
///   lowering folds its prose (`custom` trims and drops-when-empty, `namespace` trims, `shell` ignores it,
///   `tool_search` keeps it verbatim), so two listings whose descriptions lower identically dedup.
fn normalize_conflict_identity_fields(map: &mut Map<String, Value>) {
    map.remove("defer_loading");
    if map.get("allowed_callers").is_none_or(Value::is_null) {
        map.remove("allowed_callers");
    }
    if map.get("type").and_then(Value::as_str) == Some("custom") && custom_format_is_text(map) {
        map.remove("format");
    }
    normalize_identity_description(map);
}

/// Whether a custom tool object's `format` is unconstrained text (absent, or an
/// object whose `type` is `"text"`). A grammar `format` is not text, so it is
/// retained in the conflict identity ([`normalize_conflict_identity_fields`]) to
/// keep materially different grammars distinct.
fn custom_format_is_text(map: &Map<String, Value>) -> bool {
    match map.get("format") {
        None => true,
        Some(format) => format.get("type").and_then(Value::as_str) == Some("text"),
    }
}

/// The trimmed description string that a prose-folding lowering path keeps: `null`,
/// absent, a non-string, and a whitespace-only value all collapse to `""`, mirroring
/// the `.and_then(Value::as_str).unwrap_or_default().trim()` / `.map(str::trim)`
/// normalization those paths apply before folding a description into a member's or a
/// lowered custom's model-visible text.
fn folded_description(value: Option<&Value>) -> String {
    value.and_then(Value::as_str).unwrap_or_default().trim().to_owned()
}

/// Canonicalize a non-`function` tool/member's `description` in its conflict identity
/// to mirror how that kind's lowering folds it, so two listings that lower to the same
/// model-visible text dedup instead of falsely conflicting (and materially different
/// descriptions still conflict). Each kind normalizes differently, so this must not be
/// applied uniformly:
///
/// - a `custom` tool/member folds a *trimmed, dropped-when-empty* description into its prose
///   ([`custom_model_visible_description`]), so `null`/absent/empty/whitespace collapse to omission and a
///   trailing-space delta collapses to the trimmed value.
/// - a `namespace` tool *trims* a present string description before folding it into every member
///   ([`namespace_header`]), so a trailing-space or blank-only delta collapses. Missing / `null` / non-string values
///   stay distinct: they reject on lower, so they must not share identity with a schema-valid empty string.
/// - a `shell` tool *ignores* its `description` entirely (only `environment.skills` is folded, per
///   [`shell_model_visible_description`]), so it never distinguishes two listings.
/// - a `tool_search` tool uses its `description` *verbatim* (or a default when empty, per
///   [`Lowering::lower_tool_search`]), so it is left untouched — trimming it would collapse two listings that genuinely
///   lower to different text (a wrong dedup).
fn normalize_identity_description(map: &mut Map<String, Value>) {
    match map.get("type").and_then(Value::as_str) {
        Some("custom") => {
            let folded = folded_description(map.get("description"));
            if folded.is_empty() {
                map.remove("description");
            } else {
                map.insert("description".to_owned(), json!(folded));
            }
        },
        Some("namespace") => {
            // Keep reject-worthy shapes (absent / null / non-string) out of the blank-string
            // identity so a would-reject twin cannot silently dedup behind `""`.
            if let Some(Value::String(description)) = map.get("description") {
                map.insert("description".to_owned(), json!(description.trim()));
            }
        },
        Some("shell") => {
            map.remove("description");
        },
        _ => {},
    }
}

/// Lower any prior typed client-owned history items, marking the body for rebuild
/// when a continuation item changed. Used on the native-passthrough paths; fails
/// closed on an unsupported prior history item even when the current request
/// declares no rich client tools, and enforces the configured rewrite cap on the
/// rebuilt body when history lowering expanded it.
fn lower_history_only(state: &mut ResponsesState, max_rewritten_body_bytes: usize) -> Result<(), FilterAction> {
    if lower_history_items(&mut state.messages)? {
        enforce_history_rewrite_cap(state, max_rewritten_body_bytes)?;
        state.mark_request_body_for_rebuild();
    }
    Ok(())
}

/// Enforce the operator-selected rewrite cap on the fully rebuilt outbound body
/// after lowering only the conversation history (the native-passthrough paths).
///
/// History lowering escapes typed client-owned items into JSON-string arguments,
/// which can expand the outbound body past a configured cap smaller than the
/// proxy's own 64 MiB limit. Fail closed before any upstream call when the rebuilt
/// body exceeds the cap or cannot be measured, so a history-only rewrite honours
/// the same limit as the rich-tool path. Like `enforce_rewrite_cap`, the mutated
/// history is not rolled back: the request is rejected before any upstream call,
/// so the mutated state is discarded rather than sent.
fn enforce_history_rewrite_cap(state: &ResponsesState, max_rewritten_body_bytes: usize) -> Result<(), FilterAction> {
    let outbound_len = super::responses_proxy::serialized_outbound_body_len(state).map_err(|error| {
        FilterAction::Reject(responses_error_rejection(
            500,
            "server_error",
            &format!("failed to measure rewritten request body: {error}"),
        ))
    })?;
    if outbound_len > max_rewritten_body_bytes {
        return Err(reject_rewritten_body_too_large(outbound_len, max_rewritten_body_bytes));
    }
    Ok(())
}

/// Return whether a declared tool is a rich client-owned tool this filter lowers.
fn is_rich_client_tool(tool: &Value) -> bool {
    match tool.get("type").and_then(Value::as_str) {
        // `local_shell` is a distinct client-owned declaration this filter cannot
        // yet restore; it is recognized here so it trips the streaming guard and
        // the fail-closed lowering path rather than being forwarded unchanged.
        Some("custom" | "namespace" | "local_shell") => true,
        Some("shell") => shell_is_local(tool),
        Some("tool_search") => tool_search_is_client(tool),
        _ => false,
    }
}

/// Return whether a `shell` tool targets the caller's local environment.
fn shell_is_local(tool: &Value) -> bool {
    tool.get("environment")
        .and_then(|environment| environment.get("type"))
        .and_then(Value::as_str)
        == Some("local")
}

/// Return whether a `tool_search` tool is client-executed (the default).
fn tool_search_is_client(tool: &Value) -> bool {
    matches!(tool.get("execution").and_then(Value::as_str), None | Some("client"))
}

/// Return whether a declared tool defers loading its full definition
/// (`defer_loading: true`), meaning it is not callable until a `tool_search`
/// discovers and hoists it into the callable set. The Responses schema permits
/// `defer_loading` on `function` and `custom` tools and on `namespace` members.
fn is_deferred_declaration(tool: &Value) -> bool {
    tool.get("defer_loading").and_then(Value::as_bool) == Some(true)
}

/// Reduce a `function` declaration — a hoisted discovered tool or a lowered
/// `namespace` member — to the fields a function-only backend accepts, stripping
/// the Responses-only decorators that never reach a single-shot backend.
///
/// Whitelists the callable essence (`type`/`name`/`description`/`parameters`/
/// `strict`/`output_schema`) and drops `defer_loading` (a lazy-load hint with no
/// meaning to a function-only backend). `output_schema` is preserved because the
/// backend delegates Responses tools to the OpenAI SDK `Tool` type, which carries
/// it; a `null` schema is dropped as equivalent to omission. Missing required
/// fields are left absent so the backend performs its own schema validation.
///
/// Fails closed rather than silently altering behavior when the declaration
/// carries a restrictive `allowed_callers` (which lowering would otherwise widen
/// to all callers) or a malformed non-object, non-null `output_schema`.
/// `descriptor` names the offending declaration for the rejection message.
fn sanitize_backend_function(tool: &Value, descriptor: &str) -> Result<Value, FilterAction> {
    reject_if_restricted_callers(tool, descriptor)?;
    let mut sanitized = Map::new();
    sanitized.insert("type".to_owned(), json!("function"));
    for field in ["name", "description", "parameters", "strict"] {
        if let Some(value) = tool.get(field) {
            sanitized.insert(field.to_owned(), value.clone());
        }
    }
    if let Some(output_schema) = tool.get("output_schema") {
        if !output_schema.is_null() && !output_schema.is_object() {
            return Err(reject_bad_request(&format!(
                "{descriptor} declares an output_schema that is not a JSON object or null"
            )));
        }
        if output_schema.is_object() {
            sanitized.insert("output_schema".to_owned(), output_schema.clone());
        }
    }
    Ok(Value::Object(sanitized))
}

/// The origin of a claimed function name, used for collision detection.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NameOrigin {
    /// A private function name synthesized by lowering a client tool.
    Lowered,
    /// A `function` tool the client declared directly.
    Passthrough,
}

/// Where a tool being lowered came from, which decides how `defer_loading` is
/// handled.
///
/// A `defer_loading: true` tool is, per the Responses spec, "deferred and
/// discovered via tool search": it is not loaded into the callable set up front.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LoweringSource {
    /// The tool appears in the live request's `tools` declaration. A deferred tool
    /// is withheld from the outbound set until a `tool_search` discovers it.
    Declaration,
    /// The tool was hoisted from a prior `tool_search_output`. It is being loaded
    /// now, so its `defer_loading` hint is consumed and it becomes callable.
    Discovery,
}

/// The decomposed outcome of a completed [`Lowering`], consulted by the
/// `tool_choice` translation and the response-restoration phase.
struct LoweringParts {
    /// Reverse map from a lowered function name to its restoration recipe. Moved
    /// into `ResponsesState::client_tool_lowering` after `tool_choice` lowering.
    reverse: HashMap<String, LoweredClientTool>,
    /// Every function name callable on the outbound wire (lowered rich tools and
    /// passthrough/discovered functions), used to tell a declared-deferred tool
    /// that discovery re-loaded from one that remains dangling.
    callable: HashSet<String>,
    /// Wire names withheld from the outbound set (declared deferred, not yet
    /// discovered), so a forced selector for one fails closed as deferred.
    withheld: HashSet<String>,
}

/// Accumulates the lowered `tools` array and the reverse restoration map while
/// enforcing name uniqueness and the per-request tool cap.
struct Lowering {
    /// Maximum number of lowered client tools permitted this request.
    max_client_tools: usize,
    /// Every claimed function name and its origin, for collision detection.
    occupied: HashMap<String, NameOrigin>,
    /// Reverse map from a lowered function name to its restoration recipe.
    reverse: HashMap<String, LoweredClientTool>,
    /// Whether at least one rich client tool was actually lowered.
    lowered_any: bool,
    /// Whether at least one deferred declaration was withheld from the outbound
    /// set. When every rich tool is deferred, this distinguishes "nothing was
    /// lowerable" (safe to pass the originals through) from "rich tools were
    /// withheld" (the un-lowerable originals must not reach the backend).
    withheld_any: bool,
    /// Count of deferred declarations withheld from the outbound set (top-level
    /// and namespace members, named or not). Counted toward `max_client_tools`
    /// alongside the lowered reverse map: a withheld tool is removed from the
    /// outbound body yet still echoed back in the pre-lowering snapshot, so it
    /// escapes the outbound body-size cap and a request with an enormous all-deferred
    /// `tools` array must not grow request-scoped state past the cap. (A plain
    /// passthrough `function` stays in the outbound body, so it is bounded by the
    /// body-size cap instead and is not counted here; see [`Self::enforce_tool_cap`].)
    /// When a `tool_search` later discovers and lowers a withheld tool (same wire
    /// name), [`Self::reclaim_withheld`] releases its count so the one logical tool
    /// is not counted twice.
    withheld_count: usize,
    /// Wire names of the deferred declarations withheld from the outbound set, so a
    /// `tool_choice` forcing a still-deferred tool fails closed with a deferred-
    /// specific rejection instead of dangling a selector the backend cannot honor.
    withheld: HashSet<String>,
    /// How the backend interprets a JSON-Schema `pattern`, applied when a lowered
    /// grammar `custom` tool emits an `input` constraint.
    custom_input_pattern_encoding: CustomInputPatternEncoding,
}

impl Lowering {
    /// Create an empty accumulator bounded by `max_client_tools`.
    fn new(max_client_tools: usize, custom_input_pattern_encoding: CustomInputPatternEncoding) -> Self {
        Self {
            max_client_tools,
            occupied: HashMap::new(),
            reverse: HashMap::new(),
            lowered_any: false,
            withheld_any: false,
            withheld_count: 0,
            withheld: HashSet::new(),
            custom_input_pattern_encoding,
        }
    }

    /// Record that a deferred declaration was withheld from the outbound callable
    /// set. Tracks the tool's outbound wire name when present (a top-level tool's
    /// own name, or a namespace member's flat name) so a `tool_choice` that forces
    /// a still-deferred tool can fail closed with a deferred-specific rejection.
    ///
    /// Counts the withheld tool toward `max_client_tools`: it is echoed back in the
    /// pre-lowering snapshot, so an all-deferred `tools` array must not bypass the
    /// cap. Fails closed once the lowered-plus-withheld total exceeds the cap.
    fn withhold(&mut self, wire_name: Option<&str>) -> Result<(), FilterAction> {
        self.withheld_any = true;
        self.withheld_count += 1;
        if let Some(name) = wire_name.filter(|name| !name.is_empty()) {
            self.withheld.insert(name.to_owned());
        }
        self.enforce_tool_cap()
    }

    /// Fail closed once the combined count of *lowered* and *withheld* client tools
    /// exceeds `max_client_tools` (`reverse.len() + withheld_count`). The cap
    /// deliberately bounds only the request-scoped state that the outbound
    /// body-size cap ([`enforce_rewrite_cap`]) does not already bound:
    ///
    /// - a **lowered** tool carries a reverse restoration recipe — per-request state beyond the outbound body — so it
    ///   is counted;
    /// - a **withheld** deferred tool is removed from the outbound body yet still echoed back in the pre-lowering
    ///   snapshot, so it escapes the body-size cap and is counted here instead.
    ///
    /// A plain `function` forwarded through unchanged (passthrough) is **not** counted:
    /// it stays in the outbound body verbatim, so `max_rewritten_body_bytes` already
    /// bounds it, exactly as the native passthrough path (a `tools` array of plain
    /// functions with no rich tool) applies no tool-count cap at all. Counting
    /// passthrough here would reject a large plain-function set only when a rich tool
    /// happens to be co-declared, contradicting the documented "lowered" semantic of
    /// `max_client_tools`.
    fn enforce_tool_cap(&self) -> Result<(), FilterAction> {
        if self.reverse.len() + self.withheld_count > self.max_client_tools {
            return Err(reject_too_many_tools(self.max_client_tools));
        }
        Ok(())
    }

    /// Consume the accumulator into the maps the `tool_choice` and response phases
    /// consult: the reverse restoration map, every callable outbound function name,
    /// and the still-deferred withheld names.
    fn into_parts(self) -> LoweringParts {
        LoweringParts {
            callable: self.occupied.into_keys().collect(),
            reverse: self.reverse,
            withheld: self.withheld,
        }
    }

    /// Lower every declared tool, returning the rewritten `tools` array alongside
    /// whether at least one rich client tool was actually lowered.
    ///
    /// The array is returned even when nothing rich was lowered (every tool copied
    /// through verbatim) so the caller can hoist discovered tools onto it without a
    /// second clone of the originals.
    fn lower_tools(&mut self, tools: &[Value]) -> Result<(Vec<Value>, bool), FilterAction> {
        let mut lowered = Vec::with_capacity(tools.len());
        for tool in tools {
            // A top-level `function`/`custom` may not usurp the reserved namespace
            // wire-name prefix; fail closed before it is withheld or lowered so its
            // name cannot collide with a synthesized namespace member.
            reject_reserved_top_level_name(tool)?;
            // Nor may it lower to a hosted-tool call name a downstream filter
            // re-routes by name (`file_search`/`web_search`); fail closed so
            // client-tool isolation stays robust to pipeline composition.
            reject_reserved_hosted_tool_name(tool)?;
            // A deferred declaration (`function` or `custom`) is not callable until
            // a `tool_search` loads it; withhold it from the outbound set so it
            // neither forwards a Responses-only `defer_loading` semantic a
            // function-only backend cannot honor, nor collides with its own hoisted
            // discovered copy. It becomes callable via `lower_discovered_tools` once
            // discovered. (`namespace` withholds per-member; see `lower_namespace`.)
            if matches!(tool.get("type").and_then(Value::as_str), Some("function" | "custom"))
                && is_deferred_declaration(tool)
            {
                self.withhold(tool.get("name").and_then(Value::as_str))?;
                continue;
            }
            match tool.get("type").and_then(Value::as_str) {
                Some("custom") => self.lower_custom(tool, &mut lowered, LoweringSource::Declaration)?,
                Some("shell") if shell_is_local(tool) => self.lower_shell(tool, &mut lowered)?,
                Some("tool_search") if tool_search_is_client(tool) => self.lower_tool_search(tool, &mut lowered)?,
                Some("namespace") => self.lower_namespace(tool, &mut lowered, LoweringSource::Declaration)?,
                // `local_shell` restores to a distinct `local_shell_call` output
                // shape that is not yet implemented; fail closed before any
                // upstream call rather than forward an unsupported tool.
                Some("local_shell") => return Err(reject_local_shell_unsupported()),
                other => {
                    if other == Some("function")
                        && let Some(name) = tool.get("name").and_then(Value::as_str)
                    {
                        self.record_passthrough(name)?;
                    }
                    lowered.push(tool.clone());
                },
            }
        }
        Ok((lowered, self.lowered_any))
    }

    /// Lower the tool definitions a client-executed `tool_search` returned in prior
    /// history so a function-only backend can invoke them on the continuation turn.
    ///
    /// Each discovered `Tool` is lowered through the same accumulator as the
    /// declared tools — rich types (`custom`/`namespace`/local `shell`/client
    /// `tool_search`) gain restoration entries, plain `function` tools pass through
    /// — so the model can call a discovered tool and its returned `function_call`
    /// restores to the correct typed item. Fails closed on a name collision with an
    /// already-claimed tool, an unsupported discovered type, or more than
    /// `max_client_tools` discovered definitions.
    fn lower_discovered_tools(&mut self, discovered: &[Value], lowered: &mut Vec<Value>) -> Result<(), FilterAction> {
        if discovered.len() > self.max_client_tools {
            return Err(reject_too_many_tools(self.max_client_tools));
        }
        for tool in discovered {
            // A discovered top-level `function`/`custom` is subject to the same
            // reserved-prefix reservation as a declared one, so a hoisted tool cannot
            // impersonate a synthesized namespace member wire name either.
            reject_reserved_top_level_name(tool)?;
            // The hosted-tool name reservation applies on the discovery path too, so
            // a `tool_search` result cannot smuggle in a client tool that impersonates
            // a hosted `file_search`/`web_search` call name.
            reject_reserved_hosted_tool_name(tool)?;
            match tool.get("type").and_then(Value::as_str) {
                Some("custom") => self.lower_custom(tool, lowered, LoweringSource::Discovery)?,
                Some("shell") if shell_is_local(tool) => self.lower_shell(tool, lowered)?,
                Some("tool_search") if tool_search_is_client(tool) => self.lower_tool_search(tool, lowered)?,
                Some("namespace") => self.lower_namespace(tool, lowered, LoweringSource::Discovery)?,
                Some("local_shell") => return Err(reject_local_shell_unsupported()),
                Some("function") => self.lower_discovered_function(tool, lowered)?,
                other => {
                    return Err(reject_bad_request(&format!(
                        "tool_search returned an unsupported '{}' tool that cannot be made callable on a \
                         function-only backend",
                        other.unwrap_or("<missing>"),
                    )));
                },
            }
        }
        Ok(())
    }

    /// Lower a plain `function` a `tool_search` discovered into a backend-callable
    /// declaration and claim its name for collision detection.
    ///
    /// Sanitizes the discovered declaration to the fields a function-only backend
    /// accepts (see [`sanitize_backend_function`]): drops the Responses-only
    /// `defer_loading` hint (the tool is being loaded now) and fails closed on a
    /// restrictive `allowed_callers` or malformed `output_schema` rather than
    /// forwarding them verbatim. A discovered `function` without a non-empty name
    /// also fails closed.
    fn lower_discovered_function(&mut self, tool: &Value, lowered: &mut Vec<Value>) -> Result<(), FilterAction> {
        let Some(name) = tool.get("name").and_then(Value::as_str).filter(|name| !name.is_empty()) else {
            return Err(reject_bad_request(
                "tool_search returned a function tool without a non-empty name",
            ));
        };
        let sanitized = sanitize_backend_function(tool, &format!("tool_search discovered function '{name}'"))?;
        self.claim_discovered_passthrough(name)?;
        lowered.push(sanitized);
        Ok(())
    }

    /// Record a client-declared `function` name for collision detection.
    fn record_passthrough(&mut self, name: &str) -> Result<(), FilterAction> {
        match self.occupied.get(name) {
            Some(NameOrigin::Lowered) => Err(reject_collision(name)),
            Some(NameOrigin::Passthrough) => Ok(()),
            None => {
                self.occupied.insert(name.to_owned(), NameOrigin::Passthrough);
                Ok(())
            },
        }
    }

    /// Claim a synthesized lowered function name, validating charset and uniqueness.
    fn claim_lowered(&mut self, name: &str) -> Result<(), FilterAction> {
        if !is_valid_function_name(name) {
            return Err(reject_invalid_name(name));
        }
        if self.occupied.contains_key(name) {
            return Err(reject_collision(name));
        }
        self.occupied.insert(name.to_owned(), NameOrigin::Lowered);
        Ok(())
    }

    /// Claim a discovered `function` tool's name, failing closed on any collision
    /// so a hoisted discovery never duplicates or shadows an already-claimed tool
    /// (declared passthrough or lowered private name).
    fn claim_discovered_passthrough(&mut self, name: &str) -> Result<(), FilterAction> {
        if !is_valid_function_name(name) {
            return Err(reject_invalid_name(name));
        }
        if self.occupied.contains_key(name) {
            return Err(reject_collision(name));
        }
        self.occupied.insert(name.to_owned(), NameOrigin::Passthrough);
        Ok(())
    }

    /// Register one lowered tool in the reverse map and enforce the tool cap.
    fn register(&mut self, name: String, restore: LoweredClientTool) -> Result<(), FilterAction> {
        self.reverse.insert(name, restore);
        self.lowered_any = true;
        self.enforce_tool_cap()
    }

    /// Reclaim the withheld budget of a deferred declaration that a `tool_search` is
    /// now loading, so the one logical tool counts once toward `max_client_tools`
    /// rather than twice — once as withheld, once as lowered.
    ///
    /// Only the [`LoweringSource::Discovery`] path reloads a withheld declaration:
    /// the discovered copy is the same logical tool the client declared with
    /// `defer_loading: true`, matched by its shared outbound wire name. On the
    /// [`LoweringSource::Declaration`] path a registration is a *distinct* tool that
    /// merely happens to share a wire name with an earlier withheld one (for example
    /// a local `shell` lowered to the fixed `shell` name alongside a deferred `custom`
    /// the client named `shell`), so it must not credit the withheld budget — doing
    /// so would let two distinct tools slip past the cap as one. Callers therefore
    /// pass their lowering source, and reclaim is a no-op on the declaration path and
    /// for any name that was never withheld.
    ///
    /// Matching a reload by wire name alone is sound only because wire names are
    /// unique per logical tool. Across the top-level/namespace boundary that holds
    /// by reservation: a synthesized namespace member name always carries the
    /// reserved [`NAMESPACE_MEMBER_PREFIX`], and [`reject_reserved_top_level_name`]
    /// fails closed on any top-level `function`/`custom` that usurps it. Within the
    /// namespace flattening it holds by construction: [`namespace_member_name`] emits
    /// the verbatim form only for a pair that re-splits unambiguously and otherwise
    /// hashes an injective encoding of the pair, with a `___` marker keeping the two
    /// branches byte-disjoint — so two distinct members can never flatten to one wire
    /// name. Without that, a genuinely distinct deferred tool and a discovered tool
    /// could share a wire name and this reclaim would credit one against the other.
    fn reclaim_withheld(&mut self, source: LoweringSource, name: &str) {
        if source == LoweringSource::Discovery && self.withheld.remove(name) {
            self.withheld_count = self.withheld_count.saturating_sub(1);
        }
    }

    /// Push the private `function` a `custom`/`NamespaceCustom` tool lowers to and
    /// register its restoration recipe under the outbound `wire_name`.
    fn finish_custom_lowering(
        &mut self,
        wire_name: String,
        recipe: LoweredClientTool,
        description: &str,
        lowered: &mut Vec<Value>,
    ) -> Result<(), FilterAction> {
        lowered.push(custom_lowered_function(
            &wire_name,
            description,
            recipe.format,
            self.custom_input_pattern_encoding,
        ));
        self.register(wire_name, recipe)
    }

    /// Lower a `custom` tool to a `function` with a single string `input`.
    ///
    /// `source` distinguishes a declared custom from one a `tool_search` discovered:
    /// a discovered custom reloads a same-named deferred declaration, so its withheld
    /// budget is reclaimed (see [`Self::reclaim_withheld`]).
    fn lower_custom(
        &mut self,
        tool: &Value,
        lowered: &mut Vec<Value>,
        source: LoweringSource,
    ) -> Result<(), FilterAction> {
        let Some(name) = tool.get("name").and_then(Value::as_str).filter(|name| !name.is_empty()) else {
            return Err(reject_bad_request("custom tool requires a non-empty name"));
        };
        let descriptor = format!("custom tool '{name}'");
        let format = custom_input::resolve_custom_input_format(tool, &descriptor)?;
        reject_if_restricted_callers(tool, &descriptor)?;
        let name = name.to_owned();
        self.claim_lowered(&name)?;
        self.reclaim_withheld(source, &name);
        let description = custom_model_visible_description(tool);
        let recipe = LoweredClientTool {
            original_name: name.clone(),
            namespace: None,
            restore: ClientToolRestore::Custom,
            format,
        };
        self.finish_custom_lowering(name, recipe, &description, lowered)
    }

    /// Lower a local `shell` tool to the `shell` `function`, folding any declared
    /// local skills into the model-visible description.
    fn lower_shell(&mut self, tool: &Value, lowered: &mut Vec<Value>) -> Result<(), FilterAction> {
        reject_if_restricted_callers(tool, "shell tool")?;
        let description = shell_model_visible_description(tool)?;
        self.claim_lowered(SHELL_FUNCTION_NAME)?;
        lowered.push(shell_lowered_function(&description));
        self.register(
            SHELL_FUNCTION_NAME.to_owned(),
            LoweredClientTool {
                original_name: SHELL_FUNCTION_NAME.to_owned(),
                namespace: None,
                restore: ClientToolRestore::Shell,
                format: CustomInputFormat::Text,
            },
        )
    }

    /// Lower a client-executed `tool_search` tool to the fixed `tool_search`
    /// `function`.
    fn lower_tool_search(&mut self, tool: &Value, lowered: &mut Vec<Value>) -> Result<(), FilterAction> {
        // `ToolSearchToolParam.parameters` is `object | null`: an explicit null is
        // valid and treated identically to omission (the generated default schema).
        if tool
            .get("parameters")
            .is_some_and(|parameters| !parameters.is_null() && !parameters.is_object())
        {
            return Err(reject_bad_request(
                "tool_search parameters must be a JSON object or null for private function lowering",
            ));
        }
        self.claim_lowered(TOOL_SEARCH_NAME)?;
        let description = tool
            .get("description")
            .and_then(Value::as_str)
            .filter(|description| !description.is_empty())
            .unwrap_or(TOOL_SEARCH_DEFAULT_DESCRIPTION)
            .to_owned();
        let parameters = tool
            .get("parameters")
            .filter(|parameters| parameters.is_object())
            .cloned()
            .unwrap_or_else(default_tool_search_parameters);
        lowered.push(tool_search_lowered_function(&description, parameters));
        self.register(
            TOOL_SEARCH_NAME.to_owned(),
            LoweredClientTool {
                original_name: TOOL_SEARCH_NAME.to_owned(),
                namespace: None,
                restore: ClientToolRestore::ToolSearch,
                format: CustomInputFormat::Text,
            },
        )
    }

    /// Lower each member of a `namespace` tool to a flat `function`.
    ///
    /// `NamespaceToolParam` itself carries no `defer_loading`, but each member may:
    /// on the [`LoweringSource::Declaration`] path a deferred member (function or
    /// custom) is withheld from the outbound set until a `tool_search` discovers it,
    /// while on the [`LoweringSource::Discovery`] path the member is being loaded now
    /// so its `defer_loading` hint is consumed and it becomes callable.
    fn lower_namespace(
        &mut self,
        tool: &Value,
        lowered: &mut Vec<Value>,
        source: LoweringSource,
    ) -> Result<(), FilterAction> {
        let (namespace, members) = namespace_header(tool)?;
        for member in members {
            if source == LoweringSource::Declaration && is_deferred_declaration(member) {
                // A member's outbound wire name is its flattened `namespace/member`
                // name, so a forced namespaced selector for it fails closed as
                // deferred rather than dangling.
                let flat = member
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .map(|name| namespace_member_name(namespace.name, name));
                self.withhold(flat.as_deref())?;
                continue;
            }
            // `NamespaceToolParam.tools` permits function and custom members; both
            // are lowered. Fail closed on any other member type so it is never
            // silently dropped or forwarded intact to a function-only backend.
            match member.get("type").and_then(Value::as_str) {
                Some("function") => {
                    self.lower_namespace_member(namespace, member, lowered, source)?;
                },
                Some("custom") => {
                    self.lower_namespace_custom_member(namespace, member, lowered, source)?;
                },
                other => return Err(reject_unsupported_namespace_member(namespace.name, other)),
            }
        }
        Ok(())
    }

    /// Lower one `function` member of a `namespace` tool to a flat `function`,
    /// folding the namespace's model-visible description into the member.
    fn lower_namespace_member(
        &mut self,
        namespace: NamespaceContext<'_>,
        member: &Value,
        lowered: &mut Vec<Value>,
        source: LoweringSource,
    ) -> Result<(), FilterAction> {
        let Some(member_name) = member
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
        else {
            return Err(reject_bad_request("namespace member requires a non-empty name"));
        };
        // Sanitize the member to the fields a function-only backend accepts before
        // folding in the flat name and namespace context: drop the Responses-only
        // `defer_loading` hint (a deferred declaration member is withheld earlier by
        // `lower_namespace`; a discovered member is being loaded now, so consuming
        // the hint makes it callable) and fail closed on a restrictive
        // `allowed_callers` or malformed `output_schema` rather than forwarding them
        // verbatim.
        let mut function = sanitize_backend_function(
            member,
            &format!("namespace '{}' member '{member_name}'", namespace.name),
        )?;
        let flat = namespace_member_name(namespace.name, member_name);
        self.claim_lowered(&flat)?;
        self.reclaim_withheld(source, &flat);
        let member_description = member.get("description").and_then(Value::as_str).unwrap_or_default();
        let description = prepend_namespace_context(namespace.name, namespace.description, member_description);
        insert_field(&mut function, "type", json!("function"));
        insert_field(&mut function, "name", json!(flat.clone()));
        insert_field(&mut function, "description", json!(description));
        lowered.push(function);
        self.register(
            flat,
            LoweredClientTool {
                original_name: member_name.to_owned(),
                namespace: Some(namespace.name.to_owned()),
                restore: ClientToolRestore::Namespace,
                format: CustomInputFormat::Text,
            },
        )
    }

    /// Lower one `custom` member of a `namespace` tool to a flat `function`
    /// carrying the freeform single-string `input` contract, restored to a
    /// namespaced `custom_tool_call`. The namespace's model-visible description is
    /// folded into the lowered member so the model keeps the group context.
    fn lower_namespace_custom_member(
        &mut self,
        namespace: NamespaceContext<'_>,
        member: &Value,
        lowered: &mut Vec<Value>,
        source: LoweringSource,
    ) -> Result<(), FilterAction> {
        let Some(member_name) = member
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
        else {
            return Err(reject_bad_request("namespace member requires a non-empty name"));
        };
        let descriptor = format!("namespace '{}' member '{member_name}'", namespace.name);
        let format = custom_input::resolve_custom_input_format(member, &descriptor)?;
        reject_if_restricted_callers(member, &descriptor)?;
        let flat = namespace_member_name(namespace.name, member_name);
        self.claim_lowered(&flat)?;
        self.reclaim_withheld(source, &flat);
        let description = prepend_namespace_context(
            namespace.name,
            namespace.description,
            &custom_model_visible_description(member),
        );
        let recipe = LoweredClientTool {
            original_name: member_name.to_owned(),
            namespace: Some(namespace.name.to_owned()),
            restore: ClientToolRestore::NamespaceCustom,
            format,
        };
        self.finish_custom_lowering(flat, recipe, &description, lowered)
    }
}

/// Model-visible context for a `namespace` group, folded into each flattened
/// member so the group's contract survives the flattening. Bundling the name and
/// description keeps the member-lowering helpers to a single context argument.
#[derive(Clone, Copy)]
struct NamespaceContext<'a> {
    /// The namespace's non-empty `name`, prefixed to each member's flat wire name.
    name: &'a str,
    /// The namespace's required model-visible `description` (may be empty after trim),
    /// folded into each member.
    description: &'a str,
}

/// Validate a `namespace` declaration's required fields, returning its
/// model-visible context and members.
///
/// `NamespaceToolParam` requires a non-empty `name` (`minLength: 1`), a string
/// `description` (required, but with no `minLength`, so empty/whitespace are
/// schema-valid), and a non-empty `tools` array (`minItems: 1`). Omitting
/// `description` or giving a non-string still fails closed; a present blank
/// string is accepted and trimmed before folding.
fn namespace_header(tool: &Value) -> Result<(NamespaceContext<'_>, &[Value]), FilterAction> {
    let Some(name) = tool.get("name").and_then(Value::as_str).filter(|name| !name.is_empty()) else {
        return Err(reject_bad_request("namespace tool requires a non-empty name"));
    };
    let Some(description) = tool.get("description").and_then(Value::as_str).map(str::trim) else {
        return Err(reject_bad_request(&format!(
            "namespace '{name}' requires a string description"
        )));
    };
    let Some(members) = tool
        .get("tools")
        .and_then(Value::as_array)
        .filter(|members| !members.is_empty())
    else {
        return Err(reject_bad_request(&format!(
            "namespace '{name}' requires a non-empty tools array"
        )));
    };
    Ok((NamespaceContext { name, description }, members.as_slice()))
}

/// Prepend a namespace's model-visible context to a flattened member description.
///
/// A flattened member loses its `namespace` grouping on the wire, so the
/// namespace's required description is folded into each member's description to
/// keep the model-visible tool contract intact. An empty member body yields just
/// the namespace context; a blank namespace description still records the grouping.
fn prepend_namespace_context(namespace: &str, namespace_description: &str, body: &str) -> String {
    let prefix = if namespace_description.is_empty() {
        format!("Belongs to the `{namespace}` tool namespace.")
    } else {
        format!("Belongs to the `{namespace}` tool namespace: {namespace_description}")
    };
    let body = body.trim();
    if body.is_empty() {
        prefix
    } else {
        format!("{prefix}\n\n{body}")
    }
}

/// Build the model-visible description for a lowered `custom` tool.
fn custom_model_visible_description(tool: &Value) -> String {
    let mut fragments: Vec<String> = Vec::new();
    if let Some(description) = tool
        .get("description")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|description| !description.is_empty())
    {
        fragments.push(description.to_owned());
    }
    fragments.push("Provide the raw tool input in the `input` string field.".to_owned());
    let extra = custom_extra_fields(tool);
    if !extra.is_empty()
        && let Ok(serialized) = serde_json::to_string(&Value::Object(extra))
    {
        fragments.push(format!(
            "Additional custom tool declaration fields that must be respected:\n{serialized}"
        ));
    }
    fragments.join("\n\n")
}

/// Collect the custom tool's declaration fields the model must still respect.
fn custom_extra_fields(tool: &Value) -> Map<String, Value> {
    tool.as_object()
        .map(|object| {
            object
                .iter()
                .filter(|(key, _)| {
                    // `allowed_callers` is a caller restriction, not model-visible
                    // guidance; it is enforced (fail closed) in `lower_custom`, so
                    // it must never be reduced to unenforced prose here.
                    !matches!(
                        key.as_str(),
                        "type" | "name" | "description" | "format" | "defer_loading" | "allowed_callers"
                    )
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect()
        })
        .unwrap_or_default()
}

/// Default `tool_search` parameters when the client omits them.
fn default_tool_search_parameters() -> Value {
    json!({
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": TOOL_SEARCH_DEFAULT_QUERY_DESCRIPTION
            }
        },
        "required": ["query"],
        "additionalProperties": false
    })
}

/// Build the private `function` a `custom` tool lowers to.
///
/// When `format` is a recognized grammar and `encoding` emits a pattern, the
/// lowered `input` property carries a JSON-Schema `pattern` so the backend
/// constrains generation to the grammar. A `text` format (or the `none` encoding)
/// lowers to the unconstrained `input` string. The decoded input is always
/// re-validated on restoration regardless of what the backend enforces.
fn custom_lowered_function(
    name: &str,
    description: &str,
    format: CustomInputFormat,
    encoding: CustomInputPatternEncoding,
) -> Value {
    let mut input = json!({
        "type": "string",
        "description": "Raw custom tool input. Follow the tool description and declared format exactly."
    });
    if let Some(pattern) = custom_input::backend_input_pattern(format, encoding)
        && let Some(object) = input.as_object_mut()
    {
        object.insert("pattern".to_owned(), json!(pattern));
    }
    json!({
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": { "input": input },
            "required": ["input"],
            "additionalProperties": false
        },
        "strict": true,
    })
}

/// Base model-visible description for the private `function` a local `shell` tool
/// lowers to, before any declared skills are appended.
const SHELL_BASE_DESCRIPTION: &str = "Run one or more commands in the caller-provided local shell environment. The \
                                      caller executes the commands and returns their outputs.";

/// Build the model-visible description for a lowered local `shell` tool, folding
/// in the declared `environment.skills` so their names/descriptions/paths reach
/// the model.
///
/// Because the filter consumes the original `shell` declaration, the backend can
/// no longer validate `environment.skills`. This validates the exact
/// proxy-consumed schema in its place: when present, `skills` must be an array
/// (`LocalEnvironmentParam.skills` is non-nullable) of at most
/// [`MAX_LOCAL_SKILLS`] entries, and each entry must be a `LocalSkillParam` with
/// string `name`, `description`, and `path`. All three are required by the spec
/// but have no `minLength`, so empty strings are accepted — no stricter nonempty
/// constraint is imposed. A missing, `null`, non-array, non-string, or over-count
/// field fails closed rather than being silently erased.
fn shell_model_visible_description(tool: &Value) -> Result<String, FilterAction> {
    let mut description = SHELL_BASE_DESCRIPTION.to_owned();
    let Some(skills) = tool
        .get("environment")
        .and_then(|environment| environment.get("skills"))
    else {
        return Ok(description);
    };
    // `LocalEnvironmentParam.skills` is a non-nullable array in the spec, so an
    // explicit `null` is a schema violation and must fail closed rather than be
    // treated as "no skills" (which would silently drop a malformed declaration).
    let Some(skills) = skills.as_array() else {
        return Err(reject_bad_request(
            "shell tool environment.skills must be an array of local skills",
        ));
    };
    if skills.len() > MAX_LOCAL_SKILLS {
        return Err(reject_bad_request(&format!(
            "shell tool declares more than the maximum of {MAX_LOCAL_SKILLS} local skills",
        )));
    }
    if skills.is_empty() {
        return Ok(description);
    }
    let mut rendered = Vec::with_capacity(skills.len());
    for skill in skills {
        rendered.push(render_local_skill(skill)?);
    }
    description.push_str("\n\nThe caller's local shell environment provides these skills:\n");
    description.push_str(&rendered.join("\n"));
    Ok(description)
}

/// Validate and render one `LocalSkillParam` as a model-visible bullet.
///
/// The spec requires string `name`/`description`/`path` with no `minLength`, so a
/// missing or non-string field fails closed while a schema-valid empty string is
/// accepted (and simply not rendered). Caller-supplied text is rendered verbatim
/// — surrounding whitespace is not trimmed, so the model sees exactly what the
/// client declared.
fn render_local_skill(skill: &Value) -> Result<String, FilterAction> {
    let name = skill
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| reject_bad_request("local skill requires a string name"))?;
    let description = skill
        .get("description")
        .and_then(Value::as_str)
        .ok_or_else(|| reject_bad_request("local skill requires a string description"))?;
    let path = skill
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| reject_bad_request("local skill requires a string path"))?;
    let mut rendered = String::from("- ");
    rendered.push_str(name);
    if !description.is_empty() {
        rendered.push_str(": ");
        rendered.push_str(description);
    }
    if !path.is_empty() {
        rendered.push_str(" (path: ");
        rendered.push_str(path);
        rendered.push(')');
    }
    Ok(rendered)
}

/// Build the private `function` a local `shell` tool lowers to.
fn shell_lowered_function(description: &str) -> Value {
    json!({
        "type": "function",
        "name": SHELL_FUNCTION_NAME,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {
                "commands": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "Commands to execute in order."
                },
                "timeout_ms": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional timeout in milliseconds."
                },
                "max_output_length": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional maximum captured output length."
                }
            },
            "required": ["commands"],
            "additionalProperties": false
        },
        "strict": false,
    })
}

/// Build the fixed private `function` a client-executed `tool_search` lowers to.
fn tool_search_lowered_function(description: &str, parameters: Value) -> Value {
    let mut out = Map::with_capacity(5);
    out.insert("type".to_owned(), json!("function"));
    out.insert("name".to_owned(), json!(TOOL_SEARCH_NAME));
    out.insert("description".to_owned(), json!(description));
    out.insert("parameters".to_owned(), parameters);
    out.insert("strict".to_owned(), json!(false));
    Value::Object(out)
}

/// Lower a `tool_choice` value, translating client-owned selectors in place.
fn lower_tool_choice(choice: &mut Value, parts: &LoweringParts) -> Result<(), FilterAction> {
    let Some(object) = choice.as_object_mut() else {
        return Ok(());
    };
    match object.get("type").and_then(Value::as_str) {
        Some("custom") => lower_custom_tool_choice(object, parts),
        Some("function") => lower_function_tool_choice(object, parts),
        Some("shell") => {
            lower_shell_tool_choice(object, &parts.reverse);
            Ok(())
        },
        Some("allowed_tools") => {
            if let Some(selectors) = object.get_mut("tools").and_then(Value::as_array_mut) {
                for selector in selectors.iter_mut() {
                    lower_tool_choice(selector, parts)?;
                }
            }
            Ok(())
        },
        _ => Ok(()),
    }
}

/// Lower a `{"type":"shell"}` (`SpecificFunctionShellParam`) `tool_choice`
/// selector to the private `shell` `function` selector when a local `shell` tool
/// was lowered this request. A native/container shell selector this filter did
/// not rewrite is left untouched.
///
/// The OpenAI schema defines no forced `tool_search` selector, so no analogous
/// translation is required for tool search.
fn lower_shell_tool_choice(object: &mut Map<String, Value>, reverse: &HashMap<String, LoweredClientTool>) {
    if matches!(
        reverse.get(SHELL_FUNCTION_NAME).map(|lowered| lowered.restore),
        Some(ClientToolRestore::Shell)
    ) {
        object.insert("type".to_owned(), json!("function"));
        object.insert("name".to_owned(), json!(SHELL_FUNCTION_NAME));
    }
}

/// Lower a `custom` `tool_choice` selector to a `function` selector in place.
///
/// A namespaced `custom` member (#1158) is selected with a `namespace` on the
/// selector; it lowers to the same flat private `function` selector as a namespaced
/// `function` member.
fn lower_custom_tool_choice(object: &mut Map<String, Value>, parts: &LoweringParts) -> Result<(), FilterAction> {
    if let Some(namespace) = namespaced_choice(object) {
        return lower_namespaced_tool_choice(object, parts, &namespace, ClientToolRestore::NamespaceCustom);
    }
    let Some(name) = object.get("name").and_then(Value::as_str) else {
        return Err(reject_bad_request("custom tool_choice requires a name"));
    };
    if !matches!(
        parts.reverse.get(name).map(|lowered| lowered.restore),
        Some(ClientToolRestore::Custom)
    ) {
        // Not callable as a lowered custom. A still-deferred withheld custom is
        // reported as deferred (loadable via tool_search); anything else as
        // undeclared.
        if parts.withheld.contains(name) {
            return Err(reject_deferred_choice(name));
        }
        return Err(reject_undeclared_choice(name));
    }
    object.insert("type".to_owned(), json!("function"));
    Ok(())
}

/// Lower a namespaced `function` `tool_choice` selector to its flat name in place.
///
/// A plain (non-namespaced) function selector is normally forwarded to the backend
/// verbatim: its name is not in the reverse map (a passthrough or discovered
/// function keeps its own name). The exception is a name that was declared with
/// `defer_loading: true` and withheld from the outbound set and never re-loaded by
/// a `tool_search`: forcing it would dangle a selector for an absent tool, so it
/// fails closed here with a deferred-specific rejection. A withheld name that
/// discovery later re-loaded is present in `callable`, so it still forwards.
fn lower_function_tool_choice(object: &mut Map<String, Value>, parts: &LoweringParts) -> Result<(), FilterAction> {
    if let Some(namespace) = namespaced_choice(object) {
        return lower_namespaced_tool_choice(object, parts, &namespace, ClientToolRestore::Namespace);
    }
    if let Some(name) = object.get("name").and_then(Value::as_str)
        && parts.withheld.contains(name)
        && !parts.callable.contains(name)
    {
        return Err(reject_deferred_choice(name));
    }
    Ok(())
}

/// Return the non-empty `namespace` of a `tool_choice` selector, if present.
fn namespaced_choice(object: &Map<String, Value>) -> Option<String> {
    object
        .get("namespace")
        .and_then(Value::as_str)
        .filter(|namespace| !namespace.is_empty())
        .map(str::to_owned)
}

/// Lower a namespaced `tool_choice` selector (a `function` or `custom` member) to
/// its flat private `function` selector in place.
///
/// A namespaced `function` member and a namespaced `custom` member both lower to a
/// flat `function` on the wire, so a forced selector for either kind collapses the
/// same way: rewrite `type` to `function`, replace `name` with the flat member
/// name, and drop the `namespace`.
///
/// `expected` is the restore variant the selector's declared kind must match
/// (`Namespace` for a `function` selector, `NamespaceCustom` for a `custom`
/// selector). A selector whose kind disagrees with the declared member — a
/// `custom` selector naming a function member, or vice versa — fails closed rather
/// than silently forcing a member of the other kind, so an explicit `tool_choice`
/// is never widened or changed.
fn lower_namespaced_tool_choice(
    object: &mut Map<String, Value>,
    parts: &LoweringParts,
    namespace: &str,
    expected: ClientToolRestore,
) -> Result<(), FilterAction> {
    let Some(name) = object.get("name").and_then(Value::as_str) else {
        return Err(reject_bad_request("namespaced tool_choice requires a name"));
    };
    let flat = namespace_member_name(namespace, name);
    if parts.reverse.get(&flat).map(|lowered| lowered.restore) != Some(expected) {
        // Not callable as the expected member kind. A still-deferred withheld member
        // is reported as deferred; anything else as undeclared.
        if parts.withheld.contains(&flat) {
            return Err(reject_deferred_choice(name));
        }
        return Err(reject_undeclared_choice(name));
    }
    object.insert("type".to_owned(), json!("function"));
    object.insert("name".to_owned(), json!(flat));
    object.remove("namespace");
    Ok(())
}

/// Lower every typed *client-owned* history item to the function shape a
/// function-only backend accepts. Returns whether any item changed, or fails
/// closed on a prior history item this adapter cannot lower.
fn lower_history_items(messages: &mut super::history::MessageHistory) -> Result<bool, FilterAction> {
    reject_unsupported_history_items(messages.iter())?;
    let lowered_call_ids = client_executed_call_ids(messages.iter());
    let mut changed = false;
    for index in 0..messages.len() {
        let needs_lowering = messages
            .get(index)
            .is_some_and(|item| history_item_is_lowered(item, &lowered_call_ids));
        if needs_lowering && let Some(item) = messages.get_mut(index) {
            changed |= lower_history_item(item, &lowered_call_ids);
        }
    }
    Ok(changed)
}

/// Fail closed on prior typed history items a function-only backend cannot accept
/// and this adapter does not lower.
///
/// A `local_shell` declaration is rejected on the request (see
/// [`reject_local_shell_unsupported`]); its typed history items
/// (`local_shell_call`/`local_shell_call_output`) are rejected here so an earlier
/// turn's unsupported call can never reach the backend unchanged on a
/// continuation. Full `local_shell` lowering/restoration is a follow-up.
/// `apply_patch_call`/`apply_patch_call_output` and `computer_call`/
/// `computer_call_output` are likewise rejected: their structured payloads
/// (patch operations, pending safety checks, screenshot outputs) have no
/// lossless function shape, so [`reject_unlowerable_history_item`] fails closed
/// instead of forwarding them raw.
fn reject_unsupported_history_items<'a>(
    messages: impl IntoIterator<Item = &'a Value> + 'a,
) -> Result<(), FilterAction> {
    for item in messages {
        match item.get("type").and_then(Value::as_str) {
            Some("local_shell_call" | "local_shell_call_output") => return Err(reject_local_shell_unsupported()),
            Some(
                item_type @ ("apply_patch_call" | "apply_patch_call_output" | "computer_call" | "computer_call_output"),
            ) => return Err(reject_unlowerable_history_item(item_type)),
            _ => {},
        }
    }
    Ok(())
}

/// Collect the `call_id`s of client-executed `shell_call`/`tool_search_call`
/// history items so their matching outputs are lowered in lockstep, while
/// server/container-owned calls (and their outputs) are left untouched.
fn client_executed_call_ids<'a>(messages: impl IntoIterator<Item = &'a Value> + 'a) -> HashSet<String> {
    let mut ids = HashSet::new();
    for item in messages {
        let is_gated_call = matches!(
            item.get("type").and_then(Value::as_str),
            Some("shell_call" | "tool_search_call")
        );
        if is_gated_call
            && is_client_executed_tool_call(item)
            && let Some(call_id) = item.get("call_id").and_then(Value::as_str).filter(|id| !id.is_empty())
        {
            ids.insert(call_id.to_owned());
        }
    }
    ids
}

/// Return whether a typed `*_output` item's `call_id` matches a client-executed
/// call this turn lowered.
fn output_call_was_lowered(item: &Value, lowered_call_ids: &HashSet<String>) -> bool {
    item.get("call_id")
        .and_then(Value::as_str)
        .is_some_and(|call_id| lowered_call_ids.contains(call_id))
}

/// Lower a single conversation input item; returns whether it changed.
///
/// `custom_tool_call*` items are always client-owned and lowered unconditionally.
/// `shell_call`/`tool_search_call` items are lowered only when client-executed
/// (`environment.type == "local"` / `execution == "client"`), and their matching
/// `*_output` items only when their call was lowered — so a container/server call
/// keeps its wire semantics across a continuation turn.
fn lower_history_item(item: &mut Value, lowered_call_ids: &HashSet<String>) -> bool {
    match item.get("type").and_then(Value::as_str) {
        Some("custom_tool_call") => {
            *item = custom_call_to_function_call(item);
            true
        },
        Some("custom_tool_call_output") => {
            lower_custom_output(item);
            true
        },
        Some("shell_call") if is_client_executed_tool_call(item) => {
            *item = shell_call_to_function_call(item);
            true
        },
        Some("shell_call_output") if output_call_was_lowered(item, lowered_call_ids) => {
            *item = call_output_to_function_output(item, item.get("output"));
            true
        },
        Some("tool_search_call") if is_client_executed_tool_call(item) => {
            *item = tool_search_call_to_function_call(item);
            true
        },
        Some("tool_search_output") if output_call_was_lowered(item, lowered_call_ids) => {
            // The discovered `tools` are hoisted into the outbound tool set (see
            // `collect_discovered_tools`) so they become callable; the output itself
            // retains the raw definitions as the model-visible search result.
            *item = call_output_to_function_output(item, item.get("tools"));
            true
        },
        Some("function_call") => flatten_namespaced_history_call(item),
        _ => false,
    }
}

/// Re-type a `custom_tool_call_output` history item to a `function_call_output`.
fn lower_custom_output(item: &mut Value) {
    if let Some(object) = item.as_object_mut() {
        object.insert("type".to_owned(), json!("function_call_output"));
        object.remove("name");
    }
}

/// Convert a `custom_tool_call` history item to a `function_call`.
///
/// A namespaced custom call (a `custom_tool_call` carrying a `namespace`) flattens
/// to the same private member name it was lowered to, so a continuation turn
/// correlates with the backend's declared function.
fn custom_call_to_function_call(item: &Value) -> Value {
    let input = item.get("input").and_then(Value::as_str).unwrap_or_default();
    let mut out = json!({
        "type": "function_call",
        "call_id": item.get("call_id").cloned().unwrap_or(Value::Null),
        "name": namespaced_history_call_name(item),
        "arguments": json!({ "input": input }).to_string(),
    });
    apply_function_call_item_id(&mut out, item);
    apply_message_status(&mut out, item);
    carry_caller(&mut out, item);
    out
}

/// The lowered `function_call` name for a typed history call: a namespaced member
/// flattens to its collision-safe private name; a bare call keeps its original
/// name (or `null` when absent).
fn namespaced_history_call_name(item: &Value) -> Value {
    let Some(namespace) = item
        .get("namespace")
        .and_then(Value::as_str)
        .filter(|namespace| !namespace.is_empty())
    else {
        return item.get("name").cloned().unwrap_or(Value::Null);
    };
    let member = item.get("name").and_then(Value::as_str).unwrap_or_default();
    json!(namespace_member_name(namespace, member))
}

/// Convert a `shell_call` history item to a `function_call` named `shell`.
fn shell_call_to_function_call(item: &Value) -> Value {
    let action = item.get("action").cloned().unwrap_or_else(|| json!({}));
    let arguments = serde_json::to_string(&action).unwrap_or_else(|_| "{}".to_owned());
    let mut out = json!({
        "type": "function_call",
        "call_id": item.get("call_id").cloned().unwrap_or(Value::Null),
        "name": SHELL_FUNCTION_NAME,
        "arguments": arguments,
    });
    apply_function_call_item_id(&mut out, item);
    apply_message_status(&mut out, item);
    carry_caller(&mut out, item);
    out
}

/// Convert a `tool_search_call` history item to a `function_call` named
/// `tool_search`.
fn tool_search_call_to_function_call(item: &Value) -> Value {
    let arguments = item.get("arguments").cloned().unwrap_or_else(|| json!({}));
    let arguments = serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_owned());
    let mut out = json!({
        "type": "function_call",
        "call_id": item.get("call_id").cloned().unwrap_or(Value::Null),
        "name": TOOL_SEARCH_NAME,
        "arguments": arguments,
    });
    if let Some(id) = item.get("id").and_then(Value::as_str).filter(|id| !id.is_empty()) {
        insert_field(&mut out, "id", json!(id));
    }
    apply_message_status(&mut out, item);
    out
}

/// Convert a typed client-owned `*_output` item to a `function_call_output`,
/// stringifying `payload` (the item's `output`/`tools` field) when structured.
///
/// `FunctionToolCallOutput` carries optional `id`, `status`, and `caller`, all
/// representation-compatible with the richer `FunctionShellCallOutput` /
/// `ToolSearchOutput` sources. Preserving them keeps a non-terminal
/// (`in_progress`/`incomplete`) continuation from reaching the backend as an
/// implicitly completed, identity-less output. An absent status is left absent
/// (not forced to `completed`) and a non-enum status is omitted, matching
/// [`apply_message_status`]; `caller` is `ToolCallCallerParam | null`, so a null
/// caller is omitted rather than forwarded.
fn call_output_to_function_output(item: &Value, payload: Option<&Value>) -> Value {
    let output = match payload {
        Some(Value::String(text)) => text.clone(),
        Some(other) => serde_json::to_string(other).unwrap_or_default(),
        None => String::new(),
    };
    let mut out = json!({
        "type": "function_call_output",
        "call_id": item.get("call_id").cloned().unwrap_or(Value::Null),
        "output": output,
    });
    if let Some(id) = item.get("id").and_then(Value::as_str).filter(|id| !id.is_empty()) {
        insert_field(&mut out, "id", json!(id));
    }
    apply_message_status(&mut out, item);
    carry_caller(&mut out, item);
    out
}

/// Flatten a namespaced `function_call` history item to its lowered flat name.
fn flatten_namespaced_history_call(item: &mut Value) -> bool {
    let Some(namespace) = item
        .get("namespace")
        .and_then(Value::as_str)
        .filter(|namespace| !namespace.is_empty())
        .map(str::to_owned)
    else {
        return false;
    };
    let member = item.get("name").and_then(Value::as_str).unwrap_or_default();
    let flat = namespace_member_name(&namespace, member);
    if let Some(object) = item.as_object_mut() {
        object.insert("name".to_owned(), json!(flat));
        object.remove("namespace");
    }
    true
}

/// Copy a preserved item id onto a lowered history `function_call`, translating a
/// `ctc_`/`sh_` prefix to `fc_`.
fn apply_function_call_item_id(out: &mut Value, source: &Value) {
    let Some(item_id) = source.get("id").and_then(Value::as_str).filter(|id| !id.is_empty()) else {
        return;
    };
    let translated = item_id
        .strip_prefix("ctc_")
        .or_else(|| item_id.strip_prefix("sh_"))
        .filter(|suffix| !suffix.is_empty())
        .map_or_else(|| item_id.to_owned(), |suffix| format!("fc_{suffix}"));
    insert_field(out, "id", json!(translated));
}

/// Copy a schema-valid `FunctionCallStatus` (`in_progress`, `completed`, or
/// `incomplete`) onto a lowered `function_call`.
///
/// `FunctionToolCall.status` accepts all three values, so an `incomplete` prior
/// call keeps its terminal state across a continuation turn rather than reaching
/// the backend as a status-less call.
fn apply_message_status(out: &mut Value, source: &Value) {
    if let Some(status @ ("completed" | "in_progress" | "incomplete")) = source.get("status").and_then(Value::as_str) {
        insert_field(out, "status", json!(status));
    }
}

/// Carry a schema-valid non-null `caller` from a source tool-call item onto a
/// lowered or restored call.
///
/// `caller` is `ToolCallCaller | null` on `CustomToolCall`, `FunctionShellCall`,
/// and the `FunctionToolCall` they lower to (and restore from), so preserving it
/// keeps the execution context the model attached to the call across lowering and
/// restoration. A null caller is omitted rather than forwarded, matching the
/// `ToolCallCallerParam | null` shape.
fn carry_caller(out: &mut Value, source: &Value) {
    if let Some(caller) = source.get("caller").filter(|caller| !caller.is_null()) {
        insert_field(out, "caller", caller.clone());
    }
}

// -----------------------------------------------------------------------------
// Response restoration
// -----------------------------------------------------------------------------

/// Restore the client's original `tools`/`tool_choice` onto an echoed response
/// from the pre-lowering snapshot, keeping private lowered `function` names out
/// of client-visible output (#1159). Infallible: a `None` echo or a non-object
/// response is a no-op. A `Null` snapshot `tool_choice` means the client sent
/// `null` or omitted `tool_choice`, so the echoed field is normalized to `"auto"`.
pub(crate) fn restore_snapshot_tools(response: &mut Value, echo: Option<&ClientToolEcho>) {
    let (Some(echo), Some(object)) = (echo, response.as_object_mut()) else {
        return;
    };
    object.insert("tools".to_owned(), Value::Array(echo.tools.clone()));
    if echo.tool_choice.is_null() {
        object.insert("tool_choice".to_owned(), Value::String("auto".to_owned()));
    } else {
        object.insert("tool_choice".to_owned(), echo.tool_choice.clone());
    }
}

/// Restore every lowered `function_call` in an echoed response's `output` array
/// to its canonical typed item (#1159). Fallible: `Err(LossyRestore)` on the first
/// lossy item so the caller can fail the response closed. No-op when `output` is
/// absent or not an array.
pub(crate) fn restore_snapshot<'a>(
    response: &mut Value,
    reverse: &'a HashMap<String, LoweredClientTool>,
) -> Result<(), LossyRestore<'a>> {
    let Some(items) = response.get_mut("output").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    for item in items {
        restore_output_item(item, reverse)?;
    }
    Ok(())
}

/// Restore one output item, re-typing a lowered `function_call` when its name is
/// in the reverse map.
pub(crate) fn restore_output_item<'a>(
    item: &mut Value,
    reverse: &'a HashMap<String, LoweredClientTool>,
) -> Result<(), LossyRestore<'a>> {
    if item.get("type").and_then(Value::as_str) != Some("function_call") {
        return Ok(());
    }
    let Some(name) = item.get("name").and_then(Value::as_str) else {
        return Ok(());
    };
    let Some(lowered) = reverse.get(name) else {
        return Ok(());
    };
    match lowered.restore {
        ClientToolRestore::Custom | ClientToolRestore::NamespaceCustom => {
            *item = restore_custom_like(item, lowered).map_err(|()| LossyRestore::new("custom_tool_call", lowered))?;
        },
        ClientToolRestore::Namespace => {
            restore_namespace_call(item, &lowered.original_name, lowered.namespace.as_deref());
        },
        ClientToolRestore::Shell => {
            *item = restore_shell_call(item).map_err(|()| LossyRestore::new("shell_call", lowered))?;
        },
        ClientToolRestore::ToolSearch => {
            *item = restore_tool_search_call(item).map_err(|()| LossyRestore::new("tool_search_call", lowered))?;
        },
    }
    Ok(())
}

/// Unwrap a lowered custom call's `{"input":...}` envelope and validate the decoded
/// value against `format`'s grammar. `Err(())` on a malformed envelope or a decoded
/// patch that violates the grammar — the authoritative, backend-independent guarantee
/// that malformed backend output never becomes a completed call (`Text` always
/// validates). Shared by the buffered and streaming restoration paths.
pub(crate) fn decoded_input(arguments: &str, format: CustomInputFormat) -> Result<String, ()> {
    let input = input_from_arguments_strict(arguments).map_err(|()| {
        tracing::warn!(
            restore_failure = "invalid_arguments_envelope",
            "backend custom tool call could not be restored"
        );
    })?;
    if !custom_input::validate_decoded_input(format, &input) {
        tracing::warn!(
            restore_failure = "input_does_not_match_declared_format",
            format = ?format,
            "backend custom tool call could not be restored"
        );
        return Err(());
    }
    Ok(input)
}

/// Restore a lowered `function_call` to a (possibly namespaced) `custom_tool_call`,
/// selecting the restore by the recipe's kind. Shared by the buffered response pass
/// and the streaming finalizer so both validate the decoded input identically.
pub(crate) fn restore_custom_like(item: &Value, lowered: &LoweredClientTool) -> Result<Value, ()> {
    match lowered.restore {
        ClientToolRestore::NamespaceCustom => restore_namespace_custom_call(
            item,
            &lowered.original_name,
            lowered.namespace.as_deref(),
            lowered.format,
        ),
        _ => restore_custom_call(item, lowered.format),
    }
}

/// Restore a lowered `function_call` to a `custom_tool_call`, failing closed when
/// the backend call lacks a usable `call_id`.
///
/// `CustomToolCall` requires a non-null `call_id`, so a missing, non-string, or
/// blank `call_id` fails closed (like [`restore_shell_call`] and
/// [`restore_tool_search_call`]) rather than emitting a schema-invalid
/// `call_id: null` the client could not map to an output. The freeform `input`
/// stays fail-open (best-effort recovery of the lowered arguments), and a
/// schema-valid `caller` is preserved.
///
/// Unlike [`restore_shell_call`] and [`restore_tool_search_call`], no `status`
/// is copied: `CustomToolCall` defines no `status` property in the OpenAI
/// schema, so carrying the backend `function_call`'s status would emit a
/// noncanonical field. "Preserve status" applies only to target item types that
/// define it.
pub(crate) fn restore_custom_call(item: &Value, format: CustomInputFormat) -> Result<Value, ()> {
    let id = item.get("id").and_then(Value::as_str).unwrap_or_default();
    let arguments = item.get("arguments").and_then(Value::as_str).unwrap_or_default();
    let Some(call_id) = item
        .get("call_id")
        .and_then(Value::as_str)
        .filter(|call_id| !call_id.trim().is_empty())
    else {
        tracing::warn!(
            restore_failure = "missing_call_id",
            "backend custom tool call could not be restored"
        );
        return Err(());
    };
    let input = decoded_input(arguments, format)?;
    let mut out = json!({
        "type": "custom_tool_call",
        "id": custom_public_item_id(id),
        "call_id": call_id,
        "name": item.get("name").cloned().unwrap_or(Value::Null),
        "input": input,
    });
    carry_caller(&mut out, item);
    Ok(out)
}

/// Restore a lowered flat `function_call` to its namespaced form, in place.
pub(crate) fn restore_namespace_call(item: &mut Value, original_name: &str, namespace: Option<&str>) {
    if let Some(object) = item.as_object_mut() {
        object.insert("name".to_owned(), json!(original_name));
        if let Some(namespace) = namespace {
            object.insert("namespace".to_owned(), json!(namespace));
        }
    }
}

/// Restore a lowered flat `function_call` to a namespaced `custom_tool_call`,
/// recovering the member name and `namespace` and unwrapping the freeform input.
///
/// `CustomToolCall` carries an optional `namespace` field, so a namespaced custom
/// member round-trips to a `custom_tool_call` that names both its member and its
/// namespace.
pub(crate) fn restore_namespace_custom_call(
    item: &Value,
    member_name: &str,
    namespace: Option<&str>,
    format: CustomInputFormat,
) -> Result<Value, ()> {
    let mut out = restore_custom_call(item, format)?;
    if let Some(object) = out.as_object_mut() {
        object.insert("name".to_owned(), json!(member_name));
        if let Some(namespace) = namespace {
            object.insert("namespace".to_owned(), json!(namespace));
        }
    }
    Ok(out)
}

/// Parse and validate a lowered shell call's `arguments` into a `shell_call`
/// `action`, failing closed on any shape the backend could not have produced.
///
/// `FunctionShellAction` requires the `timeout_ms` and `max_output_length` keys
/// (both nullable). The lowered function omits them, so a missing optional is
/// normalized to an explicit null to keep the restored action schema-complete.
pub(crate) fn parse_shell_action(arguments: &str) -> Result<Value, ()> {
    let mut action: Value = serde_json::from_str(arguments).ok().ok_or(())?;
    {
        let object = action.as_object().ok_or(())?;
        let commands = object.get("commands").and_then(Value::as_array).ok_or(())?;
        if !commands.iter().all(Value::is_string) {
            return Err(());
        }
        let is_bad_u64 = |field: &str| {
            object
                .get(field)
                .is_some_and(|value| !value.is_null() && value.as_u64().is_none())
        };
        if is_bad_u64("timeout_ms") || is_bad_u64("max_output_length") {
            return Err(());
        }
    }
    if let Some(object) = action.as_object_mut() {
        object.entry("timeout_ms").or_insert(Value::Null);
        object.entry("max_output_length").or_insert(Value::Null);
    }
    Ok(action)
}

/// Restore a lowered `function_call` to a `shell_call` (fail-closed on bad args).
///
/// `FunctionShellCall` requires a non-null `call_id`, so a missing/empty
/// `call_id` fails closed. Every schema-valid `FunctionShellCallStatus`
/// (`in_progress`, `completed`, `incomplete`) is preserved verbatim so the client
/// never executes a call the backend reported as incomplete; an absent or null
/// status defaults to `completed`, while a wrong-typed or unknown status fails
/// closed so a malformed backend call never becomes an executable client call.
pub(crate) fn restore_shell_call(item: &Value) -> Result<Value, ()> {
    let arguments = item.get("arguments").and_then(Value::as_str).unwrap_or_default();
    let action = parse_shell_action(arguments)?;
    let call_id = item
        .get("call_id")
        .and_then(Value::as_str)
        .filter(|call_id| !call_id.trim().is_empty())
        .ok_or(())?;
    let status = restore_call_status(item)?;
    let id = item.get("id").and_then(Value::as_str).unwrap_or_default();
    let mut fields = Map::with_capacity(7);
    fields.insert("type".to_owned(), json!("shell_call"));
    fields.insert("id".to_owned(), json!(shell_public_item_id(id)));
    fields.insert("call_id".to_owned(), json!(call_id));
    fields.insert("action".to_owned(), action);
    // A local shell_call carries its environment so the client-executed
    // classifier recognizes it and mixed-ownership rounds fail closed.
    fields.insert("environment".to_owned(), json!({"type": "local"}));
    fields.insert("status".to_owned(), json!(status));
    let mut out = Value::Object(fields);
    carry_caller(&mut out, item);
    Ok(out)
}

/// Restore a lowered `function_call` to a `tool_search_call` (fail-closed).
///
/// `ToolSearchCall.status` is a required `FunctionCallStatus`, so every valid
/// `in_progress`/`completed`/`incomplete` value is preserved verbatim (absent or
/// null defaults to `completed`); a wrong-typed or unknown status fails closed.
pub(crate) fn restore_tool_search_call(item: &Value) -> Result<Value, ()> {
    let id = item.get("id").and_then(Value::as_str).unwrap_or_default();
    let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or_default();
    if id.trim().is_empty() || call_id.trim().is_empty() {
        return Err(());
    }
    if item.get("namespace").is_some_and(|namespace| !namespace.is_null()) {
        return Err(());
    }
    let status = restore_call_status(item)?;
    let arguments = item.get("arguments").and_then(Value::as_str).unwrap_or_default();
    let arguments: Value = serde_json::from_str(arguments).ok().ok_or(())?;
    let mut out = Map::with_capacity(6);
    out.insert("type".to_owned(), json!("tool_search_call"));
    out.insert("id".to_owned(), json!(tool_search_public_item_id(id)));
    out.insert("call_id".to_owned(), json!(call_id));
    out.insert("execution".to_owned(), json!("client"));
    out.insert("arguments".to_owned(), arguments);
    out.insert("status".to_owned(), json!(status));
    Ok(Value::Object(out))
}

/// Map a backend `function_call` `status` to a schema-valid `FunctionCallStatus`
/// for a restored client-owned call.
///
/// An absent or null status defaults to `completed`; a valid `in_progress`,
/// `completed`, or `incomplete` string is preserved so a non-terminal backend
/// call is never presented to the client as completed; a wrong-typed (non-string)
/// or unknown value fails closed so a malformed call cannot become executable.
pub(crate) fn restore_call_status(item: &Value) -> Result<&'static str, ()> {
    match item.get("status") {
        None | Some(Value::Null) => Ok("completed"),
        Some(Value::String(status)) => match status.as_str() {
            "in_progress" => Ok("in_progress"),
            "completed" => Ok("completed"),
            "incomplete" => Ok("incomplete"),
            _ => Err(()),
        },
        Some(_) => Err(()),
    }
}

/// The private wire envelope a lowered `custom` tool's arguments carry: exactly
/// one string field named `input`. `deny_unknown_fields` makes any extra key a
/// hard parse error so a malformed backend echo cannot leak a private shape.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CustomInputEnvelope {
    /// The single string argument the lowered `custom` tool wraps; unwrapped back
    /// to the plain-string `input` of a canonical `custom_tool_call`.
    input: String,
}

/// Unwrap a lowered `custom` call's `{"input": "<string>"}` arguments envelope
/// back to the plain-string `input` field of a canonical `custom_tool_call`.
///
/// Fail-closed (#1159): returns `Err(())` on invalid JSON, a missing or extra
/// key, or a non-string `input`, so restoration rejects the item rather than
/// leaking the private lowered arguments shape to the client.
pub(crate) fn input_from_arguments_strict(arguments: &str) -> Result<String, ()> {
    match serde_json::from_str::<CustomInputEnvelope>(arguments) {
        Ok(envelope) => Ok(envelope.input),
        Err(_) => Err(()),
    }
}

// -----------------------------------------------------------------------------
// Name + id helpers
// -----------------------------------------------------------------------------

/// Return whether a lowered function name matches the OpenAI schema
/// (`^[a-zA-Z0-9_-]{1,64}$`).
fn is_valid_function_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_FUNCTION_NAME_LEN
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// Return whether the verbatim `agentic_ns__{namespace}__{member}` flattening of
/// this pair re-splits into exactly one `(namespace, member)` pair.
///
/// The verbatim form is injective only while neither component contains the
/// [`NAMESPACE_NAME_DELIMITER`] nor abuts it with a leading or trailing `_`. Either
/// shape admits an alternative split of the same wire name for two *distinct*
/// pairs:
/// - embedded `__`: namespace `a` member `b__c` and namespace `a__b` member `c` both flatten to `agentic_ns__a__b__c`;
/// - boundary `_`: namespace `a` member `_b` and namespace `a_` member `b` both flatten to `agentic_ns__a___b` (the
///   boundary `_` merges with the separator into `___`, which re-splits).
///
/// A pair that fails this test is flattened through the hashed branch of
/// [`namespace_member_name`] rather than rejected. The delimiter is routine in real
/// client traffic — Codex names an MCP tool namespace `mcp__{server}` and its
/// members `mcp__{server}__{tool}` — so reserving it would reject every Codex
/// session that attaches an MCP server.
fn verbatim_flattening_is_injective(namespace: &str, member: &str) -> bool {
    [namespace, member].into_iter().all(|component| {
        !component.contains(NAMESPACE_NAME_DELIMITER) && !component.starts_with('_') && !component.ends_with('_')
    })
}

/// Hash a `(namespace, member)` pair for the hashed branch of
/// [`namespace_member_name`].
///
/// The namespace is length-prefixed so the hashed *input* is injective over
/// distinct pairs. Hashing the flattened `full_name` instead would inherit the very
/// ambiguity this branch exists to resolve: namespace `a` member `b__c` and
/// namespace `a__b` member `c` share a `full_name`, so they would share both the
/// hash and the readable prefix derived from it and collapse onto one wire name.
fn namespace_pair_hash(namespace: &str, member: &str) -> u64 {
    stable_name_hash(&format!("{}:{namespace}:{member}", namespace.len()))
}

/// Flatten a Codex namespace member to its model-visible function name.
///
/// This must be injective across *distinct* `(namespace, member)` pairs: the
/// reverse restoration map, the `tool_choice` rewriter, and the withheld-budget
/// reclaim ([`Lowering::reclaim_withheld`]) all key by the returned wire name, so
/// two distinct members flattening to one name would restore to the wrong item,
/// redirect a forced selector, or miscount the `max_client_tools` cap.
///
/// The readable verbatim form is used only when it both fits
/// [`MAX_FUNCTION_NAME_LEN`] and re-splits unambiguously
/// ([`verbatim_flattening_is_injective`]); every other pair takes the hashed
/// branch, whose [`namespace_pair_hash`] input is injective by construction. The
/// two branches are kept byte-disjoint by the `___` marker: a *verbatim* wire can
/// never contain three consecutive underscores (the prefix ends in `__`, and the
/// branch condition admits only components that neither embed `__` nor abut the
/// separator with a boundary `_`, so every junction is `__` + non-`_`), while a
/// hashed wire always does. Without the marker a verbatim member name set to the
/// forward FNV hex of a longer member's full name collides with that member's
/// hashed wire name (no hash search required).
fn namespace_member_name(namespace: &str, member: &str) -> String {
    let full_name = format!("{NAMESPACE_MEMBER_PREFIX}{namespace}__{member}");
    if full_name.chars().count() <= MAX_FUNCTION_NAME_LEN && verbatim_flattening_is_injective(namespace, member) {
        return full_name;
    }
    let hash = namespace_pair_hash(namespace, member);
    let readable_len = MAX_FUNCTION_NAME_LEN - HASHED_NAMESPACE_MEMBER_SUFFIX_LEN;
    let readable_prefix: String = full_name.chars().take(readable_len).collect();
    format!("{readable_prefix}___{hash:016x}")
}

/// Fail closed on a client-declared top-level `function` or `custom` tool whose name
/// uses the [`NAMESPACE_MEMBER_PREFIX`] this filter reserves for the flat wire names it
/// synthesizes for `namespace` members ([`namespace_member_name`]).
///
/// Every synthesized member name begins with that prefix (a hashed long name still
/// keeps the readable prefix), so a client tool sharing it would collide with a member
/// on the wire. That collision corrupts restoration (the reverse map keys by wire name,
/// so a backend `function_call` could resolve to the wrong typed item) and defeats the
/// `max_client_tools` accounting (a withheld top-level declaration and a discovered
/// namespace member sharing the reserved name would be miscounted as one logical tool,
/// letting distinct tools slip past the cap). Reserving the prefix keeps wire names
/// unique across the top-level/namespace boundary, which is what makes the withheld
/// reclaim ([`Lowering::reclaim_withheld`]) sound to match reloads by wire name alone.
fn reject_reserved_top_level_name(tool: &Value) -> Result<(), FilterAction> {
    if matches!(tool.get("type").and_then(Value::as_str), Some("function" | "custom"))
        && let Some(name) = tool.get("name").and_then(Value::as_str)
        && name.starts_with(NAMESPACE_MEMBER_PREFIX)
    {
        return Err(reject_bad_request(&format!(
            "client tool '{name}' uses the reserved '{NAMESPACE_MEMBER_PREFIX}' namespace prefix"
        )));
    }
    Ok(())
}

/// Fail closed on a client-declared or discovered top-level `function`/`custom`
/// tool whose name is one of the hosted-tool call names a downstream filter
/// silently re-routes by name ([`RESERVED_HOSTED_TOOL_NAMES`]).
///
/// A backend `function_call` named `file_search` is normalized into a hosted
/// `file_search_call` by the agentic loop (`file_search_dispatch`), and one named
/// `web_search` both trips the Chat-Completions web-search collision reject and
/// aliases the proxy's synthesized web-search bridge. Lowering a client tool to
/// either bare name would let a client-owned call be misclassified as hosted. Each
/// downstream re-route is itself gated on a hosted tool being configured, but this
/// filter runs before and independently of that configuration, so it reserves the
/// bare names unconditionally — keeping client-tool isolation robust to pipeline
/// composition rather than dependent on filter placement (§ issue #1206). The set
/// is matched exactly: a name that merely embeds a sentinel (e.g. `web_searcher`)
/// is a legitimate client tool and still lowers.
fn reject_reserved_hosted_tool_name(tool: &Value) -> Result<(), FilterAction> {
    if matches!(tool.get("type").and_then(Value::as_str), Some("function" | "custom"))
        && let Some(name) = tool.get("name").and_then(Value::as_str)
        && RESERVED_HOSTED_TOOL_NAMES.contains(&name)
    {
        return Err(reject_bad_request(&format!(
            "client tool '{name}' collides with the reserved hosted tool name '{name}'"
        )));
    }
    Ok(())
}

/// Derive the public `custom_tool_call` item id from a returned function id.
pub(crate) fn custom_public_item_id(item_id: &str) -> String {
    if item_id.starts_with("ctc_") {
        return item_id.to_owned();
    }
    if let Some(suffix) = item_id.strip_prefix("fc_").filter(|suffix| !suffix.is_empty()) {
        return format!("ctc_{suffix}");
    }
    format!("ctc_{:016x}", stable_name_hash(item_id))
}

/// Derive the public `shell_call` item id from a returned function id.
fn shell_public_item_id(item_id: &str) -> String {
    if item_id.starts_with("sh_") {
        return item_id.to_owned();
    }
    if let Some(suffix) = item_id.strip_prefix("fc_").filter(|suffix| !suffix.is_empty()) {
        return format!("sh_{suffix}");
    }
    format!("sh_{:016x}", stable_name_hash(item_id))
}

/// Derive the public `tool_search_call` item id from a returned function id.
fn tool_search_public_item_id(item_id: &str) -> String {
    if item_id.strip_prefix("tsc_").is_some_and(|suffix| !suffix.is_empty()) {
        return item_id.to_owned();
    }
    if let Some(suffix) = item_id.strip_prefix("fc_").filter(|suffix| !suffix.is_empty()) {
        return format!("tsc_{suffix}");
    }
    format!("tsc_{:016x}", stable_name_hash(&format!("tool_search_item:{item_id}")))
}

/// FNV-1a hash matching the upstream stable name hash.
fn stable_name_hash(value: &str) -> u64 {
    value.bytes().fold(FNV_OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

// -----------------------------------------------------------------------------
// Rejections
// -----------------------------------------------------------------------------

/// Reject a request with an `invalid_request_error` before any upstream call.
fn reject_bad_request(message: &str) -> FilterAction {
    FilterAction::Reject(responses_error_rejection(400, "invalid_request_error", message))
}

/// Reject a lowered name that collides with another declared tool.
fn reject_collision(name: &str) -> FilterAction {
    reject_bad_request(&format!(
        "client tool '{name}' collides with another tool after lowering to a private function declaration"
    ))
}

/// Reject an ambiguous discovered tool: the same `(type, name)` was returned with
/// conflicting definitions across `tool_search` results, so the correct
/// declaration to hoist is ambiguous and lowering fails closed.
fn reject_conflicting_discovery(tool_type: &str, name: &str) -> FilterAction {
    reject_bad_request(&format!(
        "tool_search returned conflicting definitions for the '{tool_type}' tool '{name}'; the discovered tool \
         declaration is ambiguous and cannot be lowered"
    ))
}

/// Reject a lowered function name that is not schema-valid.
fn reject_invalid_name(name: &str) -> FilterAction {
    reject_bad_request(&format!(
        "client tool '{name}' cannot be lowered to a valid function name (must match ^[a-zA-Z0-9_-]{{1,64}}$)"
    ))
}

/// Reject a `tool_choice` selector that names an undeclared client tool.
fn reject_undeclared_choice(name: &str) -> FilterAction {
    reject_bad_request(&format!(
        "tool_choice selects client tool '{name}', but no matching client tool is declared"
    ))
}

/// Reject a `tool_choice` selector that forces a declared tool whose loading is
/// deferred (`defer_loading: true`): it is withheld from the callable set until a
/// `tool_search` discovers it, so it cannot be forced yet.
fn reject_deferred_choice(name: &str) -> FilterAction {
    reject_bad_request(&format!(
        "tool_choice selects client tool '{name}', but its loading is deferred until a tool_search discovers it"
    ))
}

/// Reject a request that lowers more client tools than the configured cap.
fn reject_too_many_tools(max: usize) -> FilterAction {
    reject_bad_request(&format!(
        "request lowers more than the configured maximum of {max} client tools"
    ))
}

/// Reject a `local_shell` tool before any upstream call.
///
/// `local_shell` restores to a distinct `local_shell_call` output shape that is
/// not yet implemented, so it fails closed rather than being forwarded to a
/// function-only backend as an unsupported tool.
fn reject_local_shell_unsupported() -> FilterAction {
    reject_bad_request(
        "local_shell tools are not yet supported on a function-only Responses backend; declare a local shell tool \
         (type \"shell\" with environment.type \"local\") instead",
    )
}

/// Reject a typed client-executed history item this adapter cannot lower.
///
/// `apply_patch_call`/`apply_patch_call_output` and `computer_call`/
/// `computer_call_output` carry structured payloads (patch operations, pending
/// safety checks, screenshot outputs) that cannot round-trip through a
/// `function_call`/`function_call_output` pair, so a continuation carrying them
/// fails closed before any upstream call instead of forwarding them raw to a
/// function-only backend.
fn reject_unlowerable_history_item(item_type: &str) -> FilterAction {
    reject_bad_request(&format!(
        "{item_type} history items cannot be lowered to a function call for a function-only Responses backend; \
         remove them from the conversation history, or ask an administrator to route the continuation to a \
         backend that accepts them"
    ))
}

/// Reject a namespace member this filter cannot lower to a private function.
fn reject_unsupported_namespace_member(namespace: &str, member_type: Option<&str>) -> FilterAction {
    let member_type = member_type.unwrap_or("<missing>");
    reject_bad_request(&format!(
        "namespace '{namespace}' contains an unsupported '{member_type}' member; only function and custom members can \
         be lowered for a function-only Responses backend"
    ))
}

/// Fail closed when a rewritten tool declares a non-null `allowed_callers`
/// restriction: a function-only backend cannot enforce it, so lowering it silently
/// would let a restricted tool become freely callable by the model.
fn reject_if_restricted_callers(tool: &Value, descriptor: &str) -> Result<(), FilterAction> {
    if tool.get("allowed_callers").is_some_and(|callers| !callers.is_null()) {
        return Err(reject_bad_request(&format!(
            "{descriptor} declares allowed_callers, which cannot be enforced once lowered to a private function; \
             remove the restriction or omit the tool"
        )));
    }
    Ok(())
}

/// #1159: streaming client-tool restoration was requested but the
/// `openai_stream_events` logical SSE owner is not in the pipeline, so there is
/// nothing to restore the lowered calls in the stream. Misconfiguration, so a
/// 500 (not a client 4xx): the operator must place `openai_stream_events` before
/// `openai_client_tool_compat` in the inference step.
fn reject_streaming_missing_owner() -> FilterAction {
    FilterAction::Reject(responses_error_rejection(
        500,
        "server_error",
        "openai_stream_events must precede openai_client_tool_compat to restore \
         lowered client tools on the streaming Responses path",
    ))
}

/// A lowered backend call that could not be restored to its canonical typed item.
///
/// Carries both the restoration target's item type and the client's own declared
/// tool name (never the private lowered wire name, which must not reach the
/// client even in an error message; see [`LoweredClientTool::original_name`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LossyRestore<'a> {
    /// The canonical output item type the backend call could not be restored to.
    pub(crate) item_type: &'static str,
    /// The client's own declared tool name, not the private lowered wire name.
    /// Borrowed from the reverse map's `LoweredClientTool` rather than cloned —
    /// a namespace member's declared name has no upper bound, so this error path
    /// copies it only once, at `bounded_display_name`'s rendering boundary.
    pub(crate) original_name: &'a str,
}

impl<'a> LossyRestore<'a> {
    /// Build a lossy-restore failure naming `item_type` and `lowered`'s client-declared
    /// (never private lowered) tool name.
    fn new(item_type: &'static str, lowered: &'a LoweredClientTool) -> Self {
        Self {
            item_type,
            original_name: &lowered.original_name,
        }
    }
}

/// Reject a response whose lowered call cannot be restored losslessly.
fn reject_lossy_restore(failure: &LossyRestore<'_>) -> FilterAction {
    FilterAction::Reject(responses_error_rejection(
        502,
        "server_error",
        &format!(
            "backend returned a {} function call for tool '{}' that cannot be restored losslessly",
            failure.item_type,
            bounded_display_name(failure.original_name)
        ),
    ))
}

/// Bound a client-declared tool name for display in a client-visible error message.
///
/// A top-level tool's name is already bounded by [`is_valid_function_name`]
/// ([`MAX_FUNCTION_NAME_LEN`]), but a `namespace` member's declared name has no
/// such limit ([`ClientToolCompatFilter::lower_namespace_custom_member`] only
/// requires it non-empty) — only the synthesized wire name
/// ([`namespace_member_name`]) is bounded. Truncating here, at the one place
/// that renders a declared name into a 502, keeps that unbounded client input
/// from reaching the response body unbounded.
fn bounded_display_name(name: &str) -> String {
    if name.len() <= MAX_FUNCTION_NAME_LEN {
        return name.to_owned();
    }
    let mut end = MAX_FUNCTION_NAME_LEN.min(name.len());
    while end > 0 && !name.is_char_boundary(end) {
        end -= 1;
    }
    let mut truncated = name.get(..end).unwrap_or_default().to_owned();
    truncated.push('…');
    truncated
}
