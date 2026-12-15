// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Anthropic Messages web-search loop support.

mod streaming;

use std::{borrow::Cow, sync::Arc, time::Instant};

use async_trait::async_trait;
use bytes::Bytes;
use http::header::{ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_TYPE, HeaderValue};
use praxis_filter::{
    BodyAccess, BodyMode, ChainBindingContext, FilterAction, FilterError, FilterPipeline, HttpFilter,
    HttpFilterContext, IterationState, NextIterationBody, Rejection, StreamTerminationCause, SubRequestResponseMode,
    parse_filter_config,
};
use serde::{
    Deserialize, Deserializer,
    de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor},
};
use serde_json::{Value, json};

use super::wire;
use crate::{
    anthropic::messages_to_chat_completions::RESPONSE_RAW_BYTES_KEY,
    callout_identity::{CalloutContextMissing, CalloutIdentity, stage_callout_identity},
    web_search::{
        CalloutContext, SEARCH_UNAVAILABLE, SearchClient, SearchContextSize, SearchOutcome, SearchQueryValidation,
        WebSearchFilterConfig, build_config, format_search_results, validate_search_query,
    },
};

/// Registry name and filter-results namespace.
const FILTER_NAME: &str = "anthropic_web_search";
/// IRR action that re-enters the inference step.
const ACTION_LOOP: &str = "loop";
/// IRR action that returns the current response to the client.
const ACTION_DONE: &str = "done";
/// IRR accumulator entry holding the latest serialized Messages request.
const REQUEST_ACCUMULATOR_KEY: &str = "anthropic_web_search.request";

/// The managed tool name this filter owns in the Anthropic Messages tool list.
/// Matched both when a request *declares* the tool (credential preflight) and
/// when a response *calls* it (managed-search classification).
const MANAGED_TOOL_NAME: &str = "WebSearch";

/// Server-owned search call classified from the accounted previous response.
#[derive(Debug)]
struct PendingSearch {
    /// Anthropic tool-use identifier matched by the result block.
    id: String,
    /// Search query supplied by the model.
    query: String,
}

/// Classification of a buffered Messages response.
enum ResponseDecision {
    /// Return the response to the client unchanged.
    Done,
    /// Execute this server-owned search and re-enter inference.
    Managed(PendingSearch),
    /// Reject a malformed server-owned search call.
    InvalidManagedCall,
    /// Reject a server-owned search call whose query is too large.
    QueryTooLong,
}

/// Initial request fields inspected without materializing the full payload.
#[derive(Deserialize)]
struct RequestEnvelope<'a> {
    /// Whether the client requested streaming.
    stream: Option<bool>,
    /// Declared tools, borrowed and inspected only to detect the managed
    /// [`MANAGED_TOOL_NAME`] tool this filter will drive a callout for.
    #[serde(borrow, default)]
    tools: Vec<RequestTool<'a>>,
    /// The effective tool selection, inspected only to decide whether the managed
    /// tool could actually run this turn (see [`Self::managed_web_search_could_run`]).
    #[serde(borrow, default)]
    tool_choice: Option<ToolChoiceField<'a>>,
}

impl RequestEnvelope<'_> {
    /// Whether the request declares the managed `WebSearch` tool this filter
    /// owns, so a per-user credential preflight applies to it.
    fn declares_managed_web_search(&self) -> bool {
        self.tools
            .iter()
            .any(|tool| tool.name.as_ref().and_then(TextField::as_str) == Some(MANAGED_TOOL_NAME))
    }

    /// Whether the managed `WebSearch` tool could actually be invoked this turn
    /// under the effective `tool_choice`.
    ///
    /// The callout is response-driven: it fires only after the model emits a
    /// `WebSearch` `tool_use`. A `tool_choice` of `none` forbids all tool calls, and
    /// `{"type": "tool", "name": X}` forces exactly tool `X`; in both cases the
    /// managed tool cannot run, so the credential preflight must be skipped to
    /// avoid a spurious 401 (the re-entry check still fails closed if it ever runs).
    /// `auto`, `any`, an absent choice, and unknown shapes stay eligible.
    fn managed_web_search_could_run(&self) -> bool {
        match self.tool_choice.as_ref() {
            None => true,
            Some(ToolChoiceField::Keyword(keyword)) => keyword.as_str() != Some("none"),
            Some(ToolChoiceField::Object(choice)) => match choice.kind.as_ref().and_then(TextField::as_str) {
                Some("none") => false,
                Some("tool") => choice.name.as_ref().and_then(TextField::as_str) == Some(MANAGED_TOOL_NAME),
                _ => true,
            },
        }
    }
}

/// One declared tool from the request, inspected only for its name.
#[derive(Deserialize)]
struct RequestTool<'a> {
    /// Tool name, matched against [`MANAGED_TOOL_NAME`].
    #[serde(borrow)]
    name: Option<TextField<'a>>,
}

/// The request's `tool_choice`, accepting both the object form Anthropic emits and
/// the bare-string keyword the messages converter also tolerates.
#[derive(Deserialize)]
#[serde(untagged)]
enum ToolChoiceField<'a> {
    /// Object form, e.g. `{"type": "auto" | "any" | "none" | "tool", "name": "..."}`.
    Object(#[serde(borrow)] ToolChoiceObject<'a>),
    /// Bare keyword string, or any other non-object value (kept, never fatal).
    Keyword(#[serde(borrow)] TextField<'a>),
}

/// The object form of `tool_choice`, inspected only for its type and named tool.
#[derive(Deserialize)]
struct ToolChoiceObject<'a> {
    /// Selection type: `auto`, `any`, `none`, or `tool`.
    #[serde(rename = "type", borrow)]
    kind: Option<TextField<'a>>,
    /// The tool name forced when `kind` is `tool`.
    #[serde(borrow)]
    name: Option<TextField<'a>>,
}

/// A borrowed JSON string or an ignored value of another type.
#[derive(Deserialize)]
#[serde(untagged)]
enum TextField<'a> {
    /// Borrowed string field, allocating only when JSON escaping requires it.
    Text(#[serde(borrow)] Cow<'a, str>),
    /// Field with a non-string value.
    Other(IgnoredAny),
}

impl TextField<'_> {
    /// Return the string value when this field is a JSON string.
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(value) => Some(value.as_ref()),
            Self::Other(_) => None,
        }
    }
}

/// Borrowed input fields for a candidate managed search.
#[derive(Deserialize)]
struct SearchInput<'a> {
    /// Candidate search query.
    #[serde(borrow)]
    query: Option<TextField<'a>>,
}

/// A parsed search input or an ignored value.
#[derive(Deserialize)]
#[serde(untagged)]
enum InputField<'a> {
    /// Parsed search input.
    Input(#[serde(borrow)] SearchInput<'a>),
    /// Input that could not be parsed as a search input.
    Other(IgnoredAny),
}

/// Borrowed fields from one response content block.
#[derive(Deserialize)]
struct ResponseBlock<'a> {
    /// Content block type.
    #[serde(rename = "type", borrow)]
    kind: Option<TextField<'a>>,
    /// Tool name.
    #[serde(borrow)]
    name: Option<TextField<'a>>,
    /// Tool-use identifier.
    #[serde(borrow)]
    id: Option<TextField<'a>>,
    /// Tool input.
    #[serde(borrow)]
    input: Option<InputField<'a>>,
}

/// A parsed response content block or an ignored value.
#[derive(Deserialize)]
#[serde(untagged)]
enum ContentField<'a> {
    /// Parsed content block.
    Block(#[serde(borrow)] ResponseBlock<'a>),
    /// Content value that could not be parsed as a response block.
    Other(IgnoredAny),
}

/// Response fields inspected before deciding whether IRR should loop.
#[derive(Deserialize)]
struct ResponseEnvelope<'a> {
    /// Anthropic object type.
    #[serde(rename = "type", borrow)]
    kind: Option<TextField<'a>>,
    /// Message role.
    #[serde(borrow)]
    role: Option<TextField<'a>>,
    /// Stop reason.
    #[serde(borrow)]
    stop_reason: Option<TextField<'a>>,
    /// Message content blocks.
    #[serde(borrow)]
    content: Option<Vec<ContentField<'a>>>,
}

/// Re-entry needs owned content. Deserialize it once while retaining the
/// duplicate-field behavior of the borrowed classifier.
#[derive(Deserialize)]
struct ReentryResponseEnvelope<'a> {
    /// Anthropic object type.
    #[serde(rename = "type", borrow)]
    kind: Option<TextField<'a>>,
    /// Message role.
    #[serde(borrow)]
    role: Option<TextField<'a>>,
    /// Stop reason.
    #[serde(borrow)]
    stop_reason: Option<TextField<'a>>,
    /// Owned content blocks that can be moved into the next request.
    content: Option<Vec<TrackedContentValue>>,
}

/// Owned content block with the two validity gates of the borrowed deserializer.
struct TrackedContentValue {
    /// Complete owned JSON value, including fields the classifier ignores.
    value: Value,
    /// A duplicate recognized block field makes `ContentField::Block` fail,
    /// leaving the block ignored by the classifier.
    valid: bool,
    /// A duplicate input query makes `InputField::Input` fail, so a selected
    /// managed call has no valid query.
    input_valid: bool,
}

impl<'de> Deserialize<'de> for TrackedContentValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        TrackedValueSeed {
            scope: TrackedScope::Block,
        }
        .deserialize(deserializer)
    }
}

/// The known fields whose duplication changes typed classification.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TrackedScope {
    /// A response content block.
    Block,
    /// Its `input` object, if present.
    Input,
}

impl TrackedScope {
    /// Return the bit assigned to a field the typed classifier would reject
    /// when duplicated. Unknown fields may still use JSON's last-value rule.
    fn duplicate_mask(self, key: &str) -> u8 {
        match self {
            Self::Block => match key {
                "type" => 1,
                "name" => 2,
                "id" => 4,
                "input" => 8,
                _ => 0,
            },
            Self::Input => u8::from(key == "query"),
        }
    }
}

/// Pass the duplicate-field scope to serde's nested value deserializer.
struct TrackedValueSeed {
    /// The current object's known fields.
    scope: TrackedScope,
}

impl<'de> DeserializeSeed<'de> for TrackedValueSeed {
    type Value = TrackedContentValue;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(TrackedValueVisitor { scope: self.scope })
    }
}

/// Build an owned JSON value and track duplicates in one pass.
struct TrackedValueVisitor {
    /// The current object's known fields.
    scope: TrackedScope,
}

impl TrackedValueVisitor {
    /// Wrap a non-object JSON value with valid duplicate-field gates.
    fn plain(value: Value) -> TrackedContentValue {
        TrackedContentValue {
            value,
            valid: true,
            input_valid: true,
        }
    }
}

impl<'de> Visitor<'de> for TrackedValueVisitor {
    type Value = TrackedContentValue;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value in response content")
    }

    fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(Self::plain(Value::Bool(v)))
    }

    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(Self::plain(Value::from(v)))
    }

    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Self::plain(Value::from(v)))
    }

    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
        let number = serde_json::Number::from_f64(v).ok_or_else(|| E::custom("non-finite JSON number"))?;
        Ok(Self::plain(Value::Number(number)))
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Self::plain(Value::String(v.to_owned())))
    }

    fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(Self::plain(Value::String(v)))
    }

    fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(Self::plain(Value::Null))
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(Self::plain(Value::Null))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut values = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        let mut input_valid = true;
        loop {
            if self.scope == TrackedScope::Block && values.len() == 3 {
                let Some(input) = seq.next_element_seed(TrackedValueSeed {
                    scope: TrackedScope::Input,
                })?
                else {
                    break;
                };
                input_valid &= input.valid;
                values.push(input.value);
            } else {
                let Some(value) = seq.next_element()? else {
                    break;
                };
                values.push(value);
            }
        }
        Ok(TrackedContentValue {
            value: Value::Array(values),
            valid: true,
            input_valid,
        })
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut values = serde_json::Map::new();
        let mut seen = 0_u8;
        let mut valid = true;
        let mut input_valid = true;
        while let Some(key) = map.next_key::<String>()? {
            let mask = self.scope.duplicate_mask(&key);
            if mask != 0 {
                valid &= seen & mask == 0;
                seen |= mask;
            }
            let value = if self.scope == TrackedScope::Block && key == "input" {
                let input = map.next_value_seed(TrackedValueSeed {
                    scope: TrackedScope::Input,
                })?;
                input_valid &= input.valid;
                input.value
            } else {
                map.next_value::<Value>()?
            };
            values.insert(key, value);
        }
        Ok(TrackedContentValue {
            value: Value::Object(values),
            valid,
            input_valid,
        })
    }
}

/// Executes server-owned `WebSearch` tool calls in an Anthropic Messages loop.
///
/// Each provider request is executed through the shared filtered-subrequest
/// executor, which enforces destination authority, DNS/SSRF, TLS/SNI, and
/// `Host` centrally. An optional `outbound_chain` runs operator-managed
/// cross-cutting filters on the callout; when omitted it defaults to an empty
/// inline chain (pure passthrough), so the central protections still apply.
///
/// # YAML
///
/// ```yaml
/// filter: anthropic_web_search
/// provider: you
/// api_key:
///   env_var: WEB_SEARCH_API_KEY
/// ```
///
/// # Full YAML
///
/// ```yaml
/// filter: anthropic_web_search
/// provider: you
/// api_key:
///   env_var: WEB_SEARCH_API_KEY
/// outbound_chain: web_search_outbound
/// default_context_size: medium
/// timeout_ms: 10000
/// max_body_bytes: 67108864
/// max_query_bytes: 8192
/// ```
///
/// # Live demo YAML
///
/// One pipeline serves both buffered (`stream: false`) and streaming
/// (`stream: true`) clients: the filter selects the transport per request from
/// the client's `stream` field, with no operator opt-in.
///
/// The protocol-adaptive example also declares a Chat Completions backend whose
/// `credential_injection` resolves `VLLM_API_KEY` at pipeline-build time, so both
/// `WEB_SEARCH_API_KEY` and `VLLM_API_KEY` must be set for the proxy to start —
/// even for this native-backend demo, which never dials the Chat cluster.
///
/// ```yaml
/// # cargo run -p praxis-test-utils --example anthropic_messages_web_search_mock
/// # WEB_SEARCH_API_KEY="$WEB_SEARCH_API_KEY" VLLM_API_KEY="$VLLM_API_KEY" \
/// #   cargo run -p praxis-ai-proxy -- \
/// #   -c examples/configs/anthropic/full-flow-agentic.yaml
/// # curl http://127.0.0.1:8080/v1/messages \
/// #   -H 'content-type: application/json' \
/// #   -d '{"model":"openai/gpt-oss-20b","max_tokens":1024,"stream":false,"messages":[{"role":"user","content":"Use web search to look up potato, then summarize in one sentence."}],"tools":[{"name":"WebSearch","description":"Search the web","input_schema":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}]}'
/// ```
pub struct AnthropicWebSearchFilter {
    /// Result-count hint passed to the provider.
    default_context_size: SearchContextSize,
    /// Maximum request and response body size buffered by the loop.
    max_body_bytes: usize,
    /// Maximum UTF-8 bytes accepted for one server-managed search query.
    /// Defaults to the shared 8 KiB ceiling; admins may lower it.
    max_query_bytes: usize,
    /// Shared provider client used for You.com callouts.
    search_client: SearchClient,
    /// Prebuilt outbound filter chain each provider request executes through.
    outbound: Arc<FilterPipeline>,
    /// Callout-credential slot id whose per-user secret is required for the
    /// provider callout. `None` uses the shared configured `api_key`.
    user_credential_slot: Option<String>,
    /// Retains the API key file watcher (for a `file`-sourced key) for the
    /// filter's lifetime so rotation keeps publishing; dropping it stops the
    /// watcher. `None` for `value`/`env_var` sources.
    _watch_handle: Option<crate::credential_source::WatchHandle>,
}

impl AnthropicWebSearchFilter {
    /// Create a filter with an isolated subrequest client, binding its
    /// configured outbound chain through `ctx`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] when the configuration is invalid or the
    /// outbound chain cannot be bound.
    pub fn from_chain_binding(
        config: &serde_yaml::Value,
        ctx: &ChainBindingContext<'_>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let client = crate::subrequest::isolated_client(4);
        Self::build(config, client, ctx)
    }

    /// Create a filter with the server's shared subrequest client, binding its
    /// configured outbound chain through `ctx`.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] when the configuration is invalid or the
    /// outbound chain cannot be bound.
    pub fn from_chain_binding_with_client(
        config: &serde_yaml::Value,
        client: crate::subrequest::SubRequestClient,
        ctx: &ChainBindingContext<'_>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        Self::build(config, client, ctx)
    }

    /// Build the filter around the supplied subrequest client, binding the
    /// outbound chain once via [`ChainBindingContext::bind_chain`].
    fn build(
        config: &serde_yaml::Value,
        client: crate::subrequest::SubRequestClient,
        ctx: &ChainBindingContext<'_>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let config: WebSearchFilterConfig = parse_filter_config(FILTER_NAME, config)?;
        // Bind the operator-configured outbound chain. A `Named` reference
        // resolves against the top-level `filter_chains` map; an `Inline`
        // reference embeds directly. The executor seeds and re-pins
        // `filter_ctx.upstream` from the `StagedUpstream` the search client
        // stages, so the chain needs no upstream-selecting filter of its own.
        let outbound = Arc::new(ctx.bind_chain(&config.outbound_chain)?);
        Self::assemble(&config, client, outbound)
    }

    /// Validate the parsed config and assemble the filter around an
    /// already-bound outbound pipeline.
    fn assemble(
        config: &WebSearchFilterConfig,
        client: crate::subrequest::SubRequestClient,
        outbound: Arc<FilterPipeline>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let (validated, watch_handle) = build_config(FILTER_NAME, config)?;
        let search_client = SearchClient::from_config(FILTER_NAME, &validated, client)?;
        Ok(Box::new(Self {
            default_context_size: validated.default_context_size,
            max_body_bytes: validated.max_body_bytes,
            max_query_bytes: validated.max_query_bytes,
            search_client,
            outbound,
            user_credential_slot: validated.user_credential,
            _watch_handle: watch_handle,
        }))
    }

    /// Test-only convenience constructor binding a minimal outbound chain.
    ///
    /// Production registers `anthropic_web_search` as a chain-binding filter and
    /// supplies the operator-configured outbound chain (see
    /// [`from_chain_binding`](Self::from_chain_binding)); unit tests that only
    /// exercise loop logic bind a minimal builtin-only chain, since the
    /// [`FilteredSubrequestExecutor`] seeds the upstream from the search
    /// client's `StagedUpstream` and still enforces destination authority,
    /// DNS/SSRF, TLS/SNI, and `Host` centrally.
    ///
    /// [`FilteredSubrequestExecutor`]: praxis_filter::FilteredSubrequestExecutor
    #[cfg(test)]
    fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let client = crate::subrequest::isolated_client(4);
        Self::from_config_with_client(config, client)
    }

    /// Test-only convenience constructor (shared client, minimal outbound chain).
    ///
    /// See [`from_config`](Self::from_config).
    #[cfg(test)]
    fn from_config_with_client(
        config: &serde_yaml::Value,
        client: crate::subrequest::SubRequestClient,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        // `outbound_chain` is optional, so fixtures that omit it parse via the
        // default. Bind a minimal builtin-only pipeline for tests (the executor
        // still enforces SSRF/TLS/Host regardless of chain contents); private
        // upstreams are permitted so tests can dial loopback mocks.
        let config: WebSearchFilterConfig = parse_filter_config(FILTER_NAME, config)?;
        let outbound = crate::web_search::test_outbound_pipeline()?;
        Self::assemble(&config, client, Arc::new(outbound))
    }

    /// Align the Praxis subrequest response transport with the outbound body.
    ///
    /// An effective `stream: true` request selects the streaming transport so the
    /// terminal Messages response reaches the client incrementally as one coherent
    /// SSE lifecycle, while an absent or `false` `stream` keeps the buffered
    /// transport that accumulates each round and returns one final JSON object.
    /// The choice is captured once here and preserved across web-search re-entry
    /// by the router-owned `IterationState`.
    fn apply_streaming_transport(ctx: &mut HttpFilterContext<'_>, streaming: bool) {
        let mode = if streaming {
            SubRequestResponseMode::Streaming
        } else {
            SubRequestResponseMode::Buffered
        };
        ctx.set_subrequest_response_mode(mode);
    }

    /// Resolve the caller's trusted owner and the operator-required per-user
    /// credential for the web-search callout.
    ///
    /// Projects the caller's [`StateOwner`](crate::state_owner::StateOwner) into
    /// the callout and, when a `user_credential` slot is configured, selects the
    /// matching per-user secret. A configured-but-missing slot fails closed: it
    /// maps to a 401 `authentication_error` [`Rejection`]. Anthropic's error
    /// envelope carries a `type` but no `code`; only the non-secret slot id is
    /// surfaced in the message.
    fn resolve_callout_identity(&self, ctx: &HttpFilterContext<'_>) -> Result<CalloutIdentity, Rejection> {
        stage_callout_identity(ctx, self.user_credential_slot.as_deref()).map_err(
            |CalloutContextMissing::Credential { slot }| {
                wire::error_rejection(
                    401,
                    wire::ErrorType::Authentication,
                    &format!("web search requires the '{slot}' per-user credential, which was not provided"),
                )
            },
        )
    }

    /// Whether this request body is an IRR re-entry (a later agentic round),
    /// distinguished by the router-owned [`IterationState`] carrying the previous
    /// round's response. A fresh, first-round request has none.
    fn is_reentry(ctx: &HttpFilterContext<'_>) -> bool {
        ctx.extensions
            .get::<IterationState>()
            .and_then(|state| state.previous_response.as_ref())
            .is_some()
    }

    /// Preflight the required per-user credential before the first inference
    /// stream begins.
    ///
    /// The re-entry credential check runs only after round 0, by which point
    /// terminal streaming may have already committed HTTP 200 — too late to fail
    /// closed. When the request declares the managed [`MANAGED_TOOL_NAME`] tool
    /// this filter will drive a callout for *and* the effective `tool_choice`
    /// leaves it eligible to run, resolve the slot now so a missing credential is
    /// rejected before any backend round or provider callout runs. The identity is
    /// re-derived at re-entry from the same context, so this only proves presence
    /// and discards its result. A `tool_choice` that makes the managed tool
    /// ineligible skips the preflight so a legitimate request is not falsely
    /// rejected; re-entry still fails closed if the callout ever runs.
    fn preflight_managed_credential(
        &self,
        ctx: &HttpFilterContext<'_>,
        request: &RequestEnvelope<'_>,
    ) -> Result<(), Rejection> {
        if self.user_credential_slot.is_some()
            && request.declares_managed_web_search()
            && request.managed_web_search_could_run()
        {
            self.resolve_callout_identity(ctx)?;
        }
        Ok(())
    }

    /// Execute one pending call, returning the provider outcome.
    ///
    /// A provider failure never rejects the Messages response: the caller
    /// appends a truthful `is_error` tool result so the loop can continue.
    ///
    /// `callout` carries the originating client's attributes and the request's
    /// current outbound depth so the callout's outbound chain sees the real
    /// caller and the executor continues this request's depth accounting.
    async fn execute_pending_search(
        &self,
        callout: CalloutContext,
        pending: &PendingSearch,
        identity: &CalloutIdentity,
    ) -> SearchOutcome {
        self.search_client
            .search(
                &self.outbound,
                callout,
                &pending.query,
                Some(self.default_context_size),
                // Anthropic web-search location translation is out of scope for
                // issue #1548; preserve the current location-free behavior.
                None,
                identity,
            )
            .await
    }

    /// Execute a retained search and replace the IRR request body.
    #[expect(
        clippy::too_many_lines,
        reason = "keeps accounted state access and bounded body replacement adjacent"
    )]
    async fn handle_reentry(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        // A streamed round leaves the IRR buffered response empty, so recover the
        // managed call from the logical stream's reconstruction and reset it for
        // the upcoming round. A buffered round has no logical stream and falls
        // back to the accounted previous response below.
        let reconstructed = ctx
            .extensions
            .get_mut::<streaming::LogicalStream>()
            .and_then(|logical| {
                let reconstructed = logical.take_reconstructed();
                logical.begin_round();
                reconstructed
            });

        let Some(iteration_state) = ctx.extensions.get::<IterationState>() else {
            return Err(FilterError::from(format!(
                "{FILTER_NAME}: IRR iteration state unavailable during re-entry"
            )));
        };
        let request_bytes = iteration_state
            .accumulator
            .get(REQUEST_ACCUMULATOR_KEY)
            .unwrap_or(&iteration_state.original_request.body);

        let (pending, assistant_content) = if let Some(reconstructed) = reconstructed.as_deref() {
            managed_search_from_response(reconstructed, self.max_query_bytes)?
        } else {
            let Some(previous_response) = iteration_state.previous_response.as_ref() else {
                return Err(FilterError::from(format!(
                    "{FILTER_NAME}: previous IRR response unavailable during re-entry"
                )));
            };
            managed_search_from_response(&previous_response.body, self.max_query_bytes)?
        };

        let mut request: Value = match serde_json::from_slice(request_bytes) {
            Ok(value) => value,
            Err(error) => {
                return Err(FilterError::from(format!(
                    "{FILTER_NAME}: retained request parsing failed: {error}"
                )));
            },
        };
        if request.get("messages").and_then(Value::as_array).is_none() {
            return Ok(FilterAction::Reject(wire::error_rejection(
                400,
                wire::ErrorType::InvalidRequest,
                "messages must be an array for web search re-entry",
            )));
        }
        // Capture the caller's attributes and this request's outbound depth
        // before mutating the context so the callout's outbound chain sees the
        // real client and the executor continues this request's depth accounting.
        let callout = CalloutContext::from_filter_context(ctx);
        // PR1 (issue #880) Task 10: project the caller's trusted owner into the
        // web-search callout and select the operator-required per-user credential.
        // A configured-but-missing slot fails closed with a 401
        // `authentication_error` terminal before any provider callout runs.
        let identity = match self.resolve_callout_identity(ctx) {
            Ok(identity) => identity,
            Err(rejection) => return Ok(FilterAction::Reject(rejection)),
        };
        let outcome = self.execute_pending_search(callout, &pending, &identity).await;
        if let Err(rejection) = append_search_turns(&mut request, assistant_content, pending, &outcome) {
            return Ok(FilterAction::Reject(rejection));
        }
        let rebuilt = serde_json::to_vec(&request)
            .map_err(|error| FilterError::from(format!("{FILTER_NAME}: request serialization failed: {error}")))?;
        // Resolve the caller's original transport intent from the retained request
        // BEFORE the size check. At re-entry `ctx.subrequest_response_mode()` is
        // still Buffered (it is applied below), so branching the oversize rejection
        // on it would misclassify a streaming request whose SSE lifecycle is already
        // committed. Every round talks to the backend with this intent so the
        // terminal round can be streamed the moment it arrives.
        let streaming = request.get("stream").and_then(Value::as_bool).unwrap_or(false);
        if rebuilt.len() > self.max_body_bytes {
            return Ok(Self::reject_oversized_reentry(ctx, streaming));
        }
        let rebuilt = Bytes::from(rebuilt);
        Self::apply_streaming_transport(ctx, streaming);
        let iteration_state = ctx.extensions.get_mut::<IterationState>().ok_or_else(|| {
            FilterError::from(format!(
                "{FILTER_NAME}: IRR iteration state unavailable while retaining request"
            ))
        })?;
        // These `Bytes` clones share one allocation across the accounted state,
        // the next iteration, and the active step body.
        iteration_state
            .accumulator
            .insert(REQUEST_ACCUMULATOR_KEY.to_owned(), rebuilt.clone());
        ctx.extensions.insert(NextIterationBody(rebuilt.clone()));
        ctx.request_headers_to_set
            .push((CONTENT_TYPE, HeaderValue::from_static("application/json")));
        *body = Some(rebuilt);
        Ok(FilterAction::Continue)
    }

    /// Reject a re-entry whose rebuilt request exceeds `max_body_bytes`, matching
    /// the client's response transport.
    ///
    /// A buffered request is not yet committed, so it fails closed with a JSON
    /// `413 invalid_request_error` the client can act on. A streaming request has
    /// already committed a `200 text/event-stream` lifecycle (round 0 forwarded
    /// `message_start`), so a JSON body cannot replace it: this request-phase
    /// rejection makes the re-entry step complete, and the IRR streaming session
    /// drains the rejection's body verbatim as the terminal chunk of the open
    /// stream. Emit one coherent Anthropic `error` SSE event so the client sees a
    /// clean terminal instead of a raw JSON object appended to the SSE stream. The
    /// rejection status is inert once the stream is committed; `Reject` skips the
    /// response phase, so the loop ends without emitting anything further.
    fn reject_oversized_reentry(ctx: &mut HttpFilterContext<'_>, streaming: bool) -> FilterAction {
        if !streaming {
            return FilterAction::Reject(wire::error_rejection(
                413,
                wire::ErrorType::InvalidRequest,
                "Web search request body exceeds a size limit set by the platform administrator.",
            ));
        }
        // Poison the logical stream so any later read observes the terminal state;
        // the committed SSE headers already fix the content type, so the inert 413
        // status only records the payload-too-large intent.
        if let Some(logical) = ctx.extensions.get_mut::<streaming::LogicalStream>() {
            logical.fail();
        }
        FilterAction::Reject(
            Rejection::status(413)
                .with_header("content-type", "text/event-stream")
                .with_body(Bytes::from(streaming::error_event_bytes(
                    &streaming::StreamError::ReentryTooLarge,
                ))),
        )
    }

    /// Accumulate-then-classify a buffered (`stream: false`) round.
    ///
    /// The buffered subrequest transport delivers the whole model response in one
    /// call at `end_of_stream`, so the round is classified from the complete body.
    fn on_buffered_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }

        // Re-apply the response byte ceiling that the static `StreamBuffer`
        // response mode used to enforce. `response_body_mode()` now advertises
        // `Stream` so this filter can compose in a streaming-capable step, which
        // drops the executor's per-filter response cap — only the router's larger
        // ceiling would otherwise bound a buffered round. Reject an oversized
        // model response here instead of buffering it; the streaming path enforces
        // the same ceiling through `streaming::LogicalStream`.
        //
        // Enforce the ceiling on BOTH the raw upstream size and the body observed
        // here, because a translation filter composed below this loop runs first on
        // the response path and can change the size in either direction:
        //   * it can SHRINK an oversized upstream error into a small Anthropic envelope, hiding a raw round that
        //     exceeds the limit — so measure the pre-transform byte count the translator records; and
        //   * it can EXPAND a Chat Completions response into a larger Anthropic message, so the body actually buffered
        //     here can exceed the limit even when the raw round did not — so measure the observed length too.
        // With no translator (a native Anthropic backend delivers the raw body here)
        // the metadata is absent and both fall back to the same observed length.
        let observed_len = body.as_ref().map_or(0, Bytes::len);
        let raw_len = ctx
            .filter_metadata
            .get(RESPONSE_RAW_BYTES_KEY)
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(observed_len);
        if raw_len > self.max_body_bytes || observed_len > self.max_body_bytes {
            return Ok(FilterAction::Reject(wire::error_rejection(
                502,
                wire::ErrorType::Api,
                "Web search upstream response exceeds a size limit set by the platform administrator.",
            )));
        }
        self.classify_buffered_round(ctx, body)
    }

    /// Map a fully-buffered round body to its loop decision and matching action.
    fn classify_buffered_round(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        if !is_success_response(ctx) {
            set_action(ctx, ACTION_DONE)?;
            return Ok(FilterAction::Continue);
        }
        match body.as_deref().map_or(ResponseDecision::Done, |bytes| {
            classify_response(bytes, self.max_query_bytes)
        }) {
            ResponseDecision::Done => set_action(ctx, ACTION_DONE)?,
            ResponseDecision::Managed(_) => set_action(ctx, ACTION_LOOP)?,
            ResponseDecision::InvalidManagedCall => {
                return Ok(FilterAction::Reject(wire::error_rejection(
                    400,
                    wire::ErrorType::InvalidRequest,
                    "WebSearch tool use requires a non-empty id and input.query",
                )));
            },
            ResponseDecision::QueryTooLong => {
                return Ok(FilterAction::Reject(wire::error_rejection(
                    400,
                    wire::ErrorType::InvalidRequest,
                    &format!("WebSearch input.query must not exceed {} bytes", self.max_query_bytes),
                )));
            },
        }
        Ok(FilterAction::Continue)
    }

    /// Forward one terminal-streaming response chunk and drive the loop decision.
    ///
    /// The cross-round [`streaming::LogicalStream`] lives in `ctx.extensions` so
    /// it survives IRR re-entry: text frames are forwarded incrementally, the
    /// managed `WebSearch` block is suppressed, and a single terminal
    /// `message_delta` / `message_stop` lifecycle is emitted only when the loop
    /// finishes. Every framing failure is fail-closed to one terminal `error`
    /// event so no raw upstream bytes leak into the transformed stream.
    fn on_streaming_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        // A transport-level failure (connect/IO fault, circuit trip, admission or
        // idle timeout, deadline, or byte-ceiling breach) surfaces as a Praxis
        // stream termination during the completion hook (empty body, end of
        // stream). Convert it into one terminal error event and mark it handled;
        // otherwise the router discards the completion output and the client
        // stream ends in an abrupt EOF.
        if let Some(cause) = ctx.stream_termination().map(praxis_filter::StreamTermination::cause) {
            return handle_stream_termination(ctx, body, cause);
        }

        // Only a 2xx, identity-encoded upstream stream is a Messages SSE
        // lifecycle we can transform. A non-2xx status or a content-encoded body
        // cannot be parsed as UTF-8 Messages events.
        //
        // The IRR streaming body phase leaves `ctx.response_header` unset, so the
        // status and encoding cannot be re-read here. `on_response` inspects the
        // still-populated header once per round and records `UntransformableRound`
        // when the round is not a transformable lifecycle; declining on that
        // marker keeps a non-2xx or compressed round — including the initial
        // round, whose raw status and body must pass through unchanged — from
        // being parsed as events.
        if ctx.extensions.get::<UntransformableRound>().is_some() {
            return decline_untransformable_round(ctx, body, end_of_stream);
        }

        let reentry = router_reentry(ctx);
        let chunk = body.take();
        let logical = ctx.extensions.get_or_insert_with(|| {
            streaming::LogicalStream::new(self.max_body_bytes, self.max_body_bytes, self.max_query_bytes)
        });
        if logical.has_failed() {
            // The stream already failed closed: drop remaining upstream bytes so
            // exactly one terminal error reaches the client.
            *body = None;
            return Ok(FilterAction::Continue);
        }

        let (output, action) =
            drive_streaming_chunk(logical, chunk.as_deref().unwrap_or_default(), end_of_stream, reentry);
        *body = (!output.is_empty()).then(|| Bytes::from(output));
        if let Some(action) = action {
            set_action(ctx, action)?;
        }
        Ok(FilterAction::Continue)
    }
}

#[async_trait]
impl HttpFilter for AnthropicWebSearchFilter {
    fn name(&self) -> &'static str {
        "anthropic_web_search"
    }

    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut FilterPipeline)) {
        if let Some(pipeline) = Arc::get_mut(&mut self.outbound) {
            visitor(pipeline);
        } else {
            debug_assert!(
                false,
                "anthropic_web_search outbound pipeline must be uniquely owned during configuration"
            );
        }
    }

    fn referenced_files(&self) -> Vec<std::path::PathBuf> {
        self.outbound.referenced_files()
    }

    fn apply_insecure_options(&self, options: &praxis_core::config::InsecureOptions) {
        self.outbound.apply_insecure_options(options);
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer {
            max_bytes: Some(self.max_body_bytes),
        }
    }

    fn response_body_access(&self) -> BodyAccess {
        // The streaming path rewrites the SSE body incrementally; the buffered
        // path inspects the accumulated response. Both need write access to the
        // response body, so the access is declared unconditionally — the transport
        // is chosen per request, not by config.
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn response_body_mode(&self) -> BodyMode {
        // Always advertise incremental delivery so this filter can compose in a
        // streaming-capable step: a streaming-capable response pipeline may not
        // statically declare `StreamBuffer`. A non-streaming request instead
        // selects the buffered subrequest transport per request (see
        // `apply_streaming_transport`), which accumulates each round's response.
        BodyMode::Stream
    }

    fn may_select_streaming_subrequest_response(&self) -> bool {
        // Always advertise the capability: the transport follows the client's
        // effective `stream` field, chosen per request. There is no operator
        // opt-in. A runtime guard in Praxis still validates the actual streaming
        // terminal action.
        true
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        // Strip client-negotiated content coding so every backend round returns
        // identity-encoded bytes. A compressed SSE stream cannot be parsed into
        // Messages events, and a compressed buffered body cannot be classified;
        // stripping here keeps both the streaming and buffered loops working.
        ctx.request_headers_to_remove.push(ACCEPT_ENCODING);
        Ok(FilterAction::Continue)
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }

        if Self::is_reentry(ctx) {
            return self.handle_reentry(ctx, body).await;
        }

        let Some(bytes) = body.as_deref() else {
            return Ok(FilterAction::Continue);
        };
        if bytes.len() > self.max_body_bytes {
            return Ok(FilterAction::Reject(wire::error_rejection(
                413,
                wire::ErrorType::InvalidRequest,
                "Web search request body exceeds a size limit set by the platform administrator.",
            )));
        }
        let request: RequestEnvelope<'_> = match serde_json::from_slice(bytes) {
            Ok(value) => value,
            Err(_) => return Ok(FilterAction::Continue),
        };
        let streaming = request.stream == Some(true);
        if let Err(rejection) = self.preflight_managed_credential(ctx, &request) {
            return Ok(FilterAction::Reject(rejection));
        }
        Self::apply_streaming_transport(ctx, streaming);

        Ok(FilterAction::Continue)
    }

    async fn on_response(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        // The IRR runs the response-header phase once per streaming round with
        // `ctx.response_header` populated, then clears it before the streaming
        // body phase. Record here whether this round can be transformed as a
        // Messages SSE lifecycle so the body phase — which no longer sees the
        // status or encoding — declines an untransformable round instead of
        // parsing non-SSE bytes as events. The marker is re-evaluated every
        // round, so a success round clears any marker left by a prior one. Only
        // the streaming body phase reads this marker; a buffered round reads the
        // response status directly and ignores it.
        if !is_success_response(ctx) || response_is_encoded(ctx) {
            ctx.extensions.insert(UntransformableRound);
        } else {
            ctx.extensions.remove::<UntransformableRound>();
        }
        Ok(FilterAction::Continue)
    }

    async fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        // A streamed round (effective `stream: true`) is transformed
        // incrementally; a buffered round keeps the accumulate-then-classify path.
        // The transport was selected per request in `on_request_body`.
        if ctx.subrequest_response_mode() == SubRequestResponseMode::Streaming {
            return self.on_streaming_response_body(ctx, body, end_of_stream);
        }
        self.on_buffered_response_body(ctx, body, end_of_stream)
    }
}

/// Marks the current streaming round as untransformable (non-2xx status or
/// content-encoded body), recorded in the response-header phase.
///
/// The IRR streaming body phase leaves `ctx.response_header` unset, so the
/// status and encoding cannot be re-checked there. [`on_response`] inspects the
/// still-populated header once per round and records this marker when the round
/// cannot be parsed as a Messages SSE lifecycle; the streaming body phase reads
/// it to decline the round instead of parsing non-SSE bytes as events.
///
/// [`on_response`]: AnthropicWebSearchFilter::on_response
struct UntransformableRound;

/// Whether the current upstream response may contain a managed call.
///
/// Reads `ctx.response_header`, which the buffered response path populates but
/// the IRR streaming body phase leaves unset; an absent header is treated as a
/// success so a streamed round is transformed rather than declined.
fn is_success_response(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.response_header
        .as_ref()
        .is_none_or(|response| response.status.is_success())
}

/// Whether the upstream response carries a `Content-Encoding` header.
///
/// Like [`is_success_response`], this reads `ctx.response_header`; it reports
/// `false` when the header is absent (including the IRR streaming body phase).
fn response_is_encoded(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.response_header
        .as_ref()
        .is_some_and(|response| response.headers.contains_key(CONTENT_ENCODING))
}

/// Handle a non-2xx or content-encoded upstream response on the streaming path.
///
/// Round 0 (no started [`streaming::LogicalStream`]): the client has not yet
/// seen any transformed SSE bytes, so the raw upstream response is passed
/// through untouched and the loop ends — the upstream status and body are the
/// whole client-visible response.
///
/// A later round (a stream that has already forwarded `message_start`): the
/// client is mid-stream on a committed 200 SSE lifecycle, so raw non-2xx or
/// compressed bytes cannot be forwarded without corrupting it. The stream fails
/// closed to one terminal `error` event, drops the untransformable upstream
/// body, and ends the loop.
fn decline_untransformable_round(
    ctx: &mut HttpFilterContext<'_>,
    body: &mut Option<Bytes>,
    end_of_stream: bool,
) -> Result<FilterAction, FilterError> {
    if let Some(logical) = ctx.extensions.get_mut::<streaming::LogicalStream>()
        && logical.has_started()
    {
        let terminal = (!logical.has_failed()).then(|| {
            logical.fail();
            streaming::error_event_bytes(&streaming::StreamError::UpstreamUnprocessable)
        });
        *body = terminal.map(Bytes::from);
        set_action(ctx, ACTION_DONE)?;
        return Ok(FilterAction::Continue);
    }
    if end_of_stream {
        set_action(ctx, ACTION_DONE)?;
    }
    Ok(FilterAction::Continue)
}

/// Map a Praxis stream-termination cause to the fail-closed [`streaming::StreamError`]
/// forwarded as the terminal `error` event.
///
/// A transport-level deadline reuses the deadline message so the client sees a
/// consistent reason whether the deadline lapses before re-entry or mid-stream;
/// every other abnormal cause folds into [`streaming::StreamError::UpstreamTerminated`].
/// The arms are explicit so a new Praxis cause forces a compile error here rather
/// than silently mapping to a generic message.
fn termination_stream_error(cause: StreamTerminationCause) -> streaming::StreamError {
    match cause {
        StreamTerminationCause::DeadlineExceeded => streaming::StreamError::DeadlineExceeded,
        StreamTerminationCause::AdmissionTimeout
        | StreamTerminationCause::CircuitOpen
        | StreamTerminationCause::Connect
        | StreamTerminationCause::IdleTimeout
        | StreamTerminationCause::Io
        | StreamTerminationCause::Filter
        | StreamTerminationCause::ResponseTooLarge => streaming::StreamError::UpstreamTerminated,
    }
}

/// Convert an abnormal Praxis stream termination into one terminal `error` event
/// and mark it handled so the router forwards the completion bytes.
///
/// The IRR runs the completion body hook with an empty body at `end_of_stream`
/// after inserting a [`StreamTermination`]; unless the filter both emits a
/// terminal sequence and calls [`mark_stream_termination_handled`], the router
/// discards the completion output and the client sees an abrupt EOF.
///
/// A logical stream that already failed closed keeps its single terminal (no
/// second `error` event); a termination before any bytes still emits one
/// terminal so the client learns why the stream ended.
///
/// [`StreamTermination`]: praxis_filter::StreamTermination
/// [`mark_stream_termination_handled`]: HttpFilterContext::mark_stream_termination_handled
fn handle_stream_termination(
    ctx: &mut HttpFilterContext<'_>,
    body: &mut Option<Bytes>,
    cause: StreamTerminationCause,
) -> Result<FilterAction, FilterError> {
    let error = termination_stream_error(cause);
    let already_terminal = ctx
        .extensions
        .get_mut::<streaming::LogicalStream>()
        .is_some_and(|logical| {
            let failed = logical.has_failed();
            logical.fail();
            failed
        });
    *body = (!already_terminal).then(|| Bytes::from(streaming::error_event_bytes(&error)));
    ctx.mark_stream_termination_handled();
    set_action(ctx, ACTION_DONE)?;
    Ok(FilterAction::Continue)
}

/// Whether the router can open another inference round, and if not, why.
///
/// The IRR owns the open-next step and exposes no terminal-failure hook, so a
/// re-entry it would refuse surfaces as an abrupt EOF. A managed round detects
/// the deterministic refusal conditions here and terminates with a coherent
/// error instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reentry {
    /// The router has iteration and deadline headroom to open the next round.
    Available,
    /// Re-entering would meet the router's iteration ceiling.
    IterationCeiling,
    /// The router's deadline has elapsed; opening the next round would fail.
    DeadlineExceeded,
}

/// Classify whether the router can open another inference round after this one.
///
/// Re-entering inference produces the next round at `iteration + 1`; the IRR
/// checks the iteration ceiling before the deadline when opening a step, so this
/// mirrors that precedence: an exhausted ceiling reports [`Reentry::IterationCeiling`]
/// even when the deadline has also elapsed. The deadline check mirrors the IRR's
/// `open_step`, which refuses to open once no time remains.
fn reentry_from_state(iteration: u32, max_iterations: u32, deadline: Instant, now: Instant) -> Reentry {
    if iteration.saturating_add(1) >= max_iterations {
        Reentry::IterationCeiling
    } else if deadline.checked_duration_since(now).unwrap_or_default().is_zero() {
        Reentry::DeadlineExceeded
    } else {
        Reentry::Available
    }
}

/// Resolve the router's re-entry capacity from the current IRR state.
///
/// Absent IRR state (a non-routed unit context) the loop keeps its existing
/// behavior and re-enters.
fn router_reentry(ctx: &HttpFilterContext<'_>) -> Reentry {
    ctx.extensions
        .get::<IterationState>()
        .map_or(Reentry::Available, |state| {
            reentry_from_state(
                state.iteration(),
                state.max_iterations(),
                state.deadline(),
                Instant::now(),
            )
        })
}

/// Drive one terminal-streaming chunk through the cross-round logical stream.
///
/// Returns the client-visible bytes to forward and, once the round completes at
/// `end_of_stream`, the IRR action to publish. Every framing failure is folded
/// into a single terminal `error` event so no raw upstream bytes leak downstream.
///
/// `reentry` reports whether the router can open the next round. A managed round
/// that wants to re-enter when the router would refuse is terminated with a
/// coherent error rather than an [`ACTION_LOOP`] the IRR would fail to open —
/// which would otherwise abort the client stream with an abrupt EOF. The two
/// deterministic refusals are detected proactively: the iteration ceiling maps
/// to [`streaming::StreamError::IterationLimit`] and an elapsed deadline to
/// [`streaming::StreamError::DeadlineExceeded`]. A transport-level failure that
/// aborts an already-committed round's body — a connect/IO fault, circuit trip,
/// admission or idle timeout, deadline, or byte-ceiling breach — instead surfaces
/// as a Praxis stream termination and is converted into a terminal error by
/// [`handle_stream_termination`]. The residual gap in praxis 0.5.4 is the failure
/// to *open* the next round after an [`ACTION_LOOP`]: that transition commits no
/// response body, so it runs no completion hook and still ends the client stream
/// in an abrupt EOF — the IRR driver owns the open-next step and exposes no
/// terminal-failure hook, the same upstream limitation documented for the OpenAI
/// Responses loop.
fn drive_streaming_chunk(
    logical: &mut streaming::LogicalStream,
    chunk: &[u8],
    end_of_stream: bool,
    reentry: Reentry,
) -> (Vec<u8>, Option<&'static str>) {
    let mut output = Vec::new();
    let forwarded = match logical.on_chunk(chunk, end_of_stream) {
        Ok(forwarded) => forwarded,
        Err(error) => {
            output.extend_from_slice(&streaming::error_event_bytes(&error));
            return (output, Some(ACTION_DONE));
        },
    };
    output.extend_from_slice(&forwarded);
    if !end_of_stream {
        return (output, None);
    }
    let (terminal, action) = finish_streaming_round(logical, reentry);
    output.extend_from_slice(&terminal);
    (output, Some(action))
}

/// Resolve a completed round into terminal bytes and the IRR action to publish.
///
/// A round that wants to re-enter when the router would refuse the next step is
/// turned into a coherent terminal error rather than an [`ACTION_LOOP`] the IRR
/// would fail to open: an iteration ceiling maps to
/// [`streaming::StreamError::IterationLimit`] and an elapsed deadline to
/// [`streaming::StreamError::DeadlineExceeded`]. Every framing failure is
/// likewise folded into a single terminal `error` event.
fn finish_streaming_round(logical: &mut streaming::LogicalStream, reentry: Reentry) -> (Vec<u8>, &'static str) {
    match logical.finish_round() {
        Ok(streaming::FinishOutcome {
            action: streaming::RoundAction::Loop,
            ..
        }) => match reentry {
            Reentry::Available => (Vec::new(), ACTION_LOOP),
            Reentry::IterationCeiling => (
                streaming::error_event_bytes(&streaming::StreamError::IterationLimit),
                ACTION_DONE,
            ),
            Reentry::DeadlineExceeded => (
                streaming::error_event_bytes(&streaming::StreamError::DeadlineExceeded),
                ACTION_DONE,
            ),
        },
        Ok(streaming::FinishOutcome {
            action: streaming::RoundAction::Done,
            terminal,
        }) => (terminal, ACTION_DONE),
        Err(error) => (streaming::error_event_bytes(&error), ACTION_DONE),
    }
}

/// Select a sole, well-formed server-owned search call.
fn classify_response(response_bytes: &[u8], max_query_bytes: usize) -> ResponseDecision {
    let Ok(response) = serde_json::from_slice::<ResponseEnvelope<'_>>(response_bytes) else {
        return ResponseDecision::Done;
    };
    let tools = response.content.as_deref().into_iter().flatten().filter_map(|field| {
        let ContentField::Block(block) = field else {
            return None;
        };
        if block.kind.as_ref().and_then(TextField::as_str) != Some("tool_use") {
            return None;
        }
        Some(ToolCall {
            name: block.name.as_ref().and_then(TextField::as_str),
            id: block.id.as_ref().and_then(TextField::as_str),
            query: block.input.as_ref().and_then(|input| match input {
                InputField::Input(input) => input.query.as_ref().and_then(TextField::as_str),
                InputField::Other(_) => None,
            }),
        })
    });
    classify_tool_calls(
        response.kind.as_ref().and_then(TextField::as_str),
        response.role.as_ref().and_then(TextField::as_str),
        response.stop_reason.as_ref().and_then(TextField::as_str),
        tools,
        max_query_bytes,
    )
}

/// Candidate `tool_use` fields borrowed from either response representation.
struct ToolCall<'a> {
    /// Candidate tool name.
    name: Option<&'a str>,
    /// Candidate tool-use ID.
    id: Option<&'a str>,
    /// Candidate query if its input object is valid.
    query: Option<&'a str>,
}

/// Apply the same managed-search decision to borrowed and owned responses.
fn classify_tool_calls<'a>(
    kind: Option<&'a str>,
    role: Option<&'a str>,
    stop_reason: Option<&'a str>,
    tools: impl Iterator<Item = ToolCall<'a>>,
    max_query_bytes: usize,
) -> ResponseDecision {
    if kind != Some("message")
        || role != Some("assistant")
        // vLLM's Messages-compatible endpoint currently labels otherwise
        // valid tool-use responses as `end_turn`.
        || !matches!(stop_reason, Some("tool_use" | "end_turn"))
    {
        return ResponseDecision::Done;
    }
    let mut tools = tools;
    let Some(tool) = tools.next() else {
        return ResponseDecision::Done;
    };
    if tools.next().is_some() {
        return ResponseDecision::Done;
    }
    if tool.name != Some(MANAGED_TOOL_NAME) {
        return ResponseDecision::Done;
    }
    let Some(id) = tool.id.filter(|value| !value.is_empty()) else {
        return ResponseDecision::InvalidManagedCall;
    };
    // Shared query policy (issue #1145): trim, reject blank, and bound the
    // UTF-8 size before the query reaches the provider request.
    let query = match tool.query.map(|query| validate_search_query(query, max_query_bytes)) {
        Some(SearchQueryValidation::Valid(query)) => query,
        Some(SearchQueryValidation::Blank) | None => return ResponseDecision::InvalidManagedCall,
        Some(SearchQueryValidation::Oversized) => return ResponseDecision::QueryTooLong,
    };
    let id = id.to_owned();
    let query = query.to_owned();
    ResponseDecision::Managed(PendingSearch { id, query })
}

/// Recover the managed call and complete content from the accounted response.
fn managed_search_from_response(
    response_bytes: &[u8],
    max_query_bytes: usize,
) -> Result<(PendingSearch, Vec<Value>), FilterError> {
    let missing_call = || {
        FilterError::from(format!(
            "{FILTER_NAME}: previous response no longer contains a managed WebSearch call"
        ))
    };
    let response: ReentryResponseEnvelope<'_> =
        serde_json::from_slice(response_bytes).map_err(|_error| missing_call())?;
    let tools = response
        .content
        .as_deref()
        .into_iter()
        .flatten()
        .filter_map(reentry_tool_call);
    let ResponseDecision::Managed(pending) = classify_tool_calls(
        response.kind.as_ref().and_then(TextField::as_str),
        response.role.as_ref().and_then(TextField::as_str),
        response.stop_reason.as_ref().and_then(TextField::as_str),
        tools,
        max_query_bytes,
    ) else {
        return Err(missing_call());
    };
    let assistant_content = tracked_assistant_content(response.content)?;
    Ok((pending, assistant_content))
}

/// Recover the complete assistant content from the accounted response.
fn tracked_assistant_content(content: Option<Vec<TrackedContentValue>>) -> Result<Vec<Value>, FilterError> {
    content
        .map(|content| content.into_iter().map(|field| field.value).collect())
        .ok_or_else(|| {
            FilterError::from(format!(
                "{FILTER_NAME}: previous response content unavailable during re-entry"
            ))
        })
}

/// Borrow tool fields from the owned content only when the typed classifier
/// would have accepted this block.
fn reentry_tool_call(field: &TrackedContentValue) -> Option<ToolCall<'_>> {
    if !field.valid {
        return None;
    }
    let (kind, name, id, input) = match &field.value {
        Value::Object(block) => (
            block.get("type").and_then(Value::as_str),
            block.get("name").and_then(Value::as_str),
            block.get("id").and_then(Value::as_str),
            block.get("input"),
        ),
        Value::Array(block) => {
            let [kind, name, id, input] = block.as_slice() else {
                return None;
            };
            (kind.as_str(), name.as_str(), id.as_str(), Some(input))
        },
        _ => return None,
    };
    if kind != Some("tool_use") {
        return None;
    }
    let query = if field.input_valid { reentry_query(input) } else { None };
    Some(ToolCall { name, id, query })
}

/// Read a query from either map or sequence form of Serde's `SearchInput`.
fn reentry_query(input: Option<&Value>) -> Option<&str> {
    match input? {
        Value::Object(input) => input.get("query").and_then(Value::as_str),
        Value::Array(input) => match input.as_slice() {
            [query] => query.as_str(),
            _ => None,
        },
        _ => None,
    }
}

/// Append the assistant tool call and matching user result block.
fn append_search_turns(
    request: &mut Value,
    assistant_content: Vec<Value>,
    pending: PendingSearch,
    outcome: &SearchOutcome,
) -> Result<(), Rejection> {
    let Some(messages) = request.get_mut("messages").and_then(Value::as_array_mut) else {
        return Err(wire::error_rejection(
            400,
            wire::ErrorType::InvalidRequest,
            "messages must be an array for web search re-entry",
        ));
    };
    let PendingSearch { id, query: _ } = pending;
    let mut assistant_turn = serde_json::Map::new();
    assistant_turn.insert("role".to_owned(), Value::String("assistant".to_owned()));
    assistant_turn.insert("content".to_owned(), Value::Array(assistant_content));
    messages.push(Value::Object(assistant_turn));
    messages.push(build_tool_result_turn(&id, outcome));
    if let Some(tool_choice) = request.get_mut("tool_choice") {
        match tool_choice {
            Value::Object(tool_choice) => {
                tool_choice.insert("type".to_owned(), Value::String("auto".to_owned()));
                tool_choice.remove("name");
            },
            other => *other = json!({"type":"auto"}),
        }
    }
    Ok(())
}

/// Build the user turn carrying the search tool result.
///
/// A provider failure yields a truthful `is_error` result carrying the bounded
/// [`SEARCH_UNAVAILABLE`] message so the loop continues; a successful empty
/// search reports `No search results found.` without `is_error`.
fn build_tool_result_turn(tool_use_id: &str, outcome: &SearchOutcome) -> Value {
    match outcome {
        SearchOutcome::Results(results) => {
            let content = if results.is_empty() {
                "No search results found.".to_owned()
            } else {
                format_search_results(results)
            };
            json!({"role":"user","content":[{
                "type":"tool_result","tool_use_id":tool_use_id,"content":content
            }]})
        },
        SearchOutcome::Failed | SearchOutcome::RetainedLimitExceeded => json!({"role":"user","content":[{
            "type":"tool_result","tool_use_id":tool_use_id,"content":SEARCH_UNAVAILABLE,"is_error":true
        }]}),
    }
}

/// Publish the loop decision for the IRR transition table.
fn set_action(ctx: &mut HttpFilterContext<'_>, action: &'static str) -> Result<(), FilterError> {
    ctx.filter_results
        .entry(FILTER_NAME)
        .or_default()
        .set("action", action)?;
    Ok(())
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::needless_pass_by_value,
    clippy::needless_raw_strings,
    clippy::too_many_lines,
    reason = "tests"
)]
mod tests;
