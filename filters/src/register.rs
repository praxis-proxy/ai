// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Public AI filter registration for consumers outside `praxis-ai-proxy`.

use praxis_core::subrequest::SubRequestClient;
use praxis_filter::{ChainBindingContext, FilterRegistry};

#[cfg(feature = "azure-ad-filter")]
use crate::AzureAdFilter;
#[cfg(feature = "gcp-adc-filter")]
use crate::GcpAdcFilter;
#[cfg(feature = "http-callout-filter")]
use crate::HttpCalloutFilter;
#[cfg(feature = "inflight-tracker-filter")]
use crate::InFlightTrackerFilter;
#[cfg(feature = "model-catalog-filter")]
use crate::ModelCatalogFilter;
#[cfg(feature = "aws-sigv4-filter")]
use crate::Sigv4SignFilter;
#[cfg(feature = "token-ceiling-filter")]
use crate::TokenCeilingFilter;
#[cfg(feature = "token-rate-limit-filter")]
use crate::TokenRateLimitFilter;
use crate::{
    A2aFilter, AiGuardrailsFilter, CredentialInjectFilter, ExternalMeteringFilter, IdentityHeaderGuardFilter,
    InFlightRegistry, IntelligentRouteFilter, LlmisvcModelProviderResolverFilter, McpFilter, ModelSelectionFilter,
    ModelToHeaderFilter, ModelToProviderFilter, PromptEnrichFilter, ProviderRouteFilter, StreamUsageInjectFilter,
    TimeToFirstTokenFilter, TokenCountFilter, TokenUsageHeadersFilter, TokenUsageMetricsFilter,
};

/// Register all in-tree AI HTTP filters into `registry`.
///
/// When `subrequest_client` is provided, filters that make HTTP
/// callouts (`ai_guardrails`, `openai_file_resolve`, `openai_web_search_dispatch`,
/// `anthropic_web_search`, `external_metering`) capture the
/// shared client instead of creating isolated per-filter connectors.
///
/// Does not call [`FilterRegistry::with_builtins`].
/// Does not register auto-discovered external filters.
///
/// Pipelines built from this registry must also call
/// [`install_pipeline_extensions`] so the OpenAI store, rehydrate, compaction,
/// and MCP approval filters find their shared response store registry.
pub fn register_ai_filters(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    #[cfg(feature = "token-quota-filter")]
    crate::token_quota::register_factory();
    register_agentic_filters(registry, subrequest_client);
    #[cfg(feature = "aws-sigv4-filter")]
    register_aws_filters(registry);
    #[cfg(feature = "azure-ad-filter")]
    register_azure_filters(registry, subrequest_client);
    register_azure_translation_filters(registry);
    #[cfg(feature = "gcp-adc-filter")]
    register_gcp_filters(registry, subrequest_client);
    register_general_ai_filters(registry);
    #[cfg(feature = "model-catalog-filter")]
    register_model_catalog(registry, subrequest_client);
    register_ai_guardrails(registry, subrequest_client);
    register_external_metering(registry, subrequest_client);
    register_anthropic_filters(registry, subrequest_client);
    register_openai_filters(registry);
    #[cfg(feature = "store")]
    praxis_filter::register_filters!(
        @register registry,
        http "praxis_store_readiness_gate" => crate::StoreReadinessGateFilter::from_config
    );
    #[cfg(feature = "openai-responses")]
    register_openai_responses_filters(registry, subrequest_client);
    register_routing_filters(registry);
    register_vertex_filters(registry);
}

/// Install the pipeline extensions the registered AI filters rely on.
///
/// With the `inflight-tracker-filter` feature, `inflight_registry` is installed
/// as a pipeline extension so the `inflight_tracker` filter finds its shared
/// per-model counter table; it is gated on the same feature that registers the
/// filter, so a stable build carries neither the filter nor its registry
/// extension. Unlike the response store registry, which is created fresh per
/// pipeline build, the caller is expected to pass the *same* `InFlightRegistry`
/// handle across every (re)build of a server's pipelines: in-flight counts are
/// a live gauge of requests the old pipeline is still serving, and a registry
/// recreated on every hot reload would reset to zero while those requests are
/// still in-flight.
///
/// With the `store` feature this also adds a response store registry, which
/// the OpenAI store, rehydrate, compaction, and MCP approval filters use to
/// share backends; that one is gated on the same `store` feature that
/// registers those filters, so a pipeline can never carry them without their
/// registry.
#[cfg_attr(
    not(any(feature = "inflight-tracker-filter", feature = "store")),
    expect(
        unused_variables,
        clippy::needless_pass_by_ref_mut,
        reason = "a lean build installs no extensions; the signature stays uniform across feature sets"
    )
)]
pub fn install_pipeline_extensions(pipeline: &mut praxis_filter::FilterPipeline, inflight_registry: &InFlightRegistry) {
    #[cfg(feature = "inflight-tracker-filter")]
    pipeline.add_pipeline_extension(Box::new(inflight_registry.clone()));
    #[cfg(not(feature = "inflight-tracker-filter"))]
    let _ = inflight_registry;
    #[cfg(feature = "store")]
    pipeline.add_pipeline_extension(Box::new(praxis_ai_apis::store::ResponseStoreRegistry::new()));
}

/// Build a [`FilterRegistry`] with core builtins and in-tree AI filters.
///
/// Equivalent to [`FilterRegistry::with_builtins`] followed by
/// [`register_ai_filters`] with no shared sub-request client. Does
/// not register auto-discovered external filters.
///
/// Filters that make HTTP callouts create isolated per-filter
/// connectors. Use [`register_ai_filters`] with a shared client
/// when the server runtime is available.
///
/// Pipelines built from this registry must also call
/// [`install_pipeline_extensions`].
#[must_use]
pub fn build_ai_registry() -> FilterRegistry {
    let mut registry = FilterRegistry::with_builtins();
    register_ai_filters(&mut registry, None);
    registry
}

/// Register agentic protocol filters (A2A, MCP).
///
/// `mcp` is chain-binding so the broker can resolve its servers' top-level
/// clusters and bind the outbound chain its backend callouts run through.
#[expect(clippy::panic, reason = "matches register_filters! macro convention")]
fn register_agentic_filters(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    praxis_filter::register_filters!(
        @register registry,
        http "a2a" => A2aFilter::from_config
    );
    let shared = subrequest_client.cloned();
    registry
        .register_chain_binding(
            "mcp",
            std::sync::Arc::new(move |config: &serde_yaml::Value, ctx: &ChainBindingContext<'_>| {
                McpFilter::from_config_with_binding(config, Some(ctx), shared.clone())
            }),
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: 'mcp'"));
}

/// Register AWS-specific filters.
#[cfg(feature = "aws-sigv4-filter")]
fn register_aws_filters(registry: &mut FilterRegistry) {
    register_routing_security_filter(registry, "aws_sigv4_sign", Sigv4SignFilter::from_config);
    praxis_filter::register_filters!(
        @register registry,
        http "openai_chat_completions_to_bedrock_converse" =>
            praxis_ai_apis::bedrock::OpenaiChatCompletionsToBedrockConverseFilter::from_config
    );
}

/// Register Azure-specific filters, capturing the shared sub-request
/// client when one is available.
#[cfg(feature = "azure-ad-filter")]
#[expect(clippy::panic, reason = "duplicate filter registration is a fatal configuration bug")]
fn register_azure_filters(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    if let Some(client) = subrequest_client {
        let client = client.clone();
        registry
            .register_with_class(
                "azure_ad",
                praxis_filter::FilterFactory::Http(std::sync::Arc::new(move |config| {
                    AzureAdFilter::from_config_with_client(config, client.clone())
                })),
                praxis_filter::SecurityClass::Security,
            )
            .unwrap_or_else(|_| panic!("duplicate filter name: 'azure_ad'"));
    } else {
        register_routing_security_filter(registry, "azure_ad", AzureAdFilter::from_config);
    }
}

/// Register Azure OpenAI translation filters.
fn register_azure_translation_filters(registry: &mut FilterRegistry) {
    praxis_filter::register_filters!(
        @register registry,
        http "openai_chat_completions_to_azureai_chat_completions" => praxis_ai_apis::azure::ChatCompletionsToAzureaiChatCompletionsFilter::from_config
    );
}

/// Register GCP-specific filters, capturing the shared sub-request
/// client when one is available.
#[cfg(feature = "gcp-adc-filter")]
#[expect(clippy::panic, reason = "duplicate filter registration is a fatal configuration bug")]
fn register_gcp_filters(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    if let Some(client) = subrequest_client {
        let client = client.clone();
        registry
            .register_with_class(
                "gcp_adc",
                praxis_filter::FilterFactory::Http(std::sync::Arc::new(move |config| {
                    GcpAdcFilter::from_config_with_client(config, client.clone())
                })),
                praxis_filter::SecurityClass::Security,
            )
            .unwrap_or_else(|_| panic!("duplicate filter name: 'gcp_adc'"));
    } else {
        register_routing_security_filter(registry, "gcp_adc", GcpAdcFilter::from_config);
    }
}

/// Register the callout factory with access to the configured clusters and chains.
#[cfg(feature = "http-callout-filter")]
#[expect(clippy::panic, reason = "duplicate filter registration is a fatal configuration bug")]
fn register_http_callout(registry: &mut FilterRegistry) {
    registry
        .register_chain_binding("http_callout", std::sync::Arc::new(HttpCalloutFilter::from_config))
        .unwrap_or_else(|_| panic!("duplicate filter name: 'http_callout'"));
}

/// Register general-purpose AI filters.
fn register_general_ai_filters(registry: &mut FilterRegistry) {
    register_state_owner(registry);
    register_project_state_owner_headers(registry);
    register_callout_credentials(registry);
    #[cfg(feature = "http-callout-filter")]
    register_http_callout(registry);
    praxis_filter::register_filters!(
        @register registry,
        http "identity_header_guard" => IdentityHeaderGuardFilter::from_config
    );
    register_inference_filters(registry);
    praxis_filter::register_filters!(
        @register registry,
        http "prompt_enrich" => PromptEnrichFilter::from_config
    );
    register_request_metadata_filters(registry);
    register_token_filters(registry);
}

/// Register filters that observe per-request metadata (timing, in-flight load).
fn register_request_metadata_filters(registry: &mut FilterRegistry) {
    praxis_filter::register_filters!(
        @register registry,
        http "time_to_first_token" => TimeToFirstTokenFilter::from_config
    );
    #[cfg(feature = "inflight-tracker-filter")]
    praxis_filter::register_filters!(
        @register registry,
        http "inflight_tracker" => InFlightTrackerFilter::from_config
    );
}

/// Register request-model extraction and provider-resolution filters.
fn register_inference_filters(registry: &mut FilterRegistry) {
    praxis_filter::register_filters!(
        @register registry,
        http "model_selection" => ModelSelectionFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "model_to_header" => ModelToHeaderFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "model_to_provider" => ModelToProviderFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "llmisvc_model_provider_resolver" => LlmisvcModelProviderResolverFilter::from_config
    );
}

/// Register `model_catalog` as a chain-binding filter so upstream model list
/// requests are staged at top-level clusters and run through its
/// `outbound_chain`. The shared sub-request client is captured when available.
#[cfg(feature = "model-catalog-filter")]
#[expect(clippy::panic, reason = "duplicate filter registration is a fatal configuration bug")]
fn register_model_catalog(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    let shared = subrequest_client.cloned();
    registry
        .register_chain_binding(
            "model_catalog",
            std::sync::Arc::new(move |config: &serde_yaml::Value, ctx: &ChainBindingContext<'_>| {
                let client = shared.clone().unwrap_or_else(|| crate::isolated_subrequest_client(4));
                ModelCatalogFilter::from_config_with_binding(config, ctx, client)
            }),
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: 'model_catalog'"));
}

/// Register token counting/usage/rate-limiting filters.
fn register_token_filters(registry: &mut FilterRegistry) {
    praxis_filter::register_filters!(
        @register registry,
        http "stream_usage_inject" => StreamUsageInjectFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "token_count" => TokenCountFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "token_usage_headers" => TokenUsageHeadersFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "token_usage_metrics" => TokenUsageMetricsFilter::from_config
    );
    #[cfg(feature = "token-rate-limit-filter")]
    praxis_filter::register_filters!(
        @register registry,
        http "token_rate_limit" => TokenRateLimitFilter::from_config
    );
    #[cfg(feature = "token-ceiling-filter")]
    praxis_filter::register_filters!(
        @register registry,
        http "token_ceiling" => TokenCeilingFilter::from_config
    );
}

/// Register the external metering filter, capturing the shared
/// sub-request client when one is available.
#[expect(clippy::panic, reason = "duplicate filter registration is a fatal configuration bug")]
fn register_external_metering(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    let shared = subrequest_client.cloned();
    registry
        .register_chain_binding(
            "external_metering",
            std::sync::Arc::new(move |config: &serde_yaml::Value, binding: &ChainBindingContext<'_>| {
                let client = shared.clone().unwrap_or_else(|| crate::isolated_subrequest_client(4));
                ExternalMeteringFilter::from_config_with_binding(config, binding, client)
            }),
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: 'external_metering'"));
}

/// Register intelligent routing filters.
fn register_routing_filters(registry: &mut FilterRegistry) {
    praxis_filter::register_filters!(
        @register registry,
        http "intelligent_route" => IntelligentRouteFilter::from_config
    );
    register_routing_security_filter(registry, "provider_route", ProviderRouteFilter::from_config);
    register_routing_security_filter(registry, "credential_inject", CredentialInjectFilter::from_config);
}

/// Register a routing HTTP filter as security-critical.
#[expect(
    clippy::type_complexity,
    reason = "single-use registration helper; a type alias adds indirection"
)]
#[expect(clippy::panic, reason = "duplicate filter registration is a fatal configuration bug")]
fn register_routing_security_filter(
    registry: &mut FilterRegistry,
    name: &'static str,
    factory: fn(&serde_yaml::Value) -> Result<Box<dyn praxis_filter::HttpFilter>, praxis_filter::FilterError>,
) {
    registry
        .register_with_class(
            name,
            praxis_filter::FilterFactory::Http(std::sync::Arc::new(factory)),
            praxis_filter::SecurityClass::Security,
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: '{name}'"));
}

/// Register Anthropic-specific filters.
fn register_anthropic_filters(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    praxis_filter::register_filters!(
        @register registry,
        http "anthropic_messages_request" => praxis_ai_apis::anthropic::AnthropicMessagesRequestFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "anthropic_messages_protocol" => praxis_ai_apis::anthropic::AnthropicMessagesProtocolFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "anthropic_messages_to_chat_completions" => praxis_ai_apis::anthropic::AnthropicMessagesToChatCompletionsFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "anthropic_messages_to_chat_completions_stream" => praxis_ai_apis::anthropic::AnthropicMessagesToChatCompletionsStreamFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "openai_chat_completions_to_anthropic" => praxis_ai_apis::anthropic::OpenaiChatCompletionsToAnthropicFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "openai_chat_completions_to_anthropic_stream" => praxis_ai_apis::anthropic::OpenaiChatCompletionsToAnthropicStreamFilter::from_config
    );
    register_anthropic_web_search(registry, subrequest_client);
    #[cfg(feature = "anthropic-mcp-connector-filter")]
    register_anthropic_mcp_connector(registry);
}

/// Register `anthropic_mcp_connector`. Core binds its `outbound_chain`.
#[cfg(feature = "anthropic-mcp-connector-filter")]
fn register_anthropic_mcp_connector(registry: &mut FilterRegistry) {
    praxis_filter::register_filters!(
        @register registry,
        http "anthropic_mcp_connector" => praxis_ai_apis::anthropic::AnthropicMcpConnectorFilter::from_config
    );
}

/// Register Vertex AI translation filters.
fn register_vertex_filters(registry: &mut FilterRegistry) {
    #[cfg(feature = "vertex-anthropic-filter")]
    praxis_filter::register_filters!(
        @register registry,
        http "anthropic_messages_to_vertexai_anthropic" =>
            praxis_ai_apis::vertex::AnthropicMessagesToVertexaiAnthropicFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "openai_chat_completions_to_vertexai_gemini" => praxis_ai_apis::vertex::OpenaiChatCompletionsToVertexaiGeminiFilter::from_config
    );
}

/// Register OpenAI Responses API request-path filters.
fn register_openai_filters(registry: &mut FilterRegistry) {
    praxis_filter::register_filters!(
        @register registry,
        http "openai_responses_model_rewrite" => praxis_ai_apis::openai::ModelRewriteFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "openai_tool_parse" => praxis_ai_apis::openai::ToolParseFilter::from_config
    );
    #[cfg(feature = "openai-conversations")]
    praxis_filter::register_filters!(
        @register registry,
        http "openai_conversations" => praxis_ai_apis::openai::OpenaiConversationsFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "openai_chat_completions_request" => praxis_ai_apis::openai::OpenaiChatCompletionsRequestFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "openai_chat_completions_streaming_selector" => praxis_ai_apis::openai::OpenaiChatCompletionsStreamingSelectorFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "ai_operation" => praxis_ai_apis::operation_classifier::AiOperationFilter::from_config
    );
}

/// Register the trusted state owner adapter as security-critical.
#[expect(clippy::panic, reason = "duplicate filter registration is a fatal configuration bug")]
fn register_state_owner(registry: &mut FilterRegistry) {
    registry
        .register_with_class(
            "state_owner",
            praxis_filter::FilterFactory::Http(std::sync::Arc::new(praxis_ai_apis::StateOwnerFilter::from_config)),
            praxis_filter::SecurityClass::Security,
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: 'state_owner'"));
}

/// Register the destination-bound state-owner header projection as security-critical.
#[expect(clippy::panic, reason = "duplicate filter registration is a fatal configuration bug")]
fn register_project_state_owner_headers(registry: &mut FilterRegistry) {
    registry
        .register_with_class(
            "project_state_owner_headers",
            praxis_filter::FilterFactory::Http(std::sync::Arc::new(
                praxis_ai_apis::ProjectStateOwnerHeadersFilter::from_config,
            )),
            praxis_filter::SecurityClass::Security,
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: 'project_state_owner_headers'"));
}

/// Register the per-user callout credential capture filter as security-critical.
#[expect(clippy::panic, reason = "duplicate filter registration is a fatal configuration bug")]
fn register_callout_credentials(registry: &mut FilterRegistry) {
    registry
        .register_with_class(
            "callout_credentials",
            praxis_filter::FilterFactory::Http(std::sync::Arc::new(
                praxis_ai_apis::CalloutCredentialsFilter::from_config,
            )),
            praxis_filter::SecurityClass::Security,
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: 'callout_credentials'"));
}

/// Register OpenAI Responses API filters.
#[cfg(feature = "openai-responses")]
fn register_openai_responses_filters(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    praxis_filter::register_filters!(
        @register registry,
        http "openai_doc_extract" => praxis_ai_apis::openai::DocExtractFilter::from_config
    );
    #[cfg(feature = "openai-file-resolve-filter")]
    register_file_resolve(registry, subrequest_client);
    praxis_filter::register_filters!(
        @register registry,
        http "openai_responses_request" => praxis_ai_apis::openai::OpenaiResponsesRequestFilter::from_config
    );
    #[cfg(feature = "store")]
    praxis_filter::register_filters!(
        @register registry,
        http "openai_responses_rehydrate" => praxis_ai_apis::openai::RehydrateFilter::from_config
    );
    #[cfg(feature = "openai-compact")]
    register_compact(registry, subrequest_client);
    register_file_search_dispatch(registry, subrequest_client);
    register_openai_response_filters(registry, subrequest_client);
}

/// Register OpenAI Responses API response-path and persistence filters.
#[cfg(feature = "openai-responses")]
fn register_openai_response_filters(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    #[cfg(feature = "store")]
    praxis_filter::register_filters!(
        @register registry,
        http "openai_responses_store" => praxis_ai_apis::openai::ResponseStoreFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "openai_stream_events" => praxis_ai_apis::openai::StreamEventsFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "openai_responses_proxy" => praxis_ai_apis::openai::ResponsesProxyFilter::from_config
    );
    praxis_filter::register_filters!(
        @register registry,
        http "openai_responses_to_chat_completions" => praxis_ai_apis::openai::ResponsesToChatCompletionsFilter::from_config
    );
    #[cfg(feature = "openai-mcp-tools")]
    register_openai_mcp_connector(registry);
    praxis_filter::register_filters!(
        @register registry,
        http "openai_client_tool_compat" => praxis_ai_apis::openai::ClientToolCompatFilter::from_config
    );
    register_web_search_dispatch(registry, subrequest_client);
    #[cfg(feature = "openai-agentic-loop")]
    register_openai_agentic_filters(registry);
}

/// Register the Responses MCP connector. Core binds its `outbound_chain`.
#[cfg(feature = "openai-mcp-tools")]
fn register_openai_mcp_connector(registry: &mut FilterRegistry) {
    praxis_filter::register_filters!(
        @register registry,
        http "openai_mcp_connector" => praxis_ai_apis::openai::McpConnectorFilter::from_config
    );
}

/// Register the experimental OpenAI agentic loop only when explicitly selected.
#[cfg(feature = "openai-agentic-loop")]
fn register_openai_agentic_filters(registry: &mut FilterRegistry) {
    praxis_filter::register_filters!(
        @register registry,
        http "openai_agentic_loop" => praxis_ai_apis::openai::AgenticLoopFilter::from_config
    );
}

// -----------------------------------------------------------------------------
// Sub-request-aware registration
// -----------------------------------------------------------------------------

/// Register `ai_guardrails` as a security-critical chain-binding filter.
///
/// The optional outbound chain is resolved at construction time. Pipeline
/// validation rejects `failure_mode: open` unless
/// `insecure_options.allow_open_security_filters` is set.
/// `insecure_options.skip_pipeline_validation` also bypasses that check.
/// With either option, a provider timeout or error can skip content
/// screening. Request `conditions:` are rejected, and body hooks do not run
/// inside a branch, so a listener that also serves `/v1/responses` or
/// `/v1/embeddings` needs a separate Chat Completions listener for this
/// filter.
#[expect(clippy::panic, reason = "matches register_filters! macro convention")]
fn register_ai_guardrails(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    let isolated_client = crate::isolated_subrequest_client(4);
    let shared_client = subrequest_client.cloned();

    registry
        .register_chain_binding_with_class(
            "ai_guardrails",
            std::sync::Arc::new(move |config: &serde_yaml::Value, ctx: &ChainBindingContext<'_>| {
                let cfg: crate::guardrails::config::AiGuardrailsConfig =
                    praxis_filter::parse_filter_config("ai_guardrails", config)?;
                let outbound = std::sync::Arc::new(ctx.bind_chain(&cfg.outbound_chain)?);
                let client = shared_client.clone().unwrap_or_else(|| isolated_client.clone());
                AiGuardrailsFilter::build(cfg, outbound, client)
            }),
            praxis_filter::SecurityClass::Security,
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: 'ai_guardrails'"));
}

/// Register `anthropic_web_search` with the shared client when
/// available, otherwise fall back to an isolated per-filter connector.
///
/// Registered as a chain-binding filter so each provider callout executes
/// through the operator-configured `outbound_chain`.
#[expect(clippy::panic, reason = "matches register_filters! macro convention")]
fn register_anthropic_web_search(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    let factory: praxis_filter::ChainBindingHttpFactory = if let Some(client) = subrequest_client {
        let client = client.clone();
        std::sync::Arc::new(move |config: &serde_yaml::Value, ctx: &ChainBindingContext<'_>| {
            praxis_ai_apis::anthropic::AnthropicWebSearchFilter::from_chain_binding_with_client(
                config,
                client.clone(),
                ctx,
            )
        })
    } else {
        std::sync::Arc::new(|config: &serde_yaml::Value, ctx: &ChainBindingContext<'_>| {
            praxis_ai_apis::anthropic::AnthropicWebSearchFilter::from_chain_binding(config, ctx)
        })
    };
    registry
        .register_chain_binding("anthropic_web_search", factory)
        .unwrap_or_else(|_| panic!("duplicate filter name: 'anthropic_web_search'"));
}

/// Register `openai_file_resolve` as a chain-binding filter.
///
/// Configured Files API (`file_id`) callouts run through the
/// `outbound_chain` filter pipeline, which is resolved and validated at
/// build/hot-reload time via [`ChainBindingContext::bind_chain`]. The chain is
/// optional: when omitted the config layer substitutes an empty inline chain
/// (pure passthrough), so registration binds it and callouts still route
/// through the bound pipeline — matching `openai_file_search_dispatch`.
/// Registration only fails the build when a provided chain cannot be bound.
/// The shared [`SubRequestClient`] is captured when available; otherwise the
/// filter falls back to an isolated per-filter connector.
///
/// [`ChainBindingContext::bind_chain`]: praxis_filter::ChainBindingContext::bind_chain
#[cfg(feature = "openai-file-resolve-filter")]
#[expect(clippy::panic, reason = "matches register_filters! macro convention")]
fn register_file_resolve(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    let shared = subrequest_client.cloned();
    registry
        .register_chain_binding(
            "openai_file_resolve",
            std::sync::Arc::new(move |config, binding| {
                let client = shared.clone().unwrap_or_else(|| crate::isolated_subrequest_client(4));
                praxis_ai_apis::openai::FileResolveFilter::from_config_with_binding(config, binding, &client)
            }),
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: 'openai_file_resolve'"));
}

/// Register `openai_responses_compact` with the shared client when
/// available, otherwise fall back to an isolated per-filter connector.
#[cfg(feature = "openai-compact")]
#[expect(clippy::panic, reason = "matches register_filters! macro convention")]
fn register_compact(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    let shared = subrequest_client.cloned();
    registry
        .register_chain_binding(
            "openai_responses_compact",
            std::sync::Arc::new(move |config, binding| {
                let client = shared.clone().unwrap_or_else(|| crate::isolated_subrequest_client(4));
                praxis_ai_apis::openai::CompactFilter::from_config_with_binding(config, binding, client)
            }),
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: 'openai_responses_compact'"));
}

/// Register `openai_file_search_dispatch` as a chain-binding filter.
///
/// The filter resolves its configured `outbound_chain` into a prebuilt pipeline
/// at registration time and routes every vector-store sub-request through it.
/// It captures the shared sub-request client when available, otherwise a
/// dedicated per-filter connector with a pool size of 4.
#[cfg(feature = "openai-responses")]
#[expect(clippy::panic, reason = "matches register_filters! macro convention")]
fn register_file_search_dispatch(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    let client = subrequest_client
        .cloned()
        .unwrap_or_else(|| crate::isolated_subrequest_client(4));
    registry
        .register_chain_binding(
            "openai_file_search_dispatch",
            std::sync::Arc::new(move |config, ctx| {
                praxis_ai_apis::openai::FileSearchDispatchFilter::from_config_with_binding(config, client.clone(), ctx)
            }),
        )
        .unwrap_or_else(|_| panic!("duplicate filter name: 'openai_file_search_dispatch'"));
}

/// Register `openai_web_search_dispatch` with the shared client when
/// available, otherwise fall back to an isolated per-filter connector.
///
/// Registered as a chain-binding filter so each provider callout executes
/// through the operator-configured `outbound_chain`. The
/// `FilteredSubrequestExecutor` seeds and re-pins `filter_ctx.upstream` from the
/// `StagedUpstream` the search client stages, so the bound chain needs no
/// upstream-selecting filter of its own.
#[cfg(feature = "openai-responses")]
#[expect(clippy::panic, reason = "matches register_filters! macro convention")]
fn register_web_search_dispatch(registry: &mut FilterRegistry, subrequest_client: Option<&SubRequestClient>) {
    let factory: praxis_filter::ChainBindingHttpFactory = if let Some(client) = subrequest_client {
        let client = client.clone();
        std::sync::Arc::new(move |config: &serde_yaml::Value, ctx: &ChainBindingContext<'_>| {
            praxis_ai_apis::openai::WebSearchDispatchFilter::from_chain_binding_with_client(config, client.clone(), ctx)
        })
    } else {
        std::sync::Arc::new(|config: &serde_yaml::Value, ctx: &ChainBindingContext<'_>| {
            praxis_ai_apis::openai::WebSearchDispatchFilter::from_chain_binding(config, ctx)
        })
    };
    registry
        .register_chain_binding("openai_web_search_dispatch", factory)
        .unwrap_or_else(|_| panic!("duplicate filter name: 'openai_web_search_dispatch'"));
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests"
)]
mod tests {
    use std::collections::HashMap;

    use praxis_core::config::{InsecureOptions, SkipPipelineChecks};
    use praxis_filter::{FilterEntry, FilterPipeline};

    use super::build_ai_registry;

    #[test]
    fn build_ai_registry_includes_ai_and_builtin_filters() {
        let registry = build_ai_registry();
        let names = registry.available_filters();
        let expected = [
            "ai_guardrails",
            "identity_header_guard",
            "llmisvc_model_provider_resolver",
            "model_to_provider",
            "state_owner",
            "project_state_owner_headers",
            "callout_credentials",
            "openai_responses_model_rewrite",
            "openai_tool_parse",
            "openai_chat_completions_request",
            "openai_chat_completions_streaming_selector",
            "ai_operation",
            "a2a",
            "intelligent_route",
            "provider_route",
            "credential_inject",
            "anthropic_web_search",
            "request_id",
            "token_usage_headers",
            "token_usage_metrics",
            "openai_chat_completions_to_azureai_chat_completions",
            "openai_chat_completions_to_vertexai_gemini",
        ];
        for name in expected {
            assert!(names.contains(&name), "expected {name} in registry");
        }
    }

    #[cfg(feature = "openai-responses")]
    #[test]
    fn build_ai_registry_includes_responses_request_when_enabled() {
        let registry = build_ai_registry();
        let names = registry.available_filters();
        assert!(
            names.contains(&"openai_responses_request"),
            "expected openai_responses_request in registry when openai-responses is enabled"
        );
    }

    #[cfg(feature = "policy-engine")]
    #[test]
    fn build_ai_registry_includes_policy_when_enabled() {
        let registry = build_ai_registry();
        assert!(
            registry.available_filters().contains(&"policy"),
            "the default standard profile preserves the Praxis policy builtin"
        );
    }

    #[test]
    #[expect(clippy::panic, reason = "the test fixture is compile-time controlled")]
    fn ai_guardrails_defaults_to_empty_outbound_chain() {
        let registry = build_ai_registry();
        let mut entries = vec![
            serde_yaml::from_str(
                r#"
filter: ai_guardrails
provider:
  type: nemo
  endpoint: "http://nemo:8000/v1/checks"
"#,
            )
            .unwrap_or_else(|error| panic!("guardrails entry should parse: {error}")),
        ];
        let chains = HashMap::new();
        FilterPipeline::build_with_chains(&mut entries, &registry, &chains, &InsecureOptions::default(), &[])
            .expect("omitting outbound_chain should build an empty pass-through chain");
    }

    /// The post-auth config ai-gateway-controller compiles for an accepted
    /// `AIGuardrail`. The controller pins the same file in its
    /// `test/testdata/nemo-callout-contract`, so a provider field this
    /// registry rejects fails here before an image ships.
    #[test]
    fn ai_gateway_controller_nemo_contract_builds() {
        let directory = tempfile::tempdir().unwrap();
        let token = directory.path().join("token");
        std::fs::write(&token, "contract-token").unwrap();
        let ca = directory.path().join("service-ca.crt");
        let key = rcgen::KeyPair::generate().unwrap();
        let mut params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
        params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        std::fs::write(&ca, params.self_signed(&key).unwrap().pem()).unwrap();

        let source = include_str!("../testdata/ai-gateway-controller-extproc.yaml")
            .replace("/var/run/secrets/tokens/nemo/token", token.to_str().unwrap())
            .replace("/var/run/secrets/nemo-ca/service-ca.crt", ca.to_str().unwrap());
        let config: serde_yaml::Value = serde_yaml::from_str(&source).unwrap();
        let insecure: InsecureOptions = serde_yaml::from_value(config["insecure_options"].clone())
            .expect("the controller's insecure_options must be fields Praxis accepts");
        let mut entries: Vec<FilterEntry> =
            serde_yaml::from_value(config["filter_chains"][0]["filters"].clone()).unwrap();
        FilterPipeline::build_with_chains(&mut entries, &build_ai_registry(), &HashMap::new(), &insecure, &[])
            .expect("the controller-compiled NeMo callout must build");
    }

    #[test]
    #[expect(clippy::panic, reason = "the test fixture is compile-time controlled")]
    fn ai_guardrails_rejects_an_unbuildable_outbound_chain() {
        let registry = build_ai_registry();
        let mut entries = vec![
            serde_yaml::from_str(
                r#"
filter: ai_guardrails
outbound_chain: missing-chain
provider:
  type: nemo
  endpoint: "http://nemo:8000/v1/checks"
"#,
            )
            .unwrap_or_else(|error| panic!("guardrails entry should parse: {error}")),
        ];
        let chains = HashMap::new();
        let result =
            FilterPipeline::build_with_chains(&mut entries, &registry, &chains, &InsecureOptions::default(), &[]);
        assert!(
            result.is_err(),
            "production registry must reject an unbuildable outbound_chain"
        );
    }

    /// One YAML shape for every failure-mode case, so the tests cannot drift apart.
    fn guardrails_entry(prefix: &str) -> FilterEntry {
        serde_yaml::from_str(&format!(
            "{prefix}\
filter: ai_guardrails
provider:
  type: nemo
  endpoint: \"http://nemo:8000/v1/checks\"
"
        ))
        .unwrap_or_else(|error| panic!("guardrails entry should parse: {error}"))
    }

    /// The same pipeline the server validates. `allow_open_security` is
    /// `insecure_options.allow_open_security_filters`.
    fn guardrails_ordering_errors(prefix: &str, allow_open_security: bool) -> Vec<String> {
        let registry = build_ai_registry();
        let mut entries = vec![guardrails_entry(prefix)];
        let pipeline = FilterPipeline::build_with_chains(
            &mut entries,
            &registry,
            &HashMap::new(),
            &InsecureOptions::default(),
            &[],
        )
        .expect("ai_guardrails should build");
        pipeline.ordering_errors(&entries, allow_open_security, &SkipPipelineChecks::default())
    }

    #[test]
    fn ai_guardrails_open_failure_mode_fails_pipeline_validation() {
        let errors = guardrails_ordering_errors("failure_mode: open\n", false);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("failure_mode: open") && error.contains("ai_guardrails")),
            "open ai_guardrails should fail security validation: {errors:?}"
        );
    }

    #[test]
    fn ai_guardrails_open_failure_mode_allowed_by_insecure_flag() {
        let errors = guardrails_ordering_errors("failure_mode: open\n", true);
        assert!(
            errors.is_empty(),
            "allow_open_security_filters should allow this configuration: {errors:?}"
        );
    }

    #[test]
    fn ai_guardrails_closed_failure_mode_passes_security_validation() {
        let errors = guardrails_ordering_errors("", false);
        assert!(
            errors.is_empty(),
            "the default closed failure mode should pass validation: {errors:?}"
        );
    }

    /// Assert `name` is registered iff its cargo feature is `enabled`.
    fn assert_experimental_registration(names: &[&str], name: &str, enabled: bool) {
        if enabled {
            assert!(
                names.contains(&name),
                "{name} must register when its feature is enabled"
            );
        } else {
            assert!(
                !names.contains(&name),
                "{name} must not register when its feature is disabled"
            );
        }
    }

    /// Experimental filters register only when their cargo feature is enabled.
    #[test]
    fn build_ai_registry_gates_experimental_filters() {
        let registry = build_ai_registry();
        let names = registry.available_filters();

        assert_experimental_registration(&names, "http_callout", cfg!(feature = "http-callout-filter"));
        assert_experimental_registration(&names, "azure_ad", cfg!(feature = "azure-ad-filter"));
        assert_experimental_registration(&names, "gcp_adc", cfg!(feature = "gcp-adc-filter"));
        assert_experimental_registration(
            &names,
            "anthropic_messages_to_vertexai_anthropic",
            cfg!(feature = "vertex-anthropic-filter"),
        );
        assert_experimental_registration(&names, "token_rate_limit", cfg!(feature = "token-rate-limit-filter"));
        assert_experimental_registration(&names, "token_ceiling", cfg!(feature = "token-ceiling-filter"));
        assert_experimental_registration(&names, "inflight_tracker", cfg!(feature = "inflight-tracker-filter"));
        assert_experimental_registration(&names, "model_catalog", cfg!(feature = "model-catalog-filter"));
    }

    /// Every opt-in filter paired with whether its cargo feature is enabled.
    const OPTIONAL_FILTERS: &[(&str, bool)] = &[
        ("aws_sigv4_sign", cfg!(feature = "aws-sigv4-filter")),
        ("openai_responses_request", cfg!(feature = "openai-responses")),
        ("openai_responses_proxy", cfg!(feature = "openai-responses")),
        ("openai_stream_events", cfg!(feature = "openai-responses")),
        (
            "openai_responses_to_chat_completions",
            cfg!(feature = "openai-responses"),
        ),
        ("openai_doc_extract", cfg!(feature = "openai-responses")),
        ("openai_client_tool_compat", cfg!(feature = "openai-responses")),
        ("openai_agentic_loop", cfg!(feature = "openai-agentic-loop")),
        ("openai_file_search_dispatch", cfg!(feature = "openai-responses")),
        ("openai_web_search_dispatch", cfg!(feature = "openai-responses")),
        ("openai_file_resolve", cfg!(feature = "openai-file-resolve-filter")),
        ("openai_responses_store", cfg!(feature = "store")),
        ("openai_responses_rehydrate", cfg!(feature = "store")),
        ("openai_conversations", cfg!(feature = "openai-conversations")),
        ("openai_responses_compact", cfg!(feature = "openai-compact")),
        ("openai_mcp_connector", cfg!(feature = "openai-mcp-tools")),
        (
            "anthropic_mcp_connector",
            cfg!(feature = "anthropic-mcp-connector-filter"),
        ),
    ];

    /// Opt-in filter groups register only when their cargo feature is enabled.
    #[test]
    fn build_ai_registry_gates_optional_filters() {
        let registry = build_ai_registry();
        let names = registry.available_filters();
        for &(name, enabled) in OPTIONAL_FILTERS {
            assert_experimental_registration(&names, name, enabled);
        }
        assert!(!names.contains(&"openai_mcp_tool_resolve"));
        assert!(!names.contains(&"openai_mcp_streaming_selector"));
        assert!(!names.contains(&"openai_mcp_dispatch"));
    }

    /// Disabled experimental OpenAI filters fail before a pipeline can serve traffic.
    #[test]
    fn disabled_openai_filters_reject_pipeline_configuration() {
        let registry = build_ai_registry();
        for (name, enabled) in [
            ("openai_responses_request", cfg!(feature = "openai-responses")),
            ("openai_agentic_loop", cfg!(feature = "openai-agentic-loop")),
        ] {
            if enabled {
                continue;
            }
            let mut entries: Vec<FilterEntry> =
                serde_yaml::from_str(&format!("- filter: {name}\n")).expect("filter entry parses");
            let result = FilterPipeline::build_with_chains(
                &mut entries,
                &registry,
                &HashMap::new(),
                &InsecureOptions::default(),
                &[],
            );
            let Err(error) = result else {
                panic!("an unavailable filter must fail pipeline construction");
            };
            assert!(
                error.to_string().contains(name),
                "diagnostic must identify {name}: {error}"
            );
        }
    }

    #[test]
    fn build_ai_registry_marks_security_filters() {
        let registry = build_ai_registry();
        assert!(
            registry.is_security_filter("ai_guardrails"),
            "ai_guardrails must be registered as a security filter"
        );
        assert!(registry.is_security_filter("provider_route"));
        assert!(registry.is_security_filter("credential_inject"));
        #[cfg(feature = "aws-sigv4-filter")]
        assert!(registry.is_security_filter("aws_sigv4_sign"));
        assert!(registry.is_security_filter("callout_credentials"));
        #[cfg(feature = "azure-ad-filter")]
        assert!(registry.is_security_filter("azure_ad"));
        #[cfg(feature = "gcp-adc-filter")]
        assert!(registry.is_security_filter("gcp_adc"));
    }

    /// Deserialize one `openai_file_search_dispatch` filter entry from YAML.
    #[cfg(feature = "openai-responses")]
    fn file_search_entry(yaml: &str) -> FilterEntry {
        serde_yaml::from_str(yaml).expect("file_search_dispatch entry parses")
    }

    #[cfg(feature = "openai-responses")]
    fn file_search_cluster() -> praxis_core::config::Cluster {
        serde_yaml::from_str("name: vector-stores\nendpoints: ['8.8.8.8:443']").expect("test cluster")
    }

    #[cfg(feature = "openai-responses")]
    #[test]
    fn file_search_callout_rejects_invalid_destination_configuration() {
        let registry = build_ai_registry();
        for (fields, detail) in [
            ("vector_store_url: https://example.com", "vector_store_url"),
            ("path: /api", "missing field `cluster`"),
            ("cluster: absent-store", "absent-store"),
            (
                "cluster: vector-stores\npath: /api?query=1",
                "cluster 'vector-stores': path",
            ),
        ] {
            let mut entries = [file_search_entry(&format!(
                "filter: openai_file_search_dispatch\n{fields}"
            ))];
            let Err(error) = FilterPipeline::build_with_chains(
                &mut entries,
                &registry,
                &HashMap::new(),
                &InsecureOptions::default(),
                &[file_search_cluster()],
            ) else {
                panic!("unexpected success for {fields}");
            };
            let message = error.to_string();
            assert!(
                message.contains("openai_file_search_dispatch") && message.contains(detail),
                "{message}"
            );
        }
    }

    #[cfg(feature = "openai-responses")]
    #[test]
    fn file_search_config_rejects_cloud_metadata_before_runtime() {
        let registry = build_ai_registry();
        let insecure = InsecureOptions {
            allow_private_endpoints: true,
            allow_private_upstreams: true,
            ..InsecureOptions::default()
        };
        for endpoint in [
            "169.254.169.254:80",
            "[fd00:ec2::254]:80",
            "[::ffff:169.254.169.254]:80",
        ] {
            let cluster = serde_yaml::from_str(&format!(
                "name: vector-stores\nendpoints: ['127.0.0.1:8001', '{endpoint}']"
            ))
            .expect("test cluster");
            let mut entries = [file_search_entry(
                "filter: openai_file_search_dispatch\ncluster: vector-stores\nuser_credential: vector_store_token",
            )];
            let Err(error) =
                FilterPipeline::build_with_chains(&mut entries, &registry, &HashMap::new(), &insecure, &[cluster])
            else {
                panic!("unexpected success for {endpoint}");
            };
            let message = error.to_string();
            assert!(
                message.contains("cluster 'vector-stores'") && message.contains("cloud metadata"),
                "{message}"
            );
        }
    }

    /// `openai_file_search_dispatch` is a chain-binding filter: it resolves its
    /// `outbound_chain` into a prebuilt pipeline at build time. An inline chain
    /// referencing an unknown filter type cannot be built, so the whole pipeline
    /// build must fail closed rather than register a filter whose outbound
    /// transport is broken.
    #[cfg(feature = "openai-responses")]
    #[test]
    fn file_search_callout_rejects_unbuildable_outbound_chain() {
        let registry = build_ai_registry();
        let mut entries = vec![file_search_entry(
            "\
filter: openai_file_search_dispatch
cluster: vector-stores
outbound_chain:
  name: broken-outbound
  filters:
    - filter: this_filter_does_not_exist
",
        )];
        let chains = HashMap::new();
        let result = FilterPipeline::build_with_chains(
            &mut entries,
            &registry,
            &chains,
            &InsecureOptions::default(),
            &[file_search_cluster()],
        );
        assert!(
            result.is_err(),
            "an outbound chain referencing an unknown filter must fail the pipeline build"
        );
    }

    /// Deserialize one `openai_file_resolve` filter entry from YAML.
    #[cfg(feature = "openai-file-resolve-filter")]
    fn file_resolve_entry(yaml: &str) -> FilterEntry {
        serde_yaml::from_str(yaml).expect("file_resolve entry parses")
    }

    /// `openai_file_resolve` is a chain-binding filter, but `outbound_chain` is
    /// optional (matching `openai_file_search_dispatch`). Omitting it must default
    /// to an empty inline chain (pure passthrough) that binds cleanly, so the
    /// pipeline build succeeds rather than rejecting the filter as misconfigured.
    #[cfg(feature = "openai-file-resolve-filter")]
    #[test]
    fn file_resolve_binds_when_outbound_chain_omitted() {
        let registry = build_ai_registry();
        let mut entries = vec![file_resolve_entry(
            "\
filter: openai_file_resolve
cluster: files-api
allow_pre_security_callout: true
",
        )];
        let chains = HashMap::new();
        let cluster = serde_yaml::from_str("name: files-api\nendpoints: [files-api:8321]").unwrap();
        FilterPipeline::build_with_chains(
            &mut entries,
            &registry,
            &chains,
            &InsecureOptions::default(),
            &[cluster],
        )
        .expect("an omitted outbound_chain must default to an empty inline chain and bind");
    }

    #[cfg(feature = "openai-file-resolve-filter")]
    #[test]
    fn file_resolve_rejects_an_undeclared_cluster() {
        let registry = build_ai_registry();
        let mut entries = [file_resolve_entry(
            "filter: openai_file_resolve\ncluster: files-api\nallow_pre_security_callout: true",
        )];
        let error = FilterPipeline::build_with_chains(
            &mut entries,
            &registry,
            &HashMap::new(),
            &InsecureOptions::default(),
            &[],
        )
        .err()
        .expect("undeclared cluster must fail to bind")
        .to_string();
        assert!(
            error.contains("openai_file_resolve") && error.contains("files-api"),
            "{error}"
        );
    }

    /// A provided `outbound_chain` referencing an unknown filter type cannot be
    /// built, so the whole pipeline build must fail closed rather than register a
    /// filter whose outbound transport is broken.
    #[cfg(feature = "openai-file-resolve-filter")]
    #[test]
    fn file_resolve_rejects_unbuildable_outbound_chain() {
        let registry = build_ai_registry();
        let mut entries = vec![file_resolve_entry(
            "\
filter: openai_file_resolve
cluster: files-api
allow_pre_security_callout: true
outbound_chain:
  name: broken-outbound
  filters:
    - filter: this_filter_does_not_exist
",
        )];
        let chains = HashMap::new();
        let cluster = serde_yaml::from_str("name: files-api\nendpoints: [files-api:8321]").unwrap();
        let result = FilterPipeline::build_with_chains(
            &mut entries,
            &registry,
            &chains,
            &InsecureOptions::default(),
            &[cluster],
        );
        assert!(
            result.is_err(),
            "an outbound chain referencing an unknown filter must fail the pipeline build"
        );
    }

    /// The same registration path builds when the inline outbound chain resolves,
    /// proving the negative case fails on the chain, not on the filter's own
    /// configuration.
    #[cfg(feature = "openai-responses")]
    #[test]
    fn file_search_callout_binds_valid_outbound_chain() {
        let registry = build_ai_registry();
        let mut entries = vec![file_search_entry(
            "\
filter: openai_file_search_dispatch
cluster: vector-stores
outbound_chain:
  name: ok-outbound
  filters:
    - filter: headers
      request_set:
        - name: X-Vector-Store-Client
          value: praxis-ai-gateway
",
        )];
        let chains = HashMap::new();
        FilterPipeline::build_with_chains(
            &mut entries,
            &registry,
            &chains,
            &InsecureOptions::default(),
            &[file_search_cluster()],
        )
        .expect("a resolvable outbound chain must build");
    }

    /// A named outbound chain remains resolvable when the callout is nested in
    /// an iterative router step. This exercises the production chain-aware
    /// pipeline builder rather than the standalone filter constructor.
    #[cfg(feature = "openai-responses")]
    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "the regression fixture includes the complete nested YAML"
    )]
    fn file_search_callout_binds_named_outbound_chain_inside_irr() {
        let registry = build_ai_registry();
        let mut entries: Vec<FilterEntry> = serde_yaml::from_str(
            "\
- filter: iterative_request_router
  initial_step: inference
  max_iterations: 1
  timeout_ms: 1000
  steps:
    - name: inference
      filters:
        - filter: openai_file_search_dispatch
          cluster: vector-stores
          outbound_chain: vector-store-outbound
      on_result:
        - default: true
          done: true
",
        )
        .expect("IRR reproduction config should parse");
        let chain_entries: Vec<FilterEntry> = serde_yaml::from_str(
            "\
- filter: headers
  request_set:
    - name: X-Vector-Store-Client
      value: praxis-ai-gateway
",
        )
        .expect("named outbound chain should parse");
        let chains = HashMap::from([("vector-store-outbound", chain_entries.as_slice())]);

        FilterPipeline::build_with_chains(
            &mut entries,
            &registry,
            &chains,
            &InsecureOptions::default(),
            &[file_search_cluster()],
        )
        .expect("named outbound chain should resolve inside the IRR step");
    }
}
