// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Streaming-selection filter for MCP callouts without an `outbound_chain`.
//!
//! Migration debt. Core binds a filter instance's `outbound_chain` and its
//! client requests streaming per exchange, so a chain needs no selector. A
//! filter instance without an `outbound_chain` gets no Core client, and Core's
//! executor streams only when a filter in the pipeline selects it. This filter
//! is the only entry of that private pipeline
//! ([`build_bare_outbound_pipeline`](super::subrequest_transport::build_bare_outbound_pipeline));
//! operators never configure it. Delete it with the chainless connector path
//! when `server_url` is removed
//! (<https://github.com/praxis-proxy/ai/issues/2191>, Phase 6).
//!
//! It carries no config and never mutates the body. When the transport armed
//! the callout with [`McpStreamingRequested`], it flips the subrequest
//! response mode to [`SubRequestResponseMode::Streaming`] so praxis returns a
//! streaming callout response instead of buffering the SSE body.

use async_trait::async_trait;
use praxis_filter::{
    BodyAccess, BodyMode, EmptyFilterConfig, FilterAction, FilterError, HttpFilter, HttpFilterContext,
    SubRequestResponseMode, parse_filter_config,
};

use super::subrequest_transport::McpStreamingRequested;

/// Only filter of the chainless MCP pipeline; selects the streaming
/// subrequest transport when the callout is armed for streaming.
#[derive(Debug, Default)]
pub(crate) struct McpStreamingSelectorFilter;

impl McpStreamingSelectorFilter {
    /// Name of the filter in its private registry.
    pub(crate) const NAME: &'static str = "openai_mcp_streaming_selector";

    /// Build the filter. Takes no configuration.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError`] if any configuration is supplied. Only a null or
    /// empty mapping is accepted; a non-empty mapping, a scalar, or a sequence
    /// is rejected via [`EmptyFilterConfig`]'s `deny_unknown_fields` contract.
    pub(crate) fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let _: EmptyFilterConfig = parse_filter_config(Self::NAME, config)?;
        Ok(Box::new(Self))
    }
}

#[async_trait]
impl HttpFilter for McpStreamingSelectorFilter {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    /// Declare that this filter may select the streaming subrequest transport.
    ///
    /// Without this, praxis never asks the pipeline for streaming and always
    /// buffers the callout response.
    fn may_select_streaming_subrequest_response(&self) -> bool {
        true
    }

    /// This filter never terminates the request.
    fn produces_terminal_response(&self) -> bool {
        false
    }

    /// Read-only response body access.
    ///
    /// Load-bearing: with the default (`None`), pipeline finalization's
    /// `clamp_body_mode` downgrades `Stream` to a size-limited buffered mode,
    /// which would re-arm an opaque inner transport limiter and defeat
    /// streaming. `ReadOnly` keeps the response body streamed through untouched.
    fn response_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional)
    }

    /// Stream the response body (do not buffer).
    fn response_body_mode(&self) -> BodyMode {
        BodyMode::Stream
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if ctx.extensions.get::<McpStreamingRequested>().is_some() {
            ctx.set_subrequest_response_mode(SubRequestResponseMode::Streaming);
        }
        Ok(FilterAction::Continue)
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, reason = "tests use unwrap for brevity")]
mod tests {
    use http::Method;
    use praxis_filter::{BodyAccess, BodyMode, FilterAction, HttpFilter as _, SubRequestResponseMode};

    use super::{McpStreamingRequested, McpStreamingSelectorFilter};
    use crate::test_utils::{make_filter_context, make_request};

    #[test]
    fn selector_declares_readonly_stream_and_streaming_capability() {
        let filter = McpStreamingSelectorFilter;
        assert_eq!(filter.name(), "openai_mcp_streaming_selector");
        assert!(
            filter.may_select_streaming_subrequest_response(),
            "selector must advertise the streaming capability"
        );
        assert!(!filter.produces_terminal_response());
        assert_eq!(
            filter.response_body_access(),
            BodyAccess::ReadOnly(praxis_filter::BodyRequirement::Optional),
            "ReadOnly keeps clamp_body_mode from downgrading Stream to a buffered limit"
        );
        assert!(matches!(filter.response_body_mode(), BodyMode::Stream));
    }

    #[tokio::test]
    async fn on_request_sets_streaming_only_with_marker() {
        let filter = McpStreamingSelectorFilter;
        let req = make_request(Method::POST, "/mcp");

        // No marker: mode stays at the default (Buffered).
        let mut ctx = make_filter_context(&req);
        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(ctx.subrequest_response_mode(), SubRequestResponseMode::Buffered);

        // Marker present: mode flips to Streaming.
        let mut ctx = make_filter_context(&req);
        ctx.extensions.insert(McpStreamingRequested);
        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert_eq!(ctx.subrequest_response_mode(), SubRequestResponseMode::Streaming);
    }

    #[test]
    fn from_config_rejects_non_empty_mapping() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("foo: bar").unwrap();
        assert!(McpStreamingSelectorFilter::from_config(&yaml).is_err());
    }

    #[test]
    fn from_config_accepts_null_and_empty() {
        assert!(McpStreamingSelectorFilter::from_config(&serde_yaml::Value::Null).is_ok());
        let empty: serde_yaml::Value = serde_yaml::from_str("{}").unwrap();
        assert!(McpStreamingSelectorFilter::from_config(&empty).is_ok());
    }

    #[test]
    fn from_config_rejects_scalar() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("just-a-string").unwrap();
        assert!(McpStreamingSelectorFilter::from_config(&yaml).is_err());
    }

    #[test]
    fn from_config_rejects_sequence() {
        let yaml: serde_yaml::Value = serde_yaml::from_str("[a, b]").unwrap();
        assert!(McpStreamingSelectorFilter::from_config(&yaml).is_err());
    }
}
