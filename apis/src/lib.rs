// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

#![allow(unreachable_pub, reason = "migration: visibility will be tightened")]
// The praxis 0.7.5 subrequest connector type graph is deep enough that
// auto-trait (`Send`/`Sync`) resolution for subrequest-driven filter futures
// exceeds the default recursion limit.
#![recursion_limit = "256"]

//! AI provider API types and persistence for Praxis.
//!
//! Contains provider-specific protocol types (OpenAI, Anthropic),
//! request classification, shared hop-by-hop header sanitization,
//! JSON body-mutation helpers, and response storage backends.
//!
//! The shared empty-body header guard is temporary transport migration debt:
//! <https://github.com/praxis-proxy/praxis/issues/1879>. Keep this focused
//! protocol-completeness fix independent of the broader core lifecycle change;
//! provider completion rules and error envelopes remain in the AI adapters.

pub mod anthropic;
pub mod azure;
pub mod bedrock;
mod callout_credentials;
pub mod callout_headers;
mod callout_identity;
pub mod callout_policy;
pub mod callout_target;
pub mod classifier;
pub mod credential_source;
pub mod gemini;
pub mod guardrail_messages;
pub mod hash;
#[cfg(all(test, feature = "openai-responses"))]
mod history_allocation_tests;
pub mod http_hop;
pub mod json_body;
mod lossy_translation;
#[cfg(feature = "mcp-client")]
#[cfg_attr(
    not(feature = "mcp"),
    expect(dead_code, reason = "the hosted MCP adapters use the rest of the client")
)]
pub(crate) mod mcp_client;
#[cfg(feature = "mcp")]
pub(crate) mod mcp_core;
/// MCP session lifecycle for callers that keep their own session map.
#[cfg(feature = "mcp-client")]
pub mod mcp_session {
    pub use crate::mcp_client::{
        DISCOVERY_FAILURES_META_KEY, MAX_LISTING_RESPONSE_BYTES, MAX_PAGES, McpExchangeStage, McpInitializeError,
        McpListingError, McpListingLimits, McpListingScope, McpSessionCallout, McpSessionClient, McpSessionError,
        McpSessionInit, McpStreamingRequested, McpToolPage, paginate_tools,
    };
}
pub mod model_field;
pub mod openai;
pub mod operation;
pub mod operation_classifier;
mod project_state_owner_headers;
pub mod promotion;
#[cfg(feature = "store")]
pub(crate) mod service;
mod state_owner;
#[cfg(feature = "store")]
pub mod store;
pub mod subrequest;
pub mod token_cache;
pub mod vertex;
pub(crate) mod web_search;

/// Request metadata carrying the client model ID across a provider target rewrite.
pub const MODEL_PROVIDER_CLIENT_MODEL_METADATA: &str = "model_to_provider.client_model";

pub use callout_credentials::{CalloutCredentials, CalloutCredentialsFilter};
pub use callout_identity::credential_authority;
pub use openai::sse::buffered_sse_event_data;
pub use praxis_ai_store::{StateOwner, StateOwnerError};
pub use project_state_owner_headers::ProjectStateOwnerHeadersFilter;
pub use state_owner::{StateOwnerFilter, project_state_owner};

/// Best-effort AI request metadata shared by the API and filter crates.
pub trait RecordAiMetadata {
    /// Record a routing or response fact, logging rejected writes through Core.
    fn record_ai_metadata(&mut self, key: impl Into<String>, value: impl Into<String>);
}

impl RecordAiMetadata for praxis_filter::HttpFilterContext<'_> {
    fn record_ai_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.filter_metadata
            .insert(key, value)
            .unwrap_or_else(praxis_filter::FilterMetadata::log_loss);
    }
}

/// Whether a `Content-Type` header value indicates `text/event-stream`,
/// ignoring parameters (e.g. `; charset=utf-8`) and ASCII case.
pub fn is_event_stream_content_type(content_type: &str) -> bool {
    content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .eq_ignore_ascii_case("text/event-stream")
}

/// Whether the upstream response declares an empty body via `Content-Length: 0`.
///
/// Core calls the EOF body hook for a header-ended response, but Pingora drops
/// bytes produced there because the response head already ends the stream.
/// SSE adapters must reject known-empty responses in `on_response`, before
/// headers commit, until the core lifecycle supports pre-commit finalization.
pub(crate) fn is_empty_body_response(ctx: &praxis_filter::HttpFilterContext<'_>) -> bool {
    ctx.response_header
        .as_ref()
        .and_then(|r| r.headers.get(http::header::CONTENT_LENGTH))
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == "0")
}

// -----------------------------------------------------------------------------
// Test Utilities
// -----------------------------------------------------------------------------

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::expect_used, reason = "test utilities")]
pub(crate) mod test_utils {
    use std::sync::LazyLock;

    use http::{HeaderMap, Method, Uri};
    use praxis_core::id::IdGenerator;
    use praxis_filter::{HttpFilterContext, Request, RequestExtensions, Response};

    /// Deterministic ID generator for tests (seed=0).
    static TEST_ID_GENERATOR: LazyLock<IdGenerator> = LazyLock::new(|| IdGenerator::with_seed(0));

    /// Shared sub-request transport for filter unit tests.
    ///
    /// Filters that dial an outbound callout (e.g. the MCP `tools/list` and
    /// `tools/call` filters) read their parent transport from
    /// [`HttpFilterContext::subrequest_client`]; a `None` client makes them fail
    /// closed. This static provides a real (loopback-capable) connector so tests
    /// exercise the callout path. Whether a private/loopback destination is then
    /// permitted is governed by the filter's bound outbound pipeline posture, not
    /// this client.
    static TEST_SUBREQUEST_CLIENT: LazyLock<praxis_core::subrequest::SubRequestClient> =
        LazyLock::new(|| praxis_core::subrequest::SubRequestClient::new(connector(1)));

    /// A sub-request connector for tests. The connector builds a rustls
    /// client config, and rustls needs the process-wide crypto provider (the
    /// system OpenSSL, installed by the binary at startup) before that; the
    /// helper installs it, which is a no-op after the first call.
    pub(crate) fn connector(pool_size: usize) -> praxis_core::subrequest::SubRequestConnector {
        praxis_tls::provider::install();
        praxis_core::subrequest::SubRequestConnector::new(pool_size, None)
    }

    /// Build a minimal request for filter unit tests.
    pub(crate) fn make_request(method: Method, path: &str) -> Request {
        Request {
            method,
            uri: path.parse::<Uri>().expect("invalid URI in test"),
            headers: HeaderMap::new(),
        }
    }

    /// Run `f` and return every tracing event it emits on this thread, at
    /// every level, rendered as `name=value` fields.
    ///
    /// Tracing caches callsite interest process-wide, so a scoped subscriber
    /// can race another test and leave a callsite disabled for the rest of the
    /// run. One always-interested layer owns the test subscriber and routes
    /// events through thread-local state instead. Use this to assert that
    /// request or response content never reaches logs.
    pub(crate) fn capture_log_output<F: FnOnce()>(f: F) -> String {
        capture_events(f)
            .into_iter()
            .map(|event| event.rendered)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Capture events from a future driven on the current test thread.
    pub(crate) async fn capture_log_output_async<T>(future: impl Future<Output = T>) -> (T, String) {
        let (events, _guard) = start_capture();
        let result = future.await;
        let logs = events
            .lock()
            .expect("log capture lock")
            .iter()
            .map(|event| event.rendered.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        (result, logs)
    }

    fn start_capture() -> (CaptureSink, CaptureGuard) {
        install_capture();
        let events = CaptureSink::default();
        let guard = CaptureGuard {
            previous: ACTIVE_CAPTURE.with(|active| active.replace(Some(std::sync::Arc::clone(&events)))),
        };
        (events, guard)
    }

    /// One tracing event captured for the current test thread.
    pub(crate) struct CapturedEvent {
        /// Event level.
        pub(crate) level: tracing::Level,
        /// All fields rendered as `name=value`, prefixed by the level.
        pub(crate) rendered: String,
        /// String-typed fields keyed by name, unquoted. Non-string fields keep
        /// their `Debug` rendering.
        pub(crate) fields: std::collections::BTreeMap<String, String>,
        /// The event `message` field, unquoted when the field is a string.
        pub(crate) message: String,
    }

    /// Capture every tracing event emitted on the current thread while `f`
    /// runs.
    pub(crate) fn capture_events<F: FnOnce()>(f: F) -> Vec<CapturedEvent> {
        let (events, _guard) = start_capture();
        f();
        let captured = events.lock().expect("log capture lock");
        captured
            .iter()
            .map(|event| CapturedEvent {
                level: event.level,
                rendered: event.rendered.clone(),
                fields: event.fields.clone(),
                message: event.message.clone(),
            })
            .collect()
    }

    /// Event sink shared with the always-interested capture layer.
    type CaptureSink = std::sync::Arc<std::sync::Mutex<Vec<RawCapturedEvent>>>;

    #[derive(Clone)]
    struct RawCapturedEvent {
        level: tracing::Level,
        rendered: String,
        fields: std::collections::BTreeMap<String, String>,
        message: String,
    }

    thread_local! {
        /// The active capture for this test thread.
        static ACTIVE_CAPTURE: std::cell::RefCell<Option<CaptureSink>> = const {
            std::cell::RefCell::new(None)
        };
    }

    /// Restores a prior capture, including while unwinding.
    struct CaptureGuard {
        previous: Option<CaptureSink>,
    }

    impl Drop for CaptureGuard {
        fn drop(&mut self) {
            ACTIVE_CAPTURE.with(|active| {
                drop(active.replace(self.previous.take()));
            });
        }
    }

    /// Install the test subscriber once per process.
    fn install_capture() {
        use tracing_subscriber::layer::SubscriberExt as _;

        static INSTALLED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        INSTALLED.get_or_init(|| {
            assert!(
                tracing::subscriber::set_global_default(tracing_subscriber::registry().with(CaptureLayer)).is_ok(),
                "Praxis test log capture must own the test subscriber"
            );
        });
    }

    struct CaptureLayer;

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CaptureLayer {
        fn register_callsite(&self, _metadata: &'static tracing::Metadata<'static>) -> tracing::subscriber::Interest {
            tracing::subscriber::Interest::always()
        }

        fn on_event(&self, event: &tracing::Event<'_>, _ctx: tracing_subscriber::layer::Context<'_, S>) {
            let sink = ACTIVE_CAPTURE.with(|active| active.borrow().clone());
            let Some(sink) = sink else {
                return;
            };
            let mut visitor = CaptureVisitor::default();
            event.record(&mut visitor);
            let mut rendered = event.metadata().level().to_string();
            for (field, value) in &visitor.rendered_fields {
                use std::fmt::Write as _;
                write!(rendered, " {field}={value}").expect("writing to a String cannot fail");
            }
            sink.lock().expect("log capture lock").push(RawCapturedEvent {
                level: *event.metadata().level(),
                rendered,
                fields: visitor.fields,
                message: visitor.message.unwrap_or_default(),
            });
        }
    }

    #[derive(Default)]
    struct CaptureVisitor {
        fields: std::collections::BTreeMap<String, String>,
        rendered_fields: std::collections::BTreeMap<String, String>,
        message: Option<String>,
    }

    impl tracing::field::Visit for CaptureVisitor {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            let rendered = format!("{value:?}");
            self.rendered_fields.insert(field.name().to_owned(), rendered.clone());
            self.fields
                .entry(field.name().to_owned())
                .or_insert_with(|| rendered.clone());
            if field.name() == "message" {
                self.message = Some(rendered);
            }
        }

        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            self.rendered_fields
                .insert(field.name().to_owned(), format!("{value:?}"));
            self.fields.insert(field.name().to_owned(), value.to_owned());
            if field.name() == "message" {
                self.message = Some(value.to_owned());
            }
        }
    }

    /// Build a minimal filter context for unit tests.
    #[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
    #[allow(
        clippy::too_many_lines,
        reason = "test context constructor mirrors all context fields"
    )]
    pub(crate) fn make_filter_context(req: &Request) -> HttpFilterContext<'_> {
        HttpFilterContext {
            buffered_request_body: None,
            body_done_indices: Vec::new(),
            branch_iterations: std::collections::HashMap::new(),
            grpc_completion: None,
            client_addr: None,
            client_socket_addr: None,
            local_socket_addr: None,
            cluster: None,
            current_filter_id: None,
            downstream_tls: false,
            endpoint_lease: None,
            hedge_policy: None,
            extensions: RequestExtensions::default(),
            executed_filter_indices: Vec::new(),
            executed_branch_filters: Vec::new(),
            extra_request_headers: Vec::new(),
            request_headers_to_remove: Vec::new(),
            request_headers_to_set: Vec::new(),
            request_header_mutations: Vec::new(),
            filter_metadata: praxis_filter::FilterMetadata::default(),
            pre_read_mutations: Vec::new(),
            prior_pre_read_mutations: Vec::new(),
            structured_metadata: std::collections::HashMap::new(),
            filter_results: std::collections::HashMap::new(),
            filter_state: std::collections::HashMap::new(),
            health_registry: None,
            job_handle: None,
            id_generator: &TEST_ID_GENERATOR,
            kv_stores: None,
            session_stores: None,
            metrics_route: None,
            peer_identity: None,
            request: req,
            request_body_bytes: 0,
            request_body_mode: praxis_filter::BodyMode::Stream,
            request_start: std::time::Instant::now(),
            response_delivery_complete: None,
            response_body_bytes: 0,
            response_body_mode: praxis_filter::BodyMode::Stream,
            response_header: None,
            response_headers_modified: false,
            subrequest_client: Some(&TEST_SUBREQUEST_CLIENT),
            subrequest_response_mode: praxis_filter::SubRequestResponseMode::Buffered,
            attempted_endpoints: Vec::new(),
            retry_policy: None,
            route_retry_policy: None,
            cluster_admission: None,
            endpoint_reselector: None,
            pinned_endpoint_address: None,
            rewritten_path: None,
            selected_endpoint_index: None,
            time_source: &praxis_core::time::SystemTimeSource,
            upstream: None,
            upstream_reached: false,
        }
    }

    /// Build a minimal OK response for filter unit tests.
    pub(crate) fn make_response() -> Response {
        Response {
            headers: HeaderMap::new(),
            status: http::StatusCode::OK,
        }
    }

    /// Build a stable owner for tests that previously supplied only a tenant.
    #[cfg(any(feature = "store-sqlite", feature = "_store-postgres"))]
    #[cfg_attr(
        not(feature = "store-sqlite"),
        allow(
            dead_code,
            reason = "store test helpers run against the sqlite in-process backend; a postgres-only build compiles this unused"
        )
    )]
    pub(crate) fn test_owner(tenant_id: &str) -> crate::StateOwner {
        crate::StateOwner::from_trusted_parts(tenant_id, "test-issuer", "test-subject")
            .expect("test owner should be valid")
    }

    /// Build a filter context with the default trusted test owner installed.
    #[cfg(feature = "store-sqlite")]
    pub(crate) fn make_owned_filter_context(req: &Request) -> HttpFilterContext<'_> {
        let mut ctx = make_filter_context(req);
        ctx.extensions.insert(test_owner("default"));
        ctx
    }

    /// Build a [`FilterRegistry`] with core builtins plus AI API filters
    /// needed by pipeline integration tests.
    ///
    /// [`FilterRegistry`]: praxis_filter::FilterRegistry
    #[cfg(feature = "store-sqlite")]
    pub(crate) fn make_ai_registry() -> praxis_filter::FilterRegistry {
        let mut registry = praxis_filter::FilterRegistry::with_builtins();
        praxis_filter::register_filters!(
            @register registry,
            http "state_owner" => crate::StateOwnerFilter::from_config
        );
        praxis_filter::register_filters!(
            @register registry,
            http "project_state_owner_headers" => crate::ProjectStateOwnerHeadersFilter::from_config
        );
        praxis_filter::register_filters!(
            @register registry,
            http "ai_operation" => crate::operation_classifier::AiOperationFilter::from_config
        );
        praxis_filter::register_filters!(
            @register registry,
            http "openai_responses_request" => crate::openai::OpenaiResponsesRequestFilter::from_config
        );
        praxis_filter::register_filters!(
            @register registry,
            http "openai_responses_store" => crate::openai::ResponseStoreFilter::from_config
        );
        praxis_filter::register_filters!(
            @register registry,
            http "openai_responses_rehydrate" => crate::openai::RehydrateFilter::from_config
        );
        praxis_filter::register_filters!(
            @register registry,
            http "openai_stream_events" => crate::openai::StreamEventsFilter::from_config
        );
        registry
    }
}
