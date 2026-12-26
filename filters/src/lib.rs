// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

#![allow(unreachable_pub, reason = "migration: visibility will be tightened")]

//! AI filter implementations for Praxis.
//!
//! Contains agentic protocol filters (A2A, MCP), guardrails,
//! inference routing, prompt enrichment, and token usage handling.

pub mod agentic;
#[cfg(feature = "aws-sigv4-filter")]
pub mod aws;
#[cfg(feature = "azure-ad-filter")]
pub mod azure;
#[cfg(feature = "http-callout-filter")]
pub mod callout;
#[cfg(feature = "model-catalog-filter")]
pub mod catalog;
#[cfg(feature = "gcp-adc-filter")]
pub mod gcp;
pub mod guardrails;
mod identity;
mod identity_guard;
pub mod inference;
pub mod inflight;
mod llm_metrics;
pub mod metering;
#[cfg(feature = "opentelemetry")]
mod opentelemetry;
pub mod prompt_enrich;
mod register;
pub mod routing;
#[cfg(feature = "store")]
mod store_readiness;
mod time_to_first_token;
#[cfg(feature = "token-quota-filter")]
mod token_quota;
#[cfg(feature = "token-rate-limit-filter")]
mod token_rate_limit;
mod token_usage;

pub use agentic::{a2a::A2aFilter, mcp::McpFilter};
#[cfg(feature = "aws-sigv4-filter")]
pub use aws::Sigv4SignFilter;
#[cfg(feature = "azure-ad-filter")]
pub use azure::AzureAdFilter;
#[cfg(feature = "http-callout-filter")]
pub use callout::HttpCalloutFilter;
#[cfg(feature = "model-catalog-filter")]
pub use catalog::ModelCatalogFilter;
#[cfg(feature = "gcp-adc-filter")]
pub use gcp::GcpAdcFilter;
pub use guardrails::{AiGuardrailsFilter, seed_guardrail_callout_metrics, GuardrailSelection};
pub use identity_guard::IdentityHeaderGuardFilter;
pub use inference::{
    LlmisvcModelProviderResolverFilter, ModelSelectionFilter, ModelToHeaderFilter, ModelToProviderFilter,
    SemanticModelSelector,
};
pub use inflight::InFlightRegistry;
#[cfg(feature = "inflight-tracker-filter")]
pub use inflight::InFlightTrackerFilter;
pub use metering::ExternalMeteringFilter;
pub use prompt_enrich::PromptEnrichFilter;
pub use register::{build_ai_registry, install_pipeline_extensions, register_ai_filters};
pub use routing::{CredentialInjectFilter, IntelligentRouteFilter, ProviderRouteFilter};
#[cfg(feature = "store")]
pub use store_readiness::{FILTER_NAME as STORE_READINESS_GATE_FILTER_NAME, StoreReadinessGateFilter};
pub use time_to_first_token::TimeToFirstTokenFilter;
#[cfg(feature = "token-rate-limit-filter")]
pub use token_rate_limit::TokenRateLimitFilter;
#[cfg(feature = "token-ceiling-filter")]
pub use token_usage::TokenCeilingFilter;
pub use token_usage::{StreamUsageInjectFilter, TokenCountFilter, TokenUsageHeadersFilter, TokenUsageMetricsFilter};

/// Build an isolated client after installing the process-wide crypto provider.
///
/// Constructing a connector creates a rustls client configuration, so provider
/// installation must happen at this boundary rather than relying on a binary
/// entry point having run first.
fn isolated_subrequest_client(pool_size: usize) -> praxis_core::subrequest::SubRequestClient {
    praxis_tls::provider::install();
    praxis_core::subrequest::SubRequestClient::new(praxis_core::subrequest::SubRequestConnector::new(pool_size, None))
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
    use tracing_subscriber::Registry;

    /// Deterministic ID generator for tests (seed=0).
    static TEST_ID_GENERATOR: LazyLock<IdGenerator> = LazyLock::new(|| IdGenerator::with_seed(0));

    /// Capture all tracing levels without a formatter's callsite filtering.
    /// Keep another dispatcher alive so parallel callsite registration consults
    /// the capture dispatcher instead of another test thread's default.
    pub(crate) fn capture_log_output(run: impl FnOnce()) -> String {
        use std::fmt::Write as _;

        use tracing_subscriber::layer::SubscriberExt as _;

        struct Capture(std::sync::Arc<std::sync::Mutex<String>>);
        struct Fields<'a>(&'a mut String);

        impl tracing::field::Visit for Fields<'_> {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                write!(self.0, " {}={value:?}", field.name()).expect("write to a string");
            }
        }

        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
            fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
                let mut line = event.metadata().level().to_string();
                event.record(&mut Fields(&mut line));
                let mut output = self.0.lock().expect("capture lock");
                output.push_str(&line);
                output.push('\n');
            }
        }

        let interest_guard = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let output = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let subscriber = tracing_subscriber::registry().with(Capture(std::sync::Arc::clone(&output)));
        tracing::subscriber::with_default(subscriber, run);
        drop(interest_guard);
        std::mem::take(&mut *output.lock().expect("capture lock"))
    }

    /// Record the response hook's metrics on whichever thread polls it.
    pub(crate) async fn record_response_metrics(
        filter: &dyn praxis_filter::HttpFilter,
        ctx: &mut HttpFilterContext<'_>,
        mut body: Option<bytes::Bytes>,
        end_of_stream: bool,
    ) -> metrics_util::debugging::Snapshotter {
        let recorder = metrics_util::debugging::DebuggingRecorder::new();
        let mut hook = filter.on_response_body(ctx, &mut body, end_of_stream);
        // The recorder is thread-local. Restore it before each suspension.
        let action = std::future::poll_fn(|cx| metrics::with_local_recorder(&recorder, || hook.as_mut().poll(cx)))
            .await
            .expect("response hook should succeed");
        drop(action);
        recorder.snapshotter()
    }

    /// Build a minimal request for filter unit tests.
    pub(crate) fn make_request(method: Method, path: &str) -> Request {
        Request {
            method,
            uri: path.parse::<Uri>().expect("invalid URI in test"),
            headers: HeaderMap::new(),
        }
    }

    /// Assert that the published decision names the same credential as the
    /// legacy metadata `credential_inject` reads.
    pub(crate) fn assert_decision_matches_legacy_credential(ctx: &HttpFilterContext<'_>) {
        use praxis_filter::{CredentialReference, CredentialRequirement, CredentialStrategy};

        let decision = ctx.route_decision().expect("a published decision");
        let typed = match decision.credential() {
            CredentialRequirement::NotRequired => [None; 4],
            CredentialRequirement::Required {
                reference: CredentialReference::KubernetesSecret(secret),
                strategy,
                ..
            } => {
                let strategy = match strategy {
                    CredentialStrategy::ApiKey => "apikey",
                    CredentialStrategy::Bearer => "bearer_token",
                    _ => "unknown",
                };
                [strategy, secret.name(), secret.namespace(), secret.key()].map(Some)
            },
            _ => [Some("unknown"); 4],
        };
        let legacy = ["strategy", "name", "namespace", "key"]
            .map(|key| ctx.filter_metadata.get(&format!("intelligent_route.credential.{key}")));
        assert_eq!(typed, legacy, "the decision and the legacy metadata must agree");
    }

    /// Build a minimal filter context for unit tests.
    #[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
    #[allow(
        clippy::too_many_lines,
        reason = "test context constructor mirrors all context fields"
    )]
    pub(crate) fn make_filter_context(req: &Request) -> HttpFilterContext<'_> {
        make_filter_context_inner(req)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "test context constructor mirrors all context fields"
    )]
    fn make_filter_context_inner(req: &Request) -> HttpFilterContext<'_> {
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
            upstream_head_ended_stream: false,
            response_headers_modified: false,
            subrequest_client: None,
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

    /// A tracing layer that receives one test thread's spans and events.
    pub(crate) type ThreadTracingLayer = std::sync::Arc<dyn tracing_subscriber::Layer<Registry> + Send + Sync>;

    thread_local! {
        static THREAD_TRACING_LAYER: std::cell::RefCell<Option<ThreadTracingLayer>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Route this thread's tracing to `layer` until the guard drops.
    ///
    /// Use this rather than a scoped subscriber (`with_default`,
    /// `with_subscriber`) to capture logs in tests. Tracing caches callsite
    /// interest process-wide, and while at most one dispatcher is live it
    /// asks only the registering thread's default. Another test hitting a
    /// callsite first can cache `Interest::never`, and the scoped capture
    /// then silently misses that event. This helper installs one
    /// always-interested global subscriber for the test binary and selects
    /// the capture through a thread-local, so interest never depends on
    /// which thread registers. Only events emitted on the calling thread
    /// reach `layer`.
    pub(crate) fn capture_thread_tracing(layer: ThreadTracingLayer) -> ThreadTracingGuard {
        use tracing_subscriber::layer::SubscriberExt as _;
        static INSTALLED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        INSTALLED.get_or_init(|| {
            tracing::subscriber::set_global_default(tracing_subscriber::registry().with(ThreadLocalTracing))
                .expect("the filters test binary must install exactly one global tracing subscriber");
        });
        ThreadTracingGuard {
            previous: THREAD_TRACING_LAYER.with(|active| active.replace(Some(layer))),
        }
    }

    /// Restores the previous thread capture, including when a test unwinds.
    pub(crate) struct ThreadTracingGuard {
        previous: Option<ThreadTracingLayer>,
    }

    impl Drop for ThreadTracingGuard {
        fn drop(&mut self) {
            THREAD_TRACING_LAYER.with(|active| {
                drop(active.replace(self.previous.take()));
            });
        }
    }

    /// Process-wide layer that forwards to the current thread's capture.
    struct ThreadLocalTracing;

    impl ThreadLocalTracing {
        fn forward(f: impl FnOnce(&dyn tracing_subscriber::Layer<Registry>)) {
            THREAD_TRACING_LAYER.with(|active| {
                if let Some(layer) = active.borrow().as_deref() {
                    f(layer);
                }
            });
        }
    }

    impl tracing_subscriber::Layer<Registry> for ThreadLocalTracing {
        fn register_callsite(&self, _metadata: &'static tracing::Metadata<'static>) -> tracing::subscriber::Interest {
            tracing::subscriber::Interest::always()
        }

        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            id: &tracing::span::Id,
            ctx: tracing_subscriber::layer::Context<'_, Registry>,
        ) {
            Self::forward(|layer| layer.on_new_span(attrs, id, ctx));
        }

        fn on_record(
            &self,
            id: &tracing::span::Id,
            values: &tracing::span::Record<'_>,
            ctx: tracing_subscriber::layer::Context<'_, Registry>,
        ) {
            Self::forward(|layer| layer.on_record(id, values, ctx));
        }

        fn on_event(&self, event: &tracing::Event<'_>, ctx: tracing_subscriber::layer::Context<'_, Registry>) {
            Self::forward(|layer| layer.on_event(event, ctx));
        }

        fn on_enter(&self, id: &tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, Registry>) {
            Self::forward(|layer| layer.on_enter(id, ctx));
        }

        fn on_exit(&self, id: &tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, Registry>) {
            Self::forward(|layer| layer.on_exit(id, ctx));
        }

        fn on_close(&self, id: tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, Registry>) {
            Self::forward(|layer| layer.on_close(id, ctx));
        }
    }
}
