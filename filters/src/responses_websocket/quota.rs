// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Bind PPE quota hooks to the shared Praxis outbound transport.

use std::{fmt, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, ensure};
use async_trait::async_trait;
use ppe::{
    PolicyEngine, install_builtins,
    praxis_policy_core::{
        cmf::{CmfHook, Message, MessagePayload, Role},
        extensions::{CompletionExtension, Extensions, SecurityExtension, SubjectExtension, TokenUsage},
        http::{HttpRequest, HttpResponse, HttpTransport, HttpTransportError},
    },
};
use praxis_core::{config::ChainRef, subrequest::SubRequestClient};
use praxis_filter::{
    CalloutResponse, ChainBindingContext, ClusterRef, FilterError, FilterPipeline, FilteredSubrequestExecutor,
    RequestExtensions, StagedCluster, SubRequest, SubrequestRuntime,
};
use serde_json::json;

use super::{config::QuotaConfig, settlement::Policy};

/// Per-turn admission and settlement backed by the PPE Limitador plugin.
pub(crate) struct Quota(Arc<PolicyEngine>);

/// Bounded errors that can safely cross the client boundary.
#[derive(Debug)]
pub(crate) enum QuotaDenial {
    /// No remaining Limitador budget.
    Exhausted,
    /// A prior report still needs reconciliation.
    PendingDebit,
    /// The policy could not establish a safe decision.
    Unavailable,
}

impl QuotaDenial {
    /// Convert an internal decision into a stable protocol error.
    pub fn code(self) -> &'static str {
        match self {
            Self::Exhausted => "token_quota_exhausted",
            Self::PendingDebit => "quota_unsettled_debit",
            Self::Unavailable => "quota_unavailable",
        }
    }
}

/// PPE only supplies the operation and serialized descriptor. Praxis owns
/// endpoint selection, transport security and the outbound filter pipeline.
pub(super) struct QuotaTransport {
    /// Validated Limitador cluster.
    cluster: ClusterRef,
    /// Shared product transport. Validation-only registries have no client.
    client: Option<SubRequestClient>,
    /// Optional operator-configured credentials and policy.
    outbound: Arc<FilterPipeline>,
}

impl fmt::Debug for QuotaTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QuotaTransport")
            .field("cluster", &self.cluster.name())
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl HttpTransport for QuotaTransport {
    async fn execute(&self, req: HttpRequest) -> Result<HttpResponse, HttpTransportError> {
        let uri = Self::operation(&req)?;
        Box::pin(self.call(req, uri)).await
    }
}

impl QuotaTransport {
    /// Resolve the operator's cluster and outbound chain at config load.
    pub(super) fn bind(
        binding: &ChainBindingContext<'_>,
        client: Option<SubRequestClient>,
        config: &QuotaConfig,
    ) -> Result<Self, FilterError> {
        let empty = ChainRef::Inline {
            name: "quota".to_owned(),
            filters: Vec::new(),
        };
        Ok(Self {
            cluster: binding.cluster(&config.cluster)?,
            client,
            outbound: Arc::new(binding.bind_chain(config.outbound_filters.as_ref().unwrap_or(&empty))?),
        })
    }

    /// At pipeline construction no worker can own this chain yet.
    pub(super) fn outbound_mut(&mut self) -> Option<&mut FilterPipeline> {
        Arc::get_mut(&mut self.outbound)
    }

    /// Only the two expected endpoints can reach the cluster.
    fn operation(request: &HttpRequest) -> Result<http::Uri, HttpTransportError> {
        // Only these plugin operations may reach the configured cluster. The
        // symbolic authority is never used for DNS or sent to the provider.
        let uri = match request.url.as_str() {
            "https://quota.invalid/check" => http::Uri::from_static("/check"),
            "https://quota.invalid/report" => http::Uri::from_static("/report"),
            _ => return Err(HttpTransportError::Rejected("unexpected quota operation".to_owned())),
        };
        if request.method != http::Method::POST {
            return Err(HttpTransportError::Rejected("expected quota POST".to_owned()));
        }
        Ok(uri)
    }

    /// Run a bounded, filtered POST without client credentials.
    #[expect(
        clippy::large_stack_frames,
        reason = "the filtered executor future and this call are both pinned on the heap"
    )]
    async fn call(&self, request: HttpRequest, uri: http::Uri) -> Result<HttpResponse, HttpTransportError> {
        let client = self
            .client
            .clone()
            .ok_or_else(|| HttpTransportError::Rejected("missing transport".to_owned()))?;
        let start = Instant::now();
        let executor = FilteredSubrequestExecutor::for_callout(
            client,
            SubrequestRuntime::new(None, false, None, start),
            0,
            request.max_response_bytes,
            request.timeout,
        );
        let mut extensions = RequestExtensions::default();
        extensions.insert(StagedCluster::new(&self.cluster));
        let call = SubRequest {
            method: request.method,
            uri,
            headers: request.headers,
            body: request.body,
        };
        let result = Box::pin(executor.run(&self.outbound, &call, extensions, start + request.timeout))
            .await
            .map_err(|_error| HttpTransportError::Io("quota call failed".to_owned()))?;
        Self::buffered(result)
    }

    /// Quota responses must fit the plugin's response size limit.
    fn buffered(result: CalloutResponse) -> Result<HttpResponse, HttpTransportError> {
        match result {
            CalloutResponse::Buffered(response) => {
                Ok(HttpResponse::new(response.status, response.body).with_headers(response.headers))
            },
            CalloutResponse::Streaming { .. } => Err(HttpTransportError::Rejected(
                "unexpected streaming quota response".to_owned(),
            )),
        }
    }
}

impl Quota {
    /// Install one quota plugin per filter so deferred debits stay together.
    pub(super) async fn new(transport: Arc<QuotaTransport>, config: &QuotaConfig) -> Result<Self> {
        let engine = Arc::new(PolicyEngine::default());
        install_builtins(&engine);
        ensure!(engine.set_http_transport(transport), "PPE transport already set");
        // JSON serializes operator values as data and is valid input to the
        // YAML loader. The failure mode stays closed regardless of configuration.
        let policy = json!({
            "engine_settings": {"dispatch": "hooks"},
            "plugins": [{
                "name": "token-quota", "kind": "quota/limitador",
                "hooks": ["cmf.llm_input", "cmf.llm_output"],
                "capabilities": ["read_subject", "read_claims", "perform_http"],
                "config": {
                    "endpoint": "https://quota.invalid",
                    "namespace": config.namespace,
                    "on_error": "deny",
                    "timeout_seconds": config.timeout_seconds,
                    "missing_usage_charge": config.missing_usage_charge,
                },
            }],
        });
        engine
            .load_config_yaml(&policy.to_string())
            .context("load PPE quota policy")?;
        engine.initialize().await.context("initialize PPE")?;
        Ok(Self(engine))
    }

    /// Expose only the verified subject and any validated total.
    fn extensions(subject: &str, tokens: Option<u32>) -> Extensions {
        Extensions {
            security: Some(Arc::new(SecurityExtension {
                subject: Some(SubjectExtension {
                    id: Some(subject.to_owned()),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            completion: tokens.map(|total_tokens| {
                Arc::new(CompletionExtension {
                    tokens: Some(TokenUsage {
                        total_tokens,
                        ..Default::default()
                    }),
                    ..Default::default()
                })
            }),
            ..Default::default()
        }
    }

    /// Supply identity and usage to one PPE hook without any inference data.
    async fn run(&self, hook: &str, subject: &str, tokens: Option<u32>) -> std::result::Result<(), QuotaDenial> {
        let extensions = Self::extensions(subject, tokens);

        // The quota hook uses the verified subject and completion usage. It
        // does not need a copy of the customer's prompt.
        let payload = MessagePayload {
            message: Message::text(Role::User, ""),
        };
        let (result, background) = Box::pin(self.0.invoke_named::<CmfHook>(hook, payload, extensions, None)).await;
        let background_errors = background.wait_for_background_tasks().await;
        if result.continue_processing && result.errors.is_empty() && background_errors.is_empty() {
            return Ok(());
        }
        let violation = result.violation.as_ref();
        // Diagnostics must never echo user identity or provider error text.
        tracing::warn!(hook, "WebSocket quota policy denied a turn");
        Err(match violation.map(|value| value.code.as_str()) {
            Some("quota.exhausted") => QuotaDenial::Exhausted,
            Some("quota.unsettled_debit") => QuotaDenial::PendingDebit,
            _ => QuotaDenial::Unavailable,
        })
    }
}

#[async_trait]
impl Policy for Quota {
    async fn check(&self, subject: &str) -> std::result::Result<(), QuotaDenial> {
        self.run("cmf.llm_input", subject, None).await
    }

    async fn report(&self, subject: &str, tokens: Option<u32>) -> std::result::Result<(), QuotaDenial> {
        self.run("cmf.llm_output", subject, tokens).await
    }
}
