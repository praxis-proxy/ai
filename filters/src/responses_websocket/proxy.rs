// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Enforce per-turn limits and meter text Responses on a managed WebSocket.
//!
//! On a dedicated listener, use a subject verified by an earlier filter or
//! the durable policy's OIDC, workload certificate or verified claims mapping.
//! Pingora hands the accepted socket to this filter after authorization.
//! Core owns upstream TLS, credentials and connection leases. This module
//! coordinates session policy. Ingress validates the client command, relay
//! owns each dispatched turn, and the reservation guard handles cancellation.
//! See the [example and flow](../../../examples/README.md#managed-responses-websockets).

mod ingress;
mod relay;
mod reservation;

use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result};
use async_trait::async_trait;
use ingress::{Ingress, TurnRequest, message_bytes, read_turn};
use praxis_filter::{
    FilterError, FilterRegistry, HttpFilter, Rejection, SecurityClass,
    managed_websocket::{
        ManagedWebSocketApplication, ManagedWebSocketContext, ManagedWebSocketDecision, ManagedWebSocketIo,
        ManagedWebSocketMessage, ManagedWebSocketState,
    },
    parse_filter_config,
};
use relay::{Admission, Dispatch};
use reservation::Reservation;
use serde_json::json;
use tokio::{
    sync::{Mutex, OnceCell},
    time::timeout,
};

use super::{
    ceiling::Ceiling,
    config::{FILTER_NAME, FilterConfig},
    metering::{Meter, Session, UsageExporter},
    provider::{Provider, Upstream},
    quota::{Quota, QuotaTransport},
    settlement::Worker,
};
use crate::usage_accounting::SessionIdentity;

/// Register the managed filter in an embedding application's custom registry.
/// With `responses-websocket-filter`, the server registers it without a custom exporter.
///
/// # Errors
///
/// Returns a registration error if another factory owns the filter name.
pub fn register_with_exporter(
    registry: &mut FilterRegistry,
    client: Option<&praxis_core::subrequest::SubRequestClient>,
    exporter: Option<Arc<dyn UsageExporter>>,
) -> Result<(), FilterError> {
    let shared = client.cloned();
    registry.register_chain_binding_with_class(
        FILTER_NAME,
        Arc::new(move |value, binding| {
            Ok(Box::new(QuotaFilter::from_config_with_binding(
                value,
                binding,
                shared.clone(),
                exporter.clone(),
            )?))
        }),
        SecurityClass::Security,
    )
}

/// Limit and meter independent text turns on a managed Responses WebSocket.
///
/// Enable `responses-websocket-filter` and authenticate the caller before upgrade.
/// The example assumes an earlier filter verified the subject. Incoming message
/// and byte limits apply per socket. Metering is optional in every mode.
///
/// Choose at most one shared budget. With `quota.enabled`, PPE checks Limitador
/// before dispatch and reports usage afterward. With `accounting`, the ledger
/// reserves units before dispatch and settles validated usage. See
/// [backend selection](../../operations/usage-accounting.md#select-storage-independently).
///
/// # Minimal YAML
///
/// ```yaml
/// filter: responses_websocket
/// upstream: "127.0.0.1:9000"
/// subjects: [support-agent]
/// models: [example-model]
/// ```
struct QuotaFilter(Arc<Proxy>);

impl QuotaFilter {
    /// Bind named callouts during pipeline construction, without starting I/O.
    fn from_config_with_binding(
        value: &serde_yaml::Value,
        binding: &praxis_filter::ChainBindingContext<'_>,
        client: Option<praxis_core::subrequest::SubRequestClient>,
        exporter: Option<Arc<dyn UsageExporter>>,
    ) -> Result<Self, FilterError> {
        let config: FilterConfig = parse_filter_config(FILTER_NAME, value)?;
        config.validate().map_err(anyhow::Error::into_boxed_dyn_error)?;
        let provider = Provider::bind(binding, client.clone(), &config)?;
        let transport = if config.quota.enabled {
            Some(Arc::new(QuotaTransport::bind(binding, client, &config.quota)?))
        } else {
            None
        };
        let proxy = Proxy::new(config, transport, exporter, provider).map_err(anyhow::Error::into_boxed_dyn_error)?;
        Ok(Self(Arc::new(proxy)))
    }
}

#[async_trait]
impl HttpFilter for QuotaFilter {
    fn name(&self) -> &'static str {
        "responses_websocket"
    }

    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut praxis_filter::FilterPipeline)) {
        // The registry visits before serving, while the filter exclusively owns its proxy.
        if let Some(proxy) = Arc::get_mut(&mut self.0) {
            visitor(&mut proxy.upstream.outbound);
            // PPE is initialized lazily after all nested chains receive the
            // registry for this pipeline generation, including on reload.
            if let Some(chain) = proxy
                .transport
                .as_mut()
                .and_then(Arc::get_mut)
                .and_then(QuotaTransport::outbound_mut)
            {
                visitor(chain);
            }
        }
    }

    fn can_claim_managed_websocket(&self) -> bool {
        true
    }

    fn managed_websocket_path(&self) -> Option<&str> {
        Some(&self.0.config.path)
    }

    async fn on_request(
        &self,
        ctx: &mut praxis_filter::HttpFilterContext<'_>,
    ) -> Result<praxis_filter::FilterAction, FilterError> {
        if ctx.request.uri.path() == self.0.config.path
            && let Some(accounting) = &self.0.config.accounting
        {
            let Some(session) = Box::pin(accounting.policy.authenticate(ctx)).await else {
                return Ok(praxis_filter::FilterAction::Reject(Rejection::status(403)));
            };
            ctx.extensions.insert(ManagedWebSocketState::new(session));
        }
        Ok(praxis_filter::FilterAction::Continue)
    }

    async fn on_managed_websocket(&self, ctx: &ManagedWebSocketContext) -> ManagedWebSocketDecision {
        if ctx.target().path() != self.0.config.path {
            return ManagedWebSocketDecision::Pass;
        }
        let subject = match &self.0.config.accounting {
            Some(_) => ctx
                .state::<SessionIdentity>()
                .filter(|session| ctx.identity().is_none_or(|id| id.subject_id() == session.subject))
                .map(|session| session.subject.as_str()),
            None => ctx.identity().map(praxis_filter::AuthenticatedIdentity::subject_id),
        };
        let Some(subject) = subject else {
            return ManagedWebSocketDecision::Reject(Rejection::status(401));
        };
        // Authorization and concurrency state are keyed on the trusted Praxis
        // subject. The bounded map is built once from the configured allowlist.
        let Some((name, active_turn)) = self.0.subjects.get_key_value(subject) else {
            return ManagedWebSocketDecision::Reject(Rejection::status(403));
        };
        self.0
            .claim(name, active_turn, ctx.state::<SessionIdentity>().cloned())
            .await
    }
}

/// Shared immutable configuration and lazily initialized services.
struct Proxy {
    /// Validated policy for this listener.
    config: FilterConfig,
    /// Bound quota transport when PPE is enabled.
    transport: Option<Arc<QuotaTransport>>,
    /// One concurrency gate per allowlisted identity.
    subjects: HashMap<Arc<str>, Arc<Mutex<()>>>,
    /// Provider selected entirely by the operator, independent of client headers.
    upstream: Provider,
    /// Worker for pending reports, shared across connections.
    quota: OnceCell<Arc<Worker>>,
    /// Optional embedding application sink.
    exporter: Option<Arc<dyn UsageExporter>>,
    /// Telemetry services initialized by the first authorized upgrade.
    meter: OnceCell<Arc<Meter>>,
}

impl Proxy {
    /// Initialize configured services after completing all authorization checks.
    async fn claim(
        self: &Arc<Self>,
        name: &Arc<str>,
        active_turn: &Arc<Mutex<()>>,
        identity: Option<SessionIdentity>,
    ) -> ManagedWebSocketDecision {
        let quota = if self.config.quota.enabled {
            let Ok(policy) = self.quota().await else {
                return ManagedWebSocketDecision::Reject(Rejection::status(503));
            };
            Some(Arc::clone(policy))
        } else {
            None
        };
        let Ok(meter) = self.meter().await else {
            tracing::error!("could not initialize WebSocket metering");
            return ManagedWebSocketDecision::Reject(Rejection::status(503));
        };
        ManagedWebSocketDecision::Claim(Box::new(TurnSession {
            identity,
            meter: Arc::clone(meter),
            proxy: Arc::clone(self),
            quota,
            name: Arc::clone(name),
            active_turn: Arc::clone(active_turn),
        }))
    }

    /// Prepare bounded per-identity state before serving requests.
    fn new(
        config: FilterConfig,
        transport: Option<Arc<QuotaTransport>>,
        exporter: Option<Arc<dyn UsageExporter>>,
        upstream: Provider,
    ) -> Result<Self> {
        config.metering.validate_outputs(exporter.is_some())?;

        let subjects = config
            .subjects
            .iter()
            .map(|name| (Arc::from(name.as_str()), Arc::new(Mutex::new(()))))
            .collect();
        Ok(Self {
            config,
            transport,
            subjects,
            upstream,
            quota: OnceCell::new(),
            exporter,
            meter: OnceCell::new(),
        })
    }

    /// Configuration checks must never create files or start exporter workers.
    /// Share one set of sinks across every authenticated session in the pipeline.
    async fn meter(&self) -> Result<&Arc<Meter>> {
        self.meter
            .get_or_try_init(|| async {
                let fallback = self
                    .config
                    .quota
                    .enabled
                    .then_some(self.config.quota.missing_usage_charge);
                Meter::new(self.config.metering.clone(), fallback, self.exporter.clone()).map(Arc::new)
            })
            .await
    }

    /// Share one worker so pending PPE debits survive reconnects.
    async fn quota(&self) -> Result<&Arc<Worker>> {
        self.quota
            .get_or_try_init(|| async {
                let result = Quota::new(
                    Arc::clone(self.transport.as_ref().context("missing quota transport")?),
                    &self.config.quota,
                )
                .await
                .and_then(|policy| Worker::new(policy, self.subjects.len()))
                .map(Arc::new);
                if result.is_err() {
                    tracing::error!("could not initialize the Responses WebSocket quota worker");
                }
                result
            })
            .await
    }

    /// Open a fresh bounded provider stream without copying client headers.
    async fn connect(&self) -> Result<Upstream> {
        let deadline = Duration::from_millis(self.config.timeouts.connect_ms);
        Box::pin(self.upstream.connect(deadline)).await
    }
}

/// An accepted upgrade with a fixed principal.
struct TurnSession {
    /// Verified identity projection scoped to the upgrade.
    identity: Option<SessionIdentity>,
    /// Per-pipeline metering services.
    meter: Arc<Meter>,
    /// Owner of the validated route and outbound services.
    proxy: Arc<Proxy>,
    /// PPE worker, absent in ledger and metering-only modes.
    quota: Option<Arc<Worker>>,
    /// Verified subject selected at the upgrade.
    name: Arc<str>,
    /// Held until the previous turn finishes accounting.
    active_turn: Arc<Mutex<()>>,
}

#[async_trait]
impl ManagedWebSocketApplication for TurnSession {
    async fn run(
        self: Box<Self>,
        _context: ManagedWebSocketContext,
        io: &mut dyn ManagedWebSocketIo,
    ) -> Result<(), FilterError> {
        let session = self.meter.session(&self.name);
        let mut socket = Socket {
            io,
            session: &session,
            ingress: Ingress::new(self.proxy.config.ingress, Instant::now()),
        };
        tokio::select! {
            biased;
            () = self.wait_revoked() => Ok(()),
            result = Box::pin(self.run_session(&mut socket)) => result.map_err(anyhow::Error::into_boxed_dyn_error),
        }
    }
}

/// Account for application bytes at the client boundary, once per
/// successful receive/send, including local errors and rejected input.
struct Socket<'a> {
    /// Praxis-managed downstream socket.
    io: &'a mut dyn ManagedWebSocketIo,
    /// Usage measurements shared by this socket and its turns.
    session: &'a Session<'a>,
    /// Per-connection admission counters.
    ingress: Ingress,
}

impl Socket<'_> {
    /// Record incoming application bytes, including invalid input.
    async fn receive(&mut self) -> Result<Option<ManagedWebSocketMessage>> {
        let message = self.io.receive().await.map_err(anyhow::Error::from_boxed)?;
        if let Some(data) = &message {
            self.session.message("in", message_bytes(data));
        }
        Ok(message)
    }

    /// Count bytes only after the protocol accepts the write.
    async fn send(&mut self, text: String) -> Result<()> {
        let bytes = text.len();
        self.io
            .send(ManagedWebSocketMessage::Text(text))
            .await
            .map_err(anyhow::Error::from_boxed)?;
        self.session.message("out", bytes);
        Ok(())
    }

    /// Emit a bounded gateway code without forwarding error text.
    async fn error(&mut self, code: &str) -> Result<()> {
        self.send(json!({"type": "error", "error": {"code": code}}).to_string())
            .await
    }

    /// The AI workspace's managed I/O reports a peer close as `receive() -> None`.
    /// Prefer an already observed close to beginning a provider write. Pin the
    /// operation once so rejecting an overlapping message cannot restart it.
    async fn while_open<T>(&mut self, operation: impl Future<Output = T>) -> Result<Option<T>> {
        tokio::pin!(operation);
        loop {
            tokio::select! {
                biased;
                inbound = self.receive() => {
                    let Some(message) = inbound? else {
                        return Ok(None);
                    };
                    let allowed = self.ingress.accept(message_bytes(&message), Instant::now());
                    let code = if allowed { "inference_in_progress" } else { "message_rate_exceeded" };
                    self.session.reject(code);
                    self.error(code).await?;
                    if !allowed {
                        return Ok(None);
                    }
                }
                result = &mut operation => return Ok(Some(result)),
            }
        }
    }
}

impl TurnSession {
    /// Poll even while idle. Cancellation drops both sockets. Any committed
    /// debit without a terminal observation stays reserved for reconciliation.
    async fn wait_revoked(&self) {
        let (Some(accounting), Some(identity)) = (&self.proxy.config.accounting, &self.identity) else {
            return std::future::pending().await;
        };
        while accounting.policy.current(identity).await {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }

    /// Process sequential turns while preserving provider connection state.
    async fn run_session(&self, io: &mut Socket<'_>) -> Result<()> {
        let config = &self.proxy.config;
        let mut upstream: Option<Upstream> = None;
        let idle = Duration::from_millis(config.timeouts.idle_ms);

        while let Ok(frame) = timeout(idle, io.receive()).await {
            let Some(message) = frame? else {
                break;
            };
            let mut request = match read_turn(message, &mut io.ingress, &config.models) {
                Ok(request) => request,
                Err(denial) => {
                    io.session.reject(denial);
                    io.error(denial).await?;
                    if denial == "message_rate_exceeded" {
                        break;
                    }
                    continue;
                },
            };
            let Ok(ceiling) = request.bound(config) else {
                io.session.reject("turn_limit_exceeded");
                io.error("turn_limit_exceeded").await?;
                continue;
            };
            if !Box::pin(self.run_turn(io, &mut upstream, &request, ceiling)).await? {
                break;
            }
        }
        Ok(())
    }

    /// Retain the local concurrency gate until the accounting authority has
    /// acknowledged the terminal, including when two sockets share a subject.
    #[expect(
        clippy::significant_drop_tightening,
        reason = "admission retains the subject lock through settlement"
    )]
    async fn run_turn(
        &self,
        io: &mut Socket<'_>,
        upstream: &mut Option<Upstream>,
        request: &TurnRequest,
        ceiling: Option<Ceiling>,
    ) -> Result<bool> {
        let mut turn = io.session.turn(Some(&request.model));
        let admission = match self.admit(io, request).await? {
            Some(Ok(admission)) => admission,
            Some(Err(code)) => {
                turn.outcome = code;
                io.error(code).await?;
                return Ok(true);
            },
            None => return Ok(false),
        };
        admission.record(&mut turn, request.event_id);
        let Some(connection) = self.connection(io, upstream).await? else {
            admission.unused().await?;
            turn.ledger_state("released");
            turn.outcome = "upstream_unavailable";
            io.error(turn.outcome).await?;
            return Ok(false);
        };
        let dispatch = Dispatch::new(request, ceiling, admission)?;
        let deadline = Duration::from_millis(self.proxy.config.timeouts.turn_ms);
        Box::pin(dispatch.finish(io, connection, deadline, &mut turn)).await
    }

    /// Distinguish a closed socket from a rejected turn. PPE takes ownership of
    /// the concurrency guard for cancellation-safe reporting. A durable debit
    /// is committed before dispatch, including across process termination.
    async fn admit(
        &self,
        io: &mut Socket<'_>,
        request: &TurnRequest,
    ) -> Result<Option<Result<Admission, &'static str>>> {
        let Ok(gate) = Arc::clone(&self.active_turn).try_lock_owned() else {
            return Ok(Some(Err("inference_in_progress")));
        };
        if let Some(worker) = &self.quota {
            let work = worker.admit(Arc::clone(&self.name), gate);
            return Ok(io
                .while_open(work)
                .await?
                .map(|result| result.map(Admission::Policy).map_err(super::quota::QuotaDenial::code)));
        }
        match self.reserve(request).await {
            Ok(debit) => Ok(Some(Ok(Admission::Local { _gate: gate, debit }))),
            Err(code) => Ok(Some(Err(code))),
        }
    }

    /// Meter-only policies skip storage. Revalidate the lease on every durable turn.
    async fn reserve(&self, request: &TurnRequest) -> Result<Option<Reservation>, &'static str> {
        let Some(accounting) = &self.proxy.config.accounting else {
            return Ok(None);
        };
        let Some(identity) = &self.identity else {
            return Err("identity_expired");
        };
        if !accounting.policy.current(identity).await {
            return Err("identity_expired");
        }
        let Some(key) = request.event_id.filter(|key| !key.is_nil()) else {
            return Err("operation_id_required");
        };
        // The admission task owns these short validated identifiers so it
        // can complete even when the calling session is cancelled.
        Reservation::create(
            Arc::clone(&self.proxy),
            Arc::clone(&self.name),
            request.model.clone(),
            key,
        )
        .await
        .map(Some)
    }

    /// Reuse the provider connection until its bounded replay history fills.
    async fn connection<'a>(
        &self,
        io: &mut Socket<'_>,
        upstream: &'a mut Option<Upstream>,
    ) -> Result<Option<&'a mut Upstream>> {
        if upstream.as_ref().is_some_and(|peer| peer.responses.full()) {
            drop(upstream.take());
        }
        if upstream.is_none() {
            let attempt = io.while_open(Box::pin(self.proxy.connect())).await;
            let Ok(Some(Ok(connection))) = attempt else {
                return Ok(None);
            };
            *upstream = Some(connection);
        }
        Ok(upstream.as_mut())
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "assertions on controlled test fixtures")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "fixture assertions and complete lifecycle tests"
)]
mod tests;
